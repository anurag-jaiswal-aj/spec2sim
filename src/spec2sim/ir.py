"""Strictly typed SimSpec IR, static validation, and safe YAML/JSON loaders."""

from __future__ import annotations

import ast
import json
import math
import re
from itertools import product
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from spec2sim.expr import (
    DEFAULT_MAX_FLOAT_ABS,
    DEFAULT_MAX_TOTAL_ELEMENTS,
    RESERVED_EXPR_NAMES,
    CompiledExpr,
    ExprError,
    compile_expr,
    is_exact_bool,
    is_exact_int,
    is_exact_num,
    strict_eq,
)

IDENT_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
MAX_SPEC_FILE_BYTES = 1_048_576
MAX_YAML_NODES = 10_000
MAX_PARAM_COMBOS_PER_ACTION = 256
MAX_PARAM_INT_RANGE_LEN = 64

ScalarValue = None | bool | int | float | str
Confidence = Literal["explicit", "inferred"]
StateVarType = Literal["bool", "int", "float", "str", "list", "dict"]
ActorRole = Literal["client", "server", "worker", "approver", "adversary", "environment"]
InvariantKind = Literal["safety", "transition", "no_deadlock"]
Severity = Literal["critical", "high", "medium", "low"]


class SpecValidationError(ValueError):
    """Raised when a SimSpec file or model fails strict validation."""


def _check_ident(value: str, label: str) -> str:
    if not IDENT_RE.match(value):
        raise ValueError(f"Invalid {label} identifier {value!r}; must match {IDENT_RE.pattern}")
    if value in RESERVED_EXPR_NAMES:
        raise ValueError(f"{label} identifier {value!r} collides with a reserved name")
    return value


def _check_json_safe(value: Any, *, max_depth: int = 16, _depth: int = 0) -> None:
    if _depth > max_depth:
        raise ValueError(f"Value nesting exceeds limit {max_depth}")
    vt = type(value)
    if value is None or vt is bool or vt is int or vt is str:
        return
    if vt is float:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is disallowed: {value!r}")
        if abs(value) > DEFAULT_MAX_FLOAT_ABS:
            raise ValueError(f"Float magnitude exceeds limit {DEFAULT_MAX_FLOAT_ABS}: {value}")
        return
    if vt is list:
        for item in value:
            _check_json_safe(item, max_depth=max_depth, _depth=_depth + 1)
        return
    if vt is dict:
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError(f"Dict keys must be str, got {type(k).__name__}")
            _check_json_safe(v, max_depth=max_depth, _depth=_depth + 1)
        return
    raise ValueError(f"Unsupported value type: {vt.__name__}")


def _check_total_elements(value: Any, _budget: list[int]) -> None:
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ValueError(
            f"Initial state total element count exceeds limit {DEFAULT_MAX_TOTAL_ELEMENTS}"
        )
    vt = type(value)
    if vt is list or vt is tuple:
        for item in value:
            _check_total_elements(item, _budget)
    elif vt is dict:
        for v in value.values():
            _check_total_elements(v, _budget)


def _check_var_value(var_name: str, spec: StateVar, value: Any) -> None:
    _check_json_safe(value)
    if value is None:
        if spec.nullable:
            return
        raise ValueError(f"State var {var_name!r} initial value cannot be null (nullable=False)")

    expected = spec.type
    if expected == "bool":
        if not is_exact_bool(value):
            raise ValueError(f"State var {var_name!r} expects bool, got {type(value).__name__}")
    elif expected == "int":
        if not is_exact_int(value):
            raise ValueError(f"State var {var_name!r} expects int, got {type(value).__name__}")
    elif expected == "float":
        if not is_exact_num(value):
            raise ValueError(f"State var {var_name!r} expects float, got {type(value).__name__}")
    elif expected == "str":
        if type(value) is not str:
            raise ValueError(f"State var {var_name!r} expects str, got {type(value).__name__}")
    elif expected == "list":
        if type(value) is not list:
            raise ValueError(f"State var {var_name!r} expects list, got {type(value).__name__}")
    elif expected == "dict" and type(value) is not dict:
        raise ValueError(f"State var {var_name!r} expects dict, got {type(value).__name__}")

    if spec.min is not None and is_exact_num(value) and value < spec.min:
        raise ValueError(f"State var {var_name!r} value {value} < min {spec.min}")
    if spec.max is not None and is_exact_num(value) and value > spec.max:
        raise ValueError(f"State var {var_name!r} value {value} > max {spec.max}")
    if spec.max_len is not None and type(value) in (str, list, dict) and len(value) > spec.max_len:
        raise ValueError(f"State var {var_name!r} length {len(value)} > max_len {spec.max_len}")
    if spec.allowed is not None and not any(strict_eq(value, item) for item in spec.allowed):
        raise ValueError(f"State var {var_name!r} value {value!r} not in allowed domain")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceClause(_StrictModel):
    id: str = Field(min_length=1, max_length=64)
    heading: str = Field(default="", max_length=200)
    line_start: StrictInt = Field(ge=1)
    line_end: StrictInt = Field(ge=1)
    text: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def _check_lines(self) -> SourceClause:
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class SourceRef(_StrictModel):
    clause_id: str | None = Field(default=None, max_length=64)
    section: str = Field(default="", max_length=200)
    line_start: StrictInt | None = Field(default=None, ge=1)
    line_end: StrictInt | None = Field(default=None, ge=1)
    quote: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _check_lines(self) -> SourceRef:
        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("line_end must be >= line_start")
        return self


class AmbiguityNote(_StrictModel):
    id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=1000)
    default_assumption: str = Field(default="", max_length=500)
    source: SourceRef | None = None


class SpecLimits(_StrictModel):
    max_clock: StrictInt = Field(default=20, ge=0, le=1000)
    max_collection_len: StrictInt = Field(default=64, ge=1, le=256)
    max_int_abs: StrictInt = Field(default=10_000_000, ge=1, le=10_000_000)
    max_str_len: StrictInt = Field(default=1024, ge=1, le=4096)
    max_inflight_total: StrictInt = Field(default=24, ge=1, le=128)
    max_transitions_per_state: StrictInt = Field(default=256, ge=1, le=2048)


class StateVar(_StrictModel):
    type: StateVarType
    initial: Any
    nullable: bool = False
    min: int | float | None = None
    max: int | float | None = None
    max_len: StrictInt | None = Field(default=None, ge=0, le=256)
    allowed: list[ScalarValue] | None = None
    description: str = Field(default="", max_length=500)

    @field_validator("min", "max", mode="before")
    @classmethod
    def _reject_bool_bounds(cls, value: Any) -> Any:
        if type(value) is bool:
            raise ValueError("StateVar min/max must be numeric (not bool)")
        return value

    @model_validator(mode="after")
    def _check_bounds(self) -> StateVar:
        if self.min is not None and not math.isfinite(float(self.min)):
            raise ValueError("min must be finite")
        if self.max is not None and not math.isfinite(float(self.max)):
            raise ValueError("max must be finite")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min must be <= max")
        if self.allowed is not None and len(self.allowed) == 0:
            raise ValueError("allowed domain must not be empty")
        if (self.min is not None or self.max is not None) and self.type not in ("int", "float"):
            raise ValueError("min/max are only valid for int/float state vars")
        if self.max_len is not None and self.type not in ("str", "list", "dict"):
            raise ValueError("max_len is only valid for str/list/dict state vars")
        return self


class ParamSpec(_StrictModel):
    values: list[ScalarValue] | None = None
    int_range: tuple[StrictInt, StrictInt] | None = None

    @field_validator("int_range", mode="before")
    @classmethod
    def _reject_bool_in_range(cls, value: Any) -> Any:
        if value is None:
            return None
        if type(value) in (list, tuple) and len(value) == 2:
            if not (is_exact_int(value[0]) and is_exact_int(value[1])):
                raise ValueError("ParamSpec.int_range entries must be exact integers (not bool)")
            return (value[0], value[1])
        return value

    @model_validator(mode="after")
    def _check_domain(self) -> ParamSpec:
        if (self.values is None) == (self.int_range is None):
            raise ValueError("ParamSpec requires exactly one of 'values' or 'int_range'")
        if self.values is not None:
            if not self.values:
                raise ValueError("ParamSpec.values must not be empty")
            for v in self.values:
                _check_json_safe(v)
        if self.int_range is not None:
            lo, hi = self.int_range
            if hi < lo:
                raise ValueError("ParamSpec.int_range requires hi >= lo")
            if hi - lo + 1 > MAX_PARAM_INT_RANGE_LEN:
                raise ValueError(
                    f"ParamSpec.int_range exceeds max length {MAX_PARAM_INT_RANGE_LEN}"
                )
        return self

    def expand(self) -> tuple[ScalarValue, ...]:
        if self.values is not None:
            return tuple(self.values)
        assert self.int_range is not None
        lo, hi = self.int_range
        return tuple(range(lo, hi + 1))


class ActorSpec(_StrictModel):
    id: str
    role: ActorRole
    adversarial: bool = False
    description: str = Field(default="", max_length=500)
    source: SourceRef | None = None

    @model_validator(mode="after")
    def _check_id(self) -> ActorSpec:
        _check_ident(self.id, "actor")
        return self


class ChannelSpec(_StrictModel):
    name: str
    delivery: Literal["ordered", "unordered"] = "unordered"
    allow_drop: bool = False
    allow_duplicate: bool = False
    allow_reorder: bool = False
    max_delay: StrictInt = Field(default=0, ge=0, le=50)
    max_inflight: StrictInt = Field(default=8, ge=1, le=64)
    max_redeliveries: StrictInt = Field(default=2, ge=0, le=10)
    description: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _check_name(self) -> ChannelSpec:
        _check_ident(self.name, "channel")
        return self


class MessageTrigger(_StrictModel):
    channel: str
    kind: str = Field(min_length=1, max_length=64)


class SetEffect(_StrictModel):
    op: Literal["set"]
    var: str
    value: str


class SetKeyEffect(_StrictModel):
    op: Literal["set_key"]
    var: str
    key: str
    value: str


class DelKeyEffect(_StrictModel):
    op: Literal["del_key"]
    var: str
    key: str


class AppendEffect(_StrictModel):
    op: Literal["append"]
    var: str
    value: str
    unique: bool = False


class RemoveEffect(_StrictModel):
    op: Literal["remove"]
    var: str
    value: str


class AdvanceClockEffect(_StrictModel):
    op: Literal["advance_clock"]
    by: str = "1"


class SendEffect(_StrictModel):
    op: Literal["send"]
    channel: str
    kind: str = Field(min_length=1, max_length=64)
    payload: dict[str, str] = Field(default_factory=dict)
    delay: str = "0"


Effect = Annotated[
    SetEffect
    | SetKeyEffect
    | DelKeyEffect
    | AppendEffect
    | RemoveEffect
    | AdvanceClockEffect
    | SendEffect,
    Field(discriminator="op"),
]


class ActionSpec(_StrictModel):
    name: str
    actor: str
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    on_message: MessageTrigger | None = None
    guard: str = "true"
    effects: list[Effect] = Field(default_factory=list)
    progress: bool = True
    confidence: Confidence = "explicit"
    source: SourceRef | None = None
    description: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _check_names(self) -> ActionSpec:
        _check_ident(self.name, "action")
        for pname in self.params:
            _check_ident(pname, f"param in action {self.name!r}")
        return self

    def param_combinations(self) -> list[dict[str, ScalarValue]]:
        if not self.params:
            return [{}]
        keys = sorted(self.params.keys())
        domains = [self.params[k].expand() for k in keys]
        combos: list[dict[str, ScalarValue]] = []
        for values in product(*domains):
            combos.append(dict(zip(keys, values, strict=True)))
        return combos


class InvariantSpec(_StrictModel):
    name: str
    kind: InvariantKind = "safety"
    expr: str
    actions: list[str] | None = None
    severity: Severity = "high"
    confidence: Confidence = "explicit"
    source: SourceRef | None = None
    description: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _check_name(self) -> InvariantSpec:
        _check_ident(self.name, "invariant")
        if self.actions is not None and self.kind != "transition":
            raise ValueError("Invariant 'actions' filter is only valid for kind='transition'")
        if self.actions is not None and not self.actions:
            raise ValueError("Invariant 'actions' filter must not be empty")
        return self


class SimSpec(_StrictModel):
    schema_version: Literal["1"] = "1"
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=2000)
    limits: SpecLimits = Field(default_factory=SpecLimits)
    state: dict[str, StateVar] = Field(default_factory=dict)
    actors: list[ActorSpec] = Field(min_length=1)
    channels: list[ChannelSpec] = Field(default_factory=list)
    actions: list[ActionSpec] = Field(min_length=1)
    invariants: list[InvariantSpec] = Field(min_length=1)
    source_clauses: list[SourceClause] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    ambiguities: list[AmbiguityNote] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_spec(self) -> SimSpec:
        # 1. Validate unique identifiers & initial values.
        # Reserve 1 slot for the outer state.vars dict to match deep_clone(state.vars).
        init_budget = [DEFAULT_MAX_TOTAL_ELEMENTS - 1]
        for var_name, var_spec in self.state.items():
            _check_ident(var_name, "state var")
            _check_var_value(var_name, var_spec, var_spec.initial)
            _check_total_elements(var_spec.initial, init_budget)

        actor_ids: set[str] = set()
        for actor in self.actors:
            if actor.id in actor_ids:
                raise ValueError(f"Duplicate actor id: {actor.id!r}")
            actor_ids.add(actor.id)

        channel_names: set[str] = set()
        for ch in self.channels:
            if ch.name in channel_names:
                raise ValueError(f"Duplicate channel name: {ch.name!r}")
            channel_names.add(ch.name)

        clause_ids: set[str] = set()
        for clause in self.source_clauses:
            if clause.id in clause_ids:
                raise ValueError(f"Duplicate source clause id: {clause.id!r}")
            clause_ids.add(clause.id)

        action_names: set[str] = set()
        for act in self.actions:
            if act.name in action_names:
                raise ValueError(f"Duplicate action name: {act.name!r}")
            action_names.add(act.name)

        inv_names: set[str] = set()
        for inv in self.invariants:
            if inv.name in inv_names:
                raise ValueError(f"Duplicate invariant name: {inv.name!r}")
            inv_names.add(inv.name)

        def _check_source_ref(ref: SourceRef | None, owner: str) -> None:
            if ref is not None and ref.clause_id is not None and ref.clause_id not in clause_ids:
                raise ValueError(f"{owner} references unknown source clause_id {ref.clause_id!r}")

        def _compile_and_check(
            raw: str,
            allowed: frozenset[str],
            owner: str,
            *,
            allow_prev_attrs: bool = False,
        ) -> CompiledExpr:
            try:
                compiled = compile_expr(raw)
            except ExprError as exc:
                raise ValueError(f"Invalid expression in {owner}: {exc}") from exc
            unknown = compiled.referenced_names - allowed
            if unknown:
                bad = ", ".join(sorted(unknown))
                raise ValueError(f"{owner} references unknown identifier(s): {bad}")
            if allow_prev_attrs:
                valid_prev = set(self.state.keys()) | {"clock"}
                for root, attr in compiled.attr_accesses:
                    if root == "prev" and attr not in valid_prev:
                        raise ValueError(f"{owner} accesses unknown prev field {attr!r}")
                for node in ast.walk(compiled.tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "prev"
                        and isinstance(node.slice, ast.Constant)
                        and type(node.slice.value) is str
                        and node.slice.value not in valid_prev
                    ):
                        raise ValueError(
                            f"{owner} accesses unknown prev field {node.slice.value!r}"
                        )
            return compiled

        base_state_names = frozenset(self.state.keys()) | {"clock"}

        for actor in self.actors:
            _check_source_ref(actor.source, f"actor {actor.id!r}")
        for amb in self.ambiguities:
            _check_source_ref(amb.source, f"ambiguity {amb.id!r}")

        # 2. Validate actions, effects, and expressions.
        for act in self.actions:
            if act.actor not in actor_ids:
                raise ValueError(f"Action {act.name!r} references unknown actor {act.actor!r}")
            _check_source_ref(act.source, f"action {act.name!r}")

            combo_count = 1
            for pname, pspec in act.params.items():
                if pname in self.state:
                    raise ValueError(
                        f"Action {act.name!r} param {pname!r} shadows state var {pname!r}"
                    )
                combo_count *= len(pspec.expand())
                if combo_count > MAX_PARAM_COMBOS_PER_ACTION:
                    raise ValueError(
                        f"Action {act.name!r} parameter cartesian product exceeds "
                        f"{MAX_PARAM_COMBOS_PER_ACTION}"
                    )

            allowed = set(base_state_names) | set(act.params.keys())
            if act.on_message is not None:
                if act.on_message.channel not in channel_names:
                    raise ValueError(
                        f"Action {act.name!r} listens on unknown channel {act.on_message.channel!r}"
                    )
                allowed.update({"msg", "msg_id", "msg_deliveries", "msg_sent_at"})
            frozen_allowed = frozenset(allowed)

            _compile_and_check(act.guard, frozen_allowed, f"action {act.name!r} guard")

            for idx, eff in enumerate(act.effects):
                loc = f"action {act.name!r} effect[{idx}] ({eff.op})"
                if isinstance(eff, SetEffect):
                    if eff.var not in self.state:
                        raise ValueError(f"{loc} targets unknown state var {eff.var!r}")
                    _compile_and_check(eff.value, frozen_allowed, loc)
                elif isinstance(eff, SetKeyEffect):
                    if eff.var not in self.state or self.state[eff.var].type != "dict":
                        raise ValueError(f"{loc} requires dict state var, got {eff.var!r}")
                    _compile_and_check(eff.key, frozen_allowed, f"{loc}.key")
                    _compile_and_check(eff.value, frozen_allowed, f"{loc}.value")
                elif isinstance(eff, DelKeyEffect):
                    if eff.var not in self.state or self.state[eff.var].type != "dict":
                        raise ValueError(f"{loc} requires dict state var, got {eff.var!r}")
                    _compile_and_check(eff.key, frozen_allowed, f"{loc}.key")
                elif isinstance(eff, AppendEffect | RemoveEffect):
                    if eff.var not in self.state or self.state[eff.var].type != "list":
                        raise ValueError(f"{loc} requires list state var, got {eff.var!r}")
                    _compile_and_check(eff.value, frozen_allowed, f"{loc}.value")
                elif isinstance(eff, AdvanceClockEffect):
                    _compile_and_check(eff.by, frozen_allowed, f"{loc}.by")
                elif isinstance(eff, SendEffect):
                    if eff.channel not in channel_names:
                        raise ValueError(f"{loc} sends to unknown channel {eff.channel!r}")
                    _compile_and_check(eff.delay, frozen_allowed, f"{loc}.delay")
                    for pk, pexpr in eff.payload.items():
                        if pk.startswith("_"):
                            raise ValueError(f"{loc} payload key cannot start with '_': {pk!r}")
                        _compile_and_check(pexpr, frozen_allowed, f"{loc}.payload.{pk}")

        # 3. Validate invariants.
        for inv in self.invariants:
            _check_source_ref(inv.source, f"invariant {inv.name!r}")
            if inv.actions is not None:
                for aname in inv.actions:
                    if aname not in action_names:
                        raise ValueError(
                            f"Invariant {inv.name!r} references unknown action {aname!r}"
                        )
            if inv.kind == "transition":
                inv_allowed = base_state_names | {"prev", "actor", "action", "params"}
                _compile_and_check(
                    inv.expr,
                    inv_allowed,
                    f"invariant {inv.name!r}",
                    allow_prev_attrs=True,
                )
            else:
                _compile_and_check(inv.expr, base_state_names, f"invariant {inv.name!r}")

        return self

    def uses_msg_id(self) -> bool:
        """Return True if any action or invariant expression references ``msg_id``."""
        for act in self.actions:
            if "msg_id" in compile_expr(act.guard).referenced_names:
                return True
            for eff in act.effects:
                exprs: list[str] = []
                if isinstance(eff, SetEffect):
                    exprs = [eff.value]
                elif isinstance(eff, SetKeyEffect):
                    exprs = [eff.key, eff.value]
                elif isinstance(eff, DelKeyEffect):
                    exprs = [eff.key]
                elif isinstance(eff, AppendEffect | RemoveEffect):
                    exprs = [eff.value]
                elif isinstance(eff, AdvanceClockEffect):
                    exprs = [eff.by]
                elif isinstance(eff, SendEffect):
                    exprs = [eff.delay, *eff.payload.values()]
                if any("msg_id" in compile_expr(e).referenced_names for e in exprs):
                    return True
        return False

    def structural_warnings(self) -> list[str]:
        """Return non-fatal spec quality and ambiguity warnings."""
        warnings: list[str] = []
        sent_pairs: set[tuple[str, str]] = set()
        handled_pairs: set[tuple[str, str]] = set()
        used_vars: set[str] = set()
        used_actors: set[str] = set()

        for act in self.actions:
            used_actors.add(act.actor)
            if act.confidence == "inferred":
                warnings.append(f"Action {act.name!r} is marked inferred; verify against spec.")
            if act.on_message is not None:
                handled_pairs.add((act.on_message.channel, act.on_message.kind))
            used_vars.update(compile_expr(act.guard).referenced_names & self.state.keys())
            for eff in act.effects:
                if isinstance(eff, SetEffect):
                    used_vars.add(eff.var)
                    used_vars.update(compile_expr(eff.value).referenced_names & self.state.keys())
                elif isinstance(eff, SetKeyEffect):
                    used_vars.add(eff.var)
                    used_vars.update(compile_expr(eff.key).referenced_names & self.state.keys())
                    used_vars.update(compile_expr(eff.value).referenced_names & self.state.keys())
                elif isinstance(eff, DelKeyEffect):
                    used_vars.add(eff.var)
                    used_vars.update(compile_expr(eff.key).referenced_names & self.state.keys())
                elif isinstance(eff, AppendEffect | RemoveEffect):
                    used_vars.add(eff.var)
                    used_vars.update(compile_expr(eff.value).referenced_names & self.state.keys())
                elif isinstance(eff, AdvanceClockEffect):
                    used_vars.update(compile_expr(eff.by).referenced_names & self.state.keys())
                elif isinstance(eff, SendEffect):
                    sent_pairs.add((eff.channel, eff.kind))
                    used_vars.update(compile_expr(eff.delay).referenced_names & self.state.keys())
                    for pexpr in eff.payload.values():
                        used_vars.update(compile_expr(pexpr).referenced_names & self.state.keys())

        for inv in self.invariants:
            if inv.confidence == "inferred":
                warnings.append(f"Invariant {inv.name!r} is marked inferred; verify against spec.")
            used_vars.update(compile_expr(inv.expr).referenced_names & self.state.keys())

        for ch, kind in sorted(handled_pairs - sent_pairs):
            warnings.append(f"Handler for ({ch}, {kind}) has no matching send effect.")
        for ch, kind in sorted(sent_pairs - handled_pairs):
            warnings.append(f"Messages ({ch}, {kind}) are sent but have no handler action.")
        for var_name in sorted(set(self.state.keys()) - used_vars):
            warnings.append(f"State variable {var_name!r} is never referenced.")
        for actor in self.actors:
            if actor.id not in used_actors:
                warnings.append(f"Actor {actor.id!r} has no declared actions.")
        for amb in self.ambiguities:
            warnings.append(f"Open ambiguity [{amb.id}]: {amb.description}")
        return warnings


class _SafeNoAliasYamlLoader(yaml.SafeLoader):
    """YAML SafeLoader that blocks aliases/anchors, duplicate keys, and node bombs."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._node_count = 0

    def compose_node(self, parent: yaml.Node | None, index: Any) -> yaml.Node:
        self._node_count += 1
        if self._node_count > MAX_YAML_NODES:
            raise SpecValidationError(f"YAML exceeds maximum node count ({MAX_YAML_NODES})")
        if self.check_event(yaml.AliasEvent):
            raise SpecValidationError("YAML aliases/anchors are disallowed for safety")
        return super().compose_node(parent, index)

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if type(key) is not str:
                raise SpecValidationError(
                    f"YAML mapping keys must be strings, got {type(key).__name__}"
                )
            if key in mapping:
                raise SpecValidationError(f"Duplicate YAML key: {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _json_no_dups_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SpecValidationError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _json_reject_const(token: str) -> Any:
    raise SpecValidationError(f"Non-finite JSON constant disallowed: {token!r}")


def parse_json_strict(text: str) -> Any:
    """Parse JSON while rejecting duplicate keys and non-finite numeric constants."""
    return json.loads(
        text,
        object_pairs_hook=_json_no_dups_hook,
        parse_constant=_json_reject_const,
    )


def parse_spec_text(text: str, *, fmt: Literal["yaml", "json"] = "yaml") -> SimSpec:
    """Safely parse YAML or JSON text into a validated SimSpec."""
    if len(text.encode("utf-8")) > MAX_SPEC_FILE_BYTES:
        raise SpecValidationError(f"Spec text exceeds max size ({MAX_SPEC_FILE_BYTES} bytes)")
    try:
        if fmt == "json":
            raw = parse_json_strict(text)
        else:
            loader = _SafeNoAliasYamlLoader(text)
            try:
                raw = loader.get_single_data()
            finally:
                loader.dispose()
    except SpecValidationError:
        raise
    except (yaml.YAMLError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise SpecValidationError(f"Failed to parse {fmt.upper()} spec: {exc}") from exc

    if type(raw) is not dict:
        raise SpecValidationError("Spec root must be a mapping/object")
    try:
        return SimSpec.model_validate(raw)
    except Exception as exc:
        raise SpecValidationError(str(exc)) from exc


def load_spec_file(path: Path, *, max_bytes: int = MAX_SPEC_FILE_BYTES) -> SimSpec:
    """Safely load and validate a SimSpec YAML/JSON file from disk."""
    if not path.exists():
        raise SpecValidationError(f"Spec file not found: {path}")
    if not path.is_file():
        raise SpecValidationError(f"Spec path is not a regular file: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise SpecValidationError(f"Spec file size ({size} bytes) exceeds limit ({max_bytes})")
    try:
        with path.open("rb") as fh:
            raw_bytes = fh.read(max_bytes + 1)
    except OSError as exc:
        raise SpecValidationError(f"Failed to read spec file: {exc}") from exc
    if len(raw_bytes) > max_bytes:
        raise SpecValidationError(f"Spec file grew beyond limit ({max_bytes} bytes)")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SpecValidationError(f"Spec file is not valid UTF-8: {exc}") from exc
    suffix = path.suffix.lower()
    if suffix == ".json":
        fmt: Literal["yaml", "json"] = "json"
    elif suffix in (".yaml", ".yml"):
        fmt = "yaml"
    else:
        raise SpecValidationError(
            f"Unsupported spec extension {suffix!r}; expected .yaml/.yml/.json"
        )
    return parse_spec_text(text, fmt=fmt)


def validate_runtime_value(var_name: str, spec: StateVar, value: Any) -> None:
    """Validate a runtime update against its declared StateVar type and bounds."""
    _check_var_value(var_name, spec, value)
