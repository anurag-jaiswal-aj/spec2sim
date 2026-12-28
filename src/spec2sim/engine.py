"""Deterministic discrete-event simulation engine with canonical state hashing."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spec2sim.expr import (
    DEFAULT_MAX_TOTAL_ELEMENTS,
    CompiledExpr,
    EvalLimits,
    ExprError,
    compile_expr,
    eval_expr,
    is_exact_bool,
    is_exact_int,
    strict_eq,
)
from spec2sim.ir import (
    ActionSpec,
    AdvanceClockEffect,
    AppendEffect,
    ChannelSpec,
    DelKeyEffect,
    InvariantSpec,
    RemoveEffect,
    ScalarValue,
    SendEffect,
    SetEffect,
    SetKeyEffect,
    SimSpec,
    validate_runtime_value,
)

StepKind = Literal["action", "fault_drop", "fault_duplicate", "fault_delay"]
ViolationReason = Literal["invariant_failed", "deadlock", "domain_violation", "eval_error"]


class ReplayError(ValueError):
    """Raised when a recorded trace or step directive cannot replay cleanly."""


@dataclass(frozen=True, slots=True)
class Message:
    msg_id: int
    root_id: int
    channel: str
    kind: str
    payload: dict[str, Any]
    sent_at: int
    ready_at: int
    deliveries: int = 1


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    vars: dict[str, Any]
    clock: int
    inflight: tuple[Message, ...]
    next_msg_id: int
    spawn_counts: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CompiledAction:
    spec: ActionSpec
    guard: CompiledExpr
    param_combos: tuple[dict[str, ScalarValue], ...]
    effect_exprs: tuple[dict[str, CompiledExpr], ...]
    send_payload_exprs: tuple[dict[str, CompiledExpr], ...]


@dataclass(frozen=True, slots=True)
class CompiledInvariant:
    spec: InvariantSpec
    expr: CompiledExpr
    action_filter: frozenset[str] | None


@dataclass(frozen=True, slots=True)
class CompiledSpec:
    spec: SimSpec
    eval_limits: EvalLimits
    channels: dict[str, ChannelSpec]
    actors_adversarial: frozenset[str]
    actions: tuple[CompiledAction, ...]
    action_map: dict[str, CompiledAction]
    invariants: tuple[CompiledInvariant, ...]
    uses_msg_id: bool


@dataclass(frozen=True, slots=True)
class CandidateStep:
    kind: StepKind
    action: str | None = None
    actor: str | None = None
    params: dict[str, ScalarValue] | None = None
    channel: str | None = None
    msg_id: int | None = None
    msg_kind: str | None = None
    msg_payload: dict[str, Any] | None = None
    delay_by: int | None = None
    reordered: bool = False


class TraceStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    kind: StepKind
    action: str | None = None
    actor: str | None = None
    params: dict[str, ScalarValue] = Field(default_factory=dict)
    channel: str | None = None
    msg_id: int | None = None
    msg_kind: str | None = None
    msg_payload: dict[str, Any] | None = None
    delay_by: int | None = None
    clock_before: int
    clock_after: int
    reordered: bool = False
    state_hash_after: str
    state_after: dict[str, Any]
    note: str = ""


class Trace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spec_name: str
    initial_state_hash: str
    initial_state: dict[str, Any]
    steps: tuple[TraceStep, ...] = ()


class ViolationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    invariant: str
    kind: str
    severity: str
    reason: ViolationReason
    detail: str


@dataclass(frozen=True, slots=True)
class StepOutcome:
    next_state: StateSnapshot
    trace_step: TraceStep
    violation: ViolationInfo | None
    bounds_hit: frozenset[str]
    truncated_by_bound: bool = False


@dataclass(frozen=True, slots=True)
class EnumeratedSteps:
    steps: tuple[CandidateStep, ...]
    truncated: bool
    bounds_hit: frozenset[str]
    eval_violation: ViolationInfo | None = None


def deep_clone(
    value: Any,
    *,
    max_total_elements: int = DEFAULT_MAX_TOTAL_ELEMENTS,
    _budget: list[int] | None = None,
) -> Any:
    """Create an independent deep copy of a JSON-compatible value with element budget."""
    if _budget is None:
        _budget = [max_total_elements]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ExprError(f"Value total element count exceeds limit {max_total_elements}")
    vt = type(value)
    if value is None or vt is bool or vt is int or vt is str:
        return value
    if vt is float:
        if not math.isfinite(value):
            raise ExprError(f"Non-finite float encountered: {value!r}")
        return 0.0 if value == 0.0 else value
    if vt is list:
        return [
            deep_clone(item, max_total_elements=max_total_elements, _budget=_budget)
            for item in value
        ]
    if vt is tuple:
        return [
            deep_clone(item, max_total_elements=max_total_elements, _budget=_budget)
            for item in value
        ]
    if vt is dict:
        return {
            k: deep_clone(v, max_total_elements=max_total_elements, _budget=_budget)
            for k, v in value.items()
        }
    raise ExprError(f"Unsupported runtime value type: {vt.__name__}")


def _encode_canonical(value: Any) -> Any:
    """Type-tagged canonical representation preventing bool/int and key-order collisions."""
    vt = type(value)
    if value is None:
        return ["n"]
    if vt is bool:
        return ["b", value]
    if vt is int:
        return ["i", value]
    if vt is float:
        if not math.isfinite(value):
            raise ExprError(f"Non-finite float in canonicalization: {value!r}")
        return ["f", 0.0 if value == 0.0 else value]
    if vt is str:
        return ["s", value]
    if vt is list or vt is tuple:
        return ["l", [_encode_canonical(item) for item in value]]
    if vt is dict:
        return ["d", [[k, _encode_canonical(value[k])] for k in sorted(value.keys())]]
    raise ExprError(f"Unsupported value type in canonicalization: {vt.__name__}")


def canonical_key(compiled: CompiledSpec, state: StateSnapshot) -> str:
    """Return an exact, collision-free canonical key string for ``state``."""
    spawn_map = dict(state.spawn_counts)
    by_channel: dict[str, list[Message]] = {}
    root_sigs: dict[int, list[str]] = {}
    for msg in state.inflight:
        by_channel.setdefault(msg.channel, []).append(msg)
        msg_sig = json.dumps(
            [
                msg.channel,
                msg.kind,
                _encode_canonical(msg.payload),
                msg.sent_at,
                msg.ready_at,
                msg.deliveries,
                spawn_map.get(msg.root_id, 0),
            ],
            separators=(",", ":"),
        )
        root_sigs.setdefault(msg.root_id, []).append(msg_sig)

    # Canonicalize root_id groups so distinct redelivery budgets never collide,
    # while symmetric single-copy messages with arbitrary msg_ids still merge cleanly.
    ordered_roots = sorted(
        root_sigs.items(),
        key=lambda item: (tuple(sorted(item[1])), item[0] if compiled.uses_msg_id else 0),
    )
    root_rank = {rid: rank for rank, (rid, _) in enumerate(ordered_roots)}

    encoded_channels: list[Any] = []
    for ch_name in sorted(by_channel.keys()):
        ch = compiled.channels[ch_name]
        msgs = by_channel[ch_name]
        is_ordered = ch.delivery == "ordered" and not ch.allow_reorder
        if is_ordered:
            ordered_msgs = sorted(msgs, key=lambda m: (m.sent_at, m.msg_id))
            encoded_msgs = [
                [
                    m.msg_id if compiled.uses_msg_id else 0,
                    root_rank[m.root_id],
                    m.kind,
                    _encode_canonical(m.payload),
                    m.sent_at,
                    m.ready_at,
                    m.deliveries,
                    spawn_map.get(m.root_id, 0),
                ]
                for m in ordered_msgs
            ]
        else:
            encoded_msgs = [
                [
                    m.msg_id if compiled.uses_msg_id else 0,
                    root_rank[m.root_id],
                    m.kind,
                    _encode_canonical(m.payload),
                    m.sent_at,
                    m.ready_at,
                    m.deliveries,
                    spawn_map.get(m.root_id, 0),
                ]
                for m in msgs
            ]
            encoded_msgs.sort(key=lambda item: json.dumps(item, separators=(",", ":")))
        encoded_channels.append([ch_name, encoded_msgs])

    payload = {
        "c": state.clock,
        "v": _encode_canonical(state.vars),
        "m": encoded_channels,
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def state_hash(compiled: CompiledSpec, state: StateSnapshot) -> str:
    """Short deterministic SHA-256 prefix over the exact canonical state key."""
    return hashlib.sha256(canonical_key(compiled, state).encode("utf-8")).hexdigest()[:16]


def compile_spec(spec: SimSpec) -> CompiledSpec:
    """Pre-compile all expressions and lookup tables for fast deterministic execution."""
    eval_limits = EvalLimits(
        max_int_abs=spec.limits.max_int_abs,
        max_str_len=spec.limits.max_str_len,
        max_collection_len=spec.limits.max_collection_len,
    )
    compiled_actions: list[CompiledAction] = []
    for act in spec.actions:
        eff_exprs: list[dict[str, CompiledExpr]] = []
        send_payloads: list[dict[str, CompiledExpr]] = []
        for eff in act.effects:
            if isinstance(eff, SetEffect):
                eff_exprs.append({"value": compile_expr(eff.value)})
                send_payloads.append({})
            elif isinstance(eff, SetKeyEffect):
                eff_exprs.append({"key": compile_expr(eff.key), "value": compile_expr(eff.value)})
                send_payloads.append({})
            elif isinstance(eff, DelKeyEffect):
                eff_exprs.append({"key": compile_expr(eff.key)})
                send_payloads.append({})
            elif isinstance(eff, AppendEffect | RemoveEffect):
                eff_exprs.append({"value": compile_expr(eff.value)})
                send_payloads.append({})
            elif isinstance(eff, AdvanceClockEffect):
                eff_exprs.append({"by": compile_expr(eff.by)})
                send_payloads.append({})
            elif isinstance(eff, SendEffect):
                eff_exprs.append({"delay": compile_expr(eff.delay)})
                send_payloads.append({k: compile_expr(v) for k, v in eff.payload.items()})
        compiled_actions.append(
            CompiledAction(
                spec=act,
                guard=compile_expr(act.guard),
                param_combos=tuple(act.param_combinations()),
                effect_exprs=tuple(eff_exprs),
                send_payload_exprs=tuple(send_payloads),
            )
        )

    compiled_invs = tuple(
        CompiledInvariant(
            spec=inv,
            expr=compile_expr(inv.expr),
            action_filter=frozenset(inv.actions) if inv.actions is not None else None,
        )
        for inv in spec.invariants
    )

    return CompiledSpec(
        spec=spec,
        eval_limits=eval_limits,
        channels={ch.name: ch for ch in spec.channels},
        actors_adversarial=frozenset(a.id for a in spec.actors if a.adversarial),
        actions=tuple(compiled_actions),
        action_map={ca.spec.name: ca for ca in compiled_actions},
        invariants=compiled_invs,
        uses_msg_id=spec.uses_msg_id(),
    )


def initial_state(compiled: CompiledSpec) -> StateSnapshot:
    """Build the immutable initial simulation snapshot from ``compiled``."""
    init_vars = {name: deep_clone(var.initial) for name, var in compiled.spec.state.items()}
    return StateSnapshot(
        vars=init_vars,
        clock=0,
        inflight=(),
        next_msg_id=1,
        spawn_counts=(),
    )


def _prune_spawn_counts(
    inflight: tuple[Message, ...], spawn_map: dict[int, int]
) -> tuple[tuple[int, int], ...]:
    active_roots = {m.root_id for m in inflight}
    return tuple(sorted((rid, cnt) for rid, cnt in spawn_map.items() if rid in active_roots))


def _base_env(state: StateSnapshot) -> dict[str, Any]:
    env = {k: v for k, v in state.vars.items()}
    env["clock"] = state.clock
    return env


def _action_env(
    state: StateSnapshot,
    params: dict[str, ScalarValue] | None,
    msg: Message | None,
) -> dict[str, Any]:
    env = _base_env(state)
    if params:
        env.update(params)
    if msg is not None:
        env["msg"] = deep_clone(msg.payload)
        env["msg_id"] = msg.msg_id
        # 1 for the original message; 2, 3, ... for each duplicated redelivery copy.
        env["msg_deliveries"] = msg.deliveries
        env["msg_sent_at"] = msg.sent_at
    return env


def _eligible_messages(
    compiled: CompiledSpec, state: StateSnapshot, channel_name: str, kind: str
) -> list[tuple[Message, bool]]:
    """Return ``(message, is_reordered)`` pairs eligible for consumption."""
    ch = compiled.channels[channel_name]
    ch_msgs = sorted(
        (m for m in state.inflight if m.channel == channel_name),
        key=lambda m: (m.sent_at, m.msg_id),
    )
    if not ch_msgs:
        return []
    if ch.delivery == "ordered" and not ch.allow_reorder:
        head = ch_msgs[0]
        if head.kind == kind and head.ready_at <= state.clock:
            return [(head, False)]
        return []
    ready = [m for m in ch_msgs if m.ready_at <= state.clock]
    head_id = ready[0].msg_id if ready else -1
    return [(m, m.msg_id != head_id) for m in ready if m.kind == kind]


def _check_state_invariants(
    compiled: CompiledSpec,
    state: StateSnapshot,
    *,
    prev_state: StateSnapshot | None = None,
    step: CandidateStep | None = None,
    ignore_bounds_for_deadlock: bool = True,
) -> ViolationInfo | None:
    """Evaluate all invariants; return the first violation in deterministic order."""
    env = _base_env(state)
    for cinv in compiled.invariants:
        inv = cinv.spec
        if inv.kind == "safety":
            try:
                ok = eval_expr(cinv.expr, env, limits=compiled.eval_limits)
            except ExprError as exc:
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="eval_error",
                    detail=f"Failed evaluating safety invariant {inv.name!r}: {exc}",
                )
            if not is_exact_bool(ok):
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="eval_error",
                    detail=f"Safety invariant {inv.name!r} returned {type(ok).__name__}, not bool",
                )
            if not ok:
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="invariant_failed",
                    detail=f"Safety invariant {inv.name!r} violated: {inv.expr}",
                )

        elif inv.kind == "transition":
            if prev_state is None or step is None or step.kind != "action":
                continue
            if cinv.action_filter is not None and step.action not in cinv.action_filter:
                continue
            prev_dict = deep_clone(prev_state.vars)
            prev_dict["clock"] = prev_state.clock
            trans_env = dict(env)
            trans_env["prev"] = prev_dict
            trans_env["actor"] = step.actor
            trans_env["action"] = step.action
            trans_env["params"] = deep_clone(step.params or {})
            try:
                ok = eval_expr(cinv.expr, trans_env, limits=compiled.eval_limits)
            except ExprError as exc:
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="eval_error",
                    detail=f"Failed evaluating transition invariant {inv.name!r}: {exc}",
                )
            if not is_exact_bool(ok):
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="eval_error",
                    detail=(
                        f"Transition invariant {inv.name!r} returned {type(ok).__name__}, not bool"
                    ),
                )
            if not ok:
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="invariant_failed",
                    detail=(
                        f"Transition invariant {inv.name!r} violated on action "
                        f"{step.action!r}: {inv.expr}"
                    ),
                )

        elif inv.kind == "no_deadlock":
            try:
                applies = eval_expr(cinv.expr, env, limits=compiled.eval_limits)
            except ExprError as exc:
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="eval_error",
                    detail=f"Failed evaluating no_deadlock predicate {inv.name!r}: {exc}",
                )
            if not is_exact_bool(applies):
                return ViolationInfo(
                    invariant=inv.name,
                    kind=inv.kind,
                    severity=inv.severity,
                    reason="eval_error",
                    detail=(
                        f"no_deadlock predicate {inv.name!r} returned "
                        f"{type(applies).__name__}, not bool"
                    ),
                )
            if applies:
                has_progress, guard_err = _has_enabled_progress_action(
                    compiled, state, ignore_bounds=ignore_bounds_for_deadlock
                )
                if guard_err is not None:
                    return guard_err
                if not has_progress:
                    return ViolationInfo(
                        invariant=inv.name,
                        kind=inv.kind,
                        severity=inv.severity,
                        reason="deadlock",
                        detail=(
                            f"Deadlock invariant {inv.name!r} violated: no enabled progress action "
                            f"while ({inv.expr}) holds"
                        ),
                    )
    return None


def _has_enabled_progress_action(
    compiled: CompiledSpec, state: StateSnapshot, *, ignore_bounds: bool
) -> tuple[bool, ViolationInfo | None]:
    for ca in compiled.actions:
        if not ca.spec.progress:
            continue
        for params in ca.param_combos:
            if ca.spec.on_message is not None:
                eligible = _eligible_messages(
                    compiled, state, ca.spec.on_message.channel, ca.spec.on_message.kind
                )
                for msg, _ in eligible:
                    enabled, err = _guard_enabled(compiled, ca, state, params, msg, ignore_bounds)
                    if err is not None:
                        return False, err
                    if enabled:
                        return True, None
            else:
                enabled, err = _guard_enabled(compiled, ca, state, params, None, ignore_bounds)
                if err is not None:
                    return False, err
                if enabled:
                    return True, None
    return False, None


def _guard_enabled(
    compiled: CompiledSpec,
    ca: CompiledAction,
    state: StateSnapshot,
    params: dict[str, ScalarValue],
    msg: Message | None,
    ignore_bounds: bool,
) -> tuple[bool, ViolationInfo | None]:
    env = _action_env(state, params, msg)
    try:
        guard_val = eval_expr(ca.guard, env, limits=compiled.eval_limits)
    except ExprError as exc:
        return False, ViolationInfo(
            invariant=f"guard:{ca.spec.name}",
            kind="safety",
            severity="high",
            reason="eval_error",
            detail=f"Guard error in action {ca.spec.name!r}: {exc}",
        )
    if not is_exact_bool(guard_val):
        return False, ViolationInfo(
            invariant=f"guard:{ca.spec.name}",
            kind="safety",
            severity="high",
            reason="eval_error",
            detail=(
                f"Guard in action {ca.spec.name!r} returned {type(guard_val).__name__}, not bool"
            ),
        )
    if not guard_val:
        return False, None
    if ignore_bounds:
        return True, None
    return (not _would_hit_clock_bound(compiled, ca, state, params, msg)), None


def _would_hit_clock_bound(
    compiled: CompiledSpec,
    ca: CompiledAction,
    state: StateSnapshot,
    params: dict[str, ScalarValue],
    msg: Message | None,
) -> bool:
    env = _action_env(state, params, msg)
    clock = state.clock
    for eff, exprs in zip(ca.spec.effects, ca.effect_exprs, strict=True):
        if isinstance(eff, AdvanceClockEffect):
            try:
                delta = eval_expr(exprs["by"], env, limits=compiled.eval_limits)
            except ExprError:
                return False
            if is_exact_int(delta) and delta >= 0:
                if clock + delta > compiled.spec.limits.max_clock:
                    return True
                clock += delta
                env["clock"] = clock
    return False


def check_initial_invariants(compiled: CompiledSpec) -> ViolationInfo | None:
    """Check safety and deadlock invariants on the initial state."""
    return _check_state_invariants(compiled, initial_state(compiled))


def enumerate_steps(compiled: CompiledSpec, state: StateSnapshot) -> EnumeratedSteps:
    """Enumerate enabled actions and channel faults in canonical deterministic order."""
    steps: list[CandidateStep] = []
    bounds_hit: set[str] = set()
    truncated = False
    limit = compiled.spec.limits.max_transitions_per_state

    def _add(step: CandidateStep) -> bool:
        nonlocal truncated
        if len(steps) >= limit:
            truncated = True
            bounds_hit.add(f"max_transitions_per_state={limit}")
            return False
        steps.append(step)
        return True

    # 1. Actions sorted canonically by name.
    for ca in sorted(compiled.actions, key=lambda item: item.spec.name):
        for params in ca.param_combos:
            if ca.spec.on_message is not None:
                eligible = _eligible_messages(
                    compiled, state, ca.spec.on_message.channel, ca.spec.on_message.kind
                )
                for msg, reordered in eligible:
                    env = _action_env(state, params, msg)
                    try:
                        guard_val = eval_expr(ca.guard, env, limits=compiled.eval_limits)
                    except ExprError as exc:
                        return EnumeratedSteps(
                            steps=tuple(steps),
                            truncated=False,
                            bounds_hit=frozenset(bounds_hit),
                            eval_violation=ViolationInfo(
                                invariant=f"guard:{ca.spec.name}",
                                kind="safety",
                                severity="high",
                                reason="eval_error",
                                detail=f"Guard error in action {ca.spec.name!r}: {exc}",
                            ),
                        )
                    if not is_exact_bool(guard_val):
                        return EnumeratedSteps(
                            steps=tuple(steps),
                            truncated=False,
                            bounds_hit=frozenset(bounds_hit),
                            eval_violation=ViolationInfo(
                                invariant=f"guard:{ca.spec.name}",
                                kind="safety",
                                severity="high",
                                reason="eval_error",
                                detail=(
                                    f"Guard in action {ca.spec.name!r} returned "
                                    f"{type(guard_val).__name__}, not bool"
                                ),
                            ),
                        )
                    if not guard_val:
                        continue
                    if _would_hit_clock_bound(compiled, ca, state, params, msg):
                        bounds_hit.add(f"max_clock={compiled.spec.limits.max_clock}")
                        continue
                    if not _add(
                        CandidateStep(
                            kind="action",
                            action=ca.spec.name,
                            actor=ca.spec.actor,
                            params=dict(params),
                            channel=msg.channel,
                            msg_id=msg.msg_id,
                            msg_kind=msg.kind,
                            msg_payload=deep_clone(msg.payload),
                            reordered=reordered,
                        )
                    ):
                        return EnumeratedSteps(tuple(steps), truncated, frozenset(bounds_hit))
            else:
                env = _action_env(state, params, None)
                try:
                    guard_val = eval_expr(ca.guard, env, limits=compiled.eval_limits)
                except ExprError as exc:
                    return EnumeratedSteps(
                        steps=tuple(steps),
                        truncated=False,
                        bounds_hit=frozenset(bounds_hit),
                        eval_violation=ViolationInfo(
                            invariant=f"guard:{ca.spec.name}",
                            kind="safety",
                            severity="high",
                            reason="eval_error",
                            detail=f"Guard error in action {ca.spec.name!r}: {exc}",
                        ),
                    )
                if not is_exact_bool(guard_val):
                    return EnumeratedSteps(
                        steps=tuple(steps),
                        truncated=False,
                        bounds_hit=frozenset(bounds_hit),
                        eval_violation=ViolationInfo(
                            invariant=f"guard:{ca.spec.name}",
                            kind="safety",
                            severity="high",
                            reason="eval_error",
                            detail=(
                                f"Guard in action {ca.spec.name!r} returned "
                                f"{type(guard_val).__name__}, not bool"
                            ),
                        ),
                    )
                if not guard_val:
                    continue
                if _would_hit_clock_bound(compiled, ca, state, params, None):
                    bounds_hit.add(f"max_clock={compiled.spec.limits.max_clock}")
                    continue
                if not _add(
                    CandidateStep(
                        kind="action",
                        action=ca.spec.name,
                        actor=ca.spec.actor,
                        params=dict(params),
                    )
                ):
                    return EnumeratedSteps(tuple(steps), truncated, frozenset(bounds_hit))

    # 2. First-class channel fault transitions.
    spawn_map = dict(state.spawn_counts)
    ch_counts: dict[str, int] = {}
    for m in state.inflight:
        ch_counts[m.channel] = ch_counts.get(m.channel, 0) + 1

    for msg in sorted(state.inflight, key=lambda m: (m.channel, m.msg_id)):
        ch = compiled.channels[msg.channel]
        if ch.allow_drop and not _add(
            CandidateStep(
                kind="fault_drop",
                channel=msg.channel,
                msg_id=msg.msg_id,
                msg_kind=msg.kind,
                msg_payload=deep_clone(msg.payload),
            )
        ):
            return EnumeratedSteps(tuple(steps), truncated, frozenset(bounds_hit))
        if ch.allow_duplicate:
            if spawn_map.get(msg.root_id, 0) >= ch.max_redeliveries:
                bounds_hit.add(f"channel.{ch.name}.max_redeliveries={ch.max_redeliveries}")
            elif len(state.inflight) >= compiled.spec.limits.max_inflight_total:
                bounds_hit.add(f"max_inflight_total={compiled.spec.limits.max_inflight_total}")
                truncated = True
            elif ch_counts[msg.channel] >= ch.max_inflight:
                bounds_hit.add(f"channel.{ch.name}.max_inflight={ch.max_inflight}")
                truncated = True
            elif not _add(
                CandidateStep(
                    kind="fault_duplicate",
                    channel=msg.channel,
                    msg_id=msg.msg_id,
                    msg_kind=msg.kind,
                    msg_payload=deep_clone(msg.payload),
                )
            ):
                return EnumeratedSteps(tuple(steps), truncated, frozenset(bounds_hit))
        if ch.max_delay > 0:
            used_delay = msg.ready_at - msg.sent_at
            if used_delay < ch.max_delay:
                if msg.ready_at + 1 > compiled.spec.limits.max_clock:
                    bounds_hit.add(f"max_clock={compiled.spec.limits.max_clock}")
                elif not _add(
                    CandidateStep(
                        kind="fault_delay",
                        channel=msg.channel,
                        msg_id=msg.msg_id,
                        msg_kind=msg.kind,
                        msg_payload=deep_clone(msg.payload),
                        delay_by=1,
                    )
                ):
                    return EnumeratedSteps(tuple(steps), truncated, frozenset(bounds_hit))
            else:
                bounds_hit.add(f"channel.{ch.name}.max_delay={ch.max_delay}")

    return EnumeratedSteps(tuple(steps), truncated, frozenset(bounds_hit))


def apply_step(
    compiled: CompiledSpec,
    state: StateSnapshot,
    step: CandidateStep,
    *,
    step_index: int,
) -> StepOutcome:
    """Apply one validated ``CandidateStep`` to ``state`` and check invariants."""
    bounds_hit: set[str] = set()
    truncated_by_bound = False
    clock_before = state.clock
    new_vars = deep_clone(state.vars)
    new_clock = state.clock
    inflight_list = list(state.inflight)
    next_msg_id = state.next_msg_id
    spawn_map = dict(state.spawn_counts)
    violation: ViolationInfo | None = None
    note = ""
    resolved_channel = step.channel
    resolved_msg_kind = step.msg_kind
    resolved_msg_payload = deep_clone(step.msg_payload) if step.msg_payload is not None else None

    def _rollback() -> None:
        nonlocal new_vars, new_clock, inflight_list, next_msg_id, spawn_map, truncated_by_bound
        new_vars = deep_clone(state.vars)
        new_clock = state.clock
        inflight_list = list(state.inflight)
        next_msg_id = state.next_msg_id
        spawn_map = dict(state.spawn_counts)
        truncated_by_bound = False

    def _find_msg_index(msg_id: int | None) -> int:
        if msg_id is None:
            raise ReplayError("Message step missing msg_id")
        for idx, m in enumerate(inflight_list):
            if m.msg_id == msg_id:
                return idx
        raise ReplayError(f"Message id {msg_id} not found in inflight queue")

    if step.kind == "fault_drop":
        idx = _find_msg_index(step.msg_id)
        dropped = inflight_list.pop(idx)
        resolved_channel = dropped.channel
        resolved_msg_kind = dropped.kind
        resolved_msg_payload = deep_clone(dropped.payload)
        note = f"dropped msg#{dropped.msg_id} ({dropped.kind}) on {dropped.channel}"

    elif step.kind == "fault_duplicate":
        idx = _find_msg_index(step.msg_id)
        orig = inflight_list[idx]
        resolved_channel = orig.channel
        resolved_msg_kind = orig.kind
        resolved_msg_payload = deep_clone(orig.payload)
        ch = compiled.channels[orig.channel]
        if not ch.allow_duplicate:
            raise ReplayError(f"Channel {ch.name!r} does not allow duplicates")
        if len(inflight_list) >= compiled.spec.limits.max_inflight_total:
            raise ReplayError("max_inflight_total reached")
        ch_count = sum(1 for m in inflight_list if m.channel == orig.channel)
        if ch_count >= ch.max_inflight:
            raise ReplayError(f"channel {ch.name!r} max_inflight reached")
        used = spawn_map.get(orig.root_id, 0)
        if used >= ch.max_redeliveries:
            raise ReplayError(f"channel {ch.name!r} max_redeliveries reached")
        dup = Message(
            msg_id=next_msg_id,
            root_id=orig.root_id,
            channel=orig.channel,
            kind=orig.kind,
            payload=deep_clone(orig.payload),
            sent_at=orig.sent_at,
            ready_at=orig.ready_at,
            deliveries=used + 2,
        )
        next_msg_id += 1
        spawn_map[orig.root_id] = used + 1
        inflight_list.append(dup)
        note = f"duplicated msg#{orig.msg_id} -> msg#{dup.msg_id} on {orig.channel}"

    elif step.kind == "fault_delay":
        idx = _find_msg_index(step.msg_id)
        orig = inflight_list[idx]
        resolved_channel = orig.channel
        resolved_msg_kind = orig.kind
        resolved_msg_payload = deep_clone(orig.payload)
        ch = compiled.channels[orig.channel]
        delta = step.delay_by if step.delay_by is not None else 1
        if not is_exact_int(delta) or delta <= 0:
            raise ReplayError(f"fault_delay requires positive integer delay, got {delta!r}")
        if (orig.ready_at + delta) - orig.sent_at > ch.max_delay:
            raise ReplayError(f"Delay exceeds channel {ch.name!r} max_delay={ch.max_delay}")
        if orig.ready_at + delta > compiled.spec.limits.max_clock:
            raise ReplayError("Delay exceeds max_clock")
        inflight_list[idx] = Message(
            msg_id=orig.msg_id,
            root_id=orig.root_id,
            channel=orig.channel,
            kind=orig.kind,
            payload=deep_clone(orig.payload),
            sent_at=orig.sent_at,
            ready_at=orig.ready_at + delta,
            deliveries=orig.deliveries,
        )
        note = f"delayed msg#{orig.msg_id} by +{delta} on {orig.channel}"

    elif step.kind == "action":
        if step.action is None or step.action not in compiled.action_map:
            raise ReplayError(f"Unknown action: {step.action!r}")
        ca = compiled.action_map[step.action]
        params = dict(step.params or {})
        consumed_msg: Message | None = None
        if ca.spec.on_message is not None:
            idx = _find_msg_index(step.msg_id)
            consumed_msg = inflight_list.pop(idx)
            resolved_channel = consumed_msg.channel
            resolved_msg_kind = consumed_msg.kind
            resolved_msg_payload = deep_clone(consumed_msg.payload)
            if (
                consumed_msg.channel != ca.spec.on_message.channel
                or consumed_msg.kind != ca.spec.on_message.kind
            ):
                raise ReplayError(
                    f"Action {ca.spec.name!r} expects ({ca.spec.on_message.channel}, "
                    f"{ca.spec.on_message.kind}), got ({consumed_msg.channel}, {consumed_msg.kind})"
                )
            if consumed_msg.ready_at > state.clock:
                raise ReplayError(
                    f"Message msg#{consumed_msg.msg_id} not ready at clock={state.clock}"
                )

        env = _action_env(state, params, consumed_msg)
        # Re-check guard strictly at apply time.
        try:
            guard_ok = eval_expr(ca.guard, env, limits=compiled.eval_limits)
        except ExprError as exc:
            violation = ViolationInfo(
                invariant=f"guard:{ca.spec.name}",
                kind="safety",
                severity="high",
                reason="eval_error",
                detail=f"Guard error in action {ca.spec.name!r}: {exc}",
            )
            guard_ok = False
        if violation is None and (not is_exact_bool(guard_ok) or not guard_ok):
            raise ReplayError(f"Action {ca.spec.name!r} guard is not satisfied")

        if violation is None:
            for eff, exprs, send_exprs in zip(
                ca.spec.effects, ca.effect_exprs, ca.send_payload_exprs, strict=True
            ):
                try:
                    if isinstance(eff, SetEffect):
                        val = eval_expr(exprs["value"], env, limits=compiled.eval_limits)
                        validate_runtime_value(eff.var, compiled.spec.state[eff.var], val)
                        new_vars[eff.var] = val
                        env[eff.var] = val

                    elif isinstance(eff, SetKeyEffect):
                        key = eval_expr(exprs["key"], env, limits=compiled.eval_limits)
                        if type(key) is not str:
                            raise ExprError(f"set_key requires str key, got {type(key).__name__}")
                        val = eval_expr(exprs["value"], env, limits=compiled.eval_limits)
                        updated = dict(new_vars[eff.var])
                        updated[key] = val
                        if len(updated) > compiled.eval_limits.max_collection_len:
                            bounds_hit.add(
                                f"max_collection_len={compiled.eval_limits.max_collection_len}"
                            )
                            raise ExprError(
                                f"Mapping {eff.var!r} exceeds max_collection_len "
                                f"{compiled.eval_limits.max_collection_len}"
                            )
                        validate_runtime_value(eff.var, compiled.spec.state[eff.var], updated)
                        new_vars[eff.var] = updated
                        env[eff.var] = updated

                    elif isinstance(eff, DelKeyEffect):
                        key = eval_expr(exprs["key"], env, limits=compiled.eval_limits)
                        if type(key) is not str:
                            raise ExprError(f"del_key requires str key, got {type(key).__name__}")
                        updated = dict(new_vars[eff.var])
                        updated.pop(key, None)
                        validate_runtime_value(eff.var, compiled.spec.state[eff.var], updated)
                        new_vars[eff.var] = updated
                        env[eff.var] = updated

                    elif isinstance(eff, AppendEffect):
                        val = eval_expr(exprs["value"], env, limits=compiled.eval_limits)
                        lst = list(new_vars[eff.var])
                        if not eff.unique or not any(strict_eq(val, x) for x in lst):
                            lst.append(val)
                        if len(lst) > compiled.eval_limits.max_collection_len:
                            bounds_hit.add(
                                f"max_collection_len={compiled.eval_limits.max_collection_len}"
                            )
                            raise ExprError(
                                f"List {eff.var!r} exceeds max_collection_len "
                                f"{compiled.eval_limits.max_collection_len}"
                            )
                        validate_runtime_value(eff.var, compiled.spec.state[eff.var], lst)
                        new_vars[eff.var] = lst
                        env[eff.var] = lst

                    elif isinstance(eff, RemoveEffect):
                        val = eval_expr(exprs["value"], env, limits=compiled.eval_limits)
                        lst = [x for x in new_vars[eff.var] if not strict_eq(x, val)]
                        validate_runtime_value(eff.var, compiled.spec.state[eff.var], lst)
                        new_vars[eff.var] = lst
                        env[eff.var] = lst

                    elif isinstance(eff, AdvanceClockEffect):
                        delta = eval_expr(exprs["by"], env, limits=compiled.eval_limits)
                        if not is_exact_int(delta) or delta < 0:
                            raise ExprError(
                                f"advance_clock requires non-negative int, got {delta!r}"
                            )
                        if new_clock + delta > compiled.spec.limits.max_clock:
                            bounds_hit.add(f"max_clock={compiled.spec.limits.max_clock}")
                            raise ReplayError("advance_clock exceeded max_clock")
                        new_clock += delta
                        env["clock"] = new_clock

                    elif isinstance(eff, SendEffect):
                        ch = compiled.channels[eff.channel]
                        delay = eval_expr(exprs["delay"], env, limits=compiled.eval_limits)
                        if not is_exact_int(delay) or delay < 0:
                            raise ExprError(f"send delay requires non-negative int, got {delay!r}")
                        ch_count = sum(1 for m in inflight_list if m.channel == eff.channel)
                        if len(inflight_list) >= compiled.spec.limits.max_inflight_total:
                            bounds_hit.add(
                                f"max_inflight_total={compiled.spec.limits.max_inflight_total}"
                            )
                            truncated_by_bound = True
                            continue
                        if ch_count >= ch.max_inflight:
                            bounds_hit.add(f"channel.{ch.name}.max_inflight={ch.max_inflight}")
                            truncated_by_bound = True
                            continue
                        if new_clock + delay > compiled.spec.limits.max_clock:
                            bounds_hit.add(f"max_clock={compiled.spec.limits.max_clock}")
                            truncated_by_bound = True
                            continue
                        payload = {
                            k: eval_expr(pe, env, limits=compiled.eval_limits)
                            for k, pe in send_exprs.items()
                        }
                        sent = Message(
                            msg_id=next_msg_id,
                            root_id=next_msg_id,
                            channel=eff.channel,
                            kind=eff.kind,
                            payload=payload,
                            sent_at=new_clock,
                            ready_at=new_clock + delay,
                        )
                        next_msg_id += 1
                        inflight_list.append(sent)
                except ValueError as exc:
                    if isinstance(exc, ReplayError):
                        raise
                    reason: ViolationReason = (
                        "eval_error" if isinstance(exc, ExprError) else "domain_violation"
                    )
                    inv_label = (
                        f"effect:{ca.spec.name}"
                        if reason == "eval_error"
                        else f"domain:{getattr(eff, 'var', ca.spec.name)}"
                    )
                    violation = ViolationInfo(
                        invariant=inv_label,
                        kind="safety",
                        severity="high",
                        reason=reason,
                        detail=str(exc),
                    )
                    # Roll back partial effect mutations so state_after stays atomic.
                    _rollback()
                    break

            if violation is None:
                try:
                    new_vars = deep_clone(new_vars)
                except ExprError as exc:
                    violation = ViolationInfo(
                        invariant=f"effect:{ca.spec.name}",
                        kind="safety",
                        severity="high",
                        reason="eval_error",
                        detail=str(exc),
                    )
                    _rollback()

        if consumed_msg is not None:
            note = (
                f"consumed msg#{consumed_msg.msg_id} ({consumed_msg.kind}) "
                f"on {consumed_msg.channel}" + (" [reordered]" if step.reordered else "")
            )
    else:
        raise ReplayError(f"Unknown step kind: {step.kind!r}")

    inflight_tuple = tuple(sorted(inflight_list, key=lambda m: m.msg_id))
    next_state = StateSnapshot(
        vars=new_vars,
        clock=new_clock,
        inflight=inflight_tuple,
        next_msg_id=next_msg_id,
        spawn_counts=_prune_spawn_counts(inflight_tuple, spawn_map),
    )

    if violation is None:
        violation = _check_state_invariants(compiled, next_state, prev_state=state, step=step)

    try:
        state_hash_after = state_hash(compiled, next_state)
        state_after_snapshot = deep_clone(next_state.vars)
    except ExprError as exc:
        owner = f"effect:{step.action}" if step.kind == "action" and step.action else step.kind
        violation = ViolationInfo(
            invariant=owner,
            kind="safety",
            severity="high",
            reason="eval_error",
            detail=str(exc),
        )
        next_state = state
        new_clock = state.clock
        truncated_by_bound = False
        state_hash_after = state_hash(compiled, state)
        state_after_snapshot = deep_clone(state.vars)

    trace_step = TraceStep(
        index=step_index,
        kind=step.kind,
        action=step.action,
        actor=step.actor,
        params=dict(step.params or {}),
        channel=resolved_channel,
        msg_id=step.msg_id,
        msg_kind=resolved_msg_kind,
        msg_payload=resolved_msg_payload,
        delay_by=step.delay_by,
        clock_before=clock_before,
        clock_after=new_clock,
        reordered=step.reordered,
        state_hash_after=state_hash_after,
        state_after=state_after_snapshot,
        note=note,
    )
    return StepOutcome(
        next_state=next_state,
        trace_step=trace_step,
        violation=violation,
        bounds_hit=frozenset(bounds_hit),
        truncated_by_bound=truncated_by_bound,
    )


def build_trace(compiled: CompiledSpec, init: StateSnapshot, trace_steps: list[TraceStep]) -> Trace:
    return Trace(
        spec_name=compiled.spec.name,
        initial_state_hash=state_hash(compiled, init),
        initial_state=deep_clone(init.vars),
        steps=tuple(trace_steps),
    )


def verify_trace_strict(
    compiled: CompiledSpec,
    trace: Trace,
    *,
    expected_invariant: str | None = None,
) -> ViolationInfo | None:
    """Strictly replay a recorded trace, verifying every hash and target violation."""
    if trace.spec_name != compiled.spec.name:
        raise ReplayError(
            f"Trace spec_name {trace.spec_name!r} != compiled spec {compiled.spec.name!r}"
        )
    state = initial_state(compiled)
    init_hash = state_hash(compiled, state)
    if init_hash != trace.initial_state_hash:
        raise ReplayError(
            f"Initial state hash mismatch: got {init_hash}, expected {trace.initial_state_hash}"
        )
    if not trace.steps:
        vio = check_initial_invariants(compiled)
        if expected_invariant is not None and (vio is None or vio.invariant != expected_invariant):
            raise ReplayError(
                f"Expected violation of {expected_invariant!r} at initial state, got {vio}"
            )
        return vio

    last_vio: ViolationInfo | None = None
    for expected_idx, rec in enumerate(trace.steps):
        if rec.index != expected_idx:
            raise ReplayError(f"Non-sequential trace step index: {rec.index} != {expected_idx}")
        cand = CandidateStep(
            kind=rec.kind,
            action=rec.action,
            actor=rec.actor,
            params=dict(rec.params),
            channel=rec.channel,
            msg_id=rec.msg_id,
            msg_kind=rec.msg_kind,
            msg_payload=deep_clone(rec.msg_payload) if rec.msg_payload is not None else None,
            delay_by=rec.delay_by,
            reordered=rec.reordered,
        )
        outcome = apply_step(compiled, state, cand, step_index=expected_idx)
        if outcome.trace_step.state_hash_after != rec.state_hash_after:
            raise ReplayError(
                f"State hash mismatch at step {expected_idx}: "
                f"got {outcome.trace_step.state_hash_after}, expected {rec.state_hash_after}"
            )
        if outcome.trace_step.clock_after != rec.clock_after:
            raise ReplayError(f"Clock mismatch at step {expected_idx}")
        state = outcome.next_state
        last_vio = outcome.violation

    if expected_invariant is not None and (
        last_vio is None or last_vio.invariant != expected_invariant
    ):
        raise ReplayError(
            f"Trace did not violate expected invariant {expected_invariant!r}; got {last_vio}"
        )
    return last_vio


@dataclass(frozen=True, slots=True)
class StepDirective:
    """ID-independent step descriptor used by the trace shrinker."""

    kind: StepKind
    action: str | None = None
    actor: str | None = None
    params: tuple[tuple[str, ScalarValue], ...] = ()
    channel: str | None = None
    msg_kind: str | None = None
    msg_payload: dict[str, Any] | None = None
    msg_occurrence: int = 0
    delay_by: int | None = None


def trace_to_directives(compiled: CompiledSpec, trace: Trace) -> list[StepDirective]:
    """Convert a concrete Trace into shrinkable StepDirectives preserving message matches."""
    state = initial_state(compiled)
    directives: list[StepDirective] = []
    for rec in trace.steps:
        occ = 0
        if rec.msg_id is not None and rec.channel is not None and rec.msg_kind is not None:
            pool = _matching_pool(compiled, state, rec.kind, rec.action, rec.channel, rec.msg_kind)
            same_payload = [m for m in pool if strict_eq(m.payload, rec.msg_payload)]
            for i, m in enumerate(same_payload):
                if m.msg_id == rec.msg_id:
                    occ = i
                    break
        directives.append(
            StepDirective(
                kind=rec.kind,
                action=rec.action,
                actor=rec.actor,
                params=tuple(sorted(rec.params.items())),
                channel=rec.channel,
                msg_kind=rec.msg_kind,
                msg_payload=deep_clone(rec.msg_payload) if rec.msg_payload is not None else None,
                msg_occurrence=occ,
                delay_by=rec.delay_by,
            )
        )
        cand = CandidateStep(
            kind=rec.kind,
            action=rec.action,
            actor=rec.actor,
            params=dict(rec.params),
            channel=rec.channel,
            msg_id=rec.msg_id,
            msg_kind=rec.msg_kind,
            msg_payload=deep_clone(rec.msg_payload) if rec.msg_payload is not None else None,
            delay_by=rec.delay_by,
            reordered=rec.reordered,
        )
        state = apply_step(compiled, state, cand, step_index=rec.index).next_state
    return directives


def _matching_pool(
    compiled: CompiledSpec,
    state: StateSnapshot,
    kind: StepKind,
    action: str | None,
    channel: str,
    msg_kind: str,
) -> list[Message]:
    if kind == "action" and action is not None:
        return [m for m, _ in _eligible_messages(compiled, state, channel, msg_kind)]
    return sorted(
        (m for m in state.inflight if m.channel == channel and m.kind == msg_kind),
        key=lambda m: m.msg_id,
    )


def replay_directives(
    compiled: CompiledSpec,
    directives: list[StepDirective],
) -> tuple[Trace, ViolationInfo | None] | None:
    """Replay StepDirectives from initial state; return None if any step is infeasible."""
    init = initial_state(compiled)
    state = init
    trace_steps: list[TraceStep] = []
    last_vio: ViolationInfo | None = None

    for idx, d in enumerate(directives):
        msg_id: int | None = None
        reordered = False
        if d.kind != "action" or (
            d.action is not None
            and d.action in compiled.action_map
            and compiled.action_map[d.action].spec.on_message is not None
        ):
            if d.channel is None or d.msg_kind is None:
                return None
            pool = _matching_pool(compiled, state, d.kind, d.action, d.channel, d.msg_kind)
            same_payload = [m for m in pool if strict_eq(m.payload, d.msg_payload)]
            if not same_payload:
                return None
            chosen = (
                same_payload[d.msg_occurrence]
                if d.msg_occurrence < len(same_payload)
                else same_payload[0]
            )
            msg_id = chosen.msg_id
            if d.kind == "action":
                eligible = _eligible_messages(compiled, state, d.channel, d.msg_kind)
                for m, is_reord in eligible:
                    if m.msg_id == msg_id:
                        reordered = is_reord
                        break

        cand = CandidateStep(
            kind=d.kind,
            action=d.action,
            actor=d.actor,
            params=dict(d.params),
            channel=d.channel,
            msg_id=msg_id,
            msg_kind=d.msg_kind,
            msg_payload=deep_clone(d.msg_payload) if d.msg_payload is not None else None,
            delay_by=d.delay_by,
            reordered=reordered,
        )
        try:
            outcome = apply_step(compiled, state, cand, step_index=idx)
        except ReplayError:
            return None
        trace_steps.append(outcome.trace_step)
        state = outcome.next_state
        last_vio = outcome.violation
        if last_vio is not None:
            # Stop immediately at the first violation so returned trace is minimal prefix.
            break

    return build_trace(compiled, init, trace_steps), last_vio
