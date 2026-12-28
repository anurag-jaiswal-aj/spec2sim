"""Bounded model checking and novelty-guided adversarial search."""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from spec2sim.engine import (
    CandidateStep,
    CompiledSpec,
    StateSnapshot,
    Trace,
    TraceStep,
    ViolationInfo,
    apply_step,
    build_trace,
    canonical_key,
    check_initial_invariants,
    compile_spec,
    enumerate_steps,
    initial_state,
)
from spec2sim.ir import SimSpec
from spec2sim.shrink import ShrinkStats, shrink_trace

SearchStrategy = Literal["bfs", "novelty", "hybrid"]
SearchStatus = Literal["violated", "exhausted", "limit_reached", "timeout"]


class SearchHint(BaseModel):
    """Optional external priority hint (e.g., from an LLM hypothesis proposer)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_actions: tuple[str, ...] = ()
    target_actors: tuple[str, ...] = ()
    prefer_faults: bool = False
    prefer_reorder: bool = False
    weight: float = Field(default=3.0, ge=0.1, le=20.0)
    rationale: str = Field(default="", max_length=300)


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: SearchStrategy = "hybrid"
    max_states: int = Field(default=20_000, ge=1, le=500_000)
    max_depth: int = Field(default=25, ge=0, le=200)
    timeout_s: float = Field(default=10.0, gt=0.0, le=300.0)
    seed: int = 0
    bfs_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    novelty_runs: int = Field(default=300, ge=1, le=10_000)
    shrink: bool = True
    max_shrink_attempts: int = Field(default=250, ge=0, le=5000)
    hints: tuple[SearchHint, ...] = ()


class CoverageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    actions_hit: tuple[str, ...]
    actions_unhit: tuple[str, ...]
    faults_exercised: tuple[str, ...]
    reorders_exercised: int
    invariants_checked: tuple[str, ...]


class ViolationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    info: ViolationInfo
    raw_trace: Trace
    minimized_trace: Trace
    shrink_stats: ShrinkStats | None = None


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spec_name: str
    status: SearchStatus
    bounded: bool = True
    strategy: SearchStrategy
    seed: int
    states_explored: int
    transitions_evaluated: int
    max_depth_reached: int
    elapsed_ms: float
    limits_hit: tuple[str, ...]
    violation: ViolationRecord | None = None
    coverage: CoverageSummary


@dataclass(slots=True)
class _Node:
    state: StateSnapshot
    steps: list[TraceStep]
    depth: int


class _SearchState:
    def __init__(self, compiled: CompiledSpec, config: SearchConfig) -> None:
        self.compiled = compiled
        self.config = config
        self.deadline = time.monotonic() + config.timeout_s
        self.start = time.monotonic()
        self.visited: set[str] = set()
        self.states_explored = 0
        self.transitions_evaluated = 0
        self.max_depth_reached = 0
        self.limits_hit: set[str] = set()
        self.actions_hit: set[str] = set()
        self.faults_exercised: set[str] = set()
        self.reorders_exercised = 0
        self.seen_features: dict[tuple[object, ...], int] = {}
        self.truncated_any = False

    def timed_out(self) -> bool:
        if time.monotonic() >= self.deadline:
            self.limits_hit.add(f"timeout_s={self.config.timeout_s}")
            return True
        return False

    def record_step(self, step: CandidateStep) -> None:
        self.transitions_evaluated += 1
        if step.kind == "action" and step.action is not None:
            self.actions_hit.add(step.action)
            if step.reordered:
                self.reorders_exercised += 1
        elif step.kind.startswith("fault_"):
            self.faults_exercised.add(step.kind)

    def make_coverage(self) -> CoverageSummary:
        all_actions = {a.spec.name for a in self.compiled.actions}
        return CoverageSummary(
            actions_hit=tuple(sorted(self.actions_hit)),
            actions_unhit=tuple(sorted(all_actions - self.actions_hit)),
            faults_exercised=tuple(sorted(self.faults_exercised)),
            reorders_exercised=self.reorders_exercised,
            invariants_checked=tuple(inv.spec.name for inv in self.compiled.invariants),
        )

    def make_violation(
        self, init: StateSnapshot, trace_steps: list[TraceStep], info: ViolationInfo
    ) -> ViolationRecord:
        raw = build_trace(self.compiled, init, trace_steps)
        if self.config.shrink and len(raw.steps) > 0:
            minimized, stats = shrink_trace(
                self.compiled,
                raw,
                info.invariant,
                max_attempts=self.config.max_shrink_attempts,
            )
            return ViolationRecord(
                info=info,
                raw_trace=raw,
                minimized_trace=minimized,
                shrink_stats=stats,
            )
        return ViolationRecord(info=info, raw_trace=raw, minimized_trace=raw, shrink_stats=None)

    def build_result(
        self,
        status: SearchStatus,
        violation: ViolationRecord | None = None,
    ) -> SearchResult:
        elapsed_ms = round((time.monotonic() - self.start) * 1000.0, 3)
        return SearchResult(
            spec_name=self.compiled.spec.name,
            status=status,
            bounded=True,
            strategy=self.config.strategy,
            seed=self.config.seed,
            states_explored=self.states_explored,
            transitions_evaluated=self.transitions_evaluated,
            max_depth_reached=self.max_depth_reached,
            elapsed_ms=elapsed_ms,
            limits_hit=tuple(sorted(self.limits_hit)),
            violation=violation,
            coverage=self.make_coverage(),
        )


def _step_weight(
    compiled: CompiledSpec,
    tracker: _SearchState,
    step: CandidateStep,
    hints: tuple[SearchHint, ...],
) -> float:
    weight = 1.0
    if step.kind.startswith("fault_"):
        weight += 2.0
    if step.reordered:
        weight += 2.5
    if step.actor is not None and step.actor in compiled.actors_adversarial:
        weight += 2.0

    # Novelty bonus: favor rarely visited (kind, action, channel) triples.
    feat = (step.kind, step.action, step.channel, step.reordered)
    seen_cnt = tracker.seen_features.get(feat, 0)
    weight += 3.0 / (1.0 + seen_cnt)

    for h in hints:
        matched = False
        if step.action is not None and step.action in h.target_actions:
            matched = True
        if step.actor is not None and step.actor in h.target_actors:
            matched = True
        if h.prefer_faults and step.kind.startswith("fault_"):
            matched = True
        if h.prefer_reorder and step.reordered:
            matched = True
        if matched:
            weight *= h.weight
    return max(0.05, weight)


def _run_bfs(
    compiled: CompiledSpec,
    init: StateSnapshot,
    tracker: _SearchState,
    *,
    state_budget: int,
) -> tuple[SearchStatus, ViolationRecord | None, list[_Node]]:
    queue: deque[_Node] = deque([_Node(state=init, steps=[], depth=0)])
    tracker.visited.add(canonical_key(compiled, init))
    tracker.states_explored = 1

    while queue:
        if tracker.timed_out():
            return "timeout", None, list(queue)
        if tracker.states_explored >= state_budget:
            tracker.limits_hit.add(f"max_states={tracker.config.max_states}")
            return "limit_reached", None, list(queue)

        node = queue.popleft()
        if node.depth >= tracker.config.max_depth:
            tracker.limits_hit.add(f"max_depth={tracker.config.max_depth}")
            tracker.truncated_any = True
            continue

        enum = enumerate_steps(compiled, node.state)
        tracker.limits_hit.update(enum.bounds_hit)
        if enum.truncated:
            tracker.truncated_any = True
        if enum.eval_violation is not None:
            return (
                "violated",
                tracker.make_violation(init, node.steps, enum.eval_violation),
                [],
            )

        for cand in enum.steps:
            if tracker.timed_out():
                return "timeout", None, list(queue)
            tracker.record_step(cand)
            outcome = apply_step(compiled, node.state, cand, step_index=node.depth)
            tracker.limits_hit.update(outcome.bounds_hit)
            if outcome.truncated_by_bound:
                tracker.truncated_any = True
            next_steps = [*node.steps, outcome.trace_step]
            next_depth = node.depth + 1
            if next_depth > tracker.max_depth_reached:
                tracker.max_depth_reached = next_depth

            if outcome.violation is not None:
                return (
                    "violated",
                    tracker.make_violation(init, next_steps, outcome.violation),
                    [],
                )

            key = canonical_key(compiled, outcome.next_state)
            if key in tracker.visited:
                continue
            tracker.visited.add(key)
            tracker.states_explored += 1
            feat = (cand.kind, cand.action, cand.channel, cand.reordered)
            tracker.seen_features[feat] = tracker.seen_features.get(feat, 0) + 1
            queue.append(_Node(state=outcome.next_state, steps=next_steps, depth=next_depth))
            if tracker.states_explored >= state_budget:
                tracker.limits_hit.add(f"max_states={tracker.config.max_states}")
                return "limit_reached", None, list(queue)

    if tracker.truncated_any:
        return "limit_reached", None, []
    return "exhausted", None, []


def _run_novelty(
    compiled: CompiledSpec,
    init: StateSnapshot,
    tracker: _SearchState,
    *,
    frontier: list[_Node],
) -> tuple[SearchStatus, ViolationRecord | None]:
    rng = random.Random(tracker.config.seed)
    roots = frontier if frontier else [_Node(state=init, steps=[], depth=0)]
    if not tracker.visited:
        tracker.visited.add(canonical_key(compiled, init))
        tracker.states_explored = max(tracker.states_explored, 1)

    for _ in range(tracker.config.novelty_runs):
        if tracker.timed_out():
            return "timeout", None
        if tracker.states_explored >= tracker.config.max_states:
            tracker.limits_hit.add(f"max_states={tracker.config.max_states}")
            return "limit_reached", None

        # Mix starting from initial state (30%) and sampled frontier nodes (70%).
        start_node = (
            _Node(state=init, steps=[], depth=0)
            if (not frontier or rng.random() < 0.3)
            else rng.choice(roots)
        )
        curr_state = start_node.state
        curr_steps = list(start_node.steps)
        curr_depth = start_node.depth

        while curr_depth < tracker.config.max_depth:
            if tracker.timed_out():
                return "timeout", None
            enum = enumerate_steps(compiled, curr_state)
            tracker.limits_hit.update(enum.bounds_hit)
            if enum.truncated:
                tracker.truncated_any = True
            if enum.eval_violation is not None:
                return (
                    "violated",
                    tracker.make_violation(init, curr_steps, enum.eval_violation),
                )
            if not enum.steps:
                break

            weights = [
                _step_weight(compiled, tracker, cand, tracker.config.hints) for cand in enum.steps
            ]
            cand = rng.choices(enum.steps, weights=weights, k=1)[0]
            tracker.record_step(cand)
            outcome = apply_step(compiled, curr_state, cand, step_index=curr_depth)
            tracker.limits_hit.update(outcome.bounds_hit)
            curr_steps.append(outcome.trace_step)
            curr_depth += 1
            if curr_depth > tracker.max_depth_reached:
                tracker.max_depth_reached = curr_depth

            if outcome.violation is not None:
                return (
                    "violated",
                    tracker.make_violation(init, curr_steps, outcome.violation),
                )

            feat = (cand.kind, cand.action, cand.channel, cand.reordered)
            tracker.seen_features[feat] = tracker.seen_features.get(feat, 0) + 1
            key = canonical_key(compiled, outcome.next_state)
            if key not in tracker.visited:
                tracker.visited.add(key)
                tracker.states_explored += 1
                if tracker.states_explored >= tracker.config.max_states:
                    tracker.limits_hit.add(f"max_states={tracker.config.max_states}")
                    return "limit_reached", None
            curr_state = outcome.next_state

        if curr_depth >= tracker.config.max_depth:
            tracker.limits_hit.add(f"max_depth={tracker.config.max_depth}")

    tracker.limits_hit.add(f"novelty_runs={tracker.config.novelty_runs}")
    return "limit_reached", None


def verify_spec(
    spec: SimSpec,
    config: SearchConfig | None = None,
) -> SearchResult:
    """Verify a SimSpec using bounded model checking and/or adversarial search."""
    eff_cfg = config or SearchConfig()
    compiled = compile_spec(spec)
    init = initial_state(compiled)
    tracker = _SearchState(compiled, eff_cfg)

    # Check initial state invariants before exploring transitions.
    init_vio = check_initial_invariants(compiled)
    if init_vio is not None:
        tracker.states_explored = 1
        rec = tracker.make_violation(init, [], init_vio)
        return tracker.build_result("violated", rec)

    if eff_cfg.max_depth == 0:
        tracker.states_explored = 1
        tracker.limits_hit.add("max_depth=0")
        return tracker.build_result("limit_reached")

    if eff_cfg.strategy == "bfs":
        status, vio, _ = _run_bfs(compiled, init, tracker, state_budget=eff_cfg.max_states)
        return tracker.build_result(status, vio)

    if eff_cfg.strategy == "novelty":
        status, vio = _run_novelty(compiled, init, tracker, frontier=[])
        return tracker.build_result(status, vio)

    # Hybrid: bounded BFS first for exact shallow witnesses, then novelty fuzzing from frontier.
    bfs_budget = max(1, int(eff_cfg.max_states * eff_cfg.bfs_fraction))
    status, vio, frontier = _run_bfs(compiled, init, tracker, state_budget=bfs_budget)
    if status in ("violated", "exhausted", "timeout"):
        return tracker.build_result(status, vio)

    # Remove premature max_states marker if we still have novelty budget remaining.
    tracker.limits_hit.discard(f"max_states={eff_cfg.max_states}")
    status, vio = _run_novelty(compiled, init, tracker, frontier=frontier)
    return tracker.build_result(status, vio)
