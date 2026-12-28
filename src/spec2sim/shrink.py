"""Sound delta-debugging trace minimizer preserving the target invariant violation."""

from __future__ import annotations

from dataclasses import replace

from pydantic import BaseModel, ConfigDict

from spec2sim.engine import (
    CompiledSpec,
    StepDirective,
    Trace,
    replay_directives,
    verify_trace_strict,
)
from spec2sim.engine import (
    trace_to_directives as _trace_to_directives,
)


class ShrinkStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_len: int
    minimized_len: int
    attempts: int
    accepted: int
    hit_budget: bool


def shrink_trace(
    compiled: CompiledSpec,
    trace: Trace,
    target_invariant: str,
    *,
    max_attempts: int = 250,
) -> tuple[Trace, ShrinkStats]:
    """Shrink ``trace`` while preserving a verified failure of ``target_invariant``."""
    # Fail loudly if the input trace is invalid or does not break target_invariant.
    verify_trace_strict(compiled, trace, expected_invariant=target_invariant)

    original_len = len(trace.steps)
    if original_len <= 1 or max_attempts <= 0:
        return trace, ShrinkStats(
            original_len=original_len,
            minimized_len=original_len,
            attempts=0,
            accepted=0,
            hit_budget=(original_len > 1 and max_attempts <= 0),
        )

    best_trace = trace
    best_dirs = _trace_to_directives(compiled, trace)
    attempts = 0
    accepted = 0
    hit_budget = False

    def _try_candidate(candidate: list[StepDirective]) -> bool:
        nonlocal attempts, accepted, hit_budget, best_trace, best_dirs
        if attempts >= max_attempts:
            hit_budget = True
            return False
        attempts += 1
        replayed = replay_directives(compiled, candidate)
        if replayed is None:
            return False
        new_trace, vio = replayed
        if vio is None or vio.invariant != target_invariant:
            return False
        if len(new_trace.steps) > len(best_trace.steps):
            return False
        if len(new_trace.steps) == len(best_trace.steps) and candidate == best_dirs:
            return False
        best_trace = new_trace
        best_dirs = _trace_to_directives(compiled, new_trace)
        accepted += 1
        return True

    # Pass 1: Binary search for the shortest failing prefix.
    lo, hi = 0, len(best_dirs)
    while lo < hi and not hit_budget:
        mid = (lo + hi) // 2
        if _try_candidate(best_dirs[:mid]):
            hi = len(best_dirs)
        else:
            lo = mid + 1

    # Pass 2: Delta-debugging contiguous chunk deletion.
    granularity = 2
    while len(best_dirs) > 1 and granularity <= len(best_dirs) and not hit_budget:
        chunk_size = max(1, (len(best_dirs) + granularity - 1) // granularity)
        removed_any = False
        idx = 0
        while idx < len(best_dirs) and not hit_budget:
            cand = best_dirs[:idx] + best_dirs[idx + chunk_size :]
            if _try_candidate(cand):
                removed_any = True
                # Keep idx; best_dirs shrank so the next chunk starts at idx.
            else:
                idx += chunk_size
        if removed_any:
            granularity = max(2, granularity - 1)
        elif chunk_size == 1:
            break
        else:
            granularity = min(len(best_dirs), granularity * 2)

    # Pass 3: Reduce multi-tick fault_delay steps down to 1 tick if still failing.
    idx = 0
    while idx < len(best_dirs) and not hit_budget:
        d = best_dirs[idx]
        if d.kind == "fault_delay" and d.delay_by is not None and d.delay_by > 1:
            cand = list(best_dirs)
            cand[idx] = replace(d, delay_by=1)
            _try_candidate(cand)
        idx += 1

    # Pass 4: Fixed-point back-to-front single-step deletion for 1-minimality.
    changed = True
    while changed and len(best_dirs) > 1 and not hit_budget:
        changed = False
        i = len(best_dirs) - 1
        while i >= 0 and not hit_budget:
            cand = best_dirs[:i] + best_dirs[i + 1 :]
            if _try_candidate(cand):
                changed = True
                i = min(i - 1, len(best_dirs) - 1)
            else:
                i -= 1

    # Final soundness gate: returned trace must replay strictly and hit target_invariant.
    verify_trace_strict(compiled, best_trace, expected_invariant=target_invariant)

    return best_trace, ShrinkStats(
        original_len=original_len,
        minimized_len=len(best_trace.steps),
        attempts=attempts,
        accepted=accepted,
        hit_budget=hit_budget,
    )
