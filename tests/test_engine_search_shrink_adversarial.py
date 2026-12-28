"""Adversarial tests for engine, canonical hashing, search, and shrinker."""

from __future__ import annotations

import json
from typing import Any

import pytest

from spec2sim.engine import (
    CandidateStep,
    Message,
    ReplayError,
    StateSnapshot,
    apply_step,
    canonical_key,
    compile_spec,
    enumerate_steps,
    initial_state,
    verify_trace_strict,
)
from spec2sim.ir import SimSpec, parse_spec_text
from spec2sim.search import SearchConfig, verify_spec
from spec2sim.shrink import shrink_trace


def _load(data: dict[str, Any]) -> SimSpec:
    return parse_spec_text(json.dumps(data), fmt="json")


def _payment_spec(*, idempotent: bool) -> SimSpec:
    guard = "not has_key(processed, msg.idem_key)" if idempotent else "true"
    effects: list[dict[str, Any]] = [
        {"op": "set", "var": "charges", "value": "charges + 1"},
    ]
    if idempotent:
        effects.append(
            {"op": "set_key", "var": "processed", "key": "msg.idem_key", "value": "true"}
        )
    return _load(
        {
            "name": "payment_idempotent" if idempotent else "payment_buggy",
            "state": {
                "sent": {"type": "bool", "initial": False},
                "charges": {"type": "int", "initial": 0, "min": 0},
                "processed": {"type": "dict", "initial": {}},
            },
            "actors": [
                {"id": "client", "role": "client"},
                {"id": "gateway", "role": "server"},
            ],
            "channels": [
                {
                    "name": "pay_net",
                    "delivery": "unordered",
                    "allow_duplicate": True,
                    "allow_drop": True,
                    "max_redeliveries": 2,
                    "max_inflight": 4,
                }
            ],
            "actions": [
                {
                    "name": "submit_order",
                    "actor": "client",
                    "guard": "not sent",
                    "effects": [
                        {"op": "set", "var": "sent", "value": "true"},
                        {
                            "op": "send",
                            "channel": "pay_net",
                            "kind": "charge",
                            "payload": {"idem_key": "'ord1'"},
                        },
                    ],
                },
                {
                    "name": "process_charge",
                    "actor": "gateway",
                    "on_message": {"channel": "pay_net", "kind": "charge"},
                    "guard": guard,
                    "effects": effects,
                },
            ],
            "invariants": [
                {
                    "name": "no_double_charge",
                    "kind": "safety",
                    "severity": "critical",
                    "expr": "charges <= 1",
                }
            ],
        }
    )


def test_canonical_key_distinguishes_types_and_normalizes_order() -> None:
    spec = _load(
        {
            "name": "hash_test",
            "state": {
                "bag": {"type": "dict", "initial": {}},
                "flag": {"type": "int", "initial": 0},
            },
            "actors": [{"id": "a", "role": "client"}],
            "channels": [
                {"name": "unord", "delivery": "unordered"},
                {"name": "ord", "delivery": "ordered", "allow_reorder": False},
            ],
            "actions": [
                {
                    "name": "noop",
                    "actor": "a",
                    "effects": [{"op": "set", "var": "flag", "value": "flag"}],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    compiled = compile_spec(spec)

    # Dict insertion order must produce identical canonical keys.
    s1 = StateSnapshot({"bag": {"b": 2, "a": 1}, "flag": 1}, 0, (), 1, ())
    s2 = StateSnapshot({"bag": {"a": 1, "b": 2}, "flag": 1}, 0, (), 1, ())
    assert canonical_key(compiled, s1) == canonical_key(compiled, s2)

    # bool True vs int 1 vs float 1.0 MUST be distinct!
    s_bool = StateSnapshot({"bag": {"a": True}, "flag": 0}, 0, (), 1, ())
    s_int = StateSnapshot({"bag": {"a": 1}, "flag": 0}, 0, (), 1, ())
    s_float = StateSnapshot({"bag": {"a": 1.0}, "flag": 0}, 0, (), 1, ())
    s_neg_zero = StateSnapshot({"bag": {"a": -0.0}, "flag": 0}, 0, (), 1, ())
    s_pos_zero = StateSnapshot({"bag": {"a": 0.0}, "flag": 0}, 0, (), 1, ())
    assert (
        len(
            {
                canonical_key(compiled, s_bool),
                canonical_key(compiled, s_int),
                canonical_key(compiled, s_float),
            }
        )
        == 3
    )
    assert canonical_key(compiled, s_neg_zero) == canonical_key(compiled, s_pos_zero)

    # Unordered channel normalizes msg order when msg_id is unused.
    m1 = Message(1, 1, "unord", "k", {"x": 1}, 0, 0)
    m2 = Message(2, 2, "unord", "k", {"x": 2}, 0, 0)
    m1b = Message(9, 9, "unord", "k", {"x": 1}, 0, 0)
    su1 = StateSnapshot({"bag": {}, "flag": 0}, 0, (m1, m2), 3, ())
    su2 = StateSnapshot({"bag": {}, "flag": 0}, 0, (m2, m1b), 10, ())
    assert canonical_key(compiled, su1) == canonical_key(compiled, su2)

    # Ordered channel preserves FIFO order determined by (sent_at, msg_id).
    o1 = Message(1, 1, "ord", "k", {"x": 1}, 0, 0)
    o2 = Message(2, 2, "ord", "k", {"x": 2}, 0, 0)
    o2_first = Message(1, 1, "ord", "k", {"x": 2}, 0, 0)
    o1_second = Message(2, 2, "ord", "k", {"x": 1}, 0, 0)
    so1 = StateSnapshot({"bag": {}, "flag": 0}, 0, (o1, o2), 3, ())
    so2 = StateSnapshot({"bag": {}, "flag": 0}, 0, (o2_first, o1_second), 3, ())
    assert canonical_key(compiled, so1) != canonical_key(compiled, so2)

    # When a spec references msg_id, distinct msg_ids MUST NOT be merged.
    msg_id_spec = _load(
        {
            "name": "uses_msg_id",
            "state": {"seen": {"type": "list", "initial": []}},
            "actors": [{"id": "a", "role": "client"}],
            "channels": [{"name": "unord", "delivery": "unordered"}],
            "actions": [
                {
                    "name": "handle",
                    "actor": "a",
                    "on_message": {"channel": "unord", "kind": "k"},
                    "effects": [{"op": "append", "var": "seen", "value": "msg_id"}],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    compiled_id = compile_spec(msg_id_spec)
    assert compiled_id.uses_msg_id is True
    assert canonical_key(compiled_id, StateSnapshot({"seen": []}, 0, (m1,), 2, ())) != (
        canonical_key(compiled_id, StateSnapshot({"seen": []}, 0, (m1b,), 10, ()))
    )

    # Different spawn_counts (remaining redelivery budget) MUST be distinct!
    sc1 = StateSnapshot({"bag": {}, "flag": 0}, 0, (m1,), 2, ((1, 0),))
    sc2 = StateSnapshot({"bag": {}, "flag": 0}, 0, (m1,), 2, ((1, 2),))
    assert canonical_key(compiled, sc1) != canonical_key(compiled, sc2)


def test_immutability_and_determinism() -> None:
    spec = _payment_spec(idempotent=False)
    compiled = compile_spec(spec)
    init = initial_state(compiled)
    before = dict(init.vars)
    out = apply_step(
        compiled,
        init,
        CandidateStep(kind="action", action="submit_order", actor="client", params={}),
        step_index=0,
    )
    assert init.vars == before
    assert init.inflight == ()
    assert len(out.next_state.inflight) == 1

    r1 = verify_spec(spec, SearchConfig(strategy="hybrid", seed=42, max_states=500))
    r2 = verify_spec(spec, SearchConfig(strategy="hybrid", seed=42, max_states=500))
    d1 = r1.model_dump(exclude={"elapsed_ms"})
    d2 = r2.model_dump(exclude={"elapsed_ms"})
    assert d1 == d2


def test_payment_buggy_vs_idempotent() -> None:
    buggy = _payment_spec(idempotent=False)
    res_bug = verify_spec(buggy, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    assert res_bug.status == "violated"
    assert res_bug.violation is not None
    assert res_bug.violation.info.invariant == "no_double_charge"
    min_trace = res_bug.violation.minimized_trace
    assert any(step.kind == "fault_duplicate" for step in min_trace.steps)
    verify_trace_strict(compile_spec(buggy), min_trace, expected_invariant="no_double_charge")

    fixed = _payment_spec(idempotent=True)
    res_ok = verify_spec(fixed, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    assert res_ok.status == "exhausted"
    assert res_ok.bounded is True
    assert res_ok.violation is None


def test_ordered_vs_reordered_channel_semantics() -> None:
    def _mk(allow_reorder: bool) -> SimSpec:
        return _load(
            {
                "name": "webhook_order",
                "state": {
                    "sent": {"type": "bool", "initial": False},
                    "status": {"type": "str", "initial": "pending"},
                    "events": {"type": "list", "initial": []},
                },
                "actors": [
                    {"id": "gw", "role": "server"},
                    {"id": "api", "role": "server"},
                ],
                "channels": [
                    {
                        "name": "wh",
                        "delivery": "ordered",
                        "allow_reorder": allow_reorder,
                        "max_inflight": 4,
                    }
                ],
                "actions": [
                    {
                        "name": "emit_pair",
                        "actor": "gw",
                        "guard": "not sent",
                        "effects": [
                            {"op": "set", "var": "sent", "value": "true"},
                            {
                                "op": "send",
                                "channel": "wh",
                                "kind": "evt",
                                "payload": {"s": "'paid'"},
                            },
                            {
                                "op": "send",
                                "channel": "wh",
                                "kind": "evt",
                                "payload": {"s": "'refunded'"},
                            },
                        ],
                    },
                    {
                        "name": "handle",
                        "actor": "api",
                        "on_message": {"channel": "wh", "kind": "evt"},
                        "effects": [
                            {"op": "set", "var": "status", "value": "msg.s"},
                            {"op": "append", "var": "events", "value": "msg.s"},
                        ],
                    },
                ],
                "invariants": [
                    {
                        "name": "no_refund_to_paid",
                        "kind": "transition",
                        "expr": "not (prev.status == 'refunded' and status == 'paid')",
                    }
                ],
            }
        )

    assert verify_spec(_mk(False), SearchConfig(strategy="bfs")).status == "exhausted"
    reord_res = verify_spec(_mk(True), SearchConfig(strategy="bfs"))
    assert reord_res.status == "violated"
    assert reord_res.violation is not None
    assert reord_res.violation.info.invariant == "no_refund_to_paid"
    assert any(s.reordered for s in reord_res.violation.minimized_trace.steps)


def test_deadlock_detection_and_clock_bound_honesty() -> None:
    stuck = _load(
        {
            "name": "deadlock_spec",
            "state": {"stage": {"type": "str", "initial": "start"}},
            "actors": [{"id": "sys", "role": "server"}],
            "actions": [
                {
                    "name": "stall",
                    "actor": "sys",
                    "guard": "stage == 'start'",
                    "effects": [{"op": "set", "var": "stage", "value": "'stuck'"}],
                }
            ],
            "invariants": [
                {
                    "name": "must_progress",
                    "kind": "no_deadlock",
                    "expr": "stage != 'done'",
                }
            ],
        }
    )
    res = verify_spec(stuck, SearchConfig(strategy="bfs"))
    assert res.status == "violated"
    assert res.violation is not None
    assert res.violation.info.reason == "deadlock"

    # A ticker capped at max_clock must NOT trigger a false deadlock!
    clock_spec = _load(
        {
            "name": "clock_only",
            "limits": {"max_clock": 2},
            "state": {"done": {"type": "bool", "initial": False}},
            "actors": [{"id": "env", "role": "environment"}],
            "actions": [
                {
                    "name": "tick",
                    "actor": "env",
                    "effects": [{"op": "advance_clock", "by": "1"}],
                }
            ],
            "invariants": [{"name": "always_ticks", "kind": "no_deadlock", "expr": "not done"}],
        }
    )
    res_clock = verify_spec(clock_spec, SearchConfig(strategy="bfs", max_depth=10))
    assert res_clock.status == "exhausted"
    assert "max_clock=2" in res_clock.limits_hit


def test_shrinker_minimizes_noise_and_preserves_target_invariant() -> None:
    spec = _load(
        {
            "name": "multi_inv",
            "state": {
                "noise": {"type": "int", "initial": 0},
                "a": {"type": "int", "initial": 0},
                "b": {"type": "int", "initial": 0},
            },
            "actors": [{"id": "u", "role": "client"}],
            "actions": [
                {
                    "name": "do_noise",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "noise", "value": "noise + 1"}],
                },
                {
                    "name": "bump_a",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "a", "value": "a + 1"}],
                },
                {
                    "name": "bump_b",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "b", "value": "b + 1"}],
                },
            ],
            "invariants": [
                {"name": "inv_a", "expr": "a < 3"},
                {"name": "inv_b", "expr": "b < 2"},
            ],
        }
    )
    compiled = compile_spec(spec)
    state = initial_state(compiled)
    trace_steps = []
    seq = [
        "do_noise",
        "do_noise",
        "bump_b",
        "do_noise",
        "do_noise",
        "bump_a",
        "do_noise",
        "bump_b",
    ]
    for i, name in enumerate(seq):
        out = apply_step(
            compiled,
            state,
            CandidateStep(kind="action", action=name, actor="u", params={}),
            step_index=i,
        )
        trace_steps.append(out.trace_step)
        state = out.next_state

    from spec2sim.engine import build_trace

    raw = build_trace(compiled, initial_state(compiled), trace_steps)
    minimized, stats = shrink_trace(compiled, raw, "inv_b", max_attempts=200)
    assert stats.original_len == 8
    assert stats.minimized_len == 2
    assert [s.action for s in minimized.steps] == ["bump_b", "bump_b"]
    verify_trace_strict(compiled, minimized, expected_invariant="inv_b")

    # Tight budget still returns a valid violating trace.
    bounded_min, bounded_stats = shrink_trace(compiled, raw, "inv_b", max_attempts=1)
    assert bounded_stats.hit_budget is True
    verify_trace_strict(compiled, bounded_min, expected_invariant="inv_b")

    # Tampered hash & wrong target invariant must raise ReplayError.
    bad_hash_step = minimized.steps[0].model_copy(update={"state_hash_after": "deadbeefdeadbeef"})
    tampered = minimized.model_copy(update={"steps": (bad_hash_step, minimized.steps[1])})
    with pytest.raises(ReplayError, match="hash mismatch"):
        verify_trace_strict(compiled, tampered)
    with pytest.raises(ReplayError, match="did not violate"):
        shrink_trace(compiled, minimized, "inv_a")


def test_resource_caps_truncation_and_timeout_honesty() -> None:
    infinite_counter = _load(
        {
            "name": "unbounded_counter",
            "limits": {"max_transitions_per_state": 1},
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [{"id": "u", "role": "client"}],
            "actions": [
                {
                    "name": "a1",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "x", "value": "x + 1"}],
                },
                {
                    "name": "a2",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "x", "value": "x + 2"}],
                },
            ],
            "invariants": [{"name": "always_ok", "expr": "true"}],
        }
    )
    res_trunc = verify_spec(infinite_counter, SearchConfig(strategy="bfs", max_depth=3))
    assert res_trunc.status == "limit_reached"
    assert any("max_transitions_per_state" in lim for lim in res_trunc.limits_hit)

    res_cap = verify_spec(
        infinite_counter,
        SearchConfig(strategy="bfs", max_states=3, max_depth=50),
    )
    assert res_cap.status == "limit_reached"
    assert any("max_states" in lim for lim in res_cap.limits_hit)

    res_to = verify_spec(
        infinite_counter,
        SearchConfig(strategy="novelty", max_states=100_000, max_depth=100, timeout_s=0.0001),
    )
    assert res_to.status in ("timeout", "limit_reached")


def test_initial_violation_and_eval_error_surface_loudly() -> None:
    init_bad = _load(
        {
            "name": "init_bad",
            "state": {"x": {"type": "int", "initial": 5}},
            "actors": [{"id": "u", "role": "client"}],
            "actions": [
                {
                    "name": "noop",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "x", "value": "x"}],
                }
            ],
            "invariants": [{"name": "x_zero", "expr": "x == 0"}],
        }
    )
    res = verify_spec(init_bad)
    assert res.status == "violated"
    assert res.violation is not None
    assert len(res.violation.minimized_trace.steps) == 0
    verify_trace_strict(
        compile_spec(init_bad), res.violation.minimized_trace, expected_invariant="x_zero"
    )

    div_zero = _load(
        {
            "name": "div_zero",
            "state": {"d": {"type": "int", "initial": 0}},
            "actors": [{"id": "u", "role": "client"}],
            "actions": [
                {
                    "name": "boom",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "d", "value": "10 // d"}],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    res_err = verify_spec(div_zero, SearchConfig(strategy="bfs"))
    assert res_err.status == "violated"
    assert res_err.violation is not None
    assert res_err.violation.info.reason == "eval_error"


def test_max_redeliveries_cannot_be_bypassed() -> None:
    spec = _load(
        {
            "name": "dup_cap",
            "state": {"sent": {"type": "bool", "initial": False}},
            "actors": [{"id": "c", "role": "client"}],
            "channels": [
                {
                    "name": "ch",
                    "allow_duplicate": True,
                    "max_redeliveries": 1,
                    "max_inflight": 5,
                }
            ],
            "actions": [
                {
                    "name": "send1",
                    "actor": "c",
                    "guard": "not sent",
                    "effects": [
                        {"op": "set", "var": "sent", "value": "true"},
                        {"op": "send", "channel": "ch", "kind": "m"},
                    ],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    compiled = compile_spec(spec)
    s0 = initial_state(compiled)
    s1 = apply_step(
        compiled,
        s0,
        CandidateStep(kind="action", action="send1", actor="c", params={}),
        step_index=0,
    ).next_state
    # First duplicate allowed (spawn_count 0 -> 1).
    s2 = apply_step(
        compiled, s1, CandidateStep(kind="fault_duplicate", channel="ch", msg_id=1), step_index=1
    ).next_state
    assert len(s2.inflight) == 2
    # Attempting to duplicate the *copy* (msg_id=2, same root_id=1) MUST be blocked!
    enum = enumerate_steps(compiled, s2)
    assert all(st.kind != "fault_duplicate" for st in enum.steps)
    assert "channel.ch.max_redeliveries=1" in enum.bounds_hit
    with pytest.raises(ReplayError, match="max_redeliveries"):
        apply_step(
            compiled,
            s2,
            CandidateStep(kind="fault_duplicate", channel="ch", msg_id=2),
            step_index=2,
        )
