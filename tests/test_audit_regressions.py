"""Regression tests for every bug reproduced during the Spec2Sim v0.1 self-audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from spec2sim.compiler.clauses import split_markdown_clauses, verify_source_grounding
from spec2sim.engine import (
    CandidateStep,
    Message,
    StateSnapshot,
    apply_step,
    build_trace,
    canonical_key,
    compile_spec,
    initial_state,
    verify_trace_strict,
)
from spec2sim.expr import ExprError, compile_expr
from spec2sim.ir import SimSpec, SpecValidationError, parse_spec_text
from spec2sim.report import render_mermaid_sequence, render_pytest_regression, write_text_file
from spec2sim.search import SearchConfig, verify_spec
from spec2sim.shrink import shrink_trace


def _load(data: dict[str, Any]) -> SimSpec:
    return parse_spec_text(json.dumps(data), fmt="json")


def test_pytest_generator_blocks_docstring_code_injection() -> None:
    spec = _load(
        {
            "name": "inj",
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [{"id": "a", "role": "client"}],
            "actions": [
                {
                    "name": "go",
                    "actor": "a",
                    "effects": [{"op": "set", "var": "x", "value": "1"}],
                }
            ],
            "invariants": [
                {
                    "name": "inv",
                    "expr": 'x != 0 or \'x"""\\nPWN = 1\\n"""\' == \'y\'',
                }
            ],
        }
    )
    res = verify_spec(spec, SearchConfig(strategy="bfs"))
    py_src = render_pytest_regression(spec, res, mode="regression")
    tree = ast.parse(py_src)
    top_assign_names = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert "PWN" not in top_assign_names
    assert top_assign_names == {"_SPEC_JSON", "_TRACE_JSON", "_TARGET_INVARIANT"}


def test_mermaid_sanitizes_directives_arrows_and_line_separators() -> None:
    spec = _load(
        {
            "name": "mmd_inj",
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [{"id": "network", "role": "client"}],
            "channels": [{"name": "ch"}],
            "actions": [
                {
                    "name": "go",
                    "actor": "network",
                    "params": {"p": {"values": ["a\u2028%%{init:1}%%\u2029x->>y; end"]}},
                    "effects": [
                        {"op": "set", "var": "x", "value": "1"},
                        {"op": "send", "channel": "ch", "kind": "k"},
                    ],
                }
            ],
            "invariants": [{"name": "inv", "expr": "x == 0"}],
        }
    )
    res = verify_spec(spec, SearchConfig(strategy="bfs"))
    assert res.violation is not None
    mmd = render_mermaid_sequence(spec, res.violation.minimized_trace)
    assert "%%" not in mmd
    assert "\u2028" not in mmd
    assert "\u2029" not in mmd
    assert ";" not in mmd
    assert "x->>y" not in mmd


def test_ir_rejects_huge_ints_and_bool_as_int_config() -> None:
    with pytest.raises(SpecValidationError, match="Failed to parse JSON"):
        parse_spec_text('{"name": "h", "x": ' + ("9" * 10_000) + "}", fmt="json")

    with pytest.raises(SpecValidationError, match="Failed to parse YAML"):
        parse_spec_text("name: h\nx: " + ("9" * 10_000) + "\n", fmt="yaml")

    with pytest.raises(SpecValidationError):
        _load(
            {
                "name": "bool_limit",
                "limits": {"max_clock": True},
                "state": {"x": {"type": "int", "initial": 0}},
                "actors": [{"id": "a", "role": "client"}],
                "actions": [{"name": "go", "actor": "a"}],
                "invariants": [{"name": "ok", "expr": "true"}],
            }
        )

    with pytest.raises(SpecValidationError, match="exact integers"):
        _load(
            {
                "name": "bool_range",
                "state": {"x": {"type": "int", "initial": 0}},
                "actors": [{"id": "a", "role": "client"}],
                "actions": [
                    {
                        "name": "go",
                        "actor": "a",
                        "params": {"p": {"int_range": [False, True]}},
                    }
                ],
                "invariants": [{"name": "ok", "expr": "true"}],
            }
        )


def test_expr_rejects_duplicate_dict_literal_keys() -> None:
    with pytest.raises(ExprError, match="Duplicate key"):
        compile_expr("{'a': 1, 'a': 2}")


def test_canonical_key_distinguishes_root_spawn_groups() -> None:
    spec = _load(
        {
            "name": "dup_root_merge",
            "state": {"count": {"type": "int", "initial": 0}},
            "actors": [{"id": "c", "role": "client"}],
            "channels": [
                {
                    "name": "u",
                    "delivery": "unordered",
                    "allow_duplicate": True,
                    "max_redeliveries": 2,
                    "max_inflight": 6,
                }
            ],
            "actions": [
                {
                    "name": "recv",
                    "actor": "c",
                    "on_message": {"channel": "u", "kind": "k"},
                    "effects": [{"op": "set", "var": "count", "value": "count + 1"}],
                }
            ],
            "invariants": [{"name": "ok", "expr": "count <= 3"}],
        }
    )
    compiled = compile_spec(spec)
    # Same root_id (1 more copy total allowed -> max count=3).
    sa = StateSnapshot(
        {"count": 0},
        0,
        (Message(1, 1, "u", "k", {}, 0, 0), Message(2, 1, "u", "k", {}, 0, 0)),
        3,
        ((1, 1),),
    )
    # Distinct root_ids (2 more copies total allowed -> max count=4).
    sb = StateSnapshot(
        {"count": 0},
        0,
        (Message(1, 1, "u", "k", {}, 0, 0), Message(2, 2, "u", "k", {}, 0, 0)),
        3,
        ((1, 1), (2, 1)),
    )
    assert canonical_key(compiled, sa) != canonical_key(compiled, sb)


def test_apply_step_populates_msg_metadata_and_shrink_handles_non_adjacent_deps() -> None:
    spec = _load(
        {
            "name": "non_adj_shrink",
            "state": {
                "noise": {"type": "int", "initial": 0},
                "charges": {"type": "int", "initial": 0},
                "sent": {"type": "bool", "initial": False},
            },
            "actors": [{"id": "c", "role": "client"}, {"id": "g", "role": "server"}],
            "channels": [
                {"name": "net", "allow_duplicate": True, "max_redeliveries": 2, "max_inflight": 5}
            ],
            "actions": [
                {
                    "name": "n",
                    "actor": "c",
                    "effects": [{"op": "set", "var": "noise", "value": "noise + 1"}],
                },
                {
                    "name": "send_c",
                    "actor": "c",
                    "guard": "not sent",
                    "effects": [
                        {"op": "set", "var": "sent", "value": "true"},
                        {"op": "send", "channel": "net", "kind": "c"},
                    ],
                },
                {
                    "name": "proc",
                    "actor": "g",
                    "on_message": {"channel": "net", "kind": "c"},
                    "effects": [{"op": "set", "var": "charges", "value": "charges + 1"}],
                },
            ],
            "invariants": [{"name": "once", "expr": "charges <= 1"}],
        }
    )
    compiled = compile_spec(spec)
    st = initial_state(compiled)
    plan = [
        CandidateStep(kind="action", action="n", actor="c", params={}),
        CandidateStep(kind="action", action="send_c", actor="c", params={}),
        CandidateStep(kind="action", action="n", actor="c", params={}),
        CandidateStep(kind="action", action="n", actor="c", params={}),
        CandidateStep(kind="fault_duplicate", msg_id=1),
        CandidateStep(kind="action", action="n", actor="c", params={}),
        CandidateStep(kind="action", action="proc", actor="g", params={}, msg_id=1),
        CandidateStep(kind="action", action="n", actor="c", params={}),
        CandidateStep(kind="action", action="n", actor="c", params={}),
        CandidateStep(kind="action", action="proc", actor="g", params={}, msg_id=2),
    ]
    raw_steps = []
    for i, cand in enumerate(plan):
        out = apply_step(compiled, st, cand, step_index=i)
        raw_steps.append(out.trace_step)
        st = out.next_state

    # fault_duplicate step MUST carry resolved msg metadata even when CandidateStep omitted it.
    assert raw_steps[4].channel == "net"
    assert raw_steps[4].msg_kind == "c"
    assert raw_steps[4].msg_payload == {}

    raw_tr = build_trace(compiled, initial_state(compiled), raw_steps)
    min_tr, stats = shrink_trace(compiled, raw_tr, "once")
    assert stats.original_len == 10
    assert stats.minimized_len == 4
    assert any(s.kind == "fault_duplicate" for s in min_tr.steps)
    verify_trace_strict(compiled, min_tr, expected_invariant="once")


def test_grounding_rejects_empty_quotes_and_spoofed_lines_and_splits_long_clauses() -> None:
    md = "# Sec\n\nClients submit requests once.\n"
    clauses = split_markdown_clauses(md)
    spec = _load(
        {
            "name": "ground_bypass",
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [
                {"id": "c", "role": "client", "source": {"clause_id": "c1", "quote": "FAKE"}}
            ],
            "actions": [
                {
                    "name": "go",
                    "actor": "c",
                    "confidence": "explicit",
                    "source": {"clause_id": "c1", "quote": "", "line_start": 999, "line_end": 1000},
                    "effects": [{"op": "set", "var": "x", "value": "1"}],
                }
            ],
            "invariants": [
                {
                    "name": "ok",
                    "confidence": "explicit",
                    "source": {"clause_id": "c1", "quote": "   "},
                    "expr": "true",
                }
            ],
            "source_clauses": [c.model_dump(mode="json") for c in clauses],
        }
    )
    errs = "\n".join(verify_source_grounding(spec, clauses))
    assert "FAKE" in errs
    assert "line_start=999" in errs
    assert "line_end=1000" in errs
    assert "without a verbatim quote" in errs

    long_md = "# Long\n\n" + ("word " * 1000) + "CRITICAL_TAIL_REQUIREMENT."
    long_clauses = split_markdown_clauses(long_md)
    assert len(long_clauses) >= 2
    assert any("CRITICAL_TAIL_REQUIREMENT" in c.text for c in long_clauses)


def test_write_text_file_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NUL bytes"):
        write_text_file(Path("bad\x00name.txt"), "hi")
    with pytest.raises(ValueError, match="not a regular file"):
        write_text_file(tmp_path, "hi")


def test_v011_max_depth_and_send_inflight_clip_return_limit_reached() -> None:
    # 1. max_depth truncation must NEVER return exhausted!
    from spec2sim.bench import CORPUS_DIR
    from spec2sim.ir import load_spec_file

    lease_bug = load_spec_file(CORPUS_DIR / "lease_expiry_stale_write_buggy.yaml")
    res_d4 = verify_spec(lease_bug, SearchConfig(strategy="bfs", max_states=10_000, max_depth=4))
    assert res_d4.status == "limit_reached"
    assert "max_depth=4" in res_d4.limits_hit

    res_d0 = verify_spec(lease_bug, SearchConfig(strategy="bfs", max_states=10_000, max_depth=0))
    assert res_d0.status == "limit_reached"
    assert "max_depth=0" in res_d0.limits_hit

    # 2. SendEffect clipping at max_inflight_total must return limit_reached, NEVER exhausted!
    clip_spec = _load(
        {
            "name": "send_clip",
            "limits": {"max_inflight_total": 1},
            "state": {"sent": {"type": "int", "initial": 0}, "done": {"type": "int", "initial": 0}},
            "actors": [{"id": "a", "role": "client"}],
            "channels": [{"name": "ch", "max_inflight": 4}],
            "actions": [
                {
                    "name": "produce",
                    "actor": "a",
                    "guard": "sent == 0",
                    "effects": [
                        {"op": "set", "var": "sent", "value": "2"},
                        {"op": "send", "channel": "ch", "kind": "m"},
                        {"op": "send", "channel": "ch", "kind": "m"},
                    ],
                },
                {
                    "name": "consume",
                    "actor": "a",
                    "on_message": {"channel": "ch", "kind": "m"},
                    "guard": "sent == 2",
                    "effects": [{"op": "set", "var": "done", "value": "done + 1"}],
                },
            ],
            "invariants": [{"name": "ok", "expr": "done <= 1"}],
        }
    )
    res_clip = verify_spec(clip_spec, SearchConfig(strategy="bfs", max_states=100, max_depth=6))
    assert res_clip.status == "limit_reached"
    assert "max_inflight_total=1" in res_clip.limits_hit


def test_v011_msg_deliveries_tracks_duplicate_attempt_count() -> None:
    spec = _load(
        {
            "name": "dup_attempt",
            "state": {
                "sent": {"type": "bool", "initial": False},
                "seen": {"type": "int", "initial": 0},
            },
            "actors": [{"id": "c", "role": "client"}],
            "channels": [
                {"name": "ch", "allow_duplicate": True, "max_redeliveries": 3, "max_inflight": 5}
            ],
            "actions": [
                {
                    "name": "send_one",
                    "actor": "c",
                    "guard": "not sent",
                    "effects": [
                        {"op": "set", "var": "sent", "value": "true"},
                        {"op": "send", "channel": "ch", "kind": "m"},
                    ],
                },
                {
                    "name": "handle_retry",
                    "actor": "c",
                    "on_message": {"channel": "ch", "kind": "m"},
                    "guard": "msg_deliveries >= 2",
                    "effects": [{"op": "set", "var": "seen", "value": "msg_deliveries"}],
                },
            ],
            "invariants": [{"name": "no_retry_seen", "expr": "seen == 0"}],
        }
    )
    res = verify_spec(spec, SearchConfig(strategy="bfs", max_states=500, max_depth=6))
    assert res.status == "violated"
    assert res.violation is not None
    assert "handle_retry" in res.coverage.actions_hit
    verify_trace_strict(
        compile_spec(spec), res.violation.minimized_trace, expected_invariant="no_retry_seen"
    )


def test_v011_no_deadlock_surfaces_guard_eval_error_even_at_max_depth() -> None:
    spec = _load(
        {
            "name": "guard_err_dl",
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [{"id": "a", "role": "client"}],
            "actions": [
                {
                    "name": "step",
                    "actor": "a",
                    "guard": "x == 0",
                    "effects": [{"op": "set", "var": "x", "value": "1"}],
                },
                {
                    "name": "boom",
                    "actor": "a",
                    "guard": "x == 1 and (1 / (x - 1)) == 0",
                    "effects": [{"op": "set", "var": "x", "value": "2"}],
                },
            ],
            "invariants": [{"name": "alive", "kind": "no_deadlock", "expr": "true"}],
        }
    )
    res = verify_spec(spec, SearchConfig(strategy="bfs", max_states=100, max_depth=1))
    assert res.status == "violated"
    assert res.violation is not None
    assert res.violation.info.reason == "eval_error"


def test_v011_short_quotes_empty_source_clauses_bool_bounds_prev_subscript() -> None:
    # 1-char / punctuation quote rejected!
    md = "# Payment\n\nA client submits a payment order.\n"
    clauses = split_markdown_clauses(md)
    spec = _load(
        {
            "name": "short_quote",
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [{"id": "c", "role": "client"}],
            "actions": [
                {
                    "name": "delete_everything",
                    "actor": "c",
                    "confidence": "explicit",
                    "source": {"clause_id": "c1", "quote": "a"},
                    "effects": [{"op": "set", "var": "x", "value": "1"}],
                }
            ],
            "invariants": [
                {
                    "name": "always_safe",
                    "confidence": "explicit",
                    "source": {"clause_id": "c1", "quote": "."},
                    "expr": "true",
                }
            ],
            "source_clauses": [c.model_dump(mode="json") for c in clauses],
        }
    )
    errs = verify_source_grounding(spec, clauses)
    assert len(errs) == 2
    assert all("too short" in e for e in errs)

    # source.clause_id with empty source_clauses rejected!
    with pytest.raises(SpecValidationError, match="unknown source clause_id"):
        _load(
            {
                "name": "empty_clauses",
                "state": {"x": {"type": "int", "initial": 0}},
                "actors": [{"id": "c", "role": "client"}],
                "actions": [
                    {
                        "name": "go",
                        "actor": "c",
                        "source": {"clause_id": "c1", "quote": "some quote"},
                    }
                ],
                "invariants": [{"name": "ok", "expr": "true"}],
            }
        )

    # bool in StateVar min/max rejected!
    with pytest.raises(SpecValidationError, match="not bool"):
        _load(
            {
                "name": "bool_minmax",
                "state": {"x": {"type": "int", "initial": 0, "min": False, "max": True}},
                "actors": [{"id": "c", "role": "client"}],
                "actions": [{"name": "go", "actor": "c"}],
                "invariants": [{"name": "ok", "expr": "true"}],
            }
        )

    # prev["nonexistent"] rejected statically!
    with pytest.raises(SpecValidationError, match="unknown prev field 'nonexistent'"):
        _load(
            {
                "name": "prev_sub",
                "state": {"x": {"type": "int", "initial": 0}},
                "actors": [{"id": "c", "role": "client"}],
                "actions": [{"name": "go", "actor": "c"}],
                "invariants": [
                    {"name": "t", "kind": "transition", "expr": "prev['nonexistent'] == 0"}
                ],
            }
        )


def test_v011_atomic_effect_rollback_float_bound_cli_prose_cap_and_redaction(
    tmp_path: Path,
) -> None:
    # Atomic rollback on domain_violation!
    spec = _load(
        {
            "name": "atomic_eff",
            "state": {
                "paid": {"type": "bool", "initial": False},
                "balance": {"type": "int", "initial": 100, "min": 0},
            },
            "actors": [{"id": "c", "role": "client"}],
            "actions": [
                {
                    "name": "bad_pay",
                    "actor": "c",
                    "effects": [
                        {"op": "set", "var": "paid", "value": "true"},
                        {"op": "set", "var": "balance", "value": "-5"},
                    ],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    compiled = compile_spec(spec)
    out = apply_step(
        compiled,
        initial_state(compiled),
        CandidateStep(kind="action", action="bad_pay", actor="c", params={}),
        step_index=0,
    )
    assert out.violation is not None
    assert out.violation.reason == "domain_violation"
    assert out.trace_step.state_after == {"paid": False, "balance": 100}

    # Float magnitude bound!
    from spec2sim.expr import EvalLimits, eval_expr

    with pytest.raises(ExprError, match="Float magnitude"):
        eval_expr(
            compile_expr("10000000.0 * 10000000.0"),
            {},
            limits=EvalLimits(max_float_abs=1e12),
        )

    # _cmd_compile checks oversized prose before reading!
    from spec2sim.cli import main as cli_main

    big_md = tmp_path / "big.md"
    big_md.write_bytes(b"a" * 300_000)
    assert cli_main(["compile", str(big_md), "--out", str(tmp_path / "out.yaml")]) == 2

    # URL-encoded secret redaction!
    from spec2sim.compiler.backend import _redact

    secret = "AIza+Test/Key=12345"
    assert "AIza" not in _redact("err: key=AIza%2BTest%2FKey%3D12345", secret)


def test_v021_total_element_budget_and_float_bounds() -> None:
    from spec2sim.engine import deep_clone
    from spec2sim.expr import EvalLimits, eval_expr

    # Build a small-width, depth-3 list exceeding max_total_elements without exceeding depth=32.
    nested = [[list(range(10)) for _ in range(10)] for _ in range(5)]  # > 500 elements
    with pytest.raises(ExprError, match="total element count"):
        eval_expr(compile_expr("x"), {"x": nested}, limits=EvalLimits(max_total_elements=100))
    with pytest.raises(ExprError, match="total element count"):
        deep_clone(nested, max_total_elements=100)

    # max_float_abs enforced across compile_expr, Constant, _clone_value, sum, abs, clamp.
    with pytest.raises(ExprError, match="Float literal magnitude"):
        compile_expr("1e15")
    with pytest.raises(ExprError, match="Float magnitude"):
        eval_expr(compile_expr("100.0"), {}, limits=EvalLimits(max_float_abs=10.0))
    with pytest.raises(ExprError, match="Float magnitude"):
        eval_expr(compile_expr("x"), {"x": 50.0}, limits=EvalLimits(max_float_abs=10.0))
    with pytest.raises(ExprError, match="Float magnitude"):
        eval_expr(compile_expr("sum([6.0, 6.0])"), {}, limits=EvalLimits(max_float_abs=10.0))
    with pytest.raises(ExprError, match="Float magnitude"):
        eval_expr(compile_expr("abs(-50.0)"), {}, limits=EvalLimits(max_float_abs=10.0))
    with pytest.raises(ExprError, match="Float magnitude"):
        eval_expr(
            compile_expr("clamp(50.0, 0.0, 100.0)"), {}, limits=EvalLimits(max_float_abs=10.0)
        )

    # ast.Dict enforces max_collection_len at runtime.
    with pytest.raises(ExprError, match="Mapping size"):
        eval_expr(
            compile_expr("{'a': 1, 'b': 2, 'c': 3}"),
            {},
            limits=EvalLimits(max_collection_len=2),
        )


def test_v021_duplicate_clip_send_delay_clock_grounding_and_bench_out(tmp_path: Path) -> None:
    from spec2sim.cli import main as cli_main

    # 1. fault_duplicate suppressed by max_inflight returns limit_reached, NEVER exhausted.
    dup_clip = _load(
        {
            "name": "dup_clip",
            "limits": {"max_inflight_total": 1},
            "state": {"sent": {"type": "bool", "initial": False}},
            "actors": [{"id": "c", "role": "client"}],
            "channels": [
                {"name": "ch", "allow_duplicate": True, "max_redeliveries": 2, "max_inflight": 4}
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
    res_dup = verify_spec(dup_clip, SearchConfig(strategy="bfs", max_states=100, max_depth=6))
    assert res_dup.status == "limit_reached"
    assert "max_inflight_total=1" in res_dup.limits_hit

    # 2. SendEffect delay pushing ready_at past max_clock records bound & returns limit_reached.
    delay_clip = _load(
        {
            "name": "delay_clip",
            "limits": {"max_clock": 2},
            "state": {"sent": {"type": "bool", "initial": False}},
            "actors": [{"id": "c", "role": "client"}],
            "channels": [{"name": "ch", "max_inflight": 4}],
            "actions": [
                {
                    "name": "send_late",
                    "actor": "c",
                    "guard": "not sent",
                    "effects": [
                        {"op": "set", "var": "sent", "value": "true"},
                        {"op": "send", "channel": "ch", "kind": "m", "delay": "5"},
                    ],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    res_delay = verify_spec(delay_clip, SearchConfig(strategy="bfs", max_states=100, max_depth=6))
    assert res_delay.status == "limit_reached"
    assert "max_clock=2" in res_delay.limits_hit

    # 3. Trivial quotes ("a b", "........") rejected by grounding check.
    md = "# Rules\n\nA client submits a b payment order........\n"
    clauses = split_markdown_clauses(md)
    spec_q = _load(
        {
            "name": "weak_quotes",
            "state": {"x": {"type": "int", "initial": 0}},
            "actors": [{"id": "c", "role": "client"}],
            "actions": [
                {
                    "name": "act1",
                    "actor": "c",
                    "confidence": "explicit",
                    "source": {"clause_id": "c1", "quote": "a b"},
                    "effects": [{"op": "set", "var": "x", "value": "1"}],
                }
            ],
            "invariants": [
                {
                    "name": "inv1",
                    "confidence": "explicit",
                    "source": {"clause_id": "c1", "quote": "........"},
                    "expr": "true",
                }
            ],
            "source_clauses": [c.model_dump(mode="json") for c in clauses],
        }
    )
    errs = verify_source_grounding(spec_q, clauses)
    assert len(errs) == 2
    assert all("totaling >= 6 chars" in e for e in errs)

    # 4. _cmd_bench --out pointing to a directory returns clean exit code 2.
    assert (
        cli_main(["bench", "--max-depth", "4", "--max-states", "20", "--out", str(tmp_path)]) == 2
    )


def test_v022_shared_eval_budget_load_bounds_and_atomic_state_cap() -> None:
    from spec2sim.bench import CORPUS_DIR
    from spec2sim.expr import EvalLimits, eval_expr
    from spec2sim.ir import load_spec_file

    # 1. Shared _budget stops [a, a] and distinct([a, a]) amplification in one eval_expr().
    big = [[i for i in range(49)] for _ in range(50)]  # 1 + 50 * 50 = 2501 elements
    with pytest.raises(ExprError, match="total element count"):
        eval_expr(compile_expr("[a, a]"), {"a": big})
    with pytest.raises(ExprError, match="total element count"):
        eval_expr(compile_expr("distinct([a, a])"), {"a": big})

    # 2. ast.List, ast.Dict, and list Add decrement the shared per-eval_expr() budget.
    with pytest.raises(ExprError, match="total element count"):
        eval_expr(compile_expr("[1, 2, 3, 4]"), {}, limits=EvalLimits(max_total_elements=4))
    with pytest.raises(ExprError, match="total element count"):
        eval_expr(
            compile_expr("{'a': 1, 'b': 2, 'c': 3}"),
            {},
            limits=EvalLimits(max_total_elements=3),
        )
    with pytest.raises(ExprError, match="total element count"):
        eval_expr(
            compile_expr("a + b"),
            {"a": [1, 2], "b": [3, 4]},
            limits=EvalLimits(max_total_elements=10),
        )

    # 3. _check_json_safe enforces DEFAULT_MAX_FLOAT_ABS at load time.
    for bad_val in (1e20, -1e20, [1e20]):
        var_type = "list" if isinstance(bad_val, list) else "float"
        with pytest.raises(SpecValidationError, match="Float magnitude"):
            _load(
                {
                    "name": "huge_float_init",
                    "state": {"x": {"type": var_type, "initial": bad_val}},
                    "actors": [{"id": "c", "role": "client"}],
                    "actions": [{"name": "noop", "actor": "c"}],
                    "invariants": [{"name": "ok", "expr": "true"}],
                }
            )
    with pytest.raises(SpecValidationError, match="Float magnitude"):
        _load(
            {
                "name": "huge_float_param",
                "state": {"x": {"type": "int", "initial": 0}},
                "actors": [{"id": "c", "role": "client"}],
                "actions": [{"name": "go", "actor": "c", "params": {"p": {"values": [1e20]}}}],
                "invariants": [{"name": "ok", "expr": "true"}],
            }
        )

    # 4. Cross-variable initial state exceeding 4096 total elements rejected at load time.
    half = [[i for i in range(49)] for _ in range(49)]  # 1 + 49 * 50 = 2451 elements each
    with pytest.raises(SpecValidationError, match="Initial state total element count"):
        _load(
            {
                "name": "huge_init_total",
                "state": {
                    "a": {"type": "list", "initial": half},
                    "b": {"type": "list", "initial": half},
                },
                "actors": [{"id": "c", "role": "client"}],
                "actions": [{"name": "noop", "actor": "c"}],
                "invariants": [{"name": "ok", "expr": "true"}],
            }
        )

    # 5. Cross-variable runtime update > 4096 returns eval_error atomically (never crashes).
    part_a = [[i for i in range(44)] for _ in range(40)]  # 1801 elements
    chunk = [[i for i in range(39)] for _ in range(40)]  # 1601 elements
    spec_rt = _load(
        {
            "name": "rt_total_cap",
            "state": {
                "a": {"type": "list", "initial": part_a},
                "chunk": {"type": "list", "initial": chunk},
                "c": {"type": "list", "initial": []},
            },
            "actors": [{"id": "u", "role": "client"}],
            "actions": [
                {
                    "name": "copy_chunk",
                    "actor": "u",
                    "effects": [{"op": "set", "var": "c", "value": "chunk"}],
                }
            ],
            "invariants": [{"name": "ok", "expr": "true"}],
        }
    )
    compiled_rt = compile_spec(spec_rt)
    out_rt = apply_step(
        compiled_rt,
        initial_state(compiled_rt),
        CandidateStep(kind="action", action="copy_chunk", actor="u", params={}),
        step_index=0,
    )
    assert out_rt.violation is not None
    assert out_rt.violation.reason == "eval_error"
    assert "total element count" in out_rt.violation.detail
    assert out_rt.trace_step.state_after["c"] == []

    res_rt = verify_spec(spec_rt, SearchConfig(strategy="bfs", max_states=10, max_depth=2))
    assert res_rt.status == "violated"
    assert res_rt.violation is not None
    assert res_rt.violation.info.reason == "eval_error"

    # 6. deep_retry_storm_buggy description matches real 11-step witness.
    retry_spec = load_spec_file(CORPUS_DIR / "deep_retry_storm_buggy.yaml")
    assert "11 sequential retry/tick steps" in retry_spec.description
