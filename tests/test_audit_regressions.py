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
