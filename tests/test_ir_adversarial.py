"""Adversarial validation tests for spec2sim.ir and safe YAML/JSON loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from spec2sim.ir import SpecValidationError, load_spec_file, parse_spec_text


def _minimal_spec(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "minimal",
        "state": {"count": {"type": "int", "initial": 0, "min": 0, "max": 10}},
        "actors": [{"id": "client", "role": "client"}],
        "actions": [
            {
                "name": "inc",
                "actor": "client",
                "effects": [{"op": "set", "var": "count", "value": "count + 1"}],
            }
        ],
        "invariants": [{"name": "bounded", "expr": "count <= 10"}],
    }
    base.update(overrides)
    return base


def test_yaml_bomb_alias_and_duplicate_keys_rejected() -> None:
    billion_laughs = """
name: &a "bomb"
a1: &b [*a, *a, *a]
a2: [*b, *b, *b]
"""
    with pytest.raises(SpecValidationError, match="aliases/anchors"):
        parse_spec_text(billion_laughs, fmt="yaml")

    dup_yaml = """
name: dup
name: override
actors: []
actions: []
invariants: []
"""
    with pytest.raises(SpecValidationError, match="Duplicate YAML key"):
        parse_spec_text(dup_yaml, fmt="yaml")

    dup_json = '{"name": "a", "name": "b"}'
    with pytest.raises(SpecValidationError, match="Duplicate JSON key"):
        parse_spec_text(dup_json, fmt="json")

    nan_json = '{"name": "a", "x": NaN}'
    with pytest.raises(SpecValidationError, match="Non-finite JSON"):
        parse_spec_text(nan_json, fmt="json")

    with pytest.raises(SpecValidationError, match="mapping/object"):
        parse_spec_text("- just\n- a\n- list\n", fmt="yaml")


def test_load_spec_file_guards(tmp_path: Path) -> None:
    bad_ext = tmp_path / "spec.txt"
    bad_ext.write_text("name: x", encoding="utf-8")
    with pytest.raises(SpecValidationError, match="extension"):
        load_spec_file(bad_ext)

    huge = tmp_path / "huge.yaml"
    huge.write_text("a" * 2048, encoding="utf-8")
    with pytest.raises(SpecValidationError, match="exceeds limit"):
        load_spec_file(huge, max_bytes=128)

    bad_utf8 = tmp_path / "bad.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(SpecValidationError, match="UTF-8"):
        load_spec_file(bad_utf8)

    missing = tmp_path / "nope.yaml"
    with pytest.raises(SpecValidationError, match="not found"):
        load_spec_file(missing)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda s: s.__setitem__("extra_field", 1), "extra"),
        (lambda s: s["state"].__setitem__("clock", {"type": "int", "initial": 0}), "reserved"),
        (lambda s: s["state"].__setitem__("1bad", {"type": "int", "initial": 0}), "Invalid"),
        (lambda s: s["state"].__setitem__("bad_bool", {"type": "int", "initial": True}), "int"),
        (lambda s: s["state"].__setitem__("bad_null", {"type": "int", "initial": None}), "null"),
        (lambda s: s["state"]["count"].__setitem__("initial", 99), "max"),
        (
            lambda s: s["actions"][0].__setitem__("actor", "ghost"),
            "unknown actor",
        ),
        (
            lambda s: s["actions"][0].__setitem__("guard", "unknown_var == 1"),
            "unknown identifier",
        ),
        (
            lambda s: s["actions"][0].__setitem__("guard", "msg.id == 1"),
            "unknown identifier",
        ),
        (
            lambda s: s["actions"][0].__setitem__("params", {"count": {"values": [1]}}),
            "shadows state var",
        ),
        (
            lambda s: s["actions"][0]["effects"].append(
                {"op": "set_key", "var": "count", "key": "'a'", "value": "1"}
            ),
            "dict state var",
        ),
        (
            lambda s: s["actions"][0]["effects"].append(
                {"op": "append", "var": "count", "value": "1"}
            ),
            "list state var",
        ),
        (
            lambda s: s["actions"][0]["effects"].append(
                {"op": "send", "channel": "missing_ch", "kind": "req"}
            ),
            "unknown channel",
        ),
        (
            lambda s: s["invariants"][0].__setitem__("expr", "prev.count <= count"),
            "unknown identifier",
        ),
        (
            lambda s: s["invariants"].append(
                {"name": "t", "kind": "transition", "expr": "prev.nope == 1"}
            ),
            "unknown prev field",
        ),
        (
            lambda s: s["invariants"].append(
                {"name": "t2", "kind": "transition", "actions": ["nope"], "expr": "true"}
            ),
            "unknown action",
        ),
        (
            lambda s: s.update(
                {
                    "source_clauses": [
                        {"id": "c1", "line_start": 1, "line_end": 2, "text": "hello"}
                    ],
                    "actions": [
                        {
                            "name": "inc",
                            "actor": "client",
                            "source": {"clause_id": "missing_clause"},
                            "effects": [{"op": "set", "var": "count", "value": "count + 1"}],
                        }
                    ],
                }
            ),
            "unknown source clause_id",
        ),
        (
            lambda s: s["actions"][0].__setitem__(
                "params",
                {
                    "a": {"int_range": [1, 20]},
                    "b": {"int_range": [1, 20]},
                },
            ),
            "cartesian product",
        ),
        (
            lambda s: s["actions"][0].__setitem__("guard", "__import__('os')"),
            "forbidden|disallowed",
        ),
    ],
)
def test_ir_rejects_invalid_specs(mutator: Any, match: str) -> None:
    raw = _minimal_spec()
    mutator(raw)
    with pytest.raises(SpecValidationError, match=match):
        parse_spec_text(json.dumps(raw), fmt="json")


def test_structural_warnings_surface_gaps_and_ambiguities() -> None:
    raw = _minimal_spec(
        state={
            "count": {"type": "int", "initial": 0},
            "orphan": {"type": "str", "initial": ""},
        },
        actors=[
            {"id": "client", "role": "client"},
            {"id": "idle", "role": "server"},
        ],
        channels=[{"name": "net"}],
        actions=[
            {
                "name": "send_only",
                "actor": "client",
                "confidence": "inferred",
                "effects": [{"op": "send", "channel": "net", "kind": "ping"}],
            }
        ],
        ambiguities=[{"id": "a1", "description": "Retry policy unspecified."}],
    )
    spec = parse_spec_text(json.dumps(raw), fmt="json")
    warnings = "\n".join(spec.structural_warnings())
    assert "inferred" in warnings
    assert "no handler action" in warnings
    assert "orphan" in warnings
    assert "idle" in warnings
    assert "Retry policy unspecified" in warnings
