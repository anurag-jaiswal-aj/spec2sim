"""Offline schema tests for AgentReplay OTLP/JSON and Cassette JSON exporters."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from spec2sim.bench import CORPUS_DIR
from spec2sim.cli import main as cli_main
from spec2sim.exporters import (
    export_agentreplay_cassette,
    export_agentreplay_otlp,
    render_agentreplay_cassette_json,
    render_agentreplay_otlp_json,
)
from spec2sim.ir import load_spec_file, parse_spec_text
from spec2sim.search import SearchConfig, verify_spec

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_VALID_SPAN_TYPES = {"agent", "llm", "tool", "mcp", "retrieval", "state"}


def _attrs_dict(attrs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in attrs:
        key = item["key"]
        val = item["value"]
        if "stringValue" in val:
            out[key] = val["stringValue"]
        elif "intValue" in val:
            assert type(val["intValue"]) is str
            int(val["intValue"])
            out[key] = int(val["intValue"])
        elif "doubleValue" in val:
            out[key] = float(val["doubleValue"])
        elif "boolValue" in val:
            assert type(val["boolValue"]) is bool
            out[key] = val["boolValue"]
        else:
            raise AssertionError(f"Unsupported OTLP value object for {key}: {val}")
    return out


def test_otlp_export_matches_agentreplay_ingest_schema_and_is_deterministic() -> None:
    spec = load_spec_file(CORPUS_DIR / "payment_idempotency_buggy.yaml")
    res = verify_spec(spec, SearchConfig(strategy="bfs", max_states=1000, max_depth=10, seed=0))
    assert res.status == "violated" and res.violation is not None

    p1 = export_agentreplay_otlp(spec, res)
    p2 = export_agentreplay_otlp(spec, res)
    assert p1 == p2

    # Validate top-level ExportTraceServiceRequest structure expected by ingest_otlp_json.
    assert "resourceSpans" in p1 and len(p1["resourceSpans"]) == 1
    res_span = p1["resourceSpans"][0]
    res_attrs = _attrs_dict(res_span["resource"]["attributes"])
    assert res_attrs["service.name"] == "payment_idempotency_buggy"

    spans = res_span["scopeSpans"][0]["spans"]
    min_steps = res.violation.minimized_trace.steps
    assert len(spans) == 1 + len(min_steps)

    seen_ids: set[str] = set()
    trace_ids: set[str] = set()
    for sp in spans:
        assert _HEX32_RE.match(sp["traceId"])
        assert _HEX16_RE.match(sp["spanId"])
        assert sp["spanId"] not in seen_ids
        seen_ids.add(sp["spanId"])
        trace_ids.add(sp["traceId"])
        assert sp["parentSpanId"] == "" or _HEX16_RE.match(sp["parentSpanId"])
        assert int(sp["endTimeUnixNano"]) >= int(sp["startTimeUnixNano"])
        attrs = _attrs_dict(sp["attributes"])
        assert attrs["agentreplay.span_type"] in _VALID_SPAN_TYPES
    assert len(trace_ids) == 1

    # Root span and final failing step both carry status.code == 2 (ERROR).
    root = spans[0]
    assert root["parentSpanId"] == ""
    assert root["status"]["code"] == 2
    assert "no_double_charge" in root["status"]["message"]
    assert spans[-1]["status"]["code"] == 2
    assert spans[-1]["parentSpanId"] == root["spanId"]
    assert any(s["status"]["code"] == 1 for s in spans[1:-1])
    # Fault step must carry chaos tag and tool span_type.
    fault_spans = [s for s in spans if s["name"] == "fault_duplicate"]
    assert len(fault_spans) == 1
    f_attrs = _attrs_dict(fault_spans[0]["attributes"])
    assert f_attrs["agentreplay.span_type"] == "tool"
    assert "fault_duplicate" in f_attrs["agentreplay.chaos"]


def test_cassette_export_matches_agentreplay_models_and_zero_step_violation() -> None:
    spec = load_spec_file(CORPUS_DIR / "webhook_retry_race_buggy.yaml")
    res = verify_spec(spec, SearchConfig(strategy="bfs", max_states=1000, max_depth=10, seed=0))
    assert res.violation is not None

    cas = export_agentreplay_cassette(spec, res, created_at="2026-12-28T00:00:00+00:00")
    assert set(cas.keys()) == {
        "id",
        "name",
        "source_trace_id",
        "agent_name",
        "fixtures",
        "chaos_rules",
        "created_at",
    }
    assert cas["id"].startswith("cs_")
    assert cas["source_trace_id"].startswith("tr_")
    assert cas["agent_name"] == "webhook_retry_race_buggy"
    assert len(cas["fixtures"]) == len(res.violation.minimized_trace.steps)

    for idx, fx in enumerate(cas["fixtures"]):
        assert fx["seq"] == idx
        assert fx["span_id"].startswith("sp_")
        assert fx["span_type"] in _VALID_SPAN_TYPES
        assert len(fx["args_hash"]) == 16
        assert fx["tokens_in"] == 0 and fx["tokens_out"] == 0
    assert cas["fixtures"][-1]["error"] is not None
    assert "no_refund_to_paid" in cas["fixtures"][-1]["error"]
    assert any("reorder" in fx["chaos_applied"] for fx in cas["fixtures"])

    # 0-step initial state violation emits clean single-span OTLP & single-fixture Cassette.
    init_bad = parse_spec_text(
        json.dumps(
            {
                "name": "init_bad",
                "state": {"x": {"type": "int", "initial": 5}},
                "actors": [{"id": "u", "role": "client"}],
                "actions": [{"name": "noop", "actor": "u"}],
                "invariants": [{"name": "x_zero", "expr": "x == 0"}],
            }
        ),
        fmt="json",
    )
    res_init = verify_spec(init_bad)
    otlp_init = json.loads(render_agentreplay_otlp_json(init_bad, res_init))
    assert len(otlp_init["resourceSpans"][0]["scopeSpans"][0]["spans"]) == 1
    assert otlp_init["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"]["code"] == 2
    cas_init = json.loads(render_agentreplay_cassette_json(init_bad, res_init))
    assert len(cas_init["fixtures"]) == 1
    assert cas_init["fixtures"][0]["name"] == "initial_state"
    assert "x_zero" in cas_init["fixtures"][0]["error"]


def test_exporter_rejects_clean_result_and_cli_flags(tmp_path: Path) -> None:
    fixed = load_spec_file(CORPUS_DIR / "payment_idempotency_fixed.yaml")
    res_ok = verify_spec(fixed, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    with pytest.raises(ValueError, match="without a violation"):
        export_agentreplay_otlp(fixed, res_ok)
    with pytest.raises(ValueError, match="without a violation"):
        export_agentreplay_cassette(fixed, res_ok)

    buggy_path = CORPUS_DIR / "payment_idempotency_buggy.yaml"
    otlp_path = tmp_path / "trace.otlp.json"
    cas_path = tmp_path / "trace.cassette.json"
    code = cli_main(
        [
            "verify",
            str(buggy_path),
            "--strategy",
            "bfs",
            "--emit-otlp",
            str(otlp_path),
            "--emit-cassette",
            str(cas_path),
        ]
    )
    assert code == 1
    assert "resourceSpans" in json.loads(otlp_path.read_text(encoding="utf-8"))
    assert "fixtures" in json.loads(cas_path.read_text(encoding="utf-8"))

    # Clean spec skips OTLP / cassette output gracefully.
    skipped_otlp = tmp_path / "skip.otlp.json"
    skipped_cas = tmp_path / "skip.cassette.json"
    assert (
        cli_main(
            [
                "verify",
                str(CORPUS_DIR / "payment_idempotency_fixed.yaml"),
                "--strategy",
                "bfs",
                "--emit-otlp",
                str(skipped_otlp),
                "--emit-cassette",
                str(skipped_cas),
            ]
        )
        == 0
    )
    assert not skipped_otlp.exists()
    assert not skipped_cas.exists()
