"""Offline fixture tests for prose compilation, grounding, and bounded CEGIS loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from spec2sim.bench import CORPUS_DIR
from spec2sim.cli import main as cli_main
from spec2sim.compiler import (
    DEFAULT_GEMINI_MODEL,
    CompileFailedError,
    FixtureBackend,
    GeminiBackend,
    LLMCallError,
    LLMConfig,
    compile_prose_to_spec,
    propose_and_verify_cegis,
    resolve_model,
    split_markdown_clauses,
    verify_source_grounding,
)
from spec2sim.compiler.backend import _redact
from spec2sim.ir import load_spec_file, parse_spec_text
from spec2sim.search import SearchConfig

_SAMPLE_PROSE = """# Payment Service

Clients submit a charge request once per order over an unreliable network
that may duplicate messages.

## Processing

The payment gateway increments the charge count when processing a charge message.
It must never charge the same order more than once.
"""


def _valid_draft_dict(*, quote_ok: bool = True, spoof_clauses: bool = False) -> dict[str, Any]:
    draft: dict[str, Any] = {
        "schema_version": "1",
        "name": "prose_payment",
        "description": "Compiled from prose",
        "state": {
            "submitted": {"type": "bool", "initial": False},
            "charges": {"type": "int", "initial": 0, "min": 0},
        },
        "actors": [
            {"id": "client", "role": "client"},
            {"id": "gateway", "role": "server"},
        ],
        "channels": [
            {"name": "net", "delivery": "unordered", "allow_duplicate": True, "max_inflight": 4}
        ],
        "actions": [
            {
                "name": "submit",
                "actor": "client",
                "confidence": "explicit",
                "source": {
                    "clause_id": "c1",
                    "quote": "submit a charge request once per order"
                    if quote_ok
                    else "invented quote not in spec",
                },
                "guard": "not submitted",
                "effects": [
                    {"op": "set", "var": "submitted", "value": "true"},
                    {"op": "send", "channel": "net", "kind": "charge"},
                ],
            },
            {
                "name": "charge",
                "actor": "gateway",
                "confidence": "inferred",
                "on_message": {"channel": "net", "kind": "charge"},
                "effects": [{"op": "set", "var": "charges", "value": "charges + 1"}],
            },
        ],
        "invariants": [
            {
                "name": "at_most_once",
                "kind": "safety",
                "severity": "critical",
                "confidence": "explicit",
                "source": {
                    "clause_id": "c2",
                    "quote": "never charge the same order more than once",
                },
                "expr": "charges <= 1",
            }
        ],
        "ambiguities": [{"id": "amb1", "description": "Idempotency key format not specified."}],
    }
    if spoof_clauses:
        draft["source_clauses"] = [
            {"id": "c1", "line_start": 999, "line_end": 999, "text": "SPOOFED"}
        ]
    return draft


def test_clause_splitter_bounds_and_line_numbers() -> None:
    clauses = split_markdown_clauses(_SAMPLE_PROSE)
    assert [c.id for c in clauses] == ["c1", "c2"]
    assert clauses[0].heading == "Payment Service"
    assert clauses[0].line_start == 3
    assert clauses[0].line_end == 4
    assert clauses[1].heading == "Processing"
    assert clauses[1].line_start == 8
    assert clauses[1].line_end == 9

    with pytest.raises(ValueError, match="empty"):
        split_markdown_clauses("   \n  ")
    with pytest.raises(ValueError, match="headings only"):
        split_markdown_clauses("# Title\n## Subtitle\n")
    with pytest.raises(ValueError, match="exceeds limit"):
        split_markdown_clauses("x" * 300_000)


def test_prose_compile_repair_grounding_and_spoof_prevention() -> None:
    # Attempt 1: duplicate JSON key / bad syntax; Attempt 2: hallucinated quote;
    # Attempt 3: valid grounded spec with spoofed source_clauses that must be overwritten.
    bad_json = '{"schema_version": "1", "name": "a", "name": "dup"}'
    bad_quote = json.dumps(_valid_draft_dict(quote_ok=False))
    good_fenced = "```json\n" + json.dumps(_valid_draft_dict(spoof_clauses=True)) + "\n```"

    backend = FixtureBackend([bad_json, bad_quote, good_fenced], max_calls=3)
    res = compile_prose_to_spec(_SAMPLE_PROSE, backend, max_repair_rounds=2)

    assert res.attempts == 3
    assert backend.calls_used == 3
    assert len(res.diagnostics) == 2
    assert "Duplicate JSON key" in res.diagnostics[0]
    assert "not found verbatim" in res.diagnostics[1]
    assert "not found verbatim" in backend.prompts[2]
    # Deterministically attached line numbers overwrite any spoofed LLM source_clauses!
    assert res.spec.source_clauses[0].line_start == 3
    assert res.spec.source_clauses[0].text != "SPOOFED"
    assert any("inferred" in w for w in res.warnings)
    assert any("amb1" in w for w in res.warnings)
    assert verify_source_grounding(res.spec, list(res.spec.source_clauses)) == []


def test_prose_compile_rejects_ungrounded_after_budget() -> None:
    bad_quote = json.dumps(_valid_draft_dict(quote_ok=False))
    backend = FixtureBackend([bad_quote, bad_quote], max_calls=2)
    with pytest.raises(CompileFailedError, match="after 2 attempt"):
        compile_prose_to_spec(_SAMPLE_PROSE, backend, max_repair_rounds=1)
    assert backend.calls_used == 2


def test_cegis_skips_llm_when_decided_and_filters_hallucinated_hints() -> None:
    # Already decided (exhausted) -> zero LLM calls!
    fixed = load_spec_file(CORPUS_DIR / "payment_idempotency_fixed.yaml")
    unused_backend = FixtureBackend([], max_calls=2)
    cegis_clean = propose_and_verify_cegis(
        fixed,
        unused_backend,
        base_config=SearchConfig(strategy="bfs", max_states=500, max_depth=10),
        max_rounds=2,
    )
    assert cegis_clean.llm_calls_used == 0
    assert cegis_clean.final_result.status == "exhausted"
    assert cegis_clean.stopped_reason == "baseline_exhausted"

    # Force baseline inconclusive (max_states=2 on deep retry storm), then guide with hints.
    deep = load_spec_file(CORPUS_DIR / "deep_retry_storm_buggy.yaml")
    hallucinated_plus_valid = json.dumps(
        {
            "hints": [
                {
                    "target_actions": ["ghost_action"],
                    "target_actors": ["ghost_actor"],
                    "weight": 5.0,
                    "rationale": "hallucinated",
                },
                {
                    "target_actions": ["call_and_fail", "tick"],
                    "prefer_faults": False,
                    "weight": 6.0,
                    "rationale": "drive retries and ticks to open breaker",
                },
            ],
            "summary": "push failure counter past breaker threshold",
        }
    )
    backend = FixtureBackend([hallucinated_plus_valid], max_calls=2)
    cegis_inc = propose_and_verify_cegis(
        deep,
        backend,
        base_config=SearchConfig(strategy="bfs", max_states=2, max_depth=14, novelty_runs=20),
        max_rounds=2,
    )
    assert cegis_inc.llm_calls_used == 1
    assert len(cegis_inc.rounds) == 2
    assert len(cegis_inc.rounds[1].hints_rejected) == 1
    assert "ghost_action" in cegis_inc.rounds[1].hints_rejected[0]
    assert len(cegis_inc.rounds[1].hints_used) == 1
    # Never pretends inconclusive became safe!
    assert cegis_inc.final_result.status in ("violated", "limit_reached", "timeout")

    # LLM failure stops gracefully without claiming safe.
    failing_backend = FixtureBackend(["not json"], max_calls=2)
    cegis_err = propose_and_verify_cegis(
        deep,
        failing_backend,
        base_config=SearchConfig(strategy="bfs", max_states=2, max_depth=14),
        max_rounds=2,
    )
    assert cegis_err.stopped_reason.startswith("llm_error_round_1")
    assert cegis_err.final_result.status == "limit_reached"


def test_model_resolution_secret_redaction_and_missing_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SPEC2SIM_MODEL", raising=False)
    assert resolve_model(None) == DEFAULT_GEMINI_MODEL
    monkeypatch.setenv("SPEC2SIM_MODEL", "gemini-helium")
    assert resolve_model(None) == "gemini-helium"
    assert resolve_model("gemini-3.1-flash-lite") == "gemini-3.1-flash-lite"

    secret = "AIzaFakeSecretKey123456"
    assert secret not in _redact(f"auth failed with {secret}", secret)
    assert "[REDACTED]" in _redact(f"auth failed with {secret}", secret)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMCallError, match="GEMINI_API_KEY"):
        GeminiBackend(LLMConfig(dotenv_path=tmp_path / "nonexistent.env"))

    # CLI compile refuses overwrite and fails cleanly without GEMINI_API_KEY.
    prose_file = tmp_path / "design.md"
    prose_file.write_text(_SAMPLE_PROSE, encoding="utf-8")
    existing_out = tmp_path / "spec.yaml"
    existing_out.write_text("existing: true\n", encoding="utf-8")
    assert cli_main(["compile", str(prose_file), "--out", str(existing_out)]) == 2
    assert cli_main(["compile", str(prose_file), "--out", str(tmp_path / "new.yaml")]) == 2

    # Ensure compile_prose_to_spec explicit citation check flags missing clause_id.
    raw = _valid_draft_dict()
    raw["actions"][0].pop("source")
    raw["source_clauses"] = [
        c.model_dump(mode="json") for c in split_markdown_clauses(_SAMPLE_PROSE)
    ]
    ungrounded = parse_spec_text(json.dumps(raw), fmt="json")
    errs = verify_source_grounding(ungrounded, list(ungrounded.source_clauses))
    assert any("lacks a source.clause_id" in e for e in errs)
