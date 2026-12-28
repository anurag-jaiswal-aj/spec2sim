"""Neuro-symbolic Markdown-to-SimSpec compiler and hard-capped CEGIS search loop."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from spec2sim.compiler.backend import LLMCallError, StructuredLLMBackend
from spec2sim.compiler.clauses import split_markdown_clauses, verify_source_grounding
from spec2sim.ir import (
    SimSpec,
    SourceClause,
    SpecValidationError,
    parse_json_strict,
    parse_spec_text,
)
from spec2sim.search import SearchConfig, SearchHint, SearchResult, verify_spec

PROSE_DRAFT_SYSTEM = """You are a formal specification compiler for Spec2Sim.
Convert the numbered Markdown design clauses into a single JSON object matching SimSpec v1.

Exact schema shape:
{
  "schema_version": "1",
  "name": "short_snake_case_name",
  "description": "...",
  "state": {
    "var_name": {"type": "bool|int|float|str|list|dict", "initial": false}
  },
  "actors": [
    {"id": "client", "role": "client|server|worker|approver|adversary|environment",
     "adversarial": false,
     "source": {"clause_id": "c1", "quote": "exact substring from c1"}}
  ],
  "channels": [
    {"name": "net", "delivery": "ordered|unordered", "allow_drop": false,
     "allow_duplicate": false, "allow_reorder": false, "max_delay": 0,
     "max_inflight": 8, "max_redeliveries": 2}
  ],
  "actions": [
    {"name": "act_name", "actor": "client",
     "params": {"amt": {"values": [10, 100]}},
     "on_message": {"channel": "net", "kind": "msg_kind"},
     "guard": "true",
     "effects": [
       {"op": "set", "var": "var_name", "value": "expr"},
       {"op": "set_key", "var": "dict_var", "key": "expr", "value": "expr"},
       {"op": "del_key", "var": "dict_var", "key": "expr"},
       {"op": "append", "var": "list_var", "value": "expr", "unique": false},
       {"op": "remove", "var": "list_var", "value": "expr"},
       {"op": "advance_clock", "by": "1"},
       {"op": "send", "channel": "net", "kind": "msg_kind",
        "payload": {"k": "expr"}, "delay": "0"}
     ],
     "confidence": "explicit|inferred",
     "source": {"clause_id": "c1", "quote": "exact substring from c1"}}
  ],
  "invariants": [
    {"name": "inv_name", "kind": "safety|transition|no_deadlock", "severity": "critical|high",
     "expr": "bool expr (transition invariants may use prev.<var>)",
     "confidence": "explicit|inferred",
     "source": {"clause_id": "c1", "quote": "exact substring from c1"}}
  ],
  "assumptions": ["..."],
  "ambiguities": [{"id": "a1", "description": "..."}]
}

Rules:
- Omit "on_message" for non-message actions; omit "params" if no parameters.
- Do NOT include "source_clauses" (attached deterministically by caller).
- Do NOT invent "line_start"/"line_end" inside "source" (omit them; cite clause_id + quote only).
- Every "explicit" action/invariant MUST have a non-empty verbatim "quote" copied exactly from
  its cited clause_id. Mark modeling assumptions as "confidence": "inferred".
- Note the critical difference between JSON literals and expression strings:
  - Plain JSON values (NOT expressions): `state.<var>.initial` (use `"draft"`, `0`,
    `false`, `[]`, `{}` — NEVER `"'draft'"`), and `params.<p>.values`.
  - Expression strings (MUST always be JSON strings!): `guard`, `effects.*.value`,
    `effects.*.key`, `effects.*.by`, `send.delay`, `send.payload.*`, `invariants.*.expr`.
    Example inside `send.payload`: `"version": "1"` (NOT `1`),
    `"status": "'paid'"` (NOT `"paid"`), `"ok": "true"` (NOT `true`).
  - String literals inside expressions use single quotes, e.g. `"'paid'"`.
- Expressions use safe AST syntax only (==, !=, <, <=, >, >=, and, or, not, +, -, *, //, %,
  in, not in, true/false/null, len, min, max, sum, abs, all, any, has_key, get, keys, values,
  count, sorted, clamp, startswith, endswith, coalesce, distinct).
  No eval, no lambdas, no comprehensions, no method calls, no ** power operator.
- Never invent guarantees not stated in the prose; record underspecified rules in "ambiguities".
- Output strictly valid JSON with no markdown fences or commentary."""

# Intentionally omitted in response_format so dynamic maps (state, params, payload)
# are never constrained to empty "{}" objects by grammar-based JSON decoding.
# Strict full validation runs deterministically through SimSpec + verify_source_grounding.
PROSE_DRAFT_SCHEMA: dict[str, Any] | None = None

CEGIS_SYSTEM = """You are an adversarial search-hypothesis proposer for Spec2Sim.
Given a SimSpec and an inconclusive bounded verification summary (limit_reached/timeout),
propose targeted SearchHints pointing the deterministic simulator toward likely corner-case
interleavings (retries, duplicate messages, reordering, expiry races, adversarial actors).
Use ONLY declared action names and actor IDs.
You do NOT decide whether the system is safe or buggy; the symbolic verifier decides.
Output strictly valid JSON matching the schema."""


class HypothesisBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hints: tuple[SearchHint, ...] = Field(default=(), max_length=6)
    summary: str = Field(default="", max_length=500)


class CompileFailedError(RuntimeError):
    """Raised when prose compilation fails validation or grounding after repair budget."""

    def __init__(self, message: str, diagnostics: list[str]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


class ProseCompileResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spec: SimSpec
    model: str
    attempts: int
    diagnostics: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class CEGISRound(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    round_index: int
    hints_used: tuple[SearchHint, ...]
    hints_rejected: tuple[str, ...]
    status: str
    states_explored: int
    elapsed_ms: float
    rationale: str = ""


class CEGISResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    final_result: SearchResult
    rounds: tuple[CEGISRound, ...]
    llm_calls_used: int
    model: str
    stopped_reason: str


def _format_clauses(clauses: list[SourceClause]) -> str:
    blocks = []
    for c in clauses:
        hdr = f" ({c.heading})" if c.heading else ""
        blocks.append(f"[{c.id} lines {c.line_start}-{c.line_end}{hdr}]\n{c.text}")
    return "\n\n".join(blocks)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return stripped


def compile_prose_to_spec(
    markdown_text: str,
    backend: StructuredLLMBackend,
    *,
    max_repair_rounds: int = 2,
) -> ProseCompileResult:
    """Compile Markdown design prose to a strictly validated, source-grounded SimSpec."""
    if max_repair_rounds < 0 or max_repair_rounds > 5:
        raise ValueError("max_repair_rounds must be between 0 and 5")

    clauses = split_markdown_clauses(markdown_text)
    clauses_block = _format_clauses(clauses)
    diagnostics: list[str] = []
    feedback = ""

    for attempt in range(1, max_repair_rounds + 2):
        prompt = f"Source specification clauses:\n\n{clauses_block}"
        if feedback:
            prompt += (
                "\n\nFix these exact validation/grounding errors from your previous draft:\n"
                f"{feedback}"
            )

        raw_text = backend.generate_json(
            system_instruction=PROSE_DRAFT_SYSTEM,
            prompt=prompt,
            schema=PROSE_DRAFT_SCHEMA,
        )
        cleaned = _strip_code_fence(raw_text)
        try:
            payload = parse_json_strict(cleaned)
        except (json.JSONDecodeError, SpecValidationError) as exc:
            err = f"Attempt {attempt}: invalid JSON ({exc})"
            diagnostics.append(err)
            feedback = err
            continue

        if type(payload) is not dict:
            err = f"Attempt {attempt}: root JSON value must be an object"
            diagnostics.append(err)
            feedback = err
            continue

        # Attach deterministic source_clauses computed locally; never trust LLM line numbers.
        payload["source_clauses"] = [c.model_dump(mode="json") for c in clauses]
        try:
            spec = parse_spec_text(json.dumps(payload), fmt="json")
        except SpecValidationError as exc:
            err = f"Attempt {attempt}: SimSpec validation failed: {exc}"
            diagnostics.append(err)
            feedback = err
            continue

        grounding_errors = verify_source_grounding(spec, clauses)
        if grounding_errors:
            err = f"Attempt {attempt}: source grounding failed: " + "; ".join(grounding_errors)
            diagnostics.append(err)
            feedback = "\n".join(f"- {ge}" for ge in grounding_errors)
            continue

        return ProseCompileResult(
            spec=spec,
            model=backend.model_name,
            attempts=attempt,
            diagnostics=tuple(diagnostics),
            warnings=tuple(spec.structural_warnings()),
        )

    raise CompileFailedError(
        f"Failed to compile prose into a valid grounded SimSpec after {max_repair_rounds + 1} "
        "attempt(s).",
        diagnostics=diagnostics,
    )


def _validate_hints(
    spec: SimSpec, batch: HypothesisBatch
) -> tuple[tuple[SearchHint, ...], tuple[str, ...]]:
    valid_actions = {a.name for a in spec.actions}
    valid_actors = {a.id for a in spec.actors}
    kept: list[SearchHint] = []
    rejected: list[str] = []

    for h in batch.hints:
        bad_actions = [a for a in h.target_actions if a not in valid_actions]
        bad_actors = [a for a in h.target_actors if a not in valid_actors]
        if bad_actions or bad_actors:
            rejected.append(
                f"rejected hint ({h.rationale or 'no rationale'}): "
                f"unknown actions={bad_actions}, unknown actors={bad_actors}"
            )
            continue
        kept.append(h)
    return tuple(kept), tuple(rejected)


def propose_and_verify_cegis(
    spec: SimSpec,
    backend: StructuredLLMBackend,
    *,
    base_config: SearchConfig | None = None,
    max_rounds: int = 2,
) -> CEGISResult:
    """Run deterministic verification first; if inconclusive, invoke capped LLM hints."""
    if max_rounds < 0 or max_rounds > 5:
        raise ValueError("max_rounds must be between 0 and 5")

    eff_cfg = base_config or SearchConfig()
    initial_calls = backend.calls_used
    rounds: list[CEGISRound] = []

    # Round 0: pure deterministic baseline (zero LLM calls).
    current = verify_spec(spec, eff_cfg)
    rounds.append(
        CEGISRound(
            round_index=0,
            hints_used=eff_cfg.hints,
            hints_rejected=(),
            status=current.status,
            states_explored=current.states_explored,
            elapsed_ms=current.elapsed_ms,
            rationale="baseline deterministic verification",
        )
    )
    if current.status in ("violated", "exhausted"):
        return CEGISResult(
            final_result=current,
            rounds=tuple(rounds),
            llm_calls_used=backend.calls_used - initial_calls,
            model=backend.model_name,
            stopped_reason=f"baseline_{current.status}",
        )

    schema = HypothesisBatch.model_json_schema()
    spec_summary = {
        "name": spec.name,
        "actors": [a.id for a in spec.actors],
        "actions": [a.name for a in spec.actions],
        "channels": [
            {
                "name": ch.name,
                "allow_drop": ch.allow_drop,
                "allow_duplicate": ch.allow_duplicate,
                "allow_reorder": ch.allow_reorder,
                "max_delay": ch.max_delay,
            }
            for ch in spec.channels
        ],
        "invariants": [{"name": i.name, "kind": i.kind, "expr": i.expr} for i in spec.invariants],
    }

    for r_idx in range(1, max_rounds + 1):
        prompt = json.dumps(
            {
                "spec": spec_summary,
                "previous_status": current.status,
                "limits_hit": list(current.limits_hit),
                "actions_unhit": list(current.coverage.actions_unhit),
                "faults_exercised": list(current.coverage.faults_exercised),
                "reorders_exercised": current.coverage.reorders_exercised,
                "round": r_idx,
            },
            indent=2,
        )
        try:
            raw = backend.generate_json(
                system_instruction=CEGIS_SYSTEM,
                prompt=prompt,
                schema=schema,
            )
            batch = HypothesisBatch.model_validate_json(_strip_code_fence(raw))
        except (LLMCallError, ValueError) as exc:
            return CEGISResult(
                final_result=current,
                rounds=tuple(rounds),
                llm_calls_used=backend.calls_used - initial_calls,
                model=backend.model_name,
                stopped_reason=f"llm_error_round_{r_idx}: {exc}",
            )

        valid_hints, rejected = _validate_hints(spec, batch)
        next_cfg = eff_cfg.model_copy(
            update={
                "strategy": "novelty",
                "seed": eff_cfg.seed + r_idx,
                "hints": valid_hints,
            }
        )
        current = verify_spec(spec, next_cfg)
        rounds.append(
            CEGISRound(
                round_index=r_idx,
                hints_used=valid_hints,
                hints_rejected=rejected,
                status=current.status,
                states_explored=current.states_explored,
                elapsed_ms=current.elapsed_ms,
                rationale=batch.summary,
            )
        )
        if current.status in ("violated", "exhausted"):
            return CEGISResult(
                final_result=current,
                rounds=tuple(rounds),
                llm_calls_used=backend.calls_used - initial_calls,
                model=backend.model_name,
                stopped_reason=f"round_{r_idx}_{current.status}",
            )

    return CEGISResult(
        final_result=current,
        rounds=tuple(rounds),
        llm_calls_used=backend.calls_used - initial_calls,
        model=backend.model_name,
        stopped_reason=f"max_rounds_reached ({max_rounds})",
    )
