"""Deterministic Markdown clause splitter and verbatim quote grounding checker."""

from __future__ import annotations

import re

from spec2sim.ir import SimSpec, SourceClause, SourceRef

MAX_PROSE_BYTES = 262_144
MAX_CLAUSES = 200
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


MAX_CLAUSE_CHARS = 3500


def _split_long_block(text: str, *, max_chars: int = MAX_CLAUSE_CHARS) -> list[str]:
    """Split oversized paragraphs without silently dropping any tail content."""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        cut = remaining.rfind(". ", 0, max_chars)
        if cut < max_chars // 3:
            cut = remaining.rfind(" ", 0, max_chars)
        if cut < 1:
            cut = max_chars
        else:
            cut += 1
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def split_markdown_clauses(text: str) -> list[SourceClause]:
    """Split Markdown prose into indexed SourceClauses with exact 1-based line numbers."""
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_PROSE_BYTES:
        raise ValueError(f"Prose input ({len(encoded)} bytes) exceeds limit ({MAX_PROSE_BYTES})")
    if not text.strip():
        raise ValueError("Prose input must not be empty")

    lines = text.splitlines()
    clauses: list[SourceClause] = []
    heading = ""
    buf: list[str] = []
    buf_start = 1

    def _flush(end_line: int) -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        buf = []
        if not joined:
            return
        for chunk in _split_long_block(joined):
            if len(clauses) >= MAX_CLAUSES:
                raise ValueError(f"Prose input exceeds maximum clause count ({MAX_CLAUSES})")
            clauses.append(
                SourceClause(
                    id=f"c{len(clauses) + 1}",
                    heading=heading[:200],
                    line_start=buf_start,
                    line_end=max(buf_start, end_line),
                    text=chunk,
                )
            )

    for idx, raw_line in enumerate(lines, start=1):
        m = _HEADING_RE.match(raw_line)
        if m:
            _flush(idx - 1)
            heading = m.group(2).strip()
            buf_start = idx + 1
            continue
        if not raw_line.strip():
            _flush(idx - 1)
            buf_start = idx + 1
            continue
        if not buf:
            buf_start = idx
        buf.append(raw_line)

    _flush(len(lines))
    if not clauses:
        raise ValueError("Prose input contains headings only with no clause body text")
    return clauses


def verify_source_grounding(spec: SimSpec, clauses: list[SourceClause]) -> list[str]:
    """Return grounding errors for missing, spoofed, or non-verbatim source citations."""
    clause_map = {c.id: c for c in clauses}
    errors: list[str] = []

    def _check(owner: str, ref: SourceRef | None, confidence: str, *, require_quote: bool) -> None:
        if ref is None or ref.clause_id is None:
            if confidence == "explicit" and require_quote:
                errors.append(
                    f"{owner} is marked 'explicit' but lacks a source.clause_id citation."
                )
            return
        clause = clause_map.get(ref.clause_id)
        if clause is None:
            errors.append(f"{owner} cites unknown clause_id {ref.clause_id!r}.")
            return
        if ref.line_start is not None and ref.line_start != clause.line_start:
            errors.append(
                f"{owner} line_start={ref.line_start} mismatches clause "
                f"{ref.clause_id!r} line_start={clause.line_start}."
            )
        if ref.line_end is not None and ref.line_end != clause.line_end:
            errors.append(
                f"{owner} line_end={ref.line_end} mismatches clause "
                f"{ref.clause_id!r} line_end={clause.line_end}."
            )
        if not ref.quote.strip():
            if confidence == "explicit" or require_quote:
                errors.append(f"{owner} cites clause {ref.clause_id!r} without a verbatim quote.")
            return
        q_norm = _norm_ws(ref.quote).lower()
        c_norm = _norm_ws(clause.text).lower()
        c_tokens = re.findall(r"[a-z0-9]+", c_norm)
        alnum_tokens = re.findall(r"[a-z0-9]+", q_norm)
        alnum_chars = sum(len(t) for t in alnum_tokens)
        clause_is_tiny = len(c_tokens) < 2 or sum(len(t) for t in c_tokens) < 6
        if not clause_is_tiny and (len(alnum_tokens) < 2 or alnum_chars < 6):
            errors.append(
                f"{owner} quote {ref.quote!r} is too short to ground against clause "
                f"{ref.clause_id!r} (need >= 2 alphanumeric tokens totaling >= 6 chars)."
            )
            return
        if q_norm not in c_norm:
            errors.append(
                f"{owner} quote {ref.quote!r} was not found verbatim in clause {ref.clause_id!r}."
            )

    for actor in spec.actors:
        _check(f"actor {actor.id!r}", actor.source, "explicit", require_quote=False)
    for act in spec.actions:
        _check(f"action {act.name!r}", act.source, act.confidence, require_quote=True)
    for inv in spec.invariants:
        _check(f"invariant {inv.name!r}", inv.source, inv.confidence, require_quote=True)
    for amb in spec.ambiguities:
        _check(f"ambiguity {amb.id!r}", amb.source, "inferred", require_quote=False)
    return errors
