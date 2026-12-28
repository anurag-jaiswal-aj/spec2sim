"""Report, Mermaid sequence diagram, and executable pytest regression generators."""

from __future__ import annotations

import json
import re
from pathlib import Path

from spec2sim.engine import Trace, TraceStep
from spec2sim.ir import SimSpec
from spec2sim.search import SearchResult

_MERMAID_BAD_RE = re.compile(r'[\x00-\x1f\x7f\u2028\u2029"\'<>{}\[\]`%;\\]+')
_MERMAID_ARROW_RE = re.compile(r"-{2,}>?|-{1,}>|<+-{1,}")
_PY_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")


def _safe_mermaid_label(text: str, max_len: int = 80) -> str:
    cleaned = _MERMAID_BAD_RE.sub(" ", text)
    cleaned = _MERMAID_ARROW_RE.sub(" to ", cleaned)
    cleaned = cleaned.replace("#", "step ")
    cleaned = cleaned.replace(":", "=")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _safe_comment_line(text: str, max_len: int = 300) -> str:
    """Strip newlines/control characters so text is inert inside a Python '#' comment."""
    cleaned = re.sub(r"[\x00-\x1f\x7f\u2028\u2029]+", " ", text).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _safe_mermaid_id(name: str) -> str:
    safe = _PY_IDENT_RE.sub("_", name).strip("_")
    return safe or "node"


def _safe_py_ident(name: str) -> str:
    safe = _PY_IDENT_RE.sub("_", name.lower()).strip("_")
    if not safe or safe[0].isdigit():
        safe = f"case_{safe}"
    return safe


def render_json_report(result: SearchResult) -> str:
    """Serialize a SearchResult deterministically as formatted JSON."""
    return json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=False) + "\n"


def render_mermaid_sequence(spec: SimSpec, trace: Trace) -> str:
    """Render a minimized or raw trace as a Mermaid sequenceDiagram."""
    lines = ["sequenceDiagram"]
    actor_ids: dict[str, str] = {}
    used_mids: set[str] = set()
    for actor in spec.actors:
        base_mid = f"actor_{_safe_mermaid_id(actor.id)}"
        mid = base_mid
        suffix = 2
        while mid.lower() in used_mids:
            mid = f"{base_mid}_{suffix}"
            suffix += 1
        used_mids.add(mid.lower())
        actor_ids[actor.id] = mid
        role_label = _safe_mermaid_label(f"{actor.id} ({actor.role})")
        lines.append(f'    participant {mid} as "{role_label}"')

    has_fault_or_net = any(
        s.kind.startswith("fault_") or s.channel is not None for s in trace.steps
    )
    net_mid = "net_router"
    while net_mid.lower() in used_mids:
        net_mid += "_x"
    if has_fault_or_net:
        lines.append(f'    participant {net_mid} as "network / fault injector"')

    if not trace.steps:
        lines.append(
            "    Note over " + next(iter(actor_ids.values())) + ": Initial state violation"
        )
        return "\n".join(lines) + "\n"

    for step in trace.steps:
        _append_mermaid_step(lines, actor_ids, net_mid, step)
    return "\n".join(lines) + "\n"


def _append_mermaid_step(
    lines: list[str],
    actor_ids: dict[str, str],
    net_mid: str,
    step: TraceStep,
) -> None:
    prefix = f"step {step.index} t={step.clock_before}"
    if step.clock_after != step.clock_before:
        prefix += f" to {step.clock_after}"

    if step.kind == "action":
        actor_mid = actor_ids.get(step.actor or "", net_mid)
        params_str = ", ".join(f"{k}={v}" for k, v in sorted(step.params.items()))
        action_label = step.action or "action"
        if params_str:
            action_label = f"{action_label}({params_str})"
        if step.channel is not None:
            tag = " [REORDERED]" if step.reordered else ""
            msg_desc = f"{step.msg_kind or 'msg'}#{step.msg_id}"
            label = _safe_mermaid_label(f"{prefix} {msg_desc} -> {action_label}{tag}")
            lines.append(f"    {net_mid}->>{actor_mid}: {label}")
        else:
            label = _safe_mermaid_label(f"{prefix} {action_label}")
            lines.append(f"    {actor_mid}->>{actor_mid}: {label}")
    elif step.kind == "fault_drop":
        label = _safe_mermaid_label(
            f"{prefix} FAULT DROP msg#{step.msg_id} ({step.msg_kind}) on {step.channel}"
        )
        lines.append(f"    {net_mid}--x{net_mid}: {label}")
    elif step.kind == "fault_duplicate":
        label = _safe_mermaid_label(
            f"{prefix} FAULT DUPLICATE msg#{step.msg_id} ({step.msg_kind}) on {step.channel}"
        )
        lines.append(f"    {net_mid}->>{net_mid}: {label}")
    elif step.kind == "fault_delay":
        label = _safe_mermaid_label(
            f"{prefix} FAULT DELAY msg#{step.msg_id} +{step.delay_by or 1} on {step.channel}"
        )
        lines.append(f"    {net_mid}->>{net_mid}: {label}")


def render_markdown_report(spec: SimSpec, result: SearchResult) -> str:
    """Render an honest, trace-grounded Markdown report (no unverified claims)."""
    lines = [
        f"# Spec2Sim Report: `{spec.name}`",
        "",
        f"- **Status:** `{result.status}` (bounded={result.bounded})",
        f"- **Strategy / Seed:** `{result.strategy}` / `{result.seed}`",
        f"- **Explored:** {result.states_explored} states, "
        f"{result.transitions_evaluated} transitions, max depth {result.max_depth_reached}",
        f"- **Elapsed:** {result.elapsed_ms:.2f} ms",
    ]
    if result.limits_hit:
        limits_str = ", ".join(f"`{lim}`" for lim in result.limits_hit)
        lines.append(f"- **Bounds/Limits Hit:** {limits_str}")
    else:
        lines.append("- **Bounds/Limits Hit:** none")

    if result.status == "exhausted" and not result.coverage.actions_hit:
        lines.extend(
            [
                "",
                "> WARNING — VACUOUS CHECK: 0 actions were executed (all actions unhit).",
                "> Verify initial state values (e.g. plain `'draft'` vs expression `\"'draft'\"`) "
                "and guards.",
            ]
        )
    elif result.status == "exhausted":
        lines.extend(
            [
                "",
                "> Bounded check only: no invariant violation was found within the explored",
                "> state/depth/channel bounds above. This is not an unbounded proof.",
            ]
        )
    elif result.status in ("limit_reached", "timeout"):
        lines.extend(
            [
                "",
                "> Inconclusive: search stopped due to resource/time bounds before exhausting",
                "> the reachable state space.",
            ]
        )

    lines.extend(["", "## Coverage", ""])
    lines.append(
        "- **Actions hit:** " + (", ".join(f"`{a}`" for a in result.coverage.actions_hit) or "none")
    )
    if result.coverage.actions_unhit:
        lines.append(
            "- **Actions unhit:** " + ", ".join(f"`{a}`" for a in result.coverage.actions_unhit)
        )
    lines.append(
        "- **Faults exercised:** "
        + (", ".join(f"`{f}`" for f in result.coverage.faults_exercised) or "none")
    )
    lines.append(f"- **Reordered deliveries observed:** {result.coverage.reorders_exercised}")

    if result.violation is not None:
        vio = result.violation
        trace = vio.minimized_trace
        lines.extend(
            [
                "",
                "## Counterexample Witness",
                "",
                f"- **Invariant:** `{vio.info.invariant}` ({vio.info.kind}, "
                f"severity=`{vio.info.severity}`)",
                f"- **Reason:** `{vio.info.reason}`",
                f"- **Detail:** {vio.info.detail}",
            ]
        )
        if vio.shrink_stats is not None:
            st = vio.shrink_stats
            lines.append(
                f"- **Shrunk:** {st.original_len} -> {st.minimized_len} steps "
                f"({st.attempts} attempts, hit_budget={st.hit_budget})"
            )
        lines.extend(["", "### Minimal Trace", ""])
        if not trace.steps:
            lines.append("Violated in the initial state (0 steps).")
        else:
            for s in trace.steps:
                if s.kind == "action":
                    params = ", ".join(f"{k}={v!r}" for k, v in sorted(s.params.items()))
                    suffix = f" ({params})" if params else ""
                    extra = f" — {s.note}" if s.note else ""
                    lines.append(
                        f"{s.index}. `[t={s.clock_before}->{s.clock_after}]` "
                        f"**{s.actor}** `.{s.action}`{suffix}{extra}"
                    )
                else:
                    lines.append(
                        f"{s.index}. `[t={s.clock_before}->{s.clock_after}]` "
                        f"**{s.kind.upper()}** — {s.note}"
                    )
        lines.extend(
            [
                "",
                "```mermaid",
                render_mermaid_sequence(spec, trace).rstrip(),
                "```",
            ]
        )

    warnings = spec.structural_warnings()
    if warnings:
        lines.extend(["", "## Spec Warnings & Open Ambiguities", ""])
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def render_pytest_regression(
    spec: SimSpec,
    result: SearchResult,
    *,
    mode: str = "regression",
) -> str:
    """Emit a self-contained pytest file generated from a verified violation witness.

    In ``mode="regression"`` the test FAILS while the embedded counterexample still
    violates the invariant and PASSES once the spec is fixed (either blocking the
    sequence or satisfying the invariant). In ``mode="witness"`` it asserts the
    counterexample still reproduces (useful for pinning corpus regressions).
    """
    if result.violation is None:
        raise ValueError("Cannot generate pytest regression file without a violation")
    if mode not in ("regression", "witness"):
        raise ValueError(f"Unsupported pytest generation mode: {mode!r}")

    vio = result.violation
    inv_name = vio.info.invariant
    fn_suffix = _safe_py_ident(f"{spec.name}_{inv_name}")
    # Encode JSON as safe Python string literal via json.dumps + repr to avoid injection.
    spec_json_literal = repr(json.dumps(spec.model_dump(mode="json"), sort_keys=True))
    trace_json_literal = repr(
        json.dumps(vio.minimized_trace.model_dump(mode="json"), sort_keys=True)
    )
    inv_literal = repr(inv_name)
    safe_inv_comment = _safe_comment_line(inv_name)
    safe_detail_comment = _safe_comment_line(vio.info.detail)

    if mode == "regression":
        body = f"""def test_regression_{fn_suffix}() -> None:
    \"\"\"Generated by Spec2Sim. Fails on buggy spec; passes once invariant holds.\"\"\"
    spec = parse_spec_text(_SPEC_JSON, fmt="json")
    trace = Trace.model_validate_json(_TRACE_JSON)
    compiled = compile_spec(spec)
    try:
        directives = trace_to_directives(compiled, trace) if trace.steps else []
    except ReplayError:
        # Original trace is no longer applicable after spec changes.
        return
    replayed = replay_directives(compiled, directives)
    if replayed is None:
        # Sequence is now blocked by guards/channel rules after fixing the spec.
        return
    _, vio = replayed
    assert vio is None or vio.invariant != _TARGET_INVARIANT, (
        f"Counterexample still violates {{_TARGET_INVARIANT}}: {{vio}}"
    )
"""
    else:
        body = f"""def test_witness_{fn_suffix}() -> None:
    \"\"\"Generated by Spec2Sim. Asserts the minimized witness replays strictly.\"\"\"
    spec = parse_spec_text(_SPEC_JSON, fmt="json")
    trace = Trace.model_validate_json(_TRACE_JSON)
    compiled = compile_spec(spec)
    vio = verify_trace_strict(compiled, trace, expected_invariant=_TARGET_INVARIANT)
    assert vio is not None and vio.invariant == _TARGET_INVARIANT
"""

    imports = (
        "from spec2sim.engine import (\n"
        "    ReplayError,\n"
        "    compile_spec,\n"
        "    replay_directives,\n"
        "    trace_to_directives,\n"
        ")\n"
        if mode == "regression"
        else "from spec2sim.engine import compile_spec, verify_trace_strict\n"
    )
    return (
        '"""Auto-generated Spec2Sim counterexample test."""\n\n'
        f"# Invariant: {safe_inv_comment}\n"
        f"# Detail: {safe_detail_comment}\n"
        f"# Trace steps: {len(vio.minimized_trace.steps)}\n\n"
        "from __future__ import annotations\n\n"
        "from spec2sim.engine import Trace\n"
        f"{imports}"
        "from spec2sim.ir import parse_spec_text\n\n"
        f"_SPEC_JSON = {spec_json_literal}\n"
        f"_TRACE_JSON = {trace_json_literal}\n"
        f"_TARGET_INVARIANT = {inv_literal}\n\n\n"
        f"{body}"
    )


def write_text_file(path: Path, content: str) -> None:
    """Create parent directories if needed and write UTF-8 text output safely."""
    raw = str(path)
    if "\x00" in raw:
        raise ValueError("Output path must not contain NUL bytes")
    if path.exists() and not path.is_file():
        raise ValueError(f"Output path exists and is not a regular file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
