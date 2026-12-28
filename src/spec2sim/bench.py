"""Seeded corpus benchmark runner producing honest caught/missed metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from spec2sim.ir import load_spec_file
from spec2sim.search import SearchConfig, SearchStatus, SearchStrategy, verify_spec

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"

OutcomeLabel = Literal["caught", "missed", "clean", "false_positive", "inconclusive", "wrong_inv"]


class CorpusEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    domain: str
    expected_status: Literal["violated", "exhausted"]
    expected_invariant: str | None = None
    preferred_strategy: SearchStrategy | None = None


class BenchCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    spec_name: str
    domain: str
    strategy_used: SearchStrategy
    expected_status: Literal["violated", "exhausted"]
    expected_invariant: str | None
    actual_status: SearchStatus
    actual_invariant: str | None
    outcome: OutcomeLabel
    states_explored: int
    raw_trace_len: int | None
    minimized_trace_len: int | None
    elapsed_ms: float
    limits_hit: tuple[str, ...]


class BenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: str
    max_states: int
    max_depth: int
    seed: int
    total_cases: int
    caught: int
    missed: int
    clean: int
    false_positives: int
    inconclusive: int
    wrong_invariant: int
    total_elapsed_ms: float
    cases: tuple[BenchCaseResult, ...]


def load_corpus_manifest(corpus_dir: Path | None = None) -> list[CorpusEntry]:
    root = corpus_dir or CORPUS_DIR
    manifest_path = root / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if type(raw) is not list:
        raise ValueError(f"Corpus manifest must be a JSON array: {manifest_path}")
    return [CorpusEntry.model_validate(item) for item in raw]


def _classify(entry: CorpusEntry, status: SearchStatus, inv: str | None) -> OutcomeLabel:
    if entry.expected_status == "violated":
        if status == "violated":
            if entry.expected_invariant is None or inv == entry.expected_invariant:
                return "caught"
            return "wrong_inv"
        if status in ("limit_reached", "timeout"):
            return "inconclusive"
        return "missed"
    # Expected clean/exhausted.
    if status == "exhausted":
        return "clean"
    if status == "violated":
        return "false_positive"
    return "inconclusive"


def run_benchmark(
    config: SearchConfig | None = None,
    *,
    corpus_dir: Path | None = None,
) -> BenchmarkReport:
    """Execute the seeded corpus under ``config`` and report honest counts."""
    eff_cfg = config or SearchConfig(strategy="hybrid", max_states=10_000, max_depth=16, seed=0)
    root = corpus_dir or CORPUS_DIR
    entries = load_corpus_manifest(root)

    results: list[BenchCaseResult] = []
    counts: dict[OutcomeLabel, int] = {
        "caught": 0,
        "missed": 0,
        "clean": 0,
        "false_positive": 0,
        "inconclusive": 0,
        "wrong_inv": 0,
    }
    total_ms = 0.0

    for entry in entries:
        spec = load_spec_file(root / entry.file)
        case_cfg = eff_cfg
        if eff_cfg.strategy == "hybrid" and entry.preferred_strategy is not None:
            case_cfg = eff_cfg.model_copy(update={"strategy": entry.preferred_strategy})
        res = verify_spec(spec, case_cfg)
        actual_inv = res.violation.info.invariant if res.violation is not None else None
        raw_len = len(res.violation.raw_trace.steps) if res.violation is not None else None
        min_len = len(res.violation.minimized_trace.steps) if res.violation is not None else None
        label = _classify(entry, res.status, actual_inv)
        counts[label] += 1
        total_ms += res.elapsed_ms
        results.append(
            BenchCaseResult(
                file=entry.file,
                spec_name=spec.name,
                domain=entry.domain,
                strategy_used=case_cfg.strategy,
                expected_status=entry.expected_status,
                expected_invariant=entry.expected_invariant,
                actual_status=res.status,
                actual_invariant=actual_inv,
                outcome=label,
                states_explored=res.states_explored,
                raw_trace_len=raw_len,
                minimized_trace_len=min_len,
                elapsed_ms=res.elapsed_ms,
                limits_hit=res.limits_hit,
            )
        )

    return BenchmarkReport(
        strategy=eff_cfg.strategy,
        max_states=eff_cfg.max_states,
        max_depth=eff_cfg.max_depth,
        seed=eff_cfg.seed,
        total_cases=len(results),
        caught=counts["caught"],
        missed=counts["missed"],
        clean=counts["clean"],
        false_positives=counts["false_positive"],
        inconclusive=counts["inconclusive"],
        wrong_invariant=counts["wrong_inv"],
        total_elapsed_ms=round(total_ms, 3),
        cases=tuple(results),
    )


def format_benchmark_table(report: BenchmarkReport) -> str:
    """Render a compact, readable summary table for CLI output."""
    has_override = any(c.strategy_used != report.strategy for c in report.cases)
    strat_hdr = (
        f"{report.strategy} (per-case override shown in STRAT)" if has_override else report.strategy
    )
    lines = [
        f"Spec2Sim Benchmark (strategy={strat_hdr}, max_states={report.max_states}, "
        f"max_depth={report.max_depth}, seed={report.seed})",
        "",
        f"{'SPEC':<34} {'STRAT':<8} {'EXPECTED':<10} {'ACTUAL':<12} {'OUTCOME':<14} "
        f"{'STATES':>7} {'TRACE':>8} {'MS':>7}",
        "-" * 108,
    ]
    for c in report.cases:
        trace_str = (
            f"{c.raw_trace_len}->{c.minimized_trace_len}"
            if c.raw_trace_len is not None and c.minimized_trace_len is not None
            else "-"
        )
        lines.append(
            f"{c.spec_name:<34} {c.strategy_used:<8} {c.expected_status:<10} "
            f"{c.actual_status:<12} {c.outcome:<14} {c.states_explored:>7} "
            f"{trace_str:>8} {c.elapsed_ms:>7.1f}"
        )
        if c.outcome in ("missed", "inconclusive", "wrong_inv") and c.limits_hit:
            lines.append(f"    limits_hit: {', '.join(c.limits_hit)}")
    lines.extend(
        [
            "-" * 108,
            f"Summary: total={report.total_cases} caught={report.caught} missed={report.missed} "
            f"clean={report.clean} false_positives={report.false_positives} "
            f"inconclusive={report.inconclusive} wrong_inv={report.wrong_invariant} "
            f"elapsed={report.total_elapsed_ms:.1f}ms",
            "Note: 'clean' means bounded exhaustion within configured limits, not unbounded proof.",
        ]
    )
    return "\n".join(lines) + "\n"
