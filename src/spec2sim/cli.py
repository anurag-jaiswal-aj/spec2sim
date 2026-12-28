"""Developer CLI for Spec2Sim."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

import yaml

from spec2sim.bench import format_benchmark_table, run_benchmark
from spec2sim.compiler import (
    DEFAULT_GEMINI_MODEL,
    CompileFailedError,
    GeminiBackend,
    LLMCallError,
    LLMConfig,
    compile_prose_to_spec,
    propose_and_verify_cegis,
    resolve_model,
)
from spec2sim.compiler.clauses import MAX_PROSE_BYTES
from spec2sim.exporters import render_agentreplay_cassette_json, render_agentreplay_otlp_json
from spec2sim.ir import SpecValidationError, load_spec_file
from spec2sim.report import (
    render_json_report,
    render_markdown_report,
    render_mermaid_sequence,
    render_pytest_regression,
    write_text_file,
)
from spec2sim.search import SearchConfig, SearchStrategy, verify_spec


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spec2sim",
        description=(
            "Compile system specs into sandboxed state machines, verify invariants "
            "with bounded search and fault injection, and emit minimized counterexamples."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Validate a SimSpec YAML/JSON file strictly.")
    p_check.add_argument("spec", type=Path, help="Path to SimSpec .yaml/.yml/.json file.")
    p_check.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 1 if structural warnings or ambiguities exist.",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Verify invariants via bounded model checking and adversarial fault search.",
    )
    p_verify.add_argument("spec", type=Path, help="Path to SimSpec .yaml/.yml/.json file.")
    p_verify.add_argument(
        "--strategy",
        choices=("bfs", "novelty", "hybrid"),
        default="hybrid",
        help="Exploration strategy (default: hybrid).",
    )
    p_verify.add_argument("--max-states", type=int, default=20_000)
    p_verify.add_argument("--max-depth", type=int, default=25)
    p_verify.add_argument("--timeout", type=float, default=10.0)
    p_verify.add_argument("--seed", type=int, default=0)
    p_verify.add_argument("--no-shrink", action="store_true")
    p_verify.add_argument("--out", type=Path, default=None, help="Write JSON report path.")
    p_verify.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Write Markdown report path.",
    )
    p_verify.add_argument(
        "--mermaid",
        type=Path,
        default=None,
        help="Write Mermaid sequenceDiagram path (requires violation).",
    )
    p_verify.add_argument(
        "--emit-pytest",
        type=Path,
        default=None,
        help="Write executable pytest regression test (requires violation).",
    )
    p_verify.add_argument(
        "--emit-otlp",
        type=Path,
        default=None,
        help=(
            "Write AgentReplay-compatible OTLP/JSON ExportTraceServiceRequest (requires violation)."
        ),
    )
    p_verify.add_argument(
        "--emit-cassette",
        type=Path,
        default=None,
        help="Write AgentReplay-compatible Cassette JSON (requires violation).",
    )
    p_verify.add_argument(
        "--pytest-mode",
        choices=("regression", "witness"),
        default="regression",
        help="regression fails on buggy spec/passes once fixed; witness pins reproduction.",
    )
    p_verify.add_argument(
        "--cegis-rounds",
        type=int,
        default=0,
        help="Optional LLM-guided hypothesis rounds when inconclusive (0=offline, default: 0).",
    )
    p_verify.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model override (env SPEC2SIM_MODEL, default: {DEFAULT_GEMINI_MODEL}).",
    )
    p_verify.add_argument(
        "--dotenv",
        type=Path,
        default=Path(".env"),
        help="Optional .env file path for GEMINI_API_KEY (used only with LLM modes).",
    )

    p_compile = sub.add_parser(
        "compile",
        help="Draft a grounded SimSpec YAML from Markdown prose using optional Gemini [llm].",
    )
    p_compile.add_argument("prose", type=Path, help="Path to Markdown specification file.")
    p_compile.add_argument("--out", type=Path, required=True, help="Output SimSpec YAML path.")
    p_compile.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model override (env SPEC2SIM_MODEL, default: {DEFAULT_GEMINI_MODEL}).",
    )
    p_compile.add_argument("--max-repairs", type=int, default=2)
    p_compile.add_argument(
        "--dotenv",
        type=Path,
        default=Path(".env"),
        help="Optional .env file path for GEMINI_API_KEY.",
    )
    p_compile.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Permit overwriting an existing --out file.",
    )

    p_bench = sub.add_parser(
        "bench",
        help="Run the built-in corpus of buggy and patched specs.",
    )
    p_bench.add_argument(
        "--strategy",
        choices=("bfs", "novelty", "hybrid"),
        default="hybrid",
    )
    p_bench.add_argument("--max-states", type=int, default=10_000)
    p_bench.add_argument("--max-depth", type=int, default=16)
    p_bench.add_argument("--timeout", type=float, default=10.0)
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--out", type=Path, default=None, help="Write JSON benchmark report.")
    return parser


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        spec = load_spec_file(args.spec)
    except SpecValidationError as exc:
        print(f"ERROR: invalid spec: {exc}", file=sys.stderr)
        return 2

    warnings = spec.structural_warnings()
    print(
        f"OK: {spec.name} "
        f"(state={len(spec.state)}, actors={len(spec.actors)}, "
        f"channels={len(spec.channels)}, actions={len(spec.actions)}, "
        f"invariants={len(spec.invariants)}, warnings={len(warnings)})"
    )
    for w in warnings:
        print(f"  WARN: {w}")
    return 1 if (args.strict and warnings) else 0


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        spec = load_spec_file(args.spec)
    except SpecValidationError as exc:
        print(f"ERROR: invalid spec: {exc}", file=sys.stderr)
        return 2

    try:
        cfg = SearchConfig(
            strategy=cast(SearchStrategy, args.strategy),
            max_states=args.max_states,
            max_depth=args.max_depth,
            timeout_s=args.timeout,
            seed=args.seed,
            shrink=not args.no_shrink,
        )
    except Exception as exc:
        print(f"ERROR: invalid search configuration: {exc}", file=sys.stderr)
        return 2

    if args.cegis_rounds < 0 or args.cegis_rounds > 5:
        print("ERROR: --cegis-rounds must be between 0 and 5", file=sys.stderr)
        return 2

    if args.cegis_rounds > 0:
        try:
            backend = GeminiBackend(
                LLMConfig(
                    model=resolve_model(args.model),
                    max_calls=args.cegis_rounds,
                    dotenv_path=args.dotenv,
                )
            )
        except LLMCallError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        cegis = propose_and_verify_cegis(
            spec, backend, base_config=cfg, max_rounds=args.cegis_rounds
        )
        result = cegis.final_result
        print(
            f"CEGIS: rounds={len(cegis.rounds) - 1} llm_calls={cegis.llm_calls_used} "
            f"stopped={cegis.stopped_reason}",
            file=sys.stderr,
        )
    else:
        result = verify_spec(spec, cfg)
    try:
        if args.out is not None:
            write_text_file(args.out, render_json_report(result))
        if args.markdown is not None:
            write_text_file(args.markdown, render_markdown_report(spec, result))

        if result.violation is not None:
            if args.mermaid is not None:
                write_text_file(
                    args.mermaid,
                    render_mermaid_sequence(spec, result.violation.minimized_trace),
                )
            if args.emit_pytest is not None:
                pytest_mode = cast(Literal["regression", "witness"], args.pytest_mode)
                write_text_file(
                    args.emit_pytest,
                    render_pytest_regression(spec, result, mode=pytest_mode),
                )
            if args.emit_otlp is not None:
                write_text_file(args.emit_otlp, render_agentreplay_otlp_json(spec, result))
            if args.emit_cassette is not None:
                write_text_file(args.emit_cassette, render_agentreplay_cassette_json(spec, result))
        elif (
            args.mermaid is not None
            or args.emit_pytest is not None
            or args.emit_otlp is not None
            or args.emit_cassette is not None
        ):
            print(
                "NOTE: no violation found; skipped --mermaid / --emit-pytest / "
                "--emit-otlp / --emit-cassette output.",
                file=sys.stderr,
            )
    except (OSError, ValueError) as exc:
        print(f"ERROR: failed writing output artifact: {exc}", file=sys.stderr)
        return 2

    print(render_markdown_report(spec, result).rstrip())
    if result.status == "exhausted":
        return 0
    if result.status == "violated":
        return 1
    return 3


def _cmd_bench(args: argparse.Namespace) -> int:
    try:
        cfg = SearchConfig(
            strategy=cast(SearchStrategy, args.strategy),
            max_states=args.max_states,
            max_depth=args.max_depth,
            timeout_s=args.timeout,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"ERROR: invalid benchmark configuration: {exc}", file=sys.stderr)
        return 2

    report = run_benchmark(cfg)
    if args.out is not None:
        try:
            write_text_file(args.out, json.dumps(report.model_dump(mode="json"), indent=2) + "\n")
        except (OSError, ValueError) as exc:
            print(f"ERROR: failed writing benchmark report: {exc}", file=sys.stderr)
            return 2
    print(format_benchmark_table(report).rstrip())
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    if args.out.exists() and not args.allow_overwrite:
        print(
            f"ERROR: output file already exists: {args.out} (pass --allow-overwrite to replace)",
            file=sys.stderr,
        )
        return 2
    if not args.prose.exists() or not args.prose.is_file():
        print(f"ERROR: prose file not found: {args.prose}", file=sys.stderr)
        return 2
    try:
        size = args.prose.stat().st_size
        if size > MAX_PROSE_BYTES:
            print(
                f"ERROR: prose file size ({size} bytes) exceeds limit ({MAX_PROSE_BYTES})",
                file=sys.stderr,
            )
            return 2
        with args.prose.open("rb") as fh:
            raw_bytes = fh.read(MAX_PROSE_BYTES + 1)
        if len(raw_bytes) > MAX_PROSE_BYTES:
            print(
                f"ERROR: prose file grew beyond limit ({MAX_PROSE_BYTES} bytes)",
                file=sys.stderr,
            )
            return 2
        markdown_text = raw_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"ERROR: failed reading prose file: {exc}", file=sys.stderr)
        return 2

    try:
        backend = GeminiBackend(
            LLMConfig(
                model=resolve_model(args.model),
                max_calls=args.max_repairs + 1,
                dotenv_path=args.dotenv,
            )
        )
        compiled = compile_prose_to_spec(markdown_text, backend, max_repair_rounds=args.max_repairs)
    except (LLMCallError, CompileFailedError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if isinstance(exc, CompileFailedError):
            for diag in exc.diagnostics:
                print(f"  DIAG: {diag}", file=sys.stderr)
        return 2

    yaml_text = yaml.safe_dump(
        compiled.spec.model_dump(mode="json", exclude_none=True),
        sort_keys=False,
    )
    try:
        write_text_file(args.out, yaml_text)
    except (OSError, ValueError) as exc:
        print(f"ERROR: failed writing output artifact: {exc}", file=sys.stderr)
        return 2
    print(
        f"DRAFTED: {args.out} (model={compiled.model}, attempts={compiled.attempts}, "
        f"warnings={len(compiled.warnings)})"
    )
    print("NOTE: Review inferred actions/invariants and ambiguities before treating as truth.")
    for w in compiled.warnings:
        print(f"  WARN: {w}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        return _cmd_check(args)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "compile":
        return _cmd_compile(args)
    if args.command == "bench":
        return _cmd_bench(args)
    print(f"ERROR: unknown command: {args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
