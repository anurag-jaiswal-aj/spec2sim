"""Tests for report rendering, Mermaid, pytest generation, CLI, and benchmark corpus."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from spec2sim.bench import CORPUS_DIR, format_benchmark_table, run_benchmark
from spec2sim.cli import main as cli_main
from spec2sim.ir import load_spec_file
from spec2sim.report import (
    render_json_report,
    render_markdown_report,
    render_mermaid_sequence,
    render_pytest_regression,
)
from spec2sim.search import SearchConfig, verify_spec


def test_mermaid_markdown_and_json_honesty() -> None:
    buggy = load_spec_file(CORPUS_DIR / "webhook_retry_race_buggy.yaml")
    res_bug = verify_spec(buggy, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    assert res_bug.status == "violated"
    assert res_bug.violation is not None

    mmd = render_mermaid_sequence(buggy, res_bug.violation.minimized_trace)
    assert mmd.startswith("sequenceDiagram\n")
    assert "participant actor_provider" in mmd
    assert "REORDERED" in mmd

    md = render_markdown_report(buggy, res_bug)
    assert "Counterexample Witness" in md
    assert "no_refund_to_paid" in md
    assert "```mermaid" in md

    parsed_json = json.loads(render_json_report(res_bug))
    assert parsed_json["status"] == "violated"
    assert parsed_json["bounded"] is True

    fixed = load_spec_file(CORPUS_DIR / "webhook_retry_race_fixed.yaml")
    res_ok = verify_spec(fixed, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    assert res_ok.status == "exhausted"
    md_ok = render_markdown_report(fixed, res_ok)
    assert "not an unbounded proof" in md_ok

    res_inc = verify_spec(fixed, SearchConfig(strategy="bfs", max_states=1, max_depth=10))
    assert res_inc.status == "limit_reached"
    md_inc = render_markdown_report(fixed, res_inc)
    assert "Inconclusive" in md_inc

    # Vacuous exhausted check (genuinely 0 actions enabled) MUST warn loudly.
    vac_spec = load_spec_file(CORPUS_DIR / "payment_idempotency_fixed.yaml").model_copy(deep=True)
    vac_json = vac_spec.model_dump(mode="json")
    for act in vac_json["actions"]:
        act["guard"] = "false"
    from spec2sim.ir import parse_spec_text

    res_vac = verify_spec(
        parse_spec_text(json.dumps(vac_json), fmt="json"),
        SearchConfig(strategy="bfs", max_states=100, max_depth=5),
    )
    assert res_vac.status == "exhausted"
    md_vac = render_markdown_report(vac_spec, res_vac)
    assert "VACUOUS CHECK" in md_vac

    # max_depth=0 MUST return limit_reached, NEVER exhausted!
    res_d0 = verify_spec(fixed, SearchConfig(strategy="bfs", max_states=100, max_depth=0))
    assert res_d0.status == "limit_reached"
    assert "max_depth=0" in res_d0.limits_hit


def test_generated_pytest_regression_fails_buggy_and_passes_fixed(tmp_path: Path) -> None:
    buggy = load_spec_file(CORPUS_DIR / "payment_idempotency_buggy.yaml")
    fixed = load_spec_file(CORPUS_DIR / "payment_idempotency_fixed.yaml")
    res_bug = verify_spec(buggy, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    assert res_bug.violation is not None

    # Regression mode: MUST FAIL against buggy spec!
    reg_code = render_pytest_regression(buggy, res_bug, mode="regression")
    reg_file = tmp_path / "test_pay_reg.py"
    reg_file.write_text(reg_code, encoding="utf-8")
    proc_bug = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(reg_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bug.returncode != 0
    assert "no_double_charge" in (proc_bug.stdout + proc_bug.stderr)

    # Swap embedded spec with the fixed spec: regression test MUST PASS!
    buggy_lit = repr(json.dumps(buggy.model_dump(mode="json"), sort_keys=True))
    fixed_lit = repr(json.dumps(fixed.model_dump(mode="json"), sort_keys=True))
    assert buggy_lit in reg_code
    reg_fixed_file = tmp_path / "test_pay_fixed.py"
    reg_fixed_file.write_text(reg_code.replace(buggy_lit, fixed_lit, 1), encoding="utf-8")
    proc_fixed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(reg_fixed_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fixed.returncode == 0, proc_fixed.stdout + proc_fixed.stderr

    # Witness mode: MUST PASS against buggy spec!
    wit_code = render_pytest_regression(buggy, res_bug, mode="witness")
    wit_file = tmp_path / "test_pay_wit.py"
    wit_file.write_text(wit_code, encoding="utf-8")
    proc_wit = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(wit_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_wit.returncode == 0, proc_wit.stdout + proc_wit.stderr

    # Cannot emit pytest without a violation.
    res_ok = verify_spec(fixed, SearchConfig(strategy="bfs", max_states=1000, max_depth=10))
    with pytest.raises(ValueError, match="without a violation"):
        render_pytest_regression(fixed, res_ok)


def test_cli_exit_codes_and_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    buggy_path = CORPUS_DIR / "approval_gate_bypass_buggy.yaml"
    fixed_path = CORPUS_DIR / "approval_gate_bypass_fixed.yaml"

    assert cli_main(["check", str(buggy_path)]) == 0
    assert cli_main(["check", str(tmp_path / "missing.yaml")]) == 2

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    out_mmd = tmp_path / "trace.mmd"
    out_py = tmp_path / "test_repro.py"
    code = cli_main(
        [
            "verify",
            str(buggy_path),
            "--strategy",
            "bfs",
            "--out",
            str(out_json),
            "--markdown",
            str(out_md),
            "--mermaid",
            str(out_mmd),
            "--emit-pytest",
            str(out_py),
        ]
    )
    assert code == 1
    assert out_json.exists() and out_md.exists() and out_mmd.exists() and out_py.exists()
    assert "sequenceDiagram" in out_mmd.read_text(encoding="utf-8")

    # Clean bounded exhaustion -> exit 0.
    assert cli_main(["verify", str(fixed_path), "--strategy", "bfs"]) == 0
    # Inconclusive limit_reached -> exit 3 (never exit 0!).
    assert cli_main(["verify", str(fixed_path), "--strategy", "bfs", "--max-states", "1"]) == 3

    bench_json = tmp_path / "bench.json"
    assert cli_main(["bench", "--max-depth", "16", "--out", str(bench_json)]) == 0
    out_text = capsys.readouterr().out
    assert "Summary:" in out_text
    assert json.loads(bench_json.read_text(encoding="utf-8"))["total_cases"] == 15


def test_benchmark_standard_and_shallow_honesty() -> None:
    std = run_benchmark(SearchConfig(strategy="hybrid", max_states=10_000, max_depth=16, seed=0))
    table = format_benchmark_table(std)
    assert std.total_cases == 15
    assert std.caught == 9, table
    assert std.clean == 6, table
    assert std.missed == 0, table
    assert std.false_positives == 0, table
    assert std.inconclusive == 0, table
    assert std.wrong_invariant == 0, table

    shrink_cases = [c for c in std.cases if c.domain == "shrink_stress"]
    assert len(shrink_cases) == 2
    for sc in shrink_cases:
        assert sc.raw_trace_len is not None and sc.minimized_trace_len is not None
        assert sc.minimized_trace_len < sc.raw_trace_len, table

    # Shallow bound MUST honestly report inconclusive (limit_reached), NEVER false exhausted!
    shallow = run_benchmark(SearchConfig(strategy="bfs", max_states=500, max_depth=4, seed=0))
    deep_case = next(c for c in shallow.cases if c.spec_name == "deep_retry_storm_buggy")
    assert deep_case.actual_status == "limit_reached"
    assert deep_case.outcome == "inconclusive"
    assert "max_depth=4" in deep_case.limits_hit
    assert shallow.missed == 0
    assert shallow.inconclusive >= 3
