"""Tests for X46 projection-only pi run review report (HTML + PDF)."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import pytest

from easyicu.pi_engine import run_review_report as mod
from easyicu.pi_engine.run_review_report import (
    project_run_review_report,
    write_run_review_report,
)
from tests.support.x46_intervals import hidden_intervals

_REPO = Path(__file__).resolve().parents[2]
_CLI = _REPO / "tools/pi_engine/run_review_report.py"
_LAUNCHER = _REPO / "tools/pi_engine/run_engine_pi.sh"
_SHA_A = "a" * 64


def _jwrite(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _make_run(
    root: Path,
    *,
    headless: bool = True,
    cohort_flow: list[dict[str, Any]] | None = None,
    estimates: list[dict[str, Any]] | None = None,
    question: str = "Does enoxaparin/nadroparin affect IABP/LVAD outcomes?",
    run_id: str = "synth_run_alpha",
    min_cell: int = 10,
    round_to: int = 10,
    findings: list[dict[str, Any]] | None = None,
    advisory: dict[str, Any] | None = None,
) -> Path:
    work = root / "work" if headless else root
    rec: dict[str, Any] = {
        "run_id": run_id,
        "engine_config": {"engine": "pi", "min_cell": min_cell, "round_to": round_to},
        "tools_called": (
            {"pe_concepts_search": 2, "pe_methods_cox": 1}
            if headless
            else [
                {"tool": "pe_concepts_search", "guard_status": "passed"},
                {"tool": "pe_methods_cox", "guard_status": "passed"},
            ]
        ),
        "guard_summary": {"passed": 3},
        "confirmations": [
            {
                "point": "study_design",
                "confirmed_by": "system",
                "mode": "headless_auto_accept",
            },
        ],
        "validator_findings": findings
        or [{"severity": "info", "code": "OK_CHECK", "message": "Aggregate check ok."}],
    }
    if not headless:
        rec.update(status="done", ended="2026-11-01T12:00:00+00:00")
    _jwrite(work / "receipts/run_receipt.json", rec)
    _jwrite(
        work / "receipts/deliverables.json",
        {
            "analysis_status": "complete",
            "files": [
                {
                    "path": "deliverables/result_tables.json",
                    "sha256": _SHA_A,
                    "size_bytes": 512,
                }
            ],
        },
    )
    _jwrite(
        work / "receipts/advisory_review.json",
        advisory
        or {
            "advisory_only": True,
            "aggregated_recommendation": "minor_revision",
            "counts": {"minor_revision": 1},
            "critiques": [
                {
                    "reviewer": "methodologist",
                    "recommendation": "minor_revision",
                }
            ],
        },
    )
    spec_path = work / "results/specs/idea_main.json"
    _jwrite(
        spec_path,
        {
            "idea_id": "idea_main",
            "method": {"tool": "pe_methods_cox", "arguments": {}},
            "question": "Compare aggregate outcomes across groups.",
            "estimand": {
                "population_summary": "Adult ICU stays",
                "contrast": "Treated versus untreated groups",
                "measure": "risk difference",
                "intercurrent": "Treatment policy",
            },
        },
    )
    freeze = {
        "event": "freeze",
        "idea_id": "idea_main",
        "sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
    }
    (work / "receipts/discovery.jsonl").write_text(
        json.dumps(freeze) + "\n", encoding="utf-8"
    )
    _jwrite(
        work / "results/result_tables.json",
        {
            "database": "synthetic_demo",
            "question": question,
            "cohort_flow": (
                cohort_flow
                if cohort_flow is not None
                else [
                    {"step": "initial", "n": 120},
                    {"step": "eligible", "n": 80, "excluded": 40},
                ]
            ),
            "estimates": (
                estimates
                if estimates is not None
                else [
                    {
                        "label": "primary_effect",
                        "n": 80,
                        "events": 20,
                        "measure": "risk_difference",
                    }
                ]
            ),
            "definitions": [{"name": "sofa"}],
            "tables": [],
            "figures": [{"id": "f1"}],
        },
    )
    return root


def _snapshot_receipts(root: Path) -> dict[str, int]:
    return {p.name: p.stat().st_mtime_ns for p in (root / "work/receipts").iterdir()}


def test_stub_e2e_report_and_cli(tmp_path: Path) -> None:
    run_root = os.environ.get("X46_SYNTHETIC_RUN_ROOT")
    if not run_root or not os.environ.get("S2432_HARNESS_DIR"):
        pytest.skip(
            "Set a synthetic-only S2432 harness and X46_SYNTHETIC_RUN_ROOT for the launcher."
        )
    base = tmp_path.resolve()
    run_dir = Path(mkdtemp(prefix="x46-", dir=run_root)) / "stub_run"
    out_dir = base / "review_out"
    cli_out = base / "cli_out"
    env = {
        **os.environ,
        "TMPDIR": str(base),
        "PI_ENGINE_PYTHON": sys.executable,
        "PYTHONPATH": f"{_REPO / 'src'}:{_REPO}:{os.environ.get('PYTHONPATH', '')}",
    }
    proc = subprocess.run(
        ["bash", str(_LAUNCHER), "DE1", str(run_dir), "--stub", "--synthetic"],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    before = _snapshot_receipts(run_dir)
    res = write_run_review_report(run_dir, out_dir)
    assert _snapshot_receipts(run_dir) == before

    assert res.authority_class == "engineering_validation_only"
    assert res.publication_authorized is False
    assert res.status == "complete"
    assert res.guard_status == "passed"
    assert res.missing_inputs == []
    assert res.corrupt_inputs == []
    assert len(res.payload_sha256) == 64
    assert res.steps
    assert res.plan_review["specs"]
    assert res.deliverables
    assert res.gates["authority_withheld"] is True

    assert res.html_path is not None
    html_text = Path(res.html_path).read_text(encoding="utf-8")
    assert "engineering_validation_only" in html_text
    assert "Engineering validation only" in html_text
    assert res.payload_sha256 in html_text
    if res.pdf_path is not None:
        assert Path(res.pdf_path).read_bytes().startswith(b"%PDF-")
        assert res.pdf_unavailable is None
    else:
        assert res.pdf_unavailable == "pdf_render_failed"

    cli = subprocess.run(
        [sys.executable, str(_CLI), str(run_dir), "--out", str(cli_out), "--no-pdf"],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0, cli.stderr
    summary = json.loads(cli.stdout)
    assert summary["status"] == "complete"
    assert summary["payload_sha256"] == res.payload_sha256
    assert summary["pdf_unavailable"] == "pdf_disabled"
    assert (cli_out / "review_report.html").is_file()
    assert str(run_dir) not in cli.stdout


def test_hosted_layout_and_integral_float_counts(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path / "hosted",
        headless=False,
        cohort_flow=[{"name": "cohort_all", "n": 40.0}],
        estimates=[{"id": "est_a", "n": 40.0, "events": 20.0}],
    )
    # Move result_tables to deliverables/ fallback location and drop deliverables.json files
    src = run_dir / "results/result_tables.json"
    dst = run_dir / "deliverables/result_tables.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    rec_path = run_dir / "receipts/run_receipt.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["deliverables"] = [
        {"path": "deliverables/result_tables.json", "sha256": _SHA_A, "bytes": 256}
    ]
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    _jwrite(
        run_dir / "receipts/deliverables.json",
        {
            "analysis_status": "not_completed",
            "endpoints": {
                "delivered": ["primary-outcome"],
                "open": ["secondary-outcome"],
            },
        },
    )

    res, md_txt, html_txt = project_run_review_report(run_dir)
    assert res.status == "complete"
    assert res.guard_status == "passed"
    assert res.evidence_counts["cohort_status"] == "present"
    assert res.evidence_counts["cohort_flow"][0]["n"] == 40
    assert [s["tool"] for s in res.steps] == ["pe_concepts_search", "pe_methods_cox"]
    assert res.plan_review["confirmations"] == [
        {
            "point": "study_design",
            "confirmed_by": "system",
            "mode": "headless_auto_accept",
        }
    ]
    spec = res.plan_review["specs"][0]
    assert "Compare aggregate outcomes across groups." not in md_txt + html_txt
    assert spec["tool"] == "pe_methods_cox"
    assert spec["estimand"] == {"measure": "risk difference"}
    assert "Adult ICU stays" not in md_txt + html_txt
    assert res.gates["endpoints"] == {
        "primary-outcome": "delivered",
        "secondary-outcome": "open",
    }
    assert res.deliverables == [{"category": "deliverables"}]
    assert "deliverables/result_tables.json" not in md_txt + html_txt
    assert "Engineering validation only" in md_txt
    assert "engineering_validation_only" in html_txt


def test_hosted_producer_controls_report_completion(tmp_path):
    from easyicu.pi_engine.contracts import EngineConfig, ToolContext
    from easyicu.pi_engine.receipts import RunReceipt

    run = _make_run(tmp_path / "hosted", headless=False)
    ctx = ToolContext(
        "synthetic", "synthetic", run, {}, EngineConfig(), run / "guard.jsonl"
    )
    producer = RunReceipt(ctx, {}, {"pe_methods_cox"})
    producer.record_tool("pe_methods_cox", {"status": "ok", "guard": "passed"})
    pending, _, _ = project_run_review_report(run)
    assert pending.status == "incomplete"
    assert pending.missing_inputs == ["terminal_run_receipt"]
    producer.finish("done")
    finalized, _, _ = project_run_review_report(run)
    assert finalized.status == "complete"
    assert finalized.steps == [{"tool": "pe_methods_cox", "guard_status": "passed"}]


def test_hosted_receipt_cannot_use_headless_completion_defaults(tmp_path):
    run = _make_run(tmp_path / "hosted", headless=False)
    path = run / "receipts/run_receipt.json"
    receipt = json.loads(path.read_text())
    receipt.update(tools_called={"pe_methods_cox": 1})
    receipt.pop("status")
    _jwrite(path, receipt)
    result, _, _ = project_run_review_report(run)
    assert result.status == "incomplete"
    assert result.missing_inputs == ["terminal_run_receipt"]


def test_payload_sha256_deterministic_and_sensitive(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path / "det_run")
    r1, md1, html1 = project_run_review_report(run_dir)
    r2, md2, html2 = project_run_review_report(run_dir)
    assert r1.payload_sha256 == r2.payload_sha256
    assert md1 == md2
    assert html1 == html2

    # Unrelated file does not alter payload_sha256
    (run_dir / "work/unrelated.txt").write_text("ignored", encoding="utf-8")
    r3, _, _ = project_run_review_report(run_dir)
    assert r3.payload_sha256 == r1.payload_sha256

    # Changing any projected input changes payload_sha256
    mutations = [
        ("work/receipts/run_receipt.json", lambda d: d.update({"run_id": "run_v2"})),
        (
            "work/results/result_tables.json",
            lambda d: d.update({"cohort_flow": [{"step": "initial", "n": 200}]}),
        ),
        (
            "work/receipts/advisory_review.json",
            lambda d: d.update({"aggregated_recommendation": "accept"}),
        ),
        (
            "work/receipts/deliverables.json",
            lambda d: d.update({"analysis_status": "partial"}),
        ),
        (
            "work/results/specs/idea_main.json",
            lambda d: d.update({"method": {"tool": "run_logistic"}}),
        ),
    ]
    for rel, mutate in mutations:
        p = run_dir / rel
        orig = p.read_bytes()
        obj = json.loads(orig.decode("utf-8"))
        mutate(obj)
        p.write_text(json.dumps(obj), encoding="utf-8")
        r_mut, _, _ = project_run_review_report(run_dir)
        assert r_mut.payload_sha256 != r1.payload_sha256, rel
        if rel.endswith("idea_main.json"):
            assert r_mut.status == "incomplete"
            assert "frozen_spec" in r_mut.corrupt_inputs
        p.write_bytes(orig)

    disc = run_dir / "work/receipts/discovery.jsonl"
    orig_disc = disc.read_bytes()
    disc.write_text(
        orig_disc.decode("utf-8")
        + json.dumps({"event": "freeze", "idea_id": "idea_extra"})
        + "\n",
        encoding="utf-8",
    )
    r_disc, _, _ = project_run_review_report(run_dir)
    assert r_disc.payload_sha256 != r1.payload_sha256


@pytest.mark.parametrize("body", ["", "{}", '{"tools_called":{},"tools_called":{}}'])
def test_blank_partial_and_duplicate_receipts(tmp_path: Path, body: str) -> None:
    run = _make_run(tmp_path / "run")
    path = "receipts/run_receipt.json"
    (run / "work" / path).write_text(body, encoding="utf-8")
    result, _, page = project_run_review_report(run)
    assert result.status == "incomplete"
    assert "run_receipt" in result.corrupt_inputs and "run_receipt" in page
    assert path not in page


def test_missing_corrupt_symlink_hardlink_fifo_and_invalid_dirs(tmp_path: Path) -> None:
    # Missing / None / blank / file / symlink run_dir
    for bad in (None, "", "   ", tmp_path / "missing_dir"):
        res, _, _ = project_run_review_report(bad)
        assert res.status == "partial"
        assert res.missing_inputs == ["run_dir"]
        assert res.evidence_counts["cohort_status"] == "missing"

    reg_file = tmp_path / "not_a_dir.txt"
    reg_file.write_text("x", encoding="utf-8")
    sym_dir = tmp_path / "sym_run"
    real_dir = _make_run(tmp_path / "real_run")
    sym_dir.symlink_to(real_dir)
    for bad in (reg_file, sym_dir):
        res, _, _ = project_run_review_report(bad)
        assert res.status == "partial"
        assert res.missing_inputs == ["run_dir"]

    # Empty run dir -> all required receipts named in missing_inputs
    empty_dir = tmp_path / "empty_run"
    empty_dir.mkdir()
    r_empty, _, _ = project_run_review_report(empty_dir)
    assert r_empty.status == "incomplete"
    assert set(r_empty.missing_inputs) == {
        "run_receipt",
        "result_tables",
        "deliverables",
        "advisory_review",
    }
    assert r_empty.evidence_counts["cohort_status"] == "missing"

    # Corrupt JSON, non-dict JSON, NaN JSON, corrupt JSONL
    bad_run = _make_run(tmp_path / "corrupt_run")
    (bad_run / "work/receipts/run_receipt.json").write_text("{broken", encoding="utf-8")
    (bad_run / "work/receipts/deliverables.json").write_text("[]", encoding="utf-8")
    (bad_run / "work/results/result_tables.json").write_text(
        '{"cohort_flow": [{"step": "a", "n": NaN}]}', encoding="utf-8"
    )
    (bad_run / "work/receipts/discovery.jsonl").write_text(
        "not-json\n", encoding="utf-8"
    )
    r_corr, _, _ = project_run_review_report(bad_run)
    assert r_corr.status == "incomplete"
    assert set(r_corr.corrupt_inputs) >= {
        "run_receipt",
        "deliverables",
        "result_tables",
        "discovery",
    }

    # Symlink, hardlink, and FIFO inside run_dir -> marked corrupt, never hang/crash
    unsafe_run = _make_run(tmp_path / "unsafe_run")
    outside = tmp_path / "outside.json"
    outside.write_text('{"run_id": "outside"}', encoding="utf-8")
    (unsafe_run / "work/receipts/run_receipt.json").unlink()
    (unsafe_run / "work/receipts/run_receipt.json").symlink_to(outside)
    hard_src = tmp_path / "hard_src.json"
    hard_src.write_text('{"analysis_status": "complete"}', encoding="utf-8")
    (unsafe_run / "work/receipts/deliverables.json").unlink()
    os.link(hard_src, unsafe_run / "work/receipts/deliverables.json")
    fifo_p = unsafe_run / "work/receipts/advisory_review.json"
    fifo_p.unlink()
    os.mkfifo(fifo_p)
    r_unsafe, _, _ = project_run_review_report(unsafe_run)
    assert r_unsafe.status == "incomplete"
    assert set(r_unsafe.corrupt_inputs) >= {
        "run_receipt",
        "deliverables",
        "advisory_review",
    }

    # Invalid out_dir and unsafe existing output target
    for bad_out in (None, "", reg_file, sym_dir):
        r_out = write_run_review_report(real_dir, bad_out, render_pdf=False)
        assert r_out.status == "partial"
        assert r_out.pdf_unavailable == "invalid_out_dir"
        assert r_out.html_path is None

    trap_dir = tmp_path / "trap_out"
    trap_dir.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep-me", encoding="utf-8")
    (trap_dir / "review_report.html").symlink_to(victim)
    r_trap = write_run_review_report(real_dir, trap_dir, render_pdf=False)
    assert r_trap.status == "partial"
    assert r_trap.pdf_unavailable == "write_failed"
    assert victim.read_text(encoding="utf-8") == "keep-me"


def test_real_guard_small_cell_complementary_and_empty_cohort(tmp_path: Path) -> None:
    # min_cell=5 in receipt must be clamped to >=10; complementary suppression 40, 35, 5
    sc_run = _make_run(
        tmp_path / "small_cell",
        min_cell=5,
        cohort_flow=[
            {"step": "total", "n": 40},
            {"step": "group_a", "n": 35},
            {"step": "group_b", "n": 5},
        ],
        estimates=[
            {"label": "primary", "n": 40, "events": 3, "measure": "risk_diff"},
        ],
    )
    out_dir = tmp_path / "small_cell_out"
    res = write_run_review_report(sc_run, out_dir, render_pdf=False)
    assert res.status == "complete"
    assert res.guard_status == "redacted"
    assert res.evidence_counts["cohort_status"] == "suppressed"
    flow_ns = [r["n"] for r in res.evidence_counts["cohort_flow"]]
    # One complement (35, the smallest other cell); 40 stays: it shares only the
    # rounded value of a complement, never an exact small count.
    assert flow_ns == [40, "suppressed", "<10"]
    assert res.evidence_counts["estimates"][0]["events"] == "<10"
    html_txt = Path(res.html_path or "").read_text(encoding="utf-8")
    assert "size | 35" not in html_txt
    assert "size | 5" not in html_txt
    assert "tally | 3" not in html_txt
    assert "&lt;10" in html_txt
    assert "suppressed" in html_txt

    # Empty cohort_flow=[] -> cohort_status="empty", passed (distinct from "missing")
    empty_c = _make_run(tmp_path / "empty_cohort", cohort_flow=[], estimates=[])
    r_ec, _, _ = project_run_review_report(empty_c)
    assert r_ec.guard_status == "passed"
    assert r_ec.evidence_counts["cohort_status"] == "empty"

    # Zero-count cohort -> redacted "<10", never crashes/self-blocks
    zero_c = _make_run(
        tmp_path / "zero_cohort",
        cohort_flow=[{"step": "empty_step", "n": 0}],
        estimates=[],
    )
    r_zc, _, _ = project_run_review_report(zero_c)
    assert r_zc.guard_status == "redacted"
    assert r_zc.evidence_counts["cohort_status"] == "suppressed"
    assert r_zc.evidence_counts["cohort_flow"][0]["n"] == "<10"


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("identifier", {"question": "Check subject_id=987654 outcome"}),
        ("secret", {"question": "Token sk-proj-abcdefghijklmnopqrstuvwxyz123456"}),
        ("iso_date", {"question": "Admitted on 2142-05-14 in ICU"}),
        ("inline_small_cell", {"question": "Subgroup had n=5 patients"}),
        ("private_path", {"question": "Source file /sim/fixture.csv"}),
        ("relative_csv", {"question": "Compare with data/fixture.csv"}),
        ("external_url", {"question": "See https://example.test/reference"}),
        ("standalone_domain", {"question": "See example.test"}),
        ("run_marker", {"question": "Details from synth_run_alpha."}),
        ("unbound_run_marker", {"question": "Compare against run-beta"}),
        ("hidden_basename", {"question": "Compare with .source_history"}),
        ("drive_relative", {"question": "Compare with C:private"}),
        ("subject_measurement", {"question": "Participant weighed 63 kg at intake."}),
        ("authority_claim", {"question": "This study has clinical approval."}),
        (
            "synthetic_individual",
            {"question": "One individual received a synthetic intervention."},
        ),
        (
            "archive_basename",
            {"question": "Input archive synthetic-cohort.7z was staged."},
        ),
        ("marker_variant", {"question": "Compare against run_beta"}),
        (
            "worded_measurement",
            {"question": "The participant weighs sixty-three kilograms."},
        ),
        ("extensionless_path", {"question": "Use the cohort/archive folder"}),
        ("unicode_domain", {"question": "Reference example.测试"}),
        ("bool_count", {"cohort_flow": [{"step": "bad", "n": True}]}),
        (
            "pass2_advisory_leak",
            {
                "advisory": {
                    "advisory_only": True,
                    "aggregated_recommendation": "subject_id=987654",
                    "critiques": [],
                }
            },
        ),
    ],
)
def test_structured_projection_omits_free_text(
    tmp_path: Path, label: str, kwargs: dict[str, Any]
) -> None:
    run_dir = _make_run(tmp_path / f"leak_{label}", **kwargs)
    out_dir = tmp_path / f"out_{label}"
    res = write_run_review_report(run_dir, out_dir, render_pdf=False)
    incomplete = label in ("bool_count", "pass2_advisory_leak")
    assert res.status == ("incomplete" if incomplete else "complete")
    assert res.pdf_unavailable == "pdf_disabled"
    assert res.pdf_path is None and res.html_path is not None
    page = Path(res.html_path).read_text()
    assert "Run review report" in page
    if question := kwargs.get("question"):
        assert question not in page
    assert all(
        token not in page
        for token in (
            "cohort/archive",
            "cohort or archive",
            "subject_id",
            "7z",
            "example.",
            "run_beta",
        )
    )
    if incomplete:
        assert res.corrupt_inputs == [
            "result_tables" if label == "bool_count" else "advisory_review"
        ]


def test_pdf_unavailable_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _make_run(tmp_path / "pdf_fallback")

    def missing(_page):
        raise ImportError("synthetic renderer unavailable")

    monkeypatch.setattr(mod, "_render_html_pdf", missing)
    r_no_tex = write_run_review_report(run_dir, tmp_path / "out_notex")
    assert r_no_tex.status == "complete"
    assert r_no_tex.html_path is not None and Path(r_no_tex.html_path).is_file()
    assert r_no_tex.pdf_path is None
    assert r_no_tex.pdf_unavailable == "pdf_render_failed"
    stale = tmp_path / "out_notex/review_report.pdf"
    stale.write_bytes(b"%PDF-previous")
    assert (
        write_run_review_report(run_dir, stale.parent).pdf_unavailable
        == "pdf_render_failed"
    )
    assert not stale.exists()

    for failure in (
        OSError("synthetic render failure"),
        RuntimeError("synthetic renderer error"),
    ):

        def broken(_page):
            raise failure

        monkeypatch.setattr(mod, "_render_html_pdf", broken)
        result = write_run_review_report(run_dir, tmp_path / "out_fail")
        assert result.html_path is not None and Path(result.html_path).is_file()
        assert result.pdf_path is None
        assert result.pdf_unavailable == "pdf_render_failed"


@pytest.mark.parametrize("denominator", [None, 45, 50])
def test_cohort_attrition_protects_subtraction(
    tmp_path: Path, denominator: int | None
) -> None:
    terminal = {"step": "eligible cohort", "n": 40, "excluded": 5}
    if denominator is not None:
        terminal["denominator"] = denominator
    run = _make_run(
        tmp_path / "synthetic",
        cohort_flow=[
            {"step": "initial cohort", "n": 45},
            terminal,
            {"step": "eligible cohort unchanged", "n": 40},
            {"step": "follow-up cohort", "n": 20, "excluded": 20},
        ],
        estimates=[{"label": "eligible cohort", "n": 40, "events": 20}],
    )
    receipt = run / "work/receipts/run_receipt.json"
    obj = json.loads(receipt.read_text())
    obj["engine_config"]["round_to"] = 10
    _jwrite(receipt, obj)
    tables = run / "work/results/result_tables.json"
    data = json.loads(tables.read_text())
    data["tables"] = [
        {
            "id": "synthetic subgroup table",
            "title": "Synthetic eligible subgroups",
            "columns": ["label", "n"],
            "rows": [["synthetic eligible subgroup", 40.0]],
        }
    ]
    if denominator == 50:
        data["cohort_flow"][0]["n"] = 50
        data["cohort_flow"][1]["excluded"] = None
        data["missing_reasons"] = {
            "cohort_flow.eligible cohort.excluded": {"code": "privacy_suppressed"}
        }
    _jwrite(tables, data)
    res, plain, page = project_run_review_report(run)
    assert res.status == "complete"
    assert res.guard_status == "redacted"
    first, second, unchanged, third = res.evidence_counts["cohort_flow"]
    assert first["n"] == 50  # 45 rounds to 50 at the publication round_to=10
    assert second["n"] == unchanged["n"] == third["excluded"] == "suppressed"
    assert second["excluded"] == ("suppressed" if denominator == 50 else "<10")
    assert "size | 40" not in plain + page
    assert res.evidence_counts["estimates"][0]["n"] == "suppressed"
    assert res.evidence_counts["subgroups"][0]["n"] == "suppressed"
    if denominator == 45:
        pymupdf = pytest.importorskip("pymupdf")
        written = write_run_review_report(run, tmp_path / "report")
        with pymupdf.open(written.pdf_path) as pdf:
            assert "size | 40" not in "".join(p.get_text() for p in pdf)


def _policy_run(tmp_path, flow, estimates, subgroups=(), round_to=10):
    run = _make_run(tmp_path / f"r{round_to}", cohort_flow=flow, estimates=estimates)
    receipt = run / "work/receipts/run_receipt.json"
    obj = json.loads(receipt.read_text())
    obj["engine_config"]["round_to"] = round_to
    _jwrite(receipt, obj)
    tables = run / "work/results/result_tables.json"
    _jwrite(tables, {**json.loads(tables.read_text()), "subgroups": list(subgroups)})
    return project_run_review_report(run)


@pytest.mark.parametrize(
    ("initial", "eligible", "events", "parts", "part_events"),
    [(45, 40, 12, (22, 18), 6), (145, 140, 30, (70, 70), 15)],
)
@pytest.mark.parametrize("round_to", [1, 5, 10])
def test_partition_cannot_reveal_suppressed_count(
    tmp_path, initial, eligible, events, parts, part_events, round_to
):
    # Reviewer probes_partition.log P1/P2: visible subgroups summed to hidden n.
    flow = [{"step": "initial", "n": initial}]
    flow.append({"step": "eligible", "n": eligible, "excluded": initial - eligible})
    estimates = [{"label": "eligible cohort", "n": eligible, "events": events}]
    subgroups = [
        {"label": f"g{i}", "n": n, "events": part_events} for i, n in enumerate(parts)
    ]
    res, plain, page = _policy_run(tmp_path, flow, estimates, subgroups, round_to)
    if round_to < 10:
        assert (res.status, res.guard_status, plain, page) == (
            "guard_blocked",
            "blocked",
            "",
            "",
        )
        return
    ev = res.evidence_counts
    assert ev["cohort_flow"][1] == {"n": "suppressed", "excluded": "<10"}
    # round_to >= min_cell: these rounded parts leave the exclusion at [1, 9]
    # (no rounding edge); edge-pinned partitions: test_rounding_edge_*.
    shown = [r["n"] for r in ev["subgroups"]]
    assert shown == [mod.guard._count(n, 10, 10) for n in parts]
    target = "cohort_flow.1.excluded"
    equations = [
        ["cohort_flow.0.n", "cohort_flow.1.n", target],
        ["cohort_flow.1.n", "subgroups.0.n", "subgroups.1.n"],
    ]
    assert hidden_intervals(ev, equations, {target: "positive"})[target] == (1, 9)
    assert f"size | {eligible}" not in plain + page


def test_parent_minus_visible_child_cannot_reveal_hidden_count(tmp_path):
    flow = [
        {"step": "initial", "n": 200},
        {"step": "eligible", "n": 140, "excluded": 60},
        {"step": "analysed", "n": 135, "excluded": 5},
    ]
    res, plain, _ = _policy_run(tmp_path, flow, [])
    first, second, third = res.evidence_counts["cohort_flow"]
    # No flow cascade: excluded 60 stays; n 140 is hidden only as it rounds like
    # the hidden 135 (200 - 60 gives a rounded value, never an exact count).
    assert (first["n"], second["n"], third["n"]) == (200, "suppressed", "suppressed")
    assert (second["excluded"], third["excluded"]) == (60, "<10")
    assert "size | 135" not in plain


def test_complementary_suppression_all_cells_hidden_and_wide_tables(tmp_path):
    res, _, _ = _policy_run(tmp_path / "a", [{"step": "only", "n": 5}], [])
    assert res.evidence_counts["cohort_flow"] == [{"n": "<10", "excluded": None}]
    wide = [{"label": f"g{i}", "n": 10**6 + 1000 * i, "events": 50} for i in range(40)]
    res, _, _ = _policy_run(tmp_path / "b", [], [], wide)
    assert res.guard_status == "passed" and len(res.evidence_counts["subgroups"]) == 40


def test_complementary_suppression_keeps_unsuppressed_report(tmp_path):
    flow = [
        {"step": "initial", "n": 120},
        {"step": "eligible", "n": 80, "excluded": 40},
    ]
    estimates = [{"label": "primary", "n": 80, "events": 20}]
    parts = [
        {"label": "a", "n": 50, "events": 10},
        {"label": "b", "n": 30, "events": 10},
    ]
    res, _, _ = _policy_run(tmp_path, flow, estimates, parts)
    assert res.guard_status == "passed"
    assert [r["n"] for r in res.evidence_counts["subgroups"]] == [50, 30]


@pytest.mark.parametrize(
    ("record", "field", "value"),
    [
        ("run_receipt", "tools_called", "pe_spec_freeze"),
        ("run_receipt", "tools_called", [{"tool": False, "guard_status": "passed"}]),
        (
            "run_receipt",
            "tools_called",
            [{"tool": "pe_spec_freeze", "guard_status": 2}],
        ),
        ("run_receipt", "tools_called", [{"tool": "", "guard_status": "passed"}]),
        ("run_receipt", "status", "running"),
        ("run_receipt", "status", "failed"),
        ("run_receipt", "ended", None),
        ("run_receipt", "ended", False),
        ("run_receipt", "ended", "2026-11-01"),
        ("run_receipt", "started", "2026-11-01T13:00:00+00:00"),
        ("run_receipt", "confirmations", {"point": "study_design"}),
        (
            "run_receipt",
            "confirmations",
            [{"point": "study_design", "confirmed_by": 1}],
        ),
        ("run_receipt", "stop_reason", "wall_clock"),
        ("discovery", None, None),
        ("result_tables", "estimates", "not a list"),
        ("result_tables", "estimates", [{"label": False, "measure": 123, "n": 40}]),
        ("deliverables", "analysis_status", False),
        ("deliverables", "endpoints", {"delivered": ["primary"], "open": ["primary"]}),
        ("frozen_spec", "estimand", {"measure": False}),
        ("frozen_spec", "method", {"tool": False}),
        ("advisory_review", "aggregated_recommendation", 1),
        ("advisory_review", "advisory_only", False),
        ("advisory_review", "aggregated_recommendation", "Approved for clinical use"),
    ],
)
def test_malformed_run_inputs_are_typed(tmp_path, record, field, value):
    run = _make_run(tmp_path / "synthetic", headless=field == "stop_reason")
    if field == "stop_reason":
        run /= "work"
    special = {
        "discovery": "receipts/discovery.jsonl",
        "result_tables": "results/result_tables.json",
        "frozen_spec": "results/specs/idea_main.json",
    }
    path = run / special.get(record, f"receipts/{record}.json")
    if field is None:
        receipt = run / "receipts/run_receipt.json"
        obj = json.loads(receipt.read_text())
        obj["tools_called"].append({"tool": "pe_spec_freeze", "guard_status": "passed"})
        _jwrite(receipt, obj)
        path.unlink()
    else:
        _jwrite(path, json.loads(path.read_text()) | {field: value})
    if record == "frozen_spec":
        receipt = run / special["discovery"]
        freeze = json.loads(receipt.read_text())
        freeze["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        _jwrite(receipt, freeze)
    res, plain, page = project_run_review_report(run)
    assert res.status == "incomplete"
    if record == "discovery":
        assert res.missing_inputs == ["discovery"]
    elif field in ("status", "stop_reason", "ended", "started"):
        assert res.missing_inputs == ["terminal_run_receipt"]
    else:
        assert record in res.corrupt_inputs
    if record == "advisory_review":
        assert res.advisory_review is None
        assert "Approved for clinical use" not in plain + page


def test_manifest_only_projects_artifact_categories(tmp_path: Path) -> None:
    question = (
        "Compare the average patient outcome with enoxaparin/nadroparin and IABP/LVAD."
    )
    run = _make_run(tmp_path / "synthetic", question=question)
    _jwrite(
        run / "work/receipts/deliverables.json",
        {
            "analysis_status": "completed",
            "files": [
                {"path": "results/private-fixture.csv"},
                {"path": "/private/demo.csv"},
                {"path": "https://example.test/private"},
            ],
        },
    )
    receipt = run / "work/receipts/deliverables.json"
    manifest = json.loads(receipt.read_text())
    manifest["endpoints"] = {
        "delivered": ["primary"],
        "open": ["synthetic-extra-endpoint"],
    }
    _jwrite(receipt, manifest)
    res, plain, page = project_run_review_report(run)
    assert res.gates["endpoints"] == {"primary": "delivered"}
    assert res.gates["other_endpoints"] == ["open"]
    assert "synthetic-extra-endpoint" not in plain + page
    assert res.status == "complete"
    assert res.deliverables == [{"category": "results"}]
    assert not any(s in plain + page for s in ("private", ".csv", "example.test"))
    assert question not in plain + page
    assert "nadroparin" not in plain + page and "LVAD" not in plain + page


@pytest.mark.parametrize(
    "extra", ["document_metadata", "image_xmp", "outline", "attachment", "text"]
)
def test_pdf_only_publishes_canonical_text_and_strips_document_metadata(
    tmp_path, monkeypatch, extra
):
    pymupdf = pytest.importorskip("pymupdf")
    run = _make_run(tmp_path / "synthetic")
    dest = tmp_path / "out"
    res = write_run_review_report(run, dest)
    assert res.pdf_unavailable is None and res.pdf_path is not None
    source = Path(res.html_path).read_text()
    with pymupdf.open(res.pdf_path) as clean:
        assert res.payload_sha256 in "".join(page.get_text() for page in clean)
        assert not clean.metadata["producer"]
        assert not clean.metadata["creationDate"] and not clean.metadata["modDate"]
        assert not clean.get_xml_metadata()
        assert not clean[0].get_images()
        if extra == "document_metadata":
            clean.set_metadata(
                {"producer": "Synthetic producer", "creationDate": "D:20260101000000"}
            )
            clean.set_xml_metadata("<canary>Subgroup had n=5 patients</canary>")
        elif extra == "image_xmp":
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
            pix.clear_with(255)
            image = clean[0].insert_image(pymupdf.Rect(1, 1, 3, 3), pixmap=pix)
            xmp = clean.get_new_xref()
            clean.update_object(xmp, "<</Type/Metadata/Subtype/XML>>")
            clean.update_stream(xmp, b"<canary>Subgroup had n=5 patients</canary>")
            clean.xref_set_key(image, "Metadata", f"{xmp} 0 R")
        elif extra == "outline":
            clean.set_toc([[1, "Subgroup had n=5 patients", 1]])
        elif extra == "attachment":
            clean[0].add_file_annot(
                (20, 20), b"Subgroup had n=5 patients", "synthetic.txt"
            )
        else:
            clean[0].insert_text((20, 20), "Subgroup had n=5 patients")
        modified = clean.tobytes()

    def render(page):
        assert page == source
        return modified

    monkeypatch.setattr(mod, "_render_html_pdf", render)
    result = write_run_review_report(run, dest)
    assert result.html_path is not None and Path(result.html_path).read_text() == source
    if extra == "document_metadata":
        assert result.pdf_unavailable is None
        assert Path(result.pdf_path).read_bytes() == mod._typeset_pdf(source)
    else:
        assert result.pdf_unavailable == "guard_blocked"
        assert result.pdf_path is None and not Path(res.pdf_path).exists()


def test_untrusted_unicode_is_absent_from_both_artifacts(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    question = "比较合成队列的汇总结果"
    run = _make_run(tmp_path / "synthetic", question=question)
    res = write_run_review_report(run, tmp_path / "out")
    assert res.status == "complete"
    assert res.pdf_unavailable is None
    assert question not in Path(res.html_path).read_text()
    with pymupdf.open(res.pdf_path) as clean:
        assert question not in "".join(page.get_text() for page in clean)
        assert res.payload_sha256 in clean[0].get_text()


def test_cli_exit_code_on_missing_or_blocked(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "PYTHONPATH": f"{_REPO / 'src'}:{_REPO}:{os.environ.get('PYTHONPATH', '')}",
    }
    miss = subprocess.run(
        [
            sys.executable,
            str(_CLI),
            str(tmp_path / "nope"),
            "--out",
            str(tmp_path / "o1"),
            "--no-pdf",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert miss.returncode == 2
    assert "run_dir" in json.loads(miss.stdout)["missing_inputs"]

    leak = _make_run(tmp_path / "cli_leak", min_cell=False)
    blk = subprocess.run(
        [
            sys.executable,
            str(_CLI),
            str(leak),
            "--out",
            str(tmp_path / "o2"),
            "--no-pdf",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blk.returncode == 2
    assert json.loads(blk.stdout)["guard_status"] == "blocked"
    assert not (tmp_path / "o2").exists()


def _doc_run(tmp_path, flow, subgroups=(), *, round_to=10, min_cell=10, **doc):
    run = _make_run(
        tmp_path / "x46",
        cohort_flow=flow,
        estimates=[],
        round_to=round_to,
        min_cell=min_cell,
    )
    path = run / "work/results/result_tables.json"
    _jwrite(path, {**json.loads(path.read_text()), "subgroups": list(subgroups), **doc})
    return project_run_review_report(run)


_HIDE = {"missing_reasons": {"cohort_flow.x.n": {"code": "privacy_suppressed"}}}


@pytest.mark.parametrize(
    ("hidden", "parts"),
    [
        (400, (610, 480, 530, 560, 1090, 210, 130, 350)),  # 2x2: a = r1 - c2 + d
        (40, (20, 20, 50, 30)),  # S732 CH_chain: 50 - 30 + 20
        (300, (700, 400, 120, 180, 150, 250)),  # total -> arm -> stratum
        (4327, (5000, 670)),  # canary: 5000 - 670 = 4330
        (95, (44, 51)),  # rounding step: 40 + 50 = 90 vs hidden 95 -> 100
    ],
)
def test_chained_complementary_suppression_blocks_signed_sums(tmp_path, hidden, parts):
    flow = [{"step": "x", "n": hidden}]
    sub = [{"label": f"g{i}", "n": n} for i, n in enumerate(parts)]
    res, plain, page = _doc_run(tmp_path, flow, sub, **_HIDE)
    vis = [r["n"] for r in res.evidence_counts["subgroups"] if type(r["n"]) is int]
    assert res.evidence_counts["cohort_flow"][0]["n"] == "suppressed"
    assert len(vis) < len(parts) and str(hidden) not in plain + page
    for signs in itertools.product((-1, 0, 1), repeat=len(vis)):
        total = sum(s * v for s, v in zip(signs, vis))
        assert sum(map(abs, signs)) < 2 or total != mod.guard._count(hidden, 10, 10)


def test_events_and_partitions_are_declared_groups(tmp_path):
    flow = [{"step": "a", "n": 145}, {"step": "b", "n": 140, "excluded": 5}]
    sub = [
        {"label": "a", "n": 300, "events": 70},
        {"label": "b", "n": 310, "events": 70},
    ]
    res, _, _ = _doc_run(tmp_path / "d", flow, sub)  # flow 140 = events 70 + 70
    # A flow complement is no fixpoint target at round_to >= min_cell.
    assert [r["events"] for r in res.evidence_counts["subgroups"]] == [70, 70]
    assert res.evidence_counts["cohort_flow"][1]["excluded"] == "<10"
    flow, hundreds = [{"step": "x", "n": 300}], [{"label": "g", "n": 100}] * 10
    res, _, _ = _doc_run(tmp_path / "i2", flow, hundreds, **_HIDE)  # one partition
    assert [r["n"] for r in res.evidence_counts["subgroups"]].count(100) == 2
    tables = [{"id": "t", "columns": ["label", "n"], "rows": [["g", 100]]}] * 3
    res, _, _ = _doc_run(tmp_path / "t", flow, tables=tables, **_HIDE)
    assert [r["n"] for r in res.evidence_counts["subgroups"]] == [100] * 3


@pytest.mark.parametrize(
    ("size", "top", "copies"), [(2500, 5000, 1), (1000, 50000, 1), (1000, 50000, 5)]
)
def test_complementary_search_is_bounded(tmp_path, size, top, copies):
    rng = random.Random(size)
    rows = [
        [f"r{i}", rng.randrange(10, top), rng.randrange(10, 500)] for i in range(size)
    ]
    table = {"id": "t", "columns": ["label", "n", "events"], "rows": rows}
    small = {"id": "s", "columns": ["label", "n"], "rows": [["a", 120], ["b", 80]]}
    wide = {
        "id": "w",
        "columns": ["label", "n"],
        "rows": [["w", 10**5]] * (2 * size + 1),
    }
    tables = [table] * copies + [small, wide]
    start = time.monotonic()
    res, plain, page = _doc_run(
        tmp_path, [{"step": "x", "n": 4327}], tables=tables, **_HIDE
    )
    assert time.monotonic() - start < 10
    if copies > 1:
        assert res.status == "guard_blocked" and res.gates == {"budget": "run"}
        assert not (res.evidence_counts or plain or page)
        return
    # Over the work budget only that table is hidden; the report is not refused.
    assert (res.status, res.guard_status) == ("complete", "redacted")
    sub = res.evidence_counts["subgroups"]
    assert all(isinstance(r[k], str) for r in sub[:size] for k in ("n", "events"))
    # S732 fx5b P2: a cheap table searched after the overflowing one stays shown.
    assert [r["n"] for r in sub[size:]] == [120, 80] + [10**5] * (2 * size + 1)
    assert "size | 43" not in plain + page


def test_complementary_budget_accumulates_across_visits(tmp_path):
    table = {"columns": ["n"], "rows": [[100]] * 3000}
    res, _, _ = _doc_run(tmp_path, [{"step": "x", "n": 3000}], tables=[table], **_HIDE)
    assert res.status == "complete"
    assert {r["n"] for r in res.evidence_counts["subgroups"]} == {"suppressed"}


def test_one_complement_per_margin_and_no_flow_cascade(tmp_path):
    # Lane E fx4 P1: guard complements are no targets; one complement per margin.
    flow = [{"step": f"s{i}", "n": n} for i, n in enumerate((9000, 8000, 7994, 7000))]
    for prev, row in zip(flow, flow[1:]):
        row["excluded"] = prev["n"] - row["n"]
    rows = ((3000, 700), (2000, 400), (1940, 300), (60, 4))
    sub = [{"label": f"g{i}", "n": n, "events": e} for i, (n, e) in enumerate(rows)]
    res, _, _ = _doc_run(tmp_path, flow, sub)  # 700 - 400 = complement 300
    ev = res.evidence_counts
    flow_hidden = [
        (i, k)
        for i, r in enumerate(ev["cohort_flow"])
        for k in ("n", "excluded")
        if isinstance(r[k], str)
    ]
    assert flow_hidden == [(2, "n"), (2, "excluded"), (3, "excluded")]
    assert [r["events"] for r in ev["subgroups"]] == [700, 400, "suppressed", "<10"]
    assert [r["n"] for r in ev["subgroups"]] == [3000, 2000, 1940, 60]


def test_wide_forest_with_small_exclusion_is_not_refused(tmp_path):
    # S732 fx4b D60: 30 binary variables (60 rows, n + events), 6 excluded.
    rng = random.Random(60)
    flow = [{"step": "all", "n": 5006}, {"step": "known", "n": 5000, "excluded": 6}]
    sub = []
    for v in range(30):
        n, e = rng.randrange(900, 4100), rng.randrange(100, 800)
        sub += [{"label": f"v{v}a", "n": n, "events": e}]
        sub += [{"label": f"v{v}b", "n": 5000 - n, "events": 850 - e}]
    res, _, _ = _doc_run(tmp_path, flow, sub)
    assert (res.status, res.evidence_counts["cohort_flow"][1]["n"]) == (
        "complete",
        "suppressed",
    )
    sub = res.evidence_counts["subgroups"]
    assert not any(isinstance(r[k], str) for r in sub for k in ("n", "events"))


@pytest.mark.parametrize(
    ("flow", "tables"),
    [  # lane E fx5 X1 and X1b: Table 1 levels at the upper rounding edge
        ((615, 606), {"age": (104, 154, 194, 154)}),
        (
            (31245, 28915, 25005, 24996),
            {"sex": (12500, 12496), "age": (6254, 6244, 6254, 6244)},
        ),
    ],
)
def test_rounding_edge_table_cannot_pin_small_exclusion(tmp_path, flow, tables):
    steps = [{"step": f"s{i}", "n": n} for i, n in enumerate(flow)]
    for prev, row in zip(steps, steps[1:]):
        row["excluded"] = prev["n"] - row["n"]
    docs = [
        {
            "id": k,
            "columns": ["label", "n"],
            "rows": [[f"{k}{i}", n] for i, n in enumerate(v)],
        }
        for k, v in tables.items()
    ]
    res, plain, page = _doc_run(tmp_path, steps, tables=docs)
    ev = res.evidence_counts
    assert res.status == "complete" and ev["cohort_flow"][-1]["n"] == "suppressed"
    assert ev["cohort_flow"][-1]["excluded"] == "<10"
    # The age levels sum (upper edges) to the final n: one of them must be hidden.
    assert any(isinstance(r["n"], str) for r in ev["subgroups"][-4:])
    assert f"size | {flow[-1]}" not in plain + page


def test_complement_stays_in_its_variable_and_pinned_total(tmp_path):
    # S732 fx5b craft3: race 9/24/24/24/24 + unit 12/93 in one table, total 105.
    race = [["race:a", 9], *([f"race:{c}", 24] for c in "bcde")]
    rows = race + [["unit:x", 12], ["unit:y", 93]]
    doc = {"id": "t1", "columns": ["label", "n"], "rows": rows}
    res, _, _ = _doc_run(tmp_path / "a", [{"step": "all", "n": 105}], tables=[doc])
    shown = [r["n"] for r in res.evidence_counts["subgroups"]]
    assert shown[:2] == ["<10", "suppressed"] and shown[5:] == [10, 90]
    # Binary b (9/94) gets no guard complement; block c (25/25/25/28, lower edges)
    # lifts the total to >= 100, so b:9 would narrow to [6, 9]: hide its partner.
    rows = [[f"c:{i}", n] for i, n in enumerate((25, 25, 25, 28))]
    doc = {
        "id": "t1",
        "columns": ["label", "n"],
        "rows": [*rows, ["b:s", 9], ["b:o", 94]],
    }
    res, _, _ = _doc_run(tmp_path / "b", [{"step": "all", "n": 103}], tables=[doc])
    shown = [r["n"] for r in res.evidence_counts["subgroups"]]
    assert shown == [30, 30, 30, 30, "<10", "suppressed"]


@pytest.mark.parametrize("margin", [None, "<10"])
def test_noninteger_event_margin_skips_floor_sized_range(tmp_path, monkeypatch, margin):
    floor = 1000

    def checked_range(*bounds):
        assert len(range(*bounds)) < floor
        return range(*bounds)

    monkeypatch.setattr(mod, "range", checked_range, raising=False)
    estimate = {"events": margin} if margin is not None else {}
    sub = [{"n": 2 * floor, "events": "<10"}]
    report, _, _ = _doc_run(tmp_path, [], sub, estimates=[estimate], min_cell=floor)
    assert report.status == "complete"


_VECTORS = Path(__file__).parent / "fixtures/x46_vectors"


@pytest.mark.parametrize(
    "vector", sorted(_VECTORS.glob("*.json")), ids=lambda p: p.stem
)
def test_x46_vector_interval_width(tmp_path, vector):
    fixture = json.loads(vector.read_text())
    inputs = fixture["inputs"]
    step = inputs.pop("round_to")
    step = step if type(step) is int else 10
    report, _, _ = _doc_run(tmp_path, inputs["cohort_flow"], round_to=step, **inputs)
    if step < 10:
        assert report.status == "guard_blocked"
        return
    assert report.status != "guard_blocked"
    expected_status = fixture["expected"].get("status", "complete")
    assert report.status == expected_status
    ev = report.evidence_counts
    limits = hidden_intervals(
        ev, **fixture["constraints"], floor=inputs.get("min_cell", 10)
    )
    if expected_status == "complete":
        assert limits.keys() == fixture["constraints"]["targets"].keys()
    else:
        assert report.corrupt_inputs == ["result_tables"]
    for cell, value in fixture["expected"].get("shown", {}).items():
        section, i, key = cell.split(".")
        assert ev[section][int(i)][key] == value
    width = min((hi - lo + 1 for lo, hi in limits.values()), default=None)
    shown = [
        r[k] for r in ev["subgroups"] for k in ("n", "events") if r.get(k) is not None
    ]
    print(
        "VECTOR",
        vector.stem,
        width,
        shown.count("suppressed"),
        len(shown),
        report.status,
    )
    assert (
        width is None or width >= fixture["expected"]["min_width_small_cells_at_least"]
    )
    assert shown.count("suppressed") <= fixture["expected"].get(
        "table_suppressed_at_most", len(shown)
    )
