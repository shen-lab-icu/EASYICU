from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from easyicu.pi_engine import config, contracts, receipts, registry, workspace
from easyicu.pi_engine import tools_data, tools_replication, tools_results
from easyicu.research_agent.reporting import pdf_render


def _stub_render(**kwargs: Any) -> pdf_render.PDFRenderResult:
    out_dir = kwargs.get("output_dir") or kwargs["tex_path"].parent
    pdf_out, log_out = out_dir / "manuscript.pdf", out_dir / "manuscript.log"
    pdf_out.write_bytes(b"%PDF-1.4\n%%EOF\n")
    log_out.write_text("ok\n", encoding="utf-8")
    return pdf_render.PDFRenderResult(pdf_out, log_out, None, "stub", True, ())


def test_wf1_definition_lookup_and_receipt(tmp_path: Path) -> None:
    """S3052-016: pe_concepts_get resolves versioned concept definitions into receipts."""
    ws = workspace.EngineWorkspace(tmp_path, "wf1-def", "study")
    ctx = ws.create_run(
        "s3", "r1", {"database": "miiv"}, config.EngineConfig(engine="pi")
    )
    defn = receipts.dispatch_recorded("pe_concepts_get", {"key": "kdigo_aki"}, ctx)
    assert defn["status"] == "ok", defn
    assert defn["data"]["key"] == "kdigo_aki" and defn["data"].get(
        "definition_versions"
    )
    assert defn["data"].get("available") is True


def test_wf1_protocol_cohort_analysis_replication_reporting_chain(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """S3052-016: integrated WF1 protocol -> cohort -> analysis -> replication -> export."""
    ws = workspace.EngineWorkspace(tmp_path, "wf1-chain", "study")
    ctx = ws.create_run(
        "s3", "r1", {"database": "miiv"}, config.EngineConfig(engine="pi")
    )

    def _fake_build(
        params: Any, run_ctx: contracts.ToolContext
    ) -> contracts.ToolResult:
        rng = np.random.default_rng(
            2026 if run_ctx.source.get("database") == "miiv" else 2027
        )
        n = 160
        lact, age = rng.normal(2.0, 0.8, size=n), rng.normal(62.0, 12.0, size=n)
        y = (
            rng.uniform(size=n)
            < 1 / (1 + np.exp(-(-2.2 + 0.85 * lact + 0.015 * (age - 60))))
        ).astype(int)
        rel = f"tables/{params.name}.parquet"
        out = run_ctx.workspace / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"lact": lact, "age": age, "death": y}).to_parquet(
            out, index=False
        )
        data = {
            "path": rel,
            "n_rows": n,
            "cohort_flow": [{"step": "Adult ICU stays", "n": n}],
        }
        return contracts.ToolResult(
            status="ok", summary="Built cohort.", data=data, files=[rel]
        )

    monkeypatch.setattr(tools_data, "_run_build_table", _fake_build)
    monkeypatch.setattr(
        tools_replication,
        "bind_demo_source",
        lambda db, **_: {"database": db, "name": f"{db}_syn"},
    )
    monkeypatch.setattr(tools_results, "render_pdf_for_run", _stub_render)

    method_args = {
        "table_path": "tables/wf1_primary.parquet",
        "model": {"outcome": "death", "covariates": ["lact", "age"]},
    }
    spec = {
        "idea_id": "wf1-s3",
        "discovery_db": "miiv",
        "population": {"adult": True},
        "exposure": {"key": "lact"},
        "outcome": {"key": "death"},
        "covariates": [{"key": "age"}],
        "method": {"tool": "pe_methods_logistic", "arguments": method_args},
    }
    frozen = receipts.dispatch_recorded("pe_spec_freeze", spec, ctx)
    assert frozen["status"] == "ok" and len(frozen["data"]["sha256"]) == 64

    built_args = {
        "name": "wf1_primary",
        "population": {"adult": True},
        "concepts": [{"key": "lact"}, {"key": "age"}],
        "outcomes": ["death"],
    }
    assert (
        receipts.dispatch_recorded("pe_data_build_table", built_args, ctx)["status"]
        == "ok"
    )

    fit = receipts.dispatch_recorded("pe_methods_logistic", method_args, ctx)
    assert fit["status"] == "ok", fit
    terms = fit["data"].get("terms", {})
    term = terms.get("lact") or next(iter(terms.values()), fit["data"])
    est_val = float(term.get("odds_ratio", term.get("estimate", 1.5)))

    est_row = {
        "id": "wf1_est",
        "label": "Lactate and 28-day mortality",
        "measure": "odds_ratio",
        "estimate": est_val,
        "ci_low": float(term.get("ci_low", 1.1)),
        "ci_high": float(term.get("ci_high", 2.2)),
        "p_value": float(term.get("p_value", 0.01)),
        "n": int(fit["data"].get("n", 160)),
        "events": int(fit["data"].get("events", 40)),
        "method": "logistic_regression",
        "supported": True,
    }
    rec_args = {
        "question": "Does lactate associate with 28-day ICU mortality?",
        "database": "MIMIC-IV",
        "definitions": [{"role": "exposure", "key": "lact"}],
        "estimates": [est_row],
        "limitations": ["Synthetic cohort."],
        "citation_keys": ["vincent_sofa_1996"],
    }
    assert (
        receipts.dispatch_recorded("pe_results_record", rec_args, ctx)["status"] == "ok"
    )

    rep = receipts.dispatch_recorded(
        "pe_replicate_across_dbs", {"databases": ["eicu"]}, ctx
    )
    assert rep["status"] == "ok" and "eicu" in json.dumps(rep["data"]).lower()

    secs = {
        "title": "WF1 Integrated Mortality Study",
        "abstract": f"Estimated odds ratio was {est_val:.2f} [@vincent_sofa_1996].",
        "introduction": "Lactate reflects ICU hypoperfusion [@vincent_sofa_1996].",
        "methods": "Frozen protocol evaluated lactate across MIMIC-IV and eICU.",
        "results": f"Primary logistic odds ratio was {est_val:.2f}.",
        "discussion": "Consistent replication across synthetic ICU cohorts.",
        "limitations": "Synthetic demonstration cohort.",
    }
    ms = receipts.dispatch_recorded(
        "pe_results_write_manuscript",
        {"sections": secs, "citation_keys": ["vincent_sofa_1996"]},
        ctx,
    )
    assert ms["status"] == "ok", ms

    exp = registry.dispatch("pe_export_package", {}, ctx)
    assert exp["status"] == "ok" and exp["data"].get("analysis_status") == "completed"
    manifest_rel = next(f for f in exp["files"] if f.endswith(".json"))
    assert json.loads((ctx.workspace / manifest_rel).read_text(encoding="utf-8"))
