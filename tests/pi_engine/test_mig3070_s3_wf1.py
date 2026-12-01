from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from easyicu.pi_engine import config, contracts, receipts, registry, workspace
from easyicu.pi_engine import tools_data, tools_replication, tools_results
from easyicu.pi_engine.builder_definitions import definition_record
from easyicu.pi_engine.readiness import READINESS_FILE, is_public_readiness
from easyicu.research_agent.reporting import pdf_render

_ESTIMATE_FIELDS = (
    "id label measure estimate ci_low ci_high p_value n method supported".split()
)


def _stub_render(**kwargs: Any) -> pdf_render.PDFRenderResult:
    out_dir = kwargs.get("output_dir") or kwargs["tex_path"].parent
    pdf_out, log_out = out_dir / "manuscript.pdf", out_dir / "manuscript.log"
    pdf_out.write_bytes(b"%PDF-1.4\n%%EOF\n")
    log_out.write_text("ok\n", encoding="utf-8")
    return pdf_render.PDFRenderResult(pdf_out, log_out, None, "stub", True, ())


def test_wf1_protocol_cohort_analysis_replication_reporting_chain(
    tmp_path: Path, monkeypatch: Any
) -> None:
    ws = workspace.EngineWorkspace(tmp_path, "wf1-chain", "study")
    ctx = ws.create_run(
        "s3", "r1", {"database": "miiv"}, config.EngineConfig(engine="pi")
    )

    def build_synthetic_table(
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
        pd.DataFrame({"lact": lact, "age": age, "kdigo_aki": y}).to_parquet(
            out, index=False
        )
        data = {
            "path": rel,
            "n_rows": n,
            "cohort_flow": {"age": {"n": n}},
            "columns": {},
            "definitions": [
                definition_record(column.key, {"adult": True})
                for column in params.concepts
            ],
        }
        return contracts.ToolResult(
            status="ok", summary="Built cohort.", data=data, files=[rel]
        )

    monkeypatch.setattr(tools_data, "_run_build_table", build_synthetic_table)
    monkeypatch.setattr(
        tools_replication,
        "bind_demo_source",
        lambda db, **_: {"database": db, "name": f"{db}_syn"},
    )
    monkeypatch.setattr(tools_results, "render_pdf_for_run", _stub_render)

    method_args = {
        "table_path": "tables/wf1_primary.parquet",
        "model": {"outcome": "kdigo_aki", "covariates": ["lact", "age"]},
    }
    spec = {
        "idea_id": "wf1-s3",
        "discovery_db": "miiv",
        "population": {"adult": True},
        "exposure": {"key": "lact"},
        "outcome": {"key": "kdigo_aki"},
        "covariates": [{"key": "age"}],
        "method": {"tool": "pe_methods_logistic", "arguments": method_args},
    }
    frozen = receipts.dispatch_recorded("pe_spec_freeze", spec, ctx)
    assert frozen["status"] == "ok" and len(frozen["data"]["sha256"]) == 64
    definition = registry.dispatch("pe_concepts_get", {"key": "kdigo_aki"}, ctx)
    assert definition["status"] == "ok" and definition["data"]["definition_versions"]

    built_args = {
        "name": "wf1_primary",
        "population": {"adult": True},
        "concepts": [{"key": key} for key in ("lact", "age", "kdigo_aki")],
    }
    built = receipts.dispatch_recorded("pe_data_build_table", built_args, ctx)
    assert built["status"] == "ok", (built.get("error_code"), built.get("summary"))

    fit = receipts.dispatch_recorded("pe_methods_logistic", method_args, ctx)
    assert fit["status"] == "ok", fit.get("error_code")
    estimate = next(row for row in fit["data"]["estimates"] if row["label"] == "lact")
    assert (
        estimate["supported"]
        and estimate["ci_low"] <= estimate["estimate"] <= estimate["ci_high"]
    )
    assert (
        receipts.read_builder_definitions(ctx)[0]["path"] == method_args["table_path"]
    )
    assert receipts.read_analysis(ctx)["analyses"][0]["estimates"][0] == estimate

    rec_args = {
        "question": "Does lactate associate with acute kidney injury?",
        "database": "MIMIC-IV",
        "definitions": [{"role": "exposure", "key": "lact"}],
        "estimates": [{key: estimate[key] for key in _ESTIMATE_FIELDS}],
        "limitations": ["Synthetic cohort."],
        "citation_keys": ["vincent_sofa_1996"],
    }
    assert (
        receipts.dispatch_recorded("pe_results_record", rec_args, ctx)["status"] == "ok"
    )

    rep = receipts.dispatch_recorded(
        "pe_replicate_across_dbs",
        {"estimate_ref": estimate["id"], "databases": ["eicu"]},
        ctx,
    )
    assert rep["status"] == "ok", rep.get("error_code")
    target = rep["data"]["databases"]["eicu"]
    assert target["status"] == "replicated_estimate", target["reason"]
    assert rep["data"]["primary"]["estimate"] == estimate["estimate"]

    est_val = estimate["estimate"]
    detail = "We evaluated the prespecified association in a synthetic ICU cohort. " * 3
    secs = {
        "title": "WF1 Integrated Acute Kidney Injury Study",
        "abstract": "\n\n".join(
            f"**{label}:** {detail}" for label in ("Background", "Methods", "Results", "Conclusions")
        ),
        "introduction": "Lactate reflects ICU hypoperfusion [@vincent_sofa_1996]. " + detail,
        "methods": "Frozen protocol evaluated lactate across MIMIC-IV and eICU. " + detail,
        "results": f"Primary logistic odds ratio was {est_val:.2f}. " + detail,
        "discussion": "Consistent replication across synthetic ICU cohorts. " + detail,
        "conclusion": detail,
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
    manifest = json.loads((ctx.workspace / manifest_rel).read_text(encoding="utf-8"))
    assert manifest["analysis_status"] == "completed"
    assert READINESS_FILE in ms["files"]
    assert is_public_readiness((ctx.workspace / READINESS_FILE).read_bytes())
    manifest_paths = {row["path"] for row in manifest["files"]}
    assert READINESS_FILE not in manifest_paths
    assert (set(ms["files"]) - {READINESS_FILE}) | set(rep["files"]) <= manifest_paths
