import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import discovery_safeguards as safeguards
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.research_agent.reporting.figure_claim_boundaries import build_figure_claim_boundary_audit
from test_g1_protocol_record import _protocol, ctx as ctx

AUDIT = "results/figure_claim_boundaries.json"
VALIDATOR = "pe_validators_figure_boundaries"
INCOMPLETE = "figure_claim_boundary_incomplete"


def call(ctx, tool, **arguments):
    result = dispatch_recorded(tool, arguments, ctx)
    assert result["status"] == "ok", result.get("error_code")
    return result


def record(ctx, *figures):
    call(ctx, "pe_results_record", question="Synthetic evidence", database="miiv", figures=list(figures))
    return json.loads((ctx.workspace / AUDIT).read_bytes())


def findings(ctx):
    return call(ctx, VALIDATOR, from_records=True)["data"]["findings"]


@pytest.mark.parametrize(("bound", "case"), [(False, "default"), (True, "default"),
                                            (True, "mixed"), (True, "unadjusted"), (True, "multi_freeze")])
def test_method_figure_boundary(ctx, monkeypatch, bound, case):
    spec = _protocol()
    method = spec["method"]
    args = method["arguments"]
    if case == "unadjusted":
        args["model"]["covariates"] = args["model"]["covariates"][:1]
    table = ctx.workspace / args["table_path"]
    table.parent.mkdir()
    feature, adjustment, noise = np.random.default_rng(8).normal(size=(3, 80))
    data = dict(feature_value=feature, adjustment_value=adjustment)
    data["response_flag"] = feature + adjustment + noise
    pd.DataFrame(data).to_parquet(table, index=False)
    if bound:
        digest = call(ctx, "pe_spec_freeze", **spec)["data"]["sha256"]
        monkeypatch.setattr(
            safeguards, "_classify", lambda *_: ("frozen", [], "after_freeze")
        )
        args = dict(args, idea_id=spec["idea_id"], spec_hash=digest)
    result = call(ctx, method["tool"], **args)
    (figure,) = [path for path in result["files"] if path.startswith("figures/")]
    assert read_analysis(ctx)["analyses"][-1]["files"] == [figure]
    if case == "multi_freeze":
        call(ctx, "pe_spec_freeze", **(spec | {"idea_id": "idea_two", "estimand": spec["estimand"] | {"contrast": "Second contrast"}}))
    audit = record(ctx, figure)
    assert audit["status"] == ("complete" if bound else "legacy_analysis_only")
    assert audit["boundary_ready"] is bound and audit["errors"] == []
    (boundary,) = audit["figures"]
    digest = hashlib.sha256((ctx.workspace / figure).read_bytes()).hexdigest()
    assert boundary["contract_path"] == figure and boundary["contract_sha256"] == digest
    assert boundary["panels"][0]["panel_id"] == "A"
    assert ("unadjusted" if case == "unadjusted" else "adjusted") in boundary["supports"].split() and findings(ctx) == []
    assert "Second contrast" not in boundary["supports"]
    if case == "mixed":
        (ctx.workspace / "figures/custom.svg").write_text("<svg/>")
        contract = dict(core_claim="Contrast", cannot_prove="Causation", panels=[dict(panel_id="A", claim="Contrast")])
        (ctx.workspace / "figures/custom.figure_contract.json").write_text(json.dumps(contract))
        mixed = record(ctx, figure, "figures/custom.svg")
        assert mixed["status"] == "legacy_analysis_only" and not mixed["boundary_ready"] and findings(ctx) == []
        (ctx.workspace / AUDIT).write_text(json.dumps(mixed | {"status": "complete", "boundary_ready": True}))
        assert findings(ctx)[0]["code"] == INCOMPLETE


@pytest.mark.parametrize(
    "missing", [None, "contract", "core_claim", "panels", "cannot_prove", "image"]
)
def test_custom_figure_boundary(ctx, missing):
    figure = ctx.workspace / "figures/plot.svg"
    figure.parent.mkdir()
    if missing != "image":
        figure.write_text("<svg/>")
    contract = dict(
        core_claim="Describes the cohort", cannot_prove="Cannot establish causation"
    )
    contract["panels"] = [{"panel_id": "A", "claim": "Distribution"}]
    if missing != "contract":
        contract.pop(missing, None)
        figure.with_suffix(".figure_contract.json").write_text(json.dumps(contract))
    audit = record(ctx, "figures/plot.svg")
    assert not audit["boundary_ready"]
    if missing is None:
        assert audit["status"] == "legacy_analysis_only" and audit["errors"] == []
        assert findings(ctx) == []
        assert AUDIT in call(ctx, "pe_results_record", figures=["figures/plot.svg"])["files"]
    else:
        assert audit["status"] == "incomplete" and audit["errors"]
        assert [(f["code"], f["severity"]) for f in findings(ctx)] == [
            (INCOMPLETE, "error")
        ]


@pytest.mark.parametrize("location", ["publication_figures", "steps/example/outputs"])
def test_reader_legacy_fallback_and_invalid_record(ctx, location):
    assert findings(ctx)[0]["code"] == "validator_input_missing"
    path = ctx.workspace / location / "plot.figure_contract.json"
    path.parent.mkdir(parents=True)
    contract = dict(core_claim="Describes the cohort")
    contract["panels"] = [{"panel_id": "A", "claim": "Distribution"}]
    path.write_text(json.dumps(contract))
    assert build_figure_claim_boundary_audit(plan=None, run_dir=ctx.workspace, paths=[]).status == "no_figures"
    assert findings(ctx) == []
    audit = ctx.workspace / AUDIT
    audit.parent.mkdir()
    audit.write_text("{}")
    assert findings(ctx)[0]["code"] == INCOMPLETE


@pytest.mark.parametrize("failure", ["missing_freeze", "audit_write"])
def test_failed_boundary_keeps_prior_results(ctx, failure):
    fields = {"cohort_flow": [{"step": "eligible", "n": 50}]}
    call(ctx, "pe_results_record", question="Synthetic contrast", database="miiv", **fields)
    path = ctx.workspace / "results/result_tables.json"
    prior = path.read_bytes()
    if failure == "missing_freeze":
        (ctx.workspace / "receipts").mkdir(exist_ok=True)
        (ctx.workspace / "receipts/discovery.jsonl").write_text('{"event":"freeze","idea_id":"gone_idea","sha256":"missing"}\n')
    else:
        (ctx.workspace / AUDIT).mkdir()
    result = dispatch_recorded("pe_results_record", fields | {"figures": ["figures/p.svg"]}, ctx)
    assert result["status"] == "error" and result["error_code"] == "figure_boundary_write_failed" and path.read_bytes() == prior
