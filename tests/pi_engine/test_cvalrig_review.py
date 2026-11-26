"""Regression coverage for validator review findings using synthetic inputs."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.validators_w2 import (
    _RobustnessParams,
    _ValidityParams,
    _robustness,
    _validity,
    _weighting_family,
)


def build(path, estimates=(), tables=()):
    ctx = ToolContext("s", "s", path, {}, EngineConfig(engine="pi"), path / "g")
    data = dict(question="S", database="s", cohort_flow=[], definitions=[])
    return ctx, ResultsDocument.model_validate(
        data | dict(estimates=estimates, tables=tables)
    )


def est(**kw):
    data = dict(id="metric", label="score", measure="AUROC", method="sandbox")
    return data | dict(estimate=0.78) | kw


def codes(result):
    return {x["code"] for x in result["data"]["findings"]}


def save(path, doc):
    (path / "results").mkdir()
    (path / "results/result_tables.json").write_text(doc.model_dump_json())


def test_native_prediction_receipt(tmp_path):
    ctx, doc = build(tmp_path, [est(n=200, events=100)])
    save(tmp_path, doc)

    def validate():
        return codes(dispatch("pe_validators_validity", {}, ctx))

    assert "prediction_split_unavailable" in validate()
    rng = np.random.default_rng(91)
    data = dict(unit=np.arange(240), subject=np.arange(240), group=["evaluate"] * 240)
    data.update(outcome=rng.integers(0, 2, 240), probability=rng.uniform(0.2, 0.8, 240))
    (tmp_path / "tables").mkdir()
    pd.DataFrame(data).to_parquet(tmp_path / "tables/input.parquet")
    names = "unit_id subject_id split outcome probability".split()
    validation = dict(zip([f"{s}_column" for s in names], data))
    validation.update(evaluation_split="evaluate", analysis_unit="subject")
    validation.update(thresholds=[0.5], calibration_bins=3)
    args = dict(table_path="tables/input.parquet", model=dict(validation=validation))
    result = dispatch_recorded("pe_methods_prediction_validation", args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert "prediction_split_unavailable" not in validate()


@pytest.mark.parametrize(
    "case", ["event-rate", "multiclass-brier", "all-labelled", "invalid-auroc"]
)
def test_metric_context(tmp_path, case):
    kwargs = {
        "event-rate": dict(measure="event_rate", estimate=0.18, n=200, events=36),
        "multiclass-brier": dict(measure="brier_score", estimate=1.2),
        "all-labelled": dict(n=200, events=200),
        "invalid-auroc": dict(estimate=1.2),
    }
    ctx, doc = build(tmp_path, [est(**kwargs[case])])
    split = (
        None if case == "event-rate" else dict(unit="patient", patient_overlap=False)
    )
    found = {
        x["code"] for x in _validity(doc, _ValidityParams(prediction_split=split), ctx)
    }
    if case == "invalid-auroc":
        assert "prediction_metric_out_of_bounds" in found
    else:
        assert not found


@pytest.mark.parametrize("case", ["aliases", "short", "negative", "rounded"])
def test_threshold_table(tmp_path, case):
    columns = "tp fp tn fn n".split()
    if case == "aliases":
        columns = [
            f"{x}_n"
            for x in "true_positive false_positive true_negative false_negative".split()
        ] + ["n"]
    row = {
        "aliases": [10, 10, 10, 10, 500],
        "short": [10, 10, 10],
        "negative": [-5, 15, 80, 10, 100],
        "rounded": [10, 10, 60, 10, 100],
    }[case]
    table = dict(id="t", title="Threshold", columns=columns, rows=[row])
    ctx, doc = build(tmp_path, [est()], [table])
    params = _ValidityParams(
        prediction_split=dict(unit="patient", patient_overlap=False)
    )
    found = {x["code"] for x in _validity(doc, params, ctx)}
    assert ("prediction_table_inconsistent" in found) == (case != "rounded")


@pytest.mark.parametrize(
    "case", ["matching", "combined-balance", "no-violation", "no-failure", "failure"]
)
def test_adjustment(tmp_path, case):
    method, title, columns, row = "sandbox", "Positivity", "status", [case]
    if case == "matching":
        method, title, columns, row = (
            "propensity_score_matching",
            "Matched cohort balance",
            "smd_after",
            [0.05],
        )
    if case == "combined-balance":
        method, title, columns, row = (
            "iptw",
            "Covariate balance before and after IPTW",
            "smd_before smd_after",
            [0.4, 0.05],
        )
    if case not in ("matching", "combined-balance"):
        row = [
            {
                "no-violation": "No violation",
                "no-failure": "no positivity failure",
                "failure": "positivity failure",
            }[case]
        ]
    table = dict(id="t", title=title, columns=columns.split(), rows=[row])
    ctx, doc = build(tmp_path, [est(measure="RD", method=method)], [table])
    found = {x["code"] for x in _validity(doc, _ValidityParams(), ctx)}
    if case in ("matching", "combined-balance"):
        assert not found
    else:
        assert ("positivity_violation" in found) == (case == "failure")


def test_aiptw():
    assert _weighting_family("aiptw") == "iptw"


@pytest.mark.parametrize("complete", [False, True], ids=["omitted", "complete"])
def test_partial_variant_claims(tmp_path, monkeypatch, complete):
    from easyicu.pi_engine import discovery_safeguards

    protocol = NS(sensitivity_variants=[NS(id="v1"), NS(id="v2")])
    monkeypatch.setattr(discovery_safeguards, "latest_protocol", lambda ctx: protocol)
    base = dict(measure="OR", ci_low=1.2)
    one = est(**base, id="one", estimate=1.4, ci_high=1.7, variant_id="v1")
    two = est(
        id="two", measure="OR", estimate=0.8, ci_low=0.6, ci_high=1.1, variant_id="v2"
    )
    estimates = [est(**base, id="primary", estimate=1.5, ci_high=1.8), one, two]
    claims = [
        dict(
            estimate_id="one",
            tier="direction_and_magnitude_consistent",
            ci_includes_null=False,
        )
    ]
    if complete:
        claims.append(
            dict(estimate_id="two", tier="direction_opposite", ci_includes_null=True)
        )
    ctx, doc = build(tmp_path, estimates)
    found = {
        x["code"] for x in _robustness(doc, _RobustnessParams(variants=claims), ctx)
    }
    assert ("robustness_variants_undeclared" in found) != complete


def test_malformed_receipt_typed(tmp_path):
    ctx, doc = build(tmp_path, [est()])
    save(tmp_path, doc)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/analysis_calls.json").write_text(json.dumps({}))
    result = dispatch("pe_validators_validity", {}, ctx)
    assert result["status"] == "ok"
    assert "prediction_receipt_unreadable" in codes(result)
