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


def context(path):
    return ToolContext(
        "synthetic",
        "synthetic",
        path,
        {},
        EngineConfig(engine="pi"),
        path / "guard.jsonl",
    )


def document(estimates, tables=()):
    return ResultsDocument.model_validate(
        dict(
            question="Synthetic",
            database="synthetic",
            cohort_flow=[],
            definitions=[],
            estimates=estimates,
            tables=list(tables),
        )
    )


def estimate(**kwargs):
    return {
        "id": "metric",
        "label": "score",
        "measure": "AUROC",
        "method": "sandbox",
        "estimate": 0.78,
        **kwargs,
    }


def findings(ctx, estimates, tables=(), split=None):
    return {
        item["code"]
        for item in _validity(
            document(estimates, tables), _ValidityParams(prediction_split=split), ctx
        )
    }


def table(columns, rows, title="Threshold"):
    return dict(id="threshold", title=title, columns=columns, rows=rows)


def write_results(path, estimates):
    (path / "results").mkdir()
    (path / "results/result_tables.json").write_text(
        document(estimates).model_dump_json()
    )


def test_native_prediction_receipt(tmp_path):
    ctx = context(tmp_path)
    write_results(tmp_path, [estimate(n=200, events=100)])
    before = dispatch("pe_validators_validity", {}, ctx)
    assert "prediction_split_unavailable" in {
        x["code"] for x in before["data"]["findings"]
    }
    rng = np.random.default_rng(91)
    frame = pd.DataFrame(
        dict(
            unit=np.arange(240),
            subject=np.arange(240),
            group=["evaluate"] * 240,
            outcome=rng.integers(0, 2, 240),
            probability=rng.uniform(0.2, 0.8, 240),
        )
    )
    (tmp_path / "tables").mkdir()
    frame.to_parquet(tmp_path / "tables/input.parquet")
    validation = dict(
        unit_id_column="unit",
        subject_id_column="subject",
        split_column="group",
        outcome_column="outcome",
        probability_column="probability",
        evaluation_split="evaluate",
        analysis_unit="subject",
        thresholds=[0.5],
        calibration_bins=3,
    )
    result = dispatch_recorded(
        "pe_methods_prediction_validation",
        dict(table_path="tables/input.parquet", model=dict(validation=validation)),
        ctx,
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")
    after = dispatch("pe_validators_validity", {}, ctx)
    assert "prediction_split_unavailable" not in {
        x["code"] for x in after["data"]["findings"]
    }


def test_prediction_metric_context(tmp_path):
    ctx = context(tmp_path)
    assert not findings(
        ctx, [estimate(measure="event_rate", estimate=0.18, n=200, events=36)]
    )
    split = dict(unit="patient", patient_overlap=False)
    assert not findings(
        ctx, [estimate(measure="brier_score", estimate=1.2)], split=split
    )
    assert not findings(ctx, [estimate(n=200, events=200)], split=split)
    assert "prediction_metric_out_of_bounds" in findings(
        ctx, [estimate(estimate=1.2)], split=split
    )


@pytest.mark.parametrize(
    "columns,rows",
    [
        (
            "true_positive_n false_positive_n true_negative_n false_negative_n n".split(),
            [[10, 10, 10, 10, 500]],
        ),
        ("tp fp tn fn n".split(), [[10, 10, 10]]),
        ("tp fp tn fn n".split(), [[-5, 15, 80, 10, 100]]),
    ],
)
def test_prediction_table_fail_closed(tmp_path, columns, rows):
    split = dict(unit="patient", patient_overlap=False)
    assert "prediction_table_inconsistent" in findings(
        context(tmp_path), [estimate()], [table(columns, rows)], split
    )


def test_rounded_confusion_counts(tmp_path):
    split = dict(unit="patient", patient_overlap=False)
    result = findings(
        context(tmp_path),
        [estimate()],
        [table("tp fp tn fn n".split(), [[10, 10, 60, 10, 100]])],
        split,
    )
    assert "prediction_table_inconsistent" not in result


def test_adjustment_and_positivity(tmp_path):
    ctx = context(tmp_path)
    balance = table(
        ["smd_before", "smd_after"],
        [[0.4, 0.05]],
        "Covariate balance before and after IPTW",
    )
    match = table(["smd_after"], [[0.05]], "Matched cohort balance")
    assert not findings(
        ctx, [estimate(measure="RD", method="propensity_score_matching")], [match]
    )
    assert not findings(ctx, [estimate(measure="RD", method="iptw")], [balance])
    assert _weighting_family("aiptw") == "iptw"
    for status in ("No violation", "no positivity failure"):
        overlap = table(["status"], [[status]], "Positivity")
        assert "positivity_violation" not in findings(
            ctx, [estimate(measure="RD")], [overlap]
        )
    overlap = table(["status"], [["positivity failure"]], "Positivity")
    assert "positivity_violation" in findings(ctx, [estimate(measure="RD")], [overlap])


def test_partial_variant_claims(tmp_path, monkeypatch):
    from easyicu.pi_engine import discovery_safeguards

    monkeypatch.setattr(
        discovery_safeguards,
        "latest_protocol",
        lambda ctx: NS(sensitivity_variants=[NS(id="v1"), NS(id="v2")]),
    )
    primary = estimate(
        id="primary", measure="OR", estimate=1.5, ci_low=1.2, ci_high=1.8
    )
    one = estimate(
        id="one", measure="OR", estimate=1.4, ci_low=1.2, ci_high=1.7, variant_id="v1"
    )
    two = estimate(
        id="two", measure="OR", estimate=0.8, ci_low=0.6, ci_high=1.1, variant_id="v2"
    )
    claim = dict(
        estimate_id="one",
        tier="direction_and_magnitude_consistent",
        ci_includes_null=False,
    )

    def check(estimates, claims):
        return {
            x["code"]
            for x in _robustness(
                document(estimates),
                _RobustnessParams(variants=claims),
                context(tmp_path),
            )
        }

    assert "robustness_variants_undeclared" in check([primary, one, two], [claim])
    claim2 = dict(estimate_id="two", tier="direction_opposite", ci_includes_null=True)
    assert "robustness_variants_undeclared" not in check(
        [primary, one, two], [claim, claim2]
    )


def test_malformed_receipt_typed(tmp_path):
    ctx = context(tmp_path)
    write_results(tmp_path, [estimate()])
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/analysis_calls.json").write_text(json.dumps({}))
    result = dispatch("pe_validators_validity", {}, ctx)
    assert result["status"] == "ok"
    assert "prediction_receipt_unreadable" in {
        x["code"] for x in result["data"]["findings"]
    }
