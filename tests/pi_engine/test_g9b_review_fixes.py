import pytest

from easyicu.pi_engine import validators_w2b
from easyicu.pi_engine.registry import dispatch
from test_g2_endpoint_coverage import freeze as freeze_endpoints
from test_g9_review import JOURNAL, MANUSCRIPT, RESULTS, freeze, results, write
from test_g9_review import ctx as ctx
from test_g9_review import record_inputs as record_inputs


@pytest.mark.parametrize("metrics", [0, 2, None])
def test_record_calibration_requires_readable_metrics(ctx, metrics):
    write(ctx, MANUSCRIPT, "The calibration slope was above one.")
    if metrics is None:
        write(ctx, RESULTS, "{broken")
    else:
        results(
            ctx,
            estimates=[
                dict(
                    id=f"slope-{index}",
                    label="Slope",
                    measure="calibration_slope",
                    estimate=value,
                    method="validation",
                )
                for index, value in enumerate([0.8, 0.7][:metrics])
            ],
        )
    response = dispatch(
        "pe_validators_calibration_direction", {"from_records": True}, ctx
    )
    assert response["status"] == "ok"
    assert [f["code"] for f in response["data"]["findings"]] == [
        {None: "results_unreadable", 0: "validator_input_missing", 2: "calibration_direction_mismatch"}[metrics]
    ]


@pytest.mark.parametrize(
    "database, matched", [("MIMIC-IV", True), ("mimiciv", True), ("eicu", False)]
)
def test_record_sensitivity_matches_database_aliases(ctx, record_inputs, database, matched):
    protocol, journal = record_inputs
    protocol["sensitivity_variants"].pop()
    freeze(ctx, protocol)
    method = protocol["method"]
    args = method["arguments"]
    journal["analyses"] = [
        dict(
            tool=method["tool"],
            database=database,
            arguments={**args, "model": {**args["model"], "event": "alternative"}},
            estimates=[dict(label="signal", estimate=0.8)],
        )
    ]
    write(ctx, JOURNAL, journal)
    panel = validators_w2b._record_inputs("sensitivity_counts", ctx, [])["panel"]
    assert [row["point_estimate"] for row in panel["rows"]] == [
        0.8 if matched else None
    ]


@pytest.mark.parametrize("missing", [False, True])
def test_effect_measure_uses_frozen_spec_location_and_handles_its_absence(ctx, missing):
    freeze_endpoints(ctx, "first")
    results(ctx)
    spec = "results/specs/synthetic.json"
    if missing:
        (ctx.workspace / spec).unlink()
    response = dispatch("pe_validators_effect_measure", {}, ctx)
    assert response["status"] == "ok" and response["guard"] == "passed"
    findings = response["data"]["findings"]
    if missing:
        assert [(f["code"], f["severity"], f["finding_class"], f["location"]) for f in findings] == [
            ("results_unreadable", "error", "integrity", RESULTS)
        ]
    else:
        assert findings[0]["location"] == f"{spec}#/endpoints/0"
