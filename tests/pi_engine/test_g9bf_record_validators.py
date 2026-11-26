import json

import pytest
from easyicu.pi_engine.registry import dispatch
from test_g9_review import JOURNAL, MANUSCRIPT, codes, freeze, results, write
from test_g9_review import ctx as ctx
from test_g9_review import records as records

AXES = ("timing", "cohort", "missingness", "functional_form", "outcome_definition")


def findings(ctx, tool, code):
    response = dispatch(f"pe_validators_{tool}", {"from_records": True}, ctx)
    assert response["status"] == "ok"
    return [row["severity"] for row in response["data"]["findings"] if row["code"] == code]


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("duplicate", [True, False])
def test_record_independence(ctx, records, axis, duplicate):
    protocol, journal = records
    protocol["population"] = {"icu_stays": "first", "age_min": 40, "exclude_chronic_dialysis": True}
    outcome = protocol["outcome"]["key"]
    change = outcome if axis == "outcome_definition" and duplicate else "alternative"
    protocol["sensitivity_variants"] = [{"id": "variant", "axis": axis, "change": change}]
    build = journal["builder_definitions"][0]
    columns = {protocol["exposure"]["key"], outcome, *(c["key"] for c in protocol["covariates"])}
    build["cohort_flow"]["eligible"]["n"] = 100
    for col in columns:
        build["columns"][col] = {"dtype": "float64", "non_missing": 100 if duplicate else 80}
    table = "tables/variant.parquet"
    broader = {"icu_stays": "all", "age_min": 18, "exclude_chronic_dialysis": False}
    journal["tables"][table] = {"population": protocol["population"] if duplicate else broader}
    args = {"table_path": table}
    primary = dict(id="primary-fit", label="signal", measure="OR", estimate=0.8, method="fit", n=100,
                   ci_low=0.6, ci_high=1.1)
    effect = 0.8 + 5e-13 if duplicate and axis in ("timing", "functional_form") else 0.9
    variant = dict(primary, id="variant-fit", variant_id="variant", estimate=effect)
    journal["analyses"].append(dict(arguments=args, estimates=[variant], database="miiv"))
    freeze(ctx, protocol)
    write(ctx, JOURNAL, json.dumps(journal))
    results(ctx, estimates=[primary, variant])
    assert findings(ctx, "robustness_independence", "robustness_variant_repeats_primary") == (
        ["error"] if duplicate else []
    )
    if axis == "cohort" and duplicate:
        protocol["population"] = {}
        journal["tables"][table] = {"name": "variant"}
        freeze(ctx, protocol)
        write(ctx, JOURNAL, json.dumps(journal))
        assert findings(ctx, "robustness_independence", "robustness_variant_repeats_primary") == ["error"]


@pytest.mark.parametrize(
    "prose,values,blocked",
    [
        ("The calibration slope[^1] was above 1.", (0.7,), True),
        ("The calibration slope was above 1.", (0.7, 0.8), True),
        ("The calibration slope[^1] was above 1.\n\n[^1]: evidence=slope-0", (0.7, 1.2), True),
        ("The calibration slope (0.7)[^1] was above 1.\n\n[^1]: evidence=slope-0", (0.7,), True),
        ("The calibration slope (0.7[^1]) was above 1.\n\n[^1]: evidence=nonexistent", (0.7,), False),
        ("The calibration slope was below 1.", (0.7, 0.8), False),
        ("The calibration slope was above 1.", (0.7, 1.2), False),
        ("The calibration slope (0.7[^1]) was above 1.\n\n[^1]: evidence=slope-0", (0.7, 1.2), True),
        ("The calibration slope was above 1.2.", (0.7, 0.8), False),
        ("```text\nThe calibration slope was above 1.\n```", (0.7, 0.8), False),
    ],
)
def test_record_calibration_directions(ctx, prose, values, blocked):
    write(ctx, MANUSCRIPT, "## Results\n" + prose + "\n")
    results(ctx, estimates=[dict(id=f"slope-{i}", label="Slope", measure="calibration_slope",
                                 estimate=value, method="validation") for i, value in enumerate(values)])
    assert findings(ctx, "calibration_direction", "calibration_direction_mismatch") == (
        ["error"] if blocked else []
    )
    if "nonexistent" in prose:
        assert findings(ctx, "calibration_direction", "validator_input_missing") == ["warning"]


@pytest.mark.parametrize("axes", [AXES, *[(axis,) for axis in AXES], ()])
def test_record_sensitivity_counts(ctx, records, axes):
    protocol, journal = records
    protocol["sensitivity_variants"] = [
        {"id": axis, "axis": axis, "change": "alternative"} for axis in axes
    ]
    freeze(ctx, protocol)
    estimates = [dict(id=axis + "-fit", variant_id=axis, label="signal", measure="OR",
                      estimate=0.9, method="fit") for axis in axes]
    results(ctx, estimates=estimates[::2])
    journal["analyses"].extend(
        dict(database="miiv", variant_id=e["variant_id"], estimates=[dict(e, variant_id=None)]) for e in estimates
    )
    write(ctx, JOURNAL, json.dumps(journal))
    for section, prose, blocked in (
        ("Results", f"We ran {len(axes) + 1} sensitivity analyses in total.", True),
        ("Discussion", f"We ran {len(axes) + 1} sensitivity analyses in total.", False),
        ("Results", f"We ran {len(axes)} sensitivity analyses in total.", False),
        ("Results", f"{max(0, len(axes) - 1)} sensitivity analyses included a model check.", False),
    ):
        write(ctx, MANUSCRIPT, f"## {section}\n{prose}\n")
        assert findings(ctx, "sensitivity_counts", "sensitivity_count_mismatch") == (["error"] if blocked else [])


def test_blank_axis_total(ctx):
    write(ctx, MANUSCRIPT, "## Results\nWe performed 2 sensitivity analyses in total.\n")
    row = dict(spec_id="v1", axis="", point_estimate=0.9, converged=True)
    assert codes(ctx, "sensitivity_counts", panel={"rows": [row]}) == ["sensitivity_count_mismatch"]


@pytest.mark.parametrize("tool", ("sensitivity_counts", "robustness_independence"))
def test_missing_variants(ctx, records, tool):
    protocol, _ = records
    del protocol["sensitivity_variants"]
    freeze(ctx, protocol)
    assert findings(ctx, tool, "validator_input_missing") == ["warning"]


def test_descriptive_variant(ctx, records):
    protocol, _ = records
    protocol.update(kind="descriptive", exposure=None)
    protocol["sensitivity_variants"] = [dict(id="v1", axis="cohort", change="alt")]
    freeze(ctx, protocol)
    assert findings(ctx, "robustness_independence", "validator_input_missing") == ["warning"]


def test_untagged_outcome_duplicate(ctx, records):
    protocol, journal = records
    args = protocol["method"]["arguments"]
    estimate = dict(label="signal", measure="OR", estimate=0.8, ci_low=0.6, ci_high=1.1, n=100)
    primary = dict(tool="pe_methods_cox", database="miiv", arguments=args, estimates=[estimate])
    variant = primary | {"arguments": args | {"model": args["model"] | {"event": "alternative"}}}
    journal["analyses"] = [primary, variant]
    write(ctx, JOURNAL, journal)
    assert findings(ctx, "robustness_independence", "robustness_variant_repeats_primary") == ["error"]
