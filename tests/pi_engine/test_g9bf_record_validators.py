import json

import pytest
from easyicu.pi_engine.discovery_safeguards import latest_protocol
from easyicu.pi_engine.receipts import write_cohort_flow
from easyicu.pi_engine.registry import dispatch
from test_g9_review import JOURNAL, MANUSCRIPT, codes, freeze, results, write
from test_g9_review import ctx as ctx
from test_g9_review import record_inputs as record_inputs
from test_g9_review import records as records

AXES = ("timing", "cohort", "missingness", "functional_form", "outcome_definition")
UNAVAILABLE_FLOW = {
    "missing": None,
    "null": "null",
    "incomplete": '{"n_rows":100,"non_missing":null}',
    "truncated": '{"n_rows":',
    "deep": "[" * 10_000 + "]" * 10_000,
    "blank": "",
    "partial-counts": '{"n_rows":100,"non_missing":{"endpoint":80,"signal":80}}',
    "duplicate-key": (
        '{"n_rows":100,"non_missing":{},'
        '"non_missing":{"endpoint":80,"signal":80,"score":80}}'
    ),
    "float-total": (
        '{"n_rows":100.0,"non_missing":{"endpoint":80,"signal":80,"score":80}}'
    ),
    "boolean-count": (
        '{"n_rows":100,"non_missing":{"endpoint":false,"signal":80,"score":80}}'
    ),
    "count-exceeds-total": (
        '{"n_rows":100,"non_missing":{"endpoint":101,"signal":80,"score":80}}'
    ),
    "empty-cohort": '{"n_rows":0,"non_missing":{"endpoint":0,"signal":0,"score":0}}',
}


def findings(ctx, tool, code):
    response = dispatch(f"pe_validators_{tool}", {"from_records": True}, ctx)
    assert response["status"] == "ok", response.get("error_code")
    return [
        row["severity"] for row in response["data"]["findings"] if row["code"] == code
    ]


@pytest.mark.parametrize(
    "axis, duplicate, private_receipt",
    [
        *(
            pytest.param(axis, duplicate, "valid", id=f"{axis}-{duplicate}")
            for duplicate in (True, False)
            for axis in AXES
        ),
        *(
            pytest.param("missingness", False, receipt, id=f"private-flow-{receipt}")
            for receipt in UNAVAILABLE_FLOW
        ),
        pytest.param(
            "missingness", False, "zero-observed", id="private-flow-zero-observed"
        ),
    ],
)
def test_record_independence(ctx, record_inputs, axis, duplicate, private_receipt):
    protocol, journal = record_inputs
    protocol["population"] = {
        "icu_stays": "first",
        "age_min": 40,
        "exclude_chronic_dialysis": True,
    }
    outcome = protocol["outcome"]["key"]
    change = outcome if axis == "outcome_definition" and duplicate else "alternative"
    protocol["sensitivity_variants"] = [
        {"id": "variant", "axis": axis, "change": change}
    ]
    build = journal["builder_definitions"][0]
    columns = {
        protocol["exposure"]["key"],
        outcome,
        *(c["key"] for c in protocol["covariates"]),
    }
    build["cohort_flow"]["eligible"]["n"] = 100
    for col in columns:
        build["columns"][col] = {
            "dtype": "float64",
            "non_missing": 100 if duplicate else 80,
        }
    if axis == "missingness":
        path = build["path"].rsplit("/", 1)[-1].removesuffix(".parquet")
        private_path = ctx.private_dir / f"cohort_flow_{path}.json"
        if private_receipt in UNAVAILABLE_FLOW:
            if (contents := UNAVAILABLE_FLOW[private_receipt]) is not None:
                private_path.write_text(contents)
        else:
            counts = dict.fromkeys(columns, 100 if duplicate else 96)
            if private_receipt == "zero-observed":
                counts[outcome] = 0
            private_path.write_text(
                json.dumps(dict(n_rows=100 if duplicate else 104, non_missing=counts))
            )
    table = "tables/variant.parquet"
    broader = {"icu_stays": "all", "age_min": 18, "exclude_chronic_dialysis": False}
    journal["tables"][table] = {
        "population": protocol["population"] if duplicate else broader
    }
    args = {"table_path": table}
    primary = dict(
        id="primary-fit",
        label="signal",
        measure="OR",
        estimate=0.8,
        method="fit",
        n=100,
        ci_low=0.6,
        ci_high=1.1,
    )
    effect = 0.8 + 5e-13 if duplicate and axis in ("timing", "functional_form") else 0.9
    variant = dict(primary, id="variant-fit", variant_id="variant", estimate=effect)
    journal["analyses"].append(
        dict(arguments=args, estimates=[variant], database="miiv")
    )
    freeze(ctx, protocol)
    write(ctx, JOURNAL, json.dumps(journal))
    results(ctx, estimates=[primary, variant])
    result = dispatch(
        "pe_validators_robustness_independence", {"from_records": True}, ctx
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")
    unavailable = private_receipt in UNAVAILABLE_FLOW
    expected = []
    if unavailable:
        expected = [("validator_input_missing", "warning")]
    elif duplicate:
        expected = [("robustness_variant_repeats_primary", "error")]
    findings_result = result["data"]["findings"]
    assert [(row["code"], row["severity"]) for row in findings_result] == expected
    if unavailable:
        assert "exact cohort-flow counts" in findings_result[0]["message"]
    if axis == "missingness":
        write(ctx, MANUSCRIPT, "## Results\nWe ran 1 sensitivity analysis in total.")
        assert codes(ctx, "sensitivity_counts", from_records=True) == [
            *(["validator_input_missing"] if unavailable else []),
            *(["sensitivity_count_mismatch"] if unavailable or duplicate else []),
        ]
    if axis == "cohort" and duplicate:
        protocol["population"] = {}
        journal["tables"][table] = {"name": "variant"}
        freeze(ctx, protocol | {"idea_id": "study_amended", "amends": "study"})
        write(ctx, JOURNAL, json.dumps(journal))
        assert findings(
            ctx, "robustness_independence", "robustness_variant_repeats_primary"
        ) == ["error"]


@pytest.mark.parametrize(
    "prose,values,blocked",
    [
        ("The calibration slope[^1] was above 1.", (0.7,), True),
        ("The calibration slope was above 1.", (0.7, 0.8), True),
        (
            "The calibration slope[^1] was above 1.\n\n[^1]: evidence=slope-0",
            (0.7, 1.2),
            True,
        ),
        (
            "The calibration slope (0.7)[^1] was above 1.\n\n[^1]: evidence=slope-0",
            (0.7,),
            True,
        ),
        *[
            (f"The calibration slope {form} was above 1.\n\n[^1]: evidence=slope-0", (0.7, 1.2), True)
            for form in ("(0.7) [^1]", "[^1] (0.7)")
        ],
        (
            "The calibration slope (0.7[^1]) was above 1.\n\n[^1]: evidence=nonexistent",
            (0.7,),
            False,
        ),
        ("The calibration slope was below 1.", (0.7, 0.8), False),
        ("The calibration slope was above 1.", (0.7, 1.2), False),
        (
            "The calibration slope (0.7[^1]) was above 1.\n\n[^1]: evidence=slope-0",
            (0.7, 1.2),
            True,
        ),
        ("The calibration slope was above 1.2.", (0.7, 0.8), False),
        ("```text\nThe calibration slope was above 1.\n```", (0.7, 0.8), False),
    ],
)
def test_record_calibration_directions(ctx, prose, values, blocked):
    write(ctx, MANUSCRIPT, "## Results\n" + prose + "\n")
    results(
        ctx,
        estimates=[
            dict(
                id=f"slope-{i}",
                label="Slope",
                measure="calibration_slope",
                estimate=value,
                method="validation",
            )
            for i, value in enumerate(values)
        ],
    )
    assert findings(ctx, "calibration_direction", "calibration_direction_mismatch") == (
        ["error"] if blocked else []
    )
    if "nonexistent" in prose:
        assert findings(ctx, "calibration_direction", "validator_input_missing") == [
            "warning"
        ]


@pytest.mark.parametrize("from_records,binding", [(False, ""), (True, ""), (False, "[^1]")])
def test_calibration_empty_optional_panel(ctx, from_records, binding):
    write(ctx, MANUSCRIPT, f"## Results\nThe calibration slope{binding} was above ideal.\n\n[^1]: evidence=unavailable")
    results(ctx, estimates=[])
    expected = ["validator_input_missing"] if from_records or binding else []
    assert codes(ctx, "calibration_direction", from_records=from_records) == expected


def test_calibration_undefined_footnote_keeps_missing_evidence_warning(ctx):
    write(ctx, MANUSCRIPT, "## Results\nThe calibration slope (0.7[^prediction]) was below 1.\n")
    results(ctx, estimates=[])
    response = dispatch("pe_validators_calibration_direction", {}, ctx)
    assert (response["status"], response["guard"]) == ("ok", "passed")
    assert [(item["code"], item["severity"]) for item in response["data"]["findings"]] == [
        ("validator_input_missing", "warning")
    ]


@pytest.mark.parametrize("axes", [AXES, *[(axis,) for axis in AXES], ()])
def test_record_sensitivity_counts(ctx, record_inputs, axes):
    protocol, journal = record_inputs
    protocol["sensitivity_variants"] = [
        {"id": axis, "axis": axis, "change": "alternative"} for axis in axes
    ]
    freeze(ctx, protocol)
    if "missingness" in axes:
        write_cohort_flow(
            ctx.workspace,
            "synthetic",
            [],
            {"n_rows": 104, "non_missing": {"signal": 96, "endpoint": 96, "score": 96}},
            private_dir=ctx.private_dir,
        )
    estimates = [
        dict(
            id=axis + "-fit",
            variant_id=axis,
            label="signal",
            measure="OR",
            estimate=0.9,
            method="fit",
        )
        for axis in axes
    ]
    results(ctx, estimates=estimates[::2])
    journal["analyses"].extend(
        dict(
            database="miiv",
            variant_id=e["variant_id"],
            estimates=[dict(e, variant_id=None)],
        )
        for e in estimates
    )
    write(ctx, JOURNAL, json.dumps(journal))
    for section, prose, blocked in (
        ("Results", f"We ran {len(axes) + 1} sensitivity analyses in total.", True),
        ("Discussion", f"We ran {len(axes) + 1} sensitivity analyses in total.", False),
        ("Results", f"We ran {len(axes)} sensitivity analyses in total.", False),
        (
            "Results",
            f"{max(0, len(axes) - 1)} sensitivity analyses included a model check.",
            False,
        ),
    ):
        write(ctx, MANUSCRIPT, f"## {section}\n{prose}\n")
        assert findings(ctx, "sensitivity_counts", "sensitivity_count_mismatch") == (
            ["error"] if blocked else []
        )


def test_blank_axis_total(ctx):
    write(
        ctx, MANUSCRIPT, "## Results\nWe performed 2 sensitivity analyses in total.\n"
    )
    row = dict(spec_id="v1", axis="", point_estimate=0.9, converged=True)
    assert codes(ctx, "sensitivity_counts", panel={"rows": [row]}) == [
        "sensitivity_count_mismatch"
    ]


@pytest.mark.parametrize("tool", ("sensitivity_counts", "robustness_independence"))
def test_missing_variants(ctx, record_inputs, tool):
    protocol, _ = record_inputs
    del protocol["sensitivity_variants"]
    freeze(ctx, protocol)
    assert findings(ctx, tool, "validator_input_missing") == ["warning"]


def test_descriptive_variant(ctx, record_inputs):
    protocol, _ = record_inputs
    protocol.update(kind="descriptive", exposure=None)
    protocol["method"]["arguments"]["model"]["covariates"] = ["score"]
    protocol["sensitivity_variants"] = [dict(id="v1", axis="cohort", change="alt")]
    freeze(ctx, protocol)
    assert findings(ctx, "robustness_independence", "validator_input_missing") == [
        "warning"
    ]


def test_untagged_outcome_duplicate(ctx, records):
    _, journal = records
    args = latest_protocol(ctx).method.arguments
    estimate = dict(
        label="signal", measure="OR", estimate=0.8, ci_low=0.6, ci_high=1.1, n=100
    )
    primary = dict(
        tool="pe_methods_cox", database="miiv", arguments=args, estimates=[estimate]
    )
    variant = primary | {
        "arguments": args | {"model": args["model"] | {"event": "alternative"}}
    }
    journal["analyses"] = [primary, variant]
    write(ctx, JOURNAL, journal)
    assert findings(
        ctx, "robustness_independence", "robustness_variant_repeats_primary"
    ) == ["error"]


@pytest.mark.parametrize(
    ("scenario", "effect", "expected"),
    [
        ("unknown_db", 0.9, []),
        ("subgroup", 0.8, ["error"]),
        ("subgroup", 1.4, []),
        ("unsupported", 0.8, ["error"]),
        ("landmark", 0.95, []),
        ("rounded", 0.92, []),
    ],
)
def test_reviewed_variant_records(ctx, record_inputs, scenario, effect, expected):
    protocol, journal = record_inputs
    args, variant_path = protocol["method"]["arguments"], "tables/v1.parquet"
    axis, change = {
        "landmark": ("cohort", "landmark 24h"),
        "rounded": ("missingness", "multiple imputation"),
    }.get(scenario, ("timing", "48h"))
    protocol["sensitivity_variants"] = [dict(id="v1", axis=axis, change=change)]
    primary = dict(
        id="p",
        label="signal",
        measure="HR",
        estimate=0.8,
        ci_low=0.6,
        ci_high=1.1,
        n=100,
        method="cox_ph",
    )
    variant = dict(primary, id="v1-fit", variant_id="v1", estimate=effect)
    fit = dict(
        tool="pe_methods_cox", database="miiv", arguments=args, estimates=[primary]
    )
    unknown = dict(fit, database="synthetic", estimates=[variant])
    journal["analyses"] = [unknown, fit] if scenario == "unknown_db" else [fit]
    if scenario == "subgroup":
        subgroup = dict(primary, id="sub", estimate=1.4, ci_low=1.1, ci_high=1.8, n=60)
        journal["analyses"].append(
            dict(
                fit,
                arguments=dict(args, table_path="tables/subgroup.parquet"),
                estimates=[subgroup],
            )
        )
        if effect == 1.4:
            variant.update(subgroup, id="v1-fit")
    if scenario == "unsupported":
        journal["analyses"].append(
            dict(fit, estimates=[dict(primary, estimate=None, supported=False)])
        )
    if scenario == "landmark":
        journal["tables"][variant_path] = dict(population={}, landmark_hours=24)
    if scenario == "rounded":
        variant_path = args["table_path"]
        journal["builder_definitions"][0].update(
            cohort_flow={"source_icu_stays": {"n": 100}},
            columns={
                key: dict(dtype="float64", non_missing=100)
                for key in ("signal", "endpoint", "score")
            },
        )
    journal["analyses"].append(
        dict(fit, arguments=dict(args, table_path=variant_path), estimates=[variant])
    )
    freeze(ctx, protocol)
    write(ctx, JOURNAL, journal)
    results(ctx, estimates=[primary, variant])
    if scenario == "rounded":
        assert codes(ctx, "robustness_independence", from_records=True) == [
            "validator_input_missing"
        ]
    assert (
        findings(ctx, "robustness_independence", "robustness_variant_repeats_primary")
        == expected
    )


def test_record_multi_estimate_sensitivity_count(ctx, record_inputs):
    protocol, journal = record_inputs
    model = dict(
        duration="elapsed",
        event="endpoint",
        group_by="signal",
        group_levels=[0, 1],
        evaluation_times=[28],
    )
    protocol["method"].update(
        tool="pe_methods_km",
        arguments=dict(protocol["method"]["arguments"], model=model),
    )
    protocol["sensitivity_variants"] = [
        dict(id="v1", axis="timing", change="landmark 24h")
    ]
    estimates = [
        dict(
            id=f"km_{i}",
            variant_id="v1",
            label=f"group_{i} at 28",
            measure="survival_probability",
            estimate=estimate,
            ci_low=low,
            ci_high=high,
            n=100,
            method="kaplan_meier",
        )
        for i, (estimate, low, high) in enumerate(
            ((0.85, 0.8, 0.9), (0.72, 0.65, 0.79)), 1
        )
    ]
    journal["analyses"] = [
        dict(
            tool="pe_methods_km",
            database="miiv",
            variant_id="v1",
            estimates=estimates,
            arguments=dict(table_path="tables/v1.parquet"),
        )
    ]
    freeze(ctx, protocol)
    write(ctx, JOURNAL, journal)
    write(ctx, MANUSCRIPT, "## Results\nWe ran 1 sensitivity analysis in total.")
    assert findings(ctx, "sensitivity_counts", "sensitivity_count_mismatch") == []
