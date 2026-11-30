"""Reach the installed X156 ports through native PI dispatch and receipts."""

import json

import pytest
import test_x156_i_conformal as conformal
import test_x156_l_association as association
import test_x156_p_longitudinal as longitudinal
import test_x156_q_association as adjusted
import test_x156_survival_ports as survival
import test_x156_v_meta_analysis as meta
import test_x156d_dynamic_prediction as dynamic
import test_x156f_early_subtype_assignment as assignment
import test_x156g_feature_attribution as attribution
import test_x156m_measurement as measurement
import test_x156o_preparation as preparation
import test_x156r_sensitivity as sensitivity
from matplotlib import rc_context

from easyicu.pi_engine.contracts import ToolResult
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis

TOOL = "pe_methods_ext"
survival_ctx = survival.ctx
longitudinal_ctx = longitudinal.ctx
sensitivity_ctx = sensitivity.workspace
dynamic_case = dynamic.case
attribution_case = attribution.case
conformal_case = conformal.workspace
assignment_setup = assignment.setup
association_cohort = association.cohort
measurement_build = measurement.build
ctx = preparation.ctx
preparation_build = preparation.build
preparation_frame = preparation.frame
frame = adjusted.frame
adjusted_ctx = adjusted.ctx
meta_ctx = meta.ctx


@pytest.fixture
def reconciliation_inputs(survival_ctx):
    survival.write_table(survival_ctx, survival.reconciliation_fixture())
    return survival_ctx, dict(table_path=survival.TABLE, model=survival.h_model())


@pytest.fixture
def workflow_inputs(survival_ctx):
    survival.write_table(survival_ctx, survival.survival_fixture(False))
    return survival_ctx, dict(table_path=survival.TABLE, model=survival.k_model())


@pytest.fixture
def longitudinal_inputs(longitudinal_ctx):
    frame = longitudinal.synthetic_panel().sample(frac=1, random_state=111)
    frame.to_parquet(longitudinal_ctx.workspace / longitudinal.TABLE, index=False)
    return longitudinal_ctx, longitudinal.DESIGN


@pytest.fixture
def sensitivity_inputs(sensitivity_ctx):
    return sensitivity_ctx, {}


@pytest.fixture
def dynamic_inputs(dynamic_case):
    return dynamic_case[0], dynamic.ARGS


@pytest.fixture
def attribution_inputs(attribution_case):
    return attribution_case[0], attribution.ARGS


@pytest.fixture
def conformal_inputs(conformal_case):
    ctx, path = conformal_case
    conformal.synthetic_scores().to_parquet(path, index=False)
    return ctx, conformal.PARAMS


@pytest.fixture
def assignment_inputs(assignment_setup):
    ctx, params, frozen = assignment_setup()
    assignment._write(ctx, params, frozen)
    return ctx, params


def association_input(cohort, *, landmark):
    path = association.build(cohort, landmark=landmark)
    return cohort[0], {"table_path": path}


@pytest.fixture
def admission_inputs(association_cohort):
    return association_input(association_cohort, landmark=False)


@pytest.fixture
def landmark_inputs(association_cohort):
    return association_input(association_cohort, landmark=True)


@pytest.fixture
def measurement_inputs(measurement_build):
    ctx, build = measurement_build
    return ctx, {"table_path": build()}


@pytest.fixture
def preparation_build_inputs(ctx, preparation_build):
    return ctx, {"table_path": preparation_build["data"]["path"]}


@pytest.fixture
def preparation_frame_inputs(ctx, preparation_frame):
    return ctx, {"table_path": preparation.TABLE}


@pytest.fixture
def adjusted_inputs(adjusted_ctx):
    return adjusted_ctx, adjusted.COMMON


@pytest.fixture
def meta_inputs(meta_ctx):
    # Fix the generated SVG element IDs so both invocations can compare bytes.
    with rc_context({"svg.hashsalt": "x156-dispatch"}):
        yield meta_ctx, meta.fixture()["params"]


EVALUE, PANEL, CONTROL, MEDIATION = sensitivity.METHODS
AUDIT, WINDOWS = measurement.METHODS
OUTLIER = {"variable": "age", "rule": "range_filter", "lower": 35, "upper": 64}
CASES = (
    (survival.h.METHODS[0], "reconciliation_inputs", {}),
    (survival.k.METHODS[0], "workflow_inputs", {}),
    *(
        (method, "longitudinal_inputs", options)
        for method, options in (
            longitudinal.CASES[case] for case in ("mixed", "gee_binomial", "growth")
        )
    ),
    (EVALUE, "sensitivity_inputs", sensitivity.EFFECTS[0]),
    (PANEL, "sensitivity_inputs", sensitivity.panel()),
    (CONTROL, "sensitivity_inputs", sensitivity.CONTROL),
    (MEDIATION, "sensitivity_inputs", sensitivity.MEDIATION),
    (dynamic.dynamic.METHODS[0], "dynamic_inputs", {}),
    (attribution.METHOD, "attribution_inputs", {}),
    (conformal.METHOD, "conformal_inputs", {}),
    (assignment.METHODS[0], "assignment_inputs", {}),
    *(
        (
            method,
            "landmark_inputs" if key.startswith("landmark") else "admission_inputs",
            {k: v for k, v in association.arguments(key).items() if k != "table_path"},
        )
        for key, method in association.METHOD.items()
    ),
    (AUDIT, "measurement_inputs", {"columns": ["age", "crea"]}),
    (WINDOWS, "measurement_inputs", {"columns": ["lact_h0_1", "lact_h1_2"]}),
    (
        preparation.MODELS["outlier_rules"],
        "preparation_build_inputs",
        {"rules": [OUTLIER]},
    ),
    (
        preparation.MODELS["unit_harmonisation"],
        "preparation_build_inputs",
        {"column": "height"},
    ),
    (
        preparation.MODELS["scaling_coding"],
        "preparation_frame_inputs",
        {
            "terms": preparation.TERMS,
            "choices": preparation.CHOICES,
            "training_seed": 1729,
        },
    ),
    (
        preparation.MODELS["missing_data"],
        "preparation_frame_inputs",
        {"model": preparation.COX},
    ),
    *(
        (adjusted.METHOD[key], "adjusted_inputs", options)
        for key, options in (
            adjusted.PARITY[case]
            for case in ("ladder", "poisson", "ordinal", "free", "interaction")
        )
    ),
    (meta.meta.METHODS[0], "meta_inputs", {}),
)


def call(ctx, method, params):
    return dispatch_recorded(TOOL, {"method": method, "params": params}, ctx)


def artifact_contents(workspace, relative):
    path = workspace / relative
    return json.loads(path.read_text()) if path.suffix == ".json" else path.read_bytes()


@pytest.mark.parametrize(
    ("method", "fixture_name", "options"),
    CASES,
    ids=[method["key"] for method, _, _ in CASES],
)
def test_dispatch(method, fixture_name, options, request):
    ctx, defaults = request.getfixturevalue(fixture_name)
    (ctx.workspace / "receipts").mkdir(exist_ok=True)
    key = method["key"]
    params = json.loads(json.dumps(defaults | options))
    before = read_analysis(ctx)

    listing = call(ctx, "list", {})
    assert listing["guard"] == "passed" and listing["data"]["errors"] == []
    hub_keys = {row["key"]: row["hub_keys"] for row in listing["data"]["methods"]}
    assert hub_keys == {m["key"]: list(m["hub_keys"]) for m, _, _ in CASES}
    description = call(ctx, f"describe:{key}", {})
    assert description["guard"] == "passed"
    assert description["data"]["schema"] == method["params_model"].model_json_schema()
    assert read_analysis(ctx) == before

    direct = method["run"](ctx, params)
    if isinstance(direct, ToolResult):
        direct = direct.model_dump(mode="json")
    expected, decision = guard_output(json.loads(json.dumps(direct)), ctx)
    assert (expected["status"], decision) == ("ok", "passed")
    result = call(ctx, key, params)
    assert result.pop("guard") == "passed"
    result.pop("skills", None)  # Dispatch attaches host skill pointers.
    # Compare artifact contents and preserve the link between each generated model and estimate.
    for payload in (result, expected):
        payload["files"] = [
            artifact_contents(ctx.workspace, path) for path in payload["files"]
        ]
        if key in association.METHOD or key in adjusted.METHOD:
            model_ids = {}
            for estimate in payload["data"]["estimates"]:
                model_id = estimate["model_id"]
                assert estimate["id"].startswith(f"{model_id}_")
                estimate["model_id"] = model_ids.setdefault(model_id, len(model_ids))
                estimate["id"] = estimate["id"].removeprefix(f"{model_id}_")
    assert result == expected

    *prior, receipt = read_analysis(ctx)["analyses"]
    assert prior == before["analyses"]
    assert receipt["tool"] == TOOL
    assert receipt["arguments"] == {"method": key, "params": params}
    assert receipt["table"] == before["tables"].get(params.get("table_path"))
