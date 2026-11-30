"""Reach the installed X156 ports through native PI dispatch and receipts."""

import json

import pandas as pd
import pytest
import test_g4bb1_population_context as builder
import test_x156_i_conformal as conformal
import test_x156_p_longitudinal as longitudinal
import test_x156_survival_ports as survival
import test_x156d_dynamic_prediction as dynamic
import test_x156g_feature_attribution as attribution
import test_x156r_sensitivity as sensitivity

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis

TOOL = "pe_methods_ext"
survival_ctx = survival.ctx
longitudinal_ctx = longitudinal.ctx
sensitivity_ctx = sensitivity.workspace
dynamic_case = dynamic.case
attribution_case = attribution.case
conformal_case = conformal.workspace
synthetic = builder.synthetic


@pytest.fixture
def reconciliation_inputs(synthetic, monkeypatch):
    def load(column, database, source, id_col, selected, **kwargs):
        values = [i % 3 for i in selected] if column.key == "age" else 8.5
        return pd.DataFrame({id_col: selected, column.key: values}), None

    monkeypatch.setattr(tools_data, "_load_column", load)
    built = dispatch_recorded(
        "pe_data_build_table",
        survival.BUILD | {"concepts": [{"key": "age"}, {"key": "weight"}]},
        synthetic,
    )
    assert built["status"] == "ok", built.get("error_code")
    key = survival.build_table_key(read_analysis(synthetic)["tables"][survival.TABLE])
    model = survival.h_model() | {"event_column": "age", "time_column": "weight"}
    return synthetic, dict(table_path=key, model=model)


@pytest.fixture
def workflow_inputs(survival_ctx):
    survival.write_table(survival_ctx, survival.survival_fixture(False))
    return survival_ctx, dict(table_path=survival.TABLE_KEY, model=survival.k_model())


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


EVALUE, PANEL, CONTROL, MEDIATION = sensitivity.METHODS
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
)


def call(ctx, method, params):
    return dispatch_recorded(TOOL, {"method": method, "params": params}, ctx)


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
    expected, decision = guard_output(json.loads(json.dumps(direct)), ctx)
    assert (expected["status"], decision) == ("ok", "passed")
    result = call(ctx, key, params)
    assert result.pop("guard") == "passed"
    result.pop("skills", None)  # Dispatch attaches host skill pointers.
    # Attribution generates a fresh filename on each run. Compare its content.
    for payload in (result, expected):
        payload["files"] = [
            json.loads((ctx.workspace / path).read_text()) for path in payload["files"]
        ]
    assert result == expected

    *prior, receipt = read_analysis(ctx)["analyses"]
    assert prior == before["analyses"]
    assert receipt["tool"] == TOOL
    assert receipt["arguments"] == {"method": key, "params": params}
    assert receipt["table"] == before["tables"].get(params.get("table_path"))
    if fixture_name in {"reconciliation_inputs", "workflow_inputs"}:
        audit = result["data"]["time_to_event_reconciliation"]
        assert audit["table_path"] == params["table_path"]
        assert survival.TABLE not in json.dumps([result, receipt])
