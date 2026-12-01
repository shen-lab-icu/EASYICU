"""Reach the installed X156 ports through native PI dispatch and receipts."""

import json
from unittest.mock import Mock

import pandas as pd
import pytest
import test_g4bb1_population_context as builder
import test_x156_i_conformal as conformal
import test_x156_p_longitudinal as longitudinal
import test_x156_survival_ports as survival
import test_x156d_dynamic_prediction as dynamic
import test_x156g_feature_attribution as attribution
import test_x156r_sensitivity as sensitivity
import test_x156w_diagnostics as diagnostics

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext._survival_table_binding import resolve_build_table
from easyicu.pi_engine.receipts import (
    RunReceipt,
    dispatch_recorded,
    read_analysis,
    read_receipt,
)

TOOL = "pe_methods_ext"
survival_ctx = survival.ctx
longitudinal_ctx = longitudinal.ctx
sensitivity_ctx = sensitivity.workspace
dynamic_case = dynamic.case
attribution_case = attribution.case
conformal_case = conformal.workspace
diagnostics_ctx = diagnostics.ctx
synthetic = builder.synthetic


@pytest.fixture
def cox_inputs(diagnostics_ctx):
    return diagnostics_ctx, diagnostics.params(diagnostics_ctx, diagnostics.panel(), diagnostics.COX)


@pytest.fixture
def km_inputs(diagnostics_ctx):
    return diagnostics_ctx, diagnostics.params(diagnostics_ctx, diagnostics.survival(), diagnostics.KM)


@pytest.fixture
def calibration_inputs(diagnostics_ctx):
    return diagnostics_ctx, diagnostics.params(diagnostics_ctx, diagnostics.scores(), diagnostics.CAL)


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
    (diagnostics.cox.METHODS[0], "cox_inputs", {"model": diagnostics.COX | {"time_cut": 12}}),
    (diagnostics.km.METHODS[0], "km_inputs", {}),
    (diagnostics.calibration.METHODS[0], "calibration_inputs", {}),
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
        if key == "km_logrank":
            for row in payload["data"]["estimates"]:
                row["id"] = row["id"].removeprefix(row.pop("model_id") + "_")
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


@pytest.mark.parametrize(
    "name",
    [
        "batch42patient_id123",
        "batch42patientid123",
        "patient42id123",
        "batch_subject",
        "batch2stay3",
        "batch_hadmid42",
        "batch_icustay7",
        "batch_icu_stay7",
        "batch2person3",
        "batch_mrn3",
        "batch2id3",
        "study_Batch",
        "study-arm",
        "study/name",
        "study\n",
        "7study",
        "study_" + "z" * 43,
        "",
        None,
        # Reviewer probe rvlb_x156hkfx4 (logs/name_probe.log): guard identifier vocabulary.
        "caseid123",
        "mrnid",
        "mrnid7",
        "x_mrnid",
        "batch_mrnid_7",
        "x2mrnid",
        "mycaseid123",
        "xpatientid3",
        "caseidx12",
        "visitid9",
        "admissionid42",
        "patientunitstayid7",
        "uniquepid3",
        "encounterid9",
        "record_key5",
        "ssn_5",
        "batch_10023456",
    ],
)
def test_native_builder_refuses_unsafe_names(synthetic, name, monkeypatch):
    tool = "pe_data_build_table"
    (synthetic.workspace / "receipts").mkdir()
    tracker = RunReceipt(synthetic, {}, [tool])
    select = Mock(wraps=tools_data._select_stays)
    monkeypatch.setattr(tools_data, "_select_stays", select)
    args = survival.BUILD | {"name": name}

    built = dispatch_recorded(tool, args, synthetic)
    tracker.record_tool(tool, built)
    assert (built["status"], built["error_code"], built["guard"]) == (
        "error",
        "pe_invalid_arguments",
        "passed",
    )
    assert built["files"] == []
    assert not (synthetic.workspace / "tables").exists()
    select.assert_not_called()

    opened = Mock(wraps=survival.h.SecureDirectory)
    monkeypatch.setattr(survival.h, "SecureDirectory", opened)
    model = survival.h_model() | {"event_column": "age", "time_column": "weight"}
    result = call(
        synthetic,
        "event_time_reconciliation",
        {"table_path": survival.build_table_key(args), "model": model},
    )
    assert result["error_code"] == "pe_invalid_arguments"
    opened.assert_not_called()
    journal = read_analysis(synthetic)
    receipt = read_receipt(synthetic.workspace)
    assert journal == {"tables": {}, "analyses": []}
    assert receipt["deliverables"] == []
    assert "path" not in receipt["tools_called"][0]
    if name:
        payload = json.dumps([built, result, journal, receipt])
        assert json.dumps(name)[1:-1] not in payload
        assert f"tables/{name}.parquet" not in payload


@pytest.mark.parametrize(
    "name",
    [
        "x",
        "outpatient_staying_valid2",
        "study_" + "z" * 42,
        "case_mix2",
        "admission_cohort",
    ],
)
def test_native_builder_safe_names_resolve_by_key(reconciliation_inputs, name):
    ctx, params = reconciliation_inputs
    args = read_analysis(ctx)["tables"][survival.TABLE] | {"name": name}
    built = dispatch_recorded("pe_data_build_table", args, ctx)
    assert (built["status"], built["guard"]) == ("ok", "passed")
    path = f"tables/{name}.parquet"
    key = survival.build_table_key(read_analysis(ctx)["tables"][path])
    result = call(ctx, "event_time_reconciliation", params | {"table_path": key})
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert result["data"]["time_to_event_reconciliation"]["table_path"] == key
    assert path not in json.dumps([result, read_analysis(ctx)["analyses"]])


@pytest.mark.parametrize("journal_name", ["caseid123", "mrnid7"])
def test_prefix_journal_identifier_name_refuses_by_key(
    reconciliation_inputs, monkeypatch, journal_name
):
    ctx, params = reconciliation_inputs
    monkeypatch.setattr(tools_data, "identifier_table_name", lambda name: False)
    args = read_analysis(ctx)["tables"][survival.TABLE] | {"name": journal_name}
    assert dispatch_recorded("pe_data_build_table", args, ctx)["status"] == "ok"
    key = survival.build_table_key(
        read_analysis(ctx)["tables"][f"tables/{journal_name}.parquet"]
    )
    assert resolve_build_table(ctx, key) == ""
    result = call(ctx, "event_time_reconciliation", params | {"table_path": key})
    assert (result["status"], result["error_code"]) == ("error", "pe_invalid_arguments")
    assert journal_name not in json.dumps(result)
