from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.builder_definitions import render_cohort
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.table import ICUTable


@pytest.fixture
def synthetic_renal(tmp_path, monkeypatch):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    (tmp_path / "receipts").mkdir()
    ids = [f"synthetic-{i}" for i in range(50)]
    id_col = "stay_id"
    state = SimpleNamespace(history=True, load_sizes={})
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: id_col)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *a, **kw: (ids, {"source_icu_stays": {"n": len(ids)}}))

    def load(key, **kwargs):
        if key not in {*tools_data._DIALYSIS_FLAGS, "crea", "kdigo_aki", "los_icu", "peep"}:
            raise FileNotFoundError
        selected = kwargs["patient_ids"][id_col]
        state.load_sizes[key] = len(selected)
        pos = pd.Series([ids.index(i) for i in selected])
        frame = pd.DataFrame({id_col: selected})
        if key in {*tools_data._DIALYSIS_FLAGS, "los_icu"}:
            if key != "los_icu" and not state.history:
                raise FileNotFoundError
            frame[key] = 48.0 if key == "los_icu" else pos.lt(10)
            return {key: frame}
        frame["hour"] = 6.0
        value_col = key
        if key == "kdigo_aki":
            value_col = "aki_stage_reference"
            frame[value_col] = pos.mod(3)
            frame["aki_reference"] = frame[value_col].gt(0)
            evidence_status = frame["aki_reference"].map({True: "positive", False: "negative"})
            for stage, evidence in [("creat", "creatinine"), ("uo", "urine"), ("rrt", "rrt")]:
                frame[f"aki_stage_{stage}_reference"] = frame[value_col]
                frame[f"{evidence}_evidence_status"] = evidence_status
        else:
            frame[key] = pos.astype(float) + 1
        return {
            key: ICUTable(
                frame,
                id_columns=[id_col],
                index_column="hour",
                value_column=value_col,
                time_basis=tools_data.RELATIVE_HOURS,
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    return ctx, state


def build(ctx, exposure, outcome, option):
    def columns(key):
        return [{"key": key, "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}] if key else []

    outcomes = [{"key": outcome}] if outcome == "los_icu" else columns(outcome)
    params = {"name": "dialysis_policy", "concepts": columns(exposure), "outcomes": outcomes}
    if option is not None:
        params["population"] = {"exclude_chronic_dialysis": option}
    result = dispatch_recorded("pe_data_build_table", params, ctx)
    assert result["status"] == "ok", result.get("error_code")
    return result


@pytest.mark.parametrize(
    ("exposure", "outcome", "option", "history", "status"),
    [
        pytest.param("crea", "los_icu", True, True, "applied", id="renal-exposure-opt-in"),
        pytest.param("kdigo_aki", None, True, True, "applied", id="aki-exposure-opt-in"),
        pytest.param("crea", "los_icu", True, False, "unavailable", id="renal-exposure-unavailable"),
        pytest.param("crea", "los_icu", None, True, "disabled", id="renal-exposure-default"),
        pytest.param("crea", "los_icu", False, True, "disabled", id="renal-exposure-opt-out"),
        pytest.param(None, "crea", False, True, "disabled", id="renal-outcome-opt-out"),
        pytest.param("peep", None, True, True, "applied", id="nonrenal-opt-in"),
        pytest.param(None, "crea", None, True, "applied", id="renal-outcome-default"),
    ],
)
def test_chronic_dialysis_screen(synthetic_renal, exposure, outcome, option, history, status):
    ctx, state = synthetic_renal
    state.history = history
    result = build(ctx, exposure, outcome, option)
    data = result["data"]
    files = result["files"]
    population = next(d for d in data["definitions"] if d["key"] == "population")
    screen = population["population_rules"]["chronic_dialysis"]
    assert screen["status"] == status
    assert ("esrd_dialysis" in state.load_sizes) == (status != "disabled")
    expected_rows = 40 if status == "applied" else 50
    assert state.load_sizes[exposure or outcome] == expected_rows
    assert pq.ParquetFile(ctx.workspace / files[0]).metadata.num_rows == expected_rows
    if status == "applied":
        assert data["cohort_flow"]["chronic_dialysis"] == {"n": 40, "excluded": 10}
        methods = render_cohort([{"path": files[0], **data}]).lower()
        assert "chronic dialysis" in methods and "applied" in methods
    elif status == "unavailable":
        assert screen["reason"] == tools_data._DIALYSIS_UNAVAILABLE
        assert (ctx.workspace / files[1]).read_text().count("chronic dialysis screen: unavailable") == 1
    else:
        assert "chronic_dialysis" not in data["cohort_flow"]
        if option is False:
            assert screen["reason"] == "disabled by analyst"
