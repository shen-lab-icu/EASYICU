import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded

TIMED = {"key": "lact", "window": {"start_hours": 0, "end_hours": 12}, "aggregation": "max"}
OUTCOMES = ["los_icu", "icu_death"]
BUILD_CODES = {"landmark_missing", "los_competing_risk", "high_missingness",
               "unclustered_repeat_stays"}
METHOD_CODES = BUILD_CODES | {"table_one_missing", "unadjusted_regression"}


@pytest.fixture
def ctx(tmp_path):
    return ToolContext("synthetic", "synthetic", tmp_path,
                       {"database": "miiv", "path": str(tmp_path)},
                       EngineConfig(engine="pi"), tmp_path / "guard.jsonl")


def build_fixture(monkeypatch, *, n=100):
    ids = list(range(n))
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda *_: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (ids, {"eligible": {"n": n}}))
    monkeypatch.setattr(tools_data, "_terminal_clip", lambda *_, **__: (None, {}))
    monkeypatch.setattr(tools_data, "registered_definition", lambda *_: None)

    def load(column, _db, _source, id_col, _ids, **_):
        values = np.arange(n, dtype=float)
        if column.key == "bili":
            values[: n // 5] = np.nan
        return pd.DataFrame({id_col: ids, column.key: values}), None

    monkeypatch.setattr(tools_data, "_load_column", load)


def build(ctx, **options):
    args = dict(name="synthetic", concepts=[TIMED, {"key": "bili"}], outcomes=OUTCOMES)
    return dispatch_recorded("pe_data_build_table", args | options, ctx)


def advice(result):
    assert result["status"] == "ok", result.get("error_code")
    assert result["guard"] in {"passed", "redacted"}
    findings = result["data"].get("advisories", {})
    for code, item in findings.items():
        assert item["code"] == code and item["severity"] == "advisory"
        assert item["message"] and item["suggested_tool"].startswith("pe_")
    return findings


def test_builder_advice(ctx, monkeypatch):
    build_fixture(monkeypatch)
    findings = advice(build(ctx))
    assert findings.keys() == BUILD_CODES
    assert findings["landmark_missing"]["suggested_landmark_hours"] == 12
    clean = build(ctx, name="clean", concepts=[TIMED], outcomes=[])
    assert not advice(clean) and "advisories" not in clean["data"]


def write_table(ctx, *, missing=20, tags=None, spec=None, seen=()):
    path = "tables/synthetic.parquet"
    (ctx.workspace / "tables").mkdir(exist_ok=True)
    (ctx.workspace / "receipts").mkdir(exist_ok=True)
    i = np.arange(100)
    tbl = pa.table({"lact": np.sin(i), "age": 40.0 + i % 17, "los_icu": 18.0 + i % 51,
                    "observed": pa.array(i % 3 == 0), "arm": i % 2, "patient_id": i // 2,
                    "bili": pa.array(i.astype(float), mask=i < missing)})
    meta = {tools_data.ABSENCE_SEMANTICS_METADATA: json.dumps(tags or {}).encode()}
    pq.write_table(tbl.replace_schema_metadata(meta), ctx.workspace / path, row_group_size=25)
    default = dict(name="synthetic", concepts=[TIMED], outcomes=OUTCOMES)
    journal = {"tables": {path: default | (spec or {})},
               "analyses": [{"tool": "pe_methods_" + verb} for verb in seen]}
    (ctx.workspace / "receipts/analysis_calls.json").write_text(json.dumps(journal))
    return path


def method(ctx, path, verb="linear", **kwargs):
    model = {"outcome": "los_icu", "covariates": ["lact"]} if verb == "linear" else {}
    return dispatch_recorded(f"pe_methods_{verb}", {"table_path": path, "model": model | kwargs}, ctx)


@pytest.mark.parametrize("excluded, options, model", [
    (set(), {}, {}),
    ({"landmark_missing"}, {"spec": {"landmark_hours": 12}}, {}),
    ({"los_competing_risk"}, {"spec": {"outcomes": [
        {"key": "los_icu", "los_death": "competing_declared"}, "icu_death"]}}, {}),
    ({"unclustered_repeat_stays"}, {"spec": {"population": {"index_stay": "first"}}}, {}),
    ({"unclustered_repeat_stays"}, {"spec": {"population": {"index_stay": "first_per_hospitalization"}}}, {}),
    ({"high_missingness"}, {"missing": 10}, {}),
    ({"high_missingness"}, {"tags": {"bili": "positive_only_event"}}, {}),
    ({"high_missingness"}, {"tags": {"bili": "conditional_event_time"}}, {}),
    ({"unadjusted_regression"}, {}, {"covariates": ["lact", "age"]}),
    ({"high_missingness", "table_one_missing", "los_competing_risk"},
     {"seen": ["ipw_missing", "describe", "competing_risks"]}, {}),
    ({"high_missingness"}, {"seen": ["missing_data"]}, {}),
])
def test_method_advice(ctx, excluded, options, model):
    result = method(ctx, write_table(ctx, **options), **model)
    assert advice(result).keys() == METHOD_CODES - excluded
    assert result["data"]["estimates"] and result["data"]["tables"]


def test_clustered_stratified_model(ctx):
    path = write_table(ctx)
    result = method(ctx, path, "cox", duration="los_icu", event="observed",
                    covariates=["lact"], strata=["arm"], patient_cluster="patient_id")
    assert advice(result).keys() == METHOD_CODES - {
        "unclustered_repeat_stays", "unadjusted_regression"}


def test_extended_method_advice(ctx):
    path = write_table(ctx)
    result = method(ctx, path, "ordered_trends", group_by="arm",
                    group_levels=[0, 1], continuous_outcome="los_icu",
                    binary_outcome="observed")
    assert "table_one_missing" in advice(result)



def test_small_build_missingness(ctx, monkeypatch):
    build_fixture(monkeypatch, n=9)
    result = build(ctx, concepts=[{"key": "bili"}], outcomes=[])
    assert not advice(result)


def test_unpublishable_landmark_hours(ctx):
    timed = TIMED | {"window": {"start_hours": 0, "end_hours": 10.0 ** 9}}
    result = method(ctx, write_table(ctx, spec={"concepts": [timed]}))
    assert "suggested_landmark_hours" not in advice(result)["landmark_missing"]
