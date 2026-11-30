"""Synthetic parity and disclosure checks for the measurement methods."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_x156m_measurement import METHODS
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.table import ICUTable

REF = Path(__file__).parent / "fixtures/x156/m_reference.json"
AUDIT, WINDOWS = (method["run"] for method in METHODS)
REL = 1e-6  # Legacy estimators are deterministic. The projected counts match exactly.


def synthetic(n=40, observed=20):
    units = np.arange(n)
    eligible = units < observed
    lact = pd.DataFrame(
        {
            "stay_id": np.tile(units, 3),
            "clock": np.repeat([1.0, 0.5, 0.0], n),
            "lact": np.r_[
                np.where(eligible, 5.0, np.nan),
                np.where(eligible, 3.0, np.nan),
                np.where(eligible, 2.0, np.nan),
            ],
        }
    )
    lact = lact.loc[lact["clock"].eq(1) | lact["stay_id"].lt(observed + 10)]
    return {
        "lact": lact,
        "age": pd.DataFrame({"stay_id": units, "age": eligible.astype(float)}),
        "crea": pd.DataFrame(
            {"stay_id": units, "clock": 0.5, "crea": np.where(eligible, 1.5, np.nan)}
        ),
    }


def window(key, start=0, end=1, aggregation="count"):
    return {
        "key": key,
        "absence": "as_recorded",
        "window": {"start_hours": start, "end_hours": end, "clip": {"end": "none"}},
        "aggregation": aggregation,
    }


@pytest.fixture
def build(tmp_path, monkeypatch):
    ctx = EngineWorkspace(tmp_path, "project", "study").create_run(
        "session",
        "run",
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
    )
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )

    def run(n=40, observed=20, *, name="measurements", discordant=False, concepts=None):
        fixture = synthetic(n, observed)
        if discordant:
            fixture["age"]["age"] = 1 - fixture["age"]["age"]
        monkeypatch.setattr(
            tools_data, "_select_stays", lambda *_: (list(range(n)), {})
        )

        def load(key, **_):
            source = fixture[key]
            if "clock" in source:
                source = ICUTable(source, id_columns=["stay_id"], index_column="clock")
            return {key: source}

        monkeypatch.setattr(tools_data.api, "load_concepts", load)
        result = dispatch_recorded(
            "pe_data_build_table",
            {
                "name": name,
                "concepts": concepts
                or [
                    window("lact"),
                    window("lact", 1, 2),
                    {"key": "age"},
                    window("crea", aggregation="mean"),
                ],
            },
            ctx,
        )
        assert result["status"] == "ok", result.get("error_code")
        return result["data"]["path"]

    return ctx, run


def success(method, ctx, **params):
    result = method(ctx, params).model_dump()
    assert result["status"] == "ok", result.get("error_code")
    assert guard_output(result, ctx)[1] == "passed"
    return result["data"]


def test_legacy_parity(build):
    ctx, run = build
    reference = json.loads(REF.read_text())
    table_path = run()
    windows = success(
        WINDOWS, ctx, table_path=table_path, columns=["lact_h0_1", "lact_h1_2"]
    )
    for record, expected in zip(
        windows["windows"].values(), reference["windows"], strict=True
    ):
        for key, value in expected.items():
            assert record[key] == pytest.approx(value, rel=REL)
        assert record["window"]["bounds"] == "half-open"
        assert record["source_concept"] == "lact"
    early = windows["windows"]["lact_h0_1"]
    assert early["zero_observation_n"] == early["unknown_n"] == 10
    audit = success(
        AUDIT,
        ctx,
        table_path=table_path,
        columns=["age", "crea"],
        provenance={"age": "lact_h1_2"},
    )
    for key, value in reference["availability"].items():
        assert audit["variables"]["age"][key] == value
    assert audit["variables"]["age"]["exact_zero_fields"] == ["value_missing_n"]
    assert (
        audit["sensitivity"]["complete_case_n"]
        == reference["sensitivity"]["complete_case"]
    )
    for method in ("mean_imputation", "median_imputation"):
        assert (
            audit["sensitivity"]["imputation_eligible_n"]
            == reference["sensitivity"][method]
        )
    for method, columns in zip(METHODS, (["age"], ["lact_h0_1"]), strict=True):
        params = {"table_path": table_path, "columns": columns}
        result = dispatch_recorded(
            "pe_methods_ext", {"method": method["key"], "params": params}, ctx
        )
        assert (result["status"], result["guard"]) == ("ok", "passed")


def test_small_cells_suppress_complement_and_multiplicity(build):
    ctx, run = build
    path = run(observed=5)
    windows = success(WINDOWS, ctx, table_path=path, columns=["lact_h0_1"])["windows"]
    for key, value in windows["lact_h0_1"].items():
        if key.endswith("_n"):
            assert value is None
    audit = success(AUDIT, ctx, table_path=path, columns=["crea"])
    assert audit["variables"]["crea"]["missing_n"] is None
    assert audit["sensitivity"]["complete_case_n"] is None


def test_empty_source_preserves_zero(build):
    ctx, run = build
    path = run(n=0)
    record = success(WINDOWS, ctx, table_path=path, columns=["lact_h0_1"])["windows"][
        "lact_h0_1"
    ]
    assert "total_n" in record["exact_zero_fields"]
    assert "unknown_n" in record["exact_zero_fields"]


@pytest.mark.parametrize("method", [AUDIT, WINDOWS])
def test_invalid_params(method):
    for args in (
        None,
        {},
        {"table_path": "../bad", "columns": ["age"]},
        {"table_path": "tables/build.parquet", "columns": ["age", "age"]},
        {"table_path": "tables/build.parquet", "columns": [""]},
    ):
        assert method(None, args).error_code == "measurement_invalid_arguments"


def test_invalid_roles_and_provenance(build):
    ctx, run = build
    path = run(discordant=True)
    params = {"table_path": path, "columns": ["age"]}
    assert WINDOWS(ctx, params).error_code == "measurement_count_window_required"
    for name in ("stay_id", "   ", "lact"):
        assert (
            AUDIT(ctx, params | {"columns": [name]}).error_code
            == "measurement_column_unavailable"
        )
    assert (
        AUDIT(ctx, params | {"provenance": {"age": "age"}}).error_code
        == "measurement_invalid_arguments"
    )
    assert (
        AUDIT(ctx, params | {"provenance": {"age": "lact_h1_2"}}).error_code
        == "measurement_provenance_invalid"
    )


def test_build_binding_refuses_links_replacement_and_other_paths(build):
    ctx, run = build
    path = run(concepts=[{"key": "age"}])
    run(name="later", concepts=[window("lact")])
    assert (
        success(AUDIT, ctx, table_path=path, columns=["age"])["variables"]["age"][
            "total_n"
        ]
        == 40
    )
    table = ctx.workspace / path
    params = {"table_path": path, "columns": ["age"]}
    other = table.with_name("other.parquet")
    os.link(table, other)
    assert AUDIT(ctx, params).status == "error"
    assert AUDIT(ctx, params | {"table_path": "tables/other.parquet"}).status == "error"
    table.unlink()
    table.symlink_to(other.name)
    assert AUDIT(ctx, params).status == "error"
    table.unlink()
    os.mkfifo(table)
    assert AUDIT(ctx, params).status == "error"
    table.unlink()
    table.write_bytes(other.read_bytes())
    assert AUDIT(ctx, params).error_code == "measurement_build_required"
    (ctx.workspace / "receipts/analysis_calls.json").write_text("{")
    assert AUDIT(ctx, params).error_code == "measurement_input_unreadable"
