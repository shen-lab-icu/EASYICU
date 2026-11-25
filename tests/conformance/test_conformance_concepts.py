from dataclasses import replace
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cohort as cohort
from tools.conformance import concepts_renal as renal
from tools.conformance import core

ID = core.ID

def demo_keys():
    return pd.Index([f"fake-stay-{i}" for i in range(30)], name=ID)

def concept(module, name, window=None):
    return next(s for s in module.CONCEPTS if s.name == name and s.window == window)

def fake_context(monkeypatch, sql, kernel, builder):
    from easyicu.pi_engine import tools_data
    stays = demo_keys()
    ctx = core.Context(None, Path("."), stays)
    ctx.sql = sql
    def load(names, batch, **options):
        return {names[0]: kernel(names[0], batch, **options)}
    def l1(column, database, source, id_col, batch):
        return pd.DataFrame({ID: batch, column.key: builder(column, batch)}), {}
    ctx.load = load
    monkeypatch.setattr(tools_data, "_load_column", l1)
    return ctx

def test_urine_recomputation_survives_all_three_layers(monkeypatch):
    def sql(query, params):
        return pd.DataFrame({ID: demo_keys(), "value": 10})
    def kernel(key, batch):
        return pd.DataFrame({ID: batch, "charttime": 1, key: 10 if key == "kdigo_urine_input" else 30})
    ctx = fake_context(monkeypatch, sql, kernel, lambda c, b: 20)
    spec = concept(renal, "urine_24h", (0, 24))
    rows = core.collect(ctx, [spec], [ctx.stays[:10], ctx.stays[10:]])
    assert rows[0][2]["counts"]["trailing_vs_fixed_window"] == 30
    assert rows[1][2]["counts"]["trailing_vs_fixed_window"] == 30
    assert rows[2][2]["counts"]["unexplained"] == 30
    assert "trailing_vs_fixed_window" not in rows[2][2]["counts"]

def test_los_grid_rule_and_stock_recomputation_across_layers(monkeypatch):
    def sql(query, params=None):
        return pd.DataFrame({ID: demo_keys(), "value": 0.123 if "microseconds" in query else 0.12})
    def kernel(key, batch, **options):
        return pd.DataFrame({ID: batch, key: 0.123})
    ctx = fake_context(monkeypatch, sql, kernel, lambda c, b: 0.123)
    spec = concept(cohort, "los_icu")
    rows = core.collect(ctx, [spec], [ctx.stays])
    assert [row["counts"]["grid"] for _, _, row in rows] == [30, 30, 0]
    assert [row["counts"].get("stock_los_precision") for _, _, row in rows] == [0, 0, None]
    assert ctx.scratch["report_notes"] == [f"{layer} LOS stock rounding reconciled count 30" for layer in ("L1", "L2")]

def test_stage_kernel_and_builder_use_same_available_and_coalesced_modes(monkeypatch):
    from easyicu.pi_engine import builder_aki
    def kernel(key, batch, **options):
        assert key == "kdigo_aki" and not options
        output = {ID: batch, "charttime": 1, "aki_stage_reference": 3, "aki_stage_rrt_reference": float("nan")}
        output.update(dict.fromkeys(builder_aki._STATUS, "negative"))
        return pd.DataFrame(output)
    def builder(column, batch):
        frame = kernel("kdigo_aki", batch)
        return builder_aki.apply_aki_mode(frame, column.key, ID, "charttime", column.missing_components)[0]
    def sql(query, params):
        return pd.DataFrame({ID: demo_keys(), "value": float("nan"), "seen": False})
    ctx = fake_context(monkeypatch, sql, kernel, builder)
    s = concept(renal, "kdigo_rrt", (0, 48))
    legacy = replace(s, name="kdigo_rrt_coalesced", missing_components="coalesced")
    rows = core.collect(ctx, [s, legacy], [ctx.stays])
    assert [row["counts"]["na_vs_zero"] for _, _, row in rows] == [30, 30, 0, 0, 0, 0]
    assert len(ctx.scratch["report_notes"]) == 2
    assert all(note.endswith("affected count 30") for note in ctx.scratch["report_notes"])

def test_creatinine_hour_floor_and_null_filter(monkeypatch):
    idx = demo_keys()
    field = "creat_low_past_48hr"
    def sql(query, params):
        assert f"d.{field} IS NOT NULL" in query
        return pd.DataFrame({ID: idx, "second": 5400, field: 2.0})
    def kernel(key, batch):
        assert key == "kdigo_creat"
        return pd.DataFrame({ID: batch, "charttime": 1, field: 2.0})
    ctx = fake_context(monkeypatch, sql, kernel, lambda c, b: None)
    s = replace(concept(renal, field, (0, 168)), diagnose=None)
    rows = core.collect(ctx, [s], [idx])
    assert rows[1][2]["n_both"] == "30"
    assert rows[1][2]["counts"]["unexplained"] == 0

def test_stock_rrt_distinguishes_recorded_mode_from_all_active_dialysis(tmp_path):
    with duckdb.connect(":memory:",config={"temp_directory": str(tmp_path)}) as db:
        db.execute("""
            CREATE SCHEMA mimiciv_derived;
            CREATE SCHEMA mimiciv_icu;
            CREATE TABLE mimiciv_icu.icustays AS
              SELECT k AS stay_id, TIMESTAMP '2020-01-01' AS intime, TIMESTAMP '2020-01-03' AS outtime
              FROM (VALUES ('synthetic-crrt'), ('synthetic-other')) AS demo(k);
            CREATE TABLE mimiciv_derived.crrt AS
              SELECT 'synthetic-crrt' AS stay_id, TIMESTAMP '2020-01-01 01:00:00' AS charttime, 'demo-mode' AS crrt_mode;
            CREATE TABLE mimiciv_derived.rrt AS
              SELECT 'synthetic-other' AS stay_id, TIMESTAMP '2020-01-01 01:00:00' AS charttime, 1 AS dialysis_active;
        """)
        ctx = core.Context(db, Path("."), pd.Index([], name=ID))
        ref = renal.sql_asset(ctx, "rrt_reference", [0, 48])
    assert ref["all_active_rrt"].count() == 2
    assert ref["value"].count() == 1 and ref["seen"].sum() == 1

def test_stock_trimmed_urine_recomputes_fraction_of_boundary_segment(tmp_path):
    with duckdb.connect(":memory:",config={"temp_directory": str(tmp_path)}) as db:
        db.execute("""
            CREATE SCHEMA mimiciv_derived;
            CREATE SCHEMA mimiciv_icu;
            CREATE TABLE mimiciv_icu.icustays AS SELECT 'synthetic' AS stay_id, TIMESTAMP '2020-01-01' AS intime;
            CREATE TABLE mimiciv_derived.urine_output AS
              SELECT stay_id, intime + (h * INTERVAL '1 hour') AS charttime, ml AS urineoutput
              FROM mimiciv_icu.icustays CROSS JOIN (VALUES (0,10), (2,100), (4,20), (7,30)) AS sample(h,ml);
            CREATE TABLE mimiciv_derived.kdigo_uo AS
              SELECT stay_id, intime + INTERVAL '7 hours' AS charttime, 10 AS weight, 0.5 AS uo_rt_6hr,
                     CAST(NULL AS DOUBLE) AS uo_rt_12hr, CAST(NULL AS DOUBLE) AS uo_rt_24hr
              FROM mimiciv_icu.icustays;
        """)
        ctx = core.Context(db, Path("."), pd.Index([], name=ID))
        result = renal.sql_asset(ctx, "urine_trimmed_reference")
    assert len(result) == 1
    assert result["rate"].iloc[0] == pytest.approx(100 / 60)


def test_weight_reference_prioritizes_admission_and_exposes_alternatives(tmp_path):
    with duckdb.connect(":memory:", config={"temp_directory": str(tmp_path)}) as db:
        db.execute("""
            CREATE SCHEMA mimiciv_derived;
            CREATE SCHEMA mimiciv_icu;
            CREATE TABLE mimiciv_derived.weight_durations AS
              SELECT 'synthetic' AS stay_id, kind AS weight_type,
                     TIMESTAMP '2020-01-01' + (h * INTERVAL '1 hour') AS starttime, kg AS weight
              FROM (VALUES ('daily', 1, 75), ('admit', 2, 70)) AS sample(kind,h,kg);
            CREATE TABLE mimiciv_icu.chartevents AS
              SELECT 'synthetic' AS stay_id, 226531 AS itemid, 150 AS valuenum,
                     TIMESTAMP '2020-01-01' AS charttime;
        """)
        ctx = core.Context(db, Path("."), pd.Index([], name=ID))
        result = renal.sql_asset(ctx, "weight_reference")
    assert result["value"].iloc[0] == 70
    assert result["daily_weight"].iloc[0] == 75
    assert result["converted_pounds"].iloc[0] == pytest.approx(68.04, abs=0.01)


def test_creatinine_source_and_cap_probes_change_only_selected_dimension(tmp_path):
    with duckdb.connect(":memory:", config={"temp_directory": str(tmp_path)}) as db:
        db.execute("""
            CREATE SCHEMA mimiciv_hosp;
            CREATE SCHEMA mimiciv_icu;
            CREATE TABLE mimiciv_icu.icustays AS
              SELECT 'synthetic' AS stay_id, 'synthetic-subject' AS subject_id,
                     TIMESTAMP '2020-01-01' AS intime, TIMESTAMP '2020-01-03' AS outtime;
            CREATE TABLE mimiciv_hosp.labevents AS
              SELECT subject_id, intime+(h*INTERVAL '1 hour') AS charttime, code AS itemid, measure AS valuenum
              FROM mimiciv_icu.icustays CROSS JOIN (VALUES (0,50912,30), (1,52546,2), (2,50912,1)) AS sample(h,code,measure);
            CREATE TABLE mimiciv_icu.chartevents AS
              SELECT stay_id, intime AS charttime, 220615 AS itemid, CAST(NULL AS DOUBLE) AS valuenum
              FROM mimiciv_icu.icustays WHERE FALSE;
        """)
        ctx = core.Context(db, Path("."), pd.Index([], name=ID))
        data = renal.sql_asset(ctx, "creatinine_probes").query("hour == 2").set_index("probe")
    assert data.loc["itemids", "creat_low_past_48hr"] == 2
    assert pd.isna(data.loc["cap", "creat_low_past_48hr"])
    assert data.loc["itemids_and_cap", "creat_low_past_7day"] == 2
