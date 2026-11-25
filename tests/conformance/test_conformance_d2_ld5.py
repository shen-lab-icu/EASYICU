"""Synthetic witnesses that make each D2 rule observable under mutation."""
import logging

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_d2_ld5 as d2
from tools.conformance.core import Context

logging.getLogger("easyicu").setLevel(logging.ERROR)


@pytest.fixture
def ctx():
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_derived; CREATE SCHEMA mimiciv_hosp")
        db.execute("""CREATE TABLE mimiciv_icu.icustays AS
            SELECT 'synthetic' AS stay_id, 'person' AS subject_id, 'encounter' AS hadm_id,
            TIMESTAMP '2000-01-01' AS intime, TIMESTAMP '2000-01-03' AS outtime""")
        db.execute("CREATE TEMP VIEW d2_stays AS FROM mimiciv_icu.icustays")
        yield Context(db, None, pd.Index(["synthetic"], name="stay_id"))


def outputs(generator, concept=None):
    return {rule: series.iloc[0] for name, rule, series in generator if concept is None or name == concept}


def test_mutation_pressor_rate_field_units_weight_boundary_and_zero(ctx):
    ctx.db.execute("""CREATE TABLE mimiciv_icu.inputevents AS
        SELECT stay_id,221906 itemid, intime+dt starttime,intime+dt+INTERVAL 1 HOUR endtime,
               rate, rateuom, patientweight, 7.2 amount, 'mg' amountuom
        FROM d2_stays CROSS JOIN (VALUES (INTERVAL '-30 minutes',.001,'mg/kg/min',60),
            (INTERVAL '1 hour',0,'mcg/kg/min',60), (INTERVAL '2 hours',.5,'mcg/min',60))
        r(dt,rate,rateuom,patientweight)""")
    v = outputs(d2.rate_sql_probes(ctx))
    assert v["row_rate_stock_units"] == 1
    assert v["recorded_rate"] == v["start_in_window"] == .5
    assert v["amount_duration"] != v["row_rate_stock_units"]
    ctx.db.execute("DELETE FROM mimiciv_icu.inputevents WHERE rate > 0")
    v = outputs(d2.rate_sql_probes(ctx))
    assert v["row_rate_stock_units"] == 0 and pd.isna(v["no_zero"])
    ctx.db.execute("UPDATE mimiciv_icu.inputevents SET rate=12,rateuom='mcg/min'")
    v = outputs(d2.rate_sql_probes(ctx))
    assert v["row_rate_stock_units"] == 12 and v["row_weight_normalization"] == .2


def test_mutation_equivalent_factors_and_concurrency(ctx, monkeypatch):
    monkeypatch.setattr(d2.d1, "vaso_ref", lambda ctx, spec, mode: pd.Series(index=ctx.stays, dtype=float))
    ctx.db.execute("""CREATE TABLE mimiciv_derived.vasoactive_agent AS
        SELECT stay_id,intime+dt starttime,intime+dt+INTERVAL 1 HOUR endtime,
               norepinephrine,.02 epinephrine,.5 phenylephrine,15 dopamine,2.4 vasopressin
        FROM d2_stays CROSS JOIN (VALUES (INTERVAL '1 hour',.2)) r(dt,norepinephrine)""")
    v = outputs(d2.equivalent_probes(ctx))
    assert v["interval_stock_factors"] == .52
    assert v["interval_largest_agent"] == .2
    assert v["interval_native_factors"] != v["vasopressin_hour_unconverted"] != v["interval_stock_factors"]
    ctx.db.execute("""INSERT INTO mimiciv_derived.vasoactive_agent
        SELECT stay_id,starttime+INTERVAL 1 HOUR,endtime+INTERVAL 1 HOUR,
        .3,0,0,0,0 FROM mimiciv_derived.vasoactive_agent""")
    v = outputs(d2.equivalent_probes(ctx))
    assert v["sum_of_agent_peaks"] > v["interval_stock_factors"]


def test_mutation_vent_gap_terminal_class_and_singleton(ctx):
    ctx.db.execute("""CREATE TABLE mimiciv_derived.ventilator_setting AS
        SELECT stay_id,intime+dt charttime, mode ventilator_mode, NULL::VARCHAR ventilator_mode_hamilton
        FROM d2_stays CROSS JOIN (VALUES (INTERVAL '0 hour','CMV'),(INTERVAL '8 hour','CMV'),
            (INTERVAL '24 hour','CMV'),(INTERVAL '25 hour','CMV')) r(dt,mode);
        CREATE TABLE mimiciv_derived.oxygen_delivery AS
        SELECT stay_id,intime+dt charttime,device o2_delivery_device_1 FROM d2_stays CROSS JOIN
        (VALUES (INTERVAL '9 hours','High flow nasal cannula'),(INTERVAL '10 hours','High flow nasal cannula'),
            (INTERVAL '12 hours','Tracheostomy tube'),(INTERVAL '13 hours','Tracheostomy tube'),
            (INTERVAL '40 hours','Bipap mask ')) r(dt,device);""")
    results = {(name,rule): series.iloc[0] for name,rule,series in d2.ventilation_probes(ctx)}
    assert results["vent_hours","chart_gap_6h"] < results["vent_hours","chart_14h"]
    assert results["vent_hours","chart_terminal_at_last_setting"] < results["vent_hours","chart_14h"]
    assert results["vent_hours","chart_trach"] > results["vent_hours","chart_14h"]
    assert results["vent_class","chart_hfnc"] != results["vent_class","chart_14h"]
    assert results["vent_hours","chart_no_gap"] >= results["vent_hours","chart_14h"]
    ctx.db.execute("""INSERT INTO mimiciv_derived.oxygen_delivery SELECT stay_id,
        intime+INTERVAL 42 HOUR charttime,'None' FROM d2_stays""")
    values = outputs(d2.ventilation_probes(ctx), "vent_class")
    assert values["chart_keep_singletons"] != values["chart_14h"]


def test_mutation_sepsis_baseline_first_any_and_order(ctx):
    si = "SELECT 'synthetic' AS stay_id, si FROM (VALUES (0),(60)) r(si)"
    sofa = "SELECT 'synthetic' AS stay_id, h, sofa FROM (VALUES (0,2),(24,2),(61,1),(62,3)) r(h,sofa)"
    assert d2.sepsis_join(ctx, si, sofa, first=True, cumulative=True).empty
    assert d2.sepsis_join(ctx, si, sofa, first=True).h.iloc[0] == 0
    any_si = d2.sepsis_join(ctx, si, sofa, cumulative=True)
    assert any_si.h.iloc[0] == 62 and any_si.si.iloc[0] == 60
    si = "SELECT 'synthetic' AS stay_id, si FROM (VALUES (0),(60)) r(si)"
    sofa = "SELECT 'synthetic' AS stay_id, h, sofa FROM (VALUES (22,2),(59,3)) r(h,sofa)"
    assert d2.sepsis_join(ctx, si, sofa, order="si").si.iloc[0] == 0


def test_mutation_pairing_direction_and_date_fallback(ctx):
    ctx.db.execute("""CREATE TABLE d2_abx AS
        SELECT stay_id,subject_id,hadm_id,'vancomycin' antibiotic,intime+INTERVAL 2 DAY starttime,
        intime+INTERVAL 3 DAY stoptime FROM d2_stays;
        CREATE TABLE mimiciv_hosp.microbiologyevents AS
        SELECT subject_id,hadm_id,'sample' micro_specimen_id,intime::DATE chartdate,
        NULL::TIMESTAMP charttime,'culture' spec_type_desc,
        NULL::INT org_itemid,NULL::VARCHAR org_name FROM d2_stays""")
    query = d2.stock_select("suspicion_of_infection").replace("mimiciv_derived.antibiotic AS abx","d2_abx AS abx")
    assert ctx.db.execute(f"SELECT sum(suspected_infection) FROM ({query})").fetchone()[0] == 1
    variant = query.replace("me72.charttime IS NULL","FALSE").replace("me24.charttime IS NULL","FALSE")
    assert ctx.db.execute(f"SELECT sum(suspected_infection) FROM ({variant})").fetchone()[0] == 0
    for sql in (query, variant):
        optimized = sql.replace("LEFT JOIN me AS me", "JOIN me AS me")
        assert ctx.db.execute(f"SELECT count(*),sum(suspected_infection) FROM ({sql})").fetchone() == (
            ctx.db.execute(f"SELECT count(*),sum(suspected_infection) FROM ({optimized})").fetchone()
        )
    ctx.db.execute("UPDATE mimiciv_hosp.microbiologyevents SET charttime=chartdate::TIMESTAMP")
    variant = query.replace("INTERVAL '72' HOUR","INTERVAL '24' HOUR")
    assert ctx.db.execute(f"SELECT sum(suspected_infection) FROM ({variant})").fetchone()[0] == 0


def test_mutation_sofa_component_substitutions(ctx, monkeypatch):
    key = ["sofa_"+k for k in d2.EASY]
    frame = pd.DataFrame({"stay_id":["synthetic"],"charttime":[0.0],"sofa":[0.0],**{k:[0.0] for k in key}})
    monkeypatch.setattr(ctx, "load", lambda *_a, **_kw: {"sofa":frame})
    components = ",".join(f"1 AS {k}_24hours" for k in d2.SOFA)
    ctx.db.execute(f"CREATE TABLE mimiciv_derived.sofa AS SELECT stay_id,intime endtime,{components} FROM d2_stays")
    v = outputs(d2.sofa_probes(ctx))
    assert v["native_rebuilt"] == 0 and v["all_components"] == 6
    for k in d2.EASY:
        assert v[k] == 1


def test_mutation_stock_prescription_route_name_and_specimen(ctx, monkeypatch):
    monkeypatch.setattr(d2.d1, "sepsis_alt", lambda ctx, *_: pd.Series(0, index=ctx.stays))
    ctx.db.execute("""CREATE TABLE mimiciv_hosp.prescriptions AS
        SELECT subject_id,hadm_id,'vancomycin' drug,'OD' route,'MAIN' drug_type,
               intime+INTERVAL 4 HOUR starttime,intime+INTERVAL 6 HOUR stoptime FROM d2_stays;
        CREATE TABLE mimiciv_hosp.microbiologyevents AS
        SELECT subject_id,hadm_id,'sample' micro_specimen_id,intime::DATE chartdate,
               intime+INTERVAL 1 HOUR charttime,'culture' spec_type_desc,
               NULL::INT org_itemid,NULL::VARCHAR org_name FROM d2_stays""")
    ctx.db.execute(f"CREATE VIEW mimiciv_derived.antibiotic AS {d2.stock_select('antibiotic')}")
    result = outputs(d2.pairing_probes(ctx))
    assert result["stock_pairing_rebuilt"] == 0 and result["stock_pairing_no_route_filter"] == 1
    ctx.db.execute("UPDATE mimiciv_hosp.prescriptions SET route='IV',drug='ala-tet'")
    result = outputs(d2.pairing_probes(ctx))
    assert result["stock_pairing_rebuilt"] == 1 and result["easy_prescription_names"] == 0
    ctx.db.execute("UPDATE mimiciv_hosp.microbiologyevents SET spec_type_desc=NULL")
    result = outputs(d2.pairing_probes(ctx))
    assert result["stock_pairing_rebuilt"] == 0 and result["non_null_specimen_not_required"] == 1


def test_mutation_tally_checks_observed_union_grid_and_negative_pair():
    stays = pd.Index(["both_missing","nearby","negative","mismatch"],name="stay_id")
    ref = pd.Series([None,2.0,0.0,8.0],index=stays)
    baseline = pd.Series([None,3.0,None,5.0],index=stays)
    alternate = pd.Series([None,4.0,0.0,8.0],index=stays)
    stats = d2.tally(ref, baseline, alternate, d2.SPEC["sep3_onset"], ref.notna(), stays)
    assert stats[:8] == (3,1,1,3,2,0,2,1)
