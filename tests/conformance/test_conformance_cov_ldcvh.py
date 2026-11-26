"""Synthetic tests for haematology, differential, and coagulation conformance rows."""

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcvh as cov
from tools.conformance.core import Context

T0, T1, T2 = "2020-01-01 00:00:00", "2020-01-01 12:00:00", "2020-01-02 00:00:00"
DDL = f"""
CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_hosp; CREATE SCHEMA mimiciv_derived;
CREATE TABLE mimiciv_icu.icustays AS SELECT * FROM (VALUES (1,10,100,TIMESTAMP '{T0}',TIMESTAMP '{T1}'),(2,20,200,TIMESTAMP '{T0}',TIMESTAMP '2020-01-03 00:00:00')) t(stay_id,subject_id,hadm_id,intime,outtime);
CREATE TABLE mimiciv_hosp.labevents(subject_id INT,hadm_id INT,specimen_id INT,charttime TIMESTAMP,itemid INT,valuenum DOUBLE);
CREATE TABLE mimiciv_icu.chartevents(stay_id INT,charttime TIMESTAMP,itemid INT,valuenum DOUBLE,valueuom VARCHAR);
CREATE TABLE mimiciv_derived.complete_blood_count(subject_id INT,hadm_id INT,charttime TIMESTAMP,rbc DOUBLE,mch DOUBLE,mchc DOUBLE,mcv DOUBLE,rdw DOUBLE);
CREATE TABLE mimiciv_derived.blood_differential(subject_id INT,hadm_id INT,charttime TIMESTAMP,lymphocytes DOUBLE,neutrophils DOUBLE,eosinophils DOUBLE,basophils DOUBLE,monocytes DOUBLE,lymphocytes_abs DOUBLE,neutrophils_abs DOUBLE);
CREATE TABLE mimiciv_derived.coagulation(subject_id INT,hadm_id INT,charttime TIMESTAMP,d_dimer DOUBLE,fibrinogen DOUBLE);
CREATE TABLE mimiciv_derived.first_day_lab(stay_id INT,abs_lymphocytes_min DOUBLE,abs_neutrophils_max DOUBLE,d_dimer_max DOUBLE,fibrinogen_min DOUBLE);
"""


@pytest.fixture
def ctx():
    db = duckdb.connect(":memory:")
    db.execute(DDL)
    return Context(db, None, pd.Index([1, 2]), layer="L2")


def _sp(nm):
    return next(s for s in cov.CONCEPTS if s.name == nm)


def _hit(ctx, nm, easy, cat, sid):
    sp = _sp(nm)
    d = cov._diagnose(ctx, sp, cov._ref(ctx, sp), pd.Series(easy))
    return bool(d[cat][1].loc[sid])


def test_registry_covers_all_fourteen_concepts():
    w = "rbc mch mchc mcv rdw lymph neut lymph_abs neut_abs eos basos monos d_dimer fgn"
    st = "lymph_abs_min_stock neut_abs_max_stock d_dimer_max_stock fgn_min_stock"
    assert {s.key for s in cov.CONCEPTS} == set(w.split()) and len(cov.CONCEPTS) == 18
    sk = {s.name for s in cov.CONCEPTS if s.name.endswith("_stock")}
    assert sk == set(st.split())


def test_cbc_family_reducers_and_diagnostics(ctx):
    ctx.db.execute(f"""
        INSERT INTO mimiciv_derived.complete_blood_count VALUES
        (10,100,TIMESTAMP '2019-12-31 23:00:00',1,25,30,80,12),(10,100,TIMESTAMP '{T0}',4.5,29,34,88,13.5),
        (10,100,TIMESTAMP '2020-01-01 18:00:00',3.5,31,36,92,16),(10,100,TIMESTAMP '{T2}',2,40,40,110,20),(20,200,TIMESTAMP '2020-01-01 06:00:00',25,28,33,85,14);
        INSERT INTO mimiciv_hosp.labevents VALUES (10,100,1,TIMESTAMP '2020-01-01 05:00:00',51279,0.0),(10,100,1,TIMESTAMP '2020-01-01 05:00:00',51249,0.0),(20,200,2,TIMESTAMP '2020-01-01 06:00:00',51279,2.0),(20,200,2,TIMESTAMP '2020-01-01 06:00:00',51279,25.0),(20,200,3,TIMESTAMP '2020-01-01 23:00:00',51279,1.0),(20,200,3,TIMESTAMP '{T2}',51301,7.0);
    """)
    nms = "rbc_min mch_max mchc_max mcv_max rdw_max".split()
    assert [cov._ref(ctx, _sp(n)).loc[1] for n in nms] == [3.5, 31, 36, 92, 16]
    e1 = {1: 4.5, 2: float("nan")}
    assert _hit(ctx, "rbc_min", e1, "icu_discharge_clip", 1)
    assert _hit(ctx, "rbc_min", e1, "easyicu_plausibility", 2)
    assert _hit(ctx, "rbc_min", {1: 0.0, 2: 25.0}, "reference_plausibility", 1)
    assert cov._alternates(ctx, _sp("rbc_min"))["reference_plausibility"].loc[2] == 25.0
    assert cov._alternates(ctx, _sp("mchc_max"))["reference_plausibility"].loc[1] == 0.0


def test_differential_percent_and_absolute_families(ctx):
    ctx.db.execute(f"""
        INSERT INTO mimiciv_derived.blood_differential VALUES
        (10,100,TIMESTAMP '2020-01-01 02:00:00',12,75,2,0.5,8,1.2,6),(10,999,TIMESTAMP '2020-01-01 04:00:00',20,82,4,1.0,11,0.8,9),(20,200,TIMESTAMP '{T2}',15,70,1,0.2,5,0.5,12);
        INSERT INTO mimiciv_hosp.labevents VALUES (10,100,11,TIMESTAMP '2020-01-01 02:00:00',51244,20),(10,100,12,TIMESTAMP '2020-01-01 03:00:00',51244,-5),(10,100,11,TIMESTAMP '2020-01-01 02:00:00',52769,1500),(10,100,13,TIMESTAMP '2020-01-01 03:00:00',51133,-1),(20,200,14,TIMESTAMP '2020-01-01 23:00:00',51244,18),(20,200,14,TIMESTAMP '2020-01-01 23:00:00',51133,0.7),(20,200,14,TIMESTAMP '{T2}',51301,8.0);
        INSERT INTO mimiciv_icu.chartevents VALUES (2,TIMESTAMP '2020-01-01 08:00:00',229355,11,' K/uL '),(2,TIMESTAMP '2020-01-01 09:00:00',229355,50,'#/uL'),(2,TIMESTAMP '2020-01-01 10:00:00',229357,99,'%'),(2,TIMESTAMP '2020-01-01 10:00:00',229357,88,NULL),(2,TIMESTAMP '2020-01-01 11:00:00',229358,0.4,'k/ul'),(2,TIMESTAMP '2020-01-01 11:00:00',229358,0.1,'#/uL');
        INSERT INTO mimiciv_derived.first_day_lab VALUES (1,0.8,9,NULL,NULL),(2,0.5,12,NULL,NULL);
    """)
    nms = "lymph_min neut_max eos_max basos_max monos_max lymph_abs_min lymph_abs_min_stock neut_abs_max_stock".split()
    got = [cov._ref(ctx, _sp(n)).loc[s] for n, s in zip(nms, (1, 1, 1, 1, 1, 1, 2, 2))]
    assert got == [12, 82, 4, 1, 11, 0.8, 0.5, 12]
    ri = "reference_imputation"
    assert _hit(ctx, "lymph_min", {1: 20.0}, "reference_only_items", 1)
    assert _hit(ctx, "lymph_abs_min", {1: 1.5}, ri, 1)
    assert pd.isna(cov._alternates(ctx, _sp("lymph_min"))["reference_only_items"][2])
    assert pd.isna(cov._alternates(ctx, _sp("lymph_abs_min"))[ri].loc[2])
    ca, ce = "additional_easyicu_items", "stock_end_boundary"
    assert _hit(ctx, "neut_abs_max", {1: 9.0, 2: 11.0}, ca, 2)
    assert _hit(ctx, "lymph_abs_min", {1: 0.8, 2: 0.4}, ca, 2)
    assert _hit(ctx, "neut_abs_max_stock", {1: 9.0, 2: float("nan")}, ce, 2)


def test_coagulation_family_and_layer_guard(ctx):
    ctx.db.execute(f"""
        INSERT INTO mimiciv_derived.coagulation VALUES (10,100,TIMESTAMP '2020-01-01 03:00:00',800,210),(10,100,TIMESTAMP '2020-01-01 09:00:00',1200,180),(20,200,TIMESTAMP '{T2}',2500,140);
        INSERT INTO mimiciv_hosp.labevents VALUES (20,200,21,TIMESTAMP '2020-01-01 05:00:00',50915,950);
        INSERT INTO mimiciv_derived.first_day_lab VALUES (1,NULL,NULL,1200,180),(2,NULL,NULL,2500,140);
    """)
    nms = "d_dimer_max fgn_min d_dimer_max_stock fgn_min_stock".split()
    got = [cov._ref(ctx, _sp(n)).loc[s] for n, s in zip(nms, (1, 1, 2, 2))]
    assert got == [1200, 180, 2500, 140]
    ca = "additional_easyicu_items"
    assert _hit(ctx, "d_dimer_max", {1: 1200.0, 2: 950.0}, ca, 2)
    ctx.layer, s = "L1-L2", pd.Series({1: 180.0})
    assert cov._diagnose(ctx, _sp("fgn_min"), s, pd.Series({1: 190.0})) == {}
