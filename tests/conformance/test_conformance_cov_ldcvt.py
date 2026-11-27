"""Synthetic tests for ldcvt conformance specs (alignment, edges, DEFINITION_DIFFERENCE)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcvt as mod
from tools.conformance.core import Context

_DDL = """
CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_derived;
CREATE TABLE mimiciv_icu.icustays(stay_id INT, subject_id INT, intime TIMESTAMP, outtime TIMESTAMP); INSERT INTO mimiciv_icu.icustays VALUES (1,11,TIMESTAMP '2020-01-02 00:00:00',TIMESTAMP '2020-01-03 12:00:00'),(2,12,TIMESTAMP '2020-01-02 00:00:00',TIMESTAMP '2020-01-03 00:00:00');
CREATE TABLE mimiciv_derived.gcs(stay_id INT, charttime TIMESTAMP, gcs_eyes DOUBLE, gcs_motor DOUBLE, gcs_verbal DOUBLE); INSERT INTO mimiciv_derived.gcs VALUES (1,TIMESTAMP '2020-01-01 21:00:00',2,6,5),(1,TIMESTAMP '2020-01-02 06:00:00',4,6,5),(1,TIMESTAMP '2020-01-03 00:00:00',1,2,1);
CREATE TABLE mimiciv_derived.first_day_gcs(stay_id INT, gcs_min DOUBLE, gcs_eyes DOUBLE, gcs_motor DOUBLE, gcs_verbal DOUBLE); INSERT INTO mimiciv_derived.first_day_gcs VALUES (1,11,3,4,4);
CREATE TABLE mimiciv_derived.icp(stay_id INT, charttime TIMESTAMP, icp DOUBLE); INSERT INTO mimiciv_derived.icp VALUES (1,TIMESTAMP '2020-01-02 04:00:00',18),(1,TIMESTAMP '2020-01-03 01:00:00',30);
CREATE TABLE mimiciv_derived.oxygen_delivery(stay_id INT, charttime TIMESTAMP, o2_flow DOUBLE); INSERT INTO mimiciv_derived.oxygen_delivery VALUES (1,TIMESTAMP '2020-01-02 05:00:00',6),(1,TIMESTAMP '2020-01-02 10:00:00',12);
CREATE TABLE mimiciv_derived.rrt(stay_id INT, charttime TIMESTAMP, dialysis_active INT); INSERT INTO mimiciv_derived.rrt VALUES (1,TIMESTAMP '2020-01-02 00:00:00',1);
CREATE TABLE mimiciv_derived.first_day_rrt(stay_id INT, dialysis_active INT); INSERT INTO mimiciv_derived.first_day_rrt VALUES (1,1),(2,NULL);
CREATE TABLE mimiciv_derived.crrt(stay_id INT, charttime TIMESTAMP, crrt_mode VARCHAR); INSERT INTO mimiciv_derived.crrt VALUES (1,TIMESTAMP '2020-01-02 01:00:00','UNKNOWN'),(1,TIMESTAMP '2020-01-02 02:00:00','SCUF'),(1,TIMESTAMP '2020-01-02 02:00:00','CVVHDF');
CREATE TABLE mimiciv_derived.ventilation(stay_id INT, starttime TIMESTAMP, endtime TIMESTAMP, ventilation_status VARCHAR); INSERT INTO mimiciv_derived.ventilation VALUES (1,TIMESTAMP '2020-01-02 02:00:00',TIMESTAMP '2020-01-02 14:00:00','InvasiveVent'),(1,TIMESTAMP '2020-01-02 16:00:00',TIMESTAMP '2020-01-03 06:00:00','InvasiveVent'),(1,TIMESTAMP '2020-01-04 00:00:00',TIMESTAMP '2020-01-04 06:00:00','InvasiveVent'),(2,TIMESTAMP '2020-01-02 01:00:00',TIMESTAMP '2020-01-02 05:00:00','None'),(2,TIMESTAMP '2020-01-02 06:00:00',TIMESTAMP '2020-01-02 10:00:00','HFNC');
CREATE TABLE mimiciv_derived.height(stay_id INT, height DOUBLE); INSERT INTO mimiciv_derived.height VALUES (1,170),(1,174);
CREATE TABLE mimiciv_derived.first_day_height(stay_id INT, height DOUBLE); INSERT INTO mimiciv_derived.first_day_height VALUES (1,172);
CREATE TABLE mimiciv_derived.icustay_detail(stay_id INT, gender VARCHAR, los_hospital DOUBLE); INSERT INTO mimiciv_derived.icustay_detail VALUES (1,'F',4.5),(2,'M',2.0);
CREATE TABLE mimiciv_derived.weight_durations(stay_id INT, weight DOUBLE, weight_type VARCHAR); INSERT INTO mimiciv_derived.weight_durations VALUES (1,80,'admit'),(1,95,'daily');
CREATE TABLE mimiciv_derived.first_day_weight(stay_id INT, weight_admit DOUBLE); INSERT INTO mimiciv_derived.first_day_weight VALUES (1,80);
CREATE TABLE mimiciv_derived.sirs(stay_id INT, sirs INT); INSERT INTO mimiciv_derived.sirs VALUES (1,4),(2,2);
CREATE TABLE mimiciv_derived.vitalsign(stay_id INT, charttime TIMESTAMP, temperature DOUBLE, heart_rate DOUBLE, resp_rate DOUBLE); INSERT INTO mimiciv_derived.vitalsign VALUES (1,TIMESTAMP '2020-01-02 03:00:00',38.5,105,18),(2,TIMESTAMP '2020-01-02 03:00:00',37.0,80,16),(2,TIMESTAMP '2020-01-03 00:00:00',37.0,110,16);
CREATE TABLE mimiciv_derived.bg(subject_id INT, charttime TIMESTAMP, specimen VARCHAR, pco2 DOUBLE); INSERT INTO mimiciv_derived.bg VALUES (11,TIMESTAMP '2020-01-02 04:00:00','ART.',30),(12,TIMESTAMP '2020-01-02 04:00:00','VEN.',25);
CREATE TABLE mimiciv_derived.complete_blood_count(subject_id INT, charttime TIMESTAMP, wbc DOUBLE); INSERT INTO mimiciv_derived.complete_blood_count VALUES (11,TIMESTAMP '2020-01-02 05:00:00',14);
CREATE TABLE mimiciv_derived.blood_differential(subject_id INT, charttime TIMESTAMP, bands DOUBLE); INSERT INTO mimiciv_derived.blood_differential VALUES (12,TIMESTAMP '2020-01-02 05:00:00',12);
"""


def _sp(name: str):
    return next(s for s in mod.CONCEPTS if s.name == name)


@pytest.fixture
def ctx() -> Context:
    db = duckdb.connect(":memory:")
    db.execute(_DDL)
    return Context(db=db, source=Path("."), stays=pd.Index([1, 2]))


def test_inventory_and_markers():
    assert "vent_mode" in mod.NO_REFERENCE
    names = [s.name for s in mod.CONCEPTS]
    assert len(names) == len(set(names)) == 24
    want = "rrt rrt_modality vent_start vent_end egcs mgcs vgcs icp o2_flow supp_o2 height sex los_hosp weight_admit_strict sirs"
    assert {s.key for s in mod.CONCEPTS} == set(want.split())
    assert set(mod.DEFINITION_DIFFERENCE) == set(names) - {"sex"}
    assert all(_sp(n).definition.startswith(mod._P) == (n != "sex") for n in names)
    chk = "rrt_modality_24h:MAX(crrt_mode) los_hosp:reversed sirs_24h:carry-forward sirs_stock:carry-forward vent_start_24h:procedureevents vent_start_stay:procedureevents vent_end_24h:procedureevents vent_end_stay:procedureevents egcs_min:carry-forward mgcs_min:carry-forward vgcs_min:carry-forward"
    assert all(t in _sp(n).definition for n, t in (x.split(":") for x in chk.split()))


def test_all_reference_queries(ctx: Context):
    k1 = "egcs_min egcs_min_stock mgcs_min mgcs_min_stock vgcs_min vgcs_min_stock icp_max o2_flow_max rrt_24h rrt_stock rrt_modality_24h vent_start_24h vent_start_stay vent_end_24h vent_end_stay height height_stock weight_admit_strict weight_admit_strict_stock"
    v1 = [4, 3, 6, 4, 5, 4, 18, 12, 1, 1, 3, 2, 2, 14, 30, 172, 172, 80, 80]
    for n, v in zip(k1.split(), v1, strict=True):
        assert mod._ref(ctx, _sp(n)).to_dict() == {1: float(v)}, n
    for n in ("rrt_24h", "rrt_stock"):
        assert mod._assess(ctx, _sp(n)).to_dict() == {1: True}
    k2 = "supp_o2_24h sex los_hosp sirs_24h sirs_stock"
    v2 = [(1, 1), (0, 1), (4.5, 2.0), (4, 1), (4, 2)]
    for n, (a, b) in zip(k2.split(), v2, strict=True):
        assert mod._ref(ctx, _sp(n)).to_dict() == {1: float(a), 2: float(b)}, n


def test_custom_kernels(ctx: Context, monkeypatch):
    def mk(rows, cols):
        return pd.DataFrame(rows, columns=f"stay_id charttime {cols}".split())

    m_rows = [(1, 1.0, "unknown"), (1, 2.0, "scuf"), (1, 2.0, "cvvhdf")]
    eg_rows = [(1, 6.0, 4.0), (1, 24.0, 1.0), (2, -7.0, 1.0), (2, -6.0, 3.0)]
    rr = [(1, -2.0, 3.0, True), (2, 24.0, 26.0, True), (3, 0.0, 1.0, True)]
    vs = [(1, 5.0, True), (1, 2.0, True), (1, 40.0, True)]
    f = {
        "rrt": mk(rr, "endtime rrt"),
        "supp_o2": mk([(2, 5.0, True)], "supp_o2"),
        "rrt_modality": mk(m_rows, "rrt_modality"),
        "sex": pd.DataFrame([(1, "Female"), (2, "Male")], columns=["stay_id", "sex"]),
        "vent_start": mk(vs, "vent_start"),
        "vent_end": mk([(1, 14.0, True), (1, 30.0, True), (1, 48.0, True)], "vent_end"),
        "egcs": mk(eg_rows, "egcs"),
        "sirs": mk([(1, 3.0, 2.0), (1, 24.0, 4.0), (2, 25.0, 3.0)], "sirs"),
    }
    monkeypatch.setattr(ctx, "load", lambda ks, st, tables=False: {k: f[k] for k in ks})
    k1 = "rrt_24h rrt_stock supp_o2_24h rrt_modality_24h sex egcs_min_stock"
    v1 = [{3: 1}, {1: 1, 2: 1, 3: 1}, {2: 1}, {1: 3}, {1: 0, 2: 1}, {1: 1, 2: 3}]
    k2 = "sirs_stock vent_start_24h vent_start_stay vent_end_24h vent_end_stay"
    v2 = [{1: 4}, {1: 2}, {1: 2}, {1: 14}, {1: 30}]
    for n, w in zip(k1.split() + k2.split(), v1 + v2, strict=True):
        got = mod._kernel(ctx, _sp(n), [1, 2]).to_dict()
        assert got == {k: float(v) for k, v in w.items()}, n
