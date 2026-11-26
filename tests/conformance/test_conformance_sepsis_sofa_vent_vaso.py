from dataclasses import replace

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_sepsis_sofa_vent_vaso as unit
from tools.conformance.core import Context, ID


SPECS = {spec.name: spec for spec in unit.CONCEPTS}


@pytest.fixture
def ctx():
    with duckdb.connect(":memory:") as db:
        db.execute("""
            CREATE SCHEMA mimiciv_icu;
            CREATE SCHEMA mimiciv_hosp;
            CREATE SCHEMA mimiciv_derived;
            CREATE TABLE mimiciv_icu.icustays(stay_id VARCHAR, intime TIMESTAMP, outtime TIMESTAMP);
            INSERT INTO mimiciv_icu.icustays VALUES
              ('alpha', '2000-01-01', '2000-01-01 23:00'),
              ('beta',  '2000-01-01', '2000-01-03'),
              ('gamma', '2000-01-01', '2000-01-03');
        """)
        yield Context(db, "", pd.Index(["alpha", "beta", "gamma"], name=ID))


def test_positive_half_open_and_relative_time():
    frame = pd.DataFrame({
        ID: ["alpha", "alpha", "alpha", "beta", "beta", "gamma"],
        "charttime": pd.to_timedelta([-1, 0, 22, 24, 25, 3], unit="h"),
        "sep3": [True, True, True, True, True, False],
    })
    stays = pd.Index(["alpha", "beta", "gamma"], name=ID)
    result = unit.first_positive(frame, "sep3", (0, 24), stays, onset=True)
    assert result["alpha"] == 0
    assert result.dropna().index.tolist() == ["alpha"]
    los = pd.Series({"alpha": 22, "beta": 24, "gamma": 3})
    assert unit.first_positive(frame, "sep3", None, stays, los=los).tolist() == [1, 0, 0]
    frame["charttime"] = pd.Timestamp("2000-01-01") + frame["charttime"]
    with pytest.raises(TypeError):
        unit.first_positive(frame, "sep3", (0, 24), stays, onset=True)


def test_ventilation_half_open_and_empty_join(ctx):
    ctx.db.execute("""
        CREATE TABLE mimiciv_derived.ventilation(
            stay_id VARCHAR, starttime TIMESTAMP, endtime TIMESTAMP, ventilation_status VARCHAR
        );
        INSERT INTO mimiciv_derived.ventilation VALUES
            ('alpha', '1999-12-31 23:00', '2000-01-01 02:00', 'InvasiveVent'),
            ('alpha', '2000-01-01 23:00', '2000-01-02 05:00', 'InvasiveVent'),
            ('beta', '2000-01-02', '2000-01-02 03:00', 'InvasiveVent'),
            ('beta', '2000-01-01 12:00', '2000-01-01 15:00', 'Tracheostomy'),
            ('beta', '2000-01-01 15:00', '2000-01-01 18:00', 'HFNC');
    """)
    assert unit.ventilation_ref(ctx, SPECS["vent_24h"]).tolist() == [1, 0, 0]
    assert unit.ventilation_ref(ctx, SPECS["vent_hours"]).tolist() == [2, 3, 0]
    assert unit.ventilation_ref(ctx, SPECS["vent_class"], broaden=True).tolist() == [1, 3, 0]
    spec = SPECS["vent_24h"]
    ref = spec.reference(ctx, spec)
    diag = spec.diagnose(ctx, spec, ref, pd.Series([1, 1, 0], index=ctx.stays))
    assert next(iter(diag.values()))[1].tolist() == [False, True, False]


def test_invasive_intervals_are_unioned():
    frame = pd.DataFrame({
        ID: ["alpha", "alpha", "alpha", "beta"],
        "lo": [0, 1, 6, 2],
        "hi": [4, 5, 8, 3],
    })
    assert unit.interval_hours(frame).to_dict() == {"alpha": 7, "beta": 1}


def test_pressor_overlap_and_conversion_attribution(ctx):
    ctx.db.execute("""
        CREATE TABLE mimiciv_derived.norepinephrine_equivalent_dose(
            stay_id VARCHAR, starttime TIMESTAMP, endtime TIMESTAMP, norepinephrine_equivalent_dose DOUBLE
        );
        INSERT INTO mimiciv_derived.norepinephrine_equivalent_dose VALUES
            ('alpha', '1999-12-31 23:00', '2000-01-01 02:00', 0.2),
            ('alpha', '2000-01-01 02:00', '2000-01-01 03:00', 0.1),
            ('beta', '2000-01-02', '2000-01-02 03:00', 0.8);
        CREATE TABLE mimiciv_derived.vasoactive_agent(
            stay_id VARCHAR, starttime TIMESTAMP, endtime TIMESTAMP,
            norepinephrine DOUBLE, epinephrine DOUBLE, dopamine DOUBLE,
            phenylephrine DOUBLE, vasopressin DOUBLE
        );
        INSERT INTO mimiciv_derived.vasoactive_agent VALUES
            ('alpha', '1999-12-31 23:00', '2000-01-01 02:00', NULL, NULL, 20, NULL, NULL),
            ('alpha', '2000-01-01 02:00', '2000-01-01 03:00', 0.1, NULL, NULL, NULL, NULL);
    """)
    spec = SPECS["norepi_equiv_24h"]
    ref = spec.reference(ctx, spec)
    assert ref["alpha"] == pytest.approx(0.2)
    assert pd.isna(ref["beta"])
    easy = pd.Series([20 / 150, 0, float("nan")], index=ctx.stays)
    diag = spec.diagnose(ctx, spec, ref, easy)
    assert diag["factors"][1].tolist() == [True, False, False]
    assert not diag["starts"][1].any()


def test_sepsis_first_si_and_delta_change_the_selected_onset(ctx):
    ctx.db.execute("""
        CREATE TABLE mimiciv_derived.suspicion_of_infection(
            stay_id VARCHAR, suspected_infection_time TIMESTAMP, suspected_infection INTEGER
        );
        INSERT INTO mimiciv_derived.suspicion_of_infection VALUES
            ('beta', '1999-12-30', 1), ('beta', '2000-01-01 10:00', 1),
            ('gamma', '2000-01-01 10:00', 1);
        CREATE TABLE mimiciv_derived.sepsis3(stay_id VARCHAR, sofa_time TIMESTAMP, sepsis3 BOOLEAN);
        INSERT INTO mimiciv_derived.sepsis3 VALUES
            ('beta', '2000-01-01 08:00', TRUE), ('gamma', '2000-01-01 08:00', TRUE);
        CREATE TABLE mimiciv_derived.sofa(stay_id VARCHAR, endtime TIMESTAMP, sofa_24hours INTEGER);
        INSERT INTO mimiciv_derived.sofa VALUES
            ('beta', '2000-01-01 08:00', 2), ('beta', '2000-01-01 09:00', 4),
            ('gamma', '2000-01-01 08:00', 2), ('gamma', '2000-01-01 09:00', 3);
    """)
    spec = SPECS["sep3_24h"]
    first = unit.sepsis_alt(ctx, spec, "first SI")
    delta = unit.sepsis_alt(ctx, spec, "SOFA baseline")
    assert first.tolist() == [0, 0, 1]
    assert delta.tolist() == [0, 1, 0]
    ref = spec.reference(ctx, spec)
    assert unit.rescued(ref, first, first, spec).tolist() == [False, True, False]
    assert unit.rescued(ref, delta, delta, spec).tolist() == [False, False, True]
    assert not unit.rescued(ref, ref, ref, replace(spec, relative=0)).any()


def test_pairing_windows_and_admission_linkage(ctx):
    ctx.db.execute("""
        CREATE TABLE mimiciv_derived.antibiotic(
            stay_id VARCHAR, subject_id VARCHAR, hadm_id VARCHAR, starttime TIMESTAMP
        );
        INSERT INTO mimiciv_derived.antibiotic VALUES
            ('alpha', 'subject-a', 'visit-a', '2000-01-01 05:00'),
            ('beta', 'subject-b', 'visit-b', '2000-01-02 04:00'),
            ('gamma', 'subject-c', 'visit-c', '2000-01-01 02:00');
        CREATE TABLE mimiciv_hosp.microbiologyevents(
            subject_id VARCHAR, hadm_id VARCHAR, charttime TIMESTAMP, chartdate TIMESTAMP
        );
        INSERT INTO mimiciv_hosp.microbiologyevents VALUES
            ('subject-a', 'visit-other', '2000-01-02 05:00', NULL),
            ('subject-b', 'visit-b', '1999-12-30 04:00', NULL),
            ('subject-c', 'visit-c', '2000-01-02 02:01', NULL);
    """)
    spec = SPECS["susp_inf_stay"]
    assert unit.sepsis_alt(ctx, spec, "72/24 h pairing").tolist() == [1, 0, 0]
    assert unit.sepsis_alt(ctx, spec, "admission linkage").tolist() == [0, 0, 0]


def test_sofa_distinguishes_rolling_point_observation_and_discharge(ctx):
    ctx.db.execute("""
        CREATE TABLE mimiciv_derived.sofa(
            stay_id VARCHAR, endtime TIMESTAMP, coagulation INTEGER, coagulation_24hours INTEGER
        );
        INSERT INTO mimiciv_derived.sofa VALUES
            ('alpha', '2000-01-01 22:00', NULL, 2),
            ('alpha', '2000-01-01 23:00', NULL, 4),
            ('beta', '2000-01-01 12:00', 0, 1),
            ('beta', '2000-01-02 00:00', 4, 4);
    """)
    spec = SPECS["sofa_coag_24h"]
    assert unit.sofa_ref(ctx, spec).loc[["alpha", "beta"]].tolist() == [4, 1]
    assert unit.sofa_ref(ctx, spec, "clipped").loc[["alpha", "beta"]].tolist() == [2, 1]
    assert unit.sofa_ref(ctx, spec, "point").dropna().to_dict() == {"beta": 0.0}
    ref = spec.reference(ctx, spec)
    easy = pd.Series([4, 1, 0], index=ctx.stays)
    diag = spec.diagnose(ctx, spec, ref, easy)
    assert diag["convention: missing=normal (disclosed)"][1].tolist() == [False, False, True]


def test_kernel_loader_preserves_window_table_metadata():
    frame = pd.DataFrame({ID: ["alpha"], "starttime": [2.0], "dur_var": [1.0], "vent_ind": [True]})

    class WindowTable:
        data = frame
        index_column = "starttime"

    class WindowContext:
        def __init__(self):
            self.scratch = {}
            self.calls = 0

        def load(self, keys, stays, *, interval, tables=False):
            if not tables:
                raise TypeError("Window tables require their wrapper")
            self.calls += 1
            return {"vent_ind": WindowTable()}

    ctx = WindowContext()
    result = unit.load_frame(ctx, "vent_ind", ["alpha"])
    assert result.attrs["conformance_time"] == "starttime"
    assert unit.load_frame(ctx, "vent_ind", ["alpha"]) is result
    assert ctx.calls == 1


def test_builder_positive_only_absence_requires_independent_event_check(ctx, monkeypatch):
    spec = SPECS["sep3_24h"]
    ref = pd.Series([0, 0, 1], index=ctx.stays)
    easy = pd.Series(float("nan"), index=ctx.stays)
    ctx.layer = "L1"
    ctx.sep3_positive_24h = {"alpha": 0, "beta": 1, "gamma": 0}
    monkeypatch.setattr(unit, "sepsis_alt", lambda *args: ref)
    monkeypatch.setattr(unit, "observed", lambda *args: pd.Series(True, index=ctx.stays))
    owner, mask = unit.sepsis_diagnose(ctx, spec, ref, easy)["builder_positive_only_absence"]
    assert owner == "builder:tools_data"
    assert mask.tolist() == [True, False, False]


@pytest.mark.parametrize("name", ["sep3_24h", "sofa_resp_24h", "vent_24h", "norepi_rate_24h"])
def test_stock_counterfactuals_are_disabled_for_builder_kernel_pair(ctx, name):
    ctx.layer = "L1–L2"
    spec = SPECS[name]
    layer = pd.Series([0, 1, 0], index=ctx.stays)
    assert spec.diagnose(ctx, spec, layer, layer) == {}
