from dataclasses import replace

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_labs_vitals as labs
from tools.conformance.core import Context


@pytest.fixture
def context():
    with duckdb.connect() as db:
        for schema in ("mimiciv_icu", "mimiciv_hosp", "mimiciv_derived"):
            db.execute(f"CREATE SCHEMA {schema}")
        db.execute("""
            CREATE TABLE mimiciv_icu.icustays AS
            SELECT 'target' AS stay_id, 'subject' AS subject_id, 'admission' AS hadm_id,
                   TIMESTAMP '2000-01-01 00:00' AS intime, TIMESTAMP '2000-01-01 12:00' AS outtime
        """)
        db.execute("""CREATE TABLE mimiciv_hosp.admissions
            (subject_id VARCHAR, hadm_id VARCHAR, admittime TIMESTAMP, dischtime TIMESTAMP)""")
        yield Context(db, None, pd.Index(["target"], name="stay_id"))


def spec(name):
    return next(concept for concept in labs.CONCEPTS if concept.name == name)


def test_primary_and_stock_bounds(context):
    context.db.execute("""
        CREATE TABLE mimiciv_derived.vitalsign AS
        SELECT 'target' AS stay_id, TIMESTAMP '2000-01-01' + hour * INTERVAL 1 HOUR AS charttime,
               value AS heart_rate FROM (VALUES (-7, 210), (-6, 150), (0, 120), (23, 105), (24, 180)) t(hour, value)
    """)
    context.db.execute("""
        CREATE TABLE mimiciv_derived.first_day_vitalsign AS
        SELECT 'target' AS stay_id, 180 AS heart_rate_max
    """)
    primary, stock = spec("hr_max"), spec("hr_max_stock")
    assert labs._reference(context, primary).at["target"] == 120
    assert labs._reference(context, stock).at["target"] == 180
    alternates = labs._alternates(context, stock).loc["target"]
    assert alternates.stock_end_boundary == 150
    assert alternates.stock_closed_window == 180
    assert alternates.pre_icu_window == 180


def test_linkage_rules_and_terminal_clip(context):
    context.db.execute("""
        INSERT INTO mimiciv_icu.icustays VALUES
        ('later', 'subject', 'admission', TIMESTAMP '2000-01-01 18:00', TIMESTAMP '2000-01-02'),
        ('other', 'subject', 'different', TIMESTAMP '2000-01-01', TIMESTAMP '2000-01-01 09:00')
    """)
    context.db.execute("""
        INSERT INTO mimiciv_hosp.admissions
        SELECT 'subject' AS subject_id, 'admission' AS hadm_id,
               TIMESTAMP '2000-01-01 10:00' AS admittime, TIMESTAMP '2000-01-03' AS dischtime
    """)
    context.db.execute("""
        CREATE TABLE mimiciv_derived.bg AS
        SELECT 'subject' AS subject_id, admission AS hadm_id,
               TIMESTAMP '2000-01-01' + hour * INTERVAL 1 HOUR AS charttime, value AS lactate
        FROM (VALUES (2, 'admission', 2), (11, NULL, 3), (15, 'admission', 6), (16, NULL, 8)) t(hour, admission, value)
    """)
    context.db.execute("""
        CREATE TABLE mimiciv_hosp.labevents (
            subject_id VARCHAR, itemid INTEGER, charttime TIMESTAMP, valuenum DOUBLE, valueuom VARCHAR
        )
    """)
    lact = spec("lact_max")
    assert labs._reference(context, lact).at["target"] == 8
    alt = labs._alternates(context, lact).loc["target"]
    assert alt.admission_stay_assignment == 8
    assert alt.missing_admission_assignment == 6
    assert alt.icu_discharge_clip == 3
    assert (alt.different_stay, alt.different_fallback_stay, alt.no_admission, alt.after_discharge) == (1, 1, 2, 2)


def test_unit_and_plausibility_recomputation(context):
    context.db.execute("""
        CREATE TABLE mimiciv_derived.bg AS
        SELECT 'subject' AS subject_id, 'admission' AS hadm_id,
               TIMESTAMP '2000-01-01' + hour * INTERVAL 1 HOUR AS charttime, value AS lactate
        FROM (VALUES (1, 18.02), (2, 63.07)) t(hour, value)
    """)
    context.db.execute("""
        CREATE TABLE mimiciv_hosp.labevents AS
        SELECT 'subject' AS subject_id, item AS itemid, TIMESTAMP '2000-01-01' + hour * INTERVAL 1 HOUR AS charttime,
               value AS valuenum, unit AS valueuom
        FROM (VALUES (1, ?, 18.02, 'mg/dL'), (2, ?, 63.07, 'mg/dL'), (3, ?, 0, 'mmol/L')) t(hour, item, value, unit)
    """, [labs.LABS["lact"][4]] * 3)
    lact = spec("lact_max")
    alt = labs._lab_alternates(context, "lact", "max").loc["target"]
    assert alt.easyicu_plausibility == pytest.approx(18.02)
    assert alt.alternate_unit_label == pytest.approx(7)
    assert alt.unit_labels == 2
    alt_min = labs._lab_alternates(context, "lact", "min").loc["target"]
    assert alt_min.reference_plausibility == pytest.approx(18.02)
    ref = labs._reference(context, lact)
    easy = pd.Series([7.0], index=context.stays)
    classified = labs._diagnose(context, lact, ref, easy)
    assert classified["alternate_unit_label"][1].at["target"]
    assert classified["known_factor"][1].at["target"]
    context.scratch["ld3_alternates"][lact.name].loc[:, "unit_labels"] = 0
    assert not labs._diagnose(context, lact, ref, easy)["alternate_unit_label"][1].at["target"]


def test_explanation_requires_changed_reference_and_match():
    check = replace(spec("crea_max"), absolute=0.2, relative=0.0)
    ref = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, None])
    easy = pd.Series([1.3, 1.3, 1.3, 1.1, None, 4.0])
    alternate = pd.Series([1.15, 1.3, 2.0, 1.4, None, 4.0])
    assert labs._explained(ref, easy, alternate, check).tolist() == [False, True, False, False, True, True]


def test_reference_chemistry_excludes_zero_that_easyicu_keeps(context):
    context.db.execute("""
        CREATE TABLE mimiciv_derived.chemistry (
            subject_id VARCHAR, hadm_id VARCHAR, charttime TIMESTAMP, glucose DOUBLE
        )
    """)
    context.db.execute("""
        CREATE TABLE mimiciv_hosp.labevents AS
        SELECT 'subject' AS subject_id, ? AS itemid, TIMESTAMP '2000-01-01 01:00' AS charttime,
               0.0 AS valuenum, 'mg/dL' AS valueuom
    """, [labs.LABS["glu"][4]])
    glucose = spec("glu_max")
    ref = labs._reference(context, glucose)
    easy = pd.Series([0.0], index=context.stays)
    classification = labs._diagnose(context, glucose, ref, easy)
    assert classification["reference_plausibility"][1].at["target"]
    assert not classification["alternate_unit_label"][1].at["target"]


def test_reference_diagnostics_skip_layer_pair(context):
    context.layer = "L1–L2"
    values = pd.Series([1.0], index=context.stays)
    assert labs._diagnose(context, spec("lact_max"), values, values) == {}
    assert "ld3_alternates" not in context.scratch
