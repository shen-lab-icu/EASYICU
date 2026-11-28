import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcvm as meds
from tools.conformance.core import Context

from tests.conformance.replay_fixtures import synthetic_context

SPECS = {s.name: s for s in meds.CONCEPTS}


@pytest.fixture
def ctx(tmp_path):
    with duckdb.connect(config={"temp_directory": str(tmp_path)}) as db:
        db.execute("""
            CREATE SCHEMA mimiciv_icu;
            CREATE SCHEMA mimiciv_hosp;
            CREATE TABLE mimiciv_icu.icustays AS SELECT 'stay' AS stay_id, 'admission' AS hadm_id,
                TIMESTAMP '2000-01-01' AS intime, TIMESTAMP '2000-01-01 03:00' AS outtime, 0.125 AS los;
            CREATE TABLE mimiciv_icu.inputevents (
                stay_id VARCHAR, itemid INTEGER, orderid VARCHAR, linkorderid VARCHAR,
                starttime TIMESTAMP, endtime TIMESTAMP, rate DOUBLE, rateuom VARCHAR,
                patientweight DOUBLE, amount DOUBLE, statusdescription VARCHAR
            );
            CREATE TABLE mimiciv_icu.d_items (itemid INTEGER, label VARCHAR);
            CREATE TABLE mimiciv_hosp.prescriptions (
                hadm_id VARCHAR, drug VARCHAR, route VARCHAR, dose_val_rx VARCHAR, starttime TIMESTAMP, stoptime TIMESTAMP
            );
        """)
        yield Context(db, tmp_path, pd.Index(["stay"], name="stay_id"), layer="L2")


def mask(ctx, name, ref, easy, rule):
    spec = SPECS[name]
    args = [pd.Series(x, index=ctx.stays, dtype=float) for x in (ref, easy)]
    owner, witnessed = spec.diagnose(ctx, spec, *args)[rule]
    assert owner.startswith("definition:")
    return bool(witnessed.iloc[0])


def event(ctx, key, start, stop, rate, unit, status="Changed"):
    item = meds._item_codes(meds._source(key, "inputevents"))[0]
    ctx.db.execute(
        "INSERT INTO mimiciv_icu.inputevents VALUES ('stay', ?, ?, 'link', ?, ?, ?, ?, 60, 0, ?)",
        [item, start, f"2000-01-01 {start}", f"2000-01-01 {stop}", rate, unit, status],
    )


def test_rate(ctx):
    event(ctx, "phn_rate", "00:00", "00:15", 120, "mcg/min")
    event(ctx, "phn_rate", "00:15", "01:00", 1, "mcg/kg/min")
    event(ctx, "phn_rate", "00:30", "01:00", 4, "mcg/kg/min", "Rewritten")
    assert mask(ctx, "phn_rate_24h", 2, 1.25, "hourly_rate")
    assert not mask(ctx, "phn_rate_24h", 2, 1.5, "hourly_rate")
    assert mask(ctx, "phn_rate_max_24h", 1.25, 2, "hourly_rate")


def test_duration(ctx):
    event(ctx, "dobu_dur", "01:00", "01:56", 1, "mcg/kg/min")
    event(ctx, "dobu_dur", "02:00", "04:00", 1, "mcg/kg/min")
    event(ctx, "dobu_dur", "00:00", "02:30", 1, "mcg/kg/min", "Bolus")
    assert mask(ctx, "dobu_dur_24h", 5, 2, "infusion_episode")
    assert not mask(ctx, "dobu_dur_24h", 5, 3, "infusion_episode")


def test_abx(ctx):
    ctx.db.execute("""
        INSERT INTO mimiciv_hosp.prescriptions VALUES
            ('admission','ampicillin','TP','1','2000-01-01 01:00','2000-01-01 04:00'),
            ('admission','ampicillin','IV','0','2000-01-01 01:00','2000-01-01 04:00'),
            ('admission','ampicillin','IV','1','2000-01-01 03:00','2000-01-01 04:00');
    """)
    assert not mask(ctx, "abx_24h", 0, 1, "abx_source_evidence")
    ctx.layer = "L1"
    assert mask(ctx, "abx_24h", 0, None, "abx_unavailable_negative")
    ctx.layer = "L2"
    assert not mask(ctx, "abx_24h", 0, None, "abx_unavailable_negative")
    ctx.db.execute("UPDATE mimiciv_icu.icustays SET intime=intime+INTERVAL '1m'")
    ctx.scratch.clear()
    assert mask(ctx, "abx_24h", 0, 1, "abx_source_evidence")
    ctx.db.execute(
        "UPDATE mimiciv_hosp.prescriptions SET dose_val_rx='1' WHERE dose_val_rx='0'"
    )
    ctx.scratch.clear()
    assert mask(ctx, "abx_stay", 0, 1, "abx_source_evidence")
    ctx.db.execute("DELETE FROM mimiciv_hosp.prescriptions")
    event(ctx, "abx", "02:00", "03:00", 1, "units/min")
    ctx.db.execute(
        "INSERT INTO mimiciv_icu.d_items SELECT itemid, 'Ampicillin' FROM mimiciv_icu.inputevents"
    )
    ctx.scratch.clear()
    assert mask(ctx, "abx_24h", 0, 1, "abx_source_evidence")


def test_scope():
    assert SPECS["cisatracurium_24h"].diagnose is None
    assert sum(1 + spec.l1 for spec in SPECS.values() if spec.diagnose) == 34


@pytest.mark.parametrize("layer", ["L1", "L2"])
def test_nsaid_dose_evidence_and_unknowns(tmp_path, layer):
    with synthetic_context(tmp_path) as ctx:
        ctx.layer = layer
        spec = SPECS["nsaid_24h"]
        ctx.db.execute("UPDATE mimiciv_hosp.emar_detail SET dose_given='0'")
        ctx.db.execute(
            "UPDATE mimiciv_icu.icustays SET outtime=intime+INTERVAL '90m' WHERE stay_id=1"
        )
        ctx.stays = pd.Index([1, 2, 3, 4, 99], name=ctx.stays.name)
        ref = pd.Series([0, 0, 1, 1, 0], index=ctx.stays, dtype=float)
        easy = pd.Series([None, None, 0, None, None], index=ctx.stays, dtype=float)
        assert not meds._nsaid_evidence(ctx).eq(0).any()
        masks = spec.diagnose(ctx, spec, ref, easy)
        assert masks["nsaid_source_evidence"][1].tolist() == [False] * 5
        expected = [layer == "L2", True, False, False, False]
        assert masks["nsaid_unavailable_negative"][1].tolist() == expected


def test_abx_prior_icu_onset(ctx):
    ctx.db.execute("""
        INSERT INTO mimiciv_icu.icustays VALUES ('prior','admission','1999-12-31 22:00','2000-01-01',0.0833);
        INSERT INTO mimiciv_hosp.prescriptions VALUES ('admission','ampicillin','IV','1','1999-12-31 23:00','2000-01-01 02:00');
    """)
    assert mask(ctx, "abx_24h", 1, 0, "abx_source_evidence")
    ctx.layer = "L1"
    assert mask(ctx, "abx_24h", 0, None, "abx_unavailable_negative")
    ctx.db.execute("UPDATE mimiciv_icu.icustays SET hadm_id='x' WHERE stay_id='prior'")
    ctx.scratch.clear()
    assert not mask(ctx, "abx_24h", 0, None, "abx_unavailable_negative")


@pytest.mark.parametrize("layer", ["L1", "L2"])
def test_abx_evidence_requires_observed_binary_comparators(ctx, layer, monkeypatch):
    ctx.layer = layer
    monkeypatch.setattr(
        meds, "_abx_alternates", lambda *_: [pd.Series(True, index=ctx.stays)]
    )
    assert mask(ctx, "abx_24h", 0, 1, "abx_source_evidence")
    for ref, easy in ((None, 1), (1, None), (0, 2), (2, 1)):
        assert not mask(ctx, "abx_24h", ref, easy, "abx_source_evidence")


@pytest.mark.parametrize(("start", "positive"), [("03:15", True), ("24:00", False)])
def test_abx_l1_input_after_discharge(ctx, start, positive):
    event(ctx, "abx", start, start, 1, "units/min")
    ctx.db.execute(
        "INSERT INTO mimiciv_icu.d_items SELECT itemid, 'Ampicillin' FROM mimiciv_icu.inputevents"
    )
    assert not mask(ctx, "abx_24h", 0, 1, "abx_source_evidence")
    ctx.layer = "L1"
    assert mask(ctx, "abx_24h", 0, 1, "abx_source_evidence") is positive
