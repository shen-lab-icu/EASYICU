"""Synthetic guard and temporal boundary checks for the SI decomposition."""
from collections import Counter
from contextlib import nullcontext

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_d2_ld5si as si


@pytest.fixture
def db():
    with duckdb.connect(config={"threads": 1}) as connection:
        yield connection


def test_stock_selector_keeps_later_drugs_and_exclusions(db, tmp_path):
    vendor = tmp_path / "antibiotic.sql"
    vendor.write_text("""create table antibiotic as
      with abx as (select distinct drug, route,
        case when drug='alpha' then 1 when drug='beta' then 1 else 0 end antibiotic
        from anything.prescriptions where route <> 'excluded')
      select * from abx""")
    db.execute("""create table raw_rx as
      select * from (values ('alpha','valid'), ('beta','valid'), ('beta','excluded'),
        ('alpha','valid'), ('other','valid')) v(drug,route)""")
    query = si.stock_selector(db, vendor).rstrip(";")
    assert db.sql(f"select drug from ({query}) where antibiotic=1 order by drug").fetchall() == [
        ("alpha",), ("beta",)
    ]


def test_stock_pair_strict_ties_and_inclusive_outer_bounds(db):
    db.execute("""create table antibiotic as select name stay_id, name subject_id,
      timestamp '2100-01-05 00:00' t from (values ('lower'), ('below'), ('equal'), ('upper'), ('above')) x(name)""")
    db.execute("""create table specimens as select subject_id, ct::timestamp ct, ct::date cd, 'sample' specimen
      from (values ('lower','2100-01-02 00:00'), ('below','2100-01-01 23:59'),
       ('equal','2100-01-05 00:00'), ('upper','2100-01-06 00:00'), ('above','2100-01-06 00:01')) v(subject_id,ct)""")
    result = si.pair(db, "antibiotic", "specimens", "subject_id", True).order("stay_id")
    assert result.project("stay_id").fetchall() == [("lower",), ("upper",)]
    native = si.pair(db, "antibiotic", "specimens", "subject_id", False)
    assert native.filter("stay_id='equal'").count("*").fetchone()[0] == 1


def test_date_only_uses_calendar_window(db):
    db.execute("""create table antibiotic as select 'unit' stay_id, 'person' subject_id,
      timestamp '2100-01-05 23:30' t""")
    db.execute("""create table specimens as select 'person' subject_id, null::timestamp ct,
      date '2100-01-02' cd, 'sample' specimen""")
    assert si.pair(db, "antibiotic", "specimens", "subject_id", True).count("*").fetchone()[0] == 1


def temporal_fixture(db):
    db.execute("""create table batch as select 'unit' stay_id, 'person' subject_id, 'admission' hadm_id,
        timestamp '2100-01-05 00:00' intime, timestamp '2100-01-07 00:00' outtime""")
    db.execute("""create table antibiotic as select stay_id, subject_id, hadm_id,
      intime + interval '12 hours' t from batch""")
    db.execute("""create table specimens as select 'unit' stay_id, 'person' subject_id, hadm_id,
      ct::timestamp ct, ct::date cd, specimen, positive from (values
        ('adjacent','2100-01-04 15:00','sample',false),
        ('admission','2100-01-05 13:00','sample',true)) v(hadm_id,ct,specimen,positive)""")


def test_earlier_subject_match_can_preempt_an_in_stay_pair(db):
    temporal_fixture(db)
    ranked = si.pair(db, "antibiotic", "specimens", "subject_id", True)
    assert not si.reduce(db, ranked).flag.item()
    order_anchor = si.pair(db, "antibiotic", "specimens", "subject_id", True, order_anchor=True)
    assert si.reduce(db, order_anchor).flag.item()
    same_admission = si.pair(db, "antibiotic", "specimens", "hadm_id", True)
    assert si.reduce(db, same_admission).flag.item()
    any_pair = si.pair(db, "antibiotic", "specimens", "subject_id", False)
    assert si.reduce(db, any_pair).flag.item()
    assert not si.reduce(db, any_pair, first=True).flag.item()


def test_rank_then_specimen_check_and_positivity_sensitivity(db):
    temporal_fixture(db)
    db.execute("""update specimens set specimen=null where hadm_id='adjacent'""")
    db.execute("""update specimens set ct=timestamp '2100-01-05 08:00' where hadm_id='admission'""")
    db.execute("""update specimens set cd=ct::date""")
    ranked = si.pair(db, "antibiotic", "specimens", "subject_id", True)
    assert ranked.count("*").fetchone()[0] == 0
    positive = si.pair(db, "antibiotic", "specimens", "subject_id", True, positive=True)
    assert si.reduce(db, positive).flag.item()


def test_first_day_and_discharge_are_half_open(db):
    temporal_fixture(db)
    day = db.sql("select stay_id, intime + interval '24 hours' anchor from batch")
    discharge = db.sql("select stay_id, outtime anchor from batch")
    assert si.reduce(db, day).flag.item()
    assert not si.reduce(db, day, hours=24).flag.item()
    assert not si.reduce(db, discharge).flag.item()
    assert si.reduce(db, discharge, cutoff=False).flag.item()


def test_stock_icu_link_uses_start_with_half_open_bounds(db):
    temporal_fixture(db)
    db.execute("create table icu as select * from batch")
    db.execute("create table stock_me as select * exclude(stay_id) from specimens")
    db.execute("""create table stock_rx as select subject_id, hadm_id, starttime
      from batch, lateral (values (intime-interval '1 second'), (intime), (outtime)) v(starttime)""")
    keys = pd.DataFrame({"stay_id": ["unit"]})
    si.batch_tables(db, keys)
    assert db.sql("select count(*) from stock_abx a join batch i using(stay_id) where a.t=i.intime").fetchone()[0] == 1
    assert db.sql("select count(*) from stock_abx").fetchone()[0] == 1


def test_stock_span_requires_positive_dose_and_preserves_carry_in(db):
    temporal_fixture(db)
    db.execute("""create table stock_rx as select hadm_id, starttime, stoptime, dose_val_rx
      from batch, lateral (values (intime-interval '1 hour',intime+interval '2 hours','1'),
        (intime+interval '5 hours',intime+interval '7 hours','0')) v(starttime,stoptime,dose_val_rx)""")
    si.stock_exposure(db)
    assert db.sql("select distinct epoch(t-intime)/3600 h from stock_span join batch using(stay_id) order by h").fetchall() == [
        (-1.0,), (0.0,), (1.0,)
    ]


def test_reference_cohort_mismatch_refused(db, tmp_path):
    path = tmp_path / "stock.duckdb"
    with duckdb.connect(str(path)) as pinned:
        pinned.execute("create schema mimiciv_icu")
        pinned.execute("create schema mimiciv_derived")
        pinned.execute("create table mimiciv_icu.icustays as select 'reference' stay_id")
        pinned.execute("""create table mimiciv_derived.suspicion_of_infection
          (stay_id varchar, suspected_infection_time timestamp, suspected_infection int)""")
    with pytest.raises(si.core.ReleaseMismatch):
        si.validate(db, path, pd.DataFrame({"stay_id": ["different"]}), 1)


def test_native_refuses_sql_literal_fallback(db, monkeypatch):
    from easyicu.io import parquet_reader

    class Context:
        def load(self, *args, **kwargs):
            parquet_reader._read_parquet_duckdb()
    monkeypatch.setattr(si.core, "Context", lambda *args, **kwargs: Context())
    with pytest.raises(RuntimeError):
        si.native(db, None, pd.DataFrame({"stay_id": ["synthetic"]}))


@pytest.mark.parametrize("base,control,reference", [(1.0, 0.0, 1.0), (float("nan"),) * 3])
def test_native_control_and_fixed_union_guards(monkeypatch, base, control, reference):
    key = pd.Index(["unit"], name="stay_id")
    monkeypatch.setattr(si, "batch_tables", lambda *args: None)
    monkeypatch.setattr(si, "stock_exposure", lambda *args: None)
    monkeypatch.setattr(si, "native", lambda *args: pd.Series([base], index=key))

    def variant(db, switches, *args):
        return pd.Series([reference if switches else control], index=key)

    monkeypatch.setattr(si, "trial", variant)
    with pytest.raises(ValueError):
        si.measure(None, None, key.to_frame(index=False), 1)


@pytest.mark.parametrize("flag,onset", [(98, 100), (100, 98)])
def test_validation_gate_blocks_measurement(monkeypatch, tmp_path, flag, onset):
    called = []
    monkeypatch.setattr(si.run, "private_tmp", lambda _: tmp_path)
    monkeypatch.setattr(si.run, "quiet", nullcontext)
    monkeypatch.setattr(si, "setup", lambda db, *_: db.execute("create table icu(stay_id varchar)"))
    monkeypatch.setattr(si, "validate", lambda *args: Counter(n=100, flag=flag, onset=onset))
    monkeypatch.setattr(si, "measure", lambda *args: called.append(True))
    monkeypatch.setattr("sys.argv", ["harness", "demo"])
    assert si.main() == 1
    assert called == []


def test_cli_masks_private_exception_text(monkeypatch, capsys):
    def fail(_):
        raise ValueError("synthetic private detail")

    monkeypatch.setattr(si.run, "private_tmp", fail)
    monkeypatch.setattr("sys.argv", ["harness", "demo"])
    assert si.main() == 1
    captured = capsys.readouterr()
    assert captured.out == "setup ValueError\n"
    assert captured.err == ""


def test_validation_opens_pinned_store_read_only(db, tmp_path):
    path = tmp_path / "stock.duckdb"
    with duckdb.connect(str(path)) as source:
        source.execute("create table untouched (flag boolean)")

    class Probe:
        def execute(self, sql):
            result = db.execute(sql)
            with pytest.raises(duckdb.InvalidInputException):
                db.execute("insert into pinned.untouched values (true)")
            raise InterruptedError
    with pytest.raises(InterruptedError):
        si.validate(Probe(), path, None, 1)


def test_stage_excludes_prohibited_fields(db, tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    tables = {
        "icustays": "select 'stay' stay_id",
        "prescriptions": """select 'person' subject_id, 'admission' hadm_id, 'form' drug, 'valid' route,
            null::timestamp starttime, null::timestamp stoptime, '1' dose_val_rx""",
        "inputevents": "select 'stay' stay_id",
        "microbiologyevents": """select 'specimen' micro_specimen_id, 'person' subject_id, 'admission' hadm_id,
            null::timestamp charttime, null::date chartdate, 'sample' spec_type_desc,
            '' org_name, null::integer org_itemid""",
        "d_items": "select 'label' as item_label",
        "admissions": """select 'person' subject_id, 'admission' hadm_id, null::timestamp admittime,
            null::timestamp dischtime, null::timestamp deathtime, null::varchar discharge_location""",
        "patients": "select 'person' subject_id, null::integer anchor_year, null::timestamp dod",
    }
    for name, query in tables.items():
        db.sql(query).write_parquet(str(raw / (name + ".parquet")))
    monkeypatch.setattr(si, "stock_selector", lambda *_: "select distinct drug,route,1 antibiotic from raw_rx")
    staged = tmp_path / "staged"
    si.setup(db, raw, staged)
    assert db.read_parquet(str(staged / "admissions.parquet")).columns == [
        "subject_id", "hadm_id", "admittime", "dischtime"
    ]
    assert db.read_parquet(str(staged / "patients.parquet")).columns == ["subject_id", "anchor_year"]
