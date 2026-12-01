import json
import os
import shutil
import threading
from dataclasses import replace
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine import hospital_followup as hf, tools_data
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.webserver import raw_source_authority as authority
from test_x196_followup_auth import build, grouping, panel, setup  # noqa: F401

REFUSED = "hospital_followup_analysis_required"


@pytest.fixture
def stamped(setup, monkeypatch):  # noqa: F811
    workspace, raw, config = setup
    for name in ("icustays", "admissions"):
        columns = {c: pa.array([], pa.timestamp("ns") if c.endswith("time") else pa.int64()) for c in sorted(authority._REQUIRED_TABLE_COLUMNS[name])}
        pq.write_table(pa.table(columns), raw / f"{name}.parquet")
    shutil.copytree(raw, copy := raw.parent / "raw2")
    entries = [tools_data.SnapshotEntry(snapshot_id=sid, database="miiv", role="evolve", release="synthetic", restriction="synthetic",
               path=str(path), manifest=tools_data.input_hashes(path)) for sid, path in (("fixture", raw), ("fixture2", copy))]
    (registry := raw.parent / "registry.json").write_text(json.dumps([e.model_dump() for e in entries]))
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    ctx = workspace.create_run("session", "run", {"database": "miiv"}, config)
    sources = [dict(binding="evaluator_snapshot", snapshot_id=e.snapshot_id, database="miiv", path=e.path,
                    registry_entry_sha256=canonical_sha256(e.model_dump())) for e in entries]
    grouping(monkeypatch)
    assert build(ctx := replace(ctx, source=sources[0]), include_patient_key=True)["status"] == "ok"
    return ctx, (registry, entries), replace(ctx, source=sources[1])


@pytest.mark.parametrize("value", ["evolve", "held_out"])  # no time-varying use; revoked
def test_sandbox_and_event_semantics_reauthorize(stamped, value, monkeypatch):
    ctx, (registry, entries), _ = stamped
    registry.write_text(json.dumps([entries[0].model_dump() | {"role": value}, entries[1].model_dump()]))
    tables = ctx.workspace / "tables"
    (tables / "sub").mkdir()
    (tables / "sub" / "f.parquet").write_bytes((tables / "followup.parquet").read_bytes())
    for path in (tables / "plain.parquet", tables / "sub" / "p.parquet"):
        pq.write_table(pa.table({"x": [1]}), path)
    code = (
        "import json, os\nnote = json.loads(os.environ['EASYICU_WITHHELD_TABLES'])\n"
        "seen = sorted(os.listdir('tables')) + os.listdir('tables/sub')\n"
        f"ok = seen == ['plain.parquet', 'sub', 'p.parquet'] and set(note.values()) == {{'{REFUSED}'}}\n"
        "print(json.dumps({'aggregates': {'probe': {'n': 20 if ok and len(note) == 2 else 30}}}))\n"
    )
    result = dispatch("pe_sandbox_run_python", {"code": code}, ctx)
    assert result["status"] == "ok" and "'n': 20" in str(result["data"]), result
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *_, **__: pytest.fail("row read"))
    summary = dict(strategy="conditional_event_time", table_path="tables/followup.parquet",
                   columns={"event_status_column": "hospital_death", "event_time_column": "death_time_hours"})
    result = dispatch("pe_validators_event_semantics", {"summary": summary}, ctx)
    assert result["error_code"] == REFUSED and not result.get("data"), result


def test_stamp_swap_second_consumer_and_panel_cohort(stamped):
    ctx, _, swapped = stamped
    empty = {k: [] for k in ("stay_id", "charttime", "concept", "value_num", "evidence_state")}
    assert panel(swapped, empty, None)["error_code"].startswith("hospital_followup_authority")
    raw = pq.read_schema(ctx.workspace / "tables" / "followup.parquet").metadata[hf.META]
    database, grouped, digest = json.loads(raw)
    hf.reopen(raw, ctx.source, use := type("P", (), {"time_varying": True})())
    for stamp, code in (["eicu", grouped, digest], "authority_required"), (
            [database, False, digest], "analysis_required"), ([database, grouped, "0" * 64], "authority_changed"):
        with pytest.raises(hf.Refused, match=f"^hospital_followup_{code}$"):
            hf.reopen(json.dumps(stamp).encode(), ctx.source, use)
    model = dict(stay="stay_id", cluster="patient_key", start="death_time_hours", event="hospital_death", stop="hospital_followup_time_hours", covariates=["hospital_death_dup"])
    cox = dispatch("pe_methods_time_varying_cox", {"table_path": "tables/followup.parquet", "model": model}, ctx)
    assert cox["error_code"].startswith("hospital_followup_"), cox
    trajectory = dict(stay_id=range(60), charttime=0.0, concept="marker", value_num=1.0, evidence_state="direct_observed")
    for stays in (range(30, 90), range(61), range(59)):  # overlap, superset, subset
        followup = dict(stay_id=stays, hospital_death=[i % 2 for i in stays], death_time_hours=5.0, hospital_followup_time_hours=9.0)
        assert panel(ctx, trajectory, followup)["error_code"] == "hospital_followup_cohort_mismatch"


def test_lower_authority_code_is_kept_as_cause(monkeypatch):
    error = authority.RawSourceAuthorityError("raw_source_authority_table_digest_mismatch", "m")
    monkeypatch.setattr(authority, "resolve_raw_hospital_source_binding", Mock(side_effect=error))
    with pytest.raises(hf.Refused, match="^hospital_followup_authority_required$") as info:
        hf.authorize({"path": "synthetic"}, "miiv", True)
    assert info.value.cause == "raw_source_authority_table_digest_mismatch"


SEEN = "import json, os, time\n{}ok = sorted(os.listdir('tables')) == {!r}\nprint(json.dumps({{'aggregates': {{'probe': {{'n': 20 if ok else 30}}}}}}))\n"


def test_every_file_is_checked_and_count_reaches_result(stamped):  # reviewer P2 probes
    tables = (ctx := stamped[0]).workspace / "tables"
    (src := tables / "followup.parquet", (tables / "plain.csv").write_text("x,y\n1,2\n"))
    for name in ("followup.bin", "FOLLOWUP.PARQUET"):
        (tables / name).write_bytes(src.read_bytes())
    feather.write_feather(pq.read_table(src), tables / "followup.feather")
    (tables / "followup.csv").write_text(",".join(pq.read_schema(src).names) + "\n")
    os.link(src, tables / "hardlink.dat")
    result = dispatch("pe_sandbox_run_python", {"code": SEEN.format("", ["plain.csv"])}, ctx)
    crash = dispatch("pe_sandbox_run_python", {"code": "open('tables/followup.parquet')"}, ctx)
    assert "'n': 20" in str(result["data"]) and result["data"]["withheld_tables"] == 6, result
    assert crash["error_code"] == "sandbox_failed" and crash["data"]["withheld_tables"] == 6 and "followup" not in json.dumps(result | crash)


def test_tables_added_after_stage_in_are_absent(stamped):  # TOCTOU: renamed in after the check
    tables = (ctx := stamped[0]).workspace / "tables"
    os.rename(tables / "followup.parquet", stash := ctx.workspace / "stash.parquet")
    (timer := threading.Timer(2.0, os.rename, (stash, tables / "late.parquet"))).start()
    result = dispatch("pe_sandbox_run_python", {"code": SEEN.format("time.sleep(5)\n", [])}, ctx)
    timer.join()
    assert "'n': 20" in str(result["data"]) and "withheld_tables" not in result["data"], result


def test_build_table_error_carries_authority_cause(setup, monkeypatch):  # noqa: F811
    ctx = (s := setup)[0].create_run("session", "run", {"database": "eicu", "path": str(s[1])}, s[2])
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: Mock(database=tools_data._profile(ctx).schema_database))
    assert build(ctx, include_patient_key=False)["data"] == {}  # no lower cause, no key
    error = authority.RawSourceAuthorityError("raw_source_authority_table_digest_mismatch", f"at {s[1]}")
    monkeypatch.setattr(authority, "resolve_raw_hospital_source_binding", Mock(side_effect=error))
    grouping(monkeypatch)
    result = build(ctx, include_patient_key=True)
    assert result["error_code"] == "hospital_followup_authority_required" and result["data"] == {"cause": error.code} and str(s[1]) not in json.dumps(result)
