import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine import hospital_followup, tools_data
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace, public_file
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.webserver import raw_source_authority as authority


ENDPOINT = sorted(hospital_followup.KEYS)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    workspace = EngineWorkspace(tmp_path, "project", "study")
    raw = tmp_path / "raw"
    raw.mkdir()
    config = EngineConfig(engine="pi")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: None)
    return workspace, raw, config


def build(ctx, **params):
    args = {"name": "followup", "outcomes": ENDPOINT, **params}
    return dispatch("pe_data_build_table", args, ctx)


def test_refusals_precede_table_io(setup, monkeypatch):
    workspace, raw, config = setup
    source = {"database": "miiv", "path": str(raw)}
    ctx = workspace.create_run("session", "run", source, config)

    monkeypatch.setattr(hospital_followup, "derive", lambda *_: pytest.fail())
    for changes in (
        {},
        {"outcomes": []},
        {"outcomes": [None]},
        {"outcomes": ["hospital_death"]},
        {"outcomes": ["hospital_death"] * 3},
        {"landmark_hours": 12},
        {"concepts": [{"key": "death_time_hours"}], "outcomes": []},
    ):
        result = build(ctx, **changes)
        assert result["status"] == "error" and not result["files"]
        if changes in ({"outcomes": ["hospital_death"]}, {"landmark_hours": 12}):
            assert "hospital follow-up outcomes at ICU admission" in result["summary"]
    with pytest.raises(ValueError, match="evaluator_snapshot_hosted_refused"):
        workspace.create_run(
            "session", "locked", source | {"binding": "evaluator_snapshot"}, config
        )


def test_feasibility_refuses_followup_projection(setup):
    workspace, _, config = setup
    ctx = workspace.create_run("session", "run", {"database": "miiv"}, config)
    probe = dict(strategy="availability", databases=["miiv"], table="t")
    for key in [*ENDPOINT, "followup_days_28d", "icu_followup_hours"]:
        result = dispatch("pe_data_sources", probe | {"concepts": [key]}, ctx)
        assert result["summary"] == "Feasibility requires non-outcome concepts."


@pytest.mark.parametrize(
    "database,table_names",
    [("miiv", ("icustays", "admissions")), ("eicu", ("patient",))],
)
def test_verified_source_build_suppresses_row_egress(
    setup, monkeypatch, database, table_names
):
    workspace, raw, config = setup
    for name in table_names:
        columns = {
            column: pa.array(
                [], type=pa.timestamp("ns") if column.endswith("time") else pa.int64()
            )
            for column in sorted(authority._REQUIRED_TABLE_COLUMNS[name])
        }
        pq.write_table(pa.table(columns), raw / f"{name}.parquet")
    entry = tools_data.SnapshotEntry(
        snapshot_id="fixture",
        database=database,
        role="evolve",
        release="synthetic",
        restriction="synthetic",
        path=str(raw),
        manifest=tools_data.input_hashes(raw),
    )
    registry = raw.parent / "registry.json"
    registry.write_text(json.dumps([entry.model_dump()]))
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    ctx = workspace.create_run("session", "run", {"database": database}, config)
    source = dict(
        binding="evaluator_snapshot",
        snapshot_id=entry.snapshot_id,
        database=database,
        path=str(raw),
        registry_entry_sha256=canonical_sha256(entry.model_dump()),
    )
    ctx = replace(ctx, source=source)
    monkeypatch.setattr(
        tools_data, "_select_stays", lambda *_: ([], {"source_icu_stays": {"n": 0}})
    )
    result = build(ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["cohort_flow"]["hospital_followup"] == dict(
        n="<10", excluded="<10"
    )
    assert public_file(ctx.workspace, "tables/followup.parquet") is None
    registry.write_text(json.dumps([entry.model_dump() | {"role": "held_out"}]))
    assert build(ctx)["status"] == "error"


def test_profile_schema_digest_and_coverage_fail_closed(setup, monkeypatch):
    _, raw, _ = setup
    patient = raw / "patient.parquet"
    pq.write_table(
        pa.table({"patientunitstayid": pa.array([], type=pa.int64())}), patient
    )
    monkeypatch.setattr(
        authority, "_read_verified_table", lambda *a, **k: pytest.fail()
    )
    for db, manifest, code in (
        ("mimic", None, "unsupported"),
        ("eicu", {patient.name: "0" * 64}, "digest_mismatch"),
        ("eicu", None, "schema_mismatch"),
    ):
        with pytest.raises(authority.RawSourceAuthorityError) as err:
            hospital_followup.derive(raw, db, manifest)
        assert err.value.code.endswith(code)
    endpoint = SimpleNamespace(
        frame=pd.DataFrame({"stay_id": [1]}), exclusions=pd.DataFrame({"stay_id": []})
    )
    for keys in ([True], [2], [1, 1], [None]):
        with pytest.raises(authority.RawSourceAuthorityError):
            hospital_followup.attach(
                pd.DataFrame({"stay_id": keys}), {}, endpoint, "stay_id"
            )
    integral_float = pd.DataFrame({"stay_id": [1.0]})
    assert len(hospital_followup.attach(integral_float, {}, endpoint, "stay_id")) == 1
