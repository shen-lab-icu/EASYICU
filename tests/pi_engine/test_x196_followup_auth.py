import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine import hospital_followup, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace, public_file
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.webserver import raw_source_authority as authority


ENDPOINT = sorted(hospital_followup.KEYS)
PANEL = dict(
    exposure_concept="marker",
    stay="stay_id",
    time="charttime",
    concept="concept",
    value="value_num",
    state="evidence_state",
    followup_stay="stay_id",
    death="hospital_death",
    death_time="death_time_hours",
    followup_time="hospital_followup_time_hours",
)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    workspace = EngineWorkspace(tmp_path, "project", "study")
    raw = tmp_path / "raw"
    raw.mkdir()
    config = EngineConfig(engine="pi")
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "excluded"))
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: None)
    return workspace, raw, config


def build(ctx, **params):
    args = {"name": "followup", "outcomes": ENDPOINT, **params}
    return dispatch("pe_data_build_table", args, ctx)


def panel(ctx, trajectory, followup):
    tables = ctx.workspace / "tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame(trajectory).to_parquet(tables / "trajectory.parquet", index=False)
    if followup is not None:
        pd.DataFrame(followup).to_parquet(tables / "followup.parquet", index=False)
    model = PANEL | {"followup_path": "tables/followup.parquet"}
    args = {"table_path": "tables/trajectory.parquet", "model": model}
    return dispatch("pe_methods_time_varying_panel", args, ctx)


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
            assert result["error_code"] == "pe_followup"
    assert build(ctx, include_patient_key=True)["error_code"] == "pe_source"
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
        assert result["error_code"] == "pe_outcome"


def grouping(monkeypatch):
    frame = pd.DataFrame({"stay_id": [], "patient_key": []})
    monkeypatch.setattr(
        tools_data,
        "group_raw_stays",
        lambda *_: SimpleNamespace(frame=frame, receipt={}),
    )
    monkeypatch.setattr(
        tools_data, "_select_stays", lambda *_: ([], {"source_icu_stays": {"n": 0}})
    )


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
    grouping(monkeypatch)
    derive = hospital_followup.derive
    monkeypatch.setattr(hospital_followup, "derive", lambda *_: pytest.fail())
    assert build(ctx)["error_code"] == "hospital_followup_analysis_required"
    monkeypatch.setattr(hospital_followup, "derive", derive)
    result = build(ctx, include_patient_key=True)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["cohort_flow"]["hospital_followup"] == dict(
        n="<10", excluded="<10"
    )
    assert public_file(ctx.workspace, "tables/followup.parquet") is None
    model = {"group_by": "hospital_death", "group_levels": [0, 1]}
    model["variables"] = [{"column": "hospital_followup_time_hours"}]
    args = {"table_path": "tables/followup.parquet", "model": model}
    describe = dispatch("pe_methods_describe", args, ctx)
    assert describe["error_code"] == "hospital_followup_analysis_required"
    probe = dict(strategy="availability", databases=[database], table="followup")
    feasible = dispatch("pe_data_sources", probe | {"concepts": ["age"]}, ctx)
    assert feasible["summary"] == "hospital_followup_analysis_required"
    assert feasible["error_code"] == "pe_feasibility"
    trajectory = {key: [] for key in ("stay_id", "charttime", "concept", "value_num")}
    trajectory["evidence_state"] = []
    assert not panel(ctx, trajectory, None)["error_code"].startswith("hospital")
    registry.write_text(json.dumps([entry.model_dump() | {"role": "held_out"}]))
    reads = []
    original = pd.read_parquet
    monkeypatch.setattr(
        pd, "read_parquet", lambda *a, **k: reads.append(a) or original(*a, **k)
    )
    revoked = panel(ctx, trajectory, None)
    assert revoked["error_code"] == "hospital_followup_authority_required"
    assert len(reads) == 1
    assert build(ctx, include_patient_key=True)["status"] == "error"


def test_public_demo_needs_configured_authority(setup, monkeypatch, tmp_path):
    workspace, raw, config = setup
    ctx = workspace.create_run(
        "session", "run", {"database": "eicu", "path": str(raw)}, config
    )
    database = tools_data._profile(ctx).schema_database
    demo = SimpleNamespace(database=database)
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    monkeypatch.setattr(authority, "_DEFAULT_CONFIG_PATH", tmp_path / "absent.env")
    for name in [n for n in os.environ if n.startswith(authority._PREFIX)]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(authority, "_regular_descendant", lambda *a, **k: pytest.fail())
    monkeypatch.setattr(hospital_followup, "derive", lambda *_: pytest.fail())
    grouping(monkeypatch)
    result = build(ctx, include_patient_key=True)
    assert result["error_code"] == "hospital_followup_authority_required"
    frame = pd.DataFrame({key: [] for key in ("stay_id", *ENDPOINT)})
    endpoint = SimpleNamespace(frame=frame, exclusions=pd.DataFrame({"stay_id": []}))
    binding = SimpleNamespace(
        public_receipt=lambda: {"authority": "configured"},
        materialize_hospital_mortality_followup=lambda: endpoint,
    )
    monkeypatch.setattr(
        authority, "resolve_raw_hospital_source_binding", lambda **_: binding
    )
    assert build(ctx, include_patient_key=True)["status"] == "ok"


def test_panel_binds_one_cohort_and_rejects_corrupt_stamps(tmp_path):
    ctx = ToolContext(
        "s", "r", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "g.jsonl"
    )
    trajectory = dict(
        stay_id=range(60),
        charttime=0.0,
        concept="marker",
        value_num=1.0,
        evidence_state="direct_observed",
    )
    followup = dict(
        stay_id=range(100, 160),
        hospital_death=[0, 1] * 30,
        death_time_hours=5.0,
        hospital_followup_time_hours=9.0,
    )
    result = panel(ctx, trajectory, followup)
    assert result["error_code"] == "hospital_followup_cohort_mismatch"
    tv = SimpleNamespace(time_varying=True)
    for raw in (b"[", b"[1, 2]", None, b'["miiv", true, "0"]'):
        with pytest.raises(hospital_followup.Refused, match="authority_required"):
            hospital_followup.reopen(raw, {}, tv)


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
