"""X191: confirmed local source binding vs hosted, unconfirmed, and sealed refusals."""

from dataclasses import replace
from hashlib import sha256
import json
import os
import tomllib
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import MagicMock
from zipfile import ZipFile

import pandas as pd
import pymupdf
import pytest

from easyicu.io.data_converter import DataConverter
from easyicu.pi_engine import hospital_followup, review_checkpoint, sandbox, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.storage_layout import validate_conversion_manifest
from easyicu.webserver import raw_source_authority, sources, study_contexts
from easyicu.webserver.pi_copilot import contracts as pc, service as pc_svc, tools as pc_tools
from tests.pi_engine.test_c204_snapshot_registry import _observe_io
from tests.pi_engine.test_reproducible_project import _source
from test_m1c_results import COMPLETE_MANUSCRIPT  # train41 disclosure checks need full sections

BUILD = {"name": "j6", "population": {"adult": True}, "concepts": [{"key": "age"}, {"key": "sex"}]}


def _manifest(source, *, flat=False):
    converter = DataConverter(source, database="miiv", verbose=False)
    folder = source if flat else source / "hosp"
    folder.mkdir(exist_ok=True)
    stubs = [folder / path.with_suffix(".csv").name for path in source.glob("*.parquet")]
    for path in stubs:
        path.touch()
    converter.write_conversion_manifest(
        {path.name: {"status": "completed", "row_count": 43} for path in stubs},
        register_manifest=lambda _: None,
    )
    for path in stubs:
        path.unlink()
    if not flat:
        folder.rmdir()


@pytest.fixture
def env(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    ver = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["version"]
    (info := tmp_path / "ed" / f"easyicu-{ver}.dist-info").mkdir(parents=True)
    (info / "METADATA").write_text(f"Name: easyicu\nVersion: {ver}\n")
    (info / "direct_url.json").write_text(json.dumps({"url": repo.as_uri(), "dir_info": {"editable": True}}))
    monkeypatch.syspath_prepend(str(tmp_path / "ed"))
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "baseline"))
    registry = tmp_path / "snapshots.json"
    registry.write_text("[]")
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    _source(src := tmp_path / "local_miiv")
    _manifest(src)
    svc = pc_svc.PiCopilotService(store_path=tmp_path / "home/copilot.json")
    try:
        yield tmp_path, src, svc
    finally:
        svc.close()


def _run(svc, src, *, db="miiv", auth="confirmed", rid="r1", override=None, before_start=None, interactive=False, confirmation="reuse_project_source"):
    doc = study_contexts.upsert_context({"title": rid, "data_source": {"path": str(src), "database": db}})
    svc.project_store.bind(rid, doc["id"])
    sid = f"s_{rid}"
    svc._save_record(pc.PiSessionRecord(
        session_id=sid, project_id=rid, agent_mode="research",
        binding=svc._binding_for_context(doc),
        data_source_authorization=pc.PiSessionDataSourceAuthorization(
            status="pending" if auth == "confirmed" else auth,
        ),
    ))
    if auth == "confirmed":
        if confirmation == "confirm_selected_source":
            svc.authorize_data_source(sid, project_id=rid, action="begin_local_selection", database=db)
        selection = {"database": db, "source_id": "registered"} if confirmation == "use_registered_source" else {}
        svc.authorize_data_source(sid, project_id=rid, action=confirmation, **selection)
    rec = svc._scoped_record(sid, project_id=rid)
    if before_start:
        before_start()
    if override is not None:
        svc = SimpleNamespace(
            workspace_root=svc.workspace_root,
            _bound_study_context=lambda _: {"data_source": override},
            _pi_method_pin=svc._pi_method_pin,
        )
    receipt = pc_svc.PiCopilotService._start_engine_run(
        svc, rec, rid, EngineConfig(engine="pi"), {}, review_mode="interactive" if interactive else "off",
    )
    tctx = pc.ToolExecutionContext(session=rec, data_handling="user_accepted_external")
    tctx.pi_engine_receipt = receipt
    return receipt, tctx


def test_j6_confirmed_local_mimic_build_analyze_export_zip(env):
    _, src, svc = env
    receipt, tctx = _run(svc, src, db="MIMIC-IV", rid="j6", interactive=True)
    assert pc_tools.execute_tool("pe_data_build_table", BUILD, tctx)["error_code"] == review_checkpoint.REQUIRED
    built = _approve(receipt.run)
    assert built["status"] == "ok" and built["data"]["n_rows"] == 40 and "135792468" not in json.dumps(built)
    model = {"group_by": "sex", "group_levels": ["Female", "Male"], "variables": [{"column": "age"}]}
    desc = pc_tools.execute_tool("pe_methods_describe", {"table_path": "tables/j6.parquet", "model": model}, tctx)
    assert desc["status"] == "ok" and "<10" in json.dumps(desc)
    tables = [t for t in desc["data"]["tables"] if t["id"] == "table_one"]
    assert pc_tools.execute_tool("pe_results_record", {"question": "J6", "database": "miiv", "tables": tables}, tctx)["status"] == "ok"
    manuscript = receipt.run.workspace / "manuscript"
    (manuscript / "manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    (manuscript / "references.bib").write_text("")
    with pymupdf.open() as document:
        document.new_page()
        document.save(manuscript / "manuscript.pdf")
    assert pc_tools.execute_tool("pe_export_package", {}, tctx)["error_code"] == review_checkpoint.REQUIRED
    exp = _approve(receipt.run)
    assert exp["status"] == "ok" and "results/reproducible_project.zip" in exp["files"]
    with ZipFile(receipt.run.workspace / "results/reproducible_project.zip") as zf:
        assert {"receipt.json", "analysis/recipe.json"} <= set(zf.namelist())


def _approve(ctx):
    card = review_checkpoint.pending(ctx.private_dir)
    return review_checkpoint.transact(ctx, decision={"action": "confirm", "digest": card["digest"]})


def test_hosted_mode_refuses_confirmed_local_source(env, monkeypatch):
    tmp_path, src, svc = env
    monkeypatch.setenv("EASYICU_HOSTED", "1")
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "_manifest.json").write_text(json.dumps({"data_path": str(src), "database": "miiv"}))
    monkeypatch.setenv("EASYICU_DATA_ROOTS", str(allowed))
    with monkeypatch.context() as patch:
        patch.setattr(tools_data, "_local_identity", lambda *_: pytest.fail("hosted local read"))
        r1, t1 = _run(svc, allowed, rid="hosted1")
    assert r1.run.source["path"] == str(allowed)
    patch_ctx = replace(r1.run, source={"path": src}, config=EngineConfig(raw_tables_mode=True))
    monkeypatch.setattr(sandbox, "_command", lambda *_: pytest.fail("outside allowlist"))
    assert sandbox._run(sandbox._Params(code="pass"), patch_ctx).error_code == "sandbox_unavailable"
    assert not (r1.run.private_dir / tools_data._LOCAL_BINDING).exists()
    assert pc_tools.execute_tool("pe_data_build_table", BUILD, t1)["status"] == "error"
    monkeypatch.delenv("EASYICU_HOSTED")
    _, t2 = _run(svc, src, rid="hosted2")
    monkeypatch.setenv("EASYICU_HOSTED", "1")
    assert pc_tools.execute_tool("pe_data_build_table", BUILD, t2)["status"] == "error"


@pytest.mark.parametrize("case", ["unconfirmed", "direct", "mode", "symlink", "hardlink", "fifo", "dup", "nan", "wrong_run", "demo_mismatch"])
def test_unconfirmed_and_tampered_local_sources_refused(env, monkeypatch, case):
    tmp_path, src, svc = env
    if case == "unconfirmed":
        assert pc_tools.execute_tool("pe_data_build_table", BUILD, _run(svc, src, auth="pending", rid="unconf")[1])["error_code"] == "pi_session_data_source_confirmation_required"
        return
    if case == "direct":
        ctx = ToolContext("s", "r", tmp_path / "w", {"path": str(src), "database": "miiv", "format": "auto"}, EngineConfig(engine="pi"), tmp_path / "g")
        assert dispatch_recorded("pe_data_build_table", BUILD, ctx)["status"] == "error"
        return
    receipt, tctx = _run(svc, src, rid=f"t_{case}")
    bf = receipt.run.private_dir / tools_data._LOCAL_BINDING
    if case == "mode":
        bf.chmod(0o644)
    elif case == "symlink":
        (tgt := tmp_path / "sym.json").write_bytes(bf.read_bytes())
        bf.unlink()
        bf.symlink_to(tgt)
    elif case == "hardlink":
        os.link(bf, tmp_path / "hl.json")
    elif case == "fifo":
        bf.unlink()
        os.mkfifo(bf)
    elif case in {"dup", "nan"}:
        bf.write_text('{"scope":"a","scope":"b"}' if case == "dup" else '{"scope":NaN}')
    elif case == "wrong_run":
        bf.write_bytes((_run(svc, src, rid="other")[0].run.private_dir / tools_data._LOCAL_BINDING).read_bytes())
    elif case == "demo_mismatch":
        monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _p: SimpleNamespace(database="eicu_demo"))
    res = pc_tools.execute_tool("pe_data_build_table", BUILD, tctx)
    assert res["status"] == "error" and res["files"] == []


@pytest.mark.parametrize("case", ["evaluator", "sealed_ref", "build_ref", "baseline", "baseline_parent", "sealed_symlink", "manifest_sealed", "overlap", "relative", "dotdot", "nul"])
def test_sealed_and_unsafe_paths_refused_without_touching_baseline(env, monkeypatch, case):
    tmp_path, src, svc = env
    (sealed := (base := tmp_path / "baseline") / "sealed_ref_x").mkdir(parents=True)
    if case == "evaluator":
        with pytest.raises(pc.PiCopilotError, match="unavailable"):
            _run(svc, src, rid="ev", override={"binding": "evaluator_snapshot", "path": str(src), "database": "miiv"})
        return
    if case == "sealed_symlink":
        (target := tmp_path / "link").symlink_to(sealed, target_is_directory=True)
    elif case == "manifest_sealed":
        (target := tmp_path / "evil").mkdir()
        (target / "_manifest.json").write_text(json.dumps({"database": "miiv", "data_path": str(sealed)}))
    else:
        target = {"sealed_ref": sealed, "build_ref": base / "build_ref_y", "baseline": base, "baseline_parent": base.parent, "overlap": svc.workspace_root, "relative": "local_miiv", "dotdot": str(src / ".." / src.name), "nul": str(src) + "\x00"}[case]
    with monkeypatch.context() as patch:
        metadata = [(os, name, getattr(os, name)) for name in ("stat", "lstat", "access")]
        metadata.append((os.path, "realpath", os.path.realpath))
        accessed = _observe_io(patch)
        for module, name, operation in metadata:
            patch.setattr(module, name, operation)
        receipt, _ = _run(svc, src, rid=f"s_{case}", override={"path": str(target), "database": "miiv"})
        res = dispatch_recorded("pe_data_build_table", BUILD, receipt.run)
        assert res["status"] == "error" and res["files"] == [] and not any(p.is_relative_to(base) for p in accessed)


@pytest.mark.parametrize("case", ["legacy", "raw", "registry", "baseline_link", "deep", "blank", "partial", "duplicate", "oversize"])
def test_refusal_before_local_authority(env, case):
    root, src, svc = env
    manifest = src / DataConverter.CONVERSION_MANIFEST_FILE
    if case == "registry":
        (root / "snapshots.json").write_text(json.dumps([{"path": str(src)}]))
    elif case == "baseline_link":
        (root / "baseline").symlink_to(src, target_is_directory=True)
    elif case == "raw":
        manifest.unlink()
        (src / "icustays.csv").touch()
    elif case in {"deep", "blank", "partial", "duplicate", "oversize"}:
        invalid = {
            "deep": "[" * 2000 + "]" * 2000,
            "blank": "",
            "partial": '{"tables":',
            "duplicate": json.dumps(json.loads(manifest.read_text()))[:-1] + ', "database":"miiv"}',
            "oversize": manifest.read_text() + " " * 4_194_305,
        }
        manifest.write_text(invalid[case])
        if case in {"deep", "partial"}:
            (src / "_manifest.json").write_text(json.dumps({"data_path": str(src)}))
    receipt, ctx = _run(svc, src, auth="legacy_confirmed" if case == "legacy" else "confirmed")
    assert not (receipt.run.private_dir / tools_data._LOCAL_BINDING).exists()
    res = pc_tools.execute_tool("pe_data_build_table", BUILD, ctx)
    assert res["error_code"] == ("pe_local_source_convert_first" if case == "raw" else "pe_local_source_refused")
    if case == "raw":
        assert "请先转换" in res["summary"]


@pytest.mark.parametrize("obstruction", ["missing_workspace", "receipt_file", "receipt_link"])
def test_local_build_refuses_unavailable_readiness_directory(env, obstruction):
    root, src, svc = env
    receipt, _ = _run(svc, src)
    ctx = replace(receipt.run, workspace=root / "unavailable")
    if obstruction != "missing_workspace":
        ctx.workspace.mkdir()
        target = ctx.workspace / "receipts"
        if obstruction == "receipt_file":
            target.write_text("Synthetic obstruction")
        else:
            (root / "unselected").mkdir()
            target.symlink_to(root / "unselected", target_is_directory=True)

    result = dispatch_recorded("pe_data_build_table", BUILD, ctx)
    assert (result["status"], result["error_code"], result["guard"]) == (
        "error", "pe_tool_failed", "blocked"
    )
    assert result["data"] == {} and result["files"] == []
    assert not (ctx.workspace / "tables").exists()
    assert not (ctx.workspace / "receipts/readiness.json").exists()


@pytest.mark.parametrize("case", ["manifest_db", "manifest_path", "replacement", "hardlink", "reopen"])
def test_confirmation_binds_original_content_and_reopen(env, case):
    root, src, svc = env
    manifest = src / DataConverter.CONVERSION_MANIFEST_FILE

    def change():
        if case.startswith("manifest_"):
            payload = json.loads(manifest.read_text())
            field, replacement = ("database", "eicu") if case == "manifest_db" else ("data_path", str(root))
            payload[field] = replacement
            manifest.write_text(json.dumps(payload))
        elif case == "replacement":
            src.rename(root / "original")
            _source(src)
            _manifest(src)
        elif case == "hardlink":
            original = src / "patients.parquet"
            protected = root / "baseline"
            protected.mkdir()
            other = protected / original.name
            original.rename(other)
            os.link(other, original)

    receipt, tctx = _run(svc, src, before_start=change, interactive=case == "reopen")
    if case == "reopen":
        assert pc_tools.execute_tool("pe_data_build_table", BUILD, tctx)["error_code"] == review_checkpoint.REQUIRED
        commitment = receipt.run.private_dir / tools_data._LOCAL_BINDING
        commitment.write_bytes(b"corrupt")
        with pytest.raises(pc.PiCopilotError, match="Confirmed local source"):
            svc._start_engine_run(tctx.session, "r1", receipt.run.config, {}, reopen=True)
        assert commitment.read_bytes() == b"corrupt"
    else:
        res = pc_tools.execute_tool("pe_data_build_table", BUILD, tctx)
        assert res["error_code"] == "pe_local_source_refused" and res["files"] == []


@pytest.mark.parametrize("value", ["D:/study/export", "//host/share/study/export"])
def test_native_anchors_are_preserved(value):
    source = PureWindowsPath(value)
    assert tools_data._absolute_source(source).anchor == source.anchor


def test_protected_substring_in_parent_is_benign(env):
    parent, _, svc = env
    _source(src := parent / "rebuild_reference_material")
    _manifest(src)
    _, ctx = _run(svc, src)
    assert pc_tools.execute_tool("pe_data_build_table", BUILD, ctx)["status"] == "ok"


@pytest.mark.parametrize("confirmation", ["use_registered_source", "confirm_selected_source", "reuse_project_source"])
def test_explicit_confirmation_allows_converted_build(env, monkeypatch, confirmation):
    _, src, svc = env
    rows = [{"id": "registered", "path": str(src), "database": "miiv", "ok": True}]
    monkeypatch.setattr(sources, "load_registry", lambda **_: {
        "sources": rows if confirmation == "use_registered_source" else [],
    })
    receipt, ctx = _run(svc, src, confirmation=confirmation)
    auth = ctx.session.data_source_authorization
    assert pc_tools.execute_tool("pe_data_build_table", BUILD, ctx)["status"] == "ok"
    assert auth.confirmed_at and auth.local_content == receipt.run.source["local_content"]


@pytest.mark.parametrize("case", [
    "derived_baseline", "derived_registry", "derived_cached", "input_path", "output_path", "input_escape",
    "duplicate_entry", "duplicate_table", "duplicate_output", "duplicate_owner", "flat_duplicate_output",
])
def test_manifest_dependencies_and_ownership_refused_before_build(env, monkeypatch, case):
    root, src, svc = env
    if case == "flat_duplicate_output":
        _manifest(src, flat=True)
    manifest = src / DataConverter.CONVERSION_MANIFEST_FILE
    doc = json.loads(manifest.read_text())
    other = root / {"derived_registry": "snapshot", "derived_cached": "upstream"}.get(case, "baseline")
    other.mkdir()
    protected = other / manifest.name
    raw = manifest.read_bytes()
    protected.write_bytes(raw)
    tables = doc["tables"]
    if case.startswith("derived_"):
        doc["derived_from"] = {"path": str(protected), "sha256": sha256(raw).hexdigest()}
        if case == "derived_registry":
            (root / "snapshots.json").write_text(json.dumps([{"path": str(other)}]))
    elif case == "input_path":
        tables[0]["input"]["path"] = str(protected)
    elif case == "output_path":
        tables[0]["outputs"][0]["path"] = str(protected)
    elif case == "input_escape":
        tables[0]["input"]["relative_path"] = f"../baseline/{protected.name}"
    elif case == "duplicate_entry":
        tables.append(tables[0])
    elif case == "duplicate_table":
        tables[1]["table"] = tables[0]["table"].upper()
    elif case == "duplicate_output":
        tables[0]["outputs"].append(tables[0]["outputs"][0])
    elif case == "flat_duplicate_output":
        assert len(tables[0]["outputs"]) == 2 and tables[0]["outputs"][0] == tables[0]["outputs"][1]
    else:
        tables[1]["outputs"].append(tables[0]["outputs"][0])
    manifest.write_text(json.dumps(doc))
    if case == "derived_cached":
        validate_conversion_manifest(src)
        info = manifest.stat()
        doc.pop("derived_from")
        manifest.write_bytes(json.dumps(doc).encode().ljust(info.st_size))
        os.utime(manifest, ns=(info.st_atime_ns, info.st_mtime_ns))
        monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(other))
    observed = _observe_io(monkeypatch)
    receipt, ctx = _run(svc, src)
    res = pc_tools.execute_tool("pe_data_build_table", BUILD, ctx)
    opened_protected_path = protected in observed
    assert not opened_protected_path
    assert res.get("error_code") == "pe_local_source_refused" and res["files"] == []
    assert not (receipt.run.private_dir / tools_data._LOCAL_BINDING).exists()


def test_local_raw_mount_checks_current_commitment_with_windows_stat(env, monkeypatch):
    _, src, svc = env
    scandir = os.scandir

    def windows_entry(entry):
        info = entry.stat(follow_symlinks=False)
        zero = os.stat_result((info.st_mode, 0, 0, 0, *info[4:]))
        return SimpleNamespace(name=entry.name, is_dir=entry.is_dir, stat=lambda **_: zero)

    def scan(path):
        entries = scandir(path)
        if path not in (src, str(src)):
            return entries
        return MagicMock(__next__=lambda _: windows_entry(next(entries)), __exit__=lambda *_: entries.close(),
                         __enter__=lambda _: map(windows_entry, entries), __iter__=lambda _: map(windows_entry, entries))

    monkeypatch.setattr(os, "scandir", scan)
    receipt, _ = _run(svc, src)
    config = receipt.run.config.model_copy(update={"raw_tables_mode": True})
    ctx = replace(receipt.run, config=config)
    mounted = []
    original = next(src.glob("*.parquet"))
    expected = original.read_bytes()

    def capture(argv):
        index = argv.index(str(ctx.workspace / "raw_tables"))
        assert argv[index - 2] == "--ro-bind"
        view = Path(argv[index - 1])
        replacement = src / "replacement.parquet"
        replacement.write_bytes(b"synthetic replacement")
        replacement.replace(original)
        assert (view / original.name).read_bytes() == expected
        mounted.append(view)
        return 0, b'{"aggregates":{"cohort":{"n":20}}}', b""

    monkeypatch.setattr(sandbox, "_capture", capture)
    args = {"code": "pass"}
    assert dispatch_recorded("pe_sandbox_run_python", args, ctx)["status"] == "ok"
    (src / DataConverter.CONVERSION_MANIFEST_FILE).write_text("{}")
    assert dispatch_recorded("pe_sandbox_run_python", args, ctx)["status"] == "error"
    assert len(mounted) == 1 and not mounted[0].exists()


def test_local_build_uses_verified_bytes_after_file_swap(env, monkeypatch):
    _, src, svc = env
    _, ctx = _run(svc, src)
    original = next(src.glob("*.parquet"))
    expected = original.read_bytes()
    select_stays = tools_data._select_stays
    views = []

    def swap(population, database, source):
        replacement = src / "replacement.parquet"
        replacement.write_bytes(b"synthetic replacement")
        replacement.replace(original)
        assert (source / original.name).read_bytes() == expected
        views.append(source)
        return select_stays(population, database, source)

    monkeypatch.setattr(tools_data, "_select_stays", swap)
    assert pc_tools.execute_tool("pe_data_build_table", BUILD, ctx)["status"] == "ok"
    (view,) = views
    assert not view.exists()
    cached = tools_data.storage_layout._CONVERSION_INDEX | tools_data.storage_layout._DERIVED_FROM
    assert all(key[0] != str(view / DataConverter.CONVERSION_MANIFEST_FILE) for key in cached)


@pytest.mark.parametrize("case", ["foreign_export", "republished", "unchanged"])
def test_grouped_followup_binds_captured_export(env, monkeypatch, case):
    root, src, svc = env
    _source(other := root / "second_export")
    for source, offset in ((src, 0), (other, 1)):
        admissions = source / "admissions.parquet"
        frame = pd.read_parquet(admissions)
        frame.assign(
            dischtime=frame.dischtime + pd.Timedelta(hours=offset),
            deathtime=pd.NaT,
            hospital_expire_flag=0,
        ).to_parquet(admissions)
        _manifest(source)

    manifest = src / DataConverter.CONVERSION_MANIFEST_FILE
    grant = dict(EXPORT_ROOT=src, EXPORT_MANIFEST=manifest.name, DATABASE="MIMIC-IV",
                 EXPORT_MANIFEST_SHA256=sha256(manifest.read_bytes()).hexdigest(),
                 AUTHORITY_REF="synthetic-followup")
    monkeypatch.setattr(raw_source_authority, "_DEFAULT_CONFIG_PATH", root / "absent.env")

    def configure(source):
        grant.update(SOURCE_ROOT=source)
        for name in ("icustays", "admissions"):
            path = source / f"{name}.parquet"
            grant[name.upper() + "_FILE"] = path.name
            grant[name.upper() + "_SHA256"] = sha256(path.read_bytes()).hexdigest()
        for key, value in grant.items():
            monkeypatch.setenv("EASYICU_RAW_SOURCE_" + key, str(value))

    configure(src)
    receipt, ctx = _run(svc, src)
    capture, select = tools_data.local_source_view, tools_data._select_stays

    def capture_then_switch(*args):
        view = capture(*args)
        if case == "foreign_export":
            configure(other)
        return view

    def select_then_publish(*args):
        _manifest(src)
        return select(*args)

    monkeypatch.setattr(tools_data, "local_source_view", capture_then_switch)
    if case == "republished":
        monkeypatch.setattr(tools_data, "_select_stays", select_then_publish)
    args = BUILD | {"outcomes": sorted(hospital_followup.KEYS), "include_patient_key": True}
    result = pc_tools.execute_tool("pe_data_build_table", args, ctx)
    if case == "unchanged":
        assert result["status"] == "ok" and result["guard"] == "passed"
    else:
        assert result["status"] == "error" and result["files"] == []
        assert not (receipt.run.workspace / "tables/j6.parquet").exists()
