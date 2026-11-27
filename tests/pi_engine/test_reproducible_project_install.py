"""Install the generated requirements with a matching wheel and run the archive."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from venv import EnvBuilder

from test_reproducible_project import ARCHIVE, CONFIG, _rerun, _unpack, native as native

from easyicu.pi_engine.receipts import dispatch_recorded


def test_clean_wheel_install(tmp_path, native, monkeypatch):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    source = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "checkout"
    shutil.copytree(
        source / "src",
        checkout / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
    )
    names = "pyproject.toml setup.py README.md LICENSE COPYING THIRD_PARTY_NOTICES.md"
    for name in names.split():
        shutil.copyfile(source / name, checkout / name)
    shutil.copytree(source / "LICENSES", checkout / "LICENSES")
    environment = tmp_path / "venv"
    EnvBuilder(with_pip=True).create(environment)
    python = environment / "bin/python"
    wheels = tmp_path / "wheels"
    pip = [str(python), "-m", "pip"]
    build = ["wheel", "--no-deps", "-w", str(wheels), str(checkout)]
    install = ["install", "--ignore-installed", "--find-links", str(wheels)]
    subprocess.run(pip + build, check=True, timeout=240)
    subprocess.run(
        pip + install + ["-r", "requirements.txt"], cwd=project, check=True, timeout=300
    )
    site = next(environment.glob("lib/python*/site-packages"))
    assert (site / "easyicu/pi_engine/reproducible_project.py").is_file()
    cache = tmp_path / "ambient-cache"
    env = dict(
        os.environ,
        PYTHONPATH=f"{site}:{os.environ.get('PYTHONPATH', '')}",
        MPLCONFIGDIR=str(cache),
        EASYICU_HOME=str(cache),
        PI_ENGINE_SNAPSHOT_REGISTRY=str(cache / "wrong-registry.json"),
        RICU_DATA_PATH=str(cache),
    )
    (project / "config.toml").write_text(CONFIG)
    replay = _rerun(project, python=python, env=env)
    assert replay.returncode == 0, replay.stderr
    assert (project / "aggregate.json").is_file() and not cache.exists()
    monkeypatch.syspath_prepend(str(site))
    mismatched = dispatch_recorded("pe_export_package", {}, ctx)
    assert mismatched["data"]["project_error_code"] == "project_environment_mismatch"
    assert ARCHIVE not in mismatched["files"]


def test_runner_rejects_extra_config_and_unsafe_members(tmp_path, native):
    ctx, source = native
    project = _unpack(tmp_path, ctx)
    config = project / "config.toml"
    for folder in ("eval_registry", "sealed_ref"):
        relocated = source.rename(tmp_path / folder)
        config.write_text(CONFIG.replace("original", folder))
        assert _rerun(project).stderr.strip() == "project_invalid"
        relocated.rename(source)
    for broken in (
        "",
        "path = ",
        CONFIG + CONFIG,
        'path = ""\nformat = "parquet"\n',
        CONFIG + 'extra = "value"\n',
    ):
        config.write_text(broken)
        assert _rerun(project).stderr.strip() == "project_invalid"
    config.write_text(CONFIG)
    assert _rerun(project, "extra").stderr.strip() == "project_invalid"
    member = project / "receipt.json"
    original = member.rename(tmp_path / "receipt.json")
    for path, target in (
        (member, original),
        (source / "synthetic-extra.parquet", source / "patients.parquet"),
    ):
        for link in (
            path.symlink_to,
            lambda p: os.link(p, path),
            lambda _: os.mkfifo(path),
        ):
            link(target)
            (project / "aggregate.json").write_text("{}")
            assert _rerun(project).stderr.strip() == "project_invalid"
            assert not (project / "aggregate.json").exists()
            path.unlink()
        if path == member:
            original.rename(member)


def test_export_rejects_unsafe_producer_receipt(tmp_path, native):
    ctx, _ = native
    _unpack(tmp_path, ctx)
    receipt = ctx.workspace / "receipts/analysis_calls.json"
    original = receipt.rename(tmp_path / "analysis_calls.json")
    links = (
        lambda: receipt.symlink_to(original),
        lambda: os.link(original, receipt),
        lambda: os.mkfifo(receipt),
    )
    for case in (None, *links, "", "{", "null"):
        if callable(case):
            case()
        elif case is not None:
            receipt.write_text(case)
        result = dispatch_recorded("pe_export_package", {}, ctx)
        if isinstance(case, str):
            assert result["status"] == "error" and result["error_code"]
        else:
            assert result["data"]["project_error_code"] == "project_calls_incomplete"
        assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()
        receipt.unlink(missing_ok=True)


def test_runner_scans_decoded_recipe_before_source(tmp_path, native):
    from easyicu.research_agent.canonical_json import canonical_sha256

    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    path = project / "analysis/recipe.json"
    receipt_path = project / "receipt.json"
    recipe = json.loads(path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    recipe["calls"][-1][1]["model"]["group_levels"][0] = "db:/synthetic/private"
    receipt["recipe_digest"] = canonical_sha256(recipe)
    path.write_text(json.dumps(recipe).replace("db:/", r"db:\u002f"))
    receipt_path.write_text(json.dumps(receipt))
    assert _rerun(project).stderr.strip() == "project_privacy_blocked"
