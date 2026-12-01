"""Synthetic process and filesystem fixtures for the release defaults."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import launch_easyicu as launcher
from tests.support.desktop_bundle import DESKTOP


def test_desktop_launch_filters_the_parent_for_both_docker_modes():
    shell = (DESKTOP / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    # backend_launch loads the runtime; spawn_backend builds the child env.
    start = shell.split("fn backend_launch", 1)[1].split("fn stop_backend", 1)[0]
    flags = re.search(
        r'std::env::vars_os\(\)\.filter.*?matches!\(\s*key\.as_str\(\),'
        r'(?P<names>[\s"A-Z|]+)\)\s*\|\| key\.starts_with\("LC_"\)\s*\}\)',
        start,
        re.S,
    )
    assert flags
    assert "let key = key.to_ascii_uppercase();" in start
    allowed = set(re.findall(r'"([A-Z]+)"', flags["names"]))
    windows = {"APPDATA", "LOCALAPPDATA", "COMSPEC", "PATHEXT", "SystemRoot", "windir", "USERPROFILE"}
    parent = {
        "PATH", "HOME", "LC_MESSAGES", "TEMP", "EASYICU_PROD_DATA",
        "EASYICU_PROVIDER", "EASYICU_RUNNER_IMAGE", "DOCKER_HOST", "OPENAI_API_KEY",
    } | windows
    kept = {name for name in parent if name.upper() in allowed or name.upper().startswith("LC_")}
    assert kept == {"PATH", "HOME", "LC_MESSAGES", "TEMP"} | windows
    install = re.sub(r"\s+", "", start)
    assert "letdocker_runtime=matchruntime_config::load(&runtime_dir)" in install
    assert (
        "letcommand=command.env_clear().envs(match&launch.docker_runtime{"
        "Some(runtime)=>runtime_config::child_environment(runtime,child_environment),"
        "None=>child_environment.collect(),}).env(DESKTOP_TOKEN_ENV," in install
    )
    assert ".env(DESKTOP_TOKEN_ENV," in install.split("command.spawn()", 1)[0]
    config = (DESKTOP / "src-tauri/src/runtime_config.rs").read_text(encoding="utf-8")
    assert "host.push(runtime.socket.as_os_str());" in config
    assert "OsString::from(&runtime.image)" in config


def test_source_launcher_uses_only_explicit_settings(tmp_path, monkeypatch, capsys):
    runtime = tmp_path / "runtime"
    for name, value in {
        "RUNTIME_ROOT": runtime, "RUNTIME_DIR": runtime,
        "VENV_DIR": runtime / "venv", "STAMP_FILE": runtime / "stamp.json",
    }.items():
        monkeypatch.setattr(launcher, name, value)
    inherited = [
        "EASYICU_PROD_DATA", "EASYICU_RUNNER_IMAGE", "EASYICU_PROVIDER", "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL", "PIP_CONFIG_FILE", "PIP_FIND_LINKS", "UV_DEFAULT_INDEX",
    ]
    for name in inherited:
        monkeypatch.setenv(name, "synthetic-inherited-value")
    monkeypatch.setattr(launcher, "_release_port_before_start", lambda port, env: True)
    run = Mock(side_effect=lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0))
    monkeypatch.setattr(launcher.subprocess, "run", run)

    def launch(extra=(), *, data=None, index=launcher.DEFAULT_PYPI_INDEX):
        run.reset_mock()
        assert launcher.main(["start", "--foreground", "--force-reinstall", *extra]) == 0
        assert run.call_args.args[0][1:4] == ["-m", "easyicu.webserver", "run"]
        assert run.call_args.kwargs["env"].get("EASYICU_PROD_DATA") == data
        for args, kwargs in run.call_args_list:
            env = kwargs["env"]
            assert env["PIP_CONFIG_FILE"] == os.devnull
            assert set(env).isdisjoint(set(inherited) - {"PIP_INDEX_URL", "PIP_CONFIG_FILE", "EASYICU_PROD_DATA"})
            assert env.get("PIP_INDEX_URL") == (index if args[0][1:3] == ["-m", "pip"] else None)
        stderr = capsys.readouterr().err
        assert all(name in stderr for name in inherited)
        assert "synthetic-inherited-value" not in stderr

    launch()
    config = tmp_path / "launcher.json"
    config.write_text(json.dumps({"EASYICU_PROD_DATA": "selected-demo"}), encoding="utf-8")
    index = "https://mirror.example/simple"
    launch(["--config", str(config), "--pip-index-url", index], data="selected-demo", index=index)
    assert os.environ["PIP_INDEX_URL"] == "synthetic-inherited-value"


@pytest.mark.parametrize(
    "contents", [None, "", '{"EASYICU_HOME":', '["EASYICU_HOME"]',
                  '{"EASYICU_HOME":"a","EASYICU_HOME":"b"}', '{"EASYICU_HOME":null}',
                  '{"PIP_INDEX_URL":"unexpected"}', '{"EASYICU_RUNTIME_DIR":"unexpected"}']
)
def test_source_launcher_rejects_invalid_config_before_install(tmp_path, monkeypatch, capsys, contents):
    config = tmp_path / "launcher.json"
    if contents is not None:
        config.write_text(contents, encoding="utf-8")
    run = Mock()
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["install", "--config", str(config)])
    run.assert_not_called()
    assert "--config must contain unique EASYICU_* string settings" in capsys.readouterr().err


@pytest.mark.parametrize(
    "index",
    [
        " ",
        "https:///simple",
        "file:relative",
        "https://mirror.example/simple\x00evil",
        "https://mirror.example/simple\nevil",
        "\rhttps://mirror.example/simple",
        "https://mirror.example/simple\t",
        "https://mirror.example/simple\x7f",
    ],
)
def test_source_launcher_rejects_invalid_package_index(monkeypatch, capsys, index):
    run = Mock()
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["install", "--force-reinstall", "--pip-index-url", index])
    run.assert_not_called()
    assert "--pip-index-url must be" in capsys.readouterr().err


@pytest.mark.parametrize(
    "index", ["file:///offline/wheelhouse", "http://mirror.example/simple", "https://mirror.example/simple"]
)
def test_source_launcher_package_index_retry(tmp_path, monkeypatch, index):
    monkeypatch.setattr(launcher, "RUNTIME_ROOT", tmp_path)
    monkeypatch.setattr(launcher, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(launcher, "VENV_DIR", tmp_path / "venv")
    stamp = tmp_path / "stamp.json"
    monkeypatch.setattr(launcher, "STAMP_FILE", stamp)
    seen_indexes = []

    def run(argv, *, env, **kwargs):
        if argv[1:3] == ["-m", "pip"]:
            seen_indexes.append(env["PIP_INDEX_URL"])
            if len(seen_indexes) == 1:
                raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    args = ["install", "--force-reinstall", "--pip-index-url", index]
    if index == "file:///offline/wheelhouse":
        with pytest.raises(SystemExit, match="Installation from the local pip index failed"):
            launcher.main(args)
        assert seen_indexes == [index]
        assert not stamp.exists()
    else:
        assert launcher.main(args) == 0
        assert seen_indexes == [index, *([launcher.DEFAULT_PYPI_INDEX] * 3)]
        assert stamp.is_file()


def test_cache_inventory_follows_the_selected_profile(tmp_path, monkeypatch):
    from easyicu.runtime import cache_manager

    first, second, project = [tmp_path / name for name in ("first", "second", "checkout")]
    for cache in (first / ".easyicu_cache", second / ".easyicu_cache", project / ".cache"):
        cache.mkdir(parents=True)
        (cache / "marker").touch()
    monkeypatch.setenv("EASYICU_HOME", str(first))
    monkeypatch.setenv("EASYICU_PROJECT_ROOT", str(project))
    monkeypatch.setattr(cache_manager, "CACHE_DIR", project / ".cache", raising=False)
    monkeypatch.setattr(cache_manager.CacheManager, "_instance", None)
    monkeypatch.setattr(cache_manager, "_cache_manager", None)
    assert [entry["path"] for entry in cache_manager.get_cache_status()["disk_cache_dirs"]] == [
        str(first / ".easyicu_cache")
    ]
    monkeypatch.setenv("EASYICU_HOME", str(second))
    assert set(cache_manager.get_cache_manager().clear_disk_cache()) == {str(second / ".easyicu_cache")}
    assert (first / ".easyicu_cache/marker").is_file()
    assert (project / ".cache/marker").is_file()


def test_cache_inventory_has_no_shared_temp_probe(tmp_path, monkeypatch):
    from easyicu.runtime import cache_manager

    shared = tmp_path / "shared" / "easyicu_cache"
    shared.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(shared.parent))
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / ".easyicu_cache").symlink_to(shared, target_is_directory=True)
    monkeypatch.setenv("EASYICU_HOME", str(profile))
    monkeypatch.setattr(cache_manager.CacheManager, "_instance", None)
    manager = cache_manager.CacheManager()
    assert manager.get_cache_info()["disk_cache_dirs"] == []
    assert manager.clear_disk_cache() == {}
    assert shared.is_dir()
    source = Path(cache_manager.__file__).read_text(encoding="utf-8")
    assert not re.search(r'["\']/tmp["\']', source)


def test_memory_calibration_comment_has_no_local_mount():
    source = DESKTOP.parent / "src/easyicu/runtime/memory_manager.py"
    note = source.read_text(encoding="utf-8").split("# 每概念内存模型", 1)[1].split("_MEMORY_COEFFICIENTS", 1)[0]
    assert "MIMIC-IV" in note
    assert "data on " not in note and "/Volumes/" not in note
