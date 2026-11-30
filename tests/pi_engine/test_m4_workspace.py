import json

import pytest

from easyicu.pi_engine.contracts import EngineConfig


@pytest.mark.parametrize(
    ("environ", "engine"),
    [({}, "pi"), ({"EASYICU_ENGINE": "pi"}, "pi"), ({"EASYICU_ENGINE": "legacy"}, "legacy")],
    ids=["default-pi", "explicit-pi", "legacy-opt-out"],
)
def test_new_study_engine_selection(tmp_path, environ, engine):
    from easyicu.pi_engine import config, workspace

    study = workspace.EngineWorkspace(tmp_path, "project", "study")
    assert config.study_config(study, environ).engine == engine


def test_session_config_is_frozen_and_study_setting_overrides_environment(tmp_path):
    from easyicu.pi_engine import config, workspace

    study = workspace.EngineWorkspace(tmp_path, "project", "study")
    legacy = EngineConfig(disabled_tools=("pe_example_measure",))
    config.save_config(study.settings_file, legacy)
    assert config.study_config(study, {"EASYICU_ENGINE": "pi"}) == legacy
    config.save_config(study.session_settings("session"), legacy)
    config.save_config(study.settings_file, EngineConfig(engine="pi"))
    assert config.session_config(study, "session") == legacy
    assert config.session_config(study, "previous-session").engine == "legacy"


def test_config_rejects_weaker_privacy_coordinates(tmp_path):
    from easyicu.pi_engine import config

    path = tmp_path / "engine_config.json"
    path.write_text('{"engine":"pi","min_cell":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="privacy"):
        config.load_config(path)


def test_receipt_records_guard_and_only_successful_public_artifacts(tmp_path):
    from easyicu.pi_engine import receipts, workspace

    study = workspace.EngineWorkspace(tmp_path, "project", "study")
    config = EngineConfig(engine="pi", raw_tables_mode=True)
    run = study.create_run("session", "run", {}, config)
    assert all((run.workspace / name).is_dir() for name in ("tables", "results", "figures", "manuscript", "code", "receipts"))
    for relative in ("tables/private.parquet", "manuscript/draft.md", "manuscript/complete.md"):
        (run.workspace / relative).touch()
    receipt = receipts.RunReceipt(
        run, {"provider": "fixture", "id": "model"},
        {"pe_results_write", "pe_export_package", "pe_validators_review"}, {"pe_validators_review"},
    )
    receipt.record_tool("pe_results_write", {"status": "error", "guard": "blocked", "files": ["manuscript/draft.md"]})
    receipt.record_tool("pe_export_package", {
        "status": "ok", "guard": "redacted",
        "files": ["manuscript/complete.md", "tables/private.parquet", "../elsewhere.md"],
    })
    finding = {"severity": "warning", "code": "missing_definition", "message": "Define the exposure."}
    receipt.record_tool("pe_validators_review", {
        "status": "error", "guard": "redacted", "data": {"findings": [{**finding, "extra": "withheld"}]},
    })
    receipt.finish("done")
    payload = json.loads((run.workspace / "receipts/run_receipt.json").read_text(encoding="utf-8"))
    assert payload["engine_config"] == config.model_dump(mode="json")
    assert payload["model"] == {"provider": "fixture", "id": "model"}
    assert payload["started"] <= payload["ended"]
    assert payload["status"] == "failed"
    assert [(row["tool"], row["guard_status"]) for row in payload["tools_called"]] == [
        ("pe_results_write", "blocked"),
        ("pe_export_package", "redacted"),
        ("pe_validators_review", "redacted"),
    ]
    assert [item["path"] for item in payload["deliverables"]] == ["manuscript/complete.md"]
    assert payload["validator_findings"] == [finding]


def test_workspace_rejects_symlink_coordinates(tmp_path):
    from easyicu.pi_engine import workspace

    study = workspace.EngineWorkspace(tmp_path, "project", "study")
    study.settings_file.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (study.settings_file.parent / "runs").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="workspace"):
        study.create_run("session", "run", {}, EngineConfig(engine="pi"))
    assert not list(outside.iterdir())
