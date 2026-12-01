from dataclasses import replace
from pathlib import Path

import pytest

from easyicu.extensions.registry import ExtensionRegistry
from easyicu.pi_engine import review_checkpoint, tools_data
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.webserver import study_contexts
from easyicu.webserver.pi_copilot import demo_planning_authority
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from tests.support.official_demo_choice import choice as choice
from tests.support.official_demo_raw import official_raw as official_raw


_ERROR = "research_pipeline_demo_planning_authority_stale"
_ARGS = {"name": "demo_sample", "concepts": [{"key": "age"}]}


@pytest.fixture
def native(choice, tmp_path, monkeypatch):
    choice.service.workspace_root = tmp_path / "workspace"
    choice.service.extension_registry = ExtensionRegistry()
    monkeypatch.setattr(
        demo_planning_authority,
        "_host_key",
        lambda: b"synthetic choice signing fixture",
    )
    choice.service.authorize_data_source(choice.record.session_id, **choice.body)
    return choice


def launch(native, **options):
    return native.service._start_engine_run(
        native.record, "synthetic-run", EngineConfig(engine="pi"), {}, **options
    )


def changed_asset(native, asset):
    path = {
        "export": native.paths.export / "_manifest.json",
        "conversion": native.paths.raw / "conversion_manifest.json",
        "prepared": native.paths.prepared_marker,
    }[asset]
    path.write_bytes(path.read_bytes() + b" ")


def changed_study(native, *, retain_ref):
    return study_contexts.upsert_context(
        {
            "id": native.study["id"],
            "question": "What is the baseline age distribution?",
        },
        _server_demo_planning_authority_write=retain_ref,
    )


@pytest.mark.parametrize("asset", ["export", "conversion", "prepared"])
def test_native_launch_refuses_changed_paired_assets(native, asset):
    changed_asset(native, asset)
    with pytest.raises(PiCopilotError) as error:
        launch(native)
    assert error.value.code == _ERROR
    assert error.value.details == {"cause": "demo_planning_source_changed"}
    assert not native.service.workspace_root.exists()


def test_native_launch_refuses_stale_science_with_the_signed_ref(native):
    assert changed_study(native, retain_ref=True)["demo_planning_authority_ref"]
    with pytest.raises(PiCopilotError) as error:
        launch(native)
    assert error.value.code == _ERROR
    assert error.value.details == {"cause": "demo_planning_authority_stale"}
    assert not native.service.workspace_root.exists()


@pytest.mark.parametrize(
    "damage", ["blank", "partial", "missing", "truncated", "duplicate", "linked"]
)
def test_native_launch_types_malformed_authority(native, monkeypatch, damage):
    study = study_contexts.get_context(native.study["id"])
    ref = study["demo_planning_authority_ref"]
    path = demo_planning_authority._private_directory() / f"demo-planning-{ref}.json"
    if damage in {"blank", "partial"}:
        study["demo_planning_authority_ref"] = " " if damage == "blank" else ref[:8]
        monkeypatch.setattr(
            native.service, "_bound_study_context", lambda _record: study
        )
    else:
        path.unlink()
        if damage == "truncated":
            path.write_bytes(b'{"body":')
        elif damage == "duplicate":
            path.write_bytes(b'{"body":{},"body":{},"signature":""}')
        elif damage == "linked":
            other = path.with_name("untrusted.json")
            other.write_bytes(b"{}")
            path.symlink_to(other)
    with pytest.raises(PiCopilotError) as error:
        launch(native)
    assert error.value.code == _ERROR
    assert error.value.details == {"cause": "demo_planning_authority_invalid"}
    assert not native.service.workspace_root.exists()


@pytest.fixture
def empty_cohort(monkeypatch):
    reached = []

    def select(*_args):
        reached.append(True)
        return [], {}

    monkeypatch.setattr(tools_data, "_select_stays", select)
    return reached


@pytest.mark.parametrize("signed", [False, True])
def test_native_launch_and_build_accept_current_demo(native, empty_cohort, signed):
    study_id = native.study["id"]
    if signed:
        current = study_contexts.get_context(study_id)
        study_contexts.handoff_context(
            study_id,
            active_job_id="synthetic-job",
            expected_revision=current["revision"],
        )
        study_contexts.clear_active_job_if(
            study_id, "synthetic-job", current_stage="agent"
        )
    else:
        changed_study(native, retain_ref=False)
        changed_asset(native, "export")
    run = launch(native).run
    result = dispatch_recorded("pe_data_build_table", _ARGS, run)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert empty_cohort == [True]
    assert "tables/demo_sample.parquet" in result["files"]
    assert str(native.paths.raw) not in str(result)


@pytest.mark.parametrize(
    ("change", "cause"),
    [
        ("export", "demo_planning_source_changed"),
        ("conversion", "demo_planning_source_changed"),
        ("scope", "demo_planning_authority_stale"),
        ("cleared", "demo_planning_authority_stale"),
        ("missing_study", "demo_planning_authority_stale"),
        ("corrupt_study", "demo_planning_authority_stale"),
        ("wrong_source", "demo_planning_authority_stale"),
        ("partial_binding", "demo_planning_authority_invalid"),
        ("reversed_binding", "demo_planning_authority_stale"),
    ],
)
def test_build_revalidates_the_run_choice_before_reading_rows(
    native, empty_cohort, change, cause
):
    run = launch(native).run
    if change in {"export", "conversion"}:
        changed_asset(native, change)
    elif change in {"scope", "cleared"}:
        changed_study(native, retain_ref=change == "scope")
    elif change == "missing_study":
        Path(study_contexts._CONFIG_PATH).unlink()
    elif change == "corrupt_study":
        Path(study_contexts._CONFIG_PATH).write_text('{"contexts":')
    else:
        source = dict(run.source)
        if change == "wrong_source":
            source["path"] = str(native.paths.export)
        else:
            binding = source.get("demo_planning_choice", ())
            source["demo_planning_choice"] = (
                binding[:1] if change == "partial_binding" else binding[::-1]
            )
        run = replace(run, source=source)
    result = dispatch_recorded("pe_data_build_table", _ARGS, run)
    assert result["status"] == "error"
    assert result["error_code"] == _ERROR
    assert result["data"] == {"cause": cause}
    assert result["guard"] == "passed"
    assert not empty_cohort
    assert not list((run.workspace / "tables").iterdir())
    assert not list((run.workspace / "results").iterdir())


def test_build_rechecks_export_after_clinician_review(native, empty_cohort):
    run = launch(native, review_mode="interactive").run
    dispatch_recorded("pe_data_build_table", _ARGS, run)
    card = review_checkpoint.pending(run.private_dir)
    assert card["tool"] == "pe_data_build_table"
    assert empty_cohort == [True]
    changed_asset(native, "export")
    result = review_checkpoint.transact(
        run, decision={"action": "confirm", "digest": card["digest"]}
    )
    assert result["error_code"] == _ERROR
    assert result["data"] == {"cause": "demo_planning_source_changed"}
    assert result["guard"] == "passed"
    assert empty_cohort == [True]
    assert not list((run.workspace / "tables").iterdir())
