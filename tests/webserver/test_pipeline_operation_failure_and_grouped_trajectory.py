"""The Web pipeline keeps bounded failure coordinates and grouped long inputs."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.research_agent import icu_rules
from easyicu.research_agent.acquisition import foundation
from easyicu.research_agent.execution import phase
from easyicu.research_agent.orchestration import services
from easyicu.webserver import agent_pipeline_runs as web
from easyicu.webserver import trajectory_runtime_projection as trajectory
from easyicu.webserver.execution_failure import call_with_failure_location
from easyicu.webserver.jobs import Job
from easyicu.webserver.research_pipeline_run_errors import ResearchPipelineRunError
from easyicu.webserver.research_pipeline_run_preparation import (
    PreparedLaunchAuthority,
    PreparedLaunchExecution,
    PreparedResearchPipelineRun,
    PreparedScientificLaunch,
)


_GENERIC_CODE = "research_pipeline_execution_failed"


def _receipt(run_dir, exc):
    relative = web._record_pipeline_failure(
        wrapper_dir=run_dir, study={"id": "synthetic"}, provider={}, exc=exc,
        code=_GENERIC_CODE, execution_retry_id=None,
    )
    return json.loads((run_dir / relative).read_text())


def test_pipeline_operation_projection_uses_the_deepest_raised_cause(tmp_path):
    marker = tmp_path / "first_observed_source_flow.json"
    marker.write_text("{}")

    def bind_inputs(*, progress_callback):
        progress_callback({"phase": "runtime", "step_id": "bind_feature_grid"})
        try:
            services.refuse_model_access_to_local_source_flow(tmp_path)
        except RuntimeError as cause:
            # This explicit lower-layer cause has a traceback. The context of
            # that exception is only an unraised placeholder from a library.
            cause.__context__ = ValueError("synthetic hidden value")
            raise TypeError("synthetic wrapper") from cause

    with pytest.raises(TypeError) as caught:
        call_with_failure_location(bind_inputs, runner_kind="host")

    projected = web._safe_pipeline_typed_failure(caught.value)
    recorded = _receipt(tmp_path, caught.value)["typed_failure"]
    expected_location = caught.value.__cause__.__traceback__.tb_next.tb_lineno
    assert projected == recorded
    assert recorded["reason_code"] == "pipeline_operation_raised"
    assert recorded["phase"] == "runtime"
    assert recorded["step_id"] == "bind_feature_grid"
    assert recorded["exception_type"] == "RuntimeError"
    assert recorded["raised_at"]["easyicu"] == f"{services.__name__}:{expected_location}"


def test_untrusted_traceback_metadata_stays_out_of_the_failure_receipt(tmp_path):
    secret = "SYNTHETIC_PRIVATE_TOKEN"
    generated = {"__name__": f"untrusted..{secret}"}
    exec(compile(
        f"def {secret}():\n    raise ValueError({secret!r})\n",
        f"/private/generated/{secret}.py", "exec",
    ), generated)

    def run_generated(*, progress_callback):
        progress_callback({"phase": "runtime", "step_id": "/private/synthetic"})
        generated[secret]()

    with pytest.raises(ValueError) as caught:
        call_with_failure_location(run_generated, runner_kind="host")
    caught.value.easyicu_safe_diagnostic = {
        "owner": "easyicu.execution.pipeline_v1", "reason_code": "pipeline_operation_raised",
        "step_id": secret, "exception_type": secret, "raised_at": {"easyicu": secret},
        "artifact": "/private/generated/tool.py",
    }

    receipt = _receipt(tmp_path, caught.value)
    assert secret not in json.dumps(receipt)
    assert "/private/" not in json.dumps(receipt)
    typed = receipt["typed_failure"]
    assert typed["reason_code"] == "pipeline_operation_raised"
    assert typed["step_id"] == "unknown"
    assert typed["exception_type"] == "ValueError"
    assert typed["raised_at"]["easyicu"].startswith("easyicu.webserver.execution_failure:")

    forged = type(secret, (RuntimeError,), {"__module__": f"easyicu.{secret}"})(secret)
    forged.__cause__ = caught.value
    review_relative = web._write_review_resume_failure_diagnostic(
        wrapper_dir=tmp_path, exc=forged,
        code="research_pipeline_approved_run_failed", review_resumable=False,
    )
    review_receipt = (tmp_path / review_relative).read_text()
    assert secret not in review_receipt
    assert json.loads(review_receipt)["typed_failure"] == typed


def test_execution_preflight_failure_is_attributed_before_any_step_starts(tmp_path):
    (tmp_path / "first_observed_source_flow.json").write_text("{}")
    with pytest.raises(RuntimeError) as caught:
        with web.track_failure_location(runner_kind="host") as progress:
            progress({"phase": "planning", "status": "complete"})
            phase.run_execute_phase(
                None, plan_result=None, cohort_path=tmp_path / "synthetic.parquet",
                trajectory_binding=None, run_dir=tmp_path, run_id="synthetic",
                skill_obj=None, notes=None,
                emit_progress=lambda stage, message, **extra: progress({"stage": stage, **extra}),
            )
    typed = _receipt(tmp_path, caught.value)["typed_failure"]
    assert typed["phase"] == "execute"
    assert typed["step_id"] == "unknown"
    assert typed["runner_kind"] == "host"
    assert typed["reason_code"] == "pipeline_operation_raised"
    assert typed["raised_at"]["easyicu"].startswith(f"{services.__name__}:")


def test_signed_grouped_trajectory_launch_carries_the_long_panel(tmp_path, monkeypatch):
    concepts = ("synthetic_signal", "synthetic_grade")
    design = {
        "analysis_family": "trajectory_clustering", "analysis_unit": "icu_stay",
        "cluster_unit": "patient", "variance_estimator": "cluster_robust",
    }
    question = "Which synthetic trajectories recur across visits?"
    study = {
        "id": "synthetic", "question": question, "analysis_design": design,
        "trajectory_design": {"coordinate_concepts": concepts},
    }
    grouping = SimpleNamespace(output_identity_column="synthetic_visit_key")
    monkeypatch.setattr(trajectory, "unrecorded_trajectory_coordinates", lambda names: ())
    monkeypatch.setattr(
        icu_rules, "declared_ordinal_levels",
        lambda name: (0, 1, 2, 3, 4) if name == "synthetic_grade" else None,
    )
    export = str(tmp_path / "export")
    prepared = PreparedResearchPipelineRun(
        scientific=PreparedScientificLaunch(
            study=study, question=question, database="miiv", materialization_study=study,
            configured_primary_exposure=None, target=None, primary_exposure=None,
            covariates=(), covariate_selection="exact", sensitivity_specs=(),
            cohort_window=(0.0, 24.0), validated_analysis_design=design, patient_grouping=grouping,
            metadata_only_planning=False, metadata_planning_coordinates={}, execution_concepts={},
            planning_exposure_source=None, metadata_operationalized_columns=(),
            prepared_package_binding=None, foundation_profile={
                "outcome_concepts": (), "required_feature_concepts": concepts,
                "static_concepts": (), "allowed_modules": ("labs",), "require_outcome": False,
            },
        ),
        authority=PreparedLaunchAuthority({}, {}, "pi_verified", False, {}, None),
        execution=PreparedLaunchExecution(
            export, str(tmp_path / "runs"), "full_reviewed", None, None, None, "", "", "",
            runner_kind="host",
        ),
    )
    monkeypatch.setattr(web, "prepare_research_pipeline_run", lambda request: prepared)
    monkeypatch.setattr(web.provider_adapter, "build_research_agent_provider_client", lambda *a, **kw: (object(), {}))
    invoked = []

    def acquire(*, output_dir, stem, emit_trajectory, patient_grouping, **kwargs):
        invoked.append(emit_trajectory)
        assert patient_grouping is grouping
        output_dir.mkdir()
        universe = output_dir / f"{stem}.parquet"
        # This adapter substitutes a synthetic grouped acquisition for raw-data
        # access. The scientific projection below is the production owner.
        stay_keys = [f"p{i // 2}:s{i}" for i in range(20)]
        pd.DataFrame({grouping.output_identity_column: stay_keys}).to_parquet(universe)
        if emit_trajectory:
            panel = pd.DataFrame(
                [(key, hour, concept, 1.0, "direct_observed", 1, 1)
                 for key in stay_keys for hour in range(2, 72, 12) for concept in concepts],
                columns=["stay_id", "charttime", "concept", "value_num", "evidence_state",
                         "owner_observed", "owner_available"],
            )
            panel.to_parquet(output_dir / f"{stem}_trajectory.parquet")
            trajectory.trajectory_provenance_path(universe).write_text(json.dumps({
                "trajectory_concepts_materialized": concepts,
                "trajectory_window_hours": kwargs["trajectory_window"],
            }))
        dependence = web.run_patient_grouping.runtime_patient_dependence(grouping, design, study=study)
        projection = trajectory.compile_web_trajectory_runtime_projection(
            study=study, universe_path=universe, scientific_configuration_sha256="a" * 64,
            dependence=dependence,
        )
        assert projection.authority["dependence"] == dependence.model_dump(mode="json")
        assert projection.authority["model_family"] == "latent_class_mixed_mode"
        raise ResearchPipelineRunError("synthetic_checkpoint", "Fixture stopped after signed projection.")

    monkeypatch.setattr(foundation, "acquire_universe_for_question", acquire)
    launch = web.make_research_pipeline_run_runner(
        export_path=export, study_context=study, project_root=str(tmp_path / "runs"),
        provider={}, budget_mode="full_reviewed", no_automatic_retries=True,
    )
    with pytest.raises(ResearchPipelineRunError) as caught:
        launch(Job("synthetic", "agent-run"))
    assert invoked == [True]
    assert caught.value.code == "synthetic_checkpoint"
