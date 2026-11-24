"""Exercise bounded Web candidate repair and verified literature reuse."""

import json
from datetime import datetime, timezone

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.plan_review import HumanReviewRequest
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.orchestration.workflow import (
    HumanReviewPending,
    check_plan_requirements_for_repair,
    planning_repair_prompt,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning import preplan_literature as literature
from easyicu.research_agent.planning.progressive_contract import ProgressivePlanCompileError
from easyicu.research_agent.planning.question_requirements import QUESTION_REQUIREMENTS_REVIEW_FILENAME
from easyicu.research_agent.schema import CohortDescriptor, ResearchContext
from easyicu.webserver import agent_pipeline_runs


def test_web_repair_preserves_a_third_draft_when_coverage_changes(tmp_path, monkeypatch):
    from easyicu.research_agent import ResearchAgentPipeline
    from easyicu.research_agent.acquisition.catalog import build_database_capability_catalog
    from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
    from easyicu.webserver import provider_adapter
    from tests.webserver.copilot.research_workflow_fixtures import _write_pipeline_export

    question = "Describe missingness and report counts by documentation status."
    export = _write_pipeline_export(tmp_path / "export")
    study = {
        "id": "study-synthetic-repair-cap",
        "revision": 1,
        "question": question,
        "outcome": "In-hospital death",
        "execution_concepts": {"outcome": "death"},
        "data_source": {"path": str(export), "database": "miiv"},
    }
    client = ScriptedMockLLMClient([json.dumps({
        "selected_concepts": ["age", "death"],
        "inclusion_exclusion": [],
        "rationale": "Describe missingness in the study.",
    })])
    monkeypatch.setattr(provider_adapter, "build_research_agent_provider_client",
                        lambda *a, **kw: (client, {"provider": "mock", "model": "synthetic-cap"}))
    monkeypatch.setattr(agent_pipeline_runs, "_metadata_only_planning_catalog",
                        lambda *, database, **kw: build_database_capability_catalog(database))
    notices, attempts, projections = [], [], []

    class CandidatePipeline:
        def run(self, **arguments):
            assert arguments["question"] == question
            attempts.append(planning_repair_prompt())
            attempt = len(attempts)
            run_dir = tmp_path / f"candidate_{attempt}"
            run_dir.mkdir()
            reason = "question_requirement_not_covered"
            requests = (HumanReviewRequest.create(
                kind="scientific_stop", summary="Review the remaining coverage gap.",
                authority_sha256="a" * 64, payload={"reason": reason, "approval_allowed": False},
            ),)
            rows = [{
                "id": "r1", "quote": question, "disposition": "not_covered",
                "verified_by_host": True, "clauses": [
                    {"quote": clause, "disposition": "not_covered"}
                    for clause in ("Describe missingness", "report counts", "compare storage groups")[attempt - 1:]
                ],
            }]
            (run_dir / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(json.dumps({"judged": rows}))
            check_plan_requirements_for_repair(run_dir, requests)
            return HumanReviewPending(
                run_id=f"run_synthetic_candidate_{attempt}", thread_id="thread_synthetic_cap",
                run_dir=str(run_dir), requests=requests,
            )

    class Job:
        id = "job-synthetic-repair-cap"
        cancel_requested = False

        def emit(self, event):
            if event.get("retry_phase") == "rejected":
                notices.append(event["current"])

    def project(**kwargs):
        projections.append(kwargs)
        return {"pending": True}

    monkeypatch.setattr(ResearchAgentPipeline, "from_config", lambda *_a, **_kw: CandidatePipeline())
    monkeypatch.setattr(agent_pipeline_runs, "_write_projection", project)
    runner = agent_pipeline_runs.make_research_pipeline_run_runner(
        export_path=str(export), study_context=study, project_root=str(tmp_path / "projects"),
        provider={"provider": "openai", "external": True},
        provider_environment={"OPENAI_API_KEY": "synthetic-key"}, credential_source="pi_verified",
        budget_mode="planner_canary",
    )
    assert runner(Job()) == {"pending": True}
    assert len(attempts) == 3
    assert notices == [1, 2]
    [projection] = projections
    assert projection["plan_repair"] == {"repairs": 2, "limit": 2, "outcome": "budget_exhausted"}
    [request] = projection["pending"].requests
    assert request.payload["approval_allowed"] is False
    assert request.payload["reason"] == "question_requirement_not_covered"


def test_authority_drift_reaches_the_original_stop_without_regeneration():
    finding = ProgressivePlanCompileError(
        "progressive_outline_repair_authority_changed", "The sealed request changed.",
        path="planner_request",
    )
    notices = []

    def run():
        planning_repair_prompt()
        raise finding

    with pytest.raises(ProgressivePlanCompileError) as stopped:
        run_plan_with_repairs(run, check_failure=agent_pipeline_runs._repairable_plan_check, notify=notices.append)
    assert stopped.value is finding
    assert notices == []


def _prepare(run_dir, context, *, tavily_retmax=5):
    evidence = EvidenceStore(run_dir)
    bundle = literature.prepare_preplan_literature(
        context=context, run_dir=run_dir, evidence=evidence,
        enable_pubmed=False, pubmed_email=None, pubmed_api_key=None,
        enable_tavily=False, tavily_api_key=None, tavily_retmax=tavily_retmax,
        tavily_include_domains=(),
    )
    assert literature.load_registered_preplan_literature(
        context=context, run_dir=run_dir, evidence=evidence,
    ) == bundle
    return bundle, evidence


def test_repair_cache_reuses_identical_inputs_and_rebuilds_changed_inputs(tmp_path, monkeypatch):
    builds = []

    def build(context, **settings):
        builds.append((context.research_question, settings["tavily_retmax"]))
        return LiteratureBundle(research_question=context.research_question, citations=[])

    monkeypatch.setattr(literature, "build_preplan_literature_bundle", build)
    context = ResearchContext(
        research_question="Describe observations by shift.",
        cohort=CohortDescriptor(cohort_name="Synthetic observations", database="synthetic", n_stays=0),
        variables=[],
    )
    first_failure = ProgressivePlanCompileError("progressive_unknown_variable", "Synthetic failure")
    attempts = []

    def run():
        planning_repair_prompt()
        attempts.append(None)
        if len(attempts) == 1:
            _prepare(tmp_path / "first", context)
            raise first_failure
        relocated = context.model_copy(update={
            "created_at": datetime(2020, 1, 2, tzinfo=timezone.utc),
            "cohort_parquet": str(tmp_path / "localized.parquet"),
        })
        _prepare(tmp_path / "retry", relocated)
        assert len(builds) == 1
        _prepare(tmp_path / "changed_context", relocated.model_copy(update={"notes": "Different study input"}))
        assert len(builds) == 2
        _prepare(tmp_path / "changed_settings", relocated, tavily_retmax=6)
        assert len(builds) == 3

    run_plan_with_repairs(
        run, check_failure=lambda err: getattr(err, "easyicu_safe_diagnostic", {}), notify=lambda _: None,
    )
    _prepare(tmp_path / "new_job", context)
    assert len(builds) == 4


def test_repair_cache_rejects_changed_registered_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(literature, "build_preplan_literature_bundle", lambda context, **settings:
                        LiteratureBundle(research_question=context.research_question, citations=[]))
    context = ResearchContext(
        research_question="Describe observation availability.",
        cohort=CohortDescriptor(cohort_name="Synthetic observations", database="synthetic", n_stays=0),
        variables=[],
    )
    attempts = []

    def run():
        planning_repair_prompt()
        attempts.append(None)
        if len(attempts) == 1:
            _, evidence = _prepare(tmp_path / "first", context)
            record = evidence.get("preplan_literature_bundle")
            registered = evidence.dir / record.relative_path.removeprefix("evidence/")
            registered.write_text("{}")
            raise ProgressivePlanCompileError("progressive_unknown_variable", "Synthetic failure")
        _prepare(tmp_path / "retry", context)

    with pytest.raises(ValueError, match="digest-verified evidence"):
        run_plan_with_repairs(
            run, check_failure=lambda err: getattr(err, "easyicu_safe_diagnostic", {}), notify=lambda _: None,
        )
