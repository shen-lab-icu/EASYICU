"""The same omitted clause shares one host judgment across repair routes."""

import inspect
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.orchestration import scientific_plan_review_gate as gate, workflow
from easyicu.research_agent.planning import literature_source_integrity as literature_sources
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


def test_failed_carry_forward_reuses_the_current_host_judgment(tmp_path, monkeypatch):
    question = "How was the synthetic recording described?"
    plan = AnalysisPlan(
        research_question=question, steps=[AnalysisStep(step_id="describe", intent="Describe the recording.")],
    )
    candidate = workflow._CarriedRequirement(
        prior_disposition="covered", citing_step_hashes=tuple(workflow._plan_step_hashes(plan).items()),
        stated={"id": "r1", "quote": question}, judged_row={}, planning_context={},
    )
    prior = workflow._ObservedRequirement.from_feedback(
        {"requirement_id": "r1", "quote": question}, verified=True, carry_candidate=candidate,
    )
    state = workflow._Repair(
        limit=0, observed=[{workflow._requirement_key(prior.feedback): [prior]}], planner_started=True,
    )
    context = workflow._ACTIVE_REPAIR.set(state)
    judgments = []

    def judge(*_args, **_kwargs):
        judgments.append(True)
        return {"disposition": "not_covered", "reason_code": "fixture"}, {}, None

    monkeypatch.setattr(workflow, "_rejudge_omitted_requirement", judge)
    monkeypatch.setattr(workflow, "_restore_omitted_rows", lambda *_args: None)
    try:
        remaining = workflow.check_plan_requirements_for_repair(tmp_path, (), plan=plan, question=question)
    finally:
        workflow._ACTIVE_REPAIR.reset(context)
    assert remaining
    assert len(judgments) == 1


def test_plan_and_approval_project_one_literature_source_audit(tmp_path, monkeypatch):
    question = "How was the synthetic recording described?"
    context = ResearchContext(
        research_question=question, cohort={"cohort_name": "Synthetic", "database": "fixture", "n_stays": 100},
        variables=[],
    )
    plan = AnalysisPlan(
        research_question=question, steps=[AnalysisStep(step_id="describe", intent="Describe the recording.")],
    )
    reads = []

    def inspect_sources(*_args, **kwargs):
        scoped = kwargs.get("database") == "fixture"
        reads.append(scoped)
        return (literature_sources.SourceIntegrityIssue(
            "synthetic_reference", "source_resource_database_mismatch" if scoped
            else "registered_dataset_version_not_assessed", "error" if scoped else "warning",
        ),)

    monkeypatch.setattr(literature_sources, "inspect_plan_literature_sources", inspect_sources)
    monkeypatch.setattr(gate, "inspect_plan_literature_sources", inspect_sources)
    config = SimpleNamespace(require_literature_design_authority=False, require_literature_retrieval_evidence=False)
    findings = []
    validation = {}
    if "literature_validation" in inspect.signature(gate.prepare_scientific_plan_review_gate).parameters:
        validation["literature_validation"] = (config, findings)
    else:
        gate.append_required_literature_findings(config, findings, plan, None)
    approved = gate.prepare_scientific_plan_review_gate(
        context=context, plan=plan, literature=None, figure_strategy=None,
        run_dir=tmp_path, evidence=EvidenceStore(tmp_path), model_retention=None, **validation,
    )
    assert ("literature_source_integrity", "warning") in {(item.validator, item.severity) for item in findings}
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in {item.code for item in approved.review.findings}
    assert reads == [True]
