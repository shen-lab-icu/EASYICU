"""U36 failing-first tests: host-carried requirement list invariant across plan revisions.

Verifies with purely synthetic questions, variables, and plans (no benchmark names):
(a) A revised plan that omits a previously attested or covered requirement while
    keeping its citing steps unchanged (same step ids, inputs, method, outputs)
    carries the requirement forward, re-judges it with the unchanged judge on the
    revised plan, stamps ``carried_forward_by_host: True``, preserves claim honesty
    (attested stays ``verified_by_host: False``), and leaves the plan approvable.
(b) A revised plan that omits a previously attested or covered requirement AND
    removes a citing step, changes its inputs/method/outputs, or fails re-judgment
    by the unchanged judge refuses carry-forward and produces a real ``not_covered``
    approval stop with located feedback.
(c) A revised plan that re-emits everything behaves identically to before (neither
    ``carried_forward_by_host`` nor ``restored_by_host``), while the repair/revision
    prompt contract explicitly instructs preserving the full ``question_requirements``
    list verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyicu.research_agent.agents.family_spec_planner import (
    FAMILY_SPEC_GUIDE,
    family_spec_user_prompt,
)
from easyicu.research_agent.orchestration.progressive_planning import (
    question_requirement_outcome,
)
from easyicu.research_agent.orchestration.workflow import (
    human_review_requests_for_plan,
    planning_repair_prompt,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning.family_spec.contract import FamilySpecRequest
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanCompileError,
)
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QuestionRequirement,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    VariableRole,
)

NOT_COVERED = "question_requirement_not_covered"
APPROVAL_REQUIRED = "operator_plan_approval_required"


def _synthetic_context(question: str) -> ResearchContext:
    return ResearchContext(
        research_question=question,
        primary_exposure="marker_alpha",
        target_outcome="event_beta",
        cohort=CohortDescriptor(
            cohort_name="synthetic_cohort",
            database="synthetic",
            n_stays=120,
            id_columns=["stay_id"],
            outcome_columns=["event_beta"],
        ),
        variables=[
            ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
            ConceptDescriptor(name="marker_alpha", role=VariableRole.LAB, dtype="int64"),
            ConceptDescriptor(name="event_beta", role=VariableRole.OUTCOME, dtype="int64"),
            ConceptDescriptor(name="ward_band", role=VariableRole.DEMOGRAPHIC, dtype="category"),
        ],
    )


def _dist_step(
    *,
    step_id: str = "exposure_distribution",
    inputs: list[str] | None = None,
    method: str = "descriptive",
    expected_outputs: list[str] | None = None,
) -> AnalysisStep:
    return AnalysisStep(
        step_id=step_id,
        planned_analysis_role="primary",
        intent="Describe synthetic marker_alpha prevalence and event_beta proportion.",
        inputs=inputs if inputs is not None else ["marker_alpha", "event_beta", "artifact:analysis_cohort"],
        expected_outputs=expected_outputs if expected_outputs is not None else ["table:exposure_distribution"],
        method=method,
        scientific_action_id="descriptive.descriptive_summary",
    )


def _cohort_step(*, intent: str = "Account for cohort rows.") -> AnalysisStep:
    return AnalysisStep(
        step_id="cohort_accounting",
        planned_analysis_role="auxiliary",
        intent=intent,
        inputs=["stay_id", "marker_alpha", "event_beta"],
        expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
        method="cohort_definition_and_attrition",
    )


def _subgroup_step() -> AnalysisStep:
    return AnalysisStep(
        step_id="ward_subgroup",
        planned_analysis_role="secondary",
        intent="Stratify event_beta by ward_band.",
        inputs=["ward_band", "marker_alpha", "event_beta", "artifact:analysis_cohort"],
        expected_outputs=["table:ward_subgroup"],
        method="subgroup_analysis",
        scientific_action_id="association.effect_modification",
    )


def _figure_step(*, with_panel: bool = True) -> AnalysisStep:
    return AnalysisStep(
        step_id="summary_plot",
        planned_analysis_role="auxiliary",
        intent="Render summary figure.",
        inputs=["table:exposure_distribution"],
        expected_outputs=["figure:summary_plot"],
        method="visualization",
        figure_panels=(
            [
                {
                    "panel_id": "summary_panel",
                    "figure_output": "figure:summary_plot",
                    "article_role": "primary_estimand",
                    "chart_type": "forest",
                    "source_products": ["table:exposure_distribution"],
                }
            ]
            if with_panel
            else []
        ),
    )


def _req(
    req_id: str,
    quote: str,
    *,
    kind: str = "analysis",
    concepts: list[str] | None = None,
    deliverable_kinds: list[str] | None = None,
) -> QuestionRequirement:
    return QuestionRequirement(
        id=req_id,
        kind=kind,  # type: ignore[arg-type]
        quote=quote,
        concepts=list(concepts or ()),
        coverage="plan",
        deliverable_kinds=list(deliverable_kinds or ()),
    )


def _run_draft(
    run_dir: Path,
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
    requirements: list[QuestionRequirement],
    family_template: bool = True,
) -> tuple[Any, ...]:
    run_dir.mkdir(parents=True, exist_ok=True)
    findings = question_requirement_outcome(
        context=context,
        plan=plan,
        facts=SimpleNamespace(
            family_template=family_template,
            question_requirements=requirements,
        ),
        run_dir=run_dir,
    )
    return human_review_requests_for_plan(
        findings=findings,
        plan=plan,
        evidence=SimpleNamespace(root=run_dir, records=lambda: ()),
        require_plan_review=True,
        question=context.research_question,
    )


def _classify(error: Exception) -> dict[str, Any]:
    if isinstance(error, ProgressivePlanCompileError):
        return dict(error.easyicu_safe_diagnostic)
    return {}


def _is_approvable(requests: tuple[Any, ...]) -> bool:
    reasons = [req.payload.get("reason") for req in requests]
    return APPROVAL_REQUIRED in reasons and all(
        req.payload.get("approval_allowed") is not False for req in requests
    )


def test_omitted_attested_requirement_with_unchanged_steps_carries_forward_after_revision_retry(
    tmp_path: Path,
) -> None:
    """(a) Approvable draft triggers non-requirement revision; revised draft omits r1 but keeps its step."""

    q1 = "Assess the proportion of marker_alpha in the synthetic cohort"
    q2 = "Compare event_beta between marker_alpha groups"
    question = f"{q1} and {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, concepts=["marker_alpha"])
    r2 = _req("r2", q2, concepts=["marker_alpha", "event_beta"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(intent="Draft 1 cohort accounting."), _dist_step()],
    )
    # Revision modifies cohort_accounting (e.g. repeated-stay rule) but leaves exposure_distribution identical.
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[
            _cohort_step(intent="Draft 2 cohort accounting with repeated-stay clustering declared."),
            _dist_step(),
        ],
    )

    attempt = 0
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        planning_repair_prompt()
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            requests = _run_draft(run_dir, context=context, plan=draft1_plan, requirements=[r1, r2])
            assert _is_approvable(requests)
            raise ProgressivePlanCompileError(
                "progressive_repeated_stay_dedup_undeclared",
                "Declare repeated-stay handling on cohort_accounting.",
                path="steps[0]",
            )
        # Revised draft omits r1, renumbering r2 as r1.
        r2_renumbered = _req("r1", q2, concepts=["marker_alpha", "event_beta"])
        return _run_draft(run_dir, context=context, plan=draft2_plan, requirements=[r2_renumbered])

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert receipt is None
    assert _is_approvable(requests)
    assert all(req.payload.get("reason") != NOT_COVERED for req in requests)

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    assert set(by_quote) == {q1, q2}
    # Distinct ids even though draft 2 renumbered r2 -> r1.
    ids = [row["id"] for row in review["judged"]]
    assert len(ids) == len(set(ids)) == 2

    carried = by_quote[q1]
    assert carried["disposition"] == "attested"
    assert carried["verified_by_host"] is False
    assert carried["carried_forward_by_host"] is True
    assert "restored_by_host" not in carried
    assert carried["reading_step_ids"] == ["exposure_distribution"]

    emitted = by_quote[q2]
    assert emitted["disposition"] == "attested"
    assert "carried_forward_by_host" not in emitted
    assert "restored_by_host" not in emitted


def test_omitted_attested_requirement_carries_forward_during_sibling_requirement_repair(
    tmp_path: Path,
) -> None:
    """(a2) Draft 1 has r1 attested + r2 not_covered; Draft 2 fixes r2 and omits r1 with unchanged step."""

    q1 = "Assess the proportion of marker_alpha in the synthetic cohort"
    q2 = "Stratify event_beta by ward_band"
    question = f"{q1} and {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, concepts=["marker_alpha"])
    r2 = _req("r2", q2, kind="subgroup", concepts=["ward_band"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step()],
    )
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step(), _subgroup_step()],
    )

    attempt = 0
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        planning_repair_prompt()
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            return _run_draft(
                run_dir, context=context, plan=draft1_plan, requirements=[r1, r2], family_template=False,
            )
        return _run_draft(
            run_dir, context=context, plan=draft2_plan, requirements=[r2], family_template=False,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert attempt == 2
    assert receipt is None
    assert _is_approvable(requests)

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    assert by_quote[q2]["disposition"] == "covered"
    assert by_quote[q1]["disposition"] == "attested"
    assert by_quote[q1]["verified_by_host"] is False
    assert by_quote[q1]["carried_forward_by_host"] is True
    assert by_quote[q1]["reading_step_ids"] == ["exposure_distribution", "ward_subgroup"]


def test_omitted_covered_deliverable_requirement_with_unchanged_owner_carries_forward(
    tmp_path: Path,
) -> None:
    """(a3) Host-verified covered requirement omitted with unchanged deliverable owner stays covered."""

    q1 = "Include the figures of the estimates"
    q2 = "Stratify event_beta by ward_band"
    question = f"{q1}. {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, kind="delivery", deliverable_kinds=["figures"])
    r2 = _req("r2", q2, kind="subgroup", concepts=["ward_band"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step(), _figure_step(with_panel=True)],
    )
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step(), _figure_step(with_panel=True), _subgroup_step()],
    )

    attempt = 0
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        planning_repair_prompt()
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            return _run_draft(
                run_dir, context=context, plan=draft1_plan, requirements=[r1, r2], family_template=False,
            )
        return _run_draft(
            run_dir, context=context, plan=draft2_plan, requirements=[r2], family_template=False,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert attempt == 2
    assert receipt is None
    assert _is_approvable(requests)

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    carried = by_quote[q1]
    assert carried["disposition"] == "covered"
    assert carried["verified_by_host"] is True
    assert carried["carried_forward_by_host"] is True
    assert "restored_by_host" not in carried
    assert carried["delivery"]["owner_step_ids_by_kind"] == {"figures": ["summary_plot"]}


def test_omitted_attested_requirement_when_citing_step_removed_stops_approval(
    tmp_path: Path,
) -> None:
    """(b) Revised plan omits r1 AND removes its citing step -> real not_covered stop with feedback."""

    q1 = "Assess the proportion of marker_alpha in the synthetic cohort"
    q2 = "Stratify event_beta by ward_band"
    question = f"{q1} and {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, concepts=["marker_alpha"])
    r2 = _req("r2", q2, kind="subgroup", concepts=["ward_band"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step()],
    )
    # Revised plan removes exposure_distribution completely!
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _subgroup_step()],
    )

    attempt = 0
    prompts: list[str] = []
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        prompts.append(planning_repair_prompt())
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            return _run_draft(
                run_dir, context=context, plan=draft1_plan, requirements=[r1, r2], family_template=False,
            )
        return _run_draft(
            run_dir, context=context, plan=draft2_plan, requirements=[r2], family_template=False,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert receipt is not None
    assert not _is_approvable(requests)
    assert any(
        req.payload.get("reason") == NOT_COVERED
        and req.payload.get("approval_allowed") is False
        and req.payload.get("restored_by_host") is True
        for req in requests
    )
    assert any("exposure_distribution" in prompt and q1 in prompt for prompt in prompts[1:])

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    restored = by_quote[q1]
    assert restored["disposition"] == "not_covered"
    assert restored["reason_code"] == NOT_COVERED
    assert restored["restored_by_host"] is True
    assert "carried_forward_by_host" not in restored


@pytest.mark.parametrize("mutation", ["inputs", "method", "expected_outputs"])
def test_omitted_attested_requirement_when_citing_step_mutated_stops_approval(
    tmp_path: Path,
    mutation: str,
) -> None:
    """(b2) Changing a citing step's inputs, method, or expected_outputs blocks carry-forward."""

    q1 = "Assess the proportion of marker_alpha in the synthetic cohort"
    q2 = "Stratify event_beta by ward_band"
    question = f"{q1} and {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, concepts=["marker_alpha"])
    r2 = _req("r2", q2, kind="subgroup", concepts=["ward_band"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step()],
    )
    mutated_kwargs: dict[str, Any] = {}
    if mutation == "inputs":
        mutated_kwargs["inputs"] = ["event_beta", "ward_band", "artifact:analysis_cohort"]
    elif mutation == "method":
        mutated_kwargs["method"] = "logistic_regression"
    elif mutation == "expected_outputs":
        mutated_kwargs["expected_outputs"] = ["table:renamed_output"]

    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step(**mutated_kwargs), _subgroup_step()],
    )

    attempt = 0
    prompts: list[str] = []
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        prompts.append(planning_repair_prompt())
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            return _run_draft(
                run_dir, context=context, plan=draft1_plan, requirements=[r1, r2], family_template=False,
            )
        return _run_draft(
            run_dir, context=context, plan=draft2_plan, requirements=[r2], family_template=False,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert receipt is not None
    assert not _is_approvable(requests)
    assert any(
        req.payload.get("reason") == NOT_COVERED
        and req.payload.get("approval_allowed") is False
        and req.payload.get("restored_by_host") is True
        for req in requests
    )
    assert any("exposure_distribution" in prompt and q1 in prompt for prompt in prompts[1:])

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    restored = by_quote[q1]
    assert restored["disposition"] == "not_covered"
    assert restored["reason_code"] == NOT_COVERED
    assert restored["restored_by_host"] is True
    assert "carried_forward_by_host" not in restored


def test_omitted_covered_requirement_failing_rejudgment_stops_approval(tmp_path: Path) -> None:
    """(b3) Same step id/inputs/method/outputs but broken typed contract fails unchanged judge -> stop."""

    q1 = "Report included and excluded counts for marker_alpha"
    q2 = "Stratify event_beta by ward_band"
    question = f"{q1}. {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, kind="cohort_accounting", concepts=["marker_alpha"])
    r2 = _req("r2", q2, kind="subgroup", concepts=["ward_band"])

    typed_cohort = AnalysisStep.model_validate(
        {
            **_cohort_step().model_dump(),
            "cohort_definition_spec": {
                "schema_version": "easyicu.cohort_definition/1",
                "analysis_set": "bound_universe",
                "identity_column": "stay_id",
                "eligibility_criteria": [],
            },
        }
    )
    untyped_cohort = _cohort_step()  # Same step_id, inputs, method, outputs, but cohort_definition_spec=None!

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[typed_cohort, _dist_step()],
    )
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[untyped_cohort, _dist_step(), _subgroup_step()],
    )

    attempt = 0
    prompts: list[str] = []
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        prompts.append(planning_repair_prompt())
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            return _run_draft(
                run_dir, context=context, plan=draft1_plan, requirements=[r1, r2], family_template=False,
            )
        return _run_draft(
            run_dir, context=context, plan=draft2_plan, requirements=[r2], family_template=False,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert receipt is not None
    assert not _is_approvable(requests)
    assert any(
        req.payload.get("reason") == NOT_COVERED
        and req.payload.get("approval_allowed") is False
        and req.payload.get("restored_by_host") is True
        for req in requests
    )
    assert any("re-judgment" in prompt.lower() for prompt in prompts[1:])

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    restored = by_quote[q1]
    assert restored["disposition"] == "not_covered"
    assert restored["reason_code"] == NOT_COVERED
    assert restored["restored_by_host"] is True
    assert "carried_forward_by_host" not in restored


def test_reemitting_all_requirements_keeps_unchanged_behavior_and_repair_prompt_states_full_list(
    tmp_path: Path,
) -> None:
    """(c) Re-emitting all requirements leaves no host carry/restore flags; repair prompt preserves full list."""

    q1 = "Assess the proportion of marker_alpha in the synthetic cohort"
    q2 = "Stratify event_beta by ward_band"
    question = f"{q1} and {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, concepts=["marker_alpha"])
    r2 = _req("r2", q2, kind="subgroup", concepts=["ward_band"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step()],
    )
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(), _dist_step(), _subgroup_step()],
    )

    attempt = 0
    prompts: list[str] = []
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        prompts.append(planning_repair_prompt())
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            return _run_draft(
                run_dir, context=context, plan=draft1_plan, requirements=[r1, r2], family_template=False,
            )
        return _run_draft(
            run_dir, context=context, plan=draft2_plan, requirements=[r1, r2], family_template=False,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert receipt is None
    assert _is_approvable(requests)
    assert len(prompts) == 2
    assert "full question_requirements list" in prompts[1]

    review = json.loads((draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))
    assert len(review["judged"]) == 2
    for row in review["judged"]:
        assert "carried_forward_by_host" not in row
        assert "restored_by_host" not in row


def test_omitting_entire_requirement_list_carries_forward_unchanged_attested_rows(
    tmp_path: Path,
) -> None:
    """Draft 2 returning question_requirements=[] still carries forward unchanged attested rows."""

    q1 = "Assess the proportion of marker_alpha in the synthetic cohort"
    q2 = "Compare event_beta between marker_alpha groups"
    question = f"{q1} and {q2}."
    context = _synthetic_context(question)

    r1 = _req("r1", q1, concepts=["marker_alpha"])
    r2 = _req("r2", q2, concepts=["marker_alpha", "event_beta"])

    draft1_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(intent="Draft 1 cohort."), _dist_step()],
    )
    draft2_plan = AnalysisPlan(
        research_question=question,
        steps=[_cohort_step(intent="Draft 2 cohort with repeated-stay rule."), _dist_step()],
    )

    attempt = 0
    draft_dirs: list[Path] = []

    def run():
        nonlocal attempt
        attempt += 1
        planning_repair_prompt()
        run_dir = tmp_path / f"draft_{attempt}"
        draft_dirs.append(run_dir)
        if attempt == 1:
            _run_draft(run_dir, context=context, plan=draft1_plan, requirements=[r1, r2])
            raise ProgressivePlanCompileError(
                "progressive_repeated_stay_dedup_undeclared",
                "Declare repeated-stay handling on cohort_accounting.",
                path="steps[0]",
            )
        return _run_draft(run_dir, context=context, plan=draft2_plan, requirements=[])

    requests, receipt = run_plan_with_repairs(run, check_failure=_classify, notify=lambda _n: None)

    assert receipt is None
    assert _is_approvable(requests)

    review_path = draft_dirs[-1] / QUESTION_REQUIREMENTS_REVIEW_FILENAME
    assert review_path.is_file()
    review = json.loads(review_path.read_text(encoding="utf-8"))
    by_quote = {row["quote"]: row for row in review["judged"]}
    assert set(by_quote) == {q1, q2}
    for quote in (q1, q2):
        assert by_quote[quote]["disposition"] == "attested"
        assert by_quote[quote]["verified_by_host"] is False
        assert by_quote[quote]["carried_forward_by_host"] is True
        assert "restored_by_host" not in by_quote[quote]


def test_agent_plan_revision_prompt_contract_preserves_full_question_requirements_list() -> None:
    """Agents revision prompt contract explicitly states preserving full question_requirements list."""

    request = FamilySpecRequest(
        family_id="descriptive_exposure_outcome",
        analysis_type="descriptive_epidemiology",
        research_question="Assess marker_alpha proportion and compare event_beta.",
        cohort_name="synthetic_cohort",
        cohort_selection_mode="all_input_rows",
        identity_column="stay_id",
        primary_exposure="marker_alpha",
        exposure_levels=["0", "1"],
        reference_level_index=0,
        primary_contrast_level_index=1,
        exposure_is_ordered=False,
        outcome="event_beta",
        outcome_levels=["0", "1"],
        event_level_index=1,
        adjustment_selection="exact",
        variable_roster=["stay_id", "marker_alpha", "event_beta"],
    )
    revision_contract = (
        "DIGEST-BOUND PLAN REVISION CONTRACT (host-derived):\n"
        "- fix these plan-owned findings with executable typed steps:\n"
        "  - REPEATED_STAY_DEDUP_UNDECLARED: Declare repeated-stay handling."
    )
    user_prompt = family_spec_user_prompt(
        request,
        variable_descriptions={"marker_alpha": "Synthetic exposure", "event_beta": "Synthetic outcome"},
        planning_contract_context=revision_contract,
    )

    assert "question_requirements" in FAMILY_SPEC_GUIDE
    assert "full question_requirements list" in FAMILY_SPEC_GUIDE
    assert "full question_requirements list" in user_prompt
