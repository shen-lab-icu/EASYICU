"""Plan-approval finding classes: Class B non-blocking, Class A blocking, and duplicate-primary removal.

Synthetic cohorts, concepts, and literature only.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.bibliographic_metadata import (
    CitationRecord,
    LiteratureScreeningDecision,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_retention import PrimaryModelRetentionEvidence
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
    append_required_literature_findings,
    prepare_scientific_plan_review_gate,
)
from easyicu.research_agent.orchestration.workflow import human_review_requests_for_plan
from easyicu.research_agent.planning import scientific_review as sr
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.literature_design_authority import (
    LiteratureDesignEvidence,
    LiteratureDesignEvidenceCard,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.reporting import plan_review_limitations as prl
from easyicu.research_agent.reporting.manuscript_method_facts import (
    place_manuscript_method_facts,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.plan_review_limitations import (
    PLAN_REVIEW_LIMITATION_SENTENCES,
    audit_bound_plan_review_limitations,
    writer_plan_review_limitations,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    PlannedModelRequirement,
    ResearchContext,
    UserPreferences,
    VariableRole,
)

SYNTHETIC_VARS = ("synth_marker", "synth_event", "synth_cov_a", "synth_cov_b")


def _synthetic_context(
    *,
    confirmations: dict[str, bool] | None = None,
    unobserved_var: str | None = None,
    population_requirements: dict | None = None,
    minimum_icu_hours: float | None = None,
) -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="synth_marker",
            role=VariableRole.INTERVENTION,
            dtype="int64",
            description="Synthetic binary baseline marker.",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=160, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_event",
            role=VariableRole.OUTCOME,
            dtype="int64",
            description="Synthetic binary in-stay event outcome during hospital stay.",
            analysis_window="whole_hospital_stay",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=160, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_cov_a",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            description="Synthetic baseline continuous covariate.",
            observed_domain={"n_unique": 40, "min": 20.0, "max": 85.0},
            missingness=MissingnessProfile(
                n_total=160,
                n_missing=160 if unobserved_var == "synth_cov_a" else 0,
                fraction_missing=1.0 if unobserved_var == "synth_cov_a" else 0.0,
            ),
        ),
        ConceptDescriptor(
            name="synth_cov_b",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            description="Synthetic baseline binary covariate.",
            observed_domain={"n_unique": 2, "is_binary": False, "levels": ["G0", "G1"]},
            missingness=MissingnessProfile(n_total=160, n_missing=0, fraction_missing=0.0),
        ),
    ]
    cohort_constraint: dict = {"exclude_readmissions": True}
    constraints: dict = {
        "cohort": cohort_constraint,
        "confirmations": dict(confirmations or {"extraction_completed": True}),
    }
    if minimum_icu_hours is not None:
        cohort_constraint["min_icu_los_hours"] = minimum_icu_hours
        constraints["materialization_window"] = {
            "hours": 24,
            "anchor": "icu_admission",
            "role": "outer_observation_window",
        }
    provenance = {}
    if population_requirements is not None:
        provenance["plan_population_requirements"] = population_requirements

    return ResearchContext(
        research_question=(
            "Estimate the association between synth_marker and synth_event "
            "adjusted for synth_cov_a and synth_cov_b."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_u20_cohort",
            database="miiv",
            n_stays=160,
            n_patients=160,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["synth_event"],
            provenance=provenance,
        ),
        variables=variables,
        primary_exposure="synth_marker",
        target_outcome="synth_event",
        endpoint=EndpointSpec(
            name="synth_event",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            covariate_selection="exact",
            covariates=["synth_cov_a", "synth_cov_b"],
            covariate_rationales={
                "synth_cov_a": "Baseline severity covariate recorded at ICU admission.",
                "synth_cov_b": "Baseline demographic covariate fixed before ICU admission.",
            },
            covariate_temporal_roles={
                "synth_cov_a": "baseline_static",
                "synth_cov_b": "baseline_static",
            },
            data_constraints=json.dumps(constraints),
        ),
    )


def _synthetic_plan(
    *,
    robustness_specs: list[RobustnessSpec] | None = None,
    include_replay_step: bool = False,
    citation_keys: list[str] | None = None,
    extra_steps: list[AnalysisStep] | None = None,
    cohort: CohortDefinition | None = None,
) -> AnalysisPlan:
    specs = [] if robustness_specs is None else list(robustness_specs)
    steps: list[AnalysisStep] = [
        AnalysisStep(
            step_id="05_primary",
            planned_analysis_role="primary",
            intent="Estimate the prespecified adjusted association.",
            inputs=list(SYNTHETIC_VARS),
            expected_outputs=["table:adjusted_association_estimates"],
            method="adjusted_association_models",
            literature_citation_keys=list(citation_keys or []),
            model_requirements=[
                PlannedModelRequirement(
                    requirement_id="primary",
                    outcome="synth_event",
                    outcome_type="binary",
                    method_family="statsmodels_glm_binomial",
                    exposure_source="synth_marker",
                    analysis_role="primary",
                    analysis_set="source_aware",
                    covariates=["synth_cov_a", "synth_cov_b"],
                    model_terms=[
                        ModelTermSpec(
                            name="synth_marker",
                            role="exposure",
                            coding="binary",
                            levels=["0", "1"],
                            reference_level="0",
                            transform="treatment_contrast",
                        ),
                        ModelTermSpec(
                            name="synth_cov_a",
                            role="covariate",
                            coding="continuous",
                            transform="identity",
                        ),
                        ModelTermSpec(
                            name="synth_cov_b",
                            role="covariate",
                            coding="binary",
                            levels=["G0", "G1"],
                            reference_level="G0",
                            transform="treatment_contrast",
                        ),
                    ],
                )
            ],
        )
    ]
    if include_replay_step and specs:
        steps.append(
            AnalysisStep(
                step_id="06_robustness_replay",
                planned_analysis_role="sensitivity",
                intent="Replay locked robustness specifications.",
                inputs=["table:adjusted_association_estimates"],
                expected_outputs=["table:robustness_matrix"],
                method="robustness_sensitivity",
                sensitivity_spec_ids=[spec.spec_id for spec in specs],
                robustness_replay_spec={
                    "products": [
                        {"product_id": "robustness_matrix", "output": "robustness_matrix"}
                    ]
                },
            )
        )
    if extra_steps:
        steps.extend(extra_steps)
    return AnalysisPlan(
        research_question=(
            "Estimate the association between synth_marker and synth_event "
            "adjusted for synth_cov_a and synth_cov_b."
        ),
        analysis_type="association_study",
        cohort=cohort or CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier="article",
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synthetic_adjusted_association",
                    analysis_type="association_study",
                    estimand="Adjusted synth_marker contrast for synth_event.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Adjusted logistic regression",
                    required_variables=["synth_marker", "synth_event"],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic test study.",
                    figure_role="Primary adjusted effect plot.",
                    supports="Adjusted association.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic ICU stay.",
                        "Baseline synth_marker.",
                        "In-stay binary synth_event.",
                        "Logistic regression adjusted for synth_cov_a and synth_cov_b.",
                        "Source-aware missingness handling.",
                        "Robustness disclosure.",
                    ],
                    disposition="selected",
                    decision_reason="Matches the stated association question.",
                ),
                ResearchDesignCandidate(
                    design_id="rejected_crude",
                    analysis_type="association_study",
                    estimand="Unadjusted synth_marker contrast.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Unadjusted comparison",
                    required_variables=["synth_marker", "synth_event"],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude contrast.",
                    supports="Crude difference.",
                    cannot_prove="Adjusted association.",
                    disposition="rejected",
                    decision_reason="Omits stated covariates.",
                ),
            ],
        ),
        robustness_specs=specs,
        steps=steps,
    )


def _tampered_literature_bundle() -> LiteratureBundle:
    excerpt = "A synthetic observational ICU study evaluated baseline markers."
    record = CitationRecord(
        key="synth_ref_2018",
        title="Synthetic observational ICU cohort study",
        year="2018",
        relevance="Study-design excerpt: " + excerpt + " Altered excerpt text.",
    )
    card = LiteratureDesignEvidenceCard(
        citation_key="synth_ref_2018",
        evidence_role="direct_comparator",
        access_mode="abstract",
        abstract_locator="https://example.org/synth_ref_2018",
        abstract_sha256=sha256(excerpt.encode("utf-8")).hexdigest(),
        supplement_status="unknown",
        reviewed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        evidence=[
            LiteratureDesignEvidence(
                dimension="study_population",
                review_role="analysis_method",
                source_backed_summary="Unsupported claim not in retained abstract.",
                locator="Abstract",
            )
        ],
    )
    decision = LiteratureScreeningDecision(
        citation_key="synth_ref_2018",
        source="pubmed",
        disposition="include",
        evidence_role="direct_comparator",
        rationale="Synthetic comparator.",
        population_match=True,
        exposure_match=True,
        outcome_match=True,
        design_excerpt_available=True,
    )
    return LiteratureBundle(
        research_question="Synthetic ICU study question",
        citations=[record],
        design_evidence_cards=[card],
        screening_decisions=[decision],
    )


def test_class_b_only_findings_allow_analysis_approval_and_preserve_limitations(
    tmp_path: Path,
) -> None:
    """A synthetic plan whose findings are only Class B is approvable as analysis_only and records report limitations."""
    context = _synthetic_context(
        confirmations={"extraction_completed": True, "plan_robustness_analysis_only": True}
    )
    plan = _synthetic_plan(citation_keys=["synth_ref_2018"])
    literature = _tampered_literature_bundle()

    gate = prepare_scientific_plan_review_gate(
        context=context,
        plan=plan,
        literature=literature,
        figure_strategy=None,
        run_dir=tmp_path,
        evidence=EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT),
        model_retention=None,
    )
    review = gate.review
    codes = {f.code for f in review.findings}

    # Class-B findings remain recorded and visible.
    pub_only = getattr(sr, "PUBLICATION_AUTHORITY_ONLY_FINDINGS", frozenset())
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in codes
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in pub_only
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in review.facts.get(
        "publication_authority_only_findings", ()
    )
    lit_finding = next(f for f in review.findings if f.code == "LITERATURE_SOURCE_INTEGRITY_INVALID")
    assert lit_finding.severity == "major"
    assert lit_finding.remediation_route == "external_evidence"

    # Analysis-only approval is allowed while top-journal authority remains withheld.
    assert review.approval_allowed is True
    assert review.status == "analysis_only"
    assert review.top_journal_candidate is False
    assert gate.finding.detail["approval_allowed"] is True

    # Gate literature findings also do not block analysis approval.
    workflow_findings = [gate.finding]
    append_required_literature_findings(
        SimpleNamespace(
            require_literature_design_authority=False,
            require_literature_retrieval_evidence=False,
        ),
        workflow_findings,
        plan,
        literature,
    )
    lit_gate = next(f for f in workflow_findings if f.validator == "literature_source_integrity")
    assert lit_gate.detail.get("approval_allowed") is True
    assert lit_gate.detail.get("publication_authority_only") is True

    requests = human_review_requests_for_plan(
        findings=workflow_findings,
        plan=plan,
        require_plan_review=True,
    )
    assert any(req.payload.get("reason") == "operator_plan_approval_required" for req in requests)
    assert all(req.payload.get("approval_allowed") is not False for req in requests)

    # Report limitations carry the Class-B limitation sentence and survive strict provenance checks.
    pub_sentences = getattr(prl, "PUBLICATION_AUTHORITY_LIMITATION_SENTENCES", {})
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in pub_sentences
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    lim_codes = [item.code for item in limitations]
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in lim_codes
    placed, _ = place_manuscript_method_facts(
        "## Limitations\n\nThis study is observational.\n\n## Conclusion\n",
        limitations,
    )
    safe, removed = store.enforce_evidence_bound_scaffold(placed, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[]) is None


def test_class_a_analysis_validity_findings_still_block_approval() -> None:
    """Class-A findings protecting analysis validity must continue blocking approval and stay outside Class B."""
    pub_only = getattr(sr, "PUBLICATION_AUTHORITY_ONLY_FINDINGS", None)
    assert isinstance(pub_only, frozenset) and pub_only
    for code in (
        "REQUESTED_CONCEPT_NO_DATA",
        "COHORT_ELIGIBILITY_AFTER_TIME_ZERO",
        "PRIMARY_MODEL_NOT_EVALUABLE_ON_SEALED_COHORT",
    ):
        assert code not in pub_only
    no_data_ctx = _synthetic_context(
        confirmations={"extraction_completed": True, "plan_robustness_analysis_only": True},
        unobserved_var="synth_cov_a",
    )
    no_data_review = sr.build_plan_scientific_review(context=no_data_ctx, plan=_synthetic_plan())
    assert no_data_review.approval_allowed is False
    assert no_data_review.status == "changes_required"
    assert any(
        f.code == "REQUESTED_CONCEPT_NO_DATA" and f.severity == "blocker"
        for f in no_data_review.findings
    )

    post_t0_ctx = _synthetic_context(
        confirmations={"extraction_completed": True, "plan_robustness_analysis_only": True},
        minimum_icu_hours=48.0,
    )
    post_t0_review = sr.build_plan_scientific_review(context=post_t0_ctx, plan=_synthetic_plan())
    assert post_t0_review.approval_allowed is False
    assert any(
        f.code == "COHORT_ELIGIBILITY_AFTER_TIME_ZERO" and f.severity == "blocker"
        for f in post_t0_review.findings
    )

    retention = PrimaryModelRetentionEvidence(
        status="not_evaluable",
        reason_code="synthetic_primary_not_evaluable",
        cohort_source_sha256="a" * 64,
    )
    ret_ctx = _synthetic_context(
        confirmations={"extraction_completed": True, "plan_robustness_analysis_only": True},
    )
    ret_review = sr.build_plan_scientific_review(
        context=ret_ctx, plan=_synthetic_plan(), model_retention=retention
    )
    assert ret_review.approval_allowed is False
    assert any(
        f.code == "PRIMARY_MODEL_NOT_EVALUABLE_ON_SEALED_COHORT" and f.severity == "blocker"
        for f in ret_review.findings
    )


def test_duplicate_primary_complete_case_spec_is_removed_and_review_becomes_approvable(
    tmp_path: Path,
) -> None:
    """Removing a duplicating complete-case spec with analysis_only authorization makes the plan approvable with limitations recorded."""
    duplicate_spec = RobustnessSpec(
        spec_id="complete_case_primary_dup",
        axis="missing",
        description="Complete-case refit over primary model columns only.",
        missing_override={"strategy": "complete_case", "variables": list(SYNTHETIC_VARS)},
    )
    plan_with_dup = _synthetic_plan(
        robustness_specs=[duplicate_spec], include_replay_step=True
    )
    before_ctx = _synthetic_context(confirmations={"extraction_completed": True})
    before_review = sr.build_plan_scientific_review(context=before_ctx, plan=plan_with_dup)
    before_codes = {f.code for f in before_review.findings}
    assert before_review.approval_allowed is False
    assert {
        "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY",
        "ROBUSTNESS_AXES_TOO_NARROW",
        "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
    } <= before_codes

    stripper = getattr(sr, "strip_duplicate_primary_robustness_specs", None)
    assert stripper is not None, "strip_duplicate_primary_robustness_specs must be defined"
    cleaned_plan, removed_ids = stripper(plan_with_dup)
    assert removed_ids == ("complete_case_primary_dup",)
    assert cleaned_plan.robustness_specs == []
    assert all(step.step_id != "06_robustness_replay" for step in cleaned_plan.steps)

    after_ctx = _synthetic_context(
        confirmations={"extraction_completed": True, "plan_robustness_analysis_only": True}
    )
    after_review = sr.build_plan_scientific_review(context=after_ctx, plan=cleaned_plan)
    after_codes = {f.code for f in after_review.findings}
    assert after_review.approval_allowed is True
    assert after_review.status == "analysis_only"
    assert after_review.top_journal_candidate is False
    assert "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY" not in after_codes
    assert "ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED" not in after_codes
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" in after_codes
    assert "ROBUSTNESS_AXES_TOO_NARROW" in after_codes
    assert (
        "ROBUSTNESS_AXES_TOO_NARROW"
        not in after_review.facts["remediation_buckets"]["agent_plan_revision"]
    )
    assert (
        "ROBUSTNESS_AXES_TOO_NARROW"
        in after_review.facts["remediation_buckets"]["study_authority_change"]
    )

    rev_path = tmp_path / "scientific_plan_review.json"
    rev_path.write_text(after_review.model_dump_json(indent=2), encoding="utf-8")
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_file(
        kind="log",
        source_path=rev_path,
        description="Synthetic approved plan review.",
        evidence_id=SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
        producer="plan_scientific_review",
        generation_mode="deterministic_skill",
    )
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    lim_codes = {item.code for item in limitations}
    assert {"ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE", "ROBUSTNESS_AXES_TOO_NARROW"} <= lim_codes
    assert PLAN_REVIEW_LIMITATION_SENTENCES["ROBUSTNESS_AXES_TOO_NARROW"] in {
        item.text for item in limitations
    }


def test_population_scope_amendment_carries_authorization_question_until_accepted() -> None:
    """POPULATION_SCOPE_AMENDMENT_DECLARED exposes a non-empty authorization question until accepted."""
    pop_req = {
        "schema_version": "easyicu.plan_population_requirements/1",
        "source_plan_sha256": "a" * 64,
        "populations": [
            {
                "source_step_id": "04_risk",
                "output_product": "table:absolute_risk_context",
                "population_scope": "primary_model",
            }
        ],
    }
    desc_step = AnalysisStep(
        step_id="04_risk",
        planned_analysis_role="secondary",
        intent="Report descriptive risk on the analysis cohort.",
        inputs=["synth_marker", "synth_event"],
        expected_outputs=["table:absolute_risk_context"],
        method="absolute_risk_context",
        population_scope="analysis_cohort",
        population_scope_change_reason=(
            "Declared amendment to describe the full eligible cohort separately."
        ),
    )
    plan = _synthetic_plan(extra_steps=[desc_step])
    ctx = _synthetic_context(
        confirmations={"extraction_completed": True, "plan_robustness_analysis_only": True},
        population_requirements=pop_req,
    )
    review = sr.build_plan_scientific_review(context=ctx, plan=plan)
    finding = next(f for f in review.findings if f.code == "POPULATION_SCOPE_AMENDMENT_DECLARED")
    assert finding.requires_user_authorization is True
    assert finding.authorization_question
    assert "amendment" in finding.authorization_question.casefold()

    accepted_ctx = _synthetic_context(
        confirmations={
            "extraction_completed": True,
            "plan_robustness_analysis_only": True,
            "plan_population_scope_amendment_accepted": True,
        },
        population_requirements=pop_req,
    )
    accepted_review = sr.build_plan_scientific_review(context=accepted_ctx, plan=plan)
    accepted = next(
        f for f in accepted_review.findings if f.code == "POPULATION_SCOPE_AMENDMENT_DECLARED"
    )
    assert accepted.requires_user_authorization is False
    assert accepted.authorization_question is None
