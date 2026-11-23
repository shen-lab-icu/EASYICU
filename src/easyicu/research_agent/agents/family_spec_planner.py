"""Provider-facing side of family-spec planning: prompt, strict schema, parser.

The Planner sees one compact request (the question, the sealed candidate
roster with the host's timing verdicts, the labels it must write, the screened
comparators it must apply, and any reviewed comparator design cards it must
resolve) and returns one :class:`FamilyPlanSpec`.  The
strict JSON schema is run-bound: covariate names, label keys, and citation keys
are closed enums taken from the sealed request, so a provider that honors
strict schemas cannot spell a coordinate the host did not offer.  A route
without strict-schema support receives the same contract in words with its
first request; on every route the parser re-validates each coordinate.

When Progressive v2 stops for a family whose primary result contract only
a host template writes, :func:`family_result_stop` names this strategy.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence, get_args

from pydantic import ValidationError

from .population_spec_transport import (
    bind_population_spec_transport, population_spec_contract, population_spec_shape,
)

from ..canonical_json import canonical_sha256
from ..planning.prompt_projection import (
    PlannerPromptBlock, PlannerPromptBlocks,
    project_planner_request, protected_planner_variable_names,
    project_plan_revision_prompt,
)
from ..planning.family_spec import (
    BASELINE_ASSOCIATION_FAMILY_ID,
    LANDMARK_CATEGORICAL_FAMILY_ID,
    build_baseline_association_skeleton,
    FamilySpecError,
    FamilySkeletonDraft,
    build_family_spec_request,
    DESCRIPTIVE_FAMILY_ID,
    FIXED_WINDOW_TRAJECTORY_FAMILY_ID,
    LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID,
    LANDMARK_SPLINE_FAMILY_ID,
    LANDMARK_SURVIVAL_FAMILY_ID,
    PHENOTYPING_FAMILY_ID,
    PREDICTION_FAMILY_ID,
    SOURCE_FEASIBILITY_FAMILY_ID,
    build_descriptive_skeleton,
    build_landmark_association_skeleton,
    build_phenotyping_skeleton,
    build_fixed_window_trajectory_skeleton,
    build_landmark_continuous_survival_skeleton,
    build_landmark_survival_skeleton,
    build_prediction_skeleton,
    build_source_feasibility_skeleton,
    family_template_id_for_context,
    keeps_unmeasured_covariate_rows,
    sealed_result_families,
    sealed_continuous_survival_suite_coordinates,
    sealed_feasibility_coordinates,
    sealed_survival_suite_coordinates,
    sealed_trajectory_suite_coordinates,
)
from ..contracts.model_retention import MISSING_CATEGORY_SHARE_THRESHOLD
from ..planning.adjustment_authority import AdjustmentSetAuthority
from ..planning.confounder_menu import CONFOUNDER_EXCLUSION_REASONS
from ..planning.family_spec.contract import (
    FAMILY_SPEC_SCHEMA_VERSION,
    LANDMARK_FAMILY_IDS,
    POPULATION_ANCHOR,
    DistributionMissingPolicies,
    FamilyPlanSpec,
    MAX_FIT_FEATURES,
    FamilySpecRequest,
    bind_family_spec_reader_labels,
    design_field_max_length,
    family_effect_measures,
    fit_roster_budget,
    literature_design_card_keys_by_dimension,
    planner_selects_adjustment,
    population_required,
    resolved_confounder_menu_roster,
    validate_family_plan_spec,
)
from ..bounded_repair import RepairFeedback
from ..planning.capability_gap import (
    CAPABILITY_GAP_CONFIRMATION_REQUIRED,
    CapabilityGapRepair,
    capability_gap_confirmed_in_context,
    capability_gap_feedback,
    check_capability_gap,
)
from ..planning.family_spec.landmark_categorical_template import reconcile_population_grouping
from ..planning.question_requirements import (
    DEFAULT_SECTION_BY_KIND,
    INVALID_REQUIREMENT_CLAUSES,
    MAX_QUESTION_REQUIREMENTS,
    QUESTION_QUOTE_RULE,
    QUESTION_REQUIREMENTS_GUIDE,
    QUOTE_NOT_IN_QUESTION,
    QuestionRequirement,
    QuestionRequirementsError,
    bind_requirement_quotes,
    exposure_arrangement_decisions,
    normalize_question_quote,
    question_effect_measures,
    requirement_quote_anchors,
    question_requirements_schema,
    question_requirements_shape,
    quote_names_competing_exposures,
    requirement_delivery_kinds,
    question_analysis_exposures,
)
from ..planning.literature_design_authority import (
    LITERATURE_DESIGN_DIMENSIONS,
    LiteratureDesignEvidenceCard,
    render_literature_design_card_facts,
)
from ..planning.primary_result_contract import family_result_stop_reason, missing_survival_followup
from ..planning.progressive_artifacts import ProgressivePlannerCheckpointEmitter
from ..planning.progressive_compiler import (
    progressive_cohort_concept_ids,
    stated_population_unaccounted,
    required_binary_display_label_scopes,
    required_reader_display_label_keys,
    validate_progressive_foundation,
)
from ..planning.progressive_contract import (
    HostStatedCondition,
    ProgressiveFoundationMaterialization,
    ProgressiveCohortPredicate,
    ProgressivePlanCompileError,
    ProgressivePredicateValue,
    ProgressivePlanCompileReceipt,
    ProgressivePlanFoundation,
    ProgressivePlanOutline,
    ProgressivePlanSkeleton,
    ProgressivePlannerCheckpoint,
)
from ..planning.progressive_resume import (
    ProgressivePrefixState,
    compile_progressive_prefix,
)
from ..planning.requirement_typing.shadow import typing_shadow_enabled
from ..providers.capabilities import llm_supports_strict_json_schema
from ..providers.protocol import LLMMessage, StructuredOutputRequest
from ..providers.strict_json_schema import (
    StrictJsonSchemaError,
    assert_closed_json_schema,
    strictify_json_schema,
)
from ..providers.structured_retry import StructuredResponseFailure, call_llm_with_structured_retry
from .progressive_variant_fill import (
    fill_foundation_variants,
    robustness_intent_required,
)
from ..research_context.concept_population import context_data_constraints
from ..planning.publication_readiness import render_required_plan_shape
from ..schema import AnalysisPlan, ResearchContext
from ._support import _dump_raw
from .progressive_attempt import ProgressivePlannerAttemptState
from .progressive_foundation_repair import (
    defer_foundation_label_repair,
    run_with_foundation_label_repair,
    OutlineReplan,
)

FAMILY_SPEC_STRATEGY = "family_spec_v1"

FAMILY_SPEC_ROLE = "family_spec_planner"
FAMILY_SPEC_MAX_OUTPUT_TOKENS = 6000

PLAN_REVISION_REQUIREMENTS_PRESERVATION_RULE = (
    "Plan revision requirement invariant: preserve and re-emit the full question_requirements "
    "list verbatim from the previous draft without dropping previously covered or attested "
    "requirements; update an entry only when its citing steps or scientific scope changed."
)

FAMILY_SPEC_GUIDE = (
    """You are the EasyICU study statistician completing one typed planning spec.

The host has already fixed the study family, exposure, outcome, time zero, the typed cohort bounds, dependence handling, sensitivity axes, and every executable step. You decide only what a statistician decides at this point:

1. For baseline and landmark association families: when an explicit user/study roster is bound, preserve exact_roster (including an empty roster) without adding, removing, or reordering covariates; you may leave adjustment_set empty to keep it. When no adjustment was stated and the host presents a Candidate confounder menu (pre-exposure standard demographics, baseline severity, and comorbidity concepts present in the dictionary, capped by the over-adjustment bound), decide every offered candidate in confounder_menu_decisions by either including it (decision="include", exclusion_reason_code=null) or excluding it with a typed exclusion_reason_code and clinical rationale (decision="exclude"). Never add post-exposure variables, mediators/colliders, exposure/outcome components, or unoffered variables; propose any addition outside the menu only in roster_decision_note for a separately reviewed study revision. For other requests marked planner_selectable, choose only selectable candidates, each with a concise confounding rationale and host-proven baseline timing. A rationale never grants timing authority.
   Code each covariate with one of that candidate's allowed_codings. A binary or categorical coding needs reference_level_index, the 0-based index of the reference level (below the candidate's closed_domain_size); a continuous coding takes reference_level_index null.
   For the descriptive family: no adjustment set (leave it empty). Choose baseline_variables for Table 1 ONLY when baseline summaries are requested; [] means no baseline table. A variable used only for eligibility does not require a baseline summary. Select only candidates marked selectable. Explicitly declare distribution_missing_policies before review: choose whether missing exposure/outcome stops execution (fail_closed) or leaves the descriptive denominator with counts reported (exclude_from_denominator). Missing outcomes stay in cohort/missingness audits, never become negative outcomes. The denominator is observed_outcome_rows exactly when missing outcomes are excluded; otherwise all_declared_rows. Metadata-only missingness is unknown, even when its placeholder counts are zero. Follow the user's declared policies; do not select or change them after reading prepared data.
   For the phenotyping family: no adjustment set. Choose feature_variables (at least two) ONLY from the feature candidates marked selectable — the numeric window-bound measurements that should define candidate phenotypes; choose baseline_variables for the cluster characterization from the baseline candidates; optionally choose one cohort_membership_column from the membership flags when the question restricts the population to rows with that flag. Label every selected feature and baseline variable.
   For the prediction family: no adjustment set. Choose feature_variables (at least two predictors) ONLY from the feature candidates marked selectable; do not include the outcome or anything measured after the observation window. Label every selected predictor.
   For the landmark survival suite family with a sealed_suite: no adjustment set and no other roster. The host has sealed the exposure status and onset columns, the event and follow-up columns, the landmark, the horizon, the adjustment set and the PH policy; you only label the sealed columns and write the comparator applications.
   For the landmark survival suite family with a proposed_suite instead: the host has proposed the exposure status, event and follow-up columns, the landmark and the horizon, but the adjustment set is yours: choose only selectable candidates, at least one whenever any is selectable, under the planner_selectable rules above (time zero is the landmark; the onset column is named but not yet materialized) and label every selected covariate.
   For the continuous landmark survival suite family: the exposure is one continuous value (its window summary from ICU admission to the landmark), modelled per unit. With a sealed_continuous_suite: no adjustment set and no other roster; you only label the sealed columns and write the comparator applications. With a proposed_continuous_suite instead: the host has proposed the exposure, event and follow-up columns, the landmark and the horizon, but the adjustment set is yours: choose it as for a landmark association family (time zero is the landmark) and label every selected covariate.
   For the sealed fixed-window trajectory suite family: no adjustment set and no other roster. The host has sealed the coordinate concepts, the fixed grid, the candidate cluster grid, the selection rule and the stability design; you only label the sealed concepts and the outcome and write the comparator applications.
   For the sealed source-feasibility family: no adjustment set, no roster and no labels. The reviewed protocol found the requested treatment contrast not identifiable from the current source, so the host executes only the sealed fail-closed decision; you write the comparator applications (how each screened study's design differs from what this source can support) and nothing else.
2. Reader labels: a concise clinical label for every required variable key, derived from the sealed variable descriptions (never a restatement of the identifier). When level label keys such as `<exposure>=0` and `<exposure>=1` are required, give the two groups distinct clinical names.
3. Comparator applications: for each screened direct comparator, one sentence on how this study is compared with it (population, exposure, time zero, estimand) without copying its design and without claiming novelty.
For a population restriction expressed by a typed kind, use population.population_spec as the complete population (including every pending_typed_population_bounds entry) and leave the legacy criteria/inclusion/exclusion arrays empty. The old already_applied view includes bounds that the legacy template adds; it does not authorize omitting those bounds from a complete population_spec. The typed owner compiles it and decides whether it is already applied, can be applied by the plan, or requires data extraction and review. A host-owned typed kind does not need a concept column. Do not replace first ICU within each hospitalization with each patient's first ICU or a nonmissing unit-type predicate. Only the legacy predicate representation follows the concept-only rules below.
4. Population, only when the request offers population concepts (otherwise omit it or return null): the host applies only the typed cohort bounds and the source export's own population. A population that the research question or the study's own cohort wording names beyond them (for example an age group, a diagnosis or syndrome, or a treatment received) is applied only by the population you state. List each restriction in population.criteria in the words that state it, with the offered concepts that express it, and apply every criterion that has concepts with at least one inclusion or exclusion predicate over one of them, anchored at icu_admission and decided by time zero (end_offset_hours at most the time zero shown). Every predicate applies a listed criterion. Give a criterion no concepts only when no offered concept expresses it over the window the criterion states. Return population null when the study includes every row the typed bounds keep. When population_required is true, the caller has bound a filtered cohort that no typed bound filters: state the population with at least one inclusion or exclusion predicate (a phenotyping plan may restrict by its membership flag instead). A restriction already_applied states (a typed bound, the source concept population, or a source inclusion or exclusion contract) is applied already: do not state it again. When source_selection_recorded is true, already_applied is everything that selected the input rows, and no other condition, treatment or age restriction has.
5. """
    + QUESTION_REQUIREMENTS_GUIDE
    + " When revising an earlier plan or repairing a failed check, preserve and re-emit the "
    "full question_requirements list verbatim without dropping previously covered or attested "
    "requirements."
    + """

Return exactly one JSON object and nothing else, in the response contract attached to the request: the provided schema, or the written response shape when no schema is attached. Never invent variables, citations, results, or significance.
"""
)


def _requirement_effect_measures(request: FamilySpecRequest) -> tuple[str, ...]:
    """Measures an estimand requirement may name: both, wherever a binary primary exists.

    A family that reports only odds ratios still lets a requirement name the
    risk ratio it cannot report, so that gap is typed rather than prose.
    """

    return ("odds_ratio", "risk_ratio") if family_effect_measures(request) else ()


def _effect_measure_section(request: FamilySpecRequest) -> str:
    measures = family_effect_measures(request)
    if not measures:
        return ""
    choice = (
        "set effect_measure to risk_ratio (modified Poisson, robust SE) only when the "
        "question asks for a risk ratio or relative risk; otherwise null."
        if "risk_ratio" in measures
        else "its signed logistic primary reports odds ratios only, so a requested risk "
        "ratio is a capability gap."
    )
    # What the host read in the question, which the spec contract holds the
    # spec to (``question_requirements.question_effect_measures``).
    named = question_effect_measures(request.research_question)
    return (
        "Effect measure (binary primary; null means the odds ratio): " + choice
        + " An estimand requirement asking for a measure names it in effect_measure."
        + (
            " The question names: "
            + "; ".join(f"{item.measure} ({item.quote!r})" for item in named)
            + "."
            if named
            else ""
        )
    )


def _candidate_rows(request: FamilySpecRequest) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in request.adjustment_candidates:
        row: dict[str, Any] = {
            "name": item.name,
            "semantic_role": item.semantic_role,
            "host_temporal_role": item.host_temporal_role,
            "allowed_codings": list(item.allowed_codings),
            "closed_domain_size": item.closed_domain_size,
            "selectable": item.selectable,
            "boundary": item.boundary,
        }
        if item.missing_share is not None:
            row["missing_share"] = item.missing_share
        rows.append(row)
    return rows


def family_spec_user_prompt(
    request: FamilySpecRequest,
    *,
    context: ResearchContext | None = None,
    variable_descriptions: dict[str, str],
    know_how_context: str = "",
    planning_contract_context: str = "",
    response_shape: str = "",
    elided_planning_contract_context: str | None = None,
    prompt_blocks: list[PlannerPromptBlock] | None = None,
    variable_description_authority: frozenset[str] | None = None,
) -> str:
    """Build the single user prompt for one family-spec attempt.

    ``response_shape`` is the written response contract for a route that
    cannot enforce the strict schema; a strict route leaves it empty.
    An explicit empty ``variable_description_authority`` still permits
    projection when no context is supplied.
    """

    sections = PlannerPromptBlocks()
    sections.append(
        "Research question:\n" + request.research_question,
        block="article_question_context",
    )
    anchors = requirement_quote_anchors(request.research_question)
    if anchors:
        sections.append(
            "Question requirement quote anchors. Set quote to an anchor for its complete "
            "source span. Copy a shorter contiguous span directly when needed.\n"
            + "\n".join(f"{key} {json.dumps(span, ensure_ascii=False)}" for key, span in anchors.items()),
            block="article_question_context",
        )
    if context is not None:
        sections.append(
            render_required_plan_shape(context), block="article_question_context"
        )
    host_design: dict[str, Any] = {
        "family_id": request.family_id,
        "primary_exposure": request.primary_exposure,
        "exposure_kind": request.exposure_kind,
        "exposure_levels": request.exposure_levels,
        "reference_level": (
            request.exposure_levels[request.reference_level_index]
            if request.exposure_kind == "categorical"
            else None
        ),
        "primary_contrast_level": (
            request.exposure_levels[request.primary_contrast_level_index]
            if request.exposure_kind == "categorical"
            else None
        ),
        "exposure_companion_columns": request.exposure_companion_columns,
        "outcome": request.outcome,
        "landmark_hours": request.landmark_hours,
        "event_time_column": request.event_time_column,
        "observation_duration_column": request.observation_duration_column,
        "cluster_unit": request.cluster_unit,
        "secondary_continuous_outcome": request.secondary_continuous_outcome,
        "alternate_exposures": [
            item.execution_variables[0] for item in request.alternate_exposures
        ],
        "first_stay_column": (
            request.first_stay.execution_variables[0] if request.first_stay else None
        ),
        "adjustment_selection": request.adjustment_selection,
        "exact_roster": request.exact_roster,
        "sealed_suite": (
            request.sealed_suite.model_dump(mode="json")
            if request.sealed_suite is not None
            else None
        ),
        "sealed_trajectory": (
            request.sealed_trajectory.model_dump(mode="json")
            if request.sealed_trajectory is not None
            else None
        ),
        "sealed_feasibility": (
            request.sealed_feasibility.model_dump(mode="json")
            if request.sealed_feasibility is not None
            else None
        ),
    }
    if request.population_grouping_note:
        host_design["population_grouping_resolution"] = {
            "cohort_selection_mode": request.cohort_selection_mode,
            "host_decision": request.population_grouping_note,
        }
    if request.proposed_suite is not None:
        # The proposal's roster is the Planner's to select, so it is not shown
        # as a binding empty roster beside the host-fixed coordinates.
        host_design["proposed_suite"] = request.proposed_suite.model_dump(
            mode="json", exclude={"adjustment_columns"}
        )
    if request.sealed_continuous_suite is not None:
        host_design["sealed_continuous_suite"] = (
            request.sealed_continuous_suite.model_dump(mode="json")
        )
    if request.proposed_continuous_suite is not None:
        host_design["proposed_continuous_suite"] = (
            request.proposed_continuous_suite.model_dump(
                mode="json", exclude={"adjustment_columns"}
            )
        )
    sections.append(
        "Host-fixed design (binding, not editable):\n"
        + json.dumps(host_design, ensure_ascii=False, sort_keys=True),
        block="article_question_context",
    )
    if request.family_id == DESCRIPTIVE_FAMILY_ID:
        sections.append(
            "Descriptive missingness authority (binding before review):\n"
            + json.dumps(
                {
                    "missingness_unobserved": request.distribution_missingness_unobserved,
                    "host_default": (
                        request.distribution_missing_policies.model_dump(mode="json")
                        if request.distribution_missing_policies is not None
                        else None
                    ),
                    "bound_complete_case_facts": {
                        name: facts.model_dump(mode="json")
                        for name, facts in request.distribution_missingness.items()
                    },
                },
                sort_keys=True,
            )
            + "\nDeclare distribution_missing_policies in the candidate for review. "
            "Known missing values and declared grouping exclusions bind exclude_from_denominator "
            "for that exact variable; choose policies for other roles only. "
            "An unobserved missingness profile is not evidence that all values are present."
        )
    sections.append(
        (
            "Baseline-table variable candidates (host timing authority is binding; select only selectable=true):\n"
            if request.family_id in {DESCRIPTIVE_FAMILY_ID, PHENOTYPING_FAMILY_ID}
            else "Adjustment candidates (host timing authority is binding; select only selectable=true):\n"
        )
        + json.dumps(_candidate_rows(request), ensure_ascii=False, sort_keys=True),
        block="variables",
    )
    if request.confounder_menu or request.confounder_menu_unavailable_categories:
        menu_payload = {
            "max_covariates": request.confounder_menu_max_covariates,
            "qualification_rules": (
                "Each candidate is materialized in the bound export, measured at or before "
                "exposure time zero (no post-exposure variable, no mediator/collider, not "
                "part of the exposure or outcome definition), and meets usability missingness. "
                "Include each offered candidate or give a typed exclusion_reason_code and "
                "rationale in confounder_menu_decisions."
            ),
            "candidates": [
                item.model_dump(mode="json") for item in request.confounder_menu
            ],
            "unavailable_categories": list(request.confounder_menu_unavailable_categories),
            "exclusion_reason_codes": list(CONFOUNDER_EXCLUSION_REASONS),
        }
        sections.append(
            "Candidate confounder menu (host-qualified pre-exposure confounders; "
            "include each candidate or give a typed exclusion reason):\n"
            + json.dumps(menu_payload, ensure_ascii=False, sort_keys=True),
            block="variables",
        )
    if keeps_unmeasured_covariate_rows(request):
        sections.append(
            "Unmeasured covariates: the host keeps the unmeasured rows of a selected covariate "
            f"whose missing_share is at least {MISSING_CATEGORY_SHARE_THRESHOLD:g} as an explicit "
            "unmeasured state in the model, so do not drop a confounder because it is often "
            "unmeasured."
        )
    if request.family_id in {PHENOTYPING_FAMILY_ID, PREDICTION_FAMILY_ID}:
        sections.append(
            (
                "Predictor candidates (select only selectable=true; at least two):\n"
                if request.family_id == PREDICTION_FAMILY_ID
                else "Fit-feature candidates (select only selectable=true; at least two):\n"
            )
            + json.dumps(
                [
                    {
                        "name": item.name,
                        "semantic_role": item.semantic_role,
                        "selectable": item.selectable,
                        "boundary": item.boundary,
                    }
                    for item in request.feature_candidates
                ],
                ensure_ascii=False,
             sort_keys=True),
            block="variables",
        )
        if request.benchmark_omissions:
            sections.append(
                "Unavailable benchmark comparators (omit with these source reasons; do not substitute):\n"
                + json.dumps(request.benchmark_omissions, ensure_ascii=False, sort_keys=True)
            )
        if request.benchmark_candidates:
            sections.append(
                "Benchmark comparators (an existing score or probability the host compares the "
                "model with on the same validation stays; a benchmark requirement the plan "
                "answers names its column, and neither it nor a related column is a predictor):\n"
                + json.dumps(
                    [
                        {
                            "name": item.name,
                            "kind": item.kind,
                            "related_columns": item.related_columns,
                        }
                        for item in request.benchmark_candidates
                    ],
                    ensure_ascii=False,
                 sort_keys=True),
                block="variables",
            )
        if request.accepted_feature_groups:
            sections.append(
                "Accepted primary inputs (the reviewed design keeps every one; choose at least "
                "one of each input's columns as a feature):\n"
                + json.dumps(
                    {
                        group.concept: group.columns
                        for group in request.accepted_feature_groups
                    },
                    ensure_ascii=False,
                 sort_keys=True),
                block="variables",
            )
        if request.family_id == PHENOTYPING_FAMILY_ID:
            sections.append(
                "Cohort membership flags (optional; choose at most one):\n"
                + json.dumps(request.membership_candidates, sort_keys=True),
                block="variables",
            )
    protected = variable_description_authority or frozenset()
    if context is not None:
        protected |= protected_planner_variable_names(context, planning_contract_context)
    elif variable_description_authority is None:
        protected = frozenset(variable_descriptions)
    protected |= frozenset(request.exact_roster)
    described_keys = [
        *request.required_reader_label_keys,
        *(item.name for item in request.feature_candidates if item.selectable),
        *(item.name for item in request.adjustment_candidates if item.selectable),
    ]
    sections.append(
        "Sealed variable descriptions:\n"
        + json.dumps(
            {
                key: variable_descriptions.get(key, "")
                for key in dict.fromkeys(described_keys)
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        block="variables",
        projections=(
            (
                "optional_variable_descriptions_omitted",
                "Sealed variable descriptions:\n"
                + json.dumps(
                    {
                        key: variable_descriptions.get(key, "")
                        for key in dict.fromkeys(described_keys)
                        if key in protected
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            ),
        ),
    )
    sections.append(
        "Required reader label keys:\n"
        + json.dumps([*request.required_reader_label_keys, *request.level_label_keys], sort_keys=True)
    )
    measure_section = _effect_measure_section(request)
    if measure_section:
        sections.append(measure_section)
    sections.append(
        "Screened direct comparators (one application each):\n"
        + json.dumps(
            {
                key: request.comparator_titles.get(key, "")
                for key in request.direct_comparator_literature_keys
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if request.literature_design_cards:
        sections.append(
            "\n".join(
                [
                    *render_literature_design_card_facts(
                        request.literature_design_cards
                    ),
                    "Design decisions: one literature_design_decisions entry for each of "
                    + json.dumps(list(LITERATURE_DESIGN_DIMENSIONS), sort_keys=True)
                    + ". State whether this study adopts, adapts, diverges from, or finds "
                    "not applicable the reviewed choice, cite only cards that state that "
                    "dimension "
                    + json.dumps(literature_design_card_keys_by_dimension(request), sort_keys=True)
                    + ", and give a rationale specific to this question and the sealed "
                    "design without copying card text.",
                ]
            ),
            block="design_evidence_cards",
        )
    if request.population_concepts:
        sections.append(
            "Population authority (the host applies only what already_applied lists; a "
            "population stated beyond it is applied only by the population you write):\n"
            + json.dumps(_population_authority(request), ensure_ascii=False, sort_keys=True),
            block="article_question_context",
        )
        if request.prediction_time_hours is None:
            from ..acquisition.first_icu_stay import SELECTION_POLICY

            if not response_shape:
                sections.append(_typed_population_response_contract(request))
            sections.append(
                "Host-owned typed population policy for eicu/eicu_demo raw sources: "
                "first_icu_stay_per_hospitalization uses patienthealthsystemstayid, "
                "unitvisitnumber and unittype. The kind includes the ICU taxonomy and "
                "prior-unit completeness checks below; these are not separate concept "
                "predicates. This is the owner's rule, not proof that this input is "
                "already restricted. Only a verified receipt establishes that. If the "
                "study requests this kind, preserve these rules in its reviewable plan; "
                "other databases need their own verified owner. This is a population "
                "definition, not a separate longitudinal analysis: do not duplicate its "
                "unit taxonomy or prior-unit completeness as an analysis capability gap. "
                "If a named source concept also needs a question_requirements entry, "
                "use definition/definition_only and name the population element it defines; "
                "independently requested analyses still need their own coverage:\n"
                + json.dumps(SELECTION_POLICY, ensure_ascii=False, sort_keys=True)
            )
    if request.question_named_concepts:
        sections.append(
            "Concepts the research question names (question_named_concepts: each is "
            "accounted for by a question requirement that reads one of its columns, "
            "unless it is the sealed exposure or outcome):\n"
            + json.dumps(
                [
                    item.model_dump(mode="json")
                    for item in request.question_named_concepts
                ],
                ensure_ascii=False,
             sort_keys=True),
            block="article_question_context",
        )
    if know_how_context:
        sections.append("Know-how context:\n" + know_how_context, block="know_how")
    if planning_contract_context:
        contract_upper = planning_contract_context.upper()
        revision_suffix = (
            "\n" + PLAN_REVISION_REQUIREMENTS_PRESERVATION_RULE
            if ("PLAN REVISION" in contract_upper or "REVISION SCOPE" in contract_upper)
            and PLAN_REVISION_REQUIREMENTS_PRESERVATION_RULE not in planning_contract_context
            else ""
        )
        sections.append(
            "Planning contract context:\n" + planning_contract_context + revision_suffix,
            block="planning_contract",
            projections=(
                (
                    (
                        "ancestor_replan_superseded",
                        "Planning contract context:\n"
                        + elided_planning_contract_context
                        + revision_suffix,
                    ),
                )
                if elided_planning_contract_context is not None
                else ()
            ),
        )
    if response_shape:
        sections.append(
            "Response shape (no schema is attached on this route):\n" + response_shape
        )
    # Retain the complete request identity in cassette lookup, without an echo.
    sections.append(
        "Host request identity (bound by caller): " + request.request_sha256
    )
    return sections.render(prompt_blocks)


def family_spec_messages(
    request: FamilySpecRequest,
    *,
    context: ResearchContext | None = None,
    variable_descriptions: dict[str, str],
    know_how_context: str = "",
    planning_contract_context: str = "",
    response_shape: str = "",
    elided_planning_contract_context: str | None = None,
    prompt_blocks: list[PlannerPromptBlock] | None = None,
    variable_description_authority: frozenset[str] | None = None,
) -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content=FAMILY_SPEC_GUIDE),
        LLMMessage(
            role="user",
            content=family_spec_user_prompt(
                request,
                context=context,
                variable_descriptions=variable_descriptions,
                know_how_context=know_how_context,
                planning_contract_context=planning_contract_context,
                response_shape=response_shape,
                elided_planning_contract_context=elided_planning_contract_context,
                prompt_blocks=prompt_blocks,
                variable_description_authority=variable_description_authority,
            ),
        ),
    ]


def _enum(values: Sequence[str]) -> dict[str, Any]:
    normalized = list(dict.fromkeys(str(value) for value in values if str(value)))
    return {"type": "string", "enum": normalized}


_PREDICATE_AGGREGATIONS = list(get_args(ProgressiveCohortPredicate.model_fields["aggregation"].annotation))
_PREDICATE_OPS = list(get_args(ProgressiveCohortPredicate.model_fields["op"].annotation))
_PREDICATE_VALUE_MODES = list(get_args(ProgressivePredicateValue.model_fields["mode"].annotation))


def _population_authority(request: FamilySpecRequest) -> dict[str, Any]:
    """What the population the Planner states may read, and what is already applied.

    already_applied lists the typed bounds the template applies and what the
    source export is known to have applied: its concept population and its
    contracts (all of them when its selection is recorded, else the host's).
    """

    typed = request.cohort_selection_mode == "predicate_filtered"
    # Under a caller-bound population only the risk set is applied.
    bounds = typed and not request.caller_binds_all_input_rows
    applied = {
        key: value
        for key, value in (
            ("age_min", request.age_min if bounds else None),
            ("age_max", request.age_max if bounds else None),
            ("minimum_icu_hours", request.minimum_icu_hours if bounds else None),
            # A prediction model's stays: still in the ICU after it predicts,
            # and, where deaths are read by their time, none recorded before it.
            ("still_in_icu_after_prediction_time_hours", request.prediction_time_hours if typed else None),
            (
                "no_death_recorded_before_prediction_time_hours",
                request.prediction_time_hours
                if typed
                and request.prediction_death_time is not None
                and request.prediction_death_time.applied
                else None,
            ),
            ("source_concept_population", request.concept_cohort_definition),
            ("source_concept_population_window_end_hours", request.concept_cohort_window_end_hours),
            ("source_inclusion_contracts", list(request.source_applied_inclusion) or None),
            ("source_exclusion_contracts", list(request.source_applied_exclusion) or None),
        )
        if value is not None
    }
    return {
        "time_zero_hours_after_icu_admission": request.cohort_time_zero_hours,
        "already_applied": applied,
        **({"host_population_grouping_resolution": request.population_grouping_note}
           if request.population_grouping_note else {}),
        # Stated only when recorded: an unrecorded selection may hold more
        # than already_applied lists, and nothing is claimed about it.
        **({"source_selection_recorded": True} if request.source_selection_recorded else {}),
        "study_cohort_wording": dict(request.study_cohort_wording),
        "population_concepts": list(request.population_concepts),
        "population_required": population_required(request),
    }


def _population_predicate_shape() -> dict[str, Any]:
    return {
        "concept_id": "<one of the population concepts>",
        "anchor": POPULATION_ANCHOR,
        "start_offset_hours": "<number>",
        "end_offset_hours": "<greater number, at most the time zero>",
        "aggregation": "<" + "|".join(_PREDICATE_AGGREGATIONS) + ">",
        "op": "<" + "|".join(_PREDICATE_OPS) + ">",
        "value": {
            "mode": "<" + "|".join(_PREDICATE_VALUE_MODES) + ">",
            "string_value": None,
            "number_value": None,
            "boolean_value": None,
            "string_list": [],
            "number_list": [],
        },
    }


def _typed_population_response_contract(request: FamilySpecRequest) -> str:
    """Show the nested transport and the host bounds a complete spec retains.

    This is a response template and a projection of existing request authority,
    never a population injected into the response or a researcher approval.
    """

    shape = population_spec_shape()
    shape["criteria"][0]["id"] = "c1"
    pending = []
    if request.cohort_selection_mode == "predicate_filtered" and not request.caller_binds_all_input_rows:
        if request.age_min is not None or request.age_max is not None:
            pending.append({"kind": "age_years", "min_years": request.age_min,
                            "max_years": request.age_max})
        if request.minimum_icu_hours is not None:
            pending.append({"kind": "icu_stay_hours", "min_hours": request.minimum_icu_hours,
                            "max_hours": None})
    return (
        "Typed population response template (angle brackets are instructions to replace, "
        "not literal output; add each selected kind's own fields below):\n"
        + json.dumps({"population": {"criteria": [], "inclusion": [], "exclusion": [],
                                     "population_spec": shape}}, ensure_ascii=False)
        + "\npopulation.population_spec must be one JSON object with exactly the key "
        "criteria; it is never an array, and is never a direct criterion object. Only "
        "population.population_spec.criteria is the array of typed criteria. Every "
        "criterion has id, quote, source, role, kind and that kind's own fields. "
        'Each id is a unique string matching ^c[1-9][0-9]?$: "c1", "c2", ..., "c99"; '
        'never a number, a kind name, "age", or "first_icu". Each quote copies its '
        "source words exactly, including the study's explicit exclusion statement "
        "when source is study_wording; a display label alone is not source evidence, and "
        "the cohort review is a note about the study, never a source. "
        "When source is question, quote the question or its canonical inclusion/exclusion text. A kind with no extra fields still keeps these "
        "five common fields. For age_years, include min_years and max_years as numbers or "
        "null (an open bound); for icu_stay_hours use min_hours and max_hours the same way. "
        "At least one bound must be a number. Do not write null as a string."
        "\npending_typed_population_bounds: "
        + json.dumps(pending, ensure_ascii=False)
        + "\nThese are already host-bound values, not new choices. If using population_spec, "
        "include criteria retaining every listed age/stay bound, alongside any other "
        "restriction the study requests. Do not omit them because the legacy "
        "already_applied view lists them: that template no longer supplies predicates "
        "when population_spec replaces the whole cohort. Choose the criterion ids and "
        "verbatim quotes yourself; this template does not select or approve other criteria."
    )


def _population_schema(concepts: Sequence[str]) -> dict[str, Any]:
    """The strict shape of a stated population over the offered concepts."""

    predicate = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "concept_id",
            "anchor",
            "start_offset_hours",
            "end_offset_hours",
            "aggregation",
            "op",
            "value",
        ],
        "properties": {
            "concept_id": _enum(concepts),
            "anchor": _enum([POPULATION_ANCHOR]),
            "start_offset_hours": {"type": "number"},
            "end_offset_hours": {"type": "number"},
            "aggregation": _enum(_PREDICATE_AGGREGATIONS),
            "op": _enum(_PREDICATE_OPS),
            "value": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "mode",
                    "string_value",
                    "number_value",
                    "boolean_value",
                    "string_list",
                    "number_list",
                ],
                "properties": {
                    "mode": _enum(_PREDICATE_VALUE_MODES),
                    "string_value": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "number_value": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    "boolean_value": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                    "string_list": {"type": "array", "items": {"type": "string"}},
                    "number_list": {"type": "array", "items": {"type": "number"}},
                },
            },
        },
    }
    criterion = {
        "type": "object",
        "additionalProperties": False,
        "required": ["criterion", "concept_ids"],
        "properties": {
            "criterion": {"type": "string"},
            "concept_ids": {"type": "array", "items": _enum(concepts)},
        },
    }
    return {
        "anyOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["criteria", "inclusion", "exclusion", "population_spec"],
                "properties": {
                    "criteria": {"type": "array", "items": criterion},
                    "inclusion": {"type": "array", "items": predicate},
                    "exclusion": {"type": "array", "items": predicate},
                    "population_spec": {"type": "null"},
                },
            },
            {"type": "null"},
        ]
    }


def family_spec_structured_output_request(
    request: FamilySpecRequest,
) -> StructuredOutputRequest:
    """Return the run-bound strict schema for one family-spec response."""

    selectable = [item.name for item in request.selectable_candidates]
    covariate_names = selectable or ["__no_selectable_covariate__"]
    feature_names = [item.name for item in request.feature_candidates if item.selectable]
    label_keys = list(
        dict.fromkeys(
            [
                *request.required_reader_label_keys,
                *request.level_label_keys,
                *feature_names,
                *selectable,
            ]
        )
    ) or ["__no_label_key__"]
    descriptive = request.family_id == DESCRIPTIVE_FAMILY_ID
    phenotyping = request.family_id == PHENOTYPING_FAMILY_ID
    prediction = request.family_id == PREDICTION_FAMILY_ID
    citation_keys = list(request.direct_comparator_literature_keys) or [
        "__no_direct_comparator__"
    ]
    design_cards = bool(request.literature_design_cards)
    menu_names = [item.name for item in request.confounder_menu]
    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "family_id",
            "adjustment_set",
            *(["confounder_menu_decisions"] if menu_names else []),
            *(["baseline_variables"] if descriptive or phenotyping else []),
            *(["distribution_missing_policies"] if descriptive else []),
            *(["feature_variables", "cohort_membership_column"] if phenotyping else []),
            *(["feature_variables"] if prediction else []),
            "reader_display_labels",
            "comparator_applications",
            *(["literature_design_decisions"] if design_cards else []),
            "roster_decision_note",
            *(["population"] if request.population_concepts else []),
            "question_requirements",
            *(["effect_measure"] if len(family_effect_measures(request)) > 1 else []),
        ],
        "properties": {
            "schema_version": {"type": "string", "enum": [FAMILY_SPEC_SCHEMA_VERSION]},
            "family_id": {"type": "string", "enum": [request.family_id]},
            "adjustment_set": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "coding", "reference_level_index", "clinical_rationale"],
                    "properties": {
                        "name": _enum(covariate_names),
                        "coding": _enum(["continuous", "binary", "categorical"]),
                        "reference_level_index": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "clinical_rationale": {"type": "string"},
                    },
                },
            },
            **(
                {
                    "confounder_menu_decisions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "name",
                                "decision",
                                "exclusion_reason_code",
                                "rationale",
                            ],
                            "properties": {
                                "name": _enum(menu_names),
                                "decision": _enum(["include", "exclude"]),
                                "exclusion_reason_code": {
                                    "anyOf": [
                                        _enum(CONFOUNDER_EXCLUSION_REASONS),
                                        {"type": "null"},
                                    ]
                                },
                                "rationale": {"type": "string"},
                            },
                        },
                    }
                }
                if menu_names
                else {}
            ),
            **(
                {"baseline_variables": {"type": "array", "items": _enum(covariate_names)}}
                if descriptive or phenotyping
                else {}
            ),
            **(
                {"distribution_missing_policies": DistributionMissingPolicies.model_json_schema()}
                if descriptive else {}
            ),
            **(
                {
                    "feature_variables": {
                        "type": "array",
                        "items": _enum(feature_names or ["__no_selectable_feature__"]),
                    },
                }
                if phenotyping or prediction
                else {}
            ),
            **(
                {
                    "cohort_membership_column": {
                        "anyOf": [
                            _enum(list(request.membership_candidates) or ["__no_membership_flag__"]),
                            {"type": "null"},
                        ]
                    },
                }
                if phenotyping
                else {}
            ),
            "reader_display_labels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["key", "value"],
                    "properties": {"key": _enum(label_keys), "value": {"type": "string"}},
                },
            },
            "comparator_applications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["citation_key", "application"],
                    "properties": {
                        "citation_key": _enum(citation_keys),
                        "application": {"type": "string"},
                    },
                },
            },
            **(
                {
                    "literature_design_decisions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "dimension",
                                "citation_keys",
                                "disposition",
                                "rationale",
                            ],
                            "properties": {
                                "dimension": _enum(LITERATURE_DESIGN_DIMENSIONS),
                                "citation_keys": {
                                    "type": "array",
                                    "items": _enum(
                                        [card.citation_key for card in request.literature_design_cards]
                                    ),
                                },
                                "disposition": _enum(
                                    ["adopt", "adapt", "diverge", "not_applicable"]
                                ),
                                "rationale": {"type": "string"},
                            },
                        },
                    },
                }
                if design_cards
                else {}
            ),
            "roster_decision_note": {"type": "string"},
            **(
                {"population": _population_schema(request.population_concepts)}
                if request.population_concepts
                else {}
            ),
            "question_requirements": question_requirements_schema(
                request.variable_roster,
                effect_measures=_requirement_effect_measures(request),
            ),
            **(
                {
                    "effect_measure": {
                        "anyOf": [_enum(list(family_effect_measures(request))), {"type": "null"}]
                    }
                }
                if len(family_effect_measures(request)) > 1
                else {}
            ),
        },
    }
    if request.population_concepts:
        population_properties = schema["properties"]["population"]["anyOf"][0]["properties"]
        bind_population_spec_transport(
            schema.setdefault("$defs", {}), population_properties,
            concept_ids=request.population_concepts,
            stated=request.prediction_time_hours is None,
        )
    if typing_shadow_enabled():
        from ..planning.requirement_typing.intake import PROPOSALS_FIELD, typing_proposals_schema

        proposals, definitions = typing_proposals_schema()
        schema["properties"][PROPOSALS_FIELD] = proposals
        schema.setdefault("$defs", {}).update(definitions)
    # Keep the requirement owner's cross-field guidance in the provider schema.
    requirement_fields = schema["properties"]["question_requirements"]["items"]["properties"]
    concepts_description = requirement_fields["concepts"]["description"]
    strictify_json_schema(schema)
    requirement_fields["concepts"]["description"] = concepts_description
    try:
        assert_closed_json_schema(schema)
    except StrictJsonSchemaError as exc:
        raise ValueError(f"family spec schema is not closed: {exc}") from exc
    return StructuredOutputRequest.from_schema(name="family_plan_spec", schema=schema, strict=True)


def parse_family_plan_spec(
    raw: str, request: FamilySpecRequest, *, capture_typings: Callable[[object], None] | None = None,
) -> FamilyPlanSpec:
    """Parse one provider response and validate it against the sealed request.

    The host binds the envelope to the request sent in this call; copying an
    identity adds no authority. Saved specs use ``spec_from_mapping`` and
    ``validate_family_plan_spec`` instead, retaining their original binding.
    """

    return _bind_family_plan_spec(_family_spec_payload(raw), request, capture_typings=capture_typings)


def _family_spec_payload(raw: str) -> dict[str, Any]:
    payload = json.loads(str(raw or "").strip())
    if not isinstance(payload, dict):
        raise ValueError("family spec response root must be an object")
    return payload


def _bind_family_plan_spec(
    payload: dict[str, Any], request: FamilySpecRequest, *,
    capture_typings: Callable[[object], None] | None = None,
    pending_clauses: frozenset[int] = frozenset(),
) -> FamilyPlanSpec:
    shadow = typing_shadow_enabled()
    proposals: object = ()
    if shadow:
        from ..planning.requirement_typing.intake import PROPOSALS_FIELD

        payload = dict(payload)
        proposals = payload.pop(PROPOSALS_FIELD, ())
    rows, unbound = bind_requirement_quotes(
        payload.get("question_requirements"), request.research_question,
    )
    if isinstance(rows, list):
        extras = [
            {"type": "extra_forbidden", "loc": ("question_requirements", index, "extraction_issue"),
             "input": row["extraction_issue"]}
            for index, row in enumerate(rows)
            if isinstance(row, dict) and "extraction_issue" in row
        ]
        if extras:
            raise ValidationError.from_exception_data("FamilyPlanSpec", extras)
    spec = FamilyPlanSpec.model_validate(
        {
            **payload,
            **({"question_requirements": rows} if "question_requirements" in payload else {}),
            "schema_version": FAMILY_SPEC_SCHEMA_VERSION,
            "family_id": request.family_id,
            "request_sha256": request.request_sha256,
        }
    )
    if unbound:
        paths = [f"question_requirements[{index}].quote" for index, _ in unbound]
        mismatches = " ".join(
            f"{path}: {quote!r} does not identify a unique question span."
            for path, (_, quote) in zip(paths, unbound, strict=True)
        )
        anchors = requirement_quote_anchors(request.research_question)
        hint = f" Offered anchors: {json.dumps(anchors, ensure_ascii=False)}." if anchors else ""
        raise FamilySpecError(
            QUOTE_NOT_IN_QUESTION, f"{mismatches} {QUESTION_QUOTE_RULE}{hint}", path=paths[0],
        )
    spec = bind_family_spec_reader_labels(spec, request)
    validate_family_plan_spec(spec, request)
    if pending_clauses:
        spec = spec.model_copy(update={"question_requirements": [
            item.model_copy(update={"extraction_issue": INVALID_REQUIREMENT_CLAUSES})
            if index in pending_clauses else item
            for index, item in enumerate(spec.question_requirements)
        ]})
    if shadow and capture_typings is not None:
        capture_typings(proposals)
    return spec


class _QuestionRequirementSchemaRefusal(ValueError):
    """Schema errors with the family route's allowed keys for the retry."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        super().__init__("Question requirement schema validation failed.")
        self._records = records

    def errors(self) -> list[dict[str, Any]]:
        return self._records


class QuestionRequirementConfirmationRequired(StructuredResponseFailure):
    """Bounded extraction ended with a question requirement needing input."""

    def __init__(
        self, refusal: StructuredResponseFailure, *, reason_code: str, path: str, cause_code: str | None = None,
    ) -> None:
        super().__init__(refusal.attempts, role=refusal.role)
        self.reason_code = reason_code
        self.path = path
        self.easyicu_safe_diagnostic = ProgressivePlanCompileError(
            reason_code, "Clarify the unresolved requirement in the research question.",
            path=path, element="question_requirements", question_required=True, cause_code=cause_code,
        ).easyicu_safe_diagnostic


def _question_requirement_schema_feedback(
    exc: ValidationError, request: FamilySpecRequest
) -> list[dict[str, Any]]:
    records = exc.errors(include_url=False)
    extras = [
        record for record in records
        if record["type"] == "extra_forbidden" and record["loc"][:1] == ("question_requirements",)
    ]
    located = [
        record for record in records
        if record["type"] != "extra_forbidden" and record["loc"][:1] == ("question_requirements",)
    ]
    if not extras and not located:
        return []
    properties = question_requirements_schema(
        request.variable_roster, effect_measures=_requirement_effect_measures(request),
    )["items"]["properties"]
    for record in extras:
        parent = record["loc"][2:-1]
        if parent == ("gap",):
            keys = properties["gap"]["anyOf"][0]["properties"]
        elif not parent:
            keys = properties
        else:
            continue
        offending = str(record["loc"][-1])[:64] if record["loc"] else ""
        hint = (
            " Use 'concepts' (list) on the row, or 'gap.concept' inside gap."
            if not parent and offending == "concept"
            else ""
        )
        suffix = f" Offending key: {offending!r}.{hint}" if offending else ""
        record["msg"] = f"Remove the extra key. Allowed keys: {', '.join(sorted(keys))}.{suffix}"
    example = json.dumps({
        "kind": "analysis", "quote": "Report totals; audit completeness.",
        "aim_role": "secondary", "coverage": "plan", "clauses": ["Report totals", "audit completeness"],
        "id": "r1", "concepts": [], "deliverable_kinds": [], "analysis_exposures": [],
        "gap": None, "note": None, **({"effect_measure": None} if "effect_measure" in properties else {}),
    }, separators=(",", ":"))
    for record in located:
        record["msg"] += (
            f" Example: {example}. "
            "Copy one contiguous span of the actual question or use its offered @q anchor. "
            "Keep the valid requirements and their IDs in the response."
        )
        if _is_clause_refusal(record):
            record["msg"] += (
                " For a compound requirement, quote every part of the source in order."
            )
    return records


def _is_clause_refusal(issue: Mapping[str, Any]) -> bool:
    error = issue.get("ctx", {}).get("error")
    diagnostic = getattr(error, "easyicu_safe_diagnostic", {})
    return diagnostic.get("reason_code") == INVALID_REQUIREMENT_CLAUSES


def _retained_requirement_rows(
    payload: dict[str, Any], request: FamilySpecRequest,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Keep source-bound rows and remember any still requiring a quote correction."""
    rows, unbound = bind_requirement_quotes(
        payload.get("question_requirements"), request.research_question,
    )
    rejected = {index for index, _ in unbound}
    grounded = {}
    unresolved = {}
    roster = set(request.variable_roster)
    if isinstance(rows, list):
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or "extraction_issue" in row:
                continue
            try:
                item = QuestionRequirement.model_validate(row)
            except ValidationError as error:
                if not all(_is_clause_refusal(issue) for issue in error.errors()):
                    continue
                try:
                    item = QuestionRequirement.model_validate({**row, "clauses": []})
                except ValidationError:
                    continue
            if not set(item.concepts) <= roster:
                continue
            if index in rejected:
                unresolved[item.id] = row
            else:
                grounded[normalize_question_quote(item.quote)] = row
    return grounded, unresolved


def _restore_requirement_rows(
    payload: dict[str, Any], request: FamilySpecRequest,
    retained: dict[str, dict[str, Any]], unresolved: dict[str, dict[str, Any]],
) -> None:
    if not retained and not unresolved:
        return
    rows, _ = bind_requirement_quotes(payload.get("question_requirements", []), request.research_question)
    if not isinstance(rows, list):
        return
    quotes = {
        normalize_question_quote(row["quote"]) for row in rows
        if isinstance(row, dict) and isinstance(row.get("quote"), str)
    }
    ids = {row["id"] for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)}
    restored = [*rows, *(row for key, row in unresolved.items() if key not in ids)]
    ids.update(unresolved)
    for quote, row in retained.items():
        if quote in quotes:
            continue
        # IDs are local to the list. A retry can reuse the ID of a sibling it
        # omitted, so restore the source-bound row under an available ID.
        item_id = row["id"]
        if item_id in ids:
            item_id = next((f"r{i}" for i in range(1, MAX_QUESTION_REQUIREMENTS + 1) if f"r{i}" not in ids), item_id)
        restored.append({**row, "id": item_id})
        ids.add(item_id)
    payload["question_requirements"] = restored


def _partial_requirement_payload(
    payload: dict[str, Any], refusal: BaseException | None,
) -> tuple[dict[str, Any], frozenset[int]] | None:
    """Prepare a partial plan only for a grounded list with localized clause errors."""
    if isinstance(refusal, _QuestionRequirementSchemaRefusal):
        refusal = refusal.__cause__
    if not isinstance(refusal, ValidationError):
        return None
    rows = payload.get("question_requirements")
    pending: set[int] = set()
    for issue in refusal.errors(include_url=False):
        path = issue["loc"]
        if len(path) != 3 or path[0] != "question_requirements" or not _is_clause_refusal(issue):
            return None
        pending.add(path[1])
    if not pending or not isinstance(rows, list) or len(pending) >= len(rows):
        return None
    return {
        **payload,
        "question_requirements": [
            {**row, "clauses": []} if index in pending else row
            for index, row in enumerate(rows)
        ],
    }, frozenset(pending)


def question_requirement_gap_feedback(
    spec: FamilyPlanSpec, *, request: FamilySpecRequest, context: ResearchContext,
    planning_contract_context: str, offered_families: Sequence[str],
) -> tuple[RepairFeedback, ...]:
    """Reconsider scientific gaps that lack host verification."""
    confirmed = capability_gap_confirmed_in_context(context)
    feedback = []
    for index, item in enumerate(spec.question_requirements):
        if item.gap is None or requirement_delivery_kinds(item) or (
            item.kind in DEFAULT_SECTION_BY_KIND
            and not item.concepts
            and item.gap.concept is None
        ):
            continue
        if (
            item.gap.requirement == "estimand_unsupported"
            and item.effect_measure
            and item.effect_measure not in family_effect_measures(request)
        ):
            # Spec validation already verified this family's estimand ceiling.
            continue
        check = check_capability_gap(
            item.gap, context=context, planning_contract_context=planning_contract_context,
        )
        if check.verification == "unverifiable" and confirmed:
            continue
        if check.verification != "verified":
            feedback.append(capability_gap_feedback(
                item.gap, check, offered_families=offered_families,
                path=f"question_requirements[{index}].gap",
            ))
    return tuple(feedback)


def check_question_requirement_gaps(
    spec: FamilyPlanSpec, repair: CapabilityGapRepair, feedback: tuple[RepairFeedback, ...],
    *, regressions: tuple[RepairFeedback, ...] = (),
) -> None:
    """Carry a rejected requirement from bounded spec repair to plan repair."""
    try:
        repair.check(feedback, regressions=regressions)
    except ProgressivePlanCompileError as error:
        if error.reason_code == "progressive_capability_gap_claim_unverified":
            for index, item in enumerate(spec.question_requirements):
                if error.path != f"question_requirements[{index}].gap" or item.gap is None:
                    continue
                facts = next(entry.facts for entry in feedback if entry.path == error.path)
                error.easyicu_question_requirement_gap = {
                    "requirement_id": item.id, "quote": item.quote, "kind": item.kind,
                    "deliverable_kinds": tuple(requirement_delivery_kinds(item, ignore_gap_concept=True)),
                    "clause_quotes": tuple(item.clauses),
                    **({"effect_measure": item.effect_measure} if item.effect_measure else {}),
                    "gap": item.gap.model_dump(mode="json"),
                    "host_verdict": facts["verification"], "host_fact": facts["verified_fact"],
                }
                break
        raise


def _requirement_coordinates(spec: FamilyPlanSpec) -> set[tuple[str, str]]:
    return {(item.quote.casefold(), item.kind) for item in spec.question_requirements}


def family_spec_response_shape(request: FamilySpecRequest) -> str:
    """The response contract in words, derived from the same sealed request.

    A route without strict-schema support receives it with the first request,
    so field names, closed values, and the coding rule are known before the
    first answer; every route receives it again as the retry reminder.
    """

    selectable = [item.name for item in request.selectable_candidates]
    features = [item.name for item in request.feature_candidates if item.selectable]
    lines = [
        "Exactly one JSON object with only these keys:",
        f'- "schema_version": "{FAMILY_SPEC_SCHEMA_VERSION}"',
        f'- "family_id": "{request.family_id}"',
    ]
    planner_roster = planner_selects_adjustment(request)
    # A proposed survival suite adjusts like a landmark association family.
    if request.family_id not in LANDMARK_FAMILY_IDS and request.suite_proposal is None:
        lines.append('- "adjustment_set": [] (this family fits no adjusted model)')
    else:
        if request.adjustment_selection == "exact":
            names = (
                f"exactly {json.dumps(list(request.exact_roster))} in this order, "
                "or [] to keep that sealed user-reviewed roster"
            )
        else:
            names = "one of " + json.dumps(selectable)
        lines.append(
            '- "adjustment_set": array of objects, each with exactly the keys '
            f'"name" ({names}), "coding" (one of that candidate\'s allowed_codings), '
            '"reference_level_index" (0-based index of the reference level, below the '
            "candidate's closed_domain_size, for binary or categorical coding; null for "
            'continuous coding), and "clinical_rationale" (one sentence, 16-500 characters)'
            + ("; at least one entry" if planner_roster and selectable else "")
        )
    if request.confounder_menu:
        menu_names = [item.name for item in request.confounder_menu]
        lines.append(
            '- "confounder_menu_decisions": array with exactly one object for each of '
            + json.dumps(menu_names)
            + ', each with exactly the keys "name", "decision" ("include" or "exclude"), '
            '"exclusion_reason_code" (null when included; one of '
            + json.dumps(list(CONFOUNDER_EXCLUSION_REASONS))
            + ' when excluded), and "rationale" (16-500 characters)'
        )
    if request.family_id in {DESCRIPTIVE_FAMILY_ID, PHENOTYPING_FAMILY_ID}:
        lines.append('- "baseline_variables": array of distinct names from ' + json.dumps(selectable))
    if request.family_id == DESCRIPTIVE_FAMILY_ID:
        lines.extend([
            '  Use [] when no baseline summaries are requested; eligibility-only variables do not require Table 1.',
            '- "distribution_missing_policies": object with exactly "denominator_policy" '
            '(all_declared_rows or observed_outcome_rows), "missing_exposure_policy" and '
            '"missing_outcome_policy" (each fail_closed or exclude_from_denominator). '
            'Use observed_outcome_rows exactly when missing_outcome_policy is exclude_from_denominator. '
            'Excluded missing values are counted and reported; missing outcomes remain in cohort audits. '
            'Choose explicitly before review; metadata-only zero counts do not prove completeness.',
        ])
    if request.family_id in {PHENOTYPING_FAMILY_ID, PREDICTION_FAMILY_ID}:
        lines.append(
            '- "feature_variables": array of at least two distinct names from '
            + json.dumps(features)
            + (
                ", including at least one column of every accepted primary input"
                if request.accepted_feature_groups
                else ""
            )
        )
        # State the roster bound the validator applies when the offered
        # candidates can exceed it, so a broad roster is trimmed on the first
        # draft instead of after a refusal.
        budget = fit_roster_budget(request)
        describes = request.family_id == PHENOTYPING_FAMILY_ID
        offered = len(features) + (
            len(selectable) + (1 if request.membership_candidates else 0) if describes else 0
        )
        if offered > budget or len(features) > MAX_FIT_FEATURES:
            fixed = "the row identity and the outcome" if request.outcome else "the row identity"
            lines.append(
                f"  The design names at most {design_field_max_length('required_variables')} "
                f"variables, {fixed} included: "
                + (
                    f"feature_variables (at most {MAX_FIT_FEATURES}), baseline_variables and any "
                    f"cohort_membership_column together name at most {budget}"
                    if describes
                    else f"at most {min(budget, MAX_FIT_FEATURES)} feature_variables"
                )
                + "; keep the most informative."
            )
    if request.family_id == PHENOTYPING_FAMILY_ID:
        lines.append(
            '- "cohort_membership_column": one of '
            + json.dumps(list(request.membership_candidates))
            + " or null"
        )
    selects_variables = request.family_id in {
        DESCRIPTIVE_FAMILY_ID,
        PHENOTYPING_FAMILY_ID,
        PREDICTION_FAMILY_ID,
    } or planner_roster
    label_keys = [*request.required_reader_label_keys, *request.level_label_keys]
    example_key = next((key for key in label_keys if "_" in key), label_keys[0] if label_keys else "")
    lines.append(
        '- "reader_display_labels": array of {"key": ..., "value": ...} objects giving a '
        "concise clinical label for each of "
        + json.dumps(label_keys)
        + (" and for every variable you select" if selects_variables else "")
        + (
            "; write it from the sealed variable description, because a value that only "
            f'restates its key (such as "{example_key.replace("_", " ")}" for {example_key}) '
            "is rejected"
            if example_key
            else ""
        )
    )
    lines.append(
        '- "comparator_applications": array of {"citation_key": ..., "application": ...} '
        "objects, exactly one for each of "
        + json.dumps(list(request.direct_comparator_literature_keys))
    )
    if request.literature_design_cards:
        lines.append(
            '- "literature_design_decisions": array of {"dimension": ..., "citation_keys": '
            '[...], "disposition": ..., "rationale": ...} objects, exactly one for each of '
            + json.dumps(list(LITERATURE_DESIGN_DIMENSIONS))
            + '; "disposition" is one of ["adopt", "adapt", "diverge", "not_applicable"], '
            '"citation_keys" names only cards that state that dimension '
            + json.dumps(literature_design_card_keys_by_dimension(request))
            + ', and "rationale" is 12-800 characters'
        )
    lines.append('- "roster_decision_note": one or more sentences (8-1200 characters)')
    if request.population_concepts:
        lines.append(
            '- "population": null, or an object with exactly the keys "criteria", "inclusion", '
            '"exclusion" and "population_spec". Use population_spec for the complete typed '
            'population, retaining pending host age/stay bounds, with the other three lists empty. '
            'Its kinds need no concept column unless their own fields name one. For the legacy '
            'predicate representation set population_spec null; "criteria" is an array of 1-6 objects, each exactly '
            '{"criterion": "<2-160 characters, in the words that state it>", "concept_ids": '
            "[0-6 distinct names from "
            + json.dumps(list(request.population_concepts), ensure_ascii=False)
            + ']}; "inclusion" and "exclusion" are arrays of predicates, each exactly '
            + json.dumps(_population_predicate_shape(), ensure_ascii=False, separators=(",", ":"))
            + ", with only the value field its mode selects filled. Every criterion with "
            "concepts is applied by at least one predicate over one of them, and every "
            "predicate reads a concept that a criterion names. "
            + (
                _typed_population_response_contract(request)
                + population_spec_contract(request.population_concepts)
                + " A phenotyping membership-column filter must use the legacy representation; "
                "do not combine it with population_spec."
                if request.prediction_time_hours is None else
                "This request has a template-owned prediction risk set: population_spec must "
                "be null and any additional population must use the legacy representation."
            )
        )
    lines.append(
        question_requirements_shape(
            request.variable_roster, effect_measures=_requirement_effect_measures(request)
        )
    )
    if typing_shadow_enabled():
        from ..planning.requirement_typing.intake import typing_proposals_instruction

        lines.append(typing_proposals_instruction(include_schema=True))
    if len(family_effect_measures(request)) > 1:
        lines.append(
            '- "effect_measure": null (odds ratio) or one of '
            + json.dumps(list(family_effect_measures(request)))
        )
    return "\n".join(lines)




def _source_absolute_risk_scope(context: ResearchContext) -> str | None:
    """The absolute-risk population a revision's source plan bound, if any.

    The outline check reads the same binding (``validate_population_choice``).
    """

    from ..planning.population_requirements import context_population_requirements

    required = context_population_requirements(context)
    if required is None:
        return None
    return next(
        (
            population.population_scope
            for population in required.populations
            if population.output_product == "table:absolute_risk_context"
        ),
        None,
    )


def _with_host_stated_population(
    spec: FamilyPlanSpec, missing: Sequence[Any], *, context: ResearchContext,
) -> tuple[FamilyPlanSpec, tuple[Any, ...]]:
    """``spec`` with the host's statement of each unaccounted condition, and those statements.

    A typed population gains a ``condition_present`` criterion per condition.
    A legacy population, or none, gains the condition as a stated criterion and
    the predicate applying it, so the template keeps its own typed bounds.
    A words-only criterion quoting the condition is replaced by the host's
    statement under its own id, so the plan does not also list it as unapplied.
    A population that has no room left is returned unchanged.
    """

    from ..planning.family_spec.contract import SpecPopulation
    from ..planning.population_spec import PopulationSpec
    from ..planning.stated_population import host_statements, next_criterion_ids, quotes

    statements = host_statements(context, missing)
    population = spec.population
    if not statements:
        return spec, ()

    def restate(existing: list[Any], render: Any) -> tuple[list[Any], list[Any]]:
        kept, added = list(existing), []
        for statement in statements:
            at = next((i for i, item in enumerate(existing) if quotes(item, statement.quote)), None)
            if at is None:
                added.append(statement)
            else:
                kept[at] = render(statement, existing[at])
        return kept, added

    if population is not None and population.population_spec is not None:
        existing = list(population.population_spec.criteria)
        kept, added = restate(existing, lambda st, item: st.typed_criterion(item.id))
        ids = next_criterion_ids((item.id for item in existing), len(added))
        if len(ids) < len(added):
            return spec, ()
        updated = SpecPopulation(population_spec=PopulationSpec.model_validate({"criteria": [
            *(item if isinstance(item, dict) else item.model_dump(mode="json") for item in kept),
            *(item.typed_criterion(ident) for item, ident in zip(added, ids)),
        ]}))
    else:
        current = population.model_dump(mode="json") if population is not None else {}
        legacy = [SimpleNamespace(**item) for item in current.get("criteria", ())]
        kept, added = restate(legacy, lambda st, _item: st.legacy_criterion())
        criteria = [
            *(item if isinstance(item, dict) else vars(item) for item in kept),
            *(item.legacy_criterion() for item in added),
        ]
        inclusion = [*current.get("inclusion", ()), *(item.legacy_predicate() for item in statements)]
        if len(criteria) > 6 or len(inclusion) > 8:
            return spec, ()
        updated = SpecPopulation.model_validate({
            "criteria": criteria, "inclusion": inclusion, "exclusion": current.get("exclusion", []),
        })
    return spec.model_copy(update={"population": updated}), statements


def _mark_host_stated(draft: Any, statements: Sequence[Any]) -> Any:
    """Record the host-stated conditions on the draft's cohort, for the plan card."""

    materialization = draft.foundation
    foundation = materialization.foundation
    cohort = foundation.cohort.model_copy(update={"host_stated_population": [
        HostStatedCondition.model_validate(item.provenance()) for item in statements
    ]})
    return replace(draft, foundation=materialization.model_copy(update={
        "foundation": foundation.model_copy(update={"cohort": cohort}),
    }))


def run_family_spec_attempt(
    *,
    llm: Any,
    foundation_repair_llm: Any,
    attempt: ProgressivePlannerAttemptState,
    context: ResearchContext,
    article_context: ResearchContext,
    analysis_types: Sequence[str],
    variables: Sequence[str],
    action_ids: Sequence[str],
    allowed_citations: Sequence[str],
    direct_keys: Sequence[str],
    comparison_keys: Sequence[str],
    design_cards: Sequence[LiteratureDesignEvidenceCard] = (),
    allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None,
    know_how_context: str,
    planning_contract_context: str,
    enforce_article_contract: bool,
    required_primary_cohort_selection_mode: str | None,
    required_visualization_step: bool,
    reporting_source_keys: Sequence[str],
    resume_dependency_authority_sha256: str | None,
    checkpoint_emitter: ProgressivePlannerCheckpointEmitter,
    progress_callback: Optional[Callable[[Any], None]],
    max_parse_retries: int,
    max_compile_revisions: int,
    prompt_byte_limit: int,
    bind_outline: Callable[[ProgressivePlanOutline], ProgressivePlanOutline],
    validate_outline: Callable[[ProgressivePlanOutline, Sequence[str] | None, Sequence[str]], None],
    materialize_and_accept: Callable[
        [FamilySkeletonDraft], tuple[AnalysisPlan, ProgressivePlanCompileReceipt, ProgressivePlanSkeleton]
    ],
    capture_efficiency_metrics: Callable[[], None],
    outline_replan: OutlineReplan,
) -> AnalysisPlan:
    """One spec call, then a host-projected skeleton through the same gates.

    The Planner fills the family spec; the host template projects outline,
    foundation, and every step. Population and distribution refusals retain
    their bounded spec retry; label findings leave parsing with the projection
    and reach the label owner before publication. Outline authority and final
    acceptance run unchanged (injected by the Progressive agent). A rejected
    projection keeps the validator's own reason code and uses the shared bounded
    step/suffix repair lane. A request the host refuses stops the same way, so the run
    records the request's own reason code, and states that the Planner made no
    Provider call (``planner_provider_calls`` 0).
    """

    authority_covariates = AdjustmentSetAuthority.from_context(context).operational_covariates
    effective_variables = tuple(
        dict.fromkeys(
            [
                *variables,
                *(
                    name
                    for name in authority_covariates
                    if context.variable(name) is not None
                ),
            ]
        )
    )
    try:
        request = build_family_spec_request(
            context,
            analysis_types=analysis_types,
            variable_roster=effective_variables,
            allowed_literature_citation_keys=allowed_citations,
            direct_comparator_literature_keys=direct_keys,
            comparison_literature_keys=comparison_keys,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
            planning_contract_context=planning_contract_context,
            literature_design_cards=design_cards,
            cohort_concept_ids=progressive_cohort_concept_ids(context, effective_variables),
        )
    except FamilySpecError as exc:
        # The retained table can change only through a fresh, reviewed edit.
        baseline_conflict = exc.reason_code == "family_spec_accepted_baseline_unsatisfiable"
        error = ProgressivePlanCompileError(
            f"progressive_{exc.reason_code}", str(exc), path=exc.path or "family_spec",
            metrics={"planner_provider_calls": 0}, cause_code=exc.cause_code,
            element="baseline_table" if baseline_conflict else None,
            question_required=False if baseline_conflict else None,
        )
        if exc.stated_variable is not None:
            error.easyicu_safe_diagnostic["stated_variable"] = exc.stated_variable
        raise error from exc
    descriptions = {
        name: " ".join(
            part
            for part in (
                str(getattr(descriptor, "description", "") or ""),
                *(
                    str(item)
                    for item in (getattr(descriptor, "clinical_caveats", None) or ())[:2]
                ),
            )
            if part
        )
        for name in request.variable_roster
        if (descriptor := context.variable(name)) is not None
    }
    response_shape = family_spec_response_shape(request)
    schema = (
        family_spec_structured_output_request(request)
        if llm_supports_strict_json_schema(llm)
        else None
    )
    resolved_contract, revision_projection = project_plan_revision_prompt(planning_contract_context)
    elided_contract, elided_revision_projection = project_plan_revision_prompt(
        planning_contract_context, elide_superseded_replans=True,
    )
    prompt_blocks: list[PlannerPromptBlock] = []
    messages = family_spec_messages(
        request, context=article_context,
        variable_descriptions=descriptions,
        know_how_context=know_how_context,
        planning_contract_context=resolved_contract,
        elided_planning_contract_context=elided_contract,
        prompt_blocks=prompt_blocks,
        variable_description_authority=protected_planner_variable_names(context, planning_contract_context),
        # The written shape remains authority when no schema is attached.
        response_shape="" if schema is not None else response_shape,
    )
    if schema is not None and typing_shadow_enabled():
        from ..planning.requirement_typing.intake import typing_proposals_instruction

        messages[0] = replace(messages[0], content=(
            messages[0].content + "\n" + typing_proposals_instruction(include_schema=False)
        ))
    schema_bytes = schema.payload_bytes if schema is not None else 0
    prompt_request = project_planner_request(
        outline_replan.prompt(messages, prompt_blocks), prompt_blocks, byte_limit=prompt_byte_limit, schema_bytes=schema_bytes,
    )
    messages = prompt_request.messages
    message_bytes = prompt_request.metrics["message_bytes"]
    total_bytes = prompt_request.metrics["request_bytes"]
    if any(receipt["reason"] == "ancestor_replan_superseded"
           for receipt in prompt_request.metrics["prompt_projection_receipts"]):
        revision_projection = elided_revision_projection
    attempt.prompt_metrics.update(prompt_request.metrics)
    attempt.prompt_metrics["plan_revision_projection"] = revision_projection
    if total_bytes > prompt_byte_limit:
        raise ProgressivePlanCompileError(
            "progressive_prompt_budget_exceeded",
            f"family spec request uses {total_bytes} bytes; limit={prompt_byte_limit}",
            path="planner_request",
            metrics=prompt_request.metrics,
        )
    attempt.prompt_metrics = {
        **prompt_request.metrics,
        "planner_strategy": FAMILY_SPEC_STRATEGY,
        "requested_planner_strategy": FAMILY_SPEC_STRATEGY,
        "family_spec_fallback_reason": None,
        "family_id": request.family_id,
        "family_spec_request_sha256": request.request_sha256,
        "family_spec_structured_output_authority_sha256": (
            schema.authority_sha256 if schema is not None else None
        ),
        "message_payload_bytes": message_bytes,
        "structured_output_payload_bytes": schema_bytes,
        # No outline or foundation request is made on this path; the artifact
        # chain records those transport authorities as absent.
        "structured_output_authority_sha256": None,
        "total_bytes": total_bytes,
        "outline_request_payload_bytes": 0,
        "outline_schema_bytes": 0,
        "foundation_request_payload_bytes": 0,
        "foundation_schema_bytes": 0,
        "foundation_structured_output_authority_sha256": None,
        "selected_variable_count": len(variables),
        "selected_variable_roster": list(variables),
        "selected_variable_roster_sha256": canonical_sha256(list(variables)),
        "candidate_analysis_types": list(analysis_types),
        "selected_scientific_action_ids": list(action_ids),
        "foundation_cohort_owner": "family_template",
        "required_primary_cohort_selection_mode": required_primary_cohort_selection_mode,
        "required_visualization_step": required_visualization_step,
        "resume_dependency_authority_sha256": resume_dependency_authority_sha256,
        "compile_revision_count": 0,
        "step_materialization_count": 0,
        "host_step_materialization_count": 0,
        "step_materialization_payload_bytes": [],
        "step_materialization_schema_sha256": [],
        "step_materialization_attempt_payload_bytes": [],
        "step_materialization_attempt_schema_sha256": [],
        "suffix_revision_count": 0,
        "full_revision_count": 0,
        "suffix_request_payload_bytes": [],
        "plan_revision_projection": revision_projection,
        "foundation_plan_revision_projection": [],
    }

    outline_replan.project_metrics(attempt.prompt_metrics)

    def project_spec(spec: FamilyPlanSpec) -> FamilySkeletonDraft:
        builder = {
            BASELINE_ASSOCIATION_FAMILY_ID: build_baseline_association_skeleton,
            DESCRIPTIVE_FAMILY_ID: build_descriptive_skeleton,
            PHENOTYPING_FAMILY_ID: build_phenotyping_skeleton,
            PREDICTION_FAMILY_ID: build_prediction_skeleton,
            LANDMARK_SURVIVAL_FAMILY_ID: build_landmark_survival_skeleton,
            LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID: build_landmark_continuous_survival_skeleton,
            FIXED_WINDOW_TRAJECTORY_FAMILY_ID: build_fixed_window_trajectory_skeleton,
            SOURCE_FEASIBILITY_FAMILY_ID: build_source_feasibility_skeleton,
        }.get(request.family_id, build_landmark_association_skeleton)
        try:
            if builder is build_landmark_association_skeleton:
                draft = builder(
                    request, spec, bind_outline=bind_outline,
                    source_absolute_risk_scope=_source_absolute_risk_scope(article_context),
                )
            else:
                draft = builder(request, spec, bind_outline=bind_outline)
        except FamilySpecError as exc:
            raise ProgressivePlanCompileError(
                f"progressive_{exc.reason_code}", str(exc), path=exc.path or "family_spec",
            ) from exc
        draft = reconcile_population_grouping(draft, context=context, spec=spec)
        outline = draft.outline
        if draft.foundation.outline_sha256 != canonical_sha256(outline.model_dump(mode="json")):
            raise ProgressivePlanCompileError(
                "progressive_foundation_outline_digest_mismatch",
                "family template foundation did not bind the validated outline digest",
                path="outline_sha256",
            )
        defer_foundation_label_repair(
            lambda: validate_foundation(draft.foundation.foundation, outline)
        )
        return draft

    def validate_foundation(foundation: ProgressivePlanFoundation, outline: ProgressivePlanOutline) -> None:
        require_robustness_intent = robustness_intent_required(
            context,
            article_context=article_context,
            outline_analysis_type=outline.analysis_type,
            enforce_article_contract=enforce_article_contract,
        )
        # Population findings retain their spec retry. Label-only findings
        # leave parsing with the projection, for the targeted repair owner.
        validate_progressive_foundation(
            foundation,
            context=context,
            analysis_type=outline.analysis_type,
            require_robustness_intent=require_robustness_intent,
            robustness_replay_required=any(
                step.module_id == "robustness_replay" for step in outline.steps
            ),
            required_binary_display_label_scopes=required_binary_display_label_scopes(
                context, outline.steps,
            ),
            required_reader_display_label_keys=required_reader_display_label_keys(
                context, outline.design_selection,
            ),
        )

    def compile_draft_prefixes(draft: FamilySkeletonDraft) -> tuple[ProgressivePrefixState, ...]:
        # Keep compile-time policy findings inside the same bounded spec retry
        # as schema/foundation findings, before publishing an accepted checkpoint.
        states = []
        state = ProgressivePrefixState()
        for materialization in draft.materializations:
            state = compile_progressive_prefix(
                state, materialization,
                outline=draft.outline,
                foundation=draft.foundation.foundation,
                context=context,
                allowed_literature_citation_keys=allowed_citations,
                allowed_know_how_decisions=allowed_know_how_decisions,
                reporting_method_source_keys=reporting_source_keys,
            )
            states.append(state)
        return tuple(states)

    def retryable_parse_error(exc: Exception) -> bool:
        # JSON, Pydantic and family/question validation errors derive from
        # ValueError. Only located refusals the small spec can repair belong
        # here; unrelated host/compiler defects must retain their own failures.
        return isinstance(exc, ValueError) and (
            not isinstance(exc, ProgressivePlanCompileError)
            or exc.reason_code in {
                "progressive_population_quote_not_verbatim",
                "progressive_population_first_stay_scope_conflict",
                "progressive_capability_gap_claim_unverified",
                CAPABILITY_GAP_CONFIRMATION_REQUIRED,
                "progressive_question_requirement_repair_regression",
                "progressive_distribution_spec_invalid",
                "progressive_distribution_missingness_authority_invalid",
                "progressive_question_named_exposure_demoted",
                "progressive_question_exposure_choice_ungrounded",
                "progressive_stated_population_condition_missing",
                "declared_exposure_level_empty",
            }
        )

    # The signed fitting coordinates anchor the trajectory design.
    sealed = request.sealed_trajectory
    question_anchors = tuple(sealed.coordinate_concepts) if sealed else None
    parse_attempts = 0
    offered_families = tuple(dict.fromkeys((request.family_id, *analysis_types)))
    gap_repair = CapabilityGapRepair(offered_families, progress_callback, limit=max_parse_retries)
    parse_limit = gap_repair.transport_retries(llm)
    attempt.prompt_metrics["capability_gap_repair"] = gap_repair.loop.receipt
    protected_requirements: set[tuple[str, str]] = set()
    protected_plan_claims: set[tuple[str, str]] = set()
    retained_rows: dict[str, dict[str, Any]] = {}
    unresolved_rows: dict[str, dict[str, Any]] = {}
    last_payload: dict[str, Any] = {}

    try:
        decided_exposures = exposure_arrangement_decisions(context)
    except QuestionRequirementsError:
        # The requirement outcome owner refuses a malformed record itself.
        decided_exposures = ()

    def parse_spec(
        raw: str, *, partial: tuple[dict[str, Any], frozenset[int]] | None = None,
    ) -> tuple[FamilyPlanSpec, FamilySkeletonDraft, object]:
        nonlocal parse_attempts, last_payload
        parse_attempts += 1
        staged_typings: object = ()

        def capture_typings(proposals: object) -> None:
            nonlocal staged_typings
            staged_typings = proposals

        try:
            if partial is None:
                last_payload = _family_spec_payload(raw)
                _restore_requirement_rows(last_payload, request, retained_rows, unresolved_rows)
            payload, pending = partial if partial is not None else (last_payload, frozenset())
            spec = _bind_family_plan_spec(
                payload, request, capture_typings=capture_typings, pending_clauses=pending,
            )
            ungrounded_choices = {
                item.id: list(item.analysis_exposures)
                for item in spec.question_requirements
                if (item.coverage == "needs_choice" or len(item.analysis_exposures) > 1)
                and not quote_names_competing_exposures(
                    item.quote,
                    item.analysis_exposures,
                    requirements=spec.question_requirements,
                    named=request.question_named_concepts,
                )
            }
            if ungrounded_choices:
                if parse_attempts <= parse_limit:
                    raise ProgressivePlanCompileError(
                        "progressive_question_exposure_choice_ungrounded",
                        f"Only a requirement whose quote names two or more competing exposures "
                        f"may use coverage='needs_choice' or multiple analysis_exposures; "
                        f"{ungrounded_choices} does not name competing exposures. Use "
                        "analysis_exposures=[] and the appropriate typed kind/coverage instead.",
                        path="question_requirements",
                    )
                attempt.prompt_metrics["question_exposure_choice_ungrounded_fallback"] = ungrounded_choices
            choices = {
                item.id: list(exposures)
                for item in spec.question_requirements
                if item.coverage != "needs_choice" and (exposures := question_analysis_exposures(
                    item, spec.question_requirements,
                    sealed=(request.primary_exposure, request.outcome),
                    named=request.question_named_concepts,
                ))
                # The researcher already chose to analyse only the primary
                # exposure (B29): the other mention stays a definition.
                and not any(
                    row.option == "only_primary" and row.answers(exposures)
                    for row in decided_exposures
                )
            }
            if choices:
                if parse_attempts <= parse_limit:
                    raise ProgressivePlanCompileError(
                        "progressive_question_named_exposure_demoted",
                        f"The question asks to analyse these exposures together: {choices}. "
                        "A definition-only mention is not an exposure analysis. This family "
                        "binds one primary exposure. Carry a supported additional analysis, "
                        "or retain all exposures in analysis_exposures and use coverage "
                        "needs_choice so the plan review asks the user which to analyse. "
                        "Preserve the question's stated priorities.",
                        path="question_requirements",
                    )
                # Exhausting a parse budget must not leave an opaque dead end.
                # Keep the original claim; the coverage owner records the
                # explicit choice and blocks approval until the user resolves it.
                attempt.prompt_metrics["question_exposure_choice_fallback"] = choices
            host_stated: tuple[Any, ...] = ()
            missing = (
                stated_population_unaccounted(
                    spec.population, context=context,
                    spec=spec.population.population_spec if spec.population is not None else None,
                )
                if required_primary_cohort_selection_mode != "all_input_rows" else ()
            )
            if missing:
                from ..planning.stated_population import missing_condition_instruction

                if parse_attempts <= parse_limit:
                    raise ProgressivePlanCompileError(
                        "progressive_stated_population_condition_missing",
                        missing_condition_instruction(missing), path="population.population_spec",
                    )
                # The attempts are spent: the host states the question's condition
                # itself, recorded on the cohort for the plan card (S1757).  A
                # statement the family cannot hold leaves the Planner's spec as it
                # is, recorded, like the exposure-choice fallback: the review
                # then names the condition the plan selects on nowhere (S1743)
                # on a card that offers a fresh plan (S1758).
                stated_spec, host_stated = _with_host_stated_population(spec, missing, context=context)
                try:
                    if not host_stated:
                        raise FamilySpecError(
                            "family_spec_population_full",
                            "the population has no room for the condition", path="population",
                        )
                    validate_family_plan_spec(stated_spec, request)
                except FamilySpecError as exc:
                    host_stated = ()
                    attempt.prompt_metrics["host_stated_population_unplaced"] = [
                        {"quote": item.quote, "concepts": list(item.concepts),
                         "reason": getattr(exc, "reason_code", "family_spec_error")}
                        for item in missing
                    ]
                else:
                    spec = stated_spec
                    attempt.prompt_metrics["host_stated_population_conditions"] = [
                        item.provenance() for item in host_stated
                    ]
            draft = project_spec(spec)
            if host_stated:
                draft = _mark_host_stated(draft, host_stated)
            validate_outline(draft.outline, question_anchors, request.variable_roster)
            try:
                compile_draft_prefixes(draft)
            except ProgressivePlanCompileError as exc:
                # A refusal the small spec can repair retries the spec here.
                # Any other located step refusal belongs to the shared
                # Progressive step/suffix repair lane, which recompiles below.
                if retryable_parse_error(exc):
                    raise
            feedback = question_requirement_gap_feedback(
                spec, request=request, context=context,
                planning_contract_context=planning_contract_context, offered_families=offered_families,
            )
            coordinates = _requirement_coordinates(spec)
            plan_claims = {(item.quote.casefold(), item.kind) for item in spec.question_requirements
                           if item.coverage == "plan"}
            missing = (protected_requirements - coordinates) | (protected_plan_claims - plan_claims)
            regressions = tuple(
                RepairFeedback("progressive_question_requirement_repair_regression", "question_requirements",
                               {"quote": quote, "kind": kind})
                for quote, kind in sorted(missing)
            )
            if feedback and not regressions:
                contradicted_paths = {item.path for item in feedback if item.facts["verification"] == "unverified"}
                protected_requirements.update(
                    (item.quote.casefold(), item.kind) for index, item in enumerate(spec.question_requirements)
                    if f"question_requirements[{index}].gap" not in contradicted_paths
                )
                protected_plan_claims.update(plan_claims)
            check_question_requirement_gaps(spec, gap_repair, feedback, regressions=regressions)
            return spec, draft, staged_typings
        except ValueError as exc:
            if not retryable_parse_error(exc):
                raise
            # The located rejection comes first so even a quote beyond the
            # bounded response head is diagnosable. The shared capture owner
            # requires explicit opt-in and keeps redacted, private files only.
            # Reserve room for the response even if the allowed source is long.
            rejection = f"{getattr(exc, 'path', '')}: {exc}"[:1000]
            _dump_raw(
                f"{rejection}\n\nRejected response:\n{raw}",
                "family_spec_rejected",
            )
            feedback = _question_requirement_schema_feedback(exc, request) if isinstance(exc, ValidationError) else []
            quote_refusal = isinstance(exc, FamilySpecError) and exc.reason_code == QUOTE_NOT_IN_QUESTION
            if feedback or quote_refusal:
                grounded, unresolved = _retained_requirement_rows(payload, request)
                retained_rows.update(grounded)
                for row in grounded.values():
                    unresolved_rows.pop(row["id"], None)
                unresolved_rows.update(unresolved)
            if feedback:
                raise _QuestionRequirementSchemaRefusal(feedback) from exc
            raise

    try:
        spec, draft, staged_typings = call_llm_with_structured_retry(
            llm,
            messages,
            parser=parse_spec,
            retryable_parse_error=retryable_parse_error,
            role=FAMILY_SPEC_ROLE,
            max_retries=parse_limit,
            max_tokens=FAMILY_SPEC_MAX_OUTPUT_TOKENS,
            temperature=0.2,
            include_failed_response_on_retry=True,
            progress_callback=gap_repair.on_progress,
            structured_output=schema,
            format_reminder=response_shape,
        )
    except StructuredResponseFailure as refusal:
        cause = refusal.__cause__
        if isinstance(cause, FamilySpecError) and cause.reason_code == QUOTE_NOT_IN_QUESTION:
            raise QuestionRequirementConfirmationRequired(
                refusal, reason_code=cause.reason_code, path=cause.path,
            ) from cause
        partial = _partial_requirement_payload(last_payload, cause)
        if partial is None:
            if isinstance(cause, _QuestionRequirementSchemaRefusal):
                records = cause.errors()
                if all(record["loc"][:1] == ("question_requirements",) for record in records):
                    last = refusal.attempts[-1]
                    raise QuestionRequirementConfirmationRequired(
                        refusal, reason_code=last.reason_code or "question_requirement_extraction_invalid",
                        path=".".join(str(part) for part in records[0]["loc"]),
                    ) from cause
            raise
        try:
            spec, draft, staged_typings = parse_spec("", partial=partial)
        except FamilySpecError as error:
            if error.reason_code == QUOTE_NOT_IN_QUESTION:
                raise QuestionRequirementConfirmationRequired(
                    refusal, reason_code=error.reason_code, path=error.path,
                ) from cause
            if error.path.split("[", 1)[0] == "question_requirements":
                raise QuestionRequirementConfirmationRequired(
                    refusal, reason_code=INVALID_REQUIREMENT_CLAUSES,
                    path=f"question_requirements[{min(partial[1])}].clauses", cause_code=error.reason_code,
                ) from cause
            raise

    def foundation_repaired(item: ProgressiveFoundationMaterialization) -> None:
        nonlocal draft
        draft = replace(draft, foundation=item)
        attempt.foundation = item

    attempt.foundation = draft.foundation
    run_with_foundation_label_repair(
        lambda current: validate_foundation(current, draft.outline),
        foundation_repair_llm, materialization=draft.foundation, context=context,
        analysis_type=draft.outline.analysis_type, retained=(),
        prompt_metrics=attempt.prompt_metrics, revision_base=0,
        revision_limit=max_compile_revisions, progress_callback=progress_callback,
        resumed=False, on_repaired=foundation_repaired,
    )
    capture_efficiency_metrics()
    attempt.prompt_metrics["family_spec_sha256"] = canonical_sha256(
        spec.model_dump(mode="json")
    )
    attempt.prompt_metrics["family_spec_adjustment_set"] = [
        item.name for item in spec.adjustment_set
    ]
    # Retain proposals for review even when the executable roster is host-bound.
    attempt.prompt_metrics["family_spec_roster_decision_note"] = spec.roster_decision_note
    attempt.prompt_metrics["family_spec_bound_adjustment_set"] = (
        resolved_confounder_menu_roster(request, spec)
        if request.adjustment_selection == "exact"
        else [item.name for item in spec.adjustment_set]
    )
    if request.confounder_menu:
        attempt.prompt_metrics["family_spec_confounder_menu_decisions"] = [
            item.model_dump(mode="json") for item in spec.confounder_menu_decisions
        ]
    # What the question asks beyond the design, judged once the plan exists,
    # and that the plan's steps are the family template's.
    attempt.question_requirements = list(spec.question_requirements)
    attempt.family_template = True

    from ..planning.family_spec.landmark_categorical_template import association_analysis_omissions

    attempt.prompt_metrics["family_spec_analysis_omissions"] = [
        item.model_dump(mode="json") for item in association_analysis_omissions(draft, context, request)
    ]
    outline = draft.outline
    attempt.outline = outline
    attempt.foundation = None
    attempt.materializations = []
    outline_sha256 = canonical_sha256(outline.model_dump(mode="json"))
    attempt.prompt_metrics["outline_sha256"] = outline_sha256
    checkpoint_emitter.emit(
        stage="outline",
        outline=outline,
        foundation=None,
        materializations=[],
        prompt_metrics=attempt.prompt_metrics,
    )
    require_robustness_intent = robustness_intent_required(
        context,
        article_context=article_context,
        outline_analysis_type=outline.analysis_type,
        enforce_article_contract=enforce_article_contract,
    )
    foundation_materialization = draft.foundation
    if require_robustness_intent and any(
        step.module_id == "robustness_replay" for step in outline.steps
    ):
        # Landmark-spline robustness is projection-only (contrasts + linear
        # sensitivity + complete-case documentation) and cannot execute cohort
        # re-fits; never lock a cohort-axis menu variant its owner cannot run.
        allow_cohort_variants = request.family_id != LANDMARK_SPLINE_FAMILY_ID
        variant_limitations: list[dict[str, str]] = []
        if not allow_cohort_variants:
            variant_limitations.append(
                {
                    "axis": "cohort",
                    "reason_code": "projection_only_robustness_owner",
                    "note": (
                        "Skipped host cohort-axis robustness variant because "
                        "the landmark-spline robustness owner projects signed "
                        "spline/linear outputs rather than replaying cohort exclusions."
                    ),
                }
            )
            attempt.prompt_metrics["family_spec_robustness_variant_limitations"] = (
                variant_limitations
            )
        foundation_materialization = fill_foundation_variants(
            foundation_materialization,
            context=context,
            outline=outline,
            allow_cohort_variants=allow_cohort_variants,
        )
        draft = replace(draft, foundation=foundation_materialization)
    attempt.foundation = foundation_materialization
    checkpoint_emitter.emit(
        stage="foundation",
        outline=outline,
        foundation=foundation_materialization,
        materializations=[],
        prompt_metrics=attempt.prompt_metrics,
    )
    # The shared Progressive lane compiles host candidates and repairs only
    # rejected steps or an unaccepted suffix; no second retry owner lives here.
    plan, receipt, skeleton = materialize_and_accept(draft)
    attempt.skeleton = skeleton
    attempt.compile_receipt = receipt
    attempt.prompt_metrics["final_skeleton_sha256"] = receipt.skeleton_sha256
    attempt.prompt_metrics["compiled_plan_sha256"] = receipt.analysis_plan_sha256
    capture_efficiency_metrics()
    attempt.question_requirement_typings = staged_typings
    return plan


def sealed_result_families_for_planning(
    context: ResearchContext, planner_strategy: str, planning_contract_context: str,
) -> frozenset[str]:
    """Keep an adopted or signed survival design on its promised template.

    A missing coordinate used to make family lookup return None, silently
    sending a signed run through outline planning. Refuse before any Provider
    call, naming the coordinate its owner must supply. An adopted declaration
    also needs the host's signed disclosure; it cannot become a new proposal.
    """
    sealed = sealed_survival_suite_coordinates(planning_contract_context)
    continuous = sealed_continuous_survival_suite_coordinates(planning_contract_context)
    constraints = context_data_constraints(context)
    confirmations = constraints.get("confirmations") or {}
    adopted = isinstance(confirmations, Mapping) and confirmations.get("plan_timing_landmark_24h") is True
    design = constraints.get("analysis_design") or {}
    adopted = adopted and isinstance(design, Mapping) and design.get("analysis_family") == "survival"
    if sealed is None and continuous is None and not adopted:
        return sealed_result_families(planning_contract_context)

    def refuse(path: str, message: str, *, identity: bool = False) -> None:
        raise ProgressivePlanCompileError(
            "progressive_identity_column_ambiguous" if identity
            else "progressive_family_spec_survival_coordinate_unavailable",
            message, path=path, metrics={"planner_provider_calls": 0},
        )

    identities = context.cohort.id_columns
    if len(identities) != 1 or context.variable(identities[0]) is None:
        refuse("cohort.id_columns", "the signed survival template needs one published analysis-unit identity", identity=True)
    if (sealed is None) == (continuous is None):
        refuse("planning_contract_context.sealed_suite", "the adopted survival design needs exactly one host-signed suite disclosure")
    suite = sealed if sealed is not None else continuous
    exposure = sealed.exposure_status_column if sealed is not None else continuous.exposure_column
    for path, actual, expected in (
        ("primary_exposure", context.primary_exposure, exposure),
        ("target_outcome", context.target_outcome, suite.event_column),
    ):
        if actual != expected:
            refuse(path, f"the signed survival template requires {path}={expected!r}")
    for name in suite.source_columns:
        if context.variable(name) is None:
            refuse(f"variables.{name}", f"the signed survival template is missing its published source column {name!r}")
    if family_template_id_for_context(
        context, analysis_types=("survival",), planning_contract_context=planning_contract_context,
    ) is None:
        refuse("variables", "the signed survival template needs closed exposure and event domains")
    if planner_strategy != FAMILY_SPEC_STRATEGY:
        raise ProgressivePlanCompileError(
            "progressive_family_template_required",
            f"the signed survival suite must be planned by {FAMILY_SPEC_STRATEGY}",
            path="planner_strategy", metrics={"planner_provider_calls": 0},
        )
    return sealed_result_families(planning_contract_context)


def family_spec_fallback_reason(
    context: ResearchContext,
    *,
    analysis_types: Sequence[str],
    resume_checkpoint: ProgressivePlannerCheckpoint | None,
    stop_after_outline: bool,
    planning_contract_context: str = "",
) -> str | None:
    """Return why the family-spec strategy must yield to Progressive v2, or None."""

    if resume_checkpoint is not None:
        return "development_resume_checkpoint_uses_progressive_v2"
    if stop_after_outline:
        return "design_canary_uses_progressive_v2"
    sealed_result_families_for_planning(context, FAMILY_SPEC_STRATEGY, planning_contract_context)
    from ..planning.trajectory_design_support import unsupported_trajectory_design
    if "trajectory_clustering" in analysis_types and unsupported_trajectory_design(
        context.research_question, getattr(context.user_preferences, "preferred_methods", "") or "",
    ):
        # The request owner returns a typed refusal before Provider use.
        return None
    family_id = family_template_id_for_context(
        context, analysis_types=analysis_types,
        planning_contract_context=planning_contract_context,
    )
    if family_id is None:
        return "no_family_template_for_context"
    if _stated_subgroups_need_outline(context, family_id, planning_contract_context):
        return "family_template_stated_subgroup_requires_outline"
    try:
        request = build_family_spec_request(
            context, analysis_types=analysis_types,
            variable_roster=[variable.name for variable in context.variables],
            allowed_literature_citation_keys=(),
            planning_contract_context=planning_contract_context,
        )
    except FamilySpecError:
        # Preserve the owner's typed refusal for an invalid request.
        return None
    if _template_sealed_for_run(family_id, planning_contract_context):
        # A host-sealed owner (a fail-closed feasibility decision, a signed
        # suite) defines this run's result; Progressive v2 must not replan it
        # because the question also named outcomes the sealed result omits.
        return None
    if set(context.cohort.requested_outcome_columns or ()) - set(request.covered_outcome_columns):
        return "family_template_requested_outcomes_not_supported"
    return None


def _stated_subgroups_need_outline(
    context: ResearchContext, family_id: str, planning_contract_context: str,
) -> bool:
    """Whether a stated subgroup needs a step this family template never drafts.

    The descriptive template reports its outcome in each level of the study's
    exposure, which answers a subgroup that is that exposure. The baseline
    template binds supported typed modifiers itself, and the landmark template
    binds closed-level ones. Other subgroups plan through the outline, where the family subgroup owner can
    be added while the accepted-baseline gate keeps the original Table 1
    grouping and rows, except where only the template plans the primary (a
    static prediction): scientific review then stops on
    the subgroup no route can answer.
    """

    from ..planning.adjustment_authority import context_stated_variables
    from ..planning.question_requirements import concept_relatives

    # A reading without an available concept is a review finding either way.
    subgroups = [
        item for item in context_stated_variables(context, "stated_subgroups")
        if item.concept and item.source_status == "available"
    ]
    if not subgroups or family_id in {PREDICTION_FAMILY_ID, BASELINE_ASSOCIATION_FAMILY_ID} or _template_sealed_for_run(
        family_id, planning_contract_context,
    ):
        return False
    if family_id == LANDMARK_CATEGORICAL_FAMILY_ID:
        # The landmark template binds closed-level modifiers; anything else
        # keeps the outline route rather than stopping on the template.
        from ..planning.family_spec.request import _association_subgroups

        try:
            _association_subgroups(context, [item.name for item in context.variables])
        except FamilySpecError:
            return True
        return False
    exposure = str(context.primary_exposure or "").strip()
    relatives = concept_relatives(context)
    return not (family_id == DESCRIPTIVE_FAMILY_ID and exposure and all(
        exposure in relatives(item.concept) for item in subgroups
    ))


def _template_sealed_for_run(family_id: str, planning_contract_context: str) -> bool:
    """Whether the host sealed this template's owner for the current run."""

    sealed = {
        SOURCE_FEASIBILITY_FAMILY_ID: sealed_feasibility_coordinates,
        FIXED_WINDOW_TRAJECTORY_FAMILY_ID: sealed_trajectory_suite_coordinates,
        LANDMARK_SURVIVAL_FAMILY_ID: sealed_survival_suite_coordinates,
        LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID: sealed_continuous_survival_suite_coordinates,
    }.get(family_id)
    return sealed is not None and sealed(planning_contract_context) is not None


def family_result_stop(
    context: ResearchContext,
    *,
    families: Sequence[str],
    planner_strategy: str,
    planning_contract_context: str,
    outline_selected: bool = False,
) -> ProgressivePlanCompileError:
    """Progressive v2's stop for families whose result contract it cannot write.

    It names this strategy when the run uses another one and a host template
    plans these families.
    """

    templated = (
        planner_strategy != FAMILY_SPEC_STRATEGY
        and family_template_id_for_context(
            context,
            analysis_types=families,
            planning_contract_context=planning_contract_context,
        )
        is not None
    )
    reason, message = family_result_stop_reason(
        families,
        template_strategy=FAMILY_SPEC_STRATEGY if templated else None,
        outline_selected=outline_selected,
    )
    missing = (
        missing_survival_followup(context)
        if reason == "progressive_family_result_contract_unwritable" else ()
    )
    if missing:
        message += "; this prepared input lacks the paired event or censoring time: " + ", ".join(missing)
    return ProgressivePlanCompileError(
        reason, message, path="analysis_type", concepts=missing,
        cause_code="required_concepts_unavailable" if missing else None,
    )


__all__ = [
    "FAMILY_SPEC_GUIDE",
    "FAMILY_SPEC_MAX_OUTPUT_TOKENS",
    "FAMILY_SPEC_ROLE",
    "FAMILY_SPEC_STRATEGY",
    "question_requirement_gap_feedback",
    "family_result_stop",
    "family_spec_fallback_reason",
    "family_spec_messages",
    "family_spec_response_shape",
    "family_spec_structured_output_request",
    "family_spec_user_prompt",
    "parse_family_plan_spec",
    "run_family_spec_attempt",
]
