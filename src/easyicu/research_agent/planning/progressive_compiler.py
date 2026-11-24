"""Compile a Progressive Planner skeleton into the existing AnalysisPlan.

The compiler owns only deterministic materialization.  It never relaxes an
``AnalysisPlan`` validator and it never invents an estimand.  Ambiguous choices
fail with a stable owner/reason/step coordinate so the Planner can replace the
unlocked suffix instead of rewriting an already-valid prefix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from pydantic import ValidationError

from ..concept_availability import (
    ConceptSourceUnavailableError,
    require_supported_variable_source,
)

from ..authority.declared_levels import closed_planning_levels_for, observed_levels_for
from ..canonical_json import canonical_sha256
from ..cohort.schema import materialized_input_column_authority
from ..contracts.association_execution import (
    ASSOCIATION_BINARY_SENSITIVITY_CAPABILITY_ID,
    ASSOCIATION_BINARY_SENSITIVITY_PARENT_PRODUCT,
)
from ..contracts.declared_product import PLAN_MATERIALIZABLE_TYPED_OUTPUT_KINDS
from ..contracts.cohort_summary import auxiliary_summary_product
from ..contracts.cohort_summary import DESCRIPTIVE_SUMMARY_ACTION, DESCRIPTIVE_SUMMARY_OUTPUTS
from ..contracts.claim_ceiling import DescriptiveClaimContract
from ..contracts.model_terms import AdjustmentProposal, ModelTermSpec, level_spelling
from ..contracts.ordered_stratified_spec import OrderedTrendUnsupported, ordered_trend_model_for
from ..contracts.functional_form import RCS_LINEAR_SENSITIVITY_METHODS
from ..contracts.phenotyping_features import PHENOTYPING_PRIMARY_ACTION, require_phenotyping_features
from ..contracts.model_tokens import (
    ASSOCIATION_OLS_ESTIMATOR,
    BINARY_ESTIMATOR_BY_EFFECT_MEASURE,
)
from ..contracts.primary_cohort import (
    HOST_BOUND_COHORT_METHOD,
    STUDY_POPULATION_PRODUCTS,
    locked_primary_cohort_product,
)
from ..contracts.product_identity import typed_product
from ..contracts.prediction_execution import prediction_bootstrap_method
from ..contracts.prediction_validation import external_validation_method
from ..contracts.prediction_subgroup import prediction_subgroup_method
from ..contracts.registered_event_labels import (
    RegisteredEventGroupLabels, display_level_code, event_grouping_columns,
)
from ..contracts.trajectory_design import REPEATED_ACTIONS
from ..contracts.trajectory_design import repeated_measure_compiled_method
from ..schema import (
    AnalysisPlan,
    AnalysisStep,
    ArtifactConsumptionContract,
    CohortDefinitionSpec,
    CohortEligibilityCriterion,
    ExposureOutcomeDistributionSpec,
    ExposureOutcomeRiskDifferenceContrast,
    MeasurementAuditProduct,
    MeasurementAuditSpec,
    KnowHowDecision,
    PlannedModelRequirement,
    ResearchContext,
    RobustnessReplayProduct,
    RobustnessReplaySpec,
    TableOneSpec,
    TableOneVariableSpec,
    PhenotypeComparisonSpec,
)
from ..research_context.typed import declared_domain_for_variable
from ..research_context.concept_population import context_data_constraints
from ..contracts.table_one_semantics import table_one_variable_kind as _table_one_variable_kind, validate_table_one_column_roles
from .analysis_types import (
    canonical_analysis_family,
    get_analysis_type,
    validate_host_authorized_analysis_family,
)
from .adjustment_authority import (
    ADJUSTED_ASSOCIATION_SUBGROUP_GUIDANCE,
    AdjustmentSetAuthority,
    host_proven_temporal_roles,
    stated_subgroup_columns,
)
from .cohort_contract import (
    CohortDefinition,
    CohortSchemaError,
    ConceptPredicate,
    TimeWindow,
    cohort_concept_id_scope,
    sealed_cohort_concept_ids,
    validate_cohort_definition,
)
from .cohort_identity import cohort_identity_columns
from .dependence_authority import (
    DescriptiveIntervalDecision,
    context_dependence_authority,
    descriptive_counts_only_required,
    descriptive_interval_decision,
)
from ..contracts.continuous_outcome_summary import continuous_summary_columns
from .exposure_group_reader_names import exposure_group_display_labels
from ..reporting.manuscript_labels import sealed_source_reader_labels
from .exposure_group_compile import ExposureGroupContrastError, validate_exposure_group_contrasts
from .distribution_authority import distribution_policy_issues
from .progressive_module_ids import descriptive_custom_module_allowed
from .literature_contract import LiteratureDesignBinding
from .method_literature import METHOD_CARDS, method_binding_support
from .ordinal_multi_outcome import resolve_ordered_trend_binding
from .population_compile import CompiledPopulation, compile_population
from .population_review import (
    adult_age_source_unverified,
    adult_population_accounted_for,
    explicit_adult_population,
)
from .population_provenance import names_first_stay_scope, typed_first_stay_scope
from .population_spec import (
    STUDY_WORDING_COHORT_FIELDS,
    PopulationSpec,
    PopulationSpecRefused,
    read_stated_population_spec,
    unquoted_criteria,
)
from .question_requirements import question_effect_measures
from .progressive_contract import (
    OmittedRenderStep,
    PROGRESSIVE_HOST_COMPILED_OUTPUTS,
    ProgressiveCompiledStepReceipt,
    ProgressiveCohortIntent,
    ProgressiveLiteratureBinding,
    ProgressiveOutlineStep,
    ProgressivePlanCompileError,
    ProgressivePlanCompileReceipt,
    ProgressivePlanFoundation,
    ProgressivePlanSkeleton,
    ProgressiveSkeletonStep,
    RegisteredDisplayLabelReplacement,
    STUDY_COHORT_SCOPE,
    is_study_population_root,
    progressive_module_ids_for_analysis_types,
    validate_progressive_module_action_compatibility,
)
from .robustness_contract import RobustnessSpec
from .preplan_know_how import verify_know_how_decisions
from .scientific_action_catalog import (
    ScientificAction,
    ScientificActionGapError,
    scientific_action_for_id,
    scientific_actions_for_analysis_type,
    validate_plan_scientific_action_selections,
)
from .scientific_review import (
    plan_time_zero_hours,
    post_baseline_exposure,
    trajectory_representation_facts,
)
from .sensitivity_authority import FUNCTIONAL_FORM_EXECUTABLE_METHODS


_OWNER = "easyicu.planning.progressive_compiler_v1"
_MAX_VISUALIZATION_SOURCE_PRODUCTS = 4
_MODULE_OUTPUT_ROLES: Mapping[str, frozenset[str]] = {
    "cohort_definition": frozenset({"analysis_cohort", "cohort_flow"}),
    "table_one": frozenset({"table_one"}),
    "exposure_outcome_distribution": frozenset({"exposure_outcome_distribution"}),
    "continuous_outcome_summary": frozenset({"continuous_outcome_summary"}),
    "measurement_audit": frozenset(
        {
            "measurement_missingness",
            "missingness_profile",
            "measurement_source",
            "measurement_process",
            "event_timing",
            "component_completeness",
            "analytic_denominators",
        }
    ),
    "adjusted_association": frozenset(
        {"adjusted_association_estimates", "adjusted_association_model"}
    ),
    "absolute_risk_context": frozenset({"absolute_risk_context"}),
    "robustness_replay": frozenset(
        {
            "robustness_matrix",
            "robustness_summary",
            "specification_grid",
            "membership_change",
            "outcome_label_executability",
            "missingness_strategy_notes",
            "primary_effect",
            "complete_case_n",
        }
    ),
    "custom_analysis": frozenset({"scientific_sensitivity", "custom"}),
    "visualization": frozenset({"figure"}),
    "report": frozenset({"report"}),
}
_METHOD_BY_MODULE: Mapping[str, str] = {
    "cohort_definition": "cohort_definition_and_attrition",
    "table_one": "table_one",
    "exposure_outcome_distribution": "descriptive",
    "continuous_outcome_summary": "continuous_outcome_summary",
    "measurement_audit": "missing_data",
    "adjusted_association": "adjusted_association_models",
    "absolute_risk_context": "absolute_risk_context",
    "robustness_replay": "robustness_sensitivity",
    "visualization": "visualization",
    "report": "scientific_reporting",
}


def progressive_output_roles_for_module(module_id: str) -> tuple[str, ...]:
    """Return the compiler-owned semantic output-role vocabulary for a module."""

    return tuple(sorted(_MODULE_OUTPUT_ROLES.get(str(module_id or ""), ())))


def progressive_module_selection_contract(
    analysis_type: str, step: ProgressiveOutlineStep | ProgressiveSkeletonStep,
) -> str:
    """Show the compiler's bounded menu and the closed baseline materialization.

    Module identity is sealed by the outline. A product-shape repair can stay
    within that identity; choosing another method needs a new outline.
    """

    modules = progressive_module_ids_for_analysis_types((analysis_type,))
    text = (
        f"Available modules for this analysis type ({analysis_type}): "
        + ", ".join(modules)
        + ". These remain subject to their role, action and input contracts. "
        "Use table_one for a baseline description with a closed grouping domain "
        "for the scientific comparison; never invent group levels. "
    )
    if analysis_type == "descriptive_epidemiology":
        text += (
            "custom_analysis is restricted to the primary action "
            f"{DESCRIPTIVE_SUMMARY_ACTION} or the auxiliary ungrouped baseline below; "
            "it is not an arbitrary method fallback. "
        )
    if step.module_id == "custom_analysis" and step.planned_analysis_role == "auxiliary" and step.scientific_action_id is None:
        text += (
            "Ungrouped baseline contract: keep module_id=custom_analysis, "
            "planned_analysis_role=auxiliary and scientific_action_id=null. "
            f"Declare exactly one output {auxiliary_summary_product(step.step_id)} "
            "with semantic_role=custom. Set custom_method to a concise summary "
            "description; its wording does not select a different method. Bind "
            "artifact:analysis_cohort from the preceding cohort owner. Include "
            "only clinical descriptors in raw_inputs, excluding identity, index, "
            "time and metadata columns. Leave grouping, model and contrast fields "
            "null or empty. This produces descriptive_cohort_summary, not a grouped "
            "Table 1 or an inferential comparison. "
        )
    return text + (
        "The current outline's module, role and action are immutable. If no "
        "available contract serves its objective, stop for outline repair; omit "
        "an optional step only in a new outline. Do not substitute a different "
        "method or estimand."
    )


_COHORT_FRAME_ONLY_MODULES = frozenset(
    {
        "cohort_definition",
        "table_one",
        "absolute_risk_context",
        "exposure_outcome_distribution",
        "continuous_outcome_summary",
        "measurement_audit",
        "adjusted_association",
    }
)


@dataclass(frozen=True)
class _CompiledStep:
    step: AnalysisStep
    outputs: tuple[str, ...]


def _fail(
    code: str,
    message: str,
    *,
    step: ProgressiveSkeletonStep | None = None,
    step_index: int | None = None,
    path: str | None = None,
    detail: Mapping[str, Any] | None = None,
) -> ProgressivePlanCompileError:
    error = ProgressivePlanCompileError(
        code,
        message,
        step_id=step.step_id if step is not None else None,
        step_index=step_index,
        path=path,
    )
    if detail:
        error.details.update(dict(detail))
    return error


def _variable_index(context: ResearchContext) -> dict[str, Any]:
    return {variable.name: variable for variable in context.variables}


def _registered_event_display_labels(
    context: ResearchContext, steps: Sequence[AnalysisStep], labels: Mapping[str, str],
) -> dict[str, str]:
    """Give each registered representative one name for each binary level."""
    groups = event_grouping_columns(steps)
    if context.primary_exposure and any(context.primary_exposure in step.inputs for step in steps):
        groups.add(context.primary_exposure)
    registered: dict[str, str] = {}
    for variable in context.variables:
        name = variable.name
        if name not in groups:
            continue
        source = RegisteredEventGroupLabels.from_variable(variable)
        if source is None:
            continue
        levels = source.levels
        registered[name] = source.description
        registered.update({f"{name}={code}": label for code, label in levels.items()})
        for key in labels:
            scope, sep, level = key.partition("=")
            if scope == name and sep and (code := display_level_code(level)) in levels:
                registered[key] = levels[code]
    return registered


def _binary_level_index(value: Any) -> int | None:
    token = str("" if value is None else value).strip().casefold()
    if token in {"0", "0.0", "false", "no", "n", "absent", "negative"}:
        return 0
    if token in {"1", "1.0", "true", "yes", "y", "present", "positive"}:
        return 1
    return None


def required_binary_display_label_scopes(
    context: ResearchContext,
    steps: Sequence[Any],
) -> tuple[str, ...]:
    """Return primary binary figure scopes that need Planner-owned labels.

    An outline does not yet contain executable ``primary_exposure`` fields, so
    the host may use only the context-declared primary exposure when that exact
    variable is present in a distribution step. A compiled skeleton supplies
    the field directly. In both cases the observed domain must be a closed
    binary encoding understood by the figure layer; the host never invents
    scientific labels.
    """

    variables = _variable_index(context)
    required: list[str] = []
    for step in steps:
        if getattr(step, "module_id", None) != "exposure_outcome_distribution":
            continue
        scope = str(getattr(step, "primary_exposure", None) or "").strip()
        if not scope:
            candidate = str(context.primary_exposure or "").strip()
            variable_names = tuple(getattr(step, "variable_names", ()) or ())
            if candidate and candidate in variable_names:
                scope = candidate
        descriptor = variables.get(scope)
        if descriptor is None or not scope:
            continue
        domain = descriptor.observed_domain
        if not isinstance(domain, Mapping) or not domain.get("is_binary"):
            continue
        if RegisteredEventGroupLabels.from_variable(descriptor) is not None:
            continue
        levels = closed_planning_levels_for(name=scope, variables=variables)
        if {_binary_level_index(level) for level in levels} != {0, 1}:
            continue
        if scope not in required:
            required.append(scope)
    return tuple(required)


def required_reader_display_label_keys(
    context: ResearchContext,
    design_selection: Any,
) -> tuple[str, ...]:
    """Return exact plan variables that need Planner-owned reader labels.

    The Web plan review renders the selected design's ``required_variables``.
    Those identifiers are executable coordinates, not presentation copy, so
    the Planner must bind their reader-facing names in the same sealed
    foundation instead of leaving the UI to guess scientific semantics.
    """

    selected = getattr(design_selection, "selected", None)
    if selected is None:
        return ()
    id_columns = set(context.cohort.id_columns)
    variable_roles = {
        variable.name: str(getattr(variable.role, "value", variable.role) or "")
        .strip()
        .casefold()
        for variable in context.variables
    }
    keys = tuple(
        dict.fromkeys(
            str(value or "").strip()
            for value in getattr(selected, "required_variables", ()) or ()
            if str(value or "").strip()
            and str(value or "").strip() not in id_columns
            and variable_roles.get(str(value or "").strip()) != "id"
        )
    )
    # Apply the same source boundary as raw-input compilation before asking
    # the model to invent reader copy for a structurally unsupported input.
    # Keep the selected roster intact: required endpoints need source repair
    # or a reviewed design revision, never silent omission or substitution.
    for key in keys:
        descriptor = context.variable(key)
        if descriptor is None:
            continue  # The outline variable-binding owner handles absent keys.
        try:
            require_supported_variable_source(descriptor, context.cohort.database)
        except ConceptSourceUnavailableError as exc:
            raise _fail(
                "progressive_design_input_structurally_unavailable",
                str(exc),
                path="design_selection.required_variables",
                detail={"column": key},
            ) from exc
    return keys


def _sealed_description(context: ResearchContext, key: str, value: str) -> bool:
    """Whether ``value`` is the variable's own sealed description.

    The Planner is told to take a reader label from the sealed concept
    metadata.  Where the dictionary's own description reads like the key
    ("ICU unit type" for ``icu_unit_type``), copying it is that, not a
    mechanical humanization: pilot1 (10-22) refused it on every attempt and
    planning stopped.
    """

    descriptor = context.variable(key)
    description = getattr(descriptor, "description", None) if descriptor is not None else None
    return bool(description) and " ".join(str(description).casefold().split()) == " ".join(
        value.casefold().split()
    )


def _is_mechanical_identifier_label(key: str, value: str) -> bool:
    """Reject underscore replacement masquerading as reader-facing copy."""

    if not any(character in key for character in "_-0123456789"):
        return False
    normalized_key = " ".join(key.casefold().split())
    humanized_key = " ".join(
        key.casefold().replace("_", " ").replace("-", " ").split()
    )
    normalized_value = " ".join(value.casefold().split())
    return normalized_value in {normalized_key, humanized_key}


def progressive_cohort_concept_ids(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[str, ...]:
    """Return the sealed cohort concepts and materialized columns for a run.

    Foundation transport and deterministic plan validation must use this same
    authority. ResearchContext variable names are physical columns in the
    sealed analysis input; source and derivation concepts remain eligible when
    the dictionary exposes them through those selected variables.
    """

    return sealed_cohort_concept_ids(context, variable_names)


def progressive_population_concept_ids(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[str, ...]:
    """The cohort concepts a Planner may restrict the population by.

    The sealed roster (:func:`progressive_cohort_concept_ids`) without the row
    identifiers.  The Foundation transport offers this list; the roster that
    seals and re-parses a plan keeps every column.
    """

    identity = cohort_identity_columns(context)
    return tuple(
        concept
        for concept in progressive_cohort_concept_ids(context, variable_names)
        if concept not in identity
    )


def _context_cohort_concept_ids(context: ResearchContext) -> tuple[str, ...]:
    return sealed_cohort_concept_ids(context)


def _require_variables(
    names: Iterable[str],
    *,
    variables: Mapping[str, Any],
    step: ProgressiveSkeletonStep,
    step_index: int,
    path: str,
) -> list[str]:
    cleaned = list(dict.fromkeys(str(name or "").strip() for name in names))
    missing = [name for name in cleaned if name not in variables]
    if missing:
        raise _fail(
            "progressive_unknown_variable",
            f"variables are absent from the sealed ResearchContext: {missing!r}",
            step=step,
            step_index=step_index,
            path=path,
        )
    return cleaned


def compile_cohort_predicate(item: Any) -> ConceptPredicate:
    """One progressive cohort predicate as the plan's cohort states it."""

    return ConceptPredicate(
        concept_id=item.concept_id,
        time_window=TimeWindow(
            anchor=item.anchor,
            start_offset_hours=item.start_offset_hours,
            end_offset_hours=item.end_offset_hours,
        ),
        aggregation=item.aggregation,
        op=item.op,
        value=item.value.materialize(),
    )


def _compile_cohort_intent(
    cohort_intent: ProgressiveCohortIntent,
) -> CohortDefinition:
    return CohortDefinition(
        name=cohort_intent.name,
        inclusion=tuple(
            compile_cohort_predicate(item) for item in cohort_intent.inclusion
        ),
        exclusion=tuple(
            compile_cohort_predicate(item) for item in cohort_intent.exclusion
        ),
        selection_mode=cohort_intent.selection_mode,
        # A criterion with concepts is applied by one of the predicates
        # (``_require_stated_population_applied``); one without is not.
        unapplied_population_criteria=tuple(
            item.criterion
            for item in cohort_intent.population_criteria
            if not item.concept_ids
        ),
    )


def planner_cohort_definition(
    cohort_intent: ProgressiveCohortIntent,
) -> CohortDefinition:
    """The cohort the Planner's own predicates state, unvalidated.

    Read under the run's cohort concept scope.  Since a stated population
    spec decides the plan's cohort, the audit sets these predicates beside it.
    """

    return _compile_cohort_intent(cohort_intent)


def _validate_progressive_cohort_intent(
    cohort_intent: ProgressiveCohortIntent,
    *,
    context: ResearchContext,
) -> CohortDefinition:
    try:
        with cohort_concept_id_scope(_context_cohort_concept_ids(context)):
            cohort = _compile_cohort_intent(cohort_intent)
            validate_cohort_definition(cohort)
    except CohortSchemaError as exc:
        from easyicu.resources import UnregisteredDefinitionError

        raise _fail(
            "progressive_foundation_cohort_invalid",
            str(exc),
            path="cohort",
            detail={"cause_code": exc.reason_code, "suggestions": exc.suggestions}
            if isinstance(exc, UnregisteredDefinitionError) else None,
        ) from exc
    return cohort


def _refuse_identity_predicates(
    cohort_intent: ProgressiveCohortIntent,
    *,
    context: ResearchContext,
) -> None:
    """A cohort predicate reads a concept, never the row identifier.

    A predicate over the identifier holds for every row, or picks rows by
    their id, so a cohort it filters claims a restriction that it does not
    apply.
    """

    identity = cohort_identity_columns(context)
    for side in ("inclusion", "exclusion"):
        for index, item in enumerate(getattr(cohort_intent, side)):
            if item.concept_id in identity:
                raise _fail(
                    "progressive_cohort_predicate_on_identity",
                    f"{item.concept_id!r} identifies the input rows: every row has "
                    "one, so a predicate over it keeps every row or an arbitrary "
                    "subset and applies no population restriction. Write the "
                    "predicate over the concept that records the restriction; "
                    "when no allowed cohort concept records it, state its "
                    "criterion with no concepts and keep all_input_rows",
                    path=f"cohort.{side}[{index}].concept_id",
                )


def _require_stated_population_applied(
    cohort_intent: ProgressiveCohortIntent,
    *,
    context: ResearchContext,
) -> None:
    """Each population criterion with concepts is applied by a predicate.

    The Planner states whom the question restricts the study to; only its
    predicates apply that restriction, so a stated criterion that none of
    them reads would leave the plan analysing a broader population than the
    one stated.  A criterion with no concepts records that no allowed cohort
    concept expresses it.
    """

    allowed = set(_context_cohort_concept_ids(context)) - cohort_identity_columns(
        context
    )
    applied = {
        item.concept_id for item in (*cohort_intent.inclusion, *cohort_intent.exclusion)
    }
    for index, item in enumerate(cohort_intent.population_criteria):
        path = f"cohort.population_criteria[{index}]"
        unknown = [concept for concept in item.concept_ids if concept not in allowed]
        if unknown:
            raise _fail(
                "progressive_population_concept_unavailable",
                f"population criterion {item.criterion!r} names concepts that are "
                f"not allowed cohort concepts: {unknown!r}",
                path=f"{path}.concept_ids",
            )
        if item.concept_ids and not applied.intersection(item.concept_ids):
            raise _fail(
                "progressive_population_criterion_unapplied",
                f"population criterion {item.criterion!r} is expressed by "
                f"{item.concept_ids!r}, but no inclusion or exclusion predicate "
                "reads any of them; write the predicate that applies it, over "
                "one of those concepts and inside the host's time windows",
                path=path,
            )


def _population_quote_source_excerpt(quote: str, study_texts: Sequence[str]) -> str:
    """Bound retry wording, keeping source words near the rejected quote.

    Matching locates an excerpt only; the population owner still decides
    whether the quote is verbatim. The marker also covers omitted sources.
    """

    max_chars = 1800
    if sum(map(len, study_texts)) <= max_chars:
        rendered = json.dumps(study_texts, ensure_ascii=False)
        if len(rendered) <= max_chars:
            return rendered
    source, match = max(
        ((text, SequenceMatcher(None, text, quote, autojunk=False).find_longest_match())
         for text in study_texts),
        key=lambda item: item[1].size,
    )
    marker = "[truncated]"
    width = max_chars - 2 * len(marker) - 2
    start = min(max(0, match.a - (width - match.size) // 2), max(0, len(source) - width))
    return f"{marker} {source[start:start + width]} {marker}"


_FIRST_STAY_KINDS = {
    "first_icu_stay": "each patient's first ICU stay",
    "first_icu_stay_per_hospitalization": "the first ICU stay within each hospitalization",
}


def _refuse_criteria_restating_a_grouping(
    spec: PopulationSpec, context: ResearchContext
) -> None:
    """A population criterion never restates the study's exposure grouping (B25).

    The grouping phase stages the groups the study compares before the plan is
    outlined.  A criterion over a grouping's own variable, or over its measured
    concept at one of its thresholds, would keep only some of those groups: the
    Planner read the grouping's words twice.  It goes back to the Planner.
    """

    from ..contracts.exposure_group_rules import (
        EXPOSURE_GROUP_LABELS_KEY,
        grouping_rule_values,
    )

    staged = [
        item
        for item in context.cohort.provenance.get(EXPOSURE_GROUP_LABELS_KEY, ()) or ()
        if isinstance(item, Mapping) and item.get("variable") and item.get("concept")
    ]
    if not staged:
        return
    variables = {str(item["variable"]): item for item in staged}
    thresholds: dict[str, set[float]] = {}
    for item in staged:
        parameters = item.get("parameters")
        if not isinstance(parameters, Mapping):
            continue
        try:
            values = grouping_rule_values(parameters)
        except Exception:  # noqa: BLE001 - an unreadable rule adds no threshold
            continue
        window = parameters.get("window")
        hours = (
            set()
            if not isinstance(window, Mapping)
            else {float(window["start_hours"]), float(window["end_hours"])}
        )
        thresholds.setdefault(str(item["concept"]), set()).update(
            value for level in values.values() for value in level if value not in hours
        )
    for index, criterion in enumerate(spec.criteria):
        named = [
            str(value)
            for value in (
                getattr(criterion, "concepts_all_of", None)
                or [getattr(criterion, "concept", None)]
            )
            if value
        ]
        grouped = next((name for name in named if name in variables), None)
        if grouped is None and getattr(criterion, "kind", None) == "measurement":
            concept = str(criterion.concept)
            if float(criterion.value) in thresholds.get(concept, set()):
                grouped = next(
                    name for name, item in variables.items()
                    if str(item["concept"]) == concept
                )
        if grouped is None:
            continue
        raise _fail(
            "progressive_population_restates_exposure_grouping",
            f"criterion {criterion.id} ({criterion.quote!r}) restates the study's "
            f"exposure grouping {grouped}, which already splits the stays it "
            "compares on these words: as a population condition it would keep only "
            "some of the groups. Omit it; the grouping forms the comparison.",
            path=f"cohort.population_spec.criteria[{index}]",
        )


def _stated_population_spec(
    cohort_intent: ProgressiveCohortIntent,
    *,
    context: ResearchContext,
) -> PopulationSpec | None:
    """The population spec the Planner stated, held to its owner and its words.

    A spec decides the plan's cohort (:func:`_plan_applying_population_spec`),
    so a spec its owner refuses, or one that does not quote the study as
    written (the question, or the study's own statements of whom it
    includes), goes back to the Planner instead of being compiled.
    """

    try:
        spec = read_stated_population_spec(cohort_intent.population_spec)
    except PopulationSpecRefused as exc:
        raise _fail(
            "progressive_population_spec_invalid",
            f"{exc}; write population_spec as the foundation contract shows it",
            path="cohort.population_spec",
        ) from exc
    if spec is None:
        return None
    # An explicit exclusion statement can supply study wording; a display label
    # alone cannot establish population intent, and the cohort ``review`` is the
    # conversation's note about the study, not the researcher's words (UX rc_150
    # age leg: 「首次 ICU 住院 … 留待候选研究计划提出」 became a restriction).
    # Wording never proves that the input rows already satisfy a restriction.
    cohort_wording = context_data_constraints(context).get("cohort")
    stated_wording = (
        tuple(value for key in STUDY_WORDING_COHORT_FIELDS
              if isinstance(value := cohort_wording.get(key), str) and value.strip())
        if isinstance(cohort_wording, Mapping) else ()
    )
    question_texts = (
        str(context.research_question or ""),
        *(str(item) for item in context.cohort.inclusion_criteria),
        *(str(item) for item in context.cohort.exclusion_criteria),
    )
    study_texts = (*question_texts, *stated_wording)
    for criterion in unquoted_criteria(spec, study_texts, question_texts=question_texts):
        index = next(i for i, item in enumerate(spec.criteria) if item is criterion)
        source_texts = question_texts if criterion.source == "question" else study_texts
        raise _fail(
            "progressive_population_quote_not_verbatim",
            f"criterion {criterion.id} cites the {criterion.source.replace('_', ' ')}, "
            f"but {criterion.quote!r} is not written there: quote the words that "
            "state it exactly as the study writes them, in their own language; "
            "never paraphrase or translate them. Allowed source texts "
            "(research question and study cohort wording): "
            + _population_quote_source_excerpt(criterion.quote, source_texts),
            path=f"cohort.population_spec.criteria[{index}].quote",
        )
    _refuse_criteria_restating_a_grouping(spec, context)
    # A first-stay criterion typed with the other scope than the study's
    # setting, from words that do not themselves name that scope (a note, or
    # an unqualified "first ICU stay"), is the Planner's typing: it repairs it.
    # Words that name the other scope state a real conflict; they compile and
    # the plan's review states it (wherever the words are written).
    scope = typed_first_stay_scope(getattr(context.user_preferences, "data_constraints", None))
    for index, criterion in enumerate(spec.criteria):
        if (
            scope is not None
            and criterion.kind in _FIRST_STAY_KINDS
            and criterion.kind != scope
            and not names_first_stay_scope(criterion.quote, criterion.kind)
        ):
            raise _fail(
                "progressive_population_first_stay_scope_conflict",
                f"criterion {criterion.id} is typed {criterion.kind}, but its words "
                f"{criterion.quote!r} do not name {_FIRST_STAY_KINDS[criterion.kind]}, "
                f"and the study's population setting keeps {_FIRST_STAY_KINDS[scope]}. "
                "Wording that does not say which ICU stays to keep states no "
                "criterion: omit it. Words that state a first-stay rule without "
                f"naming its scope follow the study's setting: type them {scope}.",
                path=f"cohort.population_spec.criteria[{index}].kind",
            )
    return spec


def stated_population(
    cohort_intent: ProgressiveCohortIntent,
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
) -> Optional[CompiledPopulation]:
    """The population that decided ``plan``'s cohort; ``None`` without a spec.

    Read, held to the study's words and compiled at the plan's time zero
    exactly as compiling the plan did (:func:`_plan_applying_population_spec`),
    so planning can say which criteria the cohort does not apply.
    """

    spec = _stated_population_spec(cohort_intent, context=context)
    if spec is None:
        return None
    return _compiled_population(spec, context=context, plan=plan)


def _compiled_population(
    spec: PopulationSpec, *, context: ResearchContext, plan: AnalysisPlan
) -> CompiledPopulation:
    """``spec`` compiled at the time zero the plan review holds the cohort to.

    That is ``scientific_review.plan_time_zero_hours``: a trajectory plan's
    window end, else the study's landmark or the end of the host-bound
    feature window.
    """

    time_zero_hours = plan_time_zero_hours(
        context, trajectory_representation_facts(context, plan), None
    )
    try:
        return compile_population(spec, context, time_zero_hours=time_zero_hours)
    except ValueError as exc:
        raise _fail(
            "progressive_population_spec_uncompilable",
            f"the host could not compile the population spec: {exc}",
            path="cohort.population_spec",
        ) from exc


def _plan_applying_population_spec(
    plan: AnalysisPlan,
    spec: PopulationSpec,
    *,
    cohort_name: str,
    context: ResearchContext,
) -> AnalysisPlan:
    """``plan`` with the cohort its population spec compiles to at its time zero.

    Step 2b of the population spec design: a stated spec decides the cohort,
    and the predicates the Planner wrote beside it no longer select rows (the
    population audit records where they differ, ``population_shadow``).  A
    criterion the host cannot apply is listed as such
    (``CohortDefinition.unapplied_population_criteria``) and does not stop
    planning; an inclusion among them leaves a plan that cannot be approved,
    with its typed reason (``orchestration.progressive_planning``).  Unless the
    study states its own eligibility, the cohort step documents as eligibility
    the criteria the cohort applies, and only those.
    """

    compiled = _compiled_population(spec, context=context, plan=plan)
    payload = plan.model_dump(mode="json")
    payload["cohort"] = compiled.cohort_definition(cohort_name).plan_dict()
    if not _study_eligibility(context):
        documented = [
            row.model_dump(mode="json")
            for row in _eligibility_rows(
                dict.fromkeys(
                    f"Exclude: {item.criterion.quote}"
                    if item.criterion.role == "exclude"
                    else item.criterion.quote
                    for item in compiled.criteria
                    if item.applied
                )
            )
        ]
        for step in payload["steps"]:
            if step.get("cohort_definition_spec") is not None:
                step["cohort_definition_spec"]["eligibility_criteria"] = documented
    with cohort_concept_id_scope(_context_cohort_concept_ids(context)):
        return AnalysisPlan.model_validate(payload)


def stated_population_unaccounted(cohort: Any, *, context: ResearchContext, spec: Any = None) -> tuple[Any, ...]:
    """The question's recorded conditions this cohort neither applies nor lists (S1757)."""

    from .stated_population import cohort_reads, stated_conditions, unaccounted_conditions

    conditions = stated_conditions(context, allowed=_context_cohort_concept_ids(context))
    if not conditions:
        return ()
    if spec is None:
        try:
            spec = read_stated_population_spec(getattr(cohort, "population_spec", None))
        except PopulationSpecRefused:
            spec = None
    named, texts = cohort_reads(cohort, spec)
    return unaccounted_conditions(context, conditions, named=named, texts=texts)


def require_stated_population_conditions(cohort: Any, *, context: ResearchContext, spec: Any = None) -> None:
    """Send a cohort that leaves a question-named recorded condition unaccounted for back."""

    from .stated_population import missing_condition_instruction

    missing = stated_population_unaccounted(cohort, context=context, spec=spec)
    if missing:
        raise _fail(
            "progressive_stated_population_condition_missing",
            missing_condition_instruction(missing),
            path="cohort.population_spec",
        )


def validate_progressive_foundation(
    foundation: ProgressivePlanFoundation,
    *,
    context: ResearchContext,
    analysis_type: str,
    require_robustness_intent: bool = False,
    robustness_replay_required: bool = False,
    required_binary_display_label_scopes: Sequence[str] = (),
    required_reader_display_label_keys: Sequence[str] = (),
) -> None:
    """Fail before step generation when a sealed Foundation cannot compile."""

    population_spec = _stated_population_spec(foundation.cohort, context=context)
    if population_spec is None:
        # Without a spec, the Planner's own predicates select the rows.
        _validate_progressive_cohort_intent(foundation.cohort, context=context)
        _refuse_identity_predicates(foundation.cohort, context=context)
        _require_stated_population_applied(foundation.cohort, context=context)
    adult_words = explicit_adult_population(context.research_question)
    if adult_words:
        if not adult_population_accounted_for(context, foundation.cohort, population_spec):
            raise _fail(
                "progressive_stated_adult_population_missing",
                f"The question states {adult_words!r}, but the candidate cohort does not "
                "account for that population. State the criterion and how it is "
                "applied, or explicitly record that it cannot be applied; do not "
                "treat a cohort label as a filter or invent an age threshold.",
                path="cohort.population_spec",
            )
        if adult_age_source_unverified(context):
            raise _fail(
                "progressive_adult_age_source_unverified",
                f"The question states {adult_words!r}, but this source's age coding "
                "is approximate and its exact boundary is unverified. An age "
                "predicate alone cannot establish the requested adult population; "
                "resolve the source limitation for scientific review.",
                path="cohort.population_spec",
            )
    labels = {
        str(item.key or "").strip(): " ".join(str(item.value or "").split())
        for item in foundation.display_labels
    }
    for raw_key in dict.fromkeys(required_reader_display_label_keys):
        key = str(raw_key or "").strip()
        if not key:
            continue
        value = labels.get(key, "")
        if not value or (
            _is_mechanical_identifier_label(key, value)
            and not _sealed_description(context, key, value)
            and sealed_source_reader_labels(context, {key}).get(key) != value
        ):
            raise _fail(
                "progressive_required_reader_display_labels_missing",
                "the selected design requires a Planner-authored reader label "
                f"for {key!r}; copy the exact variable key and derive a concise "
                "clinical label only from sealed concept metadata",
                path="display_labels",
                detail={
                    "required_key": key,
                    "required_display_label_keys": [key],
                    "repair_scope": "foundation_display_labels_only",
                },
            )
    for raw_scope in dict.fromkeys(required_binary_display_label_scopes):
        scope = str(raw_scope or "").strip()
        if not scope:
            continue
        reference = labels.get(f"{scope}=0", "")
        comparison = labels.get(f"{scope}=1", "")
        invalid_keys = [
            key for key in (f"{scope}=0", f"{scope}=1")
            if not labels.get(key) or (
                _is_mechanical_identifier_label(key, labels[key])
                and not _sealed_description(context, key, labels[key])
            )
        ]
        if reference.casefold() == comparison.casefold():
            invalid_keys = [f"{scope}=0", f"{scope}=1"]
        if invalid_keys:
            raise _fail(
                "progressive_required_binary_display_labels_missing",
                "a primary binary figure requires distinct Planner-authored "
                f"reader labels for {scope!r}; declare exactly {scope}=0 and "
                f"{scope}=1 from the sealed concept metadata",
                path="display_labels",
                detail={
                    "required_scope": scope,
                    "required_display_label_keys": invalid_keys,
                    "repair_scope": "foundation_display_labels_only",
                },
            )
    if robustness_replay_required and not foundation.robustness_intents:
        raise _fail(
            "progressive_foundation_robustness_intent_missing",
            "the validated outline declares a robustness_replay step, but the "
            "foundation supplies no replayable robustness intent; add at least "
            "one prespecified host-replayable intent or remove the outline step",
            path="robustness_intents",
        )
    if (
        str(analysis_type or "").strip().casefold() == "descriptive_epidemiology"
        and foundation.robustness_intents
    ):
        raise _fail(
            "progressive_descriptive_robustness_unavailable",
            "descriptive_epidemiology has no fitted primary effect or interval; "
            "use typed measurement and denominator audits instead of "
            "effect-style robustness intents",
            path="robustness_intents",
        )
    if require_robustness_intent and not foundation.robustness_intents:
        raise _fail(
            "progressive_required_robustness_intent_missing",
            "the binding article contract requires at least one executable "
            "robustness specification; progressive v1 must declare an explicit "
            "complete-case missing-data intent in the plan foundation",
            path="robustness_intents",
        )
    variables = {item.name: item for item in context.variables}
    for intent in foundation.robustness_intents:
        if intent.cohort_exclusion:
            _validate_cohort_variant_intent(intent, context=context)
            continue
        if intent.missing_strategy != "complete_case":
            raise _fail(
                "progressive_robustness_intent_not_replayable",
                "the progressive v1 robustness replay can compile only an "
                "explicit complete-case missing-data specification; timing, "
                "cohort/readmission, outcome-definition, and functional-form "
                "analyses require a separate custom_analysis step",
                path=f"robustness_intents.{intent.spec_id}",
            )
        conditional_event_times = [
            name
            for name in intent.complete_case_variables
            if (
                (descriptor := variables.get(name)) is not None
                and descriptor.observation_semantics is not None
                and descriptor.observation_semantics.kind == "conditional_event_time"
            )
        ]
        if conditional_event_times:
            raise _fail(
                "progressive_complete_case_includes_not_applicable_time",
                "complete-case membership cannot require conditional event-time "
                "columns whose event-absent rows are typed as not applicable: "
                + ", ".join(conditional_event_times),
                path=(f"robustness_intents.{intent.spec_id}.complete_case_variables"),
            )


def _validate_cohort_variant_intent(intent: Any, *, context: ResearchContext) -> None:
    """A restricted-cohort variant must exclude rows by known cohort concepts."""

    known = set(sealed_cohort_concept_ids(context))
    unknown = sorted({item.concept_id for item in intent.cohort_exclusion} - known)
    if unknown:
        raise _fail(
            "progressive_cohort_variant_concept_unknown",
            f"restricted-cohort variant uses concepts outside the sealed cohort roster: {unknown!r}",
            path=f"robustness_intents.{intent.spec_id}.cohort_exclusion",
        )
    try:
        with cohort_concept_id_scope(tuple(known)):
            for item in intent.cohort_exclusion:
                compile_cohort_predicate(item)
    except (ValueError, TypeError) as exc:
        raise _fail(
            "progressive_cohort_variant_predicate_invalid",
            str(exc),
            path=f"robustness_intents.{intent.spec_id}.cohort_exclusion",
        ) from exc


def rebase_cohort_variants(
    plan: AnalysisPlan, skeleton: ProgressivePlanSkeleton, *, context: ResearchContext
) -> AnalysisPlan:
    """Express each restricted-cohort variant on the plan's FINAL cohort.

    The variant is the primary cohort minus its own exclusions.  A stated
    population spec decides the plan's cohort only after assembly, so the
    override is rebased here rather than when the intent is first compiled.
    """

    with cohort_concept_id_scope(_context_cohort_concept_ids(context)):
        extra = {
            item.spec_id: tuple(
                compile_cohort_predicate(p) for p in item.cohort_exclusion
            )
            for item in skeleton.robustness_intents
            if item.cohort_exclusion
        }
    if not extra:
        return plan
    base = plan.cohort
    specs = []
    for spec in plan.robustness_specs:
        if spec.spec_id in extra:
            spec = replace(
                spec,
                cohort_override=CohortDefinition(
                    name=f"{base.name}__{spec.spec_id}"[:128],
                    inclusion=tuple(base.inclusion),
                    exclusion=(*base.exclusion, *extra[spec.spec_id]),
                    selection_mode="predicate_filtered",
                ),
            )
        specs.append(spec)
    return plan.model_copy(update={"robustness_specs": specs})


def _variant_cohort_placeholder(
    item: Any, *, context: ResearchContext
) -> Optional[CohortDefinition]:
    if not item.cohort_exclusion:
        return None
    with cohort_concept_id_scope(_context_cohort_concept_ids(context)):
        return CohortDefinition(
            name=item.spec_id,
            exclusion=tuple(compile_cohort_predicate(p) for p in item.cohort_exclusion),
            selection_mode="predicate_filtered",
        )


def _compile_robustness_intents(
    skeleton: ProgressivePlanSkeleton,
    *,
    context: ResearchContext,
    variables: Mapping[str, Any],
) -> list[RobustnessSpec]:
    compiled: list[RobustnessSpec] = []
    reserved_coordinates = set(
        materialized_input_column_authority(context).reserved_navigation_coordinates
    )
    primary_model_variables = tuple(
        dict.fromkeys(
            name
            for step in skeleton.steps
            if (
                step.module_id == "adjusted_association"
                and step.planned_analysis_role == "primary"
            )
            for name in (
                step.primary_exposure,
                step.outcome,
                *(term.name for term in step.model_terms),
            )
            if name
        )
    )
    for item in skeleton.robustness_intents:
        missing_override: Optional[dict[str, Any]] = None
        if item.missing_strategy == "complete_case":
            complete_case_variables = list(
                dict.fromkeys(
                    name
                    for name in (
                        *item.complete_case_variables,
                        *primary_model_variables,
                    )
                    if name not in reserved_coordinates
                )
            )
            missing = [
                name for name in complete_case_variables if name not in variables
            ]
            if missing:
                raise _fail(
                    "progressive_unknown_robustness_variable",
                    f"complete-case variables are not in ResearchContext: {missing!r}",
                    path=f"robustness_intents.{item.spec_id}.complete_case_variables",
                )
            missing_override = {
                "strategy": "complete_case",
                "variables": complete_case_variables,
                "audit_flags": None,
            }
        compiled.append(
            RobustnessSpec(
                spec_id=item.spec_id,
                axis=item.axis,
                description=item.description,
                missing_override=missing_override,
                # Placeholder; ``rebase_cohort_variants`` states it on the
                # plan's final cohort once that is decided.
                cohort_override=_variant_cohort_placeholder(item, context=context),
            )
        )
    return compiled


def _is_ungrouped_baseline_summary(step: ProgressiveSkeletonStep) -> bool:
    """Recognise the one provisional baseline shape promised to the Planner.

    When metadata-only planning has no closed grouping domain, the outline
    contract permits one auxiliary custom step to own baseline context until
    post-extraction re-planning.  Product identity, role, and module shape are
    the authority for that closed exception; ``custom_method`` is descriptive
    model prose and must not become a hidden allowlist. Historical baseline
    aliases receive a step-local summary table instead of sharing the primary
    descriptive action's registered product.
    """

    return (
        step.module_id == "custom_analysis"
        and step.planned_analysis_role == "auxiliary"
        and step.scientific_action_id is None
        and step.custom_method is not None
        and len(step.outputs) == 1
        and step.outputs[0].semantic_role == "custom"
        and step.outputs[0].product_id
        in {
            "artifact:baseline_context",
            "artifact:baseline_context_summary",
            "table:baseline_table",
            "table:cohort_summary",
            auxiliary_summary_product(step.step_id),
            # A custom step owns no Table 1 spec (module_id='table_one' does),
            # so this spelling can only mean the ungrouped summary.
            "table:table_one",
        }
    )


def _canonical_outputs(step: ProgressiveSkeletonStep) -> list[tuple[str, str]]:
    if _is_ungrouped_baseline_summary(step):
        product = step.outputs[0].product_id
        if product != "table:cohort_summary":
            product = auxiliary_summary_product(step.step_id)
        return [(product, "custom")]
    if is_study_population_root(step):
        # The study population is the host's republished run cohort, not the
        # primary cohort: merging the module's standard outputs would give the
        # primary cohort and its flow table a second owner.
        return [(item.product_id, item.semantic_role) for item in step.outputs]
    standard = list(PROGRESSIVE_HOST_COMPILED_OUTPUTS.get(step.module_id, ()))
    declared = [(item.product_id, item.semantic_role) for item in step.outputs]
    by_product: dict[str, str] = {}
    for product, role in [*standard, *declared]:
        prior = by_product.get(product)
        if prior is not None and prior != role:
            raise ValueError(
                f"product {product!r} has conflicting roles {prior!r} and {role!r}"
            )
        by_product[product] = role
    return list(by_product.items())


def _compile_ordered_stratified_contract(
    *,
    context: ResearchContext,
    skeleton: ProgressivePlanSkeleton,
    step: ProgressiveSkeletonStep,
    step_index: int,
    variables: Mapping[str, Any],
    output_pairs: list[tuple[str, str]],
) -> bool:
    """Bind the ordinal-trend action to prior typed Planner coordinates."""

    if step.scientific_action_id != "association.ordinal_trend":
        return False
    if step.module_id != "custom_analysis" or step.planned_analysis_role != "secondary":
        raise _fail(
            "progressive_ordered_trend_shape_invalid",
            "association.ordinal_trend requires one secondary custom-analysis step",
            step=step,
            step_index=step_index,
            path="scientific_action_id",
        )
    parents = [
        candidate
        for candidate in skeleton.steps[:step_index]
        if candidate.step_id in step.depends_on
        and candidate.module_id == "adjusted_association"
        and candidate.planned_analysis_role == "primary"
        and candidate.outcome_type == "binary"
        and candidate.primary_exposure
        and candidate.outcome
    ]
    if len(parents) != 1:
        raise _fail(
            "progressive_ordered_trend_primary_binding_invalid",
            "association.ordinal_trend requires exactly one depended-on typed "
            "primary adjusted-association step",
            step=step,
            step_index=step_index,
            path="depends_on",
        )
    parent = parents[0]
    exposure = str(parent.primary_exposure)
    binary_outcome = str(parent.outcome)
    if exposure not in step.raw_inputs or binary_outcome not in step.raw_inputs:
        raise _fail(
            "progressive_ordered_trend_primary_columns_missing",
            "the inherited primary exposure and binary outcome must be current-step raw inputs",
            step=step,
            step_index=step_index,
            path="raw_inputs",
        )
    remaining = [
        name for name in step.raw_inputs if name not in {exposure, binary_outcome}
    ]
    if len(remaining) > 1:
        raise _fail(
            "progressive_ordered_trend_continuous_outcome_ambiguous",
            "association.ordinal_trend admits at most one additional continuous outcome",
            step=step,
            step_index=step_index,
            path="raw_inputs",
        )
    # The same binding the family templates plan from
    # (``resolve_ordered_trend_binding``): a binary-only trend reads the
    # ordered exposure and its 0/1 endpoint, a continuous companion the
    # multi-outcome contract.
    binding = resolve_ordered_trend_binding(
        context,
        exposure=exposure,
        binary_outcome=binary_outcome,
        continuous_outcome=remaining[0] if remaining else None,
    )
    if remaining and binding is None:
        raise _fail(
            "progressive_ordered_trend_continuous_outcome_invalid",
            "the additional ordered-trend input must match the typed ordinal "
            "multi-outcome contract",
            step=step,
            step_index=step_index,
            path="raw_inputs",
        )
    levels = list(binding.exposure_levels) if binding is not None else []
    binary_levels = list(binding.binary_levels) if binding is not None else []
    # Adjusted models encode the numeric binary outcome directly; their
    # contract does not require the distribution module's event index. Reuse
    # that model authority only after the shared outcome contract has proved
    # the closed 0/1 domain. Never invent a domain or reverse an explicit event.
    parent_requirements = _compile_adjusted_association(
        context=context, variables=variables, step=parent,
        step_index=skeleton.steps.index(parent),
        confounder_menu_exclusions=skeleton.confounder_menu_exclusions,
    )
    if (
        len(levels) < 3 or binary_levels != [0, 1]
        or parent.event_level_index not in (None, 1)
        or len(parent_requirements) != 1
    ):
        raise _fail(
            "progressive_ordered_trend_domain_unsupported",
            "the deterministic ordered-trend owner requires >=3 ordered exposure "
            "levels and a typed 0/1 binary outcome with event index 1",
            step=step,
            step_index=step_index,
            path="raw_inputs",
        )
    # The owner refits the primary model with the exposure as one per-level
    # term under the primary's own estimator, so a logistic primary reports
    # its trend as an odds ratio and a modified-Poisson primary as a risk
    # ratio; its crude Cochran-Armitage and Jonckheere-Terpstra tests are
    # scale-free.  The owner applies this same predicate, so a primary it
    # cannot refit stops here instead of leaving the step unowned.
    try:
        ordered_trend_model_for(parent_requirements[0])
    except OrderedTrendUnsupported as exc:
        raise _fail(
            "progressive_ordered_trend_primary_binding_invalid",
            f"association.ordinal_trend refits its primary model per level: {exc}",
            step=step,
            step_index=step_index,
            path="depends_on",
        ) from exc
    declared_trends = [
        product for product, _role in output_pairs if product.startswith("table:")
    ]
    if len(declared_trends) != 1:
        raise _fail(
            "progressive_ordered_trend_product_invalid",
            "association.ordinal_trend requires exactly one Planner-declared trend table",
            step=step,
            step_index=step_index,
            path="outputs",
        )
    return True


def _validate_outputs(
    outputs: Sequence[tuple[str, str]],
    *,
    step: ProgressiveSkeletonStep,
    step_index: int,
) -> None:
    allowed_roles = _MODULE_OUTPUT_ROLES[step.module_id]
    for product_id, semantic_role in outputs:
        parsed = typed_product(product_id)
        if parsed is None or parsed[0] not in PLAN_MATERIALIZABLE_TYPED_OUTPUT_KINDS:
            raise _fail(
                "progressive_unsupported_product",
                f"output {product_id!r} is not materializable by the runtime",
                step=step,
                step_index=step_index,
                path="outputs",
            )
        if semantic_role not in allowed_roles:
            raise _fail(
                "progressive_output_role_mismatch",
                f"semantic role {semantic_role!r} does not belong to module "
                f"{step.module_id!r}; allowed={sorted(allowed_roles)!r}",
                step=step,
                step_index=step_index,
                path="outputs",
            )
        kind = parsed[0]
        if step.module_id == "measurement_audit" and kind != "table":
            raise _fail(
                "progressive_measurement_product_kind",
                "measurement audit products must be table products",
                step=step,
                step_index=step_index,
                path="outputs",
            )
        if step.module_id == "visualization" and kind != "figure":
            raise _fail(
                "progressive_figure_product_kind",
                "visualization outputs must use kind 'figure'",
                step=step,
                step_index=step_index,
                path="outputs",
            )
        if step.module_id == "report" and kind != "report":
            raise _fail(
                "progressive_report_product_kind",
                "report module outputs must use kind 'report'",
                step=step,
                step_index=step_index,
                path="outputs",
            )


def _validate_scientific_action_runtime_contract(
    *,
    action: ScientificAction | None,
    step: ProgressiveSkeletonStep,
    step_index: int,
    outputs: Sequence[tuple[str, str]],
) -> None:
    """Enforce the exact product boundary published by the action owner."""

    if (step.module_id == "custom_analysis" and step.planned_analysis_role == "primary"
            and step.scientific_action_id == DESCRIPTIVE_SUMMARY_ACTION
            and tuple(outputs) != tuple((product, "custom") for product in DESCRIPTIVE_SUMMARY_OUTPUTS)):
        # This action also labels the separate typed distribution module;
        # only its empirical-summary owner publishes these two products.
        raise _fail(
            "progressive_scientific_action_outputs_mismatch",
            f"{DESCRIPTIVE_SUMMARY_ACTION} primary summary requires exact outputs "
            f"{list(DESCRIPTIVE_SUMMARY_OUTPUTS)!r}, each with semantic_role='custom'. "
            "Preserve the question, variables and population; repair the output declarations.",
            step=step, step_index=step_index, path="outputs",
        )
    contract = action.runtime_contract if action is not None else None
    if contract is None:
        return
    if tuple(outputs) != contract.outputs:
        raise _fail(
            "progressive_scientific_action_outputs_mismatch",
            f"{action.action_id} requires exact outputs {list(contract.outputs)!r}",
            step=step,
            step_index=step_index,
            path="outputs",
        )
    declared_inputs = tuple(reference.product_id for reference in step.product_inputs)
    accepted_inputs = contract.accepted_product_inputs
    if action.action_id == "prediction.external_validation":
        from .prediction_timing import external_validation_product_inputs

        accepted_inputs = (external_validation_product_inputs(step),)
    elif action.action_id == "prediction.subgroup_fairness" and step.prediction_subgroup_spec is not None:
        accepted_inputs = (("table:prediction_scores", step.prediction_subgroup_spec.subgroup_input_key),)
    if declared_inputs not in accepted_inputs:
        raise _fail(
            "progressive_scientific_action_inputs_mismatch",
            f"{action.action_id} requires exact product inputs "
            f"{' or '.join(repr(list(inputs)) for inputs in accepted_inputs)}",
            step=step,
            step_index=step_index,
            path="product_inputs",
        )
    non_dependencies = sorted(
        {
            reference.producer_step_id
            for reference in step.product_inputs
            if reference.producer_step_id not in step.depends_on
        }
    )
    if non_dependencies:
        raise _fail(
            "progressive_scientific_action_dependency_mismatch",
            "scientific-action product inputs must come from direct dependencies",
            step=step,
            step_index=step_index,
            path="product_inputs",
            detail={"non_dependency_producers": non_dependencies},
        )


def _compile_binary_association_sensitivity_capability(
    *,
    action: ScientificAction | None,
    context: ResearchContext,
    skeleton: ProgressivePlanSkeleton,
    step: ProgressiveSkeletonStep,
    step_index: int,
    outputs: Sequence[tuple[str, str]],
) -> str | None:
    """Compile effect authority only for the closed binary sensitivity shape."""

    # ``scientific_sensitivity`` is an article role, not an analysis family.
    # A validated non-association action retains its own execution boundary;
    # in particular, do not make a survival sensitivity inherit an odds-ratio
    # parent or grant it the binary association capability.
    if action is not None and action.analysis_family != "association":
        if step.functional_form_spec is not None:
            raise _fail(
                "progressive_functional_form_family_mismatch",
                "RCS-versus-linear model-term sensitivity belongs to the association owner",
                step=step, step_index=step_index, path="functional_form_spec",
            )
        return None

    scientific_outputs = [
        product_id
        for product_id, semantic_role in outputs
        if semantic_role == "scientific_sensitivity"
    ]
    parsed_output = (
        typed_product(scientific_outputs[0]) if len(scientific_outputs) == 1 else None
    )
    if not scientific_outputs:
        return None
    if (
        step.module_id != "custom_analysis"
        or step.planned_analysis_role != "sensitivity"
        or len(outputs) != 1
        or parsed_output is None
        or parsed_output[0] != "table"
        or not step.sensitivity_spec_ids
    ):
        raise _fail(
            "progressive_association_sensitivity_contract_invalid",
            "scientific_sensitivity requires one custom sensitivity step, one "
            "typed table output, and a non-empty unique sensitivity id roster",
            step=step,
            step_index=step_index,
            path="outputs",
        )
    # A step states a functional-form check by its form, whatever its id is
    # called: a step id is a name, and the repair this refusal carries names
    # the exact method a step without one needs.
    if (
        (
            "functional_form" in str(step.step_id or "").casefold()
            or step.functional_form_spec is not None
        )
        and str(step.custom_method or "").strip().casefold()
        not in FUNCTIONAL_FORM_EXECUTABLE_METHODS
    ):
        raise _fail(
            "progressive_functional_form_method_unsupported",
            "functional-form sensitivity must select one exact host-supported "
            "method: " + ", ".join(sorted(FUNCTIONAL_FORM_EXECUTABLE_METHODS)),
            step=step,
            step_index=step_index,
            path="custom_method",
        )
    parent_refs = [
        reference
        for reference in step.product_inputs
        if reference.product_id == ASSOCIATION_BINARY_SENSITIVITY_PARENT_PRODUCT
    ]
    if len(parent_refs) != 1:
        raise _fail(
            "progressive_association_sensitivity_parent_invalid",
            "scientific_sensitivity must consume exactly one "
            f"{ASSOCIATION_BINARY_SENSITIVITY_PARENT_PRODUCT!r} product",
            step=step,
            step_index=step_index,
            path="product_inputs",
        )
    parent_ref = parent_refs[0]
    parent_matches = [
        candidate
        for candidate in skeleton.steps[:step_index]
        if candidate.step_id == parent_ref.producer_step_id
    ]
    if len(parent_matches) != 1:
        raise _fail(
            "progressive_association_sensitivity_parent_invalid",
            "the declared adjusted-association producer must be one preceding step",
            step=step,
            step_index=step_index,
            path="product_inputs",
        )
    parent = parent_matches[0]
    if (
        parent.module_id != "adjusted_association"
        or parent.planned_analysis_role != "primary"
        or parent.outcome_type != "binary"
    ):
        raise _fail(
            "progressive_association_sensitivity_parent_invalid",
            "the inherited parent must be the primary binary "
            "adjusted_association module",
            step=step,
            step_index=step_index,
            path="product_inputs",
        )
    method = str(step.custom_method or "").strip().casefold()
    form = step.functional_form_spec
    if method in RCS_LINEAR_SENSITIVITY_METHODS or form is not None:
        if form is None or method not in RCS_LINEAR_SENSITIVITY_METHODS or len(step.sensitivity_spec_ids) != 1:
            raise _fail(
                "progressive_functional_form_target_missing",
                "RCS-versus-linear sensitivity requires one exact functional_form_spec and sensitivity id",
                step=step, step_index=step_index, path="functional_form_spec",
            )
        targets = [term for term in parent.model_terms if term.name == form.target_column]
        if len(targets) != 1 or targets[0].coding != "continuous":
            raise _fail(
                "progressive_functional_form_target_invalid",
                "functional-form target must be one continuous term of the inherited primary model",
                step=step, step_index=step_index, path="functional_form_spec.target_column",
            )
        prescribed = [spec for spec in (context.user_preferences.sensitivity_specs if context.user_preferences else ())
                      if spec.spec_id in step.sensitivity_spec_ids]
        operationalizations = dict(AdjustmentSetAuthority.from_context(context).operationalizations)
        if prescribed and any(
            spec.axis != "functional_form" or tuple(
                operationalizations.get(name, name) for name in spec.execution_variables
            ) != (form.target_column,)
            for spec in prescribed
        ):
            raise _fail(
                "progressive_functional_form_authority_mismatch",
                "functional-form target must match the exact prespecified sensitivity authority",
                step=step, step_index=step_index, path="functional_form_spec.target_column",
            )
    return ASSOCIATION_BINARY_SENSITIVITY_CAPABILITY_ID


def _identity_column(
    *,
    context: ResearchContext,
    step: ProgressiveSkeletonStep,
    step_index: int,
) -> str:
    declared = [name for name in step.raw_inputs if name in context.cohort.id_columns]
    if len(declared) == 1:
        return declared[0]
    ids = list(context.cohort.id_columns)
    if len(ids) == 1:
        return ids[0]
    raise _fail(
        "progressive_identity_column_ambiguous",
        "cohort definition needs exactly one stable row identity; declare one "
        f"of {ids!r} in raw_inputs",
        step=step,
        step_index=step_index,
        path="raw_inputs",
    )


def _study_eligibility(context: ResearchContext) -> list[str]:
    """The eligibility the study states itself, as the cohort step documents it."""

    return [
        *[str(value) for value in context.cohort.inclusion_criteria],
        *[f"Exclude: {value}" for value in context.cohort.exclusion_criteria],
    ]


def _eligibility_rows(descriptions: Iterable[str]) -> list[CohortEligibilityCriterion]:
    return [
        CohortEligibilityCriterion(
            criterion_id=f"criterion_{index:02d}",
            description=description,
        )
        for index, description in enumerate(descriptions, start=1)
    ]


def _eligibility_criteria(
    context: ResearchContext,
    skeleton: ProgressivePlanSkeleton,
) -> list[CohortEligibilityCriterion]:
    descriptions = _study_eligibility(context)
    # A stated spec replaces these once it is compiled; see
    # ``_plan_applying_population_spec``.
    if not descriptions and skeleton.cohort.selection_mode == "predicate_filtered":
        for group, items in (
            ("include", skeleton.cohort.inclusion),
            ("exclude", skeleton.cohort.exclusion),
        ):
            for item in items:
                descriptions.append(
                    f"{group} {item.concept_id} {item.op} within "
                    f"{item.anchor}[{item.start_offset_hours:g},"
                    f"{item.end_offset_hours:g})h using {item.aggregation}"
                )
    return _eligibility_rows(descriptions)


def _compile_table_one(
    *,
    context: ResearchContext,
    variables: Mapping[str, Any],
    step: ProgressiveSkeletonStep,
    step_index: int,
) -> TableOneSpec:
    group_by = str(step.table_one_group_by or "")
    row_intents = [item for item in step.table_one_variables if item.name != group_by]
    if not row_intents:
        raise _fail(
            "progressive_table_one_rows_missing",
            "Table 1 needs at least one row variable distinct from group_by",
            step=step,
            step_index=step_index,
            path="table_one_variables",
        )
    _require_variables(
        [group_by, *(item.name for item in row_intents)],
        variables=variables,
        step=step,
        step_index=step_index,
        path="table_one_variables",
    )
    try:
        validate_table_one_column_roles(
            (group_by, *(item.name for item in row_intents)), context
        )
    except ValueError as exc:
        raise _fail(
            "progressive_table_one_semantic_role_ineligible",
            str(exc),
            step=step,
            step_index=step_index,
            path="table_one_variables",
        ) from exc
    group_levels = closed_planning_levels_for(name=group_by, variables=dict(variables))
    if len(group_levels) < 2:
        raise _fail(
            "progressive_table_one_group_levels_unavailable",
            f"host has no closed two-level-or-more domain for {group_by!r}",
            step=step,
            step_index=step_index,
            path="table_one_group_by",
        )
    rows: list[TableOneVariableSpec] = []
    for index, item in enumerate(row_intents):
        variable = variables[item.name]
        levels = closed_planning_levels_for(name=item.name, variables=dict(variables))
        kind = _table_one_variable_kind(variable, levels)
        if kind == "categorical" and len(levels) < 2:
            raise _fail(
                "progressive_table_one_levels_unavailable",
                f"categorical variable {item.name!r} has no closed levels before "
                "extraction; leave it out of table_one_variables",
                step=step,
                step_index=step_index,
                path=f"table_one_variables[{index}]",
            )
        if kind == "continuous" and item.summary == "count_percent":
            raise _fail(
                "progressive_table_one_summary_incompatible",
                f"continuous variable {item.name!r} cannot use count_percent",
                step=step,
                step_index=step_index,
                path=f"table_one_variables[{index}]",
            )
        if kind == "categorical" and item.summary != "count_percent":
            raise _fail(
                "progressive_table_one_summary_incompatible",
                f"categorical variable {item.name!r} requires count_percent",
                step=step,
                step_index=step_index,
                path=f"table_one_variables[{index}]",
            )
        if kind in {"categorical", "ordinal"} and item.summary == "count_percent":
            if len(levels) < 2:
                raise _fail(
                    "progressive_table_one_levels_unavailable",
                    f"closed levels are unavailable for {item.name!r}",
                    step=step,
                    step_index=step_index,
                    path=f"table_one_variables[{index}]",
                )
            row_levels = list(levels)
        else:
            row_levels = list(levels) if kind == "ordinal" and levels else []
        if step.table_one_mode == "descriptive_smd_only":
            test = "none_descriptive_smd_only"
        elif item.summary in {"mean_sd", "both"}:
            test = "welch_t_or_anova"
        elif item.summary == "median_iqr":
            test = "mann_whitney_or_kruskal"
        else:
            test = "chi_square_with_fisher_exact_for_sparse_2x2"
        rows.append(
            TableOneVariableSpec(
                name=item.name,
                variable_kind=kind,
                summary=item.summary,
                test=test,
                levels=row_levels,
            )
        )
    descriptive = step.table_one_mode == "descriptive_smd_only"
    group_missingness = variables[group_by].missingness
    missing_group_policy = (
        "exclude_and_report"
        if group_missingness is not None and group_missingness.n_missing > 0
        else "fail_closed"
    )
    try:
        return TableOneSpec(
            schema_version=(
                "easyicu.table_one/2" if descriptive else "easyicu.table_one/1"
            ),
            group_by=group_by,
            group_levels=list(group_levels),
            variables=rows,
            include_overall=True,
            missing_group_policy=missing_group_policy,
            missingness_display="n_percent_by_group",
            p_values_required=not descriptive,
            p_value_adjustment=(
                "not_applicable_repeated_units"
                if descriptive
                else "none_descriptive_table"
            ),
            standardized_difference_mode="auto_binary_groups",
        )
    except ValidationError as exc:
        finding = exc.errors(include_input=False)[0]
        raise _fail(
            "progressive_table_one_contract_invalid",
            f"compiled Table 1 violates its typed contract: {finding['msg']}",
            step=step,
            step_index=step_index,
            path="table_one_variables",
        ) from exc


def _level_at(
    levels: Sequence[Any],
    index: int | None,
    *,
    label: str,
    step: ProgressiveSkeletonStep,
    step_index: int,
) -> Any:
    if index is None or index >= len(levels):
        raise _fail(
            "progressive_level_index_out_of_range",
            f"{label} index {index!r} is outside closed domain of size {len(levels)}",
            step=step,
            step_index=step_index,
            path=label,
        )
    return levels[index]


_DEFAULT_DISTRIBUTION_CONFIDENCE = 0.95


def _compile_distribution(
    *,
    variables: Mapping[str, Any],
    step: ProgressiveSkeletonStep,
    step_index: int,
    counts_only: bool = False,
    study_population: bool = False,
    interval_decision: DescriptiveIntervalDecision | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> ExposureOutcomeDistributionSpec:
    exposure = str(step.primary_exposure or "")
    outcome = str(step.outcome or "")
    _require_variables(
        [exposure, outcome],
        variables=variables,
        step=step,
        step_index=step_index,
        path="distribution_variables",
    )
    exposure_levels = closed_planning_levels_for(name=exposure, variables=dict(variables))
    outcome_levels = closed_planning_levels_for(name=outcome, variables=dict(variables))
    if len(exposure_levels) < 2 or len(outcome_levels) < 2:
        raise _fail(
            "progressive_distribution_levels_unavailable",
            "exposure and outcome both require closed domains with at least two levels",
            step=step,
            step_index=step_index,
            path="distribution_variables",
        )
    event = _level_at(
        outcome_levels,
        step.event_level_index,
        label="event_level_index",
        step=step,
        step_index=step_index,
    )
    if counts_only:
        if interval_decision is None and (
            step.repeated_unit_interval_method is not None
            or step.patient_weighted_interval_assumptions is not None
        ):
            raise _fail(
                "progressive_distribution_counts_only_interval_conflict",
                "counts-only authority cannot accept a patient interval method",
                step=step, step_index=step_index, path="repeated_unit_interval_method",
            )
        # Study authority or the shared source-bound ceiling forbids uncertainty
        # and effect contrasts. Compile only the observed denominators, counts, and
        # proportions; model-supplied contrast indexes carry no authority.
        inference_options: dict[str, Any] = {
            "schema_version": "easyicu.exposure_outcome_distribution/3",
            "interval_method": "none_counts_only",
            "repeated_unit_interval_method": None,
            "risk_difference_contrast": None,
            "dependence": None,
            "confidence_level": None,
        }
    else:
        # On the study population the exposure-level contrast would be a
        # crude comparison beside the plan's own primary estimate; the step
        # reports how often the exposure occurs and the outcome by level.
        contrast = None
        if not study_population:
            reference_index = step.reference_exposure_level_index
            comparison_index = step.comparison_exposure_level_index
            if (
                reference_index is None
                and comparison_index is None
                and len(exposure_levels) == 2
            ):
                # A binary exposure's contrast has no choice: the second level
                # against the first, as a binary model term's reference.
                reference_index, comparison_index = 0, 1
            reference = _level_at(
                exposure_levels,
                reference_index,
                label="reference_exposure_level_index",
                step=step,
                step_index=step_index,
            )
            comparison = _level_at(
                exposure_levels,
                comparison_index,
                label="comparison_exposure_level_index",
                step=step,
                step_index=step_index,
            )
            if reference_index == comparison_index:
                raise _fail(
                    "progressive_distribution_contrast_not_distinct",
                    "risk-difference comparison and reference levels must differ",
                    step=step,
                    step_index=step_index,
                    path="comparison_exposure_level_index",
                )
            contrast = ExposureOutcomeRiskDifferenceContrast(
                reference_exposure_level=reference,
                comparison_exposure_level=comparison,
            )
        inference_options = {
            "schema_version": "easyicu.exposure_outcome_distribution/2",
            "interval_method": "wilson",
            "repeated_unit_interval_method": step.repeated_unit_interval_method or "patient_cluster_robust_wald",
            "patient_weighted_interval_assumptions": step.patient_weighted_interval_assumptions,
            "risk_difference_contrast": contrast,
            "confidence_level": (
                _DEFAULT_DISTRIBUTION_CONFIDENCE
                if step.confidence_level is None
                else step.confidence_level
            ),
        }
    # Both ceilings share the same typed denominator/missingness owner and
    # targeted repair lane. A counts-only plan must not bypass that lane by
    # leaking a raw schema exception or silently changing its chosen denominator.
    try:
        spec = ExposureOutcomeDistributionSpec(
            exposure=exposure,
            exposure_levels=list(exposure_levels),
            outcome=outcome,
            outcome_levels=list(outcome_levels),
            outcome_positive_value=event,
            level_match_policy="exact_typed",
            denominator_policy=step.denominator_policy,
            missing_exposure_policy=step.missing_exposure_policy,
            missing_outcome_policy=step.missing_outcome_policy,
            undeclared_outcome_policy="fail_closed",
            **inference_options,
        )
    except ValidationError as exc:
        finding = exc.errors(
            include_input=False, include_context=False, include_url=False
        )[0]
        field = ".".join(str(value) for value in finding["loc"])
        raise _fail(
            "progressive_distribution_spec_invalid",
            "compiled exposure/outcome distribution violates its typed "
            f"contract: {finding['msg']}",
            step=step,
            step_index=step_index,
            path=field or "exposure_outcome_distribution",
        ) from exc
    if interval_decision is not None:
        spec = interval_decision.compile(spec)
    issues = distribution_policy_issues(spec, variables=variables, provenance=provenance)
    if issues:
        raise _fail(
            "progressive_distribution_missingness_authority_invalid",
            issues[0].message,
            step=step,
            step_index=step_index,
            path=issues[0].field,
        )
    return spec


def _compile_model_terms(
    *,
    variables: Mapping[str, Any],
    step: ProgressiveSkeletonStep,
    step_index: int,
    authorized_time_zero_covariates: frozenset[str] = frozenset(),
) -> tuple[list[ModelTermSpec], list[str], list[str], str, str]:
    names = [item.name for item in step.model_terms]
    _require_variables(
        names,
        variables=variables,
        step=step,
        step_index=step_index,
        path="model_terms",
    )
    if len(names) != len(set(names)):
        raise _fail(
            "progressive_model_term_duplicate",
            "model term names must be unique",
            step=step,
            step_index=step_index,
            path="model_terms",
        )
    compiled: list[ModelTermSpec] = []
    for index, item in enumerate(step.model_terms):
        variable = variables[item.name]
        variable_role = str(getattr(variable.role, "value", variable.role) or "")
        if item.role == "covariate" and item.name != step.outcome and variable_role in {
            "id",
            "time",
            "index",
            "meta",
            "outcome",
        }:
            raise _fail(
                "progressive_covariate_semantic_role_ineligible",
                f"covariate {item.name!r} has owner-declared semantic role "
                f"{variable_role!r}; baseline adjustment covariates cannot be "
                "identifiers, time coordinates, metadata, or outcomes",
                step=step,
                step_index=step_index,
                path=f"model_terms[{index}]",
            )
        if (
            item.role == "covariate"
            and variable_role
            in {"vital", "lab", "intervention", "ordinal_score", "composite_score"}
            and item.name not in authorized_time_zero_covariates
        ):
            raise _fail(
                "progressive_covariate_time_zero_authority_missing",
                f"covariate {item.name!r} has owner-declared dynamic clinical "
                f"role {variable_role!r}, but no exact user-reviewed "
                "at-or-before-time-zero authority; availability in the source "
                "catalog is not baseline adjustment authority",
                step=step,
                step_index=step_index,
                path=f"model_terms[{index}]",
            )
        observed = observed_levels_for(name=item.name, variables=dict(variables))
        declared, _declared_basis = declared_domain_for_variable(
            variables[item.name]
        )
        closed_domain = observed or list(declared or ())
        if item.coding == "continuous":
            if declared:
                raise _fail(
                    "progressive_model_continuous_coding_declared_domain",
                    f"continuous term {item.name!r} conflicts with its "
                    f"{_declared_basis or 'declared'} closed domain",
                    step=step,
                    step_index=step_index,
                    path=f"model_terms[{index}]",
                )
            levels = None
            reference = None
            transform = "identity"
        elif item.coding == "ordinal_linear":
            if len(closed_domain) < 2:
                raise _fail(
                    "progressive_model_levels_unavailable",
                    f"ordinal term {item.name!r} has no closed ordered domain",
                    step=step,
                    step_index=step_index,
                    path=f"model_terms[{index}]",
                )
            levels = [level_spelling(value) for value in closed_domain]
            reference = None
            transform = "declared_level_index"
        else:
            minimum = 2
            if len(closed_domain) < minimum or (
                item.coding == "binary" and len(closed_domain) != 2
            ):
                raise _fail(
                    "progressive_model_levels_unavailable",
                    f"{item.coding} term {item.name!r} has incompatible closed domain",
                    step=step,
                    step_index=step_index,
                    path=f"model_terms[{index}]",
                )
            levels = [level_spelling(value) for value in closed_domain]
            reference_value = _level_at(
                closed_domain,
                item.reference_level_index,
                label=f"model_terms[{index}].reference_level_index",
                step=step,
                step_index=step_index,
            )
            reference = level_spelling(reference_value)
            transform = "treatment_contrast"
        compiled.append(
            ModelTermSpec(
                name=item.name,
                role=item.role,
                coding=item.coding,
                levels=levels,
                reference_level=reference,
                transform=transform,
            )
        )
    exposures = [item for item in compiled if item.role == "exposure"]
    if len(exposures) != 1 or exposures[0].name != step.primary_exposure:
        raise _fail(
            "progressive_primary_exposure_term_mismatch",
            "model terms require exactly one exposure matching primary_exposure",
            step=step,
            step_index=step_index,
            path="model_terms",
        )
    covariates = [item.name for item in compiled if item.role == "covariate"]
    exposure_term = exposures[0]
    treatment_coded = exposure_term.coding in {"binary", "categorical"}
    exposure_levels = list(exposure_term.levels or ()) if treatment_coded else []
    reference = str(exposure_term.reference_level or "") if treatment_coded else ""
    if exposure_levels:
        if len(exposure_levels) == 2:
            primary_contrast = next(
                value for value in exposure_levels if value != reference
            )
        else:
            value = _level_at(
                exposure_levels,
                step.primary_contrast_level_index,
                label="primary_contrast_level_index",
                step=step,
                step_index=step_index,
            )
            primary_contrast = level_spelling(value)
            if primary_contrast == reference:
                raise _fail(
                    "progressive_primary_contrast_is_reference",
                    "primary contrast must differ from the exposure reference",
                    step=step,
                    step_index=step_index,
                    path="primary_contrast_level_index",
                )
    else:
        primary_contrast = ""
    return compiled, covariates, exposure_levels, reference, primary_contrast


def bound_roster_after_menu_exclusions(
    bound: Sequence[str], exclusions: Sequence[Any],
) -> list[str]:
    """The exact roster minus the candidates the Planner excluded by type.

    An exclusion naming a variable the bound roster does not hold (for example
    a candidate the host already kept out for its timing) removes nothing, so
    it cannot change the model. The planned covariates are still checked
    against the resulting roster.
    """

    excluded = {str(getattr(item, "name", "") or "").strip() for item in exclusions}
    return [name for name in bound if name not in excluded]


def _compile_adjusted_association(
    *,
    context: ResearchContext,
    variables: Mapping[str, Any],
    step: ProgressiveSkeletonStep,
    step_index: int,
    confounder_menu_exclusions: Sequence[Any] = (),
) -> list[PlannedModelRequirement]:
    exposure = str(step.primary_exposure or "")
    outcome = str(step.outcome or "")
    reserved_coordinates = set(
        materialized_input_column_authority(context).reserved_navigation_coordinates
    )
    model_coordinates = (
        ("primary_exposure", exposure),
        ("outcome", outcome),
        *(
            (f"model_terms[{index}]", term.name)
            for index, term in enumerate(step.model_terms)
        ),
    )
    for path, name in model_coordinates:
        if name in reserved_coordinates:
            raise _fail(
                "progressive_adjusted_model_uses_navigation_coordinate",
                f"host-reserved navigation coordinate {name!r} is not a "
                "statistical model field; keep it out of primary_exposure, "
                "outcome, and model_terms",
                step=step,
                step_index=step_index,
                path=path,
            )
    _require_variables(
        [exposure, outcome, *(step.outcome_definition.input_columns if step.outcome_definition else ())],
        variables=variables,
        step=step,
        step_index=step_index,
        path="adjusted_association",
    )
    adjustment_authority = AdjustmentSetAuthority.from_context(context)
    temporal_roles = adjustment_authority.operational_temporal_roles
    # Planner-selectable terms carry only the timing the host can prove from
    # typed facts (owner-declared demographics; window-derived measurements
    # bound at or before the landmark).  An exact roster carries the user's
    # reviewed timing instead; the two authorities are never mixed.
    host_timed_roles = (
        host_proven_temporal_roles(context)
        if adjustment_authority.selection != "exact"
        else {}
    )
    authorized_time_zero_covariates = frozenset(
        {
            name
            for name in adjustment_authority.operational_covariates
            if adjustment_authority.selection == "exact"
            and temporal_roles.get(name)
            in {"baseline_static", "at_or_before_time_zero"}
        }
        | {
            name
            for name, role in host_timed_roles.items()
            if role == "at_or_before_time_zero"
        }
    )
    terms, covariates, exposure_levels, reference, primary_contrast = (
        _compile_model_terms(
            variables=variables,
            step=step,
            step_index=step_index,
            authorized_time_zero_covariates=authorized_time_zero_covariates,
        )
    )
    if outcome in covariates:
        raise _fail(
            "progressive_model_outcome_is_covariate",
            "the declared outcome must not also appear as a model covariate",
            step=step,
            step_index=step_index,
            path="model_terms",
        )
    if adjustment_authority.selection != "exact":
        nonbaseline = [name for name in covariates if name not in host_timed_roles]
        if nonbaseline:
            raise _fail(
                "progressive_planner_covariate_baseline_authority_missing",
                "Planner-selected adjustment is limited to variables whose "
                "pre-time-zero availability the host can prove: owner-declared "
                "baseline demographics, or window-derived measurements bound at "
                "or before the typed landmark; unavailable timing authority "
                "cannot be replaced by a generated rationale",
                step=step,
                step_index=step_index,
                path="model_terms",
                detail={"ineligible_covariates": nonbaseline},
            )
    if adjustment_authority.selection == "exact":
        bound = list(adjustment_authority.operational_covariates)
        if adjustment_authority.rule and confounder_menu_exclusions:
            bound = bound_roster_after_menu_exclusions(bound, confounder_menu_exclusions)
        if covariates != bound:
            missing = [name for name in bound if name not in covariates]
            extra = [name for name in covariates if name not in bound]
            subgroups = [name for name in extra if name in stated_subgroup_columns(context)]
            message = (
                f"model_terms covariates must match the bound exact roster in order: "
                f"bound={bound!r}; planned={covariates!r}; missing={missing!r}; "
                f"extra={extra!r}. Return every bound covariate in order without "
                "adding other terms. "
                + (f"Extra stratifier/modifier columns {subgroups!r} belong to the "
                   "stratified/subgroup analysis, not this adjustment set. "
                   + ADJUSTED_ASSOCIATION_SUBGROUP_GUIDANCE if subgroups else "")
            )
            raise _fail(
                "progressive_adjustment_roster_mismatch",
                # Replay messages are bounded; the live repair retains every
                # name in the structured detail lists below.
                message[:2000],
                step=step, step_index=step_index, path="model_terms",
                detail={
                    "bound_covariates": bound, "planned_covariates": covariates,
                    "missing_covariates": missing, "extra_covariates": extra,
                    "subgroup_covariates": subgroups, "repair_scope": "current_step_only",
                },
            )
        authority_rationales = adjustment_authority.operational_rationales
        authority_temporal_roles = adjustment_authority.operational_temporal_roles
        covariate_rationales = {
            name: authority_rationales[name]
            for name in covariates
            if name in authority_rationales
        }
        covariate_temporal_roles = {
            name: authority_temporal_roles[name]
            for name in covariates
            if name in authority_temporal_roles
        }
    else:
        covariate_rationales = {
            term.name: str(term.clinical_rationale)
            for term in step.model_terms
            if term.role == "covariate" and term.name in covariates
        }
        covariate_temporal_roles = {
            name: host_timed_roles[name] for name in covariates
        }
    if step.effect_measure is not None and step.outcome_type != "binary":
        raise _fail(
            "progressive_effect_measure_requires_binary_outcome",
            f"effect_measure={step.effect_measure!r} selects a binary-outcome "
            f"estimator, but outcome_type is {step.outcome_type!r}; set "
            "effect_measure=null for a non-binary outcome",
            step=step,
            step_index=step_index,
            path="effect_measure",
        )
    # The host reads the measure the question names itself: a risk ratio is
    # declared exactly when the question asks for one on a binary primary.
    stated = {
        item.measure: item for item in question_effect_measures(context.research_question)
    }
    if step.effect_measure == "risk_ratio" and "risk_ratio" not in stated:
        raise _fail(
            "progressive_effect_measure_unrequested",
            "effect_measure='risk_ratio' is declared, but the question does not ask for "
            "a risk ratio or relative risk; set effect_measure=null for the odds-ratio "
            "default",
            step=step,
            step_index=step_index,
            path="effect_measure",
        )
    asked = stated.get("risk_ratio")
    if (
        asked is not None
        and "odds_ratio" not in stated
        and step.outcome_type == "binary"
        and step.planned_analysis_role == "primary"
        and step.effect_measure != "risk_ratio"
    ):
        raise _fail(
            "progressive_effect_measure_not_declared",
            f"the question asks for a risk ratio ({asked.quote!r}); set "
            "effect_measure='risk_ratio' on this binary primary",
            step=step,
            step_index=step_index,
            path="effect_measure",
        )
    # The odds ratio is the binary default; the risk-ratio estimator is used
    # only when the step declares it. Nothing here chooses from the data.
    method_family = (
        BINARY_ESTIMATOR_BY_EFFECT_MEASURE[step.effect_measure or "odds_ratio"]
        if step.outcome_type == "binary"
        else step.outcome_definition.estimator if step.outcome_definition is not None
        else ASSOCIATION_OLS_ESTIMATOR
    )
    # Only a family template sets this (the transport never carries it): the
    # covariates whose unmeasured rows the model keeps as their own state.
    unmeasured_category = [
        term.name
        for term in step.model_terms
        if term.role == "covariate"
        and term.missing_handling == "unmeasured_category"
        and term.name in covariates
    ]
    try:
        requirement = PlannedModelRequirement(
            requirement_id=f"{step.step_id}_primary",
            outcome=outcome,
            outcome_type=step.outcome_type,
            outcome_definition=step.outcome_definition,
            method_family=method_family,
            exposure_source=exposure,
            analysis_role="primary",
            analysis_set="source_aware",
            dependence=context_dependence_authority(context),
            required_for_step_success=True,
            covariates=covariates,
            covariate_rationales=covariate_rationales,
            covariate_temporal_roles=covariate_temporal_roles,
            model_terms=terms,
            exposure_levels=exposure_levels or None,
            exposure_reference_level=reference or None,
            primary_contrast_level=primary_contrast or None,
            baseline_missing_handling=(
                {"covariates": unmeasured_category} if unmeasured_category else None
            ),
        )
    except ValidationError as exc:
        issue = exc.errors(include_input=False)[0]
        raise _fail(
            "progressive_adjusted_model_contract_invalid",
            "the adjusted-model requirement violates its typed contract: "
            + str(issue.get("msg") or "invalid model requirement"),
            step=step,
            step_index=step_index,
            path="model_terms",
        ) from exc
    return [requirement]


def _compile_measurement_spec(
    outputs: Sequence[tuple[str, str]],
    *,
    step: ProgressiveSkeletonStep,
    step_index: int,
) -> MeasurementAuditSpec:
    try:
        return MeasurementAuditSpec(
            products=[
                MeasurementAuditProduct(
                    product_id=product_id.split(":", 1)[1],
                    audit=role,
                )
                for product_id, role in outputs
            ]
        )
    except ValidationError as exc:
        finding = exc.errors(include_input=False)[0]
        raise _fail(
            "progressive_measurement_audit_spec_invalid",
            f"compiled measurement audit violates its typed contract: {finding['msg']}",
            step=step,
            step_index=step_index,
            path="outputs",
        ) from exc


def _compile_robustness_spec(
    outputs: Sequence[tuple[str, str]],
    *,
    step: ProgressiveSkeletonStep,
    step_index: int,
) -> RobustnessReplaySpec:
    try:
        return RobustnessReplaySpec(
            products=[
                RobustnessReplayProduct(
                    product_id=product_id.split(":", 1)[1],
                    output=role,
                )
                for product_id, role in outputs
            ]
        )
    except ValidationError as exc:
        finding = exc.errors(include_input=False)[0]
        raise _fail(
            "progressive_robustness_replay_spec_invalid",
            f"compiled robustness replay violates its typed contract: {finding['msg']}",
            step=step,
            step_index=step_index,
            path="outputs",
        ) from exc


def _require_study_population_binding(
    *,
    skeleton: ProgressivePlanSkeleton,
    step: ProgressiveSkeletonStep,
    step_index: int,
    refs: Sequence[Any],
    producers: Mapping[str, str],
) -> None:
    """Bind a study-cohort consumer to exactly one preceding host root.

    A step estimating on the study population reads that one product and
    nothing else as its cohort; any other step naming it would read a
    population its own scope does not declare.
    """

    study_refs = [ref for ref in refs if ref.product_id in STUDY_POPULATION_PRODUCTS]
    if step.population_scope != STUDY_COHORT_SCOPE or is_study_population_root(step):
        if study_refs:
            raise _fail(
                "progressive_study_population_scope_mismatch",
                "only a study-cohort step may read the study-population product",
                step=step,
                step_index=step_index,
                path="product_inputs",
                detail={"product_ids": [ref.product_id for ref in study_refs]},
            )
        return
    roots = {
        source.step_id: source
        for source in skeleton.steps
        if is_study_population_root(source)
    }
    owner = producers.get(study_refs[0].product_id) if len(study_refs) == 1 else None
    if (
        len(refs) != 1
        or len(study_refs) != 1
        or owner is None
        or owner not in roots
        or study_refs[0].producer_step_id != owner
        or owner not in step.depends_on
    ):
        raise _fail(
            "progressive_study_population_binding_invalid",
            "a study-cohort step reads exactly one study-population product, "
            "published by a preceding host root it depends on",
            step=step,
            step_index=step_index,
            path="product_inputs",
            detail={
                "product_ids": [ref.product_id for ref in refs],
                "registered_owner": owner,
                "depends_on": list(step.depends_on),
            },
        )


def _compile_inputs(
    *,
    context: ResearchContext,
    skeleton: ProgressivePlanSkeleton,
    step: ProgressiveSkeletonStep,
    step_index: int,
    variables: Mapping[str, Any],
    producers: Mapping[str, str],
    outputs_by_step: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[ArtifactConsumptionContract]]:
    action = (
        scientific_action_for_id(
            analysis_type=skeleton.analysis_type,
            action_id=step.scientific_action_id,
        )
        if step.scientific_action_id is not None
        else None
    )
    runtime_contract = action.runtime_contract if action is not None else None
    reserved_coordinates = set(
        materialized_input_column_authority(context).reserved_navigation_coordinates
    )
    raw_names = list(step.raw_inputs)
    diagnostic_spec = step.covariate_balance_spec or step.cluster_size_spec
    diagnostic_identity = diagnostic_spec.unit_id_column if diagnostic_spec is not None else None
    if diagnostic_identity is not None and diagnostic_identity not in context.cohort.id_columns:
        raise _fail(
            "progressive_diagnostic_identity_not_bound",
            "the diagnostic unit ID must name a sealed cohort identity column",
            step=step, step_index=step_index, path="raw_inputs",
        )
    if (step.planned_analysis_role == "primary"
            and step.scientific_action_id == "descriptive.descriptive_summary"
            and context.endpoint is not None and context.endpoint.kind == "continuous"):
        outcome = variables.get(context.target_outcome)
        if (outcome is not None and outcome.role.value == "outcome"
                and outcome.name == context.endpoint.name and outcome.analysis_window
                and outcome.unit_normalization in {
                    "window_numeric_max", "window_numeric_min", "window_numeric_mean",
                    "window_numeric_first", "window_numeric_last",
                }):
            # This is the host's selected reduction of this exact concept,
            # not an arbitrary numeric column or a Planner-authored formula.
            raw_names = [
                outcome.name if name == outcome.source_concept else name for name in raw_names
            ]
    # An outcome-by-cluster comparison joins class labels to the cohort on its
    # row identity, and its typed spec names that identity among the inputs.
    # In a materialized run the identity is a reserved navigation coordinate;
    # it stays an input of this step (read from the typed cohort product), not
    # an analysis field of any other.
    comparison_identity = (
        _identity_column(context=context, step=step, step_index=step_index)
        if step.scientific_action_id == "phenotyping.outcome_by_cluster"
        else None
    )
    if comparison_identity is not None:
        raw_names.append(comparison_identity)
    if step.module_id == "absolute_risk_context":
        raw_names.extend(
            value for value in (step.primary_exposure, step.outcome) if value
        )
    visualization_raw_names = [
        name for name in raw_names if name not in reserved_coordinates
    ]
    if step.module_id == "visualization" and visualization_raw_names:
        raise _fail(
            "progressive_visualization_raw_input_forbidden",
            "a rendering-only visualization must consume digest-bound result "
            "products rather than raw cohort columns",
            step=step,
            step_index=step_index,
            path="raw_inputs",
            detail={
                "raw_inputs": visualization_raw_names,
                "repair": "set raw_inputs=[] and select exact typed result sources",
            },
        )
    if step.module_id in {"visualization", "report"}:
        # A terminal report cites sealed products; raw cohort columns would
        # make the report a second analysis owner and prevent the deterministic
        # feasibility/report executor from claiming the step.
        raw_names = []
    if step.module_id == "measurement_audit":
        # Observation semantics are host-verified context authority.  An audit
        # that receives only the model-selected representative column cannot
        # re-run the count/flag/status reconciliation and silently reports a
        # complete event status as ordinary measurement availability.  Carry
        # the small typed dependency closure mechanically; the model still
        # chooses whether a measurement-audit module belongs in the plan.
        for descriptor in context.variables:
            semantics = descriptor.observation_semantics
            if semantics is None:
                continue
            raw_names.extend(
                value
                for value in (
                    descriptor.name,
                    semantics.event_count_column,
                    semantics.measured_column,
                    semantics.representative_column,
                    semantics.event_status_column,
                )
                if value and value in variables
            )
    if (
        step.module_id == "custom_analysis"
        and step.planned_analysis_role == "sensitivity"
        and step.sensitivity_spec_ids
    ):
        primary_producer_ids = {
            reference.producer_step_id
            for reference in step.product_inputs
            if reference.product_id == "table:adjusted_association_estimates"
        }
        for upstream in skeleton.steps:
            if (
                upstream.step_id in primary_producer_ids
                and upstream.planned_analysis_role == "primary"
            ):
                # The cohort already owns temporal eligibility. A refit needs
                # model columns and dependence, not extra time/identity inputs
                # that would masquerade as a second restriction coordinate.
                dependence = context_dependence_authority(context)
                raw_names.extend([upstream.primary_exposure, upstream.outcome,
                                  *(term.name for term in upstream.model_terms),
                                  *([dependence.group_source] if dependence is not None else [])])
    raw = _require_variables(
        [
            name
            for name in raw_names
            if name != diagnostic_identity and (name not in reserved_coordinates or name == comparison_identity)
        ],
        variables=variables,
        step=step,
        step_index=step_index,
        path="raw_inputs",
    )
    if _is_ungrouped_baseline_summary(step):
        ineligible = [name for name in raw if variables[name].role.value in {"id", "index", "meta", "time"}]
        if ineligible:
            raise _fail(
                "progressive_baseline_summary_semantic_role_ineligible",
                "A baseline summary requires clinical value variables; identifiers and measurement metadata "
                "belong to cohort accounting or data-quality outputs, not patient-characteristic rows.",
                step=step, step_index=step_index, path="raw_inputs",
                detail={"columns": ineligible},
            )
    for name in raw:
        try:
            require_supported_variable_source(variables[name], context.cohort.database)
        except ConceptSourceUnavailableError as exc:
            raise _fail(
                "progressive_raw_input_structurally_unavailable",
                str(exc), step=step, step_index=step_index, path="raw_inputs",
                detail={"column": name, "source_concepts": [r.concept_id for r in exc.receipts]},
            ) from exc
    inputs = list(raw)
    if diagnostic_identity is not None:
        inputs.append(diagnostic_identity)
    if (
        step.module_id not in {"cohort_definition", "visualization"}
        and step.population_scope != STUDY_COHORT_SCOPE
        and not (
            runtime_contract is not None and runtime_contract.required_product_inputs
        )
        and "artifact:analysis_cohort" in producers
    ):
        inputs.append("artifact:analysis_cohort")
    refs = list(step.product_inputs)
    for index, reference in enumerate(refs):
        source = next(
            (candidate for candidate in skeleton.steps[:step_index]
             if candidate.step_id == reference.producer_step_id),
            None,
        )
        if (
            source is not None
            and _is_ungrouped_baseline_summary(source)
            and reference.product_id == source.outputs[0].product_id
        ):
            refs[index] = reference.model_copy(update={
                "product_id": _canonical_outputs(source)[0][0],
            })
    _require_study_population_binding(
        skeleton=skeleton, step=step, step_index=step_index, refs=refs, producers=producers
    )
    if (
        step.module_id == "visualization"
        and len(refs) > _MAX_VISUALIZATION_SOURCE_PRODUCTS
    ):
        raise _fail(
            "progressive_visualization_source_budget_exceeded",
            "a rendering-only visualization binds too many direct result sources "
            "for one independently traceable figure",
            step=step,
            step_index=step_index,
            path="product_inputs",
            detail={
                "source_products": [reference.product_id for reference in refs],
                "source_product_count": len(refs),
                "max_source_products": _MAX_VISUALIZATION_SOURCE_PRODUCTS,
            },
        )
    if step.module_id == "visualization" and not refs:
        for dependency in step.depends_on:
            for product_id in outputs_by_step.get(dependency, ()):
                parsed = typed_product(product_id)
                if parsed is not None and parsed[0] in {"table", "statistic"}:
                    inputs.append(product_id)
    for reference in refs:
        owner = producers.get(reference.product_id)
        if owner is None:
            raise _fail(
                "progressive_product_reference_mismatch",
                f"{reference.product_id!r} has no preceding host-registered "
                f"owner; declared producer was {reference.producer_step_id!r}",
                step=step,
                step_index=step_index,
                path="product_inputs",
            )
        reference_product = typed_product(reference.product_id)
        strict_visualization_reference = (
            step.module_id == "visualization"
            and reference_product is not None
            and reference_product[0] in {"table", "statistic"}
        )
        if (
            runtime_contract is not None
            and (reference.producer_step_id != owner or owner not in step.depends_on)
        ) or (strict_visualization_reference and owner not in step.depends_on):
            raise _fail(
                "progressive_product_dependency_mismatch",
                "a strict result consumer must bind the exact product owner as "
                "a direct dependency",
                step=step,
                step_index=step_index,
                path="product_inputs",
                detail={
                    "product_id": reference.product_id,
                    "declared_producer": reference.producer_step_id,
                    "registered_producer": owner,
                    "depends_on": list(step.depends_on),
                },
            )
        # Product ids have one preceding owner by construction. Resolve that
        # owner from the host registry instead of making the model repeat an
        # already-known edge correctly in two fields. Exact host executors in
        # ``_COHORT_FRAME_ONLY_MODULES`` read only the sealed cohort plus their
        # declared raw columns/specification. An outline dependency can order
        # those steps, but its table/report product must not become a second
        # data-frame input that the executor neither reads nor receipts.
        parsed_reference = typed_product(reference.product_id)
        primary_population_reference = (
            step.module_id == "absolute_risk_context"
            and reference.product_id == "table:adjusted_association_estimates"
            and any(
                source.step_id == owner and source.planned_analysis_role == "primary"
                for source in skeleton.steps
            )
        )
        study_population_reference = (
            step.population_scope == STUDY_COHORT_SCOPE
            and reference.product_id in STUDY_POPULATION_PRODUCTS
        )
        if (
            step.module_id not in _COHORT_FRAME_ONLY_MODULES
            or primary_population_reference
            or study_population_reference
        ) and not (
            step.module_id == "report"
            and parsed_reference is not None
            and parsed_reference[0] == "figure"
        ):
            inputs.append(reference.product_id)
    if step.module_id == "absolute_risk_context":
        from .population_requirements import validate_population_choice

        try:
            validate_population_choice(
                context, product="table:absolute_risk_context",
                scope=step.population_scope, change_reason=step.population_scope_change_reason,
            )
        except ValueError as exc:
            raise _fail("progressive_population_requirement_drift", str(exc),
                        step=step, step_index=step_index, path="population_scope") from exc
        primary_product = "table:adjusted_association_estimates"
        if step.population_scope == "analysis_cohort" and primary_product in inputs:
            # Name the repair: the scope is outline-sealed, so the one thing a
            # step can change is the product it binds; following the primary
            # step in depends_on does not require reading its result.
            raise _fail(
                "progressive_population_scope_conflict",
                "analysis_cohort scope cannot also bind a primary-model population: "
                f"remove {primary_product} from product_inputs (the outline-sealed "
                "population_scope='analysis_cohort' reads the broader cohort, and "
                "depending on the primary step does not require binding its result)",
                step=step, step_index=step_index, path="population_scope",
            )
        if step.population_scope == "primary_model":
            owner = producers.get(primary_product)
            primary = next((source for source in skeleton.steps if source.step_id == owner), None)
            if primary is None or primary.planned_analysis_role != "primary":
                raise _fail(
                    "progressive_primary_population_owner_missing",
                    "primary_model scope requires a preceding supported primary model result",
                    step=step, step_index=step_index, path="population_scope",
                )
            if (step.primary_exposure, step.outcome) != (primary.primary_exposure, primary.outcome):
                raise _fail(
                    "progressive_primary_population_variables_mismatch",
                    "the descriptive population adapter must use the primary model's exposure and outcome",
                    step=step, step_index=step_index, path="population_scope",
                )
            inputs.append(primary_product)
    inputs = list(dict.fromkeys(inputs))
    if step.module_id == "visualization":
        diagnostic_inputs = [
            product for product in inputs
            if any(source.step_id == producers.get(product) and source.functional_form_spec is not None
                   for source in skeleton.steps)
        ]
        if "table:robustness_matrix" in inputs and diagnostic_inputs:
            raise _fail(
                "progressive_robustness_diagnostic_display_mismatch",
                "functional-form diagnostics are not effect estimates: retain them in the report as a diagnostic table, outside the robustness-matrix figure",
                step=step, step_index=step_index, path="product_inputs",
                detail={"diagnostic_inputs": diagnostic_inputs},
            )
        invalid_sources = [
            value
            for value in inputs
            if (parsed := typed_product(value)) is None
            or parsed[0] not in {"table", "statistic"}
        ]
        if invalid_sources:
            raise _fail(
                "progressive_visualization_source_kind_invalid",
                "a rendering-only visualization may bind only typed table or "
                "statistic result products",
                step=step,
                step_index=step_index,
                path="product_inputs",
                detail={
                    "invalid_sources": invalid_sources,
                    "allowed_source_kinds": ["table", "statistic"],
                },
            )
        if len(inputs) > _MAX_VISUALIZATION_SOURCE_PRODUCTS:
            raise _fail(
                "progressive_visualization_source_budget_exceeded",
                "a rendering-only visualization binds too many direct result "
                "sources for one independently traceable figure",
                step=step,
                step_index=step_index,
                path="product_inputs",
                detail={
                    "source_products": inputs,
                    "source_product_count": len(inputs),
                    "max_source_products": _MAX_VISUALIZATION_SOURCE_PRODUCTS,
                    "repair": (
                        "select only products that contribute reader-visible "
                        "values to this figure; use separate rendering steps "
                        "for other article roles"
                    ),
                },
            )
    consumption = [
        ArtifactConsumptionContract(
            input_key=value,
            mode="all_rows",
            role_column=None,
            expected_roles=[],
        )
        for value in inputs
        if step.module_id == "visualization" and value.startswith("table:")
    ]
    return inputs, consumption


def _unique_host_method_layer_binding(
    layer: str,
    *,
    allowed_citations: frozenset[str],
) -> tuple[str, tuple[str, ...], str] | None:
    """Compile one unambiguous run-bound method card into a typed binding."""

    cards = tuple(
        card
        for card in METHOD_CARDS
        if card.layer == layer and card.source_key in allowed_citations
    )
    source_keys = tuple(dict.fromkeys(card.source_key for card in cards))
    if len(source_keys) != 1:
        return None
    source_key = source_keys[0]
    source_cards = tuple(card for card in cards if card.source_key == source_key)
    elements = tuple(
        dict.fromkeys(
            element for card in source_cards for element in card.design_elements
        )
    )
    requirements = tuple(dict.fromkeys(card.requirement for card in source_cards))
    if not elements or not requirements:
        return None
    return (
        source_key,
        elements,
        "Apply the host-compiled run-bound method obligation: "
        + " ".join(requirements),
    )


def _compile_literature(
    step: ProgressiveSkeletonStep,
    *,
    allowed_citations: frozenset[str],
    step_index: int,
    host_reporting_source_key: str | None = None,
    host_interpretation_source_key: str | None = None,
    host_missing_data_binding: tuple[str, tuple[str, ...], str] | None = None,
) -> tuple[list[str], list[LiteratureDesignBinding]]:
    bindings_by_key: dict[str, list[ProgressiveLiteratureBinding]] = {}
    for item in step.literature_bindings:
        bindings_by_key.setdefault(item.citation_key, []).append(item)
    host_bindings: list[tuple[str | None, Sequence[str], str]] = [
        (
            host_reporting_source_key,
            ("reporting",),
            "Apply the host-sealed article reporting standard to this study's "
            "methods and results.",
        ),
        (
            host_interpretation_source_key,
            ("outcome",),
            "Report an absolute outcome measure alongside each model ratio "
            "estimate so interpretation is not ratio-only.",
        ),
    ]
    if host_missing_data_binding is not None:
        host_bindings.append(host_missing_data_binding)
    for source_key, required_elements, application in host_bindings:
        if source_key is None:
            continue
        existing_elements = {
            element
            for binding in bindings_by_key.get(source_key, ())
            for element in binding.design_elements
        }
        missing_elements = [
            element for element in required_elements if element not in existing_elements
        ]
        if missing_elements:
            bindings_by_key.setdefault(source_key, []).append(
                ProgressiveLiteratureBinding(
                    citation_key=source_key,
                    design_elements=missing_elements,
                    application=application,
                    divergence=None,
                )
            )
    keys = list(bindings_by_key)
    unknown = sorted(set(keys) - allowed_citations)
    if unknown:
        raise _fail(
            "progressive_unknown_literature_source",
            f"citation keys are outside the sealed run roster: {unknown!r}",
            step=step,
            step_index=step_index,
            path="literature_bindings",
        )

    compiled: list[LiteratureDesignBinding] = []
    for citation_key, bindings in bindings_by_key.items():
        design_elements = list(
            dict.fromkeys(
                element for binding in bindings for element in binding.design_elements
            )
        )
        applications = list(dict.fromkeys(binding.application for binding in bindings))
        divergences = list(
            dict.fromkeys(
                binding.divergence
                for binding in bindings
                if binding.divergence is not None
            )
        )
        application = "\n".join(applications)
        divergence = "\n".join(divergences) if divergences else None
        try:
            binding = LiteratureDesignBinding(
                citation_key=citation_key,
                design_elements=design_elements,
                application=application,
                divergence=divergence,
            )
        except ValidationError as exc:
            finding = exc.errors(include_input=False)[0]
            field = ".".join(str(value) for value in finding["loc"])
            code = (
                "progressive_literature_merge_overflow"
                if finding["type"] == "string_too_long"
                else "progressive_literature_merge_invalid"
            )
            raise _fail(
                code,
                f"coalescing citation {citation_key!r} violates the {field} "
                f"contract: {finding['msg']}",
                step=step,
                step_index=step_index,
                path=f"literature_bindings.{field}",
            ) from exc
        compiled.append(binding)
    return keys, compiled


def _compile_phenotype_comparison_spec(
    context: ResearchContext, step: ProgressiveSkeletonStep, step_index: int,
) -> PhenotypeComparisonSpec | None:
    if step.scientific_action_id != "phenotyping.outcome_by_cluster":
        return None
    try:
        if not step.phenotyping_comparison_variables:
            raise ValueError("phenotype_comparison_roster_missing")
        variables = {v.name: v for v in context.variables}
        names = [v.name for v in step.phenotyping_comparison_variables]
        validate_table_one_column_roles(names, context)
        declared_outcomes = set(context.cohort.outcome_columns) | {context.target_outcome}
        outcomes = [name for name in names if name in declared_outcomes]
        if not outcomes:
            raise ValueError("phenotype_comparison_outcome_missing")
        rows = []
        for item in step.phenotyping_comparison_variables:
            levels = closed_planning_levels_for(name=item.name, variables=variables)
            kind = _table_one_variable_kind(variables[item.name], levels)
            if kind == "categorical" and len(levels) < 2:
                raise ValueError("phenotype_comparison_levels_unavailable")
            if (kind == "categorical" and item.summary != "count_percent") or (kind == "continuous" and item.summary == "count_percent"):
                raise ValueError("phenotype_comparison_summary_incompatible")
            rows.append(TableOneVariableSpec(
                name=item.name, variable_kind=kind, summary=item.summary,
                test="none_descriptive_smd_only", levels=list(levels) if kind != "continuous" else [],
            ))
        return PhenotypeComparisonSpec(
            identity_column=_identity_column(context=context, step=step, step_index=step_index),
            variables=rows, outcome_columns=outcomes,
        )
    except (ValueError, KeyError) as exc:
        reason = str(exc).partition(":")[0]
        if not reason.startswith("phenotype_comparison_"):
            reason = "phenotype_comparison_spec_invalid"
        raise _fail("progressive_" + reason, str(exc), step=step, step_index=step_index,
                    path="phenotyping_comparison_variables") from exc


def _compile_one_step(
    *,
    context: ResearchContext,
    skeleton: ProgressivePlanSkeleton,
    step: ProgressiveSkeletonStep,
    step_index: int,
    variables: Mapping[str, Any],
    allowed_citations: frozenset[str],
    producers: Mapping[str, str],
    outputs_by_step: Mapping[str, Sequence[str]],
    host_reporting_source_key: str | None = None,
    host_interpretation_source_key: str | None = None,
    host_missing_data_binding: tuple[str, tuple[str, ...], str] | None = None,
) -> _CompiledStep:
    action: ScientificAction | None = None
    if step.scientific_action_id is not None:
        try:
            action = scientific_action_for_id(
                analysis_type=skeleton.analysis_type,
                action_id=step.scientific_action_id,
            )
        except ScientificActionGapError as exc:
            raise _fail(
                "progressive_scientific_action_invalid",
                str(exc),
                step=step,
                step_index=step_index,
                path="scientific_action_id",
            ) from exc
    validate_progressive_module_action_compatibility(
        step,
        available_action_ids=tuple(
            item.action_id
            for item in scientific_actions_for_analysis_type(skeleton.analysis_type).actions
            if item.execution_mode != "not_available"
        ),
        step_index=step_index,
        phase="compile",
    )
    try:
        output_pairs = _canonical_outputs(step)
    except ValueError as exc:
        raise _fail(
            "progressive_conflicting_output_role",
            str(exc),
            step=step,
            step_index=step_index,
            path="outputs",
        ) from exc
    ordered_stratified_contract = _compile_ordered_stratified_contract(
        context=context,
        skeleton=skeleton,
        step=step,
        step_index=step_index,
        variables=variables,
        output_pairs=output_pairs,
    )
    _validate_outputs(output_pairs, step=step, step_index=step_index)
    if step.scientific_action_id == PHENOTYPING_PRIMARY_ACTION:
        try:
            require_phenotyping_features(
                step.phenotyping_feature_columns, inputs=step.raw_inputs,
                descriptors=context.variables,
                outcome_columns=(*context.cohort.outcome_columns, *([context.target_outcome] if context.target_outcome else [])),
            )
        except ValueError as exc:
            raise _fail(
                "progressive_" + str(exc).partition(":")[0], str(exc),
                step=step, step_index=step_index, path="phenotyping_feature_columns",
            ) from exc
    _validate_scientific_action_runtime_contract(
        action=action,
        step=step,
        step_index=step_index,
        outputs=output_pairs,
    )
    association_sensitivity_capability = (
        _compile_binary_association_sensitivity_capability(
            action=action,
            context=context,
            skeleton=skeleton,
            step=step,
            step_index=step_index,
            outputs=output_pairs,
        )
    )
    inputs, consumption = _compile_inputs(
        context=context,
        skeleton=skeleton,
        step=step,
        step_index=step_index,
        variables=variables,
        producers=producers,
        outputs_by_step=outputs_by_step,
    )
    if host_interpretation_source_key is None and step.model_terms:
        interpretation_sources = tuple(
            dict.fromkeys(
                binding.citation_key
                for binding in step.literature_bindings
                if "interpretation"
                in method_binding_support(
                    binding.citation_key,
                    ["outcome"],
                )["matched_layers"]
            )
        )
        if len(interpretation_sources) == 1:
            host_interpretation_source_key = interpretation_sources[0]
    citation_keys, literature = _compile_literature(
        step,
        allowed_citations=allowed_citations,
        step_index=step_index,
        host_reporting_source_key=host_reporting_source_key,
        host_interpretation_source_key=host_interpretation_source_key,
        host_missing_data_binding=host_missing_data_binding,
    )
    method = (
        "ordinal_stratified_descriptive_analysis"
        if ordered_stratified_contract
        else "descriptive_cohort_summary"
        if _is_ungrouped_baseline_summary(step)
        else step.custom_method or _METHOD_BY_MODULE[step.module_id]
    )
    if step.module_id == "absolute_risk_context" and "table:adjusted_association_estimates" in inputs:
        method = "primary_population_absolute_risk_context"
    study_root = is_study_population_root(step)
    if study_root:
        product = output_pairs[0][0]
        if (
            locked_primary_cohort_product(product, locked_cohort_name=skeleton.cohort.name)
            is not None
        ):
            raise _fail(
                "progressive_study_population_product_is_locked_cohort",
                "the study-population product must not name the plan's locked cohort",
                step=step,
                step_index=step_index,
                path="outputs",
                detail={"product_id": product, "cohort_name": skeleton.cohort.name},
            )
        method = HOST_BOUND_COHORT_METHOD
    sensitivity_spec_ids = list(step.sensitivity_spec_ids)
    if step.module_id == "robustness_replay":
        # Foundation robustness intents are already validated, typed host
        # authority.  The model chooses the replay step layout, but it must not
        # be able to orphan one of those intents merely by omitting its id from
        # the step materialization.  Preserve any separately prespecified
        # timing/functional-form ids and mechanically close the foundation ids
        # onto their registered replay owner.
        sensitivity_spec_ids = list(
            dict.fromkeys(
                [
                    *sensitivity_spec_ids,
                    *(intent.spec_id for intent in skeleton.robustness_intents),
                ]
            )
        )
    kwargs: dict[str, Any] = {
        "step_id": step.step_id,
        "planned_analysis_role": step.planned_analysis_role,
        "intent": step.objective,
        "inputs": inputs,
        "expected_outputs": [product for product, _role in output_pairs],
        "method": (repeated_measure_compiled_method(step) if step.scientific_action_id in REPEATED_ACTIONS else
                   external_validation_method(step.external_validation_spec) if step.external_validation_spec
                   else prediction_subgroup_method(step.prediction_subgroup_spec) if step.prediction_subgroup_spec
                   else prediction_bootstrap_method(step.bootstrap_spec) if step.bootstrap_spec else method),
        "scientific_action_id": step.scientific_action_id,
        "icu_rule_refs": [],
        "sensitivity_spec_ids": sensitivity_spec_ids,
        "functional_form_spec": step.functional_form_spec,
        "population_scope_change_reason": step.population_scope_change_reason,
        "population_scope": (
            "primary_model" if method == "primary_population_absolute_risk_context"
            else None if step.population_scope == STUDY_COHORT_SCOPE
            else step.population_scope
        ),
        "phenotyping_feature_columns": step.phenotyping_feature_columns,
        "phenotype_comparison_spec": _compile_phenotype_comparison_spec(context, step, step_index),
        "covariate_balance_spec": step.covariate_balance_spec,
        "cluster_size_spec": step.cluster_size_spec,
        "literature_citation_keys": citation_keys,
        "literature_design_bindings": literature,
        "input_consumption_contracts": consumption,
    }
    if step.data_preparation is not None:
        from ..contracts.model_terms import preparation_method

        kwargs["method"] = preparation_method(kwargs["method"], step.data_preparation)
    if (step.step_id == "family_cohort_flow_figure" and step.module_id == "visualization"
        and inputs == ["table:cohort_flow"] and output_pairs == [("figure:cohort_flow", "figure")]):
        from ..contracts.figure_plan import COHORT_FLOW_FIGURE_PANELS

        kwargs["figure_panels"] = [panel.bind(figure_output="figure:cohort_flow")
                                   for panel in COHORT_FLOW_FIGURE_PANELS]
    if step.module_id == "cohort_definition" and not study_root:
        kwargs["cohort_definition_spec"] = CohortDefinitionSpec(
            identity_column=_identity_column(
                context=context,
                step=step,
                step_index=step_index,
            ),
            eligibility_criteria=_eligibility_criteria(context, skeleton),
        )
    elif step.module_id == "table_one":
        spec = _compile_table_one(
            context=context,
            variables=variables,
            step=step,
            step_index=step_index,
        )
        kwargs["table_one_spec"] = spec
        kwargs["inputs"] = list(
            dict.fromkeys(
                [
                    *inputs,
                    spec.group_by,
                    *(item.name for item in spec.variables),
                ]
            )
        )
    elif step.module_id == "exposure_outcome_distribution":
        interval_decision = (
            descriptive_interval_decision(context, analysis_type=skeleton.analysis_type)
            if canonical_analysis_family(skeleton.analysis_type) == "descriptive_epidemiology"
            else None
        )
        spec = _compile_distribution(
            variables=variables,
            step=step,
            step_index=step_index,
            counts_only=descriptive_counts_only_required(
                context, analysis_type=skeleton.analysis_type,
            ),
            study_population=step.population_scope == STUDY_COHORT_SCOPE,
            interval_decision=interval_decision,
            provenance=context.cohort.provenance,
        )
        kwargs["exposure_outcome_distribution_spec"] = spec
        kwargs["scientific_capability"] = "descriptive_exposure_outcome_distribution_v1"
        if (
            step.planned_analysis_role == "primary"
            or step.population_scope == STUDY_COHORT_SCOPE
        ) and post_baseline_exposure(context, spec.exposure)[0]:
            kwargs["descriptive_claim"] = DescriptiveClaimContract(
                unresolved_limitations=(
                    "post_baseline_exposure_opportunity_unresolved",
                )
            )
        elif step.planned_analysis_role == "primary" and descriptive_counts_only_required(
            context, analysis_type=skeleton.analysis_type,
        ):
            kwargs["descriptive_claim"] = DescriptiveClaimContract(
                unresolved_limitations=("counts_only_design",)
            )
        elif step.planned_analysis_role == "primary" and interval_decision is not None:
            # A descriptive study's own primary result: unadjusted group risks
            # with the intervals its variance design grants.
            kwargs["descriptive_claim"] = DescriptiveClaimContract(
                unresolved_limitations=("descriptive_study_design",)
            )
        kwargs["inputs"] = list(dict.fromkeys([*inputs, spec.exposure, spec.outcome]))
    elif step.module_id == "continuous_outcome_summary":
        try:
            columns = continuous_summary_columns(
                grouping=str(step.primary_exposure or ""), raw_inputs=step.raw_inputs,
                variables=variables, planning_context=context,
            )
        except ValueError as exc:
            raise _fail("progressive_continuous_outcome_invalid", str(exc),
                        step=step, step_index=step_index, path="raw_inputs") from exc
        kwargs["inputs"] = [value for value in inputs if ":" in value] + list(columns)
        if post_baseline_exposure(context, columns[0])[0]:
            kwargs["descriptive_claim"] = DescriptiveClaimContract(
                unresolved_limitations=("post_baseline_exposure_opportunity_unresolved",),
            )
    elif step.module_id == "measurement_audit":
        kwargs["measurement_audit_spec"] = _compile_measurement_spec(
            output_pairs,
            step=step,
            step_index=step_index,
        )
    elif step.module_id == "adjusted_association":
        kwargs["model_requirements"] = _compile_adjusted_association(
            context=context,
            variables=variables,
            step=step,
            step_index=step_index,
            confounder_menu_exclusions=skeleton.confounder_menu_exclusions,
        )
        kwargs["scientific_capability"] = "association_adjusted_v1"
        kwargs["inputs"] = list(
            dict.fromkeys(
                [
                    *inputs,
                    str(step.primary_exposure),
                    str(step.outcome),
                    *(item.name for item in step.model_terms),
                    *(step.outcome_definition.input_columns if step.outcome_definition else ()),
                    *(requirement.dependence.group_source for requirement in kwargs["model_requirements"]
                      if requirement.dependence is not None),
                ]
            )
        )
    elif step.module_id == "robustness_replay":
        kwargs["robustness_replay_spec"] = _compile_robustness_spec(
            output_pairs,
            step=step,
            step_index=step_index,
        )
    elif association_sensitivity_capability is not None:
        kwargs["scientific_capability"] = association_sensitivity_capability
    elif (step.scientific_action_id == "association.effect_modification"
          and step.custom_method == "prespecified_effect_modification"):
        parents = [candidate for candidate in skeleton.steps[:step_index]
                   if candidate.step_id in step.depends_on and candidate.module_id == "adjusted_association"
                   and candidate.planned_analysis_role == "primary"]
        if len(parents) != 1 or step.planned_analysis_role != "secondary":
            raise _fail("progressive_adjusted_model_contract_invalid", "Effect modification needs one preceding primary model.",
                        step=step, step_index=step_index, path="depends_on")
        parent = _compile_adjusted_association(
            context=context,
            variables=variables,
            step=parents[0],
            step_index=step_index,
            confounder_menu_exclusions=skeleton.confounder_menu_exclusions,
        )[0]
        modifiers = []
        from .adjustment_authority import context_stated_variables
        from .question_requirements import concept_relatives

        relatives = concept_relatives(context)
        modifier_names = dict.fromkeys(name for item in context_stated_variables(context, "stated_subgroups")
                                       for name in step.raw_inputs if item.concept and name in relatives(item.concept))
        for name in modifier_names:
            existing = next((term for term in parent.model_terms if term.name == name), None)
            levels = observed_levels_for(name=name, variables=dict(variables)) or list(declared_domain_for_variable(variables[name])[0] or ())
            if len(levels) < 2:
                raise _fail("progressive_adjusted_model_contract_invalid", "A modifier requires closed levels.",
                            step=step, step_index=step_index, path="raw_inputs")
            modifiers.append(existing or ModelTermSpec(name=name, role="covariate", coding="binary" if len(levels) == 2 else "categorical",
                                                       levels=[level_spelling(value) for value in levels], reference_level=level_spelling(levels[0]),
                                                       transform="treatment_contrast"))
        if not modifiers:
            raise _fail("progressive_adjusted_model_contract_invalid", "Effect modification needs a typed stated modifier.",
                        step=step, step_index=step_index, path="raw_inputs")
        from ..contracts.model_terms import EffectModificationBinding

        kwargs["icu_rule_refs"] = [EffectModificationBinding.for_model(parent, modifiers).rule_ref()]
    try:
        compiled = AnalysisStep.model_validate(kwargs)
    except ValidationError as exc:
        raise _fail(
            "progressive_analysis_step_invalid",
            str(exc),
            step=step,
            step_index=step_index,
            path="compiled_step",
        ) from exc
    return _CompiledStep(
        step=compiled,
        outputs=tuple(product for product, _role in output_pairs),
    )


def _preflight_step_findings(
    *,
    skeleton: ProgressivePlanSkeleton,
    context: ResearchContext,
    canonical_type: str,
    variables: Mapping[str, Any],
    allowed_citations: frozenset[str],
) -> None:
    """Report independent step defects together before suffix materialization.

    The compiler used to stop at the first invalid step.  A model could then
    repair that coordinate only to expose an unrelated later defect, consuming
    one Provider call per finding.  This preflight uses the same owner helpers
    as materialization, preserves their stable reason codes, and returns one
    earliest suffix coordinate plus the complete set of currently observable
    findings.  Final compilation still reruns every check and remains the
    authority.
    """

    findings: list[ProgressivePlanCompileError] = []
    producers: dict[str, str] = {}
    declared_producers: dict[str, str] = {}
    outputs_by_step: dict[str, tuple[str, ...]] = {}
    for index, step in enumerate(skeleton.steps):
        # Aliases may compile to step-local defaults, but two explicit claims
        # on the same declared product remain a genuine ownership conflict.
        for product in dict.fromkeys(item.product_id for item in step.outputs):
            prior = declared_producers.setdefault(product, step.step_id)
            if prior != step.step_id:
                findings.append(_fail(
                    "progressive_product_has_multiple_owners",
                    f"product {product!r} is already produced by {prior!r}",
                    step=step, step_index=index, path="outputs",
                ))
        if step.scientific_action_id is not None:
            try:
                scientific_action_for_id(
                    analysis_type=canonical_type,
                    action_id=step.scientific_action_id,
                )
            except ScientificActionGapError as exc:
                findings.append(
                    _fail(
                        "progressive_scientific_action_invalid",
                        str(exc),
                        step=step,
                        step_index=index,
                        path="scientific_action_id",
                    )
                )

        try:
            output_pairs = _canonical_outputs(step)
            _validate_outputs(output_pairs, step=step, step_index=index)
        except ProgressivePlanCompileError as exc:
            findings.append(exc)
            output_pairs = []
        except ValueError as exc:
            findings.append(
                _fail(
                    "progressive_conflicting_output_role",
                    str(exc),
                    step=step,
                    step_index=index,
                    path="outputs",
                )
            )
            output_pairs = []

        output_ids = tuple(product for product, _role in output_pairs)
        for product in output_ids:
            prior = producers.get(product)
            if prior is not None:
                findings.append(
                    _fail(
                        "progressive_product_has_multiple_owners",
                        f"product {product!r} is already produced by {prior!r}",
                        step=step,
                        step_index=index,
                        path="outputs",
                    )
                )

        if output_pairs:
            try:
                _compile_one_step(
                    context=context,
                    skeleton=skeleton,
                    step=step,
                    step_index=index,
                    variables=variables,
                    allowed_citations=allowed_citations,
                    producers=producers,
                    outputs_by_step=outputs_by_step,
                )
            except ProgressivePlanCompileError as exc:
                findings.append(exc)

        for product in output_ids:
            producers.setdefault(product, step.step_id)
        outputs_by_step[step.step_id] = output_ids

    unique: list[ProgressivePlanCompileError] = []
    seen: set[tuple[object, ...]] = set()
    for finding in findings:
        key = (
            finding.reason_code,
            finding.step_id,
            finding.step_index,
            finding.path,
            finding.details["message"],
        )
        if key not in seen:
            seen.add(key)
            unique.append(finding)
    if not unique:
        return
    if len(unique) == 1:
        single = unique[0]
        single.details["findings"] = [dict(single.details)]
        raise single

    ordered = sorted(
        unique,
        key=lambda item: (
            item.step_index is None,
            item.step_index if item.step_index is not None else len(skeleton.steps),
            item.reason_code,
        ),
    )
    first = ordered[0]
    summary = "; ".join(
        f"{item.step_id or '<plan>'}:{item.reason_code}:{item.path or '<root>'}"
        for item in ordered
    )
    raise ProgressivePlanCompileError(
        "progressive_compile_batch_invalid",
        f"{len(ordered)} independent compiler findings must be fixed together: "
        f"{summary}",
        step_id=first.step_id,
        step_index=first.step_index,
        path=first.path,
        findings=[item.details for item in ordered],
    )


def assert_immutable_prefix(
    *,
    prior_receipt: ProgressivePlanCompileReceipt,
    revised_skeleton: ProgressivePlanSkeleton,
    locked_step_count: int,
) -> None:
    """Refuse a suffix revision that changes any compiled prefix step."""

    count = max(0, int(locked_step_count))
    if count > len(prior_receipt.compiled_steps) or count > len(revised_skeleton.steps):
        raise _fail(
            "progressive_locked_prefix_length_invalid",
            "locked prefix exceeds the prior receipt or revised skeleton",
            path="steps",
        )
    for index in range(count):
        expected = prior_receipt.compiled_steps[index]
        observed_step = revised_skeleton.steps[index]
        observed_sha = canonical_sha256(observed_step.model_dump(mode="json"))
        if (
            expected.step_id != observed_step.step_id
            or expected.skeleton_sha256 != observed_sha
        ):
            raise _fail(
                "progressive_locked_prefix_changed",
                "suffix revision attempted to alter an immutable compiled step",
                step=observed_step,
                step_index=index,
                path=f"steps[{index}]",
            )


def compile_progressive_plan(
    *,
    skeleton: ProgressivePlanSkeleton,
    context: ResearchContext,
    allowed_literature_citation_keys: Sequence[str] = (),
    allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None = None,
    host_reporting_method_source_keys: Sequence[str] = (),
    adjustment_proposal: AdjustmentProposal | None = None,
    omit_optional_render_steps: bool = True,
    required_visualization_step: bool = False,
    resolve_executor: Callable[..., Any] | None = None,
) -> tuple[AnalysisPlan, ProgressivePlanCompileReceipt]:
    """Compile and validate one skeleton without weakening final plan gates.

    ``adjustment_proposal`` is a family template's reviewed roster for a
    primary owner whose step carries no model requirement.  The host writes
    it; it is never part of the Planner transport.

    The agent adapter supplies execution's owner resolver for final compilation.
    Prefix compilation has no complete consumer roster and must retain steps.
    Without a resolver, ownership is unevaluated and no step can be omitted.
    """

    canonical_type = canonical_analysis_family(skeleton.analysis_type)
    if canonical_type is None:
        raise _fail(
            "progressive_unknown_analysis_type",
            f"unknown analysis type {skeleton.analysis_type!r}",
            path="analysis_type",
        )
    try:
        validate_host_authorized_analysis_family(context, canonical_type)
    except ValueError as exc:
        raise _fail(
            "progressive_analysis_type_unauthorized",
            str(exc),
            path="analysis_type",
        ) from exc
    validate_progressive_foundation(
        ProgressivePlanFoundation(
            cohort=skeleton.cohort,
            display_labels=skeleton.display_labels,
            robustness_intents=skeleton.robustness_intents,
            know_how_decisions=skeleton.know_how_decisions,
        ),
        context=context,
        analysis_type=canonical_type,
        robustness_replay_required=any(
            step.module_id == "robustness_replay" for step in skeleton.steps
        ),
        required_binary_display_label_scopes=(
            required_binary_display_label_scopes(context, skeleton.steps)
        ),
        required_reader_display_label_keys=(
            required_reader_display_label_keys(context, skeleton.design_selection)
        ),
    )
    allowed_modules = set(progressive_module_ids_for_analysis_types((canonical_type,)))
    for index, step in enumerate(skeleton.steps):
        unsupported_descriptive_custom = (
            canonical_type == "descriptive_epidemiology"
            and step.module_id == "custom_analysis"
            and not (
                _is_ungrouped_baseline_summary(step)
                or step.planned_analysis_role == "primary"
                and descriptive_custom_module_allowed(
                    step.planned_analysis_role, step.scientific_action_id,
                )
            )
        )
        if (step.module_id not in allowed_modules and step.module_id not in progressive_module_ids_for_analysis_types((canonical_type,), step=step)) or unsupported_descriptive_custom:
            raise _fail(
                "progressive_analysis_module_unavailable",
                f"module {step.module_id!r} is unavailable for analysis type "
                f"{canonical_type!r} in this materialization. "
                + progressive_module_selection_contract(canonical_type, step),
                step=step,
                step_index=index,
                path="module_id",
                detail={
                    "available_modules": list(progressive_module_ids_for_analysis_types((canonical_type,))),
                    "repair_scope": (
                        "current_step_only" if step.module_id in allowed_modules
                        and descriptive_custom_module_allowed(step.planned_analysis_role, step.scientific_action_id)
                        else "outline_required"
                    ),
                },
            )
    variables = _variable_index(context)
    population_spec = _stated_population_spec(skeleton.cohort, context=context)
    cohort = (
        _validate_progressive_cohort_intent(skeleton.cohort, context=context)
        if population_spec is None
        # Replaced below by the cohort the spec compiles to at the time zero
        # that the assembled plan decides.
        else CohortDefinition(
            name=skeleton.cohort.name, selection_mode="all_input_rows"
        )
    )
    allowed_citations = frozenset(
        str(value).strip() for value in allowed_literature_citation_keys
    )
    host_reporting_keys = tuple(
        dict.fromkeys(
            str(value or "").strip()
            for value in host_reporting_method_source_keys
            if str(value or "").strip()
        )
    )
    host_reporting_target = next(
        (
            (index, step)
            for index, step in enumerate(skeleton.steps)
            if step.planned_analysis_role in {"primary", "secondary", "sensitivity"}
        ),
        (None, None),
    )
    target_index, target_step = host_reporting_target
    unavailable = sorted(set(host_reporting_keys) - allowed_citations)
    if unavailable:
        raise _fail(
            "progressive_host_reporting_source_unavailable",
            "article reporting source keys are outside the sealed run roster: "
            f"{unavailable!r}",
            step=target_step,
            step_index=target_index,
            path="host_reporting_method_source_keys",
        )
    invalid = sorted(
        key
        for key in host_reporting_keys
        if "reporting_standard"
        not in method_binding_support(key, ["reporting"])["matched_layers"]
    )
    if invalid:
        raise _fail(
            "progressive_host_reporting_source_invalid",
            "article reporting source keys lack reporting method-card authority: "
            f"{invalid!r}",
            step=target_step,
            step_index=target_index,
            path="host_reporting_method_source_keys",
        )
    host_reporting_source_key = (
        host_reporting_keys[0] if len(host_reporting_keys) == 1 else None
    )
    host_interpretation_source_key = (
        host_reporting_source_key
        if host_reporting_source_key is not None
        and "interpretation"
        in method_binding_support(
            host_reporting_source_key,
            ["outcome"],
        )["matched_layers"]
        else None
    )
    host_missing_data_binding = (
        _unique_host_method_layer_binding(
            "missing_data",
            allowed_citations=allowed_citations,
        )
        if any(intent.axis == "missing" for intent in skeleton.robustness_intents)
        or any(
            step.module_id == "measurement_audit"
            and step.planned_analysis_role
            in {"primary", "secondary", "sensitivity"}
            for step in skeleton.steps
        )
        else None
    )
    host_missing_data_target_index = next(
        (
            index
            for index, step in enumerate(skeleton.steps)
            if step.module_id in {"measurement_audit", "robustness_replay"}
        ),
        None,
    )
    _preflight_step_findings(
        skeleton=skeleton,
        context=context,
        canonical_type=canonical_type,
        variables=variables,
        allowed_citations=allowed_citations,
    )
    producers: dict[str, str] = {}
    outputs_by_step: dict[str, tuple[str, ...]] = {}
    compiled_steps: list[AnalysisStep] = []
    step_receipts: list[ProgressiveCompiledStepReceipt] = []
    prefix_payload: list[dict[str, Any]] = []
    for index, skeleton_step in enumerate(skeleton.steps):
        if skeleton_step.scientific_action_id is not None:
            try:
                scientific_action_for_id(
                    analysis_type=canonical_type,
                    action_id=skeleton_step.scientific_action_id,
                )
            except ScientificActionGapError as exc:
                raise _fail(
                    "progressive_scientific_action_invalid",
                    str(exc),
                    step=skeleton_step,
                    step_index=index,
                    path="scientific_action_id",
                ) from exc
        compiled = _compile_one_step(
            context=context,
            skeleton=skeleton,
            step=skeleton_step,
            step_index=index,
            variables=variables,
            allowed_citations=allowed_citations,
            producers=producers,
            outputs_by_step=outputs_by_step,
            host_reporting_source_key=(
                host_reporting_source_key if index == target_index else None
            ),
            host_interpretation_source_key=(
                host_interpretation_source_key if skeleton_step.model_terms else None
            ),
            host_missing_data_binding=(
                host_missing_data_binding
                if index == host_missing_data_target_index
                else None
            ),
        )
        for product in compiled.outputs:
            prior = producers.get(product)
            if prior is not None:
                raise _fail(
                    "progressive_product_has_multiple_owners",
                    f"product {product!r} is already produced by {prior!r}",
                    step=skeleton_step,
                    step_index=index,
                    path="outputs",
                )
            producers[product] = skeleton_step.step_id
        outputs_by_step[skeleton_step.step_id] = compiled.outputs
        compiled_steps.append(compiled.step)
        skeleton_payload = skeleton_step.model_dump(mode="json")
        compiled_payload = compiled.step.model_dump(mode="json")
        prefix_payload.append(skeleton_payload)
        step_receipts.append(
            ProgressiveCompiledStepReceipt(
                step_id=skeleton_step.step_id,
                skeleton_sha256=canonical_sha256(skeleton_payload),
                compiled_step_sha256=canonical_sha256(compiled_payload),
                immutable_prefix_sha256=canonical_sha256(prefix_payload),
            )
        )
    try:
        planner_labels = {item.key: item.value for item in skeleton.display_labels}
        display_labels = exposure_group_display_labels(context, planner_labels)
        registered_labels = _registered_event_display_labels(
            context, compiled_steps, {**planner_labels, **display_labels},
        )
        display_label_replacements = [
            RegisteredDisplayLabelReplacement(
                key=key, planner_label=planner_labels[key], registered_label=registered_labels[key],
            )
            for key in sorted(planner_labels.keys() & registered_labels.keys())
            if planner_labels[key] != registered_labels[key]
        ]
        robustness = _compile_robustness_intents(
            skeleton,
            context=context,
            variables=variables,
        )
        know_how_decisions = [
            KnowHowDecision.model_validate(item.model_dump(mode="json"))
            for item in skeleton.know_how_decisions
        ]
        if allowed_know_how_decisions is None:
            if know_how_decisions:
                raise _fail(
                    "progressive_know_how_authority_absent",
                    "skeleton declares know-how decisions without a retrieved authority",
                    path="know_how_decisions",
                )
        else:
            verify_know_how_decisions(
                know_how_decisions,
                allowed_know_how_decisions,
            )
        analysis_type_spec = get_analysis_type(canonical_type)
        with cohort_concept_id_scope(_context_cohort_concept_ids(context)):
            plan = AnalysisPlan.model_validate(
                {
                    "research_question": context.research_question,
                    "analysis_type": canonical_type,
                    "design_selection": (
                        skeleton.design_selection.model_dump(mode="json")
                        if skeleton.design_selection is not None
                        else None
                    ),
                    "steps": [step.model_dump(mode="json") for step in compiled_steps],
                    "cohort": cohort.plan_dict(),
                    "endpoint": (
                        context.endpoint.model_dump(mode="json")
                        if context.endpoint is not None
                        else None
                    ),
                    "robustness_specs": [item.to_dict() for item in robustness],
                    "display_labels": {**display_labels, **registered_labels},
                    "know_how_decisions": [
                        item.model_dump(mode="json") for item in know_how_decisions
                    ],
                    "rationale": AdjustmentSetAuthority.from_context(context).plan_rationale(
                        skeleton.rationale,
                        menu_exclusions=skeleton.confounder_menu_exclusions,
                    ),
                    "revision": 1,
                    **(
                        {"adjustment_proposal": adjustment_proposal.model_dump(mode="json")}
                        if adjustment_proposal is not None
                        else {}
                    ),
                }
            )
        validate_plan_scientific_action_selections(
            plan=plan,
            inferred_analysis_type=analysis_type_spec.key,
            require_result_actions=True,
        )
        if population_spec is not None:
            plan = _plan_applying_population_spec(
                plan,
                population_spec,
                cohort_name=skeleton.cohort.name,
                context=context,
            )
        plan = rebase_cohort_variants(plan, skeleton, context=context)
    except ProgressivePlanCompileError:
        raise
    except (ValidationError, ValueError, ScientificActionGapError) as exc:
        raise _fail(
            "progressive_analysis_plan_invalid",
            str(exc),
            path="compiled_plan",
        ) from exc
    try:
        validate_exposure_group_contrasts(plan, context)
    except ExposureGroupContrastError as exc:
        index = next(
            (i for i, step in enumerate(skeleton.steps) if step.step_id == exc.step_id), None,
        )
        raise _fail(
            exc.reason_code, str(exc),
            step=skeleton.steps[index] if index is not None else None, step_index=index,
            path="exposure_group_contrast",
        ) from exc
    omitted: list[OmittedRenderStep] = []
    if omit_optional_render_steps and resolve_executor is not None:
        from .figure_plan_mutation import optional_render_step_ids

        candidates = optional_render_step_ids(
            plan, context=context, required_visualization_step=required_visualization_step,
        )
        # The outline also carries ordering dependencies which may not name
        # products in AnalysisStep.inputs. Preserve those owners too.
        depended_on = {parent for step in skeleton.steps for parent in step.depends_on}
        for step in plan.steps:
            if step.step_id not in candidates or step.step_id in depended_on or step.figure_panels:
                continue
            # An unevaluated owner is not permission to remove a step.
            try:
                decision = resolve_executor(step, plan=plan)
            except Exception:  # noqa: BLE001 - retain for ordinary owner preflight
                continue
            if decision.claimed_by is not None:
                continue
            omitted.append(OmittedRenderStep(
                step_id=step.step_id,
                expected_outputs=list(step.expected_outputs),
                message=(
                    f"已省略可选绘图步骤 {step.step_id}：它没有已声明的标准绘图执行器，"
                    "且没有后续步骤或必需输出依赖它。"
                ),
            ))
        if omitted:
            omitted_ids = {note.step_id for note in omitted}
            plan = plan.model_copy(update={
                "steps": [step for step in plan.steps if step.step_id not in omitted_ids],
                "rationale": "\n".join(filter(None, [plan.rationale, *(note.message for note in omitted)])),
            })
    from easyicu.databases.research_substitutions import source_plan_labels

    plan = plan.model_copy(update={"display_labels": source_plan_labels(context, plan.display_labels)})
    skeleton_payload = skeleton.model_dump(mode="json")
    plan_payload = plan.model_dump(mode="json")
    return plan, ProgressivePlanCompileReceipt(
        skeleton_sha256=canonical_sha256(skeleton_payload),
        analysis_plan_sha256=canonical_sha256(plan_payload),
        compiled_steps=step_receipts,
        omitted_render_steps=omitted,
        display_label_replacements=display_label_replacements,
    )


__all__ = [
    "assert_immutable_prefix",
    "compile_progressive_plan",
    "cohort_identity_columns",
    "compile_cohort_predicate",
    "planner_cohort_definition",
    "progressive_cohort_concept_ids",
    "progressive_population_concept_ids",
    "required_binary_display_label_scopes",
    "required_reader_display_label_keys",
    "stated_population",
    "validate_progressive_foundation",
]
