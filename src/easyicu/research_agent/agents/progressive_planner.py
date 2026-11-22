"""Progressive Planner v2: retrieve, skeletonize, compile, revise a suffix."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping, Optional, Sequence

from ..canonical_json import canonical_json_bytes, canonical_sha256
from ..authority.declared_levels import closed_planning_levels_for, observed_levels_for
from ..research_context.typed import declared_domain_for_variable
from ..cohort.schema import (
    materialized_input_column_authority,
)
from ..planning.adjustment_authority import (
    AdjustmentSetAuthority,
    adjusted_model_term_planning_authority,
)
from ..planning.analysis_types import (
    get_analysis_type,
    infer_analysis_type,
    list_analysis_types,
    validate_host_authorized_analysis_family,
)
from ..concept_availability import (
    ConceptSourceUnavailableError,
    require_supported_variable_source,
)
from ..planning.accepted_analysis_inputs import required_planning_value_columns
from ..planning.baseline_requirements import baseline_requirement_projection
from ..planning.literature_bindings import (
    allowed_method_source_keys,
    method_layers_for_source_keys,
    missing_required_method_layers,
)
from ..planning.literature_design_authority import (
    LITERATURE_DESIGN_DIMENSIONS,
    LiteratureDesignAuthorityError,
    LiteratureDesignEvidenceCard,
    render_literature_design_cards_for_prompt,
    validate_selected_design_against_literature,
)
from ..planning.method_literature import (
    method_cards_for_layers,
    method_binding_support,
)
from ..planning.ordinal_multi_outcome import (
    is_numeric_metadata_dtype,
    resolve_ordinal_multi_outcome_contract,
)
from ..planning.planner_output_contract import (
    validate_baseline_materialization,
    validate_baseline_outline,
)
from ..planning.primary_result_contract import (
    families_requiring_family_result_contract,
)
from ..planning.progressive_compiler import (
    compile_progressive_plan,
    progressive_cohort_concept_ids,
    progressive_population_concept_ids,
    require_stated_population_conditions,
    progressive_output_roles_for_module,
    progressive_module_selection_contract,
    required_binary_display_label_scopes,
    required_reader_display_label_keys,
)
from ..planning.figure_plan_mutation import requires_visualization_step as _requires_visualization_step
from ..contracts.claim_ceiling import bind_plan_tier, tier_from_planning_contract
from ..planning.dependence_authority import (
    context_counts_only_authority,
    descriptive_counts_only_required,
)
from .progressive_literature_repair import (
    preserve_literature_roster_across_targeted_repair as _preserve_literature_roster_across_targeted_repair,
    preserve_non_targeted_coordinates_across_literature_repair as _preserve_non_targeted_coordinates_across_literature_repair,
)
from .progressive_foundation_repair import (
    binding_repair_response_failure,
    defer_foundation_label_repair,
    foundation_label_repair_keys,
    repair_projected_foundation,
    run_with_foundation_label_repair,
    OutlineReplan, StepCompileRepair,
    validate_projected_foundation,
)
from ..planning.progressive_contract import (
    PROGRESSIVE_ARTICLE_ROLES,
    PROGRESSIVE_FIXED_MODULE_ACTION_IDS,
    PROGRESSIVE_HOST_COMPILED_OUTPUTS,
    ProgressiveCohortIntent,
    ProgressiveFoundationMaterialization,
    ProgressiveOutlineStep,
    ProgressivePlanCompileError,
    ProgressivePlanCompileReceipt,
    ProgressivePlanOutline,
    ProgressivePlannerCheckpoint,
    ProgressivePlanSkeleton,
    ProgressiveStepMaterialization,
    duplicated_host_singletons,
    outline_step_products,
    progressive_module_ids_for_analysis_types,
    validate_primary_population_owner,
    validate_progressive_module_action_compatibility,
)
from ..planning.progressive_host_materialization import (
    host_materialize_progressive_step,
    normalize_progressive_action_contract,
    normalize_progressive_cohort_identity,
    progressive_module_method_source_keys,
)
from ..planning.progressive_artifacts import (
    ProgressiveCompileReplayAttempt,
    ProgressiveCompilerFinding,
    ProgressivePlannerCheckpointEmitter,
)
from ..planning.progressive_resume import (
    _accept_compiled_plan,
    _article_reporting_source_keys,
    final_acceptance_repair_start,
    ProgressivePrefixState,
    assemble_progressive_skeleton,
    build_progressive_checkpoint_authorities,
    compile_progressive_prefix,
    restore_progressive_resume_foundation,
    restore_progressive_resume_prefix,
    restore_progressive_resume_prompt_metrics,
    validate_progressive_materialization_coordinate,
    validate_progressive_resume_outline_binding,
    validate_progressive_resume_runtime_dependencies,
)
from ..planning.scientific_action_catalog import scientific_actions_for_analysis_type
from ..planning.scientific_review import required_method_layers_for_context, requested_outcomes
from ..planning.outline_action_menu import outline_action_catalog as _action_catalog
from ..planning.outline_action_rules import (
    static_prediction_outline_stop,
    validate_outline_action_rules,
)
from ..planning.outline_design_selection import (
    question_anchor_rule_text,
    reviewable_plan_language_rule,
    validate_outline_design_selection,
)
from ..planning.progressive_module_ids import (
    DESCRIPTIVE_SUMMARY_ACTION,
    descriptive_custom_module_allowed,
)
from ..providers.capabilities import llm_supports_strict_json_schema
from ..providers.llm import llm_is_mockish
from ..planning.prompt_projection import (
    OUTLINE_COMPACTION, PlannerPromptBlock, PlannerPromptBlocks, outline_authority_block,
    outline_action_blocks, outline_article_roles_block, outline_design_selection_block,
    project_planner_request, protected_planner_variable_names,
    planner_prompt_byte_limit,
    project_plan_revision_prompt,
    retry_shape_reminder,
)
from ..providers.prompts import load_prompt_pack
from ..providers.prompt_budget import (
    PlanningRepairPromptBudgetError, PromptTransportBudgetError, estimate_prompt_tokens,
    prompt_request_bytes,
)
from ..providers.protocol import LLMClient, LLMMessage, StructuredOutputRequest
from ..providers.structured_retry import (
    StructuredResponseFailure, automatic_retry_limit, call_llm_with_structured_retry,
)
from ..reporting.article_contract import (
    build_article_analysis_contract,
    hinted_typed_products,
)
from ..research_context.outbound import (
    format_outbound_safe_context,
    outbound_safe_context_payload,
)
from ..contracts.table_one_semantics import table_one_measurement_columns
from ..schema import AnalysisPlan, ResearchContext
from .progressive_variant_fill import (
    fill_foundation_variants,
    robustness_intent_required,
)
from .progressive_payload import (
    parse_progressive_model as _parse_model,
    parse_progressive_foundation_materialization as _parse_foundation_materialization,
    parse_progressive_step_materialization as _parse_step_materialization,
    product_refs_for_materialization_coordinate,
    progressive_foundation_structured_output_request,
    progressive_outline_structured_output_request,
    progressive_step_materialization_request,
)
from .plan_payload import bind_literature_citation_authority
from ..planning.capability_gap import (
    CapabilityGapCheck,
    CapabilityGapRepair,
    capability_gap_confirmation_facts,
    capability_gap_confirmation_stop,
    capability_gap_confirmed_in_context,
    capability_gap_stop,
    check_capability_gap,
)
from .family_spec_planner import (
    FAMILY_SPEC_STRATEGY,
    family_result_stop,
    family_spec_fallback_reason,
    run_family_spec_attempt,
    sealed_result_families_for_planning,
)
from .progressive_prompt_contracts import (
    CONTINUOUS_OUTCOME_SUMMARY_CONTRACT,
    DESIGN_SELECTION_CONTRACT,
    DESCRIPTIVE_SUMMARY_CONTRACT,
    custom_analysis_step_shape as _custom_analysis_step_shape,
    foundation_shape_contract as _foundation_shape_contract,
    declared_cohort_concept_domains,
    outline_study_anchors,
    render_required_plan_shape,
    source_selection_statement,
    outline_shape_contract as _outline_shape_contract,
    selected_counts_only_inference_coordinate as _selected_counts_only_inference_coordinate,
    step_materialization_shape_contract as _step_materialization_shape_contract,
)
from .progressive_attempt import (
    ProgressivePlannerAttemptResult,
    ProgressivePlannerAttemptState,
    ProgressivePlannerRunFacts,
    bind_progressive_planner_failure_facts,
    progressive_planner_failure_facts,
)


from ..contracts.research_display import RESEARCH_DISPLAY_GUIDE

_GUIDE = load_prompt_pack()["progressive_planner"] + "\n\n" + RESEARCH_DISPLAY_GUIDE
# The outline crosses independent family, module, required-output, and action
# contracts. A targeted repair may expose the next boundary only after fixing
# the previous one, so permit one fourth and final outline attempt.
_MAX_INITIAL_PARSE_RETRIES = 3
# A current-step structured response may expose a different schema violation
# after fixing the first one.  Keep one additional bounded parse repair so the
# retry history can carry both constraints into a third and final response.
_MAX_STEP_PARSE_RETRIES = 2
# One current-step response can hide a second, independent compiler finding
# until the first is repaired (for example, an invalid factor coding followed
# by a missing time-zero authority).  Permit two bounded targeted repairs while
# still refusing an unbounded Provider loop.
_MAX_COMPILE_REVISIONS = 2
_MAX_OUTLINE_OUTPUT_TOKENS = 4_000
_MAX_FOUNDATION_OUTPUT_TOKENS = 4_000
_MAX_STEP_OUTPUT_TOKENS = 8_000
_TYPED_PRODUCT_TOKEN = re.compile(
    r"\b(?:artifact|dataset|model|statistic|table):[a-z][a-z0-9_]*\b"
)
_SEPARATE_ANALYSIS_STEP = re.compile(r"\bseparate\s+analysis\s+step\b", re.I)

def _sealed_cohort_predicate_binding_rows(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[dict[str, Any], ...]:
    """Project exact wide-column coordinates for cohort predicates."""

    selected = set(variable_names)
    rows: list[dict[str, Any]] = []
    for variable in context.variables:
        name = str(variable.name or "").strip()
        source_concept = str(variable.source_concept or "").strip()
        analysis_window = str(variable.analysis_window or "").strip()
        if (
            not name
            or name not in selected
            or not source_concept
            or not analysis_window
        ):
            continue
        aggregation = next(
            (
                candidate
                for candidate in (
                    "max",
                    "min",
                    "mean",
                    "median",
                    "last",
                    "first",
                    "sum",
                    "count",
                )
                if name.endswith("_" + ("n" if candidate == "count" else candidate))
            ),
            None,
        )
        match = re.fullmatch(
            r"([a-z][a-z0-9_]*)\[(-?[0-9]+(?:\.[0-9]+)?),"
            r"(-?[0-9]+(?:\.[0-9]+)?)\]h",
            analysis_window,
        )
        if aggregation is None or match is None:
            continue
        rows.append(
            {
                "concept_id": source_concept,
                "physical_column": name,
                "aggregation": aggregation,
                "anchor": match.group(1),
                "start_offset_hours": float(match.group(2)),
                "end_offset_hours": float(match.group(3)),
                "matches_primary_exposure": name == context.primary_exposure,
            }
        )
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                not bool(row["matches_primary_exposure"]),
                str(row["concept_id"]),
                str(row["physical_column"]),
            ),
        )
    )


def _validate_progressive_method_binding_scope(
    materialization: ProgressiveStepMaterialization,
    *,
    step_index: int,
) -> None:
    """Reject method-card overclaims while the current step is still repairable.

    The final plan literature gate remains the authority.  This local projection
    exposes the same exact method-card scope early enough for a bounded Planner
    retry; otherwise an unsupported extra element can enter an immutable
    checkpoint prefix and fail only after every later step has compiled.
    Topic and direct-comparator sources are intentionally outside this check.
    """

    findings: list[dict[str, Any]] = []
    for binding in materialization.step.literature_bindings:
        support = method_binding_support(
            binding.citation_key,
            binding.design_elements,
        )
        unsupported = list(support["unsupported_design_elements"])
        if not support["method_source"] or not unsupported:
            continue
        unsupported_set = set(unsupported)
        supported = [
            element
            for element in binding.design_elements
            if element not in unsupported_set
        ]
        findings.append(
            {
                "citation_key": binding.citation_key,
                "unsupported_design_elements": unsupported,
                "supported_design_elements": supported,
                "repair_scope": "current_step_only",
            }
        )
    if findings:
        raise ProgressivePlanCompileError(
            "progressive_step_method_binding_scope_unsupported",
            "current-step method-source bindings claim design elements outside "
            "their curated method-card authority",
            step_id=materialization.step.step_id,
            step_index=step_index,
            path="literature_bindings",
            findings=findings,
        )


def _outline_step_article_roles(step: ProgressiveOutlineStep) -> set[str]:
    """Project one outline step onto the article roles it can actually own.

    ``table_one`` is unavailable during metadata-only planning when the host has
    not observed a closed grouping domain.  The Planner prompt already directs
    that case to an ungrouped descriptive placeholder for the post-extraction
    replan, but the outline validator previously ignored that declared fallback
    and then rejected every repaired draft for a missing baseline owner.  Keep
    the exception narrow: only an auxiliary custom step without a cross-family
    scientific action can hold that provisional role.
    """

    roles = set(PROGRESSIVE_ARTICLE_ROLES.get(step.module_id, frozenset()))
    if (
        step.module_id == "custom_analysis"
        and step.scientific_action_id is None
        and step.planned_analysis_role == "auxiliary"
    ):
        roles.add("baseline_context")
    if (
        step.module_id == "custom_analysis"
        and step.planned_analysis_role == "primary"
        and step.scientific_action_id == DESCRIPTIVE_SUMMARY_ACTION
    ):
        roles.update({"baseline_context", "descriptive_result"})
    return roles


def _outline_method_layer_deadlines(
    outline: ProgressivePlanOutline,
    required_layers: Sequence[str],
) -> dict[str, int]:
    """Return the last sealed step capable of binding each required layer.

    Outline validation proves source-key availability, while step
    materialization binds exact design elements and an application.  The last
    capable step is therefore the local repair boundary: once it is compiled,
    a missing layer could only be repaired by mutating an immutable prefix.
    """

    deadlines: dict[str, int] = {}
    for layer in required_layers:
        capable = [
            index
            for index, step in enumerate(outline.steps)
            if layer
            in set(method_layers_for_source_keys(step.literature_citation_keys))
        ]
        if capable:
            deadlines[str(layer)] = max(capable)
    return deadlines


def _required_outline_method_layers(
    outline: ProgressivePlanOutline,
    *,
    context_required_method_layers: Sequence[str],
    continuous_domain_variables: Sequence[str],
) -> set[str]:
    """Project the method layers knowable before step materialization."""

    required = set(context_required_method_layers)
    if any(
        step.module_id == "measurement_audit"
        and step.planned_analysis_role in {"primary", "secondary", "sensitivity"}
        for step in outline.steps
    ):
        required.add("missing_data")
    adjusted_steps = [
        step for step in outline.steps if step.module_id == "adjusted_association"
    ]
    if adjusted_steps:
        required.add("interpretation")
        continuous = set(continuous_domain_variables)
        if any(set(step.variable_names) & continuous for step in adjusted_steps):
            required.add("functional_form")
    return required


def _bind_required_outline_method_sources(
    outline: ProgressivePlanOutline,
    *,
    allowed_literature_citation_keys: Sequence[str],
    context_required_method_layers: Sequence[str],
    continuous_domain_variables: Sequence[str],
) -> ProgressivePlanOutline:
    """Add sealed method-source keys that are mechanically required.

    The host already owns both the applicable method layers and the curated
    source-to-layer map.  Keeping this allocation deterministic prevents four
    expensive outline retries from rediscovering the same host-owned fact.  It
    does not create applications or design decisions; the Planner still owns
    those question-specific step details.
    """

    required = _required_outline_method_layers(
        outline,
        context_required_method_layers=context_required_method_layers,
        continuous_domain_variables=continuous_domain_variables,
    )
    selected = tuple(
        citation for step in outline.steps for citation in step.literature_citation_keys
    )
    available_layers = set(
        method_layers_for_source_keys(allowed_literature_citation_keys)
    )
    missing = (required & available_layers) - set(
        method_layers_for_source_keys(selected)
    )
    steps = list(outline.steps)
    changed = False
    if missing:
        target_index = next(
            (
                index
                for index, step in enumerate(steps)
                if step.module_id == "adjusted_association"
                and step.planned_analysis_role == "primary"
            ),
            next(
                (
                    index
                    for index, step in enumerate(steps)
                    if step.planned_analysis_role == "primary"
                ),
                -1,
            ),
        )
        if target_index >= 0:
            target = steps[target_index]
            citations = list(target.literature_citation_keys)
            for key in allowed_literature_citation_keys:
                if not (missing & set(method_layers_for_source_keys((key,)))):
                    continue
                if key not in citations:
                    if len(citations) >= 12:
                        break
                    citations.append(key)
                missing -= set(method_layers_for_source_keys((key,)))
                if not missing:
                    break
            if citations != target.literature_citation_keys:
                steps[target_index] = target.model_copy(
                    update={"literature_citation_keys": citations}
                )
                changed = True

    # The final citation gate requires every scientific step to bind at least
    # one method card. Enforce that invariant before any expensive per-step
    # materialization. The host chooses only from sealed cards whose curated
    # design elements apply to this exact module; all applications remain
    # Planner-authored or mechanically projected by the materializer.
    method_keys = set(allowed_method_source_keys(allowed_literature_citation_keys))
    for index, step in enumerate(steps):
        if step.planned_analysis_role not in {"primary", "secondary", "sensitivity"}:
            continue
        if method_keys.intersection(step.literature_citation_keys):
            continue
        candidates = progressive_module_method_source_keys(
            step.module_id,
            allowed_literature_citation_keys,
        )
        if not candidates or len(step.literature_citation_keys) >= 12:
            continue
        steps[index] = step.model_copy(
            update={
                "literature_citation_keys": [
                    *step.literature_citation_keys,
                    candidates[0],
                ]
            }
        )
        changed = True

    return outline.model_copy(update={"steps": steps}) if changed else outline


def _bind_direct_comparator_source(
    outline: ProgressivePlanOutline,
    *,
    direct_comparator_literature_keys: Sequence[str],
) -> ProgressivePlanOutline:
    """Bind one screened direct comparator to the primary outline owner.

    Screening already decides which sealed sources are direct comparators.
    Allocating one of those keys to the primary step is therefore host-owned
    provenance wiring, not a new scientific decision, and should not consume a
    second model call merely because the provider omitted the copied key.
    """

    direct_keys = tuple(dict.fromkeys(direct_comparator_literature_keys))
    if not direct_keys or any(
        step.planned_analysis_role == "primary"
        and bool(set(step.literature_citation_keys) & set(direct_keys))
        for step in outline.steps
    ):
        return outline
    target_index = next(
        (
            index
            for index, step in enumerate(outline.steps)
            if step.planned_analysis_role == "primary"
        ),
        -1,
    )
    if target_index < 0:
        return outline
    target = outline.steps[target_index]
    citations = list(target.literature_citation_keys)
    selected = direct_keys[0]
    if len(citations) < 12:
        citations.append(selected)
    else:
        replace_index = next(
            (
                index
                for index in range(len(citations) - 1, -1, -1)
                if not method_layers_for_source_keys((citations[index],))
            ),
            len(citations) - 1,
        )
        citations[replace_index] = selected
    steps = list(outline.steps)
    steps[target_index] = target.model_copy(
        update={"literature_citation_keys": list(dict.fromkeys(citations))}
    )
    return outline.model_copy(update={"steps": steps})


def _bind_metadata_only_baseline_fallback(
    outline: ProgressivePlanOutline,
    *,
    closed_domain_variables: Sequence[str],
) -> ProgressivePlanOutline:
    """Use the declared ungrouped baseline owner when grouping is unavailable."""

    closed = set(closed_domain_variables)
    steps = list(outline.steps)
    changed = False
    for index, step in enumerate(steps):
        if (
            step.module_id == "table_one"
            and step.planned_analysis_role == "auxiliary"
            and not (set(step.variable_names) & closed)
        ):
            steps[index] = step.model_copy(
                update={
                    "module_id": "custom_analysis",
                    "scientific_action_id": None,
                }
            )
            changed = True
    return outline.model_copy(update={"steps": steps}) if changed else outline


def _bound_method_layers(
    materializations: Sequence[ProgressiveStepMaterialization],
) -> set[str]:
    """Project exact method-card layers bound by materialized design elements."""

    layers: set[str] = set()
    for materialization in materializations:
        for binding in materialization.step.literature_bindings:
            layers.update(
                method_binding_support(
                    binding.citation_key,
                    binding.design_elements,
                )["matched_layers"]
            )
    return layers


def _continuous_planning_variable_names(
    context: ResearchContext,
) -> tuple[str, ...]:
    """Project continuous candidates from metadata without reading patient rows.

    Planner-only runs commonly have no ``observed_domain`` yet.  Requiring an
    explicit ``is_binary=false`` flag therefore hid ordinary numeric exposures
    and covariates from the outline method-layer preflight.  Closed categorical
    domains remain authoritative; identifiers, time coordinates, metadata, and
    outcomes are not treated as continuous model terms by this projection.
    """

    variable_map = {variable.name: variable for variable in context.variables}
    excluded_roles = {"id", "time", "index", "meta", "outcome"}
    names: list[str] = []
    for variable in context.variables:
        if closed_planning_levels_for(name=variable.name, variables=variable_map):
            continue
        domain = variable.observed_domain or {}
        if domain.get("is_binary") is True:
            continue
        if str(variable.role.value) in excluded_roles:
            continue
        dtype = str(variable.dtype or "").strip()
        if domain.get("is_binary") is False or is_numeric_metadata_dtype(dtype):
            names.append(variable.name)
    return tuple(names)


def _continuous_adjustment_targets(
    context: ResearchContext,
) -> tuple[str, ...]:
    """Resolve declared covariates to their continuous metadata column names.

    A user-facing covariate label can differ from the retrieved column only by
    case (for example ``Charlson`` versus ``charlson``).  Functional-form
    obligations must bind the actual metadata name so outline validation cannot
    silently drop that covariate before any patient rows are read.

    Resolution is deliberately conservative.  A declared name that resolves to
    a real non-continuous variable is kept out of the roster instead of being
    re-bound to a different continuous column that only shares its casefold,
    and an ambiguous casefold match (zero or several candidates) is skipped
    rather than guessed; callers see an absent target, never a wrong one.
    """

    continuous_names = _continuous_planning_variable_names(context)
    names_by_casefold: dict[str, list[str]] = {}
    for name in continuous_names:
        names_by_casefold.setdefault(name.casefold(), []).append(name)

    targets: list[str] = []
    for declared in AdjustmentSetAuthority.from_context(
        context
    ).operational_covariates:
        if declared in continuous_names:
            resolved = declared
        elif context.variable(declared) is not None:
            # A retrieved, non-continuous variable must not be silently
            # replaced by a same-casefold continuous column.
            continue
        else:
            matches = names_by_casefold.get(declared.casefold(), [])
            if len(matches) != 1:
                continue
            resolved = matches[0]
        if resolved not in targets:
            targets.append(resolved)
    return tuple(targets)


def _available_ordered_trend_action(
    context: ResearchContext,
    analysis_types: Sequence[str],
) -> tuple[str, str, str] | None:
    """Expose an applicable action without prescribing a scientific choice.

    Outcome columns describe available data. They do not authorize a secondary
    endpoint or change primary model coding; the outline must select both.
    """

    if "association_study" not in set(analysis_types):
        return None
    contract = resolve_ordinal_multi_outcome_contract(context)
    return contract.variables if contract is not None else None


def _missing_method_layers_outside_step_roster(
    exc: ProgressivePlanCompileError,
    step_citation_keys: Sequence[str],
) -> tuple[str, ...]:
    """Return compiler-required layers impossible to repair at this step."""

    if exc.reason_code not in {
        "progressive_step_required_method_layer_unbound",
        "progressive_final_method_layer_unbound",
    }:
        return ()
    requested: set[str] = set()
    for finding in exc.details.get("findings", []):
        if not isinstance(finding, Mapping):
            continue
        requested.update(
            str(value).strip()
            for value in finding.get("missing_method_layers", [])
            if str(value).strip()
        )
    available = set(method_layers_for_source_keys(step_citation_keys))
    return tuple(sorted(requested - available))


def _required_separate_analysis_products(
    context: ResearchContext,
) -> tuple[str, ...]:
    """Return nonstandard products explicitly assigned to a separate step.

    ``must_have_outputs`` is still a legacy prose field.  We do not infer new
    science from it; this helper recognizes only an explicit structural
    instruction and canonical typed product tokens already written by the
    caller.  Standard host products keep their registered owners.  Everything
    else needs a ``custom_analysis`` outline coordinate so it cannot disappear
    inside the generic robustness replay step.
    """

    preferences = context.user_preferences
    text = str(getattr(preferences, "must_have_outputs", None) or "")
    host_products = {
        product
        for products in PROGRESSIVE_HOST_COMPILED_OUTPUTS.values()
        for product, _role in products
    }
    required: list[str] = []
    for line in text.splitlines():
        if not _SEPARATE_ANALYSIS_STEP.search(line):
            continue
        for product in _TYPED_PRODUCT_TOKEN.findall(line):
            if product not in host_products and product not in required:
                required.append(product)
    return tuple(required)


def _bind_runtime_action_dependencies(
    outline: ProgressivePlanOutline,
) -> ProgressivePlanOutline:
    """Seal uniquely implied host-owned product edges in an outline.

    A runtime action contract already fixes which typed products an action
    consumes and emits. Requiring the Planner to repeat that same mechanical
    edge in ``depends_on`` adds no scientific choice and makes a valid design
    depend on redundant model bookkeeping. Add only edges with one preceding
    owner: a runtime-contract action, or a host-compiled module whose fixed
    products (the analysis cohort among them) no action declares. Ambiguous
    or unavailable owners remain untouched so the ordinary fail-closed
    validators can report them.
    """

    actions = {
        action.action_id: action
        for action in scientific_actions_for_analysis_type(
            outline.analysis_type
        ).actions
    }
    prior_owners: dict[str, list[str]] = {}
    bound_steps: list[ProgressiveOutlineStep] = []
    for step in outline.steps:
        action = actions.get(str(step.scientific_action_id or ""))
        contract = action.runtime_contract if action is not None else None
        dependencies = list(step.depends_on)
        if contract is not None:
            for product_id in contract.required_product_inputs:
                owners = prior_owners.get(product_id, [])
                if len(owners) == 1 and owners[0] not in dependencies:
                    dependencies.append(owners[0])
        bound_step = (
            step
            if dependencies == step.depends_on
            else step.model_copy(update={"depends_on": dependencies})
        )
        bound_steps.append(bound_step)
        for product_id in outline_step_products(step, actions):
            prior_owners.setdefault(product_id, []).append(step.step_id)
    if bound_steps == outline.steps:
        return outline
    return outline.model_copy(update={"steps": bound_steps})



def _complete_case_variable_roster(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[str, ...]:
    """Return analysis fields eligible to determine complete-case membership."""

    executable_variables = _executable_analysis_variable_roster(
        context,
        variable_names,
    )
    return tuple(
        name
        for name in executable_variables
        if (
            (descriptor := context.variable(name)) is None
            or descriptor.observation_semantics is None
            or descriptor.observation_semantics.kind != "conditional_event_time"
        )
    )


def _executable_analysis_variable_roster(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[str, ...]:
    """Exclude host navigation coordinates from statistical field rosters."""

    column_authority = materialized_input_column_authority(context)
    executable_columns = set(column_authority.executable_columns)
    return tuple(
        name
        for name in variable_names
        if (not column_authority.sealed_columns or name in executable_columns)
    )


def _tokens(value: object) -> set[str]:
    folded = str(value or "").casefold()
    compounds = re.findall(r"[a-z0-9_]+", folded)
    pieces = re.findall(r"[a-z0-9]+", folded.replace("_", " "))
    return {token for token in (*compounds, *pieces) if len(token) >= 2}


#: Families offered whatever the question's wording.  The keyword scorer reads
#: only some phrasings, in some languages, so it orders these but cannot drop
#: one a question asks for.  Survival, trajectory and causal families need data
#: the host does not check here yet, so they still come from the question.
_ALWAYS_OFFERED_ANALYSIS_TYPES = (
    "descriptive_epidemiology",
    "association_study",
    "prediction_model",
)


def _offerable_analysis_type(context: ResearchContext, key: str) -> bool:
    """An executable family the caller's own family choice does not exclude."""

    if get_analysis_type(key).capability_id is None:
        return False
    try:
        validate_host_authorized_analysis_family(context, key)
    except ValueError:
        return False
    return True


def candidate_analysis_types(
    context: ResearchContext,
    *,
    max_candidates: int = 4,
) -> tuple[str, ...]:
    """Retrieve a generous, question-relevant family subset.

    Scoring uses the research question only.  Case notes can contain required
    audits and sensitivities without changing the headline study family, which
    is exactly how a measurement-audit keyword displaced E1's association.
    Scoring ranks up to ``max_candidates`` families; the always-offered ones
    follow, and a family nothing executes is never offered.
    """

    question = str(context.research_question or "").casefold()
    question_tokens = _tokens(question)
    scored: list[tuple[int, int, str]] = []
    for position, spec in enumerate(list_analysis_types()):
        score = 0
        for trigger in spec.trigger_terms:
            phrase = str(trigger).casefold().strip()
            if not phrase:
                continue
            if phrase in question:
                score += 5 + len(phrase.split())
            else:
                score += len(question_tokens & _tokens(phrase))
        if score:
            scored.append((score, -position, spec.key))
    scored.sort(reverse=True)
    inferred = infer_analysis_type(context).key
    # The question-aware owner ranks the headline family. A pair of columns
    # does not make association a better candidate than description,
    # prediction, or causal inference.
    candidates = [inferred, *(key for _score, _position, key in scored)]
    authorized: list[str] = []
    for key in candidates:
        if key in authorized or not _offerable_analysis_type(context, key):
            continue
        authorized.append(key)
        if len(authorized) >= max(1, int(max_candidates)):
            break
    authorized.extend(
        key
        for key in _ALWAYS_OFFERED_ANALYSIS_TYPES
        if key not in authorized and _offerable_analysis_type(context, key)
    )
    if not authorized:
        raise ProgressivePlanCompileError(
            "progressive_no_authorized_analysis_type",
            "retrieval found no analysis family authorized by ResearchContext",
            path="analysis_type",
        )
    return tuple(authorized)


def select_progressive_variables(
    context: ResearchContext,
    *,
    max_variables: int = 48,
) -> tuple[str, ...]:
    """Retrieve a bounded, run-specific variable set without dropping anchors."""

    preferences = context.user_preferences
    search_text = "\n".join(
        value
        for value in (
            context.research_question,
            context.notes,
            getattr(preferences, "evaluation_focus", None),
            getattr(preferences, "data_constraints", None),
            getattr(preferences, "must_have_outputs", None),
            getattr(preferences, "timing_and_design", None),
            getattr(preferences, "subgroup_sensitivity", None),
        )
        if value
    ).casefold()
    text_tokens = _tokens(search_text)
    exact = {
        str(value).strip()
        for value in (
            context.primary_exposure,
            context.target_outcome,
            *context.cohort.outcome_columns,
            *context.cohort.time_columns,
            *(getattr(preferences, "covariates", ()) or ()),
        )
        if str(value or "").strip()
    }
    primary = context.variable(str(context.primary_exposure or ""))
    primary_concepts = {
        str(value).casefold()
        for value in (
            getattr(primary, "source_concept", None),
            *(getattr(primary, "derived_from_concepts", ()) or ()),
        )
        if str(value or "").strip()
    }
    scored: list[tuple[int, int, str]] = []
    for position, variable in enumerate(context.variables):
        name = variable.name
        folded_name = name.casefold()
        source = str(variable.source_concept or "").casefold()
        description_tokens = _tokens(variable.description)
        score = 0
        if name in exact:
            score += 10_000
        if folded_name and folded_name in search_text:
            score += 2_000
        if source and source in search_text:
            score += 1_000
        name_tokens = _tokens(name) - {
            "icu",
            "max",
            "min",
            "mean",
            "first",
            "last",
            "time",
            "measured",
            "value",
            "flag",
            "code",
        }
        score += 3_000 * len(name_tokens & text_tokens)
        score += 20 * len(description_tokens & text_tokens)
        if variable.role.value in {"outcome", "intervention", "treatment"}:
            score += 300
        if variable.role.value == "demographic":
            score += 2_500
        if (
            source in primary_concepts
            or {str(item).casefold() for item in variable.derived_from_concepts}
            & primary_concepts
        ):
            score += 500
        if any(
            folded_name.startswith(f"{concept}_")
            for concept in primary_concepts
            if concept
        ):
            score += 400
        # Prefer the compact audit-bearing representatives of a repeated
        # concept family before its alternate summaries. This keeps breadth
        # across components without encoding any ICU variable name.
        for suffix, bonus in (
            ("_max", 120),
            ("_measured", 110),
            ("_n", 100),
            ("_onset_time", 95), ("_first_time", 90), ("_last_time", 80),
        ):
            if folded_name.endswith(suffix):
                score += bonus
                break
        scored.append((score, -position, name))
    scored.sort(reverse=True)
    limit = max(1, int(max_variables))
    variable_by_name = {variable.name: variable for variable in context.variables}
    source_counts: dict[str, int] = {}
    baseline = baseline_requirement_projection(context)
    baseline_columns = {
        name for table in baseline["tables"]
        for coordinate in [table["group_by"], *table["variables"]]
        for name in coordinate["available_columns"]
    }
    # These are available representations of accepted content, not a host
    # choice of aggregation. Exposing first/min/mean/max in review feedback but
    # pruning them from the schema makes valid repairs impossible. Keep every
    # offered clinical alternative, plus the exact study anchors, before the
    # relevance/source-family quota allocates optional retrieval space.
    required = (baseline_columns | exact) & variable_by_name.keys() if baseline["tables"] else set()
    # An accepted candidate's primary-analysis inputs are the reviewed design:
    # every value representation of each input stays visible (the Planner, not
    # the host, chooses the aggregation) and none of them consumes the optional
    # budget, which keeps its space for the measurement-process inputs an audit
    # reads.  Process companions never stand in for the value.  A Table 1 that
    # describes those same inputs (a prediction model's predictors) does not
    # move them back into the budget.
    accepted_inputs = required_planning_value_columns(context)
    lost_inputs = sorted(concept for concept, columns in accepted_inputs.items() if not columns)
    if lost_inputs:
        raise ProgressivePlanCompileError(
            "progressive_accepted_input_unavailable",
            "Accepted primary-analysis inputs have no value representation in the "
            f"materialized context: {', '.join(lost_inputs)}.",
            path="variables",
        )
    accepted_columns = {name for columns in accepted_inputs.values() for name in columns}
    budgeted = required - accepted_columns
    if len(budgeted) > limit:
        raise ProgressivePlanCompileError(
            "progressive_required_variables_exceed_budget",
            f"Accepted baseline representations and study anchors require {len(budgeted)} "
            f"columns; retrieval limit={limit}. No required column was silently pruned.",
            path="variables",
        )
    required |= accepted_columns
    limit += len(accepted_columns)
    selected = [variable.name for variable in context.variables if variable.name in required]
    # Required clinical alternatives do not consume the optional family quota;
    # that quota must still expose measurement-process inputs for the audit.
    for _score, _position, name in scored:
        if len(selected) >= limit:
            break
        if name in required:
            continue
        variable = variable_by_name[name]
        source = str(variable.source_concept or name).casefold()
        if source in primary_concepts:
            source_limit = 5
        elif any(
            source.startswith(f"{concept}_") for concept in primary_concepts if concept
        ):
            source_limit = 3
        else:
            source_limit = 4
        if name not in exact and source_counts.get(source, 0) >= source_limit:
            continue
        selected.append(name)
        source_counts[source] = source_counts.get(source, 0) + 1
        if len(selected) >= limit:
            break
    # Restore ResearchContext order so opaque level indices and prompt reviews
    # are deterministic and easy to compare across runs.
    selected_set = set(selected)
    ordered = tuple(
        variable.name for variable in context.variables if variable.name in selected_set
    )
    if not ordered:
        raise ProgressivePlanCompileError(
            "progressive_variable_retrieval_empty",
            "ResearchContext exposes no variables to the progressive planner",
            path="variables",
        )
    return ordered


class ProgressivePlannerAgent:
    """Emit a small plan skeleton, compile it, and revise only failed suffixes."""

    def __init__(self, llm: LLMClient, *, scientific_authorities: Any = None) -> None:
        self.llm = llm
        self.scientific_authorities = scientific_authorities
        self._attempt = ProgressivePlannerAttemptState()
        self._last_result: ProgressivePlannerAttemptResult | None = None

    @property
    def last_result(self) -> ProgressivePlannerAttemptResult | None:
        """Read-only compatibility projection; production consumes run_attempt()."""

        return self._last_result

    def capture_efficiency_metrics(self) -> None:
        """Copy the active Planner budget receipt into checkpoint metrics."""

        snapshot = getattr(self.llm, "efficiency_snapshot", None)
        if callable(snapshot) and self._attempt.prompt_metrics:
            self._attempt.prompt_metrics["efficiency_budget"] = snapshot()

    @staticmethod
    def _request_authorities(
        context: ResearchContext,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], list[dict[str, Any]]]:
        analysis_types = candidate_analysis_types(context)
        variables = select_progressive_variables(context)
        action_ids, action_rows = _action_catalog(analysis_types)
        return analysis_types, variables, action_ids, action_rows

    @staticmethod
    def _retrieved_data_cards(
        context: ResearchContext,
        variables: Sequence[str],
    ) -> list[dict[str, Any]]:
        selected = set(variables)
        variable_map = {variable.name: variable for variable in context.variables}
        safe_cards = {
            card["name"]: card
            for card in outbound_safe_context_payload(
                context, variable_names=variables
            )["variables"]
        }
        # Registry coordinates sometimes describe a broader case episode than
        # the requested ICU-only stay. Offer the documented source facts for
        # scientific discussion, never as a selected/executable replacement.
        from easyicu.databases.research_substitutions import registered_source_profile
        from easyicu.databases.research_requirements import review_only_time_origin

        source_profile = registered_source_profile(context.cohort.database)
        time_origin_candidate = review_only_time_origin(source_profile) if source_profile is not None else None
        measurement_columns = table_one_measurement_columns(context)
        cards = []
        for variable in context.variables:
            if variable.name not in selected:
                continue
            card = {
                key: value
                for key, value in safe_cards[variable.name].items()
                if key in {
                    "name",
                    "role",
                    "dtype",
                    "source_concept",
                    "derived_from_concepts",
                    "source_unavailability",
                    "materialized_representation",
                    "analysis_window",
                    "analysis_window_role",
                }
            }
            if variable.role.value != "meta" and variable.description:
                card["definition"] = variable.description
            if variable.role.value != "meta" and variable.clinical_caveats:
                card["clinical_caveats"] = list(variable.clinical_caveats)
            if source_profile is not None and source_profile.care_unit_admission_proxy is not None:
                concept = variable.source_concept or variable.name
                if concept == "los_icu" and source_profile.case_close_proxy is not None:
                    card["source_boundary_review"] = {
                        "status": "review_only_not_selected_or_executable",
                        "requested": "ICU-only length of stay",
                        "potential_alternative": "time from first intensive or intermediate care transfer to case closure",
                        "start": source_profile.care_unit_admission_proxy.model_dump(mode="json"),
                        "end": source_profile.case_close_proxy.model_dump(mode="json"),
                        "time_origin_candidate": (
                            time_origin_candidate.model_dump(mode="json") if time_origin_candidate else None
                        ),
                        "limitation": (
                            "This broader case duration is not a verified continuous ICU stay; "
                            "reopened cases can include normal ward time. Any changed endpoint "
                            "needs a revised reviewed plan and executable source authority."
                        ),
                    }
            if variable.name in measurement_columns:
                card["table_one_restriction"] = (
                    "measurement_audit_only_unless_question_anchor"
                )
            observed_levels = observed_levels_for(
                name=variable.name,
                variables=variable_map,
            )
            declared_levels, declared_basis = declared_domain_for_variable(variable)
            closed_levels = closed_planning_levels_for(
                name=variable.name, variables=variable_map,
            )
            level_count = len(closed_levels)
            card["closed_domain_level_count"] = level_count
            card["supports_closed_level_contrast"] = level_count >= 2
            if level_count:
                card["closed_domain_basis"] = (
                    "sealed_observed_domain" if observed_levels else declared_basis
                )
            cards.append(card)
        return cards

    @staticmethod
    def _user_prompt(
        context: ResearchContext,
        *,
        article_context: ResearchContext | None = None,
        analysis_types: Sequence[str],
        variables: Sequence[str],
        action_rows: Sequence[Mapping[str, Any]],
        allowed_literature_citation_keys: Sequence[str] = (),
        literature_design_evidence_cards: Sequence[LiteratureDesignEvidenceCard] = (),
        know_how_context: str = "",
        planning_contract_context: str = "",
        elided_planning_contract_context: str | None = None,
        prompt_blocks: list[PlannerPromptBlock] | None = None,
    ) -> str:
        contract_context = article_context or context
        adjustment_authority = AdjustmentSetAuthority.from_context(context)
        continuous_exact_covariates = _continuous_adjustment_targets(context)
        module_ids_by_analysis_type = {
            analysis_type: list(
                progressive_module_ids_for_analysis_types((analysis_type,))
            )
            for analysis_type in analysis_types
        }
        reviewed_design_card_keys = tuple(
            card.citation_key
            for card in literature_design_evidence_cards
            if card.citation_key in set(allowed_literature_citation_keys)
        )
        reviewed_design_card_keys_by_dimension = {
            dimension: tuple(
                card.citation_key
                for card in literature_design_evidence_cards
                if card.citation_key in set(reviewed_design_card_keys)
                and any(item.dimension == dimension for item in card.evidence)
            )
            for dimension in LITERATURE_DESIGN_DIMENSIONS
        }
        article_contracts = []
        for analysis_type in (analysis_types if tier_from_planning_contract(planning_contract_context) == "article" else ()):
            contract = build_article_analysis_contract(
                contract_context,
                analysis_type=analysis_type,
            )
            article_contracts.append(
                {
                    "analysis_type": analysis_type,
                    "analysis_family": contract.analysis_family,
                    "available_modules": list(
                        progressive_module_ids_for_analysis_types((analysis_type,))
                    ),
                    "required_roles": list(contract.required_roles),
                    "planner_owned_result_roles": list(
                        contract.planner_owned_result_roles
                    ),
                    "requirements": [
                        {
                            # Article-role requirements and executable outline
                            # modules are different vocabularies.  Calling both
                            # coordinates ``module_id`` led schema-imperfect
                            # OpenAI-compatible providers to copy requirement
                            # ids into ProgressiveOutlineStep.module_id, where
                            # they can never validate.
                            "article_requirement_id": item.module_id,
                            "role": item.role,
                            "required": item.required,
                        }
                        for item in contract.requirements
                    ],
                }
            )
        protected = (protected_planner_variable_names(context, planning_contract_context)
                     | protected_planner_variable_names(contract_context, planning_contract_context))
        data_cards = ProgressivePlannerAgent._retrieved_data_cards(context, variables)
        projected_data_cards = [
            {key: value for key, value in card.items()
             if card["name"] in protected or key not in {"definition", "clinical_caveats"}}
            for card in data_cards
        ]
        data_cards_block = ("Retrieved data cards (high-level fields only):\n"
            + json.dumps(
                data_cards,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\nanalysis_window is the exact physical observation coordinate. "
            "A data card with source_unavailability is not an executable source: "
            "do not add it to the selected design's required_variables or any "
            "step as an optional input. Keep rejected alternatives auditable. "
            "If the original question requires it, expose the source limitation; "
            "do not remove or substitute a requested endpoint or exposure. "
            "An outer_observation_window is not the phenotype definition or "
            "outcome follow-up. Bind descriptive denominators and captions to "
            "that window; never relabel it whole-stay prevalence. A post-zero "
            "association additionally needs an executable temporal design; "
            "mentioning landmark in prose does not implement one. "
            "Identity/index fields are lineage coordinates, not clinical "
            "Table 1 rows or strata. Fields with table_one_restriction belong "
            "in measurement_audit, not Table 1: observation counts and "
            "availability flags are not their source clinical value. An "
            "explicitly bound measurement-process question anchor is the "
            "only exception, not an optional baseline choice. A "
            "baseline-context step should select "
            "available clinically interpretable descriptors; exposure/outcome "
            "columns alone do not describe baseline population composition.")
        projected_data_cards_block = data_cards_block.replace(
            json.dumps(data_cards, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
            json.dumps(projected_data_cards, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
            1,
        )
        action_menu, action_matrix = outline_action_blocks(action_rows, module_ids_by_analysis_type)
        shape_arguments = {
            "analysis_types": analysis_types,
            "module_ids_by_analysis_type": module_ids_by_analysis_type,
            "literature_design_card_keys_by_dimension": reviewed_design_card_keys_by_dimension,
        }
        blocks = PlannerPromptBlocks([
            "PROGRESSIVE PLANNER RUN AUTHORITY",
            "Candidate analysis families (choose exactly one; the order is the "
            "host's reading of the question's wording, not a ruling, so choose "
            "the family the question asks for):\n"
            + json.dumps(list(analysis_types), ensure_ascii=False, sort_keys=True),
            outline_authority_block(
                "response_shape",
                "Allowed ProgressiveOutlineStep.module_id values by candidate "
                "analysis family (use only these exact strings):\n"
                + canonical_json_bytes(module_ids_by_analysis_type).decode("utf-8"),
                "",
            ),
            outline_authority_block(
                "response_shape", _outline_shape_contract(**shape_arguments),
                _outline_shape_contract(**shape_arguments, compact=True),
            ),
            action_menu,
            "Sealed literature citation keys:\n"
            + json.dumps(list(allowed_literature_citation_keys), ensure_ascii=False, sort_keys=True),
            "Host-known method layers for sealed citation keys:\n"
            + canonical_json_bytes([
                {"citation_key": key, "method_layers": list(layers)}
                for key in allowed_literature_citation_keys
                if (layers := method_layers_for_source_keys((key,)))
            ]).decode("utf-8"),
            action_matrix,
            PlannerPromptBlock("action_rows", "Fixed host module action compatibility:\n"
            + json.dumps(PROGRESSIVE_FIXED_MODULE_ACTION_IDS, separators=(",", ":"), sort_keys=True)
            + "\nAn empty action list requires null. A null action does not "
            "change the module's fixed estimator. A fixed primary estimator's "
            "compatible action must belong to the selected analysis family, "
            "even when its scientific_action_id is null. Bind a different "
            "family action through its own custom_analysis execution contract."),
            "Citation-role separation:\n"
            + json.dumps(
                {
                    "reviewed_design_card_keys": [
                        card.citation_key for card in literature_design_evidence_cards
                    ],
                    "method_layer_to_eligible_keys": {
                        layer: [
                            key
                            for key in allowed_literature_citation_keys
                            if layer in method_layers_for_source_keys((key,))
                        ]
                        for layer in sorted(
                            {
                                layer
                                for key in allowed_literature_citation_keys
                                for layer in method_layers_for_source_keys((key,))
                            }
                        )
                    },
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\nliterature_design_decisions.citation_keys may cite ONLY "
            "reviewed_design_card_keys. Generic method/reporting sources belong "
            "in candidate or step literature_citation_keys, never in the seven "
            "design-card decisions. If adjusted_association uses any continuous "
            "variable, its step citations must cover both interpretation and "
            "functional_form method layers.",
            outline_design_selection_block(DESIGN_SELECTION_CONTRACT),
            outline_article_roles_block(
                article_contracts, module_ids_by_analysis_type,
                "\nThese requirements apply only after selecting a family that "
                "answers the original question. They do not expand its scope. "
                "Grouped prevalence, counts, or outcome rates do not by themselves "
                "request adjusted association, prediction, or causal effects. Do not "
                "reject a sufficient descriptive design for lacking another family's "
                "model or robustness roles.",
            ),
            "Executable module ownership for required article result roles:\n"
            + json.dumps(
                {
                    module_id: sorted(roles)
                    for module_id, roles in PROGRESSIVE_ARTICLE_ROLES.items()
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\nFor the selected analysis family, every required role in its "
            "article contract must have at least one outline owner from this "
            "map. If table_one cannot be used because no closed grouping domain "
            "is available, one auxiliary custom_analysis step with "
            "scientific_action_id=null provisionally owns baseline_context until "
            "the post-extraction replan. Do not borrow a cross-family action. "
            "Do not omit a required role merely because "
            "the article requirement id differs from the executable module id.",
            PlannerPromptBlock("article_question_context", render_required_plan_shape(contract_context)),
            PlannerPromptBlock("article_question_context", "Research question and sealed study anchors:\n"
            + canonical_json_bytes(json.loads(outline_study_anchors(context))).decode("utf-8")
            + question_anchor_rule_text(
                (context.primary_exposure, context.target_outcome), variables
            )
            + reviewable_plan_language_rule(context.research_question)),
            PlannerPromptBlock("variables", "Adjustment-set authority (host compiled; preserve exact roster):\n"
            + json.dumps(
                adjustment_authority.prompt_projection(),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + (
                "\nBecause selection='exact', every outline step that owns a "
                "fitted adjusted model must include every operational_covariate "
                "in variable_names, and the selected design's required_variables "
                "must include them too. These are physical analysis-column "
                "identities, not modeling roles. Do not add, remove, infer, "
                "rename, or reorder the fitted covariate roster."
                if adjustment_authority.selection == "exact"
                else "\nThe adjustment roster remains Planner-selectable; do not "
                "describe available variables as user-approved covariates."
            )),
            PlannerPromptBlock("variables", data_cards_block, (("optional_variable_descriptions_omitted", projected_data_cards_block),)),
            (
                "Closed-domain module rule:\nInclude a table_one outline step "
                "only when the grouping variable represents the study's primary "
                "scientific comparison and its retrieved data card has "
                "supports_closed_level_contrast=true. Prefer the primary exposure "
                "when it has a closed domain; otherwise the target outcome may "
                "define a prespecified outcome-stratified descriptive table. Never "
                "select sex, age group, site, or another convenient demographic "
                "merely because it has a closed domain unless that comparison is "
                "explicit in the research question. If neither scientific anchor "
                "has a closed domain, use custom_analysis with "
                "scientific_action_id=null for an ungrouped prospective summary "
                "and leave grouped Table 1 to the post-extraction "
                "replan. Never invent category levels in a metadata-only run."
            ),
            (
                "Categorical distribution module rule:\n"
                "exposure_outcome_distribution is categorical-only. Include "
                "that module only when BOTH the primary exposure and target "
                "outcome retrieved data cards declare "
                "supports_closed_level_contrast=true. If either anchor is "
                "continuous or lacks a closed domain, omit the module entirely; "
                "use the applicable adjusted association, absolute-risk context, "
                "measurement audit, or visualization owners instead. Never add "
                "this module merely to satisfy an article descriptive-result "
                "role."
            ),
            DESCRIPTIVE_SUMMARY_CONTRACT,
            CONTINUOUS_OUTCOME_SUMMARY_CONTRACT,
        ])
        baseline = baseline_requirement_projection(contract_context)
        if baseline["tables"]:
            blocks.append(
                "Accepted baseline content (host-bound; preserve every row in one table_one):\n"
                + json.dumps(baseline, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                + "\nChoose a clinical representation from available_columns for each row and "
                "the scientific grouping. Required concept labels are not physical column names; "
                "choose the aggregation scientifically, never substitute measurement metadata.", block="article_question_context"
            )
        if literature_design_evidence_cards:
            blocks.append(
                render_literature_design_cards_for_prompt(
                    literature_design_evidence_cards
                ), block="design_evidence_cards"
            )
        if context_counts_only_authority(context):
            blocks.append(
                "Typed counts-only design ceiling (binding): the selected design "
                "may promise counts and proportions only. Its estimand, "
                "primary_method, figure_role, supports, and six reviewable_plan "
                "items must not promise confidence intervals, uncertainty, "
                "standard errors, or p-values. Put the full limitation in "
                "cannot_prove. A clear statement that an output will not be "
                "reported is permitted, but never authorizes that output."
            )
        elif descriptive_counts_only_required(context, analysis_type="descriptive_epidemiology"):
            blocks.append(
                "Source-bound descriptive inference ceiling (binding): repeated "
                "units cannot be ruled out and patient grouping is unavailable. "
                "If selecting descriptive epidemiology, promise counts and "
                "proportions only in estimand, primary_method, figure_role, "
                "supports and reviewable_plan; put the dependence limitation in "
                "cannot_prove. No confidence intervals, uncertainty, standard "
                "errors, p-values or inferential contrasts are executable. "
                "Do not change the question or claim another family to evade "
                "this source limitation. No user confirmation or invented "
                "patient identifier resolves missing grouping authority."
            )
        if planning_contract_context:
            blocks.append(
                "Additional run-specific article/task contract (binding; never "
                "global). Its pre-plan family classification is provisional; "
                "the candidate-specific contracts above govern the family you "
                "select, while every explicit task requirement remains binding:\n"
                + planning_contract_context, block="planning_contract", projections=((("ancestor_replan_superseded", "Additional run-specific article/task contract (binding; never "
                "global). Its pre-plan family classification is provisional; "
                "the candidate-specific contracts above govern the family you "
                "select, while every explicit task requirement remains binding:\n"
                + elided_planning_contract_context),) if elided_planning_contract_context is not None else ())
            )
        separate_products = _required_separate_analysis_products(context)
        if separate_products:
            blocks.append(
                "Host-resolved separate-analysis obligations:\n"
                + json.dumps(list(separate_products), ensure_ascii=False, sort_keys=True)
                + "\nEach listed product must have its own dedicated, "
                "secondary or sensitivity non-functional-form custom_analysis "
                "outline step, and that step's objective must name the exact "
                "typed product token. Do not fold that step into "
                "robustness_replay and do not use a functional-form sensitivity "
                "step as its owner; the host compiles executable method, "
                "inputs, and outputs when the step is materialized. Include "
                "exactly one such outline step per listed product; do not add "
                "another secondary/sensitivity custom step unless it has its "
                "own listed typed product."
            )
        if _requires_visualization_step(context):
            blocks.append(
                "Host-resolved presentation obligation:\nThe run-bound required "
                "outputs explicitly require a figure. Include at least one "
                "visualization outline step; do not delegate the figure to a "
                "report step. The host will bind its exact typed figure product "
                "when that step is materialized."
            )
        if continuous_exact_covariates and "association_study" in analysis_types:
            blocks.append(
                "Host-resolved functional-form obligation:\nIf the selected "
                "association design uses an adjusted_association step, include "
                "one downstream custom_analysis sensitivity step per applicable "
                "continuous adjustment variable. Every such step_id must contain "
                "'functional_form', depend on the primary model, and include "
                "exactly one target from this metadata-only candidate roster: "
                + json.dumps(
                    list(continuous_exact_covariates),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
            )
                + ". Do not combine multiple functional-form targets in one "
                "outline step because each executable materialization owns one "
                "functional_form_spec and one sensitivity_spec_id"
                + ". This is a pre-result plan proposal for later plan approval, "
                "not a claim that nonlinearity has already been tested."
            )
        ordered_trend = _available_ordered_trend_action(context, analysis_types)
        if ordered_trend is not None:
            exposure, binary_outcome, continuous_outcome = ordered_trend
            blocks.append(
                "Available ordered multi-outcome action (optional):\nThe typed "
                "metadata supports association.ordinal_trend for "
                + json.dumps(
                    [exposure, binary_outcome, continuous_outcome],
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
            )
                + ". Select it only when the proposed study addresses both "
                "outcomes. A column's availability does not request its analysis "
                "or prescribe the primary exposure coding. If selected, declare "
                "one secondary custom_analysis step depending directly on the "
                "primary adjusted_association step with these three variables; "
                "the complete plan remains subject to scientific and human review."
            )
        singleton_host_modules = {
            module_id: [product_id for product_id, _role in products]
            for module_id, products in PROGRESSIVE_HOST_COMPILED_OUTPUTS.items()
        }
        blocks.append(
            "Host-compiled singleton module ownership:\n"
            + json.dumps(
                singleton_host_modules,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\nEach listed module may appear at most once in the outline because "
            "the host owns its fixed typed products. Combine compatible intents "
            "for that module into its single step (including all replayable "
            "robustness intents in one robustness_replay step). A separately "
            "required nonstandard analysis needs a custom_analysis step with its "
            "own run-authorized product; never duplicate a singleton module."
        )
        blocks.append(
            "Primary-lineage rule: every secondary custom_analysis result must "
            "be downstream of the primary analysis through depends_on so its "
            "later typed input can consume the primary product. Put descriptive "
            "absolute-risk or other headline context after the primary model; "
            "an isolated raw-cohort custom result cannot satisfy a Planner-owned "
            "article result role. When an action runtime_contract lists "
            "required_product_inputs, depends_on must include the preceding "
            "action step that emits each required product. The host seals only "
            "a uniquely implied missing runtime-contract edge; ambiguous owners "
            "remain an error."
        )
        if know_how_context:
            blocks.append(
                "Retrieved protocol know-how (record every required claim disposition):\n"
                + know_how_context, block="know_how"
            )
        blocks.append(
            "Return only a concise ProgressivePlanOutline. Do not return raw or "
            "product inputs, output tokens, Table 1 fields, model terms, level "
            "indices, denominator or missingness policies, or literature "
            "applications. For each step select only the retrieved variable "
            "names and sealed literature keys that its later materialization "
            "needs. The host requests and validates executable details only "
            "when it materializes the current step."
            " Every steps[].module_id must be copied exactly from the allowed "
            "ProgressiveOutlineStep.module_id list for the chosen family; "
            "article_requirement_id values are article obligations, not "
            "executable module ids."
        )
        return blocks.render(prompt_blocks)

    @classmethod
    def request_messages(
        cls,
        context: ResearchContext,
        *,
        know_how_context: str = "",
        planning_contract_context: str = "",
        strict_transport_schema: bool = False,
        structured_output: StructuredOutputRequest | None = None,
        allowed_literature_citation_keys: Sequence[str] = (),
    ) -> list[LLMMessage]:
        del strict_transport_schema, structured_output
        analysis_types, variables, _action_ids, action_rows = cls._request_authorities(
            context
        )
        return [
            LLMMessage(role="system", content=_GUIDE),
            LLMMessage(
                role="user",
                content=cls._user_prompt(
                    context,
                    article_context=context,
                    analysis_types=analysis_types,
                    variables=variables,
                    action_rows=action_rows,
                    allowed_literature_citation_keys=allowed_literature_citation_keys,
                    know_how_context=know_how_context,
                    planning_contract_context=planning_contract_context,
                ),
            ),
        ]

    @classmethod
    def request_metrics(
        cls,
        context: ResearchContext,
        *,
        know_how_context: str = "",
        planning_contract_context: str = "",
        strict_transport_schema: bool = False,
        structured_output: StructuredOutputRequest | None = None,
    ) -> dict[str, Any]:
        analysis_types, variables, action_ids, _rows = cls._request_authorities(context)
        request = structured_output
        if request is None and strict_transport_schema:
            request = progressive_outline_structured_output_request(
                analysis_types=analysis_types,
                variable_names=variables,
                scientific_action_ids=action_ids,
            )
        messages = cls.request_messages(
            context,
            know_how_context=know_how_context,
            planning_contract_context=planning_contract_context,
            strict_transport_schema=strict_transport_schema,
            structured_output=request,
        )
        message_bytes = sum(len(item.content.encode("utf-8")) for item in messages)
        schema_bytes = request.payload_bytes if request is not None else 0
        return {
            "message_payload_bytes": message_bytes,
            "structured_output_payload_bytes": schema_bytes,
            "structured_output_authority_sha256": (
                request.authority_sha256 if request is not None else None
            ),
            "total_bytes": message_bytes + schema_bytes,
            "selected_variable_count": len(variables),
            "selected_variable_roster_sha256": canonical_sha256(list(variables)),
            "candidate_analysis_types": list(analysis_types),
            "selected_scientific_action_ids": list(action_ids),
            "planner_strategy": "progressive_v2",
        }

    @staticmethod
    def _validate_outline_authority(
        outline: ProgressivePlanOutline,
        *,
        analysis_types: Sequence[str],
        variable_names: Sequence[str],
        allowed_literature_citation_keys: Sequence[str],
        required_custom_products: Sequence[str] = (),
        required_visualization_step: bool = False,
        available_ordered_trend: tuple[str, str, str] | None = None,
        closed_domain_variables: Sequence[str] | None = None,
        ordered_domain_variables: Sequence[str] | None = None,
        continuous_domain_variables: Sequence[str] | None = None,
        primary_exposure: str | None = None,
        target_outcome: str | None = None,
        question_anchors: Sequence[str] | None = None,
        required_exact_covariates: Sequence[str] = (),
        required_functional_form_targets: Sequence[str] = (),
        context_required_method_layers: Sequence[str] | None = None,
        require_design_selection: bool = False,
        literature_design_evidence_cards: Sequence[LiteratureDesignEvidenceCard] = (),
        comparison_literature_keys: Sequence[str] = (),
        direct_comparator_literature_keys: Sequence[str] = (),
        article_context: ResearchContext | None = None,
        execution_tier: str = "article",
    ) -> None:
        if outline.analysis_type not in set(analysis_types):
            raise ProgressivePlanCompileError(
                "progressive_outline_analysis_type_unavailable",
                f"outline selected unavailable analysis type {outline.analysis_type!r}",
                path="analysis_type",
            )
        if article_context is not None:
            # Validate Planner-owned choices inside the outline parser's local
            # retry, before sealing a foundation or spending step calls. A
            # contradictory host envelope still raises its own authority error.
            if (
                context_counts_only_authority(article_context)
                and outline.analysis_type != "descriptive_epidemiology"
            ):
                raise ProgressivePlanCompileError(
                    "progressive_selected_family_counts_only_incompatible",
                    "The host-bound none_counts_only ceiling cannot support "
                    "the selected model/inferential family. Revise this unsealed "
                    "selection only if a descriptive design answers the original "
                    "question; otherwise request a host design revision. Never "
                    "change the variance ceiling or the scientific question.",
                    path="analysis_type",
                )
        validate_outline_action_rules(
            outline,
            requested_outcomes=(
                requested_outcomes(article_context) if article_context is not None
                else ([target_outcome] if target_outcome else [])
            ),
        )
        if article_context is not None:
            from ..planning.population_requirements import validate_population_choice

            for step_index, step in enumerate(outline.steps):
                if step.population_scope is None or step.module_id != "absolute_risk_context":
                    continue  # Legacy outlines have no typed choice; only absolute risk is sourced.
                try:
                    validate_population_choice(
                        article_context, product="table:absolute_risk_context",
                        scope=step.population_scope,
                        change_reason=step.population_scope_change_reason,
                    )
                except ValueError as exc:
                    raise ProgressivePlanCompileError(
                        "progressive_outline_population_requirement_drift",
                        str(exc), step_id=step.step_id, step_index=step_index,
                        path="population_scope",
                    ) from exc
            validate_baseline_outline(
                article_context,
                [step.model_dump(mode="json") for step in outline.steps],
            )
            descriptors = {variable.name: variable for variable in article_context.variables}
            for step_index, step in enumerate(outline.steps):
                for name in step.variable_names:
                    descriptor = descriptors.get(name)
                    if descriptor is None:
                        continue  # Existing name-authority validation owns absent columns.
                    try:
                        require_supported_variable_source(
                            descriptor, article_context.cohort.database,
                        )
                    except ConceptSourceUnavailableError as exc:
                        raise ProgressivePlanCompileError(
                            "progressive_outline_input_structurally_unavailable",
                            str(exc), step_id=step.step_id, step_index=step_index,
                            path="variable_names",
                            findings=({"column": name, "source_concepts": [r.concept_id for r in exc.receipts]},),
                        ) from exc
        validate_outline_design_selection(
            outline,
            allowed_analysis_types=analysis_types,
            allowed_variables=variable_names,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            question_anchors=question_anchors,
            fallback_question_anchors=(primary_exposure or "", target_outcome or ""),
            required=require_design_selection,
            article_context=article_context,
        )
        if article_context is not None and descriptive_counts_only_required(
            article_context, analysis_type=outline.analysis_type,
        ):
            coordinate = _selected_counts_only_inference_coordinate(outline)
            if coordinate is not None:
                raise ProgressivePlanCompileError(
                    "progressive_selected_design_counts_only_claim_exceeded",
                    "the typed counts-only design permits counts and proportions "
                    "but no uncertainty or inferential output; rewrite the "
                    f"selected design field {coordinate!r} so it does not promise "
                    "confidence intervals, uncertainty, standard errors, or "
                    "p-values. Explicit output disclaimers are permitted; "
                    "ambiguous or contradictory wording must be clarified",
                    path=f"design_selection.candidates.selected.{coordinate}",
                )
        if article_context is not None and outline.design_selection is not None:
            timing_policy: Mapping[str, Any] = {}
            raw_timing_policy = (
                article_context.user_preferences.timing_and_design
                if article_context.user_preferences is not None
                else None
            )
            if raw_timing_policy:
                try:
                    parsed_timing_policy = json.loads(raw_timing_policy)
                except (TypeError, ValueError):
                    parsed_timing_policy = {}
                if isinstance(parsed_timing_policy, Mapping):
                    timing_policy = parsed_timing_policy
            if str(timing_policy.get("landmark") or "") == "not_authorized":
                selected = outline.design_selection.selected
                selected_timing = " ".join(
                    str(value or "")
                    for value in (
                        selected.design_id,
                        selected.estimand,
                        selected.time_zero,
                        selected.observation_window,
                        selected.primary_method,
                    )
                ).casefold()
                if "landmark" in selected_timing:
                    raise ProgressivePlanCompileError(
                        "progressive_selected_design_landmark_not_authorized",
                        "the selected design introduces a landmark that the typed timing/design authority explicitly declines",
                        path="design_selection.candidates.selected",
                    )
            if str(timing_policy.get("association_timing") or "") == "not_authorized":
                selected = outline.design_selection.selected
                selected_timing = " ".join(
                    str(value or "")
                    for value in (
                        selected.design_id,
                        selected.estimand,
                        selected.time_zero,
                        selected.observation_window,
                        selected.primary_method,
                    )
                ).casefold()
                time_aligned_tokens = (
                    "timevarying",
                    "time_varying",
                    "time-varying",
                    "time varying",
                    "time-updated",
                    "time updated",
                    "时间更新",
                    "时变",
                    "随时间",
                )
                if any(token in selected_timing for token in time_aligned_tokens):
                    raise ProgressivePlanCompileError(
                        "progressive_selected_design_association_timing_not_authorized",
                        "the selected design introduces time-aligned association semantics that the typed timing/design authority explicitly declines",
                        path="design_selection.candidates.selected",
                    )
        if literature_design_evidence_cards:
            try:
                validate_selected_design_against_literature(
                    outline.design_selection,
                    design_evidence_cards=literature_design_evidence_cards,
                    comparison_keys=comparison_literature_keys,
                )
            except LiteratureDesignAuthorityError as exc:
                raise ProgressivePlanCompileError(
                    f"progressive_{exc.reason_code}",
                    str(exc),
                    path=exc.path,
                ) from exc
        allowed_actions, _rows = _action_catalog((outline.analysis_type,))
        allowed = set(allowed_actions)
        available_variables = set(variable_names)
        available_citations = set(allowed_literature_citation_keys)
        closed_domains = (
            set(closed_domain_variables)
            if closed_domain_variables is not None
            else None
        )
        ordered_domains = (
            set(ordered_domain_variables)
            if ordered_domain_variables is not None
            else None
        )
        continuous_domains = set(continuous_domain_variables or ())
        allowed_modules = set(
            progressive_module_ids_for_analysis_types((outline.analysis_type,))
        )
        if article_context is not None and execution_tier == "article":
            article_contract = build_article_analysis_contract(
                article_context,
                analysis_type=outline.analysis_type,
            )
            progressively_owned_roles = set().union(
                *(PROGRESSIVE_ARTICLE_ROLES.values() or (frozenset(),))
            )
            required_roles = set(article_contract.required_roles)
            covered_roles = set().union(
                *(_outline_step_article_roles(step) for step in outline.steps)
            )
            if any(
                step.module_id == "custom_analysis"
                and step.planned_analysis_role == "sensitivity"
                for step in outline.steps
            ):
                covered_roles.add("robustness")
            missing_roles = sorted(
                (required_roles & progressively_owned_roles) - covered_roles
            )
            if missing_roles:
                raise ProgressivePlanCompileError(
                    "progressive_outline_article_result_owner_missing",
                    "required article result role owner(s) are absent: "
                    + ", ".join(missing_roles),
                    path="steps",
                    findings=({"required_article_roles": missing_roles},),
                )
        duplicated_singletons = duplicated_host_singletons(outline.steps)
        if duplicated_singletons:
            findings = tuple(
                {
                    "module_id": module_id,
                    "step_ids": step_ids,
                    "host_products": [
                        product_id
                        for product_id, _role in PROGRESSIVE_HOST_COMPILED_OUTPUTS[
                            module_id.partition(":")[0]
                        ]
                    ],
                }
                for module_id, step_ids in sorted(duplicated_singletons.items())
            )
            raise ProgressivePlanCompileError(
                "progressive_outline_host_module_repeated",
                "host-compiled singleton module(s) appear more than once: "
                + ", ".join(sorted(duplicated_singletons)),
                path="steps",
                findings=findings,
            )
        validate_primary_population_owner(
            outline,
            actions={
                action.action_id: action
                for action in scientific_actions_for_analysis_type(
                    outline.analysis_type
                ).actions
            },
        )
        if required_visualization_step and not any(
            step.module_id == "visualization" for step in outline.steps
        ):
            raise ProgressivePlanCompileError(
                "progressive_outline_visualization_owner_missing",
                "the run-bound output contract requires a visualization outline step",
                path="steps",
                findings=(
                    {
                        "required_module_id": "visualization",
                        "source": "user_preferences.must_have_outputs",
                    },
                ),
            )
        # Only secondary/sensitivity custom steps can carry a required typed
        # product.  Host-mandated custom steps (ordinal trend, phenotype
        # comparison) and the provisional auxiliary baseline fallback are not
        # separate-analysis owners, so counting every custom step here
        # rejected plans whose product step coexisted with a host block.
        product_owner_steps = [
            step
            for step in outline.steps
            if step.module_id == "custom_analysis"
            and "functional_form" not in step.step_id.casefold()
            and step.scientific_action_id is None
            and step.planned_analysis_role in {"secondary", "sensitivity"}
        ]
        product_owners_by_token: dict[str, list[str]] = {
            product: [
                step.step_id
                for step in product_owner_steps
                if product.casefold() in step.objective.casefold()
            ]
            for product in required_custom_products
        }
        missing_product_owners = sorted(
            product
            for product, owners in product_owners_by_token.items()
            if not owners
        )
        duplicated_product_owners = {
            product: owners
            for product, owners in product_owners_by_token.items()
            if len(owners) > 1
        }
        if required_custom_products and (
            missing_product_owners or duplicated_product_owners
        ):
            raise ProgressivePlanCompileError(
                "progressive_outline_separate_analysis_owner_missing",
                "run-specific separate-analysis product(s) require exactly one "
                "dedicated non-functional-form custom_analysis outline step per "
                "typed product, and that step's objective must name the exact "
                "typed product token: "
                + ", ".join(required_custom_products),
                path="steps",
                findings=(
                    {
                        "required_products": list(required_custom_products),
                        "missing_products": missing_product_owners,
                        "duplicate_product_owners": duplicated_product_owners,
                        "candidate_step_ids": [
                            step.step_id for step in product_owner_steps
                        ],
                    },
                ),
            )
        if available_ordered_trend is not None:
            ordered_steps = [
                step
                for step in outline.steps
                if step.scientific_action_id == "association.ordinal_trend"
            ]
            adjusted_primaries = [
                step.step_id
                for step in outline.steps
                if step.module_id == "adjusted_association"
                and step.planned_analysis_role == "primary"
            ]
            expected_variables = set(available_ordered_trend)
            ordered_step_valid = bool(
                len(ordered_steps) == 1
                and len(adjusted_primaries) == 1
                and ordered_steps[0].module_id == "custom_analysis"
                and ordered_steps[0].planned_analysis_role == "secondary"
                and set(ordered_steps[0].variable_names) == expected_variables
                and adjusted_primaries[0] in set(ordered_steps[0].depends_on)
            )
            if ordered_steps and not ordered_step_valid:
                raise ProgressivePlanCompileError(
                    "progressive_outline_ordered_trend_owner_invalid",
                    "the selected ordinal multi-outcome action requires one "
                    "secondary association.ordinal_trend owner on the primary "
                    "adjusted-association lineage",
                    path="steps",
                    findings=(
                        {
                            "scientific_action_id": (
                                "association.ordinal_trend"
                            ),
                            "required_variables": list(available_ordered_trend),
                            "primary_step_ids": adjusted_primaries,
                            "candidate_step_ids": [
                                step.step_id for step in ordered_steps
                            ],
                        },
                    ),
                )
        primary_step_ids = {
            step.step_id
            for step in outline.steps
            if step.planned_analysis_role == "primary"
        }
        exact_covariates = tuple(
            dict.fromkeys(
                str(value or "").strip()
                for value in required_exact_covariates
                if str(value or "").strip()
            )
        )
        adjusted_model_steps = [
            step for step in outline.steps if step.module_id == "adjusted_association"
        ]
        functional_form_targets = sorted(
            {
                str(value or "").strip()
                for value in required_functional_form_targets
                if str(value or "").strip()
            }
            & continuous_domains
        )
        if exact_covariates and adjusted_model_steps:
            missing_by_step = {
                step.step_id: sorted(set(exact_covariates) - set(step.variable_names))
                for step in adjusted_model_steps
                if set(exact_covariates) - set(step.variable_names)
            }
            selected_designs = [
                candidate
                for candidate in (outline.design_selection.candidates or ())
                if candidate.disposition == "selected"
            ]
            missing_from_design = (
                sorted(
                    set(exact_covariates)
                    - set(selected_designs[0].required_variables or ())
                )
                if len(selected_designs) == 1
                else []
            )
            if missing_by_step or missing_from_design:
                raise ProgressivePlanCompileError(
                    "progressive_outline_exact_adjustment_covariate_missing",
                    "the outline omitted host-bound operational covariates from "
                    "an adjusted model owner or its selected design",
                    path="steps.variable_names",
                    findings=(
                        {
                            "required_exact_covariates": list(exact_covariates),
                            "missing_by_step": missing_by_step,
                            "missing_from_selected_design": missing_from_design,
                        },
                    ),
                )
        direct_comparator_keys = set(direct_comparator_literature_keys)
        if direct_comparator_keys and not any(
            step.planned_analysis_role == "primary"
            and bool(set(step.literature_citation_keys) & direct_comparator_keys)
            for step in outline.steps
        ):
            raise ProgressivePlanCompileError(
                "progressive_outline_direct_comparator_binding_missing",
                "a primary outline step must bind at least one screened direct "
                "comparator from the sealed literature roster",
                path="steps.literature_citation_keys",
                findings=(
                    {
                        "direct_comparator_literature_keys": sorted(
                            direct_comparator_keys
                        )
                    },
                ),
            )
        upstream_by_step = {
            step.step_id: set(step.depends_on) for step in outline.steps
        }

        def _has_primary_ancestor(step_id: str) -> bool:
            pending = list(upstream_by_step.get(step_id, ()))
            visited: set[str] = set()
            while pending:
                candidate = pending.pop()
                if candidate in primary_step_ids:
                    return True
                if candidate in visited:
                    continue
                visited.add(candidate)
                pending.extend(upstream_by_step.get(candidate, ()))
            return False

        if adjusted_model_steps and functional_form_targets:
            functional_form_steps = [
                step
                for step in outline.steps
                if step.module_id == "custom_analysis"
                and step.planned_analysis_role == "sensitivity"
                and "functional_form" in step.step_id
            ]
            target_owners = {
                target: [
                    step.step_id
                    for step in functional_form_steps
                    if target in set(step.variable_names)
                    and _has_primary_ancestor(step.step_id)
                ]
                for target in functional_form_targets
            }
            # A functional-form step may own one required target; single-target
            # steps for other continuous model terms are additional checks the
            # scientific review may legitimately demand, so only a step that
            # combines several required targets is an invalid partition.
            invalid_partitions = [
                {
                    "step_id": step.step_id,
                    "functional_form_targets": sorted(
                        set(step.variable_names) & set(functional_form_targets)
                    ),
                }
                for step in functional_form_steps
                if len(set(step.variable_names) & set(functional_form_targets)) > 1
            ]
            missing_targets = sorted(
                target for target, owners in target_owners.items() if not owners
            )
            duplicate_targets = {
                target: owners
                for target, owners in target_owners.items()
                if len(owners) > 1
            }
            if missing_targets or invalid_partitions or duplicate_targets:
                raise ProgressivePlanCompileError(
                    "progressive_outline_functional_form_sensitivity_missing",
                    "an adjusted association with continuous covariates requires "
                    "one primary-lineage custom sensitivity outline step per "
                    "functional-form target; every owner must contain exactly "
                    "one target",
                    path="steps",
                    findings=(
                        {
                            "required_functional_form_targets": functional_form_targets,
                            "missing_targets": missing_targets,
                            "duplicate_target_owners": duplicate_targets,
                            "invalid_target_partitions": invalid_partitions,
                            "candidate_step_ids": [
                                step.step_id for step in functional_form_steps
                            ],
                        },
                    ),
                )

        detached_secondary_custom = [
            step.step_id
            for step in outline.steps
            if step.module_id == "custom_analysis"
            and step.planned_analysis_role == "secondary"
            and not _has_primary_ancestor(step.step_id)
        ]
        if detached_secondary_custom:
            raise ProgressivePlanCompileError(
                "progressive_outline_secondary_custom_off_primary_lineage",
                "secondary custom_analysis steps must descend from the primary "
                "analysis so their typed result remains on the primary lineage: "
                + ", ".join(detached_secondary_custom),
                path="steps.depends_on",
                findings=({"step_ids": detached_secondary_custom},),
            )
        for index, step in enumerate(outline.steps):
            unsupported_descriptive_custom = (
                outline.analysis_type == "descriptive_epidemiology"
                and step.module_id == "custom_analysis"
                and not descriptive_custom_module_allowed(
                    step.planned_analysis_role, step.scientific_action_id,
                )
            )
            if (step.module_id not in allowed_modules and step.module_id not in progressive_module_ids_for_analysis_types((outline.analysis_type,), step=step)) or unsupported_descriptive_custom:
                raise ProgressivePlanCompileError(
                    "progressive_outline_module_unavailable",
                    f"outline module {step.module_id!r} is unavailable for "
                    f"analysis type {outline.analysis_type!r}. "
                    + progressive_module_selection_contract(outline.analysis_type, step),
                    step_id=step.step_id,
                    step_index=index,
                    path="module_id",
                )
            unknown_variables = sorted(set(step.variable_names) - available_variables)
            if unknown_variables:
                raise ProgressivePlanCompileError(
                    "progressive_outline_variable_unavailable",
                    "outline selected variable(s) outside the retrieved roster: "
                    + ", ".join(unknown_variables),
                    step_id=step.step_id,
                    step_index=index,
                    path="variable_names",
                )
            if step.module_id == "table_one" and article_context is not None:
                measurement = sorted(
                    set(step.variable_names)
                    & table_one_measurement_columns(article_context)
                )
                if measurement:
                    raise ProgressivePlanCompileError(
                        "progressive_table_one_measurement_metadata_ineligible",
                        "Table 1 cannot select auxiliary measurement metadata "
                        f"{measurement!r} as clinical baseline descriptors; "
                        "keep these fields in measurement_audit and select "
                        "clinical-value representations from the retrieved roster",
                        step_id=step.step_id,
                        step_index=index,
                        path="variable_names",
                    )
            if step.module_id == "exposure_outcome_distribution" and (
                closed_domains is not None
                and (
                    (
                        primary_exposure is not None
                        and target_outcome is not None
                        and {primary_exposure, target_outcome}.issubset(
                            available_variables
                        )
                        and not {primary_exposure, target_outcome}.issubset(
                            closed_domains
                        )
                    )
                    or (
                        (
                            primary_exposure is None
                            or target_outcome is None
                            or not {primary_exposure, target_outcome}.issubset(
                                available_variables
                            )
                        )
                        and len(set(step.variable_names) & closed_domains) < 2
                    )
                )
            ):
                raise ProgressivePlanCompileError(
                    "progressive_outline_distribution_domain_unavailable",
                    "exposure_outcome_distribution is categorical-only and "
                    "requires at least two selected variables with closed "
                    "domains of two or more levels; use adjusted_association, "
                    "custom_analysis, or visualization for a continuous exposure",
                    step_id=step.step_id,
                    step_index=index,
                    path="variable_names",
                )
            if step.module_id == "table_one" and (
                closed_domains is not None
                and not (set(step.variable_names) & closed_domains)
            ):
                raise ProgressivePlanCompileError(
                    "progressive_outline_table_one_domain_unavailable",
                    "table_one requires at least one selected grouping variable "
                    "with a host-published closed domain; use custom_analysis "
                    "with scientific_action_id=null until post-extraction levels "
                    "are available",
                    step_id=step.step_id,
                    step_index=index,
                    path="variable_names",
                )
            unknown_citations = sorted(
                set(step.literature_citation_keys) - available_citations
            )
            if unknown_citations:
                raise ProgressivePlanCompileError(
                    "progressive_outline_citation_unavailable",
                    "outline selected citation(s) outside the sealed roster: "
                    + ", ".join(unknown_citations),
                    step_id=step.step_id,
                    step_index=index,
                    path="literature_citation_keys",
                )
            action = step.scientific_action_id
            if action is not None and action not in allowed:
                raise ProgressivePlanCompileError(
                    "progressive_outline_action_unavailable",
                    f"outline action {action!r} is not available for "
                    f"analysis type {outline.analysis_type!r}",
                    step_id=step.step_id,
                    step_index=index,
                    path="scientific_action_id",
                )
            validate_progressive_module_action_compatibility(
                step,
                available_action_ids=allowed_actions,
                step_index=index,
                phase="outline",
            )
            if (
                step.module_id == "table_one"
                and "descriptive.table_one" in allowed
                and action != "descriptive.table_one"
            ):
                raise ProgressivePlanCompileError(
                    "progressive_outline_action_module_mismatch",
                    "the selected analysis family exposes the registered "
                    "descriptive.table_one adapter, so a table_one outline "
                    "step must bind 'descriptive.table_one' before step "
                    "materialization",
                    step_id=step.step_id,
                    step_index=index,
                    path="scientific_action_id",
                    findings=(
                        {
                            "module_id": step.module_id,
                            "scientific_action_id": action,
                            "compatible_action_ids": ["descriptive.table_one"],
                        },
                    ),
                )
            if action == "association.ordinal_trend" and (
                ordered_domains is not None
                and (
                    (
                        primary_exposure is not None
                        and primary_exposure not in ordered_domains
                    )
                    or (
                        primary_exposure is None
                        and not (set(step.variable_names) & ordered_domains)
                    )
                )
            ):
                raise ProgressivePlanCompileError(
                    "progressive_outline_ordered_trend_domain_unsupported",
                    "association.ordinal_trend requires a primary exposure with "
                    "at least three observed ordered levels; retain binary "
                    "absolute-risk context in a descriptive distribution step",
                    step_id=step.step_id,
                    step_index=index,
                    path="scientific_action_id",
                    findings=(
                        {
                            "primary_exposure": primary_exposure,
                            "ordered_domain_variables": sorted(ordered_domains),
                        },
                    ),
                )
        if context_required_method_layers is not None and available_citations:
            required_method_layers = _required_outline_method_layers(
                outline,
                context_required_method_layers=context_required_method_layers,
                continuous_domain_variables=tuple(continuous_domains),
            )
            selected_outline_citations = tuple(
                citation
                for step in outline.steps
                for citation in step.literature_citation_keys
            )
            available_method_layers = set(
                method_layers_for_source_keys(tuple(available_citations))
            )
            missing_outline_layers = sorted(
                (required_method_layers & available_method_layers)
                - set(method_layers_for_source_keys(selected_outline_citations))
            )
            if missing_outline_layers:
                raise ProgressivePlanCompileError(
                    "progressive_outline_method_layer_unbound",
                    "outline citation allocation cannot cover required method "
                    "layer(s): " + ", ".join(missing_outline_layers),
                    path="steps.literature_citation_keys",
                    findings=(
                        {
                            "missing_method_layers": missing_outline_layers,
                            "selected_citation_keys": list(
                                dict.fromkeys(selected_outline_citations)
                            ),
                        },
                    ),
                )
        if available_citations:
            unbound = next(
                (
                    (index, step)
                    for index, step in enumerate(outline.steps)
                    if step.planned_analysis_role
                    in {"primary", "secondary", "sensitivity"}
                    and not step.literature_citation_keys
                ),
                None,
            )
            if unbound is not None:
                index, step = unbound
                raise ProgressivePlanCompileError(
                    "progressive_outline_scientific_citation_missing",
                    "every primary/secondary/sensitivity outline step must "
                    "bind at least one exact key from the sealed literature roster",
                    step_id=step.step_id,
                    step_index=index,
                    path="literature_citation_keys",
                )

    @staticmethod
    def _foundation_prompt(
        *,
        context: ResearchContext,
        outline: ProgressivePlanOutline,
        outline_sha256: str,
        variables: Sequence[str],
        know_how_context: str,
        planning_contract_context: str,
        host_cohort: ProgressiveCohortIntent | None,
        required_cohort_selection_mode: str | None = None,
        required_cohort_name: str | None = None,
        require_robustness_intent: bool = False,
    ) -> str:
        required_label_scopes = required_binary_display_label_scopes(
            context,
            outline.steps,
        )
        required_label_keys = required_reader_display_label_keys(
            context,
            outline.design_selection,
        )
        cohort_concept_ids = progressive_population_concept_ids(context, variables)
        blocks = [
            "PROGRESSIVE PLAN-FOUNDATION AUTHORITY",
            "Host-validated outline and digest:\n"
            + json.dumps(
                {
                    "outline": outline.model_dump(mode="json"),
                    "outline_sha256": outline_sha256,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "Outbound-safe data authority for plan-wide choices:\n"
            + format_outbound_safe_context(context, variable_names=variables),
            _foundation_shape_contract(
                outline_sha256=outline_sha256,
                host_cohort=host_cohort,
                required_cohort_selection_mode=required_cohort_selection_mode,
                required_cohort_name=required_cohort_name,
                required_binary_display_label_scopes=required_label_scopes,
                required_reader_display_label_keys=required_label_keys,
                cohort_concept_ids=cohort_concept_ids,
                source_selection=source_selection_statement(context),
                cohort_concept_domains=declared_cohort_concept_domains(
                    context, cohort_concept_ids
                ),
            ),
        ]
        if required_label_keys:
            label_authority = []
            for key in required_label_keys:
                descriptor = context.variable(key)
                label_authority.append(
                    {
                        "key": key,
                        "description": (
                            descriptor.description if descriptor is not None else None
                        ),
                        "source_concept": (
                            descriptor.source_concept
                            if descriptor is not None
                            else None
                        ),
                        "clinical_definition": (
                            descriptor.clinical_definition.model_dump(mode="json")
                            if descriptor is not None
                            and descriptor.clinical_definition is not None
                            else None
                        ),
                    }
                )
            blocks.append(
                "Required plan-review display-label authority. Emit every exact "
                "key once with a concise reader-facing clinical variable label "
                "grounded only in the supplied metadata. Do not expose raw "
                "identifiers or merely replace underscores with spaces:\n"
                + json.dumps(
                    label_authority,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        if required_label_scopes:
            label_authority = []
            for scope in required_label_scopes:
                descriptor = context.variable(scope)
                label_authority.append(
                    {
                        "scope": scope,
                        "required_keys": [f"{scope}=0", f"{scope}=1"],
                        "description": (
                            descriptor.description if descriptor is not None else None
                        ),
                        "source_concept": (
                            descriptor.source_concept
                            if descriptor is not None
                            else None
                        ),
                        "clinical_definition": (
                            descriptor.clinical_definition.model_dump(mode="json")
                            if descriptor is not None
                            and descriptor.clinical_definition is not None
                            else None
                        ),
                    }
                )
            blocks.append(
                "Required binary display-label authority. For every row, emit "
                "both exact required_keys with distinct reader-facing clinical "
                "labels grounded only in the supplied metadata. Do not expose "
                "raw variable identifiers as label values and do not invent "
                "clinical semantics:\n"
                + json.dumps(
                    label_authority,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        predicate_bindings = _sealed_cohort_predicate_binding_rows(
            context,
            variables,
        )
        if predicate_bindings:
            blocks.append(
                "Sealed executable cohort-predicate bindings. When a cohort "
                "predicate uses one of these source concepts and windows, copy "
                "the exact aggregation and coordinates from a matching row; "
                "do not substitute a descriptor aggregation_default. If the "
                "predicate operationalizes the configured primary exposure, "
                "use the row with matches_primary_exposure=true:\n"
                + json.dumps(
                    list(predicate_bindings),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        if planning_contract_context:
            blocks.append(
                "Run-specific article/task contract (binding):\n"
                + planning_contract_context
            )
        if know_how_context:
            blocks.append("Retrieved protocol know-how (binding):\n" + know_how_context)
        if host_cohort is not None:
            blocks.append(
                "Caller-bound cohort authority (host owned; copy exactly and do "
                "not reinterpret):\n" + host_cohort.model_dump_json()
            )
        blocks.append(
            "Return one ProgressiveFoundationMaterialization only. Bind cohort "
            "selection, display labels, robustness intents, and any authorized "
            "know-how decisions. Emit at most one decision for each exact "
            "card_id/claim_id pair. Every cohort predicate must use an interval "
            "with end_offset_hours greater than start_offset_hours. Do not return "
            "executable step fields."
        )
        blocks.append(
            "robustness_intents are only for the generic host replay owner. "
            "The progressive v1 foundation can compile only an explicit "
            "complete-case missing-data intent with its exact variable list. "
            "Timing, readmission/cohort restriction, outcome-definition, and "
            "functional-form analyses belong in custom_analysis outline steps "
            "and must not be duplicated into robustness_intents. A conditional "
            "event-time column whose event-absent rows are not applicable must "
            "not define complete-case membership."
        )
        if outline.analysis_type == "descriptive_epidemiology":
            blocks.append(
                "This descriptive family has no fitted primary effect or interval. "
                "Return robustness_intents=[]; denominator and complete-case "
                "availability belong to typed audit steps in the outline."
            )
        elif require_robustness_intent:
            blocks.append(
                "The binding article contract requires an executable robustness "
                "specification. Return at least one robustness_intent using the "
                "only progressive v1 host-replay shape: axis='missing', "
                "missing_strategy='complete_case', and an explicit non-empty "
                "complete_case_variables roster selected from the sealed "
                "analysis variables. Do not use timing or functional-form ids "
                "as a substitute for this foundation intent."
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _materialization_prompt(
        *,
        context: ResearchContext,
        outline: ProgressivePlanOutline,
        outline_step: ProgressiveOutlineStep,
        outline_step_sha256: str,
        variables: Sequence[str],
        action_rows: Sequence[Mapping[str, Any]],
        allowed_literature_citation_keys: Sequence[str],
        know_how_context: str,
        planning_contract_context: str,
        prefix_summary: Sequence[Mapping[str, Any]],
        available_product_refs: Sequence[tuple[str, str]],
        compiler_observation: Mapping[str, Any] | None = None,
        prior_literature_bindings: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        sealed_citation_keys = set(allowed_literature_citation_keys)
        method_source_scope = []
        for citation_key in allowed_literature_citation_keys:
            cards = tuple(
                card
                for card in method_cards_for_layers()
                if card.source_key == citation_key
                and card.source_key in sealed_citation_keys
            )
            if not cards:
                continue
            method_source_scope.append(
                {
                    "citation_key": citation_key,
                    "allowed_design_elements": sorted(
                        {element for card in cards for element in card.design_elements}
                    ),
                    "method_card_ids": sorted(card.id for card in cards),
                }
            )
        blocks = [
            "PROGRESSIVE CURRENT-STEP MATERIALIZATION AUTHORITY",
            "Selected analysis family:\n" + outline.analysis_type,
            progressive_module_selection_contract(outline.analysis_type, outline_step),
            "High-level cohort objective:\n" + outline.cohort_objective,
            "Current outline step and host digest:\n"
            + json.dumps(
                {
                    "outline_step": outline_step.model_dump(mode="json"),
                    "outline_step_sha256": outline_step_sha256,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "Immutable materialized prefix summary (not editable):\n"
            + json.dumps(
                list(prefix_summary),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "Host product registry visible to this materialization. These are "
            "planning edges only; runtime consumption still requires verified "
            "executed evidence/capsule authority:\n"
            + json.dumps(
                [
                    {"producer_step_id": producer, "product_id": product}
                    for producer, product in available_product_refs
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "Retrieved scientific action/method cards for the selected family:\n"
            + json.dumps(
                list(action_rows),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "Sealed literature citation keys:\n"
            + json.dumps(
                list(allowed_literature_citation_keys),
                ensure_ascii=False,
            ),
            "Curated method-source binding scope (binding): for every citation "
            "listed below, each design_elements value must be a non-empty "
            "subset of allowed_design_elements. Never add a plausible-sounding "
            "element outside this exact source authority. Sealed citations not "
            "listed here are topic or direct-comparator sources and remain "
            "subject to the normal evidence review. Use one binding per "
            "citation; a source serving several purposes must list all those "
            "design_elements in that single binding.\n"
            + json.dumps(
                method_source_scope,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "Outbound-safe data authority for this current step:\n"
            + format_outbound_safe_context(context, variable_names=variables),
            _step_materialization_shape_contract(
                outline_step=outline_step,
                outline_step_sha256=outline_step_sha256,
            ),
            "Compiler-owned semantic_role values for this module (use only "
            "these exact strings when outputs is nonempty):\n"
            + json.dumps(
                list(progressive_output_roles_for_module(outline_step.module_id)),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        ]
        if planning_contract_context:
            blocks.append(
                "Run-specific article/task contract (binding):\n"
                + planning_contract_context
            )
        if know_how_context:
            blocks.append("Retrieved protocol know-how (binding):\n" + know_how_context)
        if outline_step.module_id == "custom_analysis" and tier_from_planning_contract(planning_contract_context) == "article":
            article_contract = build_article_analysis_contract(
                context, analysis_type=outline.analysis_type,
            )
            blocks.append(
                "Selected-family article product contract (final-plan coverage; "
                "only materialize this current step's declared objective):\n"
                + json.dumps(
                    [{
                        "role": requirement.role,
                        "typed_products": hinted_typed_products(
                            requirement.role, [requirement.module_id],
                        ),
                        "requires_primary_lineage": (
                            requirement.role in article_contract.planner_owned_result_roles
                        ),
                    } for requirement in article_contract.requirements if requirement.required],
                    ensure_ascii=False, separators=(",", ":"),
                )
                + "\nA protocol artifact or a plausible product name does not "
                "itself declare an article display. Use the listed typed product "
                "for a display this step actually owns. Preserve legitimate "
                "intermediate artifacts and all sealed product dependencies. "
                "A primary-lineage display must consume a typed product of "
                "the primary result or its descendants; depends_on alone does "
                "not establish result lineage. "
                "Do not implement future steps or invent results to fill roles."
            )
        if compiler_observation:
            if (
                compiler_observation.get("path") == "literature_bindings"
                and prior_literature_bindings
            ):
                blocks.append(
                    "Previous model-authored literature bindings for this same "
                    "uncompiled step (repair only the reported defect; a missing "
                    "coverage layer does not revoke other valid uses or caveats):\n"
                    + json.dumps(
                        list(prior_literature_bindings),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            blocks.append(
                "HOST COMPILER OBSERVATION FOR THIS CURRENT STEP:\n"
                + json.dumps(
                    dict(compiler_observation),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            observation_reason = str(
                compiler_observation.get("reason_code") or ""
            ).strip()
            if observation_reason in {
                "progressive_covariate_semantic_role_ineligible",
                "progressive_covariate_time_zero_authority_missing",
            }:
                blocks.append(
                    "Targeted model-term repair: remove the rejected covariate "
                    "from model_terms and raw_inputs. Do not replace it with "
                    "another variable listed under excluded_covariates. Preserve "
                    "the exposure, outcome, and every already-valid term."
                )
            elif observation_reason in {
                "progressive_model_levels_unavailable",
                "progressive_model_continuous_coding_declared_domain",
            }:
                blocks.append(
                    "Targeted model-term repair: use only an exact allowed_codings "
                    "value from the host model-term authority for the rejected "
                    "variable, or omit that optional covariate. Do not guess a "
                    "binary or continuous encoding from its display label."
                )
            elif observation_reason == "progressive_functional_form_method_unsupported":
                blocks.append(
                    "Targeted functional-form repair: set custom_method exactly "
                    "to restricted_cubic_spline_sensitivity. Preserve the "
                    "already-valid parent product, output, sensitivity ids, "
                    "and literature bindings."
                )
            elif observation_reason == "progressive_functional_form_target_missing":
                blocks.append(
                    "Targeted functional-form repair: this sealed outline step "
                    "owns exactly one continuous target. Set functional_form_spec "
                    "to that exact target and set sensitivity_spec_ids to one "
                    "stable identifier using only letters, digits, '.', '_' or "
                    "'-' (for example age_rcs_vs_linear). Do not use a ':' prefix "
                    "and do not add another target to this step. Preserve the "
                    "parent product, output, method, and literature bindings."
                )
        if outline_step.module_id == "cohort_definition":
            provenance = context.cohort.provenance
            blocks.append(
                "Cohort row-identity contract (binding): raw_inputs must contain "
                "exactly one stable row identity from the declared cohort ID "
                "columns. A patient identifier used for patient counts is not a "
                "second row identity. When analysis_unit='icu_stay' and exactly "
                "one stay_id_columns value is available, use that stay identity "
                "and omit all other cohort ID columns from raw_inputs. If the "
                "host compiler observation names an allowed ID roster, satisfy "
                "that exact-one requirement before changing unrelated fields.\n"
                + json.dumps(
                    {
                        "id_columns": context.cohort.id_columns,
                        "analysis_unit": provenance.get("analysis_unit"),
                        "stay_id_columns": provenance.get("stay_id_columns", []),
                        "patient_id_columns": provenance.get("patient_id_columns", []),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        if outline_step.module_id == "visualization":
            action_by_id = {
                str(row.get("action_id")): row
                for row in action_rows
                if row.get("action_id")
            }
            direct_contracts = []
            for prior in prefix_summary:
                if prior.get("step_id") not in outline_step.depends_on:
                    continue
                action_row = action_by_id.get(
                    str(prior.get("scientific_action_id") or "")
                )
                runtime_contract = (
                    action_row.get("runtime_contract")
                    if isinstance(action_row, Mapping)
                    else None
                )
                if isinstance(runtime_contract, Mapping) and runtime_contract.get(
                    "standard_executor"
                ):
                    direct_contracts.append(
                        {
                            "producer_step_id": prior.get("step_id"),
                            "runtime_contract": runtime_contract,
                        }
                    )
            executors = {
                str(item["runtime_contract"].get("standard_executor") or "")
                for item in direct_contracts
            }
            exact_profile = [
                {
                    "producer_step_id": item["producer_step_id"],
                    "product_id": output.get("product_id"),
                }
                for item in direct_contracts
                for output in item["runtime_contract"].get("outputs", [])
                if isinstance(output, Mapping) and output.get("product_id")
            ]
            blocks.append(
                "Rendering-only source contract: set raw_inputs=[] and do not "
                "bind artifact:analysis_cohort or any raw cohort column. Select "
                "at most four direct table:/statistic: product_inputs. Every "
                "selected parent must contribute reader-visible values to this "
                "figure and must retain its own independently traceable "
                "source-data projection; move other article roles to separate "
                "rendering steps instead of binding unused context."
                " A robustness_matrix display uses a specification grid; a "
                "common forest axis requires verified shared estimand, contrast "
                "and unit. Functional-form comparison products contain model "
                "diagnostics (nonlinearity test and information criteria), not "
                "effect estimates: keep those products in the report as a "
                "diagnostic table, outside the robustness_matrix figure. Never "
                "turn their P values or information criteria into effect sizes."
            )
            if (
                len(executors) == 1
                and "" not in executors
                and 1 <= len(exact_profile) <= 4
            ):
                blocks.append(
                    "Host-renderable direct-result profile (binding): set "
                    "product_inputs to exactly these producer/product pairs in "
                    "this order so the deterministic composite renderer can own "
                    "the step:\n"
                    + json.dumps(
                        exact_profile,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
        if outline_step.module_id == "adjusted_association":
            reserved_coordinates = tuple(
                name
                for name in materialized_input_column_authority(
                    context
                ).reserved_navigation_coordinates
                if name in set(variables)
            )
            blocks.append(
                "Adjusted-model term contract: declare the outcome only in the "
                "outcome field. model_terms must contain exactly one exposure "
                "matching primary_exposure plus prespecified covariates; never "
                "include the outcome as a model term or covariate. A "
                "covariate must not have an owner-declared role of id, time, "
                "index, meta, or outcome; never include any outcome-role "
                "variable (including a different endpoint) as a baseline "
                "adjustment term. Variables with owner-declared vital, lab, "
                "intervention, ordinal-score, or composite-score roles also "
                "require exact user-reviewed at-or-before-time-zero authority; "
                "catalog availability alone is not baseline authority."
            )
            blocks.append(
                "Host model-term planning authority (binding): model_terms may "
                "select covariates only from eligible_covariates and must use "
                "one exact allowed_codings value. Variables under "
                "excluded_covariates must not appear in model_terms. Under exact "
                "selection include every bound covariate in order. Only "
                "planner_selectable permits choosing a subset.\n"
                + json.dumps(
                    adjusted_model_term_planning_authority(context, variables),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            if reserved_coordinates:
                blocks.append(
                    "Host-reserved navigation coordinates are not statistical "
                    "model fields and must not appear as primary_exposure, "
                    "outcome, or model_terms: "
                    + json.dumps(
                        list(reserved_coordinates),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
        if outline_step.module_id in PROGRESSIVE_HOST_COMPILED_OUTPUTS:
            blocks.append(
                "Host-compiled output contract: keep outputs=[] because this "
                "registered module has an exact host-owned product roster. Do "
                "not add aliases, diagnostics, or other result products here. "
                "A genuinely separate result requires its own outline step "
                "and typed product owner."
            )
        if outline_step.module_id == "cohort_definition":
            blocks.append(
                "Cohort-definition detail contract: raw_inputs must contain "
                "exactly the one stable row identity selected under the binding "
                "cohort row-identity contract above. Keep product_inputs=[], "
                "outputs=[], and every module-specific field null or empty. "
                "The host owns canonical cohort products."
            )
        if outline_step.module_id == "measurement_audit":
            blocks.append(
                "Measurement-audit detail contract: outputs must contain at "
                "least one table: product, and each semantic_role must be one "
                "exact compiler-owned value listed above. Use a unique role per "
                "output. Keep Table 1, association, contrast, denominator, and "
                "sensitivity-only fields null or empty."
            )
        if outline_step.module_id == "robustness_replay":
            blocks.append(
                "Robustness-replay detail contract: keep outputs=[] for the "
                "canonical robustness matrix and summary because the host "
                "already owns both products. Put the prespecified replay "
                "choices in sensitivity_spec_ids and bind only required prior "
                "products in product_inputs. Do not rename or alias the "
                "host-owned robustness_matrix or robustness_summary roles."
            )
        if outline_step.module_id == "table_one":
            blocks.append(
                "Table 1 detail contract: set table_one_group_by to one selected "
                "closed-domain variable that represents the study's primary "
                "scientific comparison. Prefer the primary exposure; otherwise "
                "the target outcome may define a prespecified outcome-stratified "
                "description. Do not choose a demographic merely because it is "
                "available and closed-domain. Set table_one_mode to exactly "
                "independent_inference or descriptive_smd_only; provide at "
                "least one table_one_variables item using the exact nested "
                "shape above; include the group and summarized variables in "
                "raw_inputs. Never summarize or group by owner-declared "
                "identity/index coordinates. Keep outputs=[] because the host owns the canonical "
                "Table 1 product."
            )
        if outline_step.module_id == "absolute_risk_context":
            blocks.append(
                "Absolute-risk context contract: set primary_exposure and "
                "outcome to exact available variable names and include both "
                "in raw_inputs. Keep outputs=[] because the host owns "
                "table:absolute_risk_context. This module describes exposure "
                "and observed outcome risk in an explicitly chosen population: "
                "set population_scope=analysis_cohort for the broader eligible "
                "cohort, or primary_model for the preceding primary model's "
                "exact eligibility and complete-case population. The host binds "
                "that primary result dependency; prose alone does not select "
                "a population. If the outline declares population_scope, copy "
                "it and population_scope_change_reason exactly; the whole-plan "
                "stage already selected this population. Match the objective and interpretation to this "
                "choice. Preserve source-bound plan_population_requirements in the context. "
                "Only an intentional scientific scope amendment may depart from them; "
                "then provide population_scope_change_reason explaining the requested "
                "change for fresh complete-plan review. Cosmetic revisions do not "
                "justify changing populations. Otherwise leave that field null. "
                "A broader-cohort table must not be described as the "
                "primary-model population. This does not select a fitted primary "
                "effect. Keep contrast indexes, denominator/missingness policy "
                "fields, model terms, Table 1 fields, custom_method, and "
                "sensitivity_spec_ids null or empty."
            )
        if outline_step.scientific_action_id == DESCRIPTIVE_SUMMARY_ACTION:
            blocks.append(
                "Ungrouped summary detail: bind the measured variables in raw_inputs "
                "and the preceding artifact:analysis_cohort in product_inputs. "
                "Declare table:cohort_summary for summary statistics and "
                "table:distribution_summary for the empirical distribution, both "
                "with semantic_role=custom. Specify the summary method in "
                "custom_method. Keep primary_exposure, outcome, population_scope, "
                "grouping, model and contrast fields null or empty."
            )
        if outline_step.module_id == "continuous_outcome_summary":
            blocks.append(
                "Continuous outcome summary: planned_analysis_role=secondary; set "
                "primary_exposure to the declared categorical grouping and put it plus "
                "all selected numeric continuous outcomes in raw_inputs. Keep outputs=[]; "
                "the host owns table:continuous_outcome_summary. No binary outcome, "
                "baseline descriptor, adjustment model or inferential comparison belongs "
                "in this step. Leave outcome, outcome_type, binary level indexes, "
                "confidence and missingness policies null; model_terms and sensitivity_spec_ids empty."
            )
        if outline_step.module_id == "exposure_outcome_distribution":
            blocks.append(
                "Distribution detail contract: set primary_exposure, outcome, "
                "event_level_index, reference_exposure_level_index, "
                "comparison_exposure_level_index, denominator_policy, "
                "missing_exposure_policy, missing_outcome_policy, and a "
                "confidence_level between 0 and 1. Use only host-published "
                "zero-based opaque level indices. Include both variables in "
                "raw_inputs and keep outputs=[] because the host owns the "
                "canonical distribution product. Copy policy values as exact "
                "closed literals: denominator_policy is exactly "
                "all_declared_rows or observed_outcome_rows; "
                "missing_exposure_policy is exactly fail_closed or "
                "exclude_from_denominator; missing_outcome_policy is exactly "
                "fail_closed, exclude_from_denominator, or "
                "structural_absence_is_non_event. Set custom_method=null, "
                "Table 1 fields null/empty, model_terms=[], "
                "primary_contrast_level_index=null, and "
                "sensitivity_spec_ids=[]. Do not paraphrase a literal and do "
                "not use an empty string where null is required."
            )
        if outline_step.module_id == "custom_analysis":
            current_action = next(
                (
                    row
                    for row in action_rows
                    if row.get("action_id") == outline_step.scientific_action_id
                ),
                None,
            )
            if current_action and current_action.get("runtime_contract"):
                blocks.append(
                    "Host-owned scientific-action contract (binding): copy its "
                    "outputs exactly, bind exactly its required_product_inputs "
                    "from preceding depended-on producers, describe the exact "
                    "execution_parameters and their interpretation limits, and do not substitute "
                    "artifact products or contextual tables:\n"
                    + json.dumps(
                        current_action["runtime_contract"],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            blocks.append(_custom_analysis_step_shape(outline_step))
            if outline_step.planned_analysis_role == "sensitivity" and (
                "functional_form" in outline_step.step_id.casefold()
                # The spline action states a nonlinear-versus-linear check
                # whatever the step is called.
                or outline_step.scientific_action_id == "association.rcs_spline"
            ):
                blocks.append(
                    "Functional-form sensitivity method contract (binding): "
                    "set custom_method exactly to "
                    "restricted_cubic_spline_sensitivity. This exact typed "
                    "method is required for executable nonlinear-versus-linear "
                    "comparison authority; do not use a generic label such as "
                    "continuous_functional_form_check. Set functional_form_spec "
                    "to the exact continuous model term being checked and the "
                    "prespecified three knot quantiles. A covariate check is not "
                    "an exposure check; never derive the target from a step id."
                )
            blocks.append(
                "Custom-analysis output contract: a generic custom result uses "
                "a runtime-materializable typed product id, "
                "semantic_role='custom', and sensitivity_spec_ids=[]. Keep a "
                "secondary custom step in this generic shape. A "
                "scientific sensitivity uses exactly one table output with "
                "semantic_role='scientific_sensitivity' and a non-empty unique "
                "sensitivity_spec_ids roster, and is valid only when the outline "
                "role is sensitivity. Do not mix these two shapes."
            )
        blocks.append(
            "Return one ProgressiveStepMaterialization only. Copy every "
            "outline-owned coordinate exactly. Return foundation=null; the host "
            "already sealed it. Bind every sealed literature citation exactly "
            "once with a card-supported design application. Do not return or "
            "rewrite any prefix or future step."
        )
        return "\n\n".join(blocks)

    def _compile_and_accept(
        self,
        skeleton: ProgressivePlanSkeleton,
        *,
        agent_context: ResearchContext,
        article_context: ResearchContext,
        allowed_literature_citation_keys: Sequence[str],
        direct_comparator_literature_keys: Sequence[str],
        allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None,
        enforce_article_contract: bool,
        adjustment_proposal: Any = None,
        execution_tier: str = "article",
    ) -> tuple[AnalysisPlan, ProgressivePlanCompileReceipt]:
        from ..execution.owner_declaration import resolve_standard_executor
        from ..planning.requirement_coverage import bind_requested_host_delivery

        reporting_source_keys = _article_reporting_source_keys(
            article_context=article_context,
            analysis_type=skeleton.analysis_type,
            enforce_article_contract=enforce_article_contract,
        )
        plan, receipt = compile_progressive_plan(
            skeleton=skeleton,
            context=agent_context,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            allowed_know_how_decisions=allowed_know_how_decisions,
            host_reporting_method_source_keys=reporting_source_keys,
            adjustment_proposal=adjustment_proposal,
            required_visualization_step=_requires_visualization_step(article_context),
            resolve_executor=resolve_standard_executor,
        )
        plan = bind_plan_tier(plan, execution_tier)
        if self.scientific_authorities is not None:
            self.scientific_authorities.check_planner_plan(plan, agent_context)
        _accept_compiled_plan(
            plan=plan,
            agent_context=agent_context,
            article_context=article_context,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            allowed_know_how_decisions=allowed_know_how_decisions,
            enforce_article_contract=enforce_article_contract,
            llm=self.llm,
        )
        plan = bind_requested_host_delivery(plan)
        return plan, receipt.model_copy(update={"analysis_plan_sha256": canonical_sha256(plan.model_dump(mode="json"))})

    def _accept_materialized_plan(
        self, prefix_state: ProgressivePrefixState, *,
        context: ResearchContext, article_context: ResearchContext,
        outline: ProgressivePlanOutline,
        foundation_materialization: ProgressiveFoundationMaterialization,
        allowed_literature_citation_keys: Sequence[str],
        direct_comparator_literature_keys: Sequence[str],
        allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None,
        enforce_article_contract: bool, planning_contract_context: str,
        progress_callback: Optional[Callable[[Any], None]],
        checkpoint_emitter: ProgressivePlannerCheckpointEmitter, resumed: bool,
        adjustment_proposal: Any = None,
    ) -> tuple[AnalysisPlan, ProgressivePlanCompileReceipt, ProgressivePlanSkeleton]:
        """Recheck a plan; repair rejected labels or a bounded unaccepted suffix."""
        foundation = foundation_materialization.foundation
        selected_action_ids, selected_action_rows = _action_catalog((outline.analysis_type,))
        reporting_source_keys = _article_reporting_source_keys(
            article_context=article_context, analysis_type=outline.analysis_type,
            enforce_article_contract=enforce_article_contract,
        )
        revision_base = self._attempt.prompt_metrics["compile_revision_count"]

        def foundation_repaired(item: ProgressiveFoundationMaterialization) -> None:
            nonlocal foundation, foundation_materialization
            foundation_materialization, foundation = item, item.foundation
            self._attempt.foundation = item
            checkpoint_emitter.emit(
                stage="step", outline=outline, foundation=item,
                materializations=prefix_state.materializations, prompt_metrics=self._attempt.prompt_metrics,
            )

        for final_revision in range(automatic_retry_limit(_MAX_COMPILE_REVISIONS) + 1):
            try:
                plan, receipt = run_with_foundation_label_repair(
                    lambda current: self._compile_and_accept(
                        assemble_progressive_skeleton(outline=outline, foundation=current, steps=prefix_state.steps),
                        execution_tier=tier_from_planning_contract(planning_contract_context),
                        agent_context=context,
                        article_context=article_context,
                        allowed_literature_citation_keys=allowed_literature_citation_keys,
                        direct_comparator_literature_keys=direct_comparator_literature_keys,
                        allowed_know_how_decisions=allowed_know_how_decisions,
                        enforce_article_contract=enforce_article_contract,
                        adjustment_proposal=adjustment_proposal,
                    ),
                    self.llm, materialization=foundation_materialization, context=context,
                    analysis_type=outline.analysis_type, retained=prefix_state.materializations,
                    prompt_metrics=self._attempt.prompt_metrics, revision_base=revision_base,
                    revision_limit=automatic_retry_limit(_MAX_COMPILE_REVISIONS) - final_revision,
                    progress_callback=progress_callback, resumed=resumed, on_repaired=foundation_repaired,
                )
            except ProgressivePlanCompileError as exc:
                self._attempt.record_final_rejection(exc)
                start = final_acceptance_repair_start(exc, outline)
                if (
                    start is None or final_revision + (self._attempt.prompt_metrics["compile_revision_count"] - revision_base)
                    >= automatic_retry_limit(_MAX_COMPILE_REVISIONS)
                    or len(self._attempt.prompt_metrics.get("final_acceptance_repairs", []))
                    >= automatic_retry_limit(_MAX_COMPILE_REVISIONS)
                ):
                    raise
                previous_suffix = {
                    m.step.step_id: m for m in prefix_state.materializations[start:]
                }
                retained = prefix_state.materializations[:start]
                prefix_state = ProgressivePrefixState()
                for materialization in retained:
                    prefix_state = compile_progressive_prefix(
                        prefix_state, materialization, outline=outline,
                        foundation=foundation, context=context,
                        allowed_literature_citation_keys=allowed_literature_citation_keys,
                        allowed_know_how_decisions=allowed_know_how_decisions,
                        reporting_method_source_keys=reporting_source_keys,
                    )
                self._attempt.materializations = list(retained)
                # Historical call/schema counters remain append-only. Resume
                # must bind the revised active prefix to its own request schemas.
                metrics = self._attempt.prompt_metrics
                metrics["active_step_materialization_schema_sha256"] = list(
                    metrics.get("active_step_materialization_schema_sha256",
                                metrics["step_materialization_schema_sha256"])
                )[:start]
                self._attempt.prompt_metrics["suffix_revision_count"] += 1
                self._attempt.prompt_metrics.setdefault("final_acceptance_repairs", []).append({
                    **exc.easyicu_safe_diagnostic,
                    "findings": (
                        exc.details.get("findings", [])
                        if exc.reason_code == "progressive_article_required_roles_missing" else []
                    ),
                    "repair_localization": (
                        (exc.details.get("findings") or [{}])[0].get("repair_localization")
                        or (
                            "unlocated_full_materialization"
                            if exc.reason_code == "progressive_article_required_roles_missing"
                            else "validator_step_coordinate"
                        )
                    ),
                    "retained_step_count": start,
                    "retained_materializations_sha256": canonical_sha256(
                        [m.model_dump(mode="json") for m in retained]
                    ),
                })
                suffix_revision_base = self._attempt.prompt_metrics["compile_revision_count"]
                prefix_state = self._materialize_remaining_steps(
                    prefix_state, context=context, outline=outline,
                    foundation_materialization=foundation_materialization,
                    scientific_action_ids=selected_action_ids,
                    action_rows=selected_action_rows,
                    allowed_literature_citation_keys=allowed_literature_citation_keys,
                    allowed_know_how_decisions=allowed_know_how_decisions,
                    reporting_method_source_keys=reporting_source_keys,
                    planning_contract_context=planning_contract_context,
                    progress_callback=progress_callback,
                    checkpoint_emitter=checkpoint_emitter,
                    resumed=resumed,
                    acceptance_observation=exc.details,
                    previous_suffix=previous_suffix,
                )
                revision_base += self._attempt.prompt_metrics["compile_revision_count"] - suffix_revision_base
                foundation_materialization = self._attempt.foundation or foundation_materialization
                foundation = foundation_materialization.foundation
                continue
            break
        skeleton = assemble_progressive_skeleton(outline=outline, foundation=foundation, steps=prefix_state.steps)
        return plan, receipt, skeleton

    def _materialize_remaining_steps(
        self,
        prefix_state: ProgressivePrefixState,
        *,
        context: ResearchContext,
        outline: ProgressivePlanOutline,
        foundation_materialization: ProgressiveFoundationMaterialization,
        scientific_action_ids: Sequence[str],
        action_rows: Sequence[Mapping[str, Any]],
        allowed_literature_citation_keys: Sequence[str],
        allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None,
        reporting_method_source_keys: Sequence[str],
        planning_contract_context: str,
        progress_callback: Optional[Callable[[Any], None]],
        checkpoint_emitter: ProgressivePlannerCheckpointEmitter,
        resumed: bool,
        acceptance_observation: Mapping[str, Any] | None = None,
        previous_suffix: Mapping[str, ProgressiveStepMaterialization] | None = None,
        host_materializations: Mapping[str, ProgressiveStepMaterialization] | None = None,
    ) -> ProgressivePrefixState:
        """Materialize and locally repair only the uncompiled suffix."""

        foundation = foundation_materialization.foundation
        required_outline_layers = set(required_method_layers_for_context(context))
        method_layer_deadlines = _outline_method_layer_deadlines(
            outline,
            sorted(required_outline_layers),
        )
        for step_index in range(len(prefix_state.steps), len(outline.steps)):
            outline_step = outline.steps[step_index]
            step_repair = StepCompileRepair(self._attempt.prompt_metrics, revision_limit=automatic_retry_limit(_MAX_COMPILE_REVISIONS), resumed=resumed)

            def compile_candidate(materialization: ProgressiveStepMaterialization) -> ProgressivePrefixState:
                return run_with_foundation_label_repair(
                    lambda current: compile_progressive_prefix(
                        prefix_state, materialization, outline=outline, foundation=current, context=context,
                        allowed_literature_citation_keys=allowed_literature_citation_keys,
                        allowed_know_how_decisions=allowed_know_how_decisions,
                        reporting_method_source_keys=reporting_method_source_keys,
                    ),
                    self.llm, materialization=foundation_materialization, context=context,
                    analysis_type=outline.analysis_type, retained=prefix_state.materializations,
                    prompt_metrics=self._attempt.prompt_metrics, revision_base=step_repair.base,
                    revision_limit=automatic_retry_limit(_MAX_COMPILE_REVISIONS),
                    progress_callback=progress_callback, resumed=resumed, on_repaired=foundation_repaired,
                )

            def foundation_repaired(item: ProgressiveFoundationMaterialization) -> None:
                nonlocal foundation, foundation_materialization
                foundation_materialization, foundation = item, item.foundation
                self._attempt.foundation = item

            step_planning_contract_context, step_revision_projection = (
                project_plan_revision_prompt(
                    planning_contract_context,
                    stage="step",
                    step_id=outline_step.step_id,
                )
            )
            if step_revision_projection:
                self._attempt.prompt_metrics.setdefault(
                    "step_plan_revision_projection", []
                ).append(
                    {
                        "step_id": outline_step.step_id,
                        "receipts": step_revision_projection,
                    }
                )
            visible_product_refs = product_refs_for_materialization_coordinate(
                outline_step,
                prefix_state.available_product_refs,
            )
            step_variables = tuple(outline_step.variable_names)
            step_citations = tuple(outline_step.literature_citation_keys)
            outline_step_sha256 = canonical_sha256(outline_step.model_dump(mode="json"))
            step_schema = None
            if llm_supports_strict_json_schema(self.llm):
                step_schema = progressive_step_materialization_request(
                    outline_step=outline_step,
                    outline_step_sha256=outline_step_sha256,
                    variable_names=step_variables,
                    executable_variable_names=(
                        _executable_analysis_variable_roster(
                            context,
                            step_variables,
                        )
                    ),
                    scientific_action_ids=scientific_action_ids,
                    allowed_literature_citation_keys=step_citations,
                    available_product_refs=visible_product_refs,
                )
            compiler_observation: Mapping[str, Any] | None = (
                {
                    **acceptance_observation,
                    "repair_scope": "unaccepted_suffix",
                    "current_step_id": outline_step.step_id,
                    "previous_materialization": (
                        previous_suffix[outline_step.step_id].model_dump(mode="json")
                        if previous_suffix and outline_step.step_id in previous_suffix
                        else None
                    ),
                    "preservation_contract": (
                        "Repair the reported final-plan contract in this current "
                        "step only, using the preceding valid product references. "
                        "Preserve its scientific requirements and all sealed "
                        "outline/foundation coordinates; do not invent results "
                        "or remove requirements to satisfy a missing role."
                    ),
                }
                if acceptance_observation is not None else None
            )
            self._attempt.compile_failure_attempts = []
            host_materialization = (host_materializations or {}).get(outline_step.step_id) or (
                None
                if llm_is_mockish(self.llm)
                else host_materialize_progressive_step(
                    context=context,
                    outline=outline,
                    outline_step=outline_step,
                    foundation=foundation,
                    available_product_refs=visible_product_refs,
                )
            )
            if host_materialization is not None:
                try:
                    candidate_state = compile_candidate(host_materialization)
                    if step_index == len(outline.steps) - 1:
                        assert candidate_state.plan is not None
                        missing_method_layers = missing_required_method_layers(
                            candidate_state.plan,
                            allowed_literature_citation_keys,
                            context=context,
                        )
                        if missing_method_layers:
                            raise ProgressivePlanCompileError(
                                "progressive_final_method_layer_unbound",
                                "host materialization left required method layers unbound",
                                step_id=outline_step.step_id,
                                step_index=step_index,
                                path="literature_bindings",
                            )
                except ProgressivePlanCompileError as exc:
                    if foundation_label_repair_keys(exc):
                        raise
                    # A single-attempt job cannot replace a rejected host step
                    # with another automatically generated candidate.
                    if automatic_retry_limit(1) == 0:
                        raise
                    # Template candidates enter the same bounded current-step
                    # lane as a rejected Planner answer, with its typed finding.
                    if host_materializations is not None:
                        compiler_observation = step_repair.reject(exc, host_materialization)
                        if compiler_observation is None:
                            raise
                    # Other host projections retain the usual Planner fallback.
                else:
                    prefix_state = candidate_state
                    self._attempt.materializations = list(prefix_state.materializations)
                    self._attempt.prompt_metrics[
                        "step_materialization_payload_bytes"
                    ].append(0)
                    self._attempt.prompt_metrics[
                        "step_materialization_schema_sha256"
                    ].append(None)
                    if "active_step_materialization_schema_sha256" in self._attempt.prompt_metrics:
                        self._attempt.prompt_metrics["active_step_materialization_schema_sha256"].append(None)
                    self._attempt.prompt_metrics.setdefault(
                        "host_step_materialization_count", 0
                    )
                    self._attempt.prompt_metrics["host_step_materialization_count"] += 1
                    if resumed:
                        self._attempt.prompt_metrics.setdefault(
                            "current_run_host_step_materialization_count", 0
                        )
                        self._attempt.prompt_metrics[
                            "current_run_host_step_materialization_count"
                        ] += 1
                    checkpoint_emitter.emit(
                        stage="step",
                        outline=outline,
                        foundation=foundation_materialization,
                        materializations=self._attempt.materializations,
                        prompt_metrics=self._attempt.prompt_metrics,
                    )
                    continue
            for revision in range(automatic_retry_limit(_MAX_COMPILE_REVISIONS) + 1):
                prior_materialization = (
                    self._attempt.compile_failure_attempts[-1].materialization
                    if self._attempt.compile_failure_attempts
                    else None
                )
                prior_literature_bindings = [
                    item.model_dump(mode="json")
                    for item in prior_materialization.step.literature_bindings
                ] if prior_materialization is not None else []

                def render_step_request(observation):
                    prompt = self._materialization_prompt(
                        context=context,
                        outline=outline,
                        outline_step=outline_step,
                        outline_step_sha256=outline_step_sha256,
                        variables=step_variables,
                        action_rows=action_rows,
                        allowed_literature_citation_keys=step_citations,
                        know_how_context="",
                        planning_contract_context=step_planning_contract_context,
                        prefix_summary=prefix_state.prompt_summary,
                        available_product_refs=visible_product_refs,
                        compiler_observation=observation,
                        prior_literature_bindings=prior_literature_bindings,
                    )
                    return [LLMMessage(role="system", content=_GUIDE), LLMMessage(role="user", content=prompt)]

                step_messages = render_step_request(compiler_observation)
                step_payload_bytes = prompt_request_bytes(step_messages, step_schema)
                byte_limit = planner_prompt_byte_limit(self.llm)
                if (
                    step_payload_bytes > byte_limit
                    and compiler_observation and "previous_materialization" in compiler_observation
                ):
                    step_messages = render_step_request({
                        key: value for key, value in compiler_observation.items() if key != "previous_materialization"
                    })
                    step_payload_bytes = prompt_request_bytes(step_messages, step_schema)
                if step_payload_bytes > byte_limit:
                    if compiler_observation:
                        cause = PromptTransportBudgetError(
                            consumer="planner_plan_generation", role="planner",
                            actual_bytes=step_payload_bytes, limit_tokens=estimate_prompt_tokens(byte_limit),
                            message_chars=sum(len(message.content) for message in step_messages),
                        )
                        failure = PlanningRepairPromptBudgetError(cause, attempt=revision + 1)
                        step_repair.finish("rejected")
                        raise failure from cause
                    raise ProgressivePlanCompileError(
                        "progressive_step_prompt_budget_exceeded",
                        f"current-step request uses {step_payload_bytes} bytes; "
                        f"limit={byte_limit}",
                        step_id=outline_step.step_id,
                        step_index=step_index,
                        path="planner_request",
                    )
                self._attempt.prompt_metrics[
                    "step_materialization_attempt_payload_bytes"
                ].append(step_payload_bytes)
                self._attempt.prompt_metrics[
                    "step_materialization_attempt_schema_sha256"
                ].append(step_schema.authority_sha256 if step_schema else None)
                if resumed:
                    self._attempt.prompt_metrics[
                        "current_run_step_materialization_attempt_payload_bytes"
                    ].append(step_payload_bytes)
                    self._attempt.prompt_metrics[
                        "current_run_step_materialization_attempt_schema_sha256"
                    ].append(step_schema.authority_sha256 if step_schema else None)
                try:
                    materialization = call_llm_with_structured_retry(
                        self.llm,
                        step_messages,
                        parser=lambda raw: _parse_step_materialization(
                            raw,
                            outline_step=outline_step,
                            outline_step_sha256=outline_step_sha256,
                        ),
                        role="progressive_planner_step_materialization",
                        max_retries=automatic_retry_limit(_MAX_STEP_PARSE_RETRIES),
                        max_tokens=_MAX_STEP_OUTPUT_TOKENS,
                        temperature=0.2,
                        include_failed_response_on_retry=False,
                        progress_callback=progress_callback,
                        structured_output=step_schema,
                        repair_prompt_byte_limit=byte_limit,
                        repair_attempt=revision + 1 if compiler_observation else None,
                        format_reminder=_step_materialization_shape_contract(
                            outline_step=outline_step,
                            outline_step_sha256=outline_step_sha256,
                        )
                        + "\nReturn exactly one current-step materialization; never "
                        "return other steps or flatten step fields into the root.",
                    )
                except PlanningRepairPromptBudgetError:
                    step_repair.finish("rejected")
                    raise
                except StructuredResponseFailure as exc:
                    step_repair.finish("rejected")
                    failure = binding_repair_response_failure(
                        compiler_observation, step_id=outline_step.step_id, step_index=step_index,
                    )
                    if failure is None:
                        raise
                    raise failure from exc
                materialization = normalize_progressive_cohort_identity(
                    materialization,
                    context=context,
                )
                materialization = normalize_progressive_action_contract(
                    materialization,
                    context=context,
                    outline_step=outline_step,
                    available_product_refs=visible_product_refs,
                )
                self.capture_efficiency_metrics()
                try:
                    materialization = _preserve_non_targeted_coordinates_across_literature_repair(
                        current=materialization,
                        previous=prior_materialization,
                        compiler_observation=compiler_observation,
                    )
                    materialization = _preserve_literature_roster_across_targeted_repair(
                        current=materialization,
                        previous=prior_materialization,
                        outline_step=outline_step,
                    )
                    _validate_progressive_method_binding_scope(
                        materialization,
                        step_index=step_index,
                    )
                    validate_progressive_materialization_coordinate(
                        materialization,
                        outline_step=outline_step,
                        outline_step_sha256=outline_step_sha256,
                        step_index=step_index,
                    )
                    candidate_state = compile_candidate(materialization)
                    deadline_layers = sorted(
                        layer
                        for layer, deadline in method_layer_deadlines.items()
                        if deadline == step_index
                    )
                    missing_deadline_layers = sorted(
                        set(deadline_layers)
                        - _bound_method_layers(candidate_state.materializations)
                    )
                    if missing_deadline_layers:
                        raise ProgressivePlanCompileError(
                            "progressive_step_required_method_layer_unbound",
                            "the current step is the last outline-sealed owner "
                            "capable of binding required method layer(s): "
                            + ", ".join(missing_deadline_layers),
                            step_id=outline_step.step_id,
                            step_index=step_index,
                            path="literature_bindings",
                            findings=[
                                {
                                    "missing_method_layers": missing_deadline_layers,
                                    "repair_scope": "current_step_only",
                                    "sealed_citation_keys": list(step_citations),
                                }
                            ],
                        )
                    if step_index == len(outline.steps) - 1:
                        assert candidate_state.plan is not None
                        missing_method_layers = missing_required_method_layers(
                            candidate_state.plan,
                            allowed_literature_citation_keys,
                            context=context,
                        )
                        if missing_method_layers:
                            raise ProgressivePlanCompileError(
                                "progressive_final_method_layer_unbound",
                                "the completed plan still lacks typed method-source "
                                "coverage for case-applicable layer(s): "
                                + ", ".join(missing_method_layers),
                                step_id=outline_step.step_id,
                                step_index=step_index,
                                path="literature_bindings",
                                findings=[
                                    {
                                        "missing_method_layers": list(
                                            missing_method_layers
                                        ),
                                        "repair_scope": "current_final_step_only",
                                    }
                                ],
                            )
                except ProgressivePlanCompileError as exc:
                    self._attempt.compile_failure_attempts.append(
                        ProgressiveCompileReplayAttempt(
                            revision=revision,
                            step_schema_authority_sha256=(
                                step_schema.authority_sha256
                                if step_schema is not None
                                else None
                            ),
                            materialization=materialization,
                            materialization_sha256=canonical_sha256(
                                materialization.model_dump(mode="json")
                            ),
                            compiler_finding=(
                                ProgressiveCompilerFinding.from_details(exc.details)
                            ),
                        )
                    )
                    unavailable_layers = _missing_method_layers_outside_step_roster(
                        exc,
                        step_citations,
                    )
                    if unavailable_layers:
                        raise ProgressivePlanCompileError(
                            "progressive_step_required_method_layer_roster_unavailable",
                            "the compiler requested method layer(s) that the "
                            "outline-sealed current-step citation roster cannot "
                            "supply: " + ", ".join(unavailable_layers),
                            step_id=outline_step.step_id,
                            step_index=step_index,
                            path="literature_bindings",
                            findings=[
                                {
                                    "missing_method_layers": list(unavailable_layers),
                                    "sealed_citation_keys": list(step_citations),
                                    "repair_scope": "outline_required",
                                }
                            ],
                        ) from exc
                    if exc.step_index is not None and int(exc.step_index) < step_index:
                        raise ProgressivePlanCompileError(
                            "progressive_materialization_invalidated_prefix",
                            "current-step materialization exposed a finding in the "
                            "already compiled prefix",
                            step_id=exc.step_id,
                            step_index=exc.step_index,
                            path=exc.path,
                        ) from exc
                    compiler_observation = step_repair.reject(exc, materialization)
                    if compiler_observation is None:
                        raise
                    continue
                step_repair.finish("resolved")
                prefix_state = candidate_state
                self._attempt.compile_failure_attempts = []
                self._attempt.materializations = list(prefix_state.materializations)
                self._attempt.prompt_metrics[
                    "step_materialization_payload_bytes"
                ].append(step_payload_bytes)
                self._attempt.prompt_metrics[
                    "step_materialization_schema_sha256"
                ].append(step_schema.authority_sha256 if step_schema else None)
                if "active_step_materialization_schema_sha256" in self._attempt.prompt_metrics:
                    self._attempt.prompt_metrics["active_step_materialization_schema_sha256"].append(
                        step_schema.authority_sha256 if step_schema else None
                    )
                self._attempt.prompt_metrics["step_materialization_count"] += 1
                if resumed:
                    self._attempt.prompt_metrics[
                        "current_run_step_materialization_count"
                    ] += 1
                checkpoint_emitter.emit(
                    stage="step",
                    outline=outline,
                    foundation=foundation_materialization,
                    materializations=self._attempt.materializations,
                    prompt_metrics=self._attempt.prompt_metrics,
                )
                break
        return prefix_state

    def _run_family_spec_output(
        self,
        context: ResearchContext,
        *,
        article_context: ResearchContext,
        analysis_types: Sequence[str],
        variables: Sequence[str],
        allowed_citations: Sequence[str],
        direct_keys: Sequence[str],
        design_cards: Sequence[LiteratureDesignEvidenceCard],
        comparison_keys: Sequence[str],
        allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None,
        know_how_context: str,
        planning_contract_context: str,
        enforce_article_contract: bool,
        required_primary_cohort_selection_mode: str | None,
        required_custom_products: Sequence[str],
        required_visualization_step: bool,
        available_ordered_trend: tuple[str, str, str] | None,
        closed_domain_variables: Sequence[str],
        ordered_domain_variables: Sequence[str],
        continuous_domain_variables: Sequence[str],
        required_exact_covariates: Sequence[str],
        required_functional_form_targets: Sequence[str],
        checkpoint_authorities: Any,
        checkpoint_emitter: ProgressivePlannerCheckpointEmitter,
        progress_callback: Optional[Callable[[Any], None]],
        outline_retry_journal: Mapping[str, Any] | None,
    ) -> AnalysisPlan:
        """Supply outline authority and acceptance to the family-spec owner."""

        from ..planning.family_spec import BASELINE_ASSOCIATION_FAMILY_ID, family_template_id_for_context

        if tier_from_planning_contract(planning_contract_context) == "first_result" or family_template_id_for_context(context, analysis_types=analysis_types) == BASELINE_ASSOCIATION_FAMILY_ID:
            # The minimal family promises no additional functional-form steps.
            # Progressive v2 and other templates keep their existing obligations.
            required_functional_form_targets = ()
        context_required_method_layers = required_method_layers_for_context(context)

        def bind_outline(outline: ProgressivePlanOutline) -> ProgressivePlanOutline:
            outline = _bind_runtime_action_dependencies(outline)
            outline = _bind_direct_comparator_source(
                outline, direct_comparator_literature_keys=direct_keys,
            )
            return _bind_required_outline_method_sources(
                outline,
                allowed_literature_citation_keys=allowed_citations,
                context_required_method_layers=context_required_method_layers,
                continuous_domain_variables=continuous_domain_variables,
            )

        def validate_outline(outline: ProgressivePlanOutline, question_anchors: Sequence[str] | None) -> None:
            self._validate_outline_authority(
                outline,
                question_anchors=question_anchors,
                execution_tier=tier_from_planning_contract(planning_contract_context),
                analysis_types=analysis_types,
                variable_names=variables,
                allowed_literature_citation_keys=allowed_citations,
                required_custom_products=required_custom_products,
                required_visualization_step=required_visualization_step,
                available_ordered_trend=available_ordered_trend,
                closed_domain_variables=closed_domain_variables,
                ordered_domain_variables=ordered_domain_variables,
                continuous_domain_variables=continuous_domain_variables,
                primary_exposure=context.primary_exposure,
                target_outcome=context.target_outcome,
                required_exact_covariates=required_exact_covariates,
                required_functional_form_targets=required_functional_form_targets,
                context_required_method_layers=context_required_method_layers,
                require_design_selection=True,
                literature_design_evidence_cards=design_cards,
                comparison_literature_keys=comparison_keys,
                direct_comparator_literature_keys=direct_keys,
                article_context=article_context,
            )

        def materialize_and_accept(draft):
            # A family template owns the initial typed declarations. Rejections
            # use the existing step/suffix repair lanes and compiler budget.
            actions, rows = _action_catalog((draft.outline.analysis_type,))
            shared = dict(
                context=context, outline=draft.outline, allowed_literature_citation_keys=allowed_citations,
                allowed_know_how_decisions=allowed_know_how_decisions, resumed=False,
                planning_contract_context=planning_contract_context,
                progress_callback=progress_callback, checkpoint_emitter=checkpoint_emitter,
            )
            prefix = self._materialize_remaining_steps(
                ProgressivePrefixState(), foundation_materialization=draft.foundation,
                scientific_action_ids=actions, action_rows=rows, **shared,
                reporting_method_source_keys=_article_reporting_source_keys(
                    article_context=article_context, analysis_type=draft.outline.analysis_type,
                    enforce_article_contract=enforce_article_contract,
                ),
                host_materializations={item.step.step_id: item for item in draft.materializations},
            )
            return self._accept_materialized_plan(
                prefix, article_context=article_context, direct_comparator_literature_keys=direct_keys,
                foundation_materialization=self._attempt.foundation or draft.foundation,
                enforce_article_contract=enforce_article_contract,
                adjustment_proposal=draft.adjustment_proposal, **shared,
            )

        family_llm = self.llm
        if outline_retry_journal is not None:
            from ..planning.outline_retry_journal import OutlineRetryJournal

            dependency = checkpoint_authorities.resume_dependency_authority_sha256
            if not dependency:
                raise ValueError("metadata family-spec journal requires dependency authority")
            family_llm = OutlineRetryJournal(
                inner=self.llm, task=outline_retry_journal["task"],
                guard_verifier=outline_retry_journal.get("guard_verifier"),
                run_dir=outline_retry_journal["run_dir"],
                request_sha256=dependency, dependency_sha256=dependency,
                literature_sha256=outline_retry_journal["literature_sha256"],
                source_path=outline_retry_journal.get("source_path"),
                source_sha256=outline_retry_journal.get("source_sha256"),
                stage="family_spec", parse_attempt_limit=automatic_retry_limit(_MAX_STEP_PARSE_RETRIES) + 1,
            )
        return run_family_spec_attempt(
            llm=family_llm, foundation_repair_llm=self.llm,
            attempt=self._attempt,
            context=context,
            article_context=article_context,
            analysis_types=analysis_types,
            variables=variables,
            action_ids=_action_catalog((analysis_types[0],))[0],
            allowed_citations=allowed_citations,
            direct_keys=direct_keys,
            comparison_keys=comparison_keys,
            design_cards=design_cards,
            allowed_know_how_decisions=allowed_know_how_decisions,
            know_how_context=know_how_context,
            planning_contract_context=planning_contract_context,
            enforce_article_contract=enforce_article_contract,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
            required_visualization_step=required_visualization_step,
            reporting_source_keys=_article_reporting_source_keys(
                article_context=article_context,
                analysis_type="association_study",
                enforce_article_contract=enforce_article_contract,
            ),
            resume_dependency_authority_sha256=(
                checkpoint_authorities.resume_dependency_authority_sha256
            ),
            checkpoint_emitter=checkpoint_emitter,
            progress_callback=progress_callback,
            max_parse_retries=automatic_retry_limit(_MAX_STEP_PARSE_RETRIES),
            max_compile_revisions=automatic_retry_limit(_MAX_COMPILE_REVISIONS),
            prompt_byte_limit=planner_prompt_byte_limit(self.llm),
            bind_outline=bind_outline,
            validate_outline=validate_outline,
            materialize_and_accept=materialize_and_accept,
            capture_efficiency_metrics=self.capture_efficiency_metrics, outline_replan=self._outline_replan,
        )

    def run_attempt(
        self,
        context: ResearchContext,
        **kwargs: Any,
    ) -> ProgressivePlannerAttemptResult:
        """Run once and publish output plus provenance as one atomic value."""

        self._attempt = ProgressivePlannerAttemptState()
        self._last_result = None
        kwargs["progress_callback"] = self._attempt.retry_progress_callback(kwargs.get("progress_callback"))
        self._outline_replan = OutlineReplan(
            enabled=not (kwargs.get("resume_checkpoint") or kwargs.get("bound_plan_revision_contract") or kwargs.get("outline_retry_journal")),
            checkpoint_callback=kwargs.get("checkpoint_callback"),
        )
        try:
            output = self._outline_replan.run(lambda: self._run_output(context, **kwargs))
        except BaseException as error:
            self.capture_efficiency_metrics()
            bind_progressive_planner_failure_facts(error, self._attempt.freeze())
            raise
        self.capture_efficiency_metrics()
        result = ProgressivePlannerAttemptResult(
            output=output,
            facts=self._attempt.freeze(),
        )
        self._last_result = result
        return result

    def run(
        self,
        context: ResearchContext,
        **kwargs: Any,
    ) -> AnalysisPlan | ProgressivePlanOutline:
        """Compatibility API returning only output from the atomic attempt."""

        return self.run_attempt(context, **kwargs).output

    def _run_output(
        self,
        context: ResearchContext,
        *,
        allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None = None,
        allowed_literature_citation_keys: Sequence[str] | None = None,
        direct_comparator_literature_keys: Sequence[str] | None = None,
        literature_design_evidence_cards: Sequence[LiteratureDesignEvidenceCard] = (),
        comparison_literature_keys: Sequence[str] = (),
        know_how_context: str = "",
        enforce_article_contract: bool = False,
        article_contract_context: Optional[ResearchContext] = None,
        planning_contract_context: str = "",
        bound_plan_revision_contract: str = "",
        progress_callback: Optional[Callable[[Any], None]] = None,
        checkpoint_callback: Optional[
            Callable[[ProgressivePlannerCheckpoint], None]
        ] = None,
        resume_checkpoint: ProgressivePlannerCheckpoint | None = None,
        resume_dependency_context: Mapping[str, Any] | None = None,
        required_primary_cohort_selection_mode: str | None = None,
        stop_after_outline: bool = False,
        planner_strategy: str = "progressive_v2",
        outline_retry_journal: Mapping[str, Any] | None = None,
        resume_outline_validated_callback: Callable[[], None] | None = None,
    ) -> AnalysisPlan | ProgressivePlanOutline:
        self._attempt.resume_validated = False
        enforce_article_contract = enforce_article_contract and tier_from_planning_contract(planning_contract_context) == "article"
        self._attempt.outline = None
        self._attempt.foundation = None
        self._attempt.materializations = []
        self._attempt.compile_failure_attempts = []
        if planner_strategy not in {"progressive_v2", FAMILY_SPEC_STRATEGY}:
            raise ValueError(f"unsupported planner_strategy {planner_strategy!r}")
        if bool(allowed_know_how_decisions) != bool(know_how_context):
            raise ValueError(
                "Progressive Planner know-how authority and prompt must be supplied together"
            )
        article_context = article_contract_context or context
        validate_baseline_materialization(article_context)
        if required_primary_cohort_selection_mode not in {
            None,
            "all_input_rows",
            "predicate_filtered",
        }:
            raise ValueError("required_primary_cohort_selection_mode is unavailable")
        host_cohort = (
            ProgressiveCohortIntent(
                name=context.cohort.cohort_name,
                selection_mode="all_input_rows",
                inclusion=[],
                exclusion=[],
            )
            if required_primary_cohort_selection_mode == "all_input_rows"
            else None
        )
        allowed_citations = tuple(
            dict.fromkeys(
                str(value).strip()
                for value in (allowed_literature_citation_keys or ())
                if str(value).strip()
            )
        )
        direct_keys = tuple(
            dict.fromkeys(
                str(value).strip()
                for value in (direct_comparator_literature_keys or ())
                if str(value).strip()
            )
        )
        design_cards = tuple(literature_design_evidence_cards)
        comparison_keys = tuple(
            dict.fromkeys(
                str(value).strip()
                for value in comparison_literature_keys
                if str(value).strip()
            )
        )
        analysis_types, variables, action_ids, action_rows = self._request_authorities(
            context
        )
        adjustment_authority = AdjustmentSetAuthority.from_context(context)
        required_exact_covariates = (
            adjustment_authority.operational_covariates
            if adjustment_authority.selection == "exact"
            else ()
        )
        required_functional_form_targets = _continuous_adjustment_targets(context) if tier_from_planning_contract(planning_contract_context) == "article" else ()
        context_variable_map = {
            variable.name: variable for variable in context.variables
        }
        closed_domain_variables = tuple(
            variable.name
            for variable in context.variables
            if len(
                closed_planning_levels_for(
                    name=variable.name,
                    variables=context_variable_map,
                )
            )
            >= 2
        )
        ordered_domain_variables = tuple(
            variable.name
            for variable in context.variables
            if (
                len(
                    closed_planning_levels_for(
                        name=variable.name,
                        variables=context_variable_map,
                    )
                )
                >= 3
                or (
                    variable.is_ordinal
                    and len(variable.ordinal_levels or ()) >= 3
                )
            )
        )
        continuous_domain_variables = _continuous_planning_variable_names(context)
        strict_transport_schema = llm_supports_strict_json_schema(self.llm)
        sealed_planning_contract_context = bind_literature_citation_authority(
            planning_contract_context,
            allowed_citations,
            direct_comparator_keys=direct_keys,
            required_method_layers=required_method_layers_for_context(context),
            # The enforced outline/step schemas already carry the binding
            # shape; illustrative JSON would be paid for twice.
            include_examples=not strict_transport_schema,
        )
        outline_schema = None
        if strict_transport_schema:
            design_card_keys = tuple(
                card.citation_key
                for card in design_cards
                if card.citation_key in set(comparison_keys)
            )
            outline_schema = progressive_outline_structured_output_request(
                analysis_types=analysis_types,
                variable_names=variables,
                scientific_action_ids=action_ids,
                allowed_literature_citation_keys=allowed_citations,
                design_card_citation_keys=design_card_keys,
            )
        # Bind checkpoints to the full authority before projecting any prompt
        # view. The shared projection owner measures the assembled request and
        # reduces only explicitly annotated advisory blocks under pressure.
        required_custom_products = _required_separate_analysis_products(context)
        required_visualization_step = _requires_visualization_step(context)
        available_ordered_trend = _available_ordered_trend_action(
            context,
            analysis_types,
        )
        if resume_checkpoint is not None:
            validate_progressive_resume_runtime_dependencies(resume_dependency_context)
        scientific_authority = {
            "analysis_types": list(analysis_types),
            "variables": list(variables),
            "scientific_action_ids": list(action_ids),
            "allowed_literature_citation_keys": list(allowed_citations),
            "direct_comparator_literature_keys": list(direct_keys),
            "literature_design_evidence_cards": [
                card.model_dump(mode="json") for card in design_cards
            ],
            "comparison_literature_keys": list(comparison_keys),
            "allowed_know_how_decisions": dict(allowed_know_how_decisions or {}),
            "know_how_context": know_how_context,
            "planning_contract_context": sealed_planning_contract_context,
            "required_primary_cohort_selection_mode": (
                required_primary_cohort_selection_mode
            ),
            "required_visualization_step": required_visualization_step,
            "available_ordered_trend": list(available_ordered_trend or ()),
            "host_cohort": (
                host_cohort.model_dump(mode="json") if host_cohort is not None else None
            ),
        }
        if bound_plan_revision_contract:
            scientific_authority["bound_plan_revision_contract_sha256"] = canonical_sha256(bound_plan_revision_contract)
        fallback_reason: str | None = None
        if planner_strategy == FAMILY_SPEC_STRATEGY:
            fallback_reason = family_spec_fallback_reason(
                context,
                analysis_types=analysis_types,
                resume_checkpoint=resume_checkpoint,
                stop_after_outline=stop_after_outline,
                planning_contract_context=planning_contract_context,
            )
            if fallback_reason is None:
                scientific_authority["planner_strategy"] = FAMILY_SPEC_STRATEGY
        # The Progressive v2 compiler never writes a family result contract, so
        # a final plan whose every candidate family needs one cannot pass
        # acceptance: stop before any Provider call instead of spending.
        sealed_families = sealed_result_families_for_planning(context, planner_strategy, planning_contract_context)
        v2_compiles_final_plan = resume_checkpoint is None and not stop_after_outline and (
            planner_strategy != FAMILY_SPEC_STRATEGY or fallback_reason is not None
        )
        unwritable = v2_compiles_final_plan and families_requiring_family_result_contract(
            context,
            analysis_types=analysis_types,
            sealed_families=sealed_families,
        )
        if unwritable:
            raise family_result_stop(
                context,
                families=unwritable,
                planner_strategy=planner_strategy,
                planning_contract_context=planning_contract_context,
            )
        checkpoint_authorities = build_progressive_checkpoint_authorities(
            context=context,
            article_context=article_context,
            scientific_authority=scientific_authority,
            runtime_dependency_authority=resume_dependency_context,
        )
        checkpoint_emitter = self._outline_replan.emitter(
            request_authority_sha256=checkpoint_authorities.request_authority_sha256, source=resume_checkpoint,
        )
        if planner_strategy == FAMILY_SPEC_STRATEGY and fallback_reason is None:
            return self._run_family_spec_output(
                context,
                article_context=article_context,
                analysis_types=analysis_types,
                variables=variables,
                allowed_citations=allowed_citations,
                direct_keys=direct_keys,
                design_cards=design_cards,
                comparison_keys=comparison_keys,
                allowed_know_how_decisions=allowed_know_how_decisions,
                know_how_context=know_how_context,
                planning_contract_context=planning_contract_context,
                enforce_article_contract=enforce_article_contract,
                required_primary_cohort_selection_mode=(
                    required_primary_cohort_selection_mode
                ),
                required_custom_products=required_custom_products,
                required_visualization_step=required_visualization_step,
                available_ordered_trend=available_ordered_trend,
                closed_domain_variables=closed_domain_variables,
                ordered_domain_variables=ordered_domain_variables,
                continuous_domain_variables=continuous_domain_variables,
                required_exact_covariates=required_exact_covariates,
                required_functional_form_targets=required_functional_form_targets,
                checkpoint_authorities=checkpoint_authorities,
                checkpoint_emitter=checkpoint_emitter,
                progress_callback=progress_callback,
                outline_retry_journal=outline_retry_journal,
            )
        resolved_planning_contract_context = ""
        foundation_planning_contract_context = ""
        resolved_planning_contract_context, revision_projection = project_plan_revision_prompt(
            sealed_planning_contract_context, stage="outline",
        )
        elided_contract, elided_revision_projection = project_plan_revision_prompt(
            sealed_planning_contract_context, stage="outline", elide_superseded_replans=True,
        )
        prompt_blocks: list[PlannerPromptBlock] = []
        user_prompt = self._user_prompt(
            context, article_context=article_context,
            analysis_types=analysis_types, variables=variables, action_rows=action_rows,
            allowed_literature_citation_keys=allowed_citations,
            literature_design_evidence_cards=design_cards,
            know_how_context=know_how_context,
            planning_contract_context=resolved_planning_contract_context,
            elided_planning_contract_context=elided_contract,
            prompt_blocks=prompt_blocks,
        )
        schema_bytes = outline_schema.payload_bytes if outline_schema else 0
        prompt_request = project_planner_request(
            self._outline_replan.prompt([LLMMessage(role="system", content=_GUIDE), LLMMessage(role="user", content=user_prompt)], prompt_blocks),
            prompt_blocks, byte_limit=planner_prompt_byte_limit(self.llm), schema_bytes=schema_bytes,
        )
        elide_superseded_replans = any(
            receipt["reason"] == "ancestor_replan_superseded"
            for receipt in prompt_request.metrics["prompt_projection_receipts"]
        )
        if elide_superseded_replans:
            resolved_planning_contract_context = elided_contract
            revision_projection = elided_revision_projection
        foundation_planning_contract_context, foundation_revision_projection = project_plan_revision_prompt(
            sealed_planning_contract_context, stage="foundation",
            elide_superseded_replans=elide_superseded_replans,
        )
        messages = prompt_request.messages
        message_bytes = prompt_request.metrics["message_bytes"]
        total_bytes = prompt_request.metrics["request_bytes"]
        self._attempt.prompt_metrics.update(prompt_request.metrics)
        self._attempt.prompt_metrics["plan_revision_projection"] = revision_projection
        if total_bytes > planner_prompt_byte_limit(self.llm):
            plan_bytes = sum(
                int(receipt.get("projected_bytes") or 0)
                for receipt in revision_projection
            )
            plan_note = (
                f"; source-plan block={plan_bytes} bytes keeps every declared "
                "requirement"
                if plan_bytes
                else ""
            )
            raise ProgressivePlanCompileError(
                "progressive_prompt_budget_exceeded",
                f"initial request uses {total_bytes} bytes; "
                f"limit={planner_prompt_byte_limit(self.llm)}{plan_note}",
                path="planner_request",
                metrics=prompt_request.metrics,
            )
        current_prompt_metrics = {
            **prompt_request.metrics,
            "plan_revision_projection": revision_projection,
            "foundation_plan_revision_projection": (
                foundation_revision_projection
            ),
            "message_payload_bytes": message_bytes,
            "structured_output_payload_bytes": schema_bytes,
            "structured_output_authority_sha256": (
                outline_schema.authority_sha256 if outline_schema else None
            ),
            "total_bytes": total_bytes,
            "outline_request_payload_bytes": total_bytes,
            "outline_schema_bytes": schema_bytes,
            "foundation_request_payload_bytes": 0,
            "foundation_schema_bytes": 0,
            "foundation_structured_output_authority_sha256": None,
            "selected_variable_count": len(variables),
            "selected_variable_roster": list(variables),
            "selected_variable_roster_sha256": canonical_sha256(list(variables)),
            "candidate_analysis_types": list(analysis_types),
            "selected_scientific_action_ids": list(action_ids),
            "planner_strategy": "progressive_v2",
            "requested_planner_strategy": planner_strategy,
            "family_spec_fallback_reason": fallback_reason,
            "foundation_cohort_owner": (
                "host_required_primary_cohort" if host_cohort is not None else "planner"
            ),
            "required_primary_cohort_selection_mode": (
                required_primary_cohort_selection_mode
            ),
            "required_visualization_step": required_visualization_step,
            "resume_dependency_authority_sha256": (
                checkpoint_authorities.resume_dependency_authority_sha256
            ),
            "compile_revision_count": 0,
            "step_materialization_count": 0,
            "step_materialization_payload_bytes": [],
            "step_materialization_schema_sha256": [],
            "step_materialization_attempt_payload_bytes": [],
            "step_materialization_attempt_schema_sha256": [],
            "suffix_revision_count": 0,
            "full_revision_count": 0,
            "suffix_request_payload_bytes": [],
        }
        self._outline_replan.project_metrics(current_prompt_metrics)
        def bind_outline(parsed: ProgressivePlanOutline) -> ProgressivePlanOutline:
            parsed = _bind_runtime_action_dependencies(parsed)
            parsed = _bind_metadata_only_baseline_fallback(
                parsed,
                closed_domain_variables=closed_domain_variables,
            )
            parsed = _bind_direct_comparator_source(
                parsed,
                direct_comparator_literature_keys=direct_keys,
            )
            return _bind_required_outline_method_sources(
                parsed,
                allowed_literature_citation_keys=allowed_citations,
                context_required_method_layers=(
                    required_method_layers_for_context(context)
                ),
                continuous_domain_variables=continuous_domain_variables,
            )

        def capability_gap_check(candidate: ProgressivePlanOutline) -> CapabilityGapCheck:
            return check_capability_gap(
                candidate.declared_capability_gap(),
                context=context,
                planning_contract_context=planning_contract_context,
            )

        def unwritable_outline_family(
            candidate: ProgressivePlanOutline,
        ) -> tuple[str, ...]:
            # A design canary returns its outline and never reaches final
            # acceptance, so only a plan that would be compiled is stopped.
            if stop_after_outline:
                return ()
            return families_requiring_family_result_contract(
                context,
                analysis_types=(candidate.analysis_type,),
                sealed_families=sealed_families,
            )

        def template_only_outline_stop(
            candidate: ProgressivePlanOutline,
        ) -> ProgressivePlanCompileError | None:
            # A static prediction needs the prediction time and risk set only
            # its family template states; a design canary is never compiled.
            if stop_after_outline:
                return None
            return static_prediction_outline_stop(candidate)

        gap_repair = CapabilityGapRepair(analysis_types, progress_callback, limit=automatic_retry_limit(_MAX_INITIAL_PARSE_RETRIES))
        if resume_checkpoint is not None:
            self._attempt.prompt_metrics = restore_progressive_resume_prompt_metrics(
                checkpoint=resume_checkpoint,
                current_prompt_metrics=current_prompt_metrics,
                expected_dependency_sha256=(
                    checkpoint_authorities.resume_dependency_authority_sha256
                ),
            )
            validate_progressive_resume_outline_binding(
                checkpoint=resume_checkpoint,
                bound_outline=bind_outline(resume_checkpoint.outline),
            )
            outline = resume_checkpoint.outline
            saved_gap_feedback = None
            if outline.capability_gap:
                saved_check = capability_gap_check(outline)
                if not (
                    saved_check.verification == "unverifiable"
                    and capability_gap_confirmed_in_context(context)
                ):
                    saved_gap_feedback = gap_repair.seed_saved_outline(
                        resume_checkpoint, saved_check,
                    )
            if saved_gap_feedback:
                current_prompt_metrics["superseded_gap_checkpoint_sha256"] = resume_checkpoint.checkpoint_sha256
                checkpoint_emitter = ProgressivePlannerCheckpointEmitter(callback=checkpoint_callback, request_authority_sha256=resume_checkpoint.request_authority_sha256)
                resume_checkpoint = None
                messages = [*messages, LLMMessage(role="user", content=saved_gap_feedback)]
        if resume_checkpoint is None:
            self._attempt.prompt_metrics = current_prompt_metrics
            self._attempt.prompt_metrics["capability_gap_repair"] = gap_repair.loop.receipt

            def parse_outline(raw: str) -> ProgressivePlanOutline:
                parsed = bind_outline(_parse_model(raw, ProgressivePlanOutline))
                if (
                    unwritable_outline_family(parsed)
                    or template_only_outline_stop(parsed) is not None
                ):
                    # The outline committed its family or its static
                    # prediction. A retry for any other violation would only
                    # ask the question again; the stop below needs no further
                    # validation.
                    return parsed
                if parsed.capability_gap is not None:
                    check = capability_gap_check(parsed)
                    if not (
                        check.verification == "unverifiable"
                        and capability_gap_confirmed_in_context(context)
                    ):
                        gap_repair.check_outline(parsed, check)
                    return parsed
                self._validate_outline_authority(
                    parsed,
                    execution_tier=tier_from_planning_contract(planning_contract_context),
                    analysis_types=analysis_types,
                    variable_names=variables,
                    allowed_literature_citation_keys=allowed_citations,
                    required_custom_products=required_custom_products,
                    required_visualization_step=required_visualization_step,
                    available_ordered_trend=available_ordered_trend,
                    closed_domain_variables=closed_domain_variables,
                    ordered_domain_variables=ordered_domain_variables,
                    continuous_domain_variables=continuous_domain_variables,
                    primary_exposure=context.primary_exposure,
                    target_outcome=context.target_outcome,
                    required_exact_covariates=required_exact_covariates,
                    required_functional_form_targets=(
                        required_functional_form_targets
                    ),
                    context_required_method_layers=(
                        required_method_layers_for_context(context)
                    ),
                    require_design_selection=True,
                    literature_design_evidence_cards=design_cards,
                    comparison_literature_keys=comparison_keys,
                    direct_comparator_literature_keys=direct_keys,
                    article_context=article_context,
                )
                if self.scientific_authorities is not None:
                    self.scientific_authorities.check_planner_outline(parsed, execution_tier=tier_from_planning_contract(planning_contract_context))
                return parsed

            outline_llm = self.llm
            if outline_retry_journal is not None:
                from ..planning.outline_retry_journal import OutlineRetryJournal

                dependency = checkpoint_authorities.resume_dependency_authority_sha256
                if not dependency:
                    raise ValueError("metadata outline journal requires dependency authority")
                outline_llm = OutlineRetryJournal(
                    inner=self.llm, task=outline_retry_journal["task"],
                    guard_verifier=outline_retry_journal.get("guard_verifier"),
                    run_dir=outline_retry_journal["run_dir"],
                    request_sha256=dependency, dependency_sha256=dependency,
                    literature_sha256=outline_retry_journal["literature_sha256"],
                    source_path=outline_retry_journal.get("source_path"),
                    source_sha256=outline_retry_journal.get("source_sha256"),
                )
            outline = call_llm_with_structured_retry(
                outline_llm,
                messages,
                parser=parse_outline,
                retryable_parse_error=(self.scientific_authorities.planner_retryable_error if self.scientific_authorities else None),
                role="progressive_planner_outline",
                max_retries=gap_repair.transport_retries(outline_llm),
                max_tokens=_MAX_OUTLINE_OUTPUT_TOKENS,
                temperature=0.2,
                include_failed_response_on_retry=False,
                progress_callback=gap_repair.on_progress,
                structured_output=outline_schema,
                repair_prompt_byte_limit=planner_prompt_byte_limit(self.llm),
                format_reminder=retry_shape_reminder(
                    messages,
                    _outline_shape_contract(
                        analysis_types=analysis_types,
                        compact=any(
                            receipt["reason"] == OUTLINE_COMPACTION
                            for receipt in prompt_request.metrics["prompt_projection_receipts"]
                        ),
                        module_ids_by_analysis_type={
                            analysis_type: progressive_module_ids_for_analysis_types(
                                (analysis_type,)
                            )
                            for analysis_type in analysis_types
                        },
                        literature_design_card_keys_by_dimension={
                            dimension: tuple(
                                card.citation_key
                                for card in design_cards
                                if card.citation_key in set(allowed_citations)
                                and any(
                                    item.dimension == dimension
                                    for item in card.evidence
                                )
                            )
                            for dimension in LITERATURE_DESIGN_DIMENSIONS
                        },
                    ),
                )
                + "\nReturn one concise ProgressivePlanOutline only. Do not "
                "include executable step-detail fields. Never use "
                "article_requirement_id as module_id.\n"
                + capability_gap_confirmation_facts(context, offered_families=analysis_types),
            )
            self._attempt.prompt_metrics["capability_gap_confirmation_count"] = gap_repair.count
            self.capture_efficiency_metrics()
        # The outline committed the family; if no owner can write its result
        # contract, stop without a retry that would re-read the question.
        unwritable = unwritable_outline_family(outline)
        if unwritable:
            raise family_result_stop(
                context,
                families=unwritable,
                planner_strategy=planner_strategy,
                planning_contract_context=planning_contract_context,
                outline_selected=True,
            )
        template_only = template_only_outline_stop(outline)
        if template_only is not None:
            raise template_only
        # A design element the question needs and no offered family expresses:
        # stop instead of compiling steps that answer another question.
        gap = outline.declared_capability_gap()
        if gap is not None:
            check = capability_gap_check(outline)
            if (
                check.verification == "unverifiable"
                and not capability_gap_confirmed_in_context(context)
            ):
                stop = capability_gap_confirmation_stop(
                    gap, check, path="capability_gap", rationale=outline.rationale,
                )
            else:
                stop = capability_gap_stop(outline, check)
            self._attempt.outline = outline
            self._attempt.prompt_metrics.update(
                outline_sha256=canonical_sha256(outline.model_dump(mode="json")),
                capability_gap=stop.easyicu_planning_capability_gap.model_dump(mode="json"),
            )
            if resume_checkpoint is None:
                checkpoint_emitter.emit(
                    stage="outline", outline=outline, foundation=None, materializations=(),
                    prompt_metrics=self._attempt.prompt_metrics,
                )
                self._attempt.resume_validated = "superseded_gap_checkpoint_sha256" in current_prompt_metrics
            raise stop
        self._validate_outline_authority(
            outline,
            execution_tier=tier_from_planning_contract(planning_contract_context),
            analysis_types=analysis_types,
            variable_names=variables,
            allowed_literature_citation_keys=allowed_citations,
            required_custom_products=required_custom_products,
            required_visualization_step=required_visualization_step,
            available_ordered_trend=available_ordered_trend,
            closed_domain_variables=closed_domain_variables,
            ordered_domain_variables=ordered_domain_variables,
            continuous_domain_variables=continuous_domain_variables,
            primary_exposure=context.primary_exposure,
            target_outcome=context.target_outcome,
            required_exact_covariates=required_exact_covariates,
            required_functional_form_targets=required_functional_form_targets,
            context_required_method_layers=required_method_layers_for_context(context),
            require_design_selection=resume_checkpoint is None,
            literature_design_evidence_cards=design_cards,
            comparison_literature_keys=comparison_keys,
            direct_comparator_literature_keys=direct_keys,
            article_context=article_context,
        )
        self._attempt.outline = outline
        outline_sha256 = canonical_sha256(outline.model_dump(mode="json"))
        if resume_checkpoint is not None:
            if self._attempt.prompt_metrics.get("outline_sha256") != outline_sha256:
                raise ProgressivePlanCompileError(
                    "progressive_resume_outline_digest_mismatch",
                    "development checkpoint metrics identify another outline",
                    path="resume_checkpoint.prompt_metrics.outline_sha256",
                )
        else:
            self._attempt.prompt_metrics["outline_sha256"] = outline_sha256
            checkpoint_emitter.emit(
                stage="outline",
                outline=outline,
                foundation=None,
                materializations=self._attempt.materializations,
                prompt_metrics=self._attempt.prompt_metrics,
            )
            self._attempt.resume_validated = "superseded_gap_checkpoint_sha256" in current_prompt_metrics
        if stop_after_outline:
            # Dependency and request authority were validated above.  A
            # resumed outline can therefore be accepted for this deliberately
            # narrower canary without materializing its executable suffix.
            self._attempt.resume_validated |= resume_checkpoint is not None
            self.capture_efficiency_metrics()
            return outline

        # This callback only carries an existing accepted outline into the
        # continuation after its runtime dependencies and outline were checked.
        # It does not accept or authorize a new research plan.
        if (resume_checkpoint is not None and resume_checkpoint.stage == "outline"
                and resume_outline_validated_callback is not None):
            resume_outline_validated_callback()

        require_robustness_intent = robustness_intent_required(
            context,
            article_context=article_context,
            outline_analysis_type=outline.analysis_type,
            enforce_article_contract=enforce_article_contract,
        )
        required_label_scopes = required_binary_display_label_scopes(
            context,
            outline.steps,
        )
        required_label_keys = required_reader_display_label_keys(
            context,
            outline.design_selection,
        )

        foundation_schema = None
        if llm_supports_strict_json_schema(self.llm):
            complete_case_variables = _complete_case_variable_roster(
                context,
                variables,
            )
            foundation_schema = progressive_foundation_structured_output_request(
                outline_sha256=outline_sha256,
                variable_names=variables,
                complete_case_variable_names=complete_case_variables,
                cohort_concept_ids=progressive_population_concept_ids(context, variables),
                allowed_know_how_decisions=allowed_know_how_decisions,
                required_cohort_selection_mode=(required_primary_cohort_selection_mode),
                required_cohort_name=(
                    context.cohort.cohort_name
                    if required_primary_cohort_selection_mode is not None
                    else None
                ),
                analysis_type=outline.analysis_type,
                require_robustness_intent=require_robustness_intent,
                required_reader_display_label_keys=required_label_keys,
                required_binary_display_label_scopes=required_label_scopes,
            )
        foundation_prompt = self._foundation_prompt(
            context=context,
            outline=outline,
            outline_sha256=outline_sha256,
            variables=variables,
            know_how_context=know_how_context,
            planning_contract_context=foundation_planning_contract_context,
            host_cohort=host_cohort,
            required_cohort_selection_mode=required_primary_cohort_selection_mode,
            required_cohort_name=(
                context.cohort.cohort_name
                if required_primary_cohort_selection_mode is not None
                else None
            ),
            require_robustness_intent=require_robustness_intent,
        )
        foundation_messages = [
            LLMMessage(role="system", content=_GUIDE),
            LLMMessage(role="user", content=foundation_prompt),
        ]
        foundation_message_bytes = sum(
            len(item.content.encode("utf-8")) for item in foundation_messages
        )
        foundation_schema_bytes = (
            foundation_schema.payload_bytes if foundation_schema is not None else 0
        )
        foundation_total_bytes = foundation_message_bytes + foundation_schema_bytes
        if foundation_total_bytes > planner_prompt_byte_limit(self.llm):
            raise ProgressivePlanCompileError(
                "progressive_foundation_prompt_budget_exceeded",
                f"foundation request uses {foundation_total_bytes} bytes; "
                f"limit={planner_prompt_byte_limit(self.llm)}",
                path="planner_request",
            )
        current_foundation_authority = (
            foundation_schema.authority_sha256 if foundation_schema else None
        )
        foundation_materialization = (
            restore_progressive_resume_foundation(
                checkpoint=resume_checkpoint,
                prompt_metrics=self._attempt.prompt_metrics,
                request_payload_bytes=foundation_total_bytes,
                schema_bytes=foundation_schema_bytes,
                schema_authority_sha256=current_foundation_authority,
            )
            if resume_checkpoint is not None
            else None
        )
        resume_foundation_reused = foundation_materialization is not None
        if foundation_materialization is None:
            self._attempt.prompt_metrics["foundation_request_payload_bytes"] = (
                foundation_total_bytes
            )
            self._attempt.prompt_metrics["foundation_schema_bytes"] = (
                foundation_schema_bytes
            )
            self._attempt.prompt_metrics[
                "foundation_structured_output_authority_sha256"
            ] = current_foundation_authority

            def parse_foundation(
                raw: str,
            ) -> ProgressiveFoundationMaterialization:
                parsed = _parse_foundation_materialization(
                    raw,
                    host_cohort=host_cohort,
                    outline_sha256=outline_sha256,
                    allowed_know_how_decisions=allowed_know_how_decisions,
                )
                if parsed.outline_sha256 != outline_sha256:
                    raise ProgressivePlanCompileError(
                        "progressive_foundation_outline_digest_mismatch",
                        "plan foundation did not bind the host-validated "
                        "outline digest",
                        path="outline_sha256",
                    )
                if parsed.foundation.cohort.host_stated_population:
                    raise ProgressivePlanCompileError(
                        "progressive_host_stated_population_from_planner",
                        "host_stated_population is written by the host only; state the "
                        "population in cohort.population_spec instead.",
                        path="foundation.cohort.host_stated_population",
                    )
                if host_cohort is None and required_primary_cohort_selection_mode != "all_input_rows":
                    # The question restricts its patients to a recorded condition
                    # (S1757): the cohort applies or lists it, else it goes back.
                    require_stated_population_conditions(parsed.foundation.cohort, context=context)
                defer_foundation_label_repair(
                    lambda: validate_projected_foundation(
                        parsed.foundation, context=context, outline=outline,
                        require_robustness_intent=require_robustness_intent,
                    )
                )
                return parsed

            reminder_concept_ids = progressive_population_concept_ids(context, variables)
            foundation_llm = self.llm
            if outline_retry_journal is not None:
                from ..planning.outline_retry_journal import (
                    OutlineRetryJournal, foundation_retry_source,
                )

                dependency = checkpoint_authorities.resume_dependency_authority_sha256
                if not dependency:
                    raise ValueError("metadata foundation journal requires dependency authority")
                accepted_source = outline_retry_journal.get("accepted_checkpoint_path")
                retry_source = foundation_retry_source(accepted_source) if accepted_source else None
                foundation_llm = OutlineRetryJournal(
                    inner=self.llm, task=outline_retry_journal["task"],
                    guard_verifier=outline_retry_journal.get("guard_verifier"),
                    run_dir=outline_retry_journal["run_dir"],
                    request_sha256=canonical_sha256({
                        "dependency_sha256": dependency, "outline_sha256": outline_sha256,
                    }),
                    dependency_sha256=dependency,
                    literature_sha256=outline_retry_journal["literature_sha256"],
                    source_path=retry_source[0] if retry_source else None,
                    source_sha256=retry_source[1] if retry_source else None,
                    stage="foundation", parse_attempt_limit=2,
                )
            foundation_materialization = call_llm_with_structured_retry(
                foundation_llm,
                foundation_messages,
                parser=parse_foundation,
                role="progressive_planner_foundation",
                max_retries=1,
                max_tokens=_MAX_FOUNDATION_OUTPUT_TOKENS,
                temperature=0.2,
                include_failed_response_on_retry=False,
                progress_callback=progress_callback,
                structured_output=foundation_schema,
                repair_prompt_byte_limit=planner_prompt_byte_limit(self.llm),
                format_reminder=_foundation_shape_contract(
                    outline_sha256=outline_sha256,
                    host_cohort=host_cohort,
                    required_cohort_selection_mode=(
                        required_primary_cohort_selection_mode
                    ),
                    required_cohort_name=(
                        context.cohort.cohort_name
                        if required_primary_cohort_selection_mode is not None
                        else None
                    ),
                    required_binary_display_label_scopes=required_label_scopes,
                    required_reader_display_label_keys=required_label_keys,
                    cohort_concept_ids=reminder_concept_ids,
                    source_selection=source_selection_statement(context),
                    cohort_concept_domains=declared_cohort_concept_domains(
                        context, reminder_concept_ids
                    ),
                )
                + "\nReturn exactly one ProgressiveFoundationMaterialization; "
                "never flatten foundation fields into the response root.",
            )
            self.capture_efficiency_metrics()
        assert foundation_materialization is not None
        if foundation_materialization.outline_sha256 != outline_sha256:
            raise ProgressivePlanCompileError(
                "progressive_foundation_outline_digest_mismatch",
                "plan foundation did not bind the host-validated outline digest",
                path="outline_sha256",
            )
        foundation = foundation_materialization.foundation
        if (
            required_primary_cohort_selection_mode is not None
            and foundation.cohort.selection_mode
            != required_primary_cohort_selection_mode
        ):
            raise ProgressivePlanCompileError(
                "progressive_foundation_cohort_mode_mismatch",
                "plan foundation did not preserve the caller-bound primary "
                "cohort selection mode",
                path="cohort.selection_mode",
            )
        self._attempt.foundation = foundation_materialization
        foundation_materialization = repair_projected_foundation(
            self.llm, materialization=foundation_materialization, context=context, outline=outline,
            require_robustness_intent=require_robustness_intent,
            retained=resume_checkpoint.materializations if resume_checkpoint is not None else (),
            prompt_metrics=self._attempt.prompt_metrics,
            revision_limit=automatic_retry_limit(_MAX_COMPILE_REVISIONS), progress_callback=progress_callback,
            resumed=resume_checkpoint is not None, on_repaired=lambda item: setattr(self._attempt, "foundation", item),
        )
        if require_robustness_intent:
            foundation_materialization = fill_foundation_variants(
                foundation_materialization, context=context, outline=outline,
            )
        foundation = foundation_materialization.foundation
        self._attempt.foundation = foundation_materialization
        if not resume_foundation_reused:
            checkpoint_emitter.emit(
                stage="foundation",
                outline=outline,
                foundation=foundation_materialization,
                materializations=self._attempt.materializations,
                prompt_metrics=self._attempt.prompt_metrics,
            )

        selected_action_ids, selected_action_rows = _action_catalog(
            (outline.analysis_type,)
        )
        reporting_source_keys = _article_reporting_source_keys(
            article_context=article_context,
            analysis_type=outline.analysis_type,
            enforce_article_contract=enforce_article_contract,
        )

        def current_step_schema_authority(
            outline_step: ProgressiveOutlineStep,
            outline_step_sha256: str,
            available_product_refs: Sequence[tuple[str, str]],
        ) -> str | None:
            if not llm_is_mockish(self.llm):
                host_materialization = host_materialize_progressive_step(
                    context=context,
                    outline=outline,
                    outline_step=outline_step,
                    foundation=foundation,
                    available_product_refs=(
                        product_refs_for_materialization_coordinate(
                            outline_step,
                            available_product_refs,
                        )
                    ),
                )
                if host_materialization is not None:
                    # Host-materialized steps record a null Provider schema
                    # authority because no model request occurred. Preserve
                    # that same transport coordinate during checkpoint replay.
                    return None
            if not llm_supports_strict_json_schema(self.llm):
                return None
            request = progressive_step_materialization_request(
                outline_step=outline_step,
                outline_step_sha256=outline_step_sha256,
                variable_names=tuple(outline_step.variable_names),
                executable_variable_names=(
                    _executable_analysis_variable_roster(
                        context,
                        tuple(outline_step.variable_names),
                    )
                ),
                scientific_action_ids=selected_action_ids,
                allowed_literature_citation_keys=tuple(
                    outline_step.literature_citation_keys
                ),
                available_product_refs=available_product_refs,
            )
            return request.authority_sha256

        prefix_state = (
            restore_progressive_resume_prefix(
                checkpoint=resume_checkpoint,
                outline=outline,
                foundation=foundation,
                context=context,
                step_schema_authority=current_step_schema_authority,
                allowed_literature_citation_keys=allowed_citations,
                allowed_know_how_decisions=allowed_know_how_decisions,
                reporting_method_source_keys=reporting_source_keys,
                strict_step_schema_enabled=llm_supports_strict_json_schema(self.llm),
            )
            if resume_checkpoint is not None
            else ProgressivePrefixState()
        )
        if resume_checkpoint is not None:
            migrated_step_ids = [
                current.step.step_id
                for stored, current in zip(
                    resume_checkpoint.materializations,
                    prefix_state.materializations,
                    strict=True,
                )
                if stored != current
            ]
            if migrated_step_ids:
                self._attempt.prompt_metrics["runtime_contract_migrated_step_ids"] = (
                    migrated_step_ids
                )
        self._attempt.materializations = list(prefix_state.materializations)
        self._attempt.resume_validated |= resume_checkpoint is not None

        prefix_state = self._materialize_remaining_steps(
            prefix_state,
            context=context,
            outline=outline,
            foundation_materialization=foundation_materialization,
            scientific_action_ids=selected_action_ids,
            action_rows=selected_action_rows,
            allowed_literature_citation_keys=allowed_citations,
            allowed_know_how_decisions=allowed_know_how_decisions,
            reporting_method_source_keys=reporting_source_keys,
            planning_contract_context=sealed_planning_contract_context,
            progress_callback=progress_callback,
            checkpoint_emitter=checkpoint_emitter,
            resumed=resume_checkpoint is not None,
            acceptance_observation=(
                (resume_checkpoint.prompt_metrics.get("final_acceptance_repairs") or [None])[-1]
                if resume_checkpoint is not None and resume_checkpoint.revision_offset is not None
                else None
            ),
        )

        if prefix_state.plan is None or prefix_state.receipt is None:
            raise RuntimeError("progressive outline produced no materialized steps")
        foundation_materialization = self._attempt.foundation or foundation_materialization
        plan, receipt, skeleton = self._accept_materialized_plan(
            prefix_state, context=context, article_context=article_context,
            outline=outline, foundation_materialization=foundation_materialization,
            allowed_literature_citation_keys=allowed_citations,
            direct_comparator_literature_keys=direct_keys,
            allowed_know_how_decisions=allowed_know_how_decisions,
            enforce_article_contract=enforce_article_contract,
            planning_contract_context=sealed_planning_contract_context,
            progress_callback=progress_callback, checkpoint_emitter=checkpoint_emitter,
            resumed=resume_checkpoint is not None,
        )
        self._attempt.skeleton = skeleton
        self._attempt.compile_receipt = receipt
        self._attempt.prompt_metrics["final_skeleton_sha256"] = receipt.skeleton_sha256
        self._attempt.prompt_metrics["compiled_plan_sha256"] = (
            receipt.analysis_plan_sha256
        )
        return plan


__all__ = [
    "FAMILY_SPEC_STRATEGY",
    "ProgressivePlannerAttemptResult",
    "ProgressivePlannerAgent",
    "ProgressivePlannerRunFacts",
    "candidate_analysis_types",
    "progressive_planner_failure_facts",
    "progressive_cohort_concept_ids",
    "select_progressive_variables",
]
