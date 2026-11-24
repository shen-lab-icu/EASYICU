"""Planner contract for headline results and missing-data boundaries."""

from __future__ import annotations

import re
from typing import Collection, Sequence

from easyicu.outcome_availability import fixed_horizon_mortality_endpoint

from ..contracts.association_execution import association_execution_verdict
from ..contracts.capability_ids import LANDMARK_SPLINE_ASSOCIATION_CAPABILITY_ID
from ..contracts.diagnostic_specs import BALANCE_OUTPUTS
from ..contracts.family_primary import (
    PROPENSITY_EFFECT_PRODUCT,
    PROPENSITY_PRIMARY_METHOD,
    FamilyPrimaryResultRequirement,
    PropensityPrimarySpec,
    propensity_execution_verdict,
)
from ..contracts.model_terms import (
    PreparationRefusal,
    preparation_for_step,
    require_matching_survival_policy,
)
from ..contracts.prediction_execution import (
    static_prediction_bootstrap_spec,
    static_prediction_execution_verdict,
)
from ..contracts.source_feasibility_validation import (
    context_declares_source_feasibility_scope,
    plan_names_sealed_feasibility_owner,
)
from ..contracts.survival import SURVIVAL_PH_DIAGNOSTIC_PRODUCT
from ..contracts.survival_execution import survival_execution_verdict
from ..contracts.time_units import canonical_time_unit
from ..research_context.materialization_window import context_column_windows
from ..research_context.stay_events import whole_stay_event_columns
from ..research_context.temporal_semantics import window_extends_after_anchor
from ..schema import (
    SURVIVAL_ANALYSIS_RECEIPT_PRODUCT,
    AnalysisPlan,
    AnalysisStep,
    ArtifactConsumptionContract,
    CohortDefinitionSpec,
    ResearchContext,
)
from .adjustment_authority import AdjustmentSetAuthority
from .analysis_types import infer_analysis_type
from .capability_registry import resolve_primary_capability
from .cohort_contract import CohortDefinition
from .dependence_authority import context_patient_group_authority
from .question_requirements import question_effect_measures


_PSM_WORDS = r"\b(?:PSM|propensity[\s-]+score\s+matching)\b|倾向评分匹配"
_IPTW_WORDS = r"\b(?:IPTW|inverse[\s-]+probability[\s-]+of[\s-]+treatment[\s-]+weighting)\b|逆概率(?:治疗)?加权"
PROPENSITY_REQUEST = re.compile(rf"(?P<psm>{_PSM_WORDS})|(?P<iptw>{_IPTW_WORDS})", re.I)
PROPENSITY_WORDS = rf"(?:{_PSM_WORDS}|{_IPTW_WORDS})"
_BASELINE_ASSIGNMENT = re.compile(
    r"\b(?:assignment|assigned|treatment|treated|therapy|initiat\w*|exposure|received|receiving)"
    r"[\w -]{0,35}\bat\s+(?:baseline|time\s+zero|index\s+time|(?:ICU\s+)?admission)\b"
    r"|\bbaseline\s+(?:treatment|therapy|assignment|exposure)\b"
    r"|(?:零时点|基线时|入院时|入ICU时).{0,16}(?:治疗|用药|给药)",
    re.I,
)
_DELAYED_ASSIGNMENT = re.compile(
    r"\b(?:grace period|initiation window|(?:initiat\w*|start\w*|receiv\w*)"
    r"[^.;,]{0,30}\bwithin\s+\d+)|宽限期|(?:小时|天)内.{0,12}(?:启动|开始|给予)",
    re.I,
)
_EFFECT_SCALES = {
    "risk_difference": r"\b(?:risk differences?|absolute risk reduction)\b|风险差",
    "mean_difference": r"\bmean differences?\b|均值差",
}


def named_propensity_estimators(question: str) -> tuple[str, ...]:
    """Read an explicitly named preparation method, with ambiguity preserved."""
    return tuple(dict.fromkeys(
        match.lastgroup for match in PROPENSITY_REQUEST.finditer(question)
        if not re.search(r"\b(?:without|avoid|excluding|no)\s+(?:using\s+)?$", question[:match.start()], re.I)
    ))


def has_baseline_propensity_timing(question: str) -> bool:
    return bool(_BASELINE_ASSIGNMENT.search(question) and not _DELAYED_ASSIGNMENT.search(question))


def propensity_effect_scale(question: str, endpoint_kind: str | None) -> str | None:
    """Resolve a supported marginal contrast without substituting a scale."""
    if re.search(r"\b(?:hazard ratios?|rate ratios?|conditional odds ratios?)\b|危害比|风险率比", question, re.I):
        return None
    stated = {item.measure for item in question_effect_measures(question)}
    stated.update(scale for scale, pattern in _EFFECT_SCALES.items() if re.search(pattern, question, re.I))
    if endpoint_kind == "binary":
        allowed, default = {"odds_ratio", "risk_ratio", "risk_difference"}, "odds_ratio"
    elif endpoint_kind == "continuous":
        allowed, default = {"mean_difference"}, "mean_difference"
    else:
        return None
    return next(iter(stated), default) if len(stated) <= 1 and stated <= allowed else None


def propensity_estimand_supported(question: str, method: str) -> bool:
    """Keep the requested target population and matching design intact."""
    ate = re.search(r"\bATE\b|\baverage treatment effect (?:in|among) (?:the )?(?:full|entire|study)\b", question, re.I)
    att = re.search(r"\bATT\b|\b(?:treatment )?effect (?:on|among) the treated\b", question, re.I)
    replacement = re.search(r"\bmatch\w*\s+with replacement\b|有放回匹配", question, re.I)
    return not (method == "psm" and (ate or replacement) or method == "iptw" and att)


def named_propensity_plan(
    context: ResearchContext,
    *,
    required_selection_mode: str | None = None,
) -> AnalysisPlan | None:
    """Bind the stated method to a host outcome fit and measured balance."""
    question = context.research_question
    methods = named_propensity_estimators(question)
    if (
        infer_analysis_type(context).key != "causal_inference"
        or len(methods) != 1
        or not propensity_estimand_supported(question, methods[0])
        or not has_baseline_propensity_timing(question)
        or required_selection_mode not in {None, "all_input_rows"}
        or context_declares_source_feasibility_scope(context)
    ):
        return None
    treatment, outcome = context.primary_exposure, context.target_outcome
    exposure = context.variable(treatment) if treatment else None
    if treatment in whole_stay_event_columns(context):
        return None
    windows = context_column_windows(context)
    domain = (exposure.observed_domain or {}) if exposure else {}
    binary_treatment = exposure is not None and (
        exposure.dtype.lower() in {"bool", "boolean"}
        or (domain.get("is_binary") and domain.get("min") == 0 and domain.get("max") == 1)
    )
    endpoint = context.endpoint
    scale = propensity_effect_scale(question, endpoint.kind if endpoint else None)
    if (not binary_treatment or endpoint is None or endpoint.name != outcome or scale is None
            or (endpoint.kind == "binary" and set(endpoint.levels or ()) != {0, 1})
            or not context.variable(outcome) or not context.cohort.id_columns):
        return None
    adjustment = AdjustmentSetAuthority.from_context(context)
    covariates = list(adjustment.operational_covariates)
    if (adjustment.selection != "exact" or not covariates
            or set(covariates) != set(adjustment.operational_temporal_roles)
            or any(
                (column := context.variable(name)) is None
                or not re.fullmatch(r"(?:u?int|float)\d+|bool(?:ean)?", column.dtype, re.I)
                for name in covariates
            )):
        return None
    if any(
        name in windows and window_extends_after_anchor(windows[name].label)
        for name in (treatment, *covariates)
    ):
        return None
    identity = context.cohort.provenance.get("unit_id_column") or context.cohort.id_columns[0]
    if identity not in context.cohort.id_columns or len({identity, treatment, outcome, *covariates}) != len(covariates) + 3:
        return None
    dependence = context_patient_group_authority(context)
    method = methods[0]
    matched = method == "psm"
    if matched and context.cohort.n_patients is not None and context.cohort.n_patients < context.cohort.n_stays:
        return None
    cohort_product = "artifact:analysis_cohort"
    population = "Matched treated population" if matched else "Complete-case study population"
    strategy = ("One-to-one propensity-score matching without replacement" if matched
                else "Stabilized inverse-probability-of-treatment weighting")
    requirement = FamilyPrimaryResultRequirement(
        analysis_family="causal_inference", exposure_source=treatment, outcome=outcome,
        expected_result_product=PROPENSITY_EFFECT_PRODUCT, input_product=cohort_product,
        estimator=method, effect_scale=scale, population=population,
        uncertainty_method="cluster_robust" if matched or dependence else "sandwich_robust",
        estimand="ATT among matched treated units" if matched else "ATE",
        treatment="1 (treated at time zero)", comparator="0 (untreated at time zero)",
        adjustment_strategy=strategy,
        overlap_diagnostic="Propensity-score overlap and standardized mean differences before and after adjustment",
        covariates=covariates,
        propensity_spec=PropensityPrimarySpec(unit_id_column=identity, dependence=dependence),
    )
    plan = AnalysisPlan(
        research_question=question, analysis_type="causal_inference", endpoint=endpoint,
        cohort=CohortDefinition(name=context.cohort.cohort_name, selection_mode="all_input_rows"),
        rationale=(
            "Analysis only. Causal interpretation requires consistency, exchangeability, "
            "positivity and adequate confounder measurement in the complete-case cohort. "
            "Robust intervals condition on the fitted weights or selected pairs."
        ),
        steps=[
            AnalysisStep(
                step_id="cohort_accounting", method="cohort_definition_and_attrition",
                intent="Account for the bound study cohort.", planned_analysis_role="auxiliary",
                expected_outputs=[cohort_product, "table:cohort_flow"],
                cohort_definition_spec=CohortDefinitionSpec(identity_column=identity),
            ),
            AnalysisStep(
                step_id="propensity_primary", method=PROPENSITY_PRIMARY_METHOD,
                intent=f"{strategy}. Fit a separate marginal outcome model for the declared contrast.",
                planned_analysis_role="primary",
                inputs=list(dict.fromkeys([cohort_product, identity, treatment, outcome, *covariates,
                                           *([dependence.group_source] if dependence else [])])),
                expected_outputs=[PROPENSITY_EFFECT_PRODUCT, *BALANCE_OUTPUTS],
                input_consumption_contracts=[ArtifactConsumptionContract(input_key=cohort_product, mode="all_rows")],
                family_primary_result_requirement=requirement,
            ),
        ],
    )
    validate_required_primary_result(plan=plan, context=context)
    return plan

#: Plan method of the host-sealed fixed-landmark survival suite
#: (``authority/current_case_scientific_runtime.LandmarkSurvivalRuntimeAuthority``).
SEALED_LANDMARK_SURVIVAL_SUITE_METHOD = "signed_landmark_survival_suite"
#: The host-sealed landmark survival suites: a binary exposure's and a
#: continuous exposure's
#: (``authority/landmark_continuous_survival_runtime``).
SEALED_LANDMARK_SURVIVAL_SUITE_METHODS = frozenset(
    {SEALED_LANDMARK_SURVIVAL_SUITE_METHOD, "signed_landmark_continuous_survival_suite"}
)
#: The host-sealed suites that own a family's primary result, by family: the
#: landmark survival suites, and the target trial emulation
#: (``authority/target_trial_runtime``).
_SEALED_SUITE_METHODS_BY_FAMILY = {
    "survival": SEALED_LANDMARK_SURVIVAL_SUITE_METHODS,
    "causal_inference": frozenset({"signed_target_trial_suite"}),
}


#: Capability verdicts a plan cannot repair by declaring a missing field: the
#: plan is asking for one capability and structurally describing another.
#: ``primary_owner_declaration_incomplete`` is deliberately absent -- the
#: plan-time owner-declaration gate already turns that into one focused
#: replan directive, and raising here would convert a repairable gap into a
#: parse failure.
_STRUCTURAL_CAPABILITY_REFUSALS = frozenset(
    {
        "primary_capability_owner_mismatch",
        "freeform_step_claims_host_product",
        "scientific_capability_declaration_required",
        "scientific_capability_unknown",
        "scientific_capability_family_mismatch",
        "scientific_capability_step_incompatible",
    }
)


def primary_result_contract_guide() -> str:
    """Return case-neutral Planner guidance for primary-result ownership."""

    return (
        "Every step MUST explicitly declare `planned_analysis_role`; at most one "
        "step may be primary. "
        "Use primary, secondary, or sensitivity only for a step that itself "
        "estimates or compares a scientific result. Cohort construction, "
        "Table 1, measurement/missingness audits, figures, and reporting are "
        "auxiliary support steps; do not give them a scientific role merely "
        "to attach literature citations. A descriptive exposure-outcome "
        "distribution is primary when its rates or risk difference are the "
        "study's headline result. "
        "An exposure-outcome association needs one primary adjusted model, not "
        "secondary feasibility work; a protocol/data audit may have none. "
        "For causal or survival work, the primary step MUST also declare one "
        "`family_primary_result_requirement`: its exact result table, exposure, "
        "outcome, estimator, effect scale, population and uncertainty method. "
        "Causal contracts additionally name estimand, treatment/comparator, "
        "adjustment and overlap diagnostic; survival contracts name time origin, "
        "event, censoring, competing-risk strategy, horizon, effect measure, "
        "a numeric horizon/unit, event value, exact adjustment set, input product, "
        "typed coding for every model term, and a PH diagnostic plus declared "
        "handling policy/alpha when using Cox. Primary Cox execution and its "
        "receipt are host-owned, not Coder-authored.\n\n"
        "Missingness is scientific design: Do not impute the primary exposure or "
        "outcome. For prediction, split first and fit every imputer/scaler only on "
        "the training split/fold. For longitudinal data, never use future "
        "observations to fill an earlier window. Do not impute away missingness "
        "being studied; report complete-case attrition."
    )


def model_terms_retry_guide() -> str:
    """Return the exact case-neutral model-term shape for structured retries.

    The full Planner directive is deliberately kept under a fixed-cost ratchet.
    This compact reminder is therefore attached only after the validator has
    identified an incomplete adjusted-association declaration. It publishes
    the typed contract without choosing any case's variables, levels, or
    reference category for the Planner.
    """

    return (
        "For every adjusted-association model_requirements entry, `model_terms` "
        "must be an array with exactly one term per modeled variable. Every "
        "term uses the exact keys `name`, `role`, `coding`, `levels`, "
        "`reference_level`, and `transform` (never aliases such as `variable` "
        "or `binary_indicator`). `role` is `exposure` or `covariate`; `coding` "
        "is `continuous`, `binary`, `categorical`, or `ordinal_linear`. A "
        "continuous term uses `transform: identity`, `levels: null`, and "
        "`reference_level: null`. Binary/categorical terms use `transform: "
        "treatment_contrast`, explicit string `levels`, and a "
        "`reference_level` contained in those levels (binary has exactly two). "
        "An ordinal_linear term uses `transform: declared_level_index`, ordered "
        "string `levels`, and `reference_level: null`. Declare exactly one "
        "exposure term whose name equals `exposure_source`; covariate terms and "
        "their order must exactly equal `covariates`."
    )


#: Families whose headline is the primary step's Planner-declared
#: ``family_primary_result_requirement`` once the context declares an exposure
#: and an outcome.
FAMILY_RESULT_CONTRACT_FAMILIES = frozenset({"causal_inference", "survival"})
#: The stop of a causal plan without a confirmed target trial: the host plans a
#: causal question only as the emulation of one its researcher confirmed.
TTE_TRIAL_NOT_CONFIRMED = "tte_trial_not_confirmed"


def families_requiring_family_result_contract(
    context: ResearchContext,
    *,
    analysis_types: Sequence[str],
    sealed_families: Collection[str],
) -> tuple[str, ...]:
    """The candidate families, when final acceptance needs that contract from each.

    Returns ``()`` unless every candidate family is causal or survival, the
    context declares its exposure and outcome, and no sealed fail-closed
    source-feasibility scope replaces the effect step.  A family whose suite
    the host sealed (``sealed_families``: a landmark survival suite, a
    confirmed target trial) is accepted by that suite's primary method
    instead, so a candidate of that family is not counted.
    """

    families = tuple(str(value).strip() for value in analysis_types)
    if (
        not families
        or context_declares_source_feasibility_scope(context)
        or not str(context.primary_exposure or "").strip()
        or not str(context.target_outcome or "").strip()
    ):
        return ()
    required = FAMILY_RESULT_CONTRACT_FAMILIES - set(sealed_families)
    return families if all(family in required for family in families) else ()


def family_result_stop_reason(
    families: Sequence[str],
    *,
    template_strategy: str | None,
    outline_selected: bool = False,
) -> tuple[str, str]:
    """The typed reason and message for stopping before an unwritable family result.

    ``template_strategy`` names the planner strategy that plans these families
    from a host template (a survival question with a proposable landmark
    suite) when the run's own strategy does not use it.  Only without one does
    no host owner write the contract.
    """

    named = ", ".join(families)
    lead = f"the outline selected {named}; " if outline_selected else ""
    if template_strategy is not None:
        return (
            "progressive_family_template_required",
            f"{lead}the host template that writes the primary result contract for "
            f"{named} is planned only by the {template_strategy} strategy",
        )
    if "causal_inference" in families:
        return (
            TTE_TRIAL_NOT_CONFIRMED,
            f"{lead}a causal question is planned only as the emulation of a target "
            "trial its researcher confirmed, and this study has no confirmed trial",
        )
    return (
        "progressive_family_result_contract_unwritable",
        f"{lead}no host owner can write the primary result contract for {named}",
    )


def missing_survival_followup(context: ResearchContext) -> tuple[str, ...]:
    """Name an absent paired time column, without claiming a database cannot supply it.

    The endpoint vocabulary owns this pairing. Other unsupported designs may
    have their time column, or use an endpoint outside that vocabulary; neither
    case is evidence that a particular column is missing from the input.
    """

    endpoint = fixed_horizon_mortality_endpoint(str(context.target_outcome or ""))
    if endpoint is not None and context.variable(endpoint.followup_concept) is None:
        return (endpoint.followup_concept,)
    return ()


def validate_required_primary_result(
    *,
    plan: AnalysisPlan,
    context: ResearchContext,
) -> None:
    """Reject a result-bearing plan that omits its family-owned headline."""

    inferred_family = infer_analysis_type(context).key
    declared_family = str(plan.analysis_type or inferred_family).strip()
    question = str(context.research_question or "").casefold()
    question_requires_association = bool(
        re.search(
            r"\b(?:association|associated|relationship|risk factor|prognostic|"
            r"odds ratio|odds ratios)\b|关联|相关性",
            question,
        )
    )
    association_required = declared_family == "association_study" or (
        inferred_family == "association_study" and question_requires_association
    )
    family_result_required = declared_family in FAMILY_RESULT_CONTRACT_FAMILIES
    if not association_required and not family_result_required:
        return
    if context_declares_source_feasibility_scope(context):
        # The sealed authority declared the contrast non-identifiable: the
        # protocol's formal result is the signed fail-closed decision, so the
        # plan must name that owner and must not draft a primary effect step.
        if not plan_names_sealed_feasibility_owner(plan):
            raise ValueError(
                "A fail-closed source-feasibility scope requires the signed "
                "feasibility owner as the only analysis step and forbids a "
                "primary effect step"
            )
        return
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    if not exposure or not outcome:
        return

    primary_steps = [
        step for step in plan.steps if step.planned_analysis_role == "primary"
    ]
    if len(primary_steps) != 1:
        raise ValueError(
            "Result-bearing analysis family "
            f"{inferred_family!r} requires exactly one Planner-owned primary "
            "result step; secondary, sensitivity, feasibility, protocol, and "
            "audit steps cannot replace the headline result"
        )

    primary = primary_steps[0]
    if primary.method == PROPENSITY_PRIMARY_METHOD and not propensity_execution_verdict(primary).claimed:
        raise ValueError("The baseline propensity primary requires its typed outcome and balance contract")
    if str(primary.method or "").strip() in _SEALED_SUITE_METHODS_BY_FAMILY.get(
        declared_family, frozenset()
    ):
        # A sealed suite is a host owner whose exposure (or strategies),
        # endpoint, horizon, adjustment set and stopping policy are signed in
        # the runtime authority, not written by the Planner. Its step can only
        # execute under that authority (executor ownership and the effect
        # gate both require the digest-bound rule ref), so a plan naming it
        # without the authority fails closed at execution rather than here.
        return
    if family_result_required:
        requirement = primary.family_primary_result_requirement
        if requirement is None:
            raise ValueError(
                f"A {declared_family} context with a declared exposure and outcome "
                "requires one primary family_primary_result_requirement"
            )
        if requirement.analysis_family != declared_family:
            raise ValueError(
                "family_primary_result_requirement analysis_family must match the "
                f"plan family {declared_family!r}"
            )
        if requirement.exposure_source != exposure or requirement.outcome != outcome:
            raise ValueError(
                "The primary family-result contract must use the exact "
                "ResearchContext operational exposure and outcome columns; expected "
                f"exposure_source={exposure!r}, outcome={outcome!r}"
            )
        if requirement.expected_result_product not in primary.expected_outputs:
            raise ValueError(
                "The primary family-result contract must name a result product "
                "declared by its primary step"
            )
        if declared_family == "survival":
            endpoint = context.endpoint
            if endpoint is None or endpoint.kind != "time_to_event":
                raise ValueError(
                    "A survival primary-result contract requires a declared "
                    "time_to_event EndpointSpec; time/event columns are never "
                    "inferred from names or dtypes"
                )
            if (
                requirement.time_column != endpoint.time_column
                or requirement.event_column != endpoint.event_column
                or requirement.time_origin != endpoint.time_origin
            ):
                raise ValueError(
                    "The survival primary-result contract must use the exact "
                    "EndpointSpec time_origin, time_column, and event_column"
                )
            time_descriptor = context.variable(str(requirement.time_column))
            if time_descriptor is None or not str(time_descriptor.unit or "").strip():
                raise ValueError(
                    "The survival time column requires an authoritative unit in "
                    "ResearchContext.variables; units are never inferred from a "
                    "column name or value magnitude"
                )
            authoritative_time_unit = canonical_time_unit(time_descriptor.unit)
            if authoritative_time_unit is None:
                raise ValueError(
                    "The survival time column unit in ResearchContext is not in "
                    "the supported closed vocabulary (minutes, hours, days)"
                )
            if authoritative_time_unit != requirement.time_unit:
                raise ValueError(
                    "family_primary_result_requirement.time_unit must match the "
                    "host-owned ConceptDescriptor.unit for the exact time column; "
                    f"expected {authoritative_time_unit!r}, declared "
                    f"{requirement.time_unit!r}"
                )
            if SURVIVAL_ANALYSIS_RECEIPT_PRODUCT not in primary.expected_outputs:
                raise ValueError(
                    "A survival primary step must declare "
                    f"{SURVIVAL_ANALYSIS_RECEIPT_PRODUCT!r} so execution can "
                    "record the applied time/event/censoring design"
                )
            if SURVIVAL_PH_DIAGNOSTIC_PRODUCT not in primary.expected_outputs:
                raise ValueError(
                    "A survival primary step must declare "
                    f"{SURVIVAL_PH_DIAGNOSTIC_PRODUCT!r} so the executed PH "
                    "diagnostic is materialised as evidence"
                )
            levels = list(endpoint.levels or [])
            try:
                numeric_levels = [float(value) for value in levels]
                integral_levels = {
                    int(value) for value in numeric_levels if value.is_integer()
                }
            except (TypeError, ValueError):
                integral_levels = set()
            declared_levels = {0, int(requirement.event_value)}
            if requirement.competing_event_value is not None:
                declared_levels.add(requirement.competing_event_value)
            if len(levels) != len(declared_levels) or integral_levels != declared_levels:
                raise ValueError(
                    "The host Cox executor requires an EndpointSpec whose closed "
                    "levels are exactly censor code 0, event_value and the "
                    "explicit competing_event_value when declared"
                )
            verdict = survival_execution_verdict(
                requirement=requirement,
                planned_analysis_role=primary.planned_analysis_role,
                expected_outputs=primary.expected_outputs,
                inputs=primary.inputs,
            )
            if not verdict.claimed:
                raise ValueError(
                    "The primary survival contract is not executable by the "
                    f"host-owned survival runner: {verdict.reason}"
                )
        return

    # Which association contract this plan declared is the capability
    # resolver's answer, not a second copy of the routing rule here. The
    # registry advertises two association capabilities; validating every one of
    # them against the exact single-model contract made the registered
    # free-form capability unreachable through Planner parse, so a plan could
    # only ever be labelled with a capability it was forbidden to declare.
    verdict = resolve_primary_capability(analysis_type=declared_family, plan=plan)
    if verdict.failure_reason in _STRUCTURAL_CAPABILITY_REFUSALS:
        raise ValueError(verdict.detail)
    if verdict.capability_id == "association_freeform_v1":
        # The agent-coded kernel carries no typed model contract to validate:
        # ``AnalysisStep`` already refuses ``model_requirements`` on any step
        # that is not the exact host method/product pair, and ``AnalysisPlan``
        # already requires every primary step to declare a typed non-rendering
        # result product. The one obligation that is specific to this
        # capability -- not borrowing the sealed executor's product key -- is
        # the resolver's ``freeform_step_claims_host_product`` above. A
        # separate free-form validator here would only restate checks that
        # already ran, which reads as coverage it does not provide.
        return
    if verdict.capability_id == LANDMARK_SPLINE_ASSOCIATION_CAPABILITY_ID:
        # The digest-bound runtime authority validates the landmark, columns,
        # adjustment set, outputs and signed method. Reapplying the unrelated
        # exact single-model Logit contract here would reject that owner after
        # the capability resolver had correctly selected it.
        return
    _validate_exact_adjusted_association(
        primary=primary, exposure=exposure, outcome=outcome
    )


def _validate_exact_adjusted_association(
    *,
    primary: AnalysisStep,
    exposure: str,
    outcome: str,
) -> None:
    """The host-owned single-model contract: one model, declared coding."""

    method = re.sub(r"[^a-z0-9]+", "_", str(primary.method or "").lower()).strip("_")
    products: set[tuple[str, str]] = set()
    for raw in primary.expected_outputs:
        kind, separator, name = str(raw).partition(":")
        if separator:
            products.add(
                (
                    re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_"),
                    re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"),
                )
            )
    primary_requirements = [
        item
        for item in primary.model_requirements
        if item.analysis_role == "primary" and item.required_for_step_success
    ]
    if (
        method != "adjusted_association_models"
        or ("table", "adjusted_association_estimates") not in products
        or len(primary_requirements) != 1
    ):
        raise ValueError(
            "An association context with a declared exposure and outcome requires "
            "one primary step using method='adjusted_association_models', output "
            "'table:adjusted_association_estimates', and exactly one required "
            "primary model_requirements entry"
        )
    requirement = primary_requirements[0]
    if requirement.exposure_source != exposure or requirement.outcome != outcome:
        raise ValueError(
            "The required primary association model must use the exact "
            "ResearchContext operational exposure and outcome columns; expected "
            f"exposure_source={exposure!r}, outcome={outcome!r}"
        )
    if requirement.model_terms is None:
        raise ValueError(
            "The required primary association model must explicitly declare "
            "model_terms; the host cannot infer continuous, binary, categorical "
            "or ordinal coding from names or dtypes"
        )


def family_primary_result_execution_guide(step: AnalysisStep) -> str:
    """Return the Coder's source-data obligation for one family headline."""

    requirement = step.family_primary_result_requirement
    if requirement is None:
        return ""
    if requirement.analysis_family == "survival":
        return (
            "\nHOST-OWNED SURVIVAL PRIMARY CONTRACT:\n"
            "- Do not implement or rewrite this step and do not create a survival "
            "receipt. The sealed EasyICU survival executor fits the declared Cox "
            "model, runs the PH diagnostic, and issues the digest-bound receipt.\n"
        )
    return (
        "\nFAMILY PRIMARY-RESULT EXECUTION CONTRACT:\n"
        f"- Materialise `{requirement.expected_result_product}` as a CSV inside "
        "OUTPUT_DIR and register that exact product/path in "
        "`summary['output_files']`.\n"
        "- The result CSV must include `exposure_source`, `outcome`, "
        "`effect_scale`, one finite effect column (`effect_estimate`, "
        "`estimate`, `point_estimate`, `adjusted_effect`, `risk_difference`, "
        "`risk_ratio`, `odds_ratio`, or `hazard_ratio`), and either `ci_low` + "
        "`ci_high` or `standard_error`.\n"
        f"- Its primary row must state exposure_source={requirement.exposure_source!r}, "
        f"outcome={requirement.outcome!r}, and effect_scale={requirement.effect_scale!r}. "
        "Do not substitute chart geometry, prose, or an unregistered side file "
        "for this evidence table.\n"
    )


def preparation_step_issue(step, context):
    try:
        preparation = preparation_for_step(step)
        if preparation is None:
            require_matching_survival_policy(step)
            return None
        if step.scientific_action_id == "prediction.external_validation":
            return (
                "mi_external_validation_model_unavailable" if preparation.missing_data is not None
                else "preparation_external_frozen_pipeline"
            )
        association = association_execution_verdict(step).claimed
        prediction = static_prediction_execution_verdict(step).claimed
        family = step.family_primary_result_requirement
        survival = family is not None and family.analysis_family == "survival"
        if not (association or prediction or survival):
            return "preparation_owner_unsupported"
        require_matching_survival_policy(step)
        if (
            prediction
            and preparation.missing_data is not None
            and static_prediction_bootstrap_spec(step) is not None
        ):
            return "mi_prediction_bootstrap_unsupported"
        missing = preparation.missing_data
        if missing is not None:
            if association:
                requirement = step.model_requirements[0]
                if requirement.baseline_missing_handling is not None:
                    return "preparation_missing_policy_conflict"
                if (
                    missing.strategy == "multiple_imputation"
                    and requirement.analysis_set == "complete_case"
                ):
                    return "preparation_analysis_set_conflict"
                outcome = requirement.outcome
                terms = requirement.model_terms or ()
            elif survival:
                if family.competing_risk_strategy != "none":
                    return "mi_competing_risks_unsupported"
                outcome, terms = family.event_column, family.model_terms or ()
            else:
                outcome, terms = context.target_outcome, ()
            if outcome in {item.name for item in missing.variables}:
                return "mi_outcome_imputation_unsupported"
            known = {item.name for item in context.variables}
            if not set(missing.auxiliaries).issubset(known) or not {
                item.name for item in missing.variables
            }.issubset(known):
                return "mi_column_missing"
            methods = {item.name: item.method for item in missing.variables}
            for term in terms:
                if term.name in methods:
                    expected = (
                        "pmm"
                        if term.coding == "continuous"
                        else "logistic"
                        if len(term.levels or ()) == 2
                        else "polytomous"
                    )
                    if methods[term.name] != expected:
                        return "mi_variable_type_unsupported"
        references = {
            term.name: term.reference_level
            for term in (
                step.model_requirements[0].model_terms or ()
                if association
                else family.model_terms or ()
                if survival
                else ()
            )
        }
        for choice in preparation.scaling_coding:
            if (
                choice.reference_level is not None
                and choice.reference_level != references.get(choice.variable)
            ):
                return "preparation_coding_conflict"
            if prediction and (
                choice.reference_level is not None or choice.spline_knots
            ):
                return "prediction_coding_unsupported"
        if preparation.outliers or preparation.windows:
            from easyicu.concept.provenance import ExportDataProvenance

            from ..methods.missing import database_preparation_status, source_has_raw_values

            captured = (context.cohort.provenance or {}).get("data_provenance")
            provenance = (
                ExportDataProvenance.model_validate(captured) if captured else None
            )
            variables = {item.name: item for item in context.variables}
            for choice in (*preparation.outliers, *preparation.windows):
                variable = variables.get(choice.variable)
                if (
                    variable is None
                    or variable.analysis_window
                    or variable.aggregation_default is not None
                ):
                    return "preparation_raw_values_unavailable"
                status = database_preparation_status(
                    provenance, variable.source_concept
                )
                if not source_has_raw_values(status, context.cohort.database):
                    return "preparation_raw_values_unavailable"
        return None
    except PreparationRefusal as exc:
        return exc.reason_code


__all__ = [
    "FAMILY_RESULT_CONTRACT_FAMILIES",
    "TTE_TRIAL_NOT_CONFIRMED",
    "families_requiring_family_result_contract",
    "family_result_stop_reason",
    "missing_survival_followup",
    "family_primary_result_execution_guide",
    "model_terms_retry_guide",
    "primary_result_contract_guide",
    "validate_required_primary_result",
]
