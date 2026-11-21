"""Host fill and single-owner independence policy for robustness variants.

The Planner owns the scientific outline; the host owns the closed menu of
variants it can state and replay (``planning.robustness_variant_menu``).  When
the article contract requires a robustness role, the host fills available
independent menu entries up to ``MIN_INDEPENDENT_ROBUSTNESS_AXES`` distinct
axes (and at most ``MAX_HOST_VARIANTS`` total intents), never inventing an
unsupported variant and never counting a no-op or primary-duplicating variant
as independent.  When the menu cannot supply another axis, the foundation
compiles as written so plan-stage review and post-execution scientific maturity
keep their typed findings and user-authorisation questions.

Both plan-stage fill and post-execution maturity audit read variant
independence from this module so the two layers cannot diverge.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from ..planning.analysis_types import host_authorized_analysis_family
from ..planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
    ProgressiveRobustnessIntent,
)
from ..planning.robustness_contract import RobustnessSpec, complete_case_variables
from ..planning.robustness_variant_menu import (
    MAX_HOST_VARIANTS,
    VariantFill,
    build_variant_menu,
    intent_is_independent,
    model_variables_with_missing_values,
)
from ..reporting.article_contract import build_article_analysis_contract
from ..schema import AnalysisPlan, ResearchContext

#: Minimum distinct independent robustness axes targeted by host variant fill
#: (aligned with scientific review and scientific maturity audit requirements).
MIN_INDEPENDENT_ROBUSTNESS_AXES = 2


def robustness_intent_required(
    context: ResearchContext,
    *,
    article_context: ResearchContext | None = None,
    outline_analysis_type: str,
    enforce_article_contract: bool,
) -> bool:
    """Whether the article contract for the final study family requires robustness.

    When the study already states a host-authorised family
    (``context.user_preferences.inferred_analysis_family``), prefer that final
    family over the outline's ``analysis_type``; keep the outline's value only
    when no family is stated.
    """

    if not enforce_article_contract:
        return False
    contract_context = article_context or context
    final_family = (
        host_authorized_analysis_family(context)
        or host_authorized_analysis_family(contract_context)
        or outline_analysis_type
    )
    return "robustness" in build_article_analysis_contract(
        contract_context,
        analysis_type=final_family,
    ).required_roles


def primary_model_variable_names(
    outline: ProgressivePlanOutline,
    *,
    context: ResearchContext | None = None,
) -> list[str]:
    """Variables the outline's primary adjusted-association step names.

    When ``context`` is provided, identifiers, time coordinates, and
    conditional event-time columns (not applicable for event-absent rows) are
    excluded so complete-case availability and host complete-case intents bind
    only statistical model fields.
    """

    names: list[str] = []
    for step in outline.steps:
        if step.module_id == "adjusted_association" and step.planned_analysis_role == "primary":
            names.extend(step.variable_names)
    deduped = list(dict.fromkeys(names))
    if context is None:
        return deduped
    id_columns = set(context.cohort.id_columns or ())
    filtered: list[str] = []
    for name in deduped:
        if name in id_columns:
            continue
        descriptor = context.variable(name)
        if descriptor is not None:
            if descriptor.role.value in {"id", "index", "time"}:
                continue
            if (
                descriptor.observation_semantics is not None
                and descriptor.observation_semantics.kind == "conditional_event_time"
            ):
                continue
        filtered.append(name)
    return filtered


def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _predicate_value(predicate: Any) -> Any:
    raw = getattr(predicate, "value", None)
    mode = getattr(raw, "mode", None)
    if mode is not None:
        if mode == "number":
            return raw.number_value
        if mode == "string":
            return raw.string_value
        if mode == "boolean":
            return raw.boolean_value
        if mode == "number_list":
            return tuple(raw.number_list)
        if mode == "string_list":
            return tuple(raw.string_list)
        return None
    if isinstance(raw, list):
        return tuple(raw)
    return raw


def _predicate_subsumed_by_cohort(predicate: Any, base_cohort: Any) -> bool:
    """Whether excluding ``predicate`` drops no rows from ``base_cohort``."""

    if base_cohort is None:
        return False
    concept = str(getattr(predicate, "concept_id", "") or "").strip()
    op = str(getattr(predicate, "op", "") or "").strip()
    value = _predicate_value(predicate)
    if not concept or not op:
        return False
    for existing in getattr(base_cohort, "exclusion", ()) or ():
        if str(getattr(existing, "concept_id", "") or "").strip() != concept:
            continue
        eop = str(getattr(existing, "op", "") or "").strip()
        evalue = _predicate_value(existing)
        if (eop, evalue) == (op, value):
            return True
        if _is_real_number(value) and _is_real_number(evalue):
            t, t0 = float(value), float(evalue)
            if op == "<=" and ((eop == "<=" and t0 >= t) or (eop == "<" and t0 > t)):
                return True
            if op == "<" and eop in {"<=", "<"} and t0 >= t:
                return True
            if op == ">=" and ((eop == ">=" and t0 <= t) or (eop == ">" and t0 < t)):
                return True
            if op == ">" and eop in {">=", ">"} and t0 <= t:
                return True
    for existing in getattr(base_cohort, "inclusion", ()) or ():
        if str(getattr(existing, "concept_id", "") or "").strip() != concept:
            continue
        eop = str(getattr(existing, "op", "") or "").strip()
        evalue = _predicate_value(existing)
        if _is_real_number(value) and _is_real_number(evalue):
            t, t0 = float(value), float(evalue)
            if op == "<=" and ((eop == ">" and t0 >= t) or (eop == ">=" and t0 > t)):
                return True
            if op == "<" and eop in {">=", ">"} and t0 >= t:
                return True
            if op == ">=" and ((eop == "<" and t0 <= t) or (eop == "<=" and t0 < t)):
                return True
            if op == ">" and eop in {"<=", "<"} and t0 <= t:
                return True
    return False


def variant_intent_is_independent(
    intent: ProgressiveRobustnessIntent,
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    base_cohort: Any = None,
) -> bool:
    """Whether a foundation robustness intent can differ from the primary analysis."""

    if not intent_is_independent(intent, context, model_variables=model_variables):
        return False
    if intent.cohort_exclusion and base_cohort is not None:
        if all(
            _predicate_subsumed_by_cohort(predicate, base_cohort)
            for predicate in intent.cohort_exclusion
        ):
            return False
    return True


def panel_row_duplicates_primary(
    row: Mapping[str, Any],
    primary: Optional[Mapping[str, Any]],
) -> bool:
    """Whether one executed robustness-panel row reproduces the primary analysis."""

    if row.get("independent_variant") is False:
        return True
    if primary is None:
        return False
    keys = ("point_estimate", "ci_low", "ci_high")
    try:
        return all(
            math.isclose(
                float(row.get(key)),
                float(primary.get(key)),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            for key in keys
        ) and int(row.get("n") or 0) == int(primary.get("n") or 0)
    except (TypeError, ValueError):
        return False


def robustness_spec_is_independent(
    spec: RobustnessSpec,
    *,
    context: Optional[ResearchContext] = None,
    plan: Optional[AnalysisPlan] = None,
    model_variables: Sequence[str] = (),
    panel_row: Optional[Mapping[str, Any]] = None,
    primary_row: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Single owner deciding whether a compiled robustness spec is independent.

    Shared by plan-stage checks and the post-execution scientific-maturity audit.
    A variant that reproduces the primary cohort, outcome, or sample (e.g., a
    complete-case spec over zero-missing columns or an executed replay matching
    the primary estimate and N / marked ``independent_variant=False``) is never
    counted as an independent variant.
    """

    if panel_row is not None:
        if panel_row_duplicates_primary(panel_row, primary_row):
            return False
        if panel_row.get("converged") is False:
            return False

    base_cohort = plan.cohort if plan is not None else None
    if spec.cohort_override is not None:
        exclusions = tuple(getattr(spec.cohort_override, "exclusion", ()) or ())
        inclusions = tuple(getattr(spec.cohort_override, "inclusion", ()) or ())
        if not exclusions and not inclusions:
            return False
        if base_cohort is not None:
            base_incl_keys = {
                (
                    str(getattr(pred, "concept_id", "") or "").strip(),
                    str(getattr(pred, "op", "") or "").strip(),
                    _predicate_value(pred),
                )
                for pred in (getattr(base_cohort, "inclusion", ()) or ())
            }
            extra_excl = [
                pred
                for pred in exclusions
                if not _predicate_subsumed_by_cohort(pred, base_cohort)
            ]
            extra_incl = [
                pred
                for pred in inclusions
                if (
                    str(getattr(pred, "concept_id", "") or "").strip(),
                    str(getattr(pred, "op", "") or "").strip(),
                    _predicate_value(pred),
                )
                not in base_incl_keys
            ]
            if not extra_excl and not extra_incl:
                return False
        return True

    if isinstance(spec.missing_override, Mapping) and spec.missing_override:
        strategy = str(spec.missing_override.get("strategy") or "").strip().casefold()
        if strategy == "complete_case":
            cc_vars = complete_case_variables(spec)
            if not cc_vars:
                return False
            if context is not None:
                if model_variables_with_missing_values(context, cc_vars):
                    return True
                if panel_row is not None:
                    all_explicitly_zero = all(
                        (desc := context.variable(name)) is not None
                        and desc.missingness is not None
                        and int(desc.missingness.n_missing) == 0
                        for name in cc_vars
                    )
                    return not all_explicitly_zero
                return False
            return True
        if strategy in {"median_imputation", "mean_imputation", "multiple_imputation"}:
            if context is not None:
                names = list(model_variables) or [var.name for var in context.variables]
                if model_variables_with_missing_values(context, names):
                    return True
                return panel_row is not None
            return True
        if strategy == "source_aware_categories_no_imputation":
            return panel_row is not None
        return False

    if isinstance(spec.outcome_override, Mapping) and spec.outcome_override:
        target = str(
            spec.outcome_override.get("column")
            or spec.outcome_override.get("concept_id")
            or spec.outcome_override.get("target")
            or ""
        ).strip()
        if not target:
            return False
        primary_outcomes: set[str] = set()
        if context is not None and str(context.target_outcome or "").strip():
            primary_outcomes.add(str(context.target_outcome).strip())
        if plan is not None:
            for step in plan.steps:
                for requirement in step.model_requirements or ():
                    if requirement.analysis_role == "primary" and str(requirement.outcome or "").strip():
                        primary_outcomes.add(str(requirement.outcome).strip())
        if target in primary_outcomes:
            return False
        if context is not None and context.variable(target) is None and panel_row is None:
            return False
        return True

    return False


def fill_foundation_variants(
    materialization: ProgressiveFoundationMaterialization,
    *,
    context: ResearchContext,
    outline: ProgressivePlanOutline,
    on_filled: Any = None,
    min_axes: int = MIN_INDEPENDENT_ROBUSTNESS_AXES,
    limit: int = MAX_HOST_VARIANTS,
) -> ProgressiveFoundationMaterialization:
    """Return the foundation with available independent variants across distinct axes.

    Planner intents are kept as written, but only intents that can actually
    differ from the primary analysis count toward ``min_axes``.  When fewer than
    ``min_axes`` distinct independent axes are locked, available host-menu
    entries on uncovered axes are added in fixed order up to ``limit`` total
    intents.  Unsupported axes are never invented: if the host menu offers no
    additional independent entry, the foundation is returned unchanged so
    plan-stage review and scientific maturity keep their typed findings.
    """

    model_variables = primary_model_variable_names(outline, context=context)
    if not model_variables:
        return materialization
    foundation = materialization.foundation
    existing = list(foundation.robustness_intents)
    base_cohort = foundation.cohort
    covered_axes = {
        intent.axis
        for intent in existing
        if variant_intent_is_independent(
            intent,
            context,
            model_variables=model_variables,
            base_cohort=base_cohort,
        )
    }
    if len(covered_axes) >= min_axes:
        return materialization
    menu = build_variant_menu(context, model_variables=model_variables)
    present = {item.spec_id for item in existing}
    added: list[ProgressiveRobustnessIntent] = []
    for entry in menu:
        if len(covered_axes) >= min_axes or len(existing) + len(added) >= limit:
            break
        if not entry.available or entry.intent is None:
            continue
        if entry.spec_id in present:
            continue
        if entry.intent.axis in covered_axes:
            continue
        if not variant_intent_is_independent(
            entry.intent,
            context,
            model_variables=model_variables,
            base_cohort=base_cohort,
        ):
            continue
        added.append(entry.intent)
        covered_axes.add(entry.intent.axis)
    if not added:
        return materialization
    filled_foundation = foundation.model_copy(
        update={"robustness_intents": [*existing, *added]}
    )
    updated = materialization.model_copy(update={"foundation": filled_foundation})
    if on_filled is not None:
        unavailable = tuple(item for item in menu if not item.available)
        on_filled(
            VariantFill(
                foundation=filled_foundation,
                added=tuple(item.spec_id for item in added),
                unavailable=unavailable,
                has_independent_variant=bool(covered_axes),
            )
        )
    return updated


__all__ = [
    "MIN_INDEPENDENT_ROBUSTNESS_AXES",
    "fill_foundation_variants",
    "panel_row_duplicates_primary",
    "primary_model_variable_names",
    "robustness_intent_required",
    "robustness_spec_is_independent",
    "variant_intent_is_independent",
]
