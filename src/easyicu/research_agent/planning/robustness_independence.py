"""Single owner of "can this robustness variant differ from the primary analysis".

Plan-stage host fill (``agents.progressive_variant_fill``) and the
post-execution scientific-maturity audit (``reporting.scientific_maturity``)
both read variant independence from here, so the two layers cannot diverge.
This module sits in the planning layer: it must not import agents, execution
or reporting.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from ..schema import AnalysisPlan, ResearchContext
from .progressive_contract import ProgressiveRobustnessIntent
from .robustness_contract import RobustnessSpec, complete_case_variables
from .robustness_variant_menu import (
    VariantMenuEntry,
    intent_is_independent,
    model_variables_with_missing_values,
)


def filter_model_variable_names(
    context: ResearchContext, names: Sequence[str]
) -> list[str]:
    """Keep statistical model variables, excluding ids, time axes, and conditional event times."""

    deduped = list(
        dict.fromkeys(str(name).strip() for name in names if str(name or "").strip())
    )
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


def evaluate_variant_menu_independence(
    menu: Sequence[VariantMenuEntry],
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    base_cohort: Any = None,
) -> tuple[tuple[VariantMenuEntry, ...], tuple[VariantMenuEntry, ...]]:
    """Split host menu entries into genuinely independent vs unavailable ones.

    An entry that is metadata-available on its own (e.g., ``los_icu`` is
    present with ``n_stays >= 100``) but already subsumed by ``base_cohort``
    cannot differ from the primary analysis and becomes unavailable with
    bilingual reasons so plan-stage fill and review share one verdict.
    """

    independent: list[VariantMenuEntry] = []
    unavailable: list[VariantMenuEntry] = []
    for entry in menu:
        if not entry.available or entry.intent is None:
            unavailable.append(entry)
            continue
        if variant_intent_is_independent(
            entry.intent,
            context,
            model_variables=model_variables,
            base_cohort=base_cohort,
        ):
            independent.append(entry)
            continue
        if entry.kind == "early_stay_exclusion":
            reason_en = (
                "the primary cohort already excludes stays shorter than 24 hours, "
                "so this restriction would repeat the primary analysis"
            )
            reason_zh = "主队列已排除住院不足 24 小时的病例，该限制会与主分析完全相同"
        else:
            reason_en = (
                "this variant is already enforced by the primary analysis and "
                "would repeat the primary estimate"
            )
            reason_zh = "主分析已满足该变体条件，重新拟合会与主分析完全相同"
        unavailable.append(
            VariantMenuEntry(
                kind=entry.kind,
                spec_id=entry.spec_id,
                label_en=entry.label_en,
                label_zh=entry.label_zh,
                intent=None,
                unavailable_en=reason_en,
                unavailable_zh=reason_zh,
            )
        )
    return tuple(independent), tuple(unavailable)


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
                effective_vars = filter_model_variable_names(context, cc_vars)
                if not effective_vars:
                    return False
                if model_variables_with_missing_values(context, effective_vars):
                    return True
                if panel_row is not None:
                    all_explicitly_zero = all(
                        (desc := context.variable(name)) is not None
                        and desc.missingness is not None
                        and int(desc.missingness.n_missing) == 0
                        for name in effective_vars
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


__all__ = [
    "evaluate_variant_menu_independence",
    "filter_model_variable_names",
    "panel_row_duplicates_primary",
    "robustness_spec_is_independent",
    "variant_intent_is_independent",
]
