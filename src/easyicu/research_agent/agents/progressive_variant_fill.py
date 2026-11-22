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

from typing import Any

from ..planning.analysis_types import host_authorized_analysis_family
from ..planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
    ProgressiveRobustnessIntent,
)
from ..planning.robustness_independence import (
    filter_model_variable_names,
    panel_row_duplicates_primary,
    robustness_spec_is_independent,
    variant_intent_is_independent,
)
from ..planning.robustness_variant_menu import (
    MAX_HOST_VARIANTS,
    VariantFill,
    build_variant_menu,
)
from ..reporting.article_contract import build_article_analysis_contract
from ..schema import ResearchContext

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
    return filter_model_variable_names(context, deduped)


def fill_foundation_variants(
    materialization: ProgressiveFoundationMaterialization,
    *,
    context: ResearchContext,
    outline: ProgressivePlanOutline,
    on_filled: Any = None,
    min_axes: int = MIN_INDEPENDENT_ROBUSTNESS_AXES,
    limit: int = MAX_HOST_VARIANTS,
    allow_cohort_variants: bool = True,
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
    skipped_unsupported: list[Any] = []
    for entry in menu:
        if len(covered_axes) >= min_axes or len(existing) + len(added) >= limit:
            break
        if not entry.available or entry.intent is None:
            continue
        if not allow_cohort_variants and entry.intent.axis == "cohort":
            skipped_unsupported.append(entry)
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
        if on_filled is not None and skipped_unsupported:
            unavailable = tuple(
                item for item in menu if not item.available
            ) + tuple(skipped_unsupported)
            on_filled(
                VariantFill(
                    foundation=foundation,
                    added=(),
                    unavailable=unavailable,
                    has_independent_variant=bool(covered_axes),
                )
            )
        return materialization
    filled_foundation = foundation.model_copy(
        update={"robustness_intents": [*existing, *added]}
    )
    updated = materialization.model_copy(update={"foundation": filled_foundation})
    if on_filled is not None:
        unavailable = tuple(item for item in menu if not item.available) + tuple(
            skipped_unsupported
        )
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
