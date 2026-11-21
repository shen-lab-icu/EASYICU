"""Host fill of an independent robustness variant into an accepted foundation.

The Planner owns the scientific outline; the host owns the closed menu of
variants it can state and replay (``planning.robustness_variant_menu``).  When
the article contract requires a robustness role and no accepted intent can
differ from the primary analysis, the host adds menu entries; when the menu is
empty the foundation compiles as written and scientific review stops at the
plan card naming what is missing.
"""

from __future__ import annotations

from typing import Any

from ..planning.analysis_types import host_authorized_analysis_family
from ..planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
)
from ..planning.robustness_variant_menu import fill_independent_variants
from ..reporting.article_contract import build_article_analysis_contract
from ..schema import ResearchContext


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


def primary_model_variable_names(outline: ProgressivePlanOutline) -> list[str]:
    """Variables the outline's primary adjusted-association step names."""

    names: list[str] = []
    for step in outline.steps:
        if step.module_id == "adjusted_association" and step.planned_analysis_role == "primary":
            names.extend(step.variable_names)
    return list(dict.fromkeys(names))


def fill_foundation_variants(
    materialization: ProgressiveFoundationMaterialization,
    *,
    context: ResearchContext,
    outline: ProgressivePlanOutline,
    on_filled: Any = None,
) -> ProgressiveFoundationMaterialization:
    """Return the foundation with any available independent variant locked.

    When no independent variant is already locked and the host menu has no
    available entry, the foundation is returned unchanged so compilation
    completes and scientific review can stop at the plan card.
    """

    model_variables = primary_model_variable_names(outline)
    if not model_variables:
        return materialization
    fill = fill_independent_variants(
        materialization.foundation, context, model_variables=model_variables
    )
    if not fill.added:
        return materialization
    updated = materialization.model_copy(update={"foundation": fill.foundation})
    if on_filled is not None:
        on_filled(fill)
    return updated
