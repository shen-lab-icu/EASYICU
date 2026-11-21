"""Host fill of an independent robustness variant into an accepted foundation.

The Planner owns the scientific outline; the host owns the closed menu of
variants it can state and replay (``planning.robustness_variant_menu``).  When
the article contract requires a robustness role and no accepted intent can
differ from the primary analysis, the host adds menu entries; when the menu is
empty it stops before any analysis runs and says what is missing.
"""

from __future__ import annotations

from typing import Any

from ..planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanCompileError,
    ProgressivePlanOutline,
)
from ..planning.robustness_variant_menu import fill_independent_variants
from ..schema import ResearchContext

NO_INDEPENDENT_VARIANT = "progressive_no_independent_robustness_variant"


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
    """Return the foundation with at least one independent variant locked."""

    model_variables = primary_model_variable_names(outline)
    if not model_variables:
        return materialization
    fill = fill_independent_variants(
        materialization.foundation, context, model_variables=model_variables
    )
    if not fill.has_independent_variant:
        reasons = "; ".join(item.unavailable_en for item in fill.unavailable)
        raise ProgressivePlanCompileError(
            NO_INDEPENDENT_VARIANT,
            "the paper for this question cannot show robustness: no sensitivity "
            f"analysis that differs from the primary one is available ({reasons}); "
            "ask for the analysis results only, or add the missing variable",
            path="robustness_intents",
            findings=[
                {
                    "spec_id": item.spec_id,
                    "unavailable_en": item.unavailable_en,
                    "unavailable_zh": item.unavailable_zh,
                }
                for item in fill.unavailable
            ],
        )
    if not fill.added:
        return materialization
    updated = materialization.model_copy(update={"foundation": fill.foundation})
    if on_filled is not None:
        on_filled(fill)
    return updated
