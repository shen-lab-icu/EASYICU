"""The closed ordered-stratified adapter spec a plan step declares.

A leaf owner shared by planning (scientific review coverage) and the
deterministic executor, so planning never imports the execution package.
"""

from __future__ import annotations

from ..contracts.cohort_product_keys import is_closed_cohort_product_key
from ..contracts.ordered_stratified import (
    CONTROLLED_METHOD,
    PARENT_PRODUCT,
    SCIENTIFIC_ACTION_ID,
)
from ..contracts.ordered_stratified_spec import (
    OrderedStratifiedSpec,
    OrderedTrendUnsupported,
    ordered_trend_exposure_term,
    ordered_trend_model_for,
)
from ..schema import AnalysisPlan, AnalysisStep
from .declared_levels import execution_model_requirement

ORDERED_STRATIFIED_PARENT_PRODUCT = PARENT_PRODUCT


def _typed_cohort_input(step: AnalysisStep) -> str:
    values = [value for value in step.inputs if is_closed_cohort_product_key(value)]
    return values[0] if len(values) == 1 else ""


def ordered_stratified_spec_for_step(
    step: AnalysisStep, *, plan: AnalysisPlan
) -> OrderedStratifiedSpec | None:
    """Project one closed adapter spec from same-plan typed declarations."""

    if (
        str(step.method or "").strip().casefold() != CONTROLLED_METHOD
        or step.scientific_action_id != SCIENTIFIC_ACTION_ID
        or not _typed_cohort_input(step)
    ):
        return None
    try:
        position = next(index for index, item in enumerate(plan.steps) if item is step)
    except StopIteration:
        positions = [
            index for index, item in enumerate(plan.steps) if item.step_id == step.step_id
        ]
        if len(positions) != 1:
            return None
        position = positions[0]
    parents = [
        item
        for item in plan.steps[:position]
        if item.planned_analysis_role == "primary"
        and ORDERED_STRATIFIED_PARENT_PRODUCT in item.expected_outputs
        and ORDERED_STRATIFIED_PARENT_PRODUCT in step.inputs
    ]
    if len(parents) != 1:
        return None
    requirements = [
        requirement
        for requirement in parents[0].model_requirements
        if requirement.analysis_role == "primary"
        and requirement.outcome_type == "binary"
        and requirement.required_for_step_success
    ]
    if len(requirements) != 1:
        return None
    # The levels as the primary executes them: host placeholders resolved.
    requirement = execution_model_requirement(parents[0], requirements[0])
    try:
        # The compiler applies the same predicate and stops the plan with
        # progressive_ordered_trend_primary_binding_invalid; only a plan it
        # never judged reaches here with a declaration it refuses.
        exposure_term = ordered_trend_exposure_term(requirement)
        trend_model = ordered_trend_model_for(requirement)
    except OrderedTrendUnsupported:
        return None
    exposure = requirement.exposure_source
    binary_outcome = requirement.outcome
    bare_inputs = [value for value in step.inputs if ":" not in value]
    remaining = [
        value for value in bare_inputs if value not in {exposure, binary_outcome}
    ]
    trend_products = [
        value for value in step.expected_outputs if value.startswith("table:")
    ]
    if (
        exposure not in bare_inputs
        or binary_outcome not in bare_inputs
        or len(remaining) > 1
        or len(trend_products) != 1
    ):
        return None
    levels = list(exposure_term.levels or [])
    return OrderedStratifiedSpec(
        ordered_exposure=exposure,
        ordered_levels=levels,
        cochran_armitage_scores=list(range(len(levels))),
        binary_outcome=binary_outcome,
        continuous_outcome=remaining[0] if remaining else None,
        trend_model=trend_model,
        trend_product=trend_products[0],
    )
