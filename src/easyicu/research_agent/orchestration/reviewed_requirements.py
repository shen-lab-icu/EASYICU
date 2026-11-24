"""The reviewed requirement sets a run's configuration binds onto its context.

Owner
-----
A reviewed plan revision can carry three host-accepted requirement sets: the
baseline table's variables, the study population and the analysis inputs.  A
new run binds each onto its research context before the context is sealed.
A resumed run restores its sealed context only when that context already
carries exactly the configured sets; otherwise the set's owner raises its
drift reason.  A study can also carry the target trial its researcher
approved: the run requires its context, new or restored, to compile to the
approved record. After plan generation, the run binds the approved trial's
method switch to the fresh plan. This module also routes a stated baseline
propensity design to its planning owner when no other authority takes priority.
Each planning owner decides its own binding; this module applies them for
:mod:`easyicu.research_agent.pipeline`.
"""

from __future__ import annotations

from ..planning.accepted_analysis_inputs import bind_analysis_inputs
from ..planning.baseline_requirements import bind_baseline_requirements
from ..planning.population_requirements import bind_population_requirements
from ..planning.primary_result_contract import named_propensity_plan
from ..planning.target_trial_configuration import (
    bind_confirmed_target_trial,
    bind_target_trial_method_switch,
)
from ..schema import AnalysisPlan, ResearchContext
from .config import PipelineConfig


def bind_reviewed_requirements(
    context: ResearchContext,
    config: PipelineConfig,
    *,
    restoring: bool = False,
) -> ResearchContext:
    """Bind ``config``'s reviewed requirement sets onto ``context``.

    With ``restoring``, ``context`` is a sealed context being restored: it is
    returned unchanged when it carries exactly the configured sets.  The
    approved trial is compiled on the context as the run built it.
    """

    context = bind_confirmed_target_trial(context, config.bound_target_trial)
    context = bind_baseline_requirements(
        context, config.bound_baseline_requirements, restoring=restoring
    )
    context = bind_population_requirements(
        context, config.bound_population_requirements, restoring=restoring
    )
    from easyicu.databases.research_substitutions import bind_source_substitutions

    context = bind_source_substitutions(context, restoring=restoring)
    return bind_analysis_inputs(
        context, config.bound_analysis_inputs, restoring=restoring
    )


def build_reviewed_propensity_plan(
    context: ResearchContext,
    config: PipelineConfig,
    *,
    has_case_authority: bool,
    required_selection_mode: str | None,
) -> AnalysisPlan | None:
    """Use the stated baseline design only when it owns fresh plan generation."""
    if (
        has_case_authority
        or config.bound_target_trial is not None
        or config.development_stop_after_planner_outline
        or config.development_progressive_resume_checkpoint_path is not None
    ):
        return None
    return named_propensity_plan(context, required_selection_mode=required_selection_mode)


def bind_reviewed_trial_method(plan: AnalysisPlan, config: PipelineConfig) -> AnalysisPlan:
    """Bind the switch receipt from the configured approval to the compiled plan."""
    return bind_target_trial_method_switch(plan, config.bound_target_trial)


__all__ = [
    "bind_reviewed_requirements",
    "bind_reviewed_trial_method",
    "build_reviewed_propensity_plan",
]
