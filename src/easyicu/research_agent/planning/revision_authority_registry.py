"""How each plan-revision finding is repaired, and what authorises that repair.

A scientific-review finding routed to ``agent_plan_revision`` asks the Planner
to revise the plan.  The revision guard
(``webserver.research_plan_revision.PlanRevisionGuard``) refuses any added
step the review did not itself authorise, so a finding whose repair needs a
step must carry a typed scope the guard recognises.  Otherwise the Planner
follows the finding and is refused as having added an unrequested analysis
(pilot2, Dev9 E1, 0.1.5).

This registry makes the question explicit for every such finding code, so a
new code cannot be added without deciding it:

* ``STRUCTURAL`` -- the repair adds or replaces a step; the finding carries a
  ``structural_remediations`` scope (``publication_readiness``).
* ``BLOCKER_RULE`` -- the repair adds a step the guard admits by its own rule
  (``PlanRevisionGuard._blocker_requires``).
* ``IN_PLACE`` -- the repair edits, regenerates or removes existing steps, or
  binds sources to them; no step is added.
* ``ADVISORY`` -- the finding names optional science (a sensitivity, a figure)
  the guard does not let a revision add; it does not decide approval, and the
  host binds figures itself.
* ``KNOWN_GAP`` -- the repair needs a step and no typed scope exists yet.  Each
  entry is a defect to close, not a decision; the set may only shrink.
"""

from __future__ import annotations

STRUCTURAL = frozenset({
    "ARTICLE_CONTENT_ROLES_INCOMPLETE",
    "DESCRIPTIVE_PRIMARY_SUMMARY_MISSING",
    "PHENOTYPING_OUTCOME_COMPARISON_INCOMPLETE",
    "PRIMARY_DESCRIPTIVE_SUMMARY_SCOPE_UNRESOLVED",
    "REQUESTED_OUTCOME_COVERAGE_INCOMPLETE",
    "STATED_ADJUSTMENT_MISSING",
    "STATED_SUBGROUP_MISSING",
    "ROBUSTNESS_AXES_TOO_NARROW",
    "ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED",
    "ROBUSTNESS_SPECS_NOT_EXECUTABLE",
})
BLOCKER_RULE = frozenset({
    "ACCEPTED_BASELINE_CONTENT_MISSING",
    "MISSING_CATEGORY_WITHOUT_COMPLETE_CASE_SENSITIVITY",
    "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
})
IN_PLACE = frozenset({
    "ACCEPTED_BASELINE_MATERIALIZATION_MISSING",
    "APPLICABLE_METHOD_LAYERS_NOT_BOUND",
    "COHORT_PREDICATE_OUTSIDE_COLUMN_DOMAIN",
    "DESIGN_ANALOGUE_NOT_BOUND_TO_PRIMARY_PLAN",
    "DESCRIPTIVE_INTERVAL_DEPENDENCE_UNRESOLVED",
    "DESCRIPTIVE_INTERVAL_LIMITATION_MISSING",
    "DESCRIPTIVE_POPULATION_SCOPE_UNRESOLVED",
    "DESCRIPTIVE_VARIANCE_DESIGN_CONFLICT",
    "DIRECT_COMPARATOR_NOT_BOUND_TO_PRIMARY_PLAN",
    "DISTRIBUTION_MISSINGNESS_AUTHORITY_INVALID",
    "LITERATURE_DESIGN_ROUTE_NOT_EXPLICIT",
    "LITERATURE_SEARCH_QUERY_NOT_RECORDED",
    "METHOD_SOURCE_DESIGN_ELEMENT_UNSUPPORTED",
    "MODEL_TERM_CODING_CONFLICTS_WITH_DECLARED_DOMAIN",
    "PHENOTYPING_COMPARISON_CONTRACT_INVALID",
    "PHENOTYPING_FIT_ROSTER_INVALID",
    "PLANNER_ADJUSTMENT_PROPOSAL_INCOMPLETE",
    "PLAN_POPULATION_REQUIREMENT_DRIFT",
    "POPULATION_EMPTIES_EXPOSURE_LEVEL",
    "PREDICTION_PREDICTOR_TIMING_UNPROVEN",
    "PREDICTION_RISK_SET_NOT_KEPT",
    "REPEATED_MEASURE_DESIGN_UNRESOLVED",
    "REPEATED_STAY_DEDUP_UNDECLARED",
    "REPEATED_STAY_METHOD_NOT_DECLARED",
    "REVIEWABLE_PLAN_SPECIFICATION_MISSING",
    "ROBUSTNESS_DIAGNOSTIC_DISPLAY_MISMATCH",
    "ROBUSTNESS_OVERRIDE_EVENT_WINDOW_UNREADABLE",
    "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE",
    "SCIENTIFIC_STEP_METHOD_SOURCE_NOT_BOUND",
    "TABLE_ONE_INDEPENDENT_TESTS_IGNORE_REPEATED_UNITS",
    "TRAJECTORY_REPRESENTATION_NOT_LONGITUDINAL",
    "UNADJUSTED_ASSOCIATION_NOT_ARTICLE_GRADE",
})
ADVISORY = frozenset({
    "CONTINUOUS_COVARIATE_FUNCTIONAL_FORM_UNCHECKED",
    "FIGURE_ROLE_COVERAGE_INCOMPLETE",
    "MISSINGNESS_UNEXAMINED_COMPLETE_CASE",
})
KNOWN_GAP = frozenset({
    "REQUESTED_OCCURRENCE_COVERAGE_INCOMPLETE",
})

__all__ = ["ADVISORY", "BLOCKER_RULE", "IN_PLACE", "KNOWN_GAP", "STRUCTURAL"]
