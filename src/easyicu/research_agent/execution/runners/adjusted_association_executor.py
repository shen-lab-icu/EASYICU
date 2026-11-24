"""Deterministic owner for a fully declared adjusted-association model.

``table:adjusted_association_estimates`` is the most frequently declared product
no deterministic owner could emit -- 233 of 1812 recorded real steps, 175 of
them declaring exactly one model requirement -- and it is the paper's primary
result.  Until now the LLM coder wrote it every time, and the accumulated
repair guidance in ``plan_utils`` records how that went: a script that dropped
the whole cohort by numeric-coercing ``sex`` before dummy encoding, object-dtype
design matrices handed to statsmodels, and contracts "satisfied" with a null
estimate.

Nothing here decides science.  The planner fixes the outcome, exact estimator,
exposure, adjustment set, and the coding/levels/reference/transform of every
model term.  This executor claims the step only when every one of those is
declared, and computes exactly what was declared.

The fit is ``robustness.estimators.fit_estimator``, which the robustness panel
already uses: it drops incomplete rows, refuses a rank-deficient design rather
than silently dropping a declared predictor, refuses a non-binary outcome for a
logistic family, and reports non-convergence instead of a number.  Reusing it
means the primary estimate and its robustness variants come from one
implementation, so a disagreement between them is a real disagreement rather
than two estimators drifting apart.

The emitted table's shape is not invented here: ``execution/output_files.py::
bind_primary_output`` already reads this product and requires exactly one row
whose ``fit_status`` is ``fitted`` with finite ``estimate``/``ci_low``/
``ci_high``, and reads ``effect_scale`` and ``exposure``.  That reader is the
contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
import os
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ...authority.declared_levels import execution_model_requirement
from ...authority.plausibility import FlagOnlyPlausibilityScope
from ...contracts.association_execution import (
    AdjustedModelNonEstimability,
    AdjustedModelReason,
    association_estimator_kind,
    association_execution_verdict,
)
from ...contracts.dependence import (
    PatientGroupResolutionError,
    PlannedDependenceRequirement,
    resolve_patient_groups,
)
from ...contracts.host_scaffold import HostScaffoldedScript
from ...contracts.model_terms import (
    ModelTermSpec,
    serialise_model_terms,
    validate_model_term_roster,
)
from ...contracts.model_tokens import (
    ADJUSTED_ASSOCIATION_ANALYSIS_KIND,
    ASSOCIATION_LOGIT_ESTIMATOR,
    ASSOCIATION_OLS_ESTIMATOR,
    ASSOCIATION_RR_ESTIMATOR,
    canonical_association_method,
)
from ...contracts.ownership_verdict import OwnershipVerdict
from easyicu.concept.free_days import derive_free_days
from ...contracts.model_terms import OUTCOME_RUNTIME_KINDS, OutcomeDefinition
from ...methods.ordered_trends import fit_outcome_model
from ..model_matrix import ModelTermCompilationError, primary_model_rows
from ...robustness.estimators import fit_estimator
from ...schema import (
    PLANNED_MODEL_REQUIREMENTS_OUTPUT,
    PLANNED_MODEL_REQUIREMENTS_OUTPUT_KIND,
    AnalysisStep,
    PlannedModelRequirement,
)
from ...numeric_scalars import coerce_optional_finite_float as _finite
from ...contracts.model_terms import DataPreparationPlan, PreparationRefusal, preparation_for_step
from ..model_matrix import (
    compile_prepared_terms, fit_association_missing_data, prepare_analysis_frame, write_preparation_receipt,
)
from .plausibility_receipt import render_standard_plausibility_receipt_code
from .typed_input_binding import load_step_cohort_frame, sole_typed_cohort_input

__all__ = [
    "ADJUSTED_ASSOCIATION_ANALYSIS_KIND",
    "ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS",
    "ADJUSTED_ASSOCIATION_OUTPUT",
    "AdjustedAssociationError",
    "adjusted_association_executor_code",
    "adjusted_association_executor_owns_step",
    "adjusted_association_executor_scaffold",
    "adjusted_association_executor_verdict",
    "run_adjusted_association_from_env",
]

ADJUSTED_ASSOCIATION_OUTPUT = (
    f"{PLANNED_MODEL_REQUIREMENTS_OUTPUT_KIND}:{PLANNED_MODEL_REQUIREMENTS_OUTPUT}"
)

_TABLE_FILENAME = "adjusted_association_estimates.csv"

#: The exact header. The first six are what ``bind_primary_output`` reads; the
#: rest let a reader see what was fitted without opening the plan.
ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS = (
    "fit_status",
    "estimate",
    "ci_low",
    "ci_high",
    "effect_scale",
    "exposure",
    # --- which model these rows came from -----------------------------------
    # ``model_id`` is the identity this step's own model contract publishes and
    # the first column of its sibling coefficient table.  A reader that has
    # only the product name ``adjusted_association_estimates`` cannot tell
    # whether these rows are the primary, a secondary or a sensitivity
    # estimate; the figure-lineage reader answers that by matching this column
    # against the parent's ``model_contracts``, and with no such column it
    # inherits no estimand tier and a primary result figure fails its own
    # effect obligation.  ``requirement_id`` answers a different question --
    # which planned requirement these rows satisfy -- and the contract
    # publishes both for the same reason.
    "model_id",
    "requirement_id",
    "outcome",
    "covariates",
    "estimator_kind",
    # Which row the study designated primary. `MODEL_CONTRACT_FIELDS` has
    # carried this all along and this executor writes it into the step summary's
    # model contract; the TABLE did not carry it, and the figure step that
    # consumes `table:adjusted_association_estimates` declares its role-column
    # contract on the table, not on the contract.
    #
    # MEASURED (e2 lactate, 9 of 11 steps): step
    # 06_lactate_mortality_association_figure was refused with
    # `artifact_consumption_contract_invalid: role column 'analysis_role' is
    # absent from the verified schema`. Step 05 produced the table through this
    # executor and reported ok; the value sat in the requirement object the
    # executor was already holding, and it writes that same value into the
    # sibling table a hundred lines below. `analysis_set` is a different field
    # -- which population -- not a spelling of this one, so nothing covered.
    "analysis_role",
    "analysis_set",
    "n",
    "n_events",
    "outcome_proportion",
    "standard_error",
    "variance_estimator",
    "cluster_count",
    "notes",
    # --- the contrast this row reports -------------------------------------
    # A binary or continuous exposure has one contrast and one row, so these
    # describe it rather than change it: ``exposure_level`` and
    # ``reference_level`` are empty and ``is_primary_contrast`` is true.
    #
    # A CATEGORICAL OR ORDINAL exposure has one row per non-reference level,
    # and that is why these columns exist. A four-level AKI stage is three
    # contrasts, not one number, and collapsing it to a single term reports a
    # per-unit trend under the name of a stage comparison -- a different
    # scientific quantity carrying the declared estimand's label.
    #
    # ``is_primary_contrast`` marks the row the manuscript quotes. With more
    # than two levels that choice is the planner's (highest stage against the
    # reference? each adjacent step?), so the host reads the mark instead of
    # taking a row position, and every consumer -- the primary-output binding,
    # the robustness replay, the figure -- reads the same one.
    "exposure_level",
    "reference_level",
    "contrast",
    "is_primary_contrast",
)

_COEFFICIENT_FILENAME = "adjusted_association_coefficients.csv"

#: The exact header ``PrimaryModelContractValidator`` reads.  Every fitted
#: primary-association model owes a term-level table: the one-row estimates
#: product answers "what is the effect", and this one answers "of what, adjusted
#: for what" -- the question a reader has to be able to check against the plan.
#:
#: ``estimate`` is the effect on ``effect_scale`` -- an odds ratio for a
#: logistic fit.  The validator's own message calls this column
#: ``estimate_or_odds_ratio``, which is a description of the value rather than a
#: name it accepts: its reader takes ``estimate``, ``odds_ratio`` or ``or``.
#: One always-correct, self-describing name beats a header that changes shape
#: with the family.
ADJUSTED_ASSOCIATION_COEFFICIENT_COLUMNS = (
    "model_id",
    "term",
    "term_role",
    "source_variable",
    "estimate",
    "ci_low",
    "ci_high",
    "standard_error",
    "effect_scale",
)

#: The fields ``PrimaryModelContractValidator`` fixes for every model contract.
#: The emitted record also echoes the plan's ``requirement_id``, ``outcome``,
#: ``outcome_type`` and ``method_family``, which is how the validator matches a
#: contract to the requirement it answers.
MODEL_CONTRACT_FIELDS = (
    "model_id",
    "exposure_source",
    "exposure_expression",
    "exposure_role",
    "analysis_role",
    "analysis_set",
    "baseline_missing_policy",
    "n",
    "event_n",
    "fit_status",
    "converged",
    "separation_detected",
    "penalized",
    "fit_method",
)

#: ``fit_estimator`` drops any row with a missing predictor or outcome before
#: fitting, which is exactly this policy under the validator's vocabulary.
_BASELINE_MISSING_POLICY = "drop_missing_baseline"
_MISSING_CATEGORY_POLICY = "explicit_missing_category"

_FIT_METHODS = {
    **{kind: method for method, kind in OUTCOME_RUNTIME_KINDS.items()},
    "logistic": ASSOCIATION_LOGIT_ESTIMATOR,
    "linear": ASSOCIATION_OLS_ESTIMATOR,
    "glm_poisson": ASSOCIATION_RR_ESTIMATOR,
}


class AdjustedAssociationError(RuntimeError):
    """The declared model could not be fitted as declared."""

    def __init__(self, message: str, *, code: str | None = None, database: str | None = None):
        self.code, self.database = code, database
        super().__init__(message)


def _requirement(step: AnalysisStep) -> Optional[PlannedModelRequirement]:
    requirements = list(step.model_requirements or [])
    return requirements[0] if len(requirements) == 1 else None


def _estimator_kind(requirement: PlannedModelRequirement) -> str:
    """Delegate to the shared claim boundary.

    This rule used to live here alone, which is how the capability registry and
    plan validation could answer "deterministic" for a GLM-binomial contract
    this owner declines.  ``contracts.association_execution`` is now the single
    statement of what is implemented; see its module docstring.
    """

    return association_estimator_kind(requirement)


def _effect_scale(kind: str) -> str:
    return {"logistic": "odds_ratio", "glm_poisson": "risk_ratio", "linear": "coefficient",
            "proportional_odds": "common_odds_ratio", "count_poisson": "rate_ratio",
            "negative_binomial": "rate_ratio"}[kind]


def adjusted_association_executor_verdict(step: AnalysisStep) -> OwnershipVerdict:
    """Delegate to the shared claim boundary in ``contracts``.

    The clauses moved to :func:`...contracts.association_execution
    .association_execution_verdict` unchanged.  They had to move because plan
    validation, the capability registry and readiness all need this same
    answer, and while it lived in an execution runner each of them re-derived
    an approximation of it -- which is how a GLM-binomial contract was labelled
    a deterministic host capability and then executed by the LLM coder.
    """

    return association_execution_verdict(step)


def adjusted_association_executor_owns_step(step: AnalysisStep) -> bool:
    """Bool view of :func:`adjusted_association_executor_verdict`.

    It delegates rather than re-testing the clauses: two copies of one
    ownership rule drifting apart is the defect shape this package keeps
    paying for.
    """

    return adjusted_association_executor_verdict(step).claimed


def adjusted_association_executor_scaffold(
    step: AnalysisStep,
    *,
    plausibility_scope: Optional[FlagOnlyPlausibilityScope] = None,
) -> HostScaffoldedScript:
    """A scaffold with **no agent region at all**, and that is the point.

    Everything this step does is fixed by the plan, so there is nothing for a
    model to write.  An earlier draft put the call in the body and kept the
    declared values in the prologue, which looks safe and is not: a contract
    repair rewriting the body could call the same host function with a
    different exposure or a shorter adjustment set, and the sealed declaration
    above it would sit there unread.  Protecting the *values* is worthless if
    the *call* is editable.

    So the body is empty and every byte is host property.  Any edit at all
    makes ``host_regions_intact`` false, which is the correct answer for a step
    the host computes entirely -- and the state fresh17 step 07 should have
    been in when the host handed its own robustness draft to the model.
    """

    if not adjusted_association_executor_owns_step(step):
        raise ValueError("The step is not owned by the adjusted-association executor")
    if plausibility_scope is not None:
        plausibility_scope.require_step(step.step_id)
    requirement = _requirement(step)
    assert requirement is not None
    # The declaration as it must EXECUTE.  A categorical level set arrives in
    # the host's own opaque placeholders whenever the Planner was told the
    # column's cardinality and not its values, and only the host can put the
    # levels back.  Reading ``requirement`` directly here is what handed the
    # sandbox four placeholders and a cohort holding 0/1/2/3.
    requirement = execution_model_requirement(step, requirement)
    kind = _estimator_kind(requirement)
    typed_cohort_input = sole_typed_cohort_input(step)
    # Only a declared policy adds a line, so every legacy script is unchanged.
    missing_handling = requirement.baseline_missing_handling
    declared_missing = (
        "\n        declared_model[\"missing_category_covariates\"] = "
        f"{list(missing_handling.covariates)!r}"
        if missing_handling is not None
        else ""
    )
    if requirement.outcome_definition is not None:
        declared_missing += (
            '\n        declared_model["outcome_definition"] = '
            + repr(requirement.outcome_definition.model_dump(mode="json"))
        )
    preparation = preparation_for_step(step)
    if preparation is not None:
        declared_missing += "\n        declared_model[\"data_preparation\"] = " + repr(preparation.model_dump(mode="json"))
    if requirement.optional_covariates:
        declared_missing += "\n        declared_model[\"optional_covariates\"] = " + repr(requirement.optional_covariates)
    receipt_code = (
        render_standard_plausibility_receipt_code(
            plausibility_scope, frame_name="frame"
        )
        if plausibility_scope is not None and plausibility_scope.expected_columns
        else ""
    )

    prologue = textwrap.dedent(
        f"""
        import json
        import os
        from pathlib import Path

        from easyicu.research_agent.execution.runners.adjusted_association_executor import (
            run_adjusted_association_from_env,
        )
        from easyicu.research_agent.execution.runners.typed_input_binding import (
            load_step_cohort_frame,
        )

        typed_cohort_input = {typed_cohort_input!r}
        declared_model = {{
            "requirement_id": {requirement.requirement_id!r},
            "exposure": {requirement.exposure_source!r},
            "outcome": {requirement.outcome!r},
            "covariates": {list(requirement.covariates)!r},
            "estimator_kind": {kind!r},
            "analysis_set": {requirement.analysis_set!r},
            "analysis_role": {requirement.analysis_role!r},
            "method_family": {requirement.method_family!r},
            "model_terms": {serialise_model_terms(requirement.model_terms or ())!r},
            "primary_contrast_level": {requirement.primary_contrast_level!r},
            "dependence": {requirement.dependence.model_dump(mode="json") if requirement.dependence is not None else None!r},
        }}{declared_missing}

        frame, cohort_path = load_step_cohort_frame(
            typed_cohort_input=typed_cohort_input,
        )
        """
    ).strip()
    if receipt_code:
        prologue = prologue + "\n\n" + receipt_code.strip()
    # The call is host property too. Sealing the declared values while leaving
    # the call editable would let a repair pass a different exposure to the
    # same function with the sealed declaration sitting unread above it.
    prologue = (
        prologue
        + "\n\n"
        + textwrap.dedent(
            """
        summary = run_adjusted_association_from_env(
            frame=frame,
            cohort_path=cohort_path,
            typed_cohort_input=typed_cohort_input,
            emit_step_summary=False,
            complete_non_estimable=True,
            **declared_model,
        )
        """
        ).strip()
    )

    epilogue_lines = [
        'out_dir = Path(os.environ["STEP_OUT_DIR"])',
        "out_dir.mkdir(parents=True, exist_ok=True)",
    ]
    if receipt_code:
        epilogue_lines.append('summary["plausibility_audit"] = plausibility_audit')
    epilogue_lines += [
        '(out_dir / "step_summary.json").write_text(',
        "    json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),",
        '    encoding="utf-8",',
        ")",
        'if summary.get("estimable") is not False:',
        "    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))",
    ]

    return HostScaffoldedScript(
        prologue=prologue,
        body="",
        epilogue="\n".join(epilogue_lines),
    )


def adjusted_association_executor_code(
    step: AnalysisStep,
    *,
    plausibility_scope: Optional[FlagOnlyPlausibilityScope] = None,
) -> str:
    """Return the sandbox entrypoint for the exact declared model."""

    return adjusted_association_executor_scaffold(
        step,
        plausibility_scope=plausibility_scope,
    ).assembled()


def _coefficient_rows(
    terms: Sequence[Any],
    *,
    model_id: str,
    exposure: str,
    adjustment: Sequence[str],
    effect_scale: str,
    exposure_contrast_columns: Sequence[str] = (),
    availability_columns: Optional[Mapping[str, str]] = None,
    effect_modifiers: Sequence[str] = (),
) -> list[Dict[str, Any]]:
    """Label each fitted coefficient by the role the plan gave its source.

    The role is read off the declaration, never off the term's name: the
    exposure is the exposure because the model requirement says so, and an
    adjustment column is one because it is in the declared adjustment set.  A
    term whose source is in neither would mean the design and the declaration
    disagree, which the caller refuses rather than labels.
    """

    adjustment_set = {str(name) for name in adjustment}
    # A treatment-coded exposure reaches the fit as one indicator per level, so
    # the estimator reports each indicator's own name as its source. The
    # declared contrast columns are the exposure -- the host built them from it
    # -- and saying so here is not name-matching: the set comes from the
    # declaration, so a column the plan did not declare still has no role and
    # is still refused.
    contrast_columns = {str(name) for name in (exposure_contrast_columns or ())}
    availability_columns = dict(availability_columns or {})
    rows: list[Dict[str, Any]] = []
    for term in terms:
        source = str(term.source_variable)
        if term.term == "const":
            role = "intercept"
        elif str(term.term) in availability_columns:
            # The unmeasured state of a declared covariate: an adjustment
            # term, but not that covariate's value, so readers can tell them
            # apart.
            role = "availability"
            source = availability_columns[str(term.term)]
        elif source == exposure or source in contrast_columns:
            role = "exposure"
            # A treatment-coded indicator IS the exposure, encoded -- and the
            # primary-model contract reads ``source_variable`` as "the unique
            # original authoritative cohort column", allowing ``term`` itself
            # to be "an encoded or transformed design column".
            # ``<exposure>__is_<level>`` is a design column the host built and
            # no cohort carries, so reporting it as the source made every
            # contrast unresolvable: canary13's step 08 was computed correctly
            # by this owner and then refused by that contract, three issues for
            # three stages, over a name rather than a number.
            source = exposure
        elif source in adjustment_set:
            role = "adjustment"
        elif source in effect_modifiers:
            role = "effect_modifier"
        else:
            raise AdjustedAssociationError(
                f"fitted design term {term.term!r} came from {source!r}, which "
                "is neither the declared exposure nor a declared covariate"
            )
        rows.append(
            {
                "model_id": model_id,
                "term": str(term.term),
                "term_role": role,
                "source_variable": source,
                "estimate": _finite(term.estimate),
                "ci_low": _finite(term.ci_low),
                "ci_high": _finite(term.ci_high),
                "standard_error": _finite(term.se),
                "effect_scale": effect_scale,
            }
        )
    return rows


@dataclass(frozen=True, slots=True)
class _DeclaredContrasts:
    """The level set a categorical exposure was declared with."""

    levels: Tuple[str, ...]
    reference: str
    primary: str

    @property
    def contrast_levels(self) -> Tuple[str, ...]:
        return tuple(level for level in self.levels if level != self.reference)


def _contrast_column(exposure: str, level: str) -> str:
    """The design-matrix name for one level's indicator."""

    return f"{exposure}__is_{level}"


def _contrast_rows(
    terms: Sequence[Any],
    *,
    shared: Dict[str, Any],
    exposure: str,
    contrasts: _DeclaredContrasts,
    requirement_id: str,
) -> List[Dict[str, Any]]:
    """One estimates row per declared contrast, in the declared level order.

    Every row comes from the SAME fit, so the contrasts are mutually adjusted
    exactly as the declared model says. A contrast the fit did not return, or
    one it returned without a usable interval, raises rather than being written
    as a null row: an ordinal gradient with a hole in it is not a weaker
    gradient, it is a different one, and a reader comparing stages would not
    see that the missing stage was never estimated.
    """

    by_term = {str(item.term): item for item in terms}
    rows: List[Dict[str, Any]] = []
    for level in contrasts.contrast_levels:
        name = _contrast_column(exposure, level)
        term = by_term.get(name)
        estimate = _finite(getattr(term, "estimate", None)) if term else None
        low = _finite(getattr(term, "ci_low", None)) if term else None
        high = _finite(getattr(term, "ci_high", None)) if term else None
        if estimate is None or low is None or high is None:
            raise AdjustedAssociationError(
                f"declared model {requirement_id!r} returned no usable estimate "
                f"for the contrast {level!r} vs {contrasts.reference!r}; a "
                "gradient missing one of its levels is not the declared model"
            )
        rows.append(
            {
                **shared,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "standard_error": _finite(getattr(term, "se", None)),
                "exposure_level": level,
                "reference_level": contrasts.reference,
                "contrast": f"{level} vs {contrasts.reference}",
                "is_primary_contrast": level == contrasts.primary,
            }
        )
    if sum(1 for row in rows if row["is_primary_contrast"]) != 1:
        raise AdjustedAssociationError(
            "exactly one contrast must carry the primary mark the manuscript quotes"
        )
    return rows


def _cluster_groups(
    *,
    frame: Any,
    dependence: PlannedDependenceRequirement | None,
    require_multiple_groups: bool = True,
) -> tuple[Any, str]:
    """Return runtime groups from the exact plan declaration.

    The derivation is intentionally closed.  In particular, the executor does
    not search for id-like columns or parse a naming convention that the plan
    did not carry.  Malformed composite identities fail before any model output
    is written.
    """

    if dependence is None:
        return None, "model_based"
    source = dependence.group_source
    if source not in frame.columns:
        raise AdjustedAssociationError(
            f"declared cluster group source {source!r} is absent from the bound cohort"
        )
    series = frame[source]
    if bool(series.isna().any()):
        raise AdjustedAssociationError(
            f"declared cluster group source {source!r} contains missing values"
        )
    try:
        resolved = resolve_patient_groups(
            series.astype("object").tolist(),
            requirement=dependence,
            require_multiple_groups=require_multiple_groups,
        )
    except PatientGroupResolutionError as exc:
        raise AdjustedAssociationError(str(exc)) from exc
    groups = series.astype("object").copy()
    groups.iloc[:] = list(resolved.groups)
    return groups, dependence.variance_estimator


def _separated_binary_design(design: Any, outcome: Any) -> bool:
    """Test for a separating direction, including a boundary with ties."""
    import numpy as np
    from scipy.optimize import linprog

    matrix = np.column_stack((np.ones(len(design)), design.to_numpy(dtype=float)))
    matrix /= np.maximum(1.0, np.abs(matrix).max(axis=0))
    signed = matrix * (2.0 * outcome.to_numpy(dtype=float)[:, None] - 1.0)
    result = linprog(-signed.mean(axis=0), A_ub=-signed, b_ub=np.zeros(len(design)),
                     bounds=(-1, 1), method="highs")
    if not result.success:
        raise AdjustedAssociationError("binary design separation could not be adjudicated")
    return float(-result.fun) > 1e-9


def _pre_fit_reason(kind: str, design: Any, outcome: Any, groups: Any) -> AdjustedModelReason | None:
    parameters = _design_parameter_count(kind, design, outcome)
    if kind in {"logistic", "glm_poisson"}:
        if not outcome.isin((0, 1)).all():
            raise AdjustedAssociationError("declared binary outcome is not coded 0/1")
        # Use the smaller outcome class and the realized design, including its intercept.
        if min(int(outcome.sum()), int(len(outcome) - outcome.sum())) < parameters:
            return "adjusted_model_not_estimable_insufficient_events"
    if groups is not None and groups.nunique() <= parameters:
        return "adjusted_model_not_estimable_singular_cluster_covariance"
    return None


def _design_parameter_count(kind: str, design: Any, outcome: Any) -> int:
    if kind == "proportional_odds":
        return design.shape[1] + outcome.nunique() - 1
    return design.shape[1] + (2 if kind == "negative_binomial" else 1)


def _post_fit_reason(kind: str, result: Any, design: Any, outcome: Any, groups: Any) -> AdjustedModelReason | None:
    import numpy as np

    notes = (result.notes or "").casefold()
    if kind == "logistic" and (
        result.separation_detected or "separation" in notes or not result.converged
    ) and _separated_binary_design(design, outcome):
        return "adjusted_model_not_estimable_separation"
    if groups is not None:
        covariance = np.asarray(getattr(result, "coefficient_covariance", ()))
        if (
            covariance.size and (
                not np.isfinite(covariance).all()
                or np.linalg.matrix_rank(covariance, hermitian=True) < covariance.shape[0]
            )
        ) or ("singular matrix" in notes and np.linalg.matrix_rank(
            np.column_stack((np.ones(len(design)), design.to_numpy(dtype=float)))
        ) == design.shape[1] + 1):
            return "adjusted_model_not_estimable_singular_cluster_covariance"
    if not result.converged and ("did not converge" in notes or "nonconver" in notes):
        return "adjusted_model_not_estimable_nonconvergence"
    return None


def _reduced_fit(
    *, optional_covariates: Sequence[str], design: Any, outcome: Any, groups: Any,
    focal_term: str, sources: Mapping[str, str], variance_estimator: str,
) -> dict[str, Any]:
    retained = [column for column in design if sources.get(column) not in optional_covariates]
    reduced = design[retained]
    receipt: dict[str, Any] = {
        "method": "prespecified_reduced_logistic",
        "analysis_role": "sensitivity",
        "dropped_covariates": list(optional_covariates),
        "status": "not_estimable",
    }
    reason = _pre_fit_reason("logistic", reduced, outcome, groups)
    if reason is None:
        fit = fit_estimator(cohort=None, X=reduced, y=outcome, kind="logistic", term=focal_term,
                            source_by_design_column=sources, variance_estimator=variance_estimator,
                            cluster_groups=groups)
        reason = _post_fit_reason("logistic", fit, reduced, outcome, groups)
        estimate, low, high = (_finite(value) for value in (fit.point_estimate, fit.ci_low, fit.ci_high))
        if reason is None and fit.converged and not fit.separation_detected and None not in (estimate, low, high):
            return {**receipt, "status": "estimated", "effect_scale": "odds_ratio",
                    "point": estimate, "interval": [low, high]}
    return {**receipt, "reason_code": reason or "adjusted_model_reduced_fit_unavailable"}


def _non_estimable_summary(
    *, reason: AdjustedModelReason, requirement_id: str, analysis_role: str, design: Any,
    outcome: Any, groups: Any, kind: str, repair: dict[str, Any] | None,
) -> Dict[str, Any]:
    receipt = AdjustedModelNonEstimability(
        requirement_id=requirement_id, analysis_role=analysis_role, reason_code=reason,
        analyzed_rows=len(design), outcome_events=int(outcome.sum()) if kind in {"logistic", "glm_poisson"} else None,
        design_parameters=_design_parameter_count(kind, design, outcome),
        cluster_groups=int(groups.nunique()) if groups is not None else None,
        bounded_repair=repair,
    )
    return {"status": "ok", "estimable": False, "reason_code": reason,
            "non_estimability": receipt.model_dump(mode="json"), "output_files": {}}


class _AdjustedModelNotEstimable(PreparationRefusal):
    """Carry the exact fit receipt through the registered preparation path."""

    def __init__(self, summary: Dict[str, Any]) -> None:
        self.summary = summary
        super().__init__(summary["reason_code"], "The declared adjusted model has no estimate.")


def _fit_estimable_design(fit, *, requirement_id, analysis_role, optional_covariates, **options):
    import pandas as pd

    design, outcome, kind, groups = (options[key] for key in ("X", "y", "kind", "cluster_groups"))
    if kind in {"logistic", "glm_poisson"}:
        outcome = pd.to_numeric(outcome, errors="coerce")
    reason = _pre_fit_reason(kind, design, outcome, groups)
    if reason is None:
        try:
            result = fit(**options)
        except ValueError as exc:
            if str(exc) != "declared outcome model did not converge":
                raise
            reason = "adjusted_model_not_estimable_nonconvergence"
        else:
            reason = _post_fit_reason(kind, result, design, outcome, groups)
            if reason is None:
                return result
    repair = _reduced_fit(
        optional_covariates=optional_covariates, design=design, outcome=outcome, groups=groups,
        focal_term=options["term"], sources=options["source_by_design_column"],
        variance_estimator=options["variance_estimator"],
    ) if optional_covariates else None
    raise _AdjustedModelNotEstimable(_non_estimable_summary(
        reason=reason, requirement_id=requirement_id, analysis_role=analysis_role,
        design=design, outcome=outcome, groups=groups, kind=kind, repair=repair,
    ))


def run_adjusted_association_from_env(
    *,
    requirement_id: str,
    exposure: str,
    outcome: str,
    covariates: Sequence[str],
    model_terms: Sequence[ModelTermSpec | Dict[str, Any]],
    estimator_kind: str,
    analysis_set: str,
    analysis_role: str,
    method_family: str,
    outcome_definition: Any = None,
    primary_contrast_level: Optional[str] = None,
    dependence: PlannedDependenceRequirement | Dict[str, Any] | None = None,
    missing_category_covariates: Sequence[str] = (),
    missing_category_term_groups: Optional[Mapping[str, str]] = None,
    typed_cohort_input: Optional[str] = None,
    frame: Any = None,
    cohort_path: Any = None,
    emit_step_summary: bool = True,
    output_dir: Any = None,
    data_preparation: DataPreparationPlan | Dict[str, Any] | None = None,
    complete_non_estimable: bool = False,
    optional_covariates: Sequence[str] = (),
) -> Dict[str, Any]:
    """Fit the declared model and write the estimates table.

    One row for a binary or continuous exposure; one row per non-reference
    level when the planner declared a categorical or ordinal one. The declared
    ``primary_contrast_level`` is the row every downstream consumer reads as
    the headline -- see the column block above for why that is declared rather
    than inferred.

    The registered runner may complete with an explicit non-estimability
    receipt. Fit-configuration and input errors still raise.
    """

    import pandas as pd  # local data-frame operations

    if frame is None:
        frame, cohort_path = load_step_cohort_frame(
            typed_cohort_input=typed_cohort_input
        )
    try:
        frame, parsed_outcome, derivation_audit = prepare_outcome(
            frame, outcome=outcome, kind=estimator_kind, definition=outcome_definition,
        )
    except ValueError as exc:
        raise AdjustedAssociationError(str(exc), code=getattr(exc, "code", None),
                                       database=getattr(exc, "database", None)) from exc
    preparation = (data_preparation if isinstance(data_preparation, DataPreparationPlan)
                   else DataPreparationPlan.model_validate(data_preparation) if data_preparation is not None else None)
    preparation_execution, imputation_diagnostics, missing_sensitivity = {}, None, None
    if preparation is not None:
        if missing_category_covariates and preparation.missing_data is not None:
            raise PreparationRefusal("preparation_missing_policy_conflict", "MI/complete-case choices cannot combine with missing-category coding")
        frame, preparation_execution = prepare_analysis_frame(frame, preparation, run_dir=os.environ.get("EASYICU_RUN_DIR"))
    canonical_method = canonical_association_method(method_family)
    expected_method = _FIT_METHODS.get(estimator_kind)
    if expected_method is None or canonical_method != expected_method:
        raise AdjustedAssociationError(
            f"declared estimator {canonical_method!r} does not exactly dispatch "
            f"to runtime kind {estimator_kind!r}"
        )
    try:
        parsed_dependence = (
            dependence
            if isinstance(dependence, PlannedDependenceRequirement)
            else PlannedDependenceRequirement.model_validate(dependence)
            if dependence is not None
            else None
        )
    except ValueError as exc:
        raise AdjustedAssociationError(
            "declared dependence contract is invalid: " + str(exc)
        ) from exc
    parsed_terms = [
        item if isinstance(item, ModelTermSpec) else ModelTermSpec.model_validate(item)
        for item in model_terms
    ]
    try:
        exposure_term, adjustment_terms = validate_model_term_roster(
            terms=parsed_terms,
            exposure=exposure,
            covariates=covariates,
        )
    except ValueError as exc:
        raise AdjustedAssociationError(
            "declared model term roster is invalid: " + str(exc)
        ) from exc
    adjustment = [item.name for item in adjustment_terms]
    if optional_covariates and (
        not complete_non_estimable or estimator_kind != "logistic"
        or not set(optional_covariates) < set(adjustment)
        or len(set(optional_covariates)) != len(optional_covariates)
    ):
        raise AdjustedAssociationError("invalid prespecified reduced logistic adjustment set")
    needed = [outcome, *[item.name for item in parsed_terms]]
    if parsed_outcome is not None and parsed_outcome.count:
        needed.extend(parsed_outcome.input_columns)
    if preparation is not None and preparation.missing_data is not None:
        needed.extend(preparation.missing_data.auxiliaries)
    if parsed_dependence is not None:
        needed.append(parsed_dependence.group_source)
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise AdjustedAssociationError(
            "declared model column(s) absent from the bound cohort: "
            + ", ".join(sorted(missing))
        )

    model_frame = frame[list(dict.fromkeys(needed))]
    cluster_groups, variance_estimator = _cluster_groups(
        frame=model_frame,
        dependence=parsed_dependence,
        require_multiple_groups=not complete_non_estimable,
    )
    try:
        compiled = None if preparation is not None and preparation.missing_data is not None else primary_model_rows(
            model_frame,
            terms=parsed_terms,
            exposure=exposure,
            outcome=outcome,
            missing_category_covariates=missing_category_covariates,
            term_groups=missing_category_term_groups,
        )
    except ModelTermCompilationError as exc:
        raise AdjustedAssociationError(str(exc)) from exc
    if compiled is not None and preparation is not None:
        compiled = compile_prepared_terms(model_frame, plan=preparation, terms=parsed_terms, exposure=exposure, outcome=outcome)
    contrasts: Optional[_DeclaredContrasts] = None
    if exposure_term.transform == "treatment_contrast":
        contrast_levels = exposure_term.contrast_levels
        if exposure_term.coding == "binary":
            primary = contrast_levels[0]
        else:
            primary = str(primary_contrast_level or "").strip()
            if primary not in contrast_levels:
                raise AdjustedAssociationError(
                    "the categorical exposure primary_contrast_level must be one "
                    "of its declared non-reference levels"
                )
        contrasts = _DeclaredContrasts(
            levels=tuple(exposure_term.levels or ()),
            reference=str(exposure_term.reference_level),
            primary=primary,
        )
        focal_term = _contrast_column(exposure, primary)
    else:
        focal_term = exposure_term.name
    has_missing_policy = preparation is not None and preparation.missing_data is not None
    fitting_function = fit_declared_outcome if parsed_outcome is not None else fit_estimator
    if complete_non_estimable:
        fitting_function = partial(
            _fit_estimable_design, fitting_function, requirement_id=requirement_id, analysis_role=analysis_role,
            # A per-imputation reduced fit would have no registered pooling rule.
            optional_covariates=optional_covariates if not has_missing_policy else (),
        )
    try:
        if has_missing_policy:
            compiled, result, imputation_diagnostics, missing_sensitivity = fit_association_missing_data(
                model_frame, plan=preparation, terms=parsed_terms, exposure=exposure, outcome=outcome,
                focal_term=focal_term, kind=estimator_kind, variance_estimator=variance_estimator,
                cluster_groups=cluster_groups, outcome_definition=parsed_outcome, fit_function=fitting_function,
            )
        else:
            fitting_rows = compiled.design.index
            fitting_options = (
                {"definition": parsed_outcome, "frame": model_frame} if parsed_outcome is not None
                else {"cohort": None}
            )
            result = fitting_function(
                **fitting_options,
                X=compiled.design, y=model_frame.loc[fitting_rows, outcome], kind=estimator_kind, term=focal_term,
                source_by_design_column=compiled.source_by_design_column, variance_estimator=variance_estimator,
                cluster_groups=cluster_groups.loc[fitting_rows] if cluster_groups is not None else None,
            )
    except _AdjustedModelNotEstimable as exc:
        if emit_step_summary:
            destination = Path(output_dir) if output_dir is not None else Path(os.environ["STEP_OUT_DIR"])
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "step_summary.json").write_text(json.dumps(exc.summary, allow_nan=False), encoding="utf-8")
        return exc.summary
    except ValueError as exc:
        if has_missing_policy:
            raise
        raise AdjustedAssociationError(str(exc)) from exc
    fitting_rows = compiled.design.index
    estimate = _finite(result.point_estimate)
    ci_low = _finite(result.ci_low)
    ci_high = _finite(result.ci_high)
    if not result.converged or estimate is None or ci_low is None or ci_high is None:
        raise AdjustedAssociationError(
            f"declared model {requirement_id!r} could not be fitted as declared: "
            + (result.notes or "no estimate returned")
        )

    # From the fit, not from ``model_frame``.  ``result.n`` is the complete-case
    # count, so its numerator has to come from the same rows; counting here
    # counts the rows the estimator dropped as well.  A real run reported
    # n≈520 with event_n=102 where those about 520 rows held 78 events -- the
    # analysis set's denominator with the whole cohort's numerator, a 19.8%
    # event rate reported for a 15.1% one.  The host's own primary-model
    # contract recomputes both from the bound cohort and refused the step, so
    # the study's primary estimate was computed, was correct, and was thrown
    # away over a count this function had no business deriving.
    n_events = result.n_events
    if estimator_kind in {"logistic", "glm_poisson"} and n_events is None:
        raise AdjustedAssociationError(
            f"declared model {requirement_id!r} fitted a binary outcome without "
            "reporting the events among the rows it used; refusing to report a "
            "denominator without its numerator"
        )
    shared = {
        "fit_status": "fitted",
        "effect_scale": _effect_scale(estimator_kind),
        "exposure": exposure,
        # The same expression the model contract below publishes, so the rows
        # and the contract can never name the model differently.
        "model_id": requirement_id,
        "requirement_id": requirement_id,
        "outcome": outcome,
        "covariates": ";".join(adjustment),
        "estimator_kind": estimator_kind,
        "analysis_role": analysis_role,
        "analysis_set": analysis_set,
        "n": int(result.n),
        "n_events": n_events,
        "outcome_proportion": n_events / result.n if n_events is not None else None,
        "variance_estimator": result.variance_estimator,
        "cluster_count": result.cluster_count,
        "notes": result.notes or "",
    }
    if contrasts is None:
        rows = [
            {
                **shared,
                "estimate": estimate,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "standard_error": _finite(result.se),
                "exposure_level": "",
                "reference_level": "",
                "contrast": "",
                "is_primary_contrast": True,
            }
        ]
    else:
        rows = _contrast_rows(
            result.terms,
            shared=shared,
            exposure=exposure,
            contrasts=contrasts,
            requirement_id=requirement_id,
        )

    coefficient_rows = _coefficient_rows(
        result.terms,
        model_id=requirement_id,
        exposure=exposure,
        adjustment=adjustment,
        effect_scale=_effect_scale(estimator_kind),
        exposure_contrast_columns=(
            compiled.exposure_columns if contrasts is not None else ()
        ),
        availability_columns={
            item.indicator: item.covariate for item in compiled.missing_category_terms
        },
    )
    exposure_terms = [
        item for item in coefficient_rows if item["term_role"] == "exposure"
    ]
    # One fitted term per contrast the plan declared -- one for a binary or
    # continuous exposure, and one per non-reference level for a categorical
    # one. The count is checked against the DECLARATION rather than fixed at
    # one, because a four-level exposure legitimately fits three, while a
    # single-term model fitting two still means the design and the plan
    # disagree.
    expected_terms = len(compiled.exposure_columns)
    if len(exposure_terms) != expected_terms:
        raise AdjustedAssociationError(
            f"declared model {requirement_id!r} fitted {len(exposure_terms)} "
            f"terms for exposure {exposure!r}; the declaration calls for "
            f"{expected_terms}"
        )

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(os.environ["STEP_OUT_DIR"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / _TABLE_FILENAME
    pd.DataFrame(rows, columns=list(ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS)).to_csv(
        table_path, index=False
    )
    coefficient_path = out_dir / _COEFFICIENT_FILENAME
    pd.DataFrame(
        coefficient_rows, columns=list(ADJUSTED_ASSOCIATION_COEFFICIENT_COLUMNS)
    ).to_csv(coefficient_path, index=False)

    model_contract: Dict[str, Any] = {
        "model_id": requirement_id,
        # The plan's roster is keyed by requirement_id, so a contract without
        # one is a model nobody asked for and a requirement nobody answered.
        "requirement_id": requirement_id,
        "outcome": outcome,
        # Derived from the estimator that actually ran, not copied from the
        # plan: a logistic fit only reaches here after refusing anything but a
        # binary 0/1 outcome, so this reports what was fitted.
        "outcome_type": "continuous" if estimator_kind == "linear" else "binary",
        # Passed through after exact-token resolution. ``_estimator_kind``
        # already refused every method family except the canonical estimator
        # (or one of its reviewed aliases), so this echo names the fit that ran.
        "method_family": method_family,
        "exposure_source": exposure,
        # The term the manuscript quotes, not whichever contrast was fitted
        # first. With one exposure term the two coincide; with a declared
        # gradient they do not, and every downstream reader of this contract
        # is asking "which single coefficient IS the primary result". The
        # estimates table already marks that row `is_primary_contrast`, and
        # the loop that built it refuses unless exactly one carries the mark,
        # so `contrasts.primary` is present and unambiguous here.
        "exposure_expression": (
            exposure_terms[0]["term"]
            if contrasts is None
            else _contrast_column(exposure, contrasts.primary)
        ),
        "exposure_role": "primary" if analysis_role == "primary" else "secondary",
        "analysis_role": analysis_role,
        "analysis_set": analysis_set,
        "baseline_missing_policy": (
            "multiple_imputation" if preparation is not None and preparation.missing_data is not None
            and preparation.missing_data.strategy == "multiple_imputation" else _MISSING_CATEGORY_POLICY
            if missing_category_covariates
            else _BASELINE_MISSING_POLICY
        ),
        "n": int(result.n),
        "event_n": n_events,
        "fit_status": "fitted",
        "converged": True,
        # ASSERTED AFTER CHECKING, NOT BECAUSE THE FIT RETURNED NUMBERS.
        #
        # This used to be a literal False, justified by "a separated design
        # cannot satisfy both a finite estimate and a finite interval". That is
        # not true: quasi-separation routinely returns an enormous coefficient,
        # an interval spanning orders of magnitude, and converged=True. The
        # figure renderer beside this already had a test for exactly that state
        # (estimate 2.9e7, interval 1e-8 to 8.4e22), so one layer knew it
        # existed while the producer asserted it could not.
        #
        # The contract's own validator refuses a missing value, so an answer is
        # obligatory -- which is the reason it has to be computed. The fit now
        # reports it; anything that is not a logistic fit has no separation to
        # report and keeps the field False rather than inventing a verdict.
        "separation_detected": bool(result.separation_detected),
        "penalized": False,
        "fit_method": _FIT_METHODS[estimator_kind],
        "model_terms": serialise_model_terms(parsed_terms),
        "design_columns": list(compiled.design.columns),
        "dependence": (
            parsed_dependence.model_dump(mode="json")
            if parsed_dependence is not None
            else None
        ),
        "cluster_count": result.cluster_count,
    }
    if parsed_outcome is not None:
        model_contract["outcome_type"] = (
            "free_days" if parsed_outcome.free_days else "count" if parsed_outcome.count else "ordinal"
        )
        model_contract["outcome_definition"] = parsed_outcome.model_dump(mode="json")
        model_contract["diagnostics"] = result.diagnostics
    if missing_category_covariates:
        # Declared, so present even when no row happened to be unmeasured:
        # the policy is the plan's, the terms are what this cohort needed.
        model_contract["missing_category_covariates"] = list(missing_category_covariates)
        model_contract["missing_category_terms"] = [
            item.public() for item in compiled.missing_category_terms
        ]
        model_contract["unmeasured_rows_dropped"] = [
            item.public() for item in compiled.unmeasured_rows_dropped
        ]

    summary: Dict[str, Any] = {
        "status": "ok",
        "analysis_family": "association",
        "interpretation_class": "adjusted_association",
        "requirement_id": requirement_id,
        "exposure": exposure,
        "outcome": outcome,
        "covariates": adjustment,
        "model_terms": serialise_model_terms(parsed_terms),
        "design_columns": list(compiled.design.columns),
        "estimator_kind": estimator_kind,
        "analysis_set": analysis_set,
        "variance_estimator": result.variance_estimator,
        "cluster_count": result.cluster_count,
        "typed_cohort_input": typed_cohort_input,
        "source_cohort": Path(cohort_path).name if cohort_path is not None else None,
        "n_total": int(result.n),
        "n_events": n_events,
        "adjusted_effect": estimate,
        "effect_scale": _effect_scale(estimator_kind),
        "primary_estimate": estimate,
        "primary_ci_low": ci_low,
        "primary_ci_high": ci_high,
        "primary_estimate_interval": [ci_low, ci_high],
        "output_files": {ADJUSTED_ASSOCIATION_OUTPUT: table_path.name},
        "analysis_role": analysis_role,
        "model_contracts": [model_contract],
        "adjustment_covariates": list(adjustment),
        "coefficient_table": coefficient_path.name,
    }
    if parsed_outcome is not None:
        summary["outcome_definition"] = parsed_outcome.model_dump(mode="json")
        summary["diagnostics"] = result.diagnostics
        summary["claim_ceiling"] = "analysis_only" if result.diagnostics.get("proportional_odds", {}).get("violated") else "reportable"
        descriptions, distribution = outcome_summaries(model_frame.loc[fitting_rows, outcome], parsed_outcome)
        distribution.to_csv(out_dir / "outcome_distribution.csv", index=False)
        summary["outcome_summary"] = descriptions
        summary["outcome_distribution_table"] = "outcome_distribution.csv"
        if parsed_outcome.count is None:
            render_ordered_outcome_bars(distribution, out_dir / "outcome_distribution.svg")
            summary["outcome_distribution_figure"] = "outcome_distribution.svg"
        if derivation_audit is not None:
            summary["free_days_derivation_audit"] = derivation_audit
    if missing_category_covariates:
        summary["missing_category_covariates"] = list(missing_category_covariates)
        summary["missing_category_terms"] = model_contract["missing_category_terms"]
        summary["unmeasured_rows_dropped"] = model_contract["unmeasured_rows_dropped"]
    if contrasts is not None and len(contrasts.contrast_levels) > 1:
        # With several non-reference levels the primary estimate is one
        # contrast among them; the host claim names it from this field.
        summary["primary_contrast"] = {
            "exposure_level": contrasts.primary,
            "reference_level": contrasts.reference,
        }
    if estimator_kind == "logistic":
        summary["primary_or"] = estimate
        summary["primary_or_ci"] = [ci_low, ci_high]
    if n_events is not None:
        summary["outcome_proportion"] = n_events / result.n
        summary["risk_ratio_recommendation"] = {
            "recommended": n_events / result.n > 0.1,
            "threshold": 0.1,
            "outcome_proportion": n_events / result.n,
            "denominator": "model_complete_cases",
            "estimator": ASSOCIATION_RR_ESTIMATOR,
        }
    if estimator_kind == "glm_poisson":
        summary["primary_rr"] = estimate
        summary["primary_rr_ci"] = [ci_low, ci_high]
    if preparation is not None:
        receipt = write_preparation_receipt(out_dir, plan=preparation, execution=preparation_execution,
                                            missing_data=imputation_diagnostics, sensitivity=missing_sensitivity)
        summary["data_preparation"] = receipt
        summary["executed_method_design"] = receipt["executed_method_design"]
        summary["data_preparation_provenance"] = "data_preparation_provenance.json"
    if not emit_step_summary:
        return summary
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return summary


def prepare_outcome(frame, *, outcome, kind, definition):
    parsed = OutcomeDefinition.model_validate(definition) if definition is not None else None
    if kind in OUTCOME_RUNTIME_KINDS.values():
        if parsed is None or OUTCOME_RUNTIME_KINDS[parsed.estimator] != kind:
            raise ValueError("the exact typed outcome definition and estimator are required")
    elif parsed is not None:
        raise ValueError("outcome definition disagrees with the runtime estimator")
    audit = None
    if parsed is not None and parsed.free_days:
        values, audit = derive_free_days(frame, **parsed.free_days.model_dump())
        if outcome in frame and not frame[outcome].equals(values):
            if not frame[outcome].eq(values).all():
                raise ValueError("the supplied free-days outcome disagrees with its declared derivation")
        frame = frame.copy()
        frame[outcome] = values
    return frame, parsed, audit


def fit_declared_outcome(*, definition, frame, **kwargs):
    options: dict[str, Any] = {}
    if definition.count and definition.count.exposure_column:
        column = definition.count.exposure_column
        # The model matrix already fixes the fitted rows. An absent, zero, or
        # missing exposure on those rows refuses rather than changing that set.
        values = frame.loc[kwargs["X"].index, column]
        options["exposure_time" if definition.count.offset_scale == "exposure" else "log_offset"] = values
    if definition.free_days:
        spec = definition.free_days
        options["ordered_levels"] = [str(value) for value in sorted(frame.loc[kwargs["X"].index, kwargs["y"].name].unique())]
        if any(float(value) < spec.death_score or float(value) > spec.horizon_days for value in options["ordered_levels"]):
            raise ValueError("free days outside the declared horizon/death bounds")
    elif definition.ordered_levels:
        options["ordered_levels"] = definition.ordered_levels
    return fit_outcome_model(**kwargs, **options)


def outcome_summaries(series, definition):
    """Table 1 compatible median/IQR plus ordered bar heights and denominators."""
    from ...contracts.model_terms import level_spelling
    observed = series.dropna()
    if definition.ordered_levels:
        levels = definition.ordered_levels
    else:
        levels = [level_spelling(value) for value in sorted(observed.unique())]
    counts = observed.map(level_spelling).value_counts()
    bars = [{"level": level, "n": int(counts.get(level, 0)),
             "percent": float(100 * counts.get(level, 0) / len(observed)) if len(observed) else None}
            for level in levels]
    summary = {"n": len(observed), "missing_n": int(series.isna().sum()), "distribution": bars}
    if not definition.ordered_levels and len(observed):
        summary.update(median=float(observed.median()), q1=float(observed.quantile(0.25)),
                       q3=float(observed.quantile(0.75)))
    import pandas as pd
    return summary, pd.DataFrame(bars, columns=["level", "n", "percent"])


def render_ordered_outcome_bars(distribution, destination):
    """Render aggregate counts in plan order, without retaining patient rows."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_svg import FigureCanvasSVG

    figure = Figure(figsize=(7, 3.5))
    FigureCanvasSVG(figure)
    axis = figure.subplots()
    positions = range(len(distribution))
    axis.bar(positions, distribution["percent"], color="#27667b")
    axis.set_xticks(list(positions), distribution["level"].astype(str))
    axis.set_ylabel("Observed outcomes (%)")
    axis.set_xlabel("Declared outcome order (low to high)")
    figure.tight_layout()
    figure.savefig(destination, format="svg")
    figure.clear()
