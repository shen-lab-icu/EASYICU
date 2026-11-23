"""Deterministic renderer for the closed exposure-outcome distribution product.

This renderer consumes **one** table and nothing else. That is the point of it:
the product it reads carries its own denominators, missing counts, event counts
and typed uncertainty policy, *and* the design that produced them, so there is no second
lookup into a cohort summary to make the percentages meaningful. A renderer
that needed two tables could not have its input contract closed before its
parent ran, which is what left the figure steps unresolvable in a preflight.

It draws what the parent already measured and decides nothing: no cohort, no
exposure, no outcome, no category, no denominator, no interval. What it does do
is **re-derive** every published quantity from the counts beside it, using the
uncertainty policy the table itself declares, and refuse to draw when
one disagrees. Recomputing with the producer's own kernel cannot catch a bug in
that kernel -- the producer verifies itself for that -- but it does catch a
table that was edited, truncated or rebuilt between the two steps, which is the
failure this boundary exists to stop.
"""

from __future__ import annotations

import json
import math
import statistics
import textwrap
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ...contracts.exposure_outcome_distribution import PatientWeightedIntervalAssumptions
from ...methods.cluster_proportion import (
    patient_weighted_hoeffding_interval,
    published_wald_tolerance,
    require_wald_group_variation,
)
from ...contracts.figure_plan import (
    EXPOSURE_OUTCOME_DISTRIBUTION_COUNTS_ONLY_FIGURE_PANELS,
    EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_PANELS,
    EXPOSURE_OUTCOME_DISTRIBUTION_INPUT,
)
from ...contracts.ownership_verdict import OwnershipVerdict
from ...figures.publication import (
    add_panel_label,
    apply_publication_style,
    make_figure_contract,
    save_publication_figure,
)
from ...schema import AnalysisStep
from ...figures.display_labels import (
    binary_level,
    display_label,
    figure_language_labels,
    scoped_label_lookup,
)
from ...figures.presentation import wrap_figure_label as _wrap_category_label
from ...numeric_scalars import coerce_optional_finite_float as _finite
from ...planning.method_vocabulary import VARIANCE_ESTIMATOR_DISPLAY_NAMES
from ...reporting.manuscript_labels import project_internal_display_label
from .bound_variable_display import load_bound_variable_descriptions
from .exposure_outcome_distribution_executor import (
    COUNTS_ONLY_COVARIANCE,
    EXPOSURE_OUTCOME_DISTRIBUTION_COLUMNS,
    EXPOSURE_OUTCOME_DISTRIBUTION_CONTRAST_COLUMNS,
    EXPOSURE_OUTCOME_DISTRIBUTION_DESIGN_COLUMNS,
    EXPOSURE_OUTCOME_DISTRIBUTION_OUTPUT,
    STRUCTURAL_TOTAL_COVARIANCE,
    percentage,
    wilson_interval,
)
from .figure_input_capability import TypedInputCapability
from .typed_input_binding import BoundTypedInput, load_typed_input
from ._shared import (
    figure_product as _figure_product,
    is_safe_figure_product_id as _is_safe_figure_product_id,
    method_head as _method_head,
)

__all__ = [
    "EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_CAPABILITY",
    "EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT",
    "exposure_outcome_distribution_figure_declaration_verdict",
    "exposure_outcome_distribution_figure_code",
    "exposure_outcome_distribution_figure_owns_step",
    "run_exposure_outcome_distribution_figure",
]

EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT = EXPOSURE_OUTCOME_DISTRIBUTION_INPUT
if EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT != EXPOSURE_OUTCOME_DISTRIBUTION_OUTPUT:
    raise RuntimeError("distribution figure input drifted from its producer output")

EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_CAPABILITY = TypedInputCapability(
    required=frozenset({EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT}),
)

_OVERALL_ROLE = "overall"
_LEVEL_ROLE = "exposure_level"
_ANALYSIS_KIND = "exposure_outcome_distribution_figure"


def exposure_outcome_distribution_figure_declaration_verdict(
    step: AnalysisStep,
) -> OwnershipVerdict:
    """Distinguish a different figure from this figure with the wrong row mode."""

    products = [_figure_product(value) for value in step.expected_outputs]
    if not (
        EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_CAPABILITY.admits(step.inputs)
        and step.planned_analysis_role == "auxiliary"
        and _method_head(step.method) == "visualization"
        and len(products) == 1
        and products[0] is not None
        and not step.model_requirements
        and step.table_one_spec is None
        and step.trajectory_stability_spec is None
        and step.exposure_outcome_distribution_spec is None
    ):
        return OwnershipVerdict.wrong_shape(
            _ANALYSIS_KIND,
            reason=(
                "the step is not one auxiliary visualization of the exact "
                "exposure/outcome distribution table"
            ),
        )

    if not EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_CAPABILITY.admits_step(step):
        return OwnershipVerdict.incomplete_declaration(
            _ANALYSIS_KIND,
            missing=(
                "input_consumption_contracts["
                f"{EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT}].mode=all_rows",
            ),
            reason=(
                "the deterministic renderer re-derives and draws the two exposure "
                "levels plus the overall denominator from all rows; single_row or "
                "role-subset consumption cannot realize that declared figure"
            ),
        )

    return OwnershipVerdict.claim(
        _ANALYSIS_KIND,
        reason="the exact typed distribution and its all_rows contract are declared",
    )


def exposure_outcome_distribution_figure_owns_step(step: AnalysisStep) -> bool:
    """Own a rendering-only step whose single typed input is this product."""

    return exposure_outcome_distribution_figure_declaration_verdict(step).claimed


def exposure_outcome_distribution_figure_code(
    step: AnalysisStep,
    *,
    display_labels: Mapping[str, str] | None = None,
) -> str:
    if not exposure_outcome_distribution_figure_owns_step(step):
        raise ValueError(
            "The step is not owned by the exposure-outcome distribution renderer"
        )
    product = _figure_product(step.expected_outputs[0])
    return textwrap.dedent(
        f"""
        import os
        from pathlib import Path

        from easyicu.research_agent.execution.runners.exposure_outcome_distribution_render import (
            run_exposure_outcome_distribution_figure,
        )

        run_exposure_outcome_distribution_figure(
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
            run_dir=Path(os.environ["EASYICU_RUN_DIR"]),
            resolved_inputs=Path(os.environ["EASYICU_RESOLVED_INPUTS_JSON"]),
            step_id={step.step_id!r},
            figure_product={product!r},
            display_labels={dict(display_labels or {})!r},
        )
        """
    ).strip()


def _load_binding(
    *,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
) -> BoundTypedInput:
    """Read exactly the one bound table through the shared binding owner.

    There is no separate loader here on purpose. Every check this renderer
    needs -- one manifest for this step, one input and no other, a capsule that
    agrees with its own identity record, a contained path, a digest verified
    before and after the read, and the exact product schema -- is the same
    question every other typed consumer asks, and a second implementation of it
    would only guarantee that the two drift.
    """

    return load_typed_input(
        input_key=EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT,
        run_dir=Path(run_dir),
        resolved_inputs=resolved_inputs,
        step_id=step_id,
        expected_declared_kind="table",
        expected_evidence_kind="table",
        expected_columns=EXPOSURE_OUTCOME_DISTRIBUTION_COLUMNS,
        exclusive=True,
        require_consumption_contract=True,
        minimum_row_count=3,
    )


def _close(left: Any, right: Any) -> bool:
    """Whether two published quantities agree, both possibly absent."""

    first, second = _finite(left), _finite(right)
    if first is None or second is None:
        return first is None and second is None
    return abs(first - second) <= 1e-6


def _absent(value: Any) -> bool:
    """Whether a CSV cell represents a deliberately undeclared field."""

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _constant_column(frame: pd.DataFrame, column: str) -> Any:
    values = frame[column].astype("object")
    distinct = {repr(value) for value in values}
    if len(distinct) != 1:
        raise ValueError(
            f"distribution table rows disagree on {column!r}; one repeated "
            "contrast cannot carry several results"
        )
    return values.iloc[0]


def _declared_design(frame: pd.DataFrame) -> dict[str, Any]:
    """The one design every row must agree on, or refuse.

    The design columns are constant by construction, so a table whose rows
    disagree about which outcome value was the event, or at what confidence its
    intervals were built, is not one table -- and picking either answer would
    be this renderer deciding something it does not own.
    """

    design: dict[str, Any] = {}
    for column in EXPOSURE_OUTCOME_DISTRIBUTION_DESIGN_COLUMNS:
        values = frame[column].astype("object")
        distinct = {repr(value) for value in values}
        if len(distinct) != 1:
            raise ValueError(
                f"distribution table rows disagree on {column!r}; the design "
                "that produced the numbers must be one declaration"
            )
        design[column] = values.iloc[0]
    return design


#: The host-bound patient grouping behind every clustered interval.
_DEPENDENCE_FIELDS = (
    "dependence_variance_estimator",
    "dependence_cluster_unit",
    "dependence_group_source",
    "dependence_group_derivation",
    "dependence_delimiter",
)


def _declared_patient_dependence(design: Mapping[str, Any]) -> bool:
    """Whether the table declares a closed host-bound patient grouping.

    The host binds this grouping to every distribution on a cohort with
    repeated patients, whether or not a contrast is declared. It governs every
    marginal interval and, when declared, the risk-difference covariance, so
    it is checked here once, as a whole: a partial declaration is refused.
    """

    if all(_absent(design[key]) for key in _DEPENDENCE_FIELDS):
        return False
    derivation = str(design["dependence_group_derivation"])
    if (
        str(design["dependence_variance_estimator"]) != "cluster_robust"
        or str(design["dependence_cluster_unit"]) != "patient"
        or _absent(design["dependence_group_source"])
        or derivation not in {"identity", "prefix_before_delimiter"}
    ):
        raise ValueError("dependence metadata lacks a closed patient grouping design")
    if _absent(design["dependence_delimiter"]) != (derivation == "identity"):
        raise ValueError(
            "the patient grouping delimiter contradicts its declared derivation"
        )
    return True


def _declared_risk_difference(
    frame: pd.DataFrame,
    *,
    levels: pd.DataFrame,
    design: Mapping[str, Any],
    confidence_level: float | None,
    has_dependence: bool,
) -> dict[str, Any] | None:
    """Validate the optional descriptive contrast without refitting a model.

    The renderer has only the digest-verified result table, not the patient
    grouping values.  It can therefore re-derive the point estimate, analysis
    count and Wald arithmetic, and verify that covariance metadata is closed;
    the producer remains the owner that fits HC1/cluster-robust covariance.
    """

    result = {
        column: _constant_column(frame, column)
        for column in EXPOSURE_OUTCOME_DISTRIBUTION_CONTRAST_COLUMNS
    }
    declaration_fields = (
        "risk_difference_reference_index",
        "risk_difference_comparison_index",
        "risk_difference_effect_measure",
        "risk_difference_interval_method",
    )
    declaration = {key: design[key] for key in declaration_fields}
    declared = any(not _absent(value) for value in declaration.values())
    if not declared:
        if any(not _absent(value) for value in result.values()):
            raise ValueError(
                "risk-difference numbers are present without a declared contrast"
            )
        return None
    if any(_absent(value) for value in declaration.values()) or any(
        _absent(value)
        for key, value in result.items()
        if key != "risk_difference_cluster_count"
    ):
        raise ValueError("risk-difference declaration or result is incomplete")

    indices: list[int] = []
    for key in (
        "risk_difference_reference_index",
        "risk_difference_comparison_index",
    ):
        parsed = _finite(design[key])
        if parsed is None or not parsed.is_integer():
            raise ValueError(f"{key} is not an integer level pointer")
        index = int(parsed)
        if not 0 <= index < len(levels):
            raise ValueError(f"{key} is outside the declared exposure levels")
        indices.append(index)
    reference_index, comparison_index = indices
    if reference_index == comparison_index:
        raise ValueError("risk-difference reference and comparison are identical")
    if str(design["risk_difference_effect_measure"]) != "risk_difference":
        raise ValueError("the contrast does not declare risk_difference")
    if str(design["risk_difference_interval_method"]) != "linear_probability_wald":
        raise ValueError("the risk-difference interval method is unsupported")
    if confidence_level is None:
        raise ValueError("a risk-difference contrast requires confidence authority")

    reference = levels.iloc[reference_index]
    comparison = levels.iloc[comparison_index]
    for row in (reference, comparison):
        require_wald_group_variation(
            int(row["outcome_events"]), int(row["outcome_denominator"]),
        )
    expected_n = int(reference["outcome_denominator"]) + int(
        comparison["outcome_denominator"]
    )
    n = _finite(result["risk_difference_n"])
    if n is None or not n.is_integer() or int(n) != expected_n:
        raise ValueError(
            "risk-difference analysis count is not its two group denominators"
        )
    estimate = _finite(result["risk_difference_pct"])
    standard_error = _finite(result["risk_difference_standard_error_pct"])
    low = _finite(result["risk_difference_ci_low_pct"])
    high = _finite(result["risk_difference_ci_high_pct"])
    if any(value is None for value in (estimate, standard_error, low, high)):
        raise ValueError("risk-difference estimate or uncertainty is invalid")
    assert estimate is not None
    assert standard_error is not None
    assert low is not None
    assert high is not None
    if standard_error <= 0:
        raise ValueError("risk-difference estimate or uncertainty is invalid")
    # From the published counts, in the producer's arithmetic: the displayed
    # rates are each rounded, so their difference can sit one unit in the
    # sixth decimal from the rounded difference of the risks.
    expected_estimate = round(
        100.0 * (
            int(comparison["outcome_events"]) / int(comparison["outcome_denominator"])
            - int(reference["outcome_events"]) / int(reference["outcome_denominator"])
        ),
        6,
    )
    published_difference = float(comparison["outcome_rate_pct"]) - float(
        reference["outcome_rate_pct"]
    )
    if not _close(estimate, expected_estimate) or abs(
        expected_estimate - published_difference
    ) > 2e-6:
        raise ValueError(
            "risk difference is not comparison absolute risk minus reference"
        )
    critical = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    expected_low = round(expected_estimate - critical * float(standard_error), 6)
    expected_high = round(expected_estimate + critical * float(standard_error), 6)
    tolerance = published_wald_tolerance(critical)
    if abs(float(low) - expected_low) > tolerance or abs(float(high) - expected_high) > tolerance:
        raise ValueError(
            "risk-difference interval is not its declared Wald-normal arithmetic"
        )

    covariance = str(result["risk_difference_covariance"])
    cluster_count = result["risk_difference_cluster_count"]
    if covariance == "hc1":
        if has_dependence or not _absent(cluster_count):
            raise ValueError("HC1 contrast carries contradictory dependence metadata")
    elif covariance == "cluster_robust":
        count = _finite(cluster_count)
        stratum_cluster_counts = [
            _finite(reference["outcome_interval_cluster_count"]),
            _finite(comparison["outcome_interval_cluster_count"]),
        ]
        if (
            not has_dependence
            or count is None
            or not count.is_integer()
            or count < 2
            or count > int(n)
            or any(value is None for value in stratum_cluster_counts)
            or count
            < max(
                value for value in stratum_cluster_counts if value is not None
            )
        ):
            raise ValueError(
                "cluster-robust contrast lacks a closed patient grouping design"
            )
    else:
        raise ValueError("risk-difference covariance is unsupported")

    return {
        **result,
        "reference_index": reference_index,
        "comparison_index": comparison_index,
        "reference_level": reference["exposure_level"],
        "comparison_level": comparison["exposure_level"],
        "reference_events": int(reference["outcome_events"]),
        "reference_n": int(reference["outcome_denominator"]),
        "reference_risk_pct": float(reference["outcome_rate_pct"]),
        "comparison_events": int(comparison["outcome_events"]),
        "comparison_n": int(comparison["outcome_denominator"]),
        "comparison_risk_pct": float(comparison["outcome_rate_pct"]),
        "confidence_level": confidence_level,
        "interpretation_ceiling": "descriptive_unadjusted_not_causal",
    }


def _validate_marginal_interval(
    row: pd.Series,
    *,
    numerator: int,
    denominator: int,
    estimate_key: str,
    low_key: str,
    high_key: str,
    standard_error_key: str,
    covariance_key: str,
    cluster_count_key: str,
    interval_method: str,
    confidence_level: float | None,
    label: str,
    structural_total: bool = False,
) -> None:
    expected_estimate = percentage(numerator, denominator)
    square_sum_key = cluster_count_key.replace("_cluster_count", "_cluster_size_square_sum")
    if interval_method != "patient_weighted_hoeffding" or structural_total:
        if not _absent(row[square_sum_key]):
            raise ValueError(f"a {label} carries weights for an undeclared concentration bound")
    if expected_estimate is None:
        raise ValueError(f"a {label} has no finite denominator")
    if not _close(row[estimate_key], expected_estimate):
        if label == "outcome absolute risk":
            raise ValueError("an outcome rate is not its own events over denominator")
        raise ValueError("an exposure percentage is not its own counts")
    if interval_method == "none_counts_only":
        if (
            not _absent(row[standard_error_key])
            or not _absent(row[low_key])
            or not _absent(row[high_key])
            or str(row[covariance_key]) != COUNTS_ONLY_COVARIANCE
            or not _absent(row[cluster_count_key])
        ):
            raise ValueError(f"a {label} counts-only result carries uncertainty")
        return
    if structural_total:
        if (
            denominator <= 0
            or numerator != denominator
            or not _absent(row[standard_error_key])
            or not _absent(row[low_key])
            or not _absent(row[high_key])
            or str(row[covariance_key]) != STRUCTURAL_TOTAL_COVARIANCE
            or not _absent(row[cluster_count_key])
        ):
            raise ValueError(
                f"a {label} structural total carries inferential uncertainty"
            )
        return
    if interval_method == "wilson":
        if confidence_level is None:
            raise ValueError(f"a {label} Wilson interval lacks confidence authority")
        expected_low, expected_high = wilson_interval(
            numerator,
            denominator,
            confidence_level=confidence_level,
        )
        proportion = numerator / denominator
        expected_standard_error = round(
            100.0 * math.sqrt(proportion * (1.0 - proportion) / denominator),
            6,
        )
        if not _close(row[low_key], expected_low) or not _close(
            row[high_key], expected_high
        ):
            raise ValueError(
                f"a {label} interval is not the declared method (Wilson) at "
                "the declared confidence"
            )
        if (
            not _close(row[standard_error_key], expected_standard_error)
            or str(row[covariance_key]) != "binomial_independent"
            or not _absent(row[cluster_count_key])
        ):
            raise ValueError(
                f"a {label} Wilson interval carries contradictory independent "
                "uncertainty"
            )
        return
    if interval_method == "patient_weighted_hoeffding":
        cluster_count = _finite(row[cluster_count_key])
        square_sum = _finite(row[square_sum_key])
        if (
            not _absent(row[standard_error_key])
            or str(row[covariance_key]) != "bounded_independent_patient_clusters"
            or cluster_count is None or not cluster_count.is_integer()
            or square_sum is None or not square_sum.is_integer()
            or confidence_level is None
        ):
            raise ValueError(f"a {label} concentration bound lacks its fixed patient-weight receipt")
        expected_low, expected_high = patient_weighted_hoeffding_interval(
            numerator, denominator, cluster_count=int(cluster_count),
            cluster_size_square_sum=int(square_sum), confidence_level=confidence_level,
        )
        if not _close(row[low_key], expected_low) or not _close(row[high_key], expected_high):
            raise ValueError(f"a {label} interval is not its declared patient-weight bound")
        return
    standard_error = _finite(row[standard_error_key])
    cluster_count = _finite(row[cluster_count_key])
    if (
        interval_method != "patient_cluster_robust_wald"
        or standard_error is None
        or standard_error <= 0.0
        or str(row[covariance_key]) != "cluster_robust"
        or cluster_count is None
        or not cluster_count.is_integer()
        or cluster_count < 2
        or cluster_count > denominator
    ):
        raise ValueError(
            f"a {label} interval lacks its patient-cluster covariance receipt"
        )
    if confidence_level is None:
        raise ValueError(f"a {label} clustered interval lacks confidence authority")
    assert standard_error is not None
    critical = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    expected_low = round(
        max(0.0, float(expected_estimate) - critical * standard_error), 6
    )
    expected_high = round(
        min(100.0, float(expected_estimate) + critical * standard_error), 6
    )
    tolerance = published_wald_tolerance(critical)
    if (
        abs(float(row[low_key]) - expected_low) > tolerance
        or abs(float(row[high_key]) - expected_high) > tolerance
    ):
        raise ValueError(
            f"a {label} interval is not its patient-cluster Wald arithmetic"
        )


def _validate(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any], dict[str, Any] | None]:
    """Re-derive every published quantity before drawing it.

    Not a plausibility check: each percentage is recomputed from the counts on
    its own row, each interval is rebuilt by the method and confidence level
    the table declares, and the strata are required to sum to the totals. A
    rate that merely lands inside its interval is not evidence that it is the
    right rate.
    """

    design = _declared_design(frame)
    interval_method = str(design["interval_method"])
    if interval_method not in {
        "wilson",
        "patient_cluster_robust_wald",
        "patient_weighted_hoeffding",
        "none_counts_only",
    }:
        raise ValueError(
            f"distribution table declares interval_method={interval_method!r}, "
            "which this renderer cannot re-derive"
        )
    counts_only = interval_method == "none_counts_only"
    if counts_only:
        if (
            str(design["independent_interval_method"]) != "none_counts_only"
            or not _absent(design["repeated_unit_interval_method"])
        ):
            raise ValueError(
                "counts-only distribution table carries an interval projection"
            )
    elif (
        str(design["independent_interval_method"]) != "wilson"
        or str(design["repeated_unit_interval_method"])
        not in {"patient_cluster_robust_wald", "patient_weighted_hoeffding"}
    ):
        raise ValueError(
            "distribution table does not carry the closed marginal-interval projection"
        )
    has_dependence = _declared_patient_dependence(design)
    assumptions = design["patient_weighted_interval_assumptions"]
    if interval_method == "patient_weighted_hoeffding":
        if not has_dependence or _absent(assumptions):
            raise ValueError("patient-weight bound lacks declared assumptions or patient groups")
        PatientWeightedIntervalAssumptions.model_validate_json(str(assumptions))
    elif not _absent(assumptions):
        raise ValueError("other interval methods cannot carry patient-weight bound assumptions")
    expected_effective_method = (
        str(design["repeated_unit_interval_method"])
        if has_dependence
        else str(design["independent_interval_method"])
    )
    if interval_method != expected_effective_method:
        raise ValueError(
            "effective marginal interval method contradicts the typed dependence design"
        )
    confidence_level = _finite(design["confidence_level"])
    if counts_only and confidence_level is not None:
        raise ValueError("counts-only distribution table carries confidence authority")
    if not counts_only and (
        confidence_level is None or not (0.5 < confidence_level < 1.0)
    ):
        raise ValueError("distribution table declares an unusable confidence level")
    denominator_policy = str(design["denominator_policy"])
    if denominator_policy not in {"all_declared_rows", "observed_outcome_rows"}:
        raise ValueError("distribution table declares an unknown denominator policy")

    # Selecting the two known roles would silently drop a third: a row nobody
    # recognises would then be excluded from every sum below and still be drawn.
    unknown_roles = set(frame["row_role"].astype(str)) - {_LEVEL_ROLE, _OVERALL_ROLE}
    if unknown_roles:
        raise ValueError(
            f"distribution table carries unknown row roles: {sorted(unknown_roles)}"
        )
    levels = frame[frame["row_role"] == _LEVEL_ROLE]
    overall = frame[frame["row_role"] == _OVERALL_ROLE]
    if len(overall) != 1:
        raise ValueError("distribution table needs exactly one overall row")
    if len(levels) < 2:
        raise ValueError("distribution table needs at least two exposure levels")
    if levels["exposure_level"].astype(str).duplicated().any():
        raise ValueError("an exposure level appears more than once")
    try:
        declared_levels = json.loads(str(design["exposure_levels_declared"]))
    except json.JSONDecodeError as exc:
        raise ValueError(
            "distribution table declares unreadable exposure levels"
        ) from exc
    if not isinstance(declared_levels, list) or len(declared_levels) != len(levels):
        raise ValueError(
            "distribution table reports a different number of exposure levels "
            "from the number its own declaration closes over"
        )
    indices = [_finite(value) for value in levels["exposure_level_index"]]
    if (
        any(value is None or not value.is_integer() for value in indices)
        or {int(value) for value in indices if value is not None}
        != set(range(len(declared_levels)))
    ):
        raise ValueError(
            "distribution table level rows do not carry the declared typed-level indices"
        )
    levels = levels.assign(
        __level_index__=[int(value) for value in indices if value is not None]
    ).sort_values("__level_index__")
    # The index is the typed authority. CSV cannot preserve the distinction
    # between every scalar representation (for example 1 and 1.0), so figures
    # display the exact JSON declaration rather than reinterpreting the cell.
    levels = levels.copy()
    levels["exposure_level"] = pd.Series(
        declared_levels,
        index=levels.index,
        dtype="object",
    )
    levels = levels.drop(columns=["__level_index__"])
    total = overall.iloc[0]
    if int(levels["n_rows"].sum()) != int(total["n_rows"]):
        raise ValueError("exposure levels do not partition the reported cohort")
    for column in ("outcome_events", "outcome_observed_n", "outcome_missing_n"):
        if int(levels[column].sum()) != int(total[column]):
            raise ValueError(f"level {column} does not sum to the overall {column}")

    for _, row in frame.iterrows():
        if int(row["outcome_observed_n"]) + int(row["outcome_missing_n"]) != int(
            row["n_rows"]
        ):
            raise ValueError("observed plus missing does not equal the row count")
        if int(row["outcome_events"]) > int(row["outcome_denominator"]):
            raise ValueError("more events than the denominator they are taken over")
        if int(row["exposure_denominator"]) != int(total["n_rows"]):
            raise ValueError(
                "an exposure denominator is not the cohort the table reports"
            )
        expected_denominator = (
            int(row["n_rows"])
            if denominator_policy == "all_declared_rows"
            else int(row["outcome_observed_n"])
        )
        if int(row["outcome_denominator"]) != expected_denominator:
            raise ValueError(
                "an outcome denominator does not follow the declared "
                f"denominator_policy={denominator_policy!r}"
            )
        _validate_marginal_interval(
            row,
            numerator=int(row["n_rows"]),
            denominator=int(row["exposure_denominator"]),
            estimate_key="exposure_pct",
            low_key="exposure_ci_low_pct",
            high_key="exposure_ci_high_pct",
            standard_error_key="exposure_standard_error_pct",
            covariance_key="exposure_interval_covariance",
            cluster_count_key="exposure_interval_cluster_count",
            interval_method=interval_method,
            confidence_level=confidence_level,
            label="exposure prevalence",
            structural_total=str(row["row_role"]) == _OVERALL_ROLE,
        )
        _validate_marginal_interval(
            row,
            numerator=int(row["outcome_events"]),
            denominator=int(row["outcome_denominator"]),
            estimate_key="outcome_rate_pct",
            low_key="ci_low_pct",
            high_key="ci_high_pct",
            standard_error_key="outcome_standard_error_pct",
            covariance_key="outcome_interval_covariance",
            cluster_count_key="outcome_interval_cluster_count",
            interval_method=interval_method,
            confidence_level=confidence_level,
            label="outcome absolute risk",
        )
        # Deliberately NOT checked here: that the rate and interval are finite,
        # that ci_low <= ci_high, and that both lie in 0-100. Each was written,
        # probed, and removed as unreachable -- the exact re-derivations above
        # already pin all three quantities to values recomputed from the counts,
        # so a non-finite or out-of-range endpoint fails the equality check
        # several lines earlier with a message that names the real disagreement.
        # A range check downstream of an equality check cannot fire; adding one
        # back would only look like more safety. If the equality checks are ever
        # relaxed, these become live again and must return with them.
        rate = _finite(row["outcome_rate_pct"])
        low = _finite(row["ci_low_pct"])
        high = _finite(row["ci_high_pct"])
        if rate is not None and low is not None and high is not None:
            if not (low - 1e-6 <= rate <= high + 1e-6):
                raise ValueError("a reported rate falls outside its own interval")
    contrast = _declared_risk_difference(
        frame,
        levels=levels,
        design=design,
        confidence_level=confidence_level,
        has_dependence=has_dependence,
    )
    return levels, total, design, contrast


def _labels(
    levels: pd.DataFrame, level_labels: tuple[str, str] | None,
    *, exposure: str = "", display_labels: Mapping[str, str] | None = None,
) -> list[str]:
    """Match declared labels by exposure and value, never by row position.

    Falls back to the level value itself: an unlabelled category is still an
    honest category, whereas inventing a clinical name would not be. The legacy
    explicit tuple remains available only when no scoped mapping is supplied.
    """

    values = list(levels["exposure_level"])
    if display_labels:
        return [scoped_label_lookup(exposure, value, display_labels) or str(value)
                for value in values]
    if level_labels is not None and len(values) == 2:
        return [str(level_labels[0]), str(level_labels[1])]
    return [str(value) for value in values]


def _nice_axis_ceiling(value: float) -> tuple[float, float]:
    """The smallest round axis end at or above ``value`` and its tick step."""

    value = max(float(value), 1.0)
    magnitude = 10 ** math.floor(math.log10(value))
    for step in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0):
        tick = step * magnitude
        if value / tick <= 5:
            return tick * math.ceil(value / tick), tick
    return 10 * magnitude, 2 * magnitude


def run_exposure_outcome_distribution_figure(
    *,
    out_dir: Path,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
    figure_product: str,
    level_labels: tuple[str, str] | None = None,
    display_labels: Mapping[str, str] | None = None,
) -> Mapping[str, Any]:
    """Render the two-panel distribution figure from its one bound table."""

    if not _is_safe_figure_product_id(figure_product):
        raise ValueError("unsafe or malformed figure product id")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bound = _load_binding(
        run_dir=Path(run_dir), resolved_inputs=resolved_inputs, step_id=step_id
    )
    display_labels = figure_language_labels(
        display_labels,
        load_bound_variable_descriptions(run_dir=Path(run_dir), resolved_inputs=resolved_inputs),
    )
    frame, binding, source_name = bound.frame, bound.binding, bound.path.name
    levels, total, design, contrast = _validate(frame)
    counts_only = str(design["interval_method"]) == "none_counts_only"
    panel_templates = (
        EXPOSURE_OUTCOME_DISTRIBUTION_COUNTS_ONLY_FIGURE_PANELS
        if counts_only
        else EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_PANELS
    )

    full_source = out_dir / f"{figure_product}_input_source_data.csv"
    prevalence_source = out_dir / f"{figure_product}_prevalence_source_data.csv"
    outcome_source = out_dir / f"{figure_product}_outcome_source_data.csv"
    contrast_source = out_dir / f"{figure_product}_risk_difference_source_data.csv"
    frame.to_csv(full_source, index=False)
    levels[
        [
            "exposure_level",
            "exposure_level_index",
            "n_rows",
            "exposure_denominator",
            "exposure_pct",
            "exposure_ci_low_pct",
            "exposure_ci_high_pct",
            "exposure_standard_error_pct",
            "exposure_interval_covariance",
            "exposure_interval_cluster_count",
            "exposure_interval_cluster_size_square_sum",
        ]
    ].to_csv(prevalence_source, index=False)
    levels[
        [
            "exposure_level",
            "exposure_level_index",
            "outcome_events",
            "outcome_denominator",
            "outcome_observed_n",
            "outcome_missing_n",
            "outcome_rate_pct",
            "ci_low_pct",
            "ci_high_pct",
            "outcome_standard_error_pct",
            "outcome_interval_covariance",
            "outcome_interval_cluster_count",
            "outcome_interval_cluster_size_square_sum",
        ]
    ].to_csv(outcome_source, index=False)
    if contrast is not None:
        # Keep the figure source as an exact, row-addressable projection of the
        # parent table.  ``contrast`` also carries reader conveniences derived
        # across the two exposure rows (their labels, risks, and denominators),
        # so serialising that mapping creates a new synthetic row that no parent
        # row can authenticate.  The parent already stores the prespecified RD
        # and its uncertainty on its unique ``overall`` row; publish only those
        # same-name fields plus the row identity used by the source-data gate.
        contrast_columns = [
            "risk_difference_n",
            "risk_difference_pct",
            "risk_difference_standard_error_pct",
            "risk_difference_ci_low_pct",
            "risk_difference_ci_high_pct",
            "risk_difference_covariance",
            "risk_difference_cluster_count",
            "risk_difference_reference_index",
            "risk_difference_comparison_index",
            "risk_difference_effect_measure",
            "risk_difference_interval_method",
        ]
        parent_contrast = frame.loc[[total.name], contrast_columns].copy()
        parent_contrast.insert(0, "source_row_index", [int(total.name)])
        parent_contrast.to_csv(contrast_source, index=False)

    # This renderer also runs in report-revision worker threads on desktop
    # hosts. Never let backend auto-selection create a native GUI window.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = apply_publication_style()
    exposure_column = str(design["exposure_column"])
    labels = [project_internal_display_label(label, None) for label in _labels(
        levels, level_labels, exposure=exposure_column, display_labels=display_labels,
    )]
    # Reader names: the Planner's label, else the identifier in plain words.
    exposure_name = project_internal_display_label(display_label(exposure_column, display_labels), None)
    outcome_name = project_internal_display_label(display_label(design["outcome_column"], display_labels), None)
    # A 0/1 indicator without Planner level names reads Yes/No under the
    # variable's own name. Rows keep the order the design declared.
    indicator = [binary_level(value) for value in levels["exposure_level"]]
    unnamed_indicator = (
        sorted(code for code in indicator if code is not None) == [0, 1]
        and labels == [str(value) for value in levels["exposure_level"]]
    )
    binary = sorted(code for code in indicator if code is not None) == [0, 1]
    if unnamed_indicator:
        labels = ["Yes" if code == 1 else "No" for code in indicator]
    drawn = levels
    # One accent colour for the groups; an indicator's absent level is the
    # neutral comparator, so the two panels read the same group the same way.
    colours = [
        palette["neutral"] if binary and code == 0 else palette["blue"] for code in indicator
    ]
    ink, ink_2, ink_3 = palette["baseline"], palette["ink_2"], palette["ink_3"]
    mask = {"facecolor": "white", "edgecolor": "none", "pad": 0.3}
    positions = list(range(len(drawn)))
    bar_height = 0.56

    row_height = 0.42 if len(drawn) <= 3 else 0.3
    height = 1.15 + row_height * len(drawn) + (0.45 if contrast is not None else 0.0)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.2, height), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.1]},
    )
    bottom_inches = 0.42 + (0.45 if contrast is not None else 0.0)
    fig.subplots_adjust(
        left=0.30, right=0.97, bottom=bottom_inches / height,
        top=1.0 - 0.36 / height, wspace=0.1,
    )
    for axis in (ax_a, ax_b):
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)

    prevalence = drawn["exposure_pct"].astype(float)
    prevalence_low = drawn["exposure_ci_low_pct"].astype(float) if not counts_only else prevalence
    prevalence_high = drawn["exposure_ci_high_pct"].astype(float) if not counts_only else prevalence
    ax_a.barh(positions, [100.0] * len(positions), height=bar_height,
              color=palette["track"], zorder=1)
    ax_a.barh(positions, prevalence, height=bar_height, color=colours, zorder=2)
    if not counts_only:
        ax_a.errorbar(
            prevalence, positions,
            xerr=[prevalence - prevalence_low, prevalence_high - prevalence],
            fmt="none", ecolor=ink_2, elinewidth=0.8, zorder=3,
        )
    ax_a.set_yticks(positions)
    label_font = ax_a.get_yticklabels()[0].get_fontproperties()
    canvas = fig.canvas.get_renderer()
    label_width = fig.bbox.width * 0.25
    wrapped_labels = [
        _wrap_category_label(label, renderer=canvas, font=label_font, width=label_width)
        for label in labels
    ]
    max_lines = max(label.count("\n") + 1 for label in wrapped_labels)
    if max_lines > 1:
        # Find a common compact width without adding lines or splitting Latin
        # terms. Character-count wrapping can strand a single trailing glyph.
        low_width, high_width = label_width / max_lines, label_width
        for _ in range(8):
            candidate_width = (low_width + high_width) / 2
            candidates = [
                _wrap_category_label(label, renderer=canvas, font=label_font, width=candidate_width)
                for label in labels
            ]
            if max(label.count("\n") + 1 for label in candidates) > max_lines:
                low_width = candidate_width
            else:
                high_width, wrapped_labels = candidate_width, candidates
    ax_a.set_yticklabels(wrapped_labels)
    # The column head is set at 7 pt and wrapped to balanced lines, like the
    # labels below it, instead of leaving a short last line.
    header_font = label_font.copy()
    header_font.set_size(7)
    header = _wrap_category_label(
        exposure_name, renderer=canvas, font=header_font, width=label_width
    )
    header_lines = header.count("\n") + 1
    if header_lines > 1:
        low_width, high_width = label_width / header_lines, label_width
        for _ in range(8):
            candidate_width = (low_width + high_width) / 2
            candidate = _wrap_category_label(
                exposure_name, renderer=canvas, font=header_font, width=candidate_width
            )
            if candidate.count("\n") + 1 > header_lines:
                low_width = candidate_width
            else:
                high_width, header = candidate_width, candidate
    rendered_width = max(
        canvas.get_text_width_height_descent(part, font, False)[0]
        for label, font in [*((label, label_font) for label in wrapped_labels), (header, header_font)]
        for part in label.split("\n")
    )
    fig.subplots_adjust(left=max(0.12, (rendered_width + fig.dpi * 0.24) / fig.bbox.width))
    # One aligned category axis serves both panels. Repeating a long clinical
    # label in the inter-panel gutter can cover the neighbouring data marks.
    ax_a.set_ylim(len(labels) - 0.35, -0.65)
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel(f"Share of {int(total['n_rows']):,} analysed records (%)")
    ax_a.set_title("Exposure distribution", pad=6)
    for position, pct, high in zip(positions, prevalence, prevalence_high):
        # Inside a long bar's end when no interval runs through it.
        inside = counts_only and float(pct) > 72.0
        ax_a.annotate(
            f"{float(pct):.1f}%", xy=(float(pct if inside else high), position),
            xytext=(-3 if inside else 3, 0), textcoords="offset points",
            ha="right" if inside else "left", va="center", fontsize=7, fontweight="bold",
            color="white" if inside else ink, zorder=4,
        )

    rate = drawn["outcome_rate_pct"].astype(float)
    low = drawn["ci_low_pct"].astype(float) if not counts_only else rate
    high = drawn["ci_high_pct"].astype(float) if not counts_only else rate
    overall_rate = _finite(total.get("outcome_rate_pct"))
    ax_b.barh(positions, rate, height=bar_height, color=colours, zorder=2)
    if not counts_only:
        ax_b.errorbar(
            rate, positions, xerr=[rate - low, high - rate],
            fmt="none", ecolor=ink_2, elinewidth=0.8, zorder=3,
        )
    ax_b.tick_params(axis="y", left=False, labelleft=False)
    # Room for the value and count after the longest mark (about 80 pt at
    # these sizes, more with an unobserved note); a proportion ends at 100%.
    axis_points = ax_b.get_position().width * 7.2 * 72.0
    label_points = 80.0 + (60.0 if int(drawn["outcome_missing_n"].max()) else 0.0)
    room = min(label_points / axis_points, 0.6)
    longest = max(float(high.max()), overall_rate or 0.0)
    upper, step = _nice_axis_ceiling(min(longest / (1.0 - room), 100.0))
    ax_b.set_xlim(min(0.0, float(low.min())), upper)
    ax_b.set_xticks([step * index for index in range(int(round(upper / step)) + 1)])
    ax_b.set_xlabel(f"{outcome_name} (%)")
    ax_b.set_title(f"{outcome_name} by group", pad=6)
    if overall_rate is not None and len(drawn) > 1:
        ax_b.axvline(overall_rate, color=ink_2, linewidth=0.6, linestyle=(0, (2.5, 2)), zorder=1)
        ax_b.annotate(
            f"All records {overall_rate:.1f}%", xy=(overall_rate, len(labels) - 0.35),
            xytext=(3, 2), textcoords="offset points", ha="left", va="bottom",
            fontsize=6.0, color=ink_2,
        )
    for position, estimate, end, events, denominator, missing in zip(
        positions, rate, high, drawn["outcome_events"],
        drawn["outcome_denominator"], drawn["outcome_missing_n"],
    ):
        suffix = f" · {int(missing):,} unobserved" if int(missing) else ""
        count = f"{int(events):,} / {int(denominator):,}{suffix}"
        if float(end) > (1.0 - room) * upper:
            # Near the axis end the pair reads right-aligned at the edge, masked
            # over any interval line it crosses.
            note = ax_b.annotate(
                count, xy=(upper, position), xytext=(0, 0), textcoords="offset points",
                ha="right", va="center", fontsize=6.0, color=ink_3, zorder=4, bbox=mask,
            )
            ax_b.annotate(
                f"{float(estimate):.1f}%", xy=(0.0, 0.5), xycoords=note, xytext=(-7, 0),
                textcoords="offset points", ha="right", va="center", fontsize=7,
                fontweight="bold", color=ink, zorder=4, bbox=mask,
            )
            continue
        value = ax_b.annotate(
            f"{float(estimate):.1f}%", xy=(float(end), position), xytext=(4, 0),
            textcoords="offset points", ha="left", va="center", fontsize=7,
            fontweight="bold", color=ink, zorder=4, bbox=mask,
        )
        ax_b.annotate(
            count, xy=(1.0, 0.5), xycoords=value, xytext=(4, 0), textcoords="offset points",
            ha="left", va="center", fontsize=6.0, color=ink_3, zorder=4, bbox=mask,
        )
    # Each letter sits on its title's line: A at the figure's edge, B just
    # left of its title.
    for axis, letter, left_inches in ((ax_a, "A", 0.04), (ax_b, "B", None)):
        box = axis.get_position()
        width_inches, height_inches = box.width * 7.2, box.height * height
        x = (
            (left_inches - box.x0 * 7.2) / width_inches
            if left_inches is not None else -0.14 / width_inches
        )
        add_panel_label(axis, letter, x=x, y=1.0 + 5.0 / 72.0 / height_inches)
    # The variable's name heads the category column: right-aligned with the
    # category labels it names, so it reads as their column head rather than a
    # stray line under letter A. Its measured width sets a left anchor, so the
    # SVG text box an export audit estimates grows into the plot, not off the
    # canvas.
    pad_pixels = float(matplotlib.rcParams["ytick.major.pad"]) * fig.dpi / 72.0
    header_pixels = max(
        canvas.get_text_width_height_descent(part, header_font, False)[0]
        for part in header.split("\n")
    )
    axis_pixels = ax_a.get_position().width * fig.bbox.width
    ax_a.text(
        -(pad_pixels + header_pixels) / axis_pixels, 1.0, header,
        transform=ax_a.transAxes, ha="left", va="top", ma="right",
        fontproperties=header_font, color=ink_2,
    )
    contrast_note = ""
    if contrast is not None:
        covariance = contrast["risk_difference_covariance"]
        covariance_label = (
            "HC1" if covariance == "hc1" else VARIANCE_ESTIMATOR_DISPLAY_NAMES[covariance].lower()
        )
        coverage = 100.0 * float(contrast["confidence_level"])
        contrast_annotation = (
            f"Risk difference (comparison − reference): "
            f"{float(contrast['risk_difference_pct']):.1f} pp "
            f"({coverage:.0f}% CI "
            f"{float(contrast['risk_difference_ci_low_pct']):.1f} to "
            f"{float(contrast['risk_difference_ci_high_pct']):.1f}); "
            f"{covariance_label}"
        )
        ax_b.annotate(
            textwrap.fill(
                contrast_annotation,
                width=70,
                break_long_words=False,
                break_on_hyphens=False,
            ),
            xy=(0.0, 0.0), xycoords="axes fraction", xytext=(0, -24),
            textcoords="offset points", ha="left", va="top",
            fontsize=6.0, linespacing=1.25, color=ink_2,
        )
        contrast_note = (
            " The observed, unadjusted risk difference is comparison minus "
            "reference with a Wald-normal interval using "
            f"{covariance_label} covariance."
        )
    outcome_evidence = [outcome_source.name]
    if contrast is not None:
        outcome_evidence.append(contrast_source.name)
    source_data = [full_source.name, prevalence_source.name, *outcome_evidence]

    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            "The declared exposure levels and their outcome rates are rendered "
            "from one digest-verified, self-contained parent table."
        ),
        archetype="quantitative_grid",
        width_mm=183.0,
        height_mm=86.0,
        panels=[
            {
                "panel_id": panel_templates[0].panel_id,
                "title": "Exposure distribution",
                "role": panel_templates[0].article_role,
                "claim": (
                    "The parent's declared exposure levels partition the analysed "
                    "denominator, which each row carries with it."
                ),
                "evidence_ids": [prevalence_source.name],
                "metadata": {
                    "article_role": (
                        panel_templates[0].article_role
                    ),
                    "chart_type": (
                        panel_templates[0].chart_type
                    ),
                    "source_products": list(
                        panel_templates[0].source_products
                    ),
                    "source_data": [prevalence_source.name],
                },
            },
            {
                "panel_id": panel_templates[1].panel_id,
                "title": "Outcome proportion by group",
                "role": panel_templates[1].article_role,
                "claim": (
                    "Events, the denominator they are taken over, and the "
                    + ("observed proportion" if counts_only else "interval")
                    + " are shown for every declared level."
                ),
                "evidence_ids": outcome_evidence,
                "metadata": {
                    "article_role": (
                        panel_templates[1].article_role
                    ),
                    "chart_type": (
                        panel_templates[1].chart_type
                    ),
                    "source_products": list(
                        panel_templates[1].source_products
                    ),
                    "source_data": outcome_evidence,
                },
            },
        ],
        source_data=source_data,
        reader_caption=(
            "Exposure distribution and observed outcome proportions. "
            f"Exposure: {exposure_name}; outcome: {outcome_name}. "
            "(A) Bars show each declared exposure level's share of the analysis cohort. "
            "(B) Points show the observed outcome proportion within each level. "
            "Annotations give percentages and their numerators/denominators. "
            + (
                "Outcome denominators include all declared analysis records. "
                if design['denominator_policy'] == 'all_declared_rows'
                else "Outcome denominators include only records with an observed outcome; "
                "unobserved counts are shown separately when present. "
            )
            + "Missing-outcome policy: "
            + {
                "fail_closed": "unobserved outcomes are not permitted. ",
                "exclude_from_denominator": "unobserved outcomes are excluded from the denominator. ",
                "structural_absence_is_non_event": "declared structural absence is counted as no event. ",
            }[str(design['missing_outcome_policy'])]
            + (
                "No confidence intervals or hypothesis tests are shown. "
                if counts_only else (
                    f"Error bars are {100 * float(design['confidence_level']):g}% "
                    + ("Wilson confidence intervals. " if design['interval_method'] == 'wilson'
                       else "Fixed-weight patient-cluster Hoeffding confidence bounds. "
                       "The target is the expected stay proportion conditional on "
                       "the observed patient weights, with independent patient clusters; "
                       "bounds may span 0–100%. "
                       if design['interval_method'] == 'patient_weighted_hoeffding'
                       else "patient-cluster-robust Wald confidence intervals. ")
                )
            )
            + ("" if contrast is None else contrast_note + " The difference does not estimate a causal effect. ")
            + "Records are not necessarily distinct patients. These descriptive "
            "displays do not estimate an adjusted or causal effect."
        ),
        statistics_note=(
            (
                "Counts, denominators, and observed percentages are reproduced "
                "from the bound parent table; no uncertainty is computed. "
                if counts_only
                else "Percentages and intervals are reproduced from the bound parent table. "
            )
            + "Outcome rates are taken over "
            f"{design['denominator_policy']} with missing outcomes handled as "
            f"{design['missing_outcome_policy']}. "
            + (
                ""
                if counts_only
                else f"Intervals are {design['interval_method']} at {float(design['confidence_level']):.3g} coverage. "
            )
            + "The renderer "
            "treats the overall exposure share as a structural 100% total, "
            "not an estimated proportion, so it intentionally carries no "
            "inferential interval. The renderer "
            "re-derives each published quantity from the counts beside it and "
            "introduces no cohort, exposure, outcome, denominator, or "
            "missing-data decision of its own." + contrast_note + (
                " The descriptive contrast does not authorize association or causal interpretation."
                if contrast is not None else ""
            )
        ),
    )
    # The contract is written by the exporter, not here: it decides the export
    # formats from the contract itself, so serialising a second copy alongside
    # would be a second source of truth for what was exported.
    outputs = save_publication_figure(
        fig,
        out_dir / figure_product,
        contract=contract,
        formats=("png", "svg", "pdf", "tiff"),
        dpi=300,
    )
    plt.close(fig)
    contract_path = outputs["contract"]
    figure_files = [path.name for key, path in outputs.items() if key != "contract"]

    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "analysis_family": "descriptive",
        "rendering_only": True,
        "deterministic_standard_analysis": "exposure_outcome_distribution_figure",
        "interpretation_class": "exposure_outcome_distribution_figure",
        "interpretation_ceiling": "descriptive_unadjusted_not_causal",
        "source_input": EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT,
        "source_table": source_name,
        "source_sha256": binding.get("sha256"),
        "source_evidence_id": binding.get("evidence_id"),
        "source_rows_consumed": int(len(frame)),
        "cohort_n": int(total["n_rows"]),
        # Echo only non-result design coordinates from the bound table.  The RD
        # numbers remain in the digest-bound parent and its source-data
        # projection; copying them into this rendering-only step summary makes
        # the renderer look like a second effect-estimation owner.
        "declared_design": {
            key: (
                None
                if _absent(value)
                else float(value)
                if key == "confidence_level"
                else int(float(value))
                if key
                in {
                    "outcome_positive_index",
                    "risk_difference_reference_index",
                    "risk_difference_comparison_index",
                }
                else str(value)
            )
            for key, value in design.items()
            if not str(key).startswith("risk_difference_")
        },
        "figure_path": f"{figure_product}.png",
        "figure_contract": contract_path.name,
        "contract_files": [contract_path.name],
        "figure_files": figure_files,
        "source_data_files": source_data,
        "output_files": {f"figure:{figure_product}": f"{figure_product}.png"},
        "adjusted_effect": None,
    }
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return summary
