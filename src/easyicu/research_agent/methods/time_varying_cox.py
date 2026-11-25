"""Piecewise time-varying coefficients for a Cox survival model.

The caller owns the interval cut points and model columns.  This module only
expands one-row-per-subject survival data into start/stop form, fits the sealed
extended Cox model, and returns interval-specific linear contrasts.  It does
not choose cut points, covariates, or a headline estimand.  A refusal says
whether the data left the design without an estimate or the caller passed an
input the design does not accept; the caller decides what each means.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any, Callable, Literal, Sequence, get_args

TimeVaryingVarianceEstimator = Literal["cluster_robust_sandwich", "delete_patient_jackknife"]
DEFAULT_TIME_VARYING_VARIANCE: TimeVaryingVarianceEstimator = "cluster_robust_sandwich"

#: Data conditions under which the sealed design has no estimate.
TimeVaryingNotEstimableReason = Literal[
    "follow_up_ends_by_final_cutpoint",
    "interval_without_event",
    "did_not_converge",
    "invalid_contrast_variance",
    "non_finite_estimate",
]
TIME_VARYING_NOT_ESTIMABLE_REASONS = frozenset(get_args(TimeVaryingNotEstimableReason))
LandmarkIntervalUnavailableReason = TimeVaryingNotEstimableReason | Literal["runner_budget_exceeded"]


class TimeVaryingCoxError(ValueError):
    """The sealed piecewise-Cox design could not be estimated.

    ``reason`` is a ``TimeVaryingNotEstimableReason`` when the data leave the
    design without an estimate, else ``invalid_input``: columns, cut points or
    rows the design does not accept.
    """

    def __init__(self, message: str, *, reason: str = "invalid_input") -> None:
        if (
            reason != "invalid_input"
            and reason not in TIME_VARYING_NOT_ESTIMABLE_REASONS
        ):
            raise ValueError(f"unknown time-varying Cox refusal reason {reason!r}")
        super().__init__(message)
        self.reason = reason


def fit_piecewise_time_varying_cox(
    frame: Any,
    *,
    duration_col: str,
    event_col: str,
    covariates: Sequence[str],
    interval_cutpoints: Sequence[float],
    exposure_col: str,
    variance_estimator: TimeVaryingVarianceEstimator = DEFAULT_TIME_VARYING_VARIANCE,
    before_patient_refits: Callable[[int, float], None] | None = None,
) -> Any:
    """Fit an extended Efron Cox model with patient-clustered inference.

    Use the bound patient groups, or one patient per input episode when
    grouping is absent. Each contrast uses a sandwich covariance unless
    the caller explicitly selects whole-patient deletion.
    """
    import numpy as np
    import pandas as pd

    from .patient_cluster_survival import clustered_interval_table, groups_for

    if variance_estimator not in get_args(TimeVaryingVarianceEstimator):
        raise TimeVaryingCoxError("unsupported time-varying Cox variance estimator")
    started = time.monotonic()
    groups = groups_for(frame)
    if groups is None:
        groups = np.arange(len(frame))
    arguments = dict(
        duration_col=duration_col, event_col=event_col, covariates=covariates,
        interval_cutpoints=interval_cutpoints, exposure_col=exposure_col,
    )
    if variance_estimator == DEFAULT_TIME_VARYING_VARIANCE:
        result = _fit_piecewise_contrasts(frame, sandwich_groups=groups, **arguments)
        return result.assign(variance_method=variance_estimator)

    result = _fit_piecewise_contrasts(frame, **arguments)
    if before_patient_refits is not None:
        before_patient_refits(len(pd.unique(groups)), time.monotonic() - started)

    def coefficients(subset):
        return _fit_piecewise_contrasts(subset, **arguments)["coefficient"].to_numpy()

    return clustered_interval_table(frame, result, coefficients, groups=groups)


def _fit_piecewise_contrasts(
    frame, *, duration_col, event_col, covariates, interval_cutpoints, exposure_col,
    sandwich_groups=None,
):
    """Fit the unchanged episode-split model and form its Wald contrasts."""
    import numpy as np
    import pandas as pd
    from lifelines import CoxTimeVaryingFitter
    from lifelines.exceptions import ConvergenceWarning
    from scipy.stats import norm

    columns = [str(value) for value in covariates]
    if not columns or len(columns) != len(set(columns)):
        raise TimeVaryingCoxError("time-varying Cox covariates must be unique")
    if exposure_col not in columns:
        raise TimeVaryingCoxError("time-varying Cox exposure is not a covariate")
    required = {duration_col, event_col, *columns}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise TimeVaryingCoxError(
            "time-varying Cox input lacks columns: " + ", ".join(missing)
        )
    cutpoints = tuple(float(value) for value in interval_cutpoints)
    if (
        not cutpoints
        or any(not math.isfinite(value) or value <= 0 for value in cutpoints)
        or tuple(sorted(set(cutpoints))) != cutpoints
    ):
        raise TimeVaryingCoxError(
            "time-varying Cox cut points must be finite, unique, and increasing"
        )

    source = frame[[duration_col, event_col, *columns]].copy()
    for column in source.columns:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    if source.isna().any().any() or not np.isfinite(source.to_numpy(dtype=float)).all():
        raise TimeVaryingCoxError(
            "time-varying Cox input must be finite complete cases"
        )
    duration = source[duration_col].to_numpy(dtype=float)
    event = source[event_col].to_numpy(dtype=int)
    if (duration <= 0).any() or not np.isin(event, [0, 1]).all():
        raise TimeVaryingCoxError(
            "time-varying Cox durations must be positive and events binary"
        )
    if cutpoints[-1] >= float(duration.max()):
        raise TimeVaryingCoxError(
            "time-varying Cox final cut point must precede observed follow-up",
            reason="follow_up_ends_by_final_cutpoint",
        )

    interval_starts = (0.0, *cutpoints)
    interval_ends = (*cutpoints, float(duration.max()))
    # An exposure group with no event in an interval has no finite estimate
    # for that interval's contrast; the fitter would return a divergent
    # coefficient that can still look finite.  Refuse before fitting.
    exposure = source[exposure_col].to_numpy(dtype=float)
    levels = np.unique(exposure)
    event_interval = np.searchsorted(np.asarray(cutpoints), duration, side="left")
    if len(levels) == 2:
        for level in levels:
            counts = np.bincount(
                event_interval[(event == 1) & (exposure == level)],
                minlength=len(interval_starts),
            )
            empty = [str(index + 1) for index, count in enumerate(counts) if count == 0]
            if empty:
                raise TimeVaryingCoxError(
                    f"time-varying Cox exposure group {level:g} has no event in "
                    f"interval {', '.join(empty)}",
                    reason="interval_without_event",
                )
    else:
        # A continuous exposure's interval coefficient rests on that
        # interval's events alone; without one it is not identified.
        counts = np.bincount(event_interval[event == 1], minlength=len(interval_starts))
        empty = [str(index + 1) for index, count in enumerate(counts) if count == 0]
        if empty:
            raise TimeVaryingCoxError(
                f"time-varying Cox has no event in interval {', '.join(empty)}",
                reason="interval_without_event",
            )
    records: list[dict[str, Any]] = []
    values = source[columns].to_numpy(dtype=float)
    for subject_id, (subject_duration, subject_event, row) in enumerate(
        zip(duration, event, values, strict=True)
    ):
        for interval_index, start in enumerate(interval_starts):
            if start >= subject_duration:
                break
            stop = min(subject_duration, interval_ends[interval_index])
            record: dict[str, Any] = {
                "__subject_id": subject_id,
                "__start": start,
                "__stop": stop,
                "__event": int(subject_event and stop == subject_duration),
            }
            for column, value in zip(columns, row, strict=True):
                record[column] = value
                for later_index in range(1, len(interval_starts)):
                    record[f"{column}__interval_{later_index + 1}"] = (
                        value if interval_index == later_index else 0.0
                    )
            records.append(record)
    long_frame = pd.DataFrame.from_records(records)
    if int(long_frame["__event"].sum()) != int(event.sum()):
        raise TimeVaryingCoxError("time-varying Cox expansion changed event count")

    # A separated or non-converged fit still returns coefficients; refuse it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fitter = CoxTimeVaryingFitter()
        fitter.fit(
            long_frame,
            id_col="__subject_id",
            start_col="__start",
            stop_col="__stop",
            event_col="__event",
            show_progress=False,
        )
    nonconvergence = [
        str(item.message).split(". ", 1)[0]
        for item in caught if issubclass(item.category, ConvergenceWarning)
    ]
    if nonconvergence:
        raise TimeVaryingCoxError(
            f"time-varying Cox model did not converge: {nonconvergence[0]}",
            reason="did_not_converge",
        )
    terms = [str(value) for value in fitter.params_.index]
    term_index = {term: index for index, term in enumerate(terms)}
    covariance = fitter.variance_matrix_.to_numpy(dtype=float)
    coefficients = fitter.params_.to_numpy(dtype=float)
    if sandwich_groups is not None:
        from .patient_cluster_survival import counting_process_covariance

        try:
            covariance = counting_process_covariance(
                long_frame[terms].to_numpy(dtype=float),
                long_frame["__start"].to_numpy(dtype=float),
                long_frame["__stop"].to_numpy(dtype=float),
                long_frame["__event"].to_numpy(dtype=bool),
                sandwich_groups[long_frame["__subject_id"].to_numpy()],
                coefficients,
                covariance,
                cutpoints,
            )
        except ValueError as error:
            raise TimeVaryingCoxError(
                str(error), reason="invalid_contrast_variance",
            ) from error
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in term_index:
            raise TimeVaryingCoxError(
                f"time-varying Cox fit omitted covariate {column!r}"
            )
        for interval_index, (start, stop) in enumerate(
            zip(interval_starts, interval_ends, strict=True)
        ):
            contrast = np.zeros(len(terms), dtype=float)
            contrast[term_index[column]] = 1.0
            interaction = None
            if interval_index:
                interaction = f"{column}__interval_{interval_index + 1}"
                if interaction not in term_index:
                    raise TimeVaryingCoxError(
                        f"time-varying Cox fit omitted interaction {interaction!r}"
                    )
                contrast[term_index[interaction]] = 1.0
            coefficient = float(contrast @ coefficients)
            variance = float(contrast @ covariance @ contrast)
            if not math.isfinite(variance) or variance <= 0:
                raise TimeVaryingCoxError(
                    f"time-varying Cox contrast variance is invalid for {column!r}",
                    reason="invalid_contrast_variance",
                )
            standard_error = math.sqrt(variance)
            z_value = coefficient / standard_error
            rows.append(
                {
                    "term": column,
                    "is_exposure": column == exposure_col,
                    "interval_index": interval_index + 1,
                    "interval_start_days": start,
                    "interval_end_days": stop,
                    "coefficient": coefficient,
                    "standard_error": standard_error,
                    "hazard_ratio": math.exp(coefficient),
                    "ci_low": math.exp(coefficient - 1.96 * standard_error),
                    "ci_high": math.exp(coefficient + 1.96 * standard_error),
                    "p_value": 2.0 * float(norm.sf(abs(z_value))),
                    "base_term": column,
                    "interaction_term": interaction,
                    "method": "piecewise_time_varying_cox",
                }
            )
    result = pd.DataFrame(rows)
    numeric = result[
        [
            "coefficient",
            "standard_error",
            "hazard_ratio",
            "ci_low",
            "ci_high",
            "p_value",
        ]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise TimeVaryingCoxError(
            "time-varying Cox produced non-finite estimates",
            reason="non_finite_estimate",
        )
    return result


__all__ = [
    "TIME_VARYING_NOT_ESTIMABLE_REASONS",
    "DEFAULT_TIME_VARYING_VARIANCE",
    "TimeVaryingCoxError",
    "TimeVaryingNotEstimableReason",
    "TimeVaryingVarianceEstimator",
    "fit_piecewise_time_varying_cox",
]
