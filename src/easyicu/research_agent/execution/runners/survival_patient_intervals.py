"""Patient-level uncertainty for the signed suite's Kaplan-Meier RMST contrast."""

import numpy as np
from scipy.stats import norm

from ...methods.patient_cluster_survival import (
    groups_for,
    has_repeated_patients,
    jackknife_covariance,
)
from ...methods.rmst import rmst


def _administrative_rmst_deletions(frame, *, sealed, tau):
    """Exact delete-patient KM areas when censoring occurs only at the horizon."""
    import pandas as pd

    duration = frame[sealed.derived_time_column].to_numpy()
    event = frame[sealed.derived_event_column].to_numpy()
    if np.any((event == 0) & (duration < tau)):
        return None

    groups, patients = pd.factorize(groups_for(frame))
    exposure = frame[sealed.derived_exposure_column].to_numpy()
    means = []
    for level in (1, 0):
        mask = exposure == level
        removed = np.bincount(groups[mask], minlength=len(patients))
        remaining = np.count_nonzero(mask) - removed
        if np.any(remaining == 0):
            raise ValueError("patient-deletion RMST loses an exposure group")
        # Up to tau the KM survival is the empirical survival function.
        # Its integral is the mean of the observed durations clipped at tau.
        times = np.minimum(duration[mask], tau)
        deleted_time = np.bincount(groups[mask], weights=times, minlength=len(patients))
        means.append((times.sum() - deleted_time) / remaining)
    return np.column_stack((*means, means[0] - means[1]))


def clustered_rmst_table(frame, *, sealed, table, tau):
    if not has_repeated_patients(frame):
        return table.copy()

    def estimates(subset):
        values = []
        for level in (1, 0):
            group = subset.loc[subset[sealed.derived_exposure_column].eq(level)]
            if group.empty:
                raise ValueError("patient-deletion RMST loses an exposure group")
            values.append(
                rmst(
                    group[sealed.derived_time_column],
                    group[sealed.derived_event_column],
                    tau,
                ).rmst
            )
        return [*values, values[0] - values[1]]

    values = _administrative_rmst_deletions(frame, sealed=sealed, tau=tau)
    if values is None:
        covariance = jackknife_covariance(frame, estimates)
    else:
        centered = values - values.mean(axis=0)
        covariance = (len(values) - 1) / len(values) * centered.T @ centered
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    result = table.copy()
    for index, prefix in enumerate(
        ("exposed_rmst", "comparator_rmst", "rmst_difference")
    ):
        value = float(result.loc[0, prefix + "_days"])
        low, high = (
            ("ci_low", "ci_high")
            if index == 2
            else (prefix + "_ci_low", prefix + "_ci_high")
        )
        result.loc[0, low] = value - 1.96 * se[index]
        result.loc[0, high] = value + 1.96 * se[index]
    if se[2] <= 0:
        raise ValueError("patient-deletion RMST contrast variance is not estimable")
    result.loc[0, "standard_error"] = se[2]
    result.loc[0, "p_value"] = 2 * norm.sf(
        abs(result.loc[0, "rmst_difference_days"] / se[2])
    )
    result["variance_method"] = "delete_patient_jackknife"
    return result
