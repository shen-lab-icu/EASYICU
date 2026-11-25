"""Patient grouping shared by the signed survival estimators.

The signed owner supplies grouping. It is never inferred from a value or a
column name. Model frames keep that vector through complete-case selection
and sensitivity restrictions; it is not a model covariate.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..contracts.dependence import resolve_patient_groups

_GROUPS = "easyicu_patient_groups"


def bind_groups(model, source, dependence):
    if dependence is None:
        return
    values = source.loc[model.index, dependence.group_source]
    if values.isna().any():
        raise ValueError("patient grouping contains missing identities")
    resolved = resolve_patient_groups(values, requirement=dependence)
    model.attrs[_GROUPS] = dict(zip(model.index, resolved.groups, strict=True))


def groups_for(frame):
    mapping = frame.attrs.get(_GROUPS)
    if mapping is None:
        return None
    groups = np.asarray([mapping[index] for index in frame.index], dtype=object)
    if len(set(groups)) < 2:
        raise ValueError("patient-clustered inference requires at least two patients")
    return groups


def cox_fit_arguments(frame):
    """Lifelines' patient sandwich covariance, retaining the same Cox fit."""
    groups = groups_for(frame)
    if groups is None or len(pd.unique(groups)) == len(groups):
        return frame, {}
    key = "__host_patient_cluster"
    if key in frame.columns:
        raise ValueError("patient cluster column collides with a model term")
    return frame.assign(**{key: groups}), {"cluster_col": key, "robust": True}


def _prefix_cox_scores(fitter, X, E, weights):
    """Factor lifelines' row-ordered score residuals into two prefix sums."""
    x = X.to_numpy()
    event = E.to_numpy(dtype=int)
    weights = weights.to_numpy()
    phi = np.exp(x @ (fitter.params_.values * fitter._norm_std.values))
    weighted_phi = weights * phi
    risk = weighted_phi[::-1].cumsum()[::-1]
    risk_x = (x * weighted_phi[:, None])[::-1].cumsum(axis=0)[::-1]
    mean = risk_x / risk[:, None]
    event_weight = event * weights / risk
    expected = x * event_weight.cumsum()[:, None] - (
        mean * event_weight[:, None]
    ).cumsum(axis=0)
    return (event[:, None] * (x - mean) - phi[:, None] * expected) * weights[:, None]


def _efron_interval_scores(x, start, stop, event, coefficients):
    """Compute Lin–Wei score residuals within one piecewise interval.

    Each row is at risk at event times in (start, stop]. Subtract endpoint
    prefix sums for its expected score, then correct tied failures for their
    fractional removal during the Efron substeps.
    """
    failures = np.flatnonzero(event)
    if not len(failures):
        return np.zeros_like(x)
    times, tie, counts = np.unique(stop[failures], return_inverse=True, return_counts=True)
    first = np.r_[0, counts.cumsum()[:-1]]
    substep = np.arange(len(failures)) - np.repeat(first, counts)
    fraction = substep / np.repeat(counts, counts)
    substep_tie = np.repeat(np.arange(len(times)), counts)

    left = np.searchsorted(times, start, side="right")
    right = np.searchsorted(times, stop, side="right")
    at_risk = left < right
    x = x - x[at_risk].mean(axis=0)
    eta = x @ coefficients
    risk = np.zeros(len(x))
    risk[at_risk] = np.exp(eta[at_risk] - eta[at_risk].max())
    moments = np.column_stack((risk, risk[:, None] * x))
    changes = np.zeros((len(times) + 1, moments.shape[1]))
    np.add.at(changes, right, moments)
    np.add.at(changes, left, -moments)
    tied = np.zeros_like(changes[:-1])
    np.add.at(tied, tie, moments[failures])
    adjusted = (
        changes[:0:-1].cumsum(axis=0)[::-1][substep_tie]
        - fraction[:, None] * tied[substep_tie]
    )
    denominator = adjusted[:, :1]
    if not np.isfinite(adjusted).all() or np.any(denominator <= 0):
        raise ValueError("invalid Efron risk sums for patient covariance")
    mean = adjusted[:, 1:] / denominator
    integrals = np.column_stack((np.ones(len(mean)), mean)) / denominator

    prefix = np.vstack((np.zeros((1, moments.shape[1])), integrals.cumsum(axis=0)))
    boundaries = np.r_[first, len(failures)]
    expected = prefix[boundaries[right]] - prefix[boundaries[left]]
    scores = risk[:, None] * (expected[:, 1:] - x * expected[:, :1])

    event_mean = np.add.reduceat(mean, first, axis=0) / counts[:, None]
    correction = np.add.reduceat(integrals * fraction[:, None], first, axis=0)[tie]
    scores[failures] += (
        x[failures] - event_mean[tie]
        + risk[failures, None] * (x[failures] * correction[:, :1] - correction[:, 1:])
    )
    return scores


def counting_process_covariance(
    x, start, stop, event, groups, coefficients, information_inverse, cutpoints,
):
    """Cluster the scores and apply the bread of the unweighted Efron fit.

    No episode row spans a cutpoint, so score integration can restart at
    each cutpoint. Scaling hazards within each block prevents predictors
    in other intervals from dominating its risk weights. Patient scores
    still sum across all blocks before the outer product.
    """
    cluster, labels = pd.factorize(groups, sort=False)
    if len(labels) < 2:
        raise ValueError("patient covariance requires at least two clusters")
    cluster_scores = np.zeros((len(labels), x.shape[1]))
    intervals = np.searchsorted(cutpoints, start, side="right")
    for index in range(len(cutpoints) + 1):
        rows = intervals == index
        scores = _efron_interval_scores(x[rows], start[rows], stop[rows], event[rows], coefficients)
        np.add.at(cluster_scores, cluster[rows], scores)
    influences = cluster_scores @ information_inverse
    return influences.T @ influences


def fit_landmark_cox(frame, *, duration_col, event_col, robust_progress=None):
    """Fit the lifelines Efron Cox model with its patient sandwich covariance.

    The locked lifelines sandwich uses row order within ties. Keep that
    convention and reuse its centering, risk sums and patient aggregation.
    """
    from lifelines import CoxPHFitter
    from lifelines.fitters.coxph_fitter import SemiParametricPHFitter

    class PrefixScoreModel(SemiParametricPHFitter):
        def _compute_score_within_strata(self, X, _T, E, weights, entries):
            return _prefix_cox_scores(self, X, E, weights)

        def _compute_sandwich_estimator(self, X, T, E, weights):
            with robust_progress() if robust_progress is not None else nullcontext():
                return super()._compute_sandwich_estimator(X, T, E, weights)

    class LandmarkCoxPHFitter(CoxPHFitter):
        def _fit_model_breslow(self, *args, **kwargs):
            model = PrefixScoreModel(alpha=self.alpha)
            return model.fit(*args, **kwargs)

    fit_frame, kwargs = cox_fit_arguments(frame)
    fitter = LandmarkCoxPHFitter() if kwargs else CoxPHFitter()
    return fitter.fit(fit_frame, duration_col=duration_col, event_col=event_col, **kwargs)


def group_structure(frame):
    groups = groups_for(frame)
    if groups is None:
        return None
    counts = pd.Series(groups).value_counts()
    return {
        "rule": "keep_each_stay_cluster_by_patient",
        "n_patients": int(len(counts)),
        "n_stays": int(len(frame)),
        "patients_with_multiple_stays": int(counts.gt(1).sum()),
        "stay_count_distribution": {
            str(n): int(count) for n, count in counts.value_counts().items()
        },
    }


def has_repeated_patients(frame):
    """Use the original independent-stay estimator when every patient occurs once.

    A sandwich or delete-patient variance need not numerically equal the
    original model variance even with singleton clusters. Preserve that
    estimator on the actual analysis subset when there is no dependence.
    """
    groups = groups_for(frame)
    return groups is not None and len(pd.unique(groups)) < len(groups)


def jackknife_covariance(frame, estimate, *, groups=None):
    """Delete one whole patient at a time; never delete individual stays.

    This fallback serves estimators without an analytic patient sandwich.
    Every deletion must be estimable. There is no successful-only variance.
    """
    if groups is None:
        groups = groups_for(frame)
    if groups is None:
        raise ValueError("patient jackknife requires bound grouping")
    unique = pd.unique(groups)
    values = np.asarray(
        [estimate(frame.loc[groups != group]) for group in unique], dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("patient jackknife has a non-finite estimate")
    values = values.reshape(len(unique), -1)
    centered = values - values.mean(axis=0)
    return (len(unique) - 1) / len(unique) * centered.T @ centered


def clustered_ph_test(
    frame, *, duration_col, event_col, covariates, time_transform="km"
):
    """Scaled Schoenfeld residual trends with patient sandwich covariance.

    Regress each event residual on transformed event time with an intercept,
    using statsmodels' cluster covariance. The global test retains the
    existing conservative Bonferroni rule. Event-free patients remain in the
    fitted Cox risk sets; the residual regression uses patients with events.
    """
    from lifelines import CoxPHFitter, KaplanMeierFitter
    import statsmodels.api as sm

    groups = groups_for(frame)
    if groups is None:
        raise ValueError("clustered PH test requires grouping")
    if not has_repeated_patients(frame):
        from .ph_schoenfeld import ph_test

        return ph_test(
            frame,
            duration_col=duration_col,
            event_col=event_col,
            covariates=covariates,
            time_transform=time_transform,
        )
    columns = [duration_col, event_col, *covariates]
    source = frame[columns].copy()
    fitter = CoxPHFitter().fit(source, duration_col=duration_col, event_col=event_col)
    residuals = fitter.compute_residuals(source, kind="scaled_schoenfeld")
    event_times = source.loc[residuals.index, duration_col]
    if time_transform != "km":
        raise ValueError(
            "clustered PH diagnostic requires the sealed KM time transform"
        )
    km = KaplanMeierFitter().fit(source[duration_col], source[event_col])
    times = 1 - km.predict(event_times).to_numpy()
    if np.ptp(times) <= 0:
        raise ValueError("PH diagnostic has no event-time contrast")
    labels = pd.Series(groups, index=frame.index).loc[residuals.index].to_numpy()
    if len(set(labels)) < 2:
        raise ValueError("PH diagnostic needs events in at least two patients")
    rows = []
    for column in covariates:
        fit = sm.OLS(residuals[column].to_numpy(), sm.add_constant(times)).fit(
            cov_type="cluster",
            cov_kwds={"groups": labels},
            use_t=False,
        )
        p = float(fit.pvalues[1])
        if not np.isfinite(p):
            raise ValueError("patient-clustered PH trend is not estimable")
        rows.append(
            {
                "covariate": column,
                "test_statistic": float(fit.tvalues[1] ** 2),
                "p_value": p,
            }
        )
    best = min(rows, key=lambda row: row["p_value"])
    rows.append(
        {
            "covariate": "global",
            "test_statistic": best["test_statistic"],
            "p_value": min(1.0, len(rows) * best["p_value"]),
        }
    )
    return pd.DataFrame(rows).assign(
        variance_method="patient_cluster_sandwich_residual_trend"
    )


def clustered_interval_table(frame, table, estimate, *, groups):
    covariance = jackknife_covariance(frame, estimate, groups=groups)
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    result = table.copy()
    beta = result["coefficient"].to_numpy(dtype=float)
    if len(se) != len(result) or np.any(se <= 0):
        raise ValueError("patient interval covariance is not estimable")
    result["standard_error"] = se
    result["ci_low"] = np.exp(beta - 1.96 * se)
    result["ci_high"] = np.exp(beta + 1.96 * se)
    result["p_value"] = 2 * norm.sf(np.abs(beta / se))
    result["variance_method"] = "delete_patient_jackknife"
    return result
