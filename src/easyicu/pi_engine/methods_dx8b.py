"""Opt-in inference for the PI regression tools."""

from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, constr, model_serializer, model_validator
from pydantic.json_schema import WithJsonSchema
from scipy.special import expit
from scipy.stats import chi2, norm

from easyicu.research_agent.methods import rcs_dose_response as rcs_kernel

OptionColumn = Annotated[
    constr(min_length=1, max_length=128, strip_whitespace=True) | None,
    WithJsonSchema({"type": ["string", "null"]}),
]
UNSET = Field(default_factory=lambda: None)
_KNOTS = rcs_kernel.KNOT_QUANTILES[4]
_PERCENTILES = (10, 25, 75, 90)
_Z = norm.ppf(0.975)


class RegressionOptions(BaseModel):
    rcs: OptionColumn = UNSET
    patient_cluster: OptionColumn = UNSET

    @property
    def enhanced(self):
        marginal = getattr(self, "marginal_exposure", None)
        return bool(self.rcs or self.patient_cluster or marginal)

    @model_validator(mode="after")
    def _validate_exposures(self):
        if self.rcs and self.rcs not in self.covariates:
            raise ValueError("rcs must be a continuous covariate.")
        marginal = getattr(self, "marginal_exposure", None)
        if marginal and (marginal not in self.covariates or marginal == self.rcs):
            raise ValueError("marginal_exposure must be a separate binary covariate.")
        return self

    @model_serializer(mode="wrap")
    def _dump_options(self, handler):
        payload = super()._dump_options(handler)
        for name in ("rcs", "patient_cluster", "marginal_exposure"):
            if payload.get(name) is None:
                payload.pop(name, None)
        return payload


def _patient_units(tm, keys):
    if keys.dtype.kind not in "iufOU" or keys.isna().any():
        raise tm._MethodError("Patient grouping requires nonmissing text or numbers.")
    if keys.dtype.kind in "iuf" and not np.isfinite(keys).all():
        raise tm._MethodError("Patient grouping requires finite numbers.")
    if pd.api.types.is_string_dtype(keys):
        keys = keys.str.strip()
    if keys.eq("").any() or keys.isna().any():
        raise tm._MethodError("Patient grouping requires nonblank scalar values.")
    return pd.Series(pd.factorize(keys)[0], index=keys.index)


def _check_cells(tm, units, levels, expected, ctx):
    counts = units.groupby(levels, observed=True).nunique()
    if len(counts) != expected or counts.min() < tm._minimum(ctx):
        raise tm._small_cell()


def prepare(rows, spec, design, ctx):
    from . import tools_methods as tm

    groups = None
    units = pd.Series(np.arange(len(rows)), index=rows.index)
    if spec.patient_cluster:
        groups = units = _patient_units(tm, rows[spec.patient_cluster])
        if groups.nunique() < tm._minimum(ctx):
            raise tm._small_cell()
        for column in [spec.outcome, *spec.covariates]:
            if rows[column].nunique() == 2:
                _check_cells(tm, units, rows[column], 2, ctx)
    if exposure := getattr(spec, "marginal_exposure", None):
        tm._binary(rows[exposure])
        _check_cells(tm, units, [rows[exposure], rows[spec.outcome]], 4, ctx)
    if not spec.rcs:
        return groups, None
    values = design[spec.rcs].to_numpy()
    knots = np.quantile(values, _KNOTS)
    if np.unique(values).size <= len(knots) or not np.all(np.diff(knots) > 0):
        raise tm._MethodError("RCS requires a continuous exposure with distinct knots.")
    grid = np.percentile(values, [50, *_PERCENTILES])
    _check_cells(tm, units, np.searchsorted(grid[[1, 0, -1]], values), 4, ctx)
    names = ["__rcs_first", "__rcs_second"]
    if design.columns.intersection(names).size:
        raise tm._MethodError("A covariate name conflicts with the spline basis.")
    design[names] = rcs_kernel._rcs_columns(values, knots)[:, 1:]
    basis = rcs_kernel._rcs_columns(grid, knots)
    return groups, ([spec.rcs, *names], basis[1:] - basis[0])


def _spline(tm, emit, exposure, spline, coefficients, covariance):
    names, contrasts = spline
    beta = coefficients[names].to_numpy()
    cov = covariance.loc[names, names].to_numpy()
    try:
        scores = np.linalg.solve(np.linalg.cholesky(cov[1:, 1:]), beta[1:])
    except np.linalg.LinAlgError:
        raise tm._MethodError("Spline covariance is singular.") from None
    statistic = float(scores @ scores)
    if not np.isfinite(statistic):
        raise tm._MethodError("Spline Wald statistic must be finite.")
    for percentile, contrast in zip(_PERCENTILES, contrasts, strict=True):
        label = f"{exposure} (p{percentile} vs p50)"
        emit(f"rcs_p{percentile}", label, contrast @ beta, contrast @ cov @ contrast)
    df = len(scores)
    return dict(
        statistic=statistic,
        df=df,
        p_value=float(chi2.sf(statistic, df)),
        knot_percentiles=", ".join(f"{q:.0%}" for q in _KNOTS),
    )


def _marginal(tm, emit, exposure, design, coefficients, covariance):
    risks, gradients = [], []
    # The complete-case covariate distribution stays fixed in the delta method.
    for level in (0, 1):
        matrix = design.assign(**{exposure: level}, const=1.0)[
            coefficients.index
        ].to_numpy()
        p = expit(matrix @ coefficients.to_numpy())
        risks.append(float(p.mean()))
        gradients.append(matrix.T @ (p * (1 - p)) / len(p))
    r0, r1 = risks
    g0, g1 = gradients
    if not (0 < r0 < 1 and 0 < r1 < 1):
        raise tm._MethodError("Marginal risks are at the probability boundary.")
    effects = (("RR", np.log(r1 / r0), g1 / r1 - g0 / r0), ("RD", r1 - r0, g1 - g0))
    for measure, effect, gradient in effects:
        variance = gradient @ covariance.to_numpy() @ gradient
        emit(f"marginal_{measure.lower()}", exposure, effect, variance, measure)
    return dict(risk_unexposed=r0, risk_exposed=r1)


def augment(estimates, fit, spec, design, spline, ctx, counts):
    from . import tools_methods as tm

    if not spec.enhanced:
        return {}
    extra = {"variance_estimator": fit.variance_estimator}
    if spec.patient_cluster:
        extra["n_clusters"] = tm._count(fit.cluster_count, ctx)
    marginal = getattr(spec, "marginal_exposure", None)
    if not (spline or marginal):
        return extra
    logistic = hasattr(spec, "marginal_exposure")
    measure = "OR" if logistic else "coefficient"
    beta = pd.Series({term.term: term.estimate for term in fit.terms}, dtype=float)
    if logistic:
        beta = np.log(beta)
    cov = pd.DataFrame(fit.coefficient_covariance, index=beta.index, columns=beta.index)

    def emit(tag, label, effect, variance, scale=measure):
        if not np.isfinite(variance) or variance <= 0:
            raise tm._MethodError("The contrast variance must be finite and positive.")
        margin = _Z * np.sqrt(variance)
        interval = np.array([effect, effect - margin, effect + margin])
        inference = "patient_cluster_rcs" if spec.patient_cluster else "rcs"
        if scale in {"RR", "RD"}:
            suffix = "cluster_delta" if spec.patient_cluster else "delta"
            inference = f"marginal_standardization_{suffix}"
        if scale in {"OR", "RR"}:
            interval = np.exp(interval)
        if scale == "RD":
            interval = interval.clip(-1, 1)
        fields = dict(id=tag, label=label, method=inference, measure=scale)
        estimates.append(tm.Estimate(**fields, **counts, **tm._interval(*interval)))

    if spline:
        extra["rcs_nonlinearity"] = _spline(tm, emit, spec.rcs, spline, beta, cov)
    if marginal:
        extra["marginal_risk"] = _marginal(tm, emit, marginal, design, beta, cov)
    return extra
