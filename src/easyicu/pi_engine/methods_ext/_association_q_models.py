"""Numerical kernels for the X156-Q declaration adapter."""

import numpy as np
from scipy import stats
from scipy.special import expit
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial, Poisson
from statsmodels.miscmodels.ordinal_model import OrderedModel


def _design(x, *, intercept):
    design = (
        sm.add_constant(np.asarray(x), has_constant="add")
        if intercept
        else np.asarray(x)
    )
    if (
        len(design) <= design.shape[1] + 2
        or np.linalg.matrix_rank(design) != design.shape[1]
    ):
        raise ValueError("Design is rank deficient or undersupported.")
    return design


def _result(fit, index, *, ratio=True):
    beta = np.asarray(fit.params)
    bounds = np.asarray(fit.conf_int())
    interval = np.r_[beta[index], bounds[index]]
    covariance = np.asarray(fit.cov_params())
    if (
        not getattr(
            fit, "converged", getattr(fit, "mle_retvals", {}).get("converged", True)
        )
        or not np.isfinite(beta).all()
        or not np.isfinite(covariance).all()
        or not np.isfinite(bounds).all()
    ):
        raise ValueError("Model or covariance did not settle.")
    return (np.exp(interval) if ratio else interval), beta, covariance


def regression(x, y, kind):
    design = _design(x, intercept=True)
    if kind == "linear":
        fit = sm.OLS(y, design).fit()
    elif kind == "modified_poisson":
        fit = sm.GLM(y, design, family=sm.families.Poisson()).fit(
            maxiter=100, cov_type="HC0"
        )
    else:
        fit = sm.Logit(y, design).fit(disp=False, maxiter=100)
        if np.max(np.abs(fit.params)) > 30:
            raise ValueError("The logit fit may be separated.")
    return _result(fit, 1, ratio=kind != "linear")


def count_model(x, y, family, offset):
    design = _design(x, intercept=True)
    poisson = Poisson(y, design, offset=offset).fit(disp=False, maxiter=300)
    interval, _, _ = _result(poisson, 1)
    mu = np.asarray(poisson.predict())
    statistic = float(np.sum((y - mu) ** 2 - y) / np.sqrt(2 * np.sum(mu**2)))
    diagnostics = dict(
        method="poisson_nb2_score",
        statistic=statistic,
        p_value=float(stats.norm.sf(statistic)),
        overdispersed=bool(statistic > stats.norm.ppf(0.95)),
        pearson_ratio=float(np.sum((y - mu) ** 2 / mu) / (len(y) - design.shape[1])),
    )
    if family == "negative_binomial":
        fit = NegativeBinomial(y, design, offset=offset, loglike_method="nb2").fit(
            disp=False, maxiter=300
        )
        interval, beta, _ = _result(fit, 1)
        diagnostics["alpha"] = float(beta[-1])
    if not np.isfinite([statistic, diagnostics["pearson_ratio"]]).all():
        raise ValueError("Dispersion diagnostic is undefined.")
    return interval, diagnostics


def ordered_model(x, y):
    design = _design(x, intercept=False)
    model = OrderedModel(y, design, distr="logit")
    fit = model.fit(method="bfgs", disp=False, maxiter=300)
    interval, beta, _ = _result(fit, 0)
    # Project category-specific scores off the threshold and common-slope scores.
    n, p = design.shape
    thresholds = model.transform_threshold_params(beta)[1:-1]
    cdf = expit(thresholds - (design @ beta[:p])[:, None])
    probability = np.diff(np.column_stack([np.zeros(n), cdf, np.ones(n)]), axis=1)
    if (probability <= 0).any():
        raise ValueError("Ordered probabilities are degenerate.")
    observed = model.endog[:, None]
    cuts = np.arange(len(thresholds))
    eta = (
        cdf
        * (1 - cdf)
        * (
            (observed == cuts) / probability[:, :-1]
            - (observed == cuts + 1) / probability[:, 1:]
        )
    )
    nuisance = np.column_stack([eta, -design * eta.sum(axis=1)[:, None]])
    extra = (-eta[:, :-1, None] * design[:, None, :]).reshape(n, -1)
    efficient = extra - nuisance @ np.linalg.lstsq(nuisance, extra, rcond=None)[0]
    covariance = efficient.T @ efficient
    df = extra.shape[1]
    if np.linalg.matrix_rank(covariance) != df:
        raise ValueError("Proportional odds diagnostic is undersupported.")
    score = efficient.sum(axis=0)
    statistic = max(0.0, float(score @ np.linalg.solve(covariance, score)))
    p_value = float(stats.chi2.sf(statistic, df))
    return interval, dict(
        method="proportional_odds_score",
        df=df,
        statistic=statistic,
        p_value=p_value,
        violated=p_value < 0.05,
    )
