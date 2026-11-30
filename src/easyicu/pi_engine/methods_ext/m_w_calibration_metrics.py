"""Calibration of fixed probabilities in one declared evaluation table."""

import warnings

import numpy as np
from scipy.special import logit
import statsmodels.api as sm
from statsmodels.tools import sm_exceptions as errors

from ..tools_w6_common import Column, Spec, TableParams, rounded
from ._w_inputs import declare, read_table, require_support
from .m_h_survival_inputs import numeric


class Calibration(Spec):
    outcome: Column
    probability: Column


def _calibrate(y, p):
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6))
    if np.unique(logits).size == 1:
        return "not_estimable_constant_probability", None, None
    a, b = logits[y == 1], logits[y == 0]
    if a.min() > b.max() or b.min() > a.max():
        return "not_estimable_perfect_separation", None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", errors.PerfectSeparationWarning)
            model = sm.GLM(y, sm.add_constant(logits), sm.families.Binomial())
            fit = model.fit(maxiter=100, tol=1e-10)
    except errors.PerfectSeparationWarning:
        return "not_estimable_perfect_separation", None, None
    except (errors.PerfectSeparationError, np.linalg.LinAlgError):
        fit = None
    if fit is not None and fit.converged and np.isfinite(fit.params).all():
        return "estimated", *map(float, fit.params)
    return "not_estimable_nonconvergence", None, None


def _fit(ctx, params):
    s = params.model
    rows = read_table(ctx, params, [s.outcome, s.probability])
    y, p = numeric(rows[s.outcome], allow_boolean=True), numeric(rows[s.probability])
    if not y.isin([0, 1]).all() or not p.between(0, 1).all():
        raise ValueError("Require binary outcomes and probabilities in [0, 1].")
    events = int(y.sum())
    require_support(ctx, events, len(y) - events)
    status, intercept, slope = _calibrate(y.to_numpy(), p.to_numpy())
    return dict(
        **rounded(ctx, n=len(y), events=events),
        calibration_status=status,
        calibration_intercept=intercept,
        calibration_slope=slope,
        brier_score=None if "constant" in status else float(((y - p) ** 2).mean()),
    )


METHODS = [
    declare(
        "calibration_metrics",
        TableParams[Calibration],
        _fit,
        "Calibration and Brier score.",
    )
]
