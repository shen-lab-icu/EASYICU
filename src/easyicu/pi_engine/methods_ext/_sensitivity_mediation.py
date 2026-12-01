"""Product-of-coefficients kernel and seeded percentile bootstrap."""

import numpy as np
from scipy.stats import t
from sklearn.linear_model import LogisticRegression

from ..tools_methods import _MethodError


def _ols(design, outcome):
    coef, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=None)
    if rank < design.shape[1]:
        raise _MethodError("The mediation design is rank deficient.")
    return coef


def mediate(data, binary, replicates, level, seed):
    x, m, y = data[:, :3].T
    covariates = data[:, 3:]
    intercept = np.ones(len(data))
    mediator_design = np.column_stack((intercept, x, covariates))
    outcome_design = np.column_stack((intercept, x, m, covariates))
    screen = np.column_stack((outcome_design, x * m))
    dof = len(data) - screen.shape[1]
    if dof < 1:
        raise _MethodError(
            "The mediation interaction screen has insufficient degrees of freedom."
        )
    coef = _ols(screen, y)
    residuals = y - screen @ coef
    variance = (residuals @ residuals) / dof
    se = np.sqrt(max(variance * np.linalg.inv(screen.T @ screen)[-1, -1], 0))
    if se > 0:
        interaction_p = float(2 * t.sf(abs(coef[-1] / se), dof))
    else:
        interaction_p = float(abs(coef[-1]) <= 1e-8)
    if interaction_p < 0.05:
        raise _MethodError("The interaction screen rejects the product method.")

    def fit(index):
        a = float(_ols(mediator_design[index], m[index])[1])
        design, target = outcome_design[index], y[index]
        if binary:
            if (
                np.linalg.matrix_rank(design) < design.shape[1]
                or np.unique(target).size != 2
            ):
                raise _MethodError(
                    "The binary mediation outcome model is not estimable."
                )
            model = LogisticRegression(
                penalty=None, solver="lbfgs", random_state=seed, max_iter=5000
            )
            model.fit(design[:, 1:], target)
            if model.n_iter_.max() >= model.max_iter:
                raise _MethodError(
                    "The binary mediation outcome model did not converge."
                )
            direct, b = map(float, model.coef_[0, :2])
        else:
            direct, b = map(float, _ols(design, target)[1:3])
        if not np.isfinite([a, direct, b, a * b, direct + a * b]).all():
            raise _MethodError("The mediation fit produced a non-finite estimate.")
        return direct, a * b, direct + a * b, a, b

    nde, nie, total, a, b = fit(slice(None))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        try:
            draw = fit(rng.integers(0, len(data), len(data)))
        except (ValueError, np.linalg.LinAlgError):
            continue
        draws.append(draw[:3])
    if not draws:
        raise _MethodError("The mediation bootstrap produced no usable replicate.")
    alpha = (1 - level) / 2
    intervals = np.quantile(draws, [alpha, 1 - alpha], axis=0).T
    errors = np.std(draws, axis=0, ddof=1) if len(draws) > 1 else np.zeros(3)
    result = dict(
        nde=nde,
        nie=nie,
        total_effect=total,
        prop_mediated=nie / total if total else None,
        coef_a=a,
        coef_b=b,
        coef_c_prime=nde,
        interaction_p_value=interaction_p,
        method="product_of_coefficients",
        bootstrap_replicates=replicates,
        successful_replicates=len(draws),
    )
    for key, (low, high), error in zip(("nde", "nie", "total"), intervals, errors):
        result[key + "_interval"] = dict(
            lower=float(low), upper=float(high), se=float(error)
        )
    return result
