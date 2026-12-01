"""Association and causal sensitivity methods with analysis-only claims."""

from math import erfc, exp, expm1, isfinite, log, sqrt
from stat import S_ISREG
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, ValidationError, model_validator
from scipy.special import expit
from statsmodels.api import Logit, OLS
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from easyicu.runtime.platform_compat import SecureDirectory

from ..table_names import identifier_table_name
from .. import tools_methods as pi
from ..contracts import ToolResult
from ..registry import _err
from ._sensitivity_mediation import mediate

Ratio = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
Probability = Annotated[float, Field(strict=True, gt=0, lt=1)]
Covariates = Annotated[list[pi.Column], Field(max_length=40)]
TablePath = Annotated[
    str, Field(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet$")
]


def _method(model):
    def decorate(analysis):
        def run(ctx, params):
            try:
                validated = model.model_validate(params)
            except ValidationError:
                return _err(
                    "pe_invalid_arguments",
                    "Method parameters did not match the schema.",
                )
            return pi._execute(
                validated, ctx, run=lambda p, c: analysis(c, p)
            ).model_dump(exclude_none=True)

        return run

    return decorate


def _result(summary, **data):
    if any(not isfinite(value) for value in data.values() if isinstance(value, float)):
        raise pi._MethodError("The analysis produced a non-finite estimate.")
    return ToolResult(
        status="ok", summary=summary, data=dict(claim_ceiling="analysis_only", **data)
    )


def _rows(ctx, params, columns, binary=None):
    name = params.table_path.removeprefix("tables/")
    if identifier_table_name(name.removesuffix(".parquet")):
        raise pi._MethodError("Select a table built under a non-identifying name.")
    with SecureDirectory(ctx.workspace / "tables") as tables:
        info = tables.stat(name)
        if not S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise pi._MethodError(
                "Select a regular workspace table with a single link."
            )
        frame = pi._read(params, ctx, columns)
        after = tables.stat(name)
        if (after.st_ino, after.st_ctime_ns) != (info.st_ino, info.st_ctime_ns):
            raise pi._MethodError("The workspace table changed during analysis.")
    if any(dtype.kind in "mM" for dtype in frame.dtypes):
        raise pi._MethodError("Model columns must use numeric measurements.")
    rows = pi._complete(frame, columns)
    events = pi._binary(rows[binary]) if binary is not None else None
    if not pi._supported(len(rows), ctx, events) or pi._count(
        len(rows), ctx
    ) < pi._minimum(ctx):
        raise pi._small_cell()
    pi._check_binary_terms(rows, columns, ctx)
    return rows


class EValue(pi._Spec):
    estimate: Ratio
    estimate_type: Literal["rr", "or", "hr"]
    ci: tuple[Ratio, Ratio] | None = None
    baseline_prevalence: Probability | None = Field(
        default=None,
        description="Observed outcome prevalence in the estimate's cohort, required for OR.",
    )

    @model_validator(mode="after")
    def check_effect(self):
        if (self.estimate_type == "or") != (self.baseline_prevalence is not None):
            raise ValueError(
                "Declare observed baseline prevalence for an odds ratio only."
            )
        if self.ci is not None and not self.ci[0] <= self.estimate <= self.ci[1]:
            raise ValueError(
                "The ordered confidence interval must contain the estimate."
            )
        return self


@_method(EValue)
def evalue(ctx, params):
    def risk_ratio(value):
        if params.estimate_type == "or":
            prevalence = min(1 - 1e-6, max(1e-6, params.baseline_prevalence))
            return value / (1 - prevalence + prevalence * value)
        if params.estimate_type == "hr":
            half = log(0.5)
            return expm1(half * sqrt(value)) / expm1(half / sqrt(value))
        return value

    def strength(value):
        ratio = max(value, 1 / value)
        return ratio + sqrt(ratio * (ratio - 1))

    point = strength(risk_ratio(params.estimate))
    bound = None
    if params.ci is not None:
        low, high = params.ci
        bound = (
            1.0 if low <= 1 <= high else strength(risk_ratio(low if low > 1 else high))
        )
    conversion = {
        "rr": "risk_ratio",
        "or": "observed_prevalence_approximation",
        "hr": "common_outcome_approximation",
    }
    return _result(
        "E-value sensitivity computed.",
        estimate=params.estimate,
        estimate_type=params.estimate_type,
        e_value=point,
        e_value_lower_bound=bound,
        conversion=conversion[params.estimate_type],
    )


class PanelFit(pi._Spec):
    table_path: TablePath
    covariates: Covariates = Field(default_factory=list)


class PanelVariant(PanelFit):
    axis: Literal["cohort", "adjustment"]


class RobustnessPanel(pi._Spec):
    exposure: pi.Column
    outcome: pi.Column
    estimate_type: Literal["linear", "or"]
    primary: PanelFit
    variants: Annotated[list[PanelVariant], Field(min_length=1, max_length=12)]

    @model_validator(mode="after")
    def check_specifications(self):
        def identity(fit):
            columns = [self.exposure, self.outcome, *fit.covariates]
            if len(set(columns)) != len(columns):
                raise ValueError("Model roles must use distinct columns.")
            return fit.table_path, frozenset(fit.covariates)

        primary = identity(self.primary)
        seen = {primary}
        for fit in self.variants:
            key = identity(fit)
            changes = tuple(left != right for left, right in zip(primary, key))
            if key in seen or changes != (
                fit.axis == "cohort",
                fit.axis == "adjustment",
            ):
                raise ValueError(
                    "Each distinct variant must change its declared axis only."
                )
            seen.add(key)
        return self


def _panel_fit(ctx, params, fit):
    terms = [params.exposure, *fit.covariates]
    is_odds = params.estimate_type == "or"
    rows = _rows(
        ctx, fit, [params.outcome, *terms], params.outcome if is_odds else None
    )
    design = np.column_stack((np.ones(len(rows)), rows[terms]))
    if len(rows) <= len(terms) + 2 or np.linalg.matrix_rank(design) != design.shape[1]:
        raise pi._MethodError("The declared panel model cannot identify its effects.")
    model = Logit if is_odds else OLS
    fitted = model(rows[params.outcome].to_numpy(), design)
    result = fitted.fit(disp=False, maxiter=100) if is_odds else fitted.fit()
    if is_odds and (
        not result.mle_retvals["converged"]
        or (np.abs(result.predict() - 0.5) >= 0.5 - 1e-6).any()
    ):
        raise PerfectSeparationError
    point, (low, high) = result.params[1], result.conf_int()[1]
    if is_odds:
        point, low, high = map(exp, (point, low, high))
    return dict(**pi._interval(point, low, high), n=pi._count(len(rows), ctx))


@_method(RobustnessPanel)
def robustness_panel(ctx, params):
    primary = _panel_fit(ctx, params, params.primary)
    variants, fitted, worst = [], [primary], {}
    for spec in params.variants:
        try:
            row = _panel_fit(ctx, params, spec)
        except pi._SmallCellError:
            row = dict(n=None, status="withheld")
        except (PerfectSeparationError, np.linalg.LinAlgError, OverflowError):
            row = dict(n=None, status="not_estimable")
        else:
            fitted.append(row)
            prior = worst.get(spec.axis)
            if prior is None or abs(row["estimate"]) < abs(prior):
                worst[spec.axis] = row["estimate"]
        variants.append(dict(axis=spec.axis, **row))
    return _result(
        "Robustness panel computed for the declared specifications.",
        estimate_type=params.estimate_type,
        primary=primary,
        variants=variants,
        variants_fitted=len(fitted) - 1,
        range_low=min(row["ci_low"] for row in fitted) if worst else None,
        range_high=max(row["ci_high"] for row in fitted) if worst else None,
        worst_by_axis=worst,
    )


class NegativeControl(pi._Spec):
    table_path: TablePath
    predictor: pi.Column
    outcome: pi.Column


@_method(NegativeControl)
def negative_control(ctx, params):
    rows = _rows(ctx, params, [params.predictor, params.outcome], params.outcome)
    if len(rows) < 30:
        raise pi._MethodError("The negative-control probe needs more complete cases.")
    design = np.column_stack((np.ones(len(rows)), rows[params.predictor]))
    outcome = rows[params.outcome].to_numpy()
    coef = np.zeros(2)
    for _ in range(50):
        eta = design @ coef
        probability = expit(np.clip(eta, -40, 40))
        weight = probability * (1 - probability)
        covariance = np.linalg.inv(design.T @ (weight[:, None] * design))
        working = eta + (outcome - probability) / np.maximum(weight, 1e-9)
        update = covariance @ (design.T @ (weight * working))
        if np.max(np.abs(update - coef)) < 1e-6:
            break
        coef = update
    else:
        raise pi._MethodError("The negative-control fit did not converge.")
    se = sqrt(covariance[1, 1])
    beta = float(update[1])
    p_value = erfc(abs(beta / se) / sqrt(2))
    return _result(
        "Negative-control association computed.",
        **pi._interval(exp(beta), exp(beta - 1.96 * se), exp(beta + 1.96 * se)),
        n=pi._count(len(rows), ctx),
        p_value=p_value,
        significant_at_005=p_value < 0.05,
    )


class Mediation(pi._Spec):
    table_path: TablePath
    exposure: pi.Column
    mediator: pi.Column
    outcome: pi.Column
    covariates: Covariates = Field(default_factory=list)
    outcome_type: Literal["linear", "binary"] = "linear"
    assume_no_interaction: Literal[True] = Field(
        description="Assume no exposure–mediator interaction."
    )
    assume_sequential_ignorability: Literal[True] = Field(
        description="Assume no unmeasured confounding of the declared mediation paths."
    )
    n_bootstrap: Annotated[int, Field(strict=True, ge=1, le=5000)] = 1000
    ci_level: Probability = 0.95
    random_state: Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)] = 0

    @model_validator(mode="before")
    @classmethod
    def require_assumptions(cls, value):
        if isinstance(value, dict) and not all(
            value.get(key) is True
            for key in ("assume_no_interaction", "assume_sequential_ignorability")
        ):
            raise ValueError(
                "Both identification assumptions require explicit boolean declarations."
            )
        return value


@_method(Mediation)
def mediation(ctx, params):
    columns = [params.exposure, params.mediator, params.outcome, *params.covariates]
    binary = params.outcome_type == "binary"
    rows = _rows(ctx, params, columns, params.outcome if binary else None)
    result = mediate(
        rows[columns].to_numpy(),
        binary,
        params.n_bootstrap,
        params.ci_level,
        params.random_state,
    )
    return _result(
        "Product of coefficients mediation computed under the declared assumptions.",
        **result,
        outcome_type=params.outcome_type,
        effect_scale="log_odds_approximation" if binary else "outcome_units",
        n=pi._count(len(rows), ctx),
        ci_level=params.ci_level,
        assume_no_interaction=True,
        assume_sequential_ignorability=True,
    )


METHODS = [
    dict(
        key="evalue",
        hub_keys=("evalue",),
        params_model=EValue,
        run=evalue,
        summary="Compute E-values for an effect and its confidence interval.",
    ),
    dict(
        key="robustness_panel",
        hub_keys=("robustness_panel",),
        params_model=RobustnessPanel,
        run=robustness_panel,
        summary="Compare a primary effect with declared cohort or adjustment variants.",
    ),
    dict(
        key="negative_control",
        hub_keys=("negative_control",),
        params_model=NegativeControl,
        run=negative_control,
        summary="Check a negative-control outcome by unadjusted logistic regression.",
    ),
    dict(
        key="mediation",
        hub_keys=("mediation",),
        params_model=Mediation,
        run=mediation,
        summary="Estimate direct and indirect effects by the product of coefficients with bootstrap intervals.",
    ),
]
