"""Adjusted exposure contrasts and dose-response on recorded PI cohorts."""

import stat
from functools import partial
from typing import Annotated, Literal, Self

import numpy as np
import pandas as pd
from pydantic import Field, StrictBool, StrictInt, ValidationError, model_validator
from scipy.stats import chi2, norm

from .. import methods_dx8b as dx8b
from .. import tools_methods as tm
from ..receipts import read_analysis, read_population_context
from ..tools_data import BuildTableParams, _output_names

Coordinate = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Level = tm.Column | Coordinate | StrictInt | StrictBool
Measure = Literal["logistic", "linear", "glm_poisson"]


class Term(tm._Spec):
    column: tm.Column
    levels: Annotated[tuple[Level, ...], Field(min_length=2, max_length=12)] | None = (
        None
    )
    reference: Level | None = None

    def _coding(self, defer_reference=False) -> Self:
        if self.levels is None:
            if self.reference is not None:
                raise ValueError("Numeric terms cannot declare a category reference.")
        elif len(set(self.levels)) != len(self.levels) or (
            not defer_reference and self.reference not in self.levels
        ):
            raise ValueError("Declare distinct levels and a reference among them.")
        return self


class Review(tm._Spec):
    table_path: tm.Column
    outcome: tm.Column
    exposure: Term
    adjust: Annotated[tuple[Term, ...], Field(max_length=12)] = ()
    missing: Literal["complete_case"]
    reviewed: StrictBool

    @property
    def columns(self):
        return [
            self.outcome,
            self.exposure.column,
            *(term.column for term in self.adjust),
        ]

    @model_validator(mode="after")
    def _review(self) -> Self:
        for index, term in enumerate((self.exposure, *self.adjust)):
            term._coding(index == 0 and isinstance(self, LandmarkCategorical))
        if not self.reviewed:
            raise ValueError(
                "Review the coding, contrast, adjustment and analysis cohort first."
            )
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Specify a different column for each role.")
        return self


class Adjusted(Review):
    estimator: Measure
    primary_level: Level | None = None

    @model_validator(mode="after")
    def _contrast(self) -> Self:
        levels = self.exposure.levels
        if levels is None:
            if self.primary_level is not None:
                raise ValueError("Numeric exposures use a unit-increment contrast.")
        elif (
            self.primary_level not in levels
            or self.primary_level == self.exposure.reference
        ):
            raise ValueError("Choose a declared non-reference primary level.")
        return self


class Landmark(tm._Spec):
    landmark_hours: Annotated[Coordinate, Field(gt=0)]
    exposure_window: tuple[Coordinate, Coordinate] | None = None

    @model_validator(mode="after")
    def _window(self) -> Self:
        if self.exposure_window is not None:
            start, end = self.exposure_window
            if self.landmark_hours is None or not start < end <= self.landmark_hours:
                raise ValueError("The exposure window must end by the landmark.")
        return self


class Ordered(Adjusted, Landmark):
    landmark_hours: Annotated[Coordinate, Field(gt=0)] | None = None
    estimator: Literal["logistic"] = "logistic"

    @model_validator(mode="after")
    def _order(self) -> Self:
        if len(self.exposure.levels or ()) < 3:
            raise ValueError(
                "Declare at least three levels in increasing exposure order."
            )
        return self


class LandmarkCategorical(Adjusted, Landmark):
    estimator: Literal["logistic"] = "logistic"
    repeated_stay_policy: Literal["independent", "patient_cluster"] = "independent"

    @model_validator(mode="after")
    def _contrast(self) -> Self:
        if None in (self.exposure.levels, self.exposure.reference, self.primary_level):
            raise ValueError("Landmark categorical analysis requires declared levels.")
        return self


class Spline(Review):
    estimator: Literal["logistic", "linear"]
    knots: Annotated[tuple[Coordinate, ...], Field(min_length=3, max_length=7)]
    reference_value: Coordinate
    grid: Annotated[tuple[Coordinate, ...], Field(min_length=2, max_length=40)]

    @model_validator(mode="after")
    def _coordinates(self) -> Self:
        if self.exposure.levels is not None:
            raise ValueError("Spline exposure must be numeric.")
        if any(not np.all(np.diff(points) > 0) for points in (self.knots, self.grid)):
            raise ValueError(
                "Knots and grid must each be in strictly increasing order."
            )
        if not self.grid[0] <= self.reference_value <= self.grid[-1]:
            raise ValueError("The reference must be in the contrast grid range.")
        return self


class LandmarkSpline(Spline, Landmark):
    estimator: Literal["logistic"] = "logistic"
    exposure_window: tuple[Coordinate, Coordinate]


def _read_build(ctx, params):
    path = params.table_path
    journal = read_analysis(ctx)
    build = BuildTableParams.model_validate(journal["tables"].get(path))
    if path != f"tables/{build.name}.parquet":
        raise tm._MethodError("Select a table built in this run.")
    landmark = getattr(params, "landmark_hours", None)
    if landmark != build.landmark_hours:
        raise tm._RiskSetMismatch(
            "Use a build with the reviewed landmark or admission risk set."
        )
    outcomes = build.outcome_columns()
    names = _output_names([*build.concepts, *outcomes])
    slots = dict(zip(names, [*build.concepts, *outcomes], strict=True))
    if any(column not in slots for column in params.columns):
        raise tm._MethodError("Use columns recorded by the build.")
    if landmark is not None:
        outcome = slots[params.outcome]
        exposure_window = slots[params.exposure.column].window
        window = (
            (exposure_window.start_hours, exposure_window.end_hours)
            if exposure_window
            else None
        )
        if (
            outcome not in outcomes
            or outcome.window
            or window != params.exposure_window
        ):
            raise tm._RiskSetMismatch(
                "Match the recorded follow-up outcome and exposure window."
            )
        if any(
            slots[term.column] in outcomes for term in (params.exposure, *params.adjust)
        ):
            raise tm._RiskSetMismatch("Landmark predictors must precede follow-up.")
    table = ctx.workspace / path
    info = table.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise tm._MethodError("Select the regular built table.")
    grouped = isinstance(params, LandmarkCategorical) and build.include_patient_key
    cluster = (
        isinstance(params, LandmarkCategorical)
        and params.repeated_stay_policy == "patient_cluster"
    )
    if cluster and not grouped:
        raise tm._MethodError("Rebuild with verified patient grouping for this policy.")
    if landmark is None or 1 <= landmark <= 72:
        if not read_population_context(ctx, path):
            raise tm._MethodError("The table no longer matches its recorded build.")
    elif grouped and journal.get("grouped_ctime", {}).get(path) != info.st_ctime_ns:
        raise tm._MethodError("The table no longer matches its recorded build.")
    risk = tm._RiskSetSpec(
        risk_set="landmark" if landmark else "admission", landmark_hours=landmark
    )
    private = ("patient_key",) if grouped else ()
    frame = tm._read(params, ctx, params.columns, private=private, risk_set=risk)
    current = table.lstat()
    if (info.st_ino, info.st_mtime_ns, 1) != (
        current.st_ino,
        current.st_mtime_ns,
        current.st_nlink,
    ):
        raise tm._MethodError("The recorded table changed during the read.")
    groups = dx8b._patient_units(tm, frame.pop("patient_key")) if grouped else None
    return frame, groups


def _numeric(series):
    if series.dtype.kind in "mM":
        raise tm._MethodError("Numeric terms cannot contain date or duration values.")
    values = pd.to_numeric(series).astype(float)
    if not np.isfinite(values.dropna()).all():
        raise tm._MethodError("Numeric terms must be finite.")
    return values


def _term(series, term):
    if term.levels is None:
        return _numeric(series)
    coded = tm._group_labels(series, term.levels)
    return coded.str.removeprefix("group_").astype(float)


def _design(ctx, params, frame, groups=None):
    y = _numeric(frame[params.outcome])
    if params.estimator != "linear":
        tm._binary(y.dropna())
    terms = (params.exposure, *params.adjust)
    encoded = pd.DataFrame(
        {term.column: _term(frame[term.column], term) for term in terms}
    )
    complete = y.notna() & encoded.notna().all(axis=1)
    y, encoded = y[complete], encoded[complete]
    events = None if params.estimator == "linear" else tm._binary(y)
    if not tm._supported(len(y), ctx, events):
        raise tm._small_cell()

    design = {}
    min_cell = tm._minimum(ctx)
    for index, term in enumerate(terms):
        values = encoded[term.column]
        levels = term.levels
        if levels is not None or values.nunique() == 2:
            expected = len(levels) if levels is not None else 2
            strata = [values] if events is None else [values, y]
            cells = (
                values.groupby(strata).size()
                if groups is None
                else groups.loc[y.index].groupby(strata).nunique()
            )
            if (
                len(cells) != expected * (1 if events is None else 2)
                or cells.min() < min_cell
            ):
                raise tm._small_cell()
        name = f"term_{index}"
        if levels is None:
            design[name] = values
        else:
            for i, level in enumerate(levels, 1):
                if level != term.reference:
                    design[f"{name}_{i}"] = values.eq(i).astype(float)
    exposure_names = [
        name for name in design if name == "term_0" or name.startswith("term_0_")
    ]
    count = dict(
        n=tm._count(len(y), ctx),
        events=tm._count(events, ctx) if events is not None else None,
    )
    return (
        y,
        pd.DataFrame(design),
        encoded[params.exposure.column],
        exposure_names,
        count,
    )


def _fit(y, design, estimator, groups=None):
    if estimator != "linear" and min(y.sum(), len(y) - y.sum()) <= design.shape[1]:
        raise tm._MethodError("The requested design needs more outcome support.")
    fitted = tm.fit_estimator(
        cohort=None,
        X=design,
        y=y,
        kind=estimator,
        term=design.columns[0],
        variance_estimator="model_based" if groups is None else "cluster_robust",
        cluster_groups=None if groups is None else groups.loc[y.index],
    )
    tm._check_fit(fitted, len(y))
    return fitted


def _estimate(term, label, measure, method, counts, *, p_value=None):
    return tm.Estimate(
        id=term.term,
        label=label,
        measure=measure,
        method=method,
        p_value=p_value,
        **tm._interval(term.estimate, term.ci_low, term.ci_high),
        **counts,
    )


def _absolute_risks(ctx, params, frame, groups):
    outcome = _numeric(frame[params.outcome]).dropna()
    exposure = _term(frame[params.exposure.column], params.exposure).loc[outcome.index]
    levels = len(params.exposure.levels)
    estimates = []
    for index in range(1, levels + 2):
        unknown = index > levels
        subset = outcome[exposure.isna() if unknown else exposure.eq(index)]
        n, events = len(subset), tm._binary(subset)
        supported = tm._supported(n, ctx, events)
        if supported and groups is not None:
            cells = groups.loc[subset.index].groupby(subset).nunique()
            supported = cells.min() >= tm._minimum(ctx)
        estimates.append(
            tm.Estimate(
                id=f"absolute_risk_{index}",
                label="Unknown exposure" if unknown else f"Level {index} absolute risk",
                measure="proportion",
                method="binomial_wilson",
                n=tm._count(n, ctx) if supported else None,
                events=tm._count(events, ctx) if supported else None,
                supported=bool(supported),
                unsupported_reason=None if supported else "small_cell",
                **(tm._prevalence_ci(events, n, "wilson") if supported else {}),
            )
        )
    return estimates


def _contrasts(ctx, params, y, design, exposure, names, counts, *, groups, risks):
    measure = {"linear": "coefficient", "logistic": "OR", "glm_poisson": "RR"}[
        params.estimator
    ]
    if getattr(params, "repeated_stay_policy", None) != "patient_cluster":
        groups = None
    fit = _fit(y, design, params.estimator, groups)
    method = params.estimator if groups is None else "logistic_patient_cluster"
    estimates = []
    levels = params.exposure.levels
    primary = "Unit increment"
    if levels:
        reference = levels.index(params.exposure.reference) + 1
        primary = (
            f"Level {levels.index(params.primary_level) + 1} versus level {reference}"
        )
    for term in fit.terms:
        if term.term == "const":
            continue
        _, role, *level = term.term.split("_")
        if term.term in names:
            label = f"Level {level[0]} versus level {reference}" if levels else primary
        else:
            label = f"Adjustment {role}" + (f" level {level[0]}" if level else "")
        estimates.append(_estimate(term, label, measure, method, counts))
    if isinstance(params, Ordered):
        trend_design = design.drop(columns=names).assign(trend=exposure - 1)
        trend = _fit(y, trend_design, "logistic")
        term = next(term for term in trend.terms if term.term == "trend")
        p_value = float(2 * norm.sf(abs(np.log(term.estimate) / term.se)))
        estimates.append(
            _estimate(
                term, "Per ordered level", "OR", "logistic", counts, p_value=p_value
            )
        )
    summary = "Adjusted association computed on complete cases."
    policy = {}
    if isinstance(params, LandmarkCategorical):
        summary += " Absolute risks use landmark stays with observed outcomes."
        policy["repeated_stay_policy"] = params.repeated_stay_policy
    return tm._result(
        summary,
        [*estimates, *risks],
        files=[tm._effect_plot(ctx, "association", estimates)],
        primary_contrast=primary,
        claim_ceiling="analysis_only",
        variance_estimator=fit.variance_estimator,
        **policy,
    )


def _spline(ctx, params, y, design, exposure, counts):
    knots = np.asarray(params.knots)
    grid = np.asarray(params.grid)
    values = exposure.to_numpy()
    if min(knots[0], grid[0]) < values.min() or max(knots[-1], grid[-1]) > values.max():
        raise tm._MethodError("Knots and grid need observed exposure support.")
    dx8b._check_cells(
        tm,
        pd.Series(np.arange(len(y)), index=y.index),
        np.searchsorted(knots, values),
        len(knots) + 1,
        ctx,
    )
    # Use the same restricted cubic basis as the X172 PI regression tools.
    basis = dx8b.rcs_kernel._rcs_columns
    names = [f"spline_{i}" for i in range(len(knots) - 1)]
    design = design.drop(columns="term_0")
    design[names] = basis(values, knots)
    fit = _fit(y, design, params.estimator)
    terms = {term.term: i for i, term in enumerate(fit.terms)}
    indexes = [terms[name] for name in names]
    beta = np.array([fit.terms[i].estimate for i in indexes])
    measure = "coefficient"
    if params.estimator == "logistic":
        beta, measure = np.log(beta), "OR"
    cov = np.asarray(fit.coefficient_covariance)[np.ix_(indexes, indexes)]
    delta = basis(grid, knots) - basis(np.array([params.reference_value]), knots)
    variances = np.einsum("ij,jk,ik->i", delta, cov, delta)
    if not np.isfinite(variances).all() or (variances < 0).any():
        raise tm._MethodError("The spline contrast variance is invalid.")
    effects = delta @ beta
    critical = 1.96 if isinstance(params, LandmarkSpline) else norm.ppf(0.975)
    margins = critical * np.sqrt(variances)
    intervals = np.column_stack((effects, effects - margins, effects + margins))
    if measure == "OR":
        intervals = np.exp(intervals)
    if not np.isfinite(intervals).all():
        raise tm._MethodError("The spline contrasts are not finite.")
    df = len(knots) - 2
    scores = np.linalg.solve(np.linalg.cholesky(cov[1:, 1:]), beta[1:])
    statistic = float(scores @ scores)
    if not np.isfinite(statistic):
        raise tm._MethodError("The spline Wald statistic is invalid.")
    curve = tm.ResultTable(
        id="spline_curve",
        title="Spline contrasts",
        columns=["exposure_value", "estimate", "ci_low", "ci_high"],
        rows=[
            [float(point), *map(float, triple)]
            for point, triple in zip(grid, intervals, strict=True)
        ],
    )
    return tm._result(
        "Spline association computed on complete cases.",
        tables=[curve],
        **counts,
        measure=measure,
        reference_value=params.reference_value,
        claim_ceiling="analysis_only",
        rcs_nonlinearity=dict(
            statistic=statistic, df=df, p_value=float(chi2.sf(statistic, df))
        ),
    )


def _analyze(params, ctx):
    frame, groups = _read_build(ctx, params)
    if isinstance(params, LandmarkCategorical):
        series = frame[params.exposure.column]
        if (kind := tm._binary_kind(series)) or series.dtype.kind in "iuf":
            zero, one = (0, 1) if kind == "zero_one" else (False, True)
            codes = {False: zero, True: one}
            encode = pd.to_numeric if not kind else lambda v: codes.get(tm._truth(v), v)
            review = params.model_dump()
            term = review["exposure"]
            term["levels"] = [encode(value) for value in term["levels"]]
            term["reference"] = encode(term["reference"])
            review["primary_level"] = encode(review["primary_level"])
            params = LandmarkCategorical.model_validate(review)
        contrasts = {params.exposure.reference, params.primary_level}
        if len(contrasts) != 2 or not contrasts.issubset(params.exposure.levels):
            raise tm._hf.Refused("pe_invalid_arguments")
    args = _design(ctx, params, frame, groups)
    if isinstance(params, Spline):
        y, design, exposure, _, counts = args
        return _spline(ctx, params, y, design, exposure, counts)
    risks = (
        _absolute_risks(ctx, params, frame, groups)
        if isinstance(params, LandmarkCategorical)
        else ()
    )
    return _contrasts(ctx, params, *args, groups=groups, risks=risks)


def _run(model, ctx, params):
    try:
        params = model.model_validate(params)
    except ValidationError:
        return tm.ToolResult(
            status="error",
            error_code="pe_invalid_arguments",
            summary="Check the reviewed association inputs.",
        ).model_dump(mode="json")
    return tm._execute(params, ctx, run=_analyze).model_dump(mode="json")


def _method(key, model, summary, *hub_keys):
    return dict(
        key=key,
        hub_keys=hub_keys,
        params_model=model,
        run=partial(_run, model),
        summary=summary,
    )


METHODS = [
    _method(
        "adjusted_association",
        Adjusted,
        "Reviewed adjusted exposure contrasts.",
        "adjusted-association-model",
    ),
    _method(
        "ordinal_trend",
        Ordered,
        "Adjusted contrasts and per-level trend.",
        "ordinal-dose-response",
        "ordinal_trend",
    ),
    _method(
        "landmark_categorical_association",
        LandmarkCategorical,
        "Adjusted landmark contrasts.",
        "landmark-categorical-association",
    ),
    _method(
        "rcs_spline",
        Spline,
        "Restricted cubic spline curve and Wald test.",
        "rcs_spline",
    ),
    _method(
        "landmark_spline_dose_response",
        LandmarkSpline,
        "Restricted cubic spline curve at a reviewed landmark.",
        "landmark-spline-dose-response",
    ),
]
