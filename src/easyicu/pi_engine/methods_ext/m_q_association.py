"""Linked single-cohort association analyses for X156-Q."""

from functools import partial
from hashlib import sha256
from math import lcm
import re
from stat import S_ISREG
from typing import Annotated, Literal
import warnings

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    AfterValidator,
    model_validator,
)
from scipy import stats
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from easyicu.concept.free_days import derive_free_days

from ..contracts import Estimate, ResultTable, ToolResult
from ..guard import _time_val, safe_text
from ..tools_methods import (
    Column,
    _binary,
    _check_binary_terms,
    _counts_plot,
    _effect_plot,
    _interval,
    _minimum,
    _read,
    _result,
    _small_cell,
    _SmallCellError,
    _supported,
)
from ._association_q_models import count_model, ordered_model, regression


def _safe_label(value):
    return not (_time_val(value) or re.search(r"\d{5,}", value)) and (
        safe_text(value) or _numeric_label(value)
    )


def _unique(values):
    if len(values) != len(set(values)) or not all(map(_safe_label, values)):
        raise ValueError("Declare distinct, disclosure-safe labels.")
    return values


def _numeric_label(value):
    return re.fullmatch(r"-?\d{1,4}(?:\.\d{1,8})?", value)


Columns = Annotated[list[Column], Field(max_length=32), AfterValidator(_unique)]
Levels = Annotated[Columns, Field(min_length=2)]
Support = Literal["mech_vent", "vent_ind", "icu_stay", "vaso_ind"]


class Cohort(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, revalidate_instances="always"
    )

    table_path: Annotated[
        str, Field(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet$")
    ]
    exposure: Column
    covariates: Columns = Field(default_factory=list)
    # Shared complete cases must also have every required model input.
    cohort_columns: Annotated[Columns, Field(min_length=1)] | None = None


class Outcome(Cohort):
    outcome: Column


class Ladder(Outcome):
    family: Literal["logistic", "linear", "modified_poisson"] = "logistic"
    minimal: Columns

    @model_validator(mode="after")
    def validate_tiers(self):
        if not set() < set(self.minimal) < set(self.covariates):
            raise ValueError("Use strictly nested adjustment sets.")
        return self


class Count(Outcome):
    family: Literal["poisson", "negative_binomial"]
    offset_scale: Literal["unit_exposure", "exposure", "log_offset"]
    offset_column: Column | None = None

    @model_validator(mode="after")
    def validate_offset(self):
        if (self.offset_scale == "unit_exposure") == (self.offset_column is not None):
            raise ValueError("Declare a column only for exposure time or a log offset.")
        return self


class Ordinal(Outcome):
    levels: Levels = Field(min_length=3)


class FreeDays(Cohort):
    intervals_column: Column
    event_hours_column: Column
    followup_hours_column: Column
    support_concepts: Annotated[
        list[Support], Field(min_length=1, max_length=4), AfterValidator(_unique)
    ]
    horizon_days: int = Field(ge=1, le=365)
    death_score: int = Field(ge=-1, le=0)
    time_origin: Literal["icu_admission"] = "icu_admission"

    @model_validator(mode="after")
    def keep_event_free_rows(self):
        if self.event_hours_column in (self.cohort_columns or ()):
            raise ValueError(
                "Event hours are nullable and cannot select complete cases."
            )
        return self


class Interaction(Outcome):
    family: Literal["logistic", "modified_poisson"] = "logistic"
    modifier: Column
    levels: Levels


def _cohort(ctx, p, roles, *, numeric=(), required=None):
    columns = [p.exposure, *p.covariates, *roles]
    complete = columns if required is None else [p.exposure, *p.covariates, *required]
    scope = complete if p.cohort_columns is None else p.cohort_columns
    path = ctx.workspace / p.table_path
    before = path.lstat()
    if not S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError("Use a regular, run-owned table.")
    frame = _read(p, ctx, [*columns, *sorted(set(scope) - set(columns))])
    after = path.lstat()
    if (after.st_ino, after.st_ctime_ns) != (before.st_ino, before.st_ctime_ns):
        raise ValueError("The table changed during analysis.")
    rows = frame.dropna(subset=scope).copy()
    if not _supported(len(rows), ctx):
        raise _small_cell()
    if rows[complete].isna().any().any():
        raise ValueError("Required model inputs are missing on the shared cohort.")
    for name in [p.exposure, *p.covariates, *numeric]:
        if rows[name].dtype.kind not in "biuf":
            raise ValueError("Model inputs require numeric columns.")
        rows[name] = rows[name].astype(float)
        if not np.isfinite(rows[name]).all():
            raise ValueError("Model inputs require finite values.")
    _check_binary_terms(rows, [p.exposure, *p.covariates], ctx)
    generation = (p.table_path, before.st_ino, before.st_ctime_ns)
    digest = sha256(repr((ctx.run_id, generation, sorted(scope))).encode()).hexdigest()
    return rows, digest[:16].translate(
        str.maketrans("0123456789abcdef", "abcdefghijklmnop")
    )


def _rounded(n, ctx):
    step = lcm(10, ctx.config.round_to)
    return (int(n) + step // 2) // step * step


def _estimate(ctx, label, kind, n, interval, *, identifier="effect"):
    measure = {
        "logistic": "OR",
        "linear": "coefficient",
        "modified_poisson": "risk_ratio",
        "proportional_odds": "OR",
    }.get(kind, "rate_ratio")
    metadata = dict(id=identifier, label=label, method=kind, measure=measure)
    return Estimate(**metadata, n=_rounded(n, ctx), **_interval(*interval))


def _ladder(ctx, p):
    rows, cohort = _cohort(ctx, p, [p.outcome], numeric=[p.outcome])
    y = rows[p.outcome]
    if p.family != "linear" and not _supported(len(y), ctx, _binary(y)):
        raise _small_cell()
    estimates = []
    for name, covariates in (
        ("crude", []),
        ("minimal", p.minimal),
        ("full", p.covariates),
    ):
        fit = regression(rows[[p.exposure, *covariates]], y, p.family)
        estimates.append(
            _estimate(ctx, name, p.family, len(rows), fit[0], identifier=name)
        )
    return _result("Adjustment ladder computed.", estimates, cohort=cohort)


def _count(ctx, p):
    roles = [p.outcome, *([p.offset_column] if p.offset_column else [])]
    rows, cohort = _cohort(ctx, p, roles, required=[p.outcome], numeric=[p.outcome])
    y = rows[p.outcome]
    if (y.lt(0) | y.ne(np.floor(y))).any():
        raise ValueError("Count outcomes must be nonnegative integers.")
    positive = int(y.gt(0).sum())
    minimum = _minimum(ctx)
    if positive < minimum or 0 < len(y) - positive < minimum:
        raise _small_cell()
    offset = None
    if p.offset_column:
        values = rows[p.offset_column]
        if values.dtype.kind not in "iuf":
            raise ValueError("Exposure needs numeric values.")
        offset = values.astype(float)
        if not np.isfinite(offset).all():
            raise ValueError("Exposure values must be complete and finite.")
        if p.offset_scale == "exposure":
            if offset.le(0).any():
                raise ValueError("Exposure time must be strictly positive.")
            offset = np.log(offset)
    interval, diagnostics = count_model(
        rows[[p.exposure, *p.covariates]], y, p.family, offset
    )
    effect = _estimate(ctx, "Exposure", p.family, len(rows), interval)
    return _result(
        "Count association computed.",
        [effect],
        cohort=cohort,
        dispersion=diagnostics,
        offset={"scale": p.offset_scale},
    )


def _level(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _display_level(level):
    return f"Level {level}" if _numeric_label(level) else level


def _encode(y, levels):
    tokens = y.map(_level)
    if set(tokens) - set(levels) or len(y.unique()) != len(tokens.unique()):
        raise ValueError(
            "Observed categories must match the declared labels without ambiguity."
        )
    return pd.Series(
        pd.Categorical(tokens, categories=levels, ordered=True), index=y.index
    )


def _ordered(ctx, p, rows, cohort, y, levels, **audit):
    y = _encode(y, levels)
    counts = y.value_counts(sort=False)
    if len(counts) < 3 or counts.min() < _minimum(ctx):
        raise _small_cell()
    interval, score = ordered_model(rows[[p.exposure, *p.covariates]], y)
    effect = _estimate(ctx, "Exposure", "proportional_odds", len(y), interval)
    bars = [[_display_level(level), _rounded(n, ctx)] for level, n in counts.items()]
    distribution = ResultTable(
        id="ordered_distribution",
        title="Distribution in declared order",
        columns=["level", "n"],
        rows=bars,
    )
    return _result(
        "Ordered association computed.",
        [effect],
        [distribution],
        cohort=cohort,
        proportional_odds=score,
        direction="higher_ordered_category",
        files=_counts_plot(ctx, "ordered_distribution", bars),
        **audit,
    )


def _ordinal(ctx, p):
    rows, cohort = _cohort(ctx, p, [p.outcome])
    return _ordered(ctx, p, rows, cohort, rows[p.outcome], p.levels)


def _free_days(ctx, p):
    inputs = [p.intervals_column, p.event_hours_column, p.followup_hours_column]
    rows, cohort = _cohort(ctx, p, inputs, required=[])
    for column in inputs[1:]:
        values = rows[column]
        if values.notna().any() and values.dtype.kind not in "iuf":
            raise ValueError("Follow-up coordinates require numeric hours.")
    y, audit = derive_free_days(
        rows,
        horizon_days=p.horizon_days,
        support_concept=p.support_concepts,
        death_score=p.death_score,
        intervals_column=p.intervals_column,
        death_time_column=p.event_hours_column,
        followup_time_column=p.followup_hours_column,
        time_origin=p.time_origin,
    )
    for group in audit["by_death_status"].values():
        if 0 < group["n"] < _minimum(ctx):
            raise _small_cell()
    d = audit["distribution"]
    return _ordered(
        ctx,
        p,
        rows,
        cohort,
        y,
        sorted(map(str, y.unique()), key=int),
        derivation={
            "horizon_days": p.horizon_days,
            "death_score": p.death_score,
            "support_concepts": p.support_concepts,
            "day_rule": audit["day_rule"],
            "median": d["median"],
            "q25": d["q1"],
            "q75": d["q3"],
        },
    )


def _interaction(ctx, p):
    roles = [p.outcome, p.modifier]
    rows, cohort = _cohort(ctx, p, roles, numeric=[p.outcome])
    y, exposure = rows[p.outcome], rows[p.exposure]
    _binary(exposure)
    _binary(y)
    levels = _encode(rows[p.modifier], p.levels)
    cells = rows.groupby([levels, exposure, y], observed=True).size()
    if len(cells) != 4 * len(p.levels) or cells.min() < _minimum(ctx):
        raise _small_cell()
    x = rows[[p.exposure, *p.covariates]].to_numpy()
    indicators = pd.get_dummies(levels, drop_first=True, dtype=float).to_numpy()
    design = np.column_stack([x, indicators, indicators * exposure.to_numpy()[:, None]])
    _, beta, covariance = regression(design, y, p.family)
    k = len(p.levels) - 1
    interaction = beta[-k:]
    statistic = float(interaction @ np.linalg.solve(covariance[-k:, -k:], interaction))
    estimates = []
    for index, label in enumerate(["Overall", *p.levels]):
        mask = levels.notna() if index == 0 else levels.eq(label)
        contrast = np.zeros(len(beta))
        contrast[1], contrast[-k:] = 1, indicators[mask.to_numpy()].mean(axis=0)
        center = float(contrast @ beta)
        margin = stats.norm.ppf(0.975) * np.sqrt(contrast @ covariance @ contrast)
        estimates.append(
            _estimate(
                ctx,
                _display_level(label),
                p.family,
                int(mask.sum()),
                np.exp([center, center - margin, center + margin]),
                identifier=f"stratum_{index}",
            )
        )
    p_value = float(stats.chi2.sf(statistic, k))
    return _result(
        "Effect modification computed.",
        estimates,
        cohort=cohort,
        interaction=dict(
            method="joint_wald", df=k, statistic=statistic, p_value=p_value
        ),
        files=[_effect_plot(ctx, "subgroup_forest", estimates)],
    )


def _run(ctx, params, *, schema, execute):
    try:
        params = schema.model_validate(params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.simplefilter("error", PerfectSeparationWarning)
            result = execute(ctx, params)
        result.data["claim_ceiling"] = "analysis_only"
    except ValidationError:
        result = _error("pe_invalid_arguments", "Invalid association parameters.")
    except _SmallCellError:
        result = _error("small_cell", "Insufficient support for disclosure.")
    except Exception:
        result = _error(
            "association_not_estimable",
            "The declared association could not be estimated.",
        )
    return result.model_dump(mode="json", exclude_none=True)


def _error(code, summary):
    return ToolResult(status="error", error_code=code, summary=summary)


def _method(key, schema, execute, summary):
    return dict(
        key=key,
        hub_keys=(key,),
        params_model=schema,
        run=partial(_run, schema=schema, execute=execute),
        summary=summary,
    )


METHODS = [
    _method("multiple_adjustment", Ladder, _ladder, "Compare three nested fits."),
    _method("count_outcome", Count, _count, "Fit Poisson or NB2 rates."),
    _method("proportional_odds", Ordinal, _ordinal, "Fit and test ordered logit."),
    _method("free_days", FreeDays, _free_days, "Derive and model support-free days."),
    _method("effect_modification", Interaction, _interaction, "Fit subgroup effects."),
]
