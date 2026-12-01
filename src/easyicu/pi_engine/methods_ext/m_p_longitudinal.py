"""Analysis-only longitudinal fits on a reviewed grid in a run-local table."""

from functools import partial
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Annotated, Literal
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from pyarrow import parquet
from pydantic import Field
import statsmodels.api as sm

from easyicu.runtime.platform_compat import SecureDirectory

from ..table_names import identifier_table_name
from ..guard import _identifier, _normalize, _time_key, guard_output, safe_text
from ..tools_data import ABSENCE_SEMANTICS_METADATA
from ..tools_w6_common import Column, Spec, rounded

Offset = Annotated[float, Field(ge=0, lt=1e6, strict=True)]
Positive = Annotated[float, Field(gt=0, lt=1e6, strict=True)]
Statistic = Literal["mean", "median", "min", "max", "sum", "first", "last"]
_TERMINAL = re.compile(
    r"(?:^|_)(?:death|died|dod|mortality|discharge|disch|expired|deceased|survival|followup|los)(?:_|$)"
)
_LIMITATION = "Observed measurements only. Death may cause informative dropout."


class Longitudinal(Spec):
    table_path: str = Field(description="Run-local tables/ Parquet")
    identity_column: Column
    time_column: Column = Field(description="Numeric offset from ICU admission")
    outcome_column: Column
    time_unit: Literal["hours", "days"]
    window_start: Offset = 0.0
    window_end: Positive
    bin_width: Positive
    aggregation: Statistic
    covariates: list[Column] = Field(default_factory=list, max_length=40)
    spline_knots: list[Offset] = Field(default_factory=list, max_length=20)
    ci_level: float = Field(default=0.95, gt=0, lt=1, strict=True)


class MixedEffects(Longitudinal):
    random_slope: bool = Field(default=False, strict=True)
    reml: bool = Field(default=True, strict=True)


class Growth(Longitudinal):
    reml: bool = Field(default=True, strict=True)


class GEE(Longitudinal):
    family: Literal["binomial", "gaussian"]
    cov_struct: Literal["exchangeable", "ar1", "independence"]


class _SmallCell(ValueError):
    pass


def _grid_size(params):
    bins = (params.window_end - params.window_start) / params.bin_width
    if not 2 <= bins <= 1000 or not math.isclose(
        bins, round(bins), rel_tol=0, abs_tol=1e-8
    ):
        raise ValueError
    knots = params.spline_knots
    if knots != sorted(set(knots)) or any(
        not params.window_start < knot < params.window_end for knot in knots
    ):
        raise ValueError
    return round(bins)


def _read_panel(ctx, params):
    numeric = [params.time_column, params.outcome_column, *params.covariates]
    columns = [params.identity_column, *numeric]
    if len(set(columns)) != len(columns) or any(map(_identifier, numeric)):
        raise ValueError
    for col in columns:
        if _TERMINAL.search(_normalize(col)) or _time_key(col) or not safe_text(col):
            raise ValueError
    path = Path(params.table_path)
    if path.parent != Path("tables") or path.suffix != ".parquet" or identifier_table_name(path.stem):
        raise ValueError
    with SecureDirectory(ctx.workspace / "tables") as directory:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(directory.open(path.name, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError
            source = parquet.ParquetFile(handle)
            if any(source.schema_arrow.names.count(column) != 1 for column in columns):
                raise ValueError
            metadata = source.schema_arrow.metadata or {}
            semantics = json.loads(metadata.get(ABSENCE_SEMANTICS_METADATA, b"{}"))
            frame = source.read(columns=columns).to_pandas(ignore_metadata=True)
    for col in numeric:
        if semantics.get(col) == "positive_only_event" and frame[col].isna().any():
            raise ValueError
    return frame


def _numeric(column, *, allow_bool=False):
    if column.dtype.kind not in ("biuf" if allow_bool else "iuf"):
        raise ValueError
    values = column.astype(float)
    if np.isinf(values).any():
        raise ValueError
    return values


def _observed_bins(frame, params, bins, binary):
    labels = frame[params.identity_column]
    kind = pd.api.types.infer_dtype(labels, skipna=False)
    if kind == "string":
        valid = labels.str.strip().ne("").all()
    elif kind in {"floating", "integer"}:
        valid = np.isfinite(labels).all() and labels.mod(1).eq(0).all()
    else:
        valid = labels.empty
    if not valid:
        raise ValueError
    elapsed = _numeric(frame[params.time_column])
    outcome = _numeric(frame[params.outcome_column], allow_bool=binary)
    if not elapsed.abs().lt(1e6).all() or (
        binary and not outcome.dropna().isin([0, 1]).all()
    ):
        raise ValueError
    units = pd.factorize(labels, sort=True)[0]
    panel = pd.DataFrame(dict(unit=units, elapsed=elapsed, outcome=outcome))
    terms = [f"x{i}" for i in range(len(params.covariates))]
    for term, column in zip(terms, params.covariates):
        panel[term] = _numeric(frame[column])
    if panel[terms].isna().any().any() or (
        terms and panel.groupby("unit")[terms].nunique().gt(1).any().any()
    ):
        raise ValueError
    in_window = elapsed.between(params.window_start, params.window_end)
    panel = panel.loc[in_window & outcome.notna()].copy()
    multiplier = 24 if params.time_unit == "days" else 1
    hours = (panel.elapsed - params.window_start) * multiplier
    steps = hours // (params.bin_width * multiplier)
    panel["bin"] = steps.astype(int).clip(upper=bins - 1)
    ordered = panel.sort_values("elapsed", kind="stable")
    grouped = ordered.groupby(["unit", "bin"], sort=True)
    outcomes = grouped.outcome.agg(params.aggregation).to_frame()
    panel = outcomes.join(grouped[terms].first()).reset_index()
    panel["offset"] = params.window_start + panel.bin * params.bin_width
    if not np.isfinite(panel.outcome).all():
        raise ValueError
    return panel, terms


def _design(panel, terms, params):
    if params.spline_knots:
        bounds = dict(lo=params.window_start, hi=params.window_end)
        data = dict(offset=panel.offset, knots=params.spline_knots, **bounds)
        design = dmatrix(
            "cr(offset, knots=knots, lower_bound=lo, upper_bound=hi, constraints='center') - 1",
            data,
            return_type="dataframe",
        )
        design.columns = [f"spline_{i}" for i in range(1, design.shape[1] + 1)]
    else:
        design = pd.DataFrame({"offset": panel.offset})
    design = sm.add_constant(design.join(panel[terms]), has_constant="add")
    n_terms = design.shape[1]
    if np.linalg.matrix_rank(design) != n_terms or len(panel) <= n_terms + 1:
        raise ValueError
    return design


def _supported_levels(panel, term, minimum):
    return panel.drop_duplicates(["unit", term])[term].value_counts().min() >= minimum


def _check_support(panel, terms, minimum, binary):
    if int((panel.groupby("unit").size() >= 2).sum()) < minimum:
        raise _SmallCell
    for term in terms:
        if panel[term].nunique() == 2 and not _supported_levels(panel, term, minimum):
            raise _SmallCell
    if binary:
        if panel.outcome.nunique() != 2:
            raise ValueError
        if not _supported_levels(panel, "outcome", minimum):
            raise _SmallCell


def _observed_profile(panel, ctx, params, minimum, binary):
    profile = {}
    for index, group in panel.groupby("bin"):
        if len(group) < minimum or (
            binary and min(group.outcome.sum(), group.outcome.eq(0).sum()) < minimum
        ):
            continue
        values = group.outcome
        profile[f"bin_{index + 1}"] = {
            f"offset_{params.time_unit}": float(group.offset.iloc[0]),
            **rounded(ctx, n=len(group)),
            "mean": float(values.mean()),
            "sd": float(values.std()),
        }
    return profile, len(profile) == panel.bin.nunique()


def _mixed(panel, design, params):
    random = None
    scale = 1.0
    options = {}
    slope = isinstance(params, Growth) or params.random_slope
    if slope:
        if panel.groupby("unit").size().min() < 2:
            raise ValueError
        scale = float(np.std(panel.offset.to_numpy()))
        random = np.column_stack([np.ones(len(panel)), panel.offset / scale])
        options["method"] = "lbfgs"
    y, x, groups = panel.outcome.to_numpy(), design.to_numpy(), panel.unit.to_numpy()
    model = sm.MixedLM(y, x, groups=groups, exog_re=random)
    fit = model.fit(reml=params.reml, **options)
    transform = np.diag([1.0, 1.0 / scale] if slope else [1.0])
    cov = transform @ fit.cov_re @ transform
    if fit.scale <= 0 or cov[0, 0] < 0 or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError
    diagnostics = dict(
        group_var=float(cov[0, 0]),
        resid_scale=float(fit.scale),
        loglike=float(fit.llf),
        reml=params.reml,
        icc=float(cov[0, 0] / (cov[0, 0] + fit.scale)),
        icc_reference="time_zero" if slope else "constant",
    )
    if slope:
        diagnostics["random_slope_var"] = float(cov[1, 1])
        diagnostics["intercept_slope_cov"] = float(cov[0, 1])
    return fit, diagnostics, fit.bse_fe


def _gee(panel, design, params):
    time = None
    structures = {
        "exchangeable": sm.cov_struct.Exchangeable,
        "independence": sm.cov_struct.Independence,
    }
    if params.cov_struct == "ar1":
        if not panel.groupby("unit").bin.diff().dropna().eq(1).all():
            raise ValueError
        time = panel.bin.to_numpy()
        structure = sm.cov_struct.Autoregressive(grid=False)
    else:
        structure = structures[params.cov_struct]()
    families = {"binomial": sm.families.Binomial, "gaussian": sm.families.Gaussian}
    y, x, groups = panel.outcome.to_numpy(), design.to_numpy(), panel.unit.to_numpy()
    family = families[params.family]()
    model = sm.GEE(y, x, groups=groups, time=time, family=family, cov_struct=structure)
    fit = model.fit(cov_type="robust")
    qic = qicu = reason = None
    scale = float(fit.scale)
    try:
        qic, qicu = map(float, fit.qic(scale=scale))
        if not np.isfinite([qic, qicu]).all():
            raise ValueError
    except (AttributeError, ImportError, NotImplementedError, ValueError) as exc:
        qic = qicu = None
        reason = f"QIC unavailable: {type(exc).__name__}"
    diagnostics = dict(
        family=params.family,
        cov_struct=params.cov_struct,
        cov_type="robust",
        qic=qic,
        qicu=qicu,
        qic_scale=scale,
        qic_unavailable_reason=reason,
        qic_comparison="Compare QIC on identical outcomes and rows using a common scale.",
    )
    return fit, diagnostics, fit.bse


def _error(code, summary):
    return {"status": "error", "error_code": code, "summary": summary, "data": {}}


def _run(ctx, params, *, schema):
    try:
        args = schema.model_validate(params)
        bins = _grid_size(args)
        binary = isinstance(args, GEE) and args.family == "binomial"
        if binary and args.aggregation not in ("first", "last", "min", "max"):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        return _error("pe_invalid_arguments", "Check the declared longitudinal design.")
    if ctx.config.round_to != 10:
        return _error("unsafe_result", "Longitudinal counts require rounding to ten.")
    minimum = math.ceil(ctx.config.min_cell / 10) * 10
    try:
        panel, terms = _observed_bins(_read_panel(ctx, args), args, bins, binary)
        _check_support(panel, terms, minimum, binary)
        design = _design(panel, terms, args)
    except _SmallCell:
        return _error("small_cell", "The panel has insufficient disclosure support.")
    except Exception:
        return _error("invalid_panel", "Check the run table and declared columns.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator = _gee if isinstance(args, GEE) else _mixed
            fit, diagnostics, stderr = estimator(panel, design, args)
        size = design.shape[1]
        ci = fit.conf_int(alpha=1.0 - args.ci_level)[:size]
        coef, z, p = fit.params[:size], fit.tvalues[:size], fit.pvalues[:size]
        stats = np.column_stack((coef, stderr, z, p, ci))
        if not fit.converged or not np.isfinite(stats).all() or (stderr <= 0).any():
            raise ValueError
        names = [*design.columns[: size - len(terms)], *args.covariates]
        fields = ("estimate", "se", "z", "p_value", "ci_low", "ci_high")
        effects = {
            f"term_{i}": dict(term=name, **dict(zip(fields, map(float, row))))
            for i, (name, row) in enumerate(zip(names, stats), 1)
        }
        profile, complete = _observed_profile(panel, ctx, args, minimum, binary)
        data = dict(
            claim_ceiling="analysis_only",
            effects=effects,
            diagnostics=diagnostics,
            n_units=rounded(ctx, n=panel.unit.nunique())["n"],
            observed_profile=profile,
            n_obs=rounded(ctx, n=len(panel))["n"] if complete else None,
            time_origin="icu_admission",
            time_unit=args.time_unit,
            aggregation=args.aggregation,
            ci_level=args.ci_level,
            converged=True,
            limitation=_LIMITATION,
        )
        summary = "Longitudinal model fitted to observed bins."
        payload = dict(status="ok", summary=summary, data=data, files=[])
        if guard_output(payload, ctx)[1] != "passed":
            return _error("unsafe_result", "The fit cannot be disclosed safely.")
        return payload
    except Exception:
        return _error("method_failed", "The longitudinal model could not be fitted.")


METHODS = [
    dict(
        key="association.mixed_effects",
        hub_keys=("mixed_effects",),
        params_model=MixedEffects,
        run=partial(_run, schema=MixedEffects),
        summary="Fit a linear mixed model with a random intercept and optional time slope.",
    ),
    dict(
        key="association.gee",
        hub_keys=("gee",),
        params_model=GEE,
        run=partial(_run, schema=GEE),
        summary="Fit marginal Gaussian or binomial GEE with robust inference.",
    ),
    dict(
        key="phenotyping.mixed_effects_growth",
        hub_keys=("mixed_effects_growth",),
        params_model=Growth,
        run=partial(_run, schema=Growth),
        summary="Fit a continuous growth curve with correlated random intercept and time slope.",
    ),
]
