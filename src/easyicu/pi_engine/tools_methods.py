"""Workspace adapters for EasyICU methods. Only disclosure-safe aggregates leave a tool."""

from __future__ import annotations

from contextvars import ContextVar
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Annotated, Generic, Literal, TypeVar
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetPydanticSchema,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_serializer,
    model_validator,
)
from pydantic import ValidationError

from pydantic.json_schema import WithJsonSchema
from scipy.stats import beta

from easyicu.research_agent.execution.runners.landmark_categorical_association_executor import (
    landmark_eligibility_mask,
)
from easyicu.research_agent.execution.runners.survival_primary_executor import logrank_by_group
from easyicu.research_agent.execution.runners.trajectory_stability_executor import (
    DIAG_GMM_BEST_OF_10_ENGINE, _fit_with_engine, _scale_coordinates,
)
from easyicu.research_agent.figures.base import km_estimate
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.contracts.table_one import table_one_frame_findings
from easyicu.research_agent.methods.ordered_trends import wilson_interval
from easyicu.research_agent.methods.patient_cluster_survival import (
    bind_groups, clustered_ph_test, cox_fit_arguments, fit_landmark_cox, groups_for,
)
from easyicu.research_agent.methods.ph_schoenfeld import ph_test
from easyicu.research_agent.methods.propensity_weighting import (
    DEFAULT_C,
    DEFAULT_CALIPER,
    DEFAULT_RANDOM_STATE,
    _PS_EPS,
    compute_covariate_balance,
    compute_iptw_weights,
    estimate_propensity_scores,
    match_nearest_neighbor,
)
from easyicu.research_agent.methods.table_one import TableOneContractError, _closed_masks, build_grouped_table_one
from easyicu.research_agent.robustness.estimators import EstimatorResult, fit_estimator
from easyicu.research_agent.schema import AnalysisStep, TableOneSpec, TableOneTest
from easyicu.runtime.platform_compat import SecureDirectory

from . import hospital_followup as _hf
from . import methods_dx8b as dx8b
from .contracts import Estimate, ResultTable, ToolContext, ToolResult, ToolSpec
from .errors import exception_label, masked_cause, validation_fields
from .landmark_exposure import exposure_window_end
from .receipts import read_builder_definitions
from .registry import _invalid_fields, _published_parameters
from .tools_data import ABSENCE_SEMANTICS_METADATA, LANDMARK_HOURS_METADATA, LandmarkHours, _FIXED_FOLLOWUP

from .tools_methods_tte import TTEParams, run_tte

_LANDMARK_RELATIVE_CLOCKS = {*_FIXED_FOLLOWUP, "los_icu", "icu_death_time_hours"}


Column = Annotated[str, StringConstraints(min_length=1, max_length=128, strip_whitespace=True)]
Level = StrictBool | StrictInt | StrictFloat | StrictStr
PositiveTime = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Covariates = Annotated[list[Column], Field(min_length=1, max_length=40, description="Numeric design columns")]
_IDENTIFIER = re.compile(
    r"(?:^|[^a-z0-9])(?:id|mrn|identifier)(?:$|[^a-z0-9])"
    r"|(?:patient|subject|person|stay|admission|encounter|record|row|hadm|icustay)"
    r"[_ -]?(?:id|key|identifier|index|hash)(?:$|[^a-z0-9])"
    r"|patient[a-z]*stayid|uniquepid|^(?:patient|subject|person|stay|hadm|admission|encounter|icustay)$",
    re.IGNORECASE,
)


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


MissingExposure = Literal["fail", "assessable_complete_case"]
CompactMissingExposure = Annotated[MissingExposure, WithJsonSchema({"type": "string"})]
_ASSESSABLE_DISCLOSURE = ContextVar("assessable_subset", default=None)


class _AssessableSpec(_Spec):
    missing_exposure: CompactMissingExposure = Field(default_factory=lambda: "fail")

    @model_serializer(mode="wrap")
    def _dump_options(self, handler):
        payload = handler(self)
        if self.missing_exposure == "fail":
            payload.pop("missing_exposure", None)
        return payload


Model = TypeVar("Model", bound=_Spec)


def _inline_assessable_model(schema, handler):
    """Inline single-use schemas and compact equivalent nullable types."""
    reference = handler(schema)
    model = handler.resolve_ref_schema(reference)
    fields = model.get("properties", {})
    if "missing_exposure" not in fields:
        return reference
    if variables := fields.get("variables"):
        variables["items"] = _published_parameters(
            handler.resolve_ref_schema(variables["items"])
        )
        group_by = fields["group_by"]
        column, _ = group_by.pop("anyOf")
        group_by.update(column | {"type": ["string", "null"]})
    return _published_parameters(model)


_INLINE_MODEL = GetPydanticSchema(get_pydantic_json_schema=_inline_assessable_model)
_DESCRIBE_LEVEL = Annotated[
    Level, WithJsonSchema({"type": ["boolean", "integer", "number", "string"]})
]


class TableParams(_Spec, Generic[Model]):
    table_path: str = Field(description="<ws>-relative tables/ Parquet")
    model: Annotated[Model, _INLINE_MODEL]


class _Grouped(_Spec):
    group_by: Column
    group_levels: list[Level] = Field(min_length=2, max_length=12)


class DescribeVariable(_Spec):
    test: TableOneTest = "none_descriptive_smd_only"
    column: Column
    summary: Literal["both", "mean_sd", "median_iqr", "count_percent"] = "both"
    levels: list[_DESCRIBE_LEVEL] = Field(default_factory=list, max_length=20)


class DescribeSpec(_AssessableSpec):
    missing_exposure: MissingExposure = Field(default_factory=lambda: "fail")
    strategy: Literal["table_one", "prevalence"] = Field(
        default_factory=lambda: "table_one"
    )
    ci_method: Literal["wilson", "jeffreys"] = Field(default_factory=lambda: "wilson")
    group_by: Column | None = Field(default_factory=lambda: None)
    group_levels: list[_DESCRIBE_LEVEL] = Field(default_factory=list, max_length=12)
    p_values_required: StrictBool = False
    variables: list[DescribeVariable] = Field(min_length=1, max_length=40)
    missing_group: Literal["fail", "exclude_and_report"] = "fail"

    @model_validator(mode="after")
    def _grouping(self):
        levels = self.group_levels
        if bool(self.group_by) != bool(levels) or len(levels) == 1:
            raise ValueError("Declare a group column and at least two levels.")
        # Match categorical comparison: integral floats equal integers, but booleans are distinct.
        if self.strategy == "prevalence" and len(
            {(type(v) is bool, v) for v in levels}
        ) != len(levels):
            raise ValueError("Group levels must be distinct.")
        if self.strategy == "table_one":
            if not self.group_by:
                raise ValueError("Table one requires a group column and levels.")
            if (self.missing_exposure, self.ci_method) != ("fail", "wilson"):
                raise ValueError("Table one requires default exposure and CI options.")
        return self


class _SurvivalGrid(_Grouped):
    event: Column = Field(description="Event indicator coded 0 for censored and 1 for event")
    evaluation_times: list[PositiveTime] = Field(
        min_length=1, max_length=24, description="Increasing prespecified follow-up times",
    )

    @model_validator(mode="after")
    def _ordered_times(self):
        if sorted(set(self.evaluation_times)) != self.evaluation_times:
            raise ValueError("evaluation_times must be strictly increasing")
        return self


class KMSpec(_SurvivalGrid):
    duration: Column


class LandmarkSpec(_SurvivalGrid):
    event_time: Column = Field(description="Time of the event from baseline in hours")
    observation_duration: Column = Field(description="Time from baseline to end of surveillance")
    observation_duration_unit: Literal["hours", "days"] = "hours"
    landmark_hours: PositiveTime


class _RiskSetSpec(_Spec):
    risk_set: Literal["admission", "landmark"] | None = Field(
        default=None, description="Optional declaration of the table's risk set."
    )
    landmark_hours: LandmarkHours | None = Field(
        default=None, description="If set, match table landmark (h after ICU admission)"
    )


class CoxSpec(_RiskSetSpec, _AssessableSpec):
    duration: Column
    event: Column
    covariates: Covariates
    strata: list[Column] = Field(default_factory=list, max_length=4)
    patient_cluster: Column | None = Field(
        default=None, description="Private column with the patient grouping for sandwich variance",
    )


class RegressionSpec(_AssessableSpec):
    outcome: Column
    covariates: Covariates


class LinearSpec(dx8b.RegressionOptions, RegressionSpec):
    covariates: Annotated[list[Column], Field(min_length=1, max_length=40)]


class LogisticSpec(LinearSpec, _RiskSetSpec):
    risk_set: Literal["admission", "landmark"] | None = None
    landmark_hours: LandmarkHours | None = None
    marginal_exposure: dx8b.OptionColumn = dx8b.UNSET


class RegressionParams(TableParams[Model]):
    table_path: str


class PropensitySpec(RegressionSpec):
    treatment: Column = Field(description="Treatment indicator coded 0 for control and 1 for treated")
    effect: Literal["mean_difference", "risk_difference", "risk_ratio", "odds_ratio"]
    C: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = DEFAULT_C
    random_state: Annotated[StrictInt, Field(ge=0, le=99_999)] = DEFAULT_RANDOM_STATE


class PsmSpec(PropensitySpec):
    caliper: Annotated[StrictFloat, Field(gt=0, le=1)] | Literal["auto"] | None = (
        DEFAULT_CALIPER
    )


class IptwSpec(PropensitySpec):
    stabilized: StrictBool = True
    eps: Annotated[StrictFloat, Field(gt=0, lt=0.5)] = _PS_EPS
    truncate_quantiles: list[float] | None = Field(None, min_length=2, max_length=2)

    @model_validator(mode="after")
    def _ordered_quantiles(self) -> IptwSpec:
        if (bounds := self.truncate_quantiles) and not 0 < bounds[0] < bounds[1] < 1:
            raise ValueError("truncation quantiles must satisfy 0 < low < high < 1")
        return self


class TrajectorySpec(_Spec):
    features: Covariates = Field(description="Wide table of prespecified continuous trajectory coordinates")
    clusters: int = Field(ge=2, le=10)


class _MethodError(ValueError):
    """An error whose fixed summary may be returned to the caller, with value-free detail for the next call."""

    def __init__(self, summary: str, **detail: object) -> None:
        super().__init__(summary)
        self.detail = detail


class _AbsenceError(_MethodError):
    pass


class _SmallCellError(_MethodError):
    """The analytic sample or a required subgroup cannot be disclosed."""


class _RiskSetMismatch(_MethodError):
    """The caller's risk set disagrees with the table metadata."""


class _TrajectoryInputError(_MethodError):
    """Raised when trajectory clustering receives single-timepoint input."""


def _minimum(ctx):
    return max(10, ctx.config.min_cell)


def _count(n, ctx):
    minimum = _minimum(ctx)
    if n < minimum:
        return f"<{minimum}"
    step = ctx.config.round_to
    return ((int(n) + step // 2) // step) * step


def _optional_count(n, ctx):
    return _count(n, ctx) if n >= _minimum(ctx) else None


def _small_cell():
    return _SmallCellError("The analysis has insufficient support for disclosure.")


def _check_risk_set(spec: _RiskSetSpec, handle) -> None:
    metadata = pq.ParquetFile(handle).schema_arrow.metadata or {}
    raw_hours = metadata.get(LANDMARK_HOURS_METADATA)
    hours = None
    if raw_hours is None:
        matches = spec.risk_set != "landmark" and spec.landmark_hours is None
    else:
        try:
            hours = float(raw_hours)
        except ValueError:
            hours = math.nan
        matches = (math.isfinite(hours) and hours > 0 and spec.risk_set != "admission"
                   and (spec.landmark_hours is None or spec.landmark_hours == hours))
    if not matches:
        raise _RiskSetMismatch("Match risk_set and landmark_hours to the table, or rebuild it for the intended risk set.")
    handle.seek(0)
    return hours


def _read(params, ctx, columns, *, private=(), risk_set: _RiskSetSpec | None = None, return_origin=False):
    repeated = sorted({column for column in columns if columns.count(column) > 1})
    if repeated:
        raise _MethodError("Each model role needs its own column; one column was declared in several roles.",
                           repeated_columns=repeated)
    if set(columns).intersection(private) or any(_IDENTIFIER.search(column) for column in columns):
        raise _MethodError("Model roles must use distinct non-identifier columns.")
    path = Path(params.table_path)
    if path.is_absolute() or path.parts[:1] != ("tables",) or ".." in path.parts or path.suffix != ".parquet":
        raise _MethodError("Select a workspace Parquet table under tables/.")
    try:
        with SecureDirectory(ctx.workspace / path.parent) as directory:
            flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(directory.open(path.name, flags), "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise OSError("regular file required")
                origin = _check_risk_set(risk_set, handle) if risk_set is not None else None
                metadata = pq.ParquetFile(handle).schema_arrow.metadata or {}
                if _hf.META in metadata:
                    _hf.reopen(metadata[_hf.META], ctx.source, params)
                semantics = json.loads(metadata.get(ABSENCE_SEMANTICS_METADATA, b"{}"))
                handle.seek(0)
                frame = pd.read_parquet(
                    handle, columns=[*columns, *private]
                ).reset_index(drop=True)
    except OSError:
        raise _MethodError("The workspace Parquet table could not be opened.") from None

    model = getattr(params, "model", None)
    unassessable = {}
    if not (isinstance(model, DescribeSpec) and model.strategy == "table_one"):
        for column in columns:
            kind = semantics.get(column)
            if kind == "positive_only_event" and (
                missing := int(frame[column].isna().sum())
            ):
                mode = semantics.get(column + "\x00")
                eligible = mode == "assessable_negative" and isinstance(
                    model, _AssessableSpec
                )
                if eligible and model.missing_exposure == "assessable_complete_case":
                    unassessable[column] = missing
                    continue
                message = "Unknowns remain; restrict to assessable stays or window."
                if semantics.get(column + "\0") == "as_recorded":
                    message = 'Unknowns. Rebuild with absence: "assessable_negative".'
                if eligible:
                    message += " Opt in with missing_exposure=assessable_complete_case."
                raise _AbsenceError(message, column=column, kind=kind)
    if unassessable:
        total = len(frame)
        frame = frame.dropna(subset=list(unassessable))
        if not _supported(len(frame), ctx):
            raise _small_cell()
        count = partial(_optional_count, ctx=ctx)
        excluded_n = count(total - len(frame))
        subset = dict(
            policy=model.missing_exposure,
            columns=list(unassessable),
            # The total can reveal a small excluded count alongside the denominator.
            total_n=count(total) if excluded_n is not None else None,
            excluded_unassessable_n=excluded_n,
            assessable_n=count(len(frame)),
            unassessable_by_column={col: count(n) for col, n in unassessable.items()},
        )
        _ASSESSABLE_DISCLOSURE.set(subset)
    return (frame, origin) if return_origin else frame


def _complete(frame, columns):
    rows = frame.dropna(subset=columns).copy()
    for column in columns:
        try:
            rows[column] = pd.to_numeric(rows[column]).astype(float)
        except (TypeError, ValueError):
            raise _MethodError("Invalid type.", column=column, expected_dtype="numeric")
    if not np.isfinite(rows[columns].to_numpy()).all():
        raise _MethodError("The model requires finite numeric values.")
    return rows


def _binary(series):
    if not series.isin([0, 1]).all():
        raise _MethodError("The declared binary column must use zero and one.")
    return int(series.eq(1).sum())


def _supported(n, ctx, events=None):
    minimum = _minimum(ctx)
    return n >= minimum and (events is None or min(events, n - events) >= minimum)


def _check_binary_terms(rows, covariates, ctx):
    for column in covariates:
        counts = rows[column].value_counts()
        if len(counts) == 2 and counts.min() < _minimum(ctx):
            raise _small_cell()


_TRUTH = {"0": False, "1": True, "false": False, "true": True}


def _binary_kind(series):
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean"
    values = series.dropna()
    if pd.api.types.is_numeric_dtype(series.dtype) and len(values) and values.isin([0, 1]).all():
        return "zero_one"
    return None


def _truth(level):
    if isinstance(level, bool):
        return level
    if isinstance(level, (int, float)) and level in (0, 1):
        return bool(level)
    if isinstance(level, str):
        return _TRUTH.get(level.strip().lower())
    return None


def _declared_levels(series, levels, *, column):
    """Declared closed levels in the column's own encoding; a binary column accepts any false/true or 0/1 spelling."""
    kind = _binary_kind(series)
    if kind is None:
        return list(levels)
    mapped = [_truth(level) for level in levels] if levels else [False, True]
    if None in mapped or len(set(mapped)) != len(mapped):
        raise _MethodError("Declared levels do not match a binary column; declare its levels as false and true.",
                           column=column, accepted_levels=["false", "true"])
    return mapped if kind == "boolean" else [int(value) for value in mapped]


def _closed(series, levels, *, column):
    try:
        return _closed_masks(series, levels, label="declared column")
    except TableOneContractError:
        raise _MethodError("A declared column has values outside its declared levels; declare every category "
                           "of that column in its levels.", column=column) from None


def _group_labels(series, levels):
    labels = pd.Series(index=series.index, dtype="object")
    levels = _declared_levels(series, levels, column=str(series.name))
    for number, mask in enumerate(_closed(series, levels, column=str(series.name)), start=1):
        labels.loc[mask] = f"group_{number}"
    return labels


def _group_rows(groups, ctx, event=None):
    rows = []
    for name, n in groups.value_counts(sort=False).items():
        row = [name, _count(n, ctx)]
        if event is not None:
            events = int(event.loc[groups.eq(name)].sum())
            row.append(_count(events, ctx) if n - events >= _minimum(ctx) else None)
        rows.append(row)
    # Model output orders groups by the declared or generated group coordinate.
    return sorted(rows, key=lambda row: int(row[0].rsplit("_", 1)[-1]))


def _group_table(rows, *, events=True):
    columns = ["group", "n", "events"] if events else ["group", "n"]
    return ResultTable(id="analysis_groups", title="Analysis group counts", columns=columns, rows=rows)


def _token(size: int) -> str:
    # Letters only: model ids and figure names reach the agent, and the guard withholds hex or digit runs.
    return uuid4().hex[:size].translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))


def _result(summary, estimates=(), tables=(), *, files=(), **data):
    # A short letter-led label: the guard discloses artifact ids of this shape, never hex blobs.
    model_id = f"m{_token(8)}" if estimates else None
    return ToolResult(
        status="ok", summary=summary,
        data={
            "estimates": [item.model_dump(mode="json") | {"id": f"{model_id}_{item.id}", "model_id": model_id}
                          for item in estimates],
            "tables": [item.model_dump(mode="json") for item in tables],
            **data,
        },
        files=list(files),
    )


def _figure(ctx, name, draw, **labels):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    draw(axes)
    axes.set(**labels)
    folder = ctx.workspace / "figures"
    folder.mkdir(exist_ok=True)
    filename = f"{name}_{_token(12)}.png"
    with SecureDirectory(folder) as directory:
        descriptor = directory.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                figure.savefig(handle, format="png", dpi=150)
        except Exception:
            directory.unlink(filename)
            raise
    return f"figures/{filename}"


def _counts_plot(ctx, method, rows):
    visible = [(name, count) for name, count, *_ in rows if isinstance(count, int)]
    if not visible:
        return []
    labels, counts = zip(*visible)
    return [_figure(ctx, method, lambda ax: ax.bar(labels, counts), ylabel="Rounded count")]


def _prevalence_ci(k, n, method):
    if method == "wilson":
        ci = wilson_interval(k, n, alpha=0.05)
        return _interval(ci.estimate, ci.ci_low, ci.ci_high)
    lo, hi = beta.ppf([0.025, 0.975], k + 0.5, n - k + 0.5)
    return _interval(k / n, float(lo) if k else 0.0, float(hi) if k < n else 1.0)


def _prevalence(spec, frame, variables, missing_group, ctx):
    count = partial(_optional_count, ctx=ctx)
    groups = [("Overall", frame)]
    if by := spec.group_by:
        labels = _group_labels(frame[by], spec.group_levels)
        names = (f"group_{i}" for i in range(1, len(spec.group_levels) + 1))
        groups = ((name, frame.loc[labels.eq(name)]) for name in names)
    estimates, rows, groups_n = [], [], []
    for group, subset in groups:
        groups_n.append([group, count(len(subset))])
        for variable in variables:
            series = subset[variable].dropna()
            n, k = len(series), _binary(series)
            safe = _supported(n, ctx, k)
            denom, events = count(n), count(k) if safe else None
            estimate = Estimate(
                id=f"prevalence_{len(estimates) + 1}",
                label=f"{variable} ({group})",
                measure="proportion",
                method=f"binomial_{spec.ci_method}",
                **(_prevalence_ci(k, n, spec.ci_method) if safe else {}),
                n=denom if safe else None,
                events=events,
                supported=safe,
                unsupported_reason=None if safe else "small_cell",
            )
            estimates.append(estimate)
            rows.append([variable, group, denom, events, count(len(subset) - n)])
    if not any(item.supported for item in estimates):
        raise _small_cell()
    cols = ["variable", "group", "n", "events", "missing_n"]
    table = ResultTable(id="prevalence", title="Prevalence", columns=cols, rows=rows)
    tables = [table, _group_table(groups_n, events=False)]
    if missing_group:
        tables.append(_EXCLUDED_ROWS(rows=[["missing_group", count(missing_group)]]))
    return _result("Prevalence estimated.", estimates, tables, ci_method=spec.ci_method)


def _describe(params, ctx):
    spec = params.model
    variables = [item.column for item in spec.variables]
    by = spec.group_by
    frame = _read(params, ctx, ([by] if by else []) + variables)
    missing_group = int(frame[by].isna().sum()) if by else 0
    if missing_group and spec.missing_group == "fail":
        raise _MethodError("The grouping column has missing values; set missing_group to exclude_and_report to "
                           "describe rows with a known group, or restrict the table first.", column=spec.group_by)
    if spec.strategy == "prevalence":
        return _prevalence(spec, frame, variables, missing_group, ctx)
    group_levels = _declared_levels(frame[spec.group_by], spec.group_levels, column=spec.group_by)
    _closed(frame[spec.group_by], group_levels, column=spec.group_by)
    levels = {}
    for item in spec.variables:
        if item.summary != "count_percent":
            continue
        if not item.levels and _binary_kind(frame[item.column]) is None:
            raise _MethodError("A count_percent variable needs the closed categories of its column in levels.",
                               column=item.column)
        levels[item.column] = _declared_levels(frame[item.column], item.levels, column=item.column)
        _closed(frame[item.column], levels[item.column], column=item.column)
    try:
        table = _table_one(frame, spec, group_levels, levels)
    except ValidationError as exc:
        fields = _invalid_fields(exc, TableOneSpec.model_json_schema(), indexed=True)
        raise _MethodError("Invalid table design.", invalid_fields=fields) from None
    except TableOneContractError as exc:
        raise _MethodError("Table one rejected the declaration; see cause.", cause=masked_cause(exc)) from None
    return _describe_result(spec, table, ctx, missing_group)


def _table_one(frame, spec, group_levels, levels):
    required = spec.p_values_required
    contract = TableOneSpec.model_validate( {
        "schema_version": f"easyicu.table_one/{1 if required else 3}",
        "group_by": spec.group_by,
        "group_levels": group_levels,
        "missing_group_policy": "exclude_and_report" if spec.missing_group == "exclude_and_report" else "fail_closed",
        "p_values_required": required,
        "p_value_adjustment": "none_descriptive_table" if required else "not_applicable_data_derived_groups",
        "variables": [{
            "name": item.column,
            "summary": item.summary,
            "levels": levels.get(item.column, item.levels),
            "variable_kind": "categorical" if item.summary == "count_percent" else "continuous",
            "test": item.test,
        } for item in spec.variables],
    })

    table = build_grouped_table_one(frame, contract)
    step = AnalysisStep(step_id="describe", intent="Grouped Table 1")
    if table_one_frame_findings(step, contract, table):
        raise TableOneContractError("Grouped Table 1 failed its output contract.")
    return table


def _describe_result(spec, table, ctx, missing_group=0):
    grouped = table.loc[table.group_order.ne(0)]
    counts = grouped.drop_duplicates("group_order")[["group_order", "denominator_n"]]
    group_rows = [[f"group_{order}", _count(n, ctx)] for order, n in counts.itertuples(index=False)]
    rows = []
    for (variable_order, order), subset in grouped.groupby(["variable_order", "group_order"], sort=False):
        variable = spec.variables[variable_order - 1]
        prefix = [variable.column, f"group_{order}", _count(subset.nonmissing_n.iloc[0], ctx)]
        missing_n = int(subset.missing_n.iloc[0])
        obscure_missing = spec.p_values_required and missing_n < 10
        missing = None if obscure_missing else _count(missing_n, ctx)
        all_groups = grouped.loc[grouped.variable_order.eq(variable_order)]
        inference = []
        if spec.p_values_required:
            p, test = subset[["p_value", "test_name"]].iloc[0]
            counts = all_groups.nonmissing_n
            if variable.summary == "count_percent":
                counts = pd.concat([all_groups["count"], counts - all_groups["count"]])
            elif all_groups.sd.eq(0).all() and all_groups["mean"].nunique() == 1:
                p, test = None, "not_testable_no_variation"
            if ((0 < counts) & (counts < _minimum(ctx))).any():
                p, test = None, "not_reported_small_cell"
            inference = [float(p) if pd.notna(p) else None, test]
        if variable.summary == "count_percent":
            # Exact percentages in a partition can reconstruct a sole suppressed cell.
            safe = all(_supported(row.nonmissing_n, ctx, int(row.count)) for row in subset.itertuples())
            for level, row in enumerate(subset.itertuples(index=False), start=1):
                count = _count(row.count, ctx)
                category_rows = all_groups.loc[all_groups.category.eq(row.category)]
                supported = all(_supported(cell.nonmissing_n, ctx, int(cell.count))
                                for cell in category_rows.itertuples())
                smd = row.standardized_mean_difference
                diagnostics = [missing, float(smd) if supported and pd.notna(smd) else None]
                rows.append([*prefix, f"level_{level}", count if safe or isinstance(count, str) else None,
                             float(row.percentage) if safe else None, *([None] * 5), *diagnostics, *inference])
            continue
        values = [None] * 5
        if isinstance(prefix[-1], int):
            row = subset.iloc[0]
            if variable.summary != "median_iqr":
                values[:2] = [row["mean"], row["sd"]]
            if variable.summary != "mean_sd":
                values[2:] = [row["median"], row["q25"], row["q75"]]
            if any(value is not None and not math.isfinite(value) for value in values):
                raise _MethodError("Table one returned a nonfinite summary.")
        smd = subset.standardized_mean_difference.iloc[0]
        supported = all(_supported(n, ctx) for n in all_groups.nonmissing_n)
        diagnostics = [missing, float(smd) if supported and pd.notna(smd) else None]
        rows.append([*prefix, None, None, None, *values, *diagnostics, *inference])
    return _result(
        "Grouped Table one computed. Group and category labels follow the declared order.",
        tables=[_group_table(group_rows, events=False), *([ResultTable(
            id="excluded_rows", title="Rows excluded before description", columns=["reason", "n"],
            rows=[["missing_group", _count(missing_group, ctx)]],
        )] if missing_group else []), ResultTable(
            id="table_one", title="Grouped Table 1",
            columns=["variable", "group", "n", "category", "count", "percentage",
                     "mean", "sd", "median", "q25", "q75", "missing_n", "smd"] + (["p_value", "test_name"] if spec.p_values_required else []), rows=rows,
        )], files=_counts_plot(ctx, "describe", group_rows),
    )


def _interval(point, low, high):
    if (not all(value is not None and math.isfinite(value) for value in (point, low, high))
            or not low <= point <= high or low >= high):
        raise _MethodError("The method did not produce a usable confidence interval.")
    return dict(estimate=float(point), ci_low=float(low), ci_high=float(high))


def _km_estimates(group, times, duration, event, ctx, method):
    from lifelines import KaplanMeierFitter

    n, events = len(duration), int(event.sum())
    visible = _supported(n, ctx, events)
    if visible:
        curve = km_estimate(duration, event)
        bands = KaplanMeierFitter().fit(duration, event).confidence_interval_
        knots = np.asarray(curve["time"])
        event_times = duration[event.eq(1)]
    estimates = []
    points = []
    last_time = -math.inf
    for index, time in enumerate(times, start=1):
        coordinates = dict(id=f"{method}_{group}_{index}", label=f"{group} at {time:g}",
                           measure="survival_probability", method=method)
        if not visible or min(
            duration.gt(time).sum(),
            event_times.between(last_time, time, inclusive="right").sum(),
        ) < _minimum(ctx):
            estimates.append(Estimate(**coordinates, supported=False, unsupported_reason="small_cell"))
            continue
        point = curve["survival"][np.searchsorted(knots, time, side="right") - 1]
        low, high = bands.iloc[bands.index.searchsorted(time, side="right") - 1]
        estimates.append(Estimate(**coordinates, **_interval(point, low, high),
                                  n=_count(n, ctx), events=_count(events, ctx)))
        points.append([time, float(point), float(low), float(high)])
        last_time = time
    return estimates, points


def _survival_result(spec, ctx, duration, event, groups, method):
    _binary(event)
    if duration.lt(0).any():
        raise _MethodError("Follow-up durations must be nonnegative.")
    estimates = []
    curves = {}
    group_rows = _group_rows(groups, ctx, event)
    if len(group_rows) != len(spec.group_levels):
        raise _MethodError("Every declared group needs complete survival rows.")
    for group, *_ in group_rows:
        mask = groups.eq(group)
        group_estimates, points = _km_estimates(
            group, spec.evaluation_times, duration[mask], event[mask], ctx, method,
        )
        estimates.extend(group_estimates)
        if points:
            curves[group] = points
    if not curves:
        raise _small_cell()
    if all(isinstance(row[2], int) for row in group_rows):
        test = logrank_by_group(duration, event, groups).iloc[0]
        logrank = {"supported": True, "statistic": float(test.statistic),
                   "p_value": float(test.p_value), "method": test.method}
    else:
        logrank = {"supported": False, "unsupported_reason": "small_cell"}

    def draw(ax):
        for group, points in curves.items():
            time, survival, lower, upper = np.asarray(points).T
            line, = ax.plot(time, survival, "o-", label=group)
            ax.vlines(time, lower, upper, color=line.get_color(), alpha=0.5)
        ax.set(xlabel="Prespecified follow-up time", ylabel="Survival probability", ylim=(0, 1))
        ax.legend()

    return _result(
        "Survival estimates at prespecified times. Group labels follow the declared order.",
        estimates, [_group_table(group_rows)], files=[_figure(ctx, method, draw)], logrank=logrank,
    )


def _km(params, ctx):
    spec = params.model
    numeric = [spec.duration, spec.event]
    frame = _read(params, ctx, [*numeric, spec.group_by])
    rows = _complete(frame.dropna(subset=[spec.group_by]), numeric)
    return _survival_result(spec, ctx, rows[spec.duration], rows[spec.event],
                            _group_labels(rows[spec.group_by], spec.group_levels), "kaplan_meier")


def _landmark(params, ctx):
    spec = params.model
    end = exposure_window_end(ctx, params.table_path, spec.group_by)
    if end is not None and end > spec.landmark_hours:
        raise _RiskSetMismatch("The exposure must be known by the landmark.")
    rows = _read(params, ctx, [spec.event, spec.event_time, spec.observation_duration, spec.group_by])
    valid, alive, observed = landmark_eligibility_mask(
        rows, outcome_column=spec.event, event_time_column=spec.event_time,
        observation_duration_column=spec.observation_duration,
        observation_duration_unit=spec.observation_duration_unit, landmark_hours=spec.landmark_hours,
    )
    if not valid.all():
        raise _MethodError("The endpoint has a negative event time.")
    eligible = rows.loc[alive & observed].dropna(subset=[spec.group_by])
    event = pd.to_numeric(eligible[spec.event])
    event_time = pd.to_numeric(eligible[spec.event_time])
    observation = pd.to_numeric(eligible[spec.observation_duration])
    observation *= 24 if spec.observation_duration_unit == "days" else 1
    if (event.eq(1) & event_time.gt(observation)).any():
        raise _MethodError("The event occurs after the declared surveillance end.")
    duration = observation.where(event.eq(0), event_time) - spec.landmark_hours
    return _survival_result(spec, ctx, duration, event,
                            _group_labels(eligible[spec.group_by], spec.group_levels), "landmark_kaplan_meier")


def _effect_plot(ctx, method, estimates):
    def draw(ax):
        values = [item.estimate for item in estimates]
        errors = [[item.estimate - item.ci_low for item in estimates],
                  [item.ci_high - item.estimate for item in estimates]]
        ax.errorbar(values, [item.label for item in estimates], xerr=errors, fmt="o")
        ratio = estimates[0].measure in {"HR", "OR", "risk_ratio", "odds_ratio"}
        if ratio:
            ax.set_xscale("log")
        ax.axvline(1 if ratio else 0, color="grey", linestyle="--")
        ax.set_xlabel(estimates[0].measure)

    return _figure(ctx, method, draw)


def _cox_diagnostics(frame, spec, fitter, fit_frame, clustered):
    from lifelines.statistics import proportional_hazard_test

    kwargs = dict(duration_col=spec.duration, event_col=spec.event, covariates=spec.covariates)
    if not spec.strata and clustered:
        return clustered_ph_test(frame, **kwargs), "patient_cluster_sandwich_residual_trend"
    if not spec.strata:
        return ph_test(frame, **kwargs), "scaled_schoenfeld"
    test = proportional_hazard_test(fitter, fit_frame, time_transform="km").summary
    ph = test.loc[spec.covariates, ["test_statistic", "p"]].rename(columns={"p": "p_value"})
    ph = ph.rename_axis("covariate").reset_index()
    best = ph.loc[ph.p_value.idxmin()]
    ph.loc[len(ph)] = ["global", best.test_statistic, min(1.0, len(ph) * best.p_value)]
    return ph, "scaled_schoenfeld_stratified"


def _cox(params, ctx):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceWarning

    spec = params.model
    numeric = [spec.duration, spec.event, *spec.covariates]
    private = [spec.patient_cluster] if spec.patient_cluster else []
    frame = _read(params, ctx, [*numeric, *spec.strata], private=private, risk_set=spec)
    rows = _complete(frame.dropna(subset=spec.strata), numeric)
    events = _binary(rows[spec.event])
    if rows[spec.duration].lt(0).any():
        raise _MethodError("Follow-up durations must be nonnegative.")
    if not _supported(len(rows), ctx, events):
        raise _small_cell()
    _check_binary_terms(rows, spec.covariates, ctx)
    codes = rows.groupby(spec.strata, sort=True, observed=True).ngroup() if spec.strata else pd.Series(0, index=rows.index)
    group_rows = _group_rows(codes.map(lambda index: f"group_{index + 1}"), ctx, rows[spec.event])
    if any(not isinstance(row[2], int) for row in group_rows):
        raise _small_cell()
    model = rows[[*numeric, *spec.strata]].copy()
    if spec.patient_cluster:
        bind_groups(model, rows, PlannedDependenceRequirement(group_source=spec.patient_cluster,
                                                              group_derivation="identity"))
    patients = groups_for(model)
    if patients is not None:
        support = pd.DataFrame({"stratum": codes, "event": rows[spec.event], "patient": patients})
        if support.groupby(["stratum", "event"])["patient"].nunique().min() < _minimum(ctx):
            raise _small_cell()
    clustered = patients is not None and len(set(patients)) < len(patients)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            if spec.strata:
                fit_frame, cluster_args = cox_fit_arguments(model)
                fitter = CoxPHFitter().fit(fit_frame, duration_col=spec.duration, event_col=spec.event,
                                           strata=spec.strata, **cluster_args)
            else:
                fit_frame = model
                fitter = fit_landmark_cox(model, duration_col=spec.duration, event_col=spec.event)
            ph, ph_method = _cox_diagnostics(model, spec, fitter, fit_frame, clustered)
    except Exception:
        raise _MethodError("The Cox model or PH diagnostic did not complete.") from None
    method = "cox_ph_patient_sandwich" if clustered else "cox_ph"
    estimates = []
    for index, term in enumerate(spec.covariates, start=1):
        row = fitter.summary.loc[term]
        estimates.append(Estimate(
            id=f"cox_{index}", label=term, measure="HR", method=method,
            **_interval(row["exp(coef)"], row["exp(coef) lower 95%"], row["exp(coef) upper 95%"]),
            p_value=float(row["p"]), n=_count(len(rows), ctx), events=_count(events, ctx),
        ))
    if not np.isfinite(ph[["test_statistic", "p_value"]].to_numpy(dtype=float)).all() or any(
        not math.isfinite(item.p_value) for item in estimates
    ):
        raise _MethodError("The Cox model or PH diagnostic returned nonfinite inference.")
    diagnostics = ResultTable(id="ph_test", title="Proportional hazards diagnostics",
                              columns=["term", "statistic", "p_value"], rows=ph.iloc[:, :3].values.tolist())
    return _result("Cox model and PH diagnostics computed.", estimates,
                   [_group_table(group_rows), diagnostics],
                   files=[_effect_plot(ctx, "cox", estimates)], ph_method=ph_method)


def _check_fit(fit: EstimatorResult, n: int):
    # Each failure names what the next call can change.
    if fit.n != n:
        raise _MethodError("The estimator dropped rows with missing model values; restrict the table to complete "
                           "cases for the declared columns or impute them before fitting.")
    if fit.separation_detected:
        raise _MethodError("A covariate perfectly separates the outcome, so the estimate is not identifiable; "
                           "drop or coarsen that covariate, or report the result as not estimable.")
    if not fit.converged:
        raise _MethodError("The model did not converge; reduce the covariates or merge sparse categorical levels.")


def _regression(params, ctx, *, kind):
    spec = params.model
    columns = [spec.outcome, *spec.covariates]
    private = [spec.patient_cluster] if spec.patient_cluster else []
    risk_set = spec if kind == "logistic" else None
    frame = _read(params, ctx, columns, private=private, risk_set=risk_set)
    if spec.enhanced and any(frame[column].dtype.kind in "mM" for column in columns):
        raise _MethodError("Regression requires numeric model columns.")
    rows = _complete(frame, columns)
    events = _binary(rows[spec.outcome]) if kind == "logistic" else None
    if not _supported(len(rows), ctx, events):
        raise _small_cell()
    _check_binary_terms(rows, spec.covariates, ctx)
    design = rows[spec.covariates].copy()
    groups, spline = dx8b.prepare(rows, spec, design, ctx) if spec.enhanced else (None, None)
    fit = fit_estimator(cohort=None, X=design, y=rows[spec.outcome], kind=kind, term=spec.covariates[0],
                        variance_estimator="cluster_robust" if private else "model_based", cluster_groups=groups)
    _check_fit(fit, len(rows))
    terms = {term.term: term for term in fit.terms}
    measure = "OR" if kind == "logistic" else "coefficient"
    estimates = []
    n = _count(fit.n, ctx)
    counts = dict(n=n, events=_count(events, ctx) if events is not None else None)
    for index, column in enumerate(spec.covariates, start=1):
        if column == spec.rcs:
            continue
        term = terms[column]
        estimates.append(Estimate(
            id=f"{kind}_{index}", label=column, measure=measure,
            method=f"{kind}_patient_cluster" if private else kind,
            **_interval(term.estimate, term.ci_low, term.ci_high),
            **counts,
        ))
    group = ["Overall", n]
    if events is not None:
        group.append(counts["events"])
    extra = dx8b.augment(estimates, fit, spec, design, spline, ctx, counts)
    plotted = [item for item in estimates if item.measure == measure]
    return _result("Regression computed on complete cases.", estimates,
                   [_group_table([group], events=events is not None)],
                   files=[_effect_plot(ctx, kind, plotted)],
                   **extra)


_PROPENSITY_OUTCOME = {
    "mean_difference": "linear",
    "risk_difference": "linear",
    "risk_ratio": "glm_poisson",
    "odds_ratio": "logistic",
}


def _require_arm_support(rows, spec, ctx):
    for arm in (0, 1):
        outcome = rows.loc[rows[spec.treatment].eq(arm), spec.outcome]
        if not _supported(len(outcome), ctx, None if spec.effect == "mean_difference" else _binary(outcome)):
            raise _small_cell()


def _balance_table(rows, method, spec, weights, ctx):
    # Bind the balance calculation to the exact complete-case row positions.
    coordinate, weight = (f"__{uuid4().hex}" for _ in range(2))
    balance = compute_covariate_balance(
        rows.assign(**{coordinate: np.arange(len(rows)), weight: weights}),
        {
            "unit_id_column": coordinate,
            "analysis_unit": "encounter",
            "treatment_column": spec.treatment,
            "covariates": [{"column": column, "kind": "continuous"} for column in spec.covariates],
            "weight_column": weight,
        },
    )
    out = []
    for row in balance.rows:
        values = [row.smd_before, row.smd_after]
        if rows[row.covariate].nunique() == 2:
            for index, cohort in enumerate((rows, rows.loc[weights > 0])):
                cells = pd.crosstab(cohort[spec.treatment], cohort[row.covariate])
                if cells.shape != (2, 2) or cells.to_numpy().min() < _minimum(ctx):
                    values[index] = None
        if any(value is not None and not math.isfinite(value) for value in values):
            raise _MethodError("The balance table returned a nonfinite difference.")
        out.append([row.covariate, *values])
    return ResultTable(id="balance", title=f"{method.upper()} standardized differences (treated minus control)",
                       columns=["covariate", "smd_before", "smd_after"], rows=out)


def _propensity(params, ctx, *, kind):
    from sklearn.exceptions import ConvergenceWarning

    spec = params.model
    columns = [spec.treatment, spec.outcome, *spec.covariates]
    rows = _complete(_read(params, ctx, columns), columns).reset_index(drop=True)
    _binary(rows[spec.treatment])
    _require_arm_support(rows, spec, ctx)
    _check_binary_terms(rows, spec.covariates, ctx)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        propensity = estimate_propensity_scores(
            rows[spec.treatment],
            rows[spec.covariates],
            C=spec.C,
            random_state=spec.random_state,
        )
    scores = pd.Series(propensity.propensity_scores, index=rows.index)
    limits = scores.groupby(rows[spec.treatment]).agg(["min", "max"])
    if limits["min"].max() > limits["max"].min():
        raise _MethodError("The propensity score ranges do not overlap.")

    details = {}
    if kind == "psm":
        options = spec.model_dump(include={"caliper"}, exclude_unset=True)
        if "random_state" in spec.model_fields_set:
            options["random_state"] = propensity.random_state
        matching = match_nearest_neighbor(
            rows[spec.treatment], rows[spec.covariates], propensity, **options
        )
        positions = np.asarray(matching.pairs, dtype=int).ravel()
        analysis = rows.iloc[positions]
        pairs = np.repeat(np.arange(matching.n_pairs), 2)
        _require_arm_support(analysis, spec, ctx)
        _check_binary_terms(analysis, spec.covariates, ctx)
        details["matching"] = {
            "method": matching.method, "caliper": matching.caliper, "seed": matching.random_state,
        }
        if options.get("caliper") is not None:
            details["matching"]["caliper_scale"] = matching.scale or "probability"
        if spec.caliper == "auto":
            details["matching"]["caliper_rule"] = "0.2 × SD(logit(PS)), Austin (2011)"
        weights = np.zeros(len(rows))
        weights[positions] = 1
        fit_args = {"variance_estimator": "cluster_robust", "cluster_groups": pairs}
        method = "psm_paired_sandwich"
    else:
        weighting = compute_iptw_weights(
            rows[spec.treatment],
            propensity,
            stabilized=spec.stabilized,
            truncate_quantiles=spec.truncate_quantiles,
            eps=spec.eps,
        )
        if min(weighting.ess_treated, weighting.ess_control) < _minimum(ctx):
            raise _small_cell()
        analysis = rows
        weights = np.asarray(weighting.weights)
        fields = ("method", "stabilized", "ess", "ess_treated", "ess_control")
        details["weighting"] = {key: getattr(weighting, key) for key in fields}
        for key in ("ess", "ess_treated", "ess_control"):
            details["weighting"][key] = _count(round(getattr(weighting, key)), ctx)
        low, high = weighting.truncate_quantiles or (None, None)
        details["weighting"].update(
            truncate_low=low, truncate_high=high, ess_formula="Kish (1992) (Σw)²/Σw²"
        )
        fit_args = {"sample_weights": weights}
        prefix = "stabilized" if weighting.stabilized else "unstabilized"
        method = f"{prefix}_iptw_sandwich"

    fit = fit_estimator(
        cohort=None, X=analysis[[spec.treatment]], y=analysis[spec.outcome],
        kind=_PROPENSITY_OUTCOME[spec.effect], term=spec.treatment, **fit_args,
    )
    _check_fit(fit, len(analysis))
    event = analysis[spec.outcome] if spec.effect != "mean_difference" else None
    groups = analysis[spec.treatment].map({0.0: "group_1", 1.0: "group_2"})
    estimates = [Estimate(
        id=f"{kind}_effect", label="Treated versus control", measure=spec.effect,
        method=method,
        **_interval(fit.point_estimate, fit.ci_low, fit.ci_high),
        n=_count(len(analysis), ctx), events=_count(int(event.sum()), ctx) if event is not None else None,
    )]
    balance = _balance_table(rows, kind, spec, weights, ctx)
    before, after = zip(*(row[1:] for row in balance.rows))
    details["balance_summary"] = {
        "max_abs_smd_before": None if None in before else max(map(abs, before)),
        "max_abs_smd_after": None if None in after else max(map(abs, after)),
    }
    return _result(
        "Propensity adjustment computed. Group 1 is control and group 2 is treated.",
        estimates, [_group_table(_group_rows(groups, ctx, event), events=event is not None), balance],
        files=[_effect_plot(ctx, kind, estimates)],
        **details,
        estimand="matched_treated_population" if kind == "psm" else "average_treatment_effect",
    )


_TRAJECTORY_MIN_FRACTION = 0.5
_TRAJECTORY_REASONS = {
    "fewer_than_two_features": "Trajectory clustering needs at least two distinct time-point features.",
    "single_time_window": "Trajectory features share a single time window or stay-level summary.",
    "insufficient_longitudinal_stays": "Too few stays have at least two observed time points.",
    "missing_builder_record": "Missing builder record.",
}


def _refuse_trajectory(reason: str):
    action = "Use one build, with the same concept requested in at least two distinct windows, or declare a substitution."
    raise _TrajectoryInputError(f"{_TRAJECTORY_REASONS[reason]} {action}", reason=reason)


def _check_trajectory_windows(table_path: str, features: list[str], ctx: ToolContext) -> list[list[int]]:
    path = Path(table_path).as_posix()
    window_columns = {}
    try:
        builds = read_builder_definitions(ctx)
        build = next(b for b in reversed(builds) if b.get("path") == path)
        by_key = {d["key"]: d["window"] for d in build["definitions"]}
        for index, feature in enumerate(features):
            window = by_key[feature]
            if window is None or window == "stay-level":
                continue
            basis = window["basis"]
            start, end = window["start_hours"], window["end_hours"]
            if not basis.strip() or not 0 <= end - start < math.inf:
                raise ValueError
            window_columns.setdefault((basis, start, end), []).append(index)
    except Exception:
        _refuse_trajectory("missing_builder_record")
    if len(window_columns) < 2:
        _refuse_trajectory("single_time_window")
    return list(window_columns.values())


def _trajectory(params, ctx):
    spec = params.model
    if len(set(spec.features)) < 2:
        _refuse_trajectory("fewer_than_two_features")
    frame = _read(params, ctx, spec.features)
    window_columns = _check_trajectory_windows(params.table_path, spec.features, ctx)
    matrix = frame.apply(pd.to_numeric).to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(matrix).any():
        raise _MethodError("Trajectory coordinates must be finite when observed.")
    observed = np.isfinite(matrix)
    longitudinal = sum(observed[:, columns].any(axis=1) for columns in window_columns) >= 2
    if longitudinal.sum() < max(_minimum(ctx), len(matrix) * _TRAJECTORY_MIN_FRACTION):
        _refuse_trajectory("insufficient_longitudinal_stays")
    scaled, _ = _scale_coordinates(matrix, columns=spec.features)
    labels, _, _ = _fit_with_engine(
        scaled, engine=DIAG_GMM_BEST_OF_10_ENGINE, n_components=spec.clusters,
        seed=42, max_iter=500, tolerance=1e-6, regularization=1e-6,
    )
    groups = pd.Series(labels, index=frame.index).map(lambda label: f"cluster_{label + 1}")
    group_rows = _group_rows(groups, ctx)
    estimates = []
    for group, _ in group_rows:
        profile = matrix[groups.eq(group)]
        for index, feature in enumerate(spec.features, start=1):
            observed = profile[:, index - 1]
            observed = observed[np.isfinite(observed)]
            fields = dict(id=f"trajectory_{group}_{index}", label=f"{group} {feature}",
                          measure="mean", method="observed_data_diagonal_gmm_profile")
            n = _count(len(observed), ctx)
            if isinstance(n, str):
                estimates.append(Estimate(**fields, supported=False, unsupported_reason="small_cell"))
            else:
                mean = float(observed.mean())
                if not math.isfinite(mean):
                    raise _MethodError("The trajectory profile returned a nonfinite mean.")
                estimates.append(Estimate(**fields, estimate=mean, n=n))
    if not any(item.supported for item in estimates):
        raise _small_cell()
    return _result(
        "Trajectory clustering computed. Profile means describe the fitted groups.",
        estimates, [_group_table(group_rows, events=False)],
        files=_counts_plot(ctx, "trajectory", group_rows),
    )


_EXCLUDED_ROWS = partial(
    ResultTable, id="excluded_rows", title="Excluded rows", columns=["reason", "n"]
)


def _execute(params: BaseModel, ctx: ToolContext, *, run, verb=None) -> ToolResult:
    token = _ASSESSABLE_DISCLOSURE.set(None)
    try:
        if ctx.config.round_to < 10 or ctx.config.round_to % 10:
            raise _MethodError("Count rounding must use a positive multiple of ten.")
        with warnings.catch_warnings(record=True):
            result = run(params, ctx)
        if result.status == "ok" and (subset := _ASSESSABLE_DISCLOSURE.get()):
            result.data["assessable_subset"] = subset
            n = subset["excluded_unassessable_n"]
            tables = result.data["tables"]
            excluded = {t["id"]: t["rows"] for t in tables}
            if "excluded_rows" not in excluded:
                tables.append(_EXCLUDED_ROWS(rows=[["unassessable", n]]).model_dump())
            else:
                excluded["excluded_rows"].append(["unassessable", n])
        if result.status == "ok" and verb:
            from .advisories import study_advisories

            if advisories := study_advisories(params, ctx, verb=verb):
                result.data["advisories"] = advisories
        return result
    except _hf.Refused as exc:
        return ToolResult(status="error", summary=str(exc), error_code=str(exc))
    except _SmallCellError as exc:
        return ToolResult(status="error", summary=str(exc), error_code="method_small_cell")
    except _RiskSetMismatch as exc:
        return ToolResult(status="error", summary=str(exc), error_code="method_risk_set_mismatch")
    except _TrajectoryInputError as exc:
        return ToolResult(status="error", summary=str(exc), error_code="method_trajectory_single_timepoint", data=exc.detail)
    except _AbsenceError as exc:
        return ToolResult(
            status="error",
            summary=str(exc),
            error_code="method_absence_undeclared",
            data=exc.detail,
        )
    except _MethodError as exc:
        return ToolResult(status="error", summary=str(exc), error_code="method_failed", data=exc.detail)
    except Exception as exc:
        # Library exceptions may embed private values: report the class only, so the agent can adapt the request.
        data = {"error_class": exception_label(exc), "cause": masked_cause(exc)}
        if (fields := validation_fields(exc)) is not None:
            data["invalid_fields"] = fields
        return ToolResult(status="error", error_code="method_failed", data=data,
                          summary="The declared method could not run on the workspace table; see data.")
    finally:
        _ASSESSABLE_DISCLOSURE.reset(token)


def _tool(verb, description, params, run):
    return ToolSpec(f"pe_methods_{verb}", "methods", description, params,
                    partial(_execute, run=run, verb=verb), mutating=True)


TOOLS: tuple[ToolSpec, ...] = (
    _tool("describe", "Table 1 or prevalence.", TableParams[DescribeSpec], _describe),
    _tool("km", "Grouped Kaplan-Meier (declared times), log-rank test.", TableParams[KMSpec], _km),
    _tool("cox", "Cox + PH test. Numeric covariates, optional strata/patient clustering, admission/landmark tables.", TableParams[CoxSpec], _cox),
    _tool("logistic", "Complete-case logistic. Numeric covariates, relative tables/Parquet. Match risk set/landmark h from ICU admission.",
          RegressionParams[LogisticSpec], partial(_regression, kind="logistic")),
    _tool("linear", "Complete-case linear coefficients/CIs. Numeric covariates, relative tables/Parquet.",
          RegressionParams[LinearSpec], partial(_regression, kind="linear")),
    _tool("landmark", "Grouped Kaplan-Meier from landmark h. Exposure known by then.",
          TableParams[LandmarkSpec], _landmark),
    _tool("tte", "Target trial: clone-censor weighting or longitudinal MSM.", TTEParams, run_tte),
    _tool("iptw", "Stabilized IPTW outcome contrast/covariate balance.",
          TableParams[IptwSpec], partial(_propensity, kind="iptw")),
    _tool("psm", "PS matching. caliper auto: 0.2*SD(logit PS), Austin 2011. Number: PS width.",
          TableParams[PsmSpec], partial(_propensity, kind="psm")),
    _tool("trajectory", "Observed-data diagonal Gaussian trajectory mixture. Declared coordinates, ≥2 declared time windows.",
          TableParams[TrajectorySpec], _trajectory),
)
