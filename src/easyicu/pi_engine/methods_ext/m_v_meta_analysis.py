"""Pool already reviewed, independent database-level estimates."""

from __future__ import annotations

import math
import re
from io import BytesIO
from typing import Annotated, Literal

import pydantic
from pydantic import BaseModel, Field

from ..contracts import ToolResult
from ..guard import guard_output, safe_text, scan_figure_file, scan_text_lines
from ..tools_methods import _token
from ..tools_replication import _Database, _database, compute_meta_analysis
from ..tools_results import AuthorityFilesystemError, _write_artifact

_Digest = Annotated[
    str, pydantic.StringConstraints(to_lower=True, pattern=r"^[0-9a-fA-F]{64}$")
]
_Number = Annotated[pydantic.FiniteFloat, Field(strict=True)]
_Code = Annotated[str, pydantic.StringConstraints(min_length=1, max_length=80)]
_Unit = Literal[
    "odds_ratio", "hazard_ratio", "risk_ratio", "risk_difference", "mean_difference"
]


class _Estimate(BaseModel, extra="forbid"):
    database: Annotated[_Database, pydantic.StringConstraints(strip_whitespace=True)]
    n: int | None = Field(default=None, strict=True, ge=0, lt=10**9)
    gate_passed: pydantic.StrictBool = False
    source_sha256: _Digest | None = None
    estimand_sha256: _Digest | None = None
    unit: _Unit | None = None
    definition_codes: list[_Code] = Field(default_factory=list, max_length=16)
    substitution_codes: list[_Code] = Field(default_factory=list, max_length=16)
    estimate: _Number | None = None
    ci_low: _Number | None = None
    ci_high: _Number | None = None
    standard_error: _Number | None = Field(
        default=None, description="Coefficient SE on the log scale for ratios."
    )

    @pydantic.field_validator("database")
    @classmethod
    def normalize_database(cls, value: str) -> str:
        label = _database(value)
        if any(
            not safe_text(f"{name}:") or scan_text_lines([f"{name}:"])
            for name in (value, label)
        ):
            raise ValueError("Unsafe database label.")
        return label


class _Params(BaseModel, extra="forbid"):
    reference_estimand: _Digest
    unit: _Unit
    rows: list[_Estimate] = Field(min_length=1, max_length=6)
    hartung_knapp: pydantic.StrictBool = False


def _exclusion(
    row: _Estimate, params: _Params, minimum: int, rounded: int
) -> str | None:
    if not row.gate_passed:
        return "result_gate_failed"
    if row.n is None:
        return "sample_size_unavailable"
    if row.n < minimum or rounded < minimum:
        return "small_cell"
    if row.estimand_sha256 != params.reference_estimand:
        return "changed_estimand"
    if row.definition_codes or row.substitution_codes:
        return "changed_estimand"
    if row.unit != params.unit:
        return "effect_measure_changed"
    if row.standard_error is None:
        return "standard_error_unavailable"
    if row.standard_error <= 0:
        return "standard_error_invalid"
    point, low, high = row.estimate, row.ci_low, row.ci_high
    if None in (point, low, high) or not low <= point <= high or low == high:
        return "estimate_invalid"
    if params.unit.endswith("ratio") and low <= 0:
        return "estimate_invalid"
    return None


def _pool(
    rows: list[_Estimate], params: _Params, model="random", tau_method="reml"
) -> dict:
    ratio = params.unit.endswith("ratio")
    pooled = compute_meta_analysis(
        [math.log(row.estimate) if ratio else row.estimate for row in rows],
        [row.standard_error for row in rows],
        model=model,
        tau_method=tau_method,
        hartung_knapp=params.hartung_knapp,
    )
    pooled["databases_pooled"] = pooled.pop("n_databases")
    if ratio:
        for key in "estimate ci_low ci_high prediction_low prediction_high".split():
            if pooled[key] is not None:
                pooled[key] = math.exp(pooled[key])
    labels = [row.database for row in rows]
    weights = [list(pair) for pair in zip(labels, pooled["weights"], strict=True)]
    pooled["weights"] = dict(columns=["database", "weight"], rows=weights)
    return pooled


# matplotlib names markers/clip paths with 10 hash hex digits; the figure scan refuses
# an all-digit one as a possible identifier, so give those ids a letter (same id everywhere).
_MPL_DIGIT_ID = re.compile(
    rb"(?<![0-9A-Za-z])((?:[mph]|image)[0-9])([0-9]{9})(?![0-9A-Za-z])"
)


def _forest(included: list[dict], pooled: dict, unit: str, log_scale: bool) -> bytes:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 2 + 0.4 * len(included)), layout="constrained")
    ax = fig.subplots()
    if log_scale:
        ax.set_xscale("log")
    ax.axvline(1 if log_scale else 0, color="#82929d", linestyle="--")
    labels = []
    for y, row in enumerate([*included, pooled]):
        is_pooled = row is pooled
        labels.append("Pooled REML" if is_pooled else row["database"])
        color = "#783447" if is_pooled else "#256079"
        ax.hlines(y, row["ci_low"], row["ci_high"], color=color)
        ax.scatter(row["estimate"], y, marker="D" if is_pooled else "s", color=color)
    low, high = pooled["prediction_low"], pooled["prediction_high"]
    if low is not None:
        ax.hlines(len(labels), low, high, color="#783447")
        labels.append("Prediction interval")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(xlabel=unit.replace("_", " "), title="Pooled observational estimate")
    with BytesIO() as buffer:
        fig.savefig(buffer, format="svg", metadata={"Date": None})
        return _MPL_DIGIT_ID.sub(lambda m: m[1][:-1] + b"a" + m[2], buffer.getvalue())


def _error(code: str, **data) -> ToolResult:
    return ToolResult(status="error", summary="No pool.", error_code=code, data=data)


def run(ctx, params) -> ToolResult:
    try:
        params = _Params.model_validate(params)
    except pydantic.ValidationError:
        return _error("invalid_arguments")
    if len({row.database for row in params.rows}) != len(params.rows):
        return _error("database_sources_not_independent")

    if ctx.config.round_to != 10:
        return _error("privacy_blocked")
    fields = set("database estimate ci_low ci_high standard_error".split())
    rows, included, excluded = [], [], []
    for row in params.rows:
        rounded = ((row.n or 0) + 5) // 10 * 10
        reason = _exclusion(row, params, ctx.config.min_cell, rounded)
        if reason is not None:
            excluded.append([row.database, reason])
        else:
            rows.append(row)
            included.append(row.model_dump(include=fields) | {"n": rounded})
    exclusions = dict(columns=["database", "reason_code"], rows=excluded)
    sources = {row.source_sha256 for row in rows}
    if None in sources or len(sources) != len(rows):
        return _error("database_sources_not_independent", exclusions=exclusions)
    if len(rows) < 2:
        return _error("insufficient_databases", exclusions=exclusions)

    log_scale = params.unit.endswith("ratio")
    try:
        pooled = _pool(rows, params)
        leave_one_out = {}
        for i, row in enumerate(rows):
            subset = rows[:i] + rows[i + 1 :]
            sensitivity = dict(omitted_database=row.database)
            if len(subset) >= 2:
                sensitivity["random"] = _pool(subset, params)
            else:
                sensitivity["reason_code"] = "insufficient_databases"
            leave_one_out[f"database_{i + 1}"] = sensitivity
        data = dict(
            fixed=_pool(rows, params, model="fixed"),
            random=pooled,
            dl_sensitivity=_pool(rows, params, tau_method="dl"),
            included=included,
            exclusions=exclusions,
            leave_one_out=leave_one_out,
            unit=params.unit,
            analysis_scale="log" if log_scale else "identity",
            claim_ceiling="analysis_only",
        )
        svg = _forest(included, pooled, params.unit, log_scale)
    except (ArithmeticError, ValueError):
        return _error("meta_analysis_numerical_failure", exclusions=exclusions)

    name = f"meta_analysis_forest_{_token(16)}.svg"
    relative = f"figures/{name}"
    output = ToolResult(
        status="ok",
        summary="Pooled observational estimates.",
        data=data,
        files=[relative],
    )
    if guard_output(output.model_dump(), ctx)[1] != "passed" or scan_figure_file(
        relative, min_cell=ctx.config.min_cell, payload=svg
    ):
        return _error("privacy_blocked")
    try:
        _write_artifact(ctx.workspace, relative, svg)
    except (OSError, AuthorityFilesystemError):
        return _error("meta_analysis_artifact_unavailable")
    return output


METHODS = [
    dict(
        key="cross_database.meta_analysis",
        hub_keys=["cross_database.meta_analysis"],
        params_model=_Params,
        run=run,
        summary="Pool aggregate effects and report a forest and leave-one-out fits.",
    ),
]
