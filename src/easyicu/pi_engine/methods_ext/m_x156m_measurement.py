"""Measurement and missingness audits of recorded PI cohort builds."""

import os
import stat
from functools import partial
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from easyicu.runtime.platform_compat import SecureDirectory

from ..errors import exception_label
from ..guard import _identifier, guard_output, safe_text
from ..receipts import read_analysis
from ..tools_data import _FIXED_FOLLOWUP, _OUTCOMES
from ..tools_methods import _count, _minimum

Column = Annotated[str, Field(strict=True, min_length=1, max_length=100)]
_TERMINAL = {"death", "discharge", "mortality", "died", "expire", "los"}


class WindowParams(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")
    table_path: str = Field(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet$")
    columns: list[Column] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def distinct(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Declare each audited column once.")
        return self


class AuditParams(WindowParams):
    provenance: dict[Column, Column] = Field(default_factory=dict)

    @model_validator(mode="after")
    def distinct_roles(self):
        pairs = [*self.provenance, *self.provenance.values()]
        if len(set(pairs)) != len(pairs) or set(self.provenance) - set(self.columns):
            raise ValueError("Declare distinct audited flags and their count columns.")
        return self


class _Refusal(ValueError):
    pass


def _load(ctx, params, companions=()):
    names = list(dict.fromkeys([*params.columns, *companions]))
    journal = read_analysis(ctx)
    builds = {entry["path"]: entry for entry in journal.get("builder_definitions", ())}
    build = builds.get(params.table_path, {})
    if params.table_path not in journal["tables"] or not build:
        raise _Refusal("measurement_build_required")
    context = build["population_context"]
    floor, _, generation = context["generation"].partition("/")
    declared = {col["key"]: col for col in build["definitions"]}
    if (
        not floor.isdecimal()
        or context["database"] != ctx.source["database"]
        or build["source_binding"] != ctx.source.get("registry_entry_sha256")
    ):
        raise _Refusal("measurement_build_required")
    for name in names:
        col = declared.get(name) or {}
        source = col.get("source_concept") or ""
        if (
            not source
            or name not in context["variables"]
            or _identifier(name)
            or not safe_text(name)
            or source in _OUTCOMES
            or source in _FIXED_FOLLOWUP
            or _TERMINAL.intersection(source.split("_"))
            or context["variables"][name]["role"] == "outcome"
        ):
            raise _Refusal("measurement_column_unavailable")
        if name in companions and (
            col["aggregation"] != "count" or not isinstance(col["window"], dict)
        ):
            raise _Refusal("measurement_count_window_required")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    with SecureDirectory(ctx.workspace / "tables") as directory:
        with os.fdopen(
            directory.open(params.table_path.split("/")[1], flags), "rb"
        ) as handle:
            info = os.fstat(handle.fileno())
            stamp = f"{info.st_ino:x}-{info.st_mtime_ns:x}"
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or stamp != generation
            ):
                raise _Refusal("measurement_build_required")
            frame = pd.read_parquet(handle, columns=names)
    minimum = max(_minimum(ctx), int(floor))
    return frame, declared, ((minimum + 9) // 10) * 10


def _counts(ctx, minimum, **counts):
    # A small nonzero part suppresses the whole partition, including its total.
    if any(0 < value < minimum for value in counts.values()):
        return dict.fromkeys(counts)
    result = {
        key: _count(value, ctx) if value else None for key, value in counts.items()
    }
    return result | {
        "exact_zero_fields": [key for key, value in counts.items() if value == 0]
    }


def _integer_counts(series):
    values = series.dropna()
    if len(values) and (
        series.dtype.kind not in "iuf"
        or not (np.isfinite(values) & values.ge(0) & values.mod(1).eq(0)).all()
    ):
        raise _Refusal("measurement_invalid_count")
    return series


def _receipt(name, column, counts):
    window = column["window"]
    return dict(
        variable=name,
        source_concept=column["source_concept"],
        source_status=(column.get("availability") or {}).get("status", "unclassified"),
        aggregation=column["aggregation"],
        window={k: window[k] for k in ("start_hours", "end_hours", "basis", "bounds")}
        if isinstance(window, dict)
        else window,
        **counts,
    )


def _window_counts(ctx, params):
    frame, declared, minimum = _load(ctx, params, params.columns)
    records = {}
    for name, series in frame.items():
        counts = _integer_counts(series)
        observed = int(counts.gt(0).sum())
        known = int(counts.notna().sum())
        parts = dict(
            measured_n=observed,
            zero_observation_n=known - observed,
            unknown_n=len(frame) - known,
        )
        parts["units_without_observation_n"] = len(frame) - observed
        parts["measurements_used_n"] = sum(map(int, counts.dropna()))
        records[name] = _receipt(
            name, declared[name], _counts(ctx, minimum, total_n=len(frame), **parts)
        )
    return {"windows": records}


def _measurement_audit(ctx, params):
    frame, declared, minimum = _load(ctx, params, params.provenance.values())
    n, records = len(frame), {}
    values = frame[params.columns]
    for name, count_name in params.provenance.items():
        flag, count = frame[name], _integer_counts(frame[count_name])
        if (
            flag.dtype.kind not in "biuf"
            or not flag.isin([0, 1]).all()
            or not count.notna().all()
            or not flag.eq(count.gt(0)).all()
        ):
            raise _Refusal("measurement_provenance_invalid")

    fillable = []
    for name, series in values.items():
        column = declared[name]
        measured = series.notna()
        if column["aggregation"] == "count":
            measured = _integer_counts(series).gt(0)
        elif name in params.provenance:
            measured = series.gt(0)
        observed, present = int(measured.sum()), int(series.notna().sum())
        parts = dict(
            measured_n=observed, missing_n=n - observed, value_missing_n=n - present
        )
        if name in params.provenance:
            parts["comparison_n"] = n
        records[name] = _receipt(
            name, column, _counts(ctx, minimum, total_n=n, **parts)
        )
        if (
            not column["absence_semantics"]
            and column["aggregation"] != "count"
            and series.dtype.kind in "iuf"
            and present >= minimum
            and np.isfinite(series.dropna()).all()
        ):
            fillable.append(name)
    complete = values.notna().all(axis=1)
    imputed = values.drop(columns=fillable).notna().all(axis=1)
    retained, rescued = int(complete.sum()), int((imputed & ~complete).sum())
    parts = dict(complete_case_n=retained, recovered_by_imputation_n=rescued)
    parts |= dict(
        imputation_eligible_n=retained + rescued,
        residual_missing_n=n - retained - rescued,
    )
    sensitivity = _counts(ctx, minimum, total_n=n, **parts)
    return dict(
        variables=records,
        sensitivity=sensitivity,
        advisory=_complete_case_advisory(ctx),
    )


def _complete_case_advisory(ctx):
    try:
        from ..validators_epi_rigor import complete_case_missingness_findings
    except ModuleNotFoundError as exc:
        if exc.name != "easyicu.pi_engine.validators_epi_rigor":
            raise
        return None
    from ..validators import _read_results

    try:
        doc = _read_results(ctx)
    except FileNotFoundError:
        return None
    return next(
        (item["code"] for item in complete_case_missingness_findings(doc, ctx)), None
    )


def _run(ctx, params, *, model, method):
    try:
        params = model.model_validate(params)

        if ctx.config.round_to != 10:
            raise _Refusal("measurement_invalid_privacy_config")
        data = method(ctx, params)
        if guard_output({"status": "ok", "data": data}, ctx)[1] != "passed":
            raise _Refusal("measurement_disclosure_blocked")
        return dict(status="ok", data=data)
    except ValidationError:
        return dict(status="error", error_code="measurement_invalid_arguments", data={})
    except _Refusal as exc:
        return dict(status="error", error_code=str(exc), data={})
    except Exception as exc:
        return dict(
            status="error",
            error_code="measurement_input_unreadable",
            data={"error_class": exception_label(exc)},
        )


METHODS = [
    dict(
        key="missingness_audit",
        hub_keys=("missingness-measurement-audit", "missingness_audit"),
        params_model=AuditParams,
        run=partial(_run, model=AuditParams, method=_measurement_audit),
        summary="Audit measurement availability, provenance and missingness sensitivity denominators.",
    ),
    dict(
        key="window_aggregation",
        hub_keys=("window_aggregation",),
        params_model=WindowParams,
        run=partial(_run, model=WindowParams, method=_window_counts),
        summary="Audit observation counts from built half-open windows and their measurement sources.",
    ),
]
