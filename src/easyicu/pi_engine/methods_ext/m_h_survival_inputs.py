"""Reconcile declared event codes and event times in a run-local table."""

import json
import os
import re
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import Field, ValidationError, model_validator

from easyicu.runtime.platform_compat import SecureDirectory

from ..guard import (
    _identifier,
    _normalize,
    _time_val,
    guard_output,
    safe_file_part,
    safe_text,
)
from ..tools_data import ABSENCE_SEMANTICS_METADATA
from ..tools_methods import _check_risk_set, _minimum
from ..tools_w6_common import Column, Level, Spec, TableParams, rounded
from ._survival_table_binding import resolve_build_table

_TABLE_ENTITY = re.compile(
    r"(?:^|_)(?:patient|subject|(?:icu_?)?stay|hadm|person)(?:_|$)"
)
_LETTER_DIGIT_BOUNDARY = re.compile(r"(?<=[a-z])(?=[0-9])")


class Reconciliation(Spec):
    event_column: Column
    time_column: Column
    event_levels: list[Level] = Field(min_length=2, max_length=32)
    censored_level: Level

    @model_validator(mode="after")
    def closed_domain(self):
        levels = self.event_levels
        if (
            len(set(levels)) != len(levels)
            or self.censored_level not in levels
            or any(
                isinstance(level, float)
                and not np.isfinite(level)
                or isinstance(level, str)
                and not level.strip()
                for level in levels
            )
        ):
            raise ValueError("Declare distinct event levels and their censored level.")
        return self


class ReconciliationParams(TableParams[Reconciliation]):
    table_path: str = Field(description="Build journal key (build_table_key).")


class SurvivalMethodError(ValueError):
    def __init__(self, code, summary, data=None):
        super().__init__(summary)
        self.code, self.data = code, data


def _error(code, summary, data=None):
    return {
        "status": "error",
        "error_code": code,
        "summary": summary,
        "data": data or {},
    }


def execute(ctx, params, schema, handler):
    try:
        params = schema.model_validate(params)
    except ValidationError:
        return _error("pe_invalid_arguments", "Check the declared survival inputs.")
    try:
        if ctx.config.round_to < 10 or ctx.config.round_to % 10:
            raise SurvivalMethodError(
                "pe_invalid_arguments", "Use count rounding in multiples of ten."
            )
        result = {
            "status": "ok",
            "summary": "Computed aggregate survival results.",
            "data": handler(ctx, params),
        }
    except SurvivalMethodError as exc:
        result = _error(exc.code, str(exc), exc.data)
    except Exception:
        return _error(
            "method_failed", "The survival method could not analyze the declared table."
        )
    guarded, decision = guard_output(result, ctx)
    if decision != "passed":
        return guarded
    return result


def _identifier_table_part(part):
    normalized = _LETTER_DIGIT_BOUNDARY.sub("_", _normalize(part))
    return _identifier(normalized) or _TABLE_ENTITY.search(normalized) is not None


def read_survival_table(ctx, params, columns, *, risk_set=None):
    path = Path(resolve_build_table(ctx, params.table_path))
    if (
        len(path.parts) < 2
        or path.parts[0] != "tables"
        or path.suffix != ".parquet"
        or not all(
            safe_file_part(part) and not _identifier_table_part(part)
            for part in path.parts
        )
        or not safe_text(path.as_posix())
        or _time_val(path.as_posix())
    ):
        raise SurvivalMethodError(
            "pe_invalid_arguments", "Select a run table under tables."
        )
    if len(set(columns)) != len(columns) or any(
        _identifier(column) or not safe_text(column) or _time_val(column)
        for column in columns
    ):
        raise SurvivalMethodError(
            "pe_invalid_arguments", "Declare distinct nonidentifier model columns."
        )
    with SecureDirectory(ctx.workspace / path.parent) as directory:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(directory.open(path.name, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("A private regular file is required.")
            origin = _check_risk_set(risk_set, handle) if risk_set is not None else None
            parquet = pq.ParquetFile(handle)
            schema = parquet.schema_arrow
            if any(schema.names.count(column) != 1 for column in columns):
                raise SurvivalMethodError(
                    "pe_invalid_arguments", "Declare columns present in the run table."
                )
            semantics = json.loads(
                (schema.metadata or {}).get(ABSENCE_SEMANTICS_METADATA, b"{}")
            )
            if not isinstance(semantics, dict):
                raise ValueError("Invalid table semantics.")
            frame = parquet.read(columns=columns).to_pandas(ignore_metadata=True)
    return params.table_path, frame, semantics, origin


def numeric(series, *, allow_boolean=False):
    """Convert numeric representations without treating booleans or dates as times."""
    dtype = series.dtype
    if (
        (pd.api.types.is_bool_dtype(dtype) and not allow_boolean)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
    ):
        return pd.Series(np.nan, index=series.index)
    if pd.api.types.is_object_dtype(dtype):
        from datetime import date, timedelta

        semantic = series.map(
            lambda value: (
                isinstance(value, (date, timedelta, np.datetime64, np.timedelta64))
                or (not allow_boolean and isinstance(value, (bool, np.bool_)))
            )
        )
        series = series.mask(semantic)
    return pd.to_numeric(series, errors="coerce").astype(float)


def disclose_counts(ctx, **counts):
    # A suppressed positive cell must not be recoverable from another margin.
    minimum = _minimum(ctx)
    if any(0 < count < minimum for count in counts.values()):
        return dict.fromkeys(counts)
    return rounded(ctx, **counts)


def reconcile(frame, spec, ctx, path, *, withhold_counts=False):
    codes = frame[spec.event_column]
    declared = codes.isin(spec.event_levels)
    censored = codes.eq(spec.censored_level).fillna(False)
    event = declared & ~censored
    placeable = np.isfinite(numeric(frame[spec.time_column]))
    counts = {
        "row_n": len(frame),
        "event_n": int(event.sum()),
        "censored_n": int(censored.sum()),
        "undeclared_event_code_n": int((~declared).sum()),
        "event_without_placeable_time_n": int((event & ~placeable).sum()),
        "censored_without_time_n": int((censored & ~placeable).sum()),
    }
    invalid = (
        counts["undeclared_event_code_n"] or counts["event_without_placeable_time_n"]
    )
    receipt = {
        "table_path": path,
        "event_column": spec.event_column,
        "time_columns": [spec.time_column],
        "declared_event_levels": {
            f"level_{i}": level for i, level in enumerate(spec.event_levels, 1)
        },
        "censored_level": spec.censored_level,
        "status": "unreconciled" if invalid else "reconciled",
        "role": "audit_only",
        **(
            dict.fromkeys(counts) if withhold_counts else disclose_counts(ctx, **counts)
        ),
    }
    if invalid:
        raise SurvivalMethodError(
            "event_time_unreconciled",
            "Event codes or event times could not be reconciled.",
            {"time_to_event_reconciliation": receipt},
        )
    return receipt


def _audit(ctx, params):
    spec = params.model
    path, frame, _, _ = read_survival_table(
        ctx, params, [spec.event_column, spec.time_column]
    )
    return {"time_to_event_reconciliation": reconcile(frame, spec, ctx, path)}


def run(ctx, params):
    return execute(ctx, params, ReconciliationParams, _audit)


METHODS = [
    dict(
        key="event_time_reconciliation",
        hub_keys=("doubly_robust",),
        params_model=ReconciliationParams,
        run=run,
        summary="Audit declared event codes and usable event times before constructing survival or AIPTW outcomes.",
    )
]
