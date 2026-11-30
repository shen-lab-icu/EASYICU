"""Dynamic landmark prediction on run-local trajectory and follow-up tables."""

import math
import operator
import os
import stat
import warnings
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import (
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from easyicu.runtime.platform_compat import SecureDirectory

from ..table_names import identifier_table_name
from ..config import validate_privacy
from ..contracts import ToolContext
from ..tools_w6_common import Column, Spec, rounded

UNIT = "stay_id"
SUBJECT = "patient_key"
HOUR = "charttime"
CONCEPT = "concept"
VALUE = "value_num"
_HOUR_LIMIT = 10**6

TablePath = Annotated[
    str, StringConstraints(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet\z")
]
Landmark = Annotated[float, Field(strict=True, ge=0, lt=_HOUR_LIMIT)]
Duration = Annotated[float, Field(strict=True, gt=0, lt=_HOUR_LIMIT)]
Aggregation = Literal["last", "mean", "min", "max"]
_COMPARISONS = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


class Onset(Spec):
    concept: Column
    op: Literal[">=", ">", "<=", "<", "==", "!="] = ">="
    threshold: float = Field(default=1.0, strict=True, allow_inf_nan=False)


class DynamicPrediction(Spec):
    model_config = ConfigDict(revalidate_instances="always")

    trajectory_path: TablePath = Field(
        description="Long table with stay_id, charttime, concept and value_num."
    )
    followup_path: TablePath = Field(
        description="Cohort roster with patient identity and follow-up on the trajectory clock."
    )
    unit_column: Column = UNIT
    patient_column: Column = SUBJECT
    followup_column: Column
    event_column: Column | None = Field(
        default=None, description="Observed event hour. Null means no observed event."
    )
    onset: Onset | None = Field(
        default=None,
        description="First threshold crossing in an ascertained trajectory.",
    )
    feature_concepts: list[Column] = Field(min_length=1, max_length=24)
    landmark_hours: list[Landmark] = Field(min_length=1, max_length=24)
    horizon_hours: list[Duration] = Field(min_length=1, max_length=12)
    lookback_hours: Duration
    aggregations: list[Aggregation] = Field(
        default_factory=lambda: ["last", "mean", "min", "max"],
        min_length=1,
        max_length=4,
    )
    calibration_bins: int = Field(default=10, ge=2, le=20, strict=True)
    evaluation_fraction: float = Field(default=0.3, gt=0, lt=1, strict=True)
    seed: int = Field(default=0, ge=0, le=2**32 - 1, strict=True)

    @model_validator(mode="after")
    def check_design(self):
        if (self.event_column is None) == (self.onset is None):
            raise ValueError("Declare one source of event timing.")
        columns = [self.unit_column, self.patient_column, self.followup_column]
        if self.event_column is not None:
            columns.append(self.event_column)
        for values in (columns, self.feature_concepts, self.aggregations):
            if len(set(values)) != len(values):
                raise ValueError("Roles and feature specifications must be distinct.")
        for times in (self.landmark_hours, self.horizon_hours):
            if sorted(set(times)) != times:
                raise ValueError("Landmarks and horizons must be strictly increasing.")
        return self


def _read(ctx, table_path, columns):
    path = PurePosixPath(table_path)
    if identifier_table_name(path.stem):
        raise ValueError("Select a table built under a non-identifying name.")
    with SecureDirectory(ctx.workspace / "tables") as directory:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(directory.open(path.name, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("A private regular workspace table is required.")
            return (
                pq.ParquetFile(handle)
                .read(columns=columns)
                .to_pandas(ignore_metadata=True)[columns]
            )


def _keys(values):
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if values.isna().any() or kind not in {"string", "integer", "floating", "empty"}:
        raise ValueError(
            "Unit and patient keys must be complete strings or integral numbers."
        )
    if kind == "floating":
        if not (np.isfinite(values) & values.eq(np.trunc(values))).all():
            raise ValueError("Numeric keys must be finite and integral.")
        values = values.map(int)
    normalized = values.astype("string")
    if normalized.str.strip().eq("").any():
        raise ValueError("Unit and patient keys must be nonblank.")
    return normalized


def _numeric(values, *, optional=False, hours=False):
    present = values.notna()
    if present.any() and (
        not pd.api.types.is_numeric_dtype(values) or values.dtype.kind not in "iuf"
    ):
        raise ValueError("Timing and measurement columns must be numeric.")
    result = (
        values.astype(float) if present.any() else pd.Series(np.nan, index=values.index)
    )
    if not np.isfinite(result[present]).all() or (not optional and not present.all()):
        raise ValueError("Observed hours and measurements must be finite.")
    if hours and result.abs().ge(_HOUR_LIMIT).any():
        raise ValueError("Timing requires relative hours.")
    return result


def _inputs(ctx, spec):
    columns = {
        spec.unit_column: UNIT,
        spec.patient_column: SUBJECT,
        spec.followup_column: "end",
    }
    if spec.event_column:
        columns[spec.event_column] = "event"
    followup = _read(ctx, spec.followup_path, list(columns)).rename(columns=columns)
    followup[UNIT] = _keys(followup[UNIT])
    followup[SUBJECT] = _keys(followup[SUBJECT])
    followup["end"] = _numeric(followup["end"], hours=True)
    if followup[UNIT].duplicated().any():
        raise ValueError("Follow-up requires one record per stay.")

    trajectory = _read(ctx, spec.trajectory_path, [UNIT, HOUR, CONCEPT, VALUE])
    trajectory[UNIT] = _keys(trajectory[UNIT])
    if not trajectory[UNIT].isin(followup[UNIT]).all():
        raise ValueError("Every trajectory stay requires matching follow-up.")
    concepts = set(spec.feature_concepts)
    if spec.onset:
        concepts.add(spec.onset.concept)
    rows = trajectory.loc[trajectory[CONCEPT].isin(concepts)].copy()
    rows[HOUR] = _numeric(rows[HOUR], hours=True)
    rows[VALUE] = _numeric(rows[VALUE], optional=True)
    if onset := spec.onset:
        event = rows.loc[
            rows[CONCEPT].eq(onset.concept)
            & rows[VALUE].notna()
            & _COMPARISONS[onset.op](rows[VALUE], onset.threshold)
        ]
        followup["event"] = followup[UNIT].map(event.groupby(UNIT)[HOUR].min())
    followup["event"] = _numeric(followup["event"], optional=True, hours=True)
    if followup["event"].gt(followup["end"]).any():
        raise ValueError("Event timing must precede or equal follow-up end.")
    features = rows.loc[rows[CONCEPT].isin(spec.feature_concepts)].sort_values(
        HOUR, kind="stable"
    )
    if (
        "last" in spec.aggregations
        and features.groupby([UNIT, HOUR, CONCEPT])[VALUE].nunique().gt(1).any()
    ):
        raise ValueError("Conflicting tied measurements require resolution.")
    return followup.set_index(UNIT), features


def _feature_matrix(roster, rows, spec, landmark):
    lower = landmark - spec.lookback_hours
    window = rows.loc[rows[HOUR].ge(lower) & rows[HOUR].lt(landmark)]
    columns = pd.MultiIndex.from_product([spec.aggregations, spec.feature_concepts])
    if window.empty:
        return pd.DataFrame(np.nan, index=roster.index, columns=columns)
    aggregated = window.groupby([UNIT, CONCEPT], sort=False)[VALUE].agg(
        spec.aggregations
    )
    return aggregated.unstack(CONCEPT).reindex(index=roster.index, columns=columns)


def _outcomes(roster, landmark, horizon):
    event, end = roster["event"], roster["end"]
    at_risk = end.ge(landmark) & (event.isna() | event.ge(landmark))
    within_horizon = event.ge(landmark) & event.lt(landmark + horizon)
    observed = at_risk & (within_horizon | end.ge(landmark + horizon))
    return within_horizon.astype(float).where(observed)


def _supported(labels, patients, minimum):
    return all(patients[labels == level].nunique() >= minimum for level in (0, 1))


def _rate_summary(labels, probabilities):
    return {
        "observed_event_rate": float(labels.mean()),
        "mean_predicted_probability": float(probabilities.mean()),
    }


def _calibration(labels, probabilities, patients, bins, minimum):
    # Match sklearn calibration_curve's quantile assignment, including tied edges.
    quantiles = np.linspace(0, 1, min(bins, len(labels)) + 1)
    edges = np.percentile(probabilities, quantiles * 100)
    membership = np.searchsorted(edges[1:-1], probabilities)
    reported = {}
    for i, cell in enumerate(np.unique(membership), start=1):
        selected = membership == cell
        if not _supported(labels[selected], patients.iloc[selected], minimum):
            return {}
        reported[f"bin_{i}"] = _rate_summary(labels[selected], probabilities[selected])
    return reported


def _evaluate(ctx, features, labels, patients, held_out, bins):
    minimum = ctx.config.min_cell
    development = labels.notna() & ~held_out
    evaluation = labels.notna() & held_out
    train, test = labels[development].to_numpy(), labels[evaluation].to_numpy()
    if not (
        _supported(train, patients[development], minimum)
        and _supported(test, patients[evaluation], minimum)
    ):
        return {"supported": False}
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features.loc[development], train)
    probabilities = model.predict_proba(features.loc[evaluation])[:, 1]
    return {
        "supported": True,
        **rounded(ctx, n=len(test), events=int(test.sum())),
        **_rate_summary(test, probabilities),
        "auroc": float(roc_auc_score(test, probabilities)),
        "brier_score": float(brier_score_loss(test, probabilities)),
        "calibration": _calibration(
            test, probabilities, patients[evaluation], bins, minimum
        ),
    }


def _run(ctx, spec):
    validate_privacy(ctx.config)
    roster, rows = _inputs(ctx, spec)
    patients = roster[SUBJECT]
    held_out = pd.Series(False, index=roster.index)
    patient_n = patients.nunique()
    evaluation_n = math.ceil(patient_n * spec.evaluation_fraction)
    if 0 < evaluation_n < patient_n:
        split = GroupShuffleSplit(
            n_splits=1, test_size=spec.evaluation_fraction, random_state=spec.seed
        )
        _, evaluation = next(split.split(roster, groups=patients))
        held_out.iloc[evaluation] = True
    grid = {}
    for i, landmark in enumerate(spec.landmark_hours, start=1):
        matrix = _feature_matrix(roster, rows, spec, landmark)
        grid[f"landmark_{i}"] = {
            "prediction_time_hours": landmark,
            **{
                f"horizon_{j}": {"target_horizon_hours": horizon}
                | _evaluate(
                    ctx,
                    matrix,
                    _outcomes(roster, landmark, horizon),
                    patients,
                    held_out,
                    spec.calibration_bins,
                )
                for j, horizon in enumerate(spec.horizon_hours, start=1)
            },
        }
    return {
        "status": "ok",
        "summary": "Evaluated held-out dynamic landmark predictions.",
        "data": {"landmarks": grid},
    }


def run(ctx: ToolContext, params: DynamicPrediction | Mapping | None) -> dict:
    try:
        spec = DynamicPrediction.model_validate(params)
    except ValidationError:
        return {
            "status": "error",
            "error_code": "pe_invalid_arguments",
            "summary": "Check the declared dynamic prediction inputs.",
        }
    try:
        return _run(ctx, spec)
    except Exception as exc:
        return {
            "status": "error",
            "error_code": "pe_dynamic_inputs",
            "summary": "Dynamic prediction could not evaluate the declared inputs.",
            "data": {"error_class": type(exc).__name__},
        }


METHODS = [
    dict(
        key="dynamic_prediction",
        hub_keys=("prediction.dynamic_prediction",),
        params_model=DynamicPrediction,
        run=run,
        summary="Fit and validate leakage-safe dynamic predictions at declared landmarks and horizons.",
    )
]
