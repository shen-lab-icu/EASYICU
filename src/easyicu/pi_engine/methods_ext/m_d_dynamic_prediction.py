"""Dynamic landmark prediction on run-local trajectory and follow-up tables."""

import json
import math
import os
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from easyicu.databases.profiles import DATABASE_ID_CONFIG
from easyicu.research_agent.methods.temporal_features import _positive_mask

from ..config import validate_privacy
from ..contracts import ToolContext
from ..guard import _unique_pairs, guard_output
from ..receipts import _ANALYSIS_FILE
from ..table_names import identifier_table_name
from ..tools_data import ABSENCE_SEMANTICS_METADATA
from ..tools_results import _open_artifact
from ..tools_w6_common import Column, Spec, rounded
from ._dynamic_prediction_history import GridHistory
from ._dynamic_prediction_metrics import projected_metrics

UNIT = "stay_id"
SUBJECT = "patient_key"
HOUR = "charttime"
CONCEPT = "concept"
VALUE = "value_num"
_HOUR_LIMIT = 10**6
# At least 2,500 positive-negative pairs before releasing three-digit AUROC.
_AUROC_MIN_CLASS_SUPPORT = 50

TablePath = Annotated[
    str, StringConstraints(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet\z")
]
Landmark = Annotated[float, Field(strict=True, ge=0, lt=_HOUR_LIMIT)]
Duration = Annotated[float, Field(strict=True, gt=0, lt=_HOUR_LIMIT)]
Aggregation = Literal["last", "mean", "min", "max"]


class Onset(Spec):
    concept: Column
    op: Literal[">=", ">", "<=", "<", "==", "!=", "present"] = ">="
    threshold: float = Field(default=1.0, strict=True, allow_inf_nan=False)
    positive_values: list[Column] | None = Field(None, min_length=1, max_length=24)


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
            if self.onset and any(hour % 1 for hour in times):
                raise ValueError("Trajectory onset requires an hourly grid.")
        return self


def _read(ctx, journal, table_path, columns):
    if identifier_table_name(PurePosixPath(table_path).stem):
        raise ValueError("Select a table built under a non-identifying name.")
    builds = {row["path"]: row for row in journal["builder_definitions"]}
    build = builds[table_path]
    with _open_artifact(ctx.workspace, table_path) as handle:
        info = os.fstat(handle.fileno())
        generation = f"{ctx.config.min_cell}/{info.st_ino:x}-{info.st_mtime_ns:x}"
        if build["population_context"]["generation"] != generation:
            raise ValueError("The workspace table does not match its build generation.")
        parquet = pq.ParquetFile(handle)
        meta = parquet.schema_arrow.metadata or {}
        tags = json.loads(meta.get(ABSENCE_SEMANTICS_METADATA, b"{}"))
        return parquet.read(columns=columns).to_pandas(ignore_metadata=True)[columns], tags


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
    unit = DATABASE_ID_CONFIG[ctx.source.get("database") or "miiv"]["id_col"]
    if spec.patient_column != SUBJECT or spec.unit_column != unit:
        raise ValueError("Use the builder's stay and patient projections.")
    onset = spec.onset
    names = [spec.followup_column, *spec.feature_concepts, spec.event_column]
    if onset:
        names.extend([onset.concept, *(onset.positive_values or ())])
    probe = dict(status="ok", data={"terms": dict.fromkeys(filter(None, names))})
    probe["files"] = [spec.trajectory_path, spec.followup_path]
    if guard_output(probe, ctx)[1] != "passed":
        raise ValueError("Use safe table and analysis declarations.")
    with _open_artifact(ctx.workspace, _ANALYSIS_FILE) as handle:
        journal = json.load(handle, object_pairs_hook=_unique_pairs)
    roster_build = journal["tables"][spec.followup_path]
    if roster_build.get("include_patient_key") is not True:
        raise ValueError("Use a build with the patient projection.")
    columns = {
        spec.unit_column: UNIT,
        spec.patient_column: SUBJECT,
        spec.followup_column: "end",
    }
    if spec.event_column:
        columns[spec.event_column] = "event"
    followup, tags = _read(ctx, journal, spec.followup_path, list(columns))
    followup = followup.rename(columns=columns)
    followup[UNIT] = _keys(followup[UNIT])
    followup[SUBJECT] = _keys(followup[SUBJECT])
    followup["end"] = _numeric(followup["end"], hours=True)
    if followup[UNIT].duplicated().any():
        raise ValueError("Follow-up requires one record per stay.")

    categorical = onset and (onset.op == "present" or onset.positive_values)
    fields = [UNIT, HOUR, CONCEPT, VALUE, *(["value_str"] if categorical else [])]
    trajectory, _ = _read(ctx, journal, spec.trajectory_path, fields)
    trajectory[UNIT] = _keys(trajectory[UNIT])
    if not trajectory[UNIT].isin(followup[UNIT]).all():
        raise ValueError("Every trajectory stay requires matching follow-up.")
    concepts = set(spec.feature_concepts)
    if spec.onset:
        concepts.add(spec.onset.concept)
    if not trajectory.empty and concepts - set(trajectory[CONCEPT]):
        raise ValueError("Requested concepts must occur in the bound trajectory.")
    rows = trajectory.loc[trajectory[CONCEPT].isin(concepts)].copy()
    rows[HOUR] = _numeric(rows[HOUR], hours=True)
    rows[VALUE] = _numeric(rows[VALUE], optional=True)
    if onset:
        endpoint = rows.loc[rows[CONCEPT].eq(onset.concept)]
        positive = _positive_mask(endpoint, **onset.model_dump(exclude={"concept"}))
        event = endpoint.loc[positive]
        values = endpoint["value_str" if categorical else VALUE]
        observed = endpoint.loc[values.notna() & values.ne("")]
        followup["event"] = followup[UNIT].map(event.groupby(UNIT)[HOUR].min())
        followup["assessed"] = followup[UNIT].map(observed.groupby(UNIT)[HOUR].max())
    elif tags.get(spec.event_column) not in (None, "explicit_negative"):
        followup["assessed"] = followup["end"].where(followup["event"].notna())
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
    window = rows.loc[rows[HOUR].ge(lower) & rows[HOUR].lt(math.floor(landmark))]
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
    complete = np.minimum(end, roster.get("assessed", end)).ge(landmark + horizon)
    observed = at_risk & (within_horizon | complete)
    return within_horizon.astype(float).where(observed)


def _supported(labels, patients, minimum):
    return all(patients[labels == level].nunique() >= minimum for level in (0, 1))


def _calibration(ctx, labels, probabilities, patients, bins, minimum, reference):
    # Freeze bins and representatives before looking at held-out score frequencies.
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    development_groups = np.searchsorted(edges[1:-1], reference)
    representatives = pd.Series(reference).groupby(development_groups).median()
    membership = np.searchsorted(edges[1:-1], probabilities)
    reported = {}
    supports = []
    for i, cell in enumerate(np.unique(membership), start=1):
        selected = membership == cell
        if not _supported(labels[selected], patients.iloc[selected], minimum):
            return {}, [], membership
        y = labels[selected]
        counts = rounded(ctx, n=len(y), events=int(y.sum()))
        if None in counts.values():
            return {}, [], membership
        n, events = counts["n"], counts["events"]
        score = round(float(representatives.get(cell, edges[cell])), 2)
        reported[f"bin_{i}"] = {
            "observed_event_rate": events / n,
            "mean_predicted_probability": score,
        }
        supports.append((n, events, score))
    return reported, supports, membership


def _evaluate(ctx, features, labels, patients, held_out, bins, history):
    minimum = ctx.config.min_cell
    current = labels.fillna(-1)
    for old in history.labels:
        changed = patients[old.ne(current)].groupby([held_out, old, current])
        if changed.nunique().lt(minimum).any():
            return {"supported": False}
    development = labels.notna() & ~held_out
    evaluation = labels.notna() & held_out
    train, test = labels[development].to_numpy(), labels[evaluation].to_numpy()
    counts = rounded(ctx, n=len(test), events=int(test.sum()))
    if not (
        None not in counts.values()
        and _supported(train, patients[development], minimum)
        and _supported(test, patients[evaluation], minimum)
    ):
        return {"supported": False}
    for subset in (development, evaluation):
        support = features.loc[subset].notna().groupby(patients[subset]).any().sum()
        if not support.ge(minimum).any() or (support.gt(0) & support.lt(minimum)).any():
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
    if np.ptp(probabilities) < 1e-12:
        return {"supported": False}
    history.labels.append(current)
    reference = model.predict_proba(features.loc[development])[:, 1]
    calibration, supports, membership = _calibration(
        ctx, test, probabilities, patients[evaluation], bins, minimum, reference
    )
    coarse = current[held_out].astype(int)
    subjects = patients[held_out]
    fine = coarse.copy()
    fine.loc[coarse.ge(0)] += 2 * (membership + 1)
    total = coarse.where(coarse.lt(0), 0)
    level = history.release(
        [fine if supports else None, coarse, total], subjects, minimum
    )
    if level is None:
        return {"supported": False}
    if level:
        calibration, supports = {}, []
    if level == 2:
        # Label groups fail the cumulative floor: release only the cell total.
        return {
            "supported": True,
            "n": counts["n"],
            "label_status": "withheld_small_cells",
        }
    distinct = patients[evaluation].groupby(test).nunique().min()
    support = rounded(ctx, support=distinct)["support"]
    rank_floor = max(minimum, _AUROC_MIN_CLASS_SUPPORT) + ctx.config.round_to // 2
    return {
        "supported": True,
        **counts,
        "observed_event_rate": counts["events"] / counts["n"],
        **projected_metrics(supports, rank_supported=(support or 0) >= rank_floor),
        "calibration_status": "ok" if supports else "withheld_small_cells",
        "calibration": calibration,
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
    history = GridHistory()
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
                    history,
                )
                for j, horizon in enumerate(spec.horizon_hours, start=1)
            },
        }
    return {
        "status": "ok",
        "summary": "Evaluated held-out dynamic predictions with rounded calibration supports.",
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
