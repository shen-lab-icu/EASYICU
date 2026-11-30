"""Held-out assignment to frozen trajectory labels using verified early windows."""

from __future__ import annotations

import json
import math
import os
from typing import Annotated, Literal

import numpy as np
import pyarrow.parquet as pq
from pandas.api.types import is_numeric_dtype
from pydantic import (
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)
from sklearn import metrics
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..contracts import ToolContext
from ..guard import _ID_TOKEN, _time_val, guard_output, safe_text
from ..receipts import read_builder_definitions
from ..tools_data import ABSENCE_SEMANTICS_METADATA
from ..tools_methods import _IDENTIFIER, _count
from ..tools_results import _open_artifact
from ..tools_w6_common import Column, Covariates, Spec

TablePath = Annotated[
    str, Field(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet$", strict=True)
]
Hours = Annotated[StrictFloat, Field(allow_inf_nan=False)]
Label = StrictStr | StrictInt | Hours
_SUBJECT = "patient_key"
_PARTITIONS = ("development", "validation")


class EarlySubtypeParams(Spec):
    table_path: TablePath = Field(description="PI builder table with patient_key.")
    frozen_path: TablePath = Field(
        description="Frozen patient_key, subtype, partition."
    )
    features: Covariates
    subtypes: list[Label] = Field(min_length=2, max_length=20)
    feature_window_end: Hours
    phenotype_window_start: Hours
    time_basis: Literal["hours_from_icu_admission", "hours_from_hospital_admission"] = (
        "hours_from_icu_admission"
    )
    forbidden_feature_names: list[Column] = Field(default_factory=list)
    calibration_bins: Annotated[StrictInt, Field(ge=2, le=20)] = 5
    class_weight: Literal["balanced"] | None = "balanced"
    random_state: Annotated[StrictInt, Field(ge=0, le=4_294_967_295)] = 0

    @model_validator(mode="after")
    def _design(self):
        forbidden = {*self.forbidden_feature_names, "subtype", "partition"}
        names = [str(label) for label in self.subtypes]
        if (
            self.table_path == self.frozen_path
            or self.feature_window_end >= self.phenotype_window_start
            or len(set(names)) != len(names)
            or len(set(self.features)) != len(self.features)
            or any(c in forbidden or _IDENTIFIER.search(c) for c in self.features)
            or not all(0 < len(s.strip()) <= 128 and s == s.strip() for s in names)
            or any(_ID_TOKEN.search(s) or _time_val(s) for s in names)
            or any(isinstance(s, str) and not safe_text(s) for s in self.subtypes)
        ):
            raise ValueError("Invalid features, frozen subtype names or time bounds.")
        return self


class _WindowError(ValueError):
    pass


def _early_generation(ctx, spec):
    for build in reversed(read_builder_definitions(ctx)):
        if build.get("path") == spec.table_path:
            break
    else:
        raise _WindowError
    if build.get("source_binding") != ctx.source.get("registry_entry_sha256"):
        raise _WindowError
    windows = {row["key"]: row["window"] for row in build["definitions"]}
    if len(windows) != len(build["definitions"]) or not all(
        isinstance(w := windows.get(feature), dict)
        and w["basis"] == spec.time_basis
        and math.isfinite(start := w["start_hours"])
        and start < w["end_hours"] <= spec.feature_window_end
        for feature in spec.features
    ):
        raise _WindowError
    generation = build["population_context"]["generation"]
    if not isinstance(generation, str):
        raise _WindowError
    return generation


def _read(ctx, path, columns, generation=None):
    with _open_artifact(ctx.workspace, path) as handle:
        if generation is not None:
            info = os.fstat(handle.fileno())
            if generation.partition("/")[2] != f"{info.st_ino:x}-{info.st_mtime_ns:x}":
                raise _WindowError
        frame = pq.read_table(handle, columns=columns)
        metadata = frame.schema.metadata or {}
        frame = frame.to_pandas()
        if generation is not None:
            absence = json.loads(metadata.get(ABSENCE_SEMANTICS_METADATA, b"{}"))
            positive_only = [
                c for c in columns if absence.get(c) == "positive_only_event"
            ]
            if frame[positive_only].isna().any().any():
                raise ValueError
        return frame


def _subject_key(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if type(value) in (int, float) and int(value) == value:
        return str(int(value))
    raise ValueError


def _align(ctx, spec):
    early = _read(
        ctx, spec.table_path, [_SUBJECT, *spec.features], _early_generation(ctx, spec)
    )
    frozen = _read(ctx, spec.frozen_path, [_SUBJECT, "subtype", "partition"])
    for frame in (early, frozen):
        frame.index = frame.pop(_SUBJECT).map(_subject_key)
        if not frame.index.is_unique:
            raise ValueError
    if len(early) != len(frozen) or not early.index.isin(frozen.index).all():
        raise ValueError
    frozen = frozen.reindex(early.index)
    if frozen.subtype.isna().any() or not frozen.partition.isin(_PARTITIONS).all():
        raise ValueError
    if not all(map(is_numeric_dtype, early.dtypes)):
        raise ValueError
    features = early[spec.features].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(features).any():
        raise ValueError
    labels = frozen.subtype.map(str).to_numpy()
    return features, labels, frozen.partition.eq("development").to_numpy()


def _calibration(prob, observed, bins, minimum, count):
    groups = np.digitize(prob, np.linspace(0, 1, bins + 1)[1:-1])
    records = {}
    for index in np.unique(groups):
        mask = groups == index
        n, positives = int(mask.sum()), int(observed[mask].sum())
        if n < minimum or 0 < min(positives, n - positives) < minimum:
            return {}
        records[f"bin_{index + 1}"] = {
            "n": count(n),
            "mean_predicted_probability": float(prob[mask].mean()),
            "observed_fraction": positives / n,
        }
    return records


def _evaluate(spec, dev, val, roster, minimum, count):
    x_dev, y_dev = dev
    x_val, y_val = val
    classifier = LogisticRegression(
        class_weight=spec.class_weight, max_iter=2000, random_state=spec.random_state
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), classifier
    )
    model.fit(x_dev, y_dev)
    classes = classifier.classes_
    predicted, prob = model.predict(x_val), model.predict_proba(x_val)
    observed = y_val[:, None] == classes
    scores = dict(
        n_development=count(len(y_dev)),
        n_validation=count(len(y_val)),
        multiclass_log_loss=float(metrics.log_loss(y_val, prob, labels=classes)),
        multiclass_brier=float(np.square(prob - observed).sum(axis=1).mean()),
    )
    matrix = metrics.confusion_matrix(y_val, predicted, labels=classes)
    confusion = []
    if not ((matrix > 0) & (matrix < minimum)).any():
        scores["balanced_accuracy"] = float(
            metrics.balanced_accuracy_score(y_val, predicted)
        )
        scores["macro_f1"] = float(
            metrics.f1_score(y_val, predicted, labels=classes, average="macro")
        )
        confusion = [
            dict(
                observed=roster[actual],
                predicted=roster[guess],
                n=count(n) if n else None,
            )
            for actual, row in zip(classes, matrix)
            for guess, n in zip(classes, row)
        ]
    slopes, intercepts = classifier.coef_, classifier.intercept_
    if len(classes) == 2:
        slopes = np.vstack((-slopes, slopes))
        intercepts = np.hstack((-intercepts, intercepts))
    products = {}
    for i, label in enumerate(classes):
        bins = _calibration(
            prob[:, i], observed[:, i], spec.calibration_bins, minimum, count
        )
        products[f"class_{i + 1}"] = dict(
            subtype=roster[label],
            calibration=bins,
            intercept=float(intercepts[i]),
            coefficients={
                f"term_{j + 1}": dict(
                    feature=name, standardized_coefficient=float(slope)
                )
                for j, (name, slope) in enumerate(zip(spec.features, slopes[i]))
            },
        )
    return dict(metrics=scores, confusion=confusion, classes=products)


def _error(code, summary):
    return dict(status="error", error_code=code, summary=summary, data={}, files=[])


def run(ctx: ToolContext, params: EarlySubtypeParams) -> dict:
    try:
        if ctx.config.round_to != 10:
            raise ValueError
        if isinstance(params, EarlySubtypeParams):
            params = params.model_dump()
        spec = EarlySubtypeParams.model_validate(params)
        roster = {str(label): label for label in spec.subtypes}
        features, labels, development = _align(ctx, spec)
        if set(labels) - roster.keys():
            raise ValueError
        minimum = (ctx.config.min_cell + 9) // 10 * 10
        dev = features[development], labels[development]
        val = features[~development], labels[~development]
        if any(
            np.count_nonzero(y == label) < minimum
            for _, y in (dev, val)
            for label in roster
        ):
            return _error(
                "method_small_cell",
                "Insufficient support for frozen subtype assignment.",
            )
        if np.isnan(dev[0]).all(axis=0).any():
            raise ValueError
        data = _evaluate(spec, dev, val, roster, minimum, lambda n: _count(n, ctx))
        data["claim_ceiling"] = "analysis_only"
        data["feature_window_end"] = spec.feature_window_end
        data["phenotype_window_start"] = spec.phenotype_window_start
        payload = dict(
            status="ok", summary="Frozen subtypes evaluated.", data=data, files=[]
        )
        if guard_output(payload, ctx)[1] == "passed":
            return payload
        return _error("method_disclosure_failed", "Could not disclose aggregates.")
    except ValidationError:
        return _error("pe_invalid_arguments", "Check the subtype declaration.")
    except _WindowError:
        return _error("method_early_window", "Use verified early feature windows.")
    except Exception:
        return _error("method_subtype_inputs", "Check tables and subject alignment.")


METHODS = [
    dict(
        key="early_subtype_assignment",
        hub_keys=("phenotyping.early_subtype_assignment", "early_subtype_assignment"),
        params_model=EarlySubtypeParams,
        run=run,
        summary="Evaluate assignment to frozen trajectory subtypes from early features on held-out patients.",
    )
]
