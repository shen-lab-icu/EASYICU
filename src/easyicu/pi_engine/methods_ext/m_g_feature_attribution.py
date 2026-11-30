"""Exact aggregate Tree SHAP for a deterministic run-local tree fit."""

import json
from importlib import import_module
from typing import Annotated, Literal
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from pydantic import Field, ValidationError, model_validator

from ..errors import exception_label
from ..guard import _identifier, _time_key, _time_val, guard_output, safe_text
from ..receipts import _ANALYSIS_FILE
from ..tools_methods import _count, _minimum, _token
from ..tools_results import _json_bytes, _open_artifact, _write_artifact
from ..tools_w6_common import Column, Covariates, Spec

TablePath = Annotated[
    str, Field(pattern=r"^tables/[A-Za-z][A-Za-z0-9_-]{0,63}\.parquet$")
]


class AttributionParams(Spec):
    table_path: TablePath
    training_table_path: TablePath
    features: Covariates
    target: Column
    tree: Literal[
        "DecisionTreeRegressor",
        "DecisionTreeClassifier",
        "RandomForestRegressor",
        "RandomForestClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "HistGradientBoostingRegressor",
        "HistGradientBoostingClassifier",
        "XGBRegressor",
        "XGBClassifier",
        "XGBRFRegressor",
        "XGBRFClassifier",
        "LGBMRegressor",
        "LGBMClassifier",
    ]
    max_depth: int = Field(default=3, ge=1, le=10, strict=True)
    iterations: int | None = Field(default=None, ge=1, le=500, strict=True)
    seed: int = Field(default=0, ge=0, le=2**31 - 1, strict=True)

    @model_validator(mode="after")
    def check_roles(self):
        columns = [*self.features, self.target]
        if len(set(columns)) != len(columns) or any(
            _identifier(name)
            or _time_key(name)
            or _time_val(name)
            or not safe_text(name)
            for name in columns
        ):
            raise ValueError("Use distinct, safe feature and target columns.")
        if self.tree.startswith("DecisionTree") and self.iterations is not None:
            raise ValueError("Iterations apply to ensembles.")
        return self


class _SmallCell(ValueError):
    pass


def _matrix(ctx, path, columns):
    with _open_artifact(ctx.workspace, path) as handle:
        frame = pd.read_parquet(handle, columns=columns)
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes):
        raise ValueError("Use numeric feature and target columns.")
    matrix = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(matrix).all():
        raise ValueError("Use finite complete-case matrices.")
    return matrix


def _fit(p, train, minimum):
    name = p.tree
    options = {"random_state": p.seed, "max_depth": p.max_depth}
    if name.startswith("DecisionTree"):
        package = "sklearn.tree"
    else:
        package = "sklearn.ensemble"
        iterations = p.iterations or 10
        if name.startswith("HistGradientBoosting"):
            options.update(max_iter=iterations, early_stopping=False)
        else:
            options["n_estimators"] = iterations
        if name.startswith("XGB"):
            package = "xgboost"
            options.update(n_jobs=1, verbosity=0)
        elif name.startswith("LGBM"):
            package = "lightgbm"
            options.update(n_jobs=1, verbosity=-1)
    y = train[:, -1]
    if name.endswith("Classifier"):
        if not np.isin(y, (0, 1)).all():
            raise ValueError("Use a binary target coded zero and one.")
        positive = np.count_nonzero(y)
        if min(positive, len(y) - positive) < minimum:
            raise _SmallCell
    return getattr(import_module(package), name)(**options).fit(train[:, :-1], y)


def _attribute(model, matrix, minimum):
    from shap import TreeExplainer

    explainer = TreeExplainer(model)
    values = np.asarray(explainer.shap_values(matrix, approximate=False), dtype=float)
    base = np.asarray(explainer.expected_value, dtype=float).ravel()
    prediction = np.asarray(model.predict(matrix), dtype=float)
    if (
        values.shape != matrix.shape
        or base.shape != (1,)
        or prediction.shape != (len(matrix),)
        or not all(np.isfinite(item).all() for item in (values, base, prediction))
    ):
        raise ValueError("The fixed tree must yield finite single-output SHAP values.")
    support = np.count_nonzero(values, axis=0)
    if np.any((support > 0) & (support < minimum)):
        raise _SmallCell
    return float(base[0]), np.abs(values).mean(axis=0).tolist()


def _error(code, summary, exc=None):
    return {
        "status": "error",
        "error_code": code,
        "summary": summary,
        "data": {"error_class": exception_label(exc)} if exc else {},
        "files": [],
    }


def run(ctx, params):
    try:
        p = AttributionParams.model_validate(params)
    except ValidationError:
        return _error("pe_invalid_arguments", "Check the attribution arguments.")
    try:
        if ctx.config.round_to < 10 or ctx.config.round_to % 10:
            raise ValueError("Count rounding must use a positive multiple of ten.")
        with _open_artifact(ctx.workspace, _ANALYSIS_FILE) as handle:
            tables = json.load(handle)["tables"]
        if {p.training_table_path, p.table_path} - tables.keys():
            raise ValueError("Select builds from this run.")
        train = _matrix(ctx, p.training_table_path, [*p.features, p.target])
        matrix = _matrix(ctx, p.table_path, p.features)
        minimum = _minimum(ctx)
        n = _count(len(matrix), ctx)
        if len(train) < minimum or not isinstance(n, int) or n < minimum:
            raise _SmallCell
        with catch_warnings():
            simplefilter("ignore")
            base, importance = _attribute(_fit(p, train, minimum), matrix, minimum)
        path = f"results/feature_attribution_{_token(16)}.json"
        data = {
            "method": "exact_tree_shap",
            "model_kind": p.tree,
            "n": n,
            "base_value": base,
            "attribution": {
                f"feature_{i}": {"feature": name, "mean_abs_shap": value}
                for i, (name, value) in enumerate(
                    zip(p.features, importance, strict=True), 1
                )
            },
        }
        payload = dict(status="ok", summary="Exact Tree SHAP.", data=data, files=[path])
        output, decision = guard_output(payload, ctx)
        if decision != "passed":
            return _error("method_failed", "Attribution failed its disclosure check.")
        _write_artifact(ctx.workspace, path, _json_bytes(output["data"]))
        return output
    except _SmallCell:
        return _error("method_small_cell", "Insufficient disclosure support.")
    except ImportError as exc:
        return _error("method_unavailable", "Tree packages unavailable.", exc)
    except Exception as exc:
        return _error("method_failed", "Check the run builds and tree inputs.", exc)


METHODS = [
    dict(
        key="feature_attribution",
        hub_keys=("prediction.feature_attribution",),
        params_model=AttributionParams,
        run=run,
        summary="Aggregate exact Tree SHAP for a fixed run-local tree fit.",
    )
]
