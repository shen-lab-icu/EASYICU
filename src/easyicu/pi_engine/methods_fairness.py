"""Prespecified subgroup performance and internal prediction recalibration."""

from itertools import product

import numpy as np
import pandas as pd
from pydantic import GetPydanticSchema, WithJsonSchema

from easyicu.research_agent.contracts.prediction_subgroup import PredictionSubgroupAxis
from easyicu.research_agent.methods import prediction_validation as pv

from .tools_w6_common import rounded


def _compact(core, handler):
    schema = handler.resolve_ref_schema(handler(core))
    for field in schema["properties"].values():
        if "const" in field:
            del field["default"], field["type"]
    return schema


Axis = PredictionSubgroupAxis
VALIDATION = GetPydanticSchema(get_pydantic_json_schema=_compact)
SUBGROUPS = WithJsonSchema(
    {
        "type": ["array", "null"],
        "items": {"type": "object", "required": ["column", "levels"]},
    }
)


def _key(value):
    return isinstance(value, (bool, np.bool_)), None if pd.isna(value) else value


def check_prediction(axes, spec):
    roles = {v for k, v in spec.model_dump().items() if k.endswith("_column")}
    columns = {axis.column for axis in axes}
    if not 1 <= len(axes) <= 4 or len(columns) != len(axes) or columns & roles:
        raise ValueError("invalid subgroup axes")
    if np.prod([len(axis.levels) for axis in axes]) > 200:
        raise ValueError("too many subgroup intersections")
    if any(len(set(map(_key, a.levels))) != len(a.levels) for a in axes):
        raise ValueError("duplicate subgroup level")


def _supported(rows, spec, ctx):
    counts = rows.groupby(spec.outcome_column)[spec.subject_id_column].nunique()
    return len(counts) == 2 and counts.min() >= ctx.config.min_cell


def subgroup_performance(rows, axes, spec, metrics, ctx):
    partitions, labels = {}, {}
    for i, axis in enumerate(axes, 1):
        roster = {_key(v): j for j, v in enumerate(axis.levels, 1)}
        column = rows[axis.column]
        if column.dtype.kind in "Mm":
            raise ValueError("subgroup column must contain categories")
        codes = column.astype(object).map(lambda value: roster[_key(value)])
        partitions[f"axis_{i}"] = [codes.eq(j) for j in roster.values()]
        labels[f"axis_{i}"] = [
            (v is not None, isinstance(v, str), isinstance(v, bool), v)
            for v in axis.levels
        ]
    if len(axes) > 1:
        grid = [np.logical_and.reduce(masks) for masks in product(*partitions.values())]
        partitions = {"intersection": grid, **partitions}
        axis_order = sorted(range(len(axes)), key=lambda i: axes[i].column)
        labels["intersection"] = [
            tuple(levels[i] for i in axis_order) for levels in product(*labels.values())
        ]
    output, hide_margins = {}, False
    for name, masks in partitions.items():
        cells = [rows.loc[mask] for mask in masks]
        shown = [not hide_margins and _supported(cell, spec, ctx) for cell in cells]
        hidden_n = shown.count(False)
        populated_n = sum(not cell.empty for cell in cells)
        if any(shown) and (hidden_n == 1 or populated_n - sum(shown) == 1):
            complement = min(
                (i for i, show in enumerate(shown) if show),
                key=lambda i: (len(cells[i]), labels[name][i]),
            )
            shown[complement] = False
        partition = output[name] = {}
        for i, (cell, show) in enumerate(zip(cells, shown), 1):
            fit = pv.evaluate_binary_predictions(cell, spec).summary if show else None
            row = {key: getattr(fit, key, None) for key in metrics}
            row.update(rounded(ctx, n=len(cell) if show else 0))
            partition[f"level_{i}"] = row
        hide_margins |= name == "intersection" and not all(shown)
    return output


def extend_prediction(data, rows, options, ctx):
    spec = options.validation
    split = rows[spec.split_column].map(lambda v: str(v).strip())
    rows, metrics = rows.loc[split.eq(spec.evaluation_split)], data["performance"]
    if axes := options.subgroups:
        data["subgroups"] = subgroup_performance(rows, axes, spec, metrics, ctx)
    if method := options.recalibration:
        if not _supported(rows, spec, ctx):
            raise ValueError("insufficient recalibration support")
        outcomes = rows[spec.outcome_column].to_numpy(int)
        probabilities = rows[spec.probability_column].to_numpy(float)
        epsilon = spec.calibration_logit_epsilon
        result = pv._recalibration(outcomes, probabilities, method, epsilon=epsilon)
        if updated := result.get("metrics"):
            updated["calibration_intercept"] = updated["calibration_joint_intercept"]
            result["metrics"] = {key: updated[key] for key in metrics}
        data["recalibration"] = result
