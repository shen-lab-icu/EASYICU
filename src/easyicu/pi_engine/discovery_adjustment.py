"""Frozen adjustment authority over builder column metadata."""

from collections.abc import Mapping
from typing import Literal

from pydantic import model_serializer

from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL

from .tools_data import ConceptColumn, _output_names


class AdjustmentColumn(ConceptColumn):
    adjustment: Literal["required", "optional"] | None = None

    @model_serializer(mode="wrap")
    def _serialize_column(self, handler):
        result = super()._serialize_column(handler)
        if self.adjustment is None:
            result.pop("adjustment", None)
        return result


def roster(spec):
    if not any(column.adjustment for column in spec.covariates):
        return {}
    columns = spec.table().concepts
    return {
        name: column
        for name, column in zip(_output_names(columns), columns, strict=True)
        if isinstance(column, AdjustmentColumn) and column.adjustment is not None
    }


def check(spec, terms, model, columns, *, origin=None):
    if not isinstance(model, Mapping) or not isinstance(columns, Mapping):
        return "metadata_missing"
    baseline = (spec.index_time.landmark_hours if spec.index_time else None) or 0
    if origin is not None and (
        origin != baseline
        or model.get("risk_set") not in (None, "landmark" if origin else "admission")
        or model.get("landmark_hours") not in (None, origin or None)
    ):
        return "risk_set_mismatch"
    used = dict.fromkeys(terms)
    for role in ("covariates", "baseline", "confounder_history"):
        names = model.get(role) or ()
        if not isinstance(names, (list, tuple)) or any(
            type(name) is not str for name in names
        ):
            return "invalid_terms"
        if len(set(names)) != len(names):
            return "invalid_terms"
        for name in names:
            if spec.exposure is not None and name == spec.exposure.key:
                continue
            if name not in terms:
                return "undeclared"
            used[name] = True
    if any(
        column.adjustment == "required" and not used[name]
        for name, column in terms.items()
    ):
        return "required_missing"
    for name, column in terms.items():
        if not used[name]:
            continue
        observed = columns.get(name)
        if not isinstance(observed, Mapping) or "window" not in observed:
            return "measurement_missing"
        window = observed["window"]
        bound = column.window
        if (
            bound is None
            and window is None
            and column.key in CONCEPT_GROUPS_INTERNAL["demographics"]
        ):
            continue
        if not isinstance(window, Mapping) or bound is None:
            return "window_unverified"
        start, end = window.get("start_hours"), window.get("end_hours")
        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or not start < end
        ):
            return "window_unverified"
        if end > baseline:
            return "post_baseline"
        if not bound.start_hours <= start < end <= bound.end_hours:
            return "outside_window"
    return None
