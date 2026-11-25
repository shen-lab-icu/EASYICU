"""Apply PI ascertainment modes to producer-owned KDIGO component evidence."""

from itertools import product
from typing import Literal

import pandas as pd

from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES
from easyicu.scores.aki_profiles import _rolling_stage_max, load_aki_profile_registry

MissingComponents = Literal["available_criteria", "all_required", "coalesced"]
_COMPONENTS = ("creatinine", "urine", "rrt")
_STATUS = [f"{component}_evidence_status" for component in _COMPONENTS]
_STAGES = ["aki_stage_creat_reference", "aki_stage_uo_reference", "aki_stage_rrt_reference"]
AKI_REFERENCE_VALUES = frozenset({
    "kdigo_aki", "aki_reference", "aki_stage_reference", "aki_severe_reference",
    "aki_stage_reference_smoothed_6h", *_STAGES,
})
_MODES = {
    "available_criteria": (
        "Maximum of observed component stages at evaluation. Zero requires observed negative evidence. "
        "Combination counts show which criteria were observed at least once per stay within the requested window."
    ),
    "all_required": "Maximum of observed component stages only when all components were observed at evaluation.",
    "coalesced": "Legacy kernel reference output with unobserved components coalesced to zero in the point stage.",
}


def is_aki(key: str) -> bool:
    producer = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(key, key)
    return producer.startswith("kdigo_") or key == "aki" or key.startswith("aki_")


def aki_definition(mode, key):
    registry = load_aki_profile_registry()
    name = registry["default_profile"]
    profile = registry["profiles"][name]
    definition = {
        "profile": name, "baseline": profile["baseline_semantics"], "rrt_scope": profile["rrt_semantics"],
        "missing_components": {"mode": mode, "rule": _MODES[mode]},
    }
    if key in _STAGES and mode != "coalesced":
        definition["missing_components"]["rule"] += " This column reports only its named component stage."
    if key == "aki_stage_reference_smoothed_6h":
        definition["smoothing"] = profile["postprocessing"]
    return definition


def apply_aki_mode(frame, key, id_col, time_col, mode):
    if mode == "coalesced":
        return frame[key], None
    if not frame.empty and not set(_STATUS) <= set(frame):
        raise ValueError("The KDIGO producer omitted required component evidence statuses.")
    statuses = frame.reindex(columns=_STATUS)
    observed = statuses.isin(("positive", "negative"))
    components = frame.reindex(columns=_STAGES).apply(pd.to_numeric).set_axis(_STATUS, axis=1)
    # The quality status can carry positive RRT forward from initiation, while
    # the legacy reference component records it at exact event times only.
    components[_STATUS[2]] = 3
    stages = components.where(statuses.eq("positive")).mask(statuses.eq("negative"), 0)
    if (statuses.eq("positive") & ~stages.isin((1, 2, 3))).any().any():
        raise ValueError("KDIGO positive component evidence has no valid stage.")
    stage = stages.max(axis=1).astype("Int64")
    if mode == "all_required":
        stage = stage.where(observed.all(axis=1))
    if key in _STAGES:
        component = stages[_STATUS[_STAGES.index(key)]].astype("Int64")
        return component.where(observed.all(axis=1)) if mode == "all_required" else component, observed
    if key == "aki_stage_reference_smoothed_6h" and not frame.empty:
        smoothed = _rolling_stage_max(frame.assign(pi_stage=stage + 1), id_col, time_col,
                                      stage_col="pi_stage", hours=6.0, time_unit="hours")
        stage = (smoothed - 1).where(stage.notna())
    if key in ("aki_reference", "aki_severe_reference"):
        stage = stage.ge(1 if key == "aki_reference" else 2)
    return stage, observed


def criterion_combinations(observed, stays, count):
    per_stay = observed.groupby(level=0).any().reindex(stays, fill_value=False)
    return [
        {"label": " + ".join(c for c, known in zip(_COMPONENTS, mask) if known) or "none",
         "n": count(int(per_stay.eq(mask).all(axis=1).sum()))}
        for mask in product((False, True), repeat=len(_COMPONENTS))
    ]
