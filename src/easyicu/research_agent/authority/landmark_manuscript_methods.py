"""Reader Methods from the typed landmark rule used by the association model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..contracts.landmark_spline_validation import (
    LandmarkEligibilityPredicate, LandmarkObservationClock, LandmarkSplineRuntimeReceipt,
    landmark_eligibility_text,
)
from ..planning.sensitivity_authority import PrespecifiedSensitivitySpec


@dataclass(frozen=True)
class LandmarkMethod:
    text: str
    field: str
    typed_values: tuple[float, ...] = ()


def read_landmark_spline_receipt(summary: Mapping[str, Any]) -> LandmarkSplineRuntimeReceipt | None:
    receipt = summary.get("scientific_runtime_receipt")
    if (
        summary.get("status") == "ok" and isinstance(receipt, Mapping)
        and str(receipt.get("schema_version", "")).startswith("easyicu.landmark_spline_runtime_receipt/")
    ):
        return LandmarkSplineRuntimeReceipt.model_validate(receipt)
    return None


def landmark_methods(
    specs: Sequence[PrespecifiedSensitivitySpec], executed_hours: float,
) -> tuple[LandmarkMethod, ...]:
    """Project only a unique, operationalized rule matching the executed landmark."""

    matched = legacy_landmark_predicate(specs, executed_hours)
    if matched is None:
        return ()
    index, predicate = matched
    return executed_landmark_methods(
        executed_hours, predicate.observation_clock, f"user_preferences.sensitivity_specs[{index}]",
    )


def legacy_landmark_predicate(
    specs: Sequence[PrespecifiedSensitivitySpec], executed_hours: float,
) -> tuple[int, LandmarkEligibilityPredicate] | None:
    """Recover the executed clock for receipts that recorded only the hour."""

    candidates = [
        (index, spec) for index, spec in enumerate(specs)
        if spec.strategy == "landmark" and spec.landmark_hours == executed_hours
        and spec.require_alive_at_landmark and spec.event_time_variable
        and spec.observation_duration_variable and spec.observation_duration_unit
    ]
    if len(candidates) != 1:
        return None
    index, spec = candidates[0]
    return index, LandmarkEligibilityPredicate.from_observation_column(
        spec.observation_duration_variable, spec.observation_duration_unit,
    )


def executed_landmark_methods(
    hours: float, clock: LandmarkObservationClock, field: str,
    *, clock_field: str = "observation_duration_variable",
) -> tuple[LandmarkMethod, ...]:
    follow_up_end = {
        "icu": "ICU discharge or death in the ICU",
        "hospital": "hospital discharge or in-hospital death",
        "recorded": "the recorded end of observation",
    }[clock]
    return (
        LandmarkMethod(
            landmark_eligibility_text(hours, clock),
            f"{field}.landmark_hours", (hours,),
        ),
        LandmarkMethod(
            "Deaths at or before the landmark, stays whose observation ended before the landmark, "
            "and stays with missing observation duration were excluded from the landmark cohort",
            field,
        ),
        LandmarkMethod(
            f"Follow-up for eligible stays ran from the landmark through {follow_up_end}",
            f"{field}.{clock_field}",
        ),
    )
