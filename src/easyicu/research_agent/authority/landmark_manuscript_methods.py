"""Reader Methods from the typed landmark rule used by the association model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..acquisition.hospital_mortality_followup import HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS
from ..contracts.landmark_spline_validation import LandmarkSplineRuntimeReceipt
from ..planning.sensitivity_authority import PrespecifiedSensitivitySpec
from ..research_context.stay_events import ICU_LENGTH_OF_STAY_CONCEPT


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

    candidates = [
        (index, spec) for index, spec in enumerate(specs)
        if spec.strategy == "landmark" and spec.landmark_hours == executed_hours
        and spec.require_alive_at_landmark and spec.event_time_variable
        and spec.observation_duration_variable
    ]
    if len(candidates) != 1:
        return ()
    index, spec = candidates[0]
    field = f"user_preferences.sensitivity_specs[{index}]"
    observation = spec.observation_duration_variable
    if observation == ICU_LENGTH_OF_STAY_CONCEPT:
        population = "alive and in the ICU"
        follow_up_end = "ICU discharge or death in the ICU"
    elif observation == HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[-1]:
        population = "alive and still under hospital observation"
        follow_up_end = "hospital discharge or in-hospital death"
    else:
        population = "alive and still under observation"
        follow_up_end = "the recorded end of observation"
    return (
        LandmarkMethod(
            f"At the landmark, {executed_hours:g} hours after ICU admission, "
            f"eligibility required patients to be {population}",
            f"{field}.landmark_hours", (executed_hours,),
        ),
        LandmarkMethod(
            "Deaths at or before the landmark and stays whose observation ended before the landmark "
            "were excluded from the landmark cohort",
            field,
        ),
        LandmarkMethod(
            f"Follow-up for eligible stays ran from the landmark through {follow_up_end}",
            f"{field}.observation_duration_variable",
        ),
    )
