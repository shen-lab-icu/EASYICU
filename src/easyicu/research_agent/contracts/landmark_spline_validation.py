"""Typed result receipt for the deterministic landmark-spline owner."""

from __future__ import annotations

import logging
import math
from typing import Any, Literal, Mapping

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from ..acquisition.hospital_mortality_followup import HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS
from ..research_context.stay_events import ICU_LENGTH_OF_STAY_CONCEPT

logger = logging.getLogger(__name__)

LandmarkObservationClock = Literal["icu", "hospital", "recorded"]


class LandmarkEligibilityPredicate(BaseModel):
    """The observation clock actually used for alive-and-observed eligibility."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observation_clock: LandmarkObservationClock
    observation_unit: Literal["hours", "days"]

    @classmethod
    def from_observation_column(cls, column: str, unit: Literal["hours", "days"]):
        clock = {
            ICU_LENGTH_OF_STAY_CONCEPT: "icu",
            HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[-1]: "hospital",
        }.get(column, "recorded")
        return cls(observation_clock=clock, observation_unit=unit)


def landmark_observation_label(clock: LandmarkObservationClock) -> str:
    return {"icu": "ICU observation", "hospital": "hospital observation", "recorded": "observation"}[clock]


def landmark_eligibility_text(hours: float, clock: LandmarkObservationClock) -> str:
    alive_and_observed = {
        "icu": "alive and in the ICU",
        "hospital": "alive and still under hospital observation",
        "recorded": "alive and still under observation",
    }[clock]
    return f"At the landmark, {hours:g} hours after ICU admission, eligibility required patients to be {alive_and_observed}"


def landmark_sensitivity_table_row(row: Mapping[str, Any], clock: LandmarkObservationClock, hours: float):
    result = dict(row)
    for key in ("observation_shorter_than_landmark_n", "icu_observation_shorter_than_landmark_n"):
        if key in result:
            observation = landmark_observation_label(clock)
            label = f"{observation[0].upper()}{observation[1:]} shorter than the {hours:g} h landmark"
            result[label] = result.pop(key)
    return result


class LandmarkEligibilityExclusions(BaseModel):
    """Overlapping failures of the two landmark criteria on the source rows."""

    model_config = ConfigDict(extra="forbid")

    source_n: int = Field(gt=0)
    early_deaths_n: int = Field(ge=0)
    short_observation_n: int = Field(ge=0)
    overlap_n: int = Field(ge=0)

    @model_validator(mode="after")
    def _coherent_counts(self):
        if self.overlap_n > min(self.early_deaths_n, self.short_observation_n):
            raise ValueError("landmark exclusion overlap exceeds a component")
        if self.early_deaths_n + self.short_observation_n - self.overlap_n > self.source_n:
            raise ValueError("landmark exclusions exceed their source denominator")
        return self


class LandmarkSplineFunctionalFormReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison: Literal["restricted_cubic_spline_vs_linear"]
    likelihood_ratio_statistic: float = Field(ge=0)
    degrees_of_freedom: int = Field(ge=1)
    p_value: float = Field(ge=0, le=1)
    linear_aic: float
    spline_aic: float
    linear_bic: float
    spline_bic: float

    @model_validator(mode="after")
    def _finite_statistics(self) -> "LandmarkSplineFunctionalFormReceipt":
        values = (
            self.likelihood_ratio_statistic,
            self.p_value,
            self.linear_aic,
            self.spline_aic,
            self.linear_bic,
            self.spline_bic,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("landmark spline diagnostics must be finite")
        return self


class LandmarkSplinePopulationFlowRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Literal[
        "source_cohort",
        "alive_and_under_observation_at_landmark",
        "valid_exposure_primary_population",
        "complete_case_model_population",
    ]
    n: int = Field(ge=0)
    excluded_from_previous: int = Field(ge=0)
    population_rule: str = Field(min_length=1)


class LandmarkSplineRobustFunctionalFormReceipt(BaseModel):
    """Version-four comparison: preserve target and covariance-test identity."""

    model_config = ConfigDict(extra="forbid")

    comparison: Literal["restricted_cubic_spline_vs_linear"]
    method: Literal["cluster_robust_nested_wald_chi2"]
    target_column: str = Field(min_length=1)
    information_criteria_basis: Literal[
        "working_independence_loglikelihood_descriptive_only"
    ]
    statistic: float = Field(ge=0, allow_inf_nan=False)
    degrees_of_freedom: int = Field(ge=1)
    p_value: float = Field(ge=0, le=1, allow_inf_nan=False)
    linear_aic: float = Field(allow_inf_nan=False)
    spline_aic: float = Field(allow_inf_nan=False)
    linear_bic: float = Field(allow_inf_nan=False)
    spline_bic: float = Field(allow_inf_nan=False)


class LandmarkSplineAbsoluteRiskReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal[
        "marginal_standardization_over_primary_complete_case_covariates"
    ]
    interval: Literal[
        "delta_method_logit_scale_95_percent_confidence_interval"
    ]
    grid_rows: int = Field(ge=5)


class LandmarkSplineVariableOpportunityReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    population_rule: Literal[
        "all_rows_with_observed_exposure_and_complete_model_terms"
    ]
    interpretation: Literal[
        "secondary_variable_opportunity_association_not_landmark_equivalent"
    ]
    exposure_increment: float = Field(gt=0)
    adjusted_odds_ratio: float = Field(gt=0)
    ci_low: float = Field(gt=0)
    ci_high: float = Field(gt=0)
    n: int = Field(ge=30)
    events: int = Field(ge=1)
    early_event_at_or_before_landmark_n: int = Field(ge=0)
    observation_shorter_than_landmark_n: int = Field(
        ge=0,
        validation_alias=AliasChoices(
            "observation_shorter_than_landmark_n", "icu_observation_shorter_than_landmark_n",
        ),
    )

    @model_validator(mode="after")
    def _coherent_interval(self) -> "LandmarkSplineVariableOpportunityReceipt":
        if not self.ci_low <= self.adjusted_odds_ratio <= self.ci_high:
            raise ValueError("variable-opportunity interval does not contain estimate")
        if self.events >= self.n:
            raise ValueError("variable-opportunity population lacks non-events")
        return self


class LandmarkSplineRuntimeReceipt(BaseModel):
    """Evidence that the signed host owner fitted the declared landmark model."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[
        "easyicu.landmark_spline_runtime_receipt/1",
        "easyicu.landmark_spline_runtime_receipt/2",
        "easyicu.landmark_spline_runtime_receipt/3",
        "easyicu.landmark_spline_runtime_receipt/4",
    ]
    protocol_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    landmark_hours: int = Field(gt=0)
    eligibility_predicate: LandmarkEligibilityPredicate | None = None
    eligibility_exclusions: LandmarkEligibilityExclusions | None = None
    population_rule: str = Field(min_length=1)
    spline_knot_quantiles: tuple[float, float, float]
    observed_knots: tuple[float, float, float]
    # Required even for an explicitly unadjusted model; omission is not [].
    adjustment_columns: tuple[str, ...]
    primary_population_n: int = Field(ge=30)
    complete_case_n: int = Field(ge=30)
    events: int = Field(ge=1)
    functional_form_comparison: (
        LandmarkSplineFunctionalFormReceipt | LandmarkSplineRobustFunctionalFormReceipt
    )
    population_flow: tuple[LandmarkSplinePopulationFlowRow, ...] | None = None
    adjusted_absolute_risk: LandmarkSplineAbsoluteRiskReceipt | None = None
    variable_opportunity_sensitivity: (
        LandmarkSplineVariableOpportunityReceipt | None
    ) = None
    variance_estimator: Literal["cluster_robust"] | None = None
    cluster_unit: Literal["patient"] | None = None
    cluster_group_source: str | None = None
    cluster_group_derivation: Literal[
        "identity", "prefix_before_delimiter"
    ] | None = None
    cluster_group_delimiter: str | None = None
    cluster_count: int | None = Field(default=None, ge=2)
    interpretation: Literal["descriptive_prognostic_association_not_causal"]

    @model_validator(mode="after")
    def _coherent_population_and_knots(self) -> "LandmarkSplineRuntimeReceipt":
        robust_comparison = isinstance(
            self.functional_form_comparison, LandmarkSplineRobustFunctionalFormReceipt
        )
        if self.schema_version.endswith("/4") != robust_comparison:
            raise ValueError("landmark receipt version and functional-form test disagree")
        if self.complete_case_n > self.primary_population_n:
            raise ValueError("complete-case population exceeds landmark population")
        if self.events >= self.complete_case_n:
            raise ValueError("landmark outcome must contain events and non-events")
        if len(set(self.adjustment_columns)) != len(self.adjustment_columns):
            raise ValueError("landmark adjustment columns must be unique")
        if not all(math.isfinite(value) for value in self.observed_knots):
            raise ValueError("observed landmark knots must be finite")
        if not (
            0
            < self.spline_knot_quantiles[0]
            < self.spline_knot_quantiles[1]
            < self.spline_knot_quantiles[2]
            < 1
        ):
            raise ValueError("landmark knot quantiles must be ordered inside (0, 1)")
        if not (
            self.observed_knots[0] < self.observed_knots[1] < self.observed_knots[2]
        ):
            raise ValueError("observed landmark knots must be strictly increasing")
        if self.schema_version.endswith("/1"):
            if (
                self.population_flow is not None
                or self.adjusted_absolute_risk is not None
                or self.variable_opportunity_sensitivity is not None
            ):
                raise ValueError("landmark receipt v1 cannot carry v2 reporting fields")
        else:
            if self.population_flow is None or self.adjusted_absolute_risk is None:
                raise ValueError(
                    "landmark receipt v2 requires population flow and adjusted risk"
                )
            counts = [row.n for row in self.population_flow]
            if len(counts) != 4 or any(
                later > earlier for earlier, later in zip(counts, counts[1:])
            ):
                raise ValueError("landmark population flow must be four nested stages")
            if counts[-2] != self.primary_population_n or counts[-1] != self.complete_case_n:
                raise ValueError("landmark population flow disagrees with model receipt")
            if (exclusions := self.eligibility_exclusions) is not None and (
                exclusions.source_n != counts[0]
                or exclusions.early_deaths_n + exclusions.short_observation_n - exclusions.overlap_n
                > counts[0] - counts[1]
            ):
                raise ValueError("landmark exclusions disagree with the eligibility flow")
        cluster_fields = (
            self.variance_estimator,
            self.cluster_unit,
            self.cluster_group_source,
            self.cluster_group_derivation,
            self.cluster_count,
        )
        if self.schema_version.endswith(("/3", "/4")):
            if any(value is None for value in cluster_fields):
                raise ValueError(
                    "landmark receipt v3/v4 requires cluster-robust execution evidence"
                )
            if (
                self.cluster_group_derivation == "identity"
                and self.cluster_group_delimiter is not None
            ):
                raise ValueError("identity cluster grouping cannot declare a delimiter")
            if (
                self.cluster_group_derivation == "prefix_before_delimiter"
                and not self.cluster_group_delimiter
            ):
                raise ValueError("prefix cluster grouping requires a delimiter")
        elif any(value is not None for value in (*cluster_fields, self.cluster_group_delimiter)):
            raise ValueError("landmark receipt v1/v2 cannot claim clustered covariance")
        return self


def landmark_spline_runtime_receipt_valid(summary: Any) -> bool:
    if not isinstance(summary, Mapping) or summary.get("status") != "ok":
        return False
    try:
        LandmarkSplineRuntimeReceipt.model_validate(
            summary.get("scientific_runtime_receipt")
        )
    except Exception as exc:
        logger.debug(
            "landmark_spline_runtime_receipt_valid closed: error_type=%s",
            type(exc).__name__,
        )
        return False
    return True


__all__ = [
    "LandmarkSplineFunctionalFormReceipt",
    "LandmarkSplineRobustFunctionalFormReceipt",
    "LandmarkSplineRuntimeReceipt",
    "landmark_spline_runtime_receipt_valid",
]
