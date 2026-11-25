"""Digest-bound current-run scientific authority for caller-reviewed cases.

The shared engine does not know E1, E2, H1 or H2.  It knows execution shapes:
one composed grid of already-supported adjusted-association fits, one frozen
landmark spline association, one fixed-landmark survival suite, and one
source-feasibility result that must fail closed without estimating an effect.
A benchmark-local compiler chooses the columns and scientific constants, seals
them, and passes the immutable value object here. Plan validation and
deterministic executors then consume the same object, so signed rules cannot
stop at prompt prose.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Annotated, Any, Dict, Literal, Mapping, Tuple, Union

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .landmark_continuous_survival_runtime import (
    LandmarkContinuousSurvivalRuntimeAuthority,
)
from .rmst_runtime import RmstRuntimeAuthority
from .baseline_association_runtime import BaselineAssociationRuntimeAuthority
from .case_duration_landmark import CaseDurationLandmarkAuthority
from .target_trial_runtime import TargetTrialRuntimeAuthority
from .time_varying_runtime import TimeVaryingRuntimeAuthority

from ..contracts.association_execution import (
    ASSOCIATION_BINARY_SENSITIVITY_CAPABILITY_ID,
    association_execution_verdict,
    landmark_categorical_association_execution_verdict,
    primary_binary_effect_measure,
    sole_primary_model_requirement,
)
from ..contracts.capability_ids import (
    LANDMARK_CATEGORICAL_ASSOCIATION_CAPABILITY_ID,
    LANDMARK_SPLINE_ASSOCIATION_CAPABILITY_ID,
)
from ..contracts.cohort_product_keys import sole_typed_cohort_input
from ..contracts.figure_plan import (
    CANONICAL_MEASUREMENT_PROCESS_PRODUCT_IDS,
    DeterministicFigurePanelTemplate,
    landmark_association_composite_panels,
    typed_measurement_process_products,
)
from ..contracts.dependence import PlannedDependenceRequirement
from ..contracts.runtime_dependence import RuntimeDependenceContract
from ..contracts.model_terms import AdjustmentProposal, ModelTermSpec, PlannedModelRequirement
from ..contracts.functional_form import (
    FunctionalFormSpec, RCS_LINEAR_SENSITIVITY_METHODS, functional_form_products,
)
from ..contracts.runtime_outcomes import RuntimeOutcomeContract
from ..contracts.sealed_suite_robustness import (
    PREVALENCE_SENSITIVITY_RULE,
    prevalence_sensitivity_cutoffs_hours,
)
from ..methods.time_varying_cox import DEFAULT_TIME_VARYING_VARIANCE, TimeVaryingVarianceEstimator
from ..schema import (
    AnalysisPlan,
    AnalysisStep,
    ArtifactConsumptionContract,
    EndpointSpec,
)


class CurrentCaseScientificAuthorityError(ValueError):
    """The plan drifted from a caller-reviewed current-run contract."""

    def __init__(
        self, message: str, *, reason_code: Literal[
            "landmark_spline_binary_sensitivity_unsupported",
            "landmark_spline_risk_ratio_unsupported",
            "association_model_grid_risk_ratio_unsupported",
        ] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


def _normalise(value: Any) -> str:
    return "_".join(
        part
        for part in "".join(
            char.lower() if char.isalnum() else " " for char in str(value or "")
        ).split()
        if part
    )


class _AuthorityBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @property
    def plan_rule_ref(self) -> str:
        return f"scientific_runtime_contract:{self.execution_contract_sha256}"

    def _verify_digest(self) -> None:
        body = self.model_dump(mode="json", exclude={"execution_contract_sha256"})
        observed = hashlib.sha256(_canonical_bytes(body)).hexdigest()
        if (
            observed != self.execution_contract_sha256
            and body.get("authority_kind") == "landmark_spline_association"
            and body.get("schema_version")
            == "easyicu.landmark_spline_runtime_authority/1"
            and body.get("adjusted_absolute_risk_product") is None
            and body.get("population_flow_product") is None
            and body.get("variable_opportunity_sensitivity_product") is None
        ):
            legacy = dict(body)
            legacy.pop("adjusted_absolute_risk_product", None)
            legacy.pop("population_flow_product", None)
            legacy.pop("variable_opportunity_sensitivity_product", None)
            legacy.pop("dependence", None)
            legacy.pop("plan_bound_adjustment_roster", None)
            observed = hashlib.sha256(_canonical_bytes(legacy)).hexdigest()
        if (
            observed != self.execution_contract_sha256
            and body.get("authority_kind") == "landmark_spline_association"
            and body.get("schema_version")
            == "easyicu.landmark_spline_runtime_authority/2"
            and body.get("dependence") is None
        ):
            legacy = dict(body)
            legacy.pop("dependence", None)
            legacy.pop("plan_bound_adjustment_roster", None)
            observed = hashlib.sha256(_canonical_bytes(legacy)).hexdigest()
        if (
            observed != self.execution_contract_sha256
            and body.get("authority_kind") == "landmark_survival_suite"
            and body.get("time_varying_effect_method") is None
            and body.get("time_varying_interval_cutpoints_days") == []
            and body.get("time_varying_cox_product") is None
        ):
            legacy = dict(body)
            legacy.pop("time_varying_effect_method", None)
            legacy.pop("time_varying_interval_cutpoints_days", None)
            legacy.pop("time_varying_cox_product", None)
            observed = hashlib.sha256(_canonical_bytes(legacy)).hexdigest()
        if (
            observed != self.execution_contract_sha256
            and body.get("authority_kind") == "landmark_categorical_association"
            and body.get("schema_version")
            == "easyicu.landmark_categorical_association_runtime_authority/1"
            and body.get("association_model_grid") is None
        ):
            legacy = dict(body)
            legacy.pop("association_model_grid", None)
            legacy.pop("plan_bound_adjustment_roster", None)
            observed = hashlib.sha256(_canonical_bytes(legacy)).hexdigest()
        if (
            observed != self.execution_contract_sha256
            and (
                (
                    body.get("authority_kind") == "landmark_categorical_association"
                    and body.get("schema_version")
                    in {
                        "easyicu.landmark_categorical_association_runtime_authority/1",
                        "easyicu.landmark_categorical_association_runtime_authority/2",
                    }
                )
                or (
                    body.get("authority_kind") == "landmark_spline_association"
                    and body.get("schema_version")
                    in {
                        "easyicu.landmark_spline_runtime_authority/1",
                        "easyicu.landmark_spline_runtime_authority/2",
                        "easyicu.landmark_spline_runtime_authority/3",
                        "easyicu.landmark_spline_runtime_authority/4",
                    }
                )
            )
            and body.get("plan_bound_adjustment_roster") is None
        ):
            # Contracts signed before the plan-bound roster field existed keep
            # their digests with the absent field.
            legacy = dict(body)
            legacy.pop("plan_bound_adjustment_roster", None)
            observed = hashlib.sha256(_canonical_bytes(legacy)).hexdigest()
        if observed != self.execution_contract_sha256:
            raise ValueError(
                "current-run scientific execution-contract digest mismatch"
            )

    def _require_rule_ref(self, step: AnalysisStep) -> None:
        if self.plan_rule_ref not in set(step.icu_rule_refs):
            raise CurrentCaseScientificAuthorityError(
                "governed plan step lacks the signed scientific runtime digest"
            )


class AssociationModelGridLandmarkFilter(BaseModel):
    """Retain rows alive and, when declared, observed at one landmark."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    filter_kind: Literal["alive_at_landmark"]
    outcome_column: str = Field(min_length=1)
    event_time_column: str = Field(min_length=1)
    landmark_hours: float = Field(gt=0)
    exclude_negative_event_times: Literal[True]
    observation_duration_column: str | None = Field(default=None, min_length=1)
    observation_duration_unit: Literal["hours", "days"] | None = None

    @model_validator(mode="after")
    def _closed_observation_duration(self) -> "AssociationModelGridLandmarkFilter":
        supplied = (
            self.observation_duration_column is not None,
            self.observation_duration_unit is not None,
        )
        if supplied[0] != supplied[1]:
            raise ValueError(
                "landmark observation duration column and unit must be declared together"
            )
        return self


class AssociationModelGridLevelFilter(BaseModel):
    """Retain declared levels of one categorical/binary source column."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    filter_kind: Literal["level_in"]
    column: str = Field(min_length=1)
    declared_levels: Tuple[str, ...] = Field(min_length=2)
    retained_levels: Tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _closed_levels(self) -> "AssociationModelGridLevelFilter":
        if len(self.declared_levels) != len(set(self.declared_levels)):
            raise ValueError("model-grid declared filter levels must be unique")
        if len(self.retained_levels) != len(set(self.retained_levels)):
            raise ValueError("model-grid retained filter levels must be unique")
        if not set(self.retained_levels).issubset(self.declared_levels):
            raise ValueError("model-grid retained levels must be declared levels")
        return self


AssociationModelGridFilter = Annotated[
    Union[
        AssociationModelGridLandmarkFilter,
        AssociationModelGridLevelFilter,
    ],
    Field(discriminator="filter_kind"),
]


class AssociationModelGridNonlinearTerm(BaseModel):
    """One stable host-generated basis replacing a declared linear covariate."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_column: str = Field(min_length=1)
    basis: Literal["natural_cubic_spline"]
    degrees_of_freedom: int = Field(ge=3, le=8)
    center_before_basis: Literal[True]


ModelGridMetadataValue = Union[str, float, int, bool, None]


class AssociationModelGridVariant(BaseModel):
    """One prespecified eligibility/model-form variant in a composed grid."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    analysis_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    exposure_column: str | None = Field(default=None, min_length=1)
    filters: Tuple[AssociationModelGridFilter, ...] = ()
    nonlinear_terms: Tuple[AssociationModelGridNonlinearTerm, ...] = ()
    metadata: Dict[str, ModelGridMetadataValue]

    @model_validator(mode="after")
    def _unique_owned_coordinates(self) -> "AssociationModelGridVariant":
        level_columns = [
            item.column
            for item in self.filters
            if isinstance(item, AssociationModelGridLevelFilter)
        ]
        if len(level_columns) != len(set(level_columns)):
            raise ValueError("model-grid level filters must target unique columns")
        landmarks = [
            item
            for item in self.filters
            if isinstance(item, AssociationModelGridLandmarkFilter)
        ]
        if len(landmarks) > 1:
            raise ValueError("one model-grid variant may declare at most one landmark")
        nonlinear_sources = [item.source_column for item in self.nonlinear_terms]
        if len(nonlinear_sources) != len(set(nonlinear_sources)):
            raise ValueError("model-grid nonlinear sources must be unique")
        return self


class AssociationModelGridRuntimeAuthority(_AuthorityBase):
    """Compose a closed variant grid from the existing verified model adapter.

    This authority owns no regression algorithm.  It binds one already-verified
    adjusted-association parent, declares row filters and stable basis
    transformations, and requires every variant to be executed through the same
    host adapter as the primary model.
    """

    schema_version: Literal["easyicu.association_model_grid_runtime_authority/1"]
    authority_kind: Literal["association_model_grid"]
    plan_method: Literal["verified_association_model_grid"]
    plan_intent: str = Field(min_length=1)
    cohort_product: Literal["artifact:analysis_cohort"]
    parent_product: Literal["table:adjusted_association_estimates"]
    output_product: str = Field(pattern=r"^table:[a-z][a-z0-9_]{0,79}$")
    reference_variant_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    metadata_columns: Tuple[str, ...]
    output_aliases: Dict[str, str] = Field(default_factory=dict)
    variants: Tuple[AssociationModelGridVariant, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _closed_contract(self) -> "AssociationModelGridRuntimeAuthority":
        ids = [item.analysis_id for item in self.variants]
        if len(ids) != len(set(ids)):
            raise ValueError("association model-grid analysis ids must be unique")
        if self.reference_variant_id not in ids:
            raise ValueError("model-grid reference variant must be declared")
        reference = next(
            item
            for item in self.variants
            if item.analysis_id == self.reference_variant_id
        )
        if reference.exposure_column is not None:
            raise ValueError(
                "model-grid reference variant must retain the parent exposure"
            )
        if len(self.metadata_columns) != len(set(self.metadata_columns)):
            raise ValueError("model-grid metadata columns must be unique")
        if any(
            not value or not value.replace("_", "a").isalnum()
            for value in self.metadata_columns
        ):
            raise ValueError("model-grid metadata columns must be stable identifiers")
        for variant in self.variants:
            if set(variant.metadata) != set(self.metadata_columns):
                raise ValueError(
                    "every model-grid variant must populate the exact metadata columns"
                )
        allowed_aliases = {"n_events", "estimate"}
        if not set(self.output_aliases).issubset(allowed_aliases):
            raise ValueError("model-grid output aliases may rename only core results")
        alias_values = list(self.output_aliases.values())
        if len(alias_values) != len(set(alias_values)) or any(
            not value or not value.replace("_", "a").isalnum() for value in alias_values
        ):
            raise ValueError("model-grid output aliases must be unique identifiers")
        reserved = {
            "analysis_id",
            "n_stays",
            "n_events",
            "exposure_evaluable_n",
            "exposure_missing_n",
            "fit_excluded_after_exposure_n",
            "estimate",
            "ci_low",
            "ci_high",
            "effect_measure",
            "fit_n",
            "fit_events",
            "standard_error",
            "converged",
            "separation_detected",
        }
        if set(self.metadata_columns) & (reserved | set(alias_values)):
            raise ValueError("model-grid metadata columns collide with result columns")
        self._verify_digest()
        return self

    @property
    def sensitivity_ids(self) -> Tuple[str, ...]:
        # The reference row is the signed primary model, not a separately
        # prespecified sensitivity. Keep it in the output grid, but never
        # claim a nonexistent StudyContext sensitivity id on the plan step.
        return tuple(
            item.analysis_id
            for item in self.variants
            if item.analysis_id != self.reference_variant_id
        )

    def covered_prespecified_spec_ids(
        self,
        specs: Tuple[Any, ...] | list[Any],
        *,
        operationalizations: Mapping[str, str],
    ) -> set[str]:
        """Match declared sensitivity coordinates to sealed grid variants."""

        by_id = {variant.analysis_id: variant for variant in self.variants}
        covered: set[str] = set()
        for spec in specs:
            variant = by_id.get(spec.spec_id)
            if (
                variant is None
                or variant.metadata.get("source_spec_id") != spec.spec_id
                or variant.metadata.get("axis") != spec.axis
                or len(spec.execution_variables) != 1
            ):
                continue
            source = spec.execution_variables[0]
            if spec.strategy == "alternate_exposure":
                if variant.exposure_column == source and not variant.nonlinear_terms:
                    covered.add(spec.spec_id)
            elif spec.strategy == "restricted_cubic_spline":
                target = operationalizations.get(source, source)
                if (
                    variant.exposure_column is None
                    and len(variant.nonlinear_terms) == 1
                    and variant.nonlinear_terms[0].source_column == target
                    and variant.nonlinear_terms[0].basis == "natural_cubic_spline"
                ):
                    covered.add(spec.spec_id)
        return covered

    def _parent(
        self, plan: AnalysisPlan, *, allow_signed_parent: bool = False
    ) -> AnalysisStep:
        parents = [
            step
            for step in plan.steps
            if self.parent_product in set(step.expected_outputs)
        ]
        if len(parents) != 1:
            raise CurrentCaseScientificAuthorityError(
                "association model-grid requires one adjusted-association parent"
            )
        parent = parents[0]
        verdict = (
            landmark_categorical_association_execution_verdict(parent)
            if allow_signed_parent
            else association_execution_verdict(parent)
        )
        requirement = sole_primary_model_requirement(parent)
        if (
            parent.planned_analysis_role != "primary"
            or not verdict.claimed
            or requirement is None
            or requirement.outcome_type != "binary"
        ):
            raise CurrentCaseScientificAuthorityError(
                "association model-grid parent is not one host-owned binary model: "
                + verdict.reason
            )
        if primary_binary_effect_measure(parent) != "odds_ratio":
            # The grid refits logistic models and reports odds ratios; beside a
            # risk-ratio primary it would compare different scales.
            raise CurrentCaseScientificAuthorityError(
                "association model-grid refits odds ratios and cannot accompany a "
                "risk-ratio primary",
                reason_code="association_model_grid_risk_ratio_unsupported",
            )
        return parent

    def _candidate_or_none(self, plan: AnalysisPlan) -> AnalysisStep | None:
        by_output = [
            step for step in plan.steps if self.output_product in step.expected_outputs
        ]
        candidates = by_output or [
            step
            for step in plan.steps
            if step.planned_analysis_role == "sensitivity"
            and tuple(step.sensitivity_spec_ids) == self.sensitivity_ids
        ]
        if len(candidates) > 1:
            raise CurrentCaseScientificAuthorityError(
                "association model-grid requires one exact sensitivity step"
            )
        return candidates[0] if candidates else None

    def _candidate(self, plan: AnalysisPlan) -> AnalysisStep:
        candidate = self._candidate_or_none(plan)
        if candidate is None:
            raise CurrentCaseScientificAuthorityError(
                "association model-grid requires one exact sensitivity step"
            )
        return candidate

    def _insert_candidate(
        self,
        *,
        plan: AnalysisPlan,
        parent: AnalysisStep,
        parent_index: int,
    ) -> tuple[AnalysisPlan, AnalysisStep]:
        """Add one host-owned grid child without repurposing Planner steps."""

        step_id = f"host_association_model_grid_{self.execution_contract_sha256[:12]}"
        if any(step.step_id == step_id for step in plan.steps):
            raise CurrentCaseScientificAuthorityError(
                "association model-grid host step id collides with an existing step"
            )
        candidate = AnalysisStep(
            step_id=step_id,
            planned_analysis_role="sensitivity",
            intent=self.plan_intent,
            inputs=[],
            expected_outputs=[self.output_product],
            method=self.plan_method,
            scientific_capability="association_adjusted_v1",
            icu_rule_refs=[self.plan_rule_ref],
            sensitivity_spec_ids=list(self.sensitivity_ids),
            literature_citation_keys=list(parent.literature_citation_keys),
            literature_design_bindings=list(parent.literature_design_bindings),
        )
        steps = list(plan.steps)
        steps.insert(parent_index + 1, candidate)
        return plan.model_copy(update={"steps": steps}), candidate

    def required_columns_from_requirement(self, requirement: Any) -> Tuple[str, ...]:
        """Return exact cohort columns for one already-validated parent model."""

        values = [
            requirement.exposure_source,
            requirement.outcome,
            *(item.name for item in requirement.model_terms or ()),
        ]
        if requirement.dependence is not None:
            values.append(requirement.dependence.group_source)
        for variant in self.variants:
            for item in variant.filters:
                if isinstance(item, AssociationModelGridLandmarkFilter):
                    values.extend((item.outcome_column, item.event_time_column))
                    if item.observation_duration_column is not None:
                        values.append(item.observation_duration_column)
                else:
                    values.append(item.column)
            if variant.exposure_column is not None:
                values.append(variant.exposure_column)
            values.extend(item.source_column for item in variant.nonlinear_terms)
        return tuple(dict.fromkeys(str(value) for value in values if value))

    def _nonlinear_sources(self) -> Tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                item.source_column
                for variant in self.variants
                for item in variant.nonlinear_terms
            )
        )

    def required_columns(
        self, plan: AnalysisPlan, *, allow_signed_parent: bool = False
    ) -> Tuple[str, ...]:
        parent = self._parent(plan, allow_signed_parent=allow_signed_parent)
        requirement = sole_primary_model_requirement(parent)
        assert requirement is not None
        return self.required_columns_from_requirement(requirement)

    def bind_plan(
        self, plan: AnalysisPlan, *, allow_signed_parent: bool = False
    ) -> AnalysisPlan:
        """Compile host-owned products and exact inputs into the draft plan."""

        parent = self._parent(plan, allow_signed_parent=allow_signed_parent)
        parent_index = next(
            index for index, step in enumerate(plan.steps) if step is parent
        )
        candidate = self._candidate_or_none(plan)
        if candidate is None:
            plan, candidate = self._insert_candidate(
                plan=plan,
                parent=parent,
                parent_index=parent_index,
            )
        candidate_index = next(
            index for index, step in enumerate(plan.steps) if step is candidate
        )
        if parent_index >= candidate_index:
            raise CurrentCaseScientificAuthorityError(
                "association model-grid parent must precede its sensitivity child"
            )
        requirement = sole_primary_model_requirement(parent)
        assert requirement is not None
        missing_linear_parents = [
            name
            for name in self._nonlinear_sources()
            if name not in set(requirement.covariates or ())
        ]
        if missing_linear_parents:
            if allow_signed_parent:
                raise CurrentCaseScientificAuthorityError(
                    "signed categorical parent cannot add undeclared nonlinear covariates: "
                    + ", ".join(missing_linear_parents)
                )
            # A functional-form sensitivity is defined only relative to a
            # linear parent term.  The signed runtime authority already names
            # the exact source columns; compile that prerequisite once rather
            # than letting the executor discover the contradiction downstream.
            requirement = requirement.model_copy(
                update={
                    "covariates": [
                        *(requirement.covariates or ()),
                        *missing_linear_parents,
                    ],
                    "model_terms": [
                        *(requirement.model_terms or ()),
                        *[
                            ModelTermSpec(
                                name=name,
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            )
                            for name in missing_linear_parents
                        ],
                    ],
                }
            )
            parent = parent.model_copy(update={"model_requirements": [requirement]})
            plan = plan.model_copy(
                update={
                    "steps": [
                        parent if index == parent_index else step
                        for index, step in enumerate(plan.steps)
                    ]
                }
            )
            candidate = plan.steps[candidate_index]
        inputs = [
            *self.required_columns(plan, allow_signed_parent=allow_signed_parent),
            self.cohort_product,
            self.parent_product,
        ]
        bound = candidate.model_copy(
            update={
                "planned_analysis_role": "sensitivity",
                "intent": self.plan_intent,
                "inputs": list(dict.fromkeys(inputs)),
                "expected_outputs": [self.output_product],
                "method": self.plan_method,
                "scientific_capability": "association_adjusted_v1",
                "icu_rule_refs": list(
                    dict.fromkeys([*candidate.icu_rule_refs, self.plan_rule_ref])
                ),
                "sensitivity_spec_ids": list(self.sensitivity_ids),
                "model_requirements": [],
                "family_primary_result_requirement": None,
                "input_consumption_contracts": [
                    ArtifactConsumptionContract(
                        input_key=self.parent_product,
                        mode="all_rows",
                    )
                ],
            }
        )
        steps = [
            bound if index == candidate_index else step
            for index, step in enumerate(plan.steps)
        ]
        return plan.model_copy(update={"steps": steps})

    def governed_step(
        self, plan: AnalysisPlan, *, allow_signed_parent: bool = False
    ) -> AnalysisStep:
        parent = self._parent(plan, allow_signed_parent=allow_signed_parent)
        step = self._candidate(plan)
        parent_index = next(
            index for index, item in enumerate(plan.steps) if item is parent
        )
        step_index = next(
            index for index, item in enumerate(plan.steps) if item is step
        )
        issues: list[str] = []
        requirement = sole_primary_model_requirement(parent)
        assert requirement is not None
        if not set(self._nonlinear_sources()).issubset(
            set(requirement.covariates or ())
        ):
            issues.append("nonlinear_parent_terms")
        if parent_index >= step_index:
            issues.append("parent_order")
        if step.planned_analysis_role != "sensitivity":
            issues.append("planned_analysis_role")
        if step.method != self.plan_method:
            issues.append("method")
        if step.intent != self.plan_intent:
            issues.append("intent")
        if step.scientific_capability != "association_adjusted_v1":
            issues.append("scientific_capability")
        if tuple(step.expected_outputs) != (self.output_product,):
            issues.append("expected_outputs")
        if tuple(step.sensitivity_spec_ids) != self.sensitivity_ids:
            issues.append("sensitivity_spec_ids")
        required_inputs = set(
            (
                *self.required_columns(plan, allow_signed_parent=allow_signed_parent),
                self.cohort_product,
                self.parent_product,
            )
        )
        if set(step.inputs) != required_inputs:
            issues.append("inputs")
        contracts = {item.input_key: item for item in step.input_consumption_contracts}
        if (
            set(contracts) != {self.parent_product}
            or contracts[self.parent_product].mode != "all_rows"
        ):
            issues.append("input_consumption_contracts")
        if (
            step.model_requirements
            or step.family_primary_result_requirement is not None
        ):
            issues.append("nested_model_contract")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "association model-grid plan drifted from signed authority: "
                + ", ".join(issues)
            )
        self._require_rule_ref(step)
        return step

    def validate_plan(
        self, plan: AnalysisPlan, *, allow_signed_parent: bool = False
    ) -> None:
        self.governed_step(plan, allow_signed_parent=allow_signed_parent)


class PlanBoundAdjustmentRoster(BaseModel):
    """Seal a Planner-selected adjustment roster from the reviewed plan.

    An exact (v1/v2) contract names its roster before planning. A plan-bound
    contract instead fixes the *domain* the projection can prove executable
    (every materialized column with a supported encoding, minus the design
    coordinates) and stays ``sealed=False`` until ``seal_adjustment_roster``
    copies the sole primary model's covariates into
    ``required_adjustment_columns`` and re-signs the authority. Sealing reads
    plan coordinates only, never patient rows, and a column outside the domain
    fails closed. Scientific admissibility (pre-time-zero availability) is the
    planning authority's rule; this owner enforces physical executability and
    exact-coordinate binding.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    authority: Literal["plan_primary_model"]
    admissible_columns: Tuple[str, ...]
    admissible_categorical_columns: Tuple[str, ...]
    sealed: bool

    @model_validator(mode="after")
    def _closed_domain(self) -> "PlanBoundAdjustmentRoster":
        if len(self.admissible_columns) != len(set(self.admissible_columns)):
            raise ValueError("plan-bound adjustment domain must be unique")
        if not set(self.admissible_categorical_columns).issubset(
            self.admissible_columns
        ):
            raise ValueError(
                "plan-bound categorical adjustment columns must be admissible columns"
            )
        return self


class LandmarkCategoricalAssociationRuntimeAuthority(_AuthorityBase):
    """Bind a fixed-landmark cohort to one declared categorical association.

    The authority owns only the temporal eligibility rule and the exact bridge
    to the existing adjusted-association adapter. Exposure coding, contrasts,
    adjustment variables, and dependence remain explicit typed coordinates;
    no prompt text or observed patient values are used to choose them.

    Schema ``/3`` adds ``plan_bound_adjustment_roster``: the roster is sealed
    from the reviewed plan's primary model instead of the StudyContext, and the
    model grid becomes optional. ``/1`` and ``/2`` keep their signed bytes.
    """

    schema_version: Literal[
        "easyicu.landmark_categorical_association_runtime_authority/1",
        "easyicu.landmark_categorical_association_runtime_authority/2",
        "easyicu.landmark_categorical_association_runtime_authority/3",
    ]
    authority_kind: Literal["landmark_categorical_association"]
    cohort_method: Literal["signed_landmark_analysis_cohort"]
    primary_method: Literal["signed_landmark_categorical_association"]
    plan_intent: str = Field(min_length=1)
    landmark_spec_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    cohort_product: Literal["artifact:analysis_cohort"]
    cohort_flow_product: Literal["table:cohort_flow"]
    primary_product: Literal["table:adjusted_association_estimates"]
    exposure_column: str = Field(min_length=1)
    exposure_kind: Literal["ordinal", "categorical", "binary"]
    exposure_levels: Tuple[str, ...] = Field(min_length=2)
    exposure_reference_level: str = Field(min_length=1)
    primary_contrast_level: str = Field(min_length=1)
    outcome_column: str = Field(min_length=1)
    event_time_column: str = Field(min_length=1)
    observation_duration_column: str = Field(min_length=1)
    observation_duration_unit: Literal["hours", "days"]
    landmark_hours: Literal[24]
    exclude_negative_event_times: Literal[True]
    require_alive_at_landmark: Literal[True]
    required_adjustment_columns: Tuple[str, ...]
    categorical_adjustment_columns: Tuple[str, ...]
    dependence: PlannedDependenceRequirement | None = None
    interpretation: Literal["descriptive_prognostic_association_not_causal"]
    association_model_grid: AssociationModelGridRuntimeAuthority | None = None
    # Absent from dumps when unset so v1/v2/v4 contracts, their signed digests
    # and every benchmark projection built from them stay byte-identical.
    plan_bound_adjustment_roster: PlanBoundAdjustmentRoster | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def exposure_term_codings(self) -> tuple[str, ...]:
        """The one valid coding of the primary exposure term (S1432).

        Exactly two levels are coded ``binary`` whatever the exposure's kind
        (binary, ordinal or categorical): one treatment contrast against the
        signed reference, as the host's landmark family template, the baseline
        repair (orchestration.scientific_runtime), the model-term schema and
        the survival and target-trial contracts already code it. More levels
        are ``categorical``. The template, this contract's published planning
        coordinates and its validation therefore agree (UX leg 3, 2026-11-19:
        a two-group first-day lactate was refused on re-plan).
        """

        return ("binary",) if len(self.exposure_levels) == 2 else ("categorical",)

    @model_validator(mode="after")
    def _closed_contract(self) -> "LandmarkCategoricalAssociationRuntimeAuthority":
        if len(self.exposure_levels) != len(set(self.exposure_levels)):
            raise ValueError("landmark categorical exposure levels must be unique")
        if self.exposure_reference_level not in self.exposure_levels:
            raise ValueError("landmark categorical reference must be a declared level")
        if (
            self.primary_contrast_level not in self.exposure_levels
            or self.primary_contrast_level == self.exposure_reference_level
        ):
            raise ValueError(
                "landmark categorical primary contrast must be a non-reference level"
            )
        if len(self.required_adjustment_columns) != len(
            set(self.required_adjustment_columns)
        ):
            raise ValueError("landmark categorical adjustments must be unique")
        if not set(self.categorical_adjustment_columns).issubset(
            self.required_adjustment_columns
        ):
            raise ValueError(
                "landmark categorical categorical adjustments must be adjusted columns"
            )
        source_columns = (
            self.exposure_column,
            self.outcome_column,
            self.event_time_column,
            self.observation_duration_column,
            *self.required_adjustment_columns,
            *((self.dependence.group_source,) if self.dependence is not None else ()),
        )
        if len(source_columns) != len(set(source_columns)):
            raise ValueError("landmark categorical source columns must be unique")
        grid = self.association_model_grid
        if self.schema_version.endswith("/1") and grid is not None:
            raise ValueError("landmark categorical v1 cannot attach a model grid")
        if self.schema_version.endswith("/2") and grid is None:
            raise ValueError("landmark categorical v2 requires a model grid")
        if grid is not None and (
            grid.protocol_content_sha256 != self.protocol_content_sha256
            or grid.cohort_product != self.cohort_product
            or grid.parent_product != self.primary_product
            or grid.output_product in {
                self.cohort_product,
                self.cohort_flow_product,
                self.primary_product,
            }
        ):
            raise ValueError(
                "landmark categorical model grid disagrees with its signed parent"
            )
        roster = self.plan_bound_adjustment_roster
        if self.schema_version.endswith("/3"):
            if roster is None:
                raise ValueError(
                    "landmark categorical v3 requires a plan-bound adjustment roster"
                )
        elif roster is not None:
            raise ValueError(
                "landmark categorical v1/v2 contracts name their roster before planning"
            )
        if roster is not None:
            design_columns = {
                self.exposure_column,
                self.outcome_column,
                self.event_time_column,
                self.observation_duration_column,
                *((self.dependence.group_source,) if self.dependence is not None else ()),
                *(
                    variant.exposure_column
                    for variant in (grid.variants if grid is not None else ())
                    if variant.exposure_column is not None
                ),
            }
            if set(roster.admissible_columns) & design_columns:
                raise ValueError(
                    "plan-bound adjustment domain overlaps the signed design columns"
                )
            if not roster.sealed:
                if self.required_adjustment_columns or self.categorical_adjustment_columns:
                    raise ValueError(
                        "an unsealed plan-bound contract cannot name adjustment columns"
                    )
            else:
                if not set(self.required_adjustment_columns).issubset(
                    roster.admissible_columns
                ):
                    raise ValueError(
                        "sealed adjustment columns must come from the admissible domain"
                    )
                expected_categorical = tuple(
                    column
                    for column in self.required_adjustment_columns
                    if column in set(roster.admissible_categorical_columns)
                )
                if self.categorical_adjustment_columns != expected_categorical:
                    raise ValueError(
                        "sealed categorical adjustment columns must follow the domain encoding"
                    )
        self._verify_digest()
        return self

    @property
    def adjustment_roster_sealed(self) -> bool:
        roster = self.plan_bound_adjustment_roster
        return roster is None or roster.sealed

    def _require_sealed_roster(self) -> None:
        if not self.adjustment_roster_sealed:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical authority has not sealed its Planner-selected "
                "adjustment roster; seal it from the reviewed plan before binding, "
                "validating, or executing"
            )

    def seal_adjustment_roster(
        self, plan: AnalysisPlan
    ) -> "LandmarkCategoricalAssociationRuntimeAuthority":
        """Re-sign the contract with the primary model's adjustment roster.

        Exact and already-sealed contracts return themselves. An unsealed
        plan-bound contract reads the sole primary model requirement (the
        signed primary owner on a saved plan, otherwise the draft primary) and
        copies its covariates in order. Deterministic: the same plan always
        yields the same digest, so a saved plan re-seals to the digest already
        recorded in its ``icu_rule_refs`` and a tampered roster fails the
        rule-ref check instead of being accepted.
        """

        roster = self.plan_bound_adjustment_roster
        if roster is None or roster.sealed:
            return self
        signed = [step for step in plan.steps if step.method == self.primary_method]
        if len(signed) > 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical plan lacks one signed primary owner"
            )
        primary = signed[0] if signed else self._draft_primary(plan)
        requirement = sole_primary_model_requirement(primary)
        if requirement is None or requirement.covariates is None:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary declares no adjustment roster to seal"
            )
        selected = tuple(str(value) for value in requirement.covariates)
        if len(selected) != len(set(selected)):
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical Planner roster repeats a covariate"
            )
        outside = [name for name in selected if name not in set(roster.admissible_columns)]
        if outside:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical Planner roster leaves the sealed admissible "
                "adjustment domain: " + ", ".join(outside)
            )
        body = self.model_dump(mode="json", exclude={"execution_contract_sha256"})
        body["required_adjustment_columns"] = list(selected)
        body["categorical_adjustment_columns"] = [
            name for name in selected if name in set(roster.admissible_categorical_columns)
        ]
        body["plan_bound_adjustment_roster"] = {
            **body["plan_bound_adjustment_roster"],
            "sealed": True,
        }
        sealed = build_current_case_scientific_runtime_authority(body)
        assert isinstance(sealed, LandmarkCategoricalAssociationRuntimeAuthority)
        return sealed

    @property
    def cohort_filter_columns(self) -> Tuple[str, ...]:
        return (
            self.outcome_column,
            self.event_time_column,
            self.observation_duration_column,
        )

    @property
    def primary_required_columns(self) -> Tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    self.exposure_column,
                    self.outcome_column,
                    *self.required_adjustment_columns,
                    *((self.dependence.group_source,) if self.dependence is not None else ()),
                )
            )
        )

    def absolute_risk_population_inputs(self) -> tuple[str, ...]:
        return (self.cohort_product, *self.primary_required_columns, self.primary_product)

    def _draft_primary(self, plan: AnalysisPlan) -> AnalysisStep:
        primary = [
            step for step in plan.steps if step.planned_analysis_role == "primary"
        ]
        if len(primary) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical authority requires exactly one primary step"
            )
        return primary[0]

    def planning_contract_context(self) -> str:
        """Publish the same closed coordinates the execution gate enforces.

        Level values stay host-local. The progressive planner selects indices
        into the published domain, so project reference/contrast coordinates
        into that vocabulary instead of expecting it to guess a hidden choice.
        This is planning guidance, not a replacement for ``validate_plan``.
        """

        coordinates: dict[str, Any] = {
            "primary_exposure": self.exposure_column,
            "outcome": self.outcome_column,
            "outcome_type": "binary",
            "exposure_term": {
                "name": self.exposure_column,
                "role": "exposure",
                "coding": self.exposure_term_codings[0],
                "reference_level_index": self.exposure_levels.index(
                    self.exposure_reference_level
                ),
            },
            "primary_contrast_level_index": self.exposure_levels.index(
                self.primary_contrast_level
            ),
        }
        if self.adjustment_roster_sealed:
            coordinates["covariates"] = list(self.required_adjustment_columns)
            roster_rule = (
                "Copy exposure_term into model_terms and include the "
                "declared covariates in their exact order. "
            )
        else:
            roster = self.plan_bound_adjustment_roster
            assert roster is not None
            coordinates["adjustment_roster_authority"] = roster.authority
            coordinates["admissible_adjustment_columns"] = list(roster.admissible_columns)
            roster_rule = (
                "Copy exposure_term into model_terms. The adjustment roster is "
                "Planner-selected within the host's typed timing authority and "
                "only from admissible_adjustment_columns; the host seals the "
                "reviewed primary model's covariates into the runtime contract. "
            )
        return (
            "CALLER-BOUND LANDMARK ASSOCIATION COORDINATES: the primary "
            "adjusted-association step must preserve the following exact "
            "coordinates. " + roster_rule + "Level indices refer to "
            "the host-published domain; do not choose another contrast or "
            "replace a categorical contrast with a linear trend. The host "
            "separately binds temporal eligibility and dependence authority.\n"
            + json.dumps(coordinates, ensure_ascii=False, sort_keys=True)
        )

    def _validated_requirement(self, step: AnalysisStep) -> Any:
        requirement = sole_primary_model_requirement(step)
        verdict = association_execution_verdict(step)
        if requirement is None or not verdict.claimed:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary is not one closed adjusted association: "
                + verdict.reason
            )
        exposure_terms = [
            term
            for term in (requirement.model_terms or ())
            if term.role == "exposure"
        ]
        issues: list[str] = []
        if requirement.outcome_type != "binary":
            issues.append("outcome_type")
        if requirement.exposure_source != self.exposure_column:
            issues.append("exposure_source")
        if requirement.outcome != self.outcome_column:
            issues.append("outcome")
        if tuple(requirement.covariates or ()) != self.required_adjustment_columns:
            issues.append("covariates")
        if requirement.dependence != self.dependence:
            issues.append("dependence")
        if tuple(requirement.exposure_levels or ()) != self.exposure_levels:
            issues.append("exposure_levels")
        if requirement.exposure_reference_level != self.exposure_reference_level:
            issues.append("exposure_reference_level")
        if requirement.primary_contrast_level != self.primary_contrast_level:
            issues.append("primary_contrast_level")
        if len(exposure_terms) != 1 or exposure_terms[0].coding not in self.exposure_term_codings:
            issues.append("exposure_coding")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary drifted from signed coordinates: "
                + ", ".join(issues)
            )
        return requirement

    def bind_plan(self, plan: AnalysisPlan) -> AnalysisPlan:
        """Compile the temporal cohort owner and signed primary route."""

        self._require_sealed_roster()
        signed_methods = {self.cohort_method, self.primary_method}
        if any(step.method in signed_methods for step in plan.steps):
            # Saved plans cross this boundary again during deterministic replay
            # and resume migration. Accept only a fully valid sealed plan; a
            # partial or tampered signed route must still fail closed.
            self.validate_plan(plan)
            return plan

        primary = self._draft_primary(plan)
        self._validated_requirement(primary)
        cohort_input = sole_typed_cohort_input(primary)
        if not cohort_input:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary requires one typed cohort input"
            )
        cohort_candidates = [
            step for step in plan.steps if cohort_input in set(step.expected_outputs)
        ]
        if len(cohort_candidates) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary requires one cohort-product owner"
            )
        cohort = cohort_candidates[0].model_copy(
            update={
                "planned_analysis_role": "auxiliary",
                "method": self.cohort_method,
                "intent": (
                    f"Retain rows alive and observed at the {self.landmark_hours}-hour "
                    "landmark using the signed event-time contract."
                ),
                "inputs": list(self.cohort_filter_columns),
                "expected_outputs": [self.cohort_product, self.cohort_flow_product],
                "model_requirements": [],
                "family_primary_result_requirement": None,
                "icu_rule_refs": list(
                    dict.fromkeys([*cohort_candidates[0].icu_rule_refs, self.plan_rule_ref])
                ),
            }
        )
        bound_primary = primary.model_copy(
            update={
                "method": self.primary_method,
                "scientific_capability": (
                    LANDMARK_CATEGORICAL_ASSOCIATION_CAPABILITY_ID
                ),
                "intent": self.plan_intent,
                "inputs": [self.cohort_product, *self.primary_required_columns],
                "expected_outputs": [self.primary_product],
                "icu_rule_refs": list(
                    dict.fromkeys([*primary.icu_rule_refs, self.plan_rule_ref])
                ),
            }
        )

        duplicate_outputs = {
            output
            for step in plan.steps
            if step.planned_analysis_role == "sensitivity"
            and _normalise(step.method) == "landmark_analysis"
            and tuple(step.sensitivity_spec_ids) == (self.landmark_spec_id,)
            for output in step.expected_outputs
        }
        steps: list[AnalysisStep] = []
        for step in plan.steps:
            if step is cohort_candidates[0]:
                candidate = cohort
            elif step is primary:
                candidate = bound_primary
            elif set(step.expected_outputs) & duplicate_outputs:
                continue
            else:
                candidate = step
            if (
                candidate.method == "primary_population_absolute_risk_context"
                and self.primary_product in candidate.inputs
            ):
                population_inputs = self.absolute_risk_population_inputs()
                candidate = candidate.model_copy(update={
                    "inputs": list(population_inputs),
                    "input_consumption_contracts": [
                        ArtifactConsumptionContract(input_key=key, mode="all_rows")
                        for key in population_inputs if ":" in key
                    ],
                    "runtime_outcome_contract": RuntimeOutcomeContract(
                        owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,)
                    ),
                    "icu_rule_refs": list(dict.fromkeys([*candidate.icu_rule_refs, self.plan_rule_ref])),
                })
            if duplicate_outputs:
                candidate = candidate.model_copy(
                    update={
                        "inputs": [
                            value
                            for value in candidate.inputs
                            if value not in duplicate_outputs
                        ],
                        "input_consumption_contracts": [
                            item
                            for item in candidate.input_consumption_contracts
                            if item.input_key not in duplicate_outputs
                        ],
                    }
                )
            steps.append(candidate)
        bound = plan.model_copy(update={"steps": steps})
        if self.association_model_grid is not None:
            return self.association_model_grid.bind_plan(
                bound, allow_signed_parent=True
            )
        return bound

    def governed_cohort_step(self, plan: AnalysisPlan) -> AnalysisStep:
        self._require_sealed_roster()
        candidates = [step for step in plan.steps if step.method == self.cohort_method]
        if len(candidates) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical plan lacks one signed cohort owner"
            )
        step = candidates[0]
        issues: list[str] = []
        if step.planned_analysis_role != "auxiliary":
            issues.append("planned_analysis_role")
        if tuple(step.inputs) != self.cohort_filter_columns:
            issues.append("inputs")
        if tuple(step.expected_outputs) != (
            self.cohort_product,
            self.cohort_flow_product,
        ):
            issues.append("expected_outputs")
        if step.model_requirements or step.family_primary_result_requirement is not None:
            issues.append("nested_model_contract")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical cohort drifted from signed authority: "
                + ", ".join(issues)
            )
        self._require_rule_ref(step)
        return step

    def governed_primary_step(self, plan: AnalysisPlan) -> AnalysisStep:
        self._require_sealed_roster()
        candidates = [step for step in plan.steps if step.method == self.primary_method]
        if len(candidates) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical plan lacks one signed primary owner"
            )
        step = candidates[0]
        requirement = sole_primary_model_requirement(step)
        owner_verdict = landmark_categorical_association_execution_verdict(step)
        if requirement is None or not owner_verdict.claimed:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary lost its closed model contract: "
                + owner_verdict.reason
            )
        exposure_terms = [
            term for term in (requirement.model_terms or ()) if term.role == "exposure"
        ]
        issues: list[str] = []
        if step.planned_analysis_role != "primary":
            issues.append("planned_analysis_role")
        if (
            step.scientific_capability
            != LANDMARK_CATEGORICAL_ASSOCIATION_CAPABILITY_ID
        ):
            issues.append("scientific_capability")
        if tuple(step.inputs) != (self.cohort_product, *self.primary_required_columns):
            issues.append("inputs")
        if tuple(step.expected_outputs) != (self.primary_product,):
            issues.append("expected_outputs")
        if requirement.outcome_type != "binary":
            issues.append("outcome_type")
        if requirement.exposure_source != self.exposure_column:
            issues.append("exposure_source")
        if requirement.outcome != self.outcome_column:
            issues.append("outcome")
        if tuple(requirement.covariates or ()) != self.required_adjustment_columns:
            issues.append("covariates")
        if requirement.dependence != self.dependence:
            issues.append("dependence")
        if tuple(requirement.exposure_levels or ()) != self.exposure_levels:
            issues.append("exposure_levels")
        if requirement.exposure_reference_level != self.exposure_reference_level:
            issues.append("exposure_reference_level")
        if requirement.primary_contrast_level != self.primary_contrast_level:
            issues.append("primary_contrast_level")
        if len(exposure_terms) != 1 or exposure_terms[0].coding not in self.exposure_term_codings:
            issues.append("exposure_coding")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "landmark categorical primary drifted from signed authority: "
                + ", ".join(issues)
            )
        self._require_rule_ref(step)
        return step

    def validate_plan(self, plan: AnalysisPlan) -> None:
        self._require_sealed_roster()
        self.governed_cohort_step(plan)
        self.governed_primary_step(plan)
        if self.association_model_grid is not None:
            self.association_model_grid.validate_plan(
                plan, allow_signed_parent=True
            )
        for step in plan.steps:
            if step.method != "primary_population_absolute_risk_context":
                continue
            expected = self.absolute_risk_population_inputs()
            if (
                tuple(step.inputs) != expected
                or step.expected_outputs != ["table:absolute_risk_context"]
                or step.runtime_outcome_contract != RuntimeOutcomeContract(
                    owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,)
                )
                or any(
                    not any(c.input_key == key and c.mode == "all_rows" for c in step.input_consumption_contracts)
                    for key in expected if ":" in key
                )
            ):
                raise CurrentCaseScientificAuthorityError(
                    "absolute-risk population drifted from its categorical primary owner"
                )
            self._require_rule_ref(step)


def _refuse_missing_category_policy(steps: Any) -> None:
    """The spline estimator fits complete rows; a kept unmeasured state would vanish."""

    for step in steps:
        for requirement in step.model_requirements or ():
            if requirement.baseline_missing_handling is not None:
                raise CurrentCaseScientificAuthorityError(
                    "missing_category_family_unsupported: the landmark spline "
                    f"estimator cannot keep unmeasured rows (step {step.step_id!r})"
                )


class SeparateLandmarkExposure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    column: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,127}$")
    role: Literal["secondary", "sensitivity"]

    @property
    def step_id(self) -> str:
        return f"landmark_exposure_{self.column}"


class LandmarkSplineRuntimeAuthority(_AuthorityBase):
    """Signed fixed-landmark restricted-cubic-spline association contract.

    Schema ``/5`` adds ``plan_bound_adjustment_roster``: like the categorical
    contract's v3, the adjustment roster is sealed from the reviewed plan's
    primary model instead of the StudyContext, and the dependence contract may
    be present or absent. Earlier versions keep their signed bytes.
    """

    schema_version: Literal[
        "easyicu.landmark_spline_runtime_authority/1",
        "easyicu.landmark_spline_runtime_authority/2",
        "easyicu.landmark_spline_runtime_authority/3",
        "easyicu.landmark_spline_runtime_authority/4",
        "easyicu.landmark_spline_runtime_authority/5",
    ]
    authority_kind: Literal["landmark_spline_association"]
    plan_method: Literal["signed_landmark_restricted_cubic_spline"]
    plan_intent: str
    plan_outputs: tuple[str, ...]
    exposure_column: str
    outcome_column: str
    outcome_time_column: str
    observation_duration_column: str
    observation_duration_unit: Literal["hours", "days"]
    landmark_hours: Literal[24]
    required_adjustment_columns: tuple[str, ...]
    categorical_adjustment_columns: tuple[str, ...]
    alternative_exposure_columns: tuple[str, ...] = ()
    separate_exposure_models: tuple[SeparateLandmarkExposure, ...] = Field(
        default=(), exclude_if=lambda value: not value,
    )
    dependence: PlannedDependenceRequirement | None = None
    adjusted_absolute_risk_product: str | None = None
    population_flow_product: str | None = None
    variable_opportunity_sensitivity_product: str | None = None
    spline_knot_quantiles: tuple[float, float, float]
    spline_reference: Literal["median_in_primary_population"]
    curve_quantile_range: tuple[float, float]
    curve_points: int = Field(ge=5, le=201)
    linear_sensitivity_per_unit: Literal[1.0]
    interpretation: Literal["descriptive_prognostic_association_not_causal"]
    # Absent from dumps when unset so v1/v2/v4 contracts, their signed digests
    # and every benchmark projection built from them stay byte-identical.
    plan_bound_adjustment_roster: PlanBoundAdjustmentRoster | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def observation_threshold(self) -> float:
        """Landmark threshold in the explicitly bound follow-up column's unit."""
        return float(self.landmark_hours) / (24.0 if self.observation_duration_unit == "days" else 1.0)

    @model_validator(mode="after")
    def _closed_contract(self) -> "LandmarkSplineRuntimeAuthority":
        if self.spline_knot_quantiles != (0.10, 0.50, 0.90):
            raise ValueError("landmark spline authority requires frozen 10/50/90 knots")
        if self.curve_quantile_range != (0.10, 0.90):
            raise ValueError(
                "landmark spline curve must span the frozen boundary knots"
            )
        if len(self.required_adjustment_columns) != len(
            set(self.required_adjustment_columns)
        ):
            raise ValueError("landmark adjustment columns must be unique")
        if not set(self.categorical_adjustment_columns).issubset(
            self.required_adjustment_columns
        ):
            raise ValueError(
                "categorical adjustments must be members of the adjustment set"
            )
        if (
            len(self.alternative_exposure_columns)
            != len(set(self.alternative_exposure_columns))
            or self.exposure_column in self.alternative_exposure_columns
        ):
            raise ValueError("landmark alternative exposure columns must be unique")
        separate = [model.column for model in self.separate_exposure_models]
        competing = {
            self.exposure_column, self.outcome_column, self.outcome_time_column,
            self.observation_duration_column, *self.required_adjustment_columns,
            *self.alternative_exposure_columns,
            *((self.dependence.group_source,) if self.dependence else ()),
        }
        if len(separate) != len(set(separate)) or competing.intersection(separate):
            raise ValueError("separate landmark models require distinct exposure columns")
        contrast_products = [
            value
            for value in self.plan_outputs
            if value.startswith("table:") and "contrast" in value.partition(":")[2]
        ]
        if len(contrast_products) != 1:
            raise ValueError(
                "landmark spline authority requires one typed contrasts table"
            )
        if len(self._table_products_containing("curve")) != 1:
            raise ValueError("landmark spline authority requires one typed curve table")
        if len(self._table_products_containing("linear", "sensitivity")) != 1:
            raise ValueError(
                "landmark spline authority requires one typed linear-sensitivity table"
            )
        receipt_products = [
            value for value in self.plan_outputs if value.startswith("log:")
        ]
        if len(receipt_products) != 1:
            raise ValueError("landmark spline authority requires one typed receipt log")
        definition_products = self._table_products_containing(
            "exposure", "definition", "sensitivity"
        )
        if bool(self.alternative_exposure_columns) != bool(definition_products):
            raise ValueError(
                "landmark alternative exposures require one definition-sensitivity table"
            )
        if len(definition_products) > 1:
            raise ValueError(
                "landmark spline authority permits one definition-sensitivity table"
            )
        reporting_products = (
            self.adjusted_absolute_risk_product,
            self.population_flow_product,
            self.variable_opportunity_sensitivity_product,
        )
        if self.schema_version.endswith("/1"):
            if any(value is not None for value in reporting_products):
                raise ValueError(
                    "landmark spline v1 authority cannot declare v2 reporting products"
                )
        else:
            if (
                self.adjusted_absolute_risk_product is None
                or self.population_flow_product is None
            ):
                raise ValueError(
                    "landmark spline v2 authority requires adjusted-risk and population-flow products"
                )
            declared = set(self.plan_outputs)
            missing_reporting = sorted(
                value for value in reporting_products if value is not None and value not in declared
            )
            if missing_reporting:
                raise ValueError(
                    "landmark spline reporting products must be declared in plan_outputs"
                )
            if any(
                value is not None and not value.startswith("table:")
                for value in reporting_products
            ):
                raise ValueError(
                    "landmark spline reporting products must be typed tables"
                )
            values = [value for value in reporting_products if value is not None]
            if len(values) != len(set(values)):
                raise ValueError("landmark spline reporting products must be unique")
        if self.schema_version.endswith(("/1", "/2")):
            if self.dependence is not None:
                raise ValueError(
                    "landmark spline v1/v2 authority cannot declare repeated-unit dependence"
                )
        elif self.schema_version.endswith(("/3", "/4")) and self.dependence is None:
            raise ValueError(
                "landmark spline v3/v4 authority requires a cluster-robust dependence contract"
            )
        roster = self.plan_bound_adjustment_roster
        if self.schema_version.endswith("/5"):
            if roster is None:
                raise ValueError(
                    "landmark spline v5 authority requires a plan-bound adjustment roster"
                )
        elif roster is not None:
            raise ValueError(
                "landmark spline v1-v4 contracts name their roster before planning"
            )
        if roster is not None:
            design_columns = {
                self.exposure_column,
                self.outcome_column,
                self.outcome_time_column,
                self.observation_duration_column,
                *self.alternative_exposure_columns,
                *separate,
                *((self.dependence.group_source,) if self.dependence is not None else ()),
            }
            if set(roster.admissible_columns) & design_columns:
                raise ValueError(
                    "plan-bound adjustment domain overlaps the signed design columns"
                )
            if not roster.sealed:
                if self.required_adjustment_columns or self.categorical_adjustment_columns:
                    raise ValueError(
                        "an unsealed plan-bound contract cannot name adjustment columns"
                    )
            else:
                if not set(self.required_adjustment_columns).issubset(
                    roster.admissible_columns
                ):
                    raise ValueError(
                        "sealed adjustment columns must come from the admissible domain"
                    )
                expected_categorical = tuple(
                    column
                    for column in self.required_adjustment_columns
                    if column in set(roster.admissible_categorical_columns)
                )
                if self.categorical_adjustment_columns != expected_categorical:
                    raise ValueError(
                        "sealed categorical adjustment columns must follow the domain encoding"
                    )
        self._verify_digest()
        return self

    @property
    def adjustment_roster_sealed(self) -> bool:
        roster = self.plan_bound_adjustment_roster
        return roster is None or roster.sealed

    def _require_sealed_roster(self) -> None:
        if not self.adjustment_roster_sealed:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline authority has not sealed its Planner-selected "
                "adjustment roster; seal it from the reviewed plan before binding, "
                "validating, or executing"
            )

    def _signed_primary_roster(self, step: AnalysisStep) -> tuple[str, ...]:
        """Recover the roster a signed primary carries in its exact input order.

        ``bind_plan`` writes ``[cohort, *required_columns]`` where the adjustment
        columns sit between the four fixed source columns and the alternative-
        exposure / dependence tail; the plan-bound domain excludes every one of
        those, so the slice is exact.
        """

        inputs = [str(value) for value in step.inputs]
        fixed = [
            self.exposure_column,
            self.outcome_column,
            self.outcome_time_column,
            self.observation_duration_column,
        ]
        tail = [
            *self.alternative_exposure_columns,
            *((self.dependence.group_source,) if self.dependence is not None else ()),
        ]
        if (
            len(inputs) < 1 + len(fixed) + len(tail)
            or inputs[1 : 1 + len(fixed)] != fixed
            or (tail and inputs[len(inputs) - len(tail) :] != tail)
        ):
            raise CurrentCaseScientificAuthorityError(
                "landmark spline signed primary inputs do not carry the sealed roster"
            )
        return tuple(inputs[1 + len(fixed) : len(inputs) - len(tail)])

    def seal_adjustment_roster(self, plan: AnalysisPlan) -> "LandmarkSplineRuntimeAuthority":
        """Re-sign the contract with the primary model's adjustment roster.

        Exact and already-sealed contracts return themselves. A draft plan
        contributes its sole primary model requirement's covariates; a saved
        signed plan contributes the roster its primary inputs carry, so resume
        re-seals to the digest already recorded in the plan.
        """

        roster = self.plan_bound_adjustment_roster
        if roster is None or roster.sealed:
            return self
        primary = [step for step in plan.steps if step.planned_analysis_role == "primary"]
        if len(primary) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline authority requires exactly one primary step"
            )
        step = primary[0]
        if step.method == self.plan_method:
            proposal = plan.adjustment_proposal
            selected = (
                tuple(str(value) for value in proposal.covariates)
                if proposal is not None and proposal.source_step_id == step.step_id
                else self._signed_primary_roster(step)
            )
        else:
            requirement = sole_primary_model_requirement(step)
            if requirement is None or requirement.covariates is None:
                raise CurrentCaseScientificAuthorityError(
                    "landmark spline primary declares no adjustment roster to seal"
                )
            selected = tuple(str(value) for value in requirement.covariates)
        if len(selected) != len(set(selected)):
            raise CurrentCaseScientificAuthorityError(
                "landmark spline Planner roster repeats a covariate"
            )
        outside = [name for name in selected if name not in set(roster.admissible_columns)]
        if outside:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline Planner roster leaves the sealed admissible "
                "adjustment domain: " + ", ".join(outside)
            )
        body = self.model_dump(mode="json", exclude={"execution_contract_sha256"})
        body["required_adjustment_columns"] = list(selected)
        body["categorical_adjustment_columns"] = [
            name for name in selected if name in set(roster.admissible_categorical_columns)
        ]
        body["plan_bound_adjustment_roster"] = {
            **body["plan_bound_adjustment_roster"],
            "sealed": True,
        }
        sealed = build_current_case_scientific_runtime_authority(body)
        assert isinstance(sealed, LandmarkSplineRuntimeAuthority)
        return sealed

    def _table_products_containing(self, *tokens: str) -> tuple[str, ...]:
        return tuple(
            value
            for value in self.plan_outputs
            if value.startswith("table:")
            and all(token in value.partition(":")[2] for token in tokens)
        )

    @property
    def required_columns(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    self.exposure_column,
                    self.outcome_column,
                    self.outcome_time_column,
                    self.observation_duration_column,
                    *self.required_adjustment_columns,
                    *self.alternative_exposure_columns,
                    *(
                        (self.dependence.group_source,)
                        if self.dependence is not None
                        else ()
                    ),
                )
            )
        )

    @property
    def model_complete_case_columns(self) -> tuple[str, ...]:
        """Source columns whose joint completeness defines the signed model fit."""

        return tuple(
            dict.fromkeys(
                (
                    self.exposure_column,
                    self.outcome_column,
                    *self.required_adjustment_columns,
                    *(
                        (self.dependence.group_source,)
                        if self.dependence is not None
                        else ()
                    ),
                )
            )
        )

    @property
    def downstream_parent_product(self) -> str:
        return next(
            value
            for value in self.plan_outputs
            if value.startswith("table:") and "contrast" in value.partition(":")[2]
        )

    @property
    def curve_product(self) -> str:
        return self._table_products_containing("curve")[0]

    @property
    def linear_sensitivity_product(self) -> str:
        return self._table_products_containing("linear", "sensitivity")[0]

    @property
    def receipt_product(self) -> str:
        return next(value for value in self.plan_outputs if value.startswith("log:"))

    @property
    def exposure_definition_sensitivity_product(self) -> str | None:
        products = self._table_products_containing(
            "exposure", "definition", "sensitivity"
        )
        return products[0] if products else None

    def require_functional_form_spec(self, step: AnalysisStep, *, allow_draft_outputs: bool = False) -> FunctionalFormSpec:
        """Validate the target, not the wording of a sensitivity's step id."""

        spec = step.functional_form_spec
        if (
            spec is None or step.method not in RCS_LINEAR_SENSITIVITY_METHODS
            or step.planned_analysis_role != "sensitivity"
            or len(step.sensitivity_spec_ids) != 1
            or step.robustness_replay_spec is not None
            or not step.expected_outputs
            or not step.expected_outputs[0].startswith("table:")
        ):
            raise CurrentCaseScientificAuthorityError(
                "landmark functional-form sensitivity requires one exact target contract"
            )
        continuous = {self.exposure_column, *self.required_adjustment_columns} - set(self.categorical_adjustment_columns)
        if spec.target_column not in continuous:
            raise CurrentCaseScientificAuthorityError("functional-form target is not a continuous governed model term")
        if spec.target_column == self.exposure_column and spec.knot_quantiles != self.spline_knot_quantiles:
            raise CurrentCaseScientificAuthorityError("functional-form projection cannot change the primary spline knots")
        expected_outputs = self.functional_form_outputs(step)
        if tuple(step.expected_outputs) != expected_outputs and not (
            allow_draft_outputs and tuple(step.expected_outputs) == expected_outputs[:1]
        ):
            raise CurrentCaseScientificAuthorityError(
                "functional-form sensitivity requires reviewed curve/contrast products; revise the complete plan"
            )
        return spec

    def functional_form_outputs(self, step: AnalysisStep) -> tuple[str, ...]:
        if step.functional_form_spec is None or not step.expected_outputs:
            raise CurrentCaseScientificAuthorityError("functional-form output has no exact target")
        # Both targets publish effect tables. A covariate target refits; the
        # exposure target projects the already sealed linear term onto the same
        # primary grid. Neither may leave the article figure without a
        # comparable specification contrast, because a one-row diagnostic cannot
        # bind the display owner's contrast panel.
        return functional_form_products(step.expected_outputs[0], include_effects=True)

    def functional_form_effect_parents(self, steps, *, consumer: AnalysisStep) -> tuple[AnalysisStep, ...]:
        """Select declared covariate refits; their effects must precede this consumer."""

        positions = {step.step_id: index for index, step in enumerate(steps)}
        if consumer.step_id not in positions or len(positions) != len(steps):
            raise CurrentCaseScientificAuthorityError("functional-form dependency step identity is ambiguous")
        parents = []
        for parent in steps:
            if parent.functional_form_spec is None or parent.functional_form_spec.target_column == self.exposure_column:
                continue
            self.require_functional_form_spec(parent)
            if positions[parent.step_id] >= positions[consumer.step_id]:
                raise CurrentCaseScientificAuthorityError("functional-form effect producer must precede robustness consumption")
            parents.append(parent)
        spec_ids = [parent.sensitivity_spec_ids[0] for parent in parents]
        products = [key for parent in parents for key in parent.expected_outputs[1:]]
        if len(set(spec_ids)) != len(spec_ids) or len(set(products)) != len(products):
            raise CurrentCaseScientificAuthorityError("functional-form effect parents repeat a spec or product")
        return tuple(parents)

    def functional_form_inputs(self, step: AnalysisStep, *, cohort_input: str) -> tuple[str, ...]:
        spec = self.require_functional_form_spec(step)
        products = (self.downstream_parent_product, self.linear_sensitivity_product)
        if spec.target_column == self.exposure_column:
            return products
        return (cohort_input, *self.required_columns, *products)

    def separate_model_for_step(self, step_id: str) -> SeparateLandmarkExposure | None:
        return next((model for model in self.separate_exposure_models if model.step_id == step_id), None)

    def for_separate_exposure(self, column: str) -> "LandmarkSplineRuntimeAuthority":
        """Derive the same signed fit for one separately registered exposure."""
        self._require_sealed_roster()
        if not any(model.column == column for model in self.separate_exposure_models):
            raise CurrentCaseScientificAuthorityError("separate landmark exposure lacks signed authority")
        body = self.model_dump(mode="json", exclude={"execution_contract_sha256", "separate_exposure_models"})
        body["exposure_column"] = column
        # Legacy alternate definitions belong to the primary fit alone.
        body["alternative_exposure_columns"] = []
        body["plan_outputs"] = [
            key for key in self.plan_outputs if key != self.exposure_definition_sensitivity_product
        ]
        authority = build_current_case_scientific_runtime_authority(body)
        assert isinstance(authority, LandmarkSplineRuntimeAuthority)
        return authority

    def _separate_exposure_steps(self, cohort_input: str) -> list[AnalysisStep]:
        steps = []
        for model in self.separate_exposure_models:
            authority = self.for_separate_exposure(model.column)
            steps.append(AnalysisStep(
                step_id=model.step_id,
                intent=f"Estimate the separate landmark association of {model.column} with {self.outcome_column}.",
                method=self.plan_method,
                planned_analysis_role=model.role,
                scientific_capability=LANDMARK_SPLINE_ASSOCIATION_CAPABILITY_ID,
                inputs=[cohort_input, *authority.required_columns],
                expected_outputs=[f"{key}__{model.column}" for key in authority.plan_outputs],
                icu_rule_refs=[self.plan_rule_ref],
                runtime_outcome_contract=RuntimeOutcomeContract(
                    owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,),
                ),
                model_requirements=[PlannedModelRequirement(
                    requirement_id=model.step_id, outcome=self.outcome_column, outcome_type="binary",
                    method_family="logistic_regression", exposure_source=model.column,
                    analysis_role=model.role, analysis_set="complete_case",
                    covariates=list(self.required_adjustment_columns), dependence=self.dependence,
                )],
            ))
        return steps

    def bind_plan(self, plan: AnalysisPlan) -> AnalysisPlan:
        """Compile the signed deterministic primary into one draft plan.

        The Planner owns the study-specific surrounding design. The caller's
        digest-bound authority owns the exact landmark estimator, columns, and
        products, so copying those coordinates is mechanical wiring rather than
        a new scientific decision.
        """

        self._require_sealed_roster()
        _refuse_missing_category_policy(plan.steps)
        primary = [
            step for step in plan.steps if step.planned_analysis_role == "primary"
        ]
        if len(primary) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline authority requires exactly one primary step"
            )
        candidate = primary[0]
        if primary_binary_effect_measure(candidate) == "risk_ratio":
            # The signed suite is logistic end to end. Replacing a declared
            # risk-ratio model with it would report odds ratios silently.
            raise CurrentCaseScientificAuthorityError(
                "the signed landmark spline suite fits a logistic model and reports "
                "odds ratios only; it cannot report the declared risk ratio",
                reason_code="landmark_spline_risk_ratio_unsupported",
            )
        cohort_input = sole_typed_cohort_input(candidate)
        if not cohort_input:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline primary requires one typed cohort input"
            )
        bound = candidate.model_copy(
            update={
                "method": self.plan_method,
                "intent": self.plan_intent,
                "scientific_capability": LANDMARK_SPLINE_ASSOCIATION_CAPABILITY_ID,
                "runtime_outcome_contract": RuntimeOutcomeContract(
                    owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,)
                ),
                "expected_outputs": list(self.plan_outputs),
                "inputs": [cohort_input, *self.required_columns],
                "model_requirements": [],
                "family_primary_result_requirement": None,
                "icu_rule_refs": list(
                    dict.fromkeys([*candidate.icu_rule_refs, self.plan_rule_ref])
                ),
            }
        )
        generic_parent = "table:adjusted_association_estimates"
        replacement = self.downstream_parent_product
        # Binding expands a reviewed functional-form sensitivity into its curve
        # and contrast products mechanically, but only while binding that step,
        # which happens after this assembly has chosen the composite inputs.
        # Reading the planner's declared list alone would make the article
        # figure's specification-contrast panel depend on the planner repeating
        # names the host derives anyway. The guard keeps a malformed target on
        # its existing rejection path instead of failing earlier here.
        expanded_step_products = {
            step.step_id: set(self.functional_form_outputs(step))
            for step in plan.steps
            if step.functional_form_spec is not None
            and step.expected_outputs
            and str(step.expected_outputs[0]).startswith("table:")
        }
        declared_products = (
            {product for step in plan.steps for product in step.expected_outputs}
            | set(self.plan_outputs)
            | {
                product
                for products in expanded_step_products.values()
                for product in products
            }
        )
        # The measurement audit's typed spec names its process table; a
        # template's own product id must not hide it from the composite.
        typed_process_products = typed_measurement_process_products(plan.steps)
        measurement_products = [
            product
            for product in declared_products
            if product.partition(":")[0] == "table"
            and (
                product in typed_process_products
                or product.partition(":")[2]
                in CANONICAL_MEASUREMENT_PROCESS_PRODUCT_IDS
            )
        ]
        sensitivity_contrast_products = [
            product
            for product in declared_products
            if product.partition(":")[0] == "table"
            and product.partition(":")[2].endswith("_exposure_contrasts")
            and (
                "robustness" in product.partition(":")[2]
                or "sensitivity" in product.partition(":")[2]
            )
            and any(
                step.planned_analysis_role == "sensitivity"
                and step.method in RCS_LINEAR_SENSITIVITY_METHODS
                and product
                in expanded_step_products.get(
                    step.step_id,
                    {str(output) for output in step.expected_outputs},
                )
                for step in plan.steps
            )
        ]
        composite_inputs: tuple[str, ...] | None = None
        if (
            self.adjusted_absolute_risk_product is not None
            and self.adjusted_absolute_risk_product in declared_products
            and "table:robustness_summary" in declared_products
            and len(measurement_products) == 1
            and len(sensitivity_contrast_products) <= 1
        ):
            composite_inputs = (
                self.curve_product,
                self.adjusted_absolute_risk_product,
                *(
                    (sensitivity_contrast_products[0],)
                    if sensitivity_contrast_products
                    else ()
                ),
                "table:robustness_summary",
                measurement_products[0],
            )
        broad_composite_candidates = [
            step
            for step in plan.steps
            if composite_inputs is not None
            and step.planned_analysis_role == "auxiliary"
            and str(step.method or "").strip().lower() == "visualization"
            and "table:robustness_summary" in step.inputs
            and len(step.expected_outputs) == 1
            and step.expected_outputs[0].startswith("figure:")
        ]
        exact_composite_candidates = [
            step
            for step in broad_composite_candidates
            if {
                generic_parent,
                "table:absolute_risk_context",
                "table:robustness_summary",
                measurement_products[0],
            }
            <= set(step.inputs)
        ]
        article_composite_candidates = [
            step
            for step in broad_composite_candidates
            if {
                generic_parent,
                "table:absolute_risk_context",
                "table:robustness_summary",
            }
            <= set(step.inputs)
        ]
        # Only a four-table article display may be rebound as the composite
        # hero.  A dedicated robustness figure also consumes the summary, but
        # promoting it would silently replace that display and leave the
        # actual two-curve display untouched.
        composite_candidates = (
            exact_composite_candidates
            if len(exact_composite_candidates) == 1
            else (
                article_composite_candidates
                if len(article_composite_candidates) == 1
                else []
            )
        )
        composite_step_id = (
            composite_candidates[0].step_id if len(composite_candidates) == 1 else None
        )
        robustness_steps = [
            step
            for step in plan.steps
            if step.planned_analysis_role == "sensitivity"
            and step.robustness_replay_spec is not None
        ]
        signed_robustness_spec_ids = {
            spec_id
            for step in robustness_steps
            for spec_id in step.sensitivity_spec_ids
        }
        robustness_specs = list(plan.robustness_specs)
        all_complete_case_specs = [
            spec
            for spec in robustness_specs
            if spec.axis == "missing"
            and str((spec.missing_override or {}).get("strategy") or "").strip().lower()
            == "complete_case"
        ]
        referenced_complete_case_specs = [
            spec
            for spec in all_complete_case_specs
            if spec.spec_id in signed_robustness_spec_ids
        ]
        if not referenced_complete_case_specs:
            legacy_missingness_steps = [
                step
                for step in robustness_steps
                if any(
                    token in _normalise(spec_id)
                    for spec_id in step.sensitivity_spec_ids
                    for token in ("missing", "complete_case")
                )
            ]
            if (
                len(all_complete_case_specs) == 1
                and len(robustness_steps) == 1
                and legacy_missingness_steps == robustness_steps
            ):
                exact_spec_id = all_complete_case_specs[0].spec_id
                migrated = robustness_steps[0].model_copy(
                    update={
                        "sensitivity_spec_ids": list(
                            dict.fromkeys(
                                [
                                    *robustness_steps[0].sensitivity_spec_ids,
                                    exact_spec_id,
                                ]
                            )
                        )
                    }
                )
                plan = plan.model_copy(
                    update={
                        "steps": [
                            migrated if step is robustness_steps[0] else step
                            for step in plan.steps
                        ]
                    }
                )
                robustness_steps = [migrated]
                signed_robustness_spec_ids.add(exact_spec_id)
        if signed_robustness_spec_ids:
            complete_case_specs = [
                spec
                for spec in robustness_specs
                if spec.spec_id in signed_robustness_spec_ids
                and spec.axis == "missing"
                and str((spec.missing_override or {}).get("strategy") or "")
                .strip()
                .lower()
                == "complete_case"
            ]
            if len(complete_case_specs) != 1:
                raise CurrentCaseScientificAuthorityError(
                    "landmark spline robustness projection requires exactly one "
                    "referenced complete-case specification"
                )
            complete_case_spec = complete_case_specs[0]
            override = dict(complete_case_spec.missing_override or {})
            override["variables"] = list(self.model_complete_case_columns)
            robustness_specs = [
                (
                    replace(spec, missing_override=override)
                    if spec is complete_case_spec
                    else spec
                )
                for spec in robustness_specs
            ]
        separate_steps = {step.step_id: step for step in self._separate_exposure_steps(cohort_input)}
        steps: list[AnalysisStep] = []
        for step in plan.steps:
            if step is candidate:
                steps.append(bound)
                steps.extend(separate_steps.values())
                continue
            if step.step_id in separate_steps:
                if step != separate_steps[step.step_id]:
                    raise CurrentCaseScientificAuthorityError("plan step conflicts with a signed separate exposure")
                continue
            if (
                step.method == "primary_population_absolute_risk_context"
                and (generic_parent in step.inputs or self.linear_sensitivity_product in step.inputs)
            ):
                population_inputs = self.absolute_risk_population_inputs(cohort_input)
                steps.append(step.model_copy(update={
                    "inputs": list(population_inputs),
                    "input_consumption_contracts": [
                        ArtifactConsumptionContract(input_key=key, mode="all_rows")
                        for key in population_inputs if ":" in key
                    ],
                    "runtime_outcome_contract": RuntimeOutcomeContract(
                        owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,)
                    ),
                    "icu_rule_refs": list(dict.fromkeys([*step.icu_rule_refs, self.plan_rule_ref])),
                }))
                continue
            if composite_step_id is not None and step.step_id == composite_step_id:
                assert composite_inputs is not None
                figure_output = step.expected_outputs[0]
                steps.append(
                    step.model_copy(
                        update={
                            "inputs": list(composite_inputs),
                            "input_consumption_contracts": [
                                ArtifactConsumptionContract(
                                    input_key=input_key, mode="all_rows"
                                )
                                for input_key in composite_inputs
                            ],
                            "figure_panels": [
                                panel.bind(figure_output=figure_output)
                                for panel in landmark_association_composite_panels(
                                    composite_inputs,
                                    measurement_process_products=(
                                        typed_process_products
                                    ),
                                )
                            ],
                        }
                    )
                )
                continue
            inherited_binary_sensitivity = (
                step.scientific_capability
                == ASSOCIATION_BINARY_SENSITIVITY_CAPABILITY_ID
                and generic_parent in step.inputs
            )
            functional_form = (
                step.functional_form_spec is not None or step.method in RCS_LINEAR_SENSITIVITY_METHODS
            )
            if inherited_binary_sensitivity and not functional_form:
                raise CurrentCaseScientificAuthorityError(
                    "landmark spline cannot reuse its nonlinear exposure result for another sensitivity method",
                    reason_code="landmark_spline_binary_sensitivity_unsupported",
                )
            signed_robustness_projection = (
                step.planned_analysis_role == "sensitivity"
                and step.robustness_replay_spec is not None
            )
            signed_result_projection = functional_form or signed_robustness_projection
            if functional_form:
                # Mechanical product expansion occurs only before plan review.
                self.require_functional_form_spec(step, allow_draft_outputs=True)
                step = step.model_copy(update={"expected_outputs": list(self.functional_form_outputs(step))})
            inputs = [
                replacement if value == generic_parent else value
                for value in step.inputs
            ]
            if signed_result_projection:
                # Only an exact exposure check may project the primary fits.
                # A covariate-form check retains the same cohort and complete
                # model inputs so its own estimator must actually refit.
                inputs = list(self.functional_form_inputs(step, cohort_input=cohort_input)) if functional_form else [replacement, self.linear_sensitivity_product]
            contracts = [
                (
                    item.model_copy(update={"input_key": replacement})
                    if item.input_key == generic_parent
                    else item
                )
                for item in step.input_consumption_contracts
            ]
            figure_panels = [
                (
                    panel.model_copy(
                        update={
                            "source_products": [
                                (
                                    replacement
                                    if value == generic_parent
                                    else value
                                )
                                for value in panel.source_products
                            ]
                        }
                    )
                    if generic_parent in panel.source_products
                    else panel
                )
                for panel in step.figure_panels
            ]
            if signed_result_projection:
                contracts = [
                    ArtifactConsumptionContract(input_key=input_key, mode="all_rows")
                    for input_key in inputs if ":" in input_key
                ]
            steps.append(
                step.model_copy(
                    update={
                        "inputs": list(dict.fromkeys(inputs)),
                        "input_consumption_contracts": contracts,
                        "figure_panels": figure_panels,
                        "icu_rule_refs": list(dict.fromkeys([*step.icu_rule_refs, self.plan_rule_ref])) if functional_form else step.icu_rule_refs,
                        # The binary-sensitivity capability is closed over the
                        # generic adjusted-association parent.  Rebinding that
                        # edge to the signed landmark products invalidates the
                        # inherited declaration; execution authority now comes
                        # from this signed runtime owner instead.
                        "scientific_capability": (
                            None
                            if signed_result_projection
                            else step.scientific_capability
                        ),
                    }
                )
            )
        # The robustness summary consumes covariate-form effect products.  A
        # planner may emit the reviewed producer after that consumer, so bind
        # the dependency in execution order before wiring its typed inputs.
        robustness_positions = [
            index
            for index, step in enumerate(steps)
            if step.planned_analysis_role == "sensitivity"
            and step.robustness_replay_spec is not None
        ]
        if robustness_positions:
            first_robustness_index = robustness_positions[0]
            late_effect_producer_positions = [
                index
                for index, step in enumerate(steps)
                if index >= first_robustness_index
                and step.functional_form_spec is not None
                and step.functional_form_spec.target_column != self.exposure_column
            ]
            if late_effect_producer_positions:
                late_effect_producers = [
                    steps[index] for index in late_effect_producer_positions
                ]
                late_positions = set(late_effect_producer_positions)
                reordered = [
                    step for index, step in enumerate(steps) if index not in late_positions
                ]
                insertion_index = next(
                    index
                    for index, step in enumerate(reordered)
                    if step.planned_analysis_role == "sensitivity"
                    and step.robustness_replay_spec is not None
                )
                steps = [
                    *reordered[:insertion_index],
                    *late_effect_producers,
                    *reordered[insertion_index:],
                ]
        for index, step in enumerate(steps):
            if step.planned_analysis_role != "sensitivity" or step.robustness_replay_spec is None:
                continue
            parents = self.functional_form_effect_parents(steps, consumer=step)
            inputs = [replacement, self.linear_sensitivity_product, *(
                key for parent in parents for key in parent.expected_outputs[1:]
            )]
            steps[index] = step.model_copy(update={
                "inputs": inputs,
                "input_consumption_contracts": [
                    ArtifactConsumptionContract(input_key=key, mode="all_rows") for key in inputs
                ],
            })
        update: dict[str, Any] = {"steps": steps, "robustness_specs": robustness_specs}
        # The signed primary carries the exact columns but drops the Planner's
        # model requirement; keep its reviewed rationale and temporal roles as
        # one typed plan record for review, resume, and the executed-run audit.
        draft_requirement = sole_primary_model_requirement(candidate)
        if plan.adjustment_proposal is None and draft_requirement is not None:
            update["adjustment_proposal"] = AdjustmentProposal.from_requirement(
                step_id=candidate.step_id, requirement=draft_requirement
            )
        return plan.model_copy(update=update)

    def absolute_risk_population_inputs(self, cohort_input: str) -> tuple[str, ...]:
        return (cohort_input, *self.required_columns, self.linear_sensitivity_product)

    def governed_step(self, plan: AnalysisPlan) -> AnalysisStep:
        self._require_sealed_roster()
        primary = [
            step for step in plan.steps if step.planned_analysis_role == "primary"
        ]
        if len(primary) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline authority requires exactly one primary step"
            )
        step = primary[0]
        issues: list[str] = []
        if step.method != self.plan_method:
            issues.append("method")
        if step.intent != self.plan_intent:
            issues.append("intent")
        if step.scientific_capability != LANDMARK_SPLINE_ASSOCIATION_CAPABILITY_ID:
            issues.append("scientific_capability")
        if step.runtime_outcome_contract is not None and step.runtime_outcome_contract != RuntimeOutcomeContract(
            owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,)
        ):
            issues.append("runtime_outcome_contract")
        if tuple(step.expected_outputs) != self.plan_outputs:
            issues.append("expected_outputs")
        if not set(self.required_columns).issubset(step.inputs):
            issues.append("required_inputs")
        if not sole_typed_cohort_input(step):
            issues.append("typed_cohort_input")
        if step.model_requirements:
            issues.append("model_requirements")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "landmark spline plan drifted from signed authority: "
                + ", ".join(issues)
            )
        self._require_rule_ref(step)
        return step

    def validate_plan(self, plan: AnalysisPlan) -> None:
        self._require_sealed_roster()
        _refuse_missing_category_policy(plan.steps)
        primary = self.governed_step(plan)
        declared = [
            step for step in plan.steps
            if step is not primary and step.method == self.plan_method
        ]
        if declared != self._separate_exposure_steps(sole_typed_cohort_input(primary)):
            raise CurrentCaseScientificAuthorityError("separate exposure steps drifted from signed landmark authority")
        for step in plan.steps:
            if step.planned_analysis_role == "sensitivity" and step.robustness_replay_spec is not None:
                parents = self.functional_form_effect_parents(plan.steps, consumer=step)
                expected_effects = (
                    self.downstream_parent_product, self.linear_sensitivity_product,
                    *(key for parent in parents for key in parent.expected_outputs[1:]),
                )
                contracts = {item.input_key: item.mode for item in step.input_consumption_contracts}
                if tuple(step.inputs) != expected_effects or any(contracts.get(key) != "all_rows" for key in expected_effects):
                    raise CurrentCaseScientificAuthorityError("robustness omits a reviewed covariate-form effect product")
            if step.method == "primary_population_absolute_risk_context":
                expected = self.absolute_risk_population_inputs(sole_typed_cohort_input(primary))
                if tuple(step.inputs) != expected or step.runtime_outcome_contract != RuntimeOutcomeContract(
                    owner_ref=self.plan_rule_ref, outcomes=(self.outcome_column,)
                ) or any(
                    not any(c.input_key == key and c.mode == "all_rows" for c in step.input_consumption_contracts)
                    for key in expected if ":" in key
                ):
                    raise CurrentCaseScientificAuthorityError("absolute-risk population drifted from its primary runtime owner")
                self._require_rule_ref(step)
            if step.functional_form_spec is None and step.method not in RCS_LINEAR_SENSITIVITY_METHODS:
                if (
                    step.planned_analysis_role == "sensitivity" and step.scientific_capability is None
                    and step.robustness_replay_spec is None
                    and set(primary.expected_outputs) & set(step.inputs)
                ):
                    raise CurrentCaseScientificAuthorityError("signed sensitivity has no target-bound execution owner")
                continue
            expected = self.functional_form_inputs(step, cohort_input=sole_typed_cohort_input(primary))
            contracts = {item.input_key: item.mode for item in step.input_consumption_contracts}
            if tuple(step.inputs) != expected or step.scientific_capability is not None or any(
                contracts.get(key) != "all_rows" for key in expected if ":" in key
            ):
                raise CurrentCaseScientificAuthorityError("landmark functional-form inputs drifted from their target contract")
            self._require_rule_ref(step)


class LandmarkSurvivalRuntimeAuthority(_AuthorityBase):
    """Closed fixed-landmark survival suite over one typed cohort.

    The authority chooses no case science. A caller-reviewed protocol supplies
    the time origin, exposure timing rule, endpoint columns, adjustment set and
    output products. The host then performs one deterministic risk-set build,
    Table 1, Kaplan-Meier summary, adjusted Cox fit, PH audit and composite
    figure without routing any of those mechanical operations through a Coder.
    """

    schema_version: Literal["easyicu.landmark_survival_runtime_authority/1"]
    authority_kind: Literal["landmark_survival_suite"]
    dependence: PlannedDependenceRequirement | None = Field(default=None, exclude_if=lambda value: value is None)
    plan_method: Literal["signed_landmark_survival_suite"]
    plan_intent: str = Field(min_length=1)
    plan_outputs: tuple[str, ...]
    development_execution_only_allowed: bool = False
    exposure_status_column: str = Field(min_length=1)
    exposure_onset_column: str = Field(min_length=1)
    #: How the onset column times the exposure.  The Web projection binds every
    #: new suite to the first record of the exposure as present
    #: (``first_truthy_event_time``).  Left out of the signed body while unset,
    #: so a suite signed before it keeps its digest; such a suite timed the
    #: exposure by its first record of any value.
    exposure_onset_representation: Literal["first_truthy_event_time"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    event_column: str = Field(min_length=1)
    followup_time_column: str = Field(min_length=1)
    endpoint_time_origin: str = Field(min_length=1)
    endpoint_censoring_rule: str = Field(min_length=1)
    landmark_hours: float = Field(gt=0)
    endpoint_horizon_days: float = Field(gt=0)
    exposure_window_hours: tuple[float, float]
    prevalent_exposure_cutoff_hours: float
    prevalent_exposure_action: Literal["exclude"]
    exposed_group_label: str = Field(min_length=1)
    comparator_group_label: str = Field(min_length=1)
    analysis_unit_label: str = Field(min_length=1)
    derived_exposure_column: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    derived_event_column: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    derived_time_column: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    adjustment_columns: tuple[str, ...]
    categorical_adjustment_columns: tuple[str, ...]
    table_one_columns: tuple[str, ...]
    estimator: Literal["cox_ph_lifelines_efron"]
    effect_measure: Literal["hazard_ratio"]
    uncertainty_method: Literal["wald_95_ci"]
    proportional_hazards_diagnostic: Literal["schoenfeld_residual_test"]
    proportional_hazards_alpha: float = Field(gt=0, lt=1)
    proportional_hazards_policy: Literal["report_only", "block_paper_authorization"]
    non_ph_alternative: Literal["unadjusted_rmst_difference"] | None = None
    time_varying_effect_method: Literal["piecewise_time_varying_cox"] | None = None
    time_varying_interval_cutpoints_days: tuple[float, ...] = ()
    #: Omit the default from existing signed bodies to preserve their digest.
    time_varying_variance_estimator: TimeVaryingVarianceEstimator | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    interpretation: Literal["descriptive_prognostic_association_not_causal"]
    table_one_product: str = Field(pattern=r"^table:[a-z][a-z0-9_]{0,79}$")
    risk_set_product: str = Field(pattern=r"^table:[a-z][a-z0-9_]{0,79}$")
    km_product: str = Field(pattern=r"^table:[a-z][a-z0-9_]{0,79}$")
    cox_product: str = Field(pattern=r"^table:[a-z][a-z0-9_]{0,79}$")
    ph_product: str = Field(pattern=r"^table:[a-z][a-z0-9_]{0,79}$")
    rmst_product: str | None = Field(
        default=None,
        pattern=r"^table:[a-z][a-z0-9_]{0,79}$",
    )
    time_varying_cox_product: str | None = Field(
        default=None,
        pattern=r"^table:[a-z][a-z0-9_]{0,79}$",
    )
    #: The prespecified sensitivity analysis of the prevalence definition:
    #: its rule, the hours that rule gives for this exposure window, its table
    #: and the outcome-blind table of the exposed group's first-record hours.
    #: Declared together and left out of the signed body while unset, so a
    #: suite signed before them keeps its digest.
    prevalence_sensitivity_rule: (
        Literal["whole_hours_at_quarter_and_half_of_exposure_window"] | None
    ) = Field(default=None, exclude_if=lambda value: value is None)
    prevalence_sensitivity_cutoffs_hours: tuple[float, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    prevalence_sensitivity_product: str | None = Field(
        default=None,
        pattern=r"^table:[a-z][a-z0-9_]{0,79}$",
        exclude_if=lambda value: value is None,
    )
    exposure_onset_hours_product: str | None = Field(
        default=None,
        pattern=r"^table:[a-z][a-z0-9_]{0,79}$",
        exclude_if=lambda value: value is None,
    )
    #: The suite's own availability audit of its sealed source columns.  Left
    #: out of the signed body while unset, so a suite signed before it keeps
    #: its digest; the Web projection declares it for every new suite.
    measurement_audit_product: str | None = Field(
        default=None,
        pattern=r"^table:[a-z][a-z0-9_]{0,79}$",
        exclude_if=lambda value: value is None,
    )
    receipt_product: str = Field(pattern=r"^log:[a-z][a-z0-9_]{0,79}$")
    figure_product: str = Field(pattern=r"^figure:[a-z][a-z0-9_]{0,79}$")

    @property
    def interval_variance_estimator(self) -> TimeVaryingVarianceEstimator:
        return self.time_varying_variance_estimator or DEFAULT_TIME_VARYING_VARIANCE

    @model_validator(mode="after")
    def _closed_contract(self) -> "LandmarkSurvivalRuntimeAuthority":
        window_start, window_end = self.exposure_window_hours
        if not (window_start <= self.prevalent_exposure_cutoff_hours < window_end):
            raise ValueError(
                "landmark survival prevalent cutoff must fall inside the exposure window"
            )
        if window_end != self.landmark_hours or window_start >= window_end:
            raise ValueError(
                "landmark survival exposure window must end at the landmark"
            )
        if self.landmark_hours / 24.0 >= self.endpoint_horizon_days:
            raise ValueError(
                "landmark survival landmark must precede the endpoint horizon"
            )
        tau = self.endpoint_horizon_days - self.landmark_hours / 24.0
        cutpoints = self.time_varying_interval_cutpoints_days
        if self.time_varying_effect_method is None:
            if cutpoints or self.time_varying_cox_product is not None:
                raise ValueError(
                    "landmark survival time-varying fields require a declared method"
                )
        elif (
            not cutpoints
            or tuple(sorted(set(cutpoints))) != cutpoints
            or cutpoints[0] <= 0
            or cutpoints[-1] >= tau
            or self.time_varying_cox_product is None
        ):
            raise ValueError(
                "landmark survival time-varying intervals must be increasing inside follow-up"
            )
        sensitivity = (
            self.prevalence_sensitivity_rule,
            self.prevalence_sensitivity_cutoffs_hours,
            self.prevalence_sensitivity_product,
            self.exposure_onset_hours_product,
        )
        if any(value is None for value in sensitivity) != all(
            value is None for value in sensitivity
        ):
            raise ValueError(
                "landmark survival prevalence sensitivity fields are declared together"
            )
        if self.prevalence_sensitivity_rule == PREVALENCE_SENSITIVITY_RULE and (
            not self.prevalence_sensitivity_cutoffs_hours
            or self.prevalence_sensitivity_cutoffs_hours
            != prevalence_sensitivity_cutoffs_hours(window_end)
            or self.prevalence_sensitivity_cutoffs_hours[0]
            <= self.prevalent_exposure_cutoff_hours
        ):
            raise ValueError(
                "landmark survival prevalence sensitivity hours must follow their rule"
            )
        source_columns = (
            self.exposure_status_column,
            self.exposure_onset_column,
            self.event_column,
            self.followup_time_column,
            *self.adjustment_columns,
        )
        if len(source_columns) != len(set(source_columns)):
            raise ValueError("landmark survival source columns must be unique")
        if len(self.adjustment_columns) != len(set(self.adjustment_columns)):
            raise ValueError("landmark survival adjustment columns must be unique")
        if not set(self.categorical_adjustment_columns).issubset(
            self.adjustment_columns
        ):
            raise ValueError(
                "landmark survival categorical adjustments must be adjusted columns"
            )
        if not set(self.table_one_columns).issubset(self.adjustment_columns):
            raise ValueError(
                "landmark survival Table 1 columns must come from the adjustment set"
            )
        derived = {
            self.derived_exposure_column,
            self.derived_event_column,
            self.derived_time_column,
        }
        if len(derived) != 3 or derived & set(source_columns):
            raise ValueError(
                "landmark survival derived columns must be distinct from source columns"
            )
        products = (
            self.table_one_product,
            self.risk_set_product,
            self.km_product,
            self.cox_product,
            self.ph_product,
            *((self.rmst_product,) if self.rmst_product is not None else ()),
            *(
                (self.time_varying_cox_product,)
                if self.time_varying_cox_product is not None
                else ()
            ),
            *(
                (self.prevalence_sensitivity_product, self.exposure_onset_hours_product)
                if self.prevalence_sensitivity_product is not None
                else ()
            ),
            *(
                (self.measurement_audit_product,)
                if self.measurement_audit_product is not None
                else ()
            ),
            self.receipt_product,
            self.figure_product,
        )
        if len(products) != len(set(products)):
            raise ValueError("landmark survival output products must be unique")
        if self.plan_outputs != products:
            raise ValueError(
                "landmark survival plan outputs must equal the owned products"
            )
        self._verify_digest()
        return self

    @property
    def required_columns(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    self.exposure_status_column,
                    self.exposure_onset_column,
                    self.event_column,
                    self.followup_time_column,
                    *self.adjustment_columns,
                    *((self.dependence.group_source,) if self.dependence is not None else ()),
                )
            )
        )

    def bind_plan(self, plan: AnalysisPlan) -> AnalysisPlan:
        """Compile the signed survival analysis and its source-bound renderer."""

        primary = [
            step for step in plan.steps if step.planned_analysis_role == "primary"
        ]
        if len(primary) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark survival authority requires exactly one primary step"
            )
        candidate = primary[0]
        # The run input is already a digest-sealed cohort, but typed DAG inputs
        # still require a declared producer.  Publish that existing authority
        # through the generic host cohort materializer instead of pretending
        # the scientific suite produced its own input or asking a Coder to copy
        # bytes.  The host materializer recognises this exact product contract.
        cohort_input = "table:analysis_cohort"
        cohort_owner = AnalysisStep.model_validate(
            {
                "step_id": "00_host_bound_analysis_cohort",
                "planned_analysis_role": "auxiliary",
                "intent": "Bind the locked run cohort as the analysis row authority.",
                "inputs": [],
                "expected_outputs": [cohort_input],
                "method": "host_materialized_locked_cohort",
            }
        )
        bound = candidate.model_copy(
            update={
                "planned_analysis_role": "primary",
                "method": self.plan_method,
                "intent": self.plan_intent,
                "inputs": [cohort_input, *self.required_columns],
                "expected_outputs": list(self.analysis_plan_outputs),
                "scientific_capability": None,
                "model_requirements": [],
                "family_primary_result_requirement": None,
                "table_one_spec": None,
                "input_consumption_contracts": [],
                "icu_rule_refs": list(
                    dict.fromkeys([*candidate.icu_rule_refs, self.plan_rule_ref])
                ),
                # The sealed event column is the executable endpoint of this
                # suite; review reads it through the same digest-bound ref.
                "runtime_outcome_contract": RuntimeOutcomeContract(
                    owner_ref=self.plan_rule_ref,
                    outcomes=(self.event_column,),
                ),
                "runtime_dependence_contract": (
                    RuntimeDependenceContract(owner_ref=self.plan_rule_ref, dependence=self.dependence)
                    if self.dependence is not None else None
                ),
            }
        )
        figure_owner = AnalysisStep.model_validate(
            {
                "step_id": "02_authority_compiled_survival_figure",
                "planned_analysis_role": "auxiliary",
                "intent": "Render the signed survival evidence suite from its exact result tables.",
                "inputs": list(self.figure_input_products),
                "expected_outputs": [self.figure_product],
                "method": "signed_landmark_survival_figure",
                "input_consumption_contracts": [
                    {"input_key": value, "mode": "all_rows"}
                    for value in self.figure_input_products
                ],
                "icu_rule_refs": [self.plan_rule_ref],
                "figure_panels": [
                    panel.bind(figure_output=self.figure_product).model_dump(
                        mode="json"
                    )
                    for panel in self.figure_panel_templates()
                ],
            }
        )
        return plan.model_copy(update={"steps": [cohort_owner, bound, figure_owner]})

    def figure_panel_templates(self) -> tuple[DeterministicFigurePanelTemplate, ...]:
        """Exact panels of the signed composite figure, by article role.

        Panel b's grammar is decided at execution by the sealed PH policy:
        the constant hazard-ratio forest is withheld when the assumption is
        rejected and replaced by the prespecified interval-specific Cox or
        the PH-free RMST contrast. The plan promises the headline grammar
        and lists exactly those policy alternatives.
        """

        contrast_sources = (
            self.cox_product,
            *((self.rmst_product,) if self.rmst_product is not None else ()),
            *(
                (self.time_varying_cox_product,)
                if self.time_varying_cox_product is not None
                else ()
            ),
        )
        alternatives = (
            *(
                ("time_varying_hazard_ratio_forest",)
                if self.time_varying_cox_product is not None
                else ()
            ),
            *(
                ("rmst_difference_forest",)
                if self.rmst_product is not None
                and self.non_ph_alternative == "unadjusted_rmst_difference"
                else ()
            ),
        )
        return (
            DeterministicFigurePanelTemplate(
                panel_id="a",
                article_role="temporal_absolute_risk",
                chart_type="kaplan_meier_curve",
                source_products=(self.km_product,),
            ),
            DeterministicFigurePanelTemplate(
                panel_id="b",
                article_role="survival_effect",
                chart_type="hazard_ratio_forest",
                source_products=contrast_sources,
                policy_alternative_chart_types=alternatives,
            ),
            DeterministicFigurePanelTemplate(
                panel_id="c",
                article_role="cohort_accounting",
                chart_type="cohort_flow",
                source_products=(self.risk_set_product,),
            ),
            DeterministicFigurePanelTemplate(
                panel_id="d",
                article_role="diagnostics",
                chart_type="schoenfeld_plot",
                source_products=(self.ph_product,),
            ),
        )

    def planning_contract_context(self) -> str:
        """Disclose the sealed suite so a planner can name its owner, not re-derive it."""

        coordinates = {
            "sealed_primary_owner": self.plan_method,
            "exposure_status_column": self.exposure_status_column,
            "exposure_onset_column": self.exposure_onset_column,
            "event_column": self.event_column,
            "followup_time_column": self.followup_time_column,
            "landmark_hours": self.landmark_hours,
            "endpoint_horizon_days": self.endpoint_horizon_days,
            "adjustment_columns": list(self.adjustment_columns),
            "plan_outputs": list(self.plan_outputs),
        }
        if self.exposure_onset_representation is not None:
            coordinates["exposure_onset_representation"] = self.exposure_onset_representation
        if self.prevalence_sensitivity_cutoffs_hours is not None:
            coordinates["prevalence_sensitivity_cutoffs_hours"] = list(
                self.prevalence_sensitivity_cutoffs_hours
            )
        return (
            "CALLER-BOUND LANDMARK SURVIVAL SUITE: the single primary step is "
            "owned by the sealed host suite named in sealed_primary_owner; it "
            "must declare exactly the listed source columns and outputs and "
            "carry no model requirement of its own. The host compiles risk-set "
            "accounting, Table 1, Kaplan-Meier, adjusted Cox, the PH audit and "
            "the composite figure from this contract.\n"
            + json.dumps(coordinates, ensure_ascii=False, sort_keys=True)
        )

    @property
    def analysis_plan_outputs(self) -> tuple[str, ...]:
        return tuple(
            value for value in self.plan_outputs if value != self.figure_product
        )

    @property
    def figure_input_products(self) -> tuple[str, ...]:
        return (
            self.km_product,
            self.cox_product,
            self.risk_set_product,
            self.ph_product,
            *((self.rmst_product,) if self.rmst_product is not None else ()),
            *(
                (self.time_varying_cox_product,)
                if self.time_varying_cox_product is not None
                else ()
            ),
        )

    def development_execution_only_plan(
        self,
        *,
        research_question: str,
    ) -> AnalysisPlan:
        """Mechanically project this complete authority into one dev-only plan."""

        if not self.development_execution_only_allowed:
            raise CurrentCaseScientificAuthorityError(
                "landmark survival authority does not allow execution-only development"
            )
        draft = AnalysisPlan.model_validate(
            {
                "research_question": str(research_question),
                "analysis_type": "survival",
                "endpoint": self.research_context_endpoint().model_dump(mode="json"),
                "steps": [
                    {
                        "step_id": "01_authority_compiled_survival_suite",
                        "planned_analysis_role": "primary",
                        "intent": self.plan_intent,
                        "inputs": ["table:analysis_cohort"],
                        "expected_outputs": list(self.plan_outputs),
                        "method": self.plan_method,
                        "icu_rule_refs": [self.plan_rule_ref],
                    }
                ],
            }
        )
        return self.bind_plan(draft)

    def research_context_endpoint(self) -> EndpointSpec:
        """Project the sealed event/time pair into the shared endpoint contract."""

        return EndpointSpec(
            name=self.event_column,
            kind="time_to_event",
            absence_semantics="absent_row_is_unmeasured",
            levels=[0, 1],
            event_column=self.event_column,
            time_column=self.followup_time_column,
            time_origin=self.endpoint_time_origin,
            censoring_rule=self.endpoint_censoring_rule,
        )

    def governed_step(self, plan: AnalysisPlan) -> AnalysisStep:
        """Return the deterministic analysis owner after validating the suite."""

        if len(plan.execution_steps) != 3:
            raise CurrentCaseScientificAuthorityError(
                "landmark survival suite must have cohort, analysis and figure owners"
            )
        cohort_owners = [
            step
            for step in plan.steps
            if step.method == "host_materialized_locked_cohort"
        ]
        suite_owners = [step for step in plan.steps if step.method == self.plan_method]
        figure_owners = [
            step
            for step in plan.steps
            if step.method == "signed_landmark_survival_figure"
        ]
        if len(cohort_owners) != 1 or len(suite_owners) != 1 or len(figure_owners) != 1:
            raise CurrentCaseScientificAuthorityError(
                "landmark survival plan lacks a unique cohort, analysis or figure owner"
            )
        cohort_owner = cohort_owners[0]
        if cohort_owner.inputs or tuple(cohort_owner.expected_outputs) != (
            "table:analysis_cohort",
        ):
            raise CurrentCaseScientificAuthorityError(
                "landmark survival cohort owner drifted from host materialization"
            )
        step = suite_owners[0]
        issues: list[str] = []
        if step.planned_analysis_role != "primary":
            issues.append("planned_analysis_role")
        if step.method != self.plan_method:
            issues.append("method")
        if step.intent != self.plan_intent:
            issues.append("intent")
        if tuple(step.expected_outputs) != self.analysis_plan_outputs:
            issues.append("expected_outputs")
        if not set(self.required_columns).issubset(step.inputs):
            issues.append("required_inputs")
        if not sole_typed_cohort_input(step):
            issues.append("typed_cohort_input")
        if (
            step.model_requirements
            or step.family_primary_result_requirement is not None
        ):
            issues.append("nested_model_contract")
        if step.table_one_spec is not None:
            issues.append("nested_table_one_contract")
        expected_dependence = (
            RuntimeDependenceContract(owner_ref=self.plan_rule_ref, dependence=self.dependence)
            if self.dependence is not None else None
        )
        if step.runtime_dependence_contract != expected_dependence:
            issues.append("runtime_dependence_contract")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "landmark survival plan drifted from signed authority: "
                + ", ".join(issues)
            )
        self._require_rule_ref(step)
        figure = figure_owners[0]
        expected_contracts = {
            (value, "all_rows") for value in self.figure_input_products
        }
        observed_contracts = {
            (item.input_key, item.mode) for item in figure.input_consumption_contracts
        }
        if (
            tuple(figure.inputs) != self.figure_input_products
            or tuple(figure.expected_outputs) != (self.figure_product,)
            or observed_contracts != expected_contracts
        ):
            raise CurrentCaseScientificAuthorityError(
                "landmark survival figure owner drifted from its signed sources"
            )
        self._require_rule_ref(figure)
        return step

    def governed_figure_step(self, plan: AnalysisPlan) -> AnalysisStep:
        self.governed_step(plan)
        return next(
            step
            for step in plan.steps
            if step.method == "signed_landmark_survival_figure"
        )

    def validate_plan(self, plan: AnalysisPlan) -> None:
        self.governed_step(plan)


class SourceFeasibilityRuntimeAuthority(_AuthorityBase):
    schema_version: Literal["easyicu.source_feasibility_runtime_authority/1"]
    authority_kind: Literal["source_feasibility_fail_closed"]
    plan_method: Literal["signed_source_feasibility_fail_closed"]
    plan_intent: str
    plan_outputs: tuple[str, ...]
    source: str
    audited_window_hours: tuple[Literal[0], Literal[24]]
    decision: Literal["fail_closed"]
    reason_code: Literal["H2_VERIFIED_NON_USE_UNAVAILABLE"]
    verified_non_use_available: Literal[False]
    binary_control_arm_authorized: Literal[False]
    causal_contrast_authorized: Literal[False]
    forbidden_plan_tokens: tuple[str, ...]
    future_design_authorized: Literal[False]

    @model_validator(mode="after")
    def _closed_contract(self) -> "SourceFeasibilityRuntimeAuthority":
        if not self.forbidden_plan_tokens:
            raise ValueError("source feasibility authority needs forbidden plan tokens")
        if len(self.forbidden_plan_tokens) != len(set(self.forbidden_plan_tokens)):
            raise ValueError("source feasibility forbidden tokens must be unique")
        self._verify_digest()
        return self

    @property
    def formal_result_scope(self) -> str:
        """The run-context scope this authority projects (``UserPreferences``)."""

        return "source_feasibility_fail_closed"

    def planning_contract_context(self) -> str:
        """Disclose the sealed decision so the Planner never drafts a contrast."""

        payload = {
            "sealed_owner": self.plan_method,
            "plan_intent": self.plan_intent,
            "plan_outputs": list(self.plan_outputs),
            "source": self.source,
            "audited_window_hours": list(self.audited_window_hours),
            "decision": self.decision,
            "reason_code": self.reason_code,
            "forbidden_plan_tokens": list(self.forbidden_plan_tokens),
        }
        return (
            "CALLER-BOUND SOURCE FEASIBILITY DECISION: the reviewed protocol "
            "found the requested treatment contrast not identifiable from the "
            "current source capture, so the only current-run result is the "
            "signed fail-closed feasibility decision. Plan no control arm, "
            "weighting, matching, or effect estimate; the host executes the "
            "sealed owner. Coordinates (JSON): "
            + json.dumps(payload, sort_keys=True)
        )

    def governed_step(self, plan: AnalysisPlan) -> AnalysisStep:
        if len(plan.execution_steps) != 1:
            raise CurrentCaseScientificAuthorityError(
                "source feasibility-only plan contains forbidden additional steps"
            )
        owners = [step for step in plan.steps if step.method == self.plan_method]
        if len(owners) != 1:
            raise CurrentCaseScientificAuthorityError(
                "source feasibility authority requires exactly one fail-closed owner"
            )
        if any(step.planned_analysis_role == "primary" for step in plan.steps):
            raise CurrentCaseScientificAuthorityError(
                "source feasibility-only plan must not declare a primary effect step"
            )
        step = owners[0]
        issues: list[str] = []
        if step.intent != self.plan_intent:
            issues.append("intent")
        if tuple(step.expected_outputs) != self.plan_outputs:
            issues.append("expected_outputs")
        if (
            step.model_requirements
            or step.family_primary_result_requirement is not None
        ):
            issues.append("effect_model_contract")
        if issues:
            raise CurrentCaseScientificAuthorityError(
                "source feasibility plan drifted from signed authority: "
                + ", ".join(issues)
            )
        self._require_rule_ref(step)
        forbidden = set(self.forbidden_plan_tokens)
        for candidate in plan.execution_steps:
            if candidate is step:
                # The signed owner uses negated phrases such as "no effect estimate".
                # Its fields were already checked for exact equality above, so scan
                # only additional steps for prohibited work.
                continue
            fields = (
                candidate.method,
                candidate.intent,
                *candidate.expected_outputs,
            )
            observed = {_normalise(value) for value in fields if value}
            for value in observed:
                if any(
                    token == value
                    or value.startswith(token + "_")
                    or value.endswith("_" + token)
                    or ("_" + token + "_") in ("_" + value + "_")
                    for token in forbidden
                ):
                    raise CurrentCaseScientificAuthorityError(
                        "source feasibility-only plan requested a forbidden current-run "
                        f"action: {value}"
                    )
        return step

    def validate_plan(self, plan: AnalysisPlan) -> None:
        self.governed_step(plan)

    def development_execution_only_plan(
        self,
        *,
        research_question: str,
    ) -> AnalysisPlan:
        """Project the sealed non-identifiability decision without a Planner."""

        plan = AnalysisPlan.model_validate(
            {
                "research_question": str(research_question),
                "analysis_type": "causal_inference",
                "steps": [
                    {
                        "step_id": "00_authority_compiled_source_feasibility",
                        "planned_analysis_role": "auxiliary",
                        "intent": self.plan_intent,
                        "inputs": [],
                        "expected_outputs": list(self.plan_outputs),
                        "method": self.plan_method,
                        "icu_rule_refs": [self.plan_rule_ref],
                    }
                ],
            }
        )
        self.validate_plan(plan)
        return plan


CurrentCaseScientificRuntimeAuthority = Annotated[
    Union[
        BaselineAssociationRuntimeAuthority,
        CaseDurationLandmarkAuthority,
        AssociationModelGridRuntimeAuthority,
        LandmarkCategoricalAssociationRuntimeAuthority,
        LandmarkSplineRuntimeAuthority,
        LandmarkSurvivalRuntimeAuthority,
        LandmarkContinuousSurvivalRuntimeAuthority,
        SourceFeasibilityRuntimeAuthority,
        TimeVaryingRuntimeAuthority,
        RmstRuntimeAuthority,
        TargetTrialRuntimeAuthority,
    ],
    Field(discriminator="authority_kind"),
]


def _execution_authority(
    value: CurrentCaseScientificRuntimeAuthority,
) -> CurrentCaseScientificRuntimeAuthority:
    if isinstance(value, (TargetTrialRuntimeAuthority, TimeVaryingRuntimeAuthority)):
        value.require_execution_origin()
    return value


_AUTHORITY_ADAPTER = TypeAdapter(Annotated[
    CurrentCaseScientificRuntimeAuthority, AfterValidator(_execution_authority),
])


def load_current_case_scientific_runtime_authority(
    value: CurrentCaseScientificRuntimeAuthority | Mapping[str, Any],
) -> CurrentCaseScientificRuntimeAuthority:
    if isinstance(
        value,
        (
            BaselineAssociationRuntimeAuthority,
            CaseDurationLandmarkAuthority,
            AssociationModelGridRuntimeAuthority,
            LandmarkCategoricalAssociationRuntimeAuthority,
            LandmarkSplineRuntimeAuthority,
            LandmarkSurvivalRuntimeAuthority,
            LandmarkContinuousSurvivalRuntimeAuthority,
            SourceFeasibilityRuntimeAuthority,
            TimeVaryingRuntimeAuthority,
            RmstRuntimeAuthority,
            TargetTrialRuntimeAuthority,
        ),
    ):
        if isinstance(value, (TargetTrialRuntimeAuthority, TimeVaryingRuntimeAuthority)):
            return _AUTHORITY_ADAPTER.validate_python(value, strict=True)
        return value
    return _AUTHORITY_ADAPTER.validate_json(
        json.dumps(_plain(value), sort_keys=True), strict=True
    )


def build_current_case_scientific_runtime_authority(
    value: Mapping[str, Any],
) -> CurrentCaseScientificRuntimeAuthority:
    body = dict(value)
    if "execution_contract_sha256" in body:
        raise ValueError("execution contract digest is host-generated")
    if body.get("authority_kind") == "association_model_grid":
        variants = body.get("variants")
        if not isinstance(variants, (list, tuple)):
            raise ValueError("association model-grid variants must be a sequence")
        body["variants"] = [
            AssociationModelGridVariant.model_validate_json(
                json.dumps(_plain(item), sort_keys=True), strict=True
            ).model_dump(mode="json")
            for item in variants
        ]
    body["execution_contract_sha256"] = hashlib.sha256(
        _canonical_bytes(body)
    ).hexdigest()
    return load_current_case_scientific_runtime_authority(body)


__all__ = [
    "AssociationModelGridFilter",
    "AssociationModelGridLandmarkFilter",
    "AssociationModelGridLevelFilter",
    "AssociationModelGridNonlinearTerm",
    "AssociationModelGridRuntimeAuthority",
    "AssociationModelGridVariant",
    "CurrentCaseScientificAuthorityError",
    "CurrentCaseScientificRuntimeAuthority",
    "LandmarkCategoricalAssociationRuntimeAuthority",
    "LandmarkSplineRuntimeAuthority",
    "LandmarkSurvivalRuntimeAuthority",
    "PlanBoundAdjustmentRoster",
    "SourceFeasibilityRuntimeAuthority",
    "build_current_case_scientific_runtime_authority",
    "load_current_case_scientific_runtime_authority",
]
