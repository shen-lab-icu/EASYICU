"""Typed, dependency-neutral scientific model-term declarations.

The Planner owns how each exposure and adjustment variable enters a model.
Executors consume this contract; they must not infer categorical treatment,
level ordering, or reference levels from pandas dtypes or column names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import ClassVar, Dict, Iterable, List, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..canonical_json import canonical_sha256
from .dependence import PlannedDependenceRequirement
from .model_tokens import (
    ASSOCIATION_GLM_BINOMIAL_ESTIMATOR,
    ASSOCIATION_LOGIT_ESTIMATOR,
    ASSOCIATION_OLS_ESTIMATOR,
    ASSOCIATION_RR_ESTIMATOR,
)
from .model_tokens import canonical_association_method as _canonical_association_method
from .model_tokens import (
    normalise_model_contract_token as _normalise_model_contract_token,
)


OutcomeType = Literal["binary", "continuous", "free_days", "ordinal", "count"]
SupportConcept = Literal["mech_vent", "vent_ind", "icu_stay", "vaso_ind"]
PROPORTIONAL_ODDS = "statsmodels_ordered_logit"
COUNT_POISSON = "statsmodels_count_poisson"
NEGATIVE_BINOMIAL = "statsmodels_negative_binomial"
OUTCOME_ESTIMATORS = {
    "free_days": (PROPORTIONAL_ODDS,),
    "ordinal": (PROPORTIONAL_ODDS,),
    "count": (COUNT_POISSON, NEGATIVE_BINOMIAL),
}
OUTCOME_RUNTIME_KINDS = {
    PROPORTIONAL_ODDS: "proportional_odds",
    COUNT_POISSON: "count_poisson",
    NEGATIVE_BINOMIAL: "negative_binomial",
}


class FreeDaysDefinition(BaseModel):
    """Complete 24-hour days free of support within [0, horizon].

    Intervals are hours relative to the declared origin, clipped to the
    horizon and unioned before counting. Death at or before the horizon
    overrides support duration. Discharge is not proof of horizon survival.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    horizon_days: int = Field(ge=1, le=365)
    support_concept: SupportConcept | list[SupportConcept]
    death_score: Literal[-1, 0]
    time_origin: Literal["icu_admission"] = "icu_admission"
    intervals_column: ClassVar[str] = "support_intervals"
    death_time_column: ClassVar[str] = "death_hours"
    followup_time_column: ClassVar[str] = "followup_hours"

    @model_validator(mode="after")
    def _closed_support_roster(self):
        if isinstance(self.support_concept, list) and (
            len(self.support_concept) < 2 or len(set(self.support_concept)) != len(self.support_concept)
        ):
            raise ValueError("combined support needs at least two unique concepts")
        return self


class CountDefinition(BaseModel):
    """A rate uses log(exposure time), or an explicitly precomputed log offset.

    A null column explicitly requests counts per observation (unit exposure).
    Model selection is prespecified; dispersion never changes the estimator.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    family: Literal["poisson", "negative_binomial"]
    exposure_column: str | None = Field(default=None, min_length=1)
    offset_scale: Literal["exposure", "log_offset"] = "exposure"


class OutcomeDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    estimand: str = Field(min_length=8, max_length=600)
    free_days: FreeDaysDefinition | None = None
    ordered_levels: list[str] = Field(default_factory=list, max_length=366)
    count: CountDefinition | None = None

    @model_validator(mode="after")
    def _one_outcome(self):
        if not self.estimand.strip():
            raise ValueError("the estimand must be stated")
        declared = sum((self.free_days is not None, bool(self.ordered_levels), self.count is not None))
        if declared == 0:
            # S1446: name the repair. "Declare exactly one" sent a binary step's
            # empty definition round the retry loop; such a step takes null.
            raise ValueError(
                "this outcome_definition declares no free_days, ordered_levels or count definition; "
                "set outcome_definition to null unless outcome_type is free_days, ordinal or count"
            )
        if declared != 1:
            raise ValueError("declare exactly one free_days, ordered_levels, or count definition")
        if self.ordered_levels and (
            len(self.ordered_levels) < 3
            or len(set(self.ordered_levels)) != len(self.ordered_levels)
            or any(not value.strip() for value in self.ordered_levels)
        ):
            raise ValueError("ordinal outcomes require at least three unique ordered levels")
        return self

    def require_type(self, outcome_type: str) -> None:
        active = "free_days" if self.free_days else "count" if self.count else "ordinal"
        if active != outcome_type:
            raise ValueError("outcome_definition must match outcome_type")

    @property
    def estimator(self) -> str:
        if self.count:
            return COUNT_POISSON if self.count.family == "poisson" else NEGATIVE_BINOMIAL
        return PROPORTIONAL_ODDS

    @property
    def input_columns(self) -> tuple[str, ...]:
        if self.free_days:
            return (self.free_days.intervals_column, self.free_days.death_time_column,
                    self.free_days.followup_time_column)
        if self.count and self.count.exposure_column:
            return (self.count.exposure_column,)
        return ()


ModelTermRole = Literal["exposure", "covariate"]
ModelTermCoding = Literal[
    "continuous",
    "binary",
    "categorical",
    "ordinal_linear",
]
ModelTermTransform = Literal[
    "identity",
    "treatment_contrast",
    "declared_level_index",
]


def level_spelling(value: object) -> str:
    """Return the one stable spelling used to bind declared and observed levels."""

    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value).strip()


def level_identity_class(value: object) -> str:
    """The type class a level spelling stands for.

    ``level_spelling`` is deliberately lossy -- it is the *wire* identity, and
    collapsing ``1`` and ``1.0`` is correct because they are the same value.
    Collapsing ``1`` and ``"1"``, or ``True`` and ``"true"``, is not: those are
    two source categories, and treatment coding them as one merges two groups
    into a single contrast with nothing recorded.

    That is not hypothetical for this codebase. ``io.data_converter`` pins
    ``MIXED_TYPE_COLUMNS`` to string precisely because real EHR exports carry
    columns whose object dtype holds both, and a cohort assembled from more
    than one source can reach an executor with the mixture intact.

    Returning a class rather than a richer typed level keeps the declared
    contract, every receipt and every digest byte-identical: the ambiguity is
    detected where declaration meets data, instead of by rewriting the wire
    format of every model term.
    """

    if value is None:
        return "missing"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, float) and value != value:  # NaN
        return "missing"
    if isinstance(value, (int, float)):
        return "numeric"
    if isinstance(value, str):
        return "text"
    return type(value).__name__


class ModelTermSpec(BaseModel):
    """Exactly how one source variable enters a statistical model.

    ``continuous`` is numeric identity coding. ``binary`` and ``categorical``
    use treatment contrasts against an explicit reference. ``ordinal_linear``
    maps the declared ordered levels to ``0..k-1`` and therefore estimates one
    coefficient per declared level increment. No coding has an observed-data
    default.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    role: ModelTermRole
    coding: ModelTermCoding
    levels: Optional[List[str]] = None
    reference_level: Optional[str] = None
    transform: ModelTermTransform

    @field_validator("name")
    @classmethod
    def _nonblank_name(cls, value: str) -> str:
        name = str(value or "").strip()
        if not name:
            raise ValueError("model term name must be non-empty")
        return name

    @field_validator("levels")
    @classmethod
    def _closed_unique_levels(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value is None:
            return None
        levels = [level_spelling(item) for item in value]
        if any(not item for item in levels):
            raise ValueError("model term levels must be non-empty")
        if len(levels) != len(set(levels)):
            raise ValueError("model term levels must be unique")
        return levels

    @field_validator("reference_level")
    @classmethod
    def _normalise_reference(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        reference = level_spelling(value)
        if not reference:
            raise ValueError("model term reference_level must be non-empty")
        return reference

    @model_validator(mode="after")
    def _coding_has_one_exact_shape(self) -> "ModelTermSpec":
        levels = list(self.levels or ())
        if self.coding == "continuous":
            if self.transform != "identity":
                raise ValueError("continuous model terms require transform='identity'")
            if levels or self.reference_level is not None:
                raise ValueError(
                    "continuous model terms cannot declare levels or a reference"
                )
            return self

        if self.coding == "ordinal_linear":
            if self.transform != "declared_level_index":
                raise ValueError(
                    "ordinal_linear model terms require "
                    "transform='declared_level_index'"
                )
            if len(levels) < 2:
                raise ValueError(
                    "ordinal_linear model terms require at least two ordered levels"
                )
            if self.reference_level is not None:
                raise ValueError(
                    "ordinal_linear model terms do not use a reference level"
                )
            return self

        if self.transform != "treatment_contrast":
            raise ValueError(
                f"{self.coding} model terms require transform='treatment_contrast'"
            )
        minimum = 2
        if len(levels) < minimum:
            raise ValueError(
                f"{self.coding} model terms require at least {minimum} levels"
            )
        if self.coding == "binary" and len(levels) != 2:
            raise ValueError("binary model terms require exactly two levels")
        if self.reference_level not in levels:
            raise ValueError(
                "treatment-coded model term reference_level must be one of levels"
            )
        return self

    @property
    def contrast_levels(self) -> tuple[str, ...]:
        """Non-reference levels in the Planner-declared order."""

        return tuple(
            level for level in (self.levels or ()) if level != self.reference_level
        )


def validate_model_term_roster(
    *,
    terms: Optional[Sequence[ModelTermSpec]],
    exposure: str,
    covariates: Optional[Sequence[str]],
) -> tuple[ModelTermSpec, tuple[ModelTermSpec, ...]]:
    """Validate one exposure plus the exact ordered adjustment roster.

    The helper intentionally requires ``terms`` rather than synthesising them
    from names. A names-only legacy plan remains readable, but cannot authorize
    a deterministic scientific fit whose coding was never declared.
    """

    if terms is None:
        raise ValueError("model_terms must explicitly declare variable coding")
    roster = tuple(terms)
    names = [item.name for item in roster]
    if len(names) != len(set(names)):
        raise ValueError("model_terms must not repeat a source variable")
    exposures = [item for item in roster if item.role == "exposure"]
    if len(exposures) != 1 or exposures[0].name != exposure:
        raise ValueError(
            "model_terms must contain exactly one exposure matching exposure_source"
        )
    adjustments = tuple(item for item in roster if item.role == "covariate")
    declared_covariates = tuple(item.name for item in adjustments)
    if covariates is not None and declared_covariates != tuple(covariates):
        raise ValueError(
            "model_terms covariate order must exactly match the declared covariates"
        )
    return exposures[0], adjustments


def serialise_model_terms(terms: Iterable[ModelTermSpec]) -> list[dict[str, object]]:
    """Stable JSON-ready representation shared by scaffolds and receipts."""

    return [term.model_dump(mode="json") for term in terms]


# The v1 planner-owned roster is intentionally narrower than EasyICU's full
# modeling capability.  These are the adjusted-association families whose
# execution contract is currently checked by PrimaryModelContractValidator.
# Survival, prediction, mixed-effects, and clustering methods keep their own
# family-specific plans/contracts until an equally typed validator exists.
ADJUSTED_ASSOCIATION_BINARY_METHOD_FAMILIES = frozenset(
    {
        ASSOCIATION_LOGIT_ESTIMATOR,
        ASSOCIATION_GLM_BINOMIAL_ESTIMATOR,
        ASSOCIATION_RR_ESTIMATOR,
    }
)
ADJUSTED_ASSOCIATION_CONTINUOUS_METHOD_FAMILIES = frozenset(
    {
        ASSOCIATION_OLS_ESTIMATOR,
        "statsmodels_quantreg",
        "statsmodels_quantreg_median_vcov_robust",
    }
)


class AdjustmentProposal(BaseModel):
    """The reviewed primary model's adjustment decisions, retained plan-wide.

    A signed runtime owner (the landmark spline estimator today) replaces the
    generic primary step and its ``model_requirements`` with its own sealed
    contract, which carries the exact columns but not the Planner's confounding
    rationale or the host-proven temporal role of each covariate. Binding
    copies those decisions here, keyed by the step and requirement they came
    from, so plan review, resume, and the executed-run audit read one typed
    record instead of re-deriving it from inputs or prose.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.adjustment_proposal/1"] = "easyicu.adjustment_proposal/1"
    source_step_id: str = Field(min_length=1)
    source_requirement_id: str = Field(min_length=1)
    covariates: List[str] = Field(default_factory=list)
    covariate_rationales: Dict[str, str] = Field(default_factory=dict)
    covariate_temporal_roles: Dict[
        str, Literal["baseline_static", "at_or_before_time_zero"]
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _decisions_cover_the_roster(self) -> "AdjustmentProposal":
        names = [str(value or "").strip() for value in self.covariates]
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("adjustment proposal covariates must be unique non-empty names")
        roster = set(names)
        if set(self.covariate_rationales) - roster or set(self.covariate_temporal_roles) - roster:
            raise ValueError("adjustment proposal decisions must belong to its covariates")
        return self

    @classmethod
    def from_requirement(
        cls, *, step_id: str, requirement: "PlannedModelRequirement"
    ) -> "AdjustmentProposal":
        return cls(
            source_step_id=step_id,
            source_requirement_id=requirement.requirement_id,
            covariates=list(requirement.covariates or ()),
            covariate_rationales=dict(requirement.covariate_rationales),
            covariate_temporal_roles=dict(requirement.covariate_temporal_roles),
        )


class BaselineMissingHandling(BaseModel):
    """How a model keeps rows whose declared covariate was never measured.

    ``explicit_missing_category`` keeps such a row and models "not measured"
    as its own state: a continuous or ordinal covariate is filled with its
    observed median over the fitting rows and gains an unmeasured indicator,
    and a binary or categorical covariate gains an unmeasured level.  Rows
    missing the outcome, the exposure, or any covariate not listed here are
    still dropped, so the complete-case analysis remains a different one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: Literal["explicit_missing_category"] = "explicit_missing_category"
    covariates: List[str] = Field(min_length=1)
    continuous_fill: Literal["observed_median"] = "observed_median"

    @field_validator("covariates")
    @classmethod
    def _exact_unique_names(cls, value: List[str]) -> List[str]:
        names = [str(item or "").strip() for item in value]
        if any(not name for name in names):
            raise ValueError("missing-category covariates must not be blank")
        if len(names) != len(set(names)):
            raise ValueError("missing-category covariates must not repeat a name")
        return names


class PlannedModelRequirement(BaseModel):
    """Planner-owned obligation for a supported adjusted-association model.

    The Planner chooses scientific commitments; validators reconcile emitted contracts
    against this roster, never infer required models from step prose or benchmark vocabulary.
    Ordered, free-day and count endpoints carry estimands and outcome definitions; repeated units
    use the declared dependence contract. This schema does not represent survival, prediction,
    mixed-effects, or clustering contracts.
    """

    model_config = ConfigDict(extra="forbid")

    #: Declared fields only the host writes: whether a covariate keeps its
    #: unmeasured rows is decided from measured missingness, never by a
    #: Planner.  The Planner transport does not offer them, and a Planner
    #: payload that sets one is refused (``agents/plan_payload.py``).
    HOST_OWNED_FIELDS: ClassVar[frozenset[str]] = frozenset({"baseline_missing_handling", "effect_modifiers"})

    requirement_id: str
    outcome: str
    outcome_type: OutcomeType
    outcome_definition: Optional[OutcomeDefinition] = Field(default=None, exclude_if=lambda value: value is None)
    method_family: str
    exposure_source: str
    analysis_role: Literal["primary", "secondary", "sensitivity"]
    analysis_set: Literal["source_aware", "complete_case"]
    required_for_step_success: bool = True
    covariates: Optional[List[str]] = Field(
        default=None,
        description=(
            "The exact adjustment set, or null when the planner did not declare "
            "one. An empty list is a declaration of an unadjusted model, which "
            "is not the same statement as null."
        ),
    )
    optional_covariates: List[str] = Field(
        default_factory=list, exclude_if=lambda value: not value,
        description=(
            "Prespecified logistic fallback only. If the full model is not estimable, "
            "one separate reduced model may omit exactly these covariates on the same rows."
        ),
    )
    covariate_rationales: Dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Planner-owned confounding rationale for each selected covariate. "
            "For an exact user-owned roster this is copied from sealed study "
            "authority; for a Planner-selectable roster it is proposed and "
            "reviewed as part of the complete plan."
        ),
    )
    covariate_temporal_roles: Dict[
        str, Literal["baseline_static", "at_or_before_time_zero"]
    ] = Field(
        default_factory=dict,
        description=(
            "Typed pre-time-zero eligibility for every selected covariate. "
            "Availability alone is not temporal adjustment authority."
        ),
    )
    model_terms: Optional[List[ModelTermSpec]] = Field(
        default=None,
        description=(
            "The exact exposure and covariate coding contract. Legacy plans "
            "without this field remain readable but cannot authorize a "
            "deterministic host fit."
        ),
    )
    effect_modifiers: List[ModelTermSpec] = Field(
        default_factory=list, exclude_if=lambda value: not value,
        description="Host-bound subgroup main effects and exposure interactions in this same model.",
    )
    exposure_levels: Optional[List[str]] = Field(
        default=None,
        description=(
            "The closed, ordered level set of a categorical or ordinal exposure, "
            "or null for a binary or continuous one. Declaring it commits the "
            "model to one contrast per non-reference level."
        ),
    )
    exposure_reference_level: Optional[str] = Field(
        default=None,
        description="Which declared level every contrast is taken against.",
    )
    primary_contrast_level: Optional[str] = Field(
        default=None,
        description=(
            "Which contrast is the headline estimate the manuscript reports. "
            "With more than two levels this cannot be inferred: the highest "
            "level against the reference and a per-level trend are different "
            "scientific claims, and choosing between them is the planner's."
        ),
    )
    dependence: Optional[PlannedDependenceRequirement] = Field(
        default=None,
        description=(
            "Exact repeated-unit covariance contract bound from StudyContext "
            "authority. Null means model-based covariance; execution must not "
            "infer clustering from intent text or identifier-like column names."
        ),
    )
    baseline_missing_handling: Optional[BaselineMissingHandling] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Covariates whose unmeasured rows the model keeps as an explicit "
            "unmeasured state. Null keeps the default: a row missing any "
            "declared covariate is not fitted."
        ),
    )

    @field_validator(
        "requirement_id",
        "outcome",
        "exposure_source",
    )
    @classmethod
    def _nonblank_text(cls, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError("planned model requirement fields must be non-empty")
        return text

    @field_validator("method_family", mode="before")
    @classmethod
    def _canonical_method_family(cls, value: object) -> str:
        method = _canonical_association_method(value)
        if not method:
            raise ValueError("planned model requirement fields must be non-empty")
        return method

    @field_validator("covariates")
    @classmethod
    def _exact_unique_covariate_names(
        cls, value: Optional[List[str]]
    ) -> Optional[List[str]]:
        """An adjustment set is a roster of exact columns or it is not declared.

        ``None`` stays ``None``: "the planner did not say" must remain
        distinguishable from "the planner said none", because a host that reads
        the first as the second would fit an unadjusted model and label it the
        pre-specified adjusted one.
        """

        if value is None:
            return None
        names = [str(item or "").strip() for item in value]
        if any(not name for name in names):
            raise ValueError("covariates must not contain blank names")
        if len(names) != len(set(names)):
            raise ValueError("covariates must not repeat a name")
        return names

    @field_validator("covariate_rationales")
    @classmethod
    def _bounded_planned_covariate_rationales(
        cls, value: Dict[str, str]
    ) -> Dict[str, str]:
        cleaned: Dict[str, str] = {}
        for raw_name, raw_rationale in value.items():
            name = str(raw_name or "").strip()
            rationale = str(raw_rationale or "").strip()
            if not name or len(rationale) < 8 or len(rationale) > 600:
                raise ValueError(
                    "planned covariate rationales require non-empty names and "
                    "8-600 character explanations"
                )
            cleaned[name] = rationale
        return cleaned

    @model_validator(mode="after")
    def _method_family_matches_supported_outcome(self) -> "PlannedModelRequirement":
        supported = (
            ADJUSTED_ASSOCIATION_BINARY_METHOD_FAMILIES
            if self.outcome_type == "binary"
            else ADJUSTED_ASSOCIATION_CONTINUOUS_METHOD_FAMILIES
            if self.outcome_type == "continuous"
            else OUTCOME_ESTIMATORS[self.outcome_type]
        )
        if self.outcome_type in OUTCOME_ESTIMATORS:
            if self.outcome_definition is None:
                raise ValueError("new outcome types require an explicit outcome_definition and estimand")
            self.outcome_definition.require_type(self.outcome_type)
            if self.method_family != self.outcome_definition.estimator:
                raise ValueError("method_family must match the declared outcome estimator")
        elif self.outcome_definition is not None:
            raise ValueError("outcome_definition belongs to free_days, ordinal or count outcomes")
        method_family = _normalise_model_contract_token(self.method_family)
        if method_family not in supported:
            raise ValueError(
                "model_requirements require an estimator supported for their outcome type; "
                f"outcome_type={self.outcome_type!r} is incompatible with "
                f"method_family={self.method_family!r}"
            )
        if (
            self.analysis_role in {"primary", "secondary"}
            and not self.required_for_step_success
        ):
            raise ValueError(
                "primary and secondary model_requirements must be required "
                "for step success; only a sensitivity requirement may be optional"
            )
        if self.covariates is not None:
            # Two adjustment sets that are wrong on their face, and wrong in a
            # way the contract can see without knowing the case.  Conditioning
            # on the outcome, or on the exposure whose effect is being
            # estimated, does not produce a weaker version of the declared
            # estimand -- it produces a different quantity that would still be
            # reported under the declared one's name.
            if self.outcome in self.covariates:
                raise ValueError(
                    "covariates must not contain the outcome "
                    f"{self.outcome!r}; conditioning on the outcome does not "
                    "estimate the declared association"
                )
            if self.exposure_source in self.covariates:
                raise ValueError(
                    "covariates must not contain the exposure "
                    f"{self.exposure_source!r}; adjusting for the exposure "
                    "removes the association the requirement declares"
                )
        if self.optional_covariates:
            optional = set(self.optional_covariates)
            if (
                self.method_family != ASSOCIATION_LOGIT_ESTIMATOR
                or not optional < set(self.covariates or ())
                or len(optional) != len(self.optional_covariates)
                or self.effect_modifiers
            ):
                raise ValueError("optional_covariates must be a unique proper subset of the logistic adjustment set")
        rationale_keys = set(self.covariate_rationales)
        temporal_keys = set(self.covariate_temporal_roles)
        if rationale_keys or temporal_keys:
            expected_covariates = set(self.covariates or ())
            if rationale_keys != expected_covariates or temporal_keys != expected_covariates:
                raise ValueError(
                    "planned covariate rationale and temporal-role maps must "
                    "cover exactly the declared covariates"
                )
        if self.model_terms is not None:
            exposure_term, adjustment_terms = validate_model_term_roster(
                terms=self.model_terms,
                exposure=self.exposure_source,
                covariates=self.covariates,
            )
            term_covariates = [item.name for item in adjustment_terms]
            if self.covariates is None:
                self.covariates = term_covariates
            if exposure_term.transform == "treatment_contrast":
                levels = list(exposure_term.levels or ())
                reference = exposure_term.reference_level
                if (
                    self.exposure_levels is not None
                    and list(self.exposure_levels) != levels
                ):
                    raise ValueError(
                        "exposure_levels must match the exposure ModelTermSpec"
                    )
                if (
                    self.exposure_reference_level is not None
                    and self.exposure_reference_level != reference
                ):
                    raise ValueError(
                        "exposure_reference_level must match the exposure ModelTermSpec"
                    )
                self.exposure_levels = levels
                self.exposure_reference_level = reference
                if exposure_term.coding == "binary":
                    only_contrast = exposure_term.contrast_levels[0]
                    if (
                        self.primary_contrast_level is not None
                        and self.primary_contrast_level != only_contrast
                    ):
                        raise ValueError(
                            "a binary exposure's primary contrast is its one "
                            "non-reference level"
                        )
                    self.primary_contrast_level = only_contrast
                elif self.primary_contrast_level is None:
                    raise ValueError(
                        "a categorical exposure ModelTermSpec requires "
                        "primary_contrast_level on the model requirement"
                    )
            elif any(
                value is not None
                for value in (
                    self.exposure_levels,
                    self.exposure_reference_level,
                    self.primary_contrast_level,
                )
            ):
                raise ValueError(
                    "identity/ordinal-linear exposure coding cannot also declare "
                    "treatment-contrast fields"
                )
        self._check_declared_exposure_levels()
        return self

    def missing_category_covariates(self) -> tuple[str, ...]:
        """The covariates whose unmeasured rows this model keeps; empty if none."""

        handling = self.baseline_missing_handling
        return tuple(handling.covariates) if handling is not None else ()

    @model_validator(mode="after")
    def _closed_effect_modifiers(self) -> "PlannedModelRequirement":
        names = [term.name for term in self.effect_modifiers]
        terms = {term.name: term for term in self.model_terms or ()}
        if (len(names) != len(set(names)) or {self.exposure_source, self.outcome} & set(names)
            or any(term.role != "covariate" or term.transform != "treatment_contrast" for term in self.effect_modifiers)
            or any(term.name in terms and terms[term.name] != term for term in self.effect_modifiers)):
            raise ValueError("effect modifiers require distinct, consistent categorical main effects")
        if self.effect_modifiers and (self.outcome_type != "binary" or self.baseline_missing_handling is not None):
            raise ValueError("effect modifiers require the complete-case binary model owner")
        return self

    @model_validator(mode="after")
    def _missing_handling_names_declared_covariates(self) -> "PlannedModelRequirement":
        handling = self.baseline_missing_handling
        if handling is None:
            return self
        if self.analysis_set != "source_aware":
            raise ValueError(
                "an explicit unmeasured category keeps rows a complete-case "
                "analysis drops; declare it only on a source_aware requirement"
            )
        declared = set(self.covariates or ())
        undeclared = [name for name in handling.covariates if name not in declared]
        if undeclared:
            raise ValueError(
                "missing-category covariates must be declared covariates of "
                "this requirement: " + ", ".join(repr(name) for name in undeclared)
            )
        return self

    def _check_declared_exposure_levels(self) -> None:
        """Refuse a partial categorical-exposure contrast declaration."""

        declared = {
            "exposure_levels": self.exposure_levels,
            "exposure_reference_level": self.exposure_reference_level,
            "primary_contrast_level": self.primary_contrast_level,
        }
        present = {name for name, value in declared.items() if value is not None}
        if not present:
            return
        missing = sorted(set(declared) - present)
        if missing:
            raise ValueError(
                "a categorical exposure is declared by "
                + ", ".join(sorted(declared))
                + " together; this requirement is missing "
                + ", ".join(repr(name) for name in missing)
                + ", so the host cannot tell which contrast the manuscript reports"
            )
        levels = [str(value or "").strip() for value in self.exposure_levels or []]
        if any(not level for level in levels):
            raise ValueError("exposure_levels must not contain a blank level")
        if len(levels) != len(set(levels)):
            raise ValueError("exposure_levels must not repeat a level")
        if len(levels) < 2:
            raise ValueError("exposure_levels needs at least two levels")
        reference = str(self.exposure_reference_level or "").strip()
        primary = str(self.primary_contrast_level or "").strip()
        if reference not in levels:
            raise ValueError(
                f"exposure_reference_level {reference!r} is not one of the "
                "declared exposure_levels"
            )
        if primary not in levels:
            raise ValueError(
                f"primary_contrast_level {primary!r} is not one of the "
                "declared exposure_levels"
            )
        if primary == reference:
            raise ValueError("primary_contrast_level must not be the reference level")




class EffectModificationBinding(BaseModel):
    """Host-issued modifier terms bound to the unchanged primary model.

    The existing rule-reference channel carries this typed, canonical record
    through plan approval and persistence. It is not Planner structured output
    and does not widen the primary-only model_requirements field. Baseline
    runtime binding adds the same modifiers to the primary; all other primary
    coordinates must retain the digest recorded before binding.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.effect_modification_binding/1"] = "easyicu.effect_modification_binding/1"
    primary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    modifiers: tuple[ModelTermSpec, ...] = Field(min_length=1)

    @staticmethod
    def primary_digest(requirement):
        from ..canonical_json import canonical_sha256

        return canonical_sha256(requirement.model_dump(mode="json", exclude={"effect_modifiers"}))

    @classmethod
    def for_model(cls, requirement, modifiers):
        # Reuse the model contract's closed, consistent categorical-term checks.
        PlannedModelRequirement.model_validate({**requirement.model_dump(mode="python"), "effect_modifiers": modifiers})
        return cls(primary_sha256=cls.primary_digest(requirement), modifiers=tuple(modifiers))

    def rule_ref(self):
        return "effect_modification_binding:" + self.model_dump_json()

    @classmethod
    def requirement_for(cls, step, parent_requirement):
        prefix = "effect_modification_binding:"
        refs = [ref for ref in step.icu_rule_refs if ref.startswith(prefix)]
        if len(refs) != 1:
            raise ValueError("effect modification needs one typed modifier binding")
        binding = cls.model_validate_json(refs[0][len(prefix):])
        if binding.primary_sha256 != cls.primary_digest(parent_requirement):
            raise ValueError("effect-modification primary model digest mismatch")
        return PlannedModelRequirement.model_validate({
            **parent_requirement.model_dump(mode="python"), "requirement_id": step.step_id,
            "analysis_role": "secondary", "effect_modifiers": binding.modifiers,
        })


@dataclass(frozen=True)
class ImputationConfig:
    m: int = 20
    iterations: int = 10
    donors: int = 5
    seed: int = 1729


DEFAULT_IMPUTATION_CONFIG = ImputationConfig()


class PreparationRefusal(ValueError):
    """Stable refusal, with no patient values in the public message."""

    def __init__(self, reason_code: str, message: str) -> None:
        self.reason_code = reason_code
        super().__init__(f"{reason_code}: {message}")


class _Choice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ImputationVariable(_Choice):
    name: str = Field(min_length=1)
    method: Literal["pmm", "logistic", "polytomous"]
    levels: tuple[str, ...] = ()

    @model_validator(mode="after")
    def closed_levels(self):
        if len(set(self.levels)) != len(self.levels):
            raise ValueError("imputation levels must be unique")
        if self.method == "pmm" and self.levels:
            raise ValueError("PMM requires numeric values without categorical levels")
        if self.method == "logistic" and self.levels and len(self.levels) != 2:
            raise ValueError("logistic imputation requires exactly two levels")
        if self.method == "polytomous" and self.levels and len(self.levels) < 3:
            raise ValueError(
                "polytomous imputation requires at least three declared levels, or an observed training vocabulary"
            )
        return self


class MissingDataPlan(_Choice):
    """The primary policy and its complementary, explicitly reported sensitivity.

    Even a complete-case primary declares an MI model for its sensitivity.
    Defaults come from runtime policy, rather than a Planner instruction.
    """

    strategy: Literal["complete_case", "multiple_imputation"]
    m: int = Field(default=DEFAULT_IMPUTATION_CONFIG.m, ge=2, le=100, strict=True)
    iterations: int = Field(
        default=DEFAULT_IMPUTATION_CONFIG.iterations, ge=2, le=100, strict=True
    )
    donors: int = Field(
        default=DEFAULT_IMPUTATION_CONFIG.donors, ge=1, le=20, strict=True
    )
    seed: int = Field(
        default=DEFAULT_IMPUTATION_CONFIG.seed, ge=0, le=4294967295, strict=True
    )
    variables: tuple[ImputationVariable, ...] = ()
    auxiliaries: tuple[str, ...] = ()

    @model_validator(mode="after")
    def unique_variables(self):
        names = [item.name for item in self.variables]
        if len(names) != len(set(names)) or len(self.auxiliaries) != len(
            set(self.auxiliaries)
        ):
            raise ValueError(
                "imputation variables and auxiliaries must not repeat names"
            )
        return self

    @property
    def sensitivity_strategy(self) -> str:
        return (
            "complete_case"
            if self.strategy == "multiple_imputation"
            else "multiple_imputation"
        )


class OutlierRule(_Choice):
    variable: str = Field(min_length=1)
    rule: Literal["range_filter", "winsorize"]
    lower: float
    upper: float

    @model_validator(mode="after")
    def ordered(self):
        if self.lower >= self.upper:
            raise ValueError("outlier lower bound must be below upper bound")
        return self


class WindowAggregation(_Choice):
    variable: str = Field(min_length=1)
    group_column: str = Field(min_length=1)
    time_column: str = Field(min_length=1)
    start_hours: float
    end_hours: float
    function: Literal["first", "min", "max", "mean", "last"]

    @model_validator(mode="after")
    def ordered(self):
        if self.start_hours >= self.end_hours:
            raise ValueError("aggregation window must have positive width")
        if len({self.variable, self.group_column, self.time_column}) != 3:
            raise ValueError("aggregation value, identity and time must be distinct")
        return self


class ScalingCoding(_Choice):
    variable: str = Field(min_length=1)
    standardize: bool = False
    reference_level: str | None = None
    spline_knots: tuple[float, ...] = ()

    @model_validator(mode="after")
    def ordered(self):
        if self.spline_knots and (
            len(self.spline_knots) < 3
            or list(self.spline_knots) != sorted(set(self.spline_knots))
        ):
            raise ValueError(
                "spline knots must be strictly increasing with at least three knots"
            )
        if self.reference_level is not None and (self.standardize or self.spline_knots):
            raise ValueError(
                "categorical reference coding cannot also standardize or spline"
            )
        return self


class DataPreparationPlan(_Choice):
    missing_data: MissingDataPlan | None = None
    outliers: tuple[OutlierRule, ...] = ()
    windows: tuple[WindowAggregation, ...] = ()
    scaling_coding: tuple[ScalingCoding, ...] = ()
    unit_harmonisation: bool = False

    @model_validator(mode="after")
    def unique_choices(self):
        for choices in (self.outliers, self.windows, self.scaling_coding):
            names = [item.variable for item in choices]
            if len(names) != len(set(names)):
                raise ValueError("one preparation rule per variable and operation")
        return self


_SUFFIX = " with easyicu.data_preparation/1:"


def preparation_base_method(method: str | None) -> str:
    return str(method or "").split(_SUFFIX, 1)[0]


def preparation_method(method: str | None, plan: DataPreparationPlan) -> str:
    base = preparation_base_method(method)
    return (
        base
        + _SUFFIX
        + json.dumps(
            plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
    )


def preparation_from_method(method: str | None) -> DataPreparationPlan | None:
    text = str(method or "")
    if _SUFFIX not in text:
        return None
    if text.count(_SUFFIX) != 1:
        raise PreparationRefusal(
            "preparation_contract_invalid", "Multiple preparation declarations"
        )
    try:
        return DataPreparationPlan.model_validate_json(text.split(_SUFFIX, 1)[1])
    except ValueError as exc:
        raise PreparationRefusal(
            "preparation_contract_invalid", "Invalid typed preparation declaration"
        ) from exc


def preparation_for_step(step) -> DataPreparationPlan | None:
    """Resolve one signed declaration; conflicting copies always refuse."""
    options = [preparation_from_method(getattr(step, "method", None))]
    requirements = list(getattr(step, "model_requirements", ()) or ())
    family = getattr(step, "family_primary_result_requirement", None)
    if family is not None:
        requirements.append(family)
    options += [getattr(item, "data_preparation", None) for item in requirements]
    present = [value for value in options if value is not None]
    if present and any(value != present[0] for value in present):
        raise PreparationRefusal(
            "preparation_contract_conflict", "Conflicting signed preparation choices"
        )
    return present[0] if present else None


BASELINE_MISSING_POLICIES = {
    "drop_missing_baseline",
    "explicit_missing_category",
    "multiple_imputation",
}


def preparation_result_issues(step, summary):
    plan = preparation_for_step(step)
    models = summary.get("model_contracts") or []
    models = [row for row in models if isinstance(row, dict)] if isinstance(models, list) else []
    receipt = summary.get("data_preparation")
    if plan is None:
        return (
            [{"issue": "unplanned_multiple_imputation"}]
            if any(
                row.get("baseline_missing_policy") == "multiple_imputation"
                for row in models
            )
            else []
        )
    issues = []
    expected = plan.model_dump(mode="json")
    if (
        not isinstance(receipt, dict)
        or receipt.get("plan") != expected
        or receipt.get("plan_sha256") != canonical_sha256(expected)
    ):
        return [{"issue": "preparation_signed_plan_mismatch"}]
    if plan.missing_data is None:
        return issues
    missing = plan.missing_data
    mi_primary = missing.strategy == "multiple_imputation"
    expected_policy = "multiple_imputation" if mi_primary else "drop_missing_baseline"
    if any(row.get("baseline_missing_policy") != expected_policy for row in models):
        issues.append(
            {
                "issue": "preparation_primary_policy_mismatch",
                "expected": expected_policy,
            }
        )
    diagnostic = receipt.get("missing_data") or {}
    if mi_primary and any(
        diagnostic.get(key) != getattr(missing, key)
        for key in ("m", "seed", "iterations", "donors")
    ):
        issues.append({"issue": "preparation_imputation_policy_mismatch"})
    sensitivity = receipt.get("sensitivity") or {}
    if sensitivity.get("strategy") != missing.sensitivity_strategy or sensitivity.get(
        "status"
    ) not in {"fitted", "not_estimable"}:
        issues.append({"issue": "preparation_complementary_sensitivity_missing"})
    return issues


def require_matching_survival_policy(step):
    preparation = preparation_for_step(step)
    requirement = getattr(step, "family_primary_result_requirement", None)
    if requirement is None or requirement.analysis_family != "survival":
        return
    strategy = (
        preparation.missing_data.strategy
        if preparation and preparation.missing_data
        else "complete_case"
    )
    if requirement.missing_data_policy != strategy:
        raise PreparationRefusal(
            "preparation_survival_policy_conflict",
            "The Cox requirement and typed preparation must name the same primary policy",
        )


__all__ = [
    "ADJUSTED_ASSOCIATION_BINARY_METHOD_FAMILIES",
    "ADJUSTED_ASSOCIATION_CONTINUOUS_METHOD_FAMILIES",
    "AdjustmentProposal",
    "BaselineMissingHandling",
    "PlannedModelRequirement",
    "ModelTermCoding",
    "ModelTermRole",
    "ModelTermSpec",
    "ModelTermTransform",
    "level_identity_class",
    "level_spelling",
    "serialise_model_terms",
    "validate_model_term_roster",
]
