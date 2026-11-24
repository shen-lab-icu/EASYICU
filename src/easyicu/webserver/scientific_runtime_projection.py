"""Compile fully typed Web study decisions into immutable runtime authority.

Owner
-----
This module owns the Web-to-Research-Agent projection for closed landmark
associations, including categorical exposures and their prespecified model
grids, and routes the approved target trial, time-varying, RMST and
landmark-survival designs to their sibling adapters. StudyContext owns the user's scientific choices;
current-case runtime authority owns deterministic execution. The public contract joins those two
typed boundaries only after every required coordinate is explicit. For a
categorical landmark study whose adjustment roster is ``planner_selectable``,
the projection seals the executable column domain and the runtime owner seals
the Planner-selected roster from the reviewed plan at bind time.

Allowed dependencies are the dependency-neutral sensitivity contract, the
current-case authority builder, the concept owner's declared value domain,
the run's verified grouping declarations, a parquet *schema* reader, and
canonical hashing.  It never reads patient rows,
selects a variable, or infers a landmark from prose.  Failures use
``WebScientificRuntimeProjectionError`` so the Web runner can attribute the
blocker to this owner.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from easyicu.concept.selection_policy import (
    OBSERVABILITY_COLLAPSING_KDIGO_CONCEPTS,
)
from easyicu.research_agent.authority.current_case_scientific_runtime import (
    SeparateLandmarkExposure,
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.contracts.exposure_group_rules import (
    EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID,
    PlannedGroupColumn,
    read_grouping_rules,
)
from easyicu.research_agent.contracts.model_terms import level_spelling
from easyicu.research_agent.icu_rules import AggregationRule, VariableKind
from easyicu.research_agent.orchestration.exposure_grouping_phase import PlanningRunGroupings
from easyicu.research_agent.research_context.concept_hints import classify_variable
from easyicu.research_agent.intake.materialized_metadata import (
    MaterializedMetadataError,
    load_verified_materialized_cohort_authority,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.research_agent.planning.question_requirements import ExposureArrangementDecision
from easyicu.research_agent.research_context.typed import declared_domain_for_variable
from easyicu.research_agent.schema import ConceptDescriptor


class WebScientificRuntimeProjectionError(ValueError):
    """A user-reviewed design could not be bound to its deterministic owner."""

    def __init__(self, code: str, message: str, *, details: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details)


@dataclass(frozen=True)
class CovariateOperationalizationBinding:
    """One resolved declared-covariate -> materialized-column binding."""

    declared: str
    materialized: str
    source: str
    resolution_basis: str
    user_reviewed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared": self.declared,
            "materialized": self.materialized,
            "source": self.source,
            "resolution_basis": self.resolution_basis,
            "user_reviewed": self.user_reviewed,
        }


@dataclass(frozen=True)
class CovariateOperationalizationResolution:
    """Complete covariate operationalization resolution against one universe schema."""

    resolved_columns: tuple[str, ...]
    bindings: tuple[CovariateOperationalizationBinding, ...]
    host_derived_bindings: tuple[CovariateOperationalizationBinding, ...]
    omitted_optional: tuple[tuple[str, str], ...] = ()

    def study_with_optional_omissions(
        self, study: Mapping[str, Any], *, sealed_preferences: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Carry one effective roster and its review evidence into planning."""
        if not self.omitted_optional:
            return study
        from easyicu.research_agent.planning.adjustment_authority import (
            COVARIATE_OPERATIONALIZATION_OMISSIONS,
        )

        retained = [binding.declared for binding in self.bindings]
        omissions = {
            **(study.get(COVARIATE_OPERATIONALIZATION_OMISSIONS) or {}),
            **dict(self.omitted_optional),
        }
        if sealed_preferences is not None:
            sealed_constraints = json.loads(sealed_preferences.get("data_constraints") or "{}")
            if (
                retained != sealed_preferences.get("covariates")
                or omissions != sealed_constraints.get(COVARIATE_OPERATIONALIZATION_OMISSIONS)
            ):
                raise WebScientificRuntimeProjectionError(
                    "web_covariate_operationalization_resume_drift",
                    "The effective adjustment roster differs from the approved run.",
                    details={"field": "covariates"},
                )
        return {
            **study,
            "covariates": retained,
            "execution_concepts": {**(study.get("execution_concepts") or {}), "covariates": retained},
            **{
                field: {name: value for name, value in (study.get(field) or {}).items()
                        if name in retained}
                for field in (
                    "covariate_rationales", "covariate_temporal_roles", "covariate_operationalizations",
                )
            },
            COVARIATE_OPERATIONALIZATION_OMISSIONS: omissions,
        }


@dataclass(frozen=True)
class WebScientificRuntimeProjection:
    authority: dict[str, Any]
    projection_sha256: str
    analysis_only_execution: bool = False
    #: The approved target trial the run binds onto its research context.
    bound_target_trial: dict[str, Any] | None = None
    #: Unambiguous host-derived covariate bindings that must remain visible for review.
    host_derived_covariate_bindings: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class LandmarkRuntimeColumnSpec:
    """Single-owner required-column contract for a landmark runtime family.

    Both the materialization/planning roster builders and each
    ``compile_landmark_*_runtime_projection`` adapter read from this owner
    instead of maintaining parallel lists.
    """

    family: str
    required_columns: tuple[str, ...]
    source_concepts: tuple[str, ...]
    operationalized_columns: tuple[str, ...]
    host_derivation_columns: tuple[str, ...]


#: The concept owner declares which KDIGO stage bindings coalesce an
#: unobserved component to zero; this owner decides what that means for an
#: exposure.  Keeping one list would have let the two drift, and the refusal
#: was already a no-op once the renal contract renamed its columns.
_COLLAPSING_KDIGO_STAGE_BINDINGS = frozenset(
    OBSERVABILITY_COLLAPSING_KDIGO_CONCEPTS
)
#: A materialized exposure carries the cohort aggregation in its name; the
#: binding underneath is what this owner judges.
_WINDOW_AGGREGATION_SUFFIXES = ("_max", "_min", "_mean", "_first", "_last")
#: Window summaries the materializer writes as an event status when their
#: source concept is one (``add_timeseries`` in
#: ``research_agent/intake/materialized_metadata.py``).  Its mean is an event
#: fraction, a different quantity.
_EVENT_STATUS_WINDOW_AGGREGATIONS = frozenset({"first", "max", "min"})


def _kdigo_binding_stem(name: str) -> str:
    for suffix in _WINDOW_AGGREGATION_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return name


def kdigo_observability_authority_missing(*names: str | None) -> bool:
    """Whether a KDIGO binding can collapse missing evidence into stage 0.

    The public-reference KDIGO stage follows its upstream semantics: a component
    with no usable evidence contributes zero, so ``stage 0`` means "no positive
    evidence was found".  Using it as a 0/1/2/3 exposure puts never-assessed
    patients in the reference group, which this owner refuses.  The judgement
    is about that semantics, not about one release's column names: the retired
    phenotype, the reference port and the source-native profiles are all
    refused, in concept form and in materialized ``<binding>_<aggregation>``
    form.

    Only an exposure that is observability-preserving *by construction* is
    authorized -- a host-materialized strict stage, whose unknown rows stay
    unknown.  Another column existing in the same artifact never authorizes
    this one: receipts make the strict exposure derivable, they do not make a
    collapsed exposure safe.  Use
    :func:`kdigo_strict_derivation_available` to tell a caller which of the two
    situations they are in.
    """

    normalized = {
        str(name or "").strip().lower()
        for name in names
        if str(name or "").strip()
    }
    if any(
        "aki_stage_strict" in name or "kdigo_strict" in name
        for name in normalized
    ):
        return False
    return any(
        _kdigo_binding_stem(name) in _COLLAPSING_KDIGO_STAGE_BINDINGS
        for name in normalized
    )


def required_host_derivations(*names: str | None) -> tuple[str, ...]:
    """Declared cross-concept derivations the named plan variables require.

    A host derivation is never inferred from the data: a column whose value
    depends on several concepts at once is produced only when the reviewed
    design names it.  This resolves those names to the declared derivation ids
    that acquisition must run, and returns nothing for an ordinary concept.
    """

    from easyicu.research_agent.contracts.host_derivations import (
        host_derivation_producing,
    )

    resolved: list[str] = []
    for name in names:
        declared = host_derivation_producing(str(name or "").strip())
        if declared is None:
            continue
        derivation_id = declared[0].derivation_id
        if derivation_id not in resolved:
            resolved.append(derivation_id)
    return tuple(resolved)


def host_derived_design_sources(column: str | None) -> tuple[str, ...] | None:
    """Source concepts of a declared host derivation a plan may name, if any.

    A derived design variable (the strict KDIGO stage) has no single exported
    source; it is available exactly when every concept its declaration reads
    is.  Receipts a derivation publishes for audit are not design variables,
    so they resolve like any other column instead.
    """

    from easyicu.research_agent.contracts.host_derivations import (
        host_derivation_producing,
    )

    declared = host_derivation_producing(str(column or "").strip())
    if declared is None or not declared[1].selectable:
        return None
    return declared[0].source_concepts


def kdigo_strict_derivation_available(columns: Sequence[str]) -> bool:
    """Whether a set of columns carries the receipts a strict KDIGO stage needs.

    This is diagnostic, not authorization: it answers whether the remedy is
    "materialize the strict exposure from receipts this export already has" or
    "re-extract the renal module so it carries those receipts at all".
    """

    from easyicu.scores.aki_strict import strict_kdigo_receipt_columns

    return strict_kdigo_receipt_columns(tuple(columns)) is not None


def export_kdigo_strict_derivation_available(source_path: object) -> bool:
    """Whether the *export* behind a study can support a strict KDIGO stage.

    The receipts must be read from the export, not from the materialized wide
    cohort: the cohort summarizer reduces a categorical evidence status to a
    numeric presence indicator, which can no longer distinguish an observed
    negative from an absent measurement.  An unreadable export answers ``False``
    so the caller keeps its fail-closed default.
    """

    from easyicu.research_agent.intake.export_package import (
        ExportPackageError,
        is_export_package,
        open_export_package,
    )

    root = Path(str(source_path or "")).expanduser()
    try:
        if not root.is_dir() or not is_export_package(root):
            return False
        with open_export_package(root) as package:
            columns = {
                column
                for physical_file in package.files
                for column in physical_file.columns
            }
    except (ExportPackageError, OSError, ValueError):
        return False
    return kdigo_strict_derivation_available(tuple(columns))


#: Sensitivity strategies an adapter below routes to a suite of its own.
_ROUTED_DESIGN_STRATEGIES = frozenset(
    {"time_varying", "restricted_mean_survival", "landmark"}
)


def compile_web_scientific_runtime_projection(
    *,
    exposure_groupings: PlanningRunGroupings | None = None,
    source_study: Mapping[str, Any] | None = None,
    exposure_decisions: Sequence[ExposureArrangementDecision | Mapping[str, Any]] = (),
    exposure_analysis_columns: Mapping[str, str] | None = None,
    **coordinates: Any,
) -> WebScientificRuntimeProjection | None:
    """Route only explicit typed specifications to their execution owner.

    ``source_study`` is the launch study when ``coordinates["study"]`` is a
    copy of it; only a source-reading owner receives it (B14, Carbon b16).
    """
    from .target_trial_runtime_projection import (
        compile_target_trial_runtime_projection,
    )

    # An approved target trial is the run's one sealed contract.  A study that
    # also declares another routed design is refused, not resolved by the
    # order of the adapters below.
    projection = compile_target_trial_runtime_projection(**coordinates)
    if projection is not None:
        routed = [
            spec.spec_id
            for spec in coordinates.get("sensitivity_specs") or ()
            if spec.strategy in _ROUTED_DESIGN_STRATEGIES
        ]
        if routed:
            raise WebScientificRuntimeProjectionError(
                "research_pipeline_conflicting_sealed_suites",
                "This study states an approved target trial and another sealed "
                "design; one run carries one sealed scientific contract.",
                details={"field": "sensitivity_specs", "spec_ids": routed},
            )
        return projection
    def _with_host_derived_bindings(
        compiled: WebScientificRuntimeProjection | None,
    ) -> WebScientificRuntimeProjection | None:
        if compiled is None or compiled.host_derived_covariate_bindings or compiled.bound_target_trial is not None:
            return compiled
        study_obj = coordinates.get("study")
        declared = coordinates.get("declared_covariates")
        universe = coordinates.get("universe_path")
        if (
            not isinstance(study_obj, Mapping)
            or str(study_obj.get("covariate_selection") or "") != "exact"
            or not declared
            or not isinstance(universe, Path)
            or not universe.is_file()
        ):
            return compiled
        resolution = resolve_operational_covariates(
            universe,
            declared_covariates=tuple(declared),
            operationalizations=coordinates.get("covariate_operationalizations") or {},
        )
        if not resolution.host_derived_bindings:
            return compiled
        return WebScientificRuntimeProjection(
            authority=compiled.authority,
            projection_sha256=compiled.projection_sha256,
            analysis_only_execution=compiled.analysis_only_execution,
            bound_target_trial=compiled.bound_target_trial,
            host_derived_covariate_bindings=tuple(
                binding.to_dict() for binding in resolution.host_derived_bindings
            ),
        )

    from .time_varying_runtime_projection import compile_time_varying_runtime_projection

    projection = compile_time_varying_runtime_projection(**coordinates)
    if projection is not None:
        return _with_host_derived_bindings(projection)
    from .landmark_survival_runtime_projection import (
        compile_landmark_survival_runtime_projection,
    )

    # A declared survival family with a landmark binds the sealed survival
    # suite; the association adapters below never re-model a survival design.
    projection = compile_landmark_survival_runtime_projection(**coordinates)
    if projection is not None:
        return _with_host_derived_bindings(projection)
    from .rmst_runtime_projection import compile_rmst_runtime_projection

    projection = compile_rmst_runtime_projection(**coordinates)
    if projection is not None:
        return _with_host_derived_bindings(projection)
    landmark_coordinates = dict(coordinates)
    landmark_coordinates.pop("literature_citation_keys", None)
    landmark_coordinates.pop("direct_comparator_literature_keys", None)
    landmark = one_sensitivity_spec(
        landmark_coordinates["sensitivity_specs"], strategy="landmark"
    )
    if landmark is None:
        from .baseline_association_runtime_projection import compile_baseline_association_runtime_projection

        return _with_host_derived_bindings(
            compile_baseline_association_runtime_projection(
                exposure_groupings=exposure_groupings, **landmark_coordinates
            )
        )
    exposure_kind, _levels = primary_exposure_kind(
        universe_path=landmark_coordinates["universe_path"],
        primary_exposure=landmark_coordinates.get("primary_exposure"),
        primary_exposure_source=landmark_coordinates.get("primary_exposure_source"),
        exposure_groupings=exposure_groupings,
    )
    if exposure_kind in {
        VariableKind.ORDINAL,
        VariableKind.CATEGORICAL,
        VariableKind.BINARY,
    }:
        exposure_names = {
            landmark_coordinates.get("primary_exposure"),
            landmark_coordinates.get("primary_exposure_source"),
        }
        grouped = _bound_exposure_group(
            exposure_groupings,
            primary_exposure=landmark_coordinates.get("primary_exposure"),
            primary_exposure_source=landmark_coordinates.get("primary_exposure_source"),
        )
        if grouped is not None:
            exposure_names.add(grouped.variable)
            exposure_names.update(read_grouping_rules(grouped.parameters).read_columns)
        exposure_splines = [
            spec for spec in landmark_coordinates["sensitivity_specs"]
            if spec.strategy == "restricted_cubic_spline"
            and bool(set(spec.execution_variables) & exposure_names)
        ]
        if exposure_splines:
            raise WebScientificRuntimeProjectionError(
                "web_landmark_exposure_model_incompatible",
                "A categorical or ordinal landmark exposure cannot use the continuous spline runtime.",
                details={
                    "exposure_kind": exposure_kind.value,
                    "spec_ids": [spec.spec_id for spec in exposure_splines],
                },
            )
        return compile_landmark_categorical_runtime_projection(
            exposure_groupings=exposure_groupings, source_study=source_study, **landmark_coordinates
        )
    return compile_landmark_spline_runtime_projection(
        **landmark_coordinates, exposure_decisions=exposure_decisions,
        exposure_analysis_columns=exposure_analysis_columns,
    )


def signed_projection(
    authority: Mapping[str, Any],
    *,
    scientific_configuration_sha256: str,
    host_derived_covariate_bindings: Sequence[Mapping[str, Any]] = (),
) -> WebScientificRuntimeProjection:
    """Join one compiled authority to the study configuration it came from."""

    projection_body = {
        "schema_version": "easyicu.web_scientific_runtime_projection/1",
        "study_scientific_configuration_sha256": scientific_configuration_sha256,
        "deterministic_execution_contract": dict(authority),
    }
    return WebScientificRuntimeProjection(
        authority=dict(authority),
        projection_sha256=hashlib.sha256(_canonical_bytes(projection_body)).hexdigest(),
        host_derived_covariate_bindings=tuple(
            dict(item) for item in host_derived_covariate_bindings
        ),
    )


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def one_sensitivity_spec(
    specs: Sequence[PrespecifiedSensitivitySpec], *, strategy: str
) -> PrespecifiedSensitivitySpec | None:
    matching = [spec for spec in specs if spec.strategy == strategy]
    if not matching:
        return None
    if len(matching) != 1:
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_projection_ambiguous",
            f"The Web study declares more than one {strategy} sensitivity.",
            details={"strategy": strategy, "spec_ids": [spec.spec_id for spec in matching]},
        )
    return matching[0]


def _grouping_reads_unmaterializable_host_derivation(
    column: PlannedGroupColumn,
) -> bool:
    """Whether a grouping reads synthetic window suffixes of a host derivation.

    A declared host derivation (``contracts.host_derivations``) publishes one
    reading per stay under its declared output column names; the materializer
    never produces window-aggregated companions such as ``<derived>_max``.
    """

    if host_derived_design_sources(column.concept) is None:
        return False
    from easyicu.research_agent.contracts.host_derivations import (
        host_derivation_producing,
    )

    read_columns = read_grouping_rules(column.parameters).read_columns
    return any(host_derivation_producing(name) is None for name in read_columns)


def filter_executable_exposure_groupings(
    groupings: PlanningRunGroupings | None,
    *,
    primary_exposure: str | None,
) -> PlanningRunGroupings | None:
    """Drop non-executable fallback groupings of host derivations without inventing columns.

    When ``primary_exposure`` explicitly names a grouped variable, retain
    ``groupings`` so runtime projection still fails closed if its source column
    is absent.  When ``primary_exposure`` names the underlying host-derived
    column directly and every carried grouping reads an unmaterializable window
    suffix of that derivation, drop the stale grouping so the real derived
    column binds cleanly.
    """

    if groupings is None:
        return None
    if primary_exposure and any(
        column.variable == primary_exposure for column in groupings.columns
    ):
        return groupings
    if groupings.columns and all(
        _grouping_reads_unmaterializable_host_derivation(column)
        for column in groupings.columns
    ):
        return None
    return groupings


def _bound_exposure_group(
    groupings: PlanningRunGroupings | None,
    *, primary_exposure: str | None, primary_exposure_source: str | None,
) -> PlannedGroupColumn | None:
    """Select a bound declaration; grouping policy stays with its owner.

    An exact grouped column disambiguates several groupings of one concept.
    Otherwise the source concept must identify exactly one executable applied
    grouping (skipping stale window-aggregated groupings of a host derivation
    that never materializes ``<derived>_<agg>``).
    """

    if groupings is None:
        return None
    exact = [column for column in groupings.columns if column.variable == primary_exposure]
    matching = exact or [
        column for column in groupings.columns
        if column.concept == (primary_exposure_source or primary_exposure)
        and not _grouping_reads_unmaterializable_host_derivation(column)
    ]
    if len(matching) > 1:
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_projection_ambiguous",
            "The landmark exposure source names more than one bound grouping.",
            details={"grouped_columns": [column.variable for column in matching]},
        )
    return matching[0] if matching else None


def landmark_categorical_required_columns(
    *,
    source_columns: Sequence[str],
    target_outcome: str | None,
    landmark: PrespecifiedSensitivitySpec,
    covariates: Sequence[str] = (),
    dependence: PlannedDependenceRequirement | None = None,
    alternate_exposure_columns: Sequence[str] = (),
) -> tuple[str, ...]:
    """Single-owner required-column set for the landmark categorical runtime."""

    raw = (
        *source_columns,
        target_outcome,
        landmark.event_time_variable,
        landmark.observation_duration_variable,
        *covariates,
        *((dependence.group_source,) if dependence is not None else ()),
        *alternate_exposure_columns,
    )
    return tuple(dict.fromkeys(str(item).strip() for item in raw if str(item or "").strip()))


def landmark_spline_required_columns(
    *,
    primary_exposure: str | None,
    target_outcome: str | None,
    landmark: PrespecifiedSensitivitySpec,
    covariates: Sequence[str] = (),
    dependence: PlannedDependenceRequirement | None = None,
) -> tuple[str, ...]:
    """Single-owner required-column set for the landmark spline runtime."""

    raw = (
        primary_exposure,
        target_outcome,
        landmark.event_time_variable,
        landmark.observation_duration_variable,
        *covariates,
        *((dependence.group_source,) if dependence is not None else ()),
    )
    return tuple(dict.fromkeys(str(item).strip() for item in raw if str(item or "").strip()))


def landmark_runtime_column_spec(
    *,
    study: Mapping[str, Any],
    sensitivity_specs: Sequence[PrespecifiedSensitivitySpec],
    primary_exposure: str | None,
    primary_exposure_source: str | None,
    target_outcome: str | None,
    declared_covariates: Sequence[str] = (),
    covariate_operationalizations: Mapping[str, str] = (),
    dependence: PlannedDependenceRequirement | None = None,
    exposure_groupings: PlanningRunGroupings | None = None,
    universe_path: Path | None = None,
) -> LandmarkRuntimeColumnSpec | None:
    """Derive the exact columns and source concepts a landmark runtime requires.

    Returns ``None`` when ``sensitivity_specs`` does not declare one landmark
    specification.  Otherwise routes to the exact same family rules and
    per-family required-column helpers invoked by
    :func:`compile_web_scientific_runtime_projection`.
    """

    landmarks = [spec for spec in sensitivity_specs if spec.strategy == "landmark"]
    if len(landmarks) != 1:
        return None
    landmark = landmarks[0]

    covariate_selection = str(study.get("covariate_selection") or "planner_selectable")
    exact_covariates = (
        tuple(
            str(item).strip()
            for item in declared_covariates
            if str(item or "").strip()
        )
        if covariate_selection == "exact"
        else ()
    )
    exact_covariate_columns = tuple(
        str(covariate_operationalizations.get(cov) or cov).strip()
        for cov in exact_covariates
        if str(covariate_operationalizations.get(cov) or cov).strip()
    )
    covariate_op_columns = tuple(
        col
        for cov, col in zip(exact_covariates, exact_covariate_columns)
        if col != cov
    )

    from .landmark_continuous_survival_runtime_projection import (
        landmark_continuous_survival_required_columns,
    )
    from .landmark_survival_runtime_projection import (
        landmark_survival_required_columns,
        survival_exposure_onset_column,
        survival_family_declared,
    )

    if survival_family_declared(study):
        from easyicu.outcome_availability import fixed_horizon_mortality_endpoint

        endpoint = fixed_horizon_mortality_endpoint(target_outcome)
        event_col = endpoint.event_concept if endpoint is not None else target_outcome
        followup_col = (
            endpoint.followup_concept
            if endpoint is not None
            else landmark.observation_duration_variable
        )
        exposure_kind, _levels = primary_exposure_kind(
            universe_path=universe_path,
            primary_exposure=primary_exposure,
            primary_exposure_source=primary_exposure_source,
        )
        exp_source = str(primary_exposure_source or primary_exposure or "").strip()
        exp_col = str(primary_exposure or "").strip()
        if exposure_kind == VariableKind.CONTINUOUS:
            family = "landmark_continuous_survival"
            required = tuple(
                dict.fromkeys(
                    landmark_continuous_survival_required_columns(
                        primary_exposure=primary_exposure,
                        event_column=event_col,
                        followup_column=followup_col,
                        covariates=exact_covariate_columns,
                    )
                )
            )
            op_cols = tuple(
                dict.fromkeys(
                    col
                    for col in (
                        exp_col if exp_col and exp_col != exp_source else "",
                        *covariate_op_columns,
                    )
                    if col
                )
            )
        else:
            family = "landmark_survival"
            onset_col = survival_exposure_onset_column(
                study,
                sensitivity_specs=sensitivity_specs,
                primary_exposure_source=primary_exposure_source,
            )
            required = tuple(
                dict.fromkeys(
                    landmark_survival_required_columns(
                        primary_exposure=primary_exposure,
                        onset_column=onset_col,
                        event_column=event_col,
                        followup_column=followup_col,
                        covariates=exact_covariate_columns,
                        dependence=dependence,
                    )
                )
            )
            op_cols = tuple(
                dict.fromkeys(
                    col
                    for col in (
                        exp_col if exp_col and exp_col != exp_source else "",
                        onset_col or "",
                        *covariate_op_columns,
                    )
                    if col
                )
            )
        sources = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in (
                    exp_source,
                    event_col,
                    followup_col,
                    *landmark.source_materialization_variables,
                    *exact_covariates,
                )
                if str(item or "").strip()
            )
        )
        host_cols = tuple(
            dict.fromkeys(
                col
                for col in (*required, exp_source)
                if col and host_derived_design_sources(col) is not None
            )
        )
        return LandmarkRuntimeColumnSpec(
            family=family,
            required_columns=required,
            source_concepts=sources,
            operationalized_columns=op_cols,
            host_derivation_columns=host_cols,
        )

    grouped = _bound_exposure_group(
        exposure_groupings,
        primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
    )
    exposure_kind, _levels = primary_exposure_kind(
        universe_path=universe_path,
        primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
        exposure_groupings=exposure_groupings,
    )
    exp_source = str(
        (grouped.concept if grouped is not None else None)
        or primary_exposure_source
        or primary_exposure
        or ""
    ).strip()
    if grouped is not None or exposure_kind in {
        VariableKind.ORDINAL,
        VariableKind.CATEGORICAL,
        VariableKind.BINARY,
    }:
        family = "landmark_categorical"
        source_columns = (
            read_grouping_rules(grouped.parameters).read_columns
            if grouped is not None
            else ((str(primary_exposure),) if primary_exposure else ())
        )
        alternate_exposure_columns = tuple(
            spec.execution_variables[0]
            for spec in sensitivity_specs
            if spec.strategy == "alternate_exposure"
            and len(spec.execution_variables) == 1
        )
        required = landmark_categorical_required_columns(
            source_columns=source_columns,
            target_outcome=target_outcome,
            landmark=landmark,
            covariates=exact_covariate_columns,
            dependence=dependence,
            alternate_exposure_columns=alternate_exposure_columns,
        )
        alternate_sources = tuple(
            alt
            if host_derived_design_sources(alt) is not None
            else _kdigo_binding_stem(alt)
            for alt in alternate_exposure_columns
        )
        sources = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in (
                    exp_source,
                    target_outcome,
                    *landmark.source_materialization_variables,
                    *exact_covariates,
                    *alternate_sources,
                )
                if str(item or "").strip()
            )
        )
        op_cols = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in (
                    *(
                        col
                        for col in source_columns
                        if col and col != exp_source
                    ),
                    landmark.event_time_variable,
                    landmark.observation_duration_variable,
                    *covariate_op_columns,
                    *(
                        alt
                        for alt, alt_src in zip(
                            alternate_exposure_columns, alternate_sources
                        )
                        if alt != alt_src
                    ),
                )
                if str(item or "").strip()
            )
        )
    else:
        family = "landmark_spline"
        required = landmark_spline_required_columns(
            primary_exposure=primary_exposure,
            target_outcome=target_outcome,
            landmark=landmark,
            covariates=exact_covariate_columns,
            dependence=dependence,
        )
        sources = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in (
                    exp_source,
                    target_outcome,
                    *landmark.source_materialization_variables,
                    *exact_covariates,
                )
                if str(item or "").strip()
            )
        )
        exp_col = str(primary_exposure or "").strip()
        op_cols = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in (
                    exp_col if exp_col and exp_col != exp_source else "",
                    landmark.event_time_variable,
                    landmark.observation_duration_variable,
                    *covariate_op_columns,
                )
                if str(item or "").strip()
            )
        )
    host_cols = tuple(
        dict.fromkeys(
            col
            for col in (*required, exp_source)
            if col and host_derived_design_sources(col) is not None
        )
    )
    return LandmarkRuntimeColumnSpec(
        family=family,
        required_columns=required,
        source_concepts=sources,
        operationalized_columns=op_cols,
        host_derivation_columns=host_cols,
    )


def primary_exposure_kind(
    *,
    universe_path: Path | None,
    primary_exposure: str | None,
    primary_exposure_source: str | None,
    exposure_groupings: PlanningRunGroupings | None = None,
) -> tuple[VariableKind, tuple[str, ...]]:
    """Read a bound grouping's declaration, else classify the physical source."""

    grouped = _bound_exposure_group(
        exposure_groupings, primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
    )
    if grouped is not None:
        kind = (
            VariableKind.ORDINAL
            if grouped.transform == EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID
            else VariableKind.CATEGORICAL
        )
        # PlannedGroupColumn declares codes 1..levels in the owner's order,
        # including the unmeasured level when the grouping keeps one.
        return kind, tuple(str(code) for code in range(1, grouped.levels + 1))

    dtype = ""
    published: tuple[object, ...] | None = None
    if primary_exposure and universe_path is not None:
        try:
            import pyarrow.parquet as pq

            schema = pq.read_schema(universe_path)
            if primary_exposure in schema.names:
                dtype = str(schema.field(primary_exposure).type)
        except Exception as exc:  # noqa: BLE001 - retyped at this owner boundary
            raise WebScientificRuntimeProjectionError(
                "web_scientific_runtime_schema_unavailable",
                "The materialized universe schema could not be read for exposure routing.",
                details={"artifact": Path(universe_path).name, "reason": str(exc)[:500]},
            ) from exc
        published = _published_column_domain(universe_path, primary_exposure)
    return exposure_kind_for_dtype(
        primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
        dtype=dtype,
        published_levels=published,
    )


def _published_column_domain(
    universe_path: Path, column: str
) -> tuple[object, ...] | None:
    """The closed domain the materializer published for one physical column.

    A window maximum, minimum or first value of an event status keeps the
    status's two values, and the materializer says so in the universe's
    verified column metadata; a fraction, a count or a time publishes no
    domain.  A zero-row planning catalog has no materialized authority
    (``None``), so planning keeps the concept owner's rule.
    """

    try:
        verified = load_verified_materialized_cohort_authority(Path(universe_path))
    except MaterializedMetadataError as exc:
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_metadata_unverified",
            "The materialized universe's column metadata could not be verified for exposure routing.",
            details={"artifact": Path(universe_path).name, "reason": str(exc)[:500]},
        ) from exc
    if verified is None:
        return None
    for file_binding in verified.sidecar.files:
        binding = file_binding.columns.get(column)
        if binding is not None:
            return tuple(binding.metadata.allowed_values or ())
    return ()


def _planned_without_rows(universe_path: Path, column: str) -> bool:
    """Whether the universe is a metadata-only planning catalog.

    Only a catalog that holds no row and no materialized authority plans on
    metadata alone; prepared data always carry their verified authority.
    """

    try:
        import pyarrow.parquet as pq

        rows = pq.read_metadata(universe_path).num_rows
    except Exception as exc:  # noqa: BLE001 - retyped at this owner boundary
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_schema_unavailable",
            "The materialized universe schema could not be read for exposure routing.",
            details={"artifact": Path(universe_path).name, "reason": str(exc)[:500]},
        ) from exc
    return rows == 0 and _published_column_domain(universe_path, column) is None


def exposure_kind_for_dtype(
    *,
    primary_exposure: str | None,
    primary_exposure_source: str | None,
    dtype: str,
    published_levels: Sequence[object] | None = None,
) -> tuple[VariableKind, tuple[str, ...]]:
    """Classify an exposure from its names, schema dtype, and declared domain.

    Every Web consumer that routes on the exposure's kind (the signed runtimes
    and the launch's automatic functional-form safeguard) calls this one rule.
    ``published_levels`` is the domain the materializer published for the
    physical column itself; a published two-level domain makes an
    operationalized column (a window maximum of an event status) binary.
    ``None`` means there is no materialized authority (the zero-row planning
    catalog, or names alone), and planning reads the owners the materializer
    will apply instead (``_event_status_window_levels``).
    """

    hint = classify_variable(
        str(primary_exposure_source or primary_exposure or ""),
        dtype,
    )
    levels = tuple(str(value) for value in (hint.ordinal_levels or ()))
    if levels:
        return hint.kind, levels
    if "bool" in str(dtype or "").lower():
        # The type fixes this column's domain, and its values bind as
        # ``false``/``true`` whatever encoding the concept declares.
        return VariableKind.BINARY, (level_spelling(False), level_spelling(True))
    published = tuple(level_spelling(value) for value in published_levels or ())
    if len(published) == 2 and len(set(published)) == 2 and all(published):
        return VariableKind.BINARY, published
    declared = _declared_binary_levels(
        primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
        dtype=dtype,
    )
    if declared:
        return VariableKind.BINARY, declared
    if published_levels is None:
        status = _event_status_window_levels(
            primary_exposure=primary_exposure,
            primary_exposure_source=primary_exposure_source,
        )
        if status:
            return VariableKind.BINARY, status
    return hint.kind, ()


def _event_status_window_levels(
    *,
    primary_exposure: str | None,
    primary_exposure_source: str | None,
) -> tuple[str, ...]:
    """The two values a window summary of an event status will be published with.

    Metadata-only planning names an aggregated exposure
    ``<source>_<aggregation>`` before any row exists.  The materializer writes
    the window maximum, minimum or first value of an event-status concept as
    an event status with values 0 and 1, but a zero-row catalog has no column
    metadata to say so, and without levels the categorical landmark runtime
    cannot be signed.  Planning therefore reads the owners the materializer
    applies: the concept owner's event-status declaration and the summary the
    column names.  A mean (an event fraction), a count, a summary of a factor
    or a measurement, and a column that is not its declared source's own
    summary keep no levels.
    """

    exposure = str(primary_exposure or "").strip()
    source = str(primary_exposure_source or "").strip()
    if not source or not exposure.startswith(f"{source}_"):
        return ()
    if exposure[len(source) + 1 :] not in _EVENT_STATUS_WINDOW_AGGREGATIONS:
        return ()
    try:  # the concept owner's dictionary, read as the declared-domain rule reads it
        from easyicu.concept.export_metadata import concept_declares_event_status
        from easyicu.concept.loader import load_dictionary

        event_status = concept_declares_event_status(
            source, load_dictionary().get(source)
        )
    except Exception:  # noqa: BLE001 - an unreadable dictionary declares nothing
        return ()
    if not event_status:
        return ()
    return level_spelling(0), level_spelling(1)


def _declared_binary_levels(
    *,
    primary_exposure: str | None,
    primary_exposure_source: str | None,
    dtype: str,
) -> tuple[str, ...]:
    """The concept owner's closed two-level domain for the exposure column.

    Planning reads the same owner (``closed_planning_levels_for``) before any
    row exists, so a source-published event status such as a Sepsis-3 flag is
    a binary exposure there even though the zero-row catalog types it float64.
    The projection has to agree, or the reviewed categorical plan is signed to
    the continuous spline runtime.  The domain describes the concept's own
    values, so it applies only to the column named after its source concept;
    an operationalized column (a maximum, an onset time) is a different
    quantity.  A domain of three or more nominal levels also needs a reviewed
    reference level, which this row-free owner cannot choose, so it is left to
    the name and dtype rules above.  Levels are spelled the way the executor
    binds observed values (``level_spelling``: ``1.0`` → ``"1"``).
    """

    exposure = str(primary_exposure or "").strip()
    if not exposure or exposure != str(primary_exposure_source or "").strip():
        return ()
    declared, _basis = declared_domain_for_variable(
        ConceptDescriptor(name=exposure, dtype=dtype or "unknown", source_concept=exposure)
    )
    levels = tuple(level_spelling(value) for value in (declared or ()))
    if len(levels) != 2 or len(set(levels)) != 2 or not all(levels):
        return ()
    return levels


def categorical_adjustments(
    universe_path: Path, *, covariates: Sequence[str]
) -> tuple[str, ...]:
    """Classify only physically typed string/dictionary/boolean columns."""

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pq.read_schema(universe_path)
    except Exception as exc:  # noqa: BLE001 - retyped at this owner boundary
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_schema_unavailable",
            "The materialized universe schema could not be read for runtime binding.",
            details={"artifact": universe_path.name, "reason": str(exc)[:500]},
        ) from exc
    categorical: list[str] = []
    missing = [column for column in covariates if column not in schema.names]
    if missing:
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_columns_missing",
            "The exact adjustment set is absent from the materialized universe.",
            details={"missing_columns": missing},
        )
    for column in covariates:
        column_type = schema.field(column).type
        if (
            pa.types.is_string(column_type)
            or pa.types.is_large_string(column_type)
            or pa.types.is_dictionary(column_type)
            or pa.types.is_boolean(column_type)
        ):
            categorical.append(column)
            continue
        if not (
            pa.types.is_integer(column_type)
            or pa.types.is_floating(column_type)
            or pa.types.is_decimal(column_type)
        ):
            raise WebScientificRuntimeProjectionError(
                "web_scientific_runtime_covariate_encoding_unsupported",
                "An exact adjustment column has no deterministic supported encoding.",
                details={"column": column, "parquet_type": str(column_type)},
            )
    return tuple(categorical)


def _plan_bound_adjustment_domain(
    universe_path: Path, *, design_columns: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Seal every physically executable adjustment column and its encoding.

    A Planner-selectable roster is chosen during planning, so the projection
    cannot name it. It can still close the domain from the materialized
    universe *schema*: every column with a deterministic supported encoding
    (numeric → continuous; string/dictionary/boolean → categorical), minus the
    signed design coordinates. Columns with any other physical type are simply
    not admissible; the runtime owner rejects a roster outside this domain.
    Scientific admissibility (pre-time-zero availability) stays with the
    planning authority, which is stricter than this physical domain.
    """

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pq.read_schema(universe_path)
    except Exception as exc:  # noqa: BLE001 - retyped at this owner boundary
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_schema_unavailable",
            "The materialized universe schema could not be read for runtime binding.",
            details={"artifact": universe_path.name, "reason": str(exc)[:500]},
        ) from exc
    excluded = set(design_columns)
    admissible: list[str] = []
    categorical: list[str] = []
    for field in schema:
        if field.name in excluded:
            continue
        column_type = field.type
        if (
            pa.types.is_string(column_type)
            or pa.types.is_large_string(column_type)
            or pa.types.is_dictionary(column_type)
            or pa.types.is_boolean(column_type)
        ):
            admissible.append(field.name)
            categorical.append(field.name)
        elif (
            pa.types.is_integer(column_type)
            or pa.types.is_floating(column_type)
            or pa.types.is_decimal(column_type)
        ):
            admissible.append(field.name)
    return tuple(admissible), tuple(categorical)


_COVARIATE_METADATA_EXCLUDED_SUFFIXES = (
    "_n",
    "_measured",
    "_first_time",
    "_last_time",
    "_onset_time",
    "_available_at",
    "_time",
)
_COVARIATE_WINDOW_SUMMARY_SUFFIXES = (
    "_first",
    "_last",
    "_min",
    "_max",
    "_mean",
    "_median",
    "_sum",
    "_any",
    "_all",
)


def _normalize_covariate_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _normalize_dictionary_label(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _is_admissible_covariate_field(field: Any) -> bool:
    import pyarrow as pa

    name = str(getattr(field, "name", "") or "")
    if not name:
        return False
    lowered = name.lower()
    if any(lowered.endswith(suffix) for suffix in _COVARIATE_METADATA_EXCLUDED_SUFFIXES):
        return False
    column_type = field.type
    return bool(
        pa.types.is_string(column_type)
        or pa.types.is_large_string(column_type)
        or pa.types.is_dictionary(column_type)
        or pa.types.is_boolean(column_type)
        or pa.types.is_integer(column_type)
        or pa.types.is_floating(column_type)
        or pa.types.is_decimal(column_type)
    )


def _has_window_summary_suffix(column: str) -> bool:
    lowered = str(column or "").strip().lower()
    return any(
        lowered.endswith(suffix) and len(lowered) > len(suffix)
        for suffix in _COVARIATE_WINDOW_SUMMARY_SUFFIXES
    )


def _build_dictionary_label_index(
    concept_dictionary: Mapping[str, Sequence[Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    by_label: dict[str, set[str]] = {}
    by_token: dict[str, set[str]] = {}
    for concept_id, entry in concept_dictionary.items():
        cid = str(concept_id or "").strip()
        if not cid or not isinstance(entry, Sequence) or isinstance(entry, (str, bytes)):
            continue
        for idx in (0, 1):
            if idx >= len(entry):
                continue
            raw_label = str(entry[idx] or "").strip()
            if not raw_label:
                continue
            label_key = _normalize_dictionary_label(raw_label)
            if label_key:
                by_label.setdefault(label_key, set()).add(cid)
            token_key = _normalize_covariate_token(raw_label)
            if token_key:
                by_token.setdefault(token_key, set()).add(cid)
    return by_label, by_token


def _verified_sidecar_bindings_by_column(universe_path: Path) -> dict[str, Any]:
    try:
        verified = load_verified_materialized_cohort_authority(Path(universe_path))
    except MaterializedMetadataError:
        return {}
    if verified is None:
        return {}
    bindings: dict[str, Any] = {}
    for file_binding in verified.sidecar.files:
        for col_name, binding in file_binding.columns.items():
            bindings[str(col_name)] = binding
    return bindings


def _resolve_via_verified_sidecar(
    *,
    stems: set[str],
    admissible_columns: Sequence[str],
    sidecar_by_col: Mapping[str, Any],
) -> tuple[str, str] | None:
    if not sidecar_by_col or not stems:
        return None
    from easyicu.concept.metadata_projection import ConceptColumnRole
    from easyicu.research_agent.concept_availability import (
        concept_records_one_value_per_stay,
    )

    matching_direct: list[str] = []
    matching_all: list[tuple[str, Any]] = []
    for col in admissible_columns:
        binding = sidecar_by_col.get(col)
        if binding is None:
            continue
        source_concept = str(getattr(binding.metadata, "source_concept", "") or "").strip()
        if not source_concept:
            continue
        source_norm = _normalize_covariate_token(source_concept)
        if source_concept not in stems and source_norm not in stems:
            continue
        role = getattr(binding.metadata, "role", None)
        if role not in {
            ConceptColumnRole.VALUE,
            ConceptColumnRole.NUMERIC_AGGREGATE,
            ConceptColumnRole.EVENT_STATUS,
        }:
            continue
        matching_all.append((col, binding))
        if (
            role in {ConceptColumnRole.VALUE, ConceptColumnRole.EVENT_STATUS}
            and getattr(binding.metadata, "aggregation", None) is None
        ):
            matching_direct.append(col)

    if len(matching_direct) == 1:
        return matching_direct[0], "verified_sidecar_source_concept"

    if matching_all:
        first_candidates: list[str] = []
        for col, binding in matching_all:
            source_concept = str(binding.metadata.source_concept or "").strip()
            if not concept_records_one_value_per_stay(source_concept):
                continue
            if (
                binding.representation_transform == "window_numeric_first"
                and binding.derivation_window is not None
                and all(
                    other.metadata.source_concept == source_concept
                    and other.derivation_window == binding.derivation_window
                    for _other_col, other in matching_all
                )
            ):
                first_candidates.append(col)
        if len(first_candidates) == 1:
            return first_candidates[0], "verified_single_stay_sidecar"
    return None


def resolve_operational_covariates(
    universe_path: Path,
    *,
    declared_covariates: Sequence[str],
    operationalizations: Mapping[str, str],
    concept_dictionary: Mapping[str, Sequence[Any]] | None = None,
    concept_aliases: Mapping[str, str] | None = None,
    study: Mapping[str, Any] | None = None,
) -> CovariateOperationalizationResolution:
    """Resolve declared exact covariates against one materialized universe schema.

    Unambiguous 1-to-1 bindings (case/separator normalized concept id, concept
    alias, dictionary label alias, or verified single-stay sidecar provenance)
    are resolved host-side and recorded as ``host_derived`` with
    ``user_reviewed=False`` so the plan card keeps them visible for review.
    Unreviewed repeated-measurement summaries, genuinely ambiguous matches, and
    absent covariates never invent a column. Required terms fail closed with
    a typed card; optional Agent terms are recorded as omissions.
    """

    try:
        import pyarrow.parquet as pq

        schema = pq.read_schema(universe_path)
    except Exception as exc:  # noqa: BLE001 - retyped at this owner boundary
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_schema_unavailable",
            "The materialized universe schema could not be read for runtime binding.",
            details={"artifact": universe_path.name, "reason": str(exc)[:500]},
        ) from exc

    schema_names = set(schema.names)
    admissible_columns = tuple(
        field.name for field in schema if _is_admissible_covariate_field(field)
    )
    admissible_set = set(admissible_columns)
    normalized_to_columns: dict[str, list[str]] = {}
    for col in admissible_columns:
        token = _normalize_covariate_token(col)
        if token:
            normalized_to_columns.setdefault(token, []).append(col)

    if concept_dictionary is None:
        from easyicu.concept.catalog import CONCEPT_DICTIONARY

        active_dictionary: Mapping[str, Sequence[Any]] = CONCEPT_DICTIONARY
    else:
        active_dictionary = concept_dictionary

    if concept_aliases is None:
        from easyicu.research_agent.concept_availability import _CONCEPT_ALIASES

        active_aliases: Mapping[str, str] = _CONCEPT_ALIASES
    else:
        active_aliases = concept_aliases

    alias_lookup: dict[str, str] = {}
    for raw_alias, raw_target in active_aliases.items():
        target = str(raw_target or "").strip()
        if not target:
            continue
        key_lower = str(raw_alias or "").strip().lower()
        key_norm = _normalize_covariate_token(str(raw_alias or ""))
        if key_lower:
            alias_lookup[key_lower] = target
        if key_norm:
            alias_lookup[key_norm] = target

    dict_by_label, dict_by_token = _build_dictionary_label_index(active_dictionary)
    sidecar_by_col: dict[str, Any] | None = None

    bindings: list[CovariateOperationalizationBinding] = []
    missing: list[str] = []
    candidate_columns: dict[str, list[str]] = {}
    resolution_status: dict[str, str] = {}
    default_columns: dict[str, str] = {}
    omitted_optional: list[tuple[str, str]] = []

    for raw_declared in declared_covariates:
        declared = str(raw_declared or "").strip()
        raw_op = str(operationalizations.get(declared) or "").strip()

        # 1. Explicit user-supplied operationalization hitting a real column.
        if raw_op and raw_op != declared and raw_op in schema_names:
            bindings.append(
                CovariateOperationalizationBinding(
                    declared=declared,
                    materialized=raw_op,
                    source="explicit",
                    resolution_basis="user_operationalization",
                    user_reviewed=True,
                )
            )
            continue

        # 2. Exact column match (including identity placeholder {declared: declared}).
        if (not raw_op or raw_op == declared) and declared in schema_names:
            bindings.append(
                CovariateOperationalizationBinding(
                    declared=declared,
                    materialized=declared,
                    source="exact_column",
                    resolution_basis="exact_column",
                    user_reviewed=True,
                )
            )
            continue

        # 3. Host-side unambiguous 1-to-1 resolution (only when no conflicting explicit binding was supplied).
        explicit_conflict = bool(raw_op and raw_op != declared)
        norm = _normalize_covariate_token(declared)
        label_norm = _normalize_dictionary_label(declared)

        alias_target = alias_lookup.get(declared.lower()) or (
            alias_lookup.get(norm) if norm else None
        )
        dict_concepts: set[str] = set()
        if label_norm in dict_by_label:
            dict_concepts.update(dict_by_label[label_norm])
        if norm and norm in dict_by_token:
            dict_concepts.update(dict_by_token[norm])

        resolved_host: tuple[str, str] | None = None
        ambiguous_hits: list[str] = []

        if not explicit_conflict:
            # 3a. Case / separator normalized concept id.
            norm_hits = normalized_to_columns.get(norm, []) if norm else []
            if len(norm_hits) == 1:
                resolved_host = (norm_hits[0], "normalized_concept_id")
            elif len(norm_hits) > 1:
                ambiguous_hits.extend(norm_hits)

            # 3b. Concept alias -> single admissible column.
            if resolved_host is None and alias_target:
                alias_hits: list[str] = []
                if alias_target in admissible_set:
                    alias_hits.append(alias_target)
                else:
                    alias_norm = _normalize_covariate_token(alias_target)
                    alias_hits.extend(normalized_to_columns.get(alias_norm, []))
                unique_alias_hits = list(dict.fromkeys(alias_hits))
                if len(unique_alias_hits) == 1:
                    resolved_host = (unique_alias_hits[0], "concept_alias")
                elif len(unique_alias_hits) > 1:
                    ambiguous_hits.extend(unique_alias_hits)

            # 3c. Dictionary label / alias -> single admissible column.
            if resolved_host is None and dict_concepts:
                dict_hits: list[str] = []
                for cid in sorted(dict_concepts):
                    if cid in admissible_set:
                        dict_hits.append(cid)
                    else:
                        cid_norm = _normalize_covariate_token(cid)
                        dict_hits.extend(normalized_to_columns.get(cid_norm, []))
                unique_dict_hits = list(dict.fromkeys(dict_hits))
                if len(unique_dict_hits) == 1:
                    resolved_host = (unique_dict_hits[0], "dictionary_alias")
                elif len(unique_dict_hits) > 1:
                    ambiguous_hits.extend(unique_dict_hits)

            # 3d. Verified materialized cohort sidecar 1-to-1 provenance.
            if resolved_host is None:
                if sidecar_by_col is None:
                    sidecar_by_col = _verified_sidecar_bindings_by_column(universe_path)
                stems = {
                    token
                    for token in (
                        declared,
                        norm,
                        alias_target,
                        _normalize_covariate_token(alias_target or ""),
                        *dict_concepts,
                        *(_normalize_covariate_token(cid) for cid in dict_concepts),
                    )
                    if token
                }
                resolved_host = _resolve_via_verified_sidecar(
                    stems=stems,
                    admissible_columns=admissible_columns,
                    sidecar_by_col=sidecar_by_col,
                )

        if resolved_host is not None:
            col_name, basis = resolved_host
            bindings.append(
                CovariateOperationalizationBinding(
                    declared=declared,
                    materialized=col_name,
                    source="host_derived",
                    resolution_basis=basis,
                    user_reviewed=False,
                )
            )
            continue

        # 4. Unresolved: collect only real admissible candidate columns (never invent).
        if sidecar_by_col is None:
            sidecar_by_col = _verified_sidecar_bindings_by_column(universe_path)
        stems = {
            token
            for token in (
                declared,
                norm,
                raw_op if explicit_conflict else "",
                _normalize_covariate_token(raw_op) if explicit_conflict else "",
                alias_target,
                _normalize_covariate_token(alias_target or ""),
                *dict_concepts,
                *(_normalize_covariate_token(cid) for cid in dict_concepts),
            )
            if token
        }
        candidates_set: set[str] = set(col for col in ambiguous_hits if col in admissible_set)
        for col in admissible_columns:
            col_lower = col.lower()
            col_norm = _normalize_covariate_token(col)
            binding = sidecar_by_col.get(col)
            if binding is not None:
                src = str(getattr(binding.metadata, "source_concept", "") or "").strip()
                if src and (src in stems or _normalize_covariate_token(src) in stems):
                    candidates_set.add(col)
                    continue
            for stem in stems:
                stem_norm = _normalize_covariate_token(stem)
                if not stem_norm:
                    continue
                if col_norm == stem_norm:
                    candidates_set.add(col)
                    break
                if any(
                    col_lower == f"{stem_norm}{suffix}" or col_norm == f"{stem_norm}{suffix}"
                    for suffix in _COVARIATE_WINDOW_SUMMARY_SUFFIXES
                ):
                    candidates_set.add(col)
                    break

        ordered_candidates = [col for col in admissible_columns if col in candidates_set]
        if not ordered_candidates:
            status = "absent"
        elif len(ordered_candidates) == 1 and _has_window_summary_suffix(ordered_candidates[0]):
            status = "repeated_summary_unreviewed"
        else:
            status = "ambiguous"

        if study is not None:
            from easyicu.research_agent.planning.adjustment_authority import is_optional_study_adjustment

            if is_optional_study_adjustment(
                study, declared, identities=tuple(str(stem) for stem in stems),
            ):
                omitted_optional.append((declared, status))
                continue

        # FIRST_VALUE uniquely specifies an operation. Other registered rules
        # that allow alternatives cannot choose a default for the researcher.
        registered_first = [
            col for col in ordered_candidates
            if (binding := sidecar_by_col.get(col)) is not None
            and binding.representation_transform == "window_numeric_first"
            and binding.derivation_window is not None
            and binding.metadata.aggregation == "first"
            and classify_variable(binding.metadata.source_concept, "float64").aggregation_default
            == AggregationRule.FIRST_VALUE
        ]
        if len(registered_first) == 1 and not explicit_conflict:
            default_columns[declared] = registered_first[0]
        missing.append(declared)
        candidate_columns[declared] = ordered_candidates
        resolution_status[declared] = status

    if missing:
        from easyicu.webserver.pi_copilot.plan_decisions import (
            build_covariate_operationalization_decision_card,
        )

        card = build_covariate_operationalization_decision_card(
            missing_covariates=missing,
            candidate_columns=candidate_columns,
            resolution_status=resolution_status,
            declared_covariates=declared_covariates,
            operationalizations=operationalizations,
            default_columns=default_columns,
        )
        raise WebScientificRuntimeProjectionError(
            "web_covariate_operationalization_required",
            "An exact covariate requires a user-reviewed materialized-column binding.",
            details={
                "missing_operationalizations": missing,
                "field": "covariate_operationalizations",
                "candidate_columns": candidate_columns,
                "resolution_status": resolution_status,
                "decision_code": card["decision_code"],
                "decision_card": card,
            },
        )

    resolved = tuple(binding.materialized for binding in bindings)
    if len(resolved) != len(set(resolved)):
        seen: dict[str, list[str]] = {}
        for binding in bindings:
            seen.setdefault(binding.materialized, []).append(binding.declared)
        colliding = [
            declared
            for group in seen.values()
            if len(group) > 1
            for declared in group
        ]
        from easyicu.webserver.pi_copilot.plan_decisions import (
            build_covariate_operationalization_decision_card,
        )

        card = build_covariate_operationalization_decision_card(
            missing_covariates=colliding or list(declared_covariates),
            candidate_columns={
                declared: [
                    col
                    for col in admissible_columns
                    if _normalize_covariate_token(col).startswith(
                        _normalize_covariate_token(declared) or declared.lower()
                    )
                ]
                for declared in (colliding or list(declared_covariates))
            },
            resolution_status={
                declared: "ambiguous"
                for declared in (colliding or list(declared_covariates))
            },
            declared_covariates=declared_covariates,
            operationalizations=operationalizations,
            column_collision=True,
        )
        raise WebScientificRuntimeProjectionError(
            "web_covariate_operationalization_ambiguous",
            "Two exact covariates resolve to the same materialized column.",
            details={
                "resolved_covariates": list(resolved),
                "colliding_covariates": colliding,
                "decision_code": card["decision_code"],
                "decision_card": card,
            },
        )

    host_derived = tuple(
        binding for binding in bindings if binding.source == "host_derived"
    )
    return CovariateOperationalizationResolution(
        resolved_columns=resolved,
        bindings=tuple(bindings),
        host_derived_bindings=host_derived,
        omitted_optional=tuple(omitted_optional),
    )


def operational_covariates(
    universe_path: Path,
    *,
    declared_covariates: Sequence[str],
    operationalizations: Mapping[str, str],
) -> tuple[str, ...]:
    return resolve_operational_covariates(
        universe_path,
        declared_covariates=declared_covariates,
        operationalizations=operationalizations,
    ).resolved_columns


def _categorical_model_grid(
    *,
    sensitivity_specs: Sequence[PrespecifiedSensitivitySpec],
    primary_exposure: str,
    exposure_kind: VariableKind,
    exposure_levels: tuple[str, ...],
    universe_path: Path,
    covariates: tuple[str, ...],
    categorical_covariates: tuple[str, ...],
    declared_covariates: Sequence[str],
    scientific_configuration_sha256: str,
    plan_bound_roster: bool = False,
) -> dict[str, Any] | None:
    """Bind only typed alternate exposures and covariate forms to one grid."""

    specs = [
        spec for spec in sensitivity_specs
        if spec.strategy in {"alternate_exposure", "restricted_cubic_spline"}
    ]
    if not specs:
        return None
    if plan_bound_roster:
        # A covariate functional-form variant names an exact covariate. With a
        # Planner-selected roster the family template derives its
        # functional-form checks from the selected roster instead, so the
        # StudyContext spec has no executable owner here.
        unbound_forms = [
            spec.spec_id for spec in specs if spec.strategy == "restricted_cubic_spline"
        ]
        if unbound_forms:
            raise WebScientificRuntimeProjectionError(
                "web_model_grid_functional_form_requires_exact_roster",
                "A covariate functional-form sensitivity names an exact covariate; "
                "with a Planner-selected roster, remove the spec or set "
                "covariate_selection=exact.",
                details={"spec_ids": unbound_forms, "field": "sensitivity_specs"},
            )
    variants: list[dict[str, Any]] = [
        {"analysis_id": "reference", "metadata": {"axis": "primary", "source_spec_id": "primary"}}
    ]
    used_ids = {"reference"}
    for spec in specs:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", spec.spec_id) or spec.spec_id in used_ids:
            raise WebScientificRuntimeProjectionError(
                "web_model_grid_spec_id_invalid",
                "A model-grid sensitivity needs a unique stable analysis id.",
                details={"spec_id": spec.spec_id},
            )
        used_ids.add(spec.spec_id)
        if len(spec.execution_variables) != 1:
            raise WebScientificRuntimeProjectionError(
                "web_model_grid_source_ambiguous",
                "A model-grid variant requires one exact materialized source column.",
                details={"spec_id": spec.spec_id},
            )
        source = spec.execution_variables[0]
        variant: dict[str, Any] = {
            "analysis_id": spec.spec_id,
            "metadata": {"axis": spec.axis, "source_spec_id": spec.spec_id},
        }
        if spec.strategy == "alternate_exposure":
            kind, levels = primary_exposure_kind(
                universe_path=universe_path,
                primary_exposure=source,
                primary_exposure_source=source,
            )
            if source == primary_exposure or kind != exposure_kind or levels != exposure_levels:
                raise WebScientificRuntimeProjectionError(
                    "web_model_grid_exposure_definition_incompatible",
                    "The alternate exposure must have the primary model's closed level set.",
                    details={"spec_id": spec.spec_id, "source": source},
                )
            variant["exposure_column"] = source
        else:
            if source not in covariates and source in declared_covariates:
                source = covariates[list(declared_covariates).index(source)]
            if source not in covariates or source in categorical_covariates:
                raise WebScientificRuntimeProjectionError(
                    "web_model_grid_functional_form_source_invalid",
                    "The nonlinear source must be a primary continuous covariate.",
                    details={"spec_id": spec.spec_id, "source": source},
                )
            variant["nonlinear_terms"] = [{
                "source_column": source,
                "basis": "natural_cubic_spline",
                "degrees_of_freedom": 3,
                "center_before_basis": True,
            }]
        variants.append(variant)
    authority = build_current_case_scientific_runtime_authority({
        "schema_version": "easyicu.association_model_grid_runtime_authority/1",
        "authority_kind": "association_model_grid",
        "protocol_content_sha256": scientific_configuration_sha256,
        "plan_method": "verified_association_model_grid",
        "plan_intent": "Compare prespecified definitions and covariate forms on the signed landmark cohort.",
        "cohort_product": "artifact:analysis_cohort",
        "parent_product": "table:adjusted_association_estimates",
        "output_product": "table:association_sensitivity_grid",
        "reference_variant_id": "reference",
        "metadata_columns": ["axis", "source_spec_id"],
        "output_aliases": {},
        "variants": variants,
    })
    return authority.model_dump(mode="json")


def compile_landmark_categorical_runtime_projection(
    *,
    study: Mapping[str, Any],
    sensitivity_specs: Sequence[PrespecifiedSensitivitySpec],
    primary_exposure: str | None,
    primary_exposure_source: str | None,
    target_outcome: str | None,
    declared_covariates: Sequence[str],
    covariate_operationalizations: Mapping[str, str],
    target_is_event_status: bool,
    universe_path: Path,
    scientific_configuration_sha256: str,
    dependence: PlannedDependenceRequirement | None = None,
    exposure_groupings: PlanningRunGroupings | None = None,
    source_study: Mapping[str, Any] | None = None,
) -> WebScientificRuntimeProjection | None:
    """Compile an ordered/categorical exposure through the verified logit adapter."""

    landmark = one_sensitivity_spec(sensitivity_specs, strategy="landmark")
    if landmark is None:
        return None
    # ``exact`` seals the user-reviewed roster now; ``planner_selectable``
    # defers the roster to the reviewed plan and seals the executable domain
    # instead, so an agent-planned adjustment set still reaches the signed
    # deterministic executor without a second run.
    covariate_selection = str(study.get("covariate_selection") or "planner_selectable")
    if covariate_selection not in {"exact", "planner_selectable"}:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_categorical_authority_incomplete",
            "The landmark categorical design lacks executable typed coordinates.",
            details={"missing_fields": ["covariate_selection"]},
        )
    plan_bound_roster = covariate_selection != "exact"
    missing_fields: list[str] = []
    if not primary_exposure:
        missing_fields.append("primary_exposure")
    if not primary_exposure_source:
        missing_fields.append("primary_exposure_source")
    if not target_outcome:
        missing_fields.append("target_outcome")
    if not target_is_event_status:
        missing_fields.append("binary_event_status_outcome")
    if not plan_bound_roster and not declared_covariates:
        missing_fields.append("exact_covariates")
    if landmark.event_time_variable is None:
        missing_fields.append("landmark.event_time_variable")
    if landmark.observation_duration_variable is None:
        missing_fields.append("landmark.observation_duration_variable")
    if landmark.observation_duration_unit is None:
        missing_fields.append("landmark.observation_duration_unit")
    if not landmark.require_alive_at_landmark:
        missing_fields.append("landmark.require_alive_at_landmark")
    if not landmark.exclude_negative_event_times:
        missing_fields.append("landmark.exclude_negative_event_times")
    if missing_fields:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_categorical_authority_incomplete",
            "The landmark categorical design lacks executable typed coordinates.",
            details={"missing_fields": missing_fields},
        )
    if float(landmark.landmark_hours or 0.0) != 24.0:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_categorical_landmark_unsupported",
            "The verified categorical association adapter currently supports a 24-hour landmark.",
            details={"landmark_hours": landmark.landmark_hours},
        )
    if kdigo_observability_authority_missing(
        primary_exposure_source, primary_exposure
    ):
        from easyicu.webserver.dataio import ExportCohortError
        from easyicu.webserver.research_launch_scientific import (
            source_authority_owner_study,
            source_authority_export_path,
        )
        from easyicu.webserver.research_pipeline_run_errors import (
            ResearchPipelineRunError,
        )

        # A raw official-Demo study's receipts live in its registered export,
        # not the raw folder (S1540 sweep, Carbon b14r1). This only words the
        # remedy: an export that cannot be resolved reads as not derivable and
        # the typed stop below stands (Carbon b14r2). The launch study answers
        # for its copy, and only when it binds the same source (Carbon b16).
        try:
            remedy_export = (
                source_authority_export_path(source_authority_owner_study(
                    study, source_study, code="web_kdigo_observability_authority_missing",
                )) or None
                if isinstance(study, Mapping) else None
            )
        except (ResearchPipelineRunError, ExportCohortError, OSError, ValueError, KeyError, TypeError):
            remedy_export = None
        derivable = export_kdigo_strict_derivation_available(remedy_export)
        raise WebScientificRuntimeProjectionError(
            "web_kdigo_observability_authority_missing",
            "KDIGO execution requires an exposure that keeps incomplete observation evidence unknown.",
            details={
                "primary_exposure": primary_exposure,
                "primary_exposure_source": primary_exposure_source,
                "required_binding": "aki_stage_strict",
                "strict_derivation_available": derivable,
                "remedy": (
                    "select aki_stage_strict as the exposure: this source "
                    "carries the KDIGO evidence receipts, so the host "
                    "materializes the observability-preserving stage"
                    if derivable
                    else "re-extract the renal module so it carries the "
                    "per-component KDIGO evidence receipts"
                ),
            },
        )

    exposure_kind, levels = primary_exposure_kind(
        universe_path=universe_path,
        primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
        exposure_groupings=exposure_groupings,
    )
    grouped = _bound_exposure_group(
        exposure_groupings, primary_exposure=primary_exposure,
        primary_exposure_source=primary_exposure_source,
    )
    # The acquisition universe contains the sources; only the run's restaged
    # cohort contains the grouped column that the signed executor will read.
    source_columns = (str(primary_exposure),)
    if grouped is not None:
        # The grouping owner reconstructs complete declarations from the
        # verified record, including for legacy planning catalogs.
        source_columns = read_grouping_rules(grouped.parameters).read_columns
        primary_exposure = grouped.variable
    if exposure_kind not in {
        VariableKind.ORDINAL,
        VariableKind.CATEGORICAL,
        VariableKind.BINARY,
    }:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_categorical_exposure_incompatible",
            "The selected exposure is not typed as categorical, ordinal, or binary.",
            details={"exposure_kind": exposure_kind.value},
        )
    if not levels:
        if grouped is None and _planned_without_rows(universe_path, str(primary_exposure)):
            # Metadata planning compiles this before the run's grouping phase
            # (orchestration.exposure_grouping_phase). A source without a
            # closed level set, such as a total score's integer range, has no
            # contract to sign yet: a grouping the study states gives its
            # column level codes, and the run that binds the reviewed grouping
            # signs it, as a landmark spline yields to a grouped contract
            # (ScientificRuntimeAuthorities.for_planning_context). Prepared
            # data without a closed level set still stop below.
            return None
        raise WebScientificRuntimeProjectionError(
            "web_landmark_categorical_levels_unavailable",
            "The categorical landmark runtime requires a source-owned closed level set.",
            details={
                "primary_exposure": primary_exposure,
                "primary_exposure_source": primary_exposure_source,
            },
        )

    if plan_bound_roster:
        covariates: tuple[str, ...] = ()
        categorical: tuple[str, ...] = ()
        host_derived_bindings: tuple[dict[str, Any], ...] = ()
    else:
        cov_resolution = resolve_operational_covariates(
            universe_path,
            declared_covariates=tuple(declared_covariates),
            operationalizations=covariate_operationalizations,
        )
        covariates = cov_resolution.resolved_columns
        host_derived_bindings = tuple(
            binding.to_dict() for binding in cov_resolution.host_derived_bindings
        )
        categorical = categorical_adjustments(universe_path, covariates=covariates)
    grid = _categorical_model_grid(
        sensitivity_specs=sensitivity_specs,
        primary_exposure=str(primary_exposure),
        exposure_kind=exposure_kind,
        exposure_levels=levels,
        universe_path=universe_path,
        covariates=covariates,
        categorical_covariates=categorical,
        declared_covariates=() if plan_bound_roster else declared_covariates,
        scientific_configuration_sha256=scientific_configuration_sha256,
        plan_bound_roster=plan_bound_roster,
    )
    required_columns = set(
        landmark_categorical_required_columns(
            source_columns=source_columns,
            target_outcome=str(target_outcome),
            landmark=landmark,
            covariates=covariates,
            dependence=dependence,
            alternate_exposure_columns=tuple(
                variant["exposure_column"]
                for variant in (grid["variants"] if grid is not None else ())
                if variant.get("exposure_column")
            ),
        )
    )
    try:
        import pyarrow.parquet as pq

        schema_names = set(pq.read_schema(universe_path).names)
    except Exception as exc:  # pragma: no cover - classified above
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_schema_unavailable",
            "The materialized universe schema could not be read for runtime binding.",
            details={"artifact": universe_path.name, "reason": str(exc)[:500]},
        ) from exc
    absent = sorted(required_columns - schema_names)
    if absent:
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_columns_missing",
            "The landmark categorical runtime inputs are absent from the materialized universe.",
            details={"missing_columns": absent},
        )

    if plan_bound_roster:
        schema_version = "easyicu.landmark_categorical_association_runtime_authority/3"
    elif grid is not None:
        schema_version = "easyicu.landmark_categorical_association_runtime_authority/2"
    else:
        schema_version = "easyicu.landmark_categorical_association_runtime_authority/1"
    authority_body = {
        "schema_version": schema_version,
        "authority_kind": "landmark_categorical_association",
        "protocol_content_sha256": scientific_configuration_sha256,
        "cohort_method": "signed_landmark_analysis_cohort",
        "primary_method": "signed_landmark_categorical_association",
        "plan_intent": (
            "Estimate the adjusted categorical association among patients alive "
            "and observed at the prespecified 24-hour landmark."
        ),
        "landmark_spec_id": landmark.spec_id,
        "cohort_product": "artifact:analysis_cohort",
        "cohort_flow_product": "table:cohort_flow",
        "primary_product": "table:adjusted_association_estimates",
        "exposure_column": primary_exposure,
        "exposure_kind": exposure_kind.value,
        "exposure_levels": list(levels),
        "exposure_reference_level": str(grouped.contrast.reference) if grouped else levels[0],
        "primary_contrast_level": str(grouped.contrast.contrast) if grouped else levels[-1],
        "outcome_column": target_outcome,
        "event_time_column": landmark.event_time_variable,
        "observation_duration_column": landmark.observation_duration_variable,
        "observation_duration_unit": landmark.observation_duration_unit,
        "landmark_hours": 24,
        "exclude_negative_event_times": True,
        "require_alive_at_landmark": True,
        "required_adjustment_columns": list(covariates),
        "categorical_adjustment_columns": list(categorical),
        "dependence": (
            dependence.model_dump(mode="json")
            if dependence is not None
            else None
        ),
        "interpretation": "descriptive_prognostic_association_not_causal",
    }
    if grid is not None:
        authority_body["association_model_grid"] = grid
    if plan_bound_roster:
        # v3 bodies sign both optional coordinates explicitly (``None`` when
        # absent) so the digest matches the model's canonical dump without a
        # legacy field-drop rule.
        authority_body["association_model_grid"] = grid
        design_columns = [
            str(primary_exposure),
            *source_columns,
            str(target_outcome),
            str(landmark.event_time_variable),
            str(landmark.observation_duration_variable),
            *((dependence.group_source,) if dependence is not None else ()),
            *(
                variant["exposure_column"]
                for variant in (grid["variants"] if grid is not None else ())
                if variant.get("exposure_column")
            ),
        ]
        admissible, admissible_categorical = _plan_bound_adjustment_domain(
            universe_path, design_columns=design_columns
        )
        authority_body["plan_bound_adjustment_roster"] = {
            "authority": "plan_primary_model",
            "admissible_columns": list(admissible),
            "admissible_categorical_columns": list(admissible_categorical),
            "sealed": False,
        }
    authority = build_current_case_scientific_runtime_authority(
        authority_body
    ).model_dump(mode="json")
    return signed_projection(
        authority,
        scientific_configuration_sha256=scientific_configuration_sha256,
        host_derived_covariate_bindings=host_derived_bindings,
    )


def _separate_landmark_models(
    decisions: Sequence[ExposureArrangementDecision | Mapping[str, Any]],
    *,
    schema: Any,
    primary: str,
    primary_source: str,
    analysis_columns: Mapping[str, str],
) -> tuple[SeparateLandmarkExposure, ...]:
    import pyarrow.types as types

    models: dict[str, SeparateLandmarkExposure] = {}
    for raw in decisions:
        decision = ExposureArrangementDecision.model_validate(raw)
        if decision.option == "only_primary" or decision.primary not in {primary, primary_source}:
            continue
        for named in decision.additional:
            column = named if named in schema.names else analysis_columns.get(named, named)
            if column not in schema.names:
                raise WebScientificRuntimeProjectionError(
                    "exposure_arrangement_source_unavailable",
                    "A separately requested exposure is absent from the materialized source.",
                    details={"missing_concepts": [named]},
                )
            dtype = schema.field(column).type
            if not (types.is_integer(dtype) or types.is_floating(dtype) or types.is_decimal(dtype)):
                raise WebScientificRuntimeProjectionError(
                    "exposure_arrangement_design_unavailable",
                    "The signed spline design requires a numeric separately modelled exposure.",
                    details={"concept": named},
                )
            role = "secondary" if decision.option == "analyse_both" else "sensitivity"
            if column == primary or (column in models and models[column].role != role):
                raise WebScientificRuntimeProjectionError(
                    "exposure_arrangement_binding_conflict",
                    "The requested arrangement does not bind distinct, unambiguous model owners.",
                    details={"concept": named},
                )
            models[column] = SeparateLandmarkExposure(column=column, role=role)
    return tuple(models.values())


def compile_landmark_spline_runtime_projection(
    *,
    study: Mapping[str, Any],
    sensitivity_specs: Sequence[PrespecifiedSensitivitySpec],
    primary_exposure: str | None,
    primary_exposure_source: str | None,
    target_outcome: str | None,
    declared_covariates: Sequence[str],
    covariate_operationalizations: Mapping[str, str],
    target_is_event_status: bool,
    universe_path: Path,
    scientific_configuration_sha256: str,
    dependence: PlannedDependenceRequirement | None = None,
    exposure_decisions: Sequence[ExposureArrangementDecision | Mapping[str, Any]] = (),
    exposure_analysis_columns: Mapping[str, str] | None = None,
) -> WebScientificRuntimeProjection | None:
    """Return a signed runtime projection only for one fully closed design.

    Absence of either a landmark or RCS request means this owner is not
    applicable.  Once both are present, every remaining field is required and
    failures are explicit rather than silently falling back to agent-coded
    analysis.
    """

    landmark = one_sensitivity_spec(sensitivity_specs, strategy="landmark")
    spline = one_sensitivity_spec(sensitivity_specs, strategy="restricted_cubic_spline")
    if landmark is None or spline is None:
        return None

    covariate_selection = str(study.get("covariate_selection") or "planner_selectable")
    if covariate_selection not in {"exact", "planner_selectable"}:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_spline_authority_incomplete",
            "The landmark spline design is user-selected but lacks executable coordinates.",
            details={"missing_fields": ["covariate_selection"]},
        )
    plan_bound_roster = covariate_selection != "exact"
    missing_fields: list[str] = []
    if not primary_exposure:
        missing_fields.append("primary_exposure")
    if not primary_exposure_source:
        missing_fields.append("primary_exposure_source")
    if not target_outcome:
        missing_fields.append("target_outcome")
    if not target_is_event_status:
        missing_fields.append("binary_event_status_outcome")
    if not plan_bound_roster and not declared_covariates:
        missing_fields.append("exact_covariates")
    if landmark.event_time_variable is None:
        missing_fields.append("landmark.event_time_variable")
    if landmark.observation_duration_variable is None:
        missing_fields.append("landmark.observation_duration_variable")
    if landmark.observation_duration_unit is None:
        missing_fields.append("landmark.observation_duration_unit")
    if not landmark.require_alive_at_landmark:
        missing_fields.append("landmark.require_alive_at_landmark")
    if not landmark.exclude_negative_event_times:
        missing_fields.append("landmark.exclude_negative_event_times")
    if missing_fields:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_spline_authority_incomplete",
            "The landmark spline design is user-selected but lacks executable coordinates.",
            details={"missing_fields": missing_fields},
        )

    if float(landmark.landmark_hours or 0.0) != 24.0:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_spline_landmark_unsupported",
            "The verified Web landmark spline adapter currently supports a 24-hour landmark.",
            details={"landmark_hours": landmark.landmark_hours},
        )
    spline_sources = set(spline.execution_variables)
    if primary_exposure_source not in spline_sources and primary_exposure not in spline_sources:
        raise WebScientificRuntimeProjectionError(
            "web_landmark_spline_exposure_binding_mismatch",
            "The RCS sensitivity is not bound to the configured primary exposure.",
            details={
                "primary_exposure": primary_exposure,
                "primary_exposure_source": primary_exposure_source,
                "spline_execution_variables": sorted(spline_sources),
            },
        )

    if plan_bound_roster:
        covariates: tuple[str, ...] = ()
        categorical: tuple[str, ...] = ()
        host_derived_bindings: tuple[dict[str, Any], ...] = ()
    else:
        cov_resolution = resolve_operational_covariates(
            universe_path,
            declared_covariates=tuple(declared_covariates),
            operationalizations=covariate_operationalizations,
        )
        covariates = cov_resolution.resolved_columns
        host_derived_bindings = tuple(
            binding.to_dict() for binding in cov_resolution.host_derived_bindings
        )
        categorical = categorical_adjustments(
            universe_path, covariates=covariates
        )
    required_columns = set(
        landmark_spline_required_columns(
            primary_exposure=str(primary_exposure),
            target_outcome=str(target_outcome),
            landmark=landmark,
            covariates=covariates,
            dependence=dependence,
        )
    )
    try:
        import pyarrow.parquet as pq

        schema = pq.read_schema(universe_path)
    except Exception as exc:  # pragma: no cover - classified by helper above
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_schema_unavailable",
            "The materialized universe schema could not be read for runtime binding.",
            details={"artifact": universe_path.name, "reason": str(exc)[:500]},
        ) from exc
    absent = sorted(required_columns - set(schema.names))
    if absent:
        raise WebScientificRuntimeProjectionError(
            "web_scientific_runtime_columns_missing",
            "The landmark spline runtime inputs are absent from the materialized universe.",
            details={"missing_columns": absent},
        )

    separate_models = _separate_landmark_models(
        exposure_decisions, schema=schema, primary=str(primary_exposure),
        primary_source=str(primary_exposure_source), analysis_columns=exposure_analysis_columns or {},
    )
    if plan_bound_roster:
        spline_schema_version = "easyicu.landmark_spline_runtime_authority/5"
    elif dependence is not None:
        spline_schema_version = "easyicu.landmark_spline_runtime_authority/4"
    else:
        spline_schema_version = "easyicu.landmark_spline_runtime_authority/2"
    plan_bound_body: dict[str, Any] = {}
    if plan_bound_roster:
        admissible, admissible_categorical = _plan_bound_adjustment_domain(
            universe_path,
            design_columns=[
                str(primary_exposure),
                str(target_outcome),
                str(landmark.event_time_variable),
                str(landmark.observation_duration_variable),
                *(model.column for model in separate_models),
                *((dependence.group_source,) if dependence is not None else ()),
            ],
        )
        plan_bound_body["plan_bound_adjustment_roster"] = {
            "authority": "plan_primary_model",
            "admissible_columns": list(admissible),
            "admissible_categorical_columns": list(admissible_categorical),
            "sealed": False,
        }
    authority = build_current_case_scientific_runtime_authority(
        {
            "schema_version": spline_schema_version,
            "authority_kind": "landmark_spline_association",
            "protocol_content_sha256": scientific_configuration_sha256,
            "plan_method": "signed_landmark_restricted_cubic_spline",
            "plan_intent": (
                "Execute the user-reviewed 24-hour landmark restricted-cubic-"
                "spline association and its prespecified linear sensitivity."
            ),
            "plan_outputs": [
                "table:landmark_rcs_curve",
                "table:landmark_rcs_contrasts",
                "table:landmark_linear_sensitivity",
                "table:landmark_adjusted_absolute_risk",
                "table:landmark_population_flow",
                "table:landmark_variable_opportunity_sensitivity",
                "log:landmark_scientific_runtime_receipt",
            ],
            "exposure_column": primary_exposure,
            "outcome_column": target_outcome,
            "outcome_time_column": landmark.event_time_variable,
            "observation_duration_column": landmark.observation_duration_variable,
            "observation_duration_unit": landmark.observation_duration_unit,
            "landmark_hours": 24,
            "required_adjustment_columns": list(covariates),
            "categorical_adjustment_columns": list(categorical),
            "alternative_exposure_columns": [],
            **(
                {"separate_exposure_models": [model.model_dump(mode="json") for model in separate_models]}
                if separate_models else {}
            ),
            "dependence": (
                dependence.model_dump(mode="json")
                if dependence is not None
                else None
            ),
            "adjusted_absolute_risk_product": (
                "table:landmark_adjusted_absolute_risk"
            ),
            "population_flow_product": "table:landmark_population_flow",
            "variable_opportunity_sensitivity_product": (
                "table:landmark_variable_opportunity_sensitivity"
            ),
            "spline_knot_quantiles": [0.10, 0.50, 0.90],
            "spline_reference": "median_in_primary_population",
            "curve_quantile_range": [0.10, 0.90],
            "curve_points": 41,
            "linear_sensitivity_per_unit": 1.0,
            "interpretation": "descriptive_prognostic_association_not_causal",
            **plan_bound_body,
        }
    ).model_dump(mode="json")
    return signed_projection(
        authority,
        scientific_configuration_sha256=scientific_configuration_sha256,
        host_derived_covariate_bindings=host_derived_bindings,
    )


__all__ = [
    "CovariateOperationalizationBinding",
    "CovariateOperationalizationResolution",
    "LandmarkRuntimeColumnSpec",
    "WebScientificRuntimeProjection",
    "WebScientificRuntimeProjectionError",
    "categorical_adjustments",
    "compile_landmark_categorical_runtime_projection",
    "compile_landmark_spline_runtime_projection",
    "compile_web_scientific_runtime_projection",
    "exposure_kind_for_dtype",
    "filter_executable_exposure_groupings",
    "kdigo_observability_authority_missing",
    "export_kdigo_strict_derivation_available",
    "kdigo_strict_derivation_available",
    "landmark_categorical_required_columns",
    "landmark_runtime_column_spec",
    "landmark_spline_required_columns",
    "required_host_derivations",
    "one_sensitivity_spec",
    "operational_covariates",
    "primary_exposure_kind",
    "resolve_operational_covariates",
    "signed_projection",
]
