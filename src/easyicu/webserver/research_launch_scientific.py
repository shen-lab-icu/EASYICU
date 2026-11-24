"""Scientific configuration and materialization facts for pipeline launch."""

from __future__ import annotations

import dataclasses
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

from easyicu.research_agent.acquisition.first_icu_stay import FirstIcuStayBinding
from easyicu.research_agent.acquisition.patient_grouping import PatientGroupingBinding
from easyicu.research_agent.contracts.trajectory_design import FixedWindowTrajectoryDesign
from easyicu.research_agent.icu_rules import VariableKind
from easyicu.research_agent.orchestration.exposure_grouping_phase import PlanningRunGroupings
from easyicu.research_agent.planning.population_spec import PopulationSpec
from easyicu.research_agent.planning.target_trial_compile import (
    target_trial_acquisition,
)
from easyicu.research_agent.planning.target_trial_spec import TargetTrialSpec
from easyicu.research_agent.research_context.export_selection import SelectionBasis
from easyicu.webserver import dataio, primary_cohort, source_identity_authority
from easyicu.webserver import study_contexts as study_context_owner
from easyicu.webserver.research_pipeline_run_errors import (
    ResearchPipelineRunError,
    WINDOWED_SUMMARY_STOP_MESSAGES,
)
from easyicu.webserver.study_intent import explicit_outcome_concepts
from easyicu.webserver.study_scientific_configuration import (
    ScientificConfiguration,
    ScientificConfigurationError,
)

#: The materializer's companion of a typed event status: the first time in the
#: window its source recorded it present, in hours from ICU admission
#: (``cohort.materializer``; ``ConceptColumnRole.EVENT_TIME``).
_EVENT_ONSET_SUFFIX = "_onset_time"

_MATERIALIZED_FEATURE_SUFFIXES = tuple(
    sorted(
        (
            "_first_time",
            "_last_time",
            _EVENT_ONSET_SUFFIX,
            "_measured",
            "_first",
            "_last",
            "_mean",
            "_max",
            "_min",
            "_n",
        ),
        key=len,
        reverse=True,
    )
)


def _clean_text(value: Any, limit: int = 1_200) -> str:
    return re.sub(r"\\s+", " ", str(value or "")).strip()[:limit]


def _target_outcome(study: Mapping[str, Any]) -> Optional[str]:
    return ScientificConfiguration.inspect(study).executable_target_outcome()


def _primary_exposure(study: Mapping[str, Any]) -> Optional[str]:
    return ScientificConfiguration.inspect(study).executable_primary_exposure()


def _primary_exposure_aggregation(study: Mapping[str, Any]) -> Optional[str]:
    """Return the StudyContext-owned repeated-measure aggregation coordinate."""

    return ScientificConfiguration.inspect(study).primary_exposure_aggregation()


def _configured_covariates(study: Mapping[str, Any]) -> tuple[str, ...]:
    try:
        return ScientificConfiguration.inspect(study).covariates()
    except ScientificConfigurationError as exc:
        raise ResearchPipelineRunError(exc.code, str(exc), details=exc.details) from exc


def _configured_covariate_selection(study: Mapping[str, Any]) -> str:
    """Return the one validated owner coordinate for adjustment authority."""

    try:
        return ScientificConfiguration.inspect(study).covariate_selection()
    except ScientificConfigurationError as exc:
        raise ResearchPipelineRunError(exc.code, str(exc), details=exc.details) from exc


def _configured_sensitivity_specs(study: Mapping[str, Any]) -> tuple[Any, ...]:
    """Load only the typed sensitivity authority owned by StudyContext."""

    try:
        specs = ScientificConfiguration.inspect(study).sensitivity_specs()
    except ScientificConfigurationError as exc:
        raise ResearchPipelineRunError(exc.code, str(exc), details=exc.details) from exc

    analysis_design = study.get("analysis_design")
    if not isinstance(analysis_design, Mapping):
        return specs
    primary_is_patient_clustered = (
        str(analysis_design.get("analysis_unit") or "").strip().lower()
        == "icu_stay"
        and str(analysis_design.get("variance_estimator") or "").strip().lower()
        == "cluster_robust"
        and str(analysis_design.get("cluster_unit") or "").strip().lower()
        == "patient"
    )
    if not primary_is_patient_clustered:
        return specs

    # Older Copilot builds recorded the primary dependence model a second
    # time as a requested sensitivity.  The Research Agent then correctly
    # asked for a separate execution that has no distinct estimand.  Normalize
    # that legacy state at the host boundary while preserving real repeated-
    # stay sensitivities such as first-stay or non-readmission restrictions.
    return tuple(
        spec
        for spec in specs
        if not (
            str(getattr(spec, "axis", "") or "") == "repeated_stays"
            and str(getattr(spec, "strategy", "") or "") == "cluster_robust"
        )
    )


def _runtime_projection_sensitivity_specs(
    sensitivity_specs: tuple[Any, ...],
    *,
    primary_exposure_source: str,
    primary_exposure: str = "",
    universe_path: Optional[Path] = None,
    exposure_groupings: PlanningRunGroupings | None = None,
) -> tuple[Any, ...]:
    """Add only the deterministic runtime's automatic nonlinear safeguard.

    A user-selected landmark must close exposure opportunity in the primary
    estimator.  When the researcher has not requested a competing functional-
    form sensitivity, the signed landmark runtime supplies its standard RCS
    primary plus linear sensitivity as a plan-owned automatic remediation.  It
    is not written back to StudyContext or projected as a user request.  The
    exposure's kind comes from the projection's own rule, read on the universe
    the projection signs (its schema and published column metadata), so an
    exposure the projection binds as binary never receives the continuous
    safeguard. A bound grouping supplies its declared kind before the source
    is classified. Without a universe only the names and grouping are read.
    The universe is read only for a landmark design that could receive the
    safeguard, and an unreadable universe keeps the projection's reason code.
    """

    if not primary_exposure_source:
        return sensitivity_specs
    strategies = {
        str(getattr(item, "strategy", "") or "") for item in sensitivity_specs
    }
    axes = {str(getattr(item, "axis", "") or "") for item in sensitivity_specs}
    if "landmark" not in strategies or "functional_form" in axes:
        return sensitivity_specs
    from easyicu.webserver.scientific_runtime_projection import (
        WebScientificRuntimeProjectionError,
        primary_exposure_kind,
    )

    try:
        exposure_kind, _levels = primary_exposure_kind(
            universe_path=Path(universe_path) if universe_path is not None else None,
            primary_exposure=primary_exposure,
            primary_exposure_source=primary_exposure_source,
            exposure_groupings=exposure_groupings,
        )
    except WebScientificRuntimeProjectionError as exc:
        raise ResearchPipelineRunError(exc.code, str(exc), details=exc.details) from exc
    if exposure_kind != VariableKind.CONTINUOUS:
        return sensitivity_specs
    from easyicu.research_agent.planning.sensitivity_authority import (
        PrespecifiedSensitivitySpec,
    )

    automatic = PrespecifiedSensitivitySpec(
        spec_id="easyicu_auto_primary_exposure_rcs",
        axis="functional_form",
        strategy="restricted_cubic_spline",
        execution_variables=(primary_exposure_source,),
    )
    return (*sensitivity_specs, automatic)


_CHOICE_CAUSE = re.compile(r"[a-z][a-z0-9_]{2,79}")


def _choice_cause(exc: BaseException) -> str:
    """A category code for a choice that did not resolve; never a path or a value."""

    text = str(exc)
    return text if _CHOICE_CAUSE.fullmatch(text) else type(exc).__name__


def _signed_choice_resolution(study: Mapping[str, Any]) -> tuple[Any, str]:
    """The raw Demo choice's source identity for ``study``, or ``None`` and why.

    The choice is signed on the study's full scientific configuration, so it
    answers only the study it was signed on. A launch's copies (the
    materialization study, the runner's candidate planning study) and a
    researcher's pending update read as stale here; a caller that holds such
    a copy passes the launch study as its authority instead (B14, Carbon
    b16: no reread of the stored study, which may have moved on).
    """

    from easyicu.research_agent.authority.filesystem import AuthorityFilesystemError
    from easyicu.webserver.pi_copilot.demo_planning_authority import resolve_choice

    try:
        return resolve_choice(study), ""
    except (ValueError, OSError, KeyError, TypeError, AttributeError, dataio.ExportCohortError,
            AuthorityFilesystemError) as exc:
        return None, _choice_cause(exc)


def source_authority_export_path(study: Mapping[str, Any]) -> str:
    """The export whose raw source answers a study's identity questions.

    A raw official-Demo study plans from the raw folder, which is not an
    export package. Its signed choice binds that folder to the registered
    official export of the same raw source (B9, 2026-11-19: a first-stay
    raw Demo study could neither compile nor launch). Without a choice that
    resolves, the bound path stays, so the authorities refuse as before. A
    caller holding a copy of the launch study passes the launch study itself
    (``authority_study`` / ``source_study``, B14).
    """

    source = study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    path = _clean_text(source.get("path"), 2_000)
    if not path or not study.get("demo_planning_authority_ref"):
        return path
    from easyicu.webserver import sources

    identity, _cause = _signed_choice_resolution(study)
    registered = sources.stored_source_path_for_identity(identity) if identity is not None else None
    return _clean_text(registered, 2_000) if registered else path


def verified_patient_grouping(
    study: Mapping[str, Any],
) -> Optional[PatientGroupingBinding]:
    """The bound source's verified patient grouping, whatever the study's design.

    ``None`` when the study binds no source or the source has no grouping; an
    authority that fails its checks refuses with its typed reason.
    """

    source = study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    export_path = source_authority_export_path(study)
    database = _clean_text(source.get("database"), 80)
    if not export_path or not database:
        return None
    try:
        return source_identity_authority.resolve_study_patient_grouping(
            export_path=export_path,
            database=database,
        )
    except source_identity_authority.PatientGroupingAuthorityError as exc:
        raise ResearchPipelineRunError(
            exc.code,
            str(exc),
            details=exc.details,
        ) from exc


def declared_longitudinal_design(study: Mapping[str, Any]) -> Optional[str]:
    """The design a study declares that reads each stay's long trajectory, if any.

    A trajectory design reads the trajectory itself. A hospital landmark reads
    its at-risk set from verified wide follow-up columns; other landmarks
    still need the long trajectory. A grouped materialization emits no
    trajectory (``acquisition.foundation``), except beside a time-varying
    specification, whose owner applies the grouping to both row spaces.
    """

    if any(
        spec.strategy == "time_varying" for spec in _configured_sensitivity_specs(study)
    ):
        return None
    if _validate_trajectory_design(study) is not None:
        return "trajectory_design"
    if any(
        spec.strategy == "landmark"
        and getattr(spec, "observation_duration_variable", None)
        != "hospital_followup_time_hours"
        for spec in _configured_sensitivity_specs(study)
    ):
        return "landmark"
    return None


def _patient_grouping_for_analysis_design(
    study: Mapping[str, Any],
) -> Optional[PatientGroupingBinding]:
    """Carry verified identity before a stay-based study chooses its inference.

    A wide cohort can report repeated patients or propose clustered inference
    only if it retains the source's grouping. Its presence does not change the
    declared estimator. Long trajectories retain their existing identity owner.
    """

    raw = study.get("analysis_design")
    design = raw if isinstance(raw, Mapping) else {}
    if study_context_owner.analysis_design_reads_patient_grouping(design):
        cluster_unit = _clean_text(design.get("cluster_unit"), 80)
        if cluster_unit != "patient":
            raise ResearchPipelineRunError(
                "research_pipeline_cluster_unit_unsupported",
                "The current Web runner supports clustered inference only for a verified patient grouping.",
                details={
                    "cluster_unit": cluster_unit or None,
                    "supported_cluster_units": ["patient"],
                },
            )
    elif (
        design.get("analysis_unit") != "icu_stay"
        or declared_longitudinal_design(study) is not None
    ):
        return None
    return verified_patient_grouping(study)


def _source_authority_cause(study: Mapping[str, Any]) -> Dict[str, Any]:
    """Why a raw Demo study's signed choice did not resolve, for a refusal.

    ``source_authority_export_path`` keeps the bound path when the choice
    does not resolve; a refusal that follows names that cause instead of
    hiding it (B14).
    """

    if not study.get("demo_planning_authority_ref"):
        return {}
    identity, cause = _signed_choice_resolution(study)
    # A category code only (S1546): never a path, a count or a row.
    return {"source_authority_cause": cause} if identity is None and cause else {}


def source_authority_owner_study(
    study: Mapping[str, Any], authority_study: Optional[Mapping[str, Any]], *, code: str,
) -> Mapping[str, Any]:
    """The study whose source answers ``study``'s identity question.

    ``authority_study`` is the launch's own study when ``study`` is a variant
    of it; it must bind the same source and the same raw Demo choice, so it
    can never lend its source to another study's cohort (Carbon b15).
    """

    if authority_study is None:
        return study
    if (not isinstance(authority_study, Mapping)
            or authority_study.get("data_source") != study.get("data_source")
            # No choice reads alike whether the key is absent, None or empty (Carbon b17).
            or (authority_study.get("demo_planning_authority_ref") or "")
            != (study.get("demo_planning_authority_ref") or "")
            or authority_study.get("id") != study.get("id")):
        raise ResearchPipelineRunError(
            code, "The launch study and its variant do not bind the same source.",
            details={"first_icu_stay_reason_code": "authority_study_source_mismatch"},
        )
    return authority_study


def _first_icu_stay_for_cohort(
    study: Mapping[str, Any],
    *,
    authority_study: Optional[Mapping[str, Any]] = None,
) -> Optional[FirstIcuStayBinding]:
    """Resolve the verified coordinate a first-stay cohort requires, or refuse.

    An ICU-readmission indicator is not this authority: only a coordinate the
    host derived from the bound official stay table says which stay came
    first for each patient.

    ``study`` supplies the cohort. ``authority_study`` is the launch's own
    study when ``study`` is a variant of it (a materialization study): the
    source is resolved through the study the raw Demo choice was signed on
    (B14, UX leg 3 en, 2026-11-20).
    """

    if not primary_cohort.first_icu_stay_only(study.get("cohort")):
        return None
    owner_study = source_authority_owner_study(
        study, authority_study, code="research_pipeline_first_stay_restriction_unverified")
    source = owner_study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    export_path = source_authority_export_path(owner_study)
    database = _clean_text(source.get("database"), 80)
    binding: Optional[FirstIcuStayBinding] = None
    reason_code = "first_icu_stay_authority_unavailable"
    cause: Dict[str, Any] = {}
    if export_path and database:
        try:
            binding = source_identity_authority.resolve_study_first_icu_stay(
                export_path=export_path,
                database=database,
            )
        except source_identity_authority.PatientGroupingAuthorityError as exc:
            reason_code = exc.code
            cause = {
                key: value
                for key, value in exc.details.items()
                if key in {"database", "cause_code"}
            }
    if binding is not None:
        return binding
    raise ResearchPipelineRunError(
        "research_pipeline_first_stay_restriction_unverified",
        (
            "The selected source cannot prove which ICU stay came first for each "
            "patient, so the first-stay restriction cannot be applied."
        ),
        details={
            "field": "cohort.exclude_readmissions",
            "first_stay_restriction_status": "unverified_in_selected_export",
            "first_icu_stay_reason_code": reason_code,
            **cause,
            **_source_authority_cause(owner_study),
            "icu_readmission_is_first_patient_stay_authority": False,
            "safe_alternatives": [
                {
                    "id": "patient_clustered_all_stays",
                    "requires": "verified_patient_grouping",
                    "changes_scientific_question": False,
                },
                {
                    "id": "descriptive_only_without_independence_sensitive_inference",
                    "changes_scientific_question": True,
                },
            ],
        },
    )


def _first_icu_stay_per_hospitalization_for_cohort(
    study: Mapping[str, Any], *, authority_study: Optional[Mapping[str, Any]] = None,
):
    """Resolve the distinct hospital-level restriction; never substitute patient-first.

    ``authority_study`` as in ``_first_icu_stay_for_cohort`` (B14).
    """
    if not primary_cohort.first_icu_stay_per_hospitalization_only(study.get("cohort")):
        return None
    owner_study = source_authority_owner_study(
        study, authority_study, code="research_pipeline_hospital_first_stay_restriction_unverified")
    source = owner_study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    try:
        binding = source_identity_authority.resolve_study_first_icu_stay_per_hospitalization(
            export_path=source_authority_export_path(owner_study),
            database=_clean_text(source.get("database"), 80),
        )
    except source_identity_authority.PatientGroupingAuthorityError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_hospital_first_stay_restriction_unverified", str(exc),
            details={"field": "cohort.first_icu_stay_per_hospitalization", "reason_code": exc.code,
                     **_source_authority_cause(owner_study)},
        ) from exc
    if binding is None:
        raise ResearchPipelineRunError(
            "research_pipeline_hospital_first_stay_restriction_unverified",
            "The selected source cannot prove the first ICU stay within each hospitalization.",
            details={"field": "cohort.first_icu_stay_per_hospitalization", **_source_authority_cause(owner_study)},
        )
    return binding


def resolve_study_analysis_design(study: Mapping[str, Any]) -> Dict[str, str]:
    """Resolve legacy descriptive scope identically for planning and launch.

    A confirmation may complete an absent legacy design, but cannot decide
    which of two contradictory persisted scientific commitments is newer.
    """
    raw = study.get("analysis_design")
    if raw is not None and not isinstance(raw, Mapping):
        raise ResearchPipelineRunError(
            "research_pipeline_analysis_design_invalid",
            "The typed analysis design is invalid.",
            details={"field": "analysis_design"},
        )
    design = dict(raw or {})
    confirmations = study.get("confirmations")
    if (
        isinstance(confirmations, Mapping)
        and confirmations.get("plan_timing_descriptive_only") is True
    ):
        descriptive = {
            "analysis_family": "descriptive_epidemiology",
            "analysis_unit": "icu_stay",
            "variance_estimator": "none_counts_only",
        }
        if any(design.get(key, value) != value for key, value in descriptive.items()) or design.get("cluster_unit"):
            raise ResearchPipelineRunError(
                "research_pipeline_descriptive_confirmation_conflict",
                "The descriptive-only confirmation conflicts with the explicit "
                "analysis design. Review a consistent study revision before planning or execution.",
                details={"field": "analysis_design", "remediation_route": "agent_plan_revision"},
            )
        design.update(descriptive)
    from easyicu.research_agent.contracts.analysis_design import AnalysisDesignConflict, validate_analysis_family_ceiling

    try:
        validate_analysis_family_ceiling(
            analysis_family=design.get("analysis_family"),
            variance_estimator=design.get("variance_estimator", ""),
        )
    except AnalysisDesignConflict as exc:
        raise ResearchPipelineRunError(
            exc.code, str(exc),
            details={"field": "analysis_design", "remediation_route": "agent_plan_revision", "requires_user_authorization": False},
        ) from exc
    return design


def study_design_family(study: Mapping[str, Any]) -> Optional[str]:
    """The typed family the launch plans ``study`` on, or ``None``.

    The launch writes this family into the run's ``inferred_analysis_family``
    and the Planner plans on it. A design that does not resolve is refused by
    the launch's own validation, not here.
    """

    try:
        family = resolve_study_analysis_design(study).get("analysis_family")
    except ResearchPipelineRunError:
        return None
    return _clean_text(family, 80) or None


def _validate_trajectory_design(
    study: Mapping[str, Any],
) -> Optional[FixedWindowTrajectoryDesign]:
    """Surface a contradictory trajectory declaration before spending anything.

    The trajectory projection owns this policy; calling it here only moves the
    same refusal earlier, to the point where the user can still fix the study
    without having paid for a materialization.  Returns the typed design, or
    ``None`` for a study that declares no trajectory.
    """

    from easyicu.webserver.scientific_runtime_projection import (
        WebScientificRuntimeProjectionError,
    )
    from easyicu.webserver.trajectory_runtime_projection import (
        validate_trajectory_design_declaration,
    )

    try:
        return validate_trajectory_design_declaration(study)
    except WebScientificRuntimeProjectionError as exc:
        raise ResearchPipelineRunError(
            exc.code, str(exc), details=exc.details
        ) from exc


def _validate_analysis_design(study: Mapping[str, Any]) -> Dict[str, str]:
    """Fail closed without substituting a different inferential design."""

    _validate_trajectory_design(study)
    raw = resolve_study_analysis_design(study)
    if not raw:
        if _primary_exposure(study) and _target_outcome(study):
            raise ResearchPipelineRunError(
                "research_pipeline_analysis_design_required",
                (
                    "An exposure-outcome analysis requires a typed analysis "
                    "unit and variance estimator before pipeline launch."
                ),
                details={
                    "field": "analysis_design",
                    "required_fields": ["analysis_unit", "variance_estimator"],
                },
            )
        return {}
    analysis_unit = _clean_text(raw.get("analysis_unit"), 80)
    variance_estimator = _clean_text(raw.get("variance_estimator"), 80)
    cluster_unit = _clean_text(raw.get("cluster_unit"), 80)
    if not analysis_unit or not variance_estimator:
        raise ResearchPipelineRunError(
            "research_pipeline_analysis_design_incomplete",
            "The typed analysis design is missing its analysis unit or variance estimator.",
            details={"field": "analysis_design"},
        )
    _first_icu_stay_for_cohort(study)
    _first_icu_stay_per_hospitalization_for_cohort(study)
    dependence_finding = study_context_owner.analysis_dependence_finding(dict(study))
    if dependence_finding is not None:
        raise ResearchPipelineRunError(
            "research_pipeline_repeated_stay_dependence_unaddressed",
            (
                "Repeat ICU stays are retained, but the typed inference "
                "design does not address within-patient dependence."
            ),
            details={
                key: value
                for key, value in dependence_finding.items()
                if key != "error"
            },
        )
    if study_context_owner.analysis_design_reads_patient_grouping(raw):
        grouping = _patient_grouping_for_analysis_design(study)
        if grouping is None:
            raise ResearchPipelineRunError(
                "research_pipeline_cluster_variance_unsupported",
                (
                    "This source and executor do not expose a verified grouping "
                    "coordinate for the requested patient-clustered inference."
                ),
                details={
                    "analysis_unit": analysis_unit,
                    "variance_estimator": variance_estimator,
                    "cluster_unit": cluster_unit or None,
                    "grouping_coordinate_status": "unavailable_or_unverified",
                    "first_stay_restriction_status": "unverified_in_selected_export",
                    "safe_alternatives": [
                        {
                            "id": "provide_verified_patient_grouping",
                            "executable_now": False,
                            "changes_scientific_question": False,
                        },
                        {
                            "id": "descriptive_only_without_independence_sensitive_inference",
                            "executable_now": True,
                            "changes_scientific_question": True,
                        },
                    ],
                },
            )
        return {
            "analysis_unit": analysis_unit,
            "variance_estimator": variance_estimator,
            "cluster_unit": "patient",
            "grouping_coordinate": grouping.output_identity_column,
        }
    # A bootstrap of stays: the analysis design's ceiling keeps it to causal
    # inference, whose suite computes it.
    if variance_estimator in {"none_counts_only", "bootstrap"}:
        return {
            "analysis_unit": analysis_unit,
            "variance_estimator": variance_estimator,
        }
    if variance_estimator != "model_based":
        raise ResearchPipelineRunError(
            "research_pipeline_variance_estimator_unsupported",
            "The current deterministic association executor does not implement the requested variance estimator.",
            details={
                "analysis_unit": analysis_unit,
                "variance_estimator": variance_estimator,
                "supported_variance_estimators": [
                    "model_based",
                    "none_counts_only",
                ],
            },
        )
    return {
        "analysis_unit": analysis_unit,
        "variance_estimator": variance_estimator,
    }


def validate_analysis_design_for_execution(
    study: Mapping[str, Any],
) -> Dict[str, str]:
    """Public, read-only capability gate for the current Web runner.

    Copilot uses this before spending a one-turn configuration grant so it can
    tell the user that a scientifically requested design is not executable by
    the selected source/runner.  The launch path calls the same owner logic
    again; this preview never weakens the authoritative launch gate.
    """

    return _validate_analysis_design(study)


def _analysis_requires_longitudinal_trajectory(
    study: Mapping[str, Any],
    *,
    validated_design: Mapping[str, str],
) -> bool:
    """Return whether the approved estimand needs row-level time trajectories."""

    for spec in _configured_sensitivity_specs(study):
        if spec.strategy in {"landmark", "time_varying"}:
            return True
    return validated_design.get("variance_estimator") != "none_counts_only"


def _validate_primary_concept_selection(
    study: Mapping[str, Any],
    primary_exposure: Optional[str],
) -> None:
    """Enforce the concept owner's user-intent selection policy at launch."""

    from easyicu.concept.selection_policy import (
        concept_id_for_module,
        concept_selection_authority_key,
        concept_selection_confirmation_key,
        evaluate_concept_selection,
    )

    # Only the persisted scientific question can authorize an explicit-only
    # variant. Exposure labels and analysis prose are model-produced fields;
    # accepting them here would let a plan authorize its own semantic drift.
    intent = str(study.get("question") or "")
    confirmations = study.get("confirmations")
    governed: list[tuple[str, str]] = []
    if primary_exposure:
        governed.append((str(primary_exposure), "execution_concepts.primary_exposure"))
    for module in study.get("modules") or ():
        concept_id = concept_id_for_module(module)
        if concept_id:
            governed.append((concept_id, f"modules.{module}"))

    seen: set[str] = set()
    for concept_id, field in governed:
        if concept_id in seen:
            continue
        seen.add(concept_id)
        confirmation_key = concept_selection_confirmation_key(concept_id)
        authority_key = concept_selection_authority_key(concept_id)
        owner_confirmed = bool(
            isinstance(confirmations, Mapping)
            and confirmations.get(confirmation_key)
            and confirmations.get(authority_key)
        )
        decision = evaluate_concept_selection(
            concept_id,
            user_intent=intent,
            owner_confirmed=owner_confirmed,
        )
        if decision.allowed:
            continue
        raise ResearchPipelineRunError(
            decision.reason_code,
            (
                "The configured study selects an explicit-only concept "
                "variant that the user did not request."
            ),
            details={**decision.to_dict(), "field": field},
        )


def _source_concept_for_operational_column(
    column: str,
    *,
    by_id: Mapping[str, Any],
) -> Optional[str]:
    """Resolve a wide materialized column back to its exported source concept."""

    # Some user-facing clinical concepts are published by a versioned
    # composite output whose loader/source name is intentionally different.
    # Materialization must follow that declarative owner mapping just as the
    # post-materialization resolver does; otherwise a reviewed ``sep3`` plan
    # silently omits its exposure because the package stores
    # ``sep3_sofa1``.  Ambiguous composite families remain fail-closed.
    from easyicu.concept_output_sources import resolve_composite_concept_output

    resolved = resolve_composite_concept_output(column, by_id.keys())
    if resolved is not None:
        return resolved
    for suffix in _MATERIALIZED_FEATURE_SUFFIXES:
        if column.endswith(suffix):
            source_concept = column[: -len(suffix)]
            if source_concept in by_id:
                return source_concept
    return None


def _cohort_window(study: Mapping[str, Any]) -> tuple[float, float]:
    window_finding = study_context_owner.materialization_window_finding(dict(study))
    try:
        return ScientificConfiguration.inspect(study).materialization_window(
            window_finding=window_finding
        )
    except ScientificConfigurationError as exc:
        raise ResearchPipelineRunError(exc.code, str(exc), details=exc.details) from exc


def _configured_modules(study: Mapping[str, Any]) -> tuple[str, ...]:
    return ScientificConfiguration.inspect(study).modules()


# The cohort materializer interprets every outer-window offset from ICU
# admission (``study_contexts.materialization_window_finding``), so the anchor
# is the single executable value rather than a scientific choice.  The duration
# is EasyICU's standing outer feature window for an unplanned study.
_NEUTRAL_MATERIALIZATION_ANCHOR = "icu_admission"
_NEUTRAL_MATERIALIZATION_HOURS = 24.0


def _time_window_absent(raw: Any) -> bool:
    return raw is None or (isinstance(raw, Mapping) and not raw)


def launch_materialization_window(study: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the outer window a launch of this StudyContext materializes.

    A declared window is returned as declared, for its owner to validate at
    launch; a wholly absent one is the standing neutral window that
    ``_neutral_materialization_scope`` applies to exactly the same studies.
    ``None`` means a declared value that is not a window object, which the
    launch refuses.  A caller that must know the window a candidate plan was
    planned under reads it here instead of restating the default.
    """

    raw = study.get("time_window")
    if _time_window_absent(raw):
        return {
            "hours": _NEUTRAL_MATERIALIZATION_HOURS,
            "anchor": _NEUTRAL_MATERIALIZATION_ANCHOR,
        }
    return dict(raw) if isinstance(raw, Mapping) else None


#: A package that declares itself the study's complete prepared input
#: (``agent_pipeline_runs._metadata_only_planning_catalog`` reads the same mode).
_STUDY_LOCAL_PREPARED_COHORT = "study_local_prepared_cohort"


@dataclasses.dataclass(frozen=True)
class ExportCohortRefusal:
    """Why a new plan or run may not analyze the bound export's rows.

    ``code`` is the error the launch raises.  ``reason_codes`` is its cause:
    the mismatch codes, or the reason a cohort is not an executable
    extraction contract.
    """

    code: Literal[
        "research_pipeline_export_cohort_mismatch",
        "research_pipeline_export_cohort_invalid",
    ]
    reason_codes: tuple[str, ...]
    cause: Optional[BaseException] = dataclasses.field(
        default=None, compare=False, repr=False
    )

    def error(self) -> ResearchPipelineRunError:
        if self.code == "research_pipeline_export_cohort_invalid":
            return ResearchPipelineRunError(
                self.code,
                "The study's cohort or the bound export's recorded cohort is not an "
                "executable extraction contract.",
                details={"reason_code": self.reason_codes[0]},
            )
        return ResearchPipelineRunError(
            self.code,
            "The bound export does not hold the rows of the cohort this study "
            "states (details.mismatch_codes): it was extracted for another "
            "cohort or under an earlier rule, or it records no population for a "
            "cohort that only extraction applies. Retrying will fail "
            "identically; run easyicu_start_extraction to extract the study's "
            "cohort.",
            details={"mismatch_codes": list(self.reason_codes)},
        )


def bound_export_cohort_refusal(
    study: Mapping[str, Any], export_path: Optional[str]
) -> Optional[ExportCohortRefusal]:
    """The refusal a new plan or run on the bound export meets, or ``None``.

    Data Extraction records in each manifest the cohort contract the export
    was extracted for and the rule that executed it.  A study changed after
    extraction, or bound to an export prepared for another cohort, would
    otherwise analyze those rows under the cohort it states: a family
    template re-applies typed age and stay bounds and the host the first
    ICU stay, a progressive plan only the predicates its Planner writes,
    and nothing a concept-derived or diagnosis population, so a Sepsis-3
    study over an all-ICU export analyzes every stay.  A folder without a
    prepared manifest
    is left to the package validation that requires one.  A package that
    records no extraction contract (an export from before contracts were
    recorded) cannot be compared; it serves a study that states only typed
    age or stay bounds, which a family template re-applies (a progressive
    plan only through its Planner's predicates), but not a concept-derived
    or diagnosis population, which nothing after extraction applies.  A
    study-local prepared cohort
    declares itself the study's complete input.

    The launch raises this refusal (``_require_export_holds_study_cohort``).
    The Copilot workflow reads it before offering a plan, so it never offers
    a start that the launch refuses.
    """

    from easyicu.webserver.pi_copilot.extraction_handoff import (
        bound_export_mismatches,
        compile_study_cohort,
    )

    if not export_path:
        return None
    manifest = dataio.read_prepared_export_manifest(str(export_path))
    if manifest is None:
        return None
    try:
        if isinstance(manifest.get("cohort_contract"), Mapping):
            mismatches = bound_export_mismatches(study, manifest)
        elif str(manifest.get("entry_mode") or "") == _STUDY_LOCAL_PREPARED_COHORT:
            mismatches = ()
        else:
            stated = compile_study_cohort(study)
            unreapplied = bool(
                stated["preset"] in primary_cohort.CONCEPT_DERIVED_PRESETS
                or stated["icd_enabled"]
            )
            mismatches = ("registered_export_cohort_unrecorded",) if unreapplied else ()
    except dataio.ExportCohortError as exc:
        return ExportCohortRefusal(
            code="research_pipeline_export_cohort_invalid",
            reason_codes=(str(exc.error),),
            cause=exc,
        )
    if not mismatches:
        return None
    return ExportCohortRefusal(
        code="research_pipeline_export_cohort_mismatch",
        reason_codes=tuple(mismatches),
    )


def _require_export_holds_study_cohort(
    study: Mapping[str, Any], export_path: str
) -> None:
    """Refuse an export whose rows are not the population the study states."""

    refusal = bound_export_cohort_refusal(study, export_path)
    if refusal is not None:
        raise refusal.error() from refusal.cause


def bound_export_selection_basis(
    study: Mapping[str, Any], export_path: Optional[str]
) -> SelectionBasis:
    """How the host knows what selected the bound export's rows.

    ``export_contract`` only when the export's manifest records the cohort
    contract it was extracted for, and that contract selects this study's
    rows under the rule Data Extraction executes now
    (``bound_export_mismatches``): the study's executed criteria are then
    what selected the export's rows.  ``package_declaration`` when a
    study-local prepared cohort records no contract but declares itself the
    study's complete input, which the launch accepts
    (``_require_export_holds_study_cohort``): its rows are the study's
    population by criteria the host does not know.  Anything else (an export
    from before contracts were recorded, a folder without a manifest, a
    contract that does not hold the study's rows) is ``unrecorded``: what
    selected its rows is not known, so nothing may be declared as already
    applied to them, nor that nothing was.
    """

    from easyicu.webserver.pi_copilot.extraction_handoff import (
        bound_export_mismatches,
    )

    if not export_path:
        return "unrecorded"
    manifest = dataio.read_prepared_export_manifest(str(export_path))
    if manifest is None:
        return "unrecorded"
    if isinstance(manifest.get("cohort_contract"), Mapping):
        try:
            mismatches = bound_export_mismatches(study, manifest)
        except dataio.ExportCohortError:
            return "unrecorded"
        return "unrecorded" if mismatches else "export_contract"
    if str(manifest.get("entry_mode") or "") == _STUDY_LOCAL_PREPARED_COHORT:
        return "package_declaration"
    return "unrecorded"


def bound_export_selection_report(
    export_path: Optional[str],
) -> Optional[Dict[str, Any]]:
    """The bound export's own count of the stays its selection kept, verbatim.

    Data Extraction writes ``cohort_report`` beside the cohort contract
    ``bound_export_selection_basis`` reads: the source's stays, each
    criterion with the stays it excluded, and a cap with the rule that chose
    the stays it kept.  The launch reads it from the same manifest, once, and
    records it for a recorded selection in
    ``data_constraints.source_selection.export_report``;
    ``research_context.export_selection`` alone reads it.  ``None`` without a
    manifest or a report.
    """

    if not export_path:
        return None
    manifest = dataio.read_prepared_export_manifest(str(export_path))
    if manifest is None:
        return None
    report = manifest.get("cohort_report")
    return dict(report) if isinstance(report, Mapping) else None


def bound_export_event_time_semantics(export_path: Optional[str]) -> Dict[str, str]:
    """What each event time the bound export issues is, as its producer labels it.

    The native export labels every event-time companion it issues in the
    outcome file's time-axis audit, ``death_time`` by the death time its source
    records (``easyicu.utils.death_time_semantics``).  The launch reads the
    label from the same manifest ``bound_export_selection_basis`` reads, once,
    and planning reads it from ``data_constraints.event_time_semantics``; no
    later stage opens the export again.  An export that labels none (written
    before the label, a folder without a manifest, a prepared package) gives
    an empty mapping, and so do two files that label one companion
    differently: the launch still records it, so that planning can tell a
    source whose death time nobody labelled from a context older than the
    record.
    """

    if not export_path:
        return {}
    manifest = dataio.read_prepared_export_manifest(str(export_path))
    if manifest is None:
        return {}
    labelled: Dict[str, str] = {}
    for record in manifest.get("files") or []:
        audit = record.get("time_axis_audit") if isinstance(record, Mapping) else None
        if not isinstance(audit, Mapping):
            continue
        companion = audit.get("event_time_companion")
        semantics = audit.get("event_time_semantics")
        if not (isinstance(companion, str) and companion.strip()):
            continue
        if not (isinstance(semantics, str) and semantics.strip()):
            continue
        if (
            labelled.setdefault(companion.strip(), semantics.strip())
            != semantics.strip()
        ):
            return {}
    return labelled


def _neutral_materialization_scope(
    study: Mapping[str, Any], *, export_path: str
) -> Dict[str, Any]:
    """Fill only the *materialization scope* a Planner-only run cannot infer.

    Owner note: this answers "what may EasyICU load when the user has not
    chosen a scope", never "what does this study analyse".  Exposure, outcome,
    cohort, covariates and the analytic window stay unset so the Planner --
    their owner -- proposes them for one human review.  Without this, a
    plan-only run demanded ``modules`` and ``time_window`` up front, which is
    exactly the slot-by-slot interrogation the plan exists to replace.

    The scope is deliberately hypothesis-free and as wide as the bound package
    allows: every module the package actually carries, and the standing outer
    window.  Values the caller already set are never overwritten.
    """

    patched = dict(study)
    applied: List[str] = []

    # Only a *wholly absent* scope is defaulted.  A scope the user or model
    # already committed to -- even a partial or non-executable one, such as a
    # prose window label carrying no hours -- must keep reaching its owner's
    # validation.  Completing it here would silently execute a different study
    # than the one the conversation agreed to.
    raw_modules = patched.get("modules")
    if raw_modules is None or (
        isinstance(raw_modules, (list, tuple)) and not raw_modules
    ):
        # The scope is the modules of the package the run materializes: a
        # raw official-Demo folder's are its raw tables, so a signed choice
        # reads its registered export's (B12, UX leg 3 en 2026-11-19: the
        # round-2 launch scoped to raw tables had no stay-level denominator).
        try:
            described = dataio.describe_source_tables(
                bound_source_authority_path(export_path, study), planning_metadata_only=True
            )
        except Exception:  # noqa: BLE001 - scope default must never mask the
            described = {}  # owner's own manifest/inventory error below
        available = [
            str(module).strip().lower()
            for module in (described.get("modules") or [])
            if str(module).strip()
        ]
        if available:
            patched["modules"] = sorted(dict.fromkeys(available))
            applied.append("modules")

    if _time_window_absent(patched.get("time_window")):
        patched["time_window"] = launch_materialization_window(patched)
        applied.append("time_window")

    if applied:
        patched["materialization_scope_source"] = {
            "owner": "easyicu.webserver.agent_pipeline_runs",
            "kind": "easyicu_neutral_default",
            "applied_fields": applied,
        }
    return patched


def _normalized_metadata_planning_operationalized_columns(
    values: Sequence[str],
) -> tuple[str, ...]:
    normalized: list[str] = []
    for raw in values:
        value = str(raw or "").strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
            raise ResearchPipelineRunError(
                "research_pipeline_planning_operationalization_invalid",
                "The metadata-only planning schema contains an invalid "
                "operationalized column.",
            )
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def _metadata_planning_operationalized_columns(
    *,
    primary_exposure_source: Optional[str],
    primary_exposure_aggregation: Optional[str],
    covariates: Sequence[str],
    covariate_selection: str,
    covariate_operationalizations: Mapping[str, Any],
    sensitivity_specs: Sequence[Any],
    exposure_onset_column: Optional[str] = None,
) -> tuple[str, ...]:
    """Project host-owned analysis columns into the zero-row plan schema.

    Planner canary runs deliberately read no patient rows, but their schema
    still has to expose every operational column that the host has already
    bound. Otherwise an exact adjustment set becomes impossible to satisfy:
    using its materialized column is rejected as unavailable, while omitting
    it is rejected as changing the user's adjustment decision.
    """

    values: list[str] = []
    if primary_exposure_source and primary_exposure_aggregation:
        values.append(f"{primary_exposure_source}_{primary_exposure_aggregation}")
    if exposure_onset_column:
        # A declared survival design binds the exposure's producer-owned onset;
        # its owner names the column.
        values.append(exposure_onset_column)
    if covariate_selection == "exact":
        mapping = {
            str(key or "").strip(): str(value or "").strip()
            for key, value in covariate_operationalizations.items()
        }
        values.extend(mapping.get(name, name) for name in covariates)
    for spec in sensitivity_specs:
        values.extend(getattr(spec, "source_materialization_variables", ()) or ())
        # The outcome owner derives event time and may also derive follow-up
        # duration during real materialization.  They are intentionally absent
        # from source concept selection, but the zero-row catalog still needs
        # both owner-issued output columns so the host can bind the exact
        # landmark runtime without reading patient rows.
        for derived in (
            getattr(spec, "event_time_variable", None),
            getattr(spec, "observation_duration_variable", None),
        ):
            if derived:
                values.append(derived)
    return _normalized_metadata_planning_operationalized_columns(values)


#: Combined KDIGO stage bindings a question can name ("KDIGO AKI stage").  They
#: share the 0-3 stage space of the observability-preserving alternative, so
#: the concept owner's canonical reading changes no quantity.  Component stages
#: and binary AKI phenotypes are deliberately not here: substituting the
#: combined stage for them would change the question.
_COMBINED_KDIGO_STAGE_BINDINGS = frozenset(
    {"aki_stage", "aki_stage_reference", "aki_stage_source_native", "kdigo_stage"}
)


def _observability_preserving_exposure(
    concept: Optional[str], export_path: Optional[str]
) -> Optional[str]:
    """Read a named combined KDIGO stage the way its concept owner defines it.

    The concept owner (``concept.selection_policy``) declares that a stage
    whose zero absorbs never-assessed stays is the wrong exposure, and names
    the observability-preserving alternative.  The Web runtime refuses the
    collapsed binding as an exposure, so proposing it would guarantee a plan
    that cannot run.  When the bound source carries the evidence receipts the
    alternative is derived from, the named stage is read as that alternative;
    otherwise the reading is left unchanged and the runtime's own refusal
    (with its re-extraction remedy) still applies.
    """

    if concept not in _COMBINED_KDIGO_STAGE_BINDINGS or not export_path:
        return concept
    from easyicu.concept.selection_policy import concept_selection_policy
    from easyicu.webserver.scientific_runtime_projection import (
        export_kdigo_strict_derivation_available,
    )

    policy = concept_selection_policy(concept)
    alternative = policy.canonical_alternative if policy is not None else None
    if not alternative or not export_kdigo_strict_derivation_available(export_path):
        return concept
    return alternative


@dataclasses.dataclass(frozen=True)
class _BoundSourceColumns:
    concepts: frozenset[str]
    recorded_events: frozenset[str] | None

    def __call__(self, concept: Optional[str]) -> Optional[str]:
        from easyicu.concept_output_sources import resolve_composite_concept_output

        if not concept:
            return concept
        return resolve_composite_concept_output(concept, self.concepts) or concept


def _bound_source_column(
    export_path: Optional[str], *, database: str | None = None, metadata_only: bool = False,
) -> _BoundSourceColumns:
    """Read a named concept as the bound source's owner-declared output column.

    Some public concepts are published by a versioned composite output under a
    different column name (``concept_output_sources``). Package materialization
    already follows that owner mapping. A planning coordinate must name the same
    column, or the zero-row planning schema never carries the requested concept
    and no plan can bind it. Absent or ambiguous outputs leave the name as is.
    """

    from easyicu.research_agent.acquisition.catalog import build_available_catalog

    available: frozenset[str] = frozenset()
    recorded_events = None
    if export_path:
        path = Path(export_path).expanduser()
        from easyicu.research_agent.intake.export_package import ExportPackageError
        from easyicu.webserver.dataio import ExportCohortError
        from easyicu.webserver.raw_preparation_dependencies import native_planning_metadata
        unreadable = False
        try:
            native = native_planning_metadata(export_path=path, database=database)
        except ResearchPipelineRunError as exc:
            # Native metadata that cannot be verified fails before any
            # fallback, unless the owner states the manifest declares none,
            # which is not drift (Carbon b14r1 below; Carbon b28).
            if (exc.code == "research_pipeline_planning_native_metadata_invalid"
                    and exc.details.get("column_metadata_declared") is not False):
                raise
            native, unreadable = None, True
        except (ExportCohortError, ExportPackageError, OSError, ValueError, KeyError, TypeError):
            native, unreadable = None, True
            recorded_events = frozenset()
        if native is not None:
            available = frozenset(item.concept_id for item in native["catalog"].concepts)
            recorded_events = frozenset(
                item.concept_id for item in native["catalog"].concepts if item.column_role == "event_status"
            )
        elif not unreadable and not metadata_only:
            # No native package: the existing catalog contract. A package whose
            # native metadata cannot be read leaves the name as is (Carbon
            # b14r1) and is never snapshotted: this is proposal context, and the
            # launch's package check refuses that package with its typed stop.
            try:
                source = build_available_catalog(path)
            except (FileNotFoundError, OSError, ValueError):
                source = None
            if source is not None:
                available = frozenset(item.concept_id for item in source.concepts)

    return _BoundSourceColumns(available, recorded_events)


def _stated_exposure_concept(
    text: Optional[str], catalog_by_id: Mapping[str, Any]
) -> Optional[str]:
    """The concept the study's exposure field names, read like the question."""

    from easyicu.webserver.study_intent import KEYWORD_PROVENANCE, deterministic_intent

    value = _clean_text(text, 160)
    if not value:
        return None
    if value in catalog_by_id:
        return value
    slots = deterministic_intent(value).get("slots")
    slot = slots.get("exposure") if isinstance(slots, Mapping) else None
    slot = slot if isinstance(slot, Mapping) else {}
    if str(slot.get("provenance") or "") != KEYWORD_PROVENANCE:
        return None
    concept = _clean_text(slot.get("value"), 160)
    return concept if concept in catalog_by_id else None


def stated_exposure_concepts(text: Optional[str], concept: Optional[str] = None) -> frozenset[str]:
    """Every concept the study's exposure names: its checked concept, else its words.

    The words are read as :func:`_stated_exposure_concept` and
    :func:`_stated_catalog_concept` read them, without a source catalog, so
    a setup save can tell a reading that names the exposure itself.
    """

    from easyicu.webserver.study_intent import (
        KEYWORD_PROVENANCE,
        StudyIntentError,
        catalog_named_concepts,
        deterministic_intent,
    )

    named = {item for item in (_clean_text(concept, 160),) if item}
    value = _clean_text(text, 160)
    if value:
        named.add(value)
        slots = deterministic_intent(value).get("slots")
        slot = slots.get("exposure") if isinstance(slots, Mapping) else None
        if isinstance(slot, Mapping) and str(slot.get("provenance") or "") == KEYWORD_PROVENANCE:
            named.update(item for item in (_clean_text(slot.get("value"), 160),) if item)
        try:
            named.update(catalog_named_concepts(value))
        except StudyIntentError:
            pass
    return frozenset(named)


def exposure_subgroup_variables(study: Mapping[str, Any]) -> tuple[str, ...]:
    """The stated subgroups that name the study's own exposure.

    A subgroup modifies the exposure's effect, so the exposure's own levels
    (「请按性别分组」 when sex is the exposure) are the groups the study
    compares, never a subgroup of itself.  MIMIC-IV walk 11-03 saved sex as
    both; the subgroup excluded it as the exposure and the descriptive plan
    had no grouping to report.
    """

    subgroups = study.get("stated_subgroups") or ()
    if not subgroups:
        return ()
    exposure = stated_exposure_concepts(study.get("primary_exposure"), study.get("primary_exposure_concept"))
    return tuple(item["variable"] for item in subgroups if item.get("concept") in exposure)


def without_exposure_subgroups(study: Mapping[str, Any]) -> dict[str, Any]:
    """``study`` without the stated subgroups :func:`exposure_subgroup_variables` names."""

    dropped = set(exposure_subgroup_variables(study))
    if not dropped:
        return dict(study)
    return {**study, "stated_subgroups": [
        item for item in study["stated_subgroups"] if item["variable"] not in dropped
    ]}


def record_without_exposure_subgroups(study: Mapping[str, Any]) -> Mapping[str, Any]:
    """Save ``study`` without its exposure's own subgroups, as a launch plans it.

    A plan binds the configuration it was planned on, so the saved study must
    hold the same subgroups; otherwise the page reads the new plan as stale
    (MIMIC-IV walk 11-03).  Returns the study unchanged when it has none, or
    when another write won since the launch read it.
    """

    from easyicu.webserver import study_contexts

    cleared = without_exposure_subgroups(study)
    if cleared.get("stated_subgroups") == study.get("stated_subgroups"):
        return study
    try:
        from easyicu.webserver.launch_study_updates import upsert_launch_context

        saved = upsert_launch_context(study,
            {"id": str(study.get("id") or ""), "stated_subgroups": cleared["stated_subgroups"]},
            active=True,
            expected_revision=int(study.get("revision") or 0),
            require_revision=True,
            lifecycle_write=False,
            # The host's own stated-variable reading, as the save tool writes it.
            _server_question_wording_write=True,
        )
    except study_contexts.StudyContextError:
        return study
    return {
        **cleared,
        "stated_subgroups": saved.get("stated_subgroups"),
        "revision": saved.get("revision", study.get("revision")),
    }


def _stated_catalog_concept(
    text: Optional[str], catalog_by_id: Mapping[str, Any]
) -> tuple[str, ...]:
    """The one source concept the exposure field names by the dictionary's names, if one."""

    from easyicu.webserver.study_intent import catalog_named_concepts

    value = _clean_text(text, 160)
    named = [concept for concept in catalog_named_concepts(value) if concept in catalog_by_id] if value else []
    return (named[0],) if len(named) == 1 else ()


def _stated_reading(item: Mapping[str, Any]) -> dict[str, Any]:
    """A saved reading as the conversation stated it, for a recheck."""

    reading = {"variable": item["variable"], "words": item["words"]}
    if item.get("concept"):
        reading["concept"] = item["concept"]
    return reading


def _names_a_concept(identifier: str, available: set[str], database_concepts: frozenset[str]) -> bool:
    """Whether a looked-up identifier is any source's or the dictionary's concept."""

    from easyicu.concept.loader import load_concept_dict_cached

    return identifier in available or identifier in database_concepts or identifier in load_concept_dict_cached()


def _checked_stated_variable(
    item: Any,
    *,
    question: str,
    question_concepts: set[str],
    available: set[str],
    source_bound: bool,
    recheck: bool = False,
    database_concepts: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Ground one structured variable reading, or say why it is not one.

    A save refuses a looked-up identifier the bound source does not offer, so
    the conversation looks it up again; a launch rechecking a saved reading
    keeps it as an unavailable requirement instead of dropping it.  Before a
    source is bound, ``database_concepts`` (the concepts of the database the
    question names) refuse an identifier that database does not define.
    """

    from easyicu.concept_output_sources import resolve_composite_concept_output
    from easyicu.webserver.study_intent import catalog_named_concepts

    if not isinstance(item, Mapping) or not {"variable", "words"} <= set(item) or not (
        set(item) <= {"variable", "words", "concept"}
    ):
        raise ValueError("a stated variable has variable, words and optionally concept")
    variable, words, stated = item["variable"], item["words"], item.get("concept")
    if (not isinstance(variable, str) or not isinstance(words, str)
            or not variable.strip() or not words.strip()
            or words not in question or variable not in words):
        raise ValueError("a stated variable must quote the question's own variable and words")
    if stated is not None and (not isinstance(stated, str) or not stated.strip()):
        raise ValueError("a stated variable's concept is an exact source identifier")
    named = catalog_named_concepts(variable)
    if len(named) > 1 or (named and named[0] not in question_concepts):
        raise ValueError("a stated variable must name one non-negated question concept")

    def output(concept: str) -> str:
        return resolve_composite_concept_output(concept, available) or concept

    # The dictionary's reading of the words, else the identifier the
    # conversation looked up for them (easyicu_list_source_concepts): many
    # scores and treatments have no dictionary name in every language.
    concept = output(named[0]) if named else None
    if stated is not None and concept is not None and not _names_a_concept(
        output(stated.strip()), available, database_concepts,
    ):
        # An identifier that names no concept anywhere carries no reading of
        # its own, so the words' reading stands.  On pilot1 (10-27) a provider
        # whose strict schema makes every field required wrote "null" for 年龄
        # and 性别: both adjustments were left unrecorded and every plan
        # stopped on them.
        stated = None
    if stated is not None:
        stated = output(stated.strip())
        if concept is not None and stated != concept:
            raise ValueError(
                f"the dictionary reads {variable!r} as {concept!r}, not {stated!r}"
            )
        if source_bound and not recheck and stated not in available:
            raise ValueError(
                f"{stated!r} is not a concept the bound source offers; look it up "
                "with easyicu_list_source_concepts"
            )
        if not source_bound and not recheck and database_concepts and stated not in database_concepts:
            raise ValueError(
                f"{stated!r} is not a concept of the database the question names; "
                "look it up with easyicu_list_source_concepts"
            )
        concept = stated
    elif concept is None and variable in available:
        concept = output(variable)  # the question wrote the source's identifier
    if not source_bound:
        status = "unbound"
    elif concept is None:
        status = "unresolved"
    else:
        status = "available" if concept in available else "unavailable"
    return {"variable": variable, "words": words, "concept": concept, "source_status": status}


def bound_source_planning_concepts(source: Mapping[str, Any], *, database: Optional[str] = None) -> set[str]:
    """The concepts a plan may name on a study's bound source.

    The one planning-catalog reader for a bound path (S1506). A verified raw
    demo is preparation input, not an exported concept table: its capability
    menu lets the plan request a later extraction. Any other raw source chosen
    for the study (a converted folder, not an export package) is likewise
    planned on its database's capability menu; only an export package has a
    physical concept catalog to read, and final prepared inputs keep it.
    """

    from easyicu.research_agent.acquisition.catalog import (
        build_available_catalog,
        build_database_capability_catalog,
    )
    from easyicu.research_agent.intake.export_package import is_export_package
    from easyicu.webserver.demo_source_storage import verified_public_demo_raw

    path = str(source.get("path") or "").strip()
    if not path:
        return set()
    folder = Path(path).expanduser()
    raw_demo = verified_public_demo_raw(folder)
    raw_database = (
        raw_demo.database if raw_demo is not None
        else str(source.get("database") or database or "").strip()
        if folder.is_dir() and not is_export_package(folder) else ""
    )
    if raw_database:
        return {item.concept_id for item in build_database_capability_catalog(raw_database).concepts}
    from easyicu.webserver.raw_preparation_dependencies import native_planning_metadata

    native = native_planning_metadata(export_path=folder, database=str(source.get("database") or database or "") or None)
    return {item.concept_id for item in (native["catalog"] if native is not None else build_available_catalog(folder)).concepts}


def checked_stated_variables(
    statements: Any,
    *,
    question: str,
    source: Mapping[str, Any],
    rejected: Optional[list[dict[str, str]]] = None,
    recheck: bool = False,
    database: Optional[str] = None,
    operational_columns: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Ground structured variable readings in words and source metadata only.

    Missing source concepts remain visible requirements, and a reading whose
    concept nothing resolves stays ``unresolved``, never ``unavailable``. No
    keyword reader decides the scientific role of the quoted clause. A typed
    plan card can recheck already-bound operational columns directly. With
    ``rejected`` a reading that fails is recorded there with its reason and the
    others are kept; without it the first failure raises.
    """

    from easyicu.research_agent.acquisition.catalog import build_database_capability_catalog
    from easyicu.research_agent.planning.adjustment_authority import normalize_stated_variables
    from easyicu.webserver.study_intent import catalog_named_concepts

    if not isinstance(statements, list) or len(statements) > 16:
        raise ValueError("stated variables must be a list of at most 16 readings")
    path = str(source.get("path") or "").strip()
    available = bound_source_planning_concepts(source, database=database) if path else set()
    if operational_columns:
        catalog = dict.fromkeys(available)
        return [
            {"variable": column, "source_status": "available" if
             _source_concept_for_operational_column(column, by_id=catalog) is not None else "unavailable"}
            for column in operational_columns
        ] if available else []
    database_concepts: frozenset[str] = frozenset()
    if not path and database and statements:
        try:
            database_concepts = frozenset(
                item.concept_id for item in build_database_capability_catalog(database).concepts
            )
        except (KeyError, ValueError):
            database_concepts = frozenset()
    question_concepts = set(catalog_named_concepts(question))
    records = []
    for item in statements:
        try:
            record = _checked_stated_variable(
                item, question=question, question_concepts=question_concepts,
                available=available, source_bound=bool(path), recheck=recheck,
                database_concepts=database_concepts,
            )
            records.extend(normalize_stated_variables([record]))
        except ValueError as exc:
            if rejected is None:
                raise
            variable = item.get("variable") if isinstance(item, Mapping) else None
            rejected.append({"variable": str(variable or "")[:160], "reason": str(exc)})
    unique = {(record["variable"], record["words"]): record for record in records}
    return normalize_stated_variables(list(unique.values()))


# Compatibility entry point for adjustment callers and saved studies.
checked_stated_adjustments = checked_stated_variables
checked_stated_subgroups = checked_stated_variables


def checked_exposure_concept(
    exposure: Any, concept: Any, *, question: str,
    source: Mapping[str, Any], database: Optional[str] = None,
) -> str:
    """Check an exposure's quoted words and looked-up identity against its catalog.

    Unlike a retained adjustment requirement, an exposure cannot acquire a
    planning coordinate from an unavailable or unbound, unchecked identifier.
    This check is repeated at launch, including after a source changes.
    """
    from easyicu.research_agent.acquisition.catalog import build_database_capability_catalog
    from easyicu.webserver.study_intent import catalog_named_concepts

    path = str(source.get("path") or "").strip()
    if not path and not database:
        raise ValueError("尚未指定数据库，无法核验分组或暴露的概念；请先指定数据库并查找概念。")
    if not isinstance(concept, str) or not concept.strip():
        raise ValueError("请保存查找返回的分组或暴露概念标识。")
    available = (
        bound_source_planning_concepts(source, database=database) if path
        else {item.concept_id for item in build_database_capability_catalog(database).concepts}
    )
    record = _checked_stated_variable(
        {"variable": exposure, "words": exposure, "concept": concept},
        question=question, question_concepts=set(catalog_named_concepts(question)),
        available=available if path else set(), source_bound=bool(path),
        database_concepts=frozenset(available),
    )
    if record["concept"] not in available:
        raise ValueError("该数据库或数据源没有这个分组或暴露概念；请用 easyicu_list_source_concepts 重新查找。")
    return str(record["concept"])


def _study_exposure_reading(
    question_exposure: Optional[str],
    stated_exposure: Optional[str],
    *,
    excluded: set[Any],
    named: frozenset[str] = frozenset(),
    stated_names: tuple[str, ...] = (),
    demographic: frozenset[str] = frozenset(),
) -> Optional[str]:
    """The exposure both readings allow, or ``None`` when they disagree.

    The question's reading is the first concept it names; the study's
    exposure field says which named concept is the exposure.  When the
    question names the field's concept too, the field decides: on pilot1
    (10-22) a question stratified by sex before naming its measurement
    (「按性别分层后比较…」) projected sex, and the plan modelled it.
    ``stated_names`` is the one concept the field names by the dictionary's
    own names (「血钾」), which decides only among the question's concepts.
    A demographic the question names before a clinical measurement is
    projected only when the field says so: an adjustment named first
    (「考虑年龄影响后，…」) projected age.  Otherwise none is, and the planner
    reads the question.
    """

    for concept in (stated_exposure, *stated_names):
        if concept and concept not in excluded and concept in named:
            return concept
    readings = {
        concept
        for concept in (question_exposure, stated_exposure)
        if concept and concept not in excluded
    }
    if len(readings) != 1:
        return None
    reading = next(iter(readings))
    if (
        reading != stated_exposure
        and reading in demographic
        and any(concept not in demographic for concept in named - excluded - {reading})
    ):
        return None
    return reading


def _stated_windows(question: str) -> set[tuple[Any, Any, Any]]:
    """The windows the question states: anchor, start and end hours (shared time parser)."""

    from easyicu.research_agent.research_context.temporal_semantics import TimeWindowSemanticParser

    return {
        (constraint.anchor_event, constraint.start_hours, constraint.end_hours)
        for constraint in TimeWindowSemanticParser().parse(question)
        if constraint.relation in {"first_window", "within_after"}
    }


def _stated_admission_window(question: str) -> Optional[Dict[str, Any]]:
    """The one window from ICU admission the question states, else ``None``."""

    windows = _stated_windows(question)
    if len(windows) != 1:
        return None
    anchor, start, hours = next(iter(windows))
    if (anchor != "icu_admission" or start != 0.0 or hours is None
            or not math.isfinite(hours) or hours <= 0):
        return None
    return {"anchor": "icu_admission", "start_hours": 0.0, "end_hours": float(hours)}


def _descriptive_window_summary(
    *, question: str, concept: Any, column: str, operation: Any,
) -> tuple[Any, Dict[str, Any]]:
    """Bind a named measurement reduction; a host default is never a request.

    Concept metadata establishes the quantity space, the intent reader owns
    the operation, the shared time parser owns the span, and the materializer
    owns the output name.
    The physical window is checked against this request at launch.
    """

    from easyicu.research_agent.acquisition.catalog import catalog_endpoint
    from easyicu.research_agent.cohort.materializer import summary_column_name

    def stop(reason: str) -> None:
        raise ResearchPipelineRunError(
            reason, WINDOWED_SUMMARY_STOP_MESSAGES[reason], details={"concept": concept.concept_id},
        )

    if operation is None:
        stop("windowed_summary_statistic_unresolved")
    try:
        output = summary_column_name(column, operation.aggregation)
    except ValueError:
        stop("windowed_summary_statistic_unsupported")
    windows = _stated_windows(question)
    if not windows:
        stop("windowed_summary_window_required")
    if len(windows) != 1:
        stop("windowed_summary_window_unresolved")
    anchor, start, hours = next(iter(windows))
    if (anchor != "icu_admission" or start != 0.0 or hours is None
            or not math.isfinite(hours) or hours <= 0):
        stop("windowed_summary_window_unsupported")
    endpoint = catalog_endpoint(concept, column=output, aggregation=operation.aggregation)
    if endpoint is None or endpoint.kind != "continuous":
        stop("windowed_summary_concept_not_continuous")
    return endpoint, {"anchor": "icu_admission", "start_hours": 0.0, "end_hours": float(hours)}


def _metadata_only_planning_coordinates(
    *,
    question: str,
    database: str,
    export_path: Optional[str] = None,
    configured_outcome: Optional[str] = None,
    stated_exposure: Optional[str] = None,
    stated_exposure_concept: Optional[str] = None,
    declared_covariates: Sequence[str] = (),
    stated_adjustments: Sequence[Mapping[str, Any]] = (),
    stated_subgroups: Sequence[Mapping[str, Any]] = (),
    analysis_family: Optional[str] = None,
    study: Optional[Mapping[str, Any]] = None,
    outcome_scope_only: bool = False,
) -> Dict[str, Any]:
    """Project only concepts the researcher explicitly named into planning.

    This is proposal context, not executable StudyContext authority.  The
    deterministic intent reader's keyword reading names them, with the words
    it matched, and the database capability catalog proves that the named
    concepts exist.  An
    endpoint is emitted only from the concept owner's event or continuous
    value definition; names and dtypes are never used to guess it.
    A named exposure is read through its concept owner's selection policy
    against the bound source (``export_path``), and both named coordinates as
    the column that source publishes for them; both callers -- the planning
    launch and the candidate-upgrade check -- must pass the same source so the
    proposal is reproducible.

    ``configured_outcome`` is the StudyContext's typed outcome concept, which
    the researcher confirmed; it takes precedence over a question-named one,
    and its endpoint follows the same concept-owner rule.

    The exposure is a concept neither the study's declared covariates
    (``declared_covariates``) nor its outcome: the keyword reader names the
    first concept a question mentions, and "以年龄、性别为协变量，分析…乳酸与
    院内死亡的关联" mentions a covariate first (pilot1 round 2, 10-22: age was
    sealed as the exposure, and the plan's model could not both adjust for
    it and estimate it).  The study's exposure field (``stated_exposure``,
    the conversation's reading of which words name it) is read through the
    same reader; when it and the question name different concepts, neither
    is projected and the planner reads the question.

    A prediction study names predictors without a primary exposure. A
    descriptive study can name a categorical grouping as its exposure; a lone
    continuous measurement does not become an exposure. A checked, stated
    grouping can disambiguate the descriptive reader's measurement slot;
    other families retain the conflict rule.  In a descriptive study a
    closed-level concept the question compares its patients across
    (:func:`~easyicu.webserver.study_intent.stated_comparison_groupings`:
    「接受与未接受 X 的患者」, "with and without X", "by X") is that grouping,
    and the keyword outcome slot yields to it; a configured outcome does not.
    The existing
    host family reading takes precedence over the study's typed design family
    (``analysis_family``, :func:`study_design_family`), which takes precedence
    over the keyword family hint: a question whose own words state no family
    is planned on the study's design, and is read on it here too (pilot1
    10-26: a descriptive study of 「第一天最高乳酸」 by sex sealed lactate as
    its exposure and never bound the first-day maximum).
    Every concept the question names besides its outcome and
    the exposure projected here is returned as ``question_named_concepts``:
    the source columns its name can denote and the words that name it, which
    the plan must account for.
    """

    from easyicu.research_agent.acquisition.catalog import (
        build_database_capability_catalog,
        catalog_endpoint,
    )
    from easyicu.webserver.study_intent import (
        KEYWORD_PROVENANCE,
        catalog_named_concepts,
        deterministic_intent,
        explicit_exposure_aggregation,
        named_study_concepts,
        stated_comparison_groupings,
        stated_population_conditions,
        stated_treatment_uses,
        substance_forms,
    )
    from easyicu.research_agent.contracts.endpoint import EndpointSpec
    from easyicu.research_agent.planning.analysis_types import canonical_analysis_family
    from easyicu.webserver.study_family_reading import study_family_reading

    intent = deterministic_intent(question)
    raw_slots = intent.get("slots")
    slots = raw_slots if isinstance(raw_slots, Mapping) else {}
    catalog = build_database_capability_catalog(database)
    catalog_by_id = {item.concept_id: item for item in catalog.concepts}
    required_adjustments = checked_stated_adjustments(
        [_stated_reading(item) for item in stated_adjustments],
        question=question, source={"path": export_path, "database": database}, recheck=True,
    ) if stated_adjustments else []
    required_adjustment_concepts = [
        item["concept"] for item in required_adjustments if item["source_status"] == "available"
    ]
    required_subgroups = checked_stated_subgroups(
        [_stated_reading(item) for item in stated_subgroups],
        question=question, source={"path": export_path, "database": database}, recheck=True,
    ) if stated_subgroups else []
    required_subgroup_concepts = [
        item["concept"] for item in required_subgroups if item["source_status"] == "available"
    ]
    declared_covariates = (*declared_covariates, *required_adjustment_concepts)

    def named_concept(slot_name: str) -> Optional[str]:
        raw = slots.get(slot_name)
        raw = raw if isinstance(raw, Mapping) else {}
        if str(raw.get("provenance") or "") != KEYWORD_PROVENANCE:
            return None
        value = _clean_text(raw.get("value"), 160)
        return value if value in catalog_by_id else None

    target_outcome = named_concept("outcome")
    family = slots.get("analysis_family")
    family = family if isinstance(family, Mapping) else {}
    prediction = (
        str(family.get("value") or "") == "prediction"
        and str(family.get("provenance") or "") == KEYWORD_PROVENANCE
    )
    host_family = study_family_reading(question)
    design_family = canonical_analysis_family(analysis_family) if analysis_family else None
    descriptive = (
        host_family.family == "descriptive_epidemiology"
        if host_family is not None
        else design_family == "descriptive_epidemiology"
        if design_family is not None
        else family.get("value") == "description"
        and family.get("provenance") == KEYWORD_PROVENANCE
    )
    question_names = named_study_concepts(question)
    question_concepts = frozenset(
        concept for concepts, _ in question_names for concept in concepts
    ) | frozenset(catalog_named_concepts(question))
    question_concepts -= {named_concept("population")}
    from easyicu.concept.loader import load_dictionary
    from easyicu.webserver.pi_copilot.turn_authority import database_named_in

    def is_grouping(concept: str) -> bool:
        item = catalog_by_id.get(concept)
        definition = load_dictionary(src_name=database).get(concept)
        return item is not None and (
            item.column_role == "event_status"
            or (definition is not None and definition.class_name == "fct_cncpt"
                and definition.target == "id_tbl")
        )

    # A closed-level concept the question compares its patients across
    # (「接受与未接受 X 的患者」, "with and without X", "by X") is a descriptive
    # study's grouping, not its result: the keyword outcome slot, which reads
    # the first event a sentence names, yields to it (pilot1 10-26: 「入 ICU
    # 第一天接受与未接受有创机械通气的患者，基线特征有什么不同？」 sealed
    # ventilation as the outcome; REQUESTED_OUTCOME_COVERAGE_INCOMPLETE).
    # Other families keep their exposure and outcome reading.
    stated_groupings: dict[str, str] = {}
    if descriptive:
        for reading in stated_comparison_groupings(question):
            concept = reading.concept_id
            if is_grouping(concept) and concept not in {
                *declared_covariates, *required_subgroup_concepts, configured_outcome,
            }:
                stated_groupings.setdefault(concept, reading.evidence)
        if target_outcome in stated_groupings:
            target_outcome = None
    # Every concept a grouping's words can denote (「急性肾损伤」 names its
    # stage and dialysis too) names the groups, never the summarized quantity.
    grouping_words = {
        concept for concepts, _ in question_names if set(concepts) & set(stated_groupings)
        for concept in concepts
    } | set(stated_groupings)
    field_concept = _stated_exposure_concept(stated_exposure, catalog_by_id)
    field_names = _stated_catalog_concept(stated_exposure, catalog_by_id)
    # One stated grouping is the exposure; the study's exposure field decides
    # when it names another grouping.
    stated_grouping = (
        next(iter(stated_groupings))
        if len(stated_groupings) == 1 and {
            concept for concept in (field_concept, *field_names) if concept and is_grouping(concept)
        } <= set(stated_groupings) else None
    )

    checked_grouping = None
    if descriptive and stated_exposure_concept:
        try:
            checked = checked_exposure_concept(
                stated_exposure, stated_exposure_concept, question=question,
                source={"path": export_path}, database=database_named_in(question),
            )
        except (KeyError, OSError, ValueError):
            checked = None
        if (checked and is_grouping(checked) and checked not in {
            *declared_covariates, *required_subgroup_concepts, target_outcome, configured_outcome,
        }):
            checked_grouping = checked
    named_exposure = (
        None
        if prediction
        else checked_grouping or stated_grouping or _study_exposure_reading(
            named_concept("exposure"),
            field_concept,
            # A condition the population is restricted to is whom the study
            # includes, not what it compares (B31: 「Sepsis-3 脓毒症成人 ICU 患者中，
            # …首次乳酸…」 read sepsis as the exposure).
            excluded={
                *declared_covariates, *required_subgroup_concepts, target_outcome, configured_outcome,
                *(concept for concepts, _words in stated_population_conditions(question) for concept in concepts),
            },
            named=question_concepts,
            stated_names=field_names,
            demographic=frozenset(
                concept for concept, item in catalog_by_id.items()
                if getattr(item, "category", None) == "demographics"
            ),
        )
    )
    if descriptive and named_exposure:
        # Describing one factor's frequencies does not compare an outcome
        # across its levels. Keep that concept in the measurement reading,
        # unless the question states it as the groups it compares.
        if named_exposure not in stated_groupings and not (
            target_outcome or configured_outcome or question_concepts - {
                named_exposure, *declared_covariates, *required_subgroup_concepts,
            }
        ):
            named_exposure = None
        elif not is_grouping(named_exposure):
            named_exposure = None
    named_measurement = named_concept("exposure") if descriptive and not named_exposure else None
    # The source's package answers these two (S1540 sweep): a raw official-Demo
    # study's own folder reads its registered export, as the catalog does.
    package_path = bound_source_authority_path(export_path, study) if export_path and study else export_path
    primary_exposure = None if outcome_scope_only else _observability_preserving_exposure(named_exposure, package_path)
    source_column = _bound_source_column(package_path, database=database, metadata_only=outcome_scope_only)
    if outcome_scope_only:
        return {"recorded_outcome_events": source_column.recorded_events}
    # A host-derived window reading is already one value per stay; an
    # aggregation phrase in the question applies only to a named source concept.
    exposure_operation = (
        explicit_exposure_aggregation(question, concept_id=primary_exposure)
        if primary_exposure and primary_exposure == named_exposure
        else None
    )
    endpoint = None
    configured = _clean_text(configured_outcome, 160)
    configured_catalog = catalog_by_id.get(configured) if configured else None
    if configured_catalog is not None:
        target_outcome = configured
    if descriptive and not target_outcome:
        # A grouped descriptive question may name a measurement instead of an
        # event in the intent reader. Only one owner-defined named quantity
        # can fill this otherwise empty slot; no convenient column is chosen.
        quantities = []
        for name in sorted(question_concepts - {
            named_exposure, *grouping_words, *declared_covariates, *required_subgroup_concepts,
        }):
            item = catalog_by_id.get(name)
            operation = explicit_exposure_aggregation(question, concept_id=name)
            if item is not None:
                proposed = catalog_endpoint(
                    item, column=source_column(name),
                    aggregation=operation.aggregation if operation is not None else None,
                )
                definition = load_dictionary(src_name=database).get(name)
                requested_measurement = (
                    definition is not None and definition.target != "id_tbl"
                    and (name == named_measurement or operation is not None
                         or (slots.get("time_window_hours") or {}).get("provenance") == "keyword")
                )
                if ((proposed is not None and (proposed.kind == "continuous" or checked_grouping))
                        or requested_measurement):
                    quantities.append(name)
        if len(quantities) == 1:
            target_outcome = quantities[0]
    target_catalog = catalog_by_id.get(str(target_outcome or ""))
    outcome_operation = (
        explicit_exposure_aggregation(question, concept_id=target_outcome)
        if target_outcome else None
    )
    outcome_window = None
    # A descriptive question asking when a treatment was first used
    # (「用了血管活性药的患者，首次使用多在入 ICU 后几小时？」) asks the onset of its
    # use status, not how many used it.
    first_use_asked = (
        descriptive and configured_catalog is None and target_catalog is not None
        and target_catalog.column_role == "event_status"
        and any(
            reading.form == "use" and reading.first_use and reading.concept_id == target_outcome
            for reading in stated_treatment_uses(question)
        )
    )
    if (
        target_outcome
        and target_catalog is not None
    ):
        column = source_column(target_outcome)
        definition = load_dictionary(src_name=database).get(target_outcome)
        if descriptive and definition is not None and definition.target == "id_tbl":
            # A stay attribute is already one quantity per episode. "Mean"
            # there summarizes stays, not a second temporal reduction.
            outcome_operation = None
        if first_use_asked:
            # The onset is set where the status was recorded present in the
            # window, so a stay that never received it has no first use.  A
            # window the question states is the one it is read over.
            endpoint = EndpointSpec(
                name=f"{column}{_EVENT_ONSET_SUFFIX}", kind="continuous",
                absence_semantics="absent_row_is_unmeasured",
            )
            outcome_window = _stated_admission_window(question)
            outcome_operation = None
            named_measurement = None
        elif (descriptive and definition is not None and definition.target != "id_tbl"
                and target_catalog.column_role != "event_status"
                and (definition.units or outcome_operation is not None)):
            endpoint, outcome_window = _descriptive_window_summary(
                question=question, concept=target_catalog, column=column, operation=outcome_operation,
            )
            named_measurement = None
        else:
            endpoint = catalog_endpoint(
                target_catalog, column=column,
                aggregation=outcome_operation.aggregation if outcome_operation is not None else None,
            ) if column else None
    # The concept projected as the exposure is sealed as the exposure, which
    # accounts for it; a question that names nothing else keeps its identity.
    named_concepts = [
        {
            "concepts": list(
                dict.fromkeys(
                    source_column(concept)
                    for concept in concepts
                    if concept in catalog_by_id
                )
            ),
            "evidence": _clean_text(phrase, 120),
        }
        for concepts, phrase in named_study_concepts(question)
        if any(concept in catalog_by_id for concept in concepts)
        and _clean_text(phrase, 120)
        and named_exposure not in concepts
    ]
    # A population the question restricts to a recorded condition is named
    # too (S1733): the plan must select on it, or show it as not applied,
    # instead of silently studying every input row.
    named_columns = {frozenset(item["concepts"]) for item in named_concepts}
    for concepts, phrase in stated_population_conditions(question):
        columns = list(dict.fromkeys(
            source_column(concept) for concept in concepts if concept in catalog_by_id
        ))
        if columns and _clean_text(phrase, 120) and frozenset(columns) not in named_columns:
            named_columns.add(frozenset(columns))
            named_concepts.append({"concepts": columns, "evidence": _clean_text(phrase, 120)})
    coordinate_readings = []
    for role, concept, column, basis, slot_name in (
        ("outcome", target_outcome, endpoint.name if endpoint is not None else source_column(target_outcome),
         "configured" if configured_catalog is not None else "keyword",
         "exposure" if target_outcome == named_concept("exposure") else "outcome"),
        ("exposure", named_exposure, source_column(primary_exposure),
         "configured" if checked_grouping == named_exposure else "keyword", "exposure"),
        ("measurement", named_measurement, source_column(named_measurement), "keyword", "exposure"),
    ):
        capability = catalog_by_id.get(str(concept or ""))
        if capability is not None and column:
            slot = slots.get(slot_name) or {}
            # The slot's words quote the concept the keyword reader named; when
            # the stated exposure decided another one, they quote the wrong
            # concept, and the stated words are the reading's own.
            # A stated grouping's words are the question's own for it.
            fragment = (
                _clean_text(slot.get("evidence"), 160)
                if named_concept(slot_name) == concept
                else stated_groupings.get(concept) or _clean_text(stated_exposure, 160)
                if role == "exposure" else ""
            )
            if not fragment and role == "outcome" and (checked_grouping or stated_grouping):
                fragment = (
                    outcome_operation.evidence if outcome_operation is not None else
                    next((phrase for concepts, phrase in named_study_concepts(question)
                          if concept in concepts), "")
                )
            match = (
                re.search(r"\s+".join(re.escape(part) for part in fragment.split()), question, re.IGNORECASE)
                if fragment and basis == "keyword" else None
            )
            coordinate_readings.append({
                "role": role, "concept": concept, "column": column,
                "category": capability.category, "basis": basis,
                "evidence": match.group(0)[:160] if match is not None else None,
            })
    return {
        "target_outcome": source_column(target_outcome),
        "primary_exposure": source_column(primary_exposure),
        "coordinate_readings": coordinate_readings,
        "question_named_concepts": named_concepts,
        "required_adjustment_concepts": required_adjustment_concepts,
        "required_subgroup_concepts": required_subgroup_concepts,
        # A substance the question names as given or as measured: the plan
        # reads it in that form (planning.question_substance_forms).
        "question_substance_forms": [
            {
                **form,
                "concepts": [source_column(item) for item in form["concepts"]],
                "other": [source_column(item) for item in form["other"]],
                "evidence": _clean_text(form["evidence"], 120),
            }
            for form in substance_forms(question)
            if _clean_text(form["evidence"], 120)
        ],
        "primary_exposure_aggregation": (
            exposure_operation.aggregation if exposure_operation is not None else None
        ),
        "target_outcome_aggregation": (
            outcome_operation.aggregation if outcome_operation is not None else None
        ),
        "target_outcome_window": outcome_window,
        "endpoint": endpoint,
        "source": "question_keywords_plus_database_capability",
        "execution_authorized": False,
    }


def bound_source_authority_path(export_path: str, study: Mapping[str, Any]) -> str:
    """The package whose catalog describes the study's bound source.

    For the study's own bound path this is ``source_authority_export_path``:
    a raw official-Demo folder with a signed choice reads its registered
    official export, as the identity authorities do (B9). B11 (UX leg 3 en,
    2026-11-19): after a compile and one signed reconfirmation, the fresh
    plan's run rebuilt this profile for the compiled groupings and opened the
    raw folder as an export package (manifest_marker_missing). Any other path
    is read as given.
    """

    source = study.get("data_source")
    bound = _clean_text(source.get("path"), 2_000) if isinstance(source, Mapping) else ""

    target = _clean_text(export_path, 2_000)

    def same(value: str) -> str:
        return os.path.normpath(os.path.expanduser(value))

    return source_authority_export_path(study) if bound and target and same(bound) == same(target) else export_path


def _data_foundation_profile(
    *,
    export_path: str,
    study: Mapping[str, Any],
    target: Optional[str],
    primary_exposure: Optional[str] = None,
    require_target: bool = True,
    require_primary_exposure: bool = True,
    covariates: tuple[str, ...] = (),
    sensitivity_specs: tuple[Any, ...] = (),
    additional_outcomes: tuple[str, ...] = (),
    analysis_inputs: tuple[str, ...] = (),
    trajectory_concepts: tuple[str, ...] = (),
    source_study: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile StudyContext modules into one typed materialization request.

    ``source_study`` is the launch's own study when ``study`` is a
    materialization view of it: the source's signed choice belongs to the
    launch study, and the catalog is read through it (``bound_source_authority_path``).

    ``analysis_inputs`` are an accepted candidate's primary-analysis concepts
    (``planning.accepted_analysis_inputs``); they are materialized like any
    declared scientific input so the package-bound plan can keep them.
    ``trajectory_concepts`` are a declared trajectory design's concepts and
    the concepts its population reads; the long panel is cut from the
    materialized concepts, and the study cohort is selected on the same
    universe, so they must be among them.
    """

    from easyicu.research_agent.acquisition.catalog import build_available_catalog

    modules = _configured_modules(study)
    if not modules:
        raise ResearchPipelineRunError(
            "research_pipeline_modules_required",
            "A full Research Agent run requires configured feature modules.",
        )
    allowed = set(modules)
    from easyicu.research_agent.intake.export_package import ExportPackageError

    # A foreign or empty launch study never lends its source (Carbon b16).
    owner_study = source_authority_owner_study(study, source_study, code="research_pipeline_source_authority_mismatch")
    try:
        catalog = build_available_catalog(Path(bound_source_authority_path(export_path, owner_study)).expanduser())
    except ExportPackageError as exc:
        # The launch's typed intake stops (dataio owns the public diagnostic),
        # so the card names the problem and offers its extraction: a folder
        # with no package marker (a converted database, or a raw Demo without
        # a resolving choice) needs this study's data extracted first; a
        # package that fails its checks needs exporting again (Carbon b11r1).
        from easyicu.webserver.dataio import _research_pipeline_intake_diagnostic

        missing = exc.code == "manifest_marker_missing"
        raise ResearchPipelineRunError(
            "research_pipeline_manifest_required" if missing else "research_pipeline_manifest_invalid",
            "The bound folder is not an EasyICU export package; extract this study's data first."
            if missing else "The bound EasyICU export package cannot be read for planning.",
            details=_research_pipeline_intake_diagnostic(exc),
        ) from exc
    concepts = [
        concept
        for concept in catalog.concepts
        if Path(concept.file_name).stem.lower() in allowed
    ]
    by_id = {concept.concept_id: concept for concept in concepts}
    demographic_values = [
        concept.concept_id
        for concept in concepts
        if Path(concept.file_name).stem.lower() == "demographics"
        and (not concept.typed_metadata or concept.column_role == "value")
    ]
    preferred_base = [
        concept for concept in ("age", "sex") if concept in demographic_values
    ]
    static_concepts = preferred_base or demographic_values[:1]
    if not static_concepts:
        raise ResearchPipelineRunError(
            "research_pipeline_stay_denominator_unavailable",
            "The configured modules do not provide a stay-level denominator concept.",
        )

    outcome_concepts: List[str] = []
    required_feature_concepts: List[str] = []
    require_outcome = False
    # Keep the owner-issued readmission indicator (this stay follows an
    # earlier ICU stay of its hospitalisation, never the icu_readmission
    # outcome) in a Planner-selectable universe when available. It is a
    # dependence-safety coordinate, not an inferred exclusion: the plan may
    # propose a first-stay analysis, while human review still owns whether
    # that restriction is adopted.
    from easyicu.research_agent.planning.sensitivity_authority import NON_READMISSION_INDICATOR

    readmission_meta = by_id.get(NON_READMISSION_INDICATOR)
    if (
        _configured_covariate_selection(study) == "planner_selectable"
        and readmission_meta is not None
    ):
        readmission_module = Path(readmission_meta.file_name).stem.lower()
        if readmission_module in {"demographics", "outcome"} and (
            not readmission_meta.typed_metadata
            or readmission_meta.column_role == "value"
        ):
            static_concepts.append(NON_READMISSION_INDICATOR)
        else:
            required_feature_concepts.append(NON_READMISSION_INDICATOR)
    stay_bound_concepts = primary_cohort.cohort_required_concepts(study.get("cohort"))
    for concept_id in primary_cohort.cohort_required_concepts(
        study.get("cohort"), study.get("analysis_design")
    ):
        cohort_meta = by_id.get(concept_id)
        if cohort_meta is None or Path(cohort_meta.file_name).stem.lower() not in {
            "demographics",
            "outcome",
        }:
            raise ResearchPipelineRunError(
                "research_pipeline_cohort_concept_unavailable",
                "The typed cohort reads a stay-level concept the selected modules do not provide.",
                details={
                    # A declared prediction study's population reads it too.
                    "field": (
                        "cohort.min_icu_los_hours"
                        if concept_id in stay_bound_concepts
                        else "analysis_design.analysis_family"
                    ),
                    "concept_id": concept_id,
                },
            )
        if concept_id not in static_concepts:
            static_concepts.append(concept_id)
    # Carry optional stay-level robustness coordinates (e.g. ``los_icu`` for the
    # host's early-stay exclusion variant) for association-style studies when
    # the bound export and configured modules already provide them.  Unlike
    # ``cohort_required_concepts``, an absent concept never blocks or triggers
    # extraction: sources without it keep the honest empty-menu stop.
    try:
        resolved_analysis_design = resolve_study_analysis_design(study)
    except ResearchPipelineRunError:
        raw_design = study.get("analysis_design")
        resolved_analysis_design = (
            dict(raw_design) if isinstance(raw_design, Mapping) else {}
        )
    raw_study_sensitivities = study.get("sensitivity_specs")
    combined_sensitivities = (
        *sensitivity_specs,
        *(
            tuple(raw_study_sensitivities)
            if isinstance(raw_study_sensitivities, (list, tuple))
            else ()
        ),
    )
    for concept_id in primary_cohort.cohort_optional_robustness_concepts(
        resolved_analysis_design,
        sensitivity_specs=combined_sensitivities,
    ):
        cohort_meta = by_id.get(concept_id)
        if (
            cohort_meta is not None
            and Path(cohort_meta.file_name).stem.lower() in {"demographics", "outcome"}
            and (not cohort_meta.typed_metadata or cohort_meta.column_role == "value")
            and concept_id not in static_concepts
        ):
            static_concepts.append(concept_id)
    # A first-stay cohort needs no readmission column: the host restricts the
    # universe with its verified first-ICU-stay coordinate before planning.
    requested_outcomes = tuple(
        dict.fromkeys(
            value
            for value in (
                target,
                *additional_outcomes,
                *explicit_outcome_concepts(
                    str(study.get("question") or ""), confirmed_mortality_scope=_target_outcome(study),
                ),
            )
            if isinstance(value, str) and value.strip()
        )
    )
    for requested_outcome in requested_outcomes:
        target_meta = by_id.get(requested_outcome)
        if target_meta is None:
            if require_target or requested_outcome != target:
                raise ResearchPipelineRunError(
                    (
                        "research_pipeline_target_outside_configured_modules"
                        if requested_outcome == target
                        else "research_pipeline_outcome_outside_configured_modules"
                    ),
                    (
                        "A plan-required outcome is not available in the "
                        "selected feature modules."
                    ),
                    details={
                        "field": "execution_concepts.outcome",
                        "concept_id": requested_outcome,
                    },
                )
        else:
            target_module = Path(target_meta.file_name).stem.lower()
            if target_meta.column_role == "event_status":
                outcome_concepts.append(requested_outcome)
                require_outcome = True
            elif target_module in {"demographics", "outcome"}:
                static_concepts.append(requested_outcome)
            else:
                required_feature_concepts.append(requested_outcome)

    sensitivity_variables = tuple(
        dict.fromkeys(
            variable
            for spec in sensitivity_specs
            for variable in spec.source_materialization_variables
        )
    )
    scientific_inputs = tuple(
        dict.fromkeys(
            value
            for value in (
                primary_exposure,
                *covariates,
                *sensitivity_variables,
                *analysis_inputs,
                *trajectory_concepts,
            )
            if value and value != target
        )
    )
    from easyicu.webserver.scientific_runtime_projection import (
        host_derived_design_sources,
    )

    primary_exposure_source_concept: Optional[str] = None
    for concept_id in scientific_inputs:
        derived_sources = host_derived_design_sources(concept_id)
        if concept_id == primary_exposure and derived_sources is not None:
            # A declared cross-concept exposure (the strict KDIGO stage) has no
            # single exported source.  The acquisition owner materializes it
            # from the concepts its declaration reads, so it is available
            # exactly when every one of them is in the selected modules.
            missing_sources = [
                source for source in derived_sources if source not in by_id
            ]
            if not missing_sources or not require_primary_exposure:
                continue
            raise ResearchPipelineRunError(
                "research_pipeline_primary_exposure_outside_configured_modules",
                "The configured primary exposure is derived from source concepts the selected feature modules do not provide.",
                details={
                    "field": "execution_concepts.primary_exposure",
                    "concept_id": concept_id,
                    "missing_source_concepts": missing_sources,
                },
            )
        source_concept = _source_concept_for_operational_column(
            concept_id,
            by_id=by_id,
        )
        if source_concept is None:
            if concept_id == primary_exposure and not require_primary_exposure:
                continue
            role = (
                "primary_exposure"
                if concept_id == primary_exposure
                else "covariate"
                if concept_id in covariates
                else "sensitivity_variable"
                if concept_id in sensitivity_variables
                else "analysis_input"
                if concept_id in analysis_inputs
                else "trajectory_concept"
            )
            raise ResearchPipelineRunError(
                f"research_pipeline_{role}_outside_configured_modules",
                f"The configured {role.replace('_', ' ')} is not available in the selected feature modules.",
                details={
                    "field": {
                        "analysis_input": "candidate_plan.steps.inputs",
                        "trajectory_concept": "trajectory_design",
                    }.get(role, f"execution_concepts.{role}"),
                    "concept_id": concept_id,
                },
            )
        if concept_id == primary_exposure:
            primary_exposure_source_concept = source_concept
        concept_meta = by_id[source_concept]
        concept_module = Path(concept_meta.file_name).stem.lower()
        if (
            concept_id == source_concept
            and concept_module
            in {
                "demographics",
                "outcome",
            }
            and (not concept_meta.typed_metadata or concept_meta.column_role == "value")
        ):
            static_concepts.append(concept_id)
        else:
            required_feature_concepts.append(source_concept)

    # The cohort is the variant's; the source is the launch study's (B14).
    first_icu_stay = _first_icu_stay_for_cohort(study, authority_study=source_study)
    hospital_first = _first_icu_stay_per_hospitalization_for_cohort(study, authority_study=source_study)
    return {
        "allowed_modules": modules,
        "available_concepts": tuple(by_id),
        "static_concepts": tuple(dict.fromkeys(static_concepts)),
        "outcome_concepts": tuple(outcome_concepts),
        "required_feature_concepts": tuple(required_feature_concepts),
        "require_outcome": require_outcome,
        "primary_exposure_source_concept": primary_exposure_source_concept,
        # The host restricts the universe itself to each patient's first ICU
        # stay; a cohort that keeps every stay carries no such coordinate.
        **({"first_icu_stay": first_icu_stay} if first_icu_stay is not None else {}),
        **({"first_icu_stay_per_hospitalization": hospital_first} if hospital_first is not None else {}),
    }


@dataclasses.dataclass(frozen=True)
class TargetTrialLaunchInputs:
    """What a run of a study with a target trial acquires.

    The host's compile job for the trial's card acquires the same, so the
    record the researcher approves is the record the run compiles again on
    its own context (``bind_confirmed_target_trial``): covariates summarized
    over ``[0, T0)``, the treatment's onsets read over ``[0, T0 + G)``, the
    trial's concepts and the study's modules, every concept by the host.
    """

    cohort_window: tuple[float, float]
    event_onset_windows: Mapping[str, tuple[float, float]]
    target_outcome: str
    foundation_profile: Mapping[str, Any]

    @property
    def materialization_window(self) -> Dict[str, Any]:
        """The study's ``time_window`` as the run executes it: ``[0, T0)``.

        A run declares the window it summarized its columns over, so its
        scope carries the trial's covariate window in place of the study's.
        """

        start, end = self.cohort_window
        if start != 0.0:
            raise ValueError("a trial's covariate window opens at ICU admission")
        return {"hours": end, "anchor": "icu_admission"}

    def acquisition_arguments(
        self, *, database: str, patient_grouping: Any
    ) -> Dict[str, Any]:
        """The acquisition's arguments besides its export, question, model and output."""

        profile = self.foundation_profile
        return {
            "target_outcome": self.target_outcome,
            "primary_exposure_concept": None,
            # A concept the trial reads twice -- a confounder its population
            # also reads -- is acquired once.
            "outcome_concepts": list(dict.fromkeys(profile["outcome_concepts"])),
            "required_feature_concepts": list(
                dict.fromkeys(profile["required_feature_concepts"])
            ),
            "static_concepts": list(dict.fromkeys(profile["static_concepts"])),
            "allowed_modules": profile["allowed_modules"],
            "concept_selection_authority": "host_exact",
            "cohort_window": self.cohort_window,
            "trajectory_window": self.cohort_window,
            "database": database,
            "require_outcome": profile["require_outcome"],
            "emit_trajectory": False,
            "patient_grouping": patient_grouping,
            "host_derivations": (),
            "first_icu_stay": profile.get("first_icu_stay"),
            "first_icu_stay_per_hospitalization": profile.get("first_icu_stay_per_hospitalization"),
            "event_onset_windows": dict(self.event_onset_windows),
        }


def target_trial_launch_inputs(
    *,
    export_path: str,
    materialization_study: Mapping[str, Any],
    source_study: Mapping[str, Any],
    spec: TargetTrialSpec,
    population_spec: PopulationSpec,
) -> TargetTrialLaunchInputs:
    """What a run of ``materialization_study`` acquires for ``spec``.

    ``source_study`` is the launch study the materialization study was made
    from; its signed source choice answers the source (B14, Carbon b16).

    The study's modules bound what can be read, as for any run; a concept the
    trial reads that they do not provide raises the launch's own typed error
    with the concept, so the compile job and the run stop alike.
    """

    acquisition = target_trial_acquisition(spec, population_spec)
    profile = _data_foundation_profile(
        export_path=export_path,
        study=materialization_study,
        source_study=source_study,
        target=acquisition.target_outcome,
        require_target=True,
        require_primary_exposure=False,
        covariates=acquisition.confounders,
        additional_outcomes=acquisition.other_outcomes,
        analysis_inputs=acquisition.design_concepts,
    )
    return TargetTrialLaunchInputs(
        cohort_window=acquisition.cohort_window,
        event_onset_windows=acquisition.event_onset_windows,
        target_outcome=acquisition.target_outcome,
        foundation_profile=profile,
    )
