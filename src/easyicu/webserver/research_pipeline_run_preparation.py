"""Compile one Research Agent launch into immutable prepared state.

This module owns the order-sensitive launch seam: scientific authority,
source/package binding, provider credentials, runtime availability, and resume
coordinates are validated before the JobManager runner can perform side
effects. Callers submit one launch request and consume three cohesive prepared
states; primitive policy lookups stay private to this module.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from easyicu.databases import normalize_database_key
from easyicu.extensions import (
    ExtensionActivationSnapshot,
    ExtensionRegistry,
    ExtensionRegistryError,
)
from easyicu.research_agent.publication_skills import (
    publication_skill_flags_from_settings,
)
from easyicu.research_agent.research_context.export_selection import SourceIdentity
from easyicu.webserver import (
    capabilities as capability_policy,
    dataio,
    provider_adapter,
    sources,
)
from easyicu.webserver import study_contexts as study_context_owner
from easyicu.webserver.landmark_survival_runtime_projection import (
    survival_exposure_onset_column,
)
from easyicu.webserver.causal_trial_design import stop_unset_causal_design
from easyicu.webserver.study_family_scope import stop_family_out_of_scope
from easyicu.webserver.study_family_design import record_unset_family_design
from easyicu.webserver.unread_stated_variables import stop_unrecorded_stated_variables
from easyicu.webserver.research_pipeline_run_errors import (
    ResearchPipelineRunError,
    WINDOWED_SUMMARY_STOP_MESSAGES,
)
from easyicu.webserver.plan_change_request import PlanChangeRequest
from easyicu.webserver.research_plan_revision import (
    PreparedPlanRevision,
    load_prepared_plan_revision,
)
from easyicu.webserver.research_launch_resume import (
    _development_progressive_resume_binding,
    _development_resume_acquisition_profile,
    _development_resume_literature_bundle,
    _development_resume_launch_scope,
    _DevelopmentResumeLaunchScope,
    metadata_planning_restart_allowed,
)
from easyicu.webserver.research_launch_runtime import (
    _require_execution_runtime,
    _require_profile_dictionaries,
    _validated_pipeline_credential_source,
)
from easyicu.webserver.research_launch_scientific import (
    TargetTrialLaunchInputs,
    _cohort_window,
    _configured_covariate_selection,
    _configured_covariates,
    _configured_sensitivity_specs,
    _data_foundation_profile,
    _metadata_only_planning_coordinates,
    _metadata_planning_operationalized_columns,
    _neutral_materialization_scope,
    _patient_grouping_for_analysis_design,
    _primary_exposure,
    _primary_exposure_aggregation,
    _require_export_holds_study_cohort,
    _target_outcome,
    _validate_analysis_design,
    _validate_primary_concept_selection,
    _validate_trajectory_design,
    study_design_family,
    target_trial_launch_inputs,
    record_without_exposure_subgroups,
)
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
)
from easyicu.webserver.target_trial_runtime_projection import approved_target_trial
from easyicu.webserver.question_named_levels import stop_undistinguished_named_levels
from easyicu.webserver.question_treatment_use import stop_unrecorded_treatment_uses
from easyicu.webserver.question_mean_survival import stop_unplanned_mean_survival

_RUNNER_IMAGE_ENV = "EASYICU_RUNNER_IMAGE"
_DEVELOPMENT_RESUME_JOB_ENV = "EASYICU_DEVELOPMENT_PROGRESSIVE_RESUME_SOURCE_JOB_ID"
_DEVELOPMENT_RESUME_SEQUENCE_ENV = (
    "EASYICU_DEVELOPMENT_PROGRESSIVE_RESUME_CHECKPOINT_SEQUENCE"
)


@dataclass(frozen=True)
class ResearchPipelineLaunchRequest:
    """Server-owned request for one governed Research Agent launch."""

    export_path: str
    study_context: Mapping[str, Any]
    project_root: Optional[str]
    provider: Mapping[str, Any]
    provider_environment: Optional[Mapping[str, str]]
    credential_source: str
    literature_search_authorized: bool
    plan_revision_source_run_id: str
    execution_resume_source_run_id: str
    development_resume_source_job_id: str
    budget_mode: str
    runner_image: Optional[str]
    plan_change_request: Optional[PlanChangeRequest] = None
    allow_environment_resume: bool = True
    no_automatic_retries: bool = False
    expected_provider_public: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        if type(self.no_automatic_retries) is not bool:
            raise TypeError("no_automatic_retries must be a boolean")


def _development_resume_source(request: ResearchPipelineLaunchRequest) -> str:
    """A fresh-plan launch must not inherit a developer resume coordinate."""

    return _clean_text(
        request.development_resume_source_job_id
        or (os.environ.get(_DEVELOPMENT_RESUME_JOB_ENV) if request.allow_environment_resume else ""),
        80,
    )


@dataclass(frozen=True)
class PreparedScientificLaunch:
    """Validated scientific configuration and source authority."""

    study: Mapping[str, Any]
    question: str
    database: str
    materialization_study: Mapping[str, Any]
    configured_primary_exposure: Optional[str]
    target: Optional[str]
    primary_exposure: Optional[str]
    covariates: tuple[str, ...]
    covariate_selection: str
    sensitivity_specs: tuple[Any, ...]
    cohort_window: tuple[float, float]
    validated_analysis_design: Mapping[str, str]
    patient_grouping: Any
    metadata_only_planning: bool
    metadata_planning_coordinates: Mapping[str, Any]
    execution_concepts: Mapping[str, Any]
    planning_exposure_source: Optional[str]
    metadata_operationalized_columns: tuple[str, ...]
    prepared_package_binding: Optional[Mapping[str, Any]]
    foundation_profile: Mapping[str, Any]
    #: What a study with a target trial acquires: its covariate and onset
    #: windows and concepts replace the study's own materialization request.
    target_trial_inputs: Optional[TargetTrialLaunchInputs] = None


@dataclass(frozen=True)
class _StatedTrial:
    """A trial and its population, approved or stated for a compile."""

    spec: Any
    population_spec: Any


@dataclass(frozen=True)
class PreparedLaunchAuthority:
    """Validated provider, extension, and publication authority."""

    provider: Mapping[str, Any]
    provider_environment: Mapping[str, str]
    credential_source: str
    literature_search_authorized: bool
    publication_skill_flags: Mapping[str, Any]
    user_extension_activation: Any


@dataclass(frozen=True)
class PreparedLaunchExecution:
    """Validated workspace, resume, and runtime coordinates."""

    export_path: str
    project_root: str
    budget_mode: str
    development_resume_binding: Optional[tuple[Path, str]]
    development_resume_acquisition: Any
    development_resume_literature: Optional[Mapping[str, Any]]
    plan_revision_source_run_id: str
    execution_resume_source_run_id: str
    runner_image: str
    plan_change_request: Optional[PlanChangeRequest] = None
    development_resume_scope: Optional[_DevelopmentResumeLaunchScope] = None
    runner_kind: str = "docker"
    # The compiled candidate this fresh plan continues (B10): recorded in the
    # run's context so its review does not offer the same compile again.
    compiled_configuration_source_run_id: str = ""


@dataclass(frozen=True)
class PreparedResearchPipelineRun:
    """Side-effect-free launch state consumed by the pipeline runner."""

    scientific: PreparedScientificLaunch
    authority: PreparedLaunchAuthority
    execution: PreparedLaunchExecution
    prepared_plan_revision: Optional[PreparedPlanRevision] = None
    source_identity: SourceIdentity | None = None


@dataclass(frozen=True)
class _ProviderAuthorization:
    provider: Mapping[str, Any]
    provider_environment: Mapping[str, str]
    credential_source: str
    literature_search_authorized: bool


def _clean_text(value: Any, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _approved_trial(study: Mapping[str, Any]) -> Optional[_StatedTrial]:
    try:
        confirmed = approved_target_trial(study)
    except WebScientificRuntimeProjectionError as exc:
        raise ResearchPipelineRunError(exc.code, str(exc), details=exc.details) from exc
    if confirmed is None:
        return None
    return _StatedTrial(confirmed.spec, confirmed.population_spec)


def _metadata_only_sic_definition_gap(request, database: str, scope_gap: Mapping[str, Any] | None) -> bool:
    """Admit only a review-only discussion, never an executable launch."""
    from easyicu.webserver.study_family_scope import metadata_only_sic_definition_gap

    return (str(request.budget_mode or "").strip().lower() == "planner_canary"
            and metadata_only_sic_definition_gap(database, scope_gap))


def _demo_choice_stale() -> ResearchPipelineRunError:
    return ResearchPipelineRunError(
        "research_pipeline_demo_planning_authority_stale",
        "The confirmed Demo planning source changed, so this conversation cannot use that choice. "
        "The researcher starts a new project and chooses the official Demo there; "
        "no Demo preparation or source binding in this conversation can restore it.",
    )


def _prepare_scientific_launch(
    request: ResearchPipelineLaunchRequest,
    *,
    stated_trial: Optional[_StatedTrial] = None,
) -> PreparedScientificLaunch:
    from easyicu.webserver.study_scientific_configuration import ScientificConfiguration

    study = dict(request.study_context)
    if ScientificConfiguration.inspect(study).pending_primary_outcome():
        raise ResearchPipelineRunError(
            "study_primary_outcome_confirmation_required",
            "A proposed outcome was not saved; resolve it before planning or running with an older outcome.",
            details={"field": "outcome"},
        )
    question = _clean_text(study.get("question"), 1_200)
    if not question:
        raise ResearchPipelineRunError(
            "research_pipeline_question_required",
            "A scientific question is required before starting the pipeline.",
        )
    source = study.get("data_source")
    if not isinstance(source, Mapping):
        raise ResearchPipelineRunError(
            "research_pipeline_database_required",
            "A typed ICU database is required before pipeline launch.",
        )
    database_raw = _clean_text(source.get("database"), 64)
    if not database_raw:
        raise ResearchPipelineRunError(
            "research_pipeline_database_required",
            "A typed ICU database is required before pipeline launch.",
        )
    try:
        database = normalize_database_key(database_raw)
    except KeyError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_database_unknown",
            "The configured ICU database is not supported.",
            details={"database": database_raw},
        ) from exc

    if not (
        request.execution_resume_source_run_id
        or _development_resume_source(request)
    ):
        # A question that names a kind of a concept the analysis data do not
        # separate (invasive ventilation) is never planned on every kind
        # (``question_named_levels``).
        stop_undistinguished_named_levels(question)
        # A question read as causal is planned as its trial, never from the
        # question's keywords (``causal_trial_design``).
        stop_unset_causal_design(study, question=question, database=database)
        # A question that asks a treatment's use the data record only as a
        # dose is never planned on the dose (``question_treatment_use``).
        stop_unrecorded_treatment_uses(question, study=study)
        # A mean survival time no plan answers is never planned as the share
        # who died by its horizon (``question_mean_survival``).
        stop_unplanned_mean_survival(question)
        # A question that states its family in its own words is planned on
        # that family, not on the planner's keyword routing
        # (``study_family_design``).
        study = dict(record_unset_family_design(study, question=question))
        # A family v1 does not offer on the bound database is refused here,
        # on the family the plan would use (``study_family_scope``).
        from easyicu.webserver.study_family_scope import study_family_database_gap

        scope_gap = study_family_database_gap(study, question=question, database=database)
        # A canary can discuss this specific unresolved SIC definition using
        # metadata.  It cannot grant execution or choose a substitute: the
        # full-review launch and the downstream scientific review still gate it.
        discuss_only = _metadata_only_sic_definition_gap(request, database, scope_gap)
        if discuss_only:
            study["metadata_only_unresolved_capability_gap"] = scope_gap
        else:
            stop_family_out_of_scope(study, question=question, database=database)
        # A study saved before its exposure's own levels were kept out of its
        # subgroups is saved and planned without them
        # (``exposure_subgroup_variables``).
        study = dict(record_without_exposure_subgroups(study))
        # A variable the question states that the conversation has not
        # recorded stops a new plan instead of leaving it out silently
        # (``unread_stated_variables``).
        stop_unrecorded_stated_variables(study)
        # A resumed run continues on the package its sealed plan bound; a new
        # plan or run analyzes the bound export's rows as the study's own.
        _require_export_holds_study_cohort(study, request.export_path)

    budget_mode = str(request.budget_mode or "").strip().lower()
    configured_target = _target_outcome(study)
    configured_primary_exposure = _primary_exposure(study)
    # The exposure's concept selection is judged before the covariates: a
    # concept the researcher must choose explicitly is the first thing to say.
    _validate_primary_concept_selection(
        study,
        configured_primary_exposure,
    )
    if not (request.execution_resume_source_run_id or _development_resume_source(request)):
        from .research_launch_population import prepare_source_population

        study = prepare_source_population(study)
        configured_target = _target_outcome(study)
    materialization_study = _neutral_materialization_scope(study, export_path=request.export_path)
    covariates = _configured_covariates(study)
    planning_coordinates = _metadata_only_planning_coordinates(
        question=question,
        database=database,
        export_path=request.export_path,
        configured_outcome=configured_target,
        stated_exposure=_clean_text(study.get("primary_exposure"), 300),
        stated_exposure_concept=study.get("primary_exposure_concept"),
        declared_covariates=covariates,
        stated_adjustments=ScientificConfiguration.inspect(study).effective_stated_adjustments(),
        stated_subgroups=study.get("stated_subgroups") or (),
        analysis_family=study_design_family(study),
        study=study,
    )
    target = configured_target or planning_coordinates.get("target_outcome")
    primary_exposure = configured_primary_exposure or planning_coordinates.get(
        "primary_exposure"
    )
    if not (
        request.execution_resume_source_run_id
        or _development_resume_source(request)
    ):
        from easyicu.webserver.pi_copilot.plan_decisions import record_post_baseline_landmark

        try:
            timed_study = record_post_baseline_landmark(
                study=study, materialization_study=materialization_study,
                primary_exposure=primary_exposure, target=target,
                endpoint=planning_coordinates.get("endpoint"), database=database,
            )
        except ValueError as exc:
            # The confirmed raw Demo choice could not follow the launch timing.
            if study.get("demo_planning_authority_ref") and str(exc) == "demo_planning_authority_stale":
                raise _demo_choice_stale() from exc
            raise
        if timed_study is not study:
            study = dict(timed_study)
            # The copy follows the timing and the raw Demo choice it re-signed
            # (or cleared): the launch study answers for it (B14, Carbon b16).
            materialization_study = {
                **{key: value for key, value in materialization_study.items()
                   if key != "demo_planning_authority_ref"},
                **{key: study[key] for key in ("sensitivity_specs", "confirmations", "revision",
                                                "demo_planning_authority_ref") if key in study},
            }
    covariate_selection = _configured_covariate_selection(study)
    sensitivity_specs = _configured_sensitivity_specs(study)
    window = _cohort_window(materialization_study)
    outcome_window = planning_coordinates.get("target_outcome_window")
    if outcome_window is not None and window != (
        outcome_window["start_hours"], outcome_window["end_hours"],
    ):
        raise ResearchPipelineRunError(
            "windowed_summary_materialization_window_mismatch",
            WINDOWED_SUMMARY_STOP_MESSAGES["windowed_summary_materialization_window_mismatch"],
            details={"requested_window": outcome_window, "materialization_window": window},
        )
    metadata_only_planning = budget_mode in {"planner_canary", "deferred_reviewed"}
    # A candidate-plan run is the owner that proposes unresolved scientific
    # design choices for human review.  Requiring an execution-ready analysis
    # unit and variance estimator before that run creates a circular gate and
    # contradicts the metadata-only Planner contract.  The package-bound/full
    # launch below remains fail-closed through the same validator.
    validated_analysis_design = (
        {} if metadata_only_planning else _validate_analysis_design(study)
    )
    # A declared trajectory design is validated before anything is spent, in
    # a candidate run as well: its concepts join the planning catalog.
    trajectory_design = _validate_trajectory_design(study)
    # Optional source identity is projected with a typed planning status later.
    # Full preparation must retain it even before clustered inference is chosen.
    patient_grouping = (
        _patient_grouping_for_analysis_design(study)
        if not metadata_only_planning
        or study_context_owner.analysis_design_reads_patient_grouping(
            study.get("analysis_design") or {}
        )
        else None
    )

    metadata_planning_coordinates: Dict[str, Any] = dict(planning_coordinates)
    execution_concepts_raw = study.get("execution_concepts")
    execution_concepts = (
        dict(execution_concepts_raw)
        if isinstance(execution_concepts_raw, Mapping)
        else {}
    )
    planning_exposure_source = (
        _clean_text(execution_concepts.get("primary_exposure"), 160)
        or metadata_planning_coordinates.get("primary_exposure")
        or None
    )
    planning_exposure_aggregation = _primary_exposure_aggregation(study)
    if (
        planning_exposure_aggregation is None
        and planning_exposure_source == planning_coordinates.get("primary_exposure")
    ):
        # A question can name an exact operation without pre-populating an
        # execution field. Carry it into the reviewable zero-row candidate,
        # not into the persisted StudyContext or an unapproved execution.
        planning_exposure_aggregation = planning_coordinates.get(
            "primary_exposure_aggregation"
        )
    metadata_planning_coordinates["primary_exposure_aggregation"] = (
        planning_exposure_aggregation
    )
    metadata_operationalized_columns = (
        _metadata_planning_operationalized_columns(
            primary_exposure_source=planning_exposure_source,
            primary_exposure_aggregation=planning_exposure_aggregation,
            covariates=covariates,
            covariate_selection=covariate_selection,
            covariate_operationalizations=(
                study.get("covariate_operationalizations") or {}
            ),
            sensitivity_specs=sensitivity_specs,
            exposure_onset_column=survival_exposure_onset_column(
                study,
                sensitivity_specs=sensitivity_specs,
                primary_exposure_source=planning_exposure_source,
            ),
        )
        if metadata_only_planning
        else ()
    )
    planning_endpoint = planning_coordinates.get("endpoint")
    if (metadata_only_planning and planning_endpoint is not None
            and planning_endpoint.name != target):
        metadata_operationalized_columns = (*metadata_operationalized_columns, planning_endpoint.name)

    # A run of a study whose trial is approved reads what the trial reads,
    # as the compile for its card did (``prepare_target_trial_launch``).
    trial = stated_trial
    if trial is None:
        approved = _approved_trial(study)
        if approved is not None and metadata_only_planning:
            # A candidate plan reads metadata only, and the run of an
            # approved trial compiles it again on the study's rows.
            raise ResearchPipelineRunError(
                "research_pipeline_target_trial_plans_on_data",
                "This study's target trial is approved, so its plan is generated "
                "on the study's data, where the run compiles the approved trial "
                "again; a candidate plan reads metadata only and cannot.",
            )
        trial = approved
    target_trial_inputs: Optional[TargetTrialLaunchInputs] = None
    prepared_package_binding: Optional[Dict[str, Any]] = None
    if metadata_only_planning:
        foundation_profile: Dict[str, Any] = {
            "allowed_modules": (),
            "static_concepts": (),
            "outcome_concepts": (),
            "required_feature_concepts": (),
            "require_outcome": False,
            "primary_exposure_source_concept": None,
        }
    else:
        if trial is not None:
            target_trial_inputs = target_trial_launch_inputs(
                export_path=request.export_path,
                materialization_study=materialization_study,
                source_study=study,
                spec=trial.spec,
                population_spec=trial.population_spec,
            )
            foundation_profile = dict(target_trial_inputs.foundation_profile)
            # The run summarizes its columns over the trial's [0, T0), so the
            # scope it materializes, declares and plans under is that window.
            materialization_study = {
                **materialization_study,
                "time_window": target_trial_inputs.materialization_window,
            }
            window = _cohort_window(materialization_study)
            if window != target_trial_inputs.cohort_window:  # pragma: no cover
                raise ResearchPipelineRunError(
                    "research_pipeline_target_trial_window_unreadable",
                    "The trial's covariate window does not read as a run window.",
                )
            # The trial names the run's outcome; its treatment is a strategy
            # the signed suite emulates, not an exposure column.
            target = target_trial_inputs.target_outcome
            primary_exposure = None
            configured_primary_exposure = None
        else:
            foundation_profile = _data_foundation_profile(
                export_path=request.export_path,
                study=materialization_study,
                source_study=study,
                target=target,
                primary_exposure=primary_exposure,
                require_target=bool(configured_target),
                require_primary_exposure=bool(configured_primary_exposure),
                covariates=covariates,
                sensitivity_specs=sensitivity_specs,
                # The population's predicates read stay-level columns of the
                # same universe, so they are materialized with the coordinates.
                trajectory_concepts=(
                    (
                        *trajectory_design.required_concepts,
                        *trajectory_design.population_concepts,
                    )
                    if trajectory_design is not None
                    else ()
                ),
            )
        try:
            package_receipt = dataio.validate_research_pipeline_source(
                request.export_path,
                database=database,
            )
        except dataio.ExportCohortError as exc:
            forwarded = {
                key: value for key, value in exc.detail.items() if key != "error"
            }
            # `ResearchRunSubmissionError` prefers this message over its own
            # next-step table, so the intake reason has to appear here or the only
            # remedy a reader ever sees is to retry. A package whose manifest
            # predates the intake contract can never pass on retry: it needs a
            # fresh extraction, and saying so is the difference between a user
            # re-picking a healthy folder and fixing the actual stale artifact.
            message = (
                "The Research Agent requires a manifest-backed prepared data package."
            )
            intake_code = str(forwarded.get("intake_error_code") or "").strip()
            if intake_code:
                message = (
                    f"{message} Intake rejected the bound package as "
                    f"{intake_code}: {forwarded.get('intake_error_message') or ''} "
                    "Retrying will fail identically; run easyicu_start_extraction "
                    "to prepare a current export package from the source database."
                )
            raise ResearchPipelineRunError(
                str(exc.detail.get("error") or "research_pipeline_source_invalid"),
                message,
                details=forwarded,
            ) from exc
        prepared_package_binding = dict(package_receipt["binding"])

    return PreparedScientificLaunch(
        study=study,
        question=question,
        database=database,
        materialization_study=materialization_study,
        configured_primary_exposure=configured_primary_exposure,
        target=target,
        primary_exposure=primary_exposure,
        covariates=tuple(covariates),
        covariate_selection=covariate_selection,
        sensitivity_specs=tuple(sensitivity_specs),
        cohort_window=window,
        validated_analysis_design=validated_analysis_design,
        patient_grouping=patient_grouping,
        metadata_only_planning=metadata_only_planning,
        metadata_planning_coordinates=metadata_planning_coordinates,
        execution_concepts=execution_concepts,
        planning_exposure_source=planning_exposure_source,
        metadata_operationalized_columns=metadata_operationalized_columns,
        prepared_package_binding=prepared_package_binding,
        foundation_profile=foundation_profile,
        target_trial_inputs=target_trial_inputs,
    )


def prepare_target_trial_launch(
    *,
    export_path: str,
    study: Mapping[str, Any],
    spec: Any,
    population_spec: Any,
) -> PreparedScientificLaunch:
    """The scientific launch a run of ``study`` prepares once ``spec`` is approved.

    The host's compile job for the trial's card prepares it here, before any
    approval, so the record it compiles is the one the run compiles again: a
    package-bound launch, with no provider, workspace or job.  It refuses as
    that run would.
    """

    request = ResearchPipelineLaunchRequest(
        export_path=export_path,
        study_context=study,
        project_root=None,
        provider={},
        provider_environment=None,
        credential_source="",
        literature_search_authorized=False,
        plan_revision_source_run_id="",
        execution_resume_source_run_id="",
        development_resume_source_job_id="",
        budget_mode="full_reviewed",
        runner_image=None,
    )
    return _prepare_scientific_launch(
        request, stated_trial=_StatedTrial(spec, population_spec)
    )


def _authorize_launch_provider(
    request: ResearchPipelineLaunchRequest,
) -> _ProviderAuthorization:
    budget_mode = str(request.budget_mode or "").strip().lower()
    try:
        provider_adapter.web_research_agent_hard_stop_limits(budget_mode)
    except ValueError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_budget_mode_invalid",
            "Choose an explicit reviewed Research Agent budget mode.",
        ) from exc

    credential_source = _validated_pipeline_credential_source(
        request.credential_source,
        provider=request.provider,
    )
    if request.provider_environment is None:
        raise ResearchPipelineRunError(
            (
                "research_pipeline_codex_user_auth_required"
                if credential_source == "codex_user_auth"
                else "research_pipeline_pi_verified_credentials_required"
            ),
            "A verified provider credential is required for this pipeline.",
        )

    return _ProviderAuthorization(
        provider=dict(request.provider),
        provider_environment=dict(request.provider_environment),
        credential_source=credential_source,
        literature_search_authorized=bool(request.literature_search_authorized),
    )


def _prepare_launch_execution(
    request: ResearchPipelineLaunchRequest,
    scientific: PreparedScientificLaunch,
    provider_authorization: _ProviderAuthorization,
    *, _deferred_stage: Any = None,
) -> tuple[PreparedLaunchAuthority, PreparedLaunchExecution]:
    if not request.project_root:
        raise ResearchPipelineRunError(
            "research_pipeline_project_workspace_required",
            "A server-owned Pi project workspace is required for this pipeline.",
        )
    project_root = request.project_root
    budget_mode = str(request.budget_mode or "").strip().lower()
    deferred_source_scope = False
    if budget_mode == "deferred_reviewed":
        from easyicu.webserver.first_observed_deferred_recipe import FirstObservedDeferredReviewStage

        deferred_source_scope = (
            type(_deferred_stage) is FirstObservedDeferredReviewStage
            and _deferred_stage.study_context_id == str(scientific.study.get("id") or "")
            and request.no_automatic_retries is True and request.allow_environment_resume is False
            and bool(request.development_resume_source_job_id)
            and not request.plan_revision_source_run_id and not request.execution_resume_source_run_id
            and request.plan_change_request is None and scientific.metadata_only_planning
        )
        if not deferred_source_scope:
            raise ResearchPipelineRunError(
                "research_pipeline_development_resume_scope_mismatch",
                "The deferred review stage requires its verified host-owned canary binding.",
            )
    elif _deferred_stage is not None:
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_scope_mismatch",
            "A deferred review stage cannot change another launch mode.",
        )

    development_resume_binding: tuple[Path, str] | None = None
    selected_resume_source = _development_resume_source(request)
    if request.plan_change_request is not None and (
        not scientific.metadata_only_planning
        or selected_resume_source
        or request.plan_revision_source_run_id
        or request.execution_resume_source_run_id
    ):
        raise ResearchPipelineRunError(
            "plan_changes_require_fresh_candidate",
            "New plan amendments require fresh candidate planning, not analysis or checkpoint reuse.",
        )
    bound_change_request = request.plan_change_request
    compiled_source_run_id = ""
    if (
        bound_change_request is None and scientific.metadata_only_planning
        and not selected_resume_source and not request.plan_revision_source_run_id
        and not request.execution_resume_source_run_id
    ):
        from easyicu.webserver.plan_change_requirements import compiled_configuration_plan_change

        bound_change_request = compiled_configuration_plan_change(
            study=scientific.study, project_root=project_root,
        )
    if (
        request.plan_change_request is None and scientific.metadata_only_planning
        and not selected_resume_source and not request.execution_resume_source_run_id
    ):
        from easyicu.webserver.plan_change_requirements import compiled_source_run_id_for_launch

        # A researcher's plan-change request is a user action: it records none.
        compiled_source_run_id = compiled_source_run_id_for_launch(
            study=scientific.study, project_root=project_root,
            revision_source_run_id=request.plan_revision_source_run_id,
        )
    if bound_change_request is not None:
        from easyicu.webserver.plan_change_requirements import bind_plan_change_requirements

        bound_change_request = bind_plan_change_requirements(
            bound_change_request, study=scientific.study, project_root=project_root,
        )
    if selected_resume_source:
        development_resume_binding = _development_progressive_resume_binding(
            project_root=project_root,
            study_id=str(scientific.study.get("id") or ""),
            source_job_id=selected_resume_source,
            budget_mode=("planner_canary" if budget_mode == "deferred_reviewed" else budget_mode),
            checkpoint_sequence=os.environ.get(_DEVELOPMENT_RESUME_SEQUENCE_ENV),
        )
    development_resume_scope = (
        _development_resume_launch_scope(
            project_root=project_root, study=scientific.study,
            source_job_id=selected_resume_source,
            validated_package_binding=scientific.prepared_package_binding,
        )
        if development_resume_binding is not None else None
    )
    restart_metadata_planning = False
    try:
        development_resume_acquisition = (
            _development_resume_acquisition_profile(
                checkpoint_path=development_resume_binding[0],
                database=scientific.database,
                cohort_window=scientific.cohort_window,
                outcome_concepts=scientific.foundation_profile["outcome_concepts"],
                static_concepts=scientific.foundation_profile["static_concepts"],
                required_feature_concepts=scientific.foundation_profile[
                    "required_feature_concepts"
                ],
                planning_target_outcome=scientific.metadata_planning_coordinates.get(
                    "target_outcome"
                ),
                planning_endpoint=scientific.metadata_planning_coordinates.get("endpoint"),
                planning_operationalized_columns=(
                    scientific.metadata_operationalized_columns
                ),
            )
            if development_resume_binding is not None and development_resume_scope.prepared_grouping is None
            else None
        )
    except ResearchPipelineRunError as exc:
        if (
            exc.code != "research_pipeline_development_resume_acquisition_missing"
            or (development_resume_binding is not None
                and development_resume_binding[0].name == "metadata_outline_retry.json")
            or not scientific.metadata_only_planning
            or budget_mode != "planner_canary"
            or not metadata_planning_restart_allowed(
                checkpoint_path=development_resume_binding[0], scope=development_resume_scope,
            )
        ):
            raise
        development_resume_acquisition = None
        restart_metadata_planning = True
    if (development_resume_binding is not None
            and development_resume_binding[0].name == "metadata_outline_retry.json"
            and (not scientific.metadata_only_planning or development_resume_scope.prepared_grouping is not None
                 or development_resume_acquisition is None
                 or development_resume_acquisition.kind != "metadata_only_planning_catalog")):
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_scope_mismatch",
            "Private outline recovery requires the original metadata-only planning catalog.",
        )
    development_resume_literature = (
        _development_resume_literature_bundle(
            checkpoint_path=development_resume_binding[0]
        )
        if development_resume_binding is not None
        else None
    )
    expected_resume_scope_mode = "planner_canary" if deferred_source_scope else budget_mode
    if development_resume_scope is not None and development_resume_scope.budget_mode != expected_resume_scope_mode:
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_scope_mismatch",
            "The Planner continuation must retain its sealed launch scope.",
        )

    if restart_metadata_planning:
        # Keep the sealed candidate contract, requirements and literature. The
        # normal metadata acquisition and Planner run again; no old checkpoint
        # is replayed against a newly selected catalog.
        development_resume_binding = None

    capability_settings = capability_policy.capability_settings()
    publication_skill_flags = publication_skill_flags_from_settings(capability_settings)
    try:
        extension_registry = ExtensionRegistry()
        extension_snapshot = extension_registry.snapshot()
        if not bool(capability_settings.get("mcp_tools_enabled", False)):
            extension_snapshot = ExtensionActivationSnapshot.build(
                revision=extension_snapshot.revision,
                skills=extension_snapshot.skills,
                mcp_servers=(),
            )
        user_extension_activation = extension_registry.pipeline_activation(
            extension_snapshot
        )
    except ExtensionRegistryError as exc:
        raise ResearchPipelineRunError(
            exc.code,
            exc.message,
            details=exc.details,
        ) from exc

    selected_runner_image_raw = (
        request.runner_image
        if request.runner_image is not None
        else os.environ.get(_RUNNER_IMAGE_ENV)
    )
    selected_runner_image = str(selected_runner_image_raw or "").strip()
    if selected_runner_image_raw is not None and (
        not selected_runner_image
        or "\n" in selected_runner_image
        or "\r" in selected_runner_image
        or "\0" in selected_runner_image
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_runner_image_invalid",
            "The server-owned runner image must be one non-empty reference.",
        )
    _require_profile_dictionaries(budget_mode=budget_mode)
    selected_runner_kind = _require_execution_runtime(
        budget_mode=budget_mode,
        runner_image=selected_runner_image,
        project_root=request.project_root,
    )
    if selected_runner_kind == "host":
        _require_profile_dictionaries(budget_mode=budget_mode, runner_kind=selected_runner_kind)
    if not scientific.metadata_only_planning and any(
        spec.strategy == "time_varying" for spec in scientific.sensitivity_specs
    ):
        from easyicu.research_agent.execution.native_method_runtime import probe_time_varying_native_runtime
        from easyicu.research_agent.execution.runner import DockerRunner

        native = probe_time_varying_native_runtime(selected_runner_image or DockerRunner.DEFAULT_IMAGE)
        if not native.available:
            raise ResearchPipelineRunError(
                native.reason_code, "The selected sandbox image lacks the verified R survival runtime; no provider or extraction work was started.",
                details={"owner": "native_method_runtime", "runner_image": selected_runner_image,
                         "reason_code": native.reason_code},
            )

    return (
        PreparedLaunchAuthority(
            provider=provider_authorization.provider,
            provider_environment=provider_authorization.provider_environment,
            credential_source=provider_authorization.credential_source,
            literature_search_authorized=(
                provider_authorization.literature_search_authorized
            ),
            publication_skill_flags=publication_skill_flags,
            user_extension_activation=user_extension_activation,
        ),
        PreparedLaunchExecution(
            export_path=request.export_path,
            project_root=project_root,
            budget_mode=budget_mode,
            development_resume_binding=development_resume_binding,
            development_resume_acquisition=development_resume_acquisition,
            development_resume_literature=development_resume_literature,
            plan_revision_source_run_id=_clean_text(
                request.plan_revision_source_run_id,
                160,
            ),
            execution_resume_source_run_id=_clean_text(
                request.execution_resume_source_run_id,
                160,
            ),
            runner_image=selected_runner_image,
            runner_kind=selected_runner_kind,
            plan_change_request=bound_change_request,
            development_resume_scope=development_resume_scope,
            compiled_configuration_source_run_id=compiled_source_run_id,
        ),
    )


def prepare_research_pipeline_run(
    request: ResearchPipelineLaunchRequest,
    *, _deferred_stage: Any = None,
) -> PreparedResearchPipelineRun:
    """Validate one launch request completely before runner side effects."""

    revision = load_prepared_plan_revision(
        study=request.study_context, project_root=request.project_root,
        source_run_id=request.plan_revision_source_run_id,
    )
    if revision is not None:
        if (
            _development_resume_source(request)
            or request.execution_resume_source_run_id
            or request.plan_change_request is not None
        ):
            raise ResearchPipelineRunError(
                "prepared_plan_revision_resume_conflict",
                "A fresh scientific repair cannot also resume an old plan or execution.",
            )
        request = replace(request, budget_mode=revision.budget_mode)
    scientific = _prepare_scientific_launch(request)
    provider_authorization = _authorize_launch_provider(request)
    authority, execution = _prepare_launch_execution(
        request,
        scientific,
        provider_authorization,
        **({"_deferred_stage": _deferred_stage} if _deferred_stage is not None else {}),
    )
    if request.study_context.get("demo_planning_authority_ref"):
        from easyicu.research_agent.authority.filesystem import AuthorityFilesystemError
        from easyicu.webserver.pi_copilot.demo_planning_authority import resolve_choice
        try:
            selected_source = request.study_context.get("data_source") or {}
            if request.export_path != selected_source.get("path"):
                raise ValueError("demo_planning_source_changed")
            source_identity = resolve_choice(request.study_context)
        except (ValueError, OSError, dataio.ExportCohortError, AuthorityFilesystemError) as exc:
            raise _demo_choice_stale() from exc
    else:
        source_identity = sources.registered_source_identity(request.export_path)
    return PreparedResearchPipelineRun(
        scientific=scientific,
        authority=authority,
        execution=execution,
        prepared_plan_revision=revision,
        source_identity=source_identity,
    )
