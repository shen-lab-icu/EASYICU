"""Project the sealed StudyContext into one ``FamilySpecRequest``.

Everything here is a projection of typed facts already owned elsewhere: the
adjustment authority (roster and host-proven timing), the ordinal multi-outcome
contract, the prespecified sensitivity specs, the dependence authority, the
closed variable domains, and the sealed literature roster.  Nothing is inferred
from prose except the research question text that is copied verbatim.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence

from easyicu.outcome_availability import fixed_horizon_mortality_endpoint
from easyicu.utils.death_time_semantics import (
    DEATH_STATUS,
    DEATH_TIME_COMPANION,
    death_time_read_to_the_hour,
)

from ...authority.declared_levels import closed_planning_levels_for
from ...canonical_json import canonical_sha256
from ...concept_availability import concept_records_one_value_per_stay, variable_source_unavailability
from ...contracts.model_terms import level_spelling
from ...contracts.primary_cohort import study_population_product_for
from ...contracts.sealed_suite_robustness import (
    EXPOSURE_ONSET_HOURS_PRODUCT,
    PREVALENCE_SENSITIVITY_PRODUCT,
    prevalence_sensitivity_cutoffs_hours,
)
from ...research_context.concept_population import (
    ConceptCohortWindow,
    ConceptCohortWindowError,
    concept_cohort_window,
    context_data_constraints,
)
from ...research_context.stay_events import recorded_event_time_semantics
from ...research_context.export_selection import export_applied_selection
from ...research_context.minimum_stay import minimum_icu_stay_hours
from ...schema import ResearchContext
from ..population_spec import (
    STUDY_WORDING_COHORT_FIELDS,
    AgeYears,
    FirstObservedIcuSingleHospitalAdult,
    IcuStayHours,
)
from ...contracts.claim_ceiling import tier_from_planning_contract
from ..figure_plan_mutation import requires_visualization_step
from ...trajectory.plan_contract import trajectory_context_is_bound
from ..accepted_analysis_inputs import analysis_input_value_columns
from ..analysis_types import (
    longitudinal_trajectory_requested,
    requested_exposure_occurrence_cues,
)
from ..baseline_requirements import baseline_requirement_projection, context_baseline_requirements
from ..cohort_contract import event_status_reading
from ..cohort_predicate_domain import authorized_population_mode, population_grouping_resolution
from ..exposure_group_compile import exposure_group_contrast
from ..distribution_authority import distribution_missingness_facts
from ..cohort_eligibility import (
    ICU_LENGTH_OF_STAY_CONCEPT,
    eligibility_after_time_zero,
    event_status_read_by_its_time,
)
from ..adjustment_authority import (
    AdjustmentSetAuthority,
    adjusted_model_term_planning_authority,
    WINDOW_DESCRIPTION_ROLES,
    host_outer_feature_window_end_hours,
    host_window_bound_roles,
    primary_landmark_hours,
)
from ..dependence_authority import (
    context_dependence_authority,
    descriptive_counts_only_required,
)
from ..literature_design_authority import (
    LITERATURE_DESIGN_DIMENSIONS,
    LiteratureDesignEvidenceCard,
)
from ..ordinal_multi_outcome import (
    resolve_ordered_trend_binding,
    resolve_ordinal_multi_outcome_contract,
)
from ..benchmark_comparator import benchmark_comparator_facts, benchmark_source_omission
from ..question_requirements import (
    QuestionRequirementsError,
    bind_named_question_concepts,
    concept_relatives,
    named_question_concepts,
)
from ..progressive_compiler import (
    cohort_identity_columns,
    compile_cohort_predicate,
    stated_population,
)
from .contract import (
    BASELINE_ASSOCIATION_FAMILY_ID,
    DESCRIPTIVE_FAMILY_ID,
    FIXED_WINDOW_TRAJECTORY_FAMILY_ID,
    LANDMARK_CATEGORICAL_FAMILY_ID,
    LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID,
    LANDMARK_SPLINE_FAMILY_ID,
    LANDMARK_SURVIVAL_FAMILY_ID,
    PHENOTYPING_FAMILY_ID,
    PREDICTION_FAMILY_ID,
    MAX_EXPOSURE_LEVELS,
    MAX_FIT_FEATURES,
    POPULATION_FAMILY_IDS,
    SEALED_SUITE_FAMILY_IDS,
    SOURCE_FEASIBILITY_FAMILY_ID,
    AcceptedBaselineRow,
    AcceptedFeatureGroup,
    AdjustmentCandidate,
    BenchmarkCandidate,
    ConfounderMenuItem,
    ExposureKind,
    FamilySpecError,
    FamilySpecRequest,
    PredictionDeathTime,
    SealedContinuousSuiteCoordinates,
    SealedFeasibilityCoordinates,
    SealedSuiteCoordinates,
    SealedTrajectoryCoordinates,
    SensitivityAxisBinding,
    DistributionMissingPolicies,
    StudyPopulationOccurrence,
    prediction_risk_set_predicates,
    sealed_cohort_predicate,
    table_one_group_column,
)

#: Marker lines the sealed authorities print before their JSON coordinates
#: (``LandmarkSurvivalRuntimeAuthority.planning_contract_context``,
#: ``LandmarkContinuousSurvivalRuntimeAuthority.planning_contract_context``,
#: ``TrajectoryScientificRuntimeAuthority.planning_contract_context`` and
#: ``TargetTrialRuntimeAuthority.planning_contract_context``).
SEALED_SURVIVAL_SUITE_MARKER = "CALLER-BOUND LANDMARK SURVIVAL SUITE:"
SEALED_CONTINUOUS_SURVIVAL_SUITE_MARKER = (
    "CALLER-BOUND LANDMARK CONTINUOUS-EXPOSURE SURVIVAL SUITE:"
)
SEALED_TRAJECTORY_SUITE_MARKER = "CALLER-BOUND FIXED-WINDOW TRAJECTORY SUITE:"
SEALED_TARGET_TRIAL_SUITE_MARKER = "CALLER-BOUND TARGET TRIAL EMULATION SUITE:"
SEALED_FEASIBILITY_MARKER = "CALLER-BOUND SOURCE FEASIBILITY DECISION:"


def _sealed_disclosure_payload(planning_contract_context: str, marker: str) -> dict | None:
    """Return the JSON object following ``marker`` in the disclosure text, or None.

    The pipeline hands the planner each authority's own disclosure text; this
    reads only the object after the marker line.  Any other prose, a missing
    object, or a malformed object yields ``None``: the family then falls back
    to Progressive v2 instead of guessing a suite.
    """

    text = str(planning_contract_context or "")
    start = text.find(marker)
    if start < 0:
        return None
    brace = text.find("{", start)
    if brace < 0:
        return None
    depth = 0
    end = None
    for index in range(brace, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end is None:
        return None
    try:
        payload = json.loads(text[brace : end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def sealed_trajectory_suite_coordinates(
    planning_contract_context: str,
) -> SealedTrajectoryCoordinates | None:
    """Parse the sealed fixed-window trajectory disclosure, or ``None`` when absent."""

    payload = _sealed_disclosure_payload(
        planning_contract_context, SEALED_TRAJECTORY_SUITE_MARKER
    )
    if payload is None or "sealed_representation_owner" not in payload:
        return None
    try:
        window = payload.get("window_hours") or []
        # The population the suite seals, as the plan cohort states it.
        population = payload.get("population") or {}
        if not isinstance(population, Mapping):
            raise TypeError("a sealed trajectory population is an object")
        return SealedTrajectoryCoordinates(
            representation_owner=str(payload.get("sealed_representation_owner") or ""),
            candidate_owner=str(payload.get("sealed_candidate_owner") or ""),
            coordinate_concepts=[str(value) for value in payload.get("coordinate_concepts") or []],
            descriptive_only_concepts=[
                str(value) for value in payload.get("descriptive_only_concepts") or []
            ],
            window_hours=(int(window[0]), int(window[1])),
            grid_width_hours=int(payload.get("grid_width_hours") or 0),
            candidate_cluster_counts=[
                int(value) for value in payload.get("candidate_cluster_counts") or []
            ],
            representation_outputs=[
                str(value) for value in payload.get("representation_outputs") or []
            ],
            population_inclusion=[
                sealed_cohort_predicate(item) for item in population.get("inclusion") or []
            ],
            population_exclusion=[
                sealed_cohort_predicate(item) for item in population.get("exclusion") or []
            ],
        )
    except (TypeError, ValueError, IndexError):
        return None


def sealed_feasibility_coordinates(
    planning_contract_context: str,
) -> SealedFeasibilityCoordinates | None:
    """Parse the sealed source-feasibility disclosure, or ``None`` when absent."""

    payload = _sealed_disclosure_payload(planning_contract_context, SEALED_FEASIBILITY_MARKER)
    if payload is None or "sealed_owner" not in payload:
        return None
    try:
        window = payload.get("audited_window_hours") or []
        return SealedFeasibilityCoordinates(
            sealed_owner=str(payload.get("sealed_owner") or ""),
            plan_intent=str(payload.get("plan_intent") or ""),
            plan_outputs=[str(value) for value in payload.get("plan_outputs") or []],
            source=str(payload.get("source") or ""),
            audited_window_hours=(int(window[0]), int(window[1])),
            decision=str(payload.get("decision") or ""),
            reason_code=str(payload.get("reason_code") or ""),
            forbidden_plan_tokens=[
                str(value) for value in payload.get("forbidden_plan_tokens") or []
            ],
        )
    except (TypeError, ValueError, IndexError):
        return None


def sealed_survival_suite_coordinates(
    planning_contract_context: str,
) -> SealedSuiteCoordinates | None:
    """Parse the sealed survival suite disclosure, or ``None`` when absent."""

    payload = _sealed_disclosure_payload(
        planning_contract_context, SEALED_SURVIVAL_SUITE_MARKER
    )
    if payload is None or "sealed_primary_owner" not in payload:
        return None
    try:
        return SealedSuiteCoordinates(
            primary_owner=str(payload.get("sealed_primary_owner") or ""),
            exposure_status_column=str(payload.get("exposure_status_column") or ""),
            exposure_onset_column=str(payload.get("exposure_onset_column") or ""),
            exposure_onset_representation=payload.get("exposure_onset_representation"),
            prevalence_sensitivity_cutoffs_hours=payload.get(
                "prevalence_sensitivity_cutoffs_hours"
            ),
            event_column=str(payload.get("event_column") or ""),
            followup_time_column=str(payload.get("followup_time_column") or ""),
            landmark_hours=float(payload.get("landmark_hours") or 0.0),
            endpoint_horizon_days=float(payload.get("endpoint_horizon_days") or 0.0),
            adjustment_columns=[str(value) for value in payload.get("adjustment_columns") or []],
            plan_outputs=[str(value) for value in payload.get("plan_outputs") or []],
        )
    except (TypeError, ValueError):
        return None


def sealed_continuous_survival_suite_coordinates(
    planning_contract_context: str,
) -> SealedContinuousSuiteCoordinates | None:
    """Parse the sealed continuous-exposure survival disclosure, or ``None``.

    The suite's exposure is a summary of the window from ICU admission to its
    landmark; a disclosure stating any other window is not this suite's.
    """

    payload = _sealed_disclosure_payload(
        planning_contract_context, SEALED_CONTINUOUS_SURVIVAL_SUITE_MARKER
    )
    if payload is None or "sealed_primary_owner" not in payload:
        return None
    try:
        landmark = float(payload.get("landmark_hours") or 0.0)
        window = [float(value) for value in payload.get("exposure_window_hours") or []]
        if window != [0.0, landmark] or payload.get("exposure_increment_rule") != (
            "largest_round_step_within_interquartile_range"
        ):
            return None
        unit = payload.get("exposure_unit")
        return SealedContinuousSuiteCoordinates(
            primary_owner=str(payload.get("sealed_primary_owner") or ""),
            exposure_column=str(payload.get("exposure_column") or ""),
            exposure_window_summary=str(payload.get("exposure_window_summary") or ""),
            exposure_unit=str(unit) if unit is not None else None,
            event_column=str(payload.get("event_column") or ""),
            followup_time_column=str(payload.get("followup_time_column") or ""),
            landmark_hours=landmark,
            endpoint_horizon_days=float(payload.get("endpoint_horizon_days") or 0.0),
            adjustment_columns=[str(value) for value in payload.get("adjustment_columns") or []],
            plan_outputs=[str(value) for value in payload.get("plan_outputs") or []],
        )
    except (TypeError, ValueError):
        return None


def landmark_survival_suite_sealed(planning_contract_context: str) -> bool:
    """Whether the host has sealed a landmark survival suite of either exposure kind."""

    return (
        sealed_survival_suite_coordinates(planning_contract_context) is not None
        or sealed_continuous_survival_suite_coordinates(planning_contract_context) is not None
    )


def target_trial_suite_sealed(planning_contract_context: str) -> bool:
    """Whether the host has sealed the emulation of a confirmed target trial."""

    payload = _sealed_disclosure_payload(
        planning_contract_context, SEALED_TARGET_TRIAL_SUITE_MARKER
    )
    return (
        payload is not None
        and payload.get("sealed_primary_owner") == "signed_target_trial_suite"
    )


def sealed_result_families(planning_contract_context: str) -> frozenset[str]:
    """The research families whose primary result a sealed host suite owns."""

    families: set[str] = set()
    if landmark_survival_suite_sealed(planning_contract_context):
        families.add("survival")
    if target_trial_suite_sealed(planning_contract_context):
        families.add("causal_inference")
    return frozenset(families)

#: The one owner a proposed survival design names; the host seals it only after
#: the reviewed design is compiled into the study configuration.
_PROPOSED_SURVIVAL_OWNER = "signed_landmark_survival_suite"
#: Producer-owned onset companion of a typed event status: the first time the
#: materialization window recorded it present.
_ONSET_SUFFIX = "_onset_time"
#: Products every signed suite declares.  The signing projection adds an
#: interval-specific Cox table when the endpoint has cutpoints inside the
#: follow-up, and the prevalence-definition sensitivity tables when its rule
#: gives an hour inside the exposure window; a proposal is replaced by the
#: signed plan before it runs.
_PROPOSED_SURVIVAL_OUTPUTS = (
    "table:landmark_table_one",
    "table:landmark_risk_set_flow",
    "table:landmark_km_curve",
    "table:landmark_cox_summary",
    "table:landmark_ph_diagnostics",
    "table:landmark_rmst_summary",
    "table:landmark_measurement_audit",
    "log:landmark_survival_receipt",
)


def proposed_survival_suite_coordinates(
    context: ResearchContext,
    *,
    planning_contract_context: str = "",
) -> SealedSuiteCoordinates | None:
    """The landmark survival suite the host could seal for this study, else ``None``.

    For a study with no sealed suite yet.  Every coordinate comes from a host
    vocabulary, never from prose: a closed two-level exposure; one
    fixed-horizon mortality endpoint whose paired follow-up concept is in the
    context; the landmark at the end of the host-bound ICU-admission feature
    window, strictly inside the horizon; and the exposure's producer-owned
    onset companion, which is materialized only once the design is declared.
    The roster is left empty for the Planner.  Nothing here is sealed.
    """

    if landmark_survival_suite_sealed(planning_contract_context):
        return None
    if len(context.cohort.id_columns) != 1:
        return None
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    variable = context.variable(exposure) if exposure else None
    if variable is None or not outcome or context.variable(outcome) is None:
        return None
    if len(_levels(context, exposure)) != 2 or _binary_outcome_levels(context, outcome) is None:
        return None
    endpoint = fixed_horizon_mortality_endpoint(outcome)
    if endpoint is None or context.variable(endpoint.followup_concept) is None:
        return None
    landmark = host_outer_feature_window_end_hours(context)
    if landmark is None or landmark <= 0 or landmark / 24.0 >= endpoint.horizon_days:
        return None
    source = str(getattr(variable, "source_concept", "") or "").strip() or exposure
    # The suite times the exposure by its first record as present; a concept
    # its owner records once per stay (sex, age) has none to classify.
    if concept_records_one_value_per_stay(source):
        return None
    # The exposure window ends at the landmark.
    sensitivity_hours = prevalence_sensitivity_cutoffs_hours(float(landmark))
    outputs = list(_PROPOSED_SURVIVAL_OUTPUTS)
    if sensitivity_hours:
        audit = outputs.index("table:landmark_measurement_audit")
        outputs[audit:audit] = [PREVALENCE_SENSITIVITY_PRODUCT, EXPOSURE_ONSET_HOURS_PRODUCT]
    try:
        return SealedSuiteCoordinates(
            primary_owner=_PROPOSED_SURVIVAL_OWNER,
            exposure_status_column=exposure,
            exposure_onset_column=f"{source}{_ONSET_SUFFIX}",
            exposure_onset_representation="first_truthy_event_time",
            prevalence_sensitivity_cutoffs_hours=list(sensitivity_hours) or None,
            event_column=endpoint.event_concept,
            followup_time_column=endpoint.followup_concept,
            landmark_hours=float(landmark),
            endpoint_horizon_days=float(endpoint.horizon_days),
            adjustment_columns=[],
            plan_outputs=outputs,
        )
    except ValueError:
        return None


#: The one owner a proposed continuous-exposure survival design names.
_PROPOSED_CONTINUOUS_SURVIVAL_OWNER = "signed_landmark_continuous_survival_suite"
#: The window summaries the continuous suite models, as the materializer names
#: them (``<source>_<summary>``).
_CONTINUOUS_SURVIVAL_SUMMARIES = ("max", "min", "mean", "first")
#: Products every signed continuous suite declares except its composite figure.
_PROPOSED_CONTINUOUS_SURVIVAL_OUTPUTS = (
    "table:landmark_continuous_table_one",
    "table:landmark_continuous_risk_set_flow",
    "table:landmark_continuous_km_curve",
    "table:landmark_continuous_cox_summary",
    "table:landmark_continuous_ph_diagnostics",
    "table:landmark_continuous_time_varying_cox_summary",
    "table:landmark_continuous_spline_curve",
    "table:landmark_continuous_measurement_audit",
    "log:landmark_continuous_survival_receipt",
)


def proposed_continuous_survival_suite_coordinates(
    context: ResearchContext,
    *,
    planning_contract_context: str = "",
) -> SealedContinuousSuiteCoordinates | None:
    """The continuous-exposure survival suite the host could seal, else ``None``.

    For a study with no sealed suite yet.  Every coordinate comes from a host
    vocabulary: a numeric, non-ordinal exposure that is the materializer's
    ``<source>_<summary>`` of a concept recorded over time (a value recorded
    once per stay has no window to summarise); one fixed-horizon mortality
    endpoint whose paired follow-up concept is in the context; and the
    landmark at the end of the host-bound ICU-admission feature window, which
    is the window the summary covers.  The suite's prespecified interval model
    needs one of the endpoint's interval cutpoints inside the follow-up after
    the landmark.  The roster is left empty for the Planner.
    """

    if landmark_survival_suite_sealed(planning_contract_context):
        return None
    if len(context.cohort.id_columns) != 1:
        return None
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    variable = context.variable(exposure) if exposure else None
    if variable is None or not outcome or context.variable(outcome) is None:
        return None
    if _exposure_kind(context, exposure) != "continuous":
        return None
    if _binary_outcome_levels(context, outcome) is None:
        return None
    source = str(getattr(variable, "source_concept", "") or "").strip()
    summary = exposure[len(source) + 1:] if source and exposure.startswith(f"{source}_") else ""
    if summary not in _CONTINUOUS_SURVIVAL_SUMMARIES or concept_records_one_value_per_stay(source):
        return None
    endpoint = fixed_horizon_mortality_endpoint(outcome)
    if endpoint is None or context.variable(endpoint.followup_concept) is None:
        return None
    landmark = host_outer_feature_window_end_hours(context)
    if landmark is None or landmark <= 0 or landmark / 24.0 >= endpoint.horizon_days:
        return None
    followup_days = endpoint.horizon_days - landmark / 24.0
    if not any(0 < value < followup_days for value in endpoint.time_varying_cutpoints_days):
        return None
    unit = str(variable.unit or "").strip() or None
    try:
        return SealedContinuousSuiteCoordinates(
            primary_owner=_PROPOSED_CONTINUOUS_SURVIVAL_OWNER,
            exposure_column=exposure,
            exposure_window_summary=summary,
            exposure_unit=unit,
            event_column=endpoint.event_concept,
            followup_time_column=endpoint.followup_concept,
            landmark_hours=float(landmark),
            endpoint_horizon_days=float(endpoint.horizon_days),
            adjustment_columns=[],
            plan_outputs=list(_PROPOSED_CONTINUOUS_SURVIVAL_OUTPUTS),
        )
    except ValueError:
        return None


_CONTINUOUS_EXPOSURE_ROLES = frozenset({"lab", "vital", "composite_score", "other"})
_NUMERIC_DTYPES = ("float", "int", "double", "decimal")
#: Roles a descriptive baseline table may describe when the host can prove the
#: measurement sits inside the sealed observation window. ``other`` covers
#: window-aggregated indices (a comorbidity score's first value, for example)
#: that are legitimate baseline descriptors without being adjustment terms.
_BASELINE_DESCRIPTION_ROLES = WINDOW_DESCRIPTION_ROLES



def _landmark_timing_spec(context: ResearchContext) -> Any | None:
    preferences = context.user_preferences
    if preferences is None:
        return None
    for spec in preferences.sensitivity_specs:
        if (
            str(spec.axis or "") == "timing"
            and str(spec.strategy or "") == "landmark"
            and spec.event_time_variable
            and spec.observation_duration_variable
        ):
            return spec
    return None


def _typed_cohort_constraints(context: ResearchContext) -> Mapping[str, Any]:
    cohort = context_data_constraints(context).get("cohort")
    return cohort if isinstance(cohort, Mapping) else {}


def _concept_cohort_window(context: ResearchContext) -> dict[str, Any]:
    """The window a concept-derived population is decided by, as the host states it.

    ``data_constraints.concept_cohort_window`` is the window an export of the
    study is selected by: a stay enters on a positive concept row at or before
    ``window_end_hours`` after ICU admission.  Without it the population is not
    concept-derived; a record that cannot be read fails closed.
    """

    try:
        window = concept_cohort_window(context)
    except ConceptCohortWindowError as exc:
        raise FamilySpecError(
            "family_spec_concept_cohort_window_invalid", str(exc), path="cohort",
        ) from exc
    if window is None:
        return {}
    return {
        "concept_cohort_definition": window.definition,
        "concept_cohort_window_end_hours": window.window_end_hours,
    }


def _typed_cohort_fields(
    context: ResearchContext,
    required_primary_cohort_selection_mode: str | None,
) -> dict[str, Any]:
    """The primary cohort's typed row bounds and the selection mode they imply.

    Age bounds and a minimum ICU stay are the typed predicates every family
    template applies itself; prose criteria are not authority.  A minimum stay
    is checked against ``los_icu``, the stay-level duration the predicate
    reads, so a roster without it, or with it in a unit the bound cannot be
    written in, fails here instead of losing the criterion.
    Whether a caller-bound filtered cohort has anything to filter it by is
    decided once its population authority is bound.
    The shared grouping resolution removes absorbed bounds before projection.
    """

    cohort = _typed_cohort_constraints(context)
    resolution = population_grouping_resolution(context)
    age_min = _optional_number(cohort.get("age_min")) if "age_min" not in resolution.absorbed_fields else None
    age_max = _optional_number(cohort.get("age_max")) if "age_max" not in resolution.absorbed_fields else None
    required_primary_cohort_selection_mode = authorized_population_mode(required_primary_cohort_selection_mode, context)
    minimum_icu_hours = minimum_icu_stay_hours(context) if "min_icu_los_hours" not in resolution.absorbed_fields else None
    typed = any(value is not None for value in (age_min, age_max, minimum_icu_hours))
    if required_primary_cohort_selection_mode in {"all_input_rows", "predicate_filtered"}:
        selection_mode = required_primary_cohort_selection_mode
    else:
        selection_mode = "predicate_filtered" if typed else "all_input_rows"
    unit = (
        _icu_stay_unit(
            context,
            code="family_spec_cohort_predicate_unavailable",
            needed_for="a minimum ICU stay",
        )
        if minimum_icu_hours is not None
        else "days"
    )
    return {
        "cohort_selection_mode": selection_mode,
        "population_grouping_note": resolution.note,
        "age_min": age_min,
        "age_max": age_max,
        "minimum_icu_hours": minimum_icu_hours,
        "icu_stay_unit": unit,
        **_concept_cohort_window(context),
    }


#: The units ``los_icu`` is read in.  A missing unit is the concept
#: dictionary's, days, as the time-zero rule reads it too.
_ICU_STAY_DAY_UNITS = frozenset({"", "d", "day", "days"})
_ICU_STAY_HOUR_UNITS = frozenset({"h", "hr", "hrs", "hour", "hours"})


def _icu_stay_unit(context: ResearchContext, *, code: str, needed_for: str) -> str:
    """The unit of the roster's ``los_icu``, which an ICU-stay bound is written in.

    The column is the stay-level ``los_icu`` itself, the first one the host
    filters and the time-zero rule judges; a window summary or a companion
    (its observation time or count) is no ICU length of stay.  The host
    filters the column's own values, so a bound written in days over a stay
    recorded in hours would keep stays 24 times too short.  Days and hours
    are read as the time-zero rule reads them; another unit fails here.
    """

    variable = next(
        (item for item in context.variables if item.name == ICU_LENGTH_OF_STAY_CONCEPT), None
    )
    if variable is None:
        raise FamilySpecError(
            code,
            f"{needed_for} needs the stay's ICU length of stay (los_icu) in the sealed roster",
            path="cohort",
        )
    unit = str(getattr(variable, "unit", None) or "").strip().casefold()
    if unit in _ICU_STAY_DAY_UNITS:
        return "days"
    if unit in _ICU_STAY_HOUR_UNITS:
        return "hours"
    raise FamilySpecError(
        "family_spec_icu_stay_unit_unread",
        f"{needed_for} bounds the ICU length of stay (los_icu), whose unit "
        f"{variable.unit!r} is read as neither days nor hours",
        path="cohort",
    )


def _prediction_death_time(context: ResearchContext) -> Optional[PredictionDeathTime]:
    """How the risk set reads deaths before the prediction time, or ``None`` without the record.

    A stay can stay in the ICU after its recorded death, so ``los_icu`` alone
    can keep a stay that died before the prediction.  The risk set also keeps
    only the stays without a death recorded before it, read by the death's
    time, when the launch recorded that the export's death time is recorded to
    the hour (``data_constraints.event_time_semantics``, labelled by the
    producer) and the roster carries the death status, with its two closed
    levels, and the death time typed as that status's time after ICU admission
    (``event_status_read_by_its_time``, the rule the time-zero check applies).
    Otherwise it says why not.  A context without the record predates it:
    there is no reading, and the risk set and its words stay as they were.
    """

    semantics = recorded_event_time_semantics(context)
    if semantics is None:
        return None
    label = semantics.get(DEATH_TIME_COMPANION)
    read_to_the_hour = death_time_read_to_the_hour(label) if label else None
    if read_to_the_hour is None:
        return PredictionDeathTime(
            applied=False, semantics=label, reason="death_time_semantics_unrecorded"
        )
    if not read_to_the_hour:
        return PredictionDeathTime(
            applied=False, semantics=label, reason="death_time_resolution"
        )
    variables = {item.name: item for item in context.variables}
    levels = closed_planning_levels_for(name=DEATH_STATUS, variables=variables)
    absent = [
        level for level in levels if event_status_reading("==", level) == "absence"
    ]
    occurs = [
        level for level in levels if event_status_reading("==", level) == "occurrence"
    ]
    if len(levels) != 2 or len(absent) != 1 or len(occurs) != 1:
        return PredictionDeathTime(
            applied=False, semantics=label, reason="death_status_absent"
        )
    if not event_status_read_by_its_time(variables, DEATH_STATUS):
        return PredictionDeathTime(
            applied=False, semantics=label, reason="death_time_companion_absent"
        )
    (level,) = absent
    return PredictionDeathTime(
        applied=True,
        semantics=label,
        absent_level=level if isinstance(level, bool) else float(level),
    )


def _prediction_risk_set(
    context: ResearchContext,
    cohort_fields: dict[str, Any],
    *,
    prediction_time_hours: Optional[float],
    required_primary_cohort_selection_mode: str | None,
) -> dict[str, Any]:
    """The stays a static prediction model analyzes: those still in the ICU after it predicts.

    The model predicts at the end of its observation window from what was
    measured in it.  A stay that died or left the ICU by then is not one the
    model predicts for, and its outcome may come before the prediction.  The
    template keeps the stays whose ICU length of stay exceeds the prediction
    time, still in the ICU after it, on every source and without a death time.
    A stay can stay in the ICU after its recorded death, so where the source
    records the death's time to the hour the risk set also keeps only the
    stays without a death recorded before the prediction
    (``_prediction_death_time``).  Without a typed window there is no
    prediction time and nothing is added.  When the caller binds every input
    row, that is the population, and the risk set is the only filter the
    template adds to it (``caller_binds_all_input_rows``).
    """

    if prediction_time_hours is None:
        return cohort_fields
    needed_for = (
        f"a prediction at {prediction_time_hours:g} h after ICU admission, which analyzes "
        "the stays still in the ICU after it,"
    )
    unit = _icu_stay_unit(
        context, code="family_spec_prediction_risk_set_unavailable", needed_for=needed_for
    )
    death_time = _prediction_death_time(context)
    return {
        **cohort_fields,
        "cohort_selection_mode": "predicate_filtered",
        "prediction_time_hours": prediction_time_hours,
        "icu_stay_unit": unit,
        "caller_binds_all_input_rows": required_primary_cohort_selection_mode
        == "all_input_rows",
        **({"prediction_death_time": death_time} if death_time is not None else {}),
    }


def _resumed_cohort_intent(resumed_plan_dir: Any) -> Any:
    """Recover the progressive cohort intent saved beside a resumed plan, if any."""

    if resumed_plan_dir is None:
        return None
    from pathlib import Path

    from ..progressive_contract import ProgressivePlanSkeleton

    skeleton_path = Path(resumed_plan_dir) / "progressive_plan_skeleton.json"
    if not skeleton_path.is_file():
        return None
    try:
        return ProgressivePlanSkeleton.model_validate_json(
            skeleton_path.read_text(encoding="utf-8")
        ).cohort
    except (OSError, ValueError):
        return None


def _compiled_criteria_retain_typed_bounds(
    compiled_criteria: Sequence[Any], *, context: ResearchContext
) -> bool:
    """Whether compiled population criteria retain every unabsorbed caller bound."""

    cohort = _typed_cohort_constraints(context)
    resolution = population_grouping_resolution(context)
    preset = str(cohort.get("preset") or "").strip().lower()
    raw_age_min = (
        _optional_number(cohort.get("age_min"))
        if "age_min" not in resolution.absorbed_fields
        else None
    )
    if raw_age_min is not None and raw_age_min <= 0:
        raw_age_min = None
    if (
        preset in {"adult_all", "adult_first"}
        and "age_min" not in resolution.absorbed_fields
    ):
        age_min = max(18.0, raw_age_min) if raw_age_min is not None else 18.0
    else:
        age_min = raw_age_min
    raw_age_max = (
        _optional_number(cohort.get("age_max"))
        if "age_max" not in resolution.absorbed_fields
        else None
    )
    age_max = raw_age_max if raw_age_max is not None and raw_age_max < 100.0 else None
    minimum_icu_hours = (
        minimum_icu_stay_hours(context)
        if "min_icu_los_hours" not in resolution.absorbed_fields
        else None
    )
    criteria = [item.criterion for item in compiled_criteria]
    ages = [item for item in criteria if isinstance(item, AgeYears)]
    stays = [item for item in criteria if isinstance(item, IcuStayHours)]
    has_single_hospital_adult = any(
        isinstance(item, FirstObservedIcuSingleHospitalAdult) and item.role == "include"
        for item in criteria
    )
    if age_min is not None and not (
        any(item.min_years is not None and item.min_years >= age_min for item in ages)
        or (has_single_hospital_adult and age_min <= 18.0)
    ):
        return False
    if age_max is not None and not any(
        item.max_years is not None and item.max_years <= age_max for item in ages
    ):
        return False
    if minimum_icu_hours is not None and not any(
        item.min_hours is not None and item.min_hours >= minimum_icu_hours
        for item in stays
    ):
        return False
    return True


def _stated_population_satisfies_filtered_caller(
    plan: Any,
    *,
    context: ResearchContext,
    cohort_intent: Any,
) -> bool:
    """Whether a compiled typed ``population_spec`` honors a filtered caller mode.

    When the Planner states a non-empty ``population_spec`` and Step 2b
    (:func:`stated_population`) compiles every criterion to ``applied_by_source``
    (already proven on the bound input) or an unapplied/extraction-required
    disposition (which refuses approval, never planning), the compiled cohort
    emits no row predicates and carries ``selection_mode='all_input_rows'``.
    That satisfies the caller's filtered mode only when the spec recompiles
    cleanly, ``plan.cohort`` matches the compiled definition exactly, and every
    unabsorbed caller typed bound is retained.
    """

    cohort = getattr(plan, "cohort", None)
    if cohort is None or cohort_intent is None:
        return False
    if getattr(cohort_intent, "population_spec", None) is None:
        return False
    try:
        compiled = stated_population(cohort_intent, context=context, plan=plan)
    except ValueError:
        return False
    if compiled is None or not compiled.criteria:
        return False
    if cohort.plan_dict() != compiled.cohort_definition(cohort.name).plan_dict():
        return False
    return _compiled_criteria_retain_typed_bounds(compiled.criteria, context=context)


def caller_bound_population_conflict(
    plan: Any,
    *,
    context: ResearchContext,
    required_selection_mode: str,
    cohort_intent: Any = None,
    resumed_plan_dir: Any = None,
) -> Optional[str]:
    """Why a plan's cohort does not keep the population its caller binds, or None.

    It keeps it when its selection mode is the caller's. A filtered binding
    also admits every input row when the host absorbs all saved restrictions
    into the declared grouping, or when the Planner stated a non-empty typed
    ``population_spec`` retaining the caller's unabsorbed bounds whose host
    compilation leaves every criterion applied by the source or listed as
    unapplied for review approval. A caller that binds
    every input row also admits a static prediction's cohort that adds only
    its risk set, the stays still in the ICU after the prediction time
    (``prediction_risk_set_predicates``): compared as typed predicates, with
    the threshold in the unit the roster records ``los_icu`` in.  Any other
    predicate, threshold, unit or window is not that population.
    """

    cohort = getattr(plan, "cohort", None)
    observed = str(getattr(cohort, "selection_mode", "") or "")
    if observed == required_selection_mode:
        return None
    if observed == "all_input_rows" and required_selection_mode == "predicate_filtered":
        if authorized_population_mode(required_selection_mode, context) == observed:
            return None
        intent = (
            cohort_intent
            if cohort_intent is not None
            else _resumed_cohort_intent(resumed_plan_dir)
        )
        if _stated_population_satisfies_filtered_caller(
            plan, context=context, cohort_intent=intent
        ):
            return None
    conflict = (
        "Planner primary cohort selection mode does not match the caller-bound "
        f"contract: expected {required_selection_mode!r}, observed {observed!r}"
    )
    prediction_time_hours = host_outer_feature_window_end_hours(context)
    if (
        cohort is None
        or required_selection_mode != "all_input_rows"
        or observed != "predicate_filtered"
        or getattr(plan, "analysis_type", None) != "prediction_model"
        or cohort.exclusion
        or prediction_time_hours is None
    ):
        return conflict
    try:
        unit = _icu_stay_unit(
            context,
            code="family_spec_prediction_risk_set_unavailable",
            needed_for="a prediction's risk set",
        )
    except FamilySpecError:
        return conflict
    risk_set = tuple(
        compile_cohort_predicate(item)
        for item in prediction_risk_set_predicates(
            prediction_time_hours=prediction_time_hours,
            icu_stay_unit=unit,
            death_time=_prediction_death_time(context),
        )
    )
    return None if tuple(cohort.inclusion) == risk_set else conflict


def _optional_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _levels(context: ResearchContext, name: str) -> list[str]:
    variables = {item.name: item for item in context.variables}
    return [
        level_spelling(value)
        for value in closed_planning_levels_for(name=name, variables=variables)
    ]


def _stated_contrast(
    context: ResearchContext,
    exposure: str,
    levels: Sequence[str],
    *,
    reference: int,
    contrast: int,
) -> tuple[int, int]:
    """The exposure's reference and primary contrast, as indices into ``levels``.

    A study that groups its exposure states both
    (``exposure_group_compile.exposure_group_contrast``); a template keeps its
    own (``reference``, ``contrast``) for any other exposure.  A grouped
    exposure whose stated levels the template does not offer fails closed:
    choosing others would compare groups the study does not compare.
    """

    stated = exposure_group_contrast(context, exposure)
    if stated is None:
        return reference, contrast
    spelled = (level_spelling(stated.reference), level_spelling(stated.contrast))
    if not all(level in levels for level in spelled):
        raise FamilySpecError(
            "family_spec_exposure_group_contrast_unavailable",
            f"{exposure!r} groups the study's exposure, comparing level "
            f"{spelled[1]} with level {spelled[0]}, but this template reads it "
            + (f"with levels {list(levels)}." if levels else "as a continuous value."),
            path="primary_exposure",
        )
    return list(levels).index(spelled[0]), list(levels).index(spelled[1])


_BINARY_OUTCOME_DOMAINS = (["0", "1"], ["false", "true"])


def _binary_outcome_levels(context: ResearchContext, outcome: str) -> list[str] | None:
    """Return the outcome's closed binary spellings (event spelling last) or ``None``."""

    levels = _levels(context, outcome)
    return levels if levels in _BINARY_OUTCOME_DOMAINS else None


def _structurally_available_roster(
    context: ResearchContext, roster: Sequence[str]
) -> list[str]:
    """Drop optional columns whose source the outline authority would refuse.

    Design coordinates (exposure, outcome, timing) are never filtered here: if
    one of them is structurally unavailable the outline must fail closed with
    that reason. Optional audit and candidate columns, however, are simply not
    offered, because offering an unavailable column only guarantees the later
    refusal.
    """

    variables = {item.name: item for item in context.variables}
    database = str(context.cohort.database or "")
    kept: list[str] = []
    for name in roster:
        variable = variables.get(name)
        if variable is not None and variable_source_unavailability(variable, database):
            continue
        kept.append(name)
    return kept


def _exposure_kind(context: ResearchContext, exposure: str) -> ExposureKind | None:
    """Classify the exposure from its closed domain and typed descriptor only.

    A closed domain of two to ``MAX_EXPOSURE_LEVELS`` levels is categorical.  A
    larger one, such as a total score's integer range, fits no template: it is
    discrete by declaration, so it is not read as continuous either.
    """

    variable = context.variable(exposure)
    if variable is None:
        return None
    level_count = len(_levels(context, exposure))
    if level_count > MAX_EXPOSURE_LEVELS:
        return None
    if level_count >= 2:
        return "categorical"
    role = str(getattr(variable.role, "value", variable.role) or "")
    dtype = str(variable.dtype or "").lower()
    if (
        role in _CONTINUOUS_EXPOSURE_ROLES
        and not variable.is_ordinal
        and any(token in dtype for token in _NUMERIC_DTYPES)
    ):
        return "continuous"
    return None


def exposure_companion_columns(context: ResearchContext, exposure: str) -> list[str]:
    """Columns derived from the exposure's own source concept (window audit context).

    A continuous exposure such as a peak lab value travels with its companion
    aggregates and provenance flags (minimum, mean, count, measured flag, first
    and last observation time). They describe the measurement process, never
    a second exposure or a covariate, so the template routes them to the
    measurement audit and keeps them out of the candidate roster.
    """

    variable = context.variable(exposure)
    concept = str(getattr(variable, "source_concept", "") or "") if variable is not None else ""
    if not concept:
        return []
    return [
        item.name
        for item in context.variables
        if item.name != exposure and str(getattr(item, "source_concept", "") or "") == concept
    ]


def family_template_id_for_context(
    context: ResearchContext,
    *,
    analysis_types: Sequence[str],
    planning_contract_context: str = "",
) -> str | None:
    """Return the family template that fits the sealed context, or ``None``.

    Both landmark association families need a 0/1 endpoint, a typed landmark,
    a prespecified landmark timing spec naming the event-time and
    observation-duration columns, and one identity column. The categorical
    family additionally needs a closed exposure with two to
    ``MAX_EXPOSURE_LEVELS`` levels; the spline family a numeric, non-ordinal
    exposure. Anything less is not a
    template gap to guess around; the caller falls back to Progressive v2.
    """

    headline = str(analysis_types[0]) if analysis_types else ""
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    if (
        headline == "causal_inference"
        and sealed_feasibility_coordinates(planning_contract_context) is not None
        and len(context.cohort.id_columns) == 1
    ):
        # The reviewed protocol found the contrast non-identifiable: the only
        # current-run result is the sealed fail-closed decision, which needs
        # no outcome, exposure or adjustment coordinate from the context.
        return SOURCE_FEASIBILITY_FAMILY_ID
    if (
        headline == "trajectory_clustering"
        and sealed_trajectory_suite_coordinates(planning_contract_context) is not None
        and len(context.cohort.id_columns) == 1
        and (not outcome or _binary_outcome_levels(context, outcome) is not None)
    ):
        # Longitudinal trajectory clustering is templated only when the host
        # has sealed the fixed-window trajectory suite for this run; the
        # sealed authority, not the context's exposure, is the design proof.
        # Discovery needs no outcome: a binary outcome the study has is only
        # described by frozen class.
        return FIXED_WINDOW_TRAJECTORY_FAMILY_ID
    if (
        headline == "trajectory_clustering"
        and not (outcome and exposure)
        and len(context.cohort.id_columns) == 1
        and not trajectory_context_is_bound(context)
        and not longitudinal_trajectory_requested(context)
        and (not outcome or _binary_outcome_levels(context, outcome) is not None)
        and (not exposure or _exposure_kind(context, exposure) == "categorical")
    ):
        # Cross-sectional phenotypes are discovered from their features, so a
        # study without an outcome, or without a population-defining flag,
        # is templated too; a binary outcome is only described by cluster.
        return PHENOTYPING_FAMILY_ID
    if not outcome or context.variable(outcome) is None:
        return None
    if _binary_outcome_levels(context, outcome) is None:
        return None
    if len(context.cohort.id_columns) != 1:
        return None
    if headline == "survival":
        # Survival is templated on a landmark survival suite: the sealed
        # suite when the host has sealed it for this run, otherwise the suite
        # the host could seal, as a proposal whose roster the Planner selects.
        # A binary exposure's suite contrasts its two statuses; a continuous
        # exposure's models it per unit.  The Planner never composes a Cox
        # contract itself.
        sealed = sealed_survival_suite_coordinates(planning_contract_context)
        continuous = sealed_continuous_survival_suite_coordinates(planning_contract_context)
        if sealed is not None and continuous is not None:
            return None
        if continuous is not None:
            if (
                continuous.exposure_column != exposure
                or continuous.event_column != outcome
                or any(context.variable(name) is None for name in continuous.source_columns)
            ):
                return None
            return LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID
        if sealed is None:
            if proposed_survival_suite_coordinates(
                context, planning_contract_context=planning_contract_context
            ) is not None:
                return LANDMARK_SURVIVAL_FAMILY_ID
            if proposed_continuous_survival_suite_coordinates(
                context, planning_contract_context=planning_contract_context
            ) is not None:
                return LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID
            return None
        if (
            sealed.exposure_status_column != exposure
            or sealed.event_column != outcome
            or any(context.variable(name) is None for name in sealed.source_columns)
        ):
            return None
        return LANDMARK_SURVIVAL_FAMILY_ID
    if headline == "prediction_model":
        # A static binary prediction model has predictors and an outcome but
        # no primary exposure; longitudinal designs are not templated.
        return PREDICTION_FAMILY_ID if not trajectory_context_is_bound(context) else None
    if not exposure or context.variable(exposure) is None:
        return None
    if headline == "association_study":
        from ..association_scope import baseline_association_context

        if baseline_association_context(context):
            return BASELINE_ASSOCIATION_FAMILY_ID
    kind = _exposure_kind(context, exposure)
    if kind is None:
        return None
    if headline == "association_study":
        if primary_landmark_hours(context) is None or _landmark_timing_spec(context) is None:
            return None
        return LANDMARK_CATEGORICAL_FAMILY_ID if kind == "categorical" else LANDMARK_SPLINE_FAMILY_ID
    if headline == "descriptive_epidemiology" and kind == "categorical":
        return DESCRIPTIVE_FAMILY_ID
    if (
        headline == "trajectory_clustering"
        and kind == "categorical"
        and not trajectory_context_is_bound(context)
        and not longitudinal_trajectory_requested(context)
    ):
        # Cross-sectional phenotyping: one feature vector per row inside the
        # sealed observation window. A bound fixed-window trajectory, or a
        # question that asks for trajectories before any design is compiled,
        # is longitudinal and not templated here.
        return PHENOTYPING_FAMILY_ID
    return None


def _measured_missing_shares(context: ResearchContext) -> dict[str, float]:
    """Each variable's measured missing share; absent when nothing was measured."""

    shares: dict[str, float] = {}
    for variable in context.variables:
        missingness = variable.missingness
        if missingness is not None and missingness.n_total > 0:
            shares[variable.name] = round(float(missingness.fraction_missing), 4)
    return shares


def _candidates(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    adjustment: AdjustmentSetAuthority,
    design_columns: frozenset[str] = frozenset(),
    reference_hours: float | None = None,
) -> list[AdjustmentCandidate]:
    """Project the candidate roster from the host model-term authority.

    ``design_columns`` are coordinates the family already uses for another
    purpose (alternate exposure definitions, landmark timing, the first-stay
    flag, secondary outcomes); they are never offered as covariates.
    ``reference_hours`` is the time zero of a host-proposed design that the
    study has not declared yet (see ``host_proven_temporal_roles``).
    """

    authority = adjusted_model_term_planning_authority(
        context,
        [name for name in variable_roster if name not in design_columns],
        reference_hours=reference_hours,
    )
    shares = _measured_missing_shares(context)
    candidates: list[AdjustmentCandidate] = []
    if adjustment.selection == "exact":
        roles = dict(adjustment.operational_temporal_roles)
        eligible = {row["name"]: row for row in authority["eligible_covariates"]}
        for name in adjustment.operational_covariates:
            row = eligible.get(name)
            codings = list(row["allowed_codings"]) if row else ["continuous"]
            candidates.append(
                AdjustmentCandidate(
                    name=name,
                    semantic_role=str(row["semantic_role"]) if row else "other",
                    host_temporal_role=(
                        roles.get(name)
                        if roles.get(name) in {"baseline_static", "at_or_before_time_zero"}
                        else None
                    ),
                    allowed_codings=codings,
                    closed_domain_size=row.get("closed_domain_size") if row else None,
                    selectable=True,
                    boundary=("exact bound roster; origin and rule are recorded in exact_rationales; "
                              "changing it requires a reviewed study revision"),
                    missing_share=shares.get(name),
                )
            )
        return candidates
    for row in authority["eligible_covariates"]:
        temporal = row.get("host_temporal_role")
        candidates.append(
            AdjustmentCandidate(
                name=str(row["name"]),
                semantic_role=str(row["semantic_role"]),
                host_temporal_role=temporal,
                allowed_codings=list(row["allowed_codings"]),
                closed_domain_size=row.get("closed_domain_size"),
                selectable=True,
                boundary=(
                    "owner-declared baseline demographic"
                    if temporal == "baseline_static"
                    else "window-derived measurement bound at or before the landmark"
                ),
                missing_share=shares.get(str(row["name"])),
            )
        )
    variables = {item.name: item for item in context.variables}
    for row in authority["excluded_covariates"]:
        name = str(row["name"])
        variable = variables.get(name)
        if variable is None:
            continue
        candidates.append(
            AdjustmentCandidate(
                name=name,
                semantic_role=str(getattr(variable.role, "value", variable.role) or ""),
                host_temporal_role=None,
                allowed_codings=["continuous"],
                closed_domain_size=None,
                selectable=False,
                boundary=(
                    "pre-time-zero availability is not provable by the host; "
                    f"reason={row['reason']}; enters a model only through an exact "
                    "user-reviewed roster"
                ),
            )
        )
    return candidates


def _baseline_candidates(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    design_columns: frozenset[str],
) -> list[AdjustmentCandidate]:
    """Offer baseline-description variables the host can place in the window.

    A descriptive baseline table has no adjustment role, but "baseline" is still
    a timing claim: only owner-declared demographics and variables whose
    materialization window closes inside the sealed observation window are
    offered. Everything else stays out of Table 1 and in the measurement audit.
    """

    reference = host_outer_feature_window_end_hours(context)
    roles = host_window_bound_roles(
        context, reference_hours=reference, dynamic_roles=_BASELINE_DESCRIPTION_ROLES
    )
    variables = {item.name: item for item in context.variables}
    candidates: list[AdjustmentCandidate] = []
    for name in variable_roster:
        variable = variables.get(name)
        if variable is None or name in design_columns:
            continue
        role = str(getattr(variable.role, "value", variable.role) or "")
        if role in {"id", "time", "meta", "index", "outcome"}:
            continue
        temporal = roles.get(name)
        levels = _levels(context, name)
        if temporal is None:
            candidates.append(
                AdjustmentCandidate(
                    name=name,
                    semantic_role=role,
                    host_temporal_role=None,
                    allowed_codings=["continuous"],
                    closed_domain_size=None,
                    selectable=False,
                    boundary=(
                        "measurement timing inside the sealed observation window is not "
                        "provable by the host; described in the measurement audit only"
                    ),
                )
            )
            continue
        closed = len(levels) if len(levels) >= 2 else None
        candidates.append(
            AdjustmentCandidate(
                name=name,
                semantic_role=role,
                host_temporal_role=temporal,
                allowed_codings=(
                    ["binary"] if closed == 2 else ["categorical"] if closed else ["continuous"]
                ),
                closed_domain_size=closed,
                selectable=True,
                boundary=(
                    "owner-declared baseline demographic"
                    if temporal == "baseline_static"
                    else "window-bound measurement closed inside the sealed observation window"
                ),
            )
        )
    return candidates


def build_family_spec_request(
    context: ResearchContext,
    *,
    analysis_types: Sequence[str],
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str] = (),
    comparison_literature_keys: Sequence[str] = (),
    comparator_titles: Mapping[str, str] | None = None,
    required_primary_cohort_selection_mode: str | None = None,
    planning_contract_context: str = "",
    literature_design_cards: Sequence[LiteratureDesignEvidenceCard] = (),
    cohort_concept_ids: Sequence[str] = (),
) -> FamilySpecRequest:
    """Seal the host authority for one family attempt, before any Planner call.

    ``cohort_concept_ids`` are the run's cohort concepts, the roster the
    progressive transport offers; without them no population is offered.
    """

    if "trajectory_clustering" in analysis_types:
        from ..trajectory_design_support import unsupported_trajectory_design
        refusal = unsupported_trajectory_design(
            context.research_question, getattr(context.user_preferences, "preferred_methods", "") or "",
        )
        if refusal:
            raise FamilySpecError("trajectory_design_unsupported", refusal)
    request = _family_spec_request(
        context,
        analysis_types=analysis_types,
        variable_roster=variable_roster,
        allowed_literature_citation_keys=allowed_literature_citation_keys,
        direct_comparator_literature_keys=direct_comparator_literature_keys,
        comparison_literature_keys=comparison_literature_keys,
        comparator_titles=comparator_titles,
        required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        planning_contract_context=planning_contract_context,
    )
    if request.sealed_suite is not None or request.sealed_continuous_suite is not None:
        from ...reporting.manuscript_labels import sealed_source_reader_labels

        # The reviewed suite owns these inputs. Optional retrieval may omit a
        # source column, but the sealed request must still offer its label key.
        required = request.required_reader_label_keys
        request = request.model_copy(update={
            "variable_roster": list(dict.fromkeys([*request.variable_roster, *required])),
            "reader_label_defaults": sealed_source_reader_labels(context, set(required)),
        })
    request = _bind_accepted_feature_groups(context, request)
    request = _bind_accepted_baseline_rows(context, request)
    request = _bind_literature_design_cards(request, literature_design_cards)
    request = _bind_population_authority(
        context,
        request,
        cohort_concept_ids=cohort_concept_ids,
        required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
    )
    request = _bind_question_named_concepts(context, request)
    _refuse_unfilterable_cohort(request)
    _refuse_eligibility_after_time_zero(request)
    tier = tier_from_planning_contract(planning_contract_context)
    return request.model_copy(update={
        "execution_tier": tier,
        "requires_visualization": tier == "first_result" and requires_visualization_step(context),
    })


#: The study's own cohort wording the Planner reads as a population source.
#: The cohort ``review`` is the conversation's note, never a source.
_STUDY_COHORT_WORDING_KEYS = ("label", *STUDY_WORDING_COHORT_FIELDS)
_STUDY_COHORT_WORDING_MAX = 1200


def _study_cohort_wording(context: ResearchContext) -> dict[str, str]:
    """The study's cohort in its own words, each at most 1,200 characters."""

    cohort = _typed_cohort_constraints(context)
    wording: dict[str, str] = {}
    for key in _STUDY_COHORT_WORDING_KEYS:
        value = cohort.get(key)
        if isinstance(value, str) and value.strip():
            wording[key] = " ".join(value.split())[:_STUDY_COHORT_WORDING_MAX]
    return wording


def _bind_population_authority(
    context: ResearchContext,
    request: FamilySpecRequest,
    *,
    cohort_concept_ids: Sequence[str],
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Offer the cohort concepts a population the study states may read.

    The template applies only the typed cohort bounds.  A population the
    question or the study's own cohort wording states beyond them is applied
    only by predicates the Planner writes, so the request offers the run's
    cohort concepts and that wording.  Nothing is offered when the caller
    binds every input row (that cohort is the population), when the family's
    cohort is its sealed suite's, or when the family decides nothing by a time
    zero.

    A grouping-resolved all-input population still offers concepts so a model
    can restate an older restriction; the host removes only its absorbed part.

    With them come the criteria the source export is known to have applied
    and whether its selection is recorded (``export_applied_selection``): a
    restriction already applied is not the Planner's to restate, and one
    that nothing records is not applied.
    """

    # A row identifier states no population (``cohort_identity_columns``).
    identity = cohort_identity_columns(context)
    concepts = list(
        dict.fromkeys(
            str(value).strip()
            for value in cohort_concept_ids
            if str(value or "").strip() and str(value).strip() not in identity
        )
    )
    if (
        not concepts
        or (required_primary_cohort_selection_mode == "all_input_rows"
            and not population_grouping_resolution(context).absorbed_fields)
        or request.family_id not in POPULATION_FAMILY_IDS
        or request.sealed_survival_suite is not None
        or request.cohort_time_zero_hours is None
    ):
        return request
    try:
        selection = export_applied_selection(context)
    except ConceptCohortWindowError as exc:
        raise FamilySpecError(
            "family_spec_concept_cohort_window_invalid", str(exc), path="cohort",
        ) from exc
    known = selection.known_applied
    return FamilySpecRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "population_concepts": concepts,
            "study_cohort_wording": _study_cohort_wording(context),
            "source_applied_inclusion": list(known.inclusion),
            "source_applied_exclusion": list(known.exclusion),
            "source_selection_recorded": selection.recorded,
        }
    )


def _bind_question_named_concepts(
    context: ResearchContext, request: FamilySpecRequest
) -> FamilySpecRequest:
    """Seal the concepts the question names, as the roster columns each can denote.

    The Web reader's reading (``question_requirements.named_question_concepts``)
    widened by the concept dictionary's relatives: the spec's question
    requirements must account for each one that is not the sealed exposure or
    outcome.  A run the Web did not launch names none.
    """

    try:
        stated = named_question_concepts(context)
    except QuestionRequirementsError as exc:
        raise FamilySpecError(
            exc.reason_code, str(exc), path="question_named_concepts"
        ) from exc
    named = bind_named_question_concepts(
        stated,
        roster=request.variable_roster,
        relatives=concept_relatives(context),
    )
    if not named:
        return request
    return FamilySpecRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "question_named_concepts": [item.model_dump(mode="json") for item in named],
        }
    )


def _bind_literature_design_cards(
    request: FamilySpecRequest, cards: Sequence[LiteratureDesignEvidenceCard]
) -> FamilySpecRequest:
    """Seal the reviewed design cards the selected design must resolve.

    Final plan acceptance requires, whenever reviewed cards are supplied, one
    decision per design dimension citing an included comparison source whose
    card states that dimension.  The spec is the only Planner output on this
    path, so the cards' facts travel in the request.  Cards that cannot
    support every dimension fail here, before a Provider call.
    """

    if not cards:
        return request
    authorized = set(request.comparison_literature_keys) & set(
        request.allowed_literature_citation_keys
    )
    bound = [card for card in cards if card.citation_key in authorized]
    if len({card.citation_key for card in bound}) != len(bound):
        raise FamilySpecError(
            "family_spec_literature_design_card_duplicate",
            "reviewed design cards must have unique citation keys",
            path="literature_design_cards",
        )
    covered = {item.dimension for card in bound for item in card.evidence}
    missing = [item for item in LITERATURE_DESIGN_DIMENSIONS if item not in covered]
    if missing:
        raise FamilySpecError(
            "family_spec_literature_design_dimensions_unsupported",
            "the included comparison sources' reviewed cards state no fact for: "
            + ", ".join(missing),
            path="literature_design_cards",
        )
    return FamilySpecRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "literature_design_cards": [card.model_dump(mode="json") for card in bound],
        }
    )


def _bind_accepted_feature_groups(
    context: ResearchContext, request: FamilySpecRequest
) -> FamilySpecRequest:
    """Keep the reviewed candidate's primary inputs as the fit's features.

    After data preparation each accepted input is a family of value columns.
    The Planner chooses which of them represents the input, not whether the
    input stays; an accepted input with no selectable column, or more accepted
    inputs than the design holds, is a host contradiction refused before any
    Provider call.
    """

    if request.family_id not in {PHENOTYPING_FAMILY_ID, PREDICTION_FAMILY_ID}:
        return request
    accepted = analysis_input_value_columns(context)
    if not accepted:
        return request
    selectable = {item.name for item in request.feature_candidates if item.selectable}
    groups = [
        AcceptedFeatureGroup(
            concept=concept, columns=[name for name in columns if name in selectable]
        )
        for concept, columns in accepted.items()
        if any(name in selectable for name in columns)
    ]
    unavailable = [
        concept
        for concept, columns in accepted.items()
        if not any(name in selectable for name in columns)
    ]
    if unavailable:
        raise FamilySpecError(
            "family_spec_accepted_input_not_selectable",
            "accepted primary inputs have no selectable fit feature in the prepared data: "
            + ", ".join(unavailable),
            path="feature_candidates",
        )
    if len(groups) > MAX_FIT_FEATURES:
        raise FamilySpecError(
            "family_spec_accepted_inputs_exceed_design",
            f"{len(groups)} accepted primary inputs exceed the {MAX_FIT_FEATURES} fit "
            "features a design names",
            path="feature_candidates",
        )
    return FamilySpecRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "accepted_feature_groups": [group.model_dump(mode="json") for group in groups],
        }
    )


def _bind_accepted_baseline_rows(
    context: ResearchContext, request: FamilySpecRequest
) -> FamilySpecRequest:
    """Keep an accepted baseline roster in the template's own Table 1.

    A plan change after review retains the reviewed candidate's Table 1 rows
    (``accepted_baseline_requirements``); a family template that described
    only its model roster lost the other rows and failed the outline's
    baseline gate after the Provider call.  Each row binds the prepared value
    columns the owner accepts for it, named column first, with the summary its
    closed domain implies.  A roster grouped by another column, or a row with
    no prepared column, is a host contradiction refused before any Provider
    call.  A sealed suite keeps a roster only through its own Table 1 (see
    ``_require_sealed_table_one``); the outline's baseline gate would refuse
    any other roster only after the Provider call.  Any other family without
    a Table 1 is left to the existing gates.
    """

    projection = baseline_requirement_projection(context)
    if projection["status"] != "bound":
        return request
    if request.family_id in SEALED_SUITE_FAMILY_IDS and any(
        table["variables"] for table in projection["tables"]
    ):
        try:
            _require_sealed_table_one(request, projection)
        except FamilySpecError as exc:
            if exc.reason_code == "family_spec_accepted_baseline_unsatisfiable" and (
                request.sealed_trajectory is not None
                or request.sealed_feasibility is not None
                or request.sealed_survival_suite is not None
            ):
                conflict = "no_table" if request.sealed_survival_suite is None else "outside_table"
                raise AcceptedBaselineSuiteConflict(context, conflict, exc) from exc
            raise
        return request
    group_column = table_one_group_column(request)
    if group_column is None:
        return request
    rows: dict[str, AcceptedBaselineRow] = {}
    for table in projection["tables"]:
        group = table["group_by"]
        if group["required"] is not None and group_column not in group["available_columns"]:
            raise FamilySpecError(
                "family_spec_accepted_baseline_grouping_unsupported",
                f"the accepted baseline roster is grouped by {group['required']!r}; "
                f"this family's Table 1 is grouped by {group_column!r}",
                path="accepted_baseline_rows",
            )
        for row in table["variables"]:
            available = list(row["available_columns"])
            if not available:
                raise FamilySpecError(
                    "family_spec_accepted_baseline_row_unavailable",
                    f"accepted baseline row {row['required']!r} has no prepared value column",
                    path="accepted_baseline_rows",
                )
            if row["required"] in available:
                available.remove(row["required"])
                available.insert(0, row["required"])
            closed = len(_levels(context, available[0])) >= 2
            rows.setdefault(
                row["required"],
                AcceptedBaselineRow(
                    required=row["required"],
                    columns=available,
                    summary="count_percent" if closed else "both",
                ),
            )
    if not rows:
        return request
    return FamilySpecRequest.model_validate(
        {
            **request.model_dump(mode="json"),
            "accepted_baseline_rows": [row.model_dump(mode="json") for row in rows.values()],
        }
    )


class AcceptedBaselineSuiteConflict(FamilySpecError):
    """An inherited roster needs a researcher choice before fresh planning."""

    def __init__(self, context: ResearchContext, conflict: str, error: FamilySpecError) -> None:
        roster = context_baseline_requirements(context)
        assert roster is not None
        self.roster_sha256 = canonical_sha256(roster.model_dump(mode="json"))
        self.conflict = conflict
        super().__init__(
            error.reason_code, str(error).removeprefix(f"{error.reason_code}: "), path=error.path,
        )


def _require_sealed_table_one(request: FamilySpecRequest, projection: Mapping[str, Any]) -> None:
    """Refuse an accepted roster a sealed suite's own Table 1 does not describe.

    The signed landmark survival suite describes its sealed adjustment columns
    by exposure status, in the template's baseline step and again on the
    landmark risk set.  A reviewed candidate's roster therefore survives the
    replan when it is grouped by that exposure and every row binds one of
    those columns. An incompatible inherited roster needs a review decision
    before planning can proceed on the signed suite.
    """

    sealed = request.sealed_survival_suite
    if sealed is None:
        raise FamilySpecError(
            "family_spec_accepted_baseline_unsatisfiable",
            "the accepted baseline roster cannot be kept: this family's sealed "
            "suite replaces the plan's steps when the plan is bound and has no "
            "Table 1",
            path="accepted_baseline_rows",
        )
    # A continuous exposure's suite groups its Table 1 by exposure tertile,
    # which no prepared column holds.
    group_column = getattr(sealed, "exposure_status_column", None)
    described = set(sealed.adjustment_columns)
    lost: list[str] = []
    for table in projection["tables"]:
        group = table["group_by"]
        if group["required"] is not None and (
            group_column is None or group_column not in group["available_columns"]
        ):
            raise FamilySpecError(
                "family_spec_accepted_baseline_grouping_unsupported",
                f"the accepted baseline roster is grouped by {group['required']!r}; "
                "the sealed suite's Table 1 is grouped by "
                + (repr(group_column) if group_column is not None else "exposure tertile"),
                path="accepted_baseline_rows",
            )
        lost.extend(
            row["required"]
            for row in table["variables"]
            if not described.intersection(row["available_columns"])
        )
    if lost:
        raise FamilySpecError(
            "family_spec_accepted_baseline_unsatisfiable",
            "the accepted baseline roster cannot be kept: the sealed suite's Table 1 "
            f"describes only its adjustment columns {sorted(described)!r}, not "
            + ", ".join(repr(name) for name in dict.fromkeys(lost)),
            path="accepted_baseline_rows",
        )


#: Families whose template filters its cohort only by the typed bounds and the
#: population its Planner states; the phenotyping template may also filter by
#: its membership flag, which its spec decides.
_BOUND_OR_STATED_FAMILY_IDS = POPULATION_FAMILY_IDS - {PHENOTYPING_FAMILY_ID}


def _refuse_unfilterable_cohort(request: FamilySpecRequest) -> None:
    """A caller-bound filtered cohort needs something to filter it by.

    A reviewed candidate may have filtered its cohort by a population its
    Planner stated, so the next pass is bound to a predicate-filtered cohort
    with no typed bound.  The population the Planner states then filters it,
    over the offered concepts.  Without typed bounds or offered concepts the
    plan would keep every row against the caller's contract, so the host
    refuses before any Provider call.
    """

    if (
        request.family_id in _BOUND_OR_STATED_FAMILY_IDS
        and request.sealed_survival_suite is None
        and request.cohort_selection_mode == "predicate_filtered"
        and all(value is None for value in request.typed_cohort_bounds)
        and not request.population_concepts
    ):
        raise FamilySpecError(
            "family_spec_cohort_predicate_unavailable",
            "a predicate-filtered primary cohort needs a typed age bound or minimum ICU "
            "stay in data_constraints.cohort, or cohort concepts over which the Planner "
            "states the study's population; prose criteria are not authority",
            path="cohort",
        )


def _refuse_eligibility_after_time_zero(request: FamilySpecRequest) -> None:
    """Cohort eligibility must be decided by the plan's time zero.

    The rule is ``planning.cohort_eligibility``'s, which the scientific review
    also applies to a plan from any planner.  The host refuses the request's
    first such selection instead of fitting a plan on that population.
    """

    window_end = request.concept_cohort_window_end_hours
    concept = (
        ConceptCohortWindow(
            definition=request.concept_cohort_definition, window_end_hours=window_end
        )
        if window_end is not None
        else None
    )
    for found in eligibility_after_time_zero(
        time_zero_hours=request.cohort_time_zero_hours,
        minimum_icu_hours=request.minimum_icu_hours,
        concept_population=concept,
    ):
        raise FamilySpecError(
            "family_spec_cohort_eligibility_after_time_zero", found.message(), path="cohort"
        )


def _family_spec_request(
    context: ResearchContext,
    *,
    analysis_types: Sequence[str],
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
    planning_contract_context: str,
) -> FamilySpecRequest:
    family_id = family_template_id_for_context(
        context,
        analysis_types=analysis_types,
        planning_contract_context=planning_contract_context,
    )
    if family_id is None:
        raise FamilySpecError(
            "family_spec_template_unavailable",
            "the sealed context does not fit a host-templated family",
            path="family_id",
        )
    if family_id == BASELINE_ASSOCIATION_FAMILY_ID:
        return _build_baseline_request(
            context,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == SOURCE_FEASIBILITY_FAMILY_ID:
        sealed_feasibility = sealed_feasibility_coordinates(planning_contract_context)
        assert sealed_feasibility is not None
        return _build_feasibility_request(
            context,
            sealed=sealed_feasibility,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == FIXED_WINDOW_TRAJECTORY_FAMILY_ID:
        sealed_trajectory = sealed_trajectory_suite_coordinates(planning_contract_context)
        assert sealed_trajectory is not None
        return _build_trajectory_request(
            context,
            sealed=sealed_trajectory,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == LANDMARK_SURVIVAL_FAMILY_ID:
        sealed = sealed_survival_suite_coordinates(planning_contract_context)
        if sealed is None:
            proposed = proposed_survival_suite_coordinates(
                context, planning_contract_context=planning_contract_context
            )
            assert proposed is not None
            return _build_survival_proposal_request(
                context,
                proposed=proposed,
                variable_roster=variable_roster,
                allowed_literature_citation_keys=allowed_literature_citation_keys,
                direct_comparator_literature_keys=direct_comparator_literature_keys,
                comparison_literature_keys=comparison_literature_keys,
                comparator_titles=comparator_titles,
                required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
            )
        return _build_survival_request(
            context,
            sealed=sealed,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID:
        suite = sealed_continuous_survival_suite_coordinates(planning_contract_context)
        proposed = suite is None
        if proposed:
            suite = proposed_continuous_survival_suite_coordinates(
                context, planning_contract_context=planning_contract_context
            )
        assert suite is not None
        return _build_continuous_survival_request(
            context,
            suite=suite,
            proposed=proposed,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == PREDICTION_FAMILY_ID:
        return _build_prediction_request(
            context,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == PHENOTYPING_FAMILY_ID:
        return _build_phenotyping_request(
            context,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    if family_id == DESCRIPTIVE_FAMILY_ID:
        return _build_descriptive_request(
            context,
            variable_roster=variable_roster,
            allowed_literature_citation_keys=allowed_literature_citation_keys,
            direct_comparator_literature_keys=direct_comparator_literature_keys,
            comparison_literature_keys=comparison_literature_keys,
            comparator_titles=comparator_titles,
            required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
        )
    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    optional_roster = set(_structurally_available_roster(context, roster))
    exposure_kind: ExposureKind = (
        "categorical" if family_id == LANDMARK_CATEGORICAL_FAMILY_ID else "continuous"
    )
    exposure_levels = _levels(context, exposure) if exposure_kind == "categorical" else []
    companions = (
        [name for name in exposure_companion_columns(context, exposure) if name in roster]
        if exposure_kind == "continuous"
        else []
    )
    outcome_levels = _levels(context, outcome)
    timing = _landmark_timing_spec(context)
    assert timing is not None  # guaranteed by family_template_id_for_context
    landmark = primary_landmark_hours(context)
    assert landmark is not None
    preferences = context.user_preferences
    specs = list(preferences.sensitivity_specs) if preferences is not None else []
    adjustment = _association_adjustment(context, roster)
    for column in (timing.event_time_variable, timing.observation_duration_variable):
        if column not in variables:
            raise FamilySpecError(
                "family_spec_landmark_column_unavailable",
                f"landmark timing column {column!r} is absent from the sealed context",
                path="landmark_spec",
            )
    alternates = [
        SensitivityAxisBinding(
            spec_id=spec.spec_id,
            axis=str(spec.axis),
            strategy=str(spec.strategy),
            execution_variables=list(spec.execution_variables),
        )
        for spec in specs
        if exposure_kind == "categorical"
        and str(spec.axis) == "exposure_definition"
        and str(spec.strategy) == "alternate_exposure"
        and len(spec.execution_variables) == 1
        and spec.execution_variables[0] in variables
    ]
    first_stay = next(
        (
            SensitivityAxisBinding(
                spec_id=spec.spec_id,
                axis=str(spec.axis),
                strategy=str(spec.strategy),
                execution_variables=list(spec.execution_variables),
            )
            for spec in specs
            if str(spec.axis) == "repeated_stays"
            and str(spec.strategy) == "first_stay"
            and len(spec.execution_variables) == 1
            and spec.execution_variables[0] in variables
        ),
        None,
    )
    complete_case_spec_id = next(
        (
            spec.spec_id
            for spec in specs
            if str(spec.axis) == "missing_data" and str(spec.strategy) == "complete_case"
        ),
        None,
    )
    operationalizations = dict(adjustment.operationalizations)
    functional_form_spec_ids = {
        operationalizations.get(spec.execution_variables[0], spec.execution_variables[0]): spec.spec_id
        for spec in specs
        if str(spec.axis) == "functional_form"
        and str(spec.strategy) == "restricted_cubic_spline"
        and len(spec.execution_variables) == 1
        # The exposure's own spline is the signed primary estimator, not a
        # covariate functional-form check.
        and operationalizations.get(spec.execution_variables[0], spec.execution_variables[0]) != exposure
    }
    ordinal = resolve_ordinal_multi_outcome_contract(context)
    secondary = ordinal.continuous_outcome if ordinal is not None else None
    if secondary is None:
        requested_continuous = [
            name for name in context.cohort.requested_outcome_columns or ()
            if name != outcome and name in variables and not _levels(context, name)
            and str(variables[name].dtype).lower().startswith(("float", "int", "uint"))
        ]
        # The template already describes one secondary continuous endpoint.
        # Multiple endpoints need the general planner rather than an arbitrary
        # choice of which user requirement to keep.
        if len(requested_continuous) == 1:
            secondary = requested_continuous[0]
    dependence = context_dependence_authority(context)
    used = {
        exposure,
        outcome,
        timing.event_time_variable,
        timing.observation_duration_variable,
        *(item.execution_variables[0] for item in alternates),
        *(first_stay.execution_variables if first_stay else ()),
        *([secondary] if secondary else []),
        *adjustment.operational_covariates,
        *context.cohort.outcome_columns,
        *companions,
    }
    candidates = _candidates(
        context,
        variable_roster=[name for name in roster if name in optional_roster],
        adjustment=adjustment,
        design_columns=frozenset(used) - set(adjustment.operational_covariates),
    )
    selectable_names = {item.name for item in candidates if item.selectable}
    # Unassigned ``other``-role columns are measurement context for the audit
    # step.  A column the host cannot time stays audit context even though it
    # is also listed as an unselectable candidate: the audit describes it, and
    # only an exact user roster can model it.
    measurement_audit_columns = [
        name
        for name in roster
        if name not in used
        and name not in selectable_names
        and name in variables
        and name in optional_roster
        and str(getattr(variables[name].role, "value", variables[name].role)) == "other"
    ]
    # Every variable the template can place in the selected design's
    # ``required_variables`` needs a Planner-authored reader label; the
    # identity column is rendered as a coordinate, not a label.
    required_label_keys = [
        name
        for name in dict.fromkeys(
            [
                exposure,
                outcome,
                timing.event_time_variable,
                timing.observation_duration_variable,
                *([secondary] if secondary else []),
                *(item.execution_variables[0] for item in alternates),
                *(first_stay.execution_variables if first_stay else ()),
                *measurement_audit_columns,
                *(item.name for item in candidates if item.selectable),
            ]
        )
        if name in variables and name != context.cohort.id_columns[0]
    ]
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    reference_index, contrast_index = _stated_contrast(
        context,
        exposure,
        exposure_levels,
        reference=0,
        contrast=len(exposure_levels) - 1 if exposure_levels else 0,
    )
    occurrence = (
        _study_population_occurrence(context, exposure=exposure, outcome=outcome)
        if family_id == LANDMARK_CATEGORICAL_FAMILY_ID
        else None
    )
    # The template plans its ordered trend from this flag alone, so it holds
    # only where the compiler binds that step: an ordinal exposure whose
    # levels, 0/1 outcome and any secondary continuous outcome resolve through
    # the same ordered-trend binding the compiler reads.  An ordinal exposure
    # whose outcome levels are not a closed 0/1 domain keeps its plan without
    # a trend rather than stopping it.
    exposure_is_ordered = bool(
        exposure_kind == "categorical"
        and (
            variables[exposure].is_ordinal
            or str(getattr(variables[exposure].role, "value", variables[exposure].role)) == "ordinal_score"
        )
        and resolve_ordered_trend_binding(
            context, exposure=exposure, binary_outcome=outcome, continuous_outcome=secondary,
        ) is not None
    )
    return FamilySpecRequest(
        family_id=family_id,
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure=exposure,
        exposure_kind=exposure_kind,
        exposure_levels=exposure_levels,
        reference_level_index=reference_index,
        primary_contrast_level_index=contrast_index,
        exposure_is_ordered=exposure_is_ordered,
        exposure_companion_columns=companions,
        outcome=outcome,
        outcome_levels=outcome_levels,
        event_level_index=len(outcome_levels) - 1,
        landmark_hours=float(landmark),
        landmark_spec_id=timing.spec_id,
        event_time_column=timing.event_time_variable,
        observation_duration_column=timing.observation_duration_variable,
        observation_duration_unit=str(timing.observation_duration_unit or "hours"),
        secondary_continuous_outcome=secondary,
        adjustment_selection=adjustment.selection,
        exact_roster=list(adjustment.operational_covariates) if adjustment.selection == "exact" else [],
        exact_rationales=dict(adjustment.operational_rationales) if adjustment.selection == "exact" else {},
        exact_temporal_roles=dict(adjustment.operational_temporal_roles) if adjustment.selection == "exact" else {},
        adjustment_candidates=candidates,
        **_confounder_menu_fields(context, roster=roster, adjustment=adjustment),
        alternate_exposures=alternates,
        subgroup_columns=_association_subgroups(context, roster) if family_id == LANDMARK_CATEGORICAL_FAMILY_ID else [],
        first_stay=first_stay,
        complete_case_spec_id=complete_case_spec_id,
        functional_form_spec_ids=functional_form_spec_ids,
        measurement_audit_columns=measurement_audit_columns,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
        level_label_keys=(
            _binary_level_label_keys(context, exposure) if occurrence is not None else []
        ),
        study_population_occurrence=occurrence,
    )


def _study_population_occurrence(
    context: ResearchContext, *, exposure: str, outcome: str
) -> Optional[StudyPopulationOccurrence]:
    """Seal the exposure occurrence the question asks of the study population.

    The landmark analysis keeps only the stays alive and observed at the
    landmark, so it cannot answer how often an exposure ascertained after ICU
    admission occurs among all the stays the study selected.  Rows with a
    known missing exposure or outcome leave the denominator with their count
    reported; without known missing values any missing row stops the step.
    """

    cues = requested_exposure_occurrence_cues(context)
    if not cues:
        return None

    def known_missing(name: str) -> bool:
        descriptor = context.variable(name)
        missingness = getattr(descriptor, "missingness", None)
        return bool(getattr(missingness, "n_missing", 0))

    outcome_complete_case = known_missing(outcome)
    return StudyPopulationOccurrence(
        product_id=study_population_product_for(context.cohort.cohort_name),
        requested_cues=list(cues),
        denominator_policy=(
            "observed_outcome_rows" if outcome_complete_case else "all_declared_rows"
        ),
        missing_exposure_policy=(
            "exclude_from_denominator" if known_missing(exposure) else "fail_closed"
        ),
        missing_outcome_policy=(
            "exclude_from_denominator" if outcome_complete_case else "fail_closed"
        ),
    )


def _binary_level_label_keys(context: ResearchContext, exposure: str) -> list[str]:
    """Level label keys the foundation validator demands for a binary primary exposure."""

    variable = context.variable(exposure)
    domain = getattr(variable, "observed_domain", None) if variable is not None else None
    if not isinstance(domain, Mapping) or not domain.get("is_binary"):
        return []
    levels = _levels(context, exposure)
    if sorted(levels) != ["0", "1"]:
        return []
    return [f"{exposure}=0", f"{exposure}=1"]


def _association_adjustment(
    context: ResearchContext, roster: Sequence[str],
) -> AdjustmentSetAuthority:
    """Bind stated/exact rosters first, otherwise the declared family default.

    Resolve stated concepts using the adjustment owner. An unavailable or
    ambiguous reading stays a refusal; availability never expands a stated
    roster. A question receipt grants no measurement-time authority. The
    reading is a required subset (``adjustment_authority``), never a complete
    roster: a fixed study roster must hold every stated variable and keeps
    what else it fixed, such as a variable whose reading the conversation
    could not record.
    """
    from dataclasses import replace

    from ..adjustment_authority import (
        context_stated_adjustments, exposure_adjustment_columns,
        host_proven_temporal_roles, stated_adjustment_columns,
    )
    from ...authority.baseline_association_runtime import BaselineAssociationAuthorityError

    available = set(_structurally_available_roster(context, roster))
    adjustment = AdjustmentSetAuthority.from_context(context)
    if adjustment.rule and not set(adjustment.operational_covariates).issubset(available):
        raise FamilySpecError("family_spec_covariate_unavailable",
                              "Retrieval must retain the family default adjustment columns.", path="adjustment_set")
    forbidden = exposure_adjustment_columns(context)
    def require_distinct(columns):
        if forbidden.intersection(columns):
            raise BaselineAssociationAuthorityError(
                "The requested adjustment includes the exposure or a source used to form its groups.",
                reason_code="association_adjustment_exposure_conflict",
            )
    require_distinct(adjustment.operational_covariates)
    stated = context_stated_adjustments(context)
    columns = []
    for item in stated:
        matched = stated_adjustment_columns(context, item)
        require_distinct(matched)
        if item.source_status != "available" or len(matched) != 1 or matched[0] not in available:
            cause = ("name_unresolved" if item.concept is None else
                     "source_unavailable" if item.source_status != "available" else
                     "column_ambiguous" if len(matched) > 1 else "column_unavailable")
            raise FamilySpecError("family_spec_stated_adjustment_unavailable",
                                  f"The question asks to adjust for {item.variable!r}, but the extracted data has no single column for it.",
                                  path="adjustment_set", stated_variable=item.variable,
                                  cause_code=f"stated_adjustment_{cause}")
        columns.extend(matched)
    timed = host_proven_temporal_roles(context)
    if adjustment.selection != "exact":
        adjustment = replace(adjustment, selection="exact", covariates=tuple(dict.fromkeys(columns)),
                             temporal_roles=tuple((name, timed[name]) for name in dict.fromkeys(columns) if name in timed))
    else:
        omitted = next((item for item, column in zip(stated, columns)
                        if column not in adjustment.operational_covariates), None)
        if omitted is not None:
            raise FamilySpecError("family_spec_exact_roster_mismatch",
                                  f"The study's fixed adjustment variables leave out {omitted.variable!r}, "
                                  "which the question asks to adjust for.",
                                  path="adjustment_set", stated_variable=omitted.variable,
                                  cause_code="stated_adjustment_outside_exact_roster")
    if primary_landmark_hours(context) is not None:
        _require_landmark_adjustment_timing(context, adjustment)
    return adjustment


def _require_landmark_adjustment_timing(
    context: ResearchContext, adjustment: AdjustmentSetAuthority,
) -> None:
    """A stated covariate must already be known when the landmark model starts."""
    from ...research_context.materialization_window import context_column_windows
    from ..adjustment_authority import host_proven_temporal_roles
    from ..association_scope import post_baseline_exposure
    from ..progressive_contract import ProgressivePlanCompileError

    landmark = primary_landmark_hours(context)
    timed = host_proven_temporal_roles(context)
    windows = context_column_windows(context)
    for name in adjustment.operational_covariates:
        try:
            post_baseline_exposure(context, name)
        except ProgressivePlanCompileError as exc:
            raise FamilySpecError("family_spec_covariate_timing_unproven", str(exc),
                                  path="adjustment_set") from exc
        variable = context.variable(name)
        window = windows.get(name)
        role = timed.get(name)
        # An exact, user-reviewed static attribute remains authoritative when
        # no measurement window exists. An untimed lab/vital was refused above.
        if role is None and window is None:
            role = adjustment.operational_temporal_roles.get(name)
        known = role in {"baseline_static", "at_or_before_time_zero"}
        if window is not None and window.start_hours is not None:
            start_ok = (
                window.start_hours <= window.end_hours
                if adjustment.rule
                else 0 <= window.start_hours <= window.end_hours
            ) if window.end_hours is not None else False
            known = (window.anchor == "icu_admission" and landmark is not None
                     and window.end_hours is not None
                     and start_ok and window.end_hours <= landmark)
        elif window is not None and role == "baseline_static":
            known = False  # A conflicting/unknown measurement window is not static.
        if variable is None or not known:
            raise FamilySpecError("family_spec_covariate_timing_unproven",
                                  f"The adjustment variable {name!r} is not known by the landmark time.",
                                  path="adjustment_set")


def _association_subgroups(context, roster):
    """Only available, closed-level modifiers explicitly bound by the question."""
    from ..adjustment_authority import context_stated_variables

    subgroups = []
    relatives = concept_relatives(context)
    for item in context_stated_variables(context, "stated_subgroups"):
        matched = [name for name in roster if item.concept and name in relatives(item.concept)
                   and _levels(context, name)]
        if item.source_status != "available" or len(matched) != 1:
            raise FamilySpecError("family_spec_subgroup_unavailable",
                                  "A subgroup requires one bound closed-level variable.", path="subgroup_columns")
        subgroups.extend(matched)
    return list(dict.fromkeys(subgroups))


def _baseline_sensitivity_bindings(context, roster):
    """Copy executable coordinates, never invent a definition from a column name."""
    specs = context.user_preferences.sensitivity_specs if context.user_preferences else ()
    bindings = [SensitivityAxisBinding(spec_id=spec.spec_id, axis=spec.axis, strategy=spec.strategy,
                                       execution_variables=list(spec.execution_variables))
                for spec in specs if len(spec.execution_variables) == 1
                and set(spec.execution_variables) <= set(roster)]
    return dict(
        first_stay=next((item for item in bindings if item.strategy == "first_stay"), None),
        alternate_exposures=[item for item in bindings if item.strategy == "alternate_exposure"],
        functional_form_spec_ids={item.execution_variables[0]: item.spec_id for item in bindings
                                  if item.strategy == "restricted_cubic_spline"},
    )


def _confounder_menu_fields(
    context: ResearchContext,
    *,
    roster: Sequence[str],
    adjustment: AdjustmentSetAuthority,
) -> dict[str, Any]:
    """Attach the host-owned association confounder menu only when the default menu rule governs."""

    if not adjustment.rule:
        return {}
    from ..confounder_menu import build_association_confounder_menu

    menu = build_association_confounder_menu(context, variable_roster=roster)
    return {
        "confounder_menu": [
            ConfounderMenuItem(
                name=item.name,
                concept=item.concept,
                category=item.category,
                temporal_role=item.temporal_role,
                timing_basis=item.timing_basis,
                missing_share=item.missing_share,
            )
            for item in menu.candidates
        ],
        "confounder_menu_unavailable_categories": list(menu.unavailable_categories),
        "confounder_menu_max_covariates": menu.max_covariates,
    }


def _build_baseline_request(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    roster = list(dict.fromkeys(variable_roster))
    exposure, outcome = str(context.primary_exposure), str(context.target_outcome)
    adjustment = _association_adjustment(context, roster)
    subgroups = _association_subgroups(context, roster)
    candidates = _candidates(context, variable_roster=roster, adjustment=adjustment)
    levels = _levels(context, exposure)
    reference, contrast = _stated_contrast(context, exposure, levels, reference=0,
                                          contrast=max(0, len(levels) - 1))
    return FamilySpecRequest(
        family_id=BASELINE_ASSOCIATION_FAMILY_ID,
        research_question=context.research_question, cohort_name=context.cohort.cohort_name,
        **_typed_cohort_fields(context, required_primary_cohort_selection_mode),
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if context_dependence_authority(context) is not None else None,
        primary_exposure=exposure, exposure_kind="categorical" if levels else "continuous",
        exposure_levels=levels, reference_level_index=reference, primary_contrast_level_index=contrast,
        exposure_is_ordered=False, outcome=outcome, outcome_levels=_levels(context, outcome),
        event_level_index=1, adjustment_selection="exact",
        exact_roster=list(adjustment.operational_covariates),
        exact_rationales=adjustment.operational_rationales,
        exact_temporal_roles=adjustment.operational_temporal_roles,
        adjustment_candidates=candidates, subgroup_columns=subgroups,
        **_confounder_menu_fields(context, roster=roster, adjustment=adjustment),
        **_baseline_sensitivity_bindings(context, roster),
        required_reader_label_keys=list(dict.fromkeys([exposure, outcome, *adjustment.operational_covariates, *subgroups])),
        variable_roster=roster,
        allowed_literature_citation_keys=list(allowed_literature_citation_keys),
        direct_comparator_literature_keys=list(direct_comparator_literature_keys),
        comparison_literature_keys=list(comparison_literature_keys),
        comparator_titles=dict(comparator_titles or {}),
    )


def _build_descriptive_request(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the host authority for one descriptive exposure–outcome attempt."""

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    exposure_levels = _levels(context, exposure)
    outcome_levels = _levels(context, outcome)
    companions = [name for name in exposure_companion_columns(context, exposure) if name in roster]
    dependence = context_dependence_authority(context)
    design_columns = frozenset(
        {exposure, outcome, context.cohort.id_columns[0], *companions, *context.cohort.outcome_columns}
    )
    optional_roster = _structurally_available_roster(context, roster)
    candidates = _baseline_candidates(
        context, variable_roster=optional_roster, design_columns=design_columns
    )
    selectable_names = {item.name for item in candidates if item.selectable}
    measurement_audit_columns = [
        name
        for name in optional_roster
        if name not in design_columns
        and name not in selectable_names
        and name in variables
        and str(getattr(variables[name].role, "value", variables[name].role)) == "other"
    ]
    level_label_keys = _binary_level_label_keys(context, exposure)
    required_label_keys = [
        name
        for name in dict.fromkeys([exposure, outcome, *(item.name for item in candidates if item.selectable)])
        if name in variables and name != context.cohort.id_columns[0]
    ]
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    reference_index, contrast_index = _stated_contrast(
        context,
        exposure,
        exposure_levels,
        reference=0,
        contrast=len(exposure_levels) - 1,
    )
    missingness = distribution_missingness_facts(
        {name: variables[name] for name in (exposure, outcome)},
        provenance=context.cohort.provenance,
    )
    return FamilySpecRequest(
        family_id=DESCRIPTIVE_FAMILY_ID,
        analysis_type="descriptive_epidemiology",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure=exposure,
        exposure_kind="categorical",
        exposure_levels=exposure_levels,
        reference_level_index=reference_index,
        primary_contrast_level_index=contrast_index,
        exposure_is_ordered=bool(
            variables[exposure].is_ordinal
            or str(getattr(variables[exposure].role, "value", variables[exposure].role)) == "ordinal_score"
        ),
        exposure_companion_columns=[],
        outcome=outcome,
        outcome_levels=outcome_levels,
        event_level_index=len(outcome_levels) - 1,
        observation_window_hours=host_outer_feature_window_end_hours(context),
        level_label_keys=level_label_keys,
        counts_only=descriptive_counts_only_required(
            context, analysis_type="descriptive_epidemiology"
        ),
        adjustment_selection="planner_selectable",
        adjustment_candidates=candidates,
        measurement_audit_columns=measurement_audit_columns,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
        distribution_missing_policies=_distribution_missing_policies(
            context, exposure=exposure, outcome=outcome
        ),
        distribution_missingness={
            name: facts for name, facts in missingness.items() if facts.requires_exclusion
        },
        distribution_missingness_unobserved=(
            context.cohort.provenance.get("evidence_stage") == "metadata_only_planning"
            or context.cohort.provenance.get("patient_rows_read") is False
            or any(
                missingness[name].n_missing is None
                for name in (exposure, outcome)
            )
        ),
    )


def _distribution_missing_policies(
    context: ResearchContext, *, exposure: str, outcome: str
) -> Optional[DistributionMissingPolicies]:
    """Complete-case for known missingness or a declared grouping exclusion."""

    facts = distribution_missingness_facts(
        {name: context.variable(name) for name in (exposure, outcome)},
        provenance=context.cohort.provenance,
    )
    exposure_missing, outcome_missing = (
        facts[name].requires_exclusion for name in (exposure, outcome)
    )
    if not (exposure_missing or outcome_missing):
        return None
    return DistributionMissingPolicies(
        denominator_policy="observed_outcome_rows" if outcome_missing else "all_declared_rows",
        missing_exposure_policy="exclude_from_denominator" if exposure_missing else "fail_closed",
        missing_outcome_policy="exclude_from_denominator" if outcome_missing else "fail_closed",
    )


def _build_feasibility_request(
    context: ResearchContext,
    *,
    sealed: SealedFeasibilityCoordinates,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the host authority for one fail-closed source-feasibility attempt.

    The Planner supplies comparator applications only; there is no exposure,
    outcome, roster or label to decide because the reviewed protocol found
    the requested contrast non-identifiable from the current source.
    """

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    identity = context.cohort.id_columns[0]
    variables = {item.name for item in context.variables}
    # The audited source columns the cohort-accounting step reads and the
    # reviewer sees in the design: the declared exposure/outcome first, then
    # the remaining roster, never the identity column.
    audited_columns = [
        name
        for name in dict.fromkeys(
            [
                str(context.primary_exposure or "").strip(),
                str(context.target_outcome or "").strip(),
                *roster,
            ]
        )
        if name and name != identity and name in variables
    ][:3]
    dependence = context_dependence_authority(context)
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    return FamilySpecRequest(
        family_id=SOURCE_FEASIBILITY_FAMILY_ID,
        analysis_type="causal_inference",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure="",
        exposure_kind="none",
        exposure_levels=[],
        reference_level_index=0,
        primary_contrast_level_index=0,
        exposure_is_ordered=False,
        outcome="",
        outcome_levels=[],
        event_level_index=0,
        sealed_feasibility=sealed,
        adjustment_selection="planner_selectable",
        adjustment_candidates=[],
        measurement_audit_columns=audited_columns,
        required_reader_label_keys=audited_columns,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=list(dict.fromkeys([identity, *audited_columns, *roster])),
    )


def _build_trajectory_request(
    context: ResearchContext,
    *,
    sealed: SealedTrajectoryCoordinates,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the host authority for one fixed-window trajectory suite attempt.

    The Planner labels the sealed coordinate concepts and the outcome and
    writes comparator applications; it selects no feature, model, cluster
    count or threshold.
    """

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    outcome = str(context.target_outcome or "").strip()
    outcome_levels = _levels(context, outcome)
    dependence = context_dependence_authority(context)
    optional_roster = _structurally_available_roster(context, roster)
    design_columns = frozenset(
        {outcome, context.cohort.id_columns[0], *context.cohort.outcome_columns}
    )
    measurement_audit_columns = [
        name
        for name in optional_roster
        if name not in design_columns
        and name in variables
        and (
            name in sealed.coordinate_concepts
            or name in sealed.descriptive_only_concepts
        )
    ]
    if not set(sealed.coordinate_concepts).intersection(measurement_audit_columns):
        raise FamilySpecError(
            "family_spec_trajectory_roster_empty",
            "Include a usable column for at least one of the sealed trajectory coordinates "
            f"in the study inputs: {', '.join(sealed.coordinate_concepts)}.",
            path="sealed_trajectory.coordinate_concepts",
        )
    required_label_keys = [
        name
        for name in dict.fromkeys([outcome, *sealed.coordinate_concepts, *sealed.descriptive_only_concepts])
        if name in variables and name != context.cohort.id_columns[0]
    ]
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    return FamilySpecRequest(
        family_id=FIXED_WINDOW_TRAJECTORY_FAMILY_ID,
        analysis_type="trajectory_clustering",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure="",
        exposure_kind="none",
        exposure_levels=[],
        reference_level_index=0,
        primary_contrast_level_index=0,
        exposure_is_ordered=False,
        outcome=outcome,
        outcome_levels=outcome_levels,
        # A study without an outcome has no event level to name.
        event_level_index=max(len(outcome_levels) - 1, 0),
        observation_window_hours=float(sealed.window_hours[1]),
        sealed_trajectory=sealed,
        adjustment_selection="planner_selectable",
        adjustment_candidates=[],
        measurement_audit_columns=measurement_audit_columns,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
    )


def _build_survival_request(
    context: ResearchContext,
    *,
    sealed: SealedSuiteCoordinates,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the host authority for one landmark survival suite attempt.

    Every scientific coordinate is the sealed suite's; the Planner supplies
    reader labels for the exposure, endpoint and adjustment columns plus the
    comparator application sentences.  The exact roster is published as the
    suite's adjustment columns so the shared spec validator treats it as user
    authority that cannot be edited.
    """

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    exposure = sealed.exposure_status_column
    outcome = sealed.event_column
    exposure_levels = _levels(context, exposure)
    outcome_levels = _levels(context, outcome)
    if len(exposure_levels) != 2 or len(outcome_levels) != 2:
        raise FamilySpecError(
            "family_spec_survival_levels_unavailable",
            "the sealed survival suite needs a binary exposure status and a 0/1 event column",
            path="primary_exposure",
        )
    dependence = context_dependence_authority(context)
    rationales = {
        name: (
            "Sealed by the reviewed landmark survival suite as a prespecified "
            "baseline adjustment column."
        )
        for name in sealed.adjustment_columns
    }
    candidates = _sealed_adjustment_candidates(context, sealed.adjustment_columns)
    # Every sealed source column enters the reviewed design, so each needs a
    # reader label (the compiler refuses an unlabeled required variable).
    required_label_keys = [
        name
        for name in dict.fromkeys([exposure, outcome, *sealed.source_columns])
        if name in variables and name != context.cohort.id_columns[0]
    ]
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    return FamilySpecRequest(
        family_id=LANDMARK_SURVIVAL_FAMILY_ID,
        analysis_type="survival",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure=exposure,
        exposure_kind="categorical",
        exposure_levels=exposure_levels,
        reference_level_index=0,
        primary_contrast_level_index=1,
        exposure_is_ordered=False,
        exposure_companion_columns=[],
        outcome=outcome,
        outcome_levels=outcome_levels,
        event_level_index=1,
        level_label_keys=_binary_level_label_keys(context, exposure),
        sealed_suite=sealed,
        adjustment_selection="exact",
        exact_roster=list(sealed.adjustment_columns),
        exact_rationales=rationales,
        adjustment_candidates=candidates,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
    )


def _sealed_adjustment_candidates(
    context: ResearchContext, columns: Sequence[str]
) -> list[AdjustmentCandidate]:
    """A sealed suite's adjustment columns, shown to the Planner as not selectable."""

    variables = {item.name: item for item in context.variables}

    def coding(name: str) -> list[str]:
        level_count = len(_levels(context, name))
        if level_count == 2:
            return ["binary"]
        if level_count > 2:
            return ["categorical"]
        return ["continuous"]

    return [
        AdjustmentCandidate(
            name=name,
            semantic_role=str(getattr(variables[name].role, "value", variables[name].role)),
            host_temporal_role=None,
            allowed_codings=coding(name),
            closed_domain_size=len(_levels(context, name)) or None,
            selectable=False,
            boundary="sealed by the landmark survival suite; not Planner-selectable",
        )
        for name in columns
        if name in variables
    ]


def _build_survival_proposal_request(
    context: ResearchContext,
    *,
    proposed: SealedSuiteCoordinates,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the request for a landmark survival suite the host could seal.

    The suite's coordinates are the host's proposal; the Planner selects the
    adjustment roster from the host-timed candidates (or keeps the user's
    exact roster) and labels the columns.  The plan names the suite owner,
    which executes only after review compiles the design into the study
    configuration and the host seals it.
    """

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    exposure = proposed.exposure_status_column
    outcome = proposed.event_column
    adjustment = AdjustmentSetAuthority.from_context(context)
    optional_roster = set(_structurally_available_roster(context, roster))
    design_columns = {
        exposure,
        outcome,
        proposed.followup_time_column,
        *context.cohort.outcome_columns,
        *exposure_companion_columns(context, exposure),
    }
    # Before review the study declares no landmark, so the declared-landmark
    # timing proves only the demographics.  The suite this request proposes
    # starts follow-up at its own landmark; a measurement whose window closes
    # by then is a baseline covariate of that design, as in a sealed suite.
    candidates = _candidates(
        context,
        variable_roster=[name for name in roster if name in optional_roster],
        adjustment=adjustment,
        design_columns=frozenset(design_columns) - set(adjustment.operational_covariates),
        reference_hours=float(proposed.landmark_hours),
    )
    exact = adjustment.selection == "exact"
    required_label_keys = [
        name
        for name in dict.fromkeys(
            [
                exposure,
                outcome,
                proposed.followup_time_column,
                *(adjustment.operational_covariates if exact else ()),
            ]
        )
        if name in variables and name != context.cohort.id_columns[0]
    ]
    dependence = context_dependence_authority(context)
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    reference_index, contrast_index = _stated_contrast(
        context, exposure, _levels(context, exposure), reference=0, contrast=1
    )
    return FamilySpecRequest(
        family_id=LANDMARK_SURVIVAL_FAMILY_ID,
        analysis_type="survival",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure=exposure,
        exposure_kind="categorical",
        exposure_levels=_levels(context, exposure),
        reference_level_index=reference_index,
        primary_contrast_level_index=contrast_index,
        exposure_is_ordered=False,
        exposure_companion_columns=[],
        outcome=outcome,
        outcome_levels=_levels(context, outcome),
        event_level_index=1,
        level_label_keys=_binary_level_label_keys(context, exposure),
        proposed_suite=proposed,
        adjustment_selection=adjustment.selection,
        exact_roster=list(adjustment.operational_covariates) if exact else [],
        exact_rationales=dict(adjustment.operational_rationales) if exact else {},
        exact_temporal_roles=dict(adjustment.operational_temporal_roles) if exact else {},
        adjustment_candidates=candidates,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
    )


def _build_continuous_survival_request(
    context: ResearchContext,
    *,
    suite: SealedContinuousSuiteCoordinates,
    proposed: bool,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the request for the continuous-exposure landmark survival suite.

    A sealed suite fixes every coordinate, its roster included, and the
    Planner labels the columns.  A proposed suite fixes the same coordinates
    except the roster, which the Planner selects from the candidates the
    host times to the suite's landmark (or keeps as the user's exact roster);
    review compiles the design and the host seals it before anything runs.
    """

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    exposure = suite.exposure_column
    outcome = suite.event_column
    outcome_levels = _levels(context, outcome)
    if len(outcome_levels) != 2:
        raise FamilySpecError(
            "family_spec_survival_levels_unavailable",
            "the continuous survival suite needs a 0/1 event column",
            path="outcome",
        )
    selection: dict[str, Any]
    if proposed:
        adjustment = AdjustmentSetAuthority.from_context(context)
        optional_roster = set(_structurally_available_roster(context, roster))
        # The exposure's companions (its other window summaries, counts and
        # observation times) describe the same measurement, not a confounder.
        design_columns = {
            exposure,
            outcome,
            suite.followup_time_column,
            *context.cohort.outcome_columns,
            *exposure_companion_columns(context, exposure),
        }
        candidates = _candidates(
            context,
            variable_roster=[name for name in roster if name in optional_roster],
            adjustment=adjustment,
            design_columns=frozenset(design_columns) - set(adjustment.operational_covariates),
            reference_hours=float(suite.landmark_hours),
        )
        exact = adjustment.selection == "exact"
        label_columns = [
            exposure,
            outcome,
            suite.followup_time_column,
            *(adjustment.operational_covariates if exact else ()),
        ]
        selection = {
            "proposed_continuous_suite": suite,
            "adjustment_selection": adjustment.selection,
            "exact_roster": list(adjustment.operational_covariates) if exact else [],
            "exact_rationales": dict(adjustment.operational_rationales) if exact else {},
            "exact_temporal_roles": dict(adjustment.operational_temporal_roles) if exact else {},
        }
    else:
        candidates = _sealed_adjustment_candidates(context, suite.adjustment_columns)
        label_columns = [exposure, outcome, *suite.source_columns]
        selection = {
            "sealed_continuous_suite": suite,
            "adjustment_selection": "exact",
            "exact_roster": list(suite.adjustment_columns),
            "exact_rationales": {
                name: (
                    "Sealed by the reviewed landmark survival suite as a prespecified "
                    "baseline adjustment column."
                )
                for name in suite.adjustment_columns
            },
        }
    # Every column the design names needs a reader label (the compiler
    # refuses an unlabeled required variable).
    required_label_keys = [
        name
        for name in dict.fromkeys(label_columns)
        if name in variables and name != context.cohort.id_columns[0]
    ]
    dependence = context_dependence_authority(context)
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    return FamilySpecRequest(
        family_id=LANDMARK_CONTINUOUS_SURVIVAL_FAMILY_ID,
        analysis_type="survival",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=context.cohort.id_columns[0],
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure=exposure,
        exposure_kind="continuous",
        exposure_levels=[],
        reference_level_index=0,
        primary_contrast_level_index=0,
        exposure_is_ordered=False,
        exposure_companion_columns=[],
        outcome=outcome,
        outcome_levels=outcome_levels,
        event_level_index=1,
        **selection,
        adjustment_candidates=candidates,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
    )


def _feature_candidates(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    excluded: frozenset[str],
    include_demographics: bool = False,
    encodes_categories: bool = False,
) -> list[AdjustmentCandidate]:
    """Offer numeric, window-bound, non-outcome measurements as fit features.

    ``include_demographics`` admits owner-declared baseline demographics as
    predictors (a prediction model may use age or sex); a phenotype fit keeps
    them for characterization instead.  ``encodes_categories`` is for a fit
    whose training pipeline one-hot encodes a closed-domain category (the
    prediction model): such a category (sex, admission type) is selectable
    like a number.  A phenotype's distance metric has no such encoding.
    """

    reference = host_outer_feature_window_end_hours(context)
    roles = host_window_bound_roles(
        context, reference_hours=reference, dynamic_roles=_BASELINE_DESCRIPTION_ROLES
    )
    variables = {item.name: item for item in context.variables}
    outcome_lineage = {
        *context.cohort.outcome_columns,
        *([context.target_outcome] if context.target_outcome else []),
    }
    candidates: list[AdjustmentCandidate] = []
    for name in variable_roster:
        variable = variables.get(name)
        if variable is None or name in excluded:
            continue
        role = str(getattr(variable.role, "value", variable.role) or "")
        if role in {"id", "time", "meta", "index", "outcome"}:
            continue
        if role == "demographic" and not include_demographics:
            continue
        lineage = {name, str(getattr(variable, "source_concept", "") or "")}
        if lineage & outcome_lineage:
            continue
        numeric = any(token in str(variable.dtype or "").lower() for token in _NUMERIC_DTYPES)
        timed = roles.get(name) in {"at_or_before_time_zero", "baseline_static"}
        levels = _levels(context, name)
        closed = len(levels) if len(levels) >= 2 else None
        encoded_category = bool(encodes_categories and closed and not numeric)
        candidates.append(
            AdjustmentCandidate(
                name=name,
                semantic_role=role,
                host_temporal_role=roles.get(name),
                allowed_codings=(
                    ["binary"] if closed == 2 else ["categorical"] if closed else ["continuous"]
                ),
                closed_domain_size=closed,
                selectable=bool(timed and (numeric or encoded_category)),
                boundary=(
                    "owner-declared baseline demographic"
                    if roles.get(name) == "baseline_static"
                    else "numeric measurement closed inside the sealed observation window"
                    if numeric and timed
                    else "closed-domain category inside the sealed observation window; "
                    "the training pipeline one-hot encodes it"
                    if encoded_category and timed
                    else "not a numeric window-bound measurement; audit context only"
                ),
            )
        )
    return candidates


def _benchmark_candidates(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    excluded: frozenset[str],
) -> list[BenchmarkCandidate]:
    """Offer the numeric roster columns a prediction can be compared with.

    A column whose source concept the concept dictionary states as a
    probability or an oriented score (``benchmark_comparator_facts``), the
    reading the static prediction owner applies when it compares, with the
    roster columns the dictionary relates to it.
    """

    variables = {item.name: item for item in context.variables}
    roster = set(variable_roster)
    relatives = concept_relatives(context)
    candidates: list[BenchmarkCandidate] = []
    for name in variable_roster:
        variable = variables.get(name)
        if variable is None or name in excluded:
            continue
        if not any(token in str(variable.dtype or "").lower() for token in _NUMERIC_DTYPES):
            continue
        concept = str(getattr(variable, "source_concept", None) or "").strip() or name
        facts = benchmark_comparator_facts(concept)
        if facts is None or facts.kind is None:
            continue
        if benchmark_source_omission(column=name, concept=concept, database=context.cohort.database):
            continue
        candidates.append(
            BenchmarkCandidate(
                name=name,
                concept=concept,
                kind=facts.kind,
                related_columns=sorted((relatives(name) & roster) - {name}),
            )
        )
    return candidates


def _build_prediction_request(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the host authority for one static binary prediction attempt."""

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    outcome = str(context.target_outcome or "").strip()
    outcome_levels = _levels(context, outcome)
    identity = context.cohort.id_columns[0]
    dependence = context_dependence_authority(context)
    optional_roster = _structurally_available_roster(context, roster)
    design_columns = frozenset({outcome, identity, *context.cohort.outcome_columns})
    feature_candidates = _feature_candidates(
        context,
        variable_roster=optional_roster,
        excluded=design_columns,
        include_demographics=True,
        encodes_categories=True,
    )
    feature_names = {item.name for item in feature_candidates}
    measurement_audit_columns = [
        name
        for name in optional_roster
        if name not in design_columns
        and name not in feature_names
        and str(getattr(variables[name].role, "value", variables[name].role)) == "other"
    ]
    prediction_time_hours = host_outer_feature_window_end_hours(context)
    benchmark_candidates = _benchmark_candidates(
        context, variable_roster=optional_roster, excluded=design_columns
    )
    cohort_fields = _prediction_risk_set(
        context,
        _typed_cohort_fields(context, required_primary_cohort_selection_mode),
        prediction_time_hours=prediction_time_hours,
        required_primary_cohort_selection_mode=required_primary_cohort_selection_mode,
    )
    return FamilySpecRequest(
        family_id=PREDICTION_FAMILY_ID,
        analysis_type="prediction_model",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=identity,
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure="",
        exposure_kind="none",
        exposure_levels=[],
        reference_level_index=0,
        primary_contrast_level_index=0,
        exposure_is_ordered=False,
        outcome=outcome,
        outcome_levels=outcome_levels,
        event_level_index=len(outcome_levels) - 1,
        observation_window_hours=prediction_time_hours,
        level_label_keys=[],
        counts_only=False,
        feature_candidates=feature_candidates,
        benchmark_candidates=benchmark_candidates,
        benchmark_omissions=[
            omission for name in roster
            if (variable := variables.get(name)) is not None
            and (facts := benchmark_comparator_facts(variable.source_concept or name)) is not None
            and facts.kind is not None
            and (omission := benchmark_source_omission(
                column=name, concept=facts.concept, database=context.cohort.database,
            )) is not None
        ],
        membership_candidates=[],
        adjustment_selection="planner_selectable",
        adjustment_candidates=[],
        measurement_audit_columns=measurement_audit_columns,
        required_reader_label_keys=[name for name in [outcome] if name in variables],
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
    )


def _build_phenotyping_request(
    context: ResearchContext,
    *,
    variable_roster: Sequence[str],
    allowed_literature_citation_keys: Sequence[str],
    direct_comparator_literature_keys: Sequence[str],
    comparison_literature_keys: Sequence[str],
    comparator_titles: Mapping[str, str] | None,
    required_primary_cohort_selection_mode: str | None,
) -> FamilySpecRequest:
    """Seal the host authority for one cross-sectional phenotyping attempt."""

    roster = list(dict.fromkeys(str(value).strip() for value in variable_roster if str(value).strip()))
    variables = {item.name: item for item in context.variables}
    exposure = str(context.primary_exposure or "").strip()
    outcome = str(context.target_outcome or "").strip()
    exposure_levels = _levels(context, exposure) if exposure else []
    outcome_levels = _levels(context, outcome) if outcome else []
    identity = context.cohort.id_columns[0]
    dependence = context_dependence_authority(context)
    optional_roster = _structurally_available_roster(context, roster)
    design_columns = frozenset(
        name for name in (exposure, outcome, identity, *context.cohort.outcome_columns) if name
    )
    # A membership flag defines the population (an inclusion predicate evaluated
    # inside the sealed window), not a covariate, so a binary flag may inherit
    # the outer window like any other materialized measurement.
    membership_roles = host_window_bound_roles(
        context,
        reference_hours=host_outer_feature_window_end_hours(context),
        dynamic_roles=_BASELINE_DESCRIPTION_ROLES,
        outer_window_fallback_roles=_BASELINE_DESCRIPTION_ROLES,
    )
    membership_candidates = [
        name
        for name in optional_roster
        if name not in {outcome, identity}
        and name in variables
        and _levels(context, name) in (["0", "1"], ["false", "true"])
        and membership_roles.get(name) == "at_or_before_time_zero"
    ]
    feature_candidates = _feature_candidates(
        context,
        variable_roster=optional_roster,
        excluded=frozenset({*design_columns, *membership_candidates}),
    )
    baseline_candidates = _baseline_candidates(
        context,
        variable_roster=optional_roster,
        design_columns=frozenset({*design_columns, *membership_candidates}),
    )
    feature_names = {item.name for item in feature_candidates}
    baseline_candidates = [
        item for item in baseline_candidates if item.name not in feature_names or item.semantic_role == "demographic"
    ]
    measurement_audit_columns = [
        name
        for name in optional_roster
        if name not in design_columns
        and name not in feature_names
        and name not in {item.name for item in baseline_candidates}
        and name not in membership_candidates
        and str(getattr(variables[name].role, "value", variables[name].role)) == "other"
    ]
    required_label_keys = [name for name in dict.fromkeys([exposure, outcome]) if name in variables]
    reference_index, contrast_index = _stated_contrast(
        context,
        exposure,
        exposure_levels,
        reference=0,
        contrast=max(len(exposure_levels) - 1, 0),
    )
    cohort_fields = _typed_cohort_fields(context, required_primary_cohort_selection_mode)
    return FamilySpecRequest(
        family_id=PHENOTYPING_FAMILY_ID,
        analysis_type="trajectory_clustering",
        research_question=str(context.research_question or "").strip() or "(no question text)",
        cohort_name=str(context.cohort.cohort_name),
        **cohort_fields,
        identity_column=identity,
        cluster_unit="patient" if dependence is not None else None,
        primary_exposure=exposure,
        exposure_kind="categorical" if exposure else "none",
        exposure_levels=exposure_levels,
        reference_level_index=reference_index,
        primary_contrast_level_index=contrast_index,
        exposure_is_ordered=False,
        outcome=outcome,
        outcome_levels=outcome_levels,
        event_level_index=max(len(outcome_levels) - 1, 0),
        observation_window_hours=host_outer_feature_window_end_hours(context),
        level_label_keys=[],
        counts_only=descriptive_counts_only_required(
            context, analysis_type="trajectory_clustering"
        ),
        feature_candidates=feature_candidates,
        # A caller-bound all-rows cohort is the population; a membership flag
        # would filter it against that contract.
        membership_candidates=(
            []
            if required_primary_cohort_selection_mode == "all_input_rows"
            else membership_candidates
        ),
        adjustment_selection="planner_selectable",
        # The characterization that reads baseline variables describes the
        # outcome by cluster; without an outcome the features describe it.
        adjustment_candidates=baseline_candidates if outcome else [],
        measurement_audit_columns=measurement_audit_columns,
        required_reader_label_keys=required_label_keys,
        allowed_literature_citation_keys=list(dict.fromkeys(allowed_literature_citation_keys)),
        direct_comparator_literature_keys=list(dict.fromkeys(direct_comparator_literature_keys)),
        comparison_literature_keys=list(dict.fromkeys(comparison_literature_keys)),
        comparator_titles={
            str(key): " ".join(str(value or "").split())
            for key, value in (comparator_titles or {}).items()
            if str(value or "").strip()
        },
        variable_roster=roster,
    )


__all__ = [
    "build_family_spec_request",
    "caller_bound_population_conflict",
    "exposure_companion_columns",
    "family_template_id_for_context",
    "landmark_survival_suite_sealed",
    "proposed_continuous_survival_suite_coordinates",
    "sealed_continuous_survival_suite_coordinates",
    "sealed_feasibility_coordinates",
    "sealed_result_families",
    "sealed_survival_suite_coordinates",
    "sealed_trajectory_suite_coordinates",
    "target_trial_suite_sealed",
]
