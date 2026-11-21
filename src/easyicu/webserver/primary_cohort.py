"""Canonical execution-level primary-cohort contract.

Owner: Data Extraction primary-cohort semantics.
Public contract: normalize every StudyContext cohort spelling to the exact
population, admission, diagnosis, phenotype-window, and sampling axes that
can change the executed queue.  Persistence, Copilot consent, workflow gates,
and Data Extraction consume this owner instead of maintaining field rosters.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from easyicu.webserver.input_validation import parse_bool


SCHEMA_VERSION = "easyicu.normalized-primary-cohort-scope/1"
DEFAULT_OBSERVATION_WINDOW_HOURS = 24 * 30
#: Largest diagnosis roster Data Extraction will execute as one predicate.
#: Exceeding it is refused, never trimmed: a silently shortened roster runs a
#: different cohort than the researcher stated, and nothing downstream can
#: tell that it happened.
MAX_DIAGNOSIS_TOKENS = 64
SUPPORTED_COHORT_PRESETS: Tuple[str, ...] = (
    "adult_all",
    "adult_first",
    "aki",
    "all_icu",
    "icd",
    "respiratory",
    "sepsis3",
    "vasopressor",
    "ventilation",
)
CONCEPT_DERIVED_PRESETS = frozenset(
    {"aki", "respiratory", "sepsis3", "vasopressor", "ventilation"}
)
#: Presets whose name states an adult population.  The adult age floor is
#: part of the preset, as one stay per patient is part of ``adult_first``:
#: the preset alone, or a stated minimum age below the floor, would otherwise
#: admit children under a label that says adults.
ADULT_COHORT_PRESETS = frozenset({"adult_all", "adult_first"})
ADULT_AGE_FLOOR_YEARS = 18
#: A concept-derived population admits a stay on a positive concept row charted
#: before the end of its window, in hours after ICU admission.  Rows the loader
#: reads before admission count; rows after the window do not, so who enters
#: never depends on what happens after the window the study states.  Row times
#: are floored to the hourly grid, where a row at hour ``h`` was charted in
#: ``[h, h + 1)``, so the last row inside a window ending at hour ``W`` is at
#: hour ``W - 1``.  The value's wording predates that reading.  It stays: the
#: cohort scope digest an eligibility confirmation names includes it, and the
#: population confirmed, positive within the window, is the same.
CONCEPT_POSITIVE_ROWS = "at_or_before_window_end_after_icu_admission"
ADMISSION_ELIGIBILITY_FIELDS: Tuple[str, ...] = (
    "age_min",
    "age_max",
    "min_icu_los_hours",
    "first_icu_stay_per_hospitalization",
    "exclude_readmissions",
)
DIAGNOSIS_ELIGIBILITY_FIELDS: Tuple[str, ...] = (
    "icd_enabled",
    "icd_include",
    "icd_exclude",
    "include_diagnoses",
    "exclude_diagnoses",
)


class PrimaryCohortContractError(ValueError):
    """Typed failure for a cohort that Data Extraction cannot execute."""

    def __init__(self, code: str, detail: Optional[Mapping[str, Any]] = None) -> None:
        self.code = str(code)
        self.detail = dict(detail or {})
        super().__init__(self.code)


def normalize_preset(value: Any) -> str:
    preset = str(value or "").strip().lower()
    if preset not in SUPPORTED_COHORT_PRESETS:
        raise PrimaryCohortContractError(
            "unsupported_cohort_preset",
            {"preset": preset, "supported": list(SUPPORTED_COHORT_PRESETS)},
        )
    return preset


def _coerce_int(
    value: Any,
    default: int,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    try:
        result = int(float(value))
    except (TypeError, ValueError):
        result = default
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def normalize_diagnosis_tokens(raw: Any) -> Tuple[str, ...]:
    """Normalize the diagnosis aliases exactly once for execution and consent."""

    tokens: list[str] = []
    values = raw if isinstance(raw, (list, tuple, set)) else [raw]
    for value in values:
        text = str(value or "").upper().replace("，", ",").replace("；", ";")
        for part in re.split(r"[\s,;]+", text):
            token = part.strip().replace(".", "")
            if not token:
                continue
            if "-" in token:
                start, end = [item.strip() for item in token.split("-", 1)]
                if (
                    len(start) == len(end)
                    and len(start) >= 2
                    and start[:-2] == end[:-2]
                    and start[-2:].isdigit()
                    and end[-2:].isdigit()
                ):
                    prefix = start[:-2]
                    lower, upper = int(start[-2:]), int(end[-2:])
                    if 0 <= upper - lower <= 50:
                        tokens.extend(
                            f"{prefix}{index:02d}"
                            for index in range(lower, upper + 1)
                        )
                        continue
            tokens.append(token)
    unique = tuple(dict.fromkeys(tokens))
    if len(unique) > MAX_DIAGNOSIS_TOKENS:
        # A stated range expands here: "I20-I52, J09-J18, E10-E50" is three
        # criteria and 84 codes. Trimming to the cap dropped E31-E50 from the
        # executed queue with no error and no finding, so the cohort that ran
        # was not the cohort that was stated.
        raise PrimaryCohortContractError(
            "diagnosis_filter_too_large",
            {
                "token_count": len(unique),
                "max_tokens": MAX_DIAGNOSIS_TOKENS,
                "dropped_tokens": list(unique[MAX_DIAGNOSIS_TOKENS:]),
            },
        )
    return unique


def icd_source_proof_required(cohort: Any) -> bool:
    """Conservatively project an ICD axis without executing a legacy cohort.

    Full normalization remains mandatory at extraction and approval boundaries.
    Invalid legacy values remain visible; anything that might enable ICD is
    treated as requiring source proof rather than silently discarded.
    """
    if not isinstance(cohort, Mapping) or not cohort:
        return False
    try:
        return bool(normalize_execution_cohort(cohort)["icd_enabled"])
    except PrimaryCohortContractError:
        preset = str(cohort.get("preset") or "").strip().lower()
        if preset == "icd":
            return True
        if "icd_enabled" in cohort:
            try:
                return parse_bool(cohort.get("icd_enabled"), default=False)
            except ValueError:
                return True
        return any(cohort.get(key) for key in (
            "icd_include", "icd_exclude", "include_diagnoses", "exclude_diagnoses",
            "include", "exclude",
        ))


def replace_first_stay_scope(merged: Mapping[str, Any], proposed: Mapping[str, Any]) -> Dict[str, Any]:
    """Let a newly stated first-ICU-stay scope replace the saved one.

    First stay per patient (``exclude_readmissions``, the ``adult_first``
    default) and first stay per hospitalization are one choice: a patch that
    states one keeps a saved value of the other only by merging, which
    ``normalize_execution_cohort`` refuses as conflicting. A patch stating both
    is left to that refusal.
    """

    def per_patient(cohort: Mapping[str, Any]) -> bool:
        if "exclude_readmissions" in cohort:
            return parse_bool(cohort.get("exclude_readmissions"), default=False)
        return str(cohort.get("preset") or "").strip().lower() == "adult_first"

    def per_hospitalization(cohort: Mapping[str, Any]) -> bool:
        return parse_bool(cohort.get("first_icu_stay_per_hospitalization"), default=False)

    result = dict(merged)
    try:
        if (per_patient(proposed) and "first_icu_stay_per_hospitalization" not in proposed
                and per_hospitalization(result)):
            result["first_icu_stay_per_hospitalization"] = False
        elif (per_hospitalization(proposed) and "exclude_readmissions" not in proposed
                and per_patient(result)):
            result["exclude_readmissions"] = False
    except ValueError:
        return dict(merged)
    return result


def normalize_execution_cohort(cohort: Any) -> Dict[str, Any]:
    """Return the flat cohort contract consumed by Data Extraction."""

    raw = dict(cohort) if isinstance(cohort, Mapping) else {}
    # Metadata such as a label, review note, or sampling cap must not silently
    # choose an adult/first-stay population. Admission restrictions are neutral
    # unless their own axis or an explicit legacy preset states them.
    preset = normalize_preset(raw.get("preset") or "all_icu")
    include = normalize_diagnosis_tokens(
        raw.get("icd_include")
        or raw.get("include_diagnoses")
        or raw.get("include")
        or ""
    )
    exclude = normalize_diagnosis_tokens(
        raw.get("icd_exclude")
        or raw.get("exclude_diagnoses")
        or raw.get("exclude")
        or ""
    )
    try:
        # A structured include/exclude criterion is itself an executable
        # diagnosis predicate when the enable flag is absent.  An explicit
        # false value is authoritative, however: persisted StudyContexts can
        # retain stale text after a researcher turns the ICD filter off, and
        # re-enabling that text would execute a cohort they did not confirm.
        icd_enabled = (
            parse_bool(raw.get("icd_enabled"), default=False)
            if "icd_enabled" in raw
            else preset == "icd" or bool(include or exclude)
        )
        exclude_readmissions = parse_bool(
            raw.get("exclude_readmissions"),
            default=preset == "adult_first",
        )
        first_per_hospitalization = parse_bool(
            raw.get("first_icu_stay_per_hospitalization"), default=False,
        )
    except ValueError as exc:
        raise PrimaryCohortContractError(
            "invalid_cohort_boolean",
            {"fields": ["icd_enabled", "exclude_readmissions", "first_icu_stay_per_hospitalization"]},
        ) from exc
    if exclude_readmissions and first_per_hospitalization:
        raise PrimaryCohortContractError("conflicting_first_icu_stay_scope")
    if not icd_enabled:
        include = ()
        exclude = ()
    if preset == "icd" and not include and not exclude:
        raise PrimaryCohortContractError("empty_icd_filter", {"preset": preset})

    adult = preset in ADULT_COHORT_PRESETS
    age_min = _coerce_int(
        raw.get("age_min"),
        ADULT_AGE_FLOOR_YEARS if adult else 0,
        0,
        120,
    )
    age_max = _coerce_int(raw.get("age_max"), 100, 0, 120)
    if age_min > age_max:
        age_min, age_max = age_max, age_min
    if adult:
        age_min = max(ADULT_AGE_FLOOR_YEARS, age_min)
    min_los = _coerce_int(raw.get("min_icu_los_hours"), 0, 0, 24 * 30)
    observation_window = _coerce_int(
        raw.get("observation_window_hours"),
        DEFAULT_OBSERVATION_WINDOW_HOURS,
        1,
        DEFAULT_OBSERVATION_WINDOW_HOURS,
    )
    return {
        "preset": preset,
        "age_min": age_min,
        "age_max": age_max,
        "min_icu_los_hours": min_los,
        "observation_window_hours": observation_window,
        "exclude_readmissions": exclude_readmissions,
        "first_icu_stay_per_hospitalization": first_per_hospitalization,
        "icd_enabled": icd_enabled,
        "icd_include": list(include),
        "icd_exclude": list(exclude),
    }


def _canonical_mapping(value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    decoded = json.loads(encoded)
    return decoded if isinstance(decoded, dict) else {}


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    return value


@dataclass(frozen=True)
class NormalizedPrimaryCohortScope:
    """Immutable scientific coordinates for the executed primary queue."""

    population: Mapping[str, Any]
    admission_eligibility: Mapping[str, Any]
    diagnosis_eligibility: Mapping[str, Any]
    phenotype_window: Mapping[str, Any]
    sampling: Mapping[str, Any]
    selection_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "population": _thaw_value(self.population),
            "admission_eligibility": _thaw_value(self.admission_eligibility),
            "diagnosis_eligibility": _thaw_value(self.diagnosis_eligibility),
            "phenotype_window": _thaw_value(self.phenotype_window),
            "sampling": _thaw_value(self.sampling),
            "selection_mode": self.selection_mode,
        }

    @property
    def sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @property
    def stated_fields(self) -> Tuple[str, ...]:
        fields: list[str] = []
        if self.population.get("kind") != "all_icu":
            fields.append("population")
        admission = self.admission_eligibility
        if int(admission.get("minimum_age_years") or 0) > 0:
            fields.append("admission_eligibility.minimum_age_years")
        if int(admission.get("maximum_age_years") or 100) < 100:
            fields.append("admission_eligibility.maximum_age_years")
        if int(admission.get("minimum_icu_duration_hours") or 0) > 0:
            fields.append("admission_eligibility.minimum_icu_duration_hours")
        if admission.get("repeated_admission_policy") in {
            "first_icu_admission_only", "first_icu_stay_per_hospitalization",
        }:
            fields.append("admission_eligibility.repeated_admission_policy")
        diagnosis = self.diagnosis_eligibility
        if diagnosis.get("enabled"):
            if diagnosis.get("include"):
                fields.append("diagnosis_eligibility.include")
            if diagnosis.get("exclude"):
                fields.append("diagnosis_eligibility.exclude")
        if self.phenotype_window:
            fields.append("phenotype_window")
        if self.sampling.get("status") == "capped":
            fields.append("sampling.max_patients")
        return tuple(fields)


def normalize_primary_cohort_scope(
    cohort: Any,
    *,
    max_patients: Any = None,
) -> NormalizedPrimaryCohortScope:
    """Compile the canonical denominator contract from one StudyContext cohort."""

    raw = dict(cohort) if isinstance(cohort, Mapping) else {}
    execution = normalize_execution_cohort(raw)
    preset = str(execution["preset"])
    if preset in ADULT_COHORT_PRESETS:
        population = {"kind": "all_icu", "definition": "all_bound_icu_stays"}
    elif preset in CONCEPT_DERIVED_PRESETS:
        population = {"kind": "concept_derived", "definition": preset}
    elif preset == "icd":
        population = {"kind": "diagnosis_defined", "definition": "icd"}
    else:
        population = {"kind": "all_icu", "definition": "all_bound_icu_stays"}

    repeated_policy = (
        "first_icu_admission_only"
        if execution["exclude_readmissions"]
        else "first_icu_stay_per_hospitalization"
        if execution["first_icu_stay_per_hospitalization"]
        else "all_icu_admissions"
    )
    admission = {
        "minimum_age_years": int(execution["age_min"]),
        "maximum_age_years": int(execution["age_max"]),
        "minimum_icu_duration_hours": int(execution["min_icu_los_hours"]),
        "repeated_admission_policy": repeated_policy,
    }
    diagnosis = {
        "enabled": bool(execution["icd_enabled"]),
        "include": tuple(execution["icd_include"]),
        "exclude": tuple(execution["icd_exclude"]),
    }
    phenotype: Dict[str, Any] = {}
    if preset in CONCEPT_DERIVED_PRESETS:
        phenotype = {
            "definition": preset,
            "observation_window_hours": int(execution["observation_window_hours"]),
            "positive_rows": CONCEPT_POSITIVE_ROWS,
        }
        if preset == "sepsis3" and isinstance(raw.get("sepsis_definition"), Mapping):
            phenotype["definition_parameters"] = _canonical_mapping(
                raw.get("sepsis_definition")
            )

    cap_source = raw.get("max_patients") if max_patients is None else max_patients
    cap = _coerce_int(cap_source, 0, 0, None)
    sampling = (
        {"status": "capped", "max_patients": cap}
        if cap
        else {"status": "uncapped", "max_patients": None}
    )
    predicate_filtered = bool(
        population["kind"] != "all_icu"
        or admission["minimum_age_years"] > 0
        or admission["maximum_age_years"] < 100
        or admission["minimum_icu_duration_hours"] > 0
        or repeated_policy != "all_icu_admissions"
        or diagnosis["enabled"]
    )
    return NormalizedPrimaryCohortScope(
        population=_freeze_value(population),
        admission_eligibility=_freeze_value(admission),
        diagnosis_eligibility=_freeze_value(diagnosis),
        phenotype_window=_freeze_value(phenotype),
        sampling=_freeze_value(sampling),
        selection_mode="predicate_filtered" if predicate_filtered else "all_input_rows",
    )


def first_icu_stay_only(cohort: Any) -> bool:
    """Whether the cohort keeps only each patient's first ICU stay.

    A legacy ``adult_first`` preset implies it when the field is absent, so
    callers ask here instead of reading the raw field.
    """

    raw = dict(cohort) if isinstance(cohort, Mapping) else {}
    try:
        return bool(normalize_execution_cohort(raw)["exclude_readmissions"])
    except PrimaryCohortContractError:
        return raw.get("exclude_readmissions") is True


def first_icu_stay_per_hospitalization_only(cohort: Any) -> bool:
    """Whether a separately declared host restriction keeps one stay per admission."""

    return bool(normalize_execution_cohort(cohort)["first_icu_stay_per_hospitalization"])


def planner_selectable_cohort(cohort: Any) -> Dict[str, Any]:
    """The cohort a Planner still selects rows from, after host restrictions.

    The host applies a first-ICU-stay restriction to the universe itself with
    its verified coordinate, so no row predicate can or should express it.
    Every other population, admission and diagnosis field stays.
    """

    raw = dict(cohort) if isinstance(cohort, Mapping) else {}
    # Explicit, because a legacy ``adult_first`` preset implies it when absent.
    raw["exclude_readmissions"] = False
    if "first_icu_stay_per_hospitalization" in raw:
        raw["first_icu_stay_per_hospitalization"] = False
    return raw


#: The declared analysis family whose population the ICU length of stay
#: decides: a static prediction model predicts at the end of its feature
#: window for the stays still in the ICU after it.
_PREDICTION_ANALYSIS_FAMILY = "prediction_model"

#: Inferential analysis families that can reach the host robustness menu
#: (including the families whose article contract invokes
#: ``robustness_intent_required`` as well as survival and treatment-response
#: studies) and therefore carry optional ``los_icu`` whenever the bound export
#: provides it.  Descriptive, prediction (already cohort-required), and
#: data-quality/audit families stay excluded.
_OPTIONAL_ROBUSTNESS_ANALYSIS_FAMILIES = frozenset(
    {
        "association_study",
        "ordinal_dose_response",
        "repeated_measures",
        "survival",
        "causal_inference",
        "treatment_response",
    }
)


def cohort_required_concepts(cohort: Any, analysis_design: Any = None) -> Tuple[str, ...]:
    """Stay-level concepts the typed cohort's own predicates read.

    A minimum ICU stay is evaluated from ``los_icu`` (days), and so is the
    population of a study declared a prediction study, whose model analyzes
    the stays still in the ICU after its prediction time.  A study that types
    either needs that concept in the planning catalog and in the materialized
    universe alike.
    """

    execution = normalize_execution_cohort(cohort if isinstance(cohort, Mapping) else {})
    design = analysis_design if isinstance(analysis_design, Mapping) else {}
    prediction = str(design.get("analysis_family") or "").strip() == _PREDICTION_ANALYSIS_FAMILY
    return ("los_icu",) if int(execution["min_icu_los_hours"]) > 0 or prediction else ()


def cohort_optional_robustness_concepts(
    analysis_design: Any = None,
    *,
    sensitivity_specs: Sequence[Any] = (),
) -> Tuple[str, ...]:
    """Stay-level concepts carried optionally for host-owned robustness replay.

    At launch the analysis family is often still unset because the Planner
    decides it after the variable roster is sealed.  Carry ``los_icu`` as a
    host-owned, non-analysis static column whenever the selected export and
    modules provide it and the declared family is either unset (not
    counts-only) or resolves via :func:`canonical_analysis_family` to an
    inferential family that can reach the robustness menu.  Descriptive,
    prediction (already handled by :func:`cohort_required_concepts`), and
    data-quality/audit families remain excluded.  Unlike
    :func:`cohort_required_concepts`, missing concepts never block launch: a
    source without ``los_icu`` keeps the previous roster and empty-menu stop.
    """

    del sensitivity_specs
    design = analysis_design if isinstance(analysis_design, Mapping) else {}
    if str(design.get("variance_estimator") or "").strip().lower() == "none_counts_only":
        return ()
    raw_family = str(design.get("analysis_family") or "").strip()
    if not raw_family:
        return ("los_icu",)
    from easyicu.research_agent.planning.analysis_types import canonical_analysis_family

    canonical = canonical_analysis_family(raw_family)
    if canonical in _OPTIONAL_ROBUSTNESS_ANALYSIS_FAMILIES:
        return ("los_icu",)
    return ()


def planning_selection_mode(cohort: Any) -> Optional[str]:
    """Return only a stated population constraint for a zero-row proposal.

    Extraction needs a deterministic source-universe default; a candidate
    planner must not mistake that default for an approved analytic population.
    Labels, neutral admission axes and sampling alone leave population design
    open. An explicit preset (including all ICU) or a real predicate remains
    binding. This does not grant row access or change execution normalization.
    """

    raw = cohort if isinstance(cohort, Mapping) else {}
    scope = normalize_primary_cohort_scope(raw)
    if raw.get("preset") or scope.selection_mode == "predicate_filtered":
        return scope.selection_mode
    return None


__all__ = [
    "cohort_optional_robustness_concepts",
    "cohort_required_concepts",
    "ADMISSION_ELIGIBILITY_FIELDS",
    "ADULT_AGE_FLOOR_YEARS",
    "ADULT_COHORT_PRESETS",
    "CONCEPT_DERIVED_PRESETS",
    "DEFAULT_OBSERVATION_WINDOW_HOURS",
    "DIAGNOSIS_ELIGIBILITY_FIELDS",
    "MAX_DIAGNOSIS_TOKENS",
    "NormalizedPrimaryCohortScope",
    "PrimaryCohortContractError",
    "SCHEMA_VERSION",
    "SUPPORTED_COHORT_PRESETS",
    "normalize_diagnosis_tokens",
    "normalize_execution_cohort",
    "normalize_preset",
    "normalize_primary_cohort_scope",
    "first_icu_stay_only",
    "first_icu_stay_per_hospitalization_only",
    "planner_selectable_cohort",
    "planning_selection_mode",
]
