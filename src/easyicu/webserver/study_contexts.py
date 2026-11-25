"""Bounded, metadata-only study context persistence for the native WebApp."""

from __future__ import annotations

import json
import hashlib
import hmac
import os
import re
import secrets
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from easyicu.research_agent.planning.adjustment_authority import (
    COVARIATE_OPERATIONALIZATION_OMISSIONS,
    COVARIATE_OPERATIONALIZATION_OMISSION_REASONS,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    normalize_prespecified_sensitivities,
)
from easyicu.webserver import primary_cohort, state_paths
from easyicu.extensions.contracts import ExtensionRegistryError
from easyicu.extensions.skill_attachments import attachment_payload
from easyicu.webserver.skill_setup import apply_skill_setup
from easyicu.webserver.mention_objects import resolved_payload
from easyicu.webserver.mention_setup import apply_mention_setup
from easyicu.webserver.causal_trial_reading import (
    normalize_causal_trial_reading,
    reading_rests_on,
)
from easyicu.webserver.design_variance_basis import (
    design_variance_basis_is_stale,
    normalize_design_variance_basis,
)
from easyicu.webserver.question_family_check import (
    QUESTION_FAMILY_CHECK_FIELD,
    normalize_question_family_check,
)
from easyicu.webserver.study_family_reading import (
    family_reading_rests_on,
    normalize_study_family_reading,
)
from easyicu.webserver.study_family_pin import (
    STUDY_FAMILY_PIN_FIELD,
    normalize_study_family_pin,
)
from easyicu.webserver.study_question_wording import (
    normalize_question_text,
    normalize_question_wording,
    question_sha256,
)

_CONFIG_PATH = state_paths.state_root() / "webserver_study_contexts.json"
_LOCK = threading.RLock()

_MAX_LISTED_CONTEXTS = 80
# The byte budget below is the authoritative persistence bound. A lower count
# cap stranded otherwise-valid local projects once routine replay/testing had
# accumulated 1,000 small metadata-only contexts, even though the store still
# had ample space. Keep a high secondary cardinality guard without evicting or
# deleting history; the 4 MiB serialized-size gate remains fail-closed.
_MAX_STORED_CONTEXTS = 4000
_MAX_COLLECTION_ITEMS = 64
_MAX_NESTED_TEXT = 500
_MAX_PATH_LENGTH = 4096
_MAX_CONTEXT_BYTES = 32_768
_MAX_CONTEXT_NODES = 512
_MAX_STORE_BYTES = 4 * 1024 * 1024
_ROW_LEVEL_KEYS = {
    "tablerows",
    "rowdata",
    "rows",
    "records",
    "values",
    "observations",
    "series",
    "patient",
    "patients",
    "patientid",
    "patientids",
    "stayid",
    "stayids",
    "subjectid",
    "subjectids",
    "hadmid",
    "hadmids",
    "entityid",
    "entityids",
}
_CONTEXT_FIELDS = {
    "plan_deliverables",
    "attached_skills",
    "mentioned_objects",
    "id",
    "title",
    "question",
    "purpose",
    "data_source",
    "demo_planning_authority_ref",
    "crossdb_selection",
    "cohort",
    "modules",
    "outcome",
    "unconfirmed_outcome",
    "confirmed_outcome_scope",
    "primary_exposure",
    "primary_exposure_concept",
    "covariates",
    "covariate_selection",
    "covariate_authority",
    "covariate_rationales",
    "covariate_temporal_roles",
    "covariate_operationalizations",
    COVARIATE_OPERATIONALIZATION_OMISSIONS,
    "execution_concepts",
    "analysis_design",
    "trajectory_design",
    "target_trial_design",
    "causal_trial_reading",
    "study_family_reading",
    STUDY_FAMILY_PIN_FIELD,
    QUESTION_FAMILY_CHECK_FIELD,
    "question_wording",
    "stated_adjustments",
    "stated_subgroups",
    "stated_variables_unread",
    "design_variance_basis",
    "sensitivity_specs",
    "time_window",
    "comparator",
    "export_format",
    "analysis_goal",
    "current_stage",
    "last_route",
    "active_job_id",
    "confirmations",
    "cohort_eligibility_authority",
    "idea_handoff",
    "quick_answer_handoff",
    "literature_authority",
}
_TEXT_LIMITS = {
    "title": 160,
    "question": 1200,
    "purpose": 800,
    "outcome": 500,
    "primary_exposure": 160,
    "comparator": 500,
    "export_format": 40,
    "analysis_goal": 1200,
}
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_COHORT_TEXT_FIELDS = {
    "preset",
    "label",
    "review",
    # The removal half of the cohort statement. `review` is the inclusion
    # channel, so a removal written there reached the Planner as an inclusion
    # criterion; this gives it somewhere to go that does not require parsing
    # prose back apart.
    "exclusion_statement",
    "review_scope",
    "comparison",
    "source_type",
    "comparison_mode",
    "icd_include",
    "icd_exclude",
}
_COHORT_NUMBER_FIELDS = {
    "age_min",
    "age_max",
    "min_icu_los_hours",
    "observation_window_hours",
    "max_patients",
    "entity_count",
    "full_entity_count",
    "review_entities",
    "review_entity_cap",
    "module_count",
    "cohort_size",
    "source_count",
}
_COHORT_BOOL_FIELDS = {"exclude_readmissions", "icd_enabled", "first_icu_stay_per_hospitalization"}
_COHORT_LIST_FIELDS = {"include_diagnoses", "exclude_diagnoses"}
# Compatibility projection for callers that display raw StudyContext fields.
# Scientific scope and invalidation no longer consume this roster; they use
# ``normalize_primary_cohort_scope`` below, which is shared with execution.
COHORT_ELIGIBILITY_FIELDS = (
    *primary_cohort.ADMISSION_ELIGIBILITY_FIELDS[:-1],
    "include_diagnoses",
    "exclude_diagnoses",
    "exclude_readmissions",
)
_SEPSIS_SCHEMA = {
    "record_scope": "text",
    "runtime_profile": "text",
    "implementation_profile": "text",
    "score_family": "text",
    "definition_locked": "bool",
    "suspected_infection": {
        "mode": "text",
        "abx_win_hours": "number",
        "samp_win_hours": "number",
        "abx_count_win_hours": "number",
        "abx_min_count": "number",
        "positive_cultures_required": "bool",
    },
    "sofa_increase": {
        "si_window": "text",
        "window_before_si_hours": "number",
        "window_after_si_hours": "number",
        "delta_function": "text",
        "threshold": "number",
        "keep_components": "bool",
    },
    "review_options": {"si_window": "text_list"},
    "locked_core": {
        "suspected_infection_windows": "text",
        "sofa_window": "text",
        "delta_rule": "text",
        "sofa_threshold": "text",
    },
}
_TIME_WINDOW_SCHEMA = {
    "hours": "number",
    "observation_hours": "number",
    "anchor": "text",
    "preset": "text",
    "label": "text",
}
_EXECUTION_CONCEPT_FIELDS = frozenset(
    {
        "outcome",
        "primary_exposure",
        "primary_exposure_aggregation",
        "covariates",
    }
)
_PRIMARY_EXPOSURE_AGGREGATIONS = frozenset({"max", "min", "mean", "first"})
_ANALYSIS_DESIGN_FIELDS = frozenset(
    {"analysis_family", "analysis_unit", "variance_estimator", "cluster_unit"}
)
_COVARIATE_SELECTIONS = frozenset({"planner_selectable", "exact"})
_COVARIATE_AUTHORITIES = frozenset({"user", "agent_plan", "researcher_stated"})
_COVARIATE_TEMPORAL_ROLES = frozenset(
    {"baseline_static", "at_or_before_time_zero"}
)
_ANALYSIS_UNITS = frozenset(
    {"row", "icu_stay", "hospital_admission", "patient", "site"}
)
_VARIANCE_ESTIMATORS = frozenset(
    {
        "model_based",
        "heteroskedasticity_robust",
        "cluster_robust",
        "none_counts_only",
        "bootstrap",
    }
)
_CLUSTER_UNITS = frozenset({"hospital_admission", "patient", "site", "custom"})
_IDEA_HANDOFF_SCHEMA = {
    "schema_version": "text",
    "run_id": "text",
    "idea_id": "text",
    "canonical_handoff_sha256": "text",
    "status": "text",
    "accepted_at": "text",
    "go_no_go": "text",
    "go_no_go_reason": "text",
    "prior_art_binding_schema_version": "text",
    "prior_art_sha256": "text",
    "prior_art_status": "text",
    "prior_art_result_count": "number",
    "prior_art_searched_at": "text",
    "prior_art_adjudication_schema_version": "text",
    "prior_art_adjudication_sha256": "text",
    "prior_art_decision": "text",
    "source_feasibility_schema_version": "text",
    "source_feasibility_sha256": "text",
    "source_feasibility_status": "text",
    "idea_definition_sha256": "text",
    "source_path_hash": "text",
}
_LITERATURE_AUTHORITY_SCHEMA = {
    "schema_version": "text",
    "receipt_id": "text",
    "receipt_sha256": "text",
    "study_context_id": "text",
    "study_context_revision": "number",
    "status": "text",
    "result_count": "number",
    "searched_at": "text",
    "study_configuration_sha256": "text",
}
_COHORT_ELIGIBILITY_AUTHORITY_SCHEMA = {
    "schema_version": "text",
    "receipt_id": "text",
    "decision_sha256": "text",
    "cohort_scope_sha256": "text",
    "primary_cohort_contract_sha256": "text",
    "study_context_id": "text",
    "study_context_revision": "number",
    "selection_state": "text",
    "option_id": "text",
    "selection_mode": "text",
    "repeated_admission_policy": "text",
    "minimum_age": "number",
    "minimum_icu_duration_hours": "number",
    "origin": "text",
    "confirmed_by": "text",
    "confirmed_actor_id_sha256": "text",
    "session_id": "text",
    "user_turn_id": "text",
    "confirmation_event_schema_version": "text",
    "selection_event_id": "text",
    "one_use_grant_id": "text",
    "confirmed_at": "text",
    "stated_fields": "text_list",
}
_LITERATURE_AUTHORITY_V2 = "easyicu.web-literature-authority/2"
_LITERATURE_AUTHORITY_V3 = "easyicu.web-literature-authority/3"
_LITERATURE_SCOPE_FIELDS_V2 = (
    "question",
    "purpose",
    "data_source",
    "crossdb_selection",
    "cohort",
    "modules",
    "outcome",
    "primary_exposure",
    "covariates",
    "covariate_selection",
    "covariate_authority",
    "covariate_rationales",
    "covariate_temporal_roles",
    "covariate_operationalizations",
    "execution_concepts",
    "analysis_design",
    "trajectory_design",
    "sensitivity_specs",
    "time_window",
    "comparator",
    "export_format",
    "analysis_goal",
    "confirmations",
    "idea_handoff",
)
_SCIENTIFIC_CONFIGURATION_FIELDS = (
    COVARIATE_OPERATIONALIZATION_OMISSIONS,
    "plan_deliverables",
    "quick_answer_handoff",
    "attached_skills",
    "mentioned_objects",
    *_LITERATURE_SCOPE_FIELDS_V2,
    "cohort_eligibility_authority",
    "literature_authority",
    "target_trial_design",
    "stated_adjustments",
    "stated_subgroups",
    "stated_variables_unread",
    "unconfirmed_outcome",
    "confirmed_outcome_scope",
    "primary_exposure_concept",
)


class StudyContextError(ValueError):
    """Raised when context metadata violates the local persistence contract."""

    def __init__(self, detail: Dict[str, Any]) -> None:
        super().__init__(str(detail.get("error") or "study_context_error"))
        self.detail = detail


def _now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _read_raw() -> Dict[str, Any]:
    try:
        if _CONFIG_PATH.stat().st_size > _MAX_STORE_BYTES:
            raise StudyContextError(
                {
                    "error": "study_context_store_too_large",
                    "max_bytes": _MAX_STORE_BYTES,
                }
            )
        payload = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise StudyContextError({"error": "study_context_store_invalid"}) from exc
    if not isinstance(payload, dict):
        raise StudyContextError({"error": "study_context_store_invalid"})
    return payload


def _write_raw(payload: Dict[str, Any]) -> None:
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        _CONFIG_PATH.parent.chmod(0o700)
    except OSError:
        pass
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    if len(serialized.encode("utf-8")) > _MAX_STORE_BYTES:
        raise StudyContextError(
            {
                "error": "study_context_store_capacity_reached",
                "max_bytes": _MAX_STORE_BYTES,
            }
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{_CONFIG_PATH.name}.",
        suffix=".tmp",
        dir=_CONFIG_PATH.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        temporary.replace(_CONFIG_PATH)
        try:
            _CONFIG_PATH.chmod(0o600)
        except OSError:
            # The replacement already inherits the secure mkstemp mode.
            pass
    finally:
        temporary.unlink(missing_ok=True)


def _row_level_markers(value: Any, path: str = "context") -> List[str]:
    markers: List[str] = []
    if isinstance(value, dict):
        for raw_key, child in value.items():
            key = str(raw_key)
            child_path = f"{path}.{key}"
            normalized_key = re.sub(r"[^a-z0-9]+", "", key.lower())
            if normalized_key in _ROW_LEVEL_KEYS:
                markers.append(child_path)
            markers.extend(_row_level_markers(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            markers.extend(_row_level_markers(child, f"{path}[{index}]"))
    return markers


def _reject_row_level_metadata(value: Any) -> None:
    markers = _row_level_markers(value)
    if markers:
        raise StudyContextError(
            {
                "error": "row_level_metadata_forbidden",
                "markers": markers[:20],
            }
        )


def _metadata_node_count(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + sum(_metadata_node_count(child) for child in value.values())
    if isinstance(value, list):
        return 1 + sum(_metadata_node_count(child) for child in value)
    return 1


def _enforce_context_budget(value: Any) -> None:
    try:
        serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise StudyContextError(
            {"error": "study_context_not_json_serializable"}
        ) from exc
    size = len(serialized.encode("utf-8"))
    if size > _MAX_CONTEXT_BYTES:
        raise StudyContextError(
            {
                "error": "study_context_too_large",
                "max_bytes": _MAX_CONTEXT_BYTES,
            }
        )
    nodes = _metadata_node_count(value)
    if nodes > _MAX_CONTEXT_NODES:
        raise StudyContextError(
            {
                "error": "study_context_too_complex",
                "max_nodes": _MAX_CONTEXT_NODES,
            }
        )


#: What a stored row past the context budget would be refused as.
_ROW_BUDGET_ERRORS = {
    "study_context_too_large": "study_context_row_too_large",
    "study_context_too_complex": "study_context_row_too_complex",
}


def _enforce_stored_row_budget(context: Dict[str, Any]) -> None:
    """Refuse a write whose merged row the store could not read back.

    Every read holds each stored row to the context budget, so one row past
    it would leave the whole store unreadable.  A patch within the budget
    can still merge into a row past it: the write is refused instead, and
    the store keeps the rows it had.
    """

    try:
        _enforce_context_budget(context)
    except StudyContextError as exc:
        code = str(exc.detail.get("error") or "")
        raise StudyContextError(
            {
                **exc.detail,
                "error": _ROW_BUDGET_ERRORS.get(code, code),
                "study_context_id": context.get("id"),
            }
        ) from exc


def _text(value: Any, *, field: str, max_length: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": field,
                "expected": "string",
            }
        )
    text = normalize_question_text(value) if field == "question" else " ".join(value.split())
    if len(text) > max_length:
        raise StudyContextError(
            {
                "error": "study_context_field_too_long",
                "field": field,
                "max_length": max_length,
            }
        )
    return text


def _identifier(value: Any, *, field: str, default: str = "") -> str:
    candidate = value if value not in (None, "") else default
    if not isinstance(candidate, str):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": field,
                "expected": "string",
            }
        )
    text = candidate.strip()
    if not text or len(text) > 80 or not _IDENTIFIER_PATTERN.fullmatch(text):
        raise StudyContextError(
            {
                "error": "invalid_study_context_identifier",
                "field": field,
                "max_length": 80,
            }
        )
    return text


def normalize_path(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, (str, Path)):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "data_source.path",
                "expected": "string",
            }
        )
    text = str(value).strip()
    if not text:
        return ""
    if len(text) > _MAX_PATH_LENGTH:
        raise StudyContextError(
            {
                "error": "study_context_field_too_long",
                "field": "data_source.path",
                "max_length": _MAX_PATH_LENGTH,
            }
        )
    path = Path(text).expanduser()
    try:
        path = path.resolve(strict=False)
    except OSError:
        pass
    return str(path)


def _data_source(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise StudyContextError(
            {"error": "invalid_study_context_field", "field": "data_source"}
        )
    unknown = sorted(set(value) - {"path", "label", "database", "stays"})
    if unknown:
        raise StudyContextError(
            {
                "error": "unknown_study_context_fields",
                "field": "data_source",
                "fields": unknown,
            }
        )
    source: Dict[str, Any] = {
        "path": normalize_path(value.get("path")),
        "label": _text(value.get("label"), field="data_source.label", max_length=160),
        "database": _text(
            value.get("database"), field="data_source.database", max_length=64
        ),
    }
    if value.get("stays") is not None:
        stays = value["stays"]
        if type(stays) is not int or stays < 0:
            raise StudyContextError({"error": "invalid_study_context_field", "field": "data_source.stays"})
        source["stays"] = stays
    return source if any(source.values()) else None


def _crossdb_selection(value: Any) -> Dict[str, Any]:
    if value in (None, {}):
        return {}
    if not isinstance(value, dict):
        raise StudyContextError(
            {"error": "invalid_study_context_field", "field": "crossdb_selection"}
        )
    allowed = {"schema_version", "source_count", "sources", "selection_digest"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise StudyContextError(
            {
                "error": "unknown_study_context_fields",
                "field": "crossdb_selection",
                "fields": unknown,
            }
        )
    schema_version = _text(
        value.get("schema_version"),
        field="crossdb_selection.schema_version",
        max_length=40,
    )
    if schema_version != "crossdb-selection-v1":
        raise StudyContextError(
            {
                "error": "crossdb_selection_schema_unsupported",
                "field": "crossdb_selection.schema_version",
            }
        )
    source_count = value.get("source_count")
    if (
        isinstance(source_count, bool)
        or not isinstance(source_count, int)
        or source_count < 2
        or source_count > _MAX_COLLECTION_ITEMS
    ):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field",
                "field": "crossdb_selection.source_count",
            }
        )
    raw_sources = value.get("sources")
    if not isinstance(raw_sources, list) or len(raw_sources) != source_count:
        raise StudyContextError(
            {
                "error": "crossdb_selection_source_count_mismatch",
                "field": "crossdb_selection.sources",
            }
        )
    sources: List[Dict[str, str]] = []
    for index, raw_source in enumerate(raw_sources):
        field = f"crossdb_selection.sources[{index}]"
        if not isinstance(raw_source, dict):
            raise StudyContextError(
                {"error": "invalid_study_context_field", "field": field}
            )
        source_unknown = sorted(
            set(raw_source) - {"source_id", "label", "database", "path_hash"}
        )
        if source_unknown:
            raise StudyContextError(
                {
                    "error": "unknown_study_context_fields",
                    "field": field,
                    "fields": source_unknown,
                }
            )
        path_hash = _text(
            raw_source.get("path_hash"), field=f"{field}.path_hash", max_length=64
        ).lower()
        if not re.fullmatch(r"[0-9a-f]{12,64}", path_hash):
            raise StudyContextError(
                {
                    "error": "invalid_study_context_identifier",
                    "field": f"{field}.path_hash",
                }
            )
        sources.append(
            {
                "source_id": _identifier(
                    raw_source.get("source_id"), field=f"{field}.source_id"
                ),
                "label": _text(
                    raw_source.get("label"), field=f"{field}.label", max_length=160
                ),
                "database": _text(
                    raw_source.get("database"),
                    field=f"{field}.database",
                    max_length=64,
                ),
                "path_hash": path_hash,
            }
        )
    selection_digest = _text(
        value.get("selection_digest"),
        field="crossdb_selection.selection_digest",
        max_length=64,
    ).lower()
    expected_digest = hashlib.sha256(
        json.dumps(
            sources,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if selection_digest != expected_digest:
        raise StudyContextError(
            {
                "error": "crossdb_selection_digest_mismatch",
                "field": "crossdb_selection.selection_digest",
            }
        )
    return {
        "schema_version": schema_version,
        "source_count": source_count,
        "sources": sources,
        "selection_digest": selection_digest,
    }


def _modules(value: Any) -> List[str]:
    return _text_list(value, field="modules", max_length=80)


def _text_list(value: Any, *, field: str, max_length: int) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > _MAX_COLLECTION_ITEMS:
        raise StudyContextError(
            {
                "error": "invalid_study_context_field",
                "field": field,
                "max_items": _MAX_COLLECTION_ITEMS,
            }
        )
    values: List[str] = []
    for item in value:
        if not isinstance(item, str):
            raise StudyContextError(
                {
                    "error": "invalid_study_context_field_type",
                    "field": field,
                    "expected": "list[string]",
                }
            )
        text = _text(item, field=field, max_length=max_length)
        if text and text not in values:
            values.append(text)
    return values


def _finite_number(value: Any, *, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": field,
                "expected": "number",
            }
        )
    if isinstance(value, float) and (value != value or abs(value) == float("inf")):
        raise StudyContextError(
            {"error": "invalid_study_context_number", "field": field}
        )
    return value


def _schema_object(value: Any, *, field: str, schema: Dict[str, Any]) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": field,
                "expected": "object",
            }
        )
    unknown = sorted(set(value) - set(schema))
    if unknown:
        raise StudyContextError(
            {
                "error": "unknown_study_context_fields",
                "field": field,
                "fields": unknown,
            }
        )
    result: Dict[str, Any] = {}
    for key, raw in value.items():
        child_field = f"{field}.{key}"
        kind = schema[key]
        if isinstance(kind, dict):
            result[key] = _schema_object(raw, field=child_field, schema=kind)
        elif kind == "text":
            result[key] = _text(raw, field=child_field, max_length=_MAX_NESTED_TEXT)
        elif kind == "number":
            result[key] = _finite_number(raw, field=child_field)
        elif kind == "bool":
            if not isinstance(raw, bool):
                raise StudyContextError(
                    {
                        "error": "invalid_study_context_field_type",
                        "field": child_field,
                        "expected": "boolean",
                    }
                )
            result[key] = raw
        elif kind == "text_list":
            if not isinstance(raw, list) or len(raw) > _MAX_COLLECTION_ITEMS:
                raise StudyContextError(
                    {
                        "error": "invalid_study_context_field_type",
                        "field": child_field,
                        "expected": "list[string]",
                    }
                )
            result[key] = [
                _text(item, field=child_field, max_length=160) for item in raw
            ]
        else:  # pragma: no cover - schema definitions are module constants
            raise AssertionError(f"unknown StudyContext schema kind: {kind}")
    return result


def _cohort(value: Any) -> Dict[str, Any]:
    schema: Dict[str, Any] = {
        **{field: "text" for field in _COHORT_TEXT_FIELDS},
        **{field: "number" for field in _COHORT_NUMBER_FIELDS},
        **{field: "bool" for field in _COHORT_BOOL_FIELDS},
        **{field: "text_list" for field in _COHORT_LIST_FIELDS},
        "sepsis_definition": _SEPSIS_SCHEMA,
    }
    return _schema_object(value, field="cohort", schema=schema)


def primary_cohort_selection_mode(study: Mapping[str, Any]) -> str:
    """Compile the StudyContext through Data Extraction's semantic owner."""

    raw = study.get("cohort")
    cohort = raw if isinstance(raw, Mapping) else {}
    return primary_cohort.normalize_primary_cohort_scope(cohort).selection_mode


def normalize_primary_cohort_scope(
    study: Mapping[str, Any],
) -> primary_cohort.NormalizedPrimaryCohortScope:
    """Return the canonical executed queue contract for one StudyContext."""

    raw = study.get("cohort")
    cohort = raw if isinstance(raw, Mapping) else {}
    return primary_cohort.normalize_primary_cohort_scope(cohort)


def cohort_eligibility_scope_sha256(study: Mapping[str, Any]) -> str:
    """Digest the normalized execution semantics, never a raw field roster."""

    return normalize_primary_cohort_scope(study).sha256


def _confirmations(
    value: Any,
    *,
    allow_concept_selection_authority: bool = False,
) -> Dict[str, bool]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "confirmations",
                "expected": "object[boolean]",
            }
        )
    if len(value) > _MAX_COLLECTION_ITEMS:
        raise StudyContextError(
            {
                "error": "invalid_study_context_field",
                "field": "confirmations",
                "max_items": _MAX_COLLECTION_ITEMS,
            }
        )
    from easyicu.concept.selection_policy import (
        is_concept_selection_authority_key,
    )

    result: Dict[str, bool] = {}
    for raw_key, raw_value in value.items():
        key = _identifier(raw_key, field="confirmations.key")
        if (
            is_concept_selection_authority_key(key)
            and not allow_concept_selection_authority
        ):
            raise StudyContextError(
                {
                    "error": "study_concept_selection_authority_server_owned",
                    "field": f"confirmations.{key}",
                }
            )
        if not isinstance(raw_value, bool):
            raise StudyContextError(
                {
                    "error": "invalid_study_context_field_type",
                    "field": f"confirmations.{key}",
                    "expected": "boolean",
                }
            )
        result[key] = raw_value
    return result


def normalize_covariate_rationales(value: Any) -> Dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > _MAX_COLLECTION_ITEMS:
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "covariate_rationales",
                "expected": "object[string]",
            }
        )
    result: Dict[str, str] = {}
    for raw_key, raw_value in value.items():
        key = _identifier(raw_key, field="covariate_rationales.key")
        text = _text(
            raw_value,
            field=f"covariate_rationales.{key}",
            max_length=_MAX_NESTED_TEXT,
        )
        if len(text) < 8:
            raise StudyContextError(
                {
                    "error": "study_covariate_rationale_too_short",
                    "field": f"covariate_rationales.{key}",
                    "min_length": 8,
                }
            )
        result[key] = text
    return result


def normalize_covariate_temporal_roles(value: Any) -> Dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > _MAX_COLLECTION_ITEMS:
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "covariate_temporal_roles",
                "expected": "object[string]",
            }
        )
    result: Dict[str, str] = {}
    for raw_key, raw_value in value.items():
        key = _identifier(raw_key, field="covariate_temporal_roles.key")
        role = _identifier(
            raw_value,
            field=f"covariate_temporal_roles.{key}",
        )
        if role not in _COVARIATE_TEMPORAL_ROLES:
            raise StudyContextError(
                {
                    "error": "study_covariate_temporal_role_invalid",
                    "field": f"covariate_temporal_roles.{key}",
                    "allowed": sorted(_COVARIATE_TEMPORAL_ROLES),
                }
            )
        result[key] = role
    return result


def normalize_covariate_operationalizations(value: Any) -> Dict[str, str]:
    """Normalize user-reviewed scientific-name to materialized-column bindings."""

    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > _MAX_COLLECTION_ITEMS:
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "covariate_operationalizations",
                "expected": "object[string]",
            }
        )
    result: Dict[str, str] = {}
    for raw_key, raw_value in value.items():
        key = _identifier(raw_key, field="covariate_operationalizations.key")
        result[key] = _identifier(
            raw_value,
            field=f"covariate_operationalizations.{key}",
        )
    return result


def normalize_execution_concepts(value: Any) -> Dict[str, Any]:
    """Normalize exact source-concept identifiers separately from UI labels."""

    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "execution_concepts",
                "expected": "object",
            }
        )
    unknown = sorted(set(value) - _EXECUTION_CONCEPT_FIELDS)
    if unknown:
        raise StudyContextError(
            {
                "error": "unknown_study_context_fields",
                "field": "execution_concepts",
                "fields": unknown,
            }
        )
    result: Dict[str, Any] = {}
    for field in ("outcome", "primary_exposure"):
        raw = value.get(field)
        if raw not in (None, ""):
            result[field] = _identifier(
                raw,
                field=f"execution_concepts.{field}",
            )
    raw_aggregation = value.get("primary_exposure_aggregation")
    if raw_aggregation not in (None, ""):
        aggregation = _identifier(
            raw_aggregation,
            field="execution_concepts.primary_exposure_aggregation",
        )
        if aggregation not in _PRIMARY_EXPOSURE_AGGREGATIONS:
            raise StudyContextError(
                {
                    "error": "study_primary_exposure_aggregation_unsupported",
                    "field": "execution_concepts.primary_exposure_aggregation",
                    "allowed": sorted(_PRIMARY_EXPOSURE_AGGREGATIONS),
                }
            )
        if not result.get("primary_exposure"):
            raise StudyContextError(
                {
                    "error": "study_primary_exposure_required_for_aggregation",
                    "field": "execution_concepts.primary_exposure",
                }
            )
        result["primary_exposure_aggregation"] = aggregation
    if "covariates" in value:
        raw_covariates = value.get("covariates")
        if not isinstance(raw_covariates, list) or len(raw_covariates) > _MAX_COLLECTION_ITEMS:
            raise StudyContextError(
                {
                    "error": "invalid_study_context_field",
                    "field": "execution_concepts.covariates",
                    "max_items": _MAX_COLLECTION_ITEMS,
                }
            )
        covariates: List[str] = []
        for raw in raw_covariates:
            concept_id = _identifier(
                raw,
                field="execution_concepts.covariates",
            )
            if concept_id not in covariates:
                covariates.append(concept_id)
        result["covariates"] = covariates
    return result


def _normalize_analysis_design_shape(value: Any) -> Dict[str, str]:
    """Read structural coordinates without granting scientific compatibility."""

    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StudyContextError(
            {
                "error": "invalid_study_context_field_type",
                "field": "analysis_design",
                "expected": "object",
            }
        )
    unknown = sorted(set(value) - _ANALYSIS_DESIGN_FIELDS)
    if unknown:
        raise StudyContextError(
            {
                "error": "unknown_study_context_fields",
                "field": "analysis_design",
                "fields": unknown,
            }
        )
    if not value:
        return {}
    missing = sorted(
        field
        for field in ("analysis_unit", "variance_estimator")
        if not value.get(field)
    )
    if missing:
        raise StudyContextError(
            {
                "error": "study_analysis_design_fields_required",
                "field": "analysis_design",
                "fields": missing,
            }
        )
    analysis_family = ""
    if value.get("analysis_family") not in (None, ""):
        analysis_family = _identifier(
            value.get("analysis_family"), field="analysis_design.analysis_family"
        )
        from easyicu.research_agent.planning.analysis_types import (
            canonical_analysis_family,
            list_analysis_types,
        )

        if canonical_analysis_family(analysis_family) != analysis_family:
            raise StudyContextError(
                {
                    "error": "study_analysis_family_unsupported",
                    "field": "analysis_design.analysis_family",
                    "allowed": sorted(spec.key for spec in list_analysis_types()),
                }
            )
    analysis_unit = _identifier(
        value.get("analysis_unit"), field="analysis_design.analysis_unit"
    )
    variance_estimator = _identifier(
        value.get("variance_estimator"),
        field="analysis_design.variance_estimator",
    )
    if analysis_unit not in _ANALYSIS_UNITS:
        raise StudyContextError(
            {
                "error": "study_analysis_unit_unsupported",
                "field": "analysis_design.analysis_unit",
                "allowed": sorted(_ANALYSIS_UNITS),
            }
        )
    if variance_estimator not in _VARIANCE_ESTIMATORS:
        raise StudyContextError(
            {
                "error": "study_variance_estimator_unsupported",
                "field": "analysis_design.variance_estimator",
                "allowed": sorted(_VARIANCE_ESTIMATORS),
            }
        )
    cluster_unit = ""
    if value.get("cluster_unit") not in (None, ""):
        cluster_unit = _identifier(
            value.get("cluster_unit"), field="analysis_design.cluster_unit"
        )
        if cluster_unit not in _CLUSTER_UNITS:
            raise StudyContextError(
                {
                    "error": "study_cluster_unit_unsupported",
                    "field": "analysis_design.cluster_unit",
                    "allowed": sorted(_CLUSTER_UNITS),
                }
            )
    if variance_estimator == "cluster_robust" and not cluster_unit:
        raise StudyContextError(
            {
                "error": "study_cluster_unit_required",
                "field": "analysis_design.cluster_unit",
            }
        )
    if variance_estimator not in {"cluster_robust", "bootstrap"} and cluster_unit:
        raise StudyContextError(
            {
                "error": "study_cluster_unit_not_applicable",
                "field": "analysis_design.cluster_unit",
            }
        )
    # A bootstrap clusters only by resampling patients, each with all their
    # stays.
    if variance_estimator == "bootstrap" and cluster_unit not in {"", "patient"}:
        raise StudyContextError(
            {
                "error": "study_cluster_unit_unsupported",
                "field": "analysis_design.cluster_unit",
                "allowed": ["patient"],
            }
        )
    return {
        **({"analysis_family": analysis_family} if analysis_family else {}),
        "analysis_unit": analysis_unit,
        "variance_estimator": variance_estimator,
        **({"cluster_unit": cluster_unit} if cluster_unit else {}),
    }


def normalize_analysis_design(value: Any) -> Dict[str, str]:
    """Validate new configuration; reading an old project grants no authority."""
    from easyicu.research_agent.contracts.analysis_design import AnalysisDesignConflict, validate_analysis_family_ceiling

    design = _normalize_analysis_design_shape(value)
    try:
        validate_analysis_family_ceiling(
            analysis_family=design.get("analysis_family"), variance_estimator=design.get("variance_estimator", "")
        )
    except AnalysisDesignConflict as exc:
        raise StudyContextError({
            "error": exc.code, "field": "analysis_design",
            "remediation_route": "agent_plan_revision", "requires_user_authorization": False,
        }) from exc
    return design


def normalize_trajectory_design(
    value: Any, *, enforce_design_rules: bool = True
) -> Dict[str, Any]:
    """Validate a declared longitudinal trajectory design at its owner.

    The design vocabulary lives in the dependency-neutral contract so the Web
    projection and the benchmark protocol compiler seal the same authority; this
    wrapper only re-attributes its failures to the StudyContext boundary.
    """

    from easyicu.research_agent.contracts.trajectory_design import (
        TrajectoryDesignError,
        normalize_trajectory_design as _normalize,
    )

    try:
        return _normalize(value, enforce_design_rules=enforce_design_rules)
    except TrajectoryDesignError as exc:
        raise StudyContextError(
            {
                "error": exc.code,
                "field": exc.field,
                "detail": str(exc),
                "remediation_route": "agent_plan_revision",
                "requires_user_authorization": False,
            }
        ) from exc


def normalize_target_trial_design(
    value: Any, *, study_id: Optional[str]
) -> Dict[str, Any]:
    """Validate the study's target trial section at its planning owner.

    An approval is held to the event id the host mints for this study's
    click, so a section without its study cannot carry one.
    """

    from easyicu.research_agent.planning.target_trial_configuration import (
        TargetTrialDesignError,
        normalize_target_trial_design as _normalize,
    )

    try:
        design = _normalize(value, study_id=study_id)
    except TargetTrialDesignError as exc:
        raise StudyContextError(
            {"error": exc.code, "field": exc.field, "detail": str(exc)}
        ) from exc
    if design.get("approval") is not None and study_id is None:
        raise StudyContextError(
            {
                "error": "target_trial_approval_event_mismatch",
                "field": "target_trial_design.approval.approval_event_id",
            }
        )
    return design


def _stored_target_trial_design(value: Any, *, study_id: str) -> Dict[str, Any]:
    """A stored section, kept inspectable when a later contract refuses it.

    Execution validates it again and refuses what it cannot bind; the
    project list does not break or drop it.
    """

    try:
        return normalize_target_trial_design(value, study_id=study_id)
    except StudyContextError:
        return dict(value) if isinstance(value, Mapping) else {}


def normalize_sensitivity_specs(value: Any) -> List[Dict[str, Any]]:
    """Normalize typed user-reviewed sensitivities at the StudyContext owner."""

    try:
        specs = normalize_prespecified_sensitivities(value)
    except (TypeError, ValueError) as exc:
        raise StudyContextError(
            {
                "error": "study_sensitivity_specs_invalid",
                "field": "sensitivity_specs",
                "reason": str(exc)[:_MAX_NESTED_TEXT],
            }
        ) from exc
    return [spec.model_dump(mode="json") for spec in specs]


def validate_context_update(
    raw_context: Dict[str, Any],
    *,
    current_context: Optional[Mapping[str, Any]] = None,
    lifecycle_write: bool = True,
    _server_cohort_eligibility_authority_write: bool = False,
    _server_concept_selection_authority_write: bool = False,
    _server_causal_trial_reading_write: bool = False,
    _server_study_family_reading_write: bool = False,
    _server_quick_answer_handoff_write: bool = False,
    _server_question_wording_write: bool = False,
    _server_design_variance_basis_write: bool = False,
    _server_skill_attachments_write: bool = False,
    _server_demo_planning_authority_write: bool = False,
) -> Dict[str, Any]:
    """Validate and normalize one proposed update without mutating the store.

    Conversational callers need to distinguish a rejected proposal from an
    authorized mutation.  In particular, a one-use host grant must not be
    consumed merely because a typed sensitivity row is malformed.  This owner
    preview applies the same normalizers and cross-field scientific contracts
    as :func:`upsert_context`; the subsequent write still performs revision
    checking and validates again under the store lock.

    A host-written concept-selection receipt echoed unchanged is accepted here
    as it is by :func:`upsert_context` (B30: a launch-staged landmark patch
    carried the receipt it merged from the stored confirmations, and the
    host refused its own echo); a created, flipped or dropped one fails closed.
    """

    client_concept_selection_authority: Dict[str, Any] = {}
    if not _server_concept_selection_authority_write and isinstance(raw_context, dict):
        raw_context, client_concept_selection_authority = (
            _split_client_concept_selection_authority(raw_context)
        )
    patch = _sanitize_patch(
        raw_context,
        allow_skill_attachments=_server_skill_attachments_write,
        allow_demo_planning_authority=_server_demo_planning_authority_write,
        allow_cohort_eligibility_authority=(
            _server_cohort_eligibility_authority_write
        ),
        allow_concept_selection_authority=(
            _server_concept_selection_authority_write
        ),
        allow_causal_trial_reading=_server_causal_trial_reading_write,
        allow_study_family_reading=_server_study_family_reading_write,
        allow_quick_answer_handoff=_server_quick_answer_handoff_write,
        allow_question_wording=_server_question_wording_write,
        allow_design_variance_basis=_server_design_variance_basis_write,
    )
    current = dict(current_context or {})
    if current and not lifecycle_write:
        for field in ("current_stage", "last_route", "active_job_id"):
            patch.pop(field, None)
    elif not current and not lifecycle_write and patch.get("active_job_id"):
        raise StudyContextError(
            {
                "error": "study_context_lifecycle_field_forbidden",
                "field": "active_job_id",
            }
        )

    if not _server_concept_selection_authority_write:
        _carry_forward_concept_selection_authority(
            patch, current, client_concept_selection_authority
        )
    candidate = dict(current)
    candidate.update(patch)
    _apply_attached_setup(patch, candidate, current)
    candidate.update(patch)
    if "question" in patch or "execution_concepts" in patch:
        _exposure_aggregation_contract(candidate, patch)
    _validate_covariate_decision_contract(candidate)
    _validate_analysis_dependence_contract(candidate)
    if "time_window" in patch:
        _validate_materialization_window_contract(candidate)
    return patch


def _apply_attached_setup(patch: Dict[str, Any], candidate: Mapping[str, Any], previous=None) -> None:
    try:
        patch.update(apply_skill_setup(candidate, previous))
        patch.update(apply_mention_setup(candidate))
    except ExtensionRegistryError as exc:
        field = "mentioned_objects" if exc.code.startswith("mention_") else "attached_skills"
        raise StudyContextError({"error": exc.code, "field": field}) from exc


def _default_context(context_id: str, timestamp: str) -> Dict[str, Any]:
    return {
        "id": context_id,
        "revision": 0,
        "title": "",
        "question": "",
        "purpose": "",
        "data_source": None,
        "crossdb_selection": {},
        "cohort": {},
        "modules": [],
        "outcome": "",
        "primary_exposure": "",
        "covariates": [],
        "covariate_selection": "planner_selectable",
        "covariate_authority": None,
        "covariate_rationales": {},
        "covariate_temporal_roles": {},
        "covariate_operationalizations": {},
        "execution_concepts": {},
        "analysis_design": {},
        "trajectory_design": {},
        "target_trial_design": {},
        "causal_trial_reading": None,
        "study_family_reading": None,
        STUDY_FAMILY_PIN_FIELD: None,
        QUESTION_FAMILY_CHECK_FIELD: None,
        "question_wording": None,
        "design_variance_basis": None,
        "sensitivity_specs": [],
        "time_window": {},
        "comparator": "",
        "export_format": "",
        "analysis_goal": "",
        "current_stage": "plan",
        "last_route": "entry",
        "active_job_id": None,
        "confirmations": {},
        "cohort_eligibility_authority": {},
        "idea_handoff": {},
        "literature_authority": {},
        "created_at": timestamp,
        "updated_at": timestamp,
    }


def _sanitize_patch(
    raw: Any,
    *,
    allow_literature_authority: bool = False,
    allow_demo_planning_authority: bool = False,
    allow_cohort_eligibility_authority: bool = False,
    allow_concept_selection_authority: bool = False,
    allow_target_trial_design: bool = False,
    allow_causal_trial_reading: bool = False,
    allow_study_family_reading: bool = False,
    allow_skill_attachments: bool = False,
    allow_quick_answer_handoff: bool = False,
    allow_question_wording: bool = False,
    allow_design_variance_basis: bool = False,
    allow_plan_deliverables: bool = False,
    allow_covariate_omissions: bool = False,
) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise StudyContextError({"error": "study_context_body_required"})
    _enforce_context_budget(raw)
    _reject_row_level_metadata(raw)
    unknown = sorted(set(raw) - _CONTEXT_FIELDS)
    if unknown:
        raise StudyContextError(
            {"error": "unknown_study_context_fields", "fields": unknown}
        )

    patch: Dict[str, Any] = {}
    if "plan_deliverables" in raw:
        if not allow_plan_deliverables:
            raise StudyContextError({"error": "plan_deliverables_review_required"})
        from easyicu.research_agent.contracts.product_files import PlanDeliverables

        value = raw["plan_deliverables"]
        try:
            selection = PlanDeliverables.model_validate(value) if value is not None else None
            if selection is not None and (not selection.confirmed or selection.source == "detector_prefill"):
                raise ValueError("Only confirmed deliverables may be saved.")
            patch["plan_deliverables"] = selection.model_dump(mode="json") if selection else None
        except ValueError as exc:
            raise StudyContextError({"error": "plan_deliverables_invalid"}) from exc
    if "quick_answer_handoff" in raw:
        if not allow_quick_answer_handoff:
            raise StudyContextError({"error": "quick_handoff_server_owned"})
        from easyicu.webserver.quick_answer.contracts import StudyHandoff

        try:
            value = raw["quick_answer_handoff"]
            patch["quick_answer_handoff"] = StudyHandoff.model_validate(value).model_dump(mode="json") if value else None
        except ValueError as exc:
            raise StudyContextError({"error": "quick_handoff_invalid"}) from exc
    if "mentioned_objects" in raw:
        if not allow_skill_attachments:
            raise StudyContextError({"error": "mention_server_owned", "field": "mentioned_objects"})
        try:
            patch["mentioned_objects"] = resolved_payload(raw["mentioned_objects"] or [])
        except ExtensionRegistryError as exc:
            raise StudyContextError({"error": exc.code, "field": "mentioned_objects"}) from exc
    if "attached_skills" in raw:
        if not allow_skill_attachments:
            raise StudyContextError({"error": "skill_attachment_server_owned", "field": "attached_skills"})
        try:
            patch["attached_skills"] = attachment_payload(raw["attached_skills"] or [])
        except ExtensionRegistryError as exc:
            raise StudyContextError({"error": exc.code, "field": "attached_skills"}) from exc
    if "id" in raw and raw.get("id"):
        patch["id"] = _identifier(raw.get("id"), field="id")
    for field, max_length in _TEXT_LIMITS.items():
        if field in raw:
            patch[field] = _text(raw.get(field), field=field, max_length=max_length)
    if "unconfirmed_outcome" in raw:
        if not allow_question_wording:
            raise StudyContextError({"error": "study_unconfirmed_outcome_server_owned", "field": "unconfirmed_outcome"})
        patch["unconfirmed_outcome"] = _text(raw.get("unconfirmed_outcome"), field="unconfirmed_outcome", max_length=500)
    if "confirmed_outcome_scope" in raw:
        if not allow_question_wording:
            raise StudyContextError({
                "error": "study_confirmed_outcome_scope_server_owned", "field": "confirmed_outcome_scope",
            })
        patch["confirmed_outcome_scope"] = _schema_object(
            raw["confirmed_outcome_scope"], field="confirmed_outcome_scope",
            schema=dict.fromkeys(("concept", "definition", "confirmed_by", "basis", "capability_record", "reason"), "text"),
        )
    if "primary_exposure_concept" in raw:
        if not allow_question_wording:
            raise StudyContextError({
                "error": "study_primary_exposure_concept_server_owned", "field": "primary_exposure_concept",
            })
        patch["primary_exposure_concept"] = (
            _identifier(raw["primary_exposure_concept"], field="primary_exposure_concept")
            if raw["primary_exposure_concept"] is not None else None
        )
    if "data_source" in raw:
        patch["data_source"] = _data_source(raw.get("data_source"))
    if "demo_planning_authority_ref" in raw:
        if not allow_demo_planning_authority:
            raise StudyContextError({"error": "demo_planning_authority_server_owned"})
        ref = str(raw.get("demo_planning_authority_ref") or "")
        if ref and not re.fullmatch(r"[a-f0-9]{64}", ref):
            raise StudyContextError({"error": "demo_planning_authority_invalid"})
        patch["demo_planning_authority_ref"] = ref
    if "crossdb_selection" in raw:
        patch["crossdb_selection"] = _crossdb_selection(
            raw.get("crossdb_selection")
        )
    if "modules" in raw:
        patch["modules"] = _modules(raw.get("modules"))
    if "covariates" in raw:
        patch["covariates"] = _text_list(
            raw.get("covariates"), field="covariates", max_length=160
        )
    if "covariate_selection" in raw:
        selection = _identifier(
            raw.get("covariate_selection"),
            field="covariate_selection",
            default="planner_selectable",
        )
        if selection not in _COVARIATE_SELECTIONS:
            raise StudyContextError(
                {
                    "error": "study_covariate_selection_invalid",
                    "field": "covariate_selection",
                    "allowed": sorted(_COVARIATE_SELECTIONS),
                }
            )
        patch["covariate_selection"] = selection
    if "covariate_authority" in raw:
        raw_authority = raw.get("covariate_authority")
        authority = (
            _identifier(raw_authority, field="covariate_authority")
            if raw_authority is not None
            else None
        )
        if authority is not None and authority not in _COVARIATE_AUTHORITIES:
            raise StudyContextError(
                {
                    "error": "study_covariate_authority_invalid",
                    "field": "covariate_authority",
                    "allowed": sorted(_COVARIATE_AUTHORITIES),
                }
            )
        patch["covariate_authority"] = authority
    if "covariate_rationales" in raw:
        patch["covariate_rationales"] = normalize_covariate_rationales(
            raw.get("covariate_rationales")
        )
    if "covariate_temporal_roles" in raw:
        patch["covariate_temporal_roles"] = normalize_covariate_temporal_roles(
            raw.get("covariate_temporal_roles")
        )
    if "covariate_operationalizations" in raw:
        patch["covariate_operationalizations"] = (
            normalize_covariate_operationalizations(
                raw.get("covariate_operationalizations")
            )
        )
    if COVARIATE_OPERATIONALIZATION_OMISSIONS in raw:
        field = COVARIATE_OPERATIONALIZATION_OMISSIONS
        if not allow_covariate_omissions:
            raise StudyContextError({"error": "study_covariate_omissions_server_owned", "field": field})
        omissions = raw[field]
        if omissions is None:
            omissions = {}
        if (
            not isinstance(omissions, dict)
            or len(omissions) > _MAX_COLLECTION_ITEMS
            or any(
                not isinstance(reason, str)
                or reason not in COVARIATE_OPERATIONALIZATION_OMISSION_REASONS
                for reason in omissions.values()
            )
        ):
            raise StudyContextError({"error": "study_covariate_omissions_invalid", "field": field})
        patch[field] = {
            _text(name, field=field, max_length=160): reason
            for name, reason in omissions.items()
        }
    if "execution_concepts" in raw:
        patch["execution_concepts"] = normalize_execution_concepts(
            raw.get("execution_concepts")
        )
    if "analysis_design" in raw:
        patch["analysis_design"] = normalize_analysis_design(
            raw.get("analysis_design")
        )
    if "trajectory_design" in raw:
        patch["trajectory_design"] = normalize_trajectory_design(
            raw.get("trajectory_design")
        )
    if "target_trial_design" in raw:
        if not allow_target_trial_design:
            raise StudyContextError(
                {
                    "error": "study_target_trial_design_server_owned",
                    "field": "target_trial_design",
                }
            )
        patch["target_trial_design"] = normalize_target_trial_design(
            raw.get("target_trial_design"), study_id=patch.get("id")
        )
    if "causal_trial_reading" in raw:
        # The host reads it from the question (``causal_trial_design``).
        if not allow_causal_trial_reading:
            raise StudyContextError(
                {
                    "error": "study_causal_trial_reading_server_owned",
                    "field": "causal_trial_reading",
                }
            )
        try:
            patch["causal_trial_reading"] = normalize_causal_trial_reading(
                raw.get("causal_trial_reading")
            )
        except ValueError as exc:
            raise StudyContextError(
                {
                    "error": "study_causal_trial_reading_invalid",
                    "field": "causal_trial_reading",
                    "reason": str(exc),
                }
            ) from exc
    if "study_family_reading" in raw:
        # The host reads it from the question (``study_family_design``).
        if not allow_study_family_reading:
            raise StudyContextError(
                {
                    "error": "study_family_reading_server_owned",
                    "field": "study_family_reading",
                }
            )
        try:
            patch["study_family_reading"] = normalize_study_family_reading(
                raw.get("study_family_reading")
            )
        except ValueError as exc:
            raise StudyContextError(
                {
                    "error": "study_family_reading_invalid",
                    "field": "study_family_reading",
                    "reason": str(exc),
                }
            ) from exc
    if STUDY_FAMILY_PIN_FIELD in raw:
        # The host remembers the family of an approved plan (``study_family_pin``).
        if not allow_study_family_reading:
            raise StudyContextError(
                {"error": "study_family_pin_server_owned", "field": STUDY_FAMILY_PIN_FIELD}
            )
        try:
            patch[STUDY_FAMILY_PIN_FIELD] = normalize_study_family_pin(
                raw.get(STUDY_FAMILY_PIN_FIELD)
            )
        except ValueError as exc:
            raise StudyContextError(
                {
                    "error": "study_family_pin_invalid",
                    "field": STUDY_FAMILY_PIN_FIELD,
                    "reason": str(exc),
                }
            ) from exc
    if QUESTION_FAMILY_CHECK_FIELD in raw:
        # The host checks the conversation's statement (``question_family_check``),
        # a family reading like the one above.
        if not allow_study_family_reading:
            raise StudyContextError(
                {
                    "error": "question_family_check_server_owned",
                    "field": QUESTION_FAMILY_CHECK_FIELD,
                }
            )
        try:
            patch[QUESTION_FAMILY_CHECK_FIELD] = normalize_question_family_check(
                raw.get(QUESTION_FAMILY_CHECK_FIELD)
            )
        except ValueError as exc:
            raise StudyContextError(
                {
                    "error": "question_family_check_invalid",
                    "field": QUESTION_FAMILY_CHECK_FIELD,
                    "reason": str(exc),
                }
            ) from exc
    if "question_wording" in raw:
        if not allow_question_wording:
            raise StudyContextError({
                "error": "study_question_wording_server_owned", "field": "question_wording",
            })
        try:
            patch["question_wording"] = normalize_question_wording(raw.get("question_wording"))
        except ValueError as exc:
            raise StudyContextError({
                "error": "study_question_wording_invalid", "field": "question_wording",
            }) from exc
    from easyicu.research_agent.planning.adjustment_authority import (
        STATED_VARIABLE_FIELDS, normalize_stated_variables,
    )

    for field in STATED_VARIABLE_FIELDS:
        if field not in raw:
            continue
        if not allow_question_wording:
            raise StudyContextError({
                "error": f"study_{field}_server_owned", "field": field,
            })
        try:
            patch[field] = normalize_stated_variables(raw[field])
        except ValueError as exc:
            raise StudyContextError({
                "error": f"study_{field}_invalid", "field": field,
            }) from exc
    from easyicu.webserver.unread_stated_variables import (
        UNREAD_STATED_VARIABLES_FIELD, normalize_unread_stated_variables,
    )

    if UNREAD_STATED_VARIABLES_FIELD in raw:
        # Written by the save tool with the readings it could not record.
        if not allow_question_wording:
            raise StudyContextError({
                "error": "study_stated_variables_unread_server_owned",
                "field": UNREAD_STATED_VARIABLES_FIELD,
            })
        try:
            patch[UNREAD_STATED_VARIABLES_FIELD] = normalize_unread_stated_variables(
                raw[UNREAD_STATED_VARIABLES_FIELD]
            )
        except ValueError as exc:
            raise StudyContextError({
                "error": "study_stated_variables_unread_invalid",
                "field": UNREAD_STATED_VARIABLES_FIELD,
            }) from exc
    if "design_variance_basis" in raw:
        # The host records it with the design (``study_family_design``).
        if not allow_design_variance_basis:
            raise StudyContextError(
                {
                    "error": "design_variance_basis_server_owned",
                    "field": "design_variance_basis",
                }
            )
        try:
            patch["design_variance_basis"] = normalize_design_variance_basis(
                raw.get("design_variance_basis")
            )
        except ValueError as exc:
            raise StudyContextError(
                {
                    "error": "design_variance_basis_invalid",
                    "field": "design_variance_basis",
                    "reason": str(exc),
                }
            ) from exc
    if "sensitivity_specs" in raw:
        patch["sensitivity_specs"] = normalize_sensitivity_specs(
            raw.get("sensitivity_specs")
        )
    if "cohort" in raw:
        patch["cohort"] = _cohort(raw.get("cohort"))
    if "time_window" in raw:
        patch["time_window"] = _schema_object(
            raw.get("time_window"),
            field="time_window",
            schema=_TIME_WINDOW_SCHEMA,
        )
    if "confirmations" in raw:
        patch["confirmations"] = _confirmations(
            raw.get("confirmations"),
            allow_concept_selection_authority=allow_concept_selection_authority,
        )
    if "cohort_eligibility_authority" in raw:
        if not allow_cohort_eligibility_authority:
            raise StudyContextError(
                {
                    "error": "study_cohort_eligibility_authority_server_owned",
                    "field": "cohort_eligibility_authority",
                }
            )
        authority = _schema_object(
            raw.get("cohort_eligibility_authority"),
            field="cohort_eligibility_authority",
            schema=_COHORT_ELIGIBILITY_AUTHORITY_SCHEMA,
        )
        if authority:
            required = {
                "schema_version",
                "receipt_id",
                "decision_sha256",
                "cohort_scope_sha256",
                "primary_cohort_contract_sha256",
                "study_context_id",
                "study_context_revision",
                "selection_state",
                "option_id",
                "selection_mode",
                "repeated_admission_policy",
                "origin",
                "confirmed_by",
                "confirmed_actor_id_sha256",
                "session_id",
                "user_turn_id",
                "confirmation_event_schema_version",
                "selection_event_id",
                "one_use_grant_id",
                "confirmed_at",
                "stated_fields",
            }
            missing = sorted(required - set(authority))
            if missing:
                raise StudyContextError(
                    {
                        "error": "cohort_eligibility_authority_incomplete",
                        "field": "cohort_eligibility_authority",
                        "fields": missing,
                    }
                )
            for field in (
                "decision_sha256",
                "cohort_scope_sha256",
                "primary_cohort_contract_sha256",
                "confirmed_actor_id_sha256",
                "selection_event_id",
                "one_use_grant_id",
            ):
                digest = str(authority.get(field) or "")
                if not re.fullmatch(r"[a-f0-9]{64}", digest):
                    raise StudyContextError(
                        {
                            "error": "invalid_cohort_eligibility_authority_digest",
                            "field": f"cohort_eligibility_authority.{field}",
                        }
                    )
            revision = authority.get("study_context_revision")
            if (
                isinstance(revision, bool)
                or not isinstance(revision, int)
                or revision < 1
            ):
                raise StudyContextError(
                    {
                        "error": "invalid_cohort_eligibility_authority_revision",
                        "field": "cohort_eligibility_authority.study_context_revision",
                    }
                )
            if authority.get("selection_state") not in {"confirmed", "declined"}:
                raise StudyContextError(
                    {
                        "error": "invalid_cohort_eligibility_selection_state",
                        "field": "cohort_eligibility_authority.selection_state",
                    }
                )
            if authority.get("selection_mode") not in {
                "all_input_rows",
                "predicate_filtered",
            }:
                raise StudyContextError(
                    {
                        "error": "invalid_cohort_eligibility_selection_mode",
                        "field": "cohort_eligibility_authority.selection_mode",
                    }
                )
        patch["cohort_eligibility_authority"] = authority
    if "idea_handoff" in raw:
        handoff = _schema_object(
            raw.get("idea_handoff"),
            field="idea_handoff",
            schema=_IDEA_HANDOFF_SCHEMA,
        )
        digest = str(handoff.get("canonical_handoff_sha256") or "")
        if digest and not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise StudyContextError(
                {
                    "error": "invalid_idea_handoff_digest",
                    "field": "idea_handoff.canonical_handoff_sha256",
                }
            )
        prior_art_digest = str(handoff.get("prior_art_sha256") or "")
        if prior_art_digest and not re.fullmatch(r"[a-f0-9]{64}", prior_art_digest):
            raise StudyContextError(
                {
                    "error": "invalid_prior_art_handoff_digest",
                    "field": "idea_handoff.prior_art_sha256",
                }
            )
        prior_art_count = handoff.get("prior_art_result_count")
        if prior_art_count is not None and (
            isinstance(prior_art_count, bool)
            or not isinstance(prior_art_count, int)
            or prior_art_count < 0
        ):
            raise StudyContextError(
                {
                    "error": "invalid_prior_art_handoff_count",
                    "field": "idea_handoff.prior_art_result_count",
                }
            )
        for field in (
            "prior_art_adjudication_sha256",
            "source_feasibility_sha256",
            "idea_definition_sha256",
        ):
            value = str(handoff.get(field) or "")
            if value and not re.fullmatch(r"[a-f0-9]{64}", value):
                raise StudyContextError(
                    {
                        "error": "invalid_idea_handoff_digest",
                        "field": f"idea_handoff.{field}",
                    }
                )
        source_path_hash = str(handoff.get("source_path_hash") or "")
        if source_path_hash and not re.fullmatch(r"[a-f0-9]{16}", source_path_hash):
            raise StudyContextError(
                {
                    "error": "invalid_idea_handoff_source_hash",
                    "field": "idea_handoff.source_path_hash",
                }
            )
        patch["idea_handoff"] = handoff
    if "literature_authority" in raw:
        if not allow_literature_authority:
            raise StudyContextError(
                {
                    "error": "study_literature_authority_server_owned",
                    "field": "literature_authority",
                }
            )
        authority = _schema_object(
            raw.get("literature_authority"),
            field="literature_authority",
            schema=_LITERATURE_AUTHORITY_SCHEMA,
        )
        for field in ("receipt_sha256", "study_configuration_sha256"):
            digest = str(authority.get(field) or "")
            if digest and not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise StudyContextError(
                    {
                        "error": "invalid_literature_authority_digest",
                        "field": f"literature_authority.{field}",
                    }
                )
        for field in ("result_count", "study_context_revision"):
            number = authority.get(field)
            if number is not None and (
                isinstance(number, bool) or not isinstance(number, int) or number < 0
            ):
                raise StudyContextError(
                    {
                        "error": (
                            "invalid_literature_authority_count"
                            if field == "result_count"
                            else "invalid_literature_authority_revision"
                        ),
                        "field": f"literature_authority.{field}",
                    }
                )
        patch["literature_authority"] = authority
    for field, default in (("current_stage", "plan"), ("last_route", "entry")):
        if field in raw:
            patch[field] = _identifier(raw.get(field), field=field, default=default)
    if "active_job_id" in raw:
        value = raw.get("active_job_id")
        patch["active_job_id"] = (
            _identifier(value, field="active_job_id") if value else None
        )
    return patch


def _contexts_from_raw(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = raw.get("contexts") if isinstance(raw.get("contexts"), list) else []
    contexts: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        _enforce_context_budget(row)
        _reject_row_level_metadata(row)
        # Stored rows already carry every server-owned receipt; re-reading
        # them must not re-apply the client-write restrictions.
        patch = _sanitize_patch(
            {
                field: row[field]
                for field in _CONTEXT_FIELDS
                if field in row
                and field
                not in ("analysis_design", "trajectory_design", "target_trial_design")
            },
            allow_literature_authority=True,
            allow_demo_planning_authority=True,
            allow_cohort_eligibility_authority=True,
            allow_concept_selection_authority=True,
            allow_causal_trial_reading=True,
            allow_study_family_reading=True,
            allow_skill_attachments=True,
            allow_quick_answer_handoff=True,
            allow_question_wording=True,
            allow_design_variance_basis=True,
            allow_plan_deliverables=True,
            allow_covariate_omissions=True,
        )
        if "analysis_design" in row:
            # Historical contradictions must stay inspectable, not break the
            # project list or disappear through a fallback. New writes and
            # execution independently enforce the current semantic contract.
            patch["analysis_design"] = _normalize_analysis_design_shape(row["analysis_design"])
        if "trajectory_design" in row:
            # Same rule for the trajectory design: reading a stored project
            # keeps its shape without re-imposing the current cross-field
            # scientific rules, which a later revision may have tightened.
            patch["trajectory_design"] = normalize_trajectory_design(
                row["trajectory_design"], enforce_design_rules=False
            )
        if "target_trial_design" in row:
            patch["target_trial_design"] = _stored_target_trial_design(
                row["target_trial_design"], study_id=patch["id"]
            )
        context_id = patch.pop("id")
        created_at = (
            _text(row.get("created_at"), field="created_at", max_length=64) or _now()
        )
        context = _default_context(context_id, created_at)
        context.update(patch)
        from easyicu.webserver.pi_copilot.decision_records import (
            AGENT_TIMING_DECISION_FIELD, agent_timing_decision_record,
        )

        timing_record = agent_timing_decision_record(row)
        if timing_record is not None:
            context[AGENT_TIMING_DECISION_FIELD] = timing_record
        revision = row.get("revision", 0)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise StudyContextError({"error": "study_context_store_invalid"})
        context["revision"] = revision
        context["updated_at"] = (
            _text(row.get("updated_at"), field="updated_at", max_length=64)
            or created_at
        )
        contexts.append(context)
    return contexts


def _exposure_aggregation_contract(context: Dict[str, Any], patch: Dict[str, Any]) -> None:
    """The stored exposure operation never contradicts the one the question states (B31).

    「暴露只取入科时的首次乳酸，不使用 24 小时峰值」 was answered "switching to the
    first value" while the conversation wrote ``max``.  A write that sets an
    operation the question's own words contradict is refused with both
    readings; one the question has just superseded is dropped, so the
    question's words decide at launch.  A question that states no operation
    for the concept leaves the stored one alone.
    """

    execution = context.get("execution_concepts")
    if not isinstance(execution, dict):
        return
    concept = str(execution.get("primary_exposure") or "")
    written = str(execution.get("primary_exposure_aggregation") or "")
    question = str(context.get("question") or "")
    if not (concept and written and question.strip()):
        return
    from easyicu.webserver.study_intent import explicit_exposure_aggregation

    stated = explicit_exposure_aggregation(question, concept_id=concept)
    if stated is None or stated.aggregation == written:
        return
    patched = patch.get("execution_concepts")
    if isinstance(patched, dict) and patched.get("primary_exposure_aggregation"):
        raise StudyContextError(
            {
                "error": "study_exposure_aggregation_conflicts_question",
                "field": "execution_concepts.primary_exposure_aggregation",
                "concept": concept,
                "written": written,
                "stated": stated.aggregation,
                "stated_words": stated.evidence,
            }
        )
    kept = {key: value for key, value in execution.items() if key != "primary_exposure_aggregation"}
    context["execution_concepts"] = kept
    patch["execution_concepts"] = dict(kept)


def _validate_covariate_decision_contract(context: Dict[str, Any]) -> None:
    roster = set(context.get("covariates") or [])
    rationale_keys = set((context.get("covariate_rationales") or {}).keys())
    temporal_keys = set((context.get("covariate_temporal_roles") or {}).keys())
    operational_keys = set(
        (context.get("covariate_operationalizations") or {}).keys()
    )
    unbound = sorted((rationale_keys | temporal_keys | operational_keys) - roster)
    if unbound:
        raise StudyContextError(
            {
                "error": "study_covariate_decision_roster_mismatch",
                "field": "covariate_rationales",
                "unbound": unbound,
            }
        )
    if context.get("covariate_selection") != "exact" and (
        rationale_keys
        or temporal_keys
        or operational_keys
        or context.get("covariate_authority") is not None
    ):
        raise StudyContextError(
            {
                "error": "study_covariate_authority_requires_exact_roster",
                "field": "covariate_selection",
            }
        )


def _stale_causal_trial_reading(context: Mapping[str, Any]) -> bool:
    """Whether a stored reading no longer explains the study's causal design.

    The reading says why the host recorded a causal design, in the question's
    words.  Once the design is no longer causal, or the question no longer
    holds those words, it explains nothing: it is cleared in the same write,
    and the design stays as it is.
    """

    reading = context.get("causal_trial_reading")
    if not reading:
        return False
    design = context.get("analysis_design")
    family = design.get("analysis_family") if isinstance(design, Mapping) else None
    return family != "causal_inference" or not reading_rests_on(
        reading, context.get("question")
    )


def _stale_study_family_reading(context: Mapping[str, Any]) -> bool:
    """Whether a stored family reading no longer says anything of the design.

    A reading the host recorded with a design explains that design while the
    design states its family; one recorded with a conflict shows it while the
    design states the other family.  Once that no longer holds, or the
    question no longer holds the reading's words, it is cleared in the same
    write, and the design stays as it is.
    """

    reading = context.get("study_family_reading")
    if not reading:
        return False
    if not family_reading_rests_on(reading, context.get("question")):
        return True
    design = context.get("analysis_design")
    family = design.get("analysis_family") if isinstance(design, Mapping) else None
    conflict = reading.get("conflict")
    if isinstance(conflict, Mapping):
        return family != conflict.get("design_family")
    return family != reading.get("family")


def analysis_design_reads_patient_grouping(design: Mapping[str, Any]) -> bool:
    """Whether a design's inference reads the verified patient grouping.

    Cluster-robust variance clusters by its unit, and a bootstrap with a
    cluster unit resamples patients, each with all their stays; the launch
    resolves the grouping for either and refuses any unit but the patient.
    """

    estimator = str(design.get("variance_estimator") or "").strip()
    return estimator == "cluster_robust" or (
        estimator == "bootstrap" and bool(str(design.get("cluster_unit") or "").strip())
    )


def analysis_dependence_finding(context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return one owner-issued conflict between cohort and inference authority.

    A stay-level model may treat rows as independent only when the configured
    cohort removes repeat ICU stays. If repeat stays are explicitly retained,
    ordinary model-based and heteroskedasticity-robust variance do not close
    within-patient dependence, nor does a bootstrap of stays; the only
    currently expressible closure is a patient-clustered estimator --
    cluster-robust variance, or for causal inference, whose suite computes a
    bootstrap, one that resamples patients. This function chooses no design. It
    prevents prose or an executor limitation from weakening a user-owned
    commitment.
    """

    raw_design = context.get("analysis_design")
    design = raw_design if isinstance(raw_design, dict) else {}
    raw_cohort = context.get("cohort")
    cohort = raw_cohort if isinstance(raw_cohort, dict) else {}
    if (
        not design
        or design.get("analysis_unit") != "icu_stay"
        or cohort.get("exclude_readmissions") is not False
        or design.get("variance_estimator") == "none_counts_only"
    ):
        return None
    if (
        design.get("variance_estimator") in {"cluster_robust", "bootstrap"}
        and design.get("cluster_unit") == "patient"
    ):
        return None
    causal = design.get("analysis_family") == "causal_inference"
    return {
        "error": "study_repeated_stay_dependence_unaddressed",
        "field": "analysis_design",
        "analysis_unit": "icu_stay",
        "exclude_readmissions": False,
        "required_design": {
            "variance_estimator": "bootstrap" if causal else "cluster_robust",
            "cluster_unit": "patient",
        },
        "alternative": (
            "set cohort.exclude_readmissions=true in a new "
            "user-authorized revision"
        ),
    }


def materialization_window_finding(
    context: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Return a conflict between Web wording and the executable outer window.

    ``time_window`` is the physical feature-materialization window.  The
    current cohort materializer interprets its numeric offsets from ICU
    admission.  A phenotype's clinical time zero (for example an event onset)
    comes from the concept owner, while a whole-stay outcome keeps its own
    outcome semantics.  Treating either of those as this physical anchor would
    silently execute different science from the conversation.

    Missing fields are allowed while a conversation is incomplete.  This
    finding covers only an explicit, unsupported commitment so legacy partial
    contexts remain readable and the workflow can ask for the missing slot.
    """

    raw_window = context.get("time_window")
    window = raw_window if isinstance(raw_window, dict) else {}
    raw_anchor = str(window.get("anchor") or "").strip()
    if not raw_anchor:
        return None
    normalized = re.sub(
        r"\s+",
        " ",
        raw_anchor.lower().replace("-", " ").replace("_", " "),
    ).strip()
    if normalized in {"icu admission", "admission"}:
        return None
    return {
        "error": "study_materialization_window_anchor_unsupported",
        "field": "time_window.anchor",
        "configured_anchor": raw_anchor,
        "supported_anchor": "icu_admission",
        "window_role": "outer_observation_window",
        "clinical_definition_anchor_owner": "concept_clinical_contract",
        "outcome_horizon_owner": "execution_concepts.outcome",
    }


def _validate_analysis_dependence_contract(context: Dict[str, Any]) -> None:
    finding = analysis_dependence_finding(context)
    if finding is not None:
        raise StudyContextError(finding)


def _validate_materialization_window_contract(context: Dict[str, Any]) -> None:
    finding = materialization_window_finding(context)
    if finding is not None:
        raise StudyContextError(finding)


def list_contexts() -> Dict[str, Any]:
    with _LOCK:
        raw = _read_raw()
        contexts = _contexts_from_raw(raw)
        listed = contexts[:_MAX_LISTED_CONTEXTS]
        active_id = raw.get("active_id")
        if active_id and not any(row.get("id") == active_id for row in listed):
            active_row = next(
                (row for row in contexts if row.get("id") == active_id), None
            )
            if active_row is not None and listed:
                listed[-1] = active_row
        return {
            "contexts": listed,
            "active_id": active_id,
        }


def get_context(context_id: str) -> Optional[Dict[str, Any]]:
    clean_id = _identifier(context_id, field="id")
    with _LOCK:
        for context in _contexts_from_raw(_read_raw()):
            if context.get("id") == clean_id:
                return context
    return None


def get_contexts(context_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Return selected contexts with one bounded store read."""
    clean_ids = {_identifier(value, field="id") for value in context_ids}
    if not clean_ids:
        return {}
    with _LOCK:
        return {
            str(context.get("id")): context
            for context in _contexts_from_raw(_read_raw())
            if context.get("id") in clean_ids
        }


def existing_context_ids(context_ids: List[str]) -> set[str]:
    """Return existing identifiers with one bounded store read."""
    return set(get_contexts(context_ids))


def get_active_context() -> Optional[Dict[str, Any]]:
    with _LOCK:
        raw = _read_raw()
        active_id = raw.get("active_id")
        if not active_id:
            return None
        return next(
            (
                context
                for context in _contexts_from_raw(raw)
                if context.get("id") == active_id
            ),
            None,
        )


def _split_client_concept_selection_authority(
    raw_context: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Separate echoed server-owned concept-selection receipts from a client patch.

    Browser owners persist the complete ``confirmations`` map they loaded, so
    a receipt the host wrote earlier legitimately comes back unchanged. Those
    keys are validated against the stored row inside the write lock instead
    of being rejected up front; only the remaining keys go through the
    ordinary client sanitizer.
    """

    from easyicu.concept.selection_policy import is_concept_selection_authority_key

    confirmations = raw_context.get("confirmations")
    if not isinstance(confirmations, dict):
        return raw_context, {}
    client_authority: Dict[str, Any] = {}
    remaining: Dict[str, Any] = {}
    for key, value in confirmations.items():
        if is_concept_selection_authority_key(str(key)):
            client_authority[str(key)] = value
        else:
            remaining[key] = value
    if not client_authority:
        return raw_context, {}
    return {**raw_context, "confirmations": remaining}, client_authority


def _carry_forward_concept_selection_authority(
    patch: Dict[str, Any],
    current: Optional[Mapping[str, Any]],
    client_authority: Mapping[str, Any],
) -> None:
    """Keep host-written concept-selection receipts across client writes.

    A client may echo a stored receipt verbatim, but it can neither create,
    flip, nor drop one: any differing echo fails closed, and a client patch
    that omits the receipt still carries the stored value forward.
    """

    from easyicu.concept.selection_policy import is_concept_selection_authority_key

    stored = {
        key: value
        for key, value in (((current or {}).get("confirmations")) or {}).items()
        if is_concept_selection_authority_key(str(key))
    }
    for key, value in client_authority.items():
        if key not in stored or stored[key] is not value:
            raise StudyContextError(
                {
                    "error": "study_concept_selection_authority_server_owned",
                    "field": f"confirmations.{key}",
                }
            )
    if stored and "confirmations" in patch:
        patch["confirmations"] = {**patch["confirmations"], **stored}


def upsert_context(
    raw_context: Dict[str, Any],
    *,
    active: bool = True,
    expected_revision: Optional[int] = None,
    require_revision: bool = False,
    lifecycle_write: bool = True,
    _server_literature_authority_write: bool = False,
    _server_demo_planning_authority_write: bool = False,
    _server_cohort_eligibility_authority_write: bool = False,
    _server_concept_selection_authority_write: bool = False,
    _server_target_trial_design_write: bool = False,
    _server_causal_trial_reading_write: bool = False,
    _server_study_family_reading_write: bool = False,
    _server_quick_answer_handoff_write: bool = False,
    _server_question_wording_write: bool = False,
    _server_design_variance_basis_write: bool = False,
    _server_plan_deliverables_write: bool = False,
    _server_covariate_omissions_write: bool = False,
    _server_population_missing_policy_write: bool = False,
    _server_agent_landmark_decision: bool = False,
    _server_skill_attachments_write: bool = False,
) -> Dict[str, Any]:
    client_concept_selection_authority: Dict[str, Any] = {}
    if not _server_concept_selection_authority_write and isinstance(raw_context, dict):
        raw_context, client_concept_selection_authority = (
            _split_client_concept_selection_authority(raw_context)
        )
    patch = _sanitize_patch(
        raw_context,
        allow_skill_attachments=_server_skill_attachments_write,
        allow_literature_authority=_server_literature_authority_write,
        allow_demo_planning_authority=_server_demo_planning_authority_write,
        allow_cohort_eligibility_authority=(
            _server_cohort_eligibility_authority_write
        ),
        allow_concept_selection_authority=(
            _server_concept_selection_authority_write
        ),
        allow_target_trial_design=_server_target_trial_design_write,
        allow_causal_trial_reading=_server_causal_trial_reading_write,
        allow_study_family_reading=_server_study_family_reading_write,
        allow_quick_answer_handoff=_server_quick_answer_handoff_write,
        allow_question_wording=_server_question_wording_write,
        allow_design_variance_basis=_server_design_variance_basis_write,
        allow_plan_deliverables=_server_plan_deliverables_write,
        allow_covariate_omissions=_server_covariate_omissions_write,
    )
    if expected_revision is not None and (
        isinstance(expected_revision, bool)
        or not isinstance(expected_revision, int)
        or expected_revision < 0
    ):
        raise StudyContextError(
            {
                "error": "invalid_study_context_revision",
                "expected": "non_negative_integer",
            }
        )
    with _LOCK:
        raw = _read_raw()
        contexts = _contexts_from_raw(raw)
        context_id = patch.pop("id", None) or f"study_{secrets.token_hex(8)}"
        current = next((row for row in contexts if row.get("id") == context_id), None)
        current_revision = int((current or {}).get("revision") or 0)
        if current is not None and require_revision and expected_revision is None:
            raise StudyContextError(
                {
                    "error": "study_context_revision_required",
                    "study_context_id": context_id,
                    "current_revision": current_revision,
                }
            )
        if current is not None and expected_revision is not None:
            if expected_revision != current_revision:
                raise StudyContextError(
                    {
                        "error": "study_context_revision_conflict",
                        "study_context_id": context_id,
                        "expected_revision": expected_revision,
                        "current_revision": current_revision,
                    }
                )
        elif current is None and expected_revision not in (None, 0):
            raise StudyContextError(
                {
                    "error": "study_context_revision_conflict",
                    "study_context_id": context_id,
                    "expected_revision": expected_revision,
                    "current_revision": None,
                }
            )
        if current is not None and not lifecycle_write:
            # Job lifecycle is server-owned. A stale browser metadata cache
            # must never clear a job pointer or roll back an authoritative
            # terminal stage; those fields move only through handoff/job APIs.
            for field in ("current_stage", "last_route", "active_job_id"):
                patch.pop(field, None)
        elif current is None and not lifecycle_write and patch.get("active_job_id"):
            raise StudyContextError(
                {
                    "error": "study_context_lifecycle_field_forbidden",
                    "field": "active_job_id",
                }
            )
        if not _server_concept_selection_authority_write:
            _carry_forward_concept_selection_authority(
                patch, current, client_concept_selection_authority
            )
        if current and "question" in patch and patch["question"] != current.get("question") and current.get("plan_deliverables"):
            patch["plan_deliverables"] = None
        proposed_context = {**dict(current or {}), **patch}
        if not _server_population_missing_policy_write and (
            "confirmations" in patch or "question" in patch or "data_source" in patch
        ):
            from easyicu.research_agent.planning.population_spec import is_population_missing_policy_confirmation

            saved = {
                key: value for key, value in ((current or {}).get("confirmations") or {}).items()
                if is_population_missing_policy_confirmation(key)
            }
            confirmations = dict(proposed_context.get("confirmations") or {})
            for key, value in tuple(confirmations.items()):
                if not is_population_missing_policy_confirmation(key):
                    continue
                if saved.get(key) is not value:
                    raise StudyContextError({
                        "error": "study_population_missing_policy_server_owned",
                        "field": "confirmations",
                    })
                confirmations.pop(key)
            if current and all(current.get(field) == proposed_context.get(field) for field in ("question", "data_source")):
                confirmations.update(saved)
            if confirmations != proposed_context.get("confirmations"):
                patch["confirmations"] = proposed_context["confirmations"] = confirmations
        if (
            current and current.get(COVARIATE_OPERATIONALIZATION_OMISSIONS)
            and not _server_covariate_omissions_write
        ):
            omissions = current[COVARIATE_OPERATIONALIZATION_OMISSIONS]
            scope_fields = ("question", "data_source", "primary_exposure", "outcome", "covariate_selection")
            remaining = {
                name: reason for name, reason in omissions.items()
                if name not in (proposed_context.get("covariates") or ())
            }
            if any(current.get(field) != proposed_context.get(field) for field in scope_fields):
                remaining = {}
            if remaining != omissions:
                patch[COVARIATE_OPERATIONALIZATION_OMISSIONS] = remaining
                proposed_context[COVARIATE_OPERATIONALIZATION_OMISSIONS] = remaining
        _apply_attached_setup(
            patch, proposed_context,
            None if _server_skill_attachments_write and "question_family_check" in patch else current,
        )
        proposed_context.update(patch)
        if current and current.get("confirmed_outcome_scope") and "confirmed_outcome_scope" not in patch:
            if (
                any(proposed_context.get(field) != current.get(field) for field in ("question", "outcome", "unconfirmed_outcome"))
                or (proposed_context.get("execution_concepts") or {}).get("outcome")
                != current["confirmed_outcome_scope"].get("concept")
            ):
                patch["confirmed_outcome_scope"] = proposed_context["confirmed_outcome_scope"] = {}
        if (current and current.get("demo_planning_authority_ref")
                and not (_server_demo_planning_authority_write or _server_plan_deliverables_write)
                and scientific_configuration_sha256(current) != scientific_configuration_sha256(proposed_context)):
            patch["demo_planning_authority_ref"] = ""
            proposed_context["demo_planning_authority_ref"] = ""
        proposed_authority = patch.get("cohort_eligibility_authority")
        if isinstance(proposed_authority, dict) and proposed_authority:
            # The receipt owner validates the complete contract. Persistence
            # does not maintain a second, partial interpretation of it.
            from easyicu.webserver.pi_copilot import cohort_eligibility

            validation_context = {
                **proposed_context,
                "id": context_id,
                "revision": current_revision + 1,
            }
            try:
                cohort_eligibility.validate_authority_payload(
                    validation_context,
                    expected_revision=current_revision + 1,
                )
            except cohort_eligibility.CohortEligibilityAuthorityError as exc:
                raise StudyContextError(exc.detail) from exc
            except primary_cohort.PrimaryCohortContractError as exc:
                raise StudyContextError(
                    {"error": exc.code, "field": "cohort", **dict(exc.detail)}
                ) from exc
        elif current is not None and "cohort" in patch:
            current_authority = current.get("cohort_eligibility_authority")
            try:
                scope_changed = bool(
                    isinstance(current_authority, dict)
                    and current_authority
                    and cohort_eligibility_scope_sha256(current)
                    != cohort_eligibility_scope_sha256(proposed_context)
                )
            except primary_cohort.PrimaryCohortContractError as exc:
                raise StudyContextError(
                    {"error": exc.code, "field": "cohort", **dict(exc.detail)}
                ) from exc
            if scope_changed:
                # Eligibility consent is valid only for the exact cohort scope.
                # Clear it in the same CAS write that changes the cohort so an
                # old decision cannot authorize a new denominator.
                patch["cohort_eligibility_authority"] = {}
        timestamp = _now()
        context = (
            dict(current)
            if current is not None
            else _default_context(context_id, timestamp)
        )
        if current is not None and "literature_authority" not in patch:
            binding = current.get("literature_authority")
            binding = binding if isinstance(binding, dict) else {}
            authority_schema = str(
                binding.get("schema_version") or _LITERATURE_AUTHORITY_V3
            )
            current_scope = literature_search_scope_sha256(
                current,
                schema_version=authority_schema,
            )
            proposed_scope = literature_search_scope_sha256(
                {**current, **patch},
                schema_version=authority_schema,
            )
            if proposed_scope != current_scope:
                # A Web search receipt is authority only for the exact typed
                # retrieval scope that produced its queries. Clear it in the
                # same atomic write when that scope changes so a later Plan
                # can never inherit candidates retrieved for another topic.
                patch["literature_authority"] = {}
        if patch or current is None:
            context.update(patch)
            if _server_agent_landmark_decision:
                from easyicu.webserver.pi_copilot.decision_records import (
                    AGENT_TIMING_DECISION_FIELD, new_agent_timing_decision_record,
                )

                timing_record = new_agent_timing_decision_record(context, at=timestamp)
                if timing_record is not None:
                    context[AGENT_TIMING_DECISION_FIELD] = timing_record
            if context.get("primary_exposure_concept") and (
                not context.get("primary_exposure")
                or context["primary_exposure"] not in str(context.get("question") or "")
                or (current is not None and "primary_exposure" in patch
                    and patch["primary_exposure"] != current.get("primary_exposure")
                    and "primary_exposure_concept" not in patch)
            ):
                context["primary_exposure_concept"] = None
            if _stale_causal_trial_reading(context):
                context["causal_trial_reading"] = None
            if _stale_study_family_reading(context):
                context["study_family_reading"] = None
            check = context.get(QUESTION_FAMILY_CHECK_FIELD)
            if check and str(check.get("words") or "") not in str(context.get("question") or ""):
                context[QUESTION_FAMILY_CHECK_FIELD] = None
            handoff = context.get("quick_answer_handoff")
            if handoff and handoff["reading"]["question"] != context.get("question"):
                context["quick_answer_handoff"] = None
            wording = context.get("question_wording")
            if wording and wording.get("question_sha256") != question_sha256(str(context.get("question") or "")):
                context["question_wording"] = None
            for field in ("stated_adjustments", "stated_subgroups"):
                if context.get(field):
                    context[field] = [
                        item for item in context[field]
                        if item["words"] in str(context.get("question") or "")
                    ]
            if context.get("stated_variables_unread"):
                # Owed until its field records it or the question stops naming it.
                from easyicu.webserver.unread_stated_variables import pending_unread

                context["stated_variables_unread"] = pending_unread(context)
            if design_variance_basis_is_stale(context):
                context["design_variance_basis"] = None
            if "question" in patch or "execution_concepts" in patch:
                _exposure_aggregation_contract(context, patch)
            _validate_covariate_decision_contract(context)
            _validate_analysis_dependence_contract(context)
            if "time_window" in patch:
                _validate_materialization_window_contract(context)
            context["revision"] = current_revision + 1
            context["updated_at"] = timestamp
        _enforce_stored_row_budget(context)
        contexts = [row for row in contexts if row.get("id") != context_id]
        contexts.insert(0, context)
        active_id = context_id if active else raw.get("active_id")
        if len(contexts) > _MAX_STORED_CONTEXTS:
            raise StudyContextError(
                {
                    "error": "study_context_store_capacity_reached",
                    "max_contexts": _MAX_STORED_CONTEXTS,
                }
            )
        _write_raw(
            {
                "schema_version": 1,
                "updated_at": timestamp,
                "active_id": active_id,
                "contexts": contexts,
            }
        )
        return context


def bind_literature_authority(
    context_id: str,
    authority: Dict[str, Any],
    *,
    expected_revision: int,
) -> Dict[str, Any]:
    """Attach one server-issued literature receipt with revision CAS.

    Browser and model callers cannot populate this field through the generic
    metadata route.  The literature-authority owner creates the binding; this
    StudyContext owner alone commits it to the scientific configuration.
    """

    return upsert_context(
        {
            "id": _identifier(context_id, field="id"),
            "literature_authority": authority,
        },
        active=True,
        expected_revision=expected_revision,
        require_revision=True,
        lifecycle_write=False,
        _server_literature_authority_write=True,
    )


def _check_kept_target_trial_record(study_id: str, design: Mapping[str, Any]) -> None:
    """Require the host to keep the record ``design`` names, as the section names it.

    The section keeps the record's digest, not the record
    (``target_trial_records``): a section naming a record the host does not
    keep, or another one, is refused before it is written.
    """

    from easyicu.research_agent.planning.target_trial_configuration import (
        TargetTrialDesignError,
        load_target_trial_design,
    )
    from easyicu.webserver.target_trial_records import (
        TargetTrialRecordError,
        load_target_trial_record,
    )

    try:
        loaded = load_target_trial_design(design, study_id=study_id)
        if loaded is not None:
            loaded.check_record(
                load_target_trial_record(study_id, loaded.compile_sha256)
            )
    except TargetTrialRecordError as exc:
        raise StudyContextError(
            {"error": exc.code, "field": "target_trial_design.compile_sha256"}
        ) from exc
    except TargetTrialDesignError as exc:
        raise StudyContextError(
            {"error": exc.code, "field": exc.field, "detail": str(exc)}
        ) from exc


def bind_target_trial_design(
    context_id: str,
    design: Mapping[str, Any],
    *,
    expected_revision: int,
) -> Dict[str, Any]:
    """Commit the trial the host compiled for the study's card, or clear it.

    ``design`` names the record the host keeps for the study by its digest,
    with the lines the record lists, without an approval: the approval is the
    researcher's own click (:func:`record_target_trial_approval`), and no
    other write carries one.  ``{}`` clears the section.  The host compiles in
    the background, so the write leaves the active study as it is.
    """

    if isinstance(design, Mapping) and design.get("approval") is not None:
        raise StudyContextError(
            {
                "error": "target_trial_approval_click_only",
                "field": "target_trial_design.approval",
            }
        )
    clean_id = _identifier(context_id, field="id")
    if get_context(clean_id) is None:
        raise StudyContextError(
            {"error": "study_context_not_found", "study_context_id": clean_id}
        )
    _check_kept_target_trial_record(clean_id, design)
    return upsert_context(
        {"id": clean_id, "target_trial_design": dict(design)},
        active=False,
        expected_revision=expected_revision,
        require_revision=True,
        lifecycle_write=False,
        _server_target_trial_design_write=True,
    )


def record_target_trial_approval(
    context_id: str,
    *,
    confirmed_compile_sha256: str,
    n_lines_confirmed: int,
    expected_revision: int,
) -> Dict[str, Any]:
    """Record the researcher's click on the card showing one compile record.

    The host mints the event id from the study, the record's digest, the
    lines confirmed and the time of the click.  The click must be on the
    record the study names, which the host keeps and can approve, and
    confirm every line it lists.
    """

    from easyicu.research_agent.planning.target_trial_configuration import (
        target_trial_approval_event_id,
    )

    clean_id = _identifier(context_id, field="id")
    current = get_context(clean_id)
    if current is None:
        raise StudyContextError(
            {"error": "study_context_not_found", "study_context_id": clean_id}
        )
    design = current.get("target_trial_design")
    design = dict(design) if isinstance(design, Mapping) else {}
    if not design or design.get("compile_sha256") != confirmed_compile_sha256:
        raise StudyContextError(
            {
                "error": "target_trial_approval_record_mismatch",
                "field": "target_trial_design.compile_sha256",
            }
        )
    confirmed_at = _now()
    design["approval"] = {
        "approval_event_id": target_trial_approval_event_id(
            study_id=clean_id,
            compile_sha256=confirmed_compile_sha256,
            n_lines_confirmed=n_lines_confirmed,
            confirmed_at=confirmed_at,
        ),
        "n_lines_confirmed": n_lines_confirmed,
        "confirmed_compile_sha256": confirmed_compile_sha256,
        "confirmed_at": confirmed_at,
    }
    _check_kept_target_trial_record(clean_id, design)
    return upsert_context(
        {"id": clean_id, "target_trial_design": design},
        active=True,
        expected_revision=expected_revision,
        require_revision=True,
        lifecycle_write=False,
        _server_target_trial_design_write=True,
    )


def handoff_context(
    context_id: str,
    *,
    current_stage: Any = None,
    last_route: Any = None,
    active_job_id: Any = ...,
    expected_revision: Optional[int] = None,
) -> Dict[str, Any]:
    clean_id = _identifier(context_id, field="id")
    with _LOCK:
        raw = _read_raw()
        contexts = _contexts_from_raw(raw)
        current = next((row for row in contexts if row.get("id") == clean_id), None)
        if current is None:
            raise StudyContextError(
                {"error": "study_context_not_found", "study_context_id": clean_id}
            )
        patch: Dict[str, Any] = {"id": clean_id}
        if current_stage is not None:
            patch["current_stage"] = current_stage
        if last_route is not None:
            patch["last_route"] = last_route
        if active_job_id is not ...:
            patch["active_job_id"] = active_job_id
        # Keep the read/merge/write inside one re-entrant lock scope so two
        # concurrent handoffs cannot both merge from the same stale snapshot.
        return upsert_context(
            patch,
            active=True,
            expected_revision=expected_revision,
            require_revision=expected_revision is not None,
            lifecycle_write=True,
        )


def clear_active_job_if(
    context_id: str,
    job_id: str,
    *,
    current_stage: Any,
    last_route: Any = "agent",
    bind_export: Optional[tuple[int, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Clear one job pointer only if it is still the context's active job.

    Multiple runs may overlap for one study. A terminal callback from an older
    run must not clear the pointer or stage written by a newer run.

    ``bind_export`` is ``(revision, data_source)``: the finished job is an
    extraction that produced the export the study's setup requests.  The same
    write binds that export and records the extraction as completed, but only
    while the study is still at the revision the decision read; otherwise
    only the pointer is cleared.
    """
    clean_id = _identifier(context_id, field="id")
    clean_job_id = _identifier(job_id, field="active_job_id")
    with _LOCK:
        current = next(
            (
                row
                for row in _contexts_from_raw(_read_raw())
                if row.get("id") == clean_id
            ),
            None,
        )
        if current is None:
            raise StudyContextError(
                {"error": "study_context_not_found", "study_context_id": clean_id}
            )
        if current.get("active_job_id") != clean_job_id:
            return {"context": current, "cleared": False, "rebound": False}
        revision = int(current.get("revision") or 0)
        patch: Dict[str, Any] = {
            "id": clean_id,
            "current_stage": current_stage,
            "last_route": last_route,
            "active_job_id": None,
        }
        rebound = bool(bind_export is not None and bind_export[0] == revision)
        if rebound:
            confirmations = current.get("confirmations")
            patch["data_source"] = dict(bind_export[1])
            patch["confirmations"] = {
                **(confirmations if isinstance(confirmations, dict) else {}),
                "extraction_completed": True,
            }
        context = upsert_context(
            patch,
            active=False,
            expected_revision=revision,
            require_revision=True,
            lifecycle_write=True,
        )
        return {"context": context, "cleared": True, "rebound": rebound}


def build_agent_context_binding(
    context: Dict[str, Any],
    *,
    export_path: str,
    request_question: Any = None,
) -> Dict[str, Any]:
    """Validate an Agent source binding and return artifact-safe metadata."""
    context_id = _identifier(context.get("id"), field="id")
    cohort = context.get("cohort") if isinstance(context.get("cohort"), dict) else {}
    confirmations = (
        context.get("confirmations")
        if isinstance(context.get("confirmations"), dict)
        else {}
    )
    if (
        context.get("current_stage") == "crossdb_plan_only"
        or cohort.get("review") == "crossdb"
        or int(cohort.get("source_count") or 0) > 1
        or confirmations.get("crossdb_plan_only") is True
    ):
        raise StudyContextError(
            {
                "error": "study_context_execution_not_supported",
                "study_context_id": context_id,
                "reason": "crossdb_aggregate_not_bound_to_agent_runner",
            }
        )
    source = (
        context.get("data_source")
        if isinstance(context.get("data_source"), dict)
        else {}
    )
    expected_path = normalize_path(source.get("path"))
    active_path = normalize_path(export_path)
    if not expected_path:
        raise StudyContextError(
            {
                "error": "study_context_source_required",
                "study_context_id": context_id,
            }
        )
    if expected_path != active_path:
        raise StudyContextError(
            {
                "error": "study_context_source_mismatch",
                "study_context_id": context_id,
                "expected_path": expected_path,
                "active_path": active_path,
            }
        )

    requested = _text(request_question, field="question", max_length=1200)
    context_question = _text(context.get("question"), field="question", max_length=1200)
    resolved_question = requested or context_question or None
    return {
        "status": "bound",
        "study_context_id": context_id,
        "context_revision": int(context.get("revision") or 0),
        "context_updated_at": context.get("updated_at"),
        "applied": {
            "data_source.path": active_path,
            "question": resolved_question,
        },
        "applied_from": {
            "data_source.path": "study_context",
            "question": "request" if requested else "study_context",
        },
        "informational": {
            key: context.get(key)
            for key in (
                "title",
                "purpose",
                "data_source",
                "crossdb_selection",
                "cohort",
                "modules",
                "outcome",
                "primary_exposure",
                "primary_exposure_concept",
                "covariates",
                "covariate_selection",
                "covariate_authority",
                "covariate_rationales",
                "covariate_temporal_roles",
                "covariate_operationalizations",
                "execution_concepts",
                "analysis_design",
                "attached_skills",
                "mentioned_objects",
                "sensitivity_specs",
                "time_window",
                "comparator",
                "export_format",
                "analysis_goal",
                "current_stage",
                "last_route",
                "active_job_id",
                "confirmations",
                "cohort_eligibility_authority",
                "idea_handoff",
                "literature_authority",
            )
        },
    }


def _scientific_fields_sha256(
    context: Dict[str, Any],
    *,
    fields: tuple[str, ...],
) -> str:
    scoped = {key: context.get(key) for key in fields}
    if "target_trial_design" in fields and context.get("id"):
        # The trial's approval is checked against the study it was minted for;
        # the id itself is no scientific field.
        scoped["id"] = context.get("id")
    sanitized = _sanitize_patch(
        scoped,
        allow_skill_attachments=True,
        allow_literature_authority=True,
        allow_cohort_eligibility_authority=True,
        allow_concept_selection_authority=True,
        allow_target_trial_design=True,
        allow_question_wording=True,
        allow_quick_answer_handoff=True,
        allow_plan_deliverables=True,
        allow_covariate_omissions=True,
    )
    sanitized.pop("id", None)
    if sanitized.get("plan_deliverables") is None:
        sanitized.pop("plan_deliverables", None)
    if not sanitized.get("unconfirmed_outcome"):
        sanitized.pop("unconfirmed_outcome", None)
    if not sanitized.get("quick_answer_handoff"):
        sanitized.pop("quick_answer_handoff", None)
    if not sanitized.get("attached_skills"):
        sanitized.pop("attached_skills", None)
    if not sanitized.get("mentioned_objects"):
        sanitized.pop("mentioned_objects", None)
    # An undeclared trajectory design contributes nothing, so every digest
    # recorded before this field existed stays byte-identical; declaring one
    # is a scientific change and does move the digest.
    if not sanitized.get("trajectory_design"):
        sanitized.pop("trajectory_design", None)
    # Likewise a study that states no target trial.
    if not sanitized.get("target_trial_design"):
        sanitized.pop("target_trial_design", None)
    for field in (
        COVARIATE_OPERATIONALIZATION_OMISSIONS,
        "stated_adjustments", "stated_subgroups", "stated_variables_unread",
        "primary_exposure_concept", "confirmed_outcome_scope",
    ):
        if not sanitized.get(field):
            sanitized.pop(field, None)
    encoded = json.dumps(
        sanitized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def literature_search_scope_sha256(
    context: Dict[str, Any],
    *,
    schema_version: str = _LITERATURE_AUTHORITY_V3,
) -> str:
    """Digest the typed scope that generated one Web literature search.

    Version 2 bound retrieval to the entire scientific configuration.  That
    made the normal conversation order unusable: a user could search the
    exposure/outcome literature, then confirm a covariance estimator or time
    window, and that unrelated planning choice erased the search receipt.

    Version 3 binds exactly the fields used to compile the PubMed query:
    question, display exposure/outcome, and their execution concepts.  The
    Research Agent still re-screens every returned record against its sealed
    full ResearchContext; this narrower digest preserves *retrieval* evidence,
    not a prior comparator, novelty, eligibility, or method decision.

    ``schema_version`` remains explicit so already-issued v2 receipts can be
    verified with their historical scope contract.
    """

    if schema_version == _LITERATURE_AUTHORITY_V2:
        return _scientific_fields_sha256(
            context,
            fields=_LITERATURE_SCOPE_FIELDS_V2,
        )
    if schema_version != _LITERATURE_AUTHORITY_V3:
        raise StudyContextError(
            {
                "error": "literature_authority_schema_invalid",
                "schema_version": schema_version,
            }
        )
    execution = context.get("execution_concepts")
    execution = execution if isinstance(execution, dict) else {}
    scope = {
        "question": context.get("question"),
        "primary_exposure": context.get("primary_exposure"),
        "outcome": context.get("outcome"),
        "execution_concepts": {
            "primary_exposure": execution.get("primary_exposure"),
            "outcome": execution.get("outcome"),
        },
    }
    sanitized = _sanitize_patch(scope, allow_literature_authority=True)
    encoded = json.dumps(
        sanitized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def scientific_configuration_sha256(context: Dict[str, Any]) -> str:
    """Digest only fields that can change a Research Agent scientific run.

    Lifecycle coordinates such as stage, route, revision, and active job are
    intentionally excluded.  A plan can therefore survive host bookkeeping,
    but not a changed question, source, cohort, analysis design, or evidence
    authority.
    """

    return _scientific_fields_sha256(
        context,
        fields=_SCIENTIFIC_CONFIGURATION_FIELDS,
    )


def restore_turn_configuration_snapshot(
    context_id: str,
    snapshot: Mapping[str, Any],
    *,
    expected_revision: int,
) -> Dict[str, Any]:
    """Restore the scientific state captured before one Copilot user turn.

    Pi keeps the path-free setup receipt inside the private user message.  A
    conversation branch may therefore move backwards without making Pi the
    scientific owner: this function validates that receipt, resolves its data
    source only against the current Host-owned source, and commits a new CAS
    revision.  Server-issued literature and cohort-consent receipts are cleared
    because replaying an old receipt under a new revision would mint authority.
    """

    clean_id = _identifier(context_id, field="id")
    if not isinstance(snapshot, Mapping):
        raise StudyContextError(
            {"error": "study_turn_snapshot_required", "study_context_id": clean_id}
        )
    if snapshot.get("schema_version") != "easyicu.pi-turn-study-snapshot/1":
        raise StudyContextError(
            {
                "error": "study_turn_snapshot_schema_unsupported",
                "study_context_id": clean_id,
            }
        )
    snapshot_id = _identifier(
        snapshot.get("study_context_id"), field="study_context_id"
    )
    if snapshot_id != clean_id:
        raise StudyContextError(
            {
                "error": "study_turn_snapshot_context_mismatch",
                "study_context_id": clean_id,
                "snapshot_study_context_id": snapshot_id,
            }
        )
    source_revision = snapshot.get("source_revision")
    if (
        isinstance(source_revision, bool)
        or not isinstance(source_revision, int)
        or source_revision < 0
        or source_revision > expected_revision
    ):
        raise StudyContextError(
            {
                "error": "study_turn_snapshot_revision_invalid",
                "study_context_id": clean_id,
                "source_revision": source_revision,
                "current_revision": expected_revision,
            }
        )
    configuration = snapshot.get("configuration")
    if not isinstance(configuration, Mapping):
        raise StudyContextError(
            {
                "error": "study_turn_snapshot_configuration_invalid",
                "study_context_id": clean_id,
            }
        )
    current = get_context(clean_id)
    if current is None:
        raise StudyContextError(
            {"error": "study_context_not_found", "study_context_id": clean_id}
        )
    current_revision = int(current.get("revision") or 0)
    if current_revision != expected_revision:
        raise StudyContextError(
            {
                "error": "study_context_revision_conflict",
                "study_context_id": clean_id,
                "expected_revision": expected_revision,
                "current_revision": current_revision,
            }
        )

    safe_source = configuration.get("data_source")
    safe_source = safe_source if isinstance(safe_source, Mapping) else {}
    current_source = current.get("data_source")
    current_source = current_source if isinstance(current_source, Mapping) else {}
    restored_source: Dict[str, Any] = {}
    if safe_source:
        if not current_source:
            raise StudyContextError(
                {
                    "error": "study_turn_snapshot_source_mismatch",
                    "study_context_id": clean_id,
                }
            )
        for field in ("database", "label", "source_id", "id", "reference_release"):
            expected = str(safe_source.get(field) or "").strip()
            actual = str(current_source.get(field) or "").strip()
            if expected and expected != actual:
                raise StudyContextError(
                    {
                        "error": "study_turn_snapshot_source_mismatch",
                        "study_context_id": clean_id,
                        "field": f"data_source.{field}",
                    }
                )
        path_hash = str(safe_source.get("path_hash") or "").strip()
        source_id = str(
            safe_source.get("source_id") or safe_source.get("id") or ""
        ).strip()
        if path_hash:
            current_path = str(current_source.get("path") or "").strip()
            current_hash = (
                hashlib.sha256(current_path.encode("utf-8")).hexdigest()[:16]
                if current_path
                else ""
            )
            if not current_hash or not hmac.compare_digest(path_hash, current_hash):
                raise StudyContextError(
                    {
                        "error": "study_turn_snapshot_source_mismatch",
                        "study_context_id": clean_id,
                        "field": "data_source.path_hash",
                    }
                )
        elif not source_id:
            raise StudyContextError(
                {
                    "error": "study_turn_snapshot_source_identity_missing",
                    "study_context_id": clean_id,
                }
            )
        restored_source = dict(current_source)

    defaults: Dict[str, Any] = {
        "attached_skills": [],
        "mentioned_objects": [],
        "question_family_check": None,
        "question": "",
        "stated_adjustments": [],
        "stated_subgroups": [],
        "stated_variables_unread": [],
        "purpose": "",
        "data_source": restored_source,
        "crossdb_selection": {},
        "cohort": {},
        "modules": [],
        "outcome": "",
        "primary_exposure": "",
        "primary_exposure_concept": None,
        "covariates": [],
        "covariate_selection": "planner_selectable",
        "covariate_authority": None,
        "covariate_rationales": {},
        "covariate_temporal_roles": {},
        "covariate_operationalizations": {},
        COVARIATE_OPERATIONALIZATION_OMISSIONS: {},
        "execution_concepts": {},
        "analysis_design": {},
        "sensitivity_specs": [],
        "time_window": {},
        "comparator": "",
        "export_format": "",
        "analysis_goal": "",
        "confirmations": {},
        # These authorities are not part of the path-free turn receipt.  More
        # importantly, they are bound to exact earlier scopes/revisions.
        "demo_planning_authority_ref": "",
        "idea_handoff": {},
        "literature_authority": {},
        "cohort_eligibility_authority": {},
        # The trial is compiled for and approved on one exact state of the
        # study; it is set up and approved again after a restore.
        "target_trial_design": {},
    }
    non_replayable_authorities = {
        "demo_planning_authority_ref",
        "idea_handoff",
        "literature_authority",
        "cohort_eligibility_authority",
        "target_trial_design",
        COVARIATE_OPERATIONALIZATION_OMISSIONS,
    }
    for field in tuple(defaults):
        if field == "data_source" or field in non_replayable_authorities:
            continue
        if field in configuration:
            defaults[field] = configuration[field]
    return upsert_context(
        {"id": clean_id, **defaults},
        active=True,
        expected_revision=expected_revision,
        require_revision=True,
        lifecycle_write=False,
        _server_literature_authority_write=True,
        _server_demo_planning_authority_write=True,
        _server_cohort_eligibility_authority_write=True,
        _server_target_trial_design_write=True,
        _server_question_wording_write=True,
        _server_skill_attachments_write=True,
        _server_study_family_reading_write=True,
        _server_covariate_omissions_write=True,
    )


__all__ = [
    "COHORT_ELIGIBILITY_FIELDS",
    "StudyContextError",
    "analysis_dependence_finding",
    "analysis_design_reads_patient_grouping",
    "materialization_window_finding",
    "bind_literature_authority",
    "bind_target_trial_design",
    "build_agent_context_binding",
    "clear_active_job_if",
    "cohort_eligibility_scope_sha256",
    "get_active_context",
    "get_context",
    "handoff_context",
    "list_contexts",
    "normalize_primary_cohort_scope",
    "normalize_path",
    "primary_cohort_selection_mode",
    "normalize_analysis_design",
    "normalize_covariate_operationalizations",
    "normalize_sensitivity_specs",
    "normalize_execution_concepts",
    "record_target_trial_approval",
    "restore_turn_configuration_snapshot",
    "validate_context_update",
    "literature_search_scope_sha256",
    "scientific_configuration_sha256",
    "upsert_context",
]
