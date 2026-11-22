"""Response-free diagnostics for model requests and structured validation.

This owner is deliberately independent of Planner, Web, and artifact modules.
It turns an exception into a small closed projection: contract stage, schema
field coordinates, coarse issue types, bounded rejected-input shapes, and a
one-way violation fingerprint. Validator prose, rejected values, model output,
prompts, and secrets never cross this boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Optional

from .clients import safe_provider_http_status_code, transient_transport_failure


def safe_provider_error_category(value: Any) -> Optional[str]:
    """Map an exception/type label onto a closed, non-secret category set."""

    if value is None:
        return None
    name = type(value).__name__ if isinstance(value, BaseException) else str(value)
    folded = name.strip().casefold()
    if not folded:
        return "error"
    if "providerhardstop" in folded or "budget" in folded:
        return "provider_budget"
    if "providerrefusal" in folded or "provider_refusal" in folded:
        return "provider_refusal"
    if "structuredresponse" in folded:
        return "structured_response"
    if "validation" in folded or folded in {"valueerror", "assertionerror"}:
        return "validation"
    if "json" in folded or "decode" in folded or "parse" in folded:
        return "parse"
    if "timeout" in folded:
        return "timeout"
    if "ratelimit" in folded or "rate_limit" in folded:
        return "rate_limit"
    if any(token in folded for token in ("connection", "connect", "protocol")):
        return "connection"
    if any(token in folded for token in ("permission", "authorization", "configuration")):
        return "authorization"
    if any(token in folded for token in ("http", "apierror", "status")):
        return "provider_http"
    if isinstance(value, BaseException) and safe_provider_http_status_code(value) is not None:
        return "provider_http"
    return "error"


def safe_provider_request_error_category(exc: BaseException) -> str:
    """Classify a request failure using typed transport facts before type labels."""
    transient = transient_transport_failure(exc)
    if transient is not None:
        return {
            "provider_timeout": "timeout",
            "provider_connection_failure": "connection",
        }.get(transient["reason_code"], "server_error")
    if safe_provider_http_status_code(exc) == 429:
        return "rate_limit"
    return safe_provider_error_category(exc) or "error"


_SAFE_VALIDATION_STAGES = frozenset(
    {
        "json_shape",
        "schema_validation",
        "dependence_authority",
        "literature_authority",
        "robustness_contract",
        "article_contract",
        "know_how_authority",
        "table_one_contract",
        "distribution_contract",
        "analysis_family",
        "typed_context_binding",
        "adjustment_authority",
        "cohort_output_contract",
        "primary_result_contract",
    }
)

_SAFE_VALIDATION_FIELDS = frozenset(
    {
        "research_question",
        "analysis_type",
        "cohort",
        "foundation",
        "selection_mode",
        "inclusion",
        "exclusion",
        "concept_id",
        "anchor",
        "start_offset_hours",
        "end_offset_hours",
        "aggregation",
        "op",
        "value",
        "mode",
        "string_value",
        "number_value",
        "boolean_value",
        "string_list",
        "number_list",
        "display_labels",
        "robustness_specs",
        "robustness_intents",
        "know_how_decisions",
        "confounder_menu_exclusions",
        "exclusion_reason_code",
        "covariate_balance_spec",
        "cluster_size_spec",
        "prediction_subgroup_spec",
        "steps",
        "rationale",
        "step_id",
        "step",
        "planned_analysis_role",
        "module_id",
        "intent",
        "inputs",
        "depends_on",
        "raw_inputs",
        "product_inputs",
        "outputs",
        "scientific_action_id",
        "custom_method",
        "table_one_group_by",
        "table_one_mode",
        "table_one_variables",
        "primary_exposure",
        "outcome",
        "outcome_type",
        "model_terms",
        "event_level_index",
        "reference_exposure_level_index",
        "comparison_exposure_level_index",
        "primary_contrast_level_index",
        "denominator_policy",
        "missing_exposure_policy",
        "missing_outcome_policy",
        "confidence_level",
        "literature_bindings",
        "expected_outputs",
        "method",
        "icu_rule_refs",
        "sensitivity_spec_ids",
        "literature_citation_keys",
        "literature_design_bindings",
        "model_requirements",
        "family_primary_result_requirement",
        "input_consumption_contracts",
        "figure_panels",
        "table_one_spec",
        "trajectory_stability_spec",
        "exposure_outcome_distribution_spec",
        "cohort_definition_spec",
        "descriptive_claim",
        "schema_version",
        "panel_id",
        "figure_output",
        "article_role",
        "chart_type",
        "source_products",
        "variables",
        "levels",
        "reference_level",
        "comparison_level",
        "dependence",
        "groupings",
        "groups",
        "concept",
        "window",
        "start_hours",
        "end_hours",
        "scale",
        "summary",
        "rule",
        "unmeasured",
        "handling",
        "reference",
        "contrast",
        "quote",
        "source",
        "id",
        "label",
        "unit",
        # Owned outline/design/materialization schema names, never model keys.
        "application",
        "assumptions",
        "axis",
        "candidates",
        "cannot_prove",
        "capability_gap",
        "capability_gap_concept",
        "capability_gap_quote",
        "card_id",
        "card_sha256",
        "card_version",
        "citation_ids",
        "citation_key",
        "citation_keys",
        "claim_ceiling",
        "claim_id",
        "clinical_rationale",
        "coding",
        "cohort_objective",
        "comparison",
        "complete_case_variables",
        "cohort_exclusion",
        "concept_ids",
        "criterion",
        "decision_reason",
        "description",
        "design_elements",
        "design_id",
        "design_selection",
        "dimension",
        "disposition",
        "divergence",
        "estimand",
        "figure_role",
        "functional_form_spec",
        "independence",
        "key",
        "knot_quantiles",
        "literature_design_decisions",
        "missing_handling",
        "missing_strategy",
        "name",
        "novelty_positioning",
        "objective",
        "observation_window",
        "patient_weighted_interval_assumptions",
        "phenotyping_comparison_variables",
        "phenotyping_feature_columns",
        "population_criteria",
        "population_scope",
        "population_scope_change_reason",
        "population_spec",
        "primary_method",
        "producer_step_id",
        "product_id",
        "reason_code",
        "reference_level_index",
        "repeated_unit_interval_method",
        "required_variables",
        "reviewable_plan",
        "role",
        "semantic_role",
        "spec_id",
        "supports",
        "target",
        "target_column",
        "time_zero",
        "variable_names",
        "weights",
        # Family-spec schema fields, never the variable/label values they carry.
        "family_id",
        "request_sha256",
        "adjustment_set",
        "baseline_variables",
        "bootstrap_spec",
        "replicates",
        "seed",
        "feature_variables",
        "cohort_membership_column",
        "reader_display_labels",
        "comparator_applications",
        "roster_decision_note",
        "population",
        "criteria",
        "question_requirements",
        "kind",
        "concepts",
        "coverage",
        "gap",
        "requirement",
        "element",
        "detail",
        "note",
        "deliverable_kinds",
        "analysis_exposures",
        "effect_measure",
        "clauses",
        # Owned outcome definitions and the compact external-validation field.
        "outcome_definition",
        "free_days",
        "horizon_days",
        "support_concept",
        "death_score",
        "time_origin",
        "ordered_levels",
        "count",
        "family",
        "exposure_column",
        "offset_scale",
        "external_validation_spec",
        "repeated_measure_spec",
        # Reviewed preparation coordinates; column names and rejected values
        # still pass through the existing closed projection below.
        "data_preparation",
        "missing_data",
        "strategy",
        "m",
        "iterations",
        "donors",
        "auxiliaries",
        "outliers",
        "variable",
        "lower",
        "upper",
        "windows",
        "group_column",
        "time_column",
        "function",
        "scaling_coding",
        "standardize",
        "spline_knots",
        "unit_harmonisation",
    }
)

_SAFE_INPUT_MAPPING_KEYS = _SAFE_VALIDATION_FIELDS.union(
    {
        "$ref",
        "anyOf",
        "default",
        "description",
        "items",
        "json_schema",
        "nullable",
        "oneOf",
        "properties",
        "schema",
        "title",
        "type",
    }
)

_SAFE_INPUT_KINDS = frozenset(
    {"mapping", "sequence", "string", "boolean", "integer", "number", "null", "other"}
)

_SAFE_STRING_SENTINELS = frozenset({"empty", "null", "none", "not_applicable", "other"})


def _safe_string_sentinel(value: str) -> str:
    folded = value.strip().casefold()
    if not folded:
        return "empty"
    if folded == "null":
        return "null"
    if folded == "none":
        return "none"
    if folded in {"n/a", "na", "not applicable", "not_applicable"}:
        return "not_applicable"
    return "other"


def _safe_input_shape(value: Any) -> Dict[str, Any]:
    """Describe only container/type shape; never project rejected values."""

    if value is None:
        return {"kind": "null"}
    if isinstance(value, Mapping):
        raw_keys = list(value.keys())
        keys = sorted(
            {
                str(key) if str(key) in _SAFE_INPUT_MAPPING_KEYS else "<other>"
                for key in raw_keys[:32]
            }
        )
        return {
            "kind": "mapping",
            "keys": keys[:16],
            "key_count": min(len(raw_keys), 9999),
        }
    if isinstance(value, (list, tuple)):
        return {"kind": "sequence", "length": min(len(value), 9999)}
    if isinstance(value, bool):
        return {"kind": "boolean"}
    if isinstance(value, int):
        return {"kind": "integer"}
    if isinstance(value, float):
        return {"kind": "number"}
    if isinstance(value, str):
        return {"kind": "string", "sentinel": _safe_string_sentinel(value)}
    return {"kind": "other"}


def _safe_projected_input_shape(value: Any) -> Optional[Dict[str, Any]]:
    """Revalidate a previously projected input shape as untrusted input."""

    if not isinstance(value, Mapping):
        return None
    kind = str(value.get("kind") or "").strip()
    if kind not in _SAFE_INPUT_KINDS:
        return None
    projected: Dict[str, Any] = {"kind": kind}
    if kind == "mapping":
        raw_keys = value.get("keys")
        if not isinstance(raw_keys, list):
            return None
        projected["keys"] = sorted(
            {
                str(key) if str(key) in _SAFE_INPUT_MAPPING_KEYS else "<other>"
                for key in raw_keys[:16]
            }
        )
        key_count = value.get("key_count")
        if not isinstance(key_count, int) or isinstance(key_count, bool):
            return None
        projected["key_count"] = max(0, min(key_count, 9999))
    elif kind == "sequence":
        length = value.get("length")
        if not isinstance(length, int) or isinstance(length, bool):
            return None
        projected["length"] = max(0, min(length, 9999))
    elif kind == "string":
        sentinel = str(value.get("sentinel") or "").strip()
        if sentinel not in _SAFE_STRING_SENTINELS:
            return None
        projected["sentinel"] = sentinel
    return projected


def safe_validation_stage(value: Any) -> Optional[str]:
    """Return a closed validation-stage label or ``None``."""

    text = str(value or "").strip()
    return text if text in _SAFE_VALIDATION_STAGES else None


def _validation_records(exc: BaseException) -> List[Any]:
    """Read a validator through explicit owner wrappers, with a bounded chain.

    Owners may keep their own ``errors`` list and raise from the underlying
    validator. Only the explicit cause supplies schema coordinates; ambient
    exception context can describe an unrelated failure.
    """

    current: Optional[BaseException] = exc
    seen: set[int] = set()
    for _ in range(8):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        try:
            errors = getattr(current, "errors", None)
            records = list(errors()) if callable(errors) else []
        except Exception:  # noqa: BLE001 - diagnostics never own execution
            records = []
        if records:
            return records
        current = current.__cause__
    return []


def infer_validation_stage(exc: BaseException) -> Optional[str]:
    """Locate a contract owner from closed exception/traceback coordinates.

    Exact prefixes are compared only in memory for checks raised directly by
    the Planner acceptance boundary; exception text itself is never returned.
    """

    explicit = safe_validation_stage(
        getattr(exc, "easyicu_structured_validation_stage", None)
    )
    if explicit is not None:
        return explicit
    if isinstance(exc, json.JSONDecodeError):
        return "json_shape"
    if callable(getattr(exc, "errors", None)) or _validation_records(exc):
        return "schema_validation"
    if type(exc).__name__ == "PlannerArticleContractError":
        return "article_contract"

    function_names: set[str] = set()
    current = exc.__traceback__
    while current is not None and len(function_names) < 32:
        function_names.add(current.tb_frame.f_code.co_name)
        current = current.tb_next
    stage_functions = (
        ("dependence_authority", {"bind_context_dependence_authority"}),
        ("literature_authority", {"validate_literature_citation_bindings"}),
        ("robustness_contract", {"validate_planner_robustness_specs"}),
        ("table_one_contract", {"_validate_table_one_observed_levels"}),
        (
            "typed_context_binding",
            {"validate_plan_typed_bindings_against_context"},
        ),
        ("adjustment_authority", {"validate_plan_against_adjustment_authority"}),
        ("cohort_output_contract", {"primary_analysis_cohort_plan_findings"}),
        ("primary_result_contract", {"validate_required_primary_result"}),
    )
    for stage, owner_functions in stage_functions:
        if function_names.intersection(owner_functions):
            return stage

    message = str(exc)
    direct_prefixes = (
        ("json_shape", "Planner LLM did not return parseable JSON"),
        ("json_shape", "Planner JSON root must be an object"),
        ("json_shape", "Planner step "),
        ("robustness_contract", "robustness spec"),
        ("know_how_authority", "Planner know_how_decisions"),
        ("know_how_authority", "Planner must record at least one claim-level"),
        (
            "distribution_contract",
            "Planner exposure/outcome distribution steps must declare",
        ),
        ("table_one_contract", "Planner Table 1 steps must declare"),
        ("analysis_family", "Unknown analysis_type declaration"),
        (
            "cohort_output_contract",
            "Planner primary-cohort output contract is not executable",
        ),
    )
    for stage, prefix in direct_prefixes:
        if message.startswith(prefix):
            return stage
    return None


def _safe_validation_issue_type(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"type_error", "constraint_error", "union_error", "other"}:
        return text
    if text in {
        "missing",
        "extra_forbidden",
        "literal_error",
        "json_invalid",
        "json_truncated",
    }:
        return text
    if text.startswith(
        ("string_", "list_", "dict_", "bool_", "int_", "float_", "model_")
    ):
        return "type_error"
    if text.startswith(("too_short", "too_long", "greater_than", "less_than")):
        return "constraint_error"
    if text.startswith("union_"):
        return "union_error"
    if text in {"value_error", "assertion_error"}:
        return text
    return "other"


def safe_declared_reason_code(exc: BaseException) -> Optional[str]:
    """Read only a known owner's explicit diagnostic, never exception prose."""

    diagnostic = getattr(exc, "easyicu_safe_diagnostic", None)
    if not isinstance(diagnostic, Mapping):
        return None
    if str(diagnostic.get("owner") or "").strip() not in {
        "easyicu.planning.progressive_compiler_v1",
        "easyicu.planning.progressive_outline_v1",
        "easyicu.planning.family_spec_v1",
        "easyicu.schema_validation_v1",
    }:
        return None
    code = str(diagnostic.get("reason_code") or "").strip()
    return code if re.fullmatch(r"[a-z][a-z0-9_]{2,79}", code) else None


def _validation_record_reason_code(record: Mapping[str, Any]) -> Optional[str]:
    # Pydantic preserves a validator's ValueError in ctx.error. The input,
    # message and arbitrary context strings are never diagnostic authorities.
    context = record.get("ctx")
    error = context.get("error") if isinstance(context, Mapping) else None
    return safe_declared_reason_code(error) if isinstance(error, BaseException) else None


_SAFE_UNKNOWN_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def safe_validation_issues(exc: BaseException) -> List[Dict[str, Any]]:
    """Project schema coordinates and shape without prose or rejected values."""

    records = _validation_records(exc)
    projected: List[Dict[str, Any]] = []
    for record in records[:40]:
        if not isinstance(record, Mapping):
            continue
        location: List[Any] = []
        raw_location = record.get("loc", ())
        if isinstance(raw_location, (list, tuple)):
            for part in raw_location[:8]:
                if isinstance(part, int) and not isinstance(part, bool):
                    location.append(max(0, min(9999, int(part))))
                elif str(part) in _SAFE_VALIDATION_FIELDS:
                    location.append(str(part))
                else:
                    location.append("<other>")
        issue_type = _safe_validation_issue_type(record.get("type"))
        issue: Dict[str, Any] = {
            "location": location or ["<root>"],
            "issue_type": issue_type,
        }
        if (
            issue_type == "extra_forbidden"
            and isinstance(raw_location, (list, tuple))
            and raw_location
            and isinstance(raw_location[-1], str)
            and _SAFE_UNKNOWN_KEY_RE.fullmatch(raw_location[-1])
        ):
            issue["unknown_key"] = raw_location[-1]
        reason_code = _validation_record_reason_code(record)
        if reason_code is not None:
            issue["reason_code"] = reason_code
        if "input" in record:
            issue["input_shape"] = _safe_input_shape(record.get("input"))
        projected.append(issue)
    return projected


def safe_projected_validation_issues(value: Any) -> List[Dict[str, Any]]:
    """Revalidate an exception-attached issue projection as untrusted input."""

    if not isinstance(value, list):
        return []
    projected: List[Dict[str, Any]] = []
    for record in value[:40]:
        if not isinstance(record, Mapping):
            continue
        location: List[Any] = []
        for part in list(record.get("location") or [])[:8]:
            if isinstance(part, int) and not isinstance(part, bool):
                location.append(max(0, min(9999, int(part))))
            elif str(part) in _SAFE_VALIDATION_FIELDS or part in {"<root>", "<other>"}:
                location.append(str(part))
            else:
                location.append("<other>")
        issue_type = _safe_validation_issue_type(record.get("issue_type"))
        issue: Dict[str, Any] = {
            "location": location or ["<root>"],
            "issue_type": issue_type,
        }
        unknown_key = record.get("unknown_key")
        if (
            issue_type == "extra_forbidden"
            and isinstance(unknown_key, str)
            and _SAFE_UNKNOWN_KEY_RE.fullmatch(unknown_key)
        ):
            issue["unknown_key"] = unknown_key
        reason_code = record.get("reason_code")
        if isinstance(reason_code, str) and re.fullmatch(r"[a-z][a-z0-9_]{2,79}", reason_code):
            issue["reason_code"] = reason_code
        input_shape = _safe_projected_input_shape(record.get("input_shape"))
        if input_shape is not None:
            issue["input_shape"] = input_shape
        projected.append(issue)
    return projected


def violation_sha256(rendered_failure: str) -> str:
    """Fingerprint one private violation without exposing its text."""

    return hashlib.sha256(rendered_failure.encode("utf-8")).hexdigest()


#: The deepest nesting a JSON end state reports; deeper counts as this.
_MAX_EOF_DEPTH = 64
_LITERALS = ("true", "false", "null")


def json_eof_state(raw: str) -> Dict[str, Any]:
    """Where a response's JSON stands at its last character, without its text.

    ``open_depth`` counts the objects and arrays opened outside strings and
    not closed; ``in_string`` says the text ends inside a string.  Brackets
    are only counted, never matched, so a response that closes the wrong
    kind still reports depth 0.
    """

    depth = 0
    in_string = False
    escaped = False
    for char in str(raw or "").strip():
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth = max(0, depth - 1)
    return {"open_depth": min(depth, _MAX_EOF_DEPTH), "in_string": in_string}


def json_truncation_issues(exc: BaseException, raw: str) -> List[Dict[str, Any]]:
    """A JSON decode failure because the response ended inside an open value.

    The decoder stopped at the response's end with an object or array still
    open, on a string the response never closed, or on the start of a
    ``true``, ``false`` or ``null`` the response cut off.  That response
    stopped before its JSON closed -- a truncated answer, not one of the
    wrong shape -- and is the issue ``json_truncated``.
    """

    if not isinstance(exc, json.JSONDecodeError):
        return []
    text = str(raw or "").strip()
    state = json_eof_state(text)
    rest = text[exc.pos :]
    ended_open = state["open_depth"] > 0 and (
        exc.pos >= len(text)
        or any(word != rest and word.startswith(rest) for word in _LITERALS)
    )
    string_open = state["in_string"] and exc.msg.startswith("Unterminated string")
    if not (ended_open or string_open):
        return []
    return [{"location": ["<root>"], "issue_type": "json_truncated"}]


def safe_json_eof_state(value: Any) -> Optional[Dict[str, Any]]:
    """Revalidate a recorded JSON end state as untrusted input."""

    if not isinstance(value, Mapping) or set(value) != {"open_depth", "in_string"}:
        return None
    depth, in_string = value["open_depth"], value["in_string"]
    if (
        isinstance(depth, bool)
        or not isinstance(depth, int)
        or not 0 <= depth <= _MAX_EOF_DEPTH
        or not isinstance(in_string, bool)
    ):
        return None
    return {"open_depth": depth, "in_string": in_string}


__all__ = [
    "safe_declared_reason_code",
    "infer_validation_stage",
    "json_eof_state",
    "json_truncation_issues",
    "safe_json_eof_state",
    "safe_projected_validation_issues",
    "safe_validation_issues",
    "safe_validation_stage",
    "violation_sha256",
]
