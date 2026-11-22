"""Run-bound strict transport schema for Progressive Planner v2."""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from typing import Any, Mapping, Sequence, get_args

from ..planning.method_literature import METHOD_CARDS
from ..planning.preplan_know_how import bind_live_know_how_identity
from ..contracts.declared_product import PLAN_MATERIALIZABLE_TYPED_OUTPUT_KINDS
from ..planning.progressive_contract import (
    COORDINATE_OWNED_STEP_FIELDS,
    PROGRESSIVE_HOST_COMPILED_OUTPUTS,
    ProgressiveCohortIntent,
    ProgressiveFoundationMaterialization,
    ProgressiveModelTermIntent,
    ProgressiveModuleId,
    ProgressiveOutlineStep,
    ProgressivePlanOutline,
    ProgressivePlanSkeleton,
    ProgressiveStepMaterialization,
    ProgressiveSuffixRevision,
    STUDY_COHORT_SCOPE,
    coordinate_owned_step_fields,
    progressive_module_ids_for_analysis_types,
)
from ..providers.protocol import StructuredOutputRequest
from ..providers.strict_json_schema import (
    StrictJsonSchemaError,
    assert_closed_json_schema,
    compact_schema_definition_names,
    intern_schema_shapes,
    strictify_json_schema,
)
from .population_spec_transport import (
    PopulationSpecTransportError,
    bind_population_spec_transport,
)


def _empty_design_decisions() -> dict[str, Any]:
    """No design card may be decided on this run.

    Strict structured outputs need an item schema even for an array that must
    stay empty; a fresh dict keeps later in-place schema passes unshared.
    """

    return {"type": "array", "items": {"type": "string"}, "maxItems": 0}


class ProgressiveTransportSchemaError(ValueError):
    """The run-bound progressive schema drifted from its contract model."""


def _strip_enum_value(node: Any, value: str) -> None:
    if isinstance(node, dict):
        enum = node.get("enum")
        if isinstance(enum, list) and value in enum:
            node["enum"] = [item for item in enum if item != value]
        for child in node.values():
            _strip_enum_value(child, value)
    elif isinstance(node, list):
        for child in node:
            _strip_enum_value(child, value)


def _without_host_population_scopes(schema: Any) -> Any:
    """Keep the host-only study-cohort scope out of every provider schema.

    Only a host template publishes the study population; the Planner's schema
    stays exactly what it was before that scope existed.
    """

    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "population_scope":
                _strip_enum_value(value, STUDY_COHORT_SCOPE)
            else:
                _without_host_population_scopes(value)
    elif isinstance(schema, list):
        for item in schema:
            _without_host_population_scopes(item)
    return schema


def _reject_host_population_scope(payload: Any) -> None:
    """A provider response may not claim the host-only study-cohort scope."""

    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "population_scope" and value == STUDY_COHORT_SCOPE:
                raise ValueError(
                    "population_scope=study_cohort is published only by a host template"
                )
            _reject_host_population_scope(value)
    elif isinstance(payload, list):
        for item in payload:
            _reject_host_population_scope(item)


_TYPED_PRODUCT_TOKEN = re.compile(
    r"\b(?:artifact|dataset|model|statistic|table):[a-z][a-z0-9_]*\b"
)


def _canonical_outline_step_id(value: object) -> str | None:
    """Return one authority-free internal coordinate or ``None``.

    Outline step ids are local DAG handles, not scientific content.  Some
    schema-imperfect providers render the requested lowercase id with spaces,
    punctuation, or a numbered-list prefix.  Canonicalize only that spelling;
    callers still reject empty/oversized ids, collisions, unknown dependencies,
    and every change to module, action, variables, objective, or role.
    """

    if not isinstance(value, str):
        return None
    normalized = re.sub(r"[^a-z0-9_]+", "_", value.strip().casefold())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if not normalized or len(normalized) > 80:
        return None
    return normalized


def _canonicalize_outline_coordinates(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Repair only bijective internal id spelling in an outline payload."""

    canonical = dict(payload)
    raw_steps = canonical.get("steps")
    if not isinstance(raw_steps, list) or not all(
        isinstance(step, Mapping) for step in raw_steps
    ):
        return canonical

    steps = [dict(step) for step in raw_steps]
    raw_ids: list[str] = []
    normalized_ids: list[str] = []
    for step in steps:
        if "step_id" not in step and "step" in step:
            step["step_id"] = step.pop("step")
        raw_id = step.get("step_id")
        normalized_id = _canonical_outline_step_id(raw_id)
        if not isinstance(raw_id, str) or normalized_id is None:
            return canonical
        raw_ids.append(raw_id)
        normalized_ids.append(normalized_id)

    # A many-to-one rewrite would change DAG identity.  Leave it untouched so
    # the strict Pydantic contract reports the original invalid coordinates.
    if len(set(normalized_ids)) != len(normalized_ids):
        return canonical
    id_map = dict(zip(raw_ids, normalized_ids, strict=True))
    normalized_set = set(normalized_ids)
    for step, normalized_id in zip(steps, normalized_ids, strict=True):
        step["step_id"] = normalized_id
        dependencies = step.get("depends_on")
        if not isinstance(dependencies, list):
            return canonical
        normalized_dependencies: list[Any] = []
        for dependency in dependencies:
            if dependency in id_map:
                normalized_dependencies.append(id_map[dependency])
                continue
            normalized_dependency = _canonical_outline_step_id(dependency)
            normalized_dependencies.append(
                normalized_dependency
                if normalized_dependency in normalized_set
                else dependency
            )
        step["depends_on"] = normalized_dependencies
    canonical["steps"] = steps
    return canonical


def _without_host_term_fields(value: Any) -> Any:
    """Drop host-owned model-term fields a provider may have decorated.

    Whether a covariate keeps its unmeasured rows is a family template's
    decision from measured missingness; the transport schema never offers it,
    and a provider that writes it anyway is normalized, not obeyed.
    """

    if isinstance(value, list):
        return [_without_host_term_fields(item) for item in value]
    if not isinstance(value, dict):
        return value
    cleaned = {key: _without_host_term_fields(item) for key, item in value.items()}
    terms = cleaned.get("model_terms")
    if isinstance(terms, list):
        host_owned = ProgressiveModelTermIntent.HOST_OWNED_FIELDS
        cleaned["model_terms"] = [
            {key: item for key, item in term.items() if key not in host_owned}
            if isinstance(term, dict)
            else term
            for term in terms
        ]
    return cleaned


def parse_progressive_model(raw: str, model: type[Any]) -> Any:
    payload = json.loads(str(raw or "").strip())
    if not isinstance(payload, dict):
        raise ValueError("progressive Planner response root must be an object")
    payload = _without_host_term_fields(payload)
    _reject_host_population_scope(payload)
    if model is ProgressivePlanOutline:
        payload = _canonicalize_outline_coordinates(payload)
    parsed = model.model_validate(payload)
    if model is ProgressivePlanOutline:
        for step in parsed.steps:
            if step.module_id == "absolute_risk_context" and step.population_scope is None:
                raise ValueError(
                    "absolute_risk_context outline requires an explicit population_scope: "
                    "analysis_cohort or primary_model. Choose it from the current requested "
                    "study design, align the objective, and explain an intentional source "
                    "population amendment in population_scope_change_reason."
                )
    return parsed


def parse_progressive_foundation_materialization(
    raw: str,
    *,
    host_cohort: ProgressiveCohortIntent | None,
    outline_sha256: str | None = None,
    allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None = None,
) -> ProgressiveFoundationMaterialization:
    payload = json.loads(str(raw or "").strip())
    if not isinstance(payload, dict):
        raise ValueError("progressive Planner response root must be an object")
    payload = _without_host_term_fields(payload)
    if outline_sha256 is not None:
        # The digest is a host-computed transport coordinate, not a scientific
        # choice. Bind it here just as the step parser binds
        # ``outline_step_sha256``; the model remains responsible for every
        # cohort, label, robustness, and know-how decision in the foundation.
        payload = dict(payload)
        payload["outline_sha256"] = outline_sha256
        # A live reply with retrieval disabled has an empty card roster. Reject
        # invented selections before asking for metadata only the host owns.
        allowed_know_how_decisions = allowed_know_how_decisions or {}
    foundation = payload.get("foundation")
    if isinstance(foundation, dict):
        foundation = bind_live_know_how_identity(foundation, allowed_know_how_decisions)
        payload = {**payload, "foundation": foundation}
        decisions = foundation.get("know_how_decisions")
        if isinstance(decisions, list):
            # An exact duplicate carries no additional scientific choice and is
            # a common structured-generation artifact. Collapse only bytewise-
            # equivalent JSON objects; two different decisions for the same
            # card/claim coordinate still reach the model validator and fail
            # closed as a real conflict.
            unique_decisions: list[Any] = []
            seen_decisions: set[str] = set()
            for decision in decisions:
                if isinstance(decision, dict) and allowed_know_how_decisions:
                    card = allowed_know_how_decisions.get(
                        str(decision.get("card_id") or "")
                    )
                    expected_citations = (
                        (card.get("claims") or {}).get(decision.get("claim_id"))
                        if isinstance(card, Mapping)
                        else None
                    )
                    observed_citations = decision.get("citation_ids")
                    # Citation order is presentation, not scientific authority.
                    # Canonicalize a permutation of the exact authority set;
                    # missing, added, or repeated citations remain untouched and
                    # fail in verify_know_how_decisions downstream.
                    if (
                        isinstance(observed_citations, list)
                        and expected_citations is not None
                        and len(observed_citations) == len(expected_citations)
                        and set(observed_citations) == set(expected_citations)
                    ):
                        decision = dict(decision)
                        decision["citation_ids"] = list(expected_citations)
                coordinate = json.dumps(
                    decision,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if coordinate in seen_decisions:
                    continue
                seen_decisions.add(coordinate)
                unique_decisions.append(decision)
            if unique_decisions != decisions:
                payload = dict(payload)
                foundation = dict(foundation)
                foundation["know_how_decisions"] = unique_decisions
                payload["foundation"] = foundation
    if host_cohort is not None:
        foundation = payload.get("foundation")
        if not isinstance(foundation, dict):
            raise ValueError("progressive Planner foundation must be an object")
        payload = dict(payload)
        payload["foundation"] = {
            **foundation,
            "cohort": host_cohort.model_dump(mode="json"),
        }
    return ProgressiveFoundationMaterialization.model_validate(payload)


def parse_progressive_step_materialization(
    raw: str,
    *,
    outline_step: ProgressiveOutlineStep | None = None,
    outline_step_sha256: str | None = None,
) -> ProgressiveStepMaterialization:
    """Parse and normalize authority-free current-step transport fields."""

    payload = json.loads(str(raw or "").strip())
    if not isinstance(payload, dict):
        raise ValueError("progressive Planner response root must be an object")
    payload = _without_host_term_fields(payload)
    if outline_step is not None and not outline_step_sha256:
        raise ValueError("host outline step digest is required")
    if outline_step_sha256 is not None:
        # This digest is host-computed transport authority, not a scientific
        # choice for the model to reproduce.
        payload = dict(payload)
        payload["outline_step_sha256"] = outline_step_sha256
    if outline_step is not None and isinstance(payload.get("step"), dict):
        # These identities were selected in the validated outline. Keep the
        # module tags on the wire for schema dispatch, but bind before reading
        # any module-specific fields on routes that cannot enforce that schema.
        payload = {**payload, "step": {
            **payload["step"], "step_id": outline_step.step_id,
            "module_id": outline_step.module_id,
            "scientific_action_id": outline_step.scientific_action_id,
        }}

    step = payload.get("step")
    raw_inputs = step.get("raw_inputs") if isinstance(step, dict) else None
    if isinstance(raw_inputs, list) and all(
        isinstance(raw_input, str) for raw_input in raw_inputs
    ):
        normalized = [raw_input.strip() for raw_input in raw_inputs]
        if all(normalized):
            canonical_step = dict(step)
            product_inputs = canonical_step.get("product_inputs")
            bound_products = (
                {
                    str(item.get("product_id") or "").strip()
                    for item in product_inputs
                    if isinstance(item, Mapping)
                }
                if isinstance(product_inputs, list)
                else set()
            )
            # Remove only a typed product already bound through its governed
            # producer edge. Unknown products still fail in the compiler.
            canonical_step["raw_inputs"] = list(
                dict.fromkeys(
                    value
                    for value in normalized
                    if not (
                        _TYPED_PRODUCT_TOKEN.fullmatch(value)
                        and value in bound_products
                    )
                )
            )
            payload = {**payload, "step": canonical_step}

    step = payload.get("step")
    if (
        isinstance(step, dict)
        and step.get("module_id") != "custom_analysis"
        and step.get("custom_method") is not None
    ):
        # A registered module already owns its executor; custom_method has no
        # authority there and provider decoration is normalized to null.
        payload = {**payload, "step": {**step, "custom_method": None}}

    step = payload.get("step")
    policy_fields = (
        "denominator_policy",
        "missing_exposure_policy",
        "missing_outcome_policy",
    )
    if (
        isinstance(step, dict)
        and step.get("module_id") != "exposure_outcome_distribution"
        and any(step.get(field) is not None for field in policy_fields)
    ):
        canonical_step = dict(step)
        canonical_step.update(dict.fromkeys(policy_fields))
        payload = {**payload, "step": canonical_step}

    step = payload.get("step")
    if (
        isinstance(step, dict)
        and isinstance(step.get("outputs"), list)
        and str(step.get("module_id") or "") in PROGRESSIVE_HOST_COMPILED_OUTPUTS
        and step["outputs"]
    ):
        # Host-compiled modules advertise outputs.maxItems=0. Provider output
        # aliases cannot extend that exact owner roster.
        payload = {**payload, "step": {**step, "outputs": []}}
    _reject_host_population_scope(payload)
    materialization = ProgressiveStepMaterialization.model_validate(payload)
    if materialization.step.module_id == "absolute_risk_context" and materialization.step.population_scope is None:
        raise ValueError("absolute_risk_context requires an explicit population_scope: analysis_cohort or primary_model")
    return materialization


def _closed_object(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": list(properties),
        "additionalProperties": False,
    }


def _string_enum(values: Sequence[str]) -> dict[str, Any]:
    normalized = list(
        dict.fromkeys(str(value).strip() for value in values if str(value).strip())
    )
    if not normalized:
        raise ProgressiveTransportSchemaError("run-bound enum cannot be empty")
    return {"type": "string", "enum": normalized}


def _nullable(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"anyOf": [copy.deepcopy(dict(schema)), {"type": "null"}]}


def _non_null(schema: Mapping[str, Any], *, field: str) -> dict[str, Any]:
    """Return the single non-null branch of one optional field schema."""

    branches = schema.get("anyOf")
    if not isinstance(branches, list):
        raise ProgressiveTransportSchemaError(
            f"progressive optional field {field!r} has no anyOf branches"
        )
    non_null = [
        branch
        for branch in branches
        if isinstance(branch, dict) and branch.get("type") != "null"
    ]
    if len(non_null) != 1:
        raise ProgressiveTransportSchemaError(
            f"progressive optional field {field!r} has no unique non-null branch"
        )
    return copy.deepcopy(non_null[0])


def _bind_step_module_shape(
    definitions: dict[str, Any],
    *,
    locked_module_id: str | None = None,
    locked_has_dependencies: bool | None = None,
    locked_has_available_products: bool | None = None,
) -> None:
    """Compile Pydantic module-shape rules into the provider contract.

    A standard module's method is host-owned, so ``custom_method`` is not an
    alternate spelling of that method and must be null.  ``custom_analysis`` is
    the only branch that accepts free-form method text.  When the current
    outline coordinate locks a module, required non-null fields and output
    cardinality are also locked here so a response accepted by the transport
    cannot be rejected immediately by ``ProgressiveSkeletonStep`` for the same
    module-shape rule.
    """

    step = definitions.get("ProgressiveSkeletonStep")
    if not isinstance(step, dict) or not isinstance(step.get("properties"), dict):
        raise ProgressiveTransportSchemaError(
            "progressive skeleton step definition is unavailable"
        )
    properties = step["properties"]
    # Offer this opt-in method only when materializing its distribution owner.
    # Broad initial/suffix schemas keep the existing default and wire budget.
    if locked_module_id != "exposure_outcome_distribution":
        for field in ("repeated_unit_interval_method", "patient_weighted_interval_assumptions"):
            properties.pop(field, None)
        step["required"] = [field for field in step["required"] if field not in {
            "repeated_unit_interval_method", "patient_weighted_interval_assumptions"
        }]
        definitions.pop("PatientWeightedIntervalAssumptions", None)
    # Likewise the effect measure is offered only to the adjusted-association
    # step being materialized; every other schema keeps the odds-ratio default.
    if locked_module_id != "adjusted_association":
        properties.pop("effect_measure", None)
        step["required"] = [field for field in step["required"] if field != "effect_measure"]
    form = definitions.get("FunctionalFormSpec")
    if isinstance(form, dict):
        # This closed comparison's version and method are host constants, not
        # model choices. Pydantic fills their identical declared defaults.
        for field in ("schema_version", "comparison"):
            form["properties"].pop(field, None)
        form["required"] = ["target_column", "knot_quantiles"]
    output_intent = definitions.get("ProgressiveOutputIntent")
    if not isinstance(output_intent, dict) or not isinstance(
        output_intent.get("properties"), dict
    ):
        raise ProgressiveTransportSchemaError(
            "progressive output intent definition is unavailable"
        )
    module_ids = list(get_args(ProgressiveModuleId))
    standard_ids = [value for value in module_ids if value != "custom_analysis"]

    if locked_module_id is not None:
        if locked_module_id not in module_ids:
            raise ProgressiveTransportSchemaError(
                f"unknown locked progressive module {locked_module_id!r}"
            )
        if locked_module_id == "table_one":
            properties["table_one_group_by"] = _non_null(
                properties["table_one_group_by"], field="table_one_group_by"
            )
            properties["table_one_mode"] = _non_null(
                properties["table_one_mode"], field="table_one_mode"
            )
            properties["table_one_variables"]["minItems"] = 1
        else:
            properties["table_one_group_by"] = {"type": "null"}
            properties["table_one_mode"] = {"type": "null"}
            properties["table_one_variables"]["maxItems"] = 0

        required_non_null: tuple[str, ...] = ()
        if locked_module_id == "adjusted_association":
            required_non_null = (
                "primary_exposure",
                "outcome",
                "outcome_type",
            )
            properties["model_terms"]["minItems"] = 1
        elif locked_module_id == "absolute_risk_context":
            required_non_null = (
                "primary_exposure",
                "outcome",
                "population_scope",
            )
        elif locked_module_id == "continuous_outcome_summary":
            required_non_null = ("primary_exposure",)
            properties["scientific_action_id"] = {"type": "null"}
            properties["raw_inputs"]["minItems"] = 2
            properties["planned_analysis_role"] = {"type": "string", "const": "secondary"}
            for field in ("outcome", "outcome_type", "event_level_index", "reference_exposure_level_index",
                          "comparison_exposure_level_index", "primary_contrast_level_index",
                          "denominator_policy", "missing_exposure_policy", "missing_outcome_policy", "confidence_level"):
                properties[field] = {"type": "null"}
            for field in ("model_terms", "sensitivity_spec_ids"):
                properties[field]["maxItems"] = 0
        elif locked_module_id == "exposure_outcome_distribution":
            required_non_null = (
                "primary_exposure",
                "outcome",
                "event_level_index",
                "reference_exposure_level_index",
                "comparison_exposure_level_index",
                "denominator_policy",
                "missing_exposure_policy",
                "missing_outcome_policy",
                "confidence_level",
            )
        for field in required_non_null:
            properties[field] = _non_null(properties[field], field=field)

        if locked_module_id in {
            "measurement_audit",
            "custom_analysis",
            "visualization",
            "report",
        }:
            properties["outputs"]["minItems"] = 1
        if locked_module_id in PROGRESSIVE_HOST_COMPILED_OUTPUTS:
            properties["outputs"]["minItems"] = 0
            properties["outputs"]["maxItems"] = 0
        output_properties = output_intent["properties"]
        if locked_module_id == "visualization":
            output_properties["product_id"] = {
                "type": "string",
                "pattern": r"^figure:[a-z][a-z0-9_]*$",
            }
            output_properties["semantic_role"] = {
                "type": "string",
                "const": "figure",
            }
        elif locked_module_id == "report":
            output_properties["product_id"] = {
                "type": "string",
                "pattern": r"^report:[a-z][a-z0-9_]*$",
            }
            output_properties["semantic_role"] = {
                "type": "string",
                "const": "report",
            }
        if locked_module_id == "visualization" and not locked_has_dependencies:
            if not locked_has_available_products:
                raise ProgressiveTransportSchemaError(
                    "visualization outline requires an upstream dependency or "
                    "available product"
                )
            properties["product_inputs"]["minItems"] = 1

    standard = copy.deepcopy(step)
    standard["properties"]["module_id"] = (
        {"type": "string", "const": locked_module_id}
        if locked_module_id is not None and locked_module_id != "custom_analysis"
        else _string_enum(standard_ids)
    )
    standard["properties"]["custom_method"] = {"type": "null"}
    if locked_module_id is not None and locked_module_id != "absolute_risk_context":
        standard["properties"].pop("population_scope_change_reason", None)
        standard["required"] = [name for name in standard["required"] if name != "population_scope_change_reason"]
        standard["properties"].pop("population_scope", None)
        standard["required"] = [name for name in standard["required"] if name != "population_scope"]
    # These contracts belong only to custom actions. Omit the irrelevant
    # fields entirely; the host fills their identical None defaults.
    for custom_field in ("covariate_balance_spec", "cluster_size_spec", "prediction_subgroup_spec", "functional_form_spec", "bootstrap_spec", "external_validation_spec", "repeated_measure_spec", "phenotyping_feature_columns", "phenotyping_comparison_variables"):
        standard["properties"].pop(custom_field, None)
        standard["required"] = [name for name in standard["required"] if name != custom_field]

    custom_fields = (
        *(("step_id",) if "step_id" in properties else ()),
        "planned_analysis_role",
        "objective",
        "depends_on",
        "raw_inputs",
        "product_inputs",
        "outputs",
        "scientific_action_id",
        "sensitivity_spec_ids",
        "covariate_balance_spec",
        "cluster_size_spec",
        "prediction_subgroup_spec",
        "functional_form_spec",
        "bootstrap_spec",
        "external_validation_spec",
        "repeated_measure_spec",
        "phenotyping_feature_columns",
        "phenotyping_comparison_variables",
        "literature_bindings",
    )
    custom_properties = {
        field: copy.deepcopy(properties[field]) for field in custom_fields
        if not (field in {"covariate_balance_spec", "cluster_size_spec", "prediction_subgroup_spec", "functional_form_spec", "bootstrap_spec", "external_validation_spec", "repeated_measure_spec", "phenotyping_comparison_variables"} and properties[field].get("type") == "null")
    }
    custom_properties["module_id"] = {
        "type": "string",
        "const": "custom_analysis",
    }
    custom_properties["custom_method"] = _non_null(
        properties["custom_method"], field="custom_method"
    )
    custom_output = copy.deepcopy(output_intent)
    custom_output["properties"]["semantic_role"] = _string_enum(
        ("scientific_sensitivity", "custom")
    )
    custom_properties["outputs"]["items"] = custom_output
    custom_properties["outputs"]["minItems"] = 1
    custom = _closed_object(custom_properties)
    if locked_module_id == "custom_analysis":
        generic_custom = copy.deepcopy(custom)
        generic_properties = generic_custom["properties"]
        generic_properties["outputs"]["items"]["properties"]["semantic_role"] = {
            "type": "string",
            "const": "custom",
        }
        generic_properties["outputs"]["items"]["properties"]["product_id"] = {
            "type": "string",
            "pattern": (
                r"^(?:"
                + "|".join(
                    re.escape(kind)
                    for kind in sorted(PLAN_MATERIALIZABLE_TYPED_OUTPUT_KINDS)
                )
                + r"):[a-z][a-z0-9_]*$"
            ),
        }
        generic_properties["sensitivity_spec_ids"]["maxItems"] = 0

        scientific_sensitivity = copy.deepcopy(custom)
        sensitivity_properties = scientific_sensitivity["properties"]
        sensitivity_properties["outputs"]["minItems"] = 1
        sensitivity_properties["outputs"]["maxItems"] = 1
        sensitivity_output = sensitivity_properties["outputs"]["items"]["properties"]
        sensitivity_output["product_id"] = {
            "type": "string",
            "pattern": r"^table:[a-z][a-z0-9_]*$",
        }
        sensitivity_output["semantic_role"] = {
            "type": "string",
            "const": "scientific_sensitivity",
        }
        sensitivity_properties["sensitivity_spec_ids"]["minItems"] = 1
        definitions["ProgressiveSkeletonStep"] = {
            "anyOf": [generic_custom, scientific_sensitivity]
        }
    elif locked_module_id is not None:
        definitions["ProgressiveSkeletonStep"] = standard
    else:
        definitions["ProgressiveSkeletonStep"] = {"anyOf": [standard, custom]}


def _exact_string_array(values: Sequence[str]) -> dict[str, Any]:
    normalized = [str(value).strip() for value in values]
    schema: dict[str, Any] = {
        "type": "array",
        "minItems": len(normalized),
        "maxItems": len(normalized),
    }
    if normalized:
        # OpenAI Structured Outputs supports array cardinality constraints but
        # not JSON Schema's tuple-only ``prefixItems`` keyword.  Restrict the
        # item vocabulary here; the progressive compiler's coordinate check
        # remains the final authority for order, duplicates, and exact values.
        schema["items"] = (
            {"type": "string", "const": normalized[0]}
            if len(normalized) == 1
            else _string_enum(normalized)
        )
    else:
        # ``maxItems: 0`` locks the value to the exact empty array; retain an
        # item schema so the array remains closed and provider-portable.
        schema["items"] = {"type": "string"}
    return schema


def _bind_outline_authorities(
    schema: dict[str, Any],
    definitions: dict[str, Any],
    *,
    analysis_types: tuple[str, ...],
    variable_names: tuple[str, ...],
    scientific_action_ids: tuple[str, ...],
    allowed_citation_keys: tuple[str, ...],
    design_card_citation_keys: tuple[str, ...] | None,
) -> None:
    properties = schema.get("properties")
    step = definitions.get("ProgressiveOutlineStep")
    selection = definitions.get("ResearchDesignSelection")
    candidate = definitions.get("ResearchDesignCandidate")
    literature_decision = definitions.get("CandidateLiteratureDesignDecision")
    if not all(
        isinstance(value, dict) for value in (properties, step, selection, candidate)
    ):
        raise ProgressiveTransportSchemaError(
            "progressive outline properties are unavailable"
        )
    step_properties = step.get("properties")
    selection_properties = selection.get("properties")
    candidate_properties = candidate.get("properties")
    literature_decision_properties = (
        literature_decision.get("properties")
        if isinstance(literature_decision, dict)
        else None
    )
    if not all(
        isinstance(value, dict)
        for value in (
            step_properties,
            selection_properties,
            candidate_properties,
        )
    ):
        raise ProgressiveTransportSchemaError(
            "progressive outline nested properties are unavailable"
        )
    properties["analysis_type"] = _string_enum(analysis_types)
    properties["design_selection"] = {"$ref": "#/$defs/ResearchDesignSelection"}
    selection_properties["candidates"]["minItems"] = 2
    selection_properties["candidates"]["maxItems"] = 4
    candidate_properties["analysis_type"] = _string_enum(analysis_types)
    candidate_properties["required_variables"]["items"] = _string_enum(variable_names)
    candidate_citations = candidate_properties["literature_citation_keys"]
    if allowed_citation_keys:
        candidate_citations["items"] = _string_enum(allowed_citation_keys)
        if isinstance(literature_decision_properties, dict):
            decision_keys = (
                allowed_citation_keys
                if design_card_citation_keys is None
                else design_card_citation_keys
            )
            if decision_keys:
                literature_decision_properties["citation_keys"]["items"] = (
                    _string_enum(decision_keys)
                )
            else:
                candidate_properties["literature_design_decisions"] = (
                    _empty_design_decisions()
                )
                definitions.pop("CandidateLiteratureDesignDecision", None)
    else:
        candidate_citations["maxItems"] = 0
        candidate_properties["literature_design_decisions"] = (
            _empty_design_decisions()
        )
        definitions.pop("CandidateLiteratureDesignDecision", None)
    step_properties["module_id"] = _string_enum(
        progressive_module_ids_for_analysis_types(analysis_types)
    )
    step_properties["variable_names"]["items"] = _string_enum(variable_names)
    citations = step_properties["literature_citation_keys"]
    if allowed_citation_keys:
        citations["items"] = _string_enum(allowed_citation_keys)
    else:
        citations["maxItems"] = 0
    step_properties["scientific_action_id"] = (
        _nullable(_string_enum(scientific_action_ids))
        if scientific_action_ids
        else {"type": "null"}
    )


def _bind_foundation_authorities(
    definitions: dict[str, Any],
    *,
    variable_names: tuple[str, ...],
    complete_case_variable_names: tuple[str, ...],
    cohort_concept_ids: tuple[str, ...],
    know_how_authority: tuple[tuple[str, str, str, str, tuple[str, ...]], ...],
    required_cohort_selection_mode: str | None,
    required_cohort_name: str | None,
    analysis_type: str | None,
) -> None:
    foundation = definitions.get("ProgressivePlanFoundation")
    cohort = definitions.get("ProgressiveCohortIntent")
    robustness = definitions.get("ProgressiveRobustnessIntent")
    predicate = definitions.get("ProgressiveCohortPredicate")
    if not all(
        isinstance(value, dict) for value in (foundation, cohort, robustness, predicate)
    ):
        raise ProgressiveTransportSchemaError(
            "progressive materialization foundation definitions are unavailable"
        )
    foundation_properties = foundation.get("properties")
    cohort_properties = cohort.get("properties")
    robustness_properties = robustness.get("properties")
    predicate_properties = predicate.get("properties")
    if not all(
        isinstance(value, dict)
        for value in (
            foundation_properties,
            cohort_properties,
            robustness_properties,
            predicate_properties,
        )
    ):
        raise ProgressiveTransportSchemaError(
            "progressive materialization foundation properties are unavailable"
        )
    complete_case_variables = copy.deepcopy(
        robustness_properties["complete_case_variables"]
    )
    complete_case_variables["items"] = _string_enum(complete_case_variable_names)
    required_complete_case_variables = copy.deepcopy(complete_case_variables)
    required_complete_case_variables["minItems"] = 1
    definitions["ProgressiveRobustnessIntent"] = {
        "anyOf": [
            _closed_object(
                {
                    "spec_id": copy.deepcopy(robustness_properties["spec_id"]),
                    "axis": {"type": "string", "const": "missing"},
                    "description": copy.deepcopy(robustness_properties["description"]),
                    "missing_strategy": {
                        "type": "string",
                        "const": "complete_case",
                    },
                    "complete_case_variables": required_complete_case_variables,
                }
            ),
        ]
    }
    if str(analysis_type or "").strip().casefold() == "descriptive_epidemiology":
        foundation_properties["robustness_intents"]["maxItems"] = 0
    predicate_properties["concept_id"] = _string_enum(cohort_concept_ids)
    criterion = definitions.get("ProgressivePopulationCriterion")
    if not isinstance(criterion, dict) or not isinstance(
        criterion.get("properties"), dict
    ):
        raise ProgressiveTransportSchemaError(
            "progressive population criterion definition is unavailable"
        )
    # A stated criterion names the same concepts its predicates may read.
    criterion["properties"]["concept_ids"]["items"] = _string_enum(cohort_concept_ids)
    try:
        bind_population_spec_transport(
            definitions,
            cohort_properties,
            concept_ids=cohort_concept_ids,
            stated=required_cohort_selection_mode != "all_input_rows",
        )
    except PopulationSpecTransportError as exc:
        raise ProgressiveTransportSchemaError(str(exc)) from exc
    if required_cohort_selection_mode is not None:
        if required_cohort_selection_mode not in {
            "all_input_rows",
            "predicate_filtered",
        }:
            raise ProgressiveTransportSchemaError(
                "required cohort selection mode is unavailable"
            )
        cohort_properties["selection_mode"] = {
            "type": "string",
            "const": required_cohort_selection_mode,
        }
        if required_cohort_name:
            cohort_properties["name"] = {
                "type": "string",
                "const": required_cohort_name,
            }
        if required_cohort_selection_mode == "all_input_rows":
            cohort_properties["inclusion"]["maxItems"] = 0
            cohort_properties["exclusion"]["maxItems"] = 0
            # A caller-bound cohort is the population; nothing is stated here.
            cohort_properties["population_criteria"]["maxItems"] = 0
    decisions = foundation_properties["know_how_decisions"]
    if not know_how_authority:
        decisions["maxItems"] = 0
        # An empty sealed roster has no item choices. Avoid transporting the
        # unreachable decision schema while keeping nonempty arrays forbidden.
        decisions["items"] = {"type": "null"}
        definitions.pop("ProgressiveKnowHowDecision", None)
        return
    definition = definitions.get("ProgressiveKnowHowDecision")
    if not isinstance(definition, dict) or not isinstance(
        definition.get("properties"), dict
    ):
        raise ProgressiveTransportSchemaError(
            "progressive know-how decision definition is unavailable"
        )
    source = definition["properties"]
    branches = []
    for card_id, version, sha256, claim_id, citation_ids in know_how_authority:
        branches.append(
            _closed_object(
                {
                    "card_id": {"type": "string", "const": card_id},
                    "claim_id": {"type": "string", "const": claim_id},
                    "disposition": copy.deepcopy(source["disposition"]),
                    "reason_code": copy.deepcopy(source["reason_code"]),
                    "rationale": copy.deepcopy(source["rationale"]),
                    "citation_ids": _exact_string_array(citation_ids),
                }
            )
        )
    definitions["ProgressiveKnowHowDecision"] = {"anyOf": branches}


def _bind_materialization_coordinate(
    schema: dict[str, Any],
    definitions: dict[str, Any],
    *,
    outline_step: ProgressiveOutlineStep,
    outline_step_sha256: str,
    available_product_refs: tuple[tuple[str, str], ...],
) -> None:
    properties = schema.get("properties")
    step = definitions.get("ProgressiveSkeletonStep")
    if not isinstance(properties, dict) or not isinstance(step, dict):
        raise ProgressiveTransportSchemaError(
            "progressive materialization properties are unavailable"
        )
    step_properties = step.get("properties")
    if not isinstance(step_properties, dict):
        raise ProgressiveTransportSchemaError(
            "progressive materialization step properties are unavailable"
        )
    properties.pop("outline_step_sha256")
    properties["foundation"] = {"type": "null"}
    step_properties.pop("step_id")
    step_properties["planned_analysis_role"] = {
        "type": "string",
        "const": outline_step.planned_analysis_role,
    }
    step_properties["module_id"] = {
        "type": "string",
        "const": outline_step.module_id,
    }
    step_properties["objective"] = {
        "type": "string",
        "const": outline_step.objective,
    }
    step_properties["depends_on"] = _exact_string_array(outline_step.depends_on)
    if outline_step.population_scope is not None:
        for field in ("population_scope", "population_scope_change_reason"):
            value = getattr(outline_step, field)
            step_properties[field] = (
                {"type": "string", "const": value}
                if value is not None else {"type": "null"}
            )
            if field == "population_scope":
                # Module binding below removes null from required choices.
                step_properties[field] = {"anyOf": [step_properties[field], {"type": "null"}]}
    step_properties["scientific_action_id"] = (
        {
            "type": "string",
            "const": outline_step.scientific_action_id,
        }
        if outline_step.scientific_action_id is not None
        else {"type": "null"}
    )
    # The run's action roster offers these fields when any step may use them;
    # the pinned coordinates decide whether this step may.
    owned = coordinate_owned_step_fields(
        module_id=outline_step.module_id,
        scientific_action_id=outline_step.scientific_action_id,
        planned_analysis_role=outline_step.planned_analysis_role,
    )
    for field in COORDINATE_OWNED_STEP_FIELDS:
        if field not in owned:
            step_properties[field] = {"type": "null"}
    product_inputs = step_properties["product_inputs"]
    if not available_product_refs:
        product_inputs["maxItems"] = 0
        return
    definitions["ProgressiveProductRef"] = {
        "anyOf": [
            _closed_object(
                {
                    "producer_step_id": {"type": "string", "const": producer},
                    "product_id": {"type": "string", "const": product},
                }
            )
            for producer, product in available_product_refs
        ]
    }


def _bind_step_rosters(
    definitions: dict[str, Any],
    *,
    variable_names: tuple[str, ...],
    executable_variable_names: tuple[str, ...] | None = None,
    scientific_action_ids: tuple[str, ...],
    allowed_citation_keys: tuple[str, ...],
) -> None:
    step = definitions.get("ProgressiveSkeletonStep")
    table_variable = definitions.get("ProgressiveTableOneVariable")
    model_term = definitions.get("ProgressiveModelTermIntent")
    literature = definitions.get("ProgressiveLiteratureBinding")
    if not all(
        isinstance(value, dict)
        for value in (step, table_variable, model_term, literature)
    ):
        raise ProgressiveTransportSchemaError(
            "progressive skeleton definitions are unavailable"
        )
    step_properties = step.get("properties")
    table_properties = table_variable.get("properties")
    model_properties = model_term.get("properties")
    literature_properties = literature.get("properties")
    if not all(
        isinstance(value, dict)
        for value in (
            step_properties,
            table_properties,
            model_properties,
            literature_properties,
        )
    ):
        raise ProgressiveTransportSchemaError(
            "progressive skeleton property maps are unavailable"
        )
    variable = _string_enum(variable_names)
    executable_variable = _string_enum(
        executable_variable_names
        if executable_variable_names is not None
        else variable_names
    )
    step_properties["raw_inputs"]["items"] = copy.deepcopy(variable)
    for field in ("table_one_group_by", "primary_exposure", "outcome"):
        step_properties[field] = _nullable(executable_variable)
    table_properties["name"] = copy.deepcopy(executable_variable)
    model_properties["name"] = copy.deepcopy(executable_variable)
    # Host-owned (a family template's call from measured missingness); the
    # transport never offers them and the parsers strip a decorated value.
    for field in ProgressiveModelTermIntent.HOST_OWNED_FIELDS:
        model_properties.pop(field, None)
    action_schema: dict[str, Any]
    if scientific_action_ids:
        action_schema = _nullable(_string_enum(scientific_action_ids))
    else:
        action_schema = {"type": "null"}
    step_properties["scientific_action_id"] = action_schema
    from ..contracts.trajectory_design import REPEATED_ACTIONS

    if not set(REPEATED_ACTIONS).intersection(scientific_action_ids):
        step_properties["repeated_measure_spec"] = {"type": "null"}
    if "prediction.discrimination_calibration" not in scientific_action_ids:
        step_properties["bootstrap_spec"] = {"type": "null"}
        definitions.pop("BootstrapSpec", None)
    if "prediction.external_validation" not in scientific_action_ids:
        step_properties["external_validation_spec"] = {"type": "null"}
    for action, field in (
        ("causal_emulation.covariate_balance", "covariate_balance_spec"),
        ("phenotyping.cluster_sizes", "cluster_size_spec"),
        ("prediction.subgroup_fairness", "prediction_subgroup_spec"),
    ):
        if action not in scientific_action_ids:
            step_properties[field] = {"type": "null"}
    # Phenotyping actions cannot consume an association-model functional-form
    # contract (the compiler refuses that family mismatch). Do not carry its
    # schema into an exclusively phenotyping request.
    if scientific_action_ids and all(action.startswith("phenotyping.") for action in scientific_action_ids):
        step_properties["functional_form_spec"] = {"type": "null"}
        definitions.pop("FunctionalFormSpec", None)
    if "phenotyping.cluster_solution" not in scientific_action_ids:
        step_properties["phenotyping_feature_columns"] = {"type": "null"}
    else:
        feature_array = _non_null(step_properties["phenotyping_feature_columns"], field="phenotyping_feature_columns")
        feature_array["items"] = copy.deepcopy(executable_variable)
        step_properties["phenotyping_feature_columns"] = _nullable(feature_array)
    if "phenotyping.outcome_by_cluster" not in scientific_action_ids:
        step_properties["phenotyping_comparison_variables"] = {"type": "null"}

    bindings = step_properties["literature_bindings"]
    if not allowed_citation_keys:
        bindings["maxItems"] = 0
        return
    global_elements = literature_properties["design_elements"]["items"].get("enum")
    if not isinstance(global_elements, list) or not global_elements:
        raise ProgressiveTransportSchemaError(
            "progressive literature design-element vocabulary is not closed"
        )
    method_elements: dict[str, set[str]] = {}
    for card in METHOD_CARDS:
        method_elements.setdefault(card.source_key, set()).update(card.design_elements)
    groups: dict[tuple[str, ...], list[str]] = {}
    for key in allowed_citation_keys:
        elements = tuple(sorted(method_elements.get(key, set(global_elements))))
        groups.setdefault(elements, []).append(key)
    branches: list[dict[str, Any]] = []
    for elements, keys in groups.items():
        element_schema = copy.deepcopy(literature_properties["design_elements"])
        element_schema["items"] = {"type": "string", "enum": list(elements)}
        branches.append(
            _closed_object(
                {
                    "citation_key": _string_enum(keys),
                    "design_elements": element_schema,
                    "application": copy.deepcopy(literature_properties["application"]),
                    "divergence": copy.deepcopy(literature_properties["divergence"]),
                }
            )
        )
    definitions["ProgressiveLiteratureBinding"] = {"anyOf": branches}


def _bind_initial_authorities(
    schema: dict[str, Any],
    definitions: dict[str, Any],
    *,
    analysis_types: tuple[str, ...],
    variable_names: tuple[str, ...],
    cohort_concept_ids: tuple[str, ...],
    know_how_authority: tuple[tuple[str, str, str, str, tuple[str, ...]], ...],
) -> None:
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        raise ProgressiveTransportSchemaError(
            "progressive plan root properties are unavailable"
        )
    # The legacy one-shot skeleton request predates design comparison. Fresh
    # Progressive Planner v2 captures that authority once in its outline, then
    # carries it through host assembly; repeating it in the large fallback
    # schema wastes transport budget and creates a second model-owned copy.
    properties.pop("design_selection", None)
    definitions.pop("ResearchDesignSelection", None)
    definitions.pop("ResearchDesignCandidate", None)
    definitions.pop("CandidateLiteratureDesignDecision", None)
    properties["analysis_type"] = _string_enum(analysis_types)
    robustness = definitions.get("ProgressiveRobustnessIntent")
    predicate = definitions.get("ProgressiveCohortPredicate")
    if not isinstance(robustness, dict) or not isinstance(predicate, dict):
        raise ProgressiveTransportSchemaError(
            "progressive initial-only definitions are unavailable"
        )
    robustness["properties"]["complete_case_variables"]["items"] = _string_enum(
        variable_names
    )
    # A predicate concept may bind through a source concept instead of a raw
    # column.  The compiler/materializer remains the final authority; the run
    # roster only prevents free-form inventions at transport.
    predicate["properties"]["concept_id"] = _string_enum(cohort_concept_ids)
    criterion = definitions.get("ProgressivePopulationCriterion")
    if isinstance(criterion, dict) and isinstance(criterion.get("properties"), dict):
        criterion["properties"]["concept_ids"]["items"] = _string_enum(cohort_concept_ids)

    decisions = properties["know_how_decisions"]
    if not know_how_authority:
        decisions["maxItems"] = 0
        decisions["items"] = {"type": "null"}
        definitions.pop("ProgressiveKnowHowDecision", None)
        return
    definition = definitions.get("ProgressiveKnowHowDecision")
    if not isinstance(definition, dict) or not isinstance(
        definition.get("properties"), dict
    ):
        raise ProgressiveTransportSchemaError(
            "progressive know-how decision definition is unavailable"
        )
    source = definition["properties"]
    branches = []
    for card_id, version, sha256, claim_id, citation_ids in know_how_authority:
        branches.append(
            _closed_object(
                {
                    "card_id": {"type": "string", "const": card_id},
                    "card_version": {"type": "string", "const": version},
                    "card_sha256": {"type": "string", "const": sha256},
                    "claim_id": {"type": "string", "const": claim_id},
                    "disposition": copy.deepcopy(source["disposition"]),
                    "reason_code": copy.deepcopy(source["reason_code"]),
                    "rationale": copy.deepcopy(source["rationale"]),
                    "citation_ids": _exact_string_array(citation_ids),
                }
            )
        )
    definitions["ProgressiveKnowHowDecision"] = {"anyOf": branches}


def _authority_rows(
    authority: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[tuple[str, str, str, str, tuple[str, ...]], ...]:
    rows: list[tuple[str, str, str, str, tuple[str, ...]]] = []
    for card_id, card in sorted((authority or {}).items()):
        claims = card.get("claims") or {}
        if not isinstance(claims, Mapping):
            raise ProgressiveTransportSchemaError(
                f"know-how authority {card_id!r} has no claim mapping"
            )
        for claim_id, citation_ids in sorted(claims.items()):
            rows.append(
                (
                    str(card_id),
                    str(card.get("version") or ""),
                    str(card.get("file_sha256") or ""),
                    str(claim_id),
                    tuple(str(value) for value in citation_ids or ()),
                )
            )
    return tuple(rows)


def _closed_request(
    *, name: str, schema: dict[str, Any], intern_repeated_shapes: bool = False,
) -> StructuredOutputRequest:
    strictify_json_schema(schema)
    if intern_repeated_shapes:
        # Keep the roster enums and bounds of nonempty lists visible to callers
        # that read the named outline definitions.
        schema = intern_schema_shapes(
            schema,
            keep_inline=lambda node: (
                "enum" in node or (node.get("type") == "array" and node.get("maxItems") != 0)
            ),
        )
    try:
        assert_closed_json_schema(schema)
    except StrictJsonSchemaError as exc:
        raise ProgressiveTransportSchemaError(str(exc)) from exc
    return StructuredOutputRequest.from_schema(
        name=name,
        schema=schema,
        strict=True,
    )


def progressive_outline_structured_output_request(
    *,
    analysis_types: Sequence[str],
    variable_names: Sequence[str],
    scientific_action_ids: Sequence[str],
    allowed_literature_citation_keys: Sequence[str] = (),
    design_card_citation_keys: Sequence[str] | None = None,
) -> StructuredOutputRequest:
    """Return the tiny run-bound schema used for the first Planner response."""

    normalized_types = tuple(
        dict.fromkeys(
            str(value).strip() for value in analysis_types if str(value).strip()
        )
    )
    normalized_actions = tuple(
        dict.fromkeys(
            str(value).strip() for value in scientific_action_ids if str(value).strip()
        )
    )
    normalized_variables = tuple(
        dict.fromkeys(
            str(value).strip() for value in variable_names if str(value).strip()
        )
    )
    normalized_citations = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in allowed_literature_citation_keys
            if str(value).strip()
        )
    )
    normalized_design_cards = (
        None
        if design_card_citation_keys is None
        else tuple(
            dict.fromkeys(
                str(value).strip()
                for value in design_card_citation_keys
                if str(value).strip()
            )
        )
    )
    if normalized_design_cards is not None and not set(
        normalized_design_cards
    ).issubset(set(normalized_citations)):
        raise ProgressiveTransportSchemaError(
            "design-card citation keys must be a subset of the sealed citation roster"
        )
    if not normalized_types or not normalized_variables:
        raise ProgressiveTransportSchemaError(
            "progressive outline transport requires analysis-type and variable rosters"
        )
    schema = _without_host_population_scopes(
        copy.deepcopy(ProgressivePlanOutline.model_json_schema(mode="validation"))
    )
    definitions = schema.get("$defs")
    if not isinstance(definitions, dict):
        raise ProgressiveTransportSchemaError("progressive outline schema has no $defs")
    _bind_outline_authorities(
        schema,
        definitions,
        analysis_types=normalized_types,
        variable_names=normalized_variables,
        scientific_action_ids=normalized_actions,
        allowed_citation_keys=normalized_citations,
        design_card_citation_keys=normalized_design_cards,
    )
    return _closed_request(
        name="easyicu_progressive_plan_outline_v1",
        schema=schema,
        intern_repeated_shapes=True,
    )


def progressive_foundation_structured_output_request(
    *,
    outline_sha256: str,
    variable_names: Sequence[str],
    complete_case_variable_names: Sequence[str] | None = None,
    cohort_concept_ids: Sequence[str] = (),
    allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None = None,
    required_cohort_selection_mode: str | None = None,
    required_cohort_name: str | None = None,
    analysis_type: str | None = None,
    require_robustness_intent: bool = False,
    required_reader_display_label_keys: Sequence[str] = (),
    required_binary_display_label_scopes: Sequence[str] = (),
) -> StructuredOutputRequest:
    """Return the run-bound plan-wide contract without any step fields."""

    if not re.fullmatch(r"[0-9a-f]{64}", str(outline_sha256 or "")):
        raise ProgressiveTransportSchemaError(
            "outline_sha256 must be one canonical sha256"
        )
    normalized_variables = tuple(
        dict.fromkeys(
            str(value).strip() for value in variable_names if str(value).strip()
        )
    )
    if not normalized_variables:
        raise ProgressiveTransportSchemaError(
            "progressive foundation transport requires a variable roster"
        )
    normalized_concepts = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in (cohort_concept_ids or normalized_variables)
            if str(value).strip()
        )
    )
    normalized_complete_case_variables = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in (
                complete_case_variable_names
                if complete_case_variable_names is not None
                else normalized_variables
            )
            if str(value).strip()
        )
    )
    if not normalized_complete_case_variables:
        raise ProgressiveTransportSchemaError(
            "progressive foundation requires at least one eligible "
            "complete-case variable"
        )
    if not set(normalized_complete_case_variables).issubset(normalized_variables):
        raise ProgressiveTransportSchemaError(
            "complete-case variable roster must be a subset of the run roster"
        )
    schema = copy.deepcopy(
        ProgressiveFoundationMaterialization.model_json_schema(mode="validation")
    )
    properties = schema.get("properties")
    definitions = schema.get("$defs")
    if not isinstance(properties, dict) or not isinstance(definitions, dict):
        raise ProgressiveTransportSchemaError(
            "progressive foundation schema properties are unavailable"
        )
    properties.pop("outline_sha256")
    label_keys = list(dict.fromkeys([
        *required_reader_display_label_keys,
        *(f"{scope}={level}" for scope in required_binary_display_label_scopes for level in (0, 1)),
    ]))
    if label_keys:
        definitions["ProgressivePlanFoundation"]["properties"]["display_labels"] = {
            "type": "object",
            "properties": {key: {"type": "string", "minLength": 1} for key in label_keys},
            "required": label_keys,
            "additionalProperties": False,
        }
    _bind_foundation_authorities(
        definitions,
        variable_names=normalized_variables,
        complete_case_variable_names=normalized_complete_case_variables,
        cohort_concept_ids=normalized_concepts,
        know_how_authority=_authority_rows(allowed_know_how_decisions),
        required_cohort_selection_mode=required_cohort_selection_mode,
        required_cohort_name=required_cohort_name,
        analysis_type=analysis_type,
    )
    if require_robustness_intent:
        if str(analysis_type or "").strip().casefold() == "descriptive_epidemiology":
            raise ProgressiveTransportSchemaError(
                "descriptive epidemiology cannot require effect-style robustness"
            )
        foundation = definitions.get("ProgressivePlanFoundation")
        foundation_properties = (
            foundation.get("properties") if isinstance(foundation, dict) else None
        )
        if not isinstance(foundation_properties, dict):
            raise ProgressiveTransportSchemaError(
                "progressive foundation properties are unavailable"
            )
        foundation_properties["robustness_intents"]["minItems"] = 1
    return _closed_request(
        name="easyicu_progressive_plan_foundation_v1",
        schema=schema,
    )


def progressive_step_materialization_request(
    *,
    outline_step: ProgressiveOutlineStep,
    outline_step_sha256: str,
    variable_names: Sequence[str],
    executable_variable_names: Sequence[str] | None = None,
    scientific_action_ids: Sequence[str],
    allowed_literature_citation_keys: Sequence[str] = (),
    available_product_refs: Sequence[tuple[str, str]] = (),
) -> StructuredOutputRequest:
    """Return one coordinate-bound schema for the current step only."""

    if not re.fullmatch(r"[0-9a-f]{64}", str(outline_step_sha256 or "")):
        raise ProgressiveTransportSchemaError(
            "outline_step_sha256 must be one canonical sha256"
        )
    normalized_variables = tuple(
        dict.fromkeys(
            str(value).strip() for value in variable_names if str(value).strip()
        )
    )
    normalized_actions = tuple(
        dict.fromkeys(
            str(value).strip() for value in scientific_action_ids if str(value).strip()
        )
    )
    normalized_executable_variables = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in (
                executable_variable_names
                if executable_variable_names is not None
                else normalized_variables
            )
            if str(value).strip()
        )
    )
    normalized_citations = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in allowed_literature_citation_keys
            if str(value).strip()
        )
    )
    if not normalized_variables:
        raise ProgressiveTransportSchemaError(
            "progressive step transport requires a variable roster"
        )
    if not normalized_executable_variables:
        if outline_step.module_id in {
            "adjusted_association",
            "exposure_outcome_distribution",
            "continuous_outcome_summary",
            "table_one",
        }:
            raise ProgressiveTransportSchemaError(
                "statistical step transport requires an executable variable roster"
            )
        # Non-statistical module shapes replace these definitions with null
        # fields below. Keep their unused base definitions provider-valid even
        # when the outline contains only a host navigation coordinate.
        normalized_executable_variables = normalized_variables
    if not set(normalized_executable_variables).issubset(normalized_variables):
        raise ProgressiveTransportSchemaError(
            "executable variable roster must be a subset of the step roster"
        )
    if (
        outline_step.scientific_action_id is not None
        and outline_step.scientific_action_id not in normalized_actions
    ):
        raise ProgressiveTransportSchemaError(
            "outline scientific action is outside the run-bound action roster"
        )
    normalized_products: list[tuple[str, str]] = []
    for producer, product in product_refs_for_materialization_coordinate(
        outline_step,
        available_product_refs,
    ):
        producer_id = str(producer or "").strip()
        product_id = str(product or "").strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,79}", producer_id):
            raise ProgressiveTransportSchemaError(
                f"invalid available product producer {producer_id!r}"
            )
        if not re.fullmatch(r"[a-z][a-z0-9_]*:[a-z][a-z0-9_]*", product_id):
            raise ProgressiveTransportSchemaError(
                f"invalid available product token {product_id!r}"
            )
        coordinate = (producer_id, product_id)
        if coordinate not in normalized_products:
            normalized_products.append(coordinate)
    schema = _without_host_population_scopes(
        copy.deepcopy(ProgressiveStepMaterialization.model_json_schema(mode="validation"))
    )
    definitions = schema.get("$defs")
    if not isinstance(definitions, dict):
        raise ProgressiveTransportSchemaError(
            "progressive materialization schema has no $defs"
        )
    _bind_step_rosters(
        definitions,
        variable_names=normalized_variables,
        executable_variable_names=normalized_executable_variables,
        scientific_action_ids=normalized_actions,
        allowed_citation_keys=normalized_citations,
    )
    step_definition = definitions.get("ProgressiveSkeletonStep")
    step_properties = (
        step_definition.get("properties") if isinstance(step_definition, dict) else None
    )
    if not isinstance(step_properties, dict) or not isinstance(
        step_properties.get("literature_bindings"), dict
    ):
        raise ProgressiveTransportSchemaError(
            "progressive step literature roster is unavailable"
        )
    step_properties["literature_bindings"]["minItems"] = len(normalized_citations)
    step_properties["literature_bindings"]["maxItems"] = len(normalized_citations)
    _bind_materialization_coordinate(
        schema,
        definitions,
        outline_step=outline_step,
        outline_step_sha256=outline_step_sha256,
        available_product_refs=tuple(normalized_products),
    )
    _bind_step_module_shape(
        definitions,
        locked_module_id=outline_step.module_id,
        locked_has_dependencies=bool(outline_step.depends_on),
        locked_has_available_products=bool(normalized_products),
    )
    owned = coordinate_owned_step_fields(module_id=outline_step.module_id,
        scientific_action_id=outline_step.scientific_action_id, planned_analysis_role=outline_step.planned_analysis_role)
    if "data_preparation" in owned:
        from ..contracts.model_terms import DataPreparationPlan, DEFAULT_IMPUTATION_CONFIG

        preparation_schema = DataPreparationPlan.model_json_schema()
        definitions.update(preparation_schema.pop("$defs", {}))
        definitions["DataPreparationPlan"] = preparation_schema
        for field in ("m", "iterations", "donors", "seed"):
            definitions["MissingDataPlan"]["properties"][field]["const"] = getattr(DEFAULT_IMPUTATION_CONFIG, field)
        definitions["ImputationVariable"]["properties"]["name"] = _string_enum(normalized_executable_variables)
        # Module shaping copies the step into a standard/custom branch. Bind
        # every resulting owner branch, rather than an obsolete base object.
        shaped = definitions["ProgressiveSkeletonStep"]
        for branch in shaped.get("anyOf", [shaped]):
            branch["properties"]["data_preparation"] = _nullable({"$ref": "#/$defs/DataPreparationPlan"})
    return _closed_request(
        name="easyicu_progressive_step_materialization_v1",
        schema=schema,
    )


def product_refs_for_materialization_coordinate(
    outline_step: ProgressiveOutlineStep,
    available_product_refs: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Expose only product edges the frozen outline can legally consume.

    Visualization products are strict result sources: their registered owner
    must be a direct outline dependency.  Showing unrelated prefix products in
    the current-step prompt/schema creates an impossible repair because the
    same schema freezes ``depends_on``.  Other modules retain the complete
    prefix registry and remain governed by the compiler's module contract.
    """

    refs = tuple(available_product_refs)
    if outline_step.module_id != "visualization":
        return refs
    dependencies = set(outline_step.depends_on)
    return tuple(ref for ref in refs if ref[0] in dependencies)


@lru_cache(maxsize=64)
def _request_cached(
    kind: str,
    analysis_types: tuple[str, ...],
    variable_names: tuple[str, ...],
    cohort_concept_ids: tuple[str, ...],
    scientific_action_ids: tuple[str, ...],
    allowed_citation_keys: tuple[str, ...],
    know_how_authority: tuple[tuple[str, str, str, str, tuple[str, ...]], ...],
) -> StructuredOutputRequest:
    model = ProgressivePlanSkeleton if kind == "initial" else ProgressiveSuffixRevision
    schema = _without_host_population_scopes(
        copy.deepcopy(model.model_json_schema(mode="validation"))
    )
    definitions = schema.get("$defs")
    if not isinstance(definitions, dict):
        raise ProgressiveTransportSchemaError("progressive schema has no $defs")
    definitions["ProgressiveSkeletonStep"]["properties"].pop("data_preparation", None)
    # A restricted-cohort robustness variant is added by the host from its own
    # variant menu; the Planner neither sees nor authors it.
    # (The suffix revision schema does not carry robustness intents at all.)
    definitions.get("ProgressiveRobustnessIntent", {}).get("properties", {}).pop(
        "cohort_exclusion", None
    )
    _bind_step_rosters(
        definitions,
        variable_names=variable_names,
        scientific_action_ids=scientific_action_ids,
        allowed_citation_keys=allowed_citation_keys,
    )
    if kind == "initial":
        _bind_initial_authorities(
            schema,
            definitions,
            analysis_types=analysis_types,
            variable_names=variable_names,
            cohort_concept_ids=cohort_concept_ids,
            know_how_authority=know_how_authority,
        )
    _bind_step_module_shape(definitions)
    strictify_json_schema(schema)
    try:
        assert_closed_json_schema(schema)
    except StrictJsonSchemaError as exc:
        raise ProgressiveTransportSchemaError(str(exc)) from exc
    return StructuredOutputRequest.from_schema(
        name=(
            "easyicu_progressive_plan_skeleton_v1"
            if kind == "initial"
            else "easyicu_progressive_plan_suffix_v1"
        ),
        schema=intern_schema_shapes(compact_schema_definition_names(schema)),
        strict=True,
    )


def progressive_structured_output_request(
    *,
    analysis_types: Sequence[str],
    variable_names: Sequence[str],
    cohort_concept_ids: Sequence[str] = (),
    scientific_action_ids: Sequence[str],
    allowed_literature_citation_keys: Sequence[str] = (),
    allowed_know_how_decisions: Mapping[str, Mapping[str, Any]] | None = None,
    suffix: bool = False,
) -> StructuredOutputRequest:
    """Return an immutable strict schema narrowed to this run's authorities."""

    normalized_types = tuple(
        dict.fromkeys(
            str(value).strip() for value in analysis_types if str(value).strip()
        )
    )
    normalized_variables = tuple(
        dict.fromkeys(
            str(value).strip() for value in variable_names if str(value).strip()
        )
    )
    normalized_actions = tuple(
        dict.fromkeys(
            str(value).strip() for value in scientific_action_ids if str(value).strip()
        )
    )
    normalized_citations = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in allowed_literature_citation_keys
            if str(value).strip()
        )
    )
    if not normalized_types or not normalized_variables:
        raise ProgressiveTransportSchemaError(
            "progressive transport requires analysis-type and variable rosters"
        )
    normalized_concepts = tuple(
        dict.fromkeys(
            str(value).strip()
            for value in (cohort_concept_ids or normalized_variables)
            if str(value).strip()
        )
    )
    return _request_cached(
        "suffix" if suffix else "initial",
        normalized_types,
        normalized_variables,
        normalized_concepts,
        normalized_actions,
        normalized_citations,
        _authority_rows(allowed_know_how_decisions) if not suffix else (),
    )


__all__ = [
    "ProgressiveTransportSchemaError",
    "parse_progressive_step_materialization",
    "parse_progressive_model",
    "parse_progressive_foundation_materialization",
    "product_refs_for_materialization_coordinate",
    "progressive_foundation_structured_output_request",
    "progressive_outline_structured_output_request",
    "progressive_step_materialization_request",
    "progressive_structured_output_request",
]
