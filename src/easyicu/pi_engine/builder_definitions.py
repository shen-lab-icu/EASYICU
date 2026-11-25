"""Aggregate definitions owned by the native PI table builder."""

from easyicu.concept.export_metadata import metadata_definition_for_concept
from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES, CONCEPT_OUTPUT_LOAD_SOURCES
from easyicu.resources import registered_definition

_REQUIRED = frozenset({
    "key", "source_concept", "window", "aggregation", "missing_handling", "absence_semantics",
    "linkage", "baseline", "units", "population_rules", "null_reasons",
})
_OPTIONAL = frozenset({
    "terminal_clipping", "unit_validation", "availability", "missing_components",
    "criterion_combinations", "rrt_scope", "profile", "smoothing",
})


def is_definition_record(value: object) -> bool:
    return (
        isinstance(value, dict) and _REQUIRED <= value.keys() <= _REQUIRED | _OPTIONAL
        and isinstance(value["key"], str) and isinstance(value["population_rules"], dict)
        and isinstance(value["null_reasons"], dict)
    )


def definition_record(key, population_rules, *, window="stay-level", aggregation="none",
                      semantics=None, owner=None, availability=None):
    producer = owner or {}
    population = key == "population"
    value_key = "aki_stage_reference" if key == "kdigo_aki" else key
    registered = registered_definition(value_key) if not population else None
    units = None if population else metadata_definition_for_concept(value_key, "", {value_key: registered}).units
    record = {
        "key": key,
        "source_concept": None if population else CONCEPT_OUTPUT_LOAD_SOURCES.get(
            key, COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(key, key)
        ),
        "window": window,
        "aggregation": aggregation,
        "missing_handling": (
            "Selection bounds require observed values. Missing dialysis history cannot establish a negative."
            if population else
            "Left join on ICU stay without a fallback key. Unmatched or missing values remain missing."
            + (" Aggregation uses nonmissing values within the window." if window != "stay-level" else "")
        ),
        "absence_semantics": semantics,
        **{field: producer.get(field) for field in
           ("linkage", "baseline", "terminal_clipping", "unit_validation")},
        "units": producer.get("units") or units or None,
        "population_rules": population_rules,
        "availability": None if availability is None else {
            "status": availability.status, "reason": availability.reason_code or availability.reason,
            **({"prior_window": availability.prior_window} if availability.prior_window is not None else {}),
        },
        **{field: producer[field] for field in
           ("missing_components", "criterion_combinations", "rrt_scope", "profile", "smoothing")
           if field in producer},
    }
    record["null_reasons"] = {
        field: "No producer declaration." for field, value in record.items() if value is None
    }
    if population:
        record["null_reasons"] = dict.fromkeys(record["null_reasons"], "Population selection has no concept value.")
    elif semantics is None:
        record["null_reasons"]["absence_semantics"] = "No event absence policy applies."
    return record


def _display(value):
    if isinstance(value, dict):
        return ", ".join(f"{key.replace('_', ' ')} = {_display(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(_display(item) for item in value) or "none"
    if value is None:
        return "unspecified"
    return str(value).replace("<", "below ")


def render_definitions(builds: list[dict]) -> str:
    lines = []
    for build in builds:
        for record in build["definitions"]:
            reasons = record["null_reasons"]
            fields = (
                f"{key.replace('_', ' ').capitalize()} = "
                f"{reasons[key] if value is None else _display(value)}"
                for key, value in record.items() if key not in {"key", "null_reasons"}
            )
            lines.append(f"- **{record['key']}** ({build['path']}). " + " | ".join(fields))
    return "\n\n### Builder definitions\n\n" + "\n".join(lines) if lines else ""
