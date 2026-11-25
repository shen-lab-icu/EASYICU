"""Aggregate definitions owned by the native PI table builder."""

from typing import Literal, TypedDict, get_args

from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.concept.export_metadata import metadata_definition_for_concept
from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES, CONCEPT_OUTPUT_LOAD_SOURCES
from easyicu.datasource import LAB_PRE_ICU_LOOKBACK_HOURS, LAB_WINDOW_HOURS
from easyicu.resources import registered_definition

from .builder_aki import is_aki

RuleSlot = Literal["validity_filter", "source_precedence", "window", "tie_break",
                   "weighting", "censoring", "missingness", "code_list"]


class RuleElement(TypedDict):
    value: str | int | float | dict | list
    origin: Literal["engine_default", "producer", "declared"]
    applied: bool
    disclosure: str


_WINDOWED = {
    "validity_filter": "Concept bounds exclude out-of-range observations without disclosing a count.",
    "tie_break": "Window summaries support mean, median, minimum and maximum.",
    "weighting": "Each observation has equal weight.",
    "missingness": "Left join; missing observations remain missing.",
    "code_list": "Only the definition version is surfaced when available.",
}
_FAMILY_DEFAULTS = {
    "labs": {
        "source_precedence": "MIIV labs roll to the earliest ICU discharge at or after collection. "
        f"Fallback uses a ±{LAB_WINDOW_HOURS} h stay window and {LAB_PRE_ICU_LOOKBACK_HOURS} h pre-ICU lookback.",
        "code_list": "Lab item codes are not surfaced.",
    },
    "vitals": {"source_precedence": "Invasive versus non-invasive MAP precedence is internal to the producer."},
    "aki": {
        "source_precedence": "Reference profile with any active renal replacement therapy.",
        "window": "Lowest strictly prior creatinine, with no imputed baseline; urine uses complete 6, 12 and 24 h windows.",
        "weighting": "Urine uses a unique static weight per stay; otherwise urine stage is missing.",
        "missingness": "Under available criteria, one assessed negative can yield stage 0. Dialysis screening defaults on for AKI builds.",
    },
    "sepsis": {
        "source_precedence": "Suspected infection pairs antibiotics then culture within 24 h or culture then antibiotics within 72 h.",
        "window": "SOFA increase of at least 2 from the cumulative minimum between 48 h before and 24 h after suspected infection.",
        "tie_break": "Only the first suspected-infection event is evaluated.",
        "missingness": "Positive-only events; absence does not establish a negative.",
        "code_list": "Infection codes vary by database; eICU uses a keyword match.",
    },
    "ventilation": {"window": "The builder cannot summarize duration-bearing ventilation windows."},
    "vasopressors": {
        "source_precedence": "Vasopressor equivalence factors are not disclosed.",
        "weighting": "Mean rates are unweighted; cumulative dose is not computed.",
    },
    "output": {
        "tie_break": "The builder cannot sum urine observations; daily totals require complete 24 h coverage.",
        "weighting": "Weight normalization requires a unique static weight.",
        "censoring": "Urine producers clip completed windows at the terminal time.",
    },
    "outcome": {
        "source_precedence": "Mortality status follows the database profile.",
        "window": "Landmark analyses restart follow-up at the landmark.",
        "censoring": "Fixed-horizon mortality censors at the horizon and excludes unsupported follow-up; LOS includes deaths.",
    },
}


def _rule_family(key, registered):
    if is_aki(key):
        return "aki"
    groups = CONCEPT_GROUPS_INTERNAL
    if getattr(registered, "callback", None) == "sep3" or any(key in groups[g] for g in groups if g.startswith("sepsis3_")):
        return "sepsis"
    category = getattr(registered, "category", None)
    if category in {"chemistry", "blood gas", "hematology"}:
        return "labs"
    if category == "respiratory" and getattr(registered, "target", None) == "win_tbl":
        return "ventilation"
    if category == "medications" and key in CONCEPT_GROUPS_INTERNAL["vasopressors"]:
        return "vasopressors"
    if category == "output" and key not in groups["renal"]:
        return None
    return "outcome" if key in groups["outcome"] else category if category != "outcome" else None


def _rule_elements(record, producer, registered, declare, executed) -> dict[RuleSlot, RuleElement]:
    window = record["window"]
    windowed = isinstance(window, dict)
    defaults = {**(_WINDOWED if windowed else {}), **_FAMILY_DEFAULTS.get(_rule_family(record["key"], registered), {})}
    bounds = {field: bound for field in ("minimum", "maximum") if (bound := getattr(registered, field, None)) is not None}
    clipping = window.get("builder_terminal_clipping") if windowed else None
    version = producer.get("definition_version") or getattr(registered, "definition_version", None)
    values = {
        "validity_filter": producer.get("filter_bounds") or bounds or None,
        "source_precedence": record["linkage"] or producer.get("profile"),
        "window": {**window, **{k: record[k] for k in ("baseline", "terminal_clipping") if record.get(k)}} if windowed else None,
        "tie_break": record["aggregation"] if record["aggregation"] != "none" else None,
        "censoring": clipping,
        "missingness": producer.get("missing_components") or record["absence_semantics"],
        "code_list": int(version) if isinstance(version, str) and version.isdecimal() else version,
    }
    rules: dict[RuleSlot, RuleElement] = {}
    for slot in get_args(RuleSlot):
        value, disclosure = values.get(slot), defaults.get(slot, "")
        if slot == "censoring" and clipping is not None:
            action = "clipped at the configured endpoint" if clipping else "not clipped at ICU discharge"
            disclosure = f"Window {action}. {disclosure}".rstrip()
        origin, applied = ("producer" if value is not None else "engine_default"), True
        if slot in declare:
            applied = slot in executed
            disclosure = f"Applied via typed setting ({_display(value)[:240]})." if applied else ""
            value, origin = declare[slot], "declared"
        rules[slot] = RuleElement(value=(disclosure or "unspecified") if value is None else value,
                                  origin=origin, applied=applied, disclosure=disclosure)
    return rules


_REQUIRED = frozenset({
    "key", "source_concept", "window", "aggregation", "missing_handling", "absence_semantics",
    "linkage", "baseline", "units", "population_rules", "null_reasons",
})
_OPTIONAL = frozenset({
    "terminal_clipping", "unit_validation", "availability", "missing_components",
    "criterion_combinations", "rrt_scope", "profile", "smoothing", "rule_elements",
})


def is_definition_record(value: object) -> bool:
    return (
        isinstance(value, dict) and _REQUIRED <= value.keys() <= _REQUIRED | _OPTIONAL
        and isinstance(value["key"], str) and isinstance(value["population_rules"], dict)
        and isinstance(value["null_reasons"], dict)
    )


def definition_record(key, population_rules, *, window="stay-level", aggregation="none",
                      semantics=None, owner=None, availability=None, declare=None, executed=()):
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
    registered = registered or (registered_definition(record["source_concept"]) if not population else None)
    record["rule_elements"] = _rule_elements(record, producer, registered, declare or {}, executed)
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
                for key, value in record.items() if key not in {"key", "null_reasons", "rule_elements"}
            )
            lines.append(f"- **{record['key']}** ({build['path']}). " + " | ".join(fields))
            if record["key"] != "population" and (rules := record.get("rule_elements")):
                slots = []
                for slot, rule in rules.items():
                    value = _display(rule["value"])
                    note = rule["disclosure"]
                    detail = "; declared, not applied by the builder" if not rule["applied"] else f"; {note}" if note and note != value else ""
                    slots.append(f"{slot}: {value} [{rule['origin']}{detail}]")
                lines.append("  - " + " | ".join(slots))
    return "\n\n### Builder definitions\n\n" + "\n".join(lines) if lines else ""
