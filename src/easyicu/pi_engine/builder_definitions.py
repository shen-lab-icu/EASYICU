"""Aggregate definitions owned by the native PI table builder."""

import re
from collections.abc import Collection
from typing import Literal, TypedDict, get_args

from easyicu.concept.availability_signal import ConceptEvaluationReason
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.concept.definition_identity import resolve_definition_id
from easyicu.concept.export_metadata import metadata_definition_for_concept
from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES, CONCEPT_OUTPUT_LOAD_SOURCES
from easyicu.resources import registered_definition

from .builder_aki import is_aki
from .builder_context import REFERENCE, population_context_from_build

RuleSlot = Literal["validity_filter", "source_precedence", "window", "tie_break",
                   "weighting", "censoring", "missingness", "code_list"]


class RuleElement(TypedDict):
    value: str | int | float | dict | list
    origin: Literal["engine_default", "producer", "declared"]
    applied: bool
    disclosure: str



class DefaultEntry(TypedDict):
    value: str | None
    reason: Literal["engine_default", "no_producer_declaration"]
    code: str


_WINDOWED = {
    "validity_filter": "no_numeric_bounds_in_concept_dict",
    "tie_break": "mean_median_min_max_first_last_sum_count_any",
    "censoring": {
        "start": "none",
        "icu_stay_end": "icu_discharge_or_death",
        "hospitalization_end": "hospital_discharge",
    },
    "weighting": "equal_observation_weight",
    "missingness": "left_join_preserve_missing",
    "code_list": "concept_dict_unregistered",
}

_FAMILY_DEFAULTS = {
    "labs": {
        "source_precedence": "miiv_earliest_eligible_icu_discharge_with_fallback",
    },
    "vitals": {"source_precedence": "map_precedence_producer_internal"},
    "aki": {
        "source_precedence": "reference_profile_any_active_rrt",
        "window": "strictly_prior_creatinine_complete_urine_windows_no_imputation",
        "weighting": "unique_static_weight",
        "missingness": "available_criteria_renal_outcome_dialysis_screen",
    },
    "sepsis": {
        "source_precedence": "antibiotics_to_culture_24h_or_culture_to_antibiotics_72h",
        "window": "sofa_delta_2_from_cumulative_minimum_si_minus_48h_plus_24h",
        "tie_break": "first_suspected_infection_only",
        "missingness": "positive_only_event",
        "code_list": "database_specific_infection_codes_eicu_keyword_match",
    },
    "ventilation": {"window": "duration_table_unsupported"},
    "vasopressors": {"source_precedence": "concept_dict_vasopressor_callback"},
    "output": {"weighting": "unique_static_weight"},
    "outcome": {
        "source_precedence": "mortality_meaning_from_profile",
        "window": "followup_restarts_at_landmark",
        "censoring": "horizon_censor_exclude_unsupported",
    },
}

def _rule_family(key: str, registered=None, *, for_skill=False) -> str | None:
    if registered is None and for_skill:
        registered = registered_definition(key)
    if is_aki(key):
        return "aki"
    groups = CONCEPT_GROUPS_INTERNAL
    if getattr(registered, "callback", None) == "sep3" or any(key in groups[g] for g in groups if g.startswith("sepsis3_")):
        return "sepsis"
    category = getattr(registered, "category", None)
    if key in groups["vasopressors"]:
        return "vasopressors"
    if category in {"chemistry", "blood gas", "hematology"}:
        return "labs"
    if category == "respiratory" and getattr(registered, "target", None) == "win_tbl":
        return "ventilation"
    if category == "output":
        return "output" if key in groups["renal"] and key.startswith(("urine", "uo_")) else None
    if key in groups["outcome"]:
        return "outcome"
    if for_skill and category != "outcome":
        return {"neurology": "neurological", "ventilator": "ventilation"}.get(category, category)
    return "vitals" if category == "vitals" else None


def _public_version(version):
    if not isinstance(version, str):
        return version
    if version.isdecimal():
        return int(version)
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", version):
        return f"v{version}"
    if re.fullmatch(r"[0-9a-fA-F]{40}", version):
        return f"sha1-{version[:12]}"
    return version


def _concept_code_list(record, registered, producer):
    explicit = producer.get("definition_version")
    version = getattr(registered, "definition_version", None)
    public = _public_version(explicit or version)
    identity = record.get("definition_id")
    if not identity and registered is None:
        return public
    source = record["source_concept"]
    if explicit:
        identity = f"{(identity or source).split('@', 1)[0]}@{public}"
    facts = {"definition_id": identity or f"{source}@{public or 'v1'}"}
    groups = (getattr(registered, "sources", None) or {}).values()
    tables = {entry.table for group in groups for entry in group}
    if tables := sorted(tables - {None, ""}):
        facts["source_tables"] = tables
    if contract := getattr(registered, "clinical_contract_id", None):
        status = getattr(registered, "clinical_status", None)
        facts["clinical_contract"] = {"id": contract, "status": status}
    return facts


def _rule_elements(record, producer, registered, declare, executed) -> dict[RuleSlot, RuleElement]:
    window = record["window"]
    windowed = isinstance(window, dict)
    concept_key = (window.get("concept_key") if windowed else None) or record["key"]
    los_death = producer.get("los_death") or ("include" if concept_key in {"los_icu", "los_hosp"} else None)
    clip = window.get("clip") if windowed else None
    defaults = _WINDOWED.copy() if windowed else {}
    defaults.update(_FAMILY_DEFAULTS.get(_rule_family(concept_key, registered), {}))
    bounds = {field: getattr(registered, field, None) for field in ("minimum", "maximum")}
    bounds = {field: bound for field, bound in bounds.items() if bound is not None}
    context = {key: record[key] for key in ("baseline", "terminal_clipping") if record.get(key)}
    values = {
        "validity_filter": producer.get("filter_bounds") or bounds or None,
        "source_precedence": producer.get("linkage") or producer.get("profile"),
        "window": {**window, **context} if windowed else None,
        "tie_break": record["aggregation"] if windowed else None,
        "censoring": los_death or clip,
        "missingness": producer.get("missing_components")
        or record["absence_semantics"],
        "code_list": _concept_code_list(record, registered, producer),
    }
    if not values["source_precedence"] and "source_precedence" not in defaults:
        values["source_precedence"] = record["linkage"]
    rules: dict[RuleSlot, RuleElement] = {}
    for slot in get_args(RuleSlot):
        default = defaults.get(slot, "unspecified")
        value = values.get(slot)
        origin = "engine_default" if value is None else "producer"
        value = default if value is None else value
        disclosure = ""
        if slot == "censoring" and los_death:
            origin = "declared" if "los_death" in producer else "engine_default"
        elif slot == "censoring" and clip:
            origin = clip["origin"]
            if clip["end"] == "icu_discharge_or_death" and not window["builder_terminal_clipping"]:
                disclosure = "Window not clipped at ICU discharge."
        elif slot in defaults:
            disclosure = f"Engine default: {_display(default).replace('_', ' ')}."
        applied = slot not in declare or slot in executed
        if slot == "censoring":
            applied = applied and los_death != "competing_declared"
        if slot in declare:
            if applied:
                disclosure = f"{disclosure} Applied via typed setting ({_display(value)}).".strip()[:300]
            value = declare[slot]
            origin = "declared"
        rules[slot] = RuleElement(value=value, origin=origin, applied=applied, disclosure=disclosure)
    return rules


_REQUIRED = frozenset({
    "key", "source_concept", "window", "aggregation", "missing_handling", "absence_semantics",
    "linkage", "baseline", "units", "population_rules", "null_reasons",
})
_OPTIONAL = frozenset(
    {
        "terminal_clipping",
        "unit_validation",
        "availability",
        "missing_components",
        "criterion_combinations",
        "rrt_scope",
        "profile",
        "smoothing",
        "rule_elements",
        "definition_id",
        "clinical_contract",
        "definition_references",
    }
)
_ABSENCE_FIELDS = ("absence", "absence_rule", "absence_assessment", "sepsis_definition")
_OPTIONAL |= frozenset((*_ABSENCE_FIELDS, "defaults", "source_support", "timing"))


def is_definition_record(value: object) -> bool:
    return (
        isinstance(value, dict) and _REQUIRED <= value.keys() <= _REQUIRED | _OPTIONAL
        and isinstance(value["key"], str) and isinstance(value["population_rules"], dict)
        and isinstance(value["null_reasons"], dict)
    )


def _resolve_public_definition_id(key: str, source_concept: str | None) -> str | None:
    for candidate in filter(None, (key, source_concept)):
        try:
            resolved = resolve_definition_id(candidate)
        except KeyError:
            continue
        concept, version = resolved.rsplit("@", 1)
        return (
            f"{concept}@sha1-{version[:12]}"
            if re.fullmatch(r"[0-9a-fA-F]{40}", version)
            else resolved
        )
    return None


def _entry(value: str | None, reason: Literal["engine_default", "no_producer_declaration"], code: str) -> DefaultEntry:
    return {"value": value, "reason": reason, "code": code}


def _defaults(record: dict, defaulted: Collection[str], *, empty_cohort: bool) -> dict[str, DefaultEntry]:
    out: dict[str, DefaultEntry] = {}
    for field, code in (("units", "missing_units"), ("unit_validation", "missing_unit_validation")):
        if record[field] is None and not empty_cohort:
            out[field] = _entry(None, "no_producer_declaration", code)
    clip = record["window"].get("clip") if isinstance(record["window"], dict) else None
    if isinstance(clip, dict) and clip.get("origin") == "engine_default":
        out["window.clip"] = _entry(clip.get("end"), "engine_default", "default_terminal_clip")
    if "absence" in defaulted and "absence" in record:
        val = record["absence"]
        code = "default_assessable_negative" if val == "assessable_negative" else "default_as_recorded"
        out["absence"] = _entry(val, "engine_default", code)
    if "missing_components" in defaulted and isinstance(record.get("missing_components"), dict):
        out["missing_components"] = _entry(record["missing_components"]["mode"], "engine_default", "default_missing_components")
    return out


def definition_record(key, population_rules, *, window="stay-level", aggregation="none",
                      semantics=None, owner=None, availability=None, declare=None, executed=(), defaulted=(), empty_cohort=False):
    producer = owner or {}
    population = key == "population"
    value_key = "aki_stage_reference" if key == "kdigo_aki" else key
    registered = registered_definition(value_key) if not population else None
    units = None if population else metadata_definition_for_concept(value_key, "", {value_key: registered}).units
    reason_code = availability.reason_code if availability is not None else None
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
            "status": availability.status,
            "reason": (
                reason_code
                if type(reason_code) is str and reason_code in get_args(ConceptEvaluationReason)
                else availability.reason
            ),
            **({"prior_window": availability.prior_window} if availability.prior_window is not None else {}),
        },
        **{field: producer[field] for field in
           ("missing_components", "criterion_combinations", "rrt_scope", "profile", "smoothing")
           if field in producer},
    }
    if not population:
        source = record["source_concept"]
        if identity := _resolve_public_definition_id(key, source):
            record["definition_id"] = identity
        registered = registered or registered_definition(source)
        codes = _concept_code_list(record, registered, producer)
        if isinstance(codes, dict):
            record.update({k: v for k, v in codes.items() if k in _OPTIONAL})
            linkage = {k: v for k, v in codes.items() if k == "source_tables"}
            if callback := getattr(registered, "callback", None):
                linkage["callback"] = callback
            record["linkage"] = record["linkage"] or linkage or None
        clip = "not_applicable_stay_level"
        if isinstance(window, dict):
            clip = window.get("clip")
        if record["terminal_clipping"] is None:
            record["terminal_clipping"] = clip
        lookback = getattr(registered, "pre_admission_lookback_hours", None)
        if record["baseline"] is None and lookback is not None:
            record["baseline"] = {"pre_admission_lookback_hours": lookback}
        if record["unit_validation"] is None and record["units"]:
            record["unit_validation"] = {"concept_dict_units": record["units"]}
    record["null_reasons"] = {
        field: "not_declared_in_concept_dict_or_receipt"
        for field, value in record.items()
        if value is None
    }
    if population:
        record["null_reasons"] = dict.fromkeys(record["null_reasons"], "Population selection has no concept value.")
    elif semantics is None:
        record["null_reasons"]["absence_semantics"] = "No event absence policy applies."
    for field in (*_ABSENCE_FIELDS, "source_support", "timing"):
        if field in producer:
            record[field] = producer[field]
    if not population:
        record["rule_elements"] = _rule_elements(record, producer, registered, declare or {}, executed)
        if defaults := _defaults(record, defaulted, empty_cohort=empty_cohort):
            record["defaults"] = defaults
    return record


def _display(value):
    if isinstance(value, dict):
        return ", ".join(f"{key.replace('_', ' ')} = {_display(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(_display(item) for item in value) or "none"
    if value is None:
        return "unspecified"
    return re.sub(r"<(?!=)", "below ", str(value))


def render_cohort(builds: list[dict]) -> str:
    lines = []
    for version, build in enumerate(builds, 1):
        context = population_context_from_build(build)
        criteria = context["population"]["criteria"] if context else ()
        if context is not None:
            t0 = context["time_zero"]
            lines.append(f"**{build.get('path')}** (build {version}, context v{context['schema_version']}) "
                         f"Time zero {t0['anchor']} ({t0['time_zero_hours']} h), {t0['binding_policy']}.")
            lines.append("- " + ", ".join(context["definitions"]) + f" ({REFERENCE})")
            for rule in criteria:
                lines.append(
                    ("- {criterion_id} {action} {key} ({missing_policy}). "
                     "n_before={n_before}, n_excluded={n_excluded}, n_remaining={n_remaining}").format(**rule)
                )
        population = next(
            (
                record
                for record in build.get("definitions", ())
                if record.get("population_rules")
            ),
            {},
        )
        for field in ("population_rules", "index_stay", "criteria", "cohort_flow"):
            if field == "criteria" and criteria:
                continue
            value = build.get(field, population.get(field))
            if value:
                label = f"**{build['path']}** {field.replace('_', ' ')}"
                prefix = "**population** " if field == "population_rules" else ""
                lines.append(f"- {prefix}{label}: {_display(value)}")
    return "\n".join(lines)


def _render_defaults(defaults: dict[str, DefaultEntry]) -> str:
    return "; ".join(
        f"⚠ {e['code'].replace('_', ' ', 1).capitalize()} [{e['code']}]"
        if e["code"] == "default_assessable_negative"
        else f"{f} = {e['value'] or 'unspecified'} [{e['code']}; {e['reason']}]"
        for f, e in defaults.items()
    )


def _window_row(record, role, rule, source_tables) -> str:
    window, clip = record.get("window"), None
    if isinstance(window, dict):
        start, end, basis = (window.get(k) for k in ("start_hours", "end_hours", "basis"))
        window = window.copy()
        clip = window.pop("clip", None)
        if None not in (start, end) and window.get("bounds") == "half-open":
            window = f"[{start}, {end})" + (f" ({basis})" if basis else "")
    cells = [record["key"], role, window, clip, record.get("aggregation")]
    cells.extend((rule or None, source_tables))
    values = ["—" if v is None else _display(v).replace("|", r"\|") for v in cells]
    return f"| {' | '.join(' '.join(value.splitlines()) for value in values)} |"



def render_definitions(builds: list[dict], roles: dict[str, str] | None = None) -> str:
    lines, windows = [], []
    for build in builds:
        for record in build["definitions"]:
            if not isinstance(record, dict):
                record = record.model_dump(mode="json")
            if record.get("key") == "population":
                continue
            role = record.get("role") or (roles or {}).get(record["key"])
            keys = ("threshold", "dose_rule", "dose", "groups")
            rule = {key: record[key] for key in keys if record.get(key) is not None}
            windows.append((record, role, rule, record.get("source_tables")))
            reasons = record.get("null_reasons") or {}
            fields = (
                f"{key.replace('_', ' ').capitalize()} = "
                f"{reasons[key] if value is None else (_render_defaults(value) if key == 'defaults' else _display(value))}"
                for key, value in record.items() if key not in {"key", "null_reasons", "rule_elements", "role", "definition_id"} and (value is not None or key in reasons)
            )
            label = f"{record['key']} [{role}]" if role else record["key"]
            definition_id = record.get("definition_id")
            if definition_id:
                label = f"`{record['key']}` (`{definition_id}`)" + (f" [{role}]" if role else "")
            else:
                label = f"**{label}**"
            lines.append(f"- {label} ({build['path']}). {' | '.join(fields)}")
            if record["key"] != "population" and (rules := record.get("rule_elements")):
                slots = []
                for slot, rule in rules.items():
                    detail = "" if rule["applied"] else "; declared, not applied by the builder"
                    if rule["disclosure"]:
                        detail += f"; {rule['disclosure']}"
                    slots.append(f"{slot}: {_display(rule['value'])} [{rule['origin']}{detail}]")
                lines.append("  - " + " | ".join(slots))
    if any(role or rule or sources for _, role, rule, sources in windows):
        cols = "| Concept | Role | Window | Clip | Aggregation | Rule | Source tables |"
        lines += ["", "#### Observation windows", "", cols, "| --- " * 7 + "|"]
        lines.extend(_window_row(*row) for row in windows)
    return "\n".join(lines)
