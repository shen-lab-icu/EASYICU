"""Native builder evidence used to approve recorded target-trial protocols."""

from pathlib import Path

import numpy as np

from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES
from easyicu.outcome_availability import fixed_horizon_mortality_endpoint
from easyicu.research_agent.concept_availability import normalize_database_name
from easyicu.research_agent.icu_rules import classify_variable
from easyicu.research_agent.planning import treatment_capture
from easyicu.utils import death_time_semantics as dts

from .builder_context import to_research_context

DEATH, DEATH_TIME = dts.DEATH_STATUS, dts.DEATH_TIME_COMPANION
_ONSET = "_onset_time"
TRIAL_RECORD_ERRORS = (AttributeError, LookupError, OSError, TypeError, ValueError)


def onset_source(key):
    base = key.removesuffix(_ONSET)
    if base == key:
        return None
    registry = treatment_capture.packaged_treatment_capture_registry().registry
    return base if any(e.concept == base for e in registry.entries) else None


def is_clock_descriptor(scope, key, item):
    if not isinstance(item, dict) or item.get("dtype") != "float64":
        return False
    source = DEATH if key == DEATH_TIME else onset_source(key)
    if not source:
        return False
    if scope == "columns":
        return ("non_missing" in item and item.keys() <= {"dtype", "non_missing", "is_binary"}
                and item.get("is_binary", True) is True)
    source_ok = item.get("source_concept") in (key, source)
    units = item.get("unit", "hours"), item.get("unit_normalization", "as_recorded")
    return item.get("role") in ("concept", "outcome") and source_ok and units == ("hours", "as_recorded")


def binary_domain(values):
    observed = values.dropna()
    return values.dtype.kind in "biuf" and len(observed) and observed.isin((0, 1)).all()


def death_companion(frame, hours, database, id_col):
    label = dts.native_export_death_time_semantics(database)
    if not dts.death_time_read_to_the_hour(label):
        raise ValueError("An hourly all-cause source is required.")
    observed = hours.dropna()
    if (
        not np.isfinite(observed).all()
        or not frame.loc[observed.index, DEATH_TIME].eq(1).fillna(False).all()
    ):
        raise ValueError("Only recorded deaths can have verified hourly times.")
    out = frame[[id_col]].assign(death_time=hours.astype(float))
    out.attrs["pi_definition"] = dict(
        source_concept=DEATH, units="hours", profile=label
    )
    return out


def recorded_inputs(protocol, ctx):
    from .receipts import read_analysis, read_population_context
    from .tools_data import BuildTableParams

    path = protocol.method.arguments["table_path"]
    journal = read_analysis(ctx)
    builds = reversed(journal["builder_definitions"])
    build = next((record for record in builds if record["path"] == path), {})
    record = read_population_context(ctx, path)
    params = BuildTableParams.model_validate(journal["tables"][path])
    database = normalize_database_name(record["database"]).removesuffix("_demo")
    zero = protocol.target_trial.time_zero.hours_after_icu_admission
    actual = [column.model_dump() for column in (*params.concepts, *params.outcome_columns())]
    planned = [column.model_dump(exclude={"adjustment"}) for column in protocol.table().concepts]
    if (
        record != build["population_context"]
        or database != protocol.discovery_db
        or record["time_zero"]["time_zero_hours"] != zero
        or (protocol.index_time and protocol.index_time.landmark_hours != zero)
        or params.population != protocol.population
        or record["population"]["index_stay"] != params.population.index_stay
        or record["dialysis"]["status"] not in {"applied", "disabled"}
        or not record["cohort_size"]["rounded_n"]
        or any(column not in actual for column in planned)
    ):
        raise ValueError("Trial inputs do not match the build.")
    defs = {row["key"]: row for row in build["definitions"]}
    endpoint = fixed_horizon_mortality_endpoint(protocol.outcome.key)
    status = (endpoint.event_concept, DEATH)
    for key in (*status, endpoint.followup_concept, DEATH_TIME):
        row = defs[key]
        source = DEATH if key == DEATH_TIME else key
        expected = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(source, source)
        if row["source_concept"] != expected or row["window"] != "stay-level":
            raise ValueError("Expected stay-level all-cause inputs.")
    columns = build["columns"]
    if any(columns[k].get("is_binary") is not True for k in status):
        raise ValueError("Expected binary all-cause status.")
    if columns[endpoint.event_concept].get("clock_consistent") is not True:
        raise ValueError("The fixed-horizon outcome and all-cause clock must agree.")
    label = dts.native_export_death_time_semantics(database)
    if defs[DEATH_TIME]["profile"] != label:
        raise ValueError("Expected the database's verified hourly all-cause clock.")
    context = to_research_context(record, Path(path), protocol, protocol.question or "")
    context["cohort"]["database"] = protocol.discovery_db
    variables = {v["name"]: v for v in context["variables"]}
    criteria, eligibility = [], []
    applied = record["population"]["criteria"]
    for i, (rule, criterion) in enumerate(
        zip(applied, params.population.criteria, strict=True), 1
    ):
        key = rule["key"]
        window = {field: rule["window"][field] for field in ("start_hours", "end_hours")}
        if key != criterion.key or rule["criterion_id"] != f"criterion_{i}":
            raise ValueError("Misordered applied criteria.")
        criteria.append(
            dict(
                id=f"c{i}",
                quote=key,
                source="preset",
                role=rule["action"],
                kind="condition_present",
                concepts_all_of=[key],
                window=window,
                missing_policy="retain"
                if rule["action"] == "exclude" and rule["missing_policy"] == "treat_as_not_met"
                else "exclude",
            )
        )
        bounds = f"{window['start_hours']:g},{window['end_hours']:g}"
        descriptor = dict(name=key, dtype="bool", observed_domain={"is_binary": True})
        eligibility.append(descriptor | {"analysis_window": f"icu_admission[{bounds}]h"})
    for key, v in variables.items():
        if v.get("role") == "other":
            v["role"] = classify_variable(key, v["dtype"]).role
        if isinstance(w := defs.get(key, {}).get("window"), dict):
            basis = w["basis"].removeprefix("hours_from_")
            v["analysis_window"] = f"{basis}[{w['start_hours']:g},{w['end_hours']:g}]h"
        if columns.get(key, {}).get("is_binary") is True:
            v["observed_domain"] = {"is_binary": True}
    context["variables"] = list(variables.values())
    context["cohort"]["provenance"]["analysis_unit"] = build["analysis_unit"]
    return context, criteria, context | {"variables": eligibility}
