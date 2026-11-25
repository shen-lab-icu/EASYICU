"""Pi tools for registered definitions and private ICU-stay analysis tables."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from math import lcm
import os
from pathlib import Path
import re
from threading import get_ident
from typing import Annotated, Literal, get_args
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator

from easyicu import api
from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.concept.catalog import CONCEPT_DESCRIPTIONS, CONCEPT_DICTIONARY, CONCEPT_GROUPS_INTERNAL
from easyicu.concept.export_metadata import AbsenceSemantics, ABSENCE_SEMANTICS_EXEMPTIONS, concept_declares_event_status
from easyicu.concept.merge_time_index import RELATIVE_HOURS
from easyicu.concept_output_sources import (
    COMPOSITE_CONCEPT_OUTPUT_SOURCES, COMPOSITE_LOADER_SUPPORT, CONCEPT_OUTPUT_LOAD_SOURCES,
)
from easyicu.databases.profiles import get_packaged_registry
from easyicu.databases.research_capabilities import ResearchCapabilityProfile, research_capability_profile
from easyicu.datasource import ICUDataSource
from easyicu.outcome_availability import FIXED_HORIZON_MORTALITY_ENDPOINTS, structural_outcome_unavailability
from easyicu.patient_filter import PatientFilter
from easyicu.research_agent.acquisition.first_icu_stay import COORDINATE_FLAG_COLUMN, COORDINATE_STAY_COLUMN
from easyicu.research_agent.authority.care_unit_landmark import case_duration_landmark_risk_set
from easyicu.research_agent.concept_availability import availability_source_snapshot
from easyicu.research_agent.planning.treatment_capture import packaged_treatment_capture_registry
from easyicu.resources import load_data_sources, matching_concept_variants, registered_definition, registered_variant_ids
from easyicu.runtime.platform_compat import SecureDirectory
from easyicu.scores import icu_mortality
from easyicu.scores.aki_profiles import rrt_modalities_complete, rrt_sources_resolved
from easyicu.table.utils import aggregate_by
from easyicu.webserver.demo_source_storage import verified_public_demo_raw
from easyicu.webserver.raw_source_authority import derive_raw_source_first_icu_stay

from .contracts import ToolContext, ToolResult, ToolSpec

_OUTCOMES = tuple(CONCEPT_GROUPS_INTERNAL["outcome"])
_FIXED_FOLLOWUP = {endpoint.followup_concept for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()}
_ICU_FOLLOWUP = "icu_followup_hours"
_ICU_DEATH_TIME = "icu_death_time_hours"
LANDMARK_HOURS_METADATA = b"easyicu.pi_engine.landmark_hours"
LandmarkHours = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


class EmptyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchParams(EmptyParams):
    query: str = Field(min_length=1, max_length=120)
    limit: int = Field(default=10, ge=1, le=30)


class GetParams(EmptyParams):
    key: str = Field(min_length=1, max_length=100)


class Population(EmptyParams):
    adult: bool = False
    icu_stays: Literal["all", "first"] = Field(
        default="all", description="Select all stays or each patient's first ICU stay in the source record."
    )
    age_min: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    age_max: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    los_min_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    los_max_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered_bounds(self) -> Population:
        age_min = max(self.age_min or 0, 18 if self.adult else 0)
        if self.age_max is not None and self.age_max < age_min:
            raise ValueError("Maximum age precedes the lower age bound.")
        if self.los_max_hours is not None and self.los_max_hours < (self.los_min_hours or 0):
            raise ValueError("Maximum ICU stay length precedes the lower length bound.")
        return self


class Window(EmptyParams):
    start_hours: float = Field(allow_inf_nan=False)
    end_hours: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered_bounds(self) -> Window:
        if self.start_hours >= self.end_hours:
            raise ValueError("The ICU admission-relative window must have positive width.")
        return self


class ConceptColumn(GetParams):
    window: Window | None = Field(default=None, description="Half-open ICU admission-relative window in hours.")
    aggregation: Literal["mean", "median", "min", "max"] | None = None

    @model_validator(mode="after")
    def window_with_aggregation(self) -> ConceptColumn:
        if (self.window is None) != (self.aggregation is None):
            raise ValueError("Supply a window and aggregation together for a timed concept.")
        return self


class BuildTableParams(EmptyParams):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    population: Population = Field(default_factory=Population)
    concepts: list[ConceptColumn] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    landmark_hours: LandmarkHours | None = Field(
        default=None, description="Enter the risk set this many hours after ICU admission. All windows must end by entry."
    )

    @model_validator(mode="after")
    def distinct_columns(self) -> BuildTableParams:
        keys = [column.key for column in self.concepts] + self.outcomes
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Select at least one concept or outcome and use each key once.")
        return self


def _error(summary: str) -> ToolResult:
    return ToolResult(status="error", summary=summary)


def _profile(ctx: ToolContext) -> ResearchCapabilityProfile:
    return research_capability_profile(str(ctx.source.get("database") or ""))


def _sources(params: EmptyParams, ctx: ToolContext) -> ToolResult:
    profile = _profile(ctx)
    supplied_format = ctx.source.get("format")
    source_format = supplied_format if supplied_format in ("parquet", "csv", "csv.gz", "raw") else None
    return ToolResult(
        status="ok",
        summary="Bound source and databases in the packaged configuration.",
        data={
            "bound_source": {"database": profile.database, "format": source_format},
            "available_databases": sorted(config.name for config in get_packaged_registry()),
        },
    )


def _source_tables(profile: ResearchCapabilityProfile, key: str) -> list[str]:
    direct_tables = {cell.concept: {field.table for field in cell.fields} for cell in profile.concepts}
    tables: set[str] = set()
    seen: set[str] = set()
    pending = [key]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        tables.update(direct_tables.get(name, ()))
        definition = registered_definition(name)
        if definition is not None:
            pending.extend((*definition.sub_concepts, *definition.depends_on))
        producer = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(name)
        if producer is not None:
            pending.append(producer)
            support = COMPOSITE_LOADER_SUPPORT.get(producer)
            if support is not None:
                pending.extend((*support.required_concepts, *support.optional_concepts))
    return sorted(tables)


def _version(value: str | None) -> int | str | None:
    # A bare year such as "2025" is a version label, not a count smuggled as text.
    return int(value) if isinstance(value, str) and value.isdigit() else value


def _definition_row(profile: ResearchCapabilityProfile, key: str) -> dict:
    cell = profile.concept(key)
    definition = registered_definition(key)
    label, _, unit = CONCEPT_DICTIONARY.get(key, (key, "", ""))
    description = CONCEPT_DESCRIPTIONS.get(key, ("",))[0]
    return {
        "definition": description or (definition.description if definition else None) or label,
        "units": list(definition.units or ()) if definition else ([unit] if unit else []),
        "source_tables": _source_tables(profile, key),
        "available": bool(cell.mapped) or cell.derivation_status == "degraded",
        "availability": cell.derivation_status or ("full" if cell.mapped else "blocked"),
        "reason": cell.derivation_reason_code,
        "definition_version": _version(definition.definition_version if definition else None),
    }


def _search(params: SearchParams, ctx: ToolContext) -> ToolResult:
    profile = _profile(ctx)
    query = params.query.strip().lower()
    registered = matching_concept_variants(query)
    extra = [
        key for key in COMPOSITE_CONCEPT_OUTPUT_SOURCES
        if query and (query in key or query in CONCEPT_DICTIONARY.get(key, ("",))[0].lower())
    ]
    matches = dict.fromkeys([*registered, *extra])
    keys = sorted(matches, key=lambda key: (key != query, not key.startswith(query)))
    with availability_source_snapshot(profile.schema_database):
        results = {key: _definition_row(profile, key) for key in keys[:params.limit]}
    return ToolResult(
        status="ok",
        summary="Registered definitions matching the query. Availability is based on source mappings.",
        data={"database": profile.database, "concepts": results},
    )


def _variants(key: str) -> list[str]:
    definition = registered_definition(key)
    family = definition.family if definition else None
    # Historical dictionary variants may be version-suffixed with no family field.
    stem = re.sub(r"\d+$", "", key)
    numbered_variant = re.compile(rf"{re.escape(stem)}\d*")
    return sorted(
        other for other in registered_variant_ids()
        if other != key and (
            (family and registered_definition(other).family == family)
            or (stem and numbered_variant.fullmatch(other))
        )
    )


def _get(params: GetParams, ctx: ToolContext) -> ToolResult:
    profile = _profile(ctx)
    key = params.key.strip()
    with availability_source_snapshot(profile.schema_database):
        if registered_definition(key) is None and not profile.concept(key).defined:
            return _error("The requested concept variant is not registered.")
        definition = _definition_row(profile, key)
    return ToolResult(
        status="ok",
        summary="Exact registered concept variant on the bound database.",
        data={
            "key": key, "database": profile.database, **definition,
            "variants": _variants(key),
        },
    )


def _outcomes(params: EmptyParams, ctx: ToolContext) -> ToolResult:
    profile = _profile(ctx)
    with availability_source_snapshot(profile.schema_database):
        rows = {key: _definition_row(profile, key) for key in _OUTCOMES}
    if profile.mortality is not None:
        rows["death"]["definition"] = (
            f"{profile.mortality.meaning.replace('_', ' ').capitalize()} derived from "
            f"{profile.mortality.status.table}.{profile.mortality.status.column}."
        )
    for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values():
        horizon = endpoint.horizon_days
        rows[endpoint.event_concept].update(
            definition=f"All-cause death within {horizon} days of ICU admission.",
            time_origin=endpoint.time_origin,
            followup=endpoint.followup_concept,
            censoring_rule=endpoint.censoring_rule,
        )
        if profile.schema_database in {"miiv", "mimic", "mimic_demo"}:
            tables = sorted({unit.table for unit in profile.units})
            rows[endpoint.event_concept]["source_tables"] = tables
            rows[endpoint.followup_concept]["source_tables"] = tables
        rows[endpoint.followup_concept].update(
            definition=f"Days from ICU admission to death or censoring at day {horizon}.",
            time_origin=endpoint.time_origin,
            censoring_rule=endpoint.censoring_rule,
        )
    return ToolResult(
        status="ok",
        summary="Registered outcome definitions and mapping availability on the bound database.",
        data={"database": profile.database, "outcomes": rows},
    )


def _public_count(n: int, ctx: ToolContext) -> int | str:
    if n < max(10, ctx.config.min_cell):
        return "<10"
    multiple = lcm(10, max(10, ctx.config.round_to))
    return (n + multiple // 2) // multiple * multiple


def _select_stays(population: Population, database: str, source: Path):
    cohort = PatientFilter(database=database, data_path=source, verbose=False)
    age_min = max(18, population.age_min or 0) if population.adult else population.age_min
    stays = cohort.filter(
        age_min=age_min, age_max=population.age_max,
        los_min=population.los_min_hours, los_max=population.los_max_hours,
    )
    steps = cohort.last_selection_steps()
    flow = {"source_icu_stays": {"n": steps[0]["n_before"] if steps else len(stays)}}
    for step in steps:
        flow[step["criterion"]] = {"n": step["n_remaining"], "excluded": step["n_excluded"]}
    if population.icu_stays == "first":
        derived, _receipt = derive_raw_source_first_icu_stay(data_path=source, database=database)
        first_stays = set(derived.frame.loc[derived.frame[COORDINATE_FLAG_COLUMN], COORDINATE_STAY_COLUMN])
        selected = [stay for stay in stays if stay in first_stays]
        flow["first_icu_stay"] = {"n": len(selected), "excluded": len(stays) - len(selected)}
        stays = selected
    return stays, flow


class _ColumnError(ValueError):
    """An owner-authored, value-free reason why one requested column cannot be built."""

    def __init__(self, reason: str, **detail: object) -> None:
        super().__init__(reason)
        self.detail = detail


_PATH = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\"]*")
_HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{12,}\b")
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z_])")


def _masked_cause(exc: BaseException) -> str:
    """First line of the innermost cause, with paths, long hex tokens and standalone numbers masked."""
    seen, inner = set(), exc
    while (nxt := inner.__cause__ or inner.__context__) is not None and id(nxt) not in seen and len(seen) < 8:
        seen.add(id(inner))
        inner = nxt
    text = (str(inner).splitlines() or [""])[0]
    text = _NUMBER.sub("#", _HEX_TOKEN.sub("<id>", _PATH.sub("<path>", text)))
    text = re.sub(r"[^A-Za-z0-9_ <>#'.:,()=-]", "", text).strip()[:160]
    return f"{type(inner).__name__}: {text}" if text else type(inner).__name__


def _window_example(column_key: str, values: pd.Series) -> dict:
    """Accepted window/aggregation arguments for a timed concept, derived from its own output dtype."""
    accepted = list(get_args(ConceptColumn.model_fields["aggregation"].annotation)[0].__args__)
    binary = pd.api.types.is_bool_dtype(values) or set(values.dropna().unique()) <= {0, 1}
    return {
        "accepted_aggregations": accepted,
        "window_fields": ["start_hours", "end_hours"],
        "window_basis": "half-open hours relative to ICU admission",
        "example": {"key": column_key, "window": {"start_hours": 0, "end_hours": 24},
                    "aggregation": "max" if binary else "mean"},
    }


def _column_absence(
    key: str, database: str, source: Path, record: ConceptAvailabilityRecord | None,
) -> AbsenceSemantics | None:
    if key in ABSENCE_SEMANTICS_EXEMPTIONS:
        return ABSENCE_SEMANTICS_EXEMPTIONS[key][0]
    if not concept_declares_event_status(key, registered_definition(key)):
        return None
    if record is not None and record.missing_tables:
        return "missing_is_unknown"
    capture = packaged_treatment_capture_registry().registry.entry(database.removesuffix("_demo"), key)
    if capture is not None and capture.absent_in_capture != "absent_row_is_no_event":
        return "missing_is_unknown"
    if key == "rrt" and (
        record is None or not rrt_modalities_complete(database)
        or not rrt_sources_resolved(ICUDataSource(load_data_sources().get(database), base_path=source))
    ):
        return "missing_is_unknown"
    return "positive_only_event"


def _load_column(
    column: ConceptColumn, database: str, source: Path, id_col: str, stays: list,
) -> tuple[pd.DataFrame, ConceptAvailabilityRecord | None]:
    key = column.key
    # An executable output alias (sep3_sofa1 -> sep3) loads through its producer key and keeps the requested name.
    load_key = CONCEPT_OUTPUT_LOAD_SOURCES.get(key, key)
    definition = registered_definition(load_key)
    # Composite callbacks, including scores, retain the product's regular grid.
    interval = "1h" if definition and (definition.sub_concepts or definition.depends_on) else None
    availability = {}
    try:
        tables = api.load_concepts(
            load_key, database=database, data_path=source, patient_ids={id_col: stays},
            interval=interval, aggregate=False, merge=False, r_compatible=False,
            parallel_workers=1, concept_workers=1, verbose=False, progress=False,
            align_to_admission=True, availability_sink=availability,
        )
        item = tables[load_key]
    except Exception as exc:  # noqa: BLE001 - library failures become a masked, column-scoped reason
        raise _ColumnError("The producer raised an error for this concept; see cause.", cause=_masked_cause(exc)) from exc
    frame = item if isinstance(item, pd.DataFrame) else item.data
    record = availability.get(load_key)
    if record and (record.status == "blocked" or record.evaluation_status == "not_evaluable"):
        raise _ColumnError("The producer could not evaluate the concept.")
    # Multi-column producers (kdigo_aki, kdigo_creat) declare which column carries the concept's value.
    value_col = getattr(item, "value_column", None) or load_key
    if id_col not in frame or value_col not in frame:
        raise _ColumnError("The producer did not return the requested stay-grain column.")
    if value_col != key:
        frame = frame.drop(columns=[key], errors="ignore").rename(columns={value_col: key})

    time_col = getattr(item, "index_column", None)
    if column.window is None:
        if time_col is not None:
            raise _ColumnError("A timed concept requires a window and aggregation.",
                               **_window_example(key, frame[key]))
        return frame[[id_col, key]], record

    if time_col is None or time_col not in frame or getattr(item, "dur_var", None) is not None:
        raise _ColumnError("Window aggregation requires an admission-relative point coordinate.")
    if getattr(item, "time_basis", None) not in (None, RELATIVE_HOURS):
        raise _ColumnError("The producer declared a different time basis.")
    hours = frame[time_col]
    if pd.api.types.is_timedelta64_dtype(hours):
        hours = hours.dt.total_seconds() / 3600
    if not pd.api.types.is_numeric_dtype(hours) or pd.api.types.is_bool_dtype(hours):
        raise _ColumnError("Expected numeric ICU-relative hours.")
    if (frame[key].notna() & ~np.isfinite(hours).fillna(False)).any():
        raise _ColumnError("Observed concept values have an invalid ICU-relative time.")
    window = column.window
    in_window = hours.ge(window.start_hours) & hours.lt(window.end_hours)
    return aggregate_by(frame.loc[in_window, [id_col, key]], id_col, {key: column.aggregation}), record


@contextmanager
def _mute_extraction_logs() -> Iterator[None]:
    """Upstream library handlers may otherwise log exact exclusion counts."""
    thread = get_ident()

    def allow(record: logging.LogRecord) -> bool:
        return record.thread != thread

    loggers = [logging.getLogger(), *tuple(logging.Logger.manager.loggerDict.values())]
    handlers = {handler for logger in loggers for handler in getattr(logger, "handlers", ())}
    if logging.lastResort is not None:
        handlers.add(logging.lastResort)
    for handler in handlers:
        handler.addFilter(allow)
    try:
        yield
    finally:
        for handler in handlers:
            handler.removeFilter(allow)


def _landmark_cohort(table, flow, database, source, id_col, stays, hours):
    timing = None
    if stays:
        los, _ = _load_column(ConceptColumn(key="los_icu"), database, source, id_col, stays)
        deaths = icu_mortality.load_icu_death(database, source, patient_ids={id_col: stays})
        timing = deaths.attrs.get("event_time_kind")
        table = table.merge(los, on=id_col, how="left", validate="one_to_one").merge(
            deaths[[id_col, "icu_death", _ICU_DEATH_TIME]], on=id_col, how="left", validate="one_to_one",
        )
    else:
        table = table.assign(los_icu=pd.Series(dtype=float), icu_death=pd.Series(dtype="boolean"),
                             icu_death_time_hours=pd.Series(dtype=float))
    risk = case_duration_landmark_risk_set(
        duration_hours=pd.to_numeric(table["los_icu"]) * 24, death_status=table["icu_death"],
        death_time_hours=table[_ICU_DEATH_TIME], landmark_hours=hours,
    )
    eligible = table.loc[risk.eligible].reset_index(drop=True)
    flow["landmark"] = {"n": len(eligible), "excluded": len(table) - len(eligible),
                        "n_unidentifiable": int(risk.unidentifiable.sum())}
    return eligible, timing


def _landmark_followup(table, keys, outcomes, hours):
    time_columns = {}
    if "icu_death" in keys:
        table[_ICU_FOLLOWUP] = table[_ICU_DEATH_TIME].where(table["icu_death"], table["los_icu"] * 24) - hours
        time_columns[_ICU_FOLLOWUP] = "hours"
    for key in keys:
        if key in _FIXED_FOLLOWUP or (key == "los_icu" and key in outcomes):
            followup = pd.to_numeric(table[key]) - hours / 24
            observed = followup.dropna()
            if (~np.isfinite(observed) | observed.le(0)).any():
                raise _ColumnError("Outcome follow-up must extend past the landmark. Check the outcome time definition.",
                                   column=key)
            table[key] = followup
            time_columns[key] = "days"
    return time_columns


def _write_table(table: pd.DataFrame, destination: Path, *, landmark_hours: float | None = None) -> None:
    destination.parent.mkdir(exist_ok=True)
    staged = f".{uuid4().hex}.parquet"
    with SecureDirectory(destination.parent) as directory:
        fd = directory.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        try:
            with os.fdopen(fd, "wb") as stream:
                table.attrs.clear()
                if landmark_hours is None:
                    table.to_parquet(stream, index=False)
                else:
                    parquet = pa.Table.from_pandas(table, preserve_index=False)
                    metadata = {**(parquet.schema.metadata or {}), LANDMARK_HOURS_METADATA: str(landmark_hours).encode()}
                    pq.write_table(parquet.replace_schema_metadata(metadata), stream)
            directory.replace(staged, destination.name)
        except BaseException:
            directory.unlink(staged)
            raise


def _build_table(params: BuildTableParams, ctx: ToolContext) -> ToolResult:
    if any(key not in _OUTCOMES for key in params.outcomes):
        return _error("All outcome keys must be registered.")
    columns = [*params.concepts, *(ConceptColumn(key=key) for key in params.outcomes)]
    keys = [column.key for column in columns]
    hours = params.landmark_hours
    if hours is not None:
        if any(column.window is not None and column.window.end_hours > hours for column in columns):
            return ToolResult(status="error", error_code="pe_landmark_window", summary=(
                "Set window.end_hours at or before landmark_hours, or choose a later prespecified landmark."
            ))
        if any(
            hours >= endpoint.horizon_days * 24 and {endpoint.event_concept, endpoint.followup_concept}.intersection(keys)
            for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()
        ):
            return ToolResult(status="error", error_code="pe_landmark_horizon", summary=(
                "Choose a later endpoint or set landmark_hours before the outcome horizon."
            ))
    try:
        profile = _profile(ctx)
        database = profile.schema_database
        source = Path(ctx.source["path"])
        demo = verified_public_demo_raw(source)
    except (KeyError, TypeError, ValueError, OSError):
        return _error("A verified, bound public demo source is required.")
    if demo is None or demo.database != database:
        return _error("A verified, bound public demo source is required.")
    if any(
        registered_definition(column.key) is None and not profile.concept(column.key).defined
        for column in columns
    ):
        return _error("All columns must use exact registered concept or outcome keys.")
    if any(structural_outcome_unavailability(column.key, database) for column in columns):
        return _error("A requested outcome is structurally unavailable in the bound database.")
    if hours is not None and (not profile.icu_los or structural_outcome_unavailability("icu_death", database)):
        return ToolResult(status="error", error_code="pe_landmark_source", summary=(
            "Choose a source with registered ICU length of stay and ICU death timing for landmark eligibility."
        ))

    relative = Path("tables") / f"{params.name}.parquet"
    absence_semantics = {}
    landmark = {}
    try:
        with _mute_extraction_logs():
            id_col = api.get_id_col_for_database(database)
            stays, flow = _select_stays(params.population, database, source)
            table = pd.DataFrame({id_col: stays})
            if hours is not None:
                table, timing = _landmark_cohort(table, flow, database, source, id_col, stays, hours)
                stays = table[id_col].tolist()
            for column in columns:
                record = None
                if column.key not in table:
                    if stays:
                        try:
                            values, record = _load_column(column, database, source, id_col, stays)
                        except _ColumnError as exc:
                            return ToolResult(status="error", error_code="pe_column_unavailable",
                                              summary="A requested column could not be built; see data.",
                                              data={"column": column.key, "reason": str(exc), **exc.detail})
                        table = table.merge(values, on=id_col, how="left", validate="one_to_one")
                    else:
                        table[column.key] = pd.Series(dtype="float64")
                if semantics := _column_absence(column.key, database, source, record):
                    absence_semantics[column.key] = semantics
            if hours is not None:
                time_columns = _landmark_followup(table, keys, params.outcomes, hours)
                if _ICU_FOLLOWUP in time_columns:
                    keys.append(_ICU_FOLLOWUP)
                table = table[[id_col, *keys]]
                # TODO(C195): write the landmark to the build's definitions record.
                landmark = {"hours": hours, "time_origin": "icu_landmark", "time_columns": time_columns,
                            "icu_death_time_kind": timing}
            _write_table(table, ctx.workspace / relative, landmark_hours=hours)
    except _ColumnError as exc:
        return ToolResult(status="error", error_code="pe_column_unavailable",
                          summary="A landmark input or outcome could not be built; see data.",
                          data={"reason": str(exc), **exc.detail})
    except Exception as exc:
        # Library exceptions may embed private identifiers, paths or row counts: report the class only.
        return ToolResult(status="error", error_code="pe_table_failed",
                          summary="The cohort or a requested column could not be materialized.",
                          data={"error_class": type(exc).__name__, "cause": _masked_cause(exc)})

    return ToolResult(
        status="ok",
        summary="Private ICU-stay analysis table written. Counts are rounded or suppressed.",
        files=[relative.as_posix()],
        data={
            "path": relative.as_posix(),
            "absence_semantics": absence_semantics,
            **({"landmark": landmark} if landmark else {}),
            "n_rows": _public_count(len(table), ctx),
            "columns": {key: {
                "dtype": str(table[key].dtype),
                "non_missing": _public_count(int(table[key].count()), ctx),
            } for key in keys},
            "cohort_flow": {
                step: {field: _public_count(count, ctx) for field, count in counts.items()}
                for step, counts in flow.items()
            },
        },
    )


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("pe_data_sources", "data", "Show the bound source and packaged database roster.", EmptyParams, _sources),
    ToolSpec("pe_concepts_search", "concepts", "Find registered concepts, scores and variants by text.", SearchParams, _search),
    ToolSpec("pe_concepts_get", "concepts", "Read an exact registered concept variant and its source mappings.", GetParams, _get),
    ToolSpec("pe_data_outcomes", "data", "List registered outcome definitions and database availability.", EmptyParams, _outcomes),
    ToolSpec(
        "pe_data_build_table", "data",
        "Write a private demo ICU-stay Parquet table from a population, concept windows and outcomes. "
        "Optional landmark_hours restricts entry to stays still in the ICU and alive, with follow-up from entry. "
        "Composite callbacks retain the hourly ICU grid. Returns its relative path, aggregate schema and cohort flow.",
        BuildTableParams, _build_table, mutating=True,
    ),
)
