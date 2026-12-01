"""Pi tools for registered definitions and private ICU-stay analysis tables."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
import json
import logging
from functools import cache
from hashlib import file_digest, sha256
from math import inf, lcm
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from shutil import copyfileobj
import stat
import sys
from tempfile import TemporaryDirectory
from threading import Lock, get_ident
import time
from typing import Annotated, Literal, get_args
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from easyicu import api, storage_layout
from easyicu.api.concepts import _MIMIC_CODE_REFERENCES, registered_definition_versions
from easyicu.concept.availability_signal import ConceptAvailabilityRecord, ConceptEvaluationReason, table_availability
from easyicu.concept.catalog import CONCEPT_DESCRIPTIONS, CONCEPT_DICTIONARY, CONCEPT_GROUPS_INTERNAL
from easyicu.concept.export_metadata import AbsenceSemantics, ABSENCE_SEMANTICS_EXEMPTIONS, concept_declares_event_status
from easyicu.concept.merge_time_index import RELATIVE_HOURS
from easyicu.concept_output_sources import (
    COMPOSITE_CONCEPT_OUTPUT_SOURCES,
    COMPOSITE_LOADER_SUPPORT,
    CONCEPT_OUTPUT_LOAD_SOURCES,
)
from easyicu.databases.profiles import get_database_profile, get_packaged_registry
from easyicu.databases.research_capabilities import (
    ResearchCapabilityProfile,
    research_capability_profile,
)
from easyicu.datasource import (
    ICUDataSource,
    LAB_AUDIT_ATTR,
    LAB_PRE_ICU_LOOKBACK_HOURS,
    LAB_WINDOW_HOURS,
    registered_source_config,
)
from easyicu.outcome_availability import (
    FIXED_HORIZON_MORTALITY_ENDPOINTS,
    structural_outcome_unavailability,
)
from easyicu.patient_filter import PatientFilter, PatientFilterCriterionError
from easyicu.research_agent.acquisition.first_icu_stay import (
    COORDINATE_FLAG_COLUMN,
    COORDINATE_STAY_COLUMN,
    FLAG as HOSPITALIZATION_FIRST_FLAG,
    derive_first_icu_stay,
    derive_first_icu_stay_per_hospitalization,
)
from easyicu.research_agent.authority.care_unit_landmark import (
    case_duration_landmark_risk_set,
)
from easyicu.research_agent.authority.filesystem import AnchoredDirectory
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
from easyicu.research_agent import concept_availability as avail
from easyicu.research_agent.concept_availability import availability_source_snapshot
from easyicu.research_agent.planning.treatment_capture import packaged_treatment_capture_registry
from easyicu.research_agent.research_context import cohort_granularity as cohort
from easyicu.research_agent.trajectory.panel import fixed_window_column_name
from easyicu.resources import matching_concept_variants, registered_definition, registered_variant_ids
from easyicu.research_agent.methods.source_status import (
    reconcile_conditional_event_time,
)
from easyicu.research_agent.research_context.builder import (
    _registered_zero_bound_measurement,
)
from easyicu.runtime.platform_compat import SecureDirectory
from easyicu.scores import icu_mortality
from easyicu.scores.sepsis import suspected_infection_inputs, suspected_infection_mode
from easyicu.scores.aki_profiles import rrt_modalities_complete, rrt_sources_resolved
from easyicu.storage_binding import binding_unit
from easyicu.storage_layout import CONVERSION_MANIFEST, CONVERSION_MANIFEST_SCHEMA
from easyicu.table.utils import aggregate_by
from easyicu.utils.time_units import (
    ICU_TIME_POST_DISCHARGE_HOURS,
    ICU_TIME_PRE_ADMISSION_HOURS,
)
from easyicu.webserver import hosted
from easyicu.webserver.demo_source_storage import verified_public_demo_raw
from easyicu.webserver.raw_source_authority import derive_raw_source_first_icu_stay, group_raw_stays

from .builder_aki import (
    AKI_REFERENCE_VALUES,
    MissingComponents,
    aki_definition,
    apply_aki_mode,
    criterion_combinations,
    is_aki,
)
from . import hospital_followup as _hf
from .builder_context import builder_context_fields
from .builder_definitions import RuleSlot, definition_record
from . import review_checkpoint as review
from .contracts import ToolContext, ToolResult, ToolSpec
from .errors import exception_label
from .errors import masked_cause as _masked_cause
from .guard import NO_PATIENT_COUNT, _count, _reject_constant, _unique_pairs
from .guard import safe_text
from .table_names import identifier_table_name
from .receipts import write_cohort_flow
from .receipts import read_analysis
from .receipts import update_failed_builds
from . import target_trial_binding as _trial_bind
from .target_trial_clock import endpoint_clock_consistency

_OUTCOMES = tuple(CONCEPT_GROUPS_INTERNAL["outcome"])
_ADULT_YEARS = 18
_DIALYSIS_FLAGS = ("esrd_dialysis", "ph_dialysis", "renal_excl")
_LOS_DEATH = {"los_icu": "icu_death", "los_hosp": "death"}
_DIALYSIS_UNAVAILABLE = "history source not captured in this DB/extract"
_FIXED_FOLLOWUP = {
    endpoint.followup_concept for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()
}
_ICU_FOLLOWUP = "icu_followup_hours"
_ICU_DEATH_TIME = "icu_death_time_hours"
_SEPSIS_CRITERIA = frozenset({"sep3", "sep3_sofa1", "sep3_sofa2", "susp_inf"})
ABSENCE_SEMANTICS_METADATA = b"easyicu.pi_engine.absence_semantics"
LANDMARK_HOURS_METADATA = b"easyicu.pi_engine.landmark_hours"
LandmarkHours = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


class EmptyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Refused(ValueError):
    """A fixed, non-identifying source or EVO failure code."""


class SnapshotEntry(EmptyParams):
    snapshot_id: str
    database: str
    release: str
    restriction: str
    role: Literal["dev", "evolve", "held_out"]
    path: str
    manifest: dict[str, str] = Field(min_length=1)


def _input_members(
    root: Path, *, task: bool = False, check_path=None
) -> Iterator[tuple[str, Path, os.stat_result]]:
    if not root.is_dir() or root.is_symlink():
        raise Refused("invalid_input_directory")
    directories = [root]
    for directory in directories:
        for member in directory.iterdir():
            if check_path is not None:
                check_path(member)
            key = member.relative_to(root).as_posix()
            if task and re.search(
                r"sealed[_-]?ref|build[_-]?ref|scor(?:er|ing)|baseline_s2432", key, re.I
            ):
                raise Refused("invalid_task_member")
            info = member.lstat()
            if stat.S_ISDIR(info.st_mode):
                directories.append(member)
            elif stat.S_ISREG(info.st_mode):
                yield key, member, info
            else:
                raise Refused("invalid_input_member")


def input_hashes(
    root: Path, *, task: bool = False, expected: dict[str, str] | None = None
) -> dict[str, str]:
    result = {}
    for key, member, _ in _input_members(root, task=task):
        if expected is not None and key not in expected:
            raise Refused("invalid_input_member")
        result[key] = sha256_file(member)
    return result


_StatSignature = tuple[int, int, int, int, int]
_verified_snapshots: dict[str, dict[str, _StatSignature]] = {}
_snapshot_cache_lock = Lock()


def _reset_snapshot_cache() -> None:
    global _verified_snapshots, _snapshot_cache_lock
    _verified_snapshots, _snapshot_cache_lock = {}, Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_snapshot_cache)


def _stat_signature(info: os.stat_result) -> _StatSignature:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot_signatures(root: Path) -> dict[str, _StatSignature] | None:
    try:
        directory = _stat_signature(root.lstat())
        members = {key: _stat_signature(info) for key, _, info in _input_members(root)}
        return {"": directory, **members}
    except (OSError, Refused):
        return None


def _unique_registry_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _snapshot_cache_cutoff() -> int:
    # Linux exposes CLOCK_REALTIME_COARSE even when Python omits its constant.
    coarse = getattr(
        time, "CLOCK_REALTIME_COARSE", 5 if sys.platform == "linux" else None
    )
    if coarse is not None:
        try:
            return time.clock_gettime_ns(coarse)
        except OSError:
            pass
    return time.time_ns() - 1_000_000_000


def bind_snapshot(
    snapshot_id: str,
    database: str,
    *,
    registry: str | Path | None = None,
    baseline_root: str | Path | None = None,
    excluded: tuple[Path, ...] = (),
) -> SnapshotEntry:
    if registry is None:
        registry = os.environ.get("PI_ENGINE_SNAPSHOT_REGISTRY")
    if registry is None or not str(registry).strip():
        raise Refused("snapshot_registry_unconfigured")
    if baseline_root is None:
        baseline_root = os.environ.get("PI_ENGINE_BASELINE_ROOT")
    raw_str = str(baseline_root) if baseline_root is not None else ""
    if not raw_str.strip():
        raise Refused("snapshot_exclusion_unconfigured")
    raw = Path(raw_str)
    if (
        raw_str != raw_str.strip()
        or not raw.is_absolute()
        or ".." in raw.parts
        or re.search(r"[\x00-\x1f\x7f-\x9f]", raw_str)
    ):
        raise Refused("snapshot_exclusion_invalid")
    reg = Path(registry)
    try:
        if not reg.is_absolute() or ".." in reg.parts:
            raise ValueError
        with (
            SecureDirectory(reg.parent) as directory,
            os.fdopen(
                directory.open(reg.name, os.O_RDONLY | os.O_NONBLOCK), "rb"
            ) as stream,
        ):
            info = os.fstat(stream.fileno())
            if info.st_mode != stat.S_IFREG | 0o600 or info.st_uid != os.getuid():
                raise ValueError
            payload = json.loads(stream.read(), object_pairs_hook=_unique_registry_keys)
            entries = TypeAdapter(list[SnapshotEntry]).validate_python(payload)
        registered = {}
        for entry in entries:
            if (
                entry.snapshot_id in registered
                or not os.path.isabs(entry.path)
                or "\x00" in entry.path
                or ".." in PurePosixPath(entry.path).parts
            ):
                raise ValueError
            path = PurePosixPath(os.path.normpath("/" + entry.path.lstrip("/")))
            if any(
                path == other
                or path.is_relative_to(other)
                or other.is_relative_to(path)
                for _, other in registered.values()
            ):
                raise ValueError
            registered[entry.snapshot_id] = entry, Path(path)
    except (OSError, ValueError):
        raise Refused("snapshot_registry_invalid") from None
    if snapshot_id not in registered:
        raise Refused("snapshot_unregistered")
    entry, path = registered[snapshot_id]
    if entry.role != "evolve":  # S2604: evaluator snapshots bind as evolve only
        raise Refused("role_not_allowed")
    if entry.database != database:
        raise Refused("snapshot_database_mismatch")
    baseline = Path(os.path.realpath(raw.parent)) / raw.name
    if baseline.is_relative_to(path) or (
        path.is_relative_to(baseline)
        and path.relative_to(baseline).parts[0].startswith(("sealed_ref", "build_ref"))
    ):
        raise Refused("snapshot_sealed_path_refused")
    try:
        resolved = (Path(d).resolve(strict=False) for d in excluded)
        if path.is_relative_to(baseline) or any(
            path.is_relative_to(d) or d.is_relative_to(path) for d in resolved
        ):
            raise ValueError
        SecureDirectory(path).close()
    except (OSError, ValueError, RuntimeError):
        raise Refused("snapshot_path_refused") from None
    key = canonical_sha256(entry.model_dump())
    before = _snapshot_signatures(path)
    with _snapshot_cache_lock:
        if before is not None and before == _verified_snapshots.get(key):
            return entry
        _verified_snapshots.pop(key, None)
    cutoff = _snapshot_cache_cutoff()
    try:
        if input_hashes(path, expected=entry.manifest) != entry.manifest:
            raise ValueError
    except (OSError, ValueError):
        raise Refused("snapshot_manifest_mismatch") from None
    # Cache only signatures that bracket a successful verification of the same members.
    if before is None or before.keys() != {"", *entry.manifest}:
        return entry
    if all(
        max(sig[3:]) < cutoff for sig in before.values()
    ) and before == _snapshot_signatures(path):
        with _snapshot_cache_lock:
            _verified_snapshots[key] = before
            if len(_verified_snapshots) > 16:
                del _verified_snapshots[next(iter(_verified_snapshots))]
    return entry


class SearchParams(EmptyParams):
    query: str = Field(min_length=1, max_length=120)
    limit: int = Field(default=10, ge=1, le=30)
    strategy: Literal["search", "construct_answerability"] = "search"
    database: str | None = Field(default=None, min_length=1, max_length=40)
    table_path: str | None = Field(
        default=None,
        description="For construct answerability, a workspace Parquet under tables/.",
    )


class SourcesParams(EmptyParams):
    strategy: Literal["bound", "availability"] = "bound"
    concepts: list[str] = Field(default_factory=list, max_length=20)
    databases: list[str] = Field(default_factory=list, max_length=20)
    table: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


class GetParams(EmptyParams):
    key: str = Field(min_length=1, max_length=100)


class Population(EmptyParams):
    adult: bool = False
    icu_stays: Literal["all", "first"] = Field(
        default="all", description="All stays or source-first ICU per patient."
    )
    age_min: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    age_max: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    los_min_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    los_max_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    exclude_chronic_dialysis: bool | None = None
    index_stay: Literal["all", "first", "first_per_hospitalization"] = "all"
    criteria: list[CohortCriterion] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _serialize_population(self, handler):
        data = handler(self)
        # Frozen protocols written by legacy callers retain their canonical payload.
        if "index_stay" not in self.model_fields_set:
            data.pop("index_stay", None)
        if not self.criteria:
            data.pop("criteria", None)
        return data

    def effective_age_min(self):
        return max(_ADULT_YEARS, self.age_min or 0) if self.adult else self.age_min

    @model_validator(mode="after")
    def ordered_bounds(self) -> Population:
        if "index_stay" not in self.model_fields_set:
            object.__setattr__(self, "index_stay", self.icu_stays)
        elif (
            "icu_stays" in self.model_fields_set
            and self.icu_stays == "first"
            and self.index_stay != "first"
        ):
            raise ValueError("icu_stays and index_stay disagree.")
        else:
            object.__setattr__(
                self, "icu_stays", "first" if self.index_stay == "first" else "all"
            )
        age_min = self.effective_age_min() or 0
        if self.age_max is not None and self.age_max < age_min:
            raise ValueError("Maximum age precedes the lower age bound.")
        if self.los_max_hours is not None and self.los_max_hours < (
            self.los_min_hours or 0
        ):
            raise ValueError("Maximum ICU stay length precedes the lower length bound.")
        return self


class WindowClip(BaseModel):
    start: Literal["none", "icu_admission"] = "none"
    end: Literal["none", "icu_discharge", "hospital_discharge", "death"] | None = None


class Window(EmptyParams):
    start_hours: float = Field(allow_inf_nan=False)
    end_hours: float = Field(allow_inf_nan=False)
    clip: WindowClip = Field(default_factory=WindowClip)
    pre_icu: Literal["sepsis3_standard", "user_specified"] | None = None

    @model_serializer(mode="wrap")
    def _ser_window(self, handler):
        d = handler(self)
        return {k: v for k, v in d.items() if k != "pre_icu" or v is not None}

    @model_validator(mode="after")
    def ordered_bounds(self) -> Window:
        if self.start_hours >= self.end_hours:
            raise ValueError(
                "The ICU admission-relative window must have positive width."
            )
        return self


class CohortCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["include", "exclude"]
    key: str
    window: Window
    missing_policy: Literal["complete_case", "treat_as_not_met", "exclude"]


def _declared_rule(text: str) -> str:
    if not text.strip() or not safe_text(text):
        raise ValueError("unsafe declaration text")
    return text


DeclaredText = Annotated[
    str, Field(max_length=300, strict=True), AfterValidator(_declared_rule)
]
AssessableNegative = Literal["assessable_negative"]


class ConceptColumn(GetParams):
    absence: Literal["as_recorded"] | SkipJsonSchema[AssessableNegative] | None = None
    window: Window | None = Field(
        default=None, description="Half-open hours from ICU admission."
    )
    aggregation: (
        Literal["mean", "median", "min", "max", "first", "last", "sum", "count", "any"]
        | None
    ) = None
    los_death: Literal["include", "survivors_only", "competing_declared"] = "include"
    missing_components: MissingComponents | None = None
    declare: dict[RuleSlot, DeclaredText] = Field(default_factory=dict)
    definition_versions: SkipJsonSchema[dict[str, str | None] | None] = None

    @model_validator(mode="after")
    def _validate_definition_versions(self):
        try:
            api.concepts.resolve_definition_versions(self.definition_versions)
        except KeyError as error:
            raise ValueError(f"Unknown concept pin: {error}") from error
        return self

    @model_serializer(mode="wrap")
    def _serialize_column(self, handler):
        result = handler(self)
        if self.definition_versions is None:
            result.pop("definition_versions", None)
        return result

    @model_validator(mode="after")
    def window_with_aggregation(self) -> ConceptColumn:
        if (self.window is None) != (self.aggregation is None):
            raise ValueError(
                "Supply a window and aggregation together for a timed concept."
            )
        if self.missing_components is not None and self.key not in AKI_REFERENCE_VALUES:
            raise ValueError("Missing-component modes apply to AKI reference values.")
        if self.los_death != "include" and self.key not in _LOS_DEATH:
            raise ValueError("los_death applies to LOS concepts")
        return self


def _output_names(columns: list[ConceptColumn]) -> list[str]:
    counts = Counter(column.key for column in columns)
    return [
        fixed_window_column_name(c.key, w.start_hours, w.end_hours)
        if counts[c.key] > 1 and (w := c.window)
        else c.key
        for c in columns
    ]


class BuildTableParams(EmptyParams):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    population: Population = Field(default_factory=Population)
    concepts: list[ConceptColumn] = Field(default_factory=list)
    outcomes: list[str | ConceptColumn] = Field(default_factory=list)
    missing_components: MissingComponents = "available_criteria"
    event_time_status: dict[str, str] = Field(default_factory=dict)
    include_patient_key: bool = False

    def outcome_columns(self) -> list[ConceptColumn]:
        return [
            ConceptColumn(key=item) if isinstance(item, str) else item
            for item in self.outcomes
        ]

    landmark_hours: LandmarkHours | None = Field(
        default=None, description="Risk-set entry (ICU-admit h); windows<=entry."
    )

    @model_validator(mode="after")
    def distinct_columns(self) -> BuildTableParams:
        columns = [*self.concepts, *self.outcome_columns()]
        keys = _output_names(columns)
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Select at least one concept or outcome and use each key once.")
        ends = {}
        for column in sorted(columns, key=lambda c: c.window.start_hours if c.window else -inf):
            window = column.window
            if column.key in ends and (window is None or window.start_hours < ends[column.key]):
                raise ValueError("repeated concepts require non-overlapping windows")
            ends[column.key] = window.end_hours if window else inf
        return self


def _error(summary: str, code: str | None = None) -> ToolResult:
    return ToolResult(status="error", summary=summary, error_code=code)


def bound_source_info(source: dict) -> tuple[str, str | None]:
    database = str(source.get("database") or "")
    binding = source.get("binding")
    if binding not in {"public_demo", "synthetic", "evaluator_snapshot"}:
        return database, None
    database = database.removesuffix("-demo") + (
        "_demo" if database.endswith("-demo") else ""
    )
    release = (
        source.get("release")
        if not (binding == "synthetic" and source.get("release") == "synthetic")
        else None
    )
    label = (
        source.get("label")
        or f"{database.removesuffix('_demo')} {'synthetic demo' if binding == 'synthetic' else 'demo' if binding == 'public_demo' else 'full'}{(' ' + str(release)) if release else ''}"
    )
    return (
        f"{database}_demo"
        if binding in {"public_demo", "synthetic"} and not database.endswith("_demo")
        else database
    ), label


def _profile(ctx: ToolContext) -> ResearchCapabilityProfile:
    database, _ = bound_source_info(ctx.source)
    return research_capability_profile(
        str(ctx.source.get("database") or "")
    ).model_copy(update={"database": database})


def _sources(params: EmptyParams, ctx: ToolContext) -> ToolResult:
    if isinstance(params, SourcesParams) and params.strategy == "availability":
        return _source_feasibility(params, ctx)
    if params.model_fields_set - {"strategy"}:
        return _error("These inputs require the availability strategy.")
    profile = _profile(ctx)
    _, source_label = bound_source_info(ctx.source)
    release = ctx.source.get("release")
    supplied_format = ctx.source.get("format")
    source_format = (
        supplied_format
        if supplied_format in ("parquet", "csv", "csv.gz", "raw")
        else None
    )
    return ToolResult(
        status="ok",
        summary="Bound source and databases in the packaged configuration.",
        data={
            "bound_source": {
                "database": profile.database,
                "format": source_format,
                **(
                    {
                        "label": source_label,
                        **{
                            k: ctx.source[k]
                            for k in ("binding", "source_id")
                            if ctx.source.get(k)
                        },
                        # A bare numeric version is rejected as numeric text.
                        **(
                            {"release": release}
                            if isinstance(release, str) and release and safe_text(release)
                            else {}
                        ),
                    }
                    if source_label
                    else {}
                ),
            },
            "available_databases": sorted(
                config.name for config in get_packaged_registry()
            ),
        },
    )


def _feasibility_frame(path, ctx, concepts):
    if not path.is_file():
        raise Refused("Feasibility requires a readable table.")
    builds = read_analysis(ctx)["tables"]
    if not isinstance(builds, dict):
        raise ValueError("Invalid build journal.")
    key = f"tables/{path.name}"
    outcomes = (
        BuildTableParams.model_validate(builds[key]).outcome_columns()
        if key in builds
        else ()
    )
    normalize = avail.normalize_concept_name
    if any(normalize(col.key) in concepts for col in outcomes):
        raise Refused("Feasibility requires non-outcome concepts.")
    with AnchoredDirectory.open(path.parent) as folder:
        with folder.open_regular(path.name) as handle:
            if os.fstat(handle.fileno()).st_nlink != 1:
                raise OSError("private regular file required")
            parquet = pq.ParquetFile(handle)
            metadata = parquet.schema_arrow.metadata or {}
            if _hf.META in metadata:
                _hf.reopen(metadata[_hf.META], ctx.source)
            tags = json.loads(metadata.get(ABSENCE_SEMANTICS_METADATA, b"{}"))
            if not isinstance(tags, dict):
                raise ValueError("Invalid table absence metadata.")
            cols = [c for c in parquet.schema_arrow.names if normalize(c) in concepts]
            frame = parquet.read(columns=cols).to_pandas(ignore_metadata=True)
    return frame, tags


def _source_feasibility(params: SourcesParams, ctx: ToolContext) -> ToolResult:
    keys = list(map(avail.normalize_concept_name, params.concepts))
    dbs = list(map(avail.normalize_database_name, params.databases))
    known = {item.name for item in get_packaged_registry()}
    if not keys or "" in keys or {db.removesuffix("_demo") for db in dbs} - known:
        return _error("Select concepts and configured databases.")
    data = avail.hypothesis_cross_database_feasibility(concepts=keys, databases=dbs)
    if params.table:
        if any(map(_is_stay_outcome, keys)) or set(keys) & _FIXED_FOLLOWUP:
            return _error("Feasibility requires non-outcome concepts.", "pe_outcome")
        label = avail.normalize_database_name(bound_source_info(ctx.source)[0])
        try:
            db = label.removesuffix("_demo")
            path = ctx.workspace / "tables" / f"{params.table}.parquet"
            if db not in known:
                return _error("Feasibility requires a bound data source.")
            if path.resolve() != path or (path.exists() and not path.is_file()):
                return _error("Select a bound database and existing workspace table.")
            probes = avail.real_data_concept_feasibility(
                keys, db, lambda projected: _feasibility_frame(path, ctx, projected)
            )
        except _hf.Refused as exc:
            return _error(str(exc), "pe_feasibility")
        except Refused as exc:
            return _error(str(exc))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            return _error("The workspace Parquet table could not be read.")
        fields = {"denominator_n", "n_present", "n_joint_complete"}
        cells = {}
        for key, row in probes.items():
            counts = row.model_dump(include=fields)
            applicable = row.missingness_applicable
            cells[key] = dict(presence=counts, missingness_applicable=applicable)
        data["real_data_feasibility"] = {label: cells}
    return ToolResult(status="ok", summary="Concept feasibility.", data=data)


def _source_tables(profile: ResearchCapabilityProfile, key: str) -> list[str]:
    direct_tables = {
        cell.concept: {field.table for field in cell.fields}
        for cell in profile.concepts
    }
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
    row = {
        "definition": description or (definition.description if definition else None) or label,
        "units": list(definition.units or ()) if definition else ([unit] if unit else []),
        "source_tables": _source_tables(profile, key),
        "available": bool(cell.mapped) or cell.derivation_status == "degraded",
        "availability": cell.derivation_status
        or ("full" if cell.mapped else "blocked"),
        "reason": cell.derivation_reason_code,
        "definition_version": _version(
            definition.definition_version if definition else None
        ),
    }

    if key == "acute_rrt_input":
        # The legacy version label resembles a timestamp to the egress guard.
        row.pop("definition_version")
    return row


def _construct_answerability(params: SearchParams, ctx: ToolContext) -> ToolResult:
    from easyicu.research_agent.discovery.idea_mining_construct_answerability import (
        assess_research_construct,
    )

    raw = params.database or ctx.source.get("database")
    db = avail.normalize_database_name(str(raw or "")).removesuffix("_demo")
    if not db and (raw is not None or params.table_path is not None):
        return _error("Select a database.")
    available = None
    if params.table_path is not None:
        path = Path(params.table_path)
        if (
            path.parts[:1] != ("tables",)
            or ".." in path.parts
            or path.suffix != ".parquet"
        ):
            return _error("Select a workspace Parquet table under tables/.")
        try:
            with SecureDirectory(ctx.workspace / path.parent) as directory:
                flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                with os.fdopen(directory.open(path.name, flags), "rb") as handle:
                    info = os.fstat(handle.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise OSError("regular file required")
                    available = pq.ParquetFile(handle).schema_arrow.names
        except (OSError, ValueError, pa.ArrowException):
            return _error("The workspace Parquet schema could not be read.")
    result = assess_research_construct(
        params.query,
        database=db or None,
        available_concepts=available,
    )
    return ToolResult(
        status="ok", summary="Construct answerability.", data=result.to_dict()
    )


def _search(params: SearchParams, ctx: ToolContext) -> ToolResult:
    if params.strategy == "construct_answerability":
        if "limit" in params.model_fields_set:
            return _error("Limit requires the search strategy.")
        return _construct_answerability(params, ctx)
    if params.model_fields_set & {"database", "table_path"}:
        return _error("These inputs require the construct answerability strategy.")
    profile = _profile(ctx)
    query = params.query.strip().lower()
    registered = matching_concept_variants(query)
    extra = [
        key
        for key in COMPOSITE_CONCEPT_OUTPUT_SOURCES
        if query
        and (query in key or query in CONCEPT_DICTIONARY.get(key, ("",))[0].lower())
    ]
    matches = dict.fromkeys([*registered, *extra])
    keys = sorted(matches, key=lambda key: (key != query, not key.startswith(query)))
    with availability_source_snapshot(profile.schema_database):
        results = {key: _definition_row(profile, key) for key in keys[: params.limit]}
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
        other
        for other in registered_variant_ids()
        if other != key
        and (
            (family and registered_definition(other).family == family)
            or (stem and numbered_variant.fullmatch(other))
        )
    )


def _lookup_concept(params: GetParams, ctx: ToolContext) -> ToolResult:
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
            "key": key,
            "database": profile.database,
            **definition,
            "variants": _variants(key),
        },
    )


def mimic_code_reference_path(key: str) -> str:
    return _MIMIC_CODE_REFERENCES[key]


def _get(params: GetParams, ctx: ToolContext) -> ToolResult:
    result = _lookup_concept(params, ctx)
    if result.status == "error":
        return result
    data = result.data if isinstance(result.data, dict) else {}
    key, database = data.get("key"), data.get("database")
    if not all(isinstance(value, str) and value.strip() for value in (key, database)):
        return ToolResult(
            status="error",
            error_code="pe_invalid_concept_reply",
            summary="The concept lookup returned invalid metadata.",
        )
    versions = registered_definition_versions(key, database)
    if versions and data.get("available"):
        data["definition_versions"] = versions
        data["definition_versions_parameter"] = "ConceptColumn.definition_versions"
    return result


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
    return _count(n, ctx.config.min_cell, lcm(10, ctx.config.round_to))


def _first_per_hospitalization(cohort, database):
    if database in {"miiv", "mimic", "mimic_demo"}:
        demographics = cohort._load_demographics()
        stay_column = "stay_id" if database == "miiv" else "icustay_id"
        derived = derive_first_icu_stay(
            demographics,
            stay_column=stay_column,
            patient_column="hadm_id",
            order_column="intime",
            identity_table_name="icustays",
        )
        return derived, COORDINATE_FLAG_COLUMN
    if database in {"eicu", "eicu_demo"}:
        derived = derive_first_icu_stay_per_hospitalization(cohort._load_demographics())
        return derived, HOSPITALIZATION_FIRST_FLAG
    raise PatientFilterCriterionError(
        "index_stay_unavailable",
        "index_stay",
        "Hospitalization-level first-stay ordering is unavailable for this source.",
    )


def _select_stays(population: Population, database: str, source: Path):
    cohort = PatientFilter(database=database, data_path=source, verbose=False)
    stays = cohort.filter(
        age_min=population.effective_age_min(),
        age_max=population.age_max,
        los_min=population.los_min_hours,
        los_max=population.los_max_hours,
    )
    steps = cohort.last_selection_steps()
    flow = {"source_icu_stays": {"n": steps[0]["n_before"] if steps else len(stays)}}
    for step in steps:
        flow[step["criterion"]] = {
            "n": step["n_remaining"],
            "excluded": step["n_excluded"],
        }
    if population.index_stay != "all":
        if population.index_stay == "first":
            derived, source_receipt = derive_raw_source_first_icu_stay(
                data_path=source, database=database
            )
            order = getattr(derived, "receipt", source_receipt)
            flag = COORDINATE_FLAG_COLUMN
        else:
            derived, flag = _first_per_hospitalization(cohort, database)
            order = derived.receipt
        first_stays = set(
            derived.frame.loc[derived.frame[flag], COORDINATE_STAY_COLUMN]
        )
        selected = [stay for stay in stays if stay in first_stays]
        flow["first_icu_stay"] = {
            "n": len(selected),
            "excluded": len(stays) - len(selected),
            "definition": {
                key: order[key]
                for key in (
                    "scope",
                    "order_rule",
                    "order_column",
                    "first_order_value",
                    "missing_order_policy",
                    "tie_policy",
                )
                if key in order
            }
            or None,
        }
        stays = selected
    return stays, flow


class _ColumnError(ValueError):
    """An owner-authored, value-free reason why one requested column cannot be built."""

    def __init__(self, reason: str, **detail: object) -> None:
        super().__init__(reason)
        self.detail = detail


def _window_example(column_key: str, values: pd.Series) -> dict:
    """Accepted window/aggregation arguments for a timed concept, derived from its own output dtype."""
    supported = list(
        get_args(ConceptColumn.model_fields["aggregation"].annotation)[0].__args__
    )
    accepted = ["mean", "median", "min", "max"]
    additional = [choice for choice in supported if choice not in accepted]
    binary = pd.api.types.is_bool_dtype(values) or set(values.dropna().unique()) <= {
        0,
        1,
    }
    return {
        "accepted_aggregations": accepted,
        "additional_aggregations": additional,
        "window_fields": ["start_hours", "end_hours"],
        "window_basis": "half-open hours relative to ICU admission",
        "example": {
            "key": column_key,
            "window": {"start_hours": 0, "end_hours": 24},
            "aggregation": "max" if binary else "mean",
        },
    }


def _column_absence(
    key: str,
    database: str,
    source: Path,
    record: ConceptAvailabilityRecord | None,
) -> AbsenceSemantics | None:
    if key in ABSENCE_SEMANTICS_EXEMPTIONS:
        return ABSENCE_SEMANTICS_EXEMPTIONS[key][0]
    if not concept_declares_event_status(key, registered_definition(key)):
        return None
    if record is not None and record.missing_tables:
        return "missing_is_unknown"
    capture = packaged_treatment_capture_registry().registry.entry(
        database.removesuffix("_demo"), key
    )
    if capture is not None and capture.absent_in_capture != "absent_row_is_no_event":
        return "missing_is_unknown"
    if key == "rrt" and (
        record is None
        or not rrt_modalities_complete(database)
        or not rrt_sources_resolved(
            ICUDataSource(registered_source_config(database), base_path=source)
        )
    ):
        return "missing_is_unknown"
    return "positive_only_event"


def _infection_captured(profile, database, source):
    config = registered_source_config(database)
    if suspected_infection_mode(database) != "and":
        return False
    data = ICUDataSource(config, base_path=source)
    return all(
        any(data.has_table_source(field.table) for field in profile.concept(key).fields)
        for key in suspected_infection_inputs("and")
    )


def _load_column(
    column: ConceptColumn,
    database: str,
    source: Path,
    id_col: str,
    stays: list,
    *,
    clip=None,
    sofa_inputs: tuple[str, ...] = (),
):
    key = column.key
    companion = _trial_bind.onset_source(key)
    source_key = "death" if key == _trial_bind.DEATH_TIME else companion or key
    load_key = CONCEPT_OUTPUT_LOAD_SOURCES.get(
        source_key, "kdigo_aki" if key in AKI_REFERENCE_VALUES else source_key
    )
    definition = registered_definition(load_key)
    # Composite callbacks, including scores, retain the product's regular grid.
    interval = (
        "1h"
        if definition and (definition.sub_concepts or definition.depends_on)
        else None
    )
    w = column.window
    if (companion and not w) or (key == _trial_bind.DEATH_TIME and w):
        raise _ColumnError("Invalid window for a trial companion.")
    if w and w.start_hours < 0 and key in _SEPSIS_CRITERIA and w.clip.start == "none":
        si = ["abx", "samp"] if suspected_infection_mode(database) == "and" else ["abx"]
        sofa_inputs = (*si, *(set(definition.sub_concepts) & {"sofa", "sofa2"}))
    availability = {}
    try:
        tables = api.load_concepts(
            [load_key, *sofa_inputs] if sofa_inputs else load_key,
            database=database,
            data_path=source,
            patient_ids={id_col: stays},
            interval=interval,
            aggregate=False,
            merge=False,
            r_compatible=False,
            parallel_workers=1,
            concept_workers=1,
            verbose=False,
            progress=False,
            align_to_admission=True,
            availability_sink=availability,
            **(
                {"definition_versions": column.definition_versions}
                if column.definition_versions
                else {}
            ),
        )
        item = tables[load_key]
    except Exception as exc:  # noqa: BLE001 - library failures become a masked, column-scoped reason
        raise _ColumnError(
            "The producer raised an error for this concept; see cause.",
            cause=_masked_cause(exc),
        ) from exc
    frame = item if isinstance(item, pd.DataFrame) else item.data
    record = availability.get(load_key) or table_availability(item, load_key)
    if record and (record.status == "blocked" or record.evaluation_status == "not_evaluable"):
        reason = record.reason_code
        if type(reason) is not str or reason not in get_args(ConceptEvaluationReason):
            reason = "blocked" if record.status == "blocked" else "not_evaluable"
        raise _ColumnError("The producer could not evaluate the concept.", availability_reason=reason)
    # Multi-column producers (kdigo_aki, kdigo_creat) declare which column carries the concept's value.
    value_col = getattr(item, "value_column", None) or load_key
    if key in AKI_REFERENCE_VALUES:
        value_col = "aki_stage_reference" if key == "kdigo_aki" else key
        if frame.empty and value_col not in frame:
            frame = frame.assign(**{value_col: pd.Series(dtype="Int64")})
    if id_col not in frame or value_col not in frame:
        raise _ColumnError(
            "The producer did not return the requested stay-grain column."
        )
    if value_col != key:
        frame = frame.drop(columns=[key], errors="ignore").rename(
            columns={value_col: key}
        )

    time_col = getattr(item, "index_column", None)
    owner = {
        field: frame.attrs[field]
        for field in (
            "linkage",
            "baseline",
            "units",
            "terminal_clipping",
            "unit_validation",
            "filter_bounds",
            "definition_version",
        )
        if field in frame.attrs
    }
    if LAB_AUDIT_ATTR in frame.attrs:
        owner.setdefault(
            "linkage",
            (
                "Admission-linked labs roll to the earliest ICU discharge at or after collection, "
                "or the last eligible discharge. Labs without admission linkage use the same order "
                f"among the patient's stay windows extended by {LAB_WINDOW_HOURS} hours on each side. "
                f"The fallback selects the earliest eligible ICU admission within {LAB_PRE_ICU_LOOKBACK_HOURS} hours, "
                "subject to the source admission interval."
            ),
        )
        pre_hours = definition.pre_admission_lookback_hours if definition else None
        if pre_hours is None:
            pre_hours = ICU_TIME_PRE_ADMISSION_HOURS
        owner.setdefault(
            "terminal_clipping",
            (
                f"The source episode clip includes {pre_hours:g} hours before ICU admission "
                f"through {ICU_TIME_POST_DISCHARGE_HOURS:g} hours after ICU discharge, with inclusive bounds."
            ),
        )
    if column.window is None and key != _trial_bind.DEATH_TIME:
        point_stay_outcome = (
            _is_stay_outcome(key)
            and getattr(item, "dur_var", None) is None
            and frame[key].dtype in (np.dtype(bool), pd.BooleanDtype())
            and frame[id_col].notna().all()
            and frame[id_col].is_unique
        )
        if time_col is not None and not point_stay_outcome:
            raise _ColumnError(
                "A timed concept requires a window and aggregation.",
                **_window_example(key, frame[key]),
            )
        values = frame[[id_col, key]].copy()
        values.attrs = {"pi_definition": owner}
        return values, record

    if (
        time_col is None
        or time_col not in frame
        or getattr(item, "dur_var", None) is not None
    ):
        raise _ColumnError(
            "Window aggregation requires an admission-relative point coordinate."
        )
    if getattr(item, "time_basis", None) not in (None, RELATIVE_HOURS):
        raise _ColumnError("The producer declared a different time basis.")
    hours = frame[time_col]
    if frame.empty:
        hours = hours.astype(float)
    elif pd.api.types.is_timedelta64_dtype(hours):
        hours = hours.dt.total_seconds() / 3600
    if not pd.api.types.is_numeric_dtype(hours) or pd.api.types.is_bool_dtype(hours):
        raise _ColumnError("Expected numeric ICU-relative hours.")
    if key == _trial_bind.DEATH_TIME:
        if getattr(item, "time_basis", None) != RELATIVE_HOURS:
            raise _ColumnError("Expected a verified ICU-admission clock.")
        try:
            return _trial_bind.death_companion(frame, hours, database, id_col), record
        except ValueError as exc:
            raise _ColumnError(str(exc)) from exc
    if (frame[key].notna() & ~np.isfinite(hours).fillna(False)).any():
        raise _ColumnError("Observed concept values have an invalid ICU-relative time.")
    start, end = column.window.start_hours, column.window.end_hours
    if column.window.clip.start == "icu_admission":
        start = max(start, 0)
    if clip is not None:
        end = frame[id_col].map(clip).clip(upper=end).fillna(end)
    aggregation = column.aggregation
    in_window = hours.ge(start) & hours.lt(end)
    if sofa_inputs:
        observed_ids = set()
        for component in sofa_inputs:
            if (stream := tables.get(component)) is None or stream.data.empty:
                continue
            times = stream.data[stream.index_column]
            if pd.api.types.is_timedelta64_dtype(times):
                times = times.dt.total_seconds() / 3600
            ids, stop = stream.data[id_col], column.window.end_hours
            stop = min(stop, 0) if start < 0 else stop
            limit = (
                stop if clip is None else ids.map(clip).clip(upper=stop).fillna(stop)
            )
            measured = (
                stream.data[component].notna() & times.ge(start) & times.lt(limit)
            )
            observed_ids.update(ids.loc[measured])
        owner["sofa_observed"] = observed_ids
    if key in _SEPSIS_CRITERIA and start < 0 and stays:
        if not (n_pre := len(owner.pop("sofa_observed").intersection(stays))):
            msg = "No pre-ICU rows available; use a within-ICU window with landmark_hours."
            raise _ColumnError(msg, error_code="pe_pre_icu_no_data", column=key)
        owner["pre_icu_n"] = (n_pre, len(stays))
    if column.missing_components is not None:
        stage, observed = apply_aki_mode(
            frame.assign(**{time_col: hours}),
            key,
            id_col,
            time_col,
            column.missing_components,
        )
        frame = frame.assign(**{key: stage})
        if column.missing_components == "available_criteria":
            owner["observed"] = observed.loc[in_window].set_axis(
                frame.loc[in_window, id_col]
            )
    if companion:
        if aggregation not in {"first", "min"}:
            raise _ColumnError("Onset companions require first or min.")
        status = frame[key]
        if status.notna().any() and not _trial_bind.binary_domain(status):
            raise _ColumnError("Onset requires a binary event-status stream.")
        if record is not None and record.missing_tables:
            raise _ColumnError("Onset requires complete treatment source capture.")
        pos = status.eq(1).fillna(False) & in_window.fillna(False)
        onset = hours[pos].groupby(frame.loc[pos, id_col]).min().astype(float)
        values = onset.rename(key).rename_axis(id_col).reset_index()
        values.attrs["pi_definition"] = owner | {"source_concept": companion, "units": "hours"}
        return values, record
    if aggregation == "max" and concept_declares_event_status(key, definition):
        present = frame[key].eq(1) & in_window
        owner["event_hours"] = hours.loc[present].groupby(frame[id_col]).min()
    selected = frame.loc[in_window, [id_col, key]]
    if aggregation in {"first", "last"}:
        selected = selected.iloc[
            np.argsort(hours.loc[in_window].to_numpy(), kind="stable")
        ]
    if aggregation == "sum":
        values = selected.groupby(id_col, as_index=False)[key].sum(min_count=1)
    else:
        values = aggregate_by(selected, id_col, {key: aggregation})
    values.attrs = {"pi_definition": owner}
    return values, record


def _renal_outcome(key):
    return (
        is_aki(key)
        or key in CONCEPT_GROUPS_INTERNAL["renal"]
        or (key in CONCEPT_GROUPS_INTERNAL["chemistry"] and key.startswith("crea"))
    )


def _apply_criteria(criteria, table, flow, database, source, id_col):
    for index, criterion in enumerate(criteria, start=1):
        before, pre = len(table), None
        if before:
            column = ConceptColumn(
                key=criterion.key, window=criterion.window, aggregation="max"
            )
            try:
                values, _ = _load_column(
                    column, database, source, id_col, table[id_col].tolist()
                )
            except _ColumnError as exc:
                exc.detail.update(column=criterion.key, criterion_index=index - 1)
                raise
            pre = values.attrs.get("pi_definition", {}).get("pre_icu_n")
            observed = table[id_col].map(
                values.set_index(id_col, verify_integrity=True)[criterion.key]
            )
            if not observed.dropna().isin([False, True]).all():
                raise _ColumnError(
                    "Expected Boolean.", column=criterion.key, criterion_index=index - 1
                )
            met = observed.eq(True).fillna(False)
            keep = met if criterion.action == "include" else ~met
            if criterion.missing_policy != "treat_as_not_met":
                keep &= observed.notna()
            table = table.loc[keep]
        flow[f"criterion_{index}"] = {
            "n": len(table),
            "excluded": before - len(table),
            "definition": criterion.model_dump(mode="json"),
            **({"_pre_n": pre} if pre else {}),
        }
    return table


def _screen_dialysis(stays, flow, profile, source, id_col, enabled):
    screen = {
        "status": "disabled",
        "used": [],
        "unavailable": {},
        "not_used": list(_DIALYSIS_FLAGS),
    }
    if not enabled or not stays:
        if enabled:
            screen["status"] = "empty_cohort"
            flow["chronic_dialysis"] = {"n": 0, "excluded": 0}
        return stays, screen
    flags = pd.DataFrame(index=pd.Index(stays))
    for key in _DIALYSIS_FLAGS:
        # C565 defines past-history dialysis only for eICU.
        if not profile.concept(key).mapped or (
            key == "ph_dialysis" and not profile.schema_database.startswith("eicu")
        ):
            screen["unavailable"][key] = "No registered source evidence for this flag."
            continue
        if key == "renal_excl" and not flags.empty:
            continue
        try:
            values, _ = _load_column(
                ConceptColumn(key=key), profile.schema_database, source, id_col, stays
            )
        except _ColumnError as exc:
            screen["unavailable"][key] = exc.detail.get(
                "availability_reason", "history_load_failed"
            )
            continue
        flags[key] = values.set_index(id_col, verify_integrity=True)[key].astype(
            "boolean"
        )
        screen["used"].append(key)
    excluded = flags.any(axis=1)
    if not screen["used"] or flags.loc[~excluded].isna().any().any():
        screen.update(status="unavailable", reason=_DIALYSIS_UNAVAILABLE)
        flow["chronic_dialysis"] = {"n": len(stays), "excluded": 0}
        return stays, screen
    selected = flags.index[~excluded].tolist()
    flow["chronic_dialysis"] = {
        "n": len(selected),
        "excluded": len(stays) - len(selected),
    }
    screen.update(
        status="applied",
        not_used=sorted(
            set(_DIALYSIS_FLAGS) - set(screen["used"]) - screen["unavailable"].keys()
        ),
    )
    if "renal_excl" in screen["used"]:
        screen["rule"] = (
            "The registered renal history composite also includes kidney transplant."
        )
    return selected, screen


@contextmanager
def _mute_extraction_logs() -> Iterator[None]:
    """Upstream library handlers may otherwise log exact exclusion counts."""
    thread = get_ident()

    def allow(record: logging.LogRecord) -> bool:
        return record.thread != thread and not (record.name + ".").startswith(
            "easyicu.concept."
        )

    loggers = [logging.getLogger(), *tuple(logging.Logger.manager.loggerDict.values())]
    handlers = {
        handler for logger in loggers for handler in getattr(logger, "handlers", ())
    }
    if logging.lastResort is not None:
        handlers.add(logging.lastResort)
    for handler in handlers:
        handler.addFilter(allow)
    try:
        yield
    finally:
        for handler in handlers:
            handler.removeFilter(allow)


def _hospital_discharge_hours(database, source, id_col, stays, *, hospital_unit):
    if hospital_unit:
        los, _ = _load_column(
            ConceptColumn(key="los_hosp"), database, source, id_col, stays
        )
        return los.set_index(id_col)["los_hosp"] * 24
    config = registered_source_config(database)
    icu, hospital = (config.id_configs.get(unit) for unit in ("icustay", "hadm"))
    if not hospital or not hospital.end:
        raise _ColumnError("hospital discharge timing unavailable")
    ds = ICUDataSource(config, base_path=source)
    if database.startswith("eicu"):
        frame = ds.load_table(
            hospital.table, columns=[id_col, hospital.end]
        ).data.set_index(id_col)
        return pd.to_numeric(frame[hospital.end].reindex(stays), errors="coerce") / 60
    admissions = ds.load_table(hospital.table, columns=[hospital.id, hospital.end]).data
    selected = ds.load_table(icu.table, columns=[id_col, hospital.id, icu.start]).data
    frame = selected.set_index(id_col).reindex(stays)
    end = frame[hospital.id].map(admissions.set_index(hospital.id)[hospital.end])
    return (
        pd.to_datetime(end) - pd.to_datetime(frame[icu.start])
    ).dt.total_seconds() / 3600


def _terminal_series(
    key, table, database, source, id_col, stays, *, hospital_unit, loaded=None
):
    if not stays:
        return pd.Series(dtype="float64")
    if key in table:
        return table.set_index(id_col)[key]
    if key == "hospital_discharge":
        return _hospital_discharge_hours(
            database, source, id_col, stays, hospital_unit=hospital_unit
        )
    if key in {"icu_death", _ICU_DEATH_TIME}:
        cache_key = ("icu_death", _ICU_DEATH_TIME)
        deaths = loaded.get(cache_key) if loaded is not None else None
        if deaths is None:
            deaths = icu_mortality.load_icu_death(
                database, source, patient_ids={id_col: stays}
            ).set_index(id_col)
            result = deaths[key]
            if loaded is not None:
                loaded[cache_key] = deaths
            return result
        return deaths[key]
    values, record = _load_column(
        ConceptColumn(key=key), database, source, id_col, stays
    )
    if loaded is not None:
        loaded[key] = values, record
    return values.set_index(id_col, verify_integrity=True)[key]


def _terminal_clip(column, *, outcome, hospital_unit, terminal):
    clip = column.window.clip
    end = clip.end
    if end is None:
        default = "hospital_discharge" if hospital_unit else "icu_discharge_or_death"
        end = "none" if outcome else default
    keys = {
        "none": (),
        "hospital_discharge": ("hospital_discharge",),
        "death": (_ICU_DEATH_TIME,),
        "icu_discharge": ("los_icu",),
        "icu_discharge_or_death": ("los_icu", _ICU_DEATH_TIME),
    }[end]
    bounds = {}
    for key in keys:
        try:
            values = terminal(key)
        except Exception:
            continue
        values = pd.to_numeric(values, errors="coerce")
        anchor = {"los_icu": "icu_discharge", _ICU_DEATH_TIME: "death"}.get(key, key)
        bounds[anchor] = values.where(np.isfinite(values)) * (
            24 if key == "los_icu" else 1
        )
    record = {
        "start": clip.start,
        "end": end,
        "bounds": "half-open",
        "origin": "declared" if clip.end is not None else "engine_default",
    }
    if keys:
        record["missing_bound"] = "use_available_or_scheduled_end"
        record["applied_end"] = [
            anchor for anchor, values in bounds.items() if values.notna().any()
        ]
    if end in {"icu_discharge", "icu_discharge_or_death"}:
        record["benchmark"] = (
            "first-day benchmarks that do not clip at ICU exit will differ"
        )
    return pd.DataFrame(bounds).min(axis=1) if record.get(
        "applied_end"
    ) else None, record


def _landmark_cohort(table, flow, database, source, id_col, stays, hours):
    timing = None
    if stays:
        los, _ = _load_column(
            ConceptColumn(key="los_icu"), database, source, id_col, stays
        )
        deaths = icu_mortality.load_icu_death(
            database, source, patient_ids={id_col: stays}
        )
        timing = deaths.attrs.get("event_time_kind")
        table = table.merge(los, on=id_col, how="left", validate="one_to_one").merge(
            deaths[[id_col, "icu_death", _ICU_DEATH_TIME]],
            on=id_col,
            how="left",
            validate="one_to_one",
        )
    else:
        table = table.assign(
            los_icu=pd.Series(dtype=float),
            icu_death=pd.Series(dtype="boolean"),
            icu_death_time_hours=pd.Series(dtype=float),
        )
    risk = case_duration_landmark_risk_set(
        duration_hours=pd.to_numeric(table["los_icu"]) * 24,
        death_status=table["icu_death"],
        death_time_hours=table[_ICU_DEATH_TIME],
        landmark_hours=hours,
    )
    eligible = table.loc[risk.eligible].reset_index(drop=True)
    flow["landmark"] = {
        "n": len(eligible),
        "excluded": len(table) - len(eligible),
        "n_unidentifiable": int(risk.unidentifiable.sum()),
    }
    return eligible, timing


def _landmark_followup(table, keys, outcomes, hours):
    time_columns = {}
    if "icu_death" in keys:
        table[_ICU_FOLLOWUP] = (
            table[_ICU_DEATH_TIME].where(table["icu_death"], table["los_icu"] * 24)
            - hours
        )
        time_columns[_ICU_FOLLOWUP] = "hours"
    for key in keys:
        if key in _FIXED_FOLLOWUP or (key == "los_icu" and key in outcomes):
            followup = pd.to_numeric(table[key]) - hours / 24
            observed = followup.dropna()
            if (~np.isfinite(observed) | observed.le(0)).any():
                raise _ColumnError(
                    "Outcome follow-up must extend past the landmark. Check the outcome time definition.",
                    column=key,
                )
            table[key] = followup
            time_columns[key] = "days"
    return time_columns


@contextmanager
def _stage_table(
    table: pd.DataFrame,
    destination: Path,
    *,
    landmark_hours: float | None = None,
    absence_semantics: dict[str, str] | None = None,
    hf: bytes | None = None,
) -> Iterator[os.stat_result]:
    destination.parent.mkdir(exist_ok=True)
    staged = f".{uuid4().hex}.parquet"
    with SecureDirectory(destination.parent) as directory:
        fd = directory.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        try:
            with os.fdopen(fd, "wb") as stream:
                table.attrs.clear()
                parquet = pa.Table.from_pandas(table, preserve_index=False)
                metadata = dict(parquet.schema.metadata or {})
                if absence_semantics:
                    metadata[ABSENCE_SEMANTICS_METADATA] = json.dumps(
                        absence_semantics
                    ).encode()
                if landmark_hours is not None:
                    metadata[LANDMARK_HOURS_METADATA] = str(landmark_hours).encode()
                metadata.update({_hf.META: hf} if hf else {})
                pq.write_table(parquet.replace_schema_metadata(metadata), stream)
            yield directory.stat(staged)
            directory.replace(staged, destination.name)
        except BaseException:
            directory.unlink(staged)
            raise


def _reporting_flow(flow, rules, ctx):
    rule_keys = {
        "source_icu_stays": "All ICU stays in the bound source.",
        "age": ", ".join(
            key for key in ("age_min_years", "age_max_years") if rules[key] is not None
        ),
        "los": ", ".join(
            key for key in ("los_min_hours", "los_max_hours") if rules[key] is not None
        ),
        "first_icu_stay": "icu_stays",
    }
    if rules["chronic_dialysis"]["status"] == "unavailable":
        rule_keys["chronic_dialysis"] = "chronic dialysis screen: unavailable"
    exact, public = [], []
    before = flow["source_icu_stays"]["n"]
    for order, (step, counts) in enumerate(flow.items(), start=1):
        labels = {"step": step, "order": order, "rule": rule_keys.get(step) or step}
        cells = {
            "n_before": before,
            "n_excluded": counts.get("excluded", 0),
            "n_remaining": counts["n"],
        }
        exact.append({**labels, **cells})
        public.append(
            {
                **labels,
                **{key: _public_count(value, ctx) for key, value in cells.items()},
            }
        )
        before = counts["n"]
    return exact, public


def _landmark_error(exc: "_ColumnError") -> ToolResult:
    return ToolResult(
        status="error",
        error_code="pe_column_unavailable",
        summary="A landmark input or outcome could not be built; see data.",
        data={"reason": str(exc), **exc.detail},
    )


def _cohort_sig(pop: Population, skip: int | None = None) -> dict:
    d = pop.model_dump(mode="json")
    if skip is not None and skip < len(d.get("criteria", ())):
        d["criteria"][skip].pop("window", None)
    return d


def _slot_win(p: BuildTableParams, e: dict) -> tuple[bool, dict | None]:
    idx, col = e.get("index"), e.get("column")
    if e.get("cohort") != _cohort_sig(p.population, idx):
        return False, None
    cols = (*p.concepts, *p.outcome_columns())
    src = p.population.criteria[idx : idx + 1] if idx is not None else cols
    match = False, None
    for c in src:
        if c.key == col and e.get("landmark", p.landmark_hours) == p.landmark_hours:
            win = c.window.model_dump(mode="json") if c.window else None
            if win in e.get("siblings", ()) and win != e.get("window"):
                continue
            match = True, win
            if match[1] == e.get("window"):
                break
    return match


def _pre_icu_info(item, pre: tuple[int, int], db: str, ctx: ToolContext) -> dict:
    w, (n_pre, tot) = item.window, pre
    p, t = _public_count(n_pre, ctx), _public_count(tot, ctx)
    prop = round(p / t, 2) if isinstance(p, int) and isinstance(t, int) else p
    m = suspected_infection_mode(db)
    diffs = {"si_mode": {"ours": m, "ricu": "and"}} if m != "and" else {}
    if item.key == "sep3_sofa2":
        diffs["sofa_score"] = {"ours": "sofa2", "ricu": "sofa"}
    a, b = w.start_hours, w.end_hours
    return {
        "window": f"[{a:g},{b:g}) includes pre-ICU evidence ({w.pre_icu})",
        "pre_icu_coverage": "full" if n_pre >= tot else "partial",
        "coverage_counts": {"pre_icu_n": p, "stays_n": t},
        "pre_icu_proportion": prop,
        "assumption": None if item.key == "susp_inf" else "baseline_sofa_cummin",
        "ricu_diffs": diffs or "none",
        "sensitivity_hint": "Consider a within-ICU-window sensitivity analysis.",
    }


def _is_stay_outcome(key: str) -> bool:
    if key in _OUTCOMES or key in _hf.KEYS or key in {_ICU_FOLLOWUP, _ICU_DEATH_TIME, _trial_bind.DEATH_TIME}:
        return True
    definition = registered_definition(key)
    category = getattr(definition, "category", None)
    return category == "outcome" and getattr(definition, "target", None) == "id_tbl"


def _build_table(params: BuildTableParams, ctx: ToolContext) -> ToolResult:
    from .restricted_clearance import outcome_clearance

    if (refusal := outcome_clearance(ctx, params)) is not None:
        return refusal
    for prev in read_analysis(ctx).get("failed_builds", []):
        if isinstance(prev, dict) and prev.get("window") is not None:
            hit, cur = _slot_win(params, prev)
            if hit and cur != prev["window"]:
                c, err = prev["column"], prev["error_code"]
                d = {"column": c, "failed_column": c, "prior_error_code": err}
                d.update(prior_window=prev["window"], window=cur)
                m = "Window changed after build error; reuse the original window or drop it."
                ec = "pe_window_fallback"
                return ToolResult(status="error", error_code=ec, summary=m, data=d)
    for c in (*params.population.criteria, *params.concepts, *params.outcome_columns()):
        w = c.window
        if c.key in _SEPSIS_CRITERIA and w and w.start_hours < 0 and not w.pre_icu:
            m = "Pre-ICU sepsis window requires window.pre_icu or a landmark_hours window."
            d = {"column": c.key, "window": w.model_dump(mode="json")}
            ec = "pe_pre_icu_undeclared"
            return ToolResult(status="error", error_code=ec, summary=m, data=d)
    res = _run_build_table(params, ctx)
    idx = res.data.pop("criterion_index", None)
    win = res.data.pop("_failed_window", None)
    if res.status == "ok" and read_analysis(ctx).get("failed_builds"):
        update_failed_builds(ctx, drop=lambda e: _slot_win(params, e)[0])
    elif res.error_code in {"pe_column_unavailable", "pe_population_unavailable"}:
        if res.error_code != "pe_population_unavailable":
            idx = None
        e = {"error_code": res.error_code, "column": res.data.get("column")}
        e.update(index=idx, cohort=_cohort_sig(params.population, idx))
        e.update(window=win or _slot_win(params, e)[1], landmark=params.landmark_hours)
        cols = (*params.concepts, *params.outcome_columns()) if idx is None else ()
        wins = [c.window for c in cols if c.key == e["column"] and c.window]
        e["siblings"] = [w.model_dump(mode="json") for w in wins]
        update_failed_builds(ctx, add=e)
    return res


def _event_audit(values, clock, origin, ctx):
    contradiction = values.eq(0) & clock.notna()
    pairs = pd.DataFrame({"flag": values, "clock": clock.mask(contradiction)})
    known = values.isin((0, 1))
    audited = reconcile_conditional_event_time(
        pairs.loc[known],
        event_status_column="flag",
        event_time_column="clock",
        minimum_time=origin,
    ).audit
    absent, early = int(contradiction.sum()), audited["before_origin_n"]
    codes = dict(event_absent_with_time=absent, event_time_before_origin=early)
    findings = []
    for code, count in codes.items():
        if count:
            findings.append(
                code if count >= ctx.config.min_cell else "event_timing_indeterminate"
            )
    audited["n_total"] = len(values)
    audited.update(
        unsupported_unknown_n=int((~known).sum()), event_absent_with_time_n=absent
    )
    partition = {
        key: _public_count(n, ctx) for key, n in audited.items() if type(n) is int
    }
    return {"partition": partition, "findings": findings}


def _binding_event(ctx, params, path, candidates):
    from .discovery_safeguards import latest_protocol

    try:
        protocol = latest_protocol(ctx, path) if candidates else None
    except FileNotFoundError:
        return None
    trial = protocol and protocol.target_trial
    if trial and trial.time_zero.hours_after_icu_admission == (
        params.landmark_hours or 0
    ):
        keys = trial.treatment.concepts
        if len(keys) == 1 and protocol.population == params.population:
            return next(iter(candidates.intersection(keys)), None)
    return None


def _observation_audit(table, columns, semantics, pairs):
    audits = {}
    event_kinds = {"positive_only_event", "explicit_negative"}
    binary_aggregations = {None, "min", "max", "first", "last", "any"}
    for col in columns:
        key = col.key
        if key in pairs.values() or (
            col.aggregation in binary_aggregations
            and semantics.get(key) in event_kinds
            and table[key].notna().all()
        ):
            values = table[key]
            audits[key] = dict(
                observation_semantics="binary_event_presence",
                n_total=len(table),
                event_present_n=int(values.eq(1).sum()),
                event_absent_n=int(values.eq(0).sum()),
                invalid_pair_n=int((values.notna() & ~values.isin([0, 1])).sum()),
            )
    blocked = False
    for key, status in pairs.items():
        present, absent = table[status].eq(1), table[status].eq(0)
        observed = table[key].notna()
        time = pd.Series(np.nan, index=table.index)
        kind = table[key].dtype.kind
        if kind not in "bMm" and pd.api.types.infer_dtype(table[key]) != "boolean":
            time = pd.to_numeric(table[key], errors="coerce")
        blocked |= bool((observed & ~np.isfinite(time).fillna(False)).any())
        audits[key] = dict(
            observation_semantics="conditional_event_time",
            n_total=len(table),
            eligible_event_n=int(present.sum()),
            not_applicable_event_absent_n=int(absent.sum()),
            observed_event_time_n=int((present & observed).sum()),
            missing_event_time_n=int((present & ~observed).sum()),
            before_origin_n=int((present & np.isfinite(time) & time.lt(0)).sum()),
            contradictory_event_absent_with_time_n=int((absent & observed).sum()),
        )
    if not audits:
        return {}
    temporal = {"status": "blocked" if blocked else "ok"}
    return dict(observation_semantics_audit=audits, temporal_validity_audit=temporal)


_LOCAL_BINDING = "confirmed_local_source.json"
_LOCAL_REFUSED = "pe_local_source_refused"
_CONVERT_FIRST = "pe_local_source_convert_first"
_LOCAL_ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError)


def _absolute_source(path):
    if not path.is_absolute() or ".." in path.parts or "\0" in str(path):
        raise Refused(_LOCAL_REFUSED)
    return path


def _check_local_manifest_paths(node, root, check_path):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"path", "file", "root", "status_file"} or key.endswith(
                ("_path", "_root")
            ):
                if value is not None:
                    path = Path(value)
                    windows_path = PureWindowsPath(value)
                    if (
                        not value.strip()
                        or ".." in windows_path.parts
                        or (not path.is_absolute() and windows_path.anchor)
                    ):
                        raise Refused(_LOCAL_REFUSED)
                    check_path(root / path)
            elif isinstance(value, (dict, list)):
                _check_local_manifest_paths(value, root, check_path)
    elif isinstance(node, list):
        for value in node:
            _check_local_manifest_paths(value, root, check_path)


def _local_identity(source, excluded=(), *, view=None):
    from .tools_results import _open_artifact

    root = _absolute_source(Path(source["path"]))
    default_root = Path.home() / "easyicu_dev9/baseline_s2432"
    baseline = Path(os.getenv("PI_ENGINE_BASELINE_ROOT", str(default_root)))
    registry = os.getenv("PI_ENGINE_SNAPSHOT_REGISTRY")
    # Deny-list only (train41 37b1013e4 removed the implicit binding default).
    reg = Path(registry) if registry else Path.home() / "easyicu_dev9/eval_registry/snapshots.json"
    protected = [baseline, *excluded]
    with suppress(FileNotFoundError):
        with _open_artifact(reg.parent, reg.name) as stream:
            protected.extend(Path(row["path"]) for row in json.load(stream))
    protected.extend(p.resolve() for p in tuple(protected))
    reserved = (
        r"^(baseline_s2432$|eval_design_s2432$|eval_registry$|(?:build|sealed)[_-]?ref)"
    )

    def check_path(path):
        _absolute_source(path)
        if (
            not path.is_relative_to(root)
            or any(path.is_relative_to(p) or p.is_relative_to(path) for p in protected)
            or any(re.match(reserved, part, re.I) for part in path.parts)
        ):
            raise Refused(_LOCAL_REFUSED)

    manifest_path = root / CONVERSION_MANIFEST
    check_path(root)
    check_path(manifest_path)
    with SecureDirectory(root) as selected:
        try:
            with _open_artifact(root, CONVERSION_MANIFEST) as stream:
                raw = stream.read(4_194_305)
                info = os.fstat(stream.fileno())
        except FileNotFoundError:
            raise Refused(_CONVERT_FIRST) from None
        if len(raw) > 4_194_304:
            raise Refused(_LOCAL_REFUSED)
        manifest = json.loads(
            raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
        )
        db = research_capability_profile(source["database"]).schema_database
        if manifest["schema_version"] != CONVERSION_MANIFEST_SCHEMA:
            raise Refused(_LOCAL_REFUSED)
        if Path(manifest["data_path"]) != root:
            raise Refused(_LOCAL_REFUSED)
        if research_capability_profile(manifest["database"]).schema_database != db:
            raise Refused(_LOCAL_REFUSED)
        # Storage also follows cached provenance when a rewrite preserves size and mtime.
        cache_key = (str(manifest_path), info.st_size, info.st_mtime_ns)
        if "derived_from" in manifest or storage_layout._DERIVED_FROM.get(cache_key):
            raise Refused(_LOCAL_REFUSED)
        if not isinstance(manifest["tables"], list):
            raise Refused(_LOCAL_REFUSED)
        _check_local_manifest_paths(manifest, root, check_path)
        expected = {CONVERSION_MANIFEST: sha256(raw).hexdigest()}
        tables = set()
        for table in manifest["tables"]:
            label = table["table"]
            if (
                not isinstance(label, str)
                or not label.strip()
                or not isinstance(table["outputs"], list)
            ):
                raise Refused(_LOCAL_REFUSED)
            label = label.strip().casefold()
            if label in tables:
                raise Refused(_LOCAL_REFUSED)
            tables.add(label)
            for output in table["outputs"]:
                relative = PurePosixPath(output["relative_path"])
                name = relative.as_posix()
                if (
                    relative.anchor
                    or "\\" in name
                    or name in expected
                    or relative.suffix != ".parquet"
                ):
                    raise Refused(_LOCAL_REFUSED)
                expected[name] = output.get("sha256")
        if len(expected) == 1 or None in expected.values():
            raise Refused(_CONVERT_FIRST)
        members = list(_input_members(root, check_path=check_path))
        if expected.keys() != {name for name, _, _ in members}:
            raise Refused(_LOCAL_REFUSED)
        versions = {}
        for name, path, info in members:
            with _open_artifact(root, name) as stream:
                if view is None:
                    digest = file_digest(stream, "sha256").hexdigest()
                else:
                    target = view / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("x+b") as copy:
                        copyfileobj(stream, copy)
                        copy.seek(0)
                        digest = file_digest(copy, "sha256").hexdigest()
                signature = _stat_signature(os.fstat(stream.fileno()))
            if digest != expected[name] or signature != _stat_signature(info):
                raise Refused(_LOCAL_REFUSED)
            versions[str(path)] = (*signature[2:], signature[1], signature[0])
        selected.assert_still_selected()
        return canonical_sha256([selected.identity, expected, versions]), versions


def local_confirmation(source):
    if not source or hosted.is_hosted():
        return None
    try:
        profile = get_database_profile(source["database"])
        return None if profile.parent_key else _local_identity(source)[0]
    except _LOCAL_ERRORS as exc:
        return _CONVERT_FIRST if str(exc) == _CONVERT_FIRST else None


def local_source_binding(ctx: ToolContext, *, write=False, optional=False, view=None):
    from .tools_results import _open_artifact

    identity = ctx.source.get("local_content")
    if identity in (None, _CONVERT_FIRST):
        if optional and (write or not os.path.lexists(ctx.private_dir / _LOCAL_BINDING)):
            return
        raise Refused(identity or _LOCAL_REFUSED)
    if hosted.is_hosted() or not ctx.private_dir:
        raise Refused(_LOCAL_REFUSED)
    expected = canonical_sha256([ctx.session_id, ctx.run_id, identity]).encode()
    if write:
        with AnchoredDirectory.open(ctx.private_dir) as d:
            d.publish_immutable_bytes(_LOCAL_BINDING, expected)
        return
    with _open_artifact(ctx.private_dir, _LOCAL_BINDING) as h:
        if os.name == "posix" and os.fstat(h.fileno()).st_mode != stat.S_IFREG | 0o600:
            raise Refused(_LOCAL_REFUSED)
        if h.read(65) != expected:
            raise Refused(_LOCAL_REFUSED)
    actual, versions = _local_identity(ctx.source, (ctx.workspace, ctx.private_dir), view=view)
    if actual != identity:
        raise Refused(_LOCAL_REFUSED)
    return versions


def local_source_view(ctx: ToolContext, stack: ExitStack) -> Path:
    """Use only bytes captured from the checked descriptors in this call."""
    view = Path(stack.enter_context(TemporaryDirectory(dir=Path(ctx.private_dir))))
    local_source_binding(ctx, view=view)
    info = (view / CONVERSION_MANIFEST).stat()
    key = (str(view / CONVERSION_MANIFEST), info.st_size, info.st_mtime_ns)
    stack.callback(storage_layout._CONVERSION_INDEX.pop, key, None)
    stack.callback(storage_layout._DERIVED_FROM.pop, key, None)
    return view


def _run_build_table(params: BuildTableParams, ctx: ToolContext, *, freeze=None) -> ToolResult | None:
    with ExitStack() as stack:
        return _run_build_table_in_scope(params, ctx, stack, freeze=freeze)


def _run_build_table_in_scope(params, ctx, stack, *, freeze):
    from easyicu.webserver.pi_copilot import demo_planning_authority as demo_choice

    from . import cohort_membership
    from .definition_variants import record_pinned_definitions, stated_definitions

    if demo_choice.PI_CHOICE_BINDING in ctx.source and (
        cause := demo_choice.pi_build_choice_refusal(ctx.source)
    ):
        return ToolResult(
            status="error",
            summary=demo_choice.PI_CHOICE_MESSAGE,
            error_code=demo_choice.PI_CHOICE_ERROR,
            data={"cause": cause},
        )
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", params.name) or identifier_table_name(params.name):
        return ToolResult(
            status="error",
            error_code="pe_invalid_arguments",
            summary="Use a lowercase table name of up to forty-eight characters without identifier tokens.",
        )
    outcomes = params.outcome_columns()
    outcome_keys = {column.key for column in outcomes}
    if not _hf.valid(outcomes, params.concepts, params.landmark_hours):
        return _error("Use all hospital follow-up keys at ICU entry.", "pe_followup")
    hospital = outcome_keys & _hf.KEYS
    allowed = {*_OUTCOMES, _trial_bind.DEATH_TIME}
    if any(key not in allowed and not _renal_outcome(key) for key in outcome_keys - hospital):
        return _error("outcomes must be registered outcome or renal concepts")
    terminal_outcomes = allowed.union(AKI_REFERENCE_VALUES)
    columns = [*params.concepts, *outcomes]
    keys = [column.key for column in columns]
    concepts = [
        col
        for col in params.concepts
        if col.key not in terminal_outcomes | _FIXED_FOLLOWUP
        and not (_is_stay_outcome(col.key) or _renal_outcome(col.key))
    ]
    eligible = {col.key for col in concepts}
    pairs = params.event_time_status
    if any(key == event or {key, event} - eligible for key, event in pairs.items()):
        return _error("Bind distinct non-outcome concepts for event time and status.")
    hours = params.landmark_hours
    if hours is not None and any(
        hours >= endpoint.horizon_days * 24
        and {endpoint.event_concept, endpoint.followup_concept}.intersection(keys)
        for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()
    ):
        return ToolResult(
            status="error",
            error_code="pe_landmark_horizon",
            summary="Choose a later endpoint or set landmark_hours before the outcome horizon.",
        )
    # The population-context record supports a narrower range than outcome landmarks.
    population_context_supported = hours is None or 1 <= hours <= 72
    if not population_context_supported and not outcomes:
        return _error("Use a landmark between 1 and 72 hours.")
    if (params.population.los_min_hours or 0) > (hours or 0):
        return ToolResult(
            status="error",
            error_code="pe_landmark_los",
            summary="Minimum ICU length of stay must be at or before the landmark.",
        )
    outcome_criterion = next(
        (
            criterion.key
            for criterion in params.population.criteria
            if _is_stay_outcome(criterion.key)
        ),
        None,
    )
    if outcome_criterion is not None:
        return ToolResult(
            status="error",
            error_code="pe_criterion_window",
            summary="Stay-level outcomes cannot serve as population criteria.",
            data={"column": outcome_criterion},
        )
    if any(
        criterion.window.end_hours > (hours or 0)
        for criterion in params.population.criteria
    ):
        return ToolResult(
            status="error",
            error_code="pe_criterion_window",
            summary="Eligibility criterion windows must end at or before the cohort index.",
        )
    los_min, los_max = params.population.los_min_hours, params.population.los_max_hours
    if (hours is not None or params.population.criteria) and (
        los_max is not None
        or (los_min is not None and (hours is None or los_min > hours))
    ):
        return _error("Completed ICU LOS cannot determine eligibility at time zero.")
    if hours is not None:
        windowed = [column for column in outcomes if column.window is not None]
        outcome_concept = next(
            (
                col.key
                for col in (*params.concepts, *windowed)
                if _is_stay_outcome(col.key)
            ),
            None,
        )
        if outcome_concept is not None:
            return ToolResult(
                status="error",
                error_code="pe_landmark_window",
                summary="Landmark builds require stay-level outcomes in outcomes without a window.",
                data={"column": outcome_concept},
            )
        if any(
            column.window is not None
            and column.window.end_hours > hours
            and not _trial_bind.onset_source(column.key)
            for column in params.concepts
        ):
            return ToolResult(
                status="error",
                error_code="pe_landmark_window",
                summary=(
                    "Set window.end_hours at or before landmark_hours, or choose a later prespecified landmark."
                ),
            )
        if any(
            hours >= endpoint.horizon_days * 24
            and {endpoint.event_concept, endpoint.followup_concept}.intersection(keys)
            for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()
        ):
            return ToolResult(
                status="error",
                error_code="pe_landmark_horizon",
                summary=(
                    "Choose a later endpoint or set landmark_hours before the outcome horizon."
                ),
            )
    local = False
    try:
        profile = _profile(ctx)
        database = profile.schema_database
        source = Path(ctx.source["path"])
        if ctx.source.get("binding") == "evaluator_snapshot":
            entry = bind_snapshot(
                ctx.source["snapshot_id"],
                database,
                registry=os.environ.get("PI_ENGINE_SNAPSHOT_REGISTRY"),
                baseline_root=os.environ.get("PI_ENGINE_BASELINE_ROOT"),
            )
            if source != Path(entry.path) or ctx.source[
                "registry_entry_sha256"
            ] != canonical_sha256(entry.model_dump()):
                raise ValueError
        elif (demo := verified_public_demo_raw(source)) is not None:
            if demo.database != database:
                raise ValueError
        else:
            source = local_source_view(ctx, stack)
            local = True
    except _LOCAL_ERRORS as exc:
        if str(exc) == _CONVERT_FIRST:
            hint = "Convert to a checksummed EasyICU export first. 请先转换为带校验摘要的 EasyICU 导出。"
            return ToolResult(status="error", summary=hint, error_code=_CONVERT_FIRST)
        summary = "A verified, bound analysis source is required."
        return _error(summary, "pe_source" if hospital else _LOCAL_REFUSED)
    if hospital:
        try:
            run, hf = _hf.authorize(
                ctx.source, database, params.include_patient_key, view=source if local else None
            )
        except _hf.Refused as exc:
            data = {"cause": exc.cause} if exc.cause else {}  # value-free lower code
            return _error(str(exc), str(exc)).model_copy(update={"data": data})
    if any(
        column.key not in hospital
        and registered_definition(column.key) is None
        and not profile.concept(column.key).defined
        and column.key != _trial_bind.DEATH_TIME
        and not _trial_bind.onset_source(column.key)
        for column in columns
    ):
        return _error("All columns must use exact registered concept or outcome keys.")
    if any(
        not registered_definition(item.key) and not profile.concept(item.key).mapped
        for item in params.population.criteria
    ):
        return _error("Every eligibility criterion must name a registered concept.")
    if any(
        structural_outcome_unavailability(column.key, database) for column in columns
    ):
        return _error(
            "A requested outcome is structurally unavailable in the bound database."
        )
    if hours is not None and (
        not profile.icu_los or structural_outcome_unavailability("icu_death", database)
    ):
        return ToolResult(
            status="error",
            error_code="pe_landmark_source",
            summary=(
                "Choose a source with registered ICU length of stay and ICU death timing for landmark eligibility."
            ),
        )

    # Only dictionary leaves with no source or executable derivation are certain
    # to produce the runtime "unmapped" receipt. Defer special and pinned
    # producers, and treatment streams whose absence may be assessable.
    capture_registry = packaged_treatment_capture_registry().registry
    for column in columns:
        key = column.key
        definition = registered_definition(key)
        if (
            column.definition_versions
            or key in COMPOSITE_CONCEPT_OUTPUT_SOURCES
            or key in CONCEPT_OUTPUT_LOAD_SOURCES
            or key in _OUTCOMES
            or _renal_outcome(key)
            or key
            in (
                *api.concepts.VENT_SETTINGS_CONCEPTS,
                *api.concepts.C565_RENAL_HISTORY_CONCEPTS,
            )
            or capture_registry.entry(database.removesuffix("_demo"), key)
            or not definition
            or not callable(getattr(definition, "for_data_source", None))
            or definition.sub_concepts
            or definition.depends_on
            or definition.callback
            or concept_declares_event_status(key, definition)
        ):
            continue
        capability = profile.concept(key)
        if (
            getattr(capability, "defined", False)
            and getattr(capability, "mapped", None) is False
        ):
            try:
                unmapped = not definition.for_data_source(
                    registered_source_config(database)
                )
            except (KeyError, ValueError, TypeError):
                continue
            if unmapped:
                return ToolResult(
                    status="error",
                    error_code="pe_column_unavailable",
                    summary="A requested column could not be built; see data.",
                    data={
                        "column": key,
                        "reason": "The producer could not evaluate the concept.",
                        "availability_reason": "unmapped",
                    },
                )

    relative = Path("tables") / f"{params.name}.parquet"
    absence_semantics = {}
    event_audits, zero_counts, candidates = {}, {}, set()
    definitions = []
    landmark = {}
    try:
        scope = binding_unit() if local else nullcontext()
        with _mute_extraction_logs(), scope:
            id_col = api.get_id_col_for_database(database)
            stays, flow = _select_stays(params.population, database, source)
            review_state = review.active.get()
            if review_state and cohort_membership.ordered_members(stays) is None:
                return cohort_membership.refusal()
            if hospital:
                endpoint = run()
            initial_selection_size = len(stays)
            population = params.population
            disabled = population.exclude_chronic_dialysis is False
            # A standalone legacy staging call uses the table-level mode to request its KDIGO endpoint.
            legacy_staging_outcome = (
                not outcomes
                and len(columns) == 1
                and columns[0].key in AKI_REFERENCE_VALUES
                and "missing_components" in params.model_fields_set
            )
            enabled = not disabled and (
                population.exclude_chronic_dialysis is True
                or legacy_staging_outcome
                or any(map(_renal_outcome, outcome_keys))
            )
            rules = {
                "icu_stays": population.icu_stays,
                "index_stay": population.index_stay,
                "criteria": {
                    f"criterion_{index}": criterion.model_dump(mode="json")
                    for index, criterion in enumerate(population.criteria, start=1)
                },
                "first_stay_order": flow.get("first_icu_stay", {}).get("definition"),
                "adult_threshold_years": _ADULT_YEARS if population.adult else None,
                "age_min_years": population.effective_age_min(),
                "age_max_years": population.age_max,
                "los_min_hours": population.los_min_hours,
                "los_max_hours": population.los_max_hours,
                "bounds": "Age and length-of-stay bounds include their endpoints.",
                "landmark": None
                if hours is None
                else {
                    "hours": hours,
                    "time_origin": "icu_landmark",
                    "entry": "Alive and still in the ICU strictly after the landmark; follow-up restarts at entry.",
                },
            }
            rules["null_reasons"] = {
                key: "No restriction specified."
                for key, value in rules.items()
                if value is None
            }
            if population.index_stay != "all" and rules["first_stay_order"] is None:
                rules["null_reasons"]["first_stay_order"] = (
                    "The source did not declare an ordering key."
                )
            table = pd.DataFrame({id_col: stays})
            if hours is not None:
                try:
                    table, timing = _landmark_cohort(
                        table, flow, database, source, id_col, stays, hours
                    )
                except _ColumnError as exc:
                    exc.detail.setdefault("column", "los_icu")
                    return _landmark_error(exc)
            table = _apply_criteria(
                population.criteria, table, flow, database, source, id_col
            )
            for i, c in enumerate(population.criteria, 1):
                if pre := flow[k := f"criterion_{i}"].pop("_pre_n", None):
                    rules["criteria"][k]["pre_icu_info"] = _pre_icu_info(
                        c, pre, database, ctx
                    )
            stays, screen = _screen_dialysis(
                table[id_col].tolist(), flow, profile, source, id_col, enabled
            )
            table = table.loc[table[id_col].isin(stays)]
            if hospital:
                table = _hf.attach(table, flow, endpoint, id_col)
                stays = table[id_col].tolist()
            screen = dict(screen, reason="disabled by analyst") if disabled else screen
            rules["chronic_dialysis"] = screen
            definitions.append(definition_record("population", rules))
            units = {
                unit.unit
                for unit in getattr(profile, "units", ())
                if unit.column == id_col
            }
            hospital_unit = "hospitalization" in units and "icu_stay" not in units

            terminal_values = {}

            @cache
            def terminal(key):
                return _terminal_series(
                    key,
                    table,
                    database,
                    source,
                    id_col,
                    stays,
                    hospital_unit=hospital_unit,
                    loaded=terminal_values,
                )

            infection_captured = absence_bound = unmasked_los = None
            registry = packaged_treatment_capture_registry().registry
            explicit_missing = "missing_components" in params.model_fields_set
            keys = _output_names(columns)
            for column, name in zip(columns, keys):
                record = applied_pins = None
                owner = {}
                mode = None
                executed = ["window", "tie_break"] if column.window else []
                defaulted: list[str] = []
                clip, clip_record = None, None
                if column.window:
                    clip, clip_record = _terminal_clip(
                        column, outcome=column in outcomes or column.key in terminal_outcomes,
                        hospital_unit=hospital_unit, terminal=terminal,
                    )
                if column.key in AKI_REFERENCE_VALUES:
                    if column.missing_components is None and not explicit_missing:
                        defaulted.append("missing_components")
                    if executed and (
                        column.missing_components is not None or explicit_missing
                    ):
                        executed += ("missingness",)
                    mode = column.missing_components or params.missing_components
                    column = column.model_copy(update={"missing_components": mode})
                    owner = aki_definition(mode, column.key)
                capture = registry.entry(database.removesuffix("_demo"), column.key)
                available = True
                as_recorded = column.absence == "as_recorded"
                assess_window = (window := column.window) is not None and not as_recorded
                failure = {"column": column.key, "_failed_window": window.model_dump(mode="json") if window else None}
                assess_treatment = capture is not None and assess_window
                infection = column.key in {"sep3", "susp_inf"}
                assess_infection = infection and assess_window
                if stays and assess_infection and infection_captured is None:
                    infection_captured = _infection_captured(profile, database, source)
                if infection:
                    owner["sepsis_definition"] = (
                        "Suspicion of infection uses antibiotic followed by culture within 24 h or culture "
                        "followed by antibiotic within 72 h."
                        if suspected_infection_mode(database) == "and"
                        else "Suspicion of infection uses antibiotics with infection diagnosis codes."
                    )
                    if column.key == "sep3":
                        owner["sepsis_definition"] += (
                            " First suspicion only; SOFA increase of at least 2 from the cumulative minimum "
                            "within 48 h before to 24 h after suspicion."
                        )
                if name in table:
                    pass  # Landmark eligibility already materialized this outcome for its risk set.
                elif stays:
                    try:
                        load_options = {} if clip is None else {"clip": clip}
                        if assess_infection and infection_captured:
                            load_options["sofa_inputs"] = tuple(
                                registered_definition("sofa").sub_concepts
                            )
                        if column.key in terminal_values and column.model_copy(
                            update={"los_death": "include"}
                        ) == ConceptColumn(key=column.key):
                            values, record = terminal_values[column.key]
                        else:
                            values, record = _load_column(
                                column, database, source, id_col, stays, **load_options
                            )
                            applied_pins = column.definition_versions
                    except _ColumnError as exc:
                        if exc.detail.get("error_code") == "pe_pre_icu_no_data":
                            raise
                        if "availability_reason" not in exc.detail or not (
                            assess_infection or assess_treatment
                        ):
                            return ToolResult(
                                status="error",
                                error_code="pe_column_unavailable",
                                summary="A requested column could not be built; see data.",
                                data={
                                    **failure,
                                    "reason": str(exc),
                                    **exc.detail,
                                },
                            )
                        available = False
                        table[name] = np.nan
                    else:
                        owner.update(values.attrs.pop("pi_definition", {}))
                        values.rename(columns={column.key: name}, inplace=True)
                        table = table.merge(
                            values, on=id_col, how="left", validate="one_to_one"
                        )
                else:
                    table[name] = pd.Series(dtype="float64")
                if column.key in _LOS_DEATH:
                    if "los_death" in column.model_fields_set:
                        owner["los_death"] = column.los_death
                    if stays and column.los_death == "survivors_only":
                        if column.key == "los_icu":
                            unmasked_los = table.set_index(id_col)[name]
                        survivors = ~terminal(_LOS_DEATH[column.key]).astype("boolean")
                        table[name] = table[name].where(table[id_col].map(survivors).fillna(False))
                semantics = _column_absence(column.key, database, source, record)
                positive_only = semantics == "positive_only_event"
                assess = (
                    assess_infection
                    or assess_treatment
                    or (assess_window and positive_only)
                )
                if column.absence == "assessable_negative" and not (
                    assess_infection
                    or mode not in (None, "coalesced")
                    and column.window
                    or assess
                    and (capture or column.key == "rrt")
                ):
                    return ToolResult(
                        status="error",
                        error_code="pe_column_unavailable",
                        summary="The column has no assessable absence rule for the requested window.",
                        data=failure,
                    )
                if assess:
                    values = table[name]
                    assessed = pd.Series(False, index=values.index)
                    captured = (
                        infection_captured
                        if infection
                        else positive_only
                        and (capture is not None or column.key == "rrt")
                    )
                    sofa_observed = owner.pop("sofa_observed", ())
                    if captured and stays and available and window.start_hours >= 0:
                        if absence_bound is None:
                            los = (
                                terminal("los_icu")
                                if unmasked_los is None
                                else unmasked_los
                            ) * 24
                            status = terminal("icu_death").reindex(los.index)
                            death = pd.to_numeric(
                                terminal(_ICU_DEATH_TIME).reindex(los.index),
                                errors="coerce",
                            )
                            death = death.where(status.eq(True), np.inf)
                            absence_bound = np.minimum(los, death).where(
                                status.notna() & np.isfinite(los)
                            )
                        at_risk = table[id_col].map(absence_bound).ge(window.end_hours)
                        at_risk = at_risk.fillna(False)
                        if infection:
                            at_risk &= table[id_col].isin(sofa_observed)
                        values = values.convert_dtypes()
                        zero = False if pd.api.types.is_bool_dtype(values) else 0
                        table[name] = values.where(values.notna() | ~at_risk, zero)
                        assessed = at_risk
                    if infection:
                        semantics = "positive_only_event"
                    owner["absence_rule"] = (
                        "Antibiotics and cultures captured for the ICU stay unit and at least one observed "
                        "SOFA component; whole window before ICU exit or death."
                        if infection
                        else "Treatment source captured for the ICU stay unit; whole window before ICU exit or death."
                    )
                elif mode and mode != "coalesced" and column.window and not as_recorded:
                    assessed = table[name].notna()
                    owner["absence_rule"] = (
                        "KDIGO criterion assessment at the evaluation time."
                    )
                if "absence_rule" in owner:
                    values = table[name]
                    owner["absence_assessment"] = {
                        "assessable_n": _public_count(int(assessed.sum()), ctx),
                        "assessed_negative_n": _public_count(
                            int(values.eq(0).sum()), ctx
                        ),
                        "unknown_n": _public_count(int(values.isna().sum()), ctx),
                    }
                    owner["absence"] = "assessable_negative"
                else:
                    owner["absence"] = "as_recorded"
                if column.absence is None:
                    defaulted.append("absence")
                if semantics:
                    absence_semantics[name] = semantics
                    absence_semantics[name + "\0"] = owner.get("absence")
                if mode == "available_criteria":
                    owner["criterion_combinations"] = criterion_combinations(
                        owner.pop(
                            "observed",
                            pd.DataFrame(
                                columns=["creatinine", "urine", "rrt"], dtype=bool
                            ),
                        ),
                        stays,
                        lambda n: _public_count(n, ctx),
                    )
                key, values = column.key, table[name]
                first = owner.pop("event_hours", None)
                if population_context_supported and mode and mode != "coalesced":
                    owner["source_support"] = "aki_criteria"
                elif population_context_supported and semantics in {
                    "positive_only_event",
                    "missing_is_unknown",
                }:
                    owner["source_support"] = semantics
                    clock = table[id_col].map(first if first is not None else {})
                    if first is not None:
                        owner["timing"] = "first_positive"
                        start = column.window.start_hours
                        if (
                            positive_only
                            and start <= 0
                            and stays
                            and values.eq(1).fillna(False).all()
                            and clock.eq(hours or 0).fillna(False).all()
                        ):
                            candidates.add(key)
                    event_audits[name] = _event_audit(values, clock, hours or 0, ctx)
                elif population_context_supported and values.dtype.kind in "iuf":
                    source_concept = CONCEPT_OUTPUT_LOAD_SOURCES.get(
                        key, COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(key, key)
                    )
                    if _registered_zero_bound_measurement(source_concept) and (
                        count := int(values.eq(0).sum())
                    ):
                        zero_counts[name] = _public_count(count, ctx)
                window = (
                    {
                        **column.window.model_dump(exclude={"clip"}),
                        "basis": "hours_from_hospital_admission"
                        if hospital_unit
                        else "hours_from_icu_admission",
                        "bounds": "half-open",
                        "clip": clip_record,
                        "builder_terminal_clipping": clip is not None,
                    }
                    if column.window
                    else "stay-level"
                )
                if isinstance(window, dict) and (pre := owner.pop("pre_icu_n", None)):
                    window["pre_icu_info"] = _pre_icu_info(column, pre, database, ctx)
                if name != column.key and isinstance(window, dict):
                    window["concept_key"] = column.key
                definitions.append(definition_record(
                    column.key, rules, window=window, aggregation=column.aggregation or "none",
                    semantics=semantics, owner=owner, availability=record, declare=column.declare, executed=executed, defaulted=defaulted, empty_cohort=not stays,
                ))
                if name != column.key:
                    definitions[-1]["key"] = name
                record_pinned_definitions(definitions[-1], applied_pins)
            if hours is not None:
                try:
                    time_columns = _landmark_followup(
                        table, keys, [column.key for column in outcomes], hours
                    )
                except _ColumnError as exc:
                    return _landmark_error(exc)
                if _ICU_FOLLOWUP in time_columns:
                    keys.append(_ICU_FOLLOWUP)
                table = table[[id_col, *keys]]
                landmark = {"hours": hours, "time_origin": "icu_landmark", "time_columns": time_columns,
                            "icu_death_time_kind": timing}
                rules["landmark"].update(time_columns=time_columns, icu_death_time_kind=timing)
            ids = [] if database.removesuffix("_demo") == "hirid" else [id_col]
            grain = cohort.resolve_cohort_granularity(frame=table, id_columns=ids)
            n_patients = grain.n_patients
            try:
                grouping = group_raw_stays(source, database)
            except (ValueError, OSError):
                if params.include_patient_key:
                    raise
                grouping = None
            if grouping is not None:
                by_stay = grouping.frame.set_index("stay_id")["patient_key"]
                patient_keys = table[id_col].map(by_stay)
                if patient_keys.isna().any():
                    if params.include_patient_key:
                        raise ValueError("Incomplete verified patient grouping.")
                else:
                    n_patients = int(patient_keys.nunique())
                    if params.include_patient_key:
                        table["patient_key"] = patient_keys
            grouping = grouping if params.include_patient_key else None
            record_identity = grouping is not None or grain.patient_identity_available
            identity = {
                "analysis_unit": grain.analysis_unit,
                "patient_identity_available": n_patients is not None,
            }
            exact_identity = vars(grain) | {
                **identity,
                "n_patients": n_patients,
                "patient_grouping_source": "patient_key" if grouping else None,
                "patient_grouping": grouping.receipt if grouping else None,
            }
            event = (
                _binding_event(ctx, params, relative.as_posix(), candidates)
                if population_context_supported
                else None
            )
            non_missing = {key: int(table[key].count()) for key in keys}
            clock_consistency = endpoint_clock_consistency(table, hours or 0)
            audit = {}
            if ctx.private_dir:
                audit = _observation_audit(table, concepts, absence_semantics, pairs)
            report_flow = {"source_icu_stays": {"n": initial_selection_size}, **flow}
            exact, public = _reporting_flow(report_flow, rules, ctx)
            if local and (hospital or review_state):
                try:
                    local_source_binding(ctx)
                except _LOCAL_ERRORS:
                    if review_state and review_state[1]:
                        return cohort_membership.refusal()
                    raise
            if review_state:
                records = [*definitions, *(definition_record(c.key, None) for c in population.criteria)]
                versions = sorted({r["definition_id"] for r in records[1:] if r.get("definition_id")})
                flow_keys = ("step", "n_before", "n_excluded", "n_remaining")
                display = {"definition": ["population@1", *versions],
                           "eligibility": rules,
                           "flow": {"columns": list(flow_keys), "rows": [[row[k] for k in flow_keys] for row in exact]}}
                tool, args = freeze or ("pe_data_build_table", params.model_dump(mode="json", exclude_unset=True))
                selector = population.model_dump(
                    mode="json", exclude={"icu_stays", "index_stay", "exclude_chronic_dialysis"}
                )
                membership = cohort_membership.proof(
                    relative.as_posix(),
                    [selector, population.index_stay, hours, enabled, bool(hospital)],
                    table[id_col].tolist(),
                )
                gate = review.offer(ctx, "cohort", tool, args, display, display, membership=membership)
                if gate is not None or freeze is not None:
                    return gate
            public.extend(
                {"step": "absence:" + row["key"], **row["absence_assessment"]}
                for row in definitions
                if "absence_assessment" in row
            )
            with _stage_table(
                table,
                ctx.workspace / relative,
                landmark_hours=hours,
                absence_semantics=absence_semantics,
                hf=hf if hospital else None,
            ) as generation:
                stamp = f"{ctx.config.min_cell}/{generation.st_ino:x}-{generation.st_mtime_ns:x}"
                flow_path = write_cohort_flow(
                    ctx.workspace,
                    params.name,
                    public,
                    {
                        "cohort_flow": exact,
                        "n_rows": len(table),
                        "non_missing": non_missing,
                        **audit,
                        **(
                            {
                                "population_context_generation": stamp,
                                "population_context_audit": event_audits,
                                "registered_exact_zero_counts": zero_counts,
                            }
                            if population_context_supported
                            else {}
                        ),
                        **(exact_identity if record_identity else {}),
                    },
                    private_dir=ctx.private_dir,
                )
    except _ColumnError as exc:
        code = exc.detail.pop("error_code", "pe_population_unavailable")
        return ToolResult(
            status="error", error_code=code, summary=str(exc), data=exc.detail
        )
    except Exception as exc:
        # Library exceptions may embed private identifiers, paths or row counts: report the class only.
        return ToolResult(status="error", error_code="pe_table_failed",
                          summary="The cohort or a requested column could not be materialized.",
                          data={"error_class": exception_label(exc), "cause": _masked_cause(exc)})

    for key in keys:
        absence_semantics.pop(key + "\0", None)
    from .advisories import study_advisories as advise
    from .discovery_safeguards import latest_protocol

    advisories = advise(params, ctx, len(table), non_missing, absence_semantics)
    question = getattr(latest_protocol(ctx), "question", None)
    if isinstance(question, str):
        advisories.update(stated_definitions(question, database))
    patient_n = _public_count(n_patients, ctx) if n_patients is not None else None
    result = ToolResult(
        status="ok",
        summary="Private ICU-stay analysis table written. Counts are rounded or suppressed.",
        files=[relative.as_posix(), flow_path],
        data={
            "path": relative.as_posix(),
            "absence_semantics": absence_semantics,
            "definitions": definitions,
            "observation_semantics_audit": event_audits,
            "registered_exact_zero_counts": zero_counts,
            **({"advisories": advisories} if advisories else {}),
            **({"landmark": landmark} if landmark else {}),
            "n_rows": _public_count(len(table), ctx),
            **identity,
            "n_patients": NO_PATIENT_COUNT if patient_n is None else patient_n,
            "columns": {
                key: {
                    "dtype": str(table[key].dtype),
                    "non_missing": _public_count(non_missing[key], ctx),
                    **({"clock_consistent": clock_consistency[key]}
                       if key in clock_consistency else {}),
                    **({"is_binary": True}
                       if _trial_bind.DEATH_TIME in keys and _trial_bind.binary_domain(table[key])
                       else {}),
                }
                for key in keys
            },
            "cohort_flow": {
                step: {
                    field: _public_count(count, ctx)
                    for field, count in counts.items()
                    if field != "definition"
                }
                for step, counts in flow.items()
            },
        },
    )
    database = ctx.source["database"]
    if population_context_supported:
        result.data.update(
            builder_context_fields(database, params, result.data, stamp, event)
        )
    else:
        result.data.pop("observation_semantics_audit", None)
        result.data.pop("registered_exact_zero_counts", None)
    return result


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("pe_data_sources", "data", "Bound source and packaged databases.", SourcesParams, _sources),
    ToolSpec("pe_concepts_search", "concepts", "Find registered concepts, scores and variants by text.", SearchParams, _search),
    ToolSpec("pe_concepts_get", "concepts", "Read an exact registered concept variant and its source mappings.", GetParams, _get),
    ToolSpec("pe_data_outcomes", "data", "List registered outcome definitions and database availability.", EmptyParams, _outcomes),
    ToolSpec(
        "pe_data_build_table", "data",
        "ICU-stay Parquet. Timed AKI needs windows. AKI-only missing_components: coalesced (legacy). "
        "Dialysis flag overrides AKI default.",
        BuildTableParams, _build_table, mutating=True,
    ),
)
