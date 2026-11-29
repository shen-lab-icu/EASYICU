"""Cross-database EasyICU standardized extraction availability.

This module is intentionally built around EasyICU's standardized extraction
surface, not SQL-level access. It answers:
"Can this EasyICU concept be derived for this database, and if not, which
concept dependency blocks or degrades it?"

The implementation reads EasyICU's packaged concept dictionary and data-source
registry. Recursive and callback-derived concepts are resolved through their
declared dependencies so external agents can reason over the cross-database
standardization layer before calling ``easyicu.load_concepts``, without seeing
database-specific item ids or tables. Outputs of code loaders, which the
dictionary lacks, are resolved through ``easyicu.concept_output_sources``.
"""

from __future__ import annotations

from collections.abc import Callable
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from easyicu.outcome_availability import (
    ICU_DEATH,
    OUTCOME_CONCEPT_SUPPORTED_DATABASES,
    OutcomeConceptUnavailability,
    stated_mortality_settings,
    structural_outcome_unavailability,
)

if TYPE_CHECKING:
    from .schema import ConceptDescriptor

PUBLIC_DATABASES = (
    "mimic",
    "miiv",
    "eicu",
    "aumc",
    "hirid",
    "sic",
    "nwicu",
    "zhejiang_eicu",
    "jinhua",
    "zigong",
)

_OUTCOME_BLIND_FORBIDDEN_FIELDS = (
    "outcome_rate",
    "stratified_outcome",
    "effect_estimate",
    "p_value",
    "odds_ratio",
    "hazard_ratio",
    "risk_difference",
)

_DATABASE_ALIASES = {
    "miii": "mimic",
    "mimiciii": "mimic",
    "mimic-iii": "mimic",
    "mimic3": "mimic",
    "mimiciv": "miiv",
    "mimic-iv": "miiv",
    "miv": "miiv",
    "sicdb": "sic",
    "northwestern-icu": "nwicu",
    "nwicu-northwestern-icu": "nwicu",
    "zhejiang-eicu": "zhejiang_eicu",
    "omix005817": "zhejiang_eicu",
    "cmaise-jinhua": "jinhua",
    "omix007493": "jinhua",
    "zigong-icu-infection": "zigong",
}

_CONCEPT_ALIASES = {
    "creatinine": "crea",
    "creat": "crea",
    "lactate": "lact",
    "urine_output": "urine",
    "uo": "urine",
    "aki": "kdigo_aki",
    "kdigo": "kdigo_aki",
    "kdigo_stage": "kdigo_aki",
    "aki_stage": "kdigo_aki",
    "sofa-2": "sofa2",
    "mortality": "death",
    "hospital_mortality": "death",
    # ICU mortality is native ICU death, never the dictionary's hospital death.
    "icu_mortality": "icu_death",
}

# Sparse, full-cohort event indicators where an exported wide-table NaN can
# mean "event absent" rather than "not observed". This is intentionally narrower
# than generic binary-determinable concepts: screened/assessed concepts must not
# default missing values to false.
_DEFAULT_EVENT_DEFAULT_FALSE_CONCEPTS = frozenset(
    {
        "aki",
        "kdigo_aki",
        "rrt",
        "mech_vent",
        "death",
        "vaso_ind",
        "circ_event",
        "circ_failure",
        "sep3",
    }
)


class ConceptDatabaseAvailability(BaseModel):
    """Availability of one EasyICU concept on one database."""

    model_config = ConfigDict(extra="forbid")

    concept: str
    requested_concept: str
    database: str
    status: str = Field(description="full, degraded, or blocked")
    available: bool = False
    direct_source: bool = False
    reason: Optional[str] = None
    runtime_reason: Optional[str] = None
    source_missing_tables: List[str] = Field(default_factory=list)
    structural_unavailable: bool = False
    available_dependencies: List[str] = Field(default_factory=list)
    degraded_dependencies: List[str] = Field(default_factory=list)
    missing_dependencies: List[str] = Field(default_factory=list)


def concept_database_availability_from_load_record(
    record: Any,
    *,
    requested_concept: Optional[str] = None,
) -> ConceptDatabaseAvailability:
    """Map a runtime load availability record onto the RA availability model."""

    reason = str(record.reason)
    prohibition = structural_outcome_unavailability(
        normalize_concept_name(str(record.concept)),
        normalize_database_name(str(record.database)),
    )
    status = "blocked" if prohibition else str(record.status)
    structural = prohibition is not None or reason in {"unmapped", "source_unavailable"}
    return ConceptDatabaseAvailability(
        concept=str(record.concept),
        requested_concept=str(requested_concept or record.concept),
        database=str(record.database),
        status=status,
        available=status != "blocked",
        direct_source=prohibition is None and reason in {"mapped_present", "data_missing"},
        reason=prohibition.reason_code if prohibition else reason,
        runtime_reason=reason,
        source_missing_tables=list(getattr(record, "missing_tables", ()) or ()),
        structural_unavailable=structural,
    )


class RealDataConceptFeasibility(BaseModel):
    """Outcome-blind real-data availability summary for one concept.

    This model is deliberately limited to denominator and missingness signals.
    It never carries outcome rates, stratum outcomes, p-values, or effect
    estimates; those belong to a registered analysis after a human gate.
    """

    model_config = ConfigDict(extra="forbid")

    concept: str
    database: str
    analytic_unit: Literal["stay", "patient"] = "stay"
    denominator_n: int = Field(ge=0)
    n_present: int = Field(ge=0)
    fraction_missing: float = Field(ge=0.0, le=1.0)
    n_joint_complete: int = Field(ge=0)
    joint_fraction_complete: float = Field(ge=0.0, le=1.0)
    missingness_applicable: bool = True
    structural_unavailable: bool = False
    availability_status: Optional[str] = None
    availability_reason: Optional[str] = None
    source_missing_tables: List[str] = Field(default_factory=list)
    structural_unavailable_concepts: List[str] = Field(default_factory=list)
    joint_denominator_concepts: List[str] = Field(default_factory=list)
    note: Optional[str] = None
    time_window_requested: Optional[str] = None
    aggregation_requested: Optional[str] = None
    cohort_filter_summary: str = "none"
    missingness_severity: Literal["low", "medium", "high"]
    value_contrast_fraction: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    non_outcome_blind_fields_checked: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _counts_do_not_exceed_denominator(self) -> "RealDataConceptFeasibility":
        if self.n_present > self.denominator_n:
            raise ValueError("n_present cannot exceed denominator_n")
        if self.n_joint_complete > self.denominator_n:
            raise ValueError("n_joint_complete cannot exceed denominator_n")
        return self

    @model_validator(mode="after")
    def _record_outcome_blind_guard_fields(self) -> "RealDataConceptFeasibility":
        checked = list(
            dict.fromkeys(
                [
                    *self.non_outcome_blind_fields_checked,
                    *_OUTCOME_BLIND_FORBIDDEN_FIELDS,
                ]
            )
        )
        self.non_outcome_blind_fields_checked = checked
        return self


def normalize_database_name(database: str) -> str:
    key = (database or "").strip().lower().replace("_", "-")
    demo = key.endswith("-demo")
    base = key.removesuffix("-demo") if demo else key
    canonical = _DATABASE_ALIASES.get(base, base)
    return canonical + ("_demo" if demo else "")


def normalize_concept_name(concept: str) -> str:
    key = (concept or "").strip().lower().replace(" ", "_")
    return _CONCEPT_ALIASES.get(key, key)


def _mortality_setting(value: str) -> tuple[str, ...]:
    return stated_mortality_settings(re.sub(r"_+", " ", str(value or "")))


def concept_changes_mortality_setting(term: str, concept: str) -> bool:
    """Whether reading ``term`` as ``concept`` changes where death is counted.

    ICU mortality and hospital mortality are different endpoints.  A term naming
    ICU death is answered only by a concept naming it -- never the dictionary's
    hospital ``death``, whose id names no setting -- and a term naming hospital
    death is never answered by ICU death.  A term naming no setting changes none.
    """
    stated = _mortality_setting(term) or _mortality_setting(normalize_concept_name(term))
    if not stated:
        return False
    named = _mortality_setting(concept)
    return set(named) != set(stated) if named else ICU_DEATH in stated


def variable_source_unavailability(
    variable: ConceptDescriptor,
    database: str,
) -> tuple[OutcomeConceptUnavailability, ...]:
    """Project known source prohibitions, never infer them from observed values.

    Unknown local concepts are outside the extraction registry's authority.
    Renaming or deriving a column does not erase its declared source lineage.
    ``source_databases`` lists possible mappings, not the actual study source.
    """

    sources = dict.fromkeys(
        normalize_concept_name(value)
        for value in (
            variable.source_concept or variable.name,
            *variable.derived_from_concepts,
        )
        if value
    )
    return tuple(
        receipt for concept in sources
        if (receipt := structural_outcome_unavailability(
            concept, normalize_database_name(database),
        )) is not None
    )


class ConceptSourceUnavailableError(ValueError):
    """A physical input whose clinical source is explicitly unsupported."""

    def __init__(
        self, column: str, receipts: tuple[OutcomeConceptUnavailability, ...],
    ) -> None:
        self.column = column
        self.receipts = receipts
        reasons = "; ".join(
            f"{item.reason_code}: {item.concept_id} on {item.database}"
            for item in receipts
        )
        super().__init__(
            f"Input {column!r} is structurally unavailable ({reasons}). "
            "Physical presence and nonmissing values do not establish a valid "
            "clinical source. Omit optional unsupported inputs from a fresh "
            "plan; a required endpoint or exposure needs source-owner support, "
            "not an automatic substitute."
        )


def require_supported_variable_source(
    variable: ConceptDescriptor, database: str,
) -> None:
    """Shared fail-closed boundary for planning and executable raw inputs."""

    receipts = variable_source_unavailability(variable, database)
    if receipts:
        raise ConceptSourceUnavailableError(variable.name, receipts)


def default_public_databases() -> List[str]:
    return list(PUBLIC_DATABASES)


@lru_cache(maxsize=1024)
def concept_records_one_value_per_stay(concept: str) -> bool:
    """Whether the concept owner declares one value per stay, with no record time.

    A stay-level concept (age, sex, admission type) has no first recorded time,
    so materialization emits no timing companion for it.  A concept the
    dictionary does not know is outside its authority and is not declared.
    """

    from easyicu.resources import load_dictionary

    definition = load_dictionary(include_sofa2=True, source_name="sic").get(normalize_concept_name(concept))
    return getattr(definition, "target", None) == "id_tbl"


@lru_cache(maxsize=1024)
def stay_level_concept_category(concept: str) -> Optional[str]:
    """The owner's category for a concept with one value per stay, else None.

    The dictionary files each stay-level concept under a category:
    ``demographics`` describes the admission itself (age, sex, admission
    type); ``outcome`` (a length of stay) and ``severity`` (a score over the
    first ICU day) are not fixed at admission.  A stay-level concept without
    a category gives ``""``.  A time-indexed concept, or one the dictionary
    does not know, gives None.
    """

    from easyicu.resources import load_dictionary

    definition = load_dictionary(include_sofa2=True, source_name="sic").get(normalize_concept_name(concept))
    if getattr(definition, "target", None) != "id_tbl":
        return None
    return str(getattr(definition, "category", None) or "").strip().casefold()


def cross_database_concept_availability(
    *,
    concepts: Sequence[str],
    databases: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return concept-level availability for concepts x databases.

    The returned structure is JSON-serialisable and stable for MCP clients:

    ``{requested_concept: {database: ConceptDatabaseAvailability.dict()}}``.
    """

    dbs = _normalise_database_list(databases)
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for requested in concepts:
        canonical = normalize_concept_name(requested)
        per_db: Dict[str, Dict[str, Any]] = {}
        for db in dbs:
            cell = explain_concept_availability(
                concept=canonical,
                database=db.removesuffix("_demo"),
                requested_concept=requested,
            )
            per_db[db] = cell.model_dump(mode="json")
        out[str(requested)] = per_db
    return out


def explain_concept_availability(
    *,
    concept: str,
    database: str,
    requested_concept: Optional[str] = None,
) -> ConceptDatabaseAvailability:
    db = normalize_database_name(database)
    requested = requested_concept or concept
    canonical = normalize_concept_name(concept)
    schema = "miiv" if db == "miiv_demo" else db
    cell = _explain_concept_availability_cached(canonical, schema, str(requested))
    return cell.model_copy(update={"database": db}) if schema != db else cell


def hypothesis_cross_database_feasibility(
    *,
    concepts: Sequence[str],
    databases: Sequence[str],
) -> Dict[str, Any]:
    """Summarise concept availability into hypothesis-level DB feasibility."""

    dbs = _normalise_database_list(databases)
    deps = _unique(normalize_concept_name(c) for c in concepts if c)
    availability = cross_database_concept_availability(
        concepts=deps,
        databases=dbs,
    )
    feasibility: Dict[str, str] = {}
    degraded_reason: Dict[str, str] = {}
    for db in dbs:
        cells = [
            availability[concept][db] for concept in deps if concept in availability
        ]
        if not cells:
            feasibility[db] = "blocked"
            degraded_reason[db] = "No concept dependencies were available to assess."
            continue
        statuses = [str(cell.get("status")) for cell in cells]
        if all(status == "full" for status in statuses):
            feasibility[db] = "full"
            continue
        if any(status == "blocked" for status in statuses):
            feasibility[db] = "blocked"
        else:
            feasibility[db] = "degraded"
        degraded_reason[db] = "; ".join(
            _reason_for_cell(cell)
            for cell in cells
            if str(cell.get("status")) != "full"
        )
    return {
        "concept_dependencies": deps,
        "cross_database_feasibility": feasibility,
        "degraded_reason": degraded_reason,
        "availability": availability,
    }


def real_data_concept_feasibility(
    concepts: Sequence[str],
    database: str,
    data_path: str | Path | Callable[[Sequence[str]], tuple[Any, Mapping[str, str]]],
    *,
    cohort: Optional[Mapping[str, Any]] = None,
    time_window: Optional[str] = None,
    aggregation: Optional[str] = None,
    analytic_unit: Literal["stay", "patient"] = "stay",
    event_default_false_concepts: Optional[Iterable[str]] = None,
    contrast_concepts: Optional[Iterable[str]] = None,
) -> Dict[str, RealDataConceptFeasibility]:
    """Return outcome-blind data-layer feasibility for EasyICU concepts.

    The dictionary layer is checked first. Concepts that are blocked by the
    EasyICU concept dictionary short-circuit without reading ``data_path``.
    When at least one concept is dictionary-feasible, ``data_path`` is treated
    as a single exported wide cohort table, not as a raw database directory or
    a sharded ricu-style concept store. The table is inspected for denominator
    counts, per-concept non-missing counts, and joint completeness across the
    requested concept set. ``time_window`` and ``aggregation`` are recorded as
    requested metadata for downstream triage; S1 does not enforce temporal
    filtering or aggregation rules.

    A frame reader receives the usable concept keys and returns a frame and its absence tags.

    ``event_default_false_concepts`` identifies sparse event/logical concepts
    whose present column covers the full cohort even when event-negative rows
    are encoded as ``NaN``. Measurement concepts keep the default ``NaN`` means
    missing semantics.

    ``contrast_concepts`` opts specific concepts into the exposure-side
    answerability signal ``value_contrast_fraction`` (1 - modal share over
    non-missing analytic units). This stays outcome-blind: callers must pass
    ONLY predictor/exposure concepts, never the outcome, because a binary
    outcome's modal share equals its event rate (a forbidden outcome field).
    """

    db = normalize_database_name(database)
    unit = _normalise_analytic_unit(analytic_unit)
    requested = [str(c) for c in concepts if str(c or "").strip()]
    event_default_false = _normalise_event_default_false_concepts(
        event_default_false_concepts
    )
    contrast_set = {
        normalize_concept_name(str(c))
        for c in (contrast_concepts or ())
        if str(c or "").strip()
    }
    cells = {
        concept: explain_concept_availability(
            concept=normalize_concept_name(concept),
            database=db,
            requested_concept=concept,
        )
        for concept in requested
    }
    if not cells:
        return {}

    structural_concepts = {
        concept
        for concept, cell in cells.items()
        if _cell_is_structural_unavailable(cell)
    }
    data_concepts = [
        concept for concept in requested if concept not in structural_concepts
    ]

    needs_data = bool(data_concepts)
    if not needs_data:
        return {
            concept: _blocked_real_data_feasibility(
                concept=concept,
                database=db,
                analytic_unit=unit,
                reason=_reason_for_cell(cells[concept].model_dump(mode="json")),
                time_window=time_window,
                aggregation=aggregation,
                availability_cell=cells[concept],
            )
            for concept in requested
        }

    if callable(data_path):
        frame, tags = data_path(data_concepts)
        unknown = {
            normalize_concept_name(key.removesuffix("\0"))
            for key, semantics in tags.items()
            if (key.endswith("\0") and semantics == "assessable_negative")
            or (not key.endswith("\0") and semantics != "positive_only_event")
        }
        event_default_false.difference_update(
            key
            for key in tuple(event_default_false)
            if normalize_concept_name(key) in unknown
        )
    else:
        frame = _read_prepared_frame(data_path)
    non_structural_blocked = [
        concept for concept in data_concepts if cells[concept].status == "blocked"
    ]
    if non_structural_blocked:
        joint = _zero_joint_from_frame(
            frame,
            analytic_unit=unit,
            cohort=cohort,
        )
    else:
        joint = _probe_joint_from_frame(
            frame,
            concepts=data_concepts,
            analytic_unit=unit,
            cohort=cohort,
            event_default_false_concepts=event_default_false,
        )

    out: Dict[str, RealDataConceptFeasibility] = {}
    structural_note = _structural_unavailable_note(structural_concepts)
    joint_denominator_concepts = [
        normalize_concept_name(concept) for concept in data_concepts
    ]
    for concept in requested:
        cell = cells[concept]
        if _cell_is_structural_unavailable(cell):
            out[concept] = _blocked_real_data_feasibility(
                concept=concept,
                database=db,
                analytic_unit=unit,
                reason=_reason_for_cell(cell.model_dump(mode="json")),
                time_window=time_window,
                aggregation=aggregation,
                availability_cell=cell,
            )
            continue
        single = _probe_single_concept_from_frame(
            frame,
            concept=concept,
            analytic_unit=unit,
            cohort=cohort,
            event_default_false_concepts=event_default_false,
            compute_contrast=normalize_concept_name(concept) in contrast_set,
        )
        note = _join_notes(
            structural_note,
            _column_resolution_note(
                cell=cell,
                concept=concept,
                single=single,
            ),
        )
        out[concept] = RealDataConceptFeasibility(
            concept=normalize_concept_name(concept),
            database=db,
            analytic_unit=unit,
            denominator_n=single["denominator_n"],
            n_present=single["n_present"],
            fraction_missing=single["fraction_missing"],
            n_joint_complete=joint["n_joint_complete"],
            joint_fraction_complete=joint["joint_fraction_complete"],
            missingness_applicable=single["concept"] not in event_default_false,
            structural_unavailable=False,
            availability_status=cell.status,
            availability_reason=cell.reason,
            source_missing_tables=list(cell.source_missing_tables),
            structural_unavailable_concepts=sorted(
                normalize_concept_name(concept) for concept in structural_concepts
            ),
            joint_denominator_concepts=joint_denominator_concepts,
            note=note,
            time_window_requested=str(time_window) if time_window is not None else None,
            aggregation_requested=str(aggregation) if aggregation is not None else None,
            cohort_filter_summary=single["cohort_filter_summary"],
            missingness_severity=_missingness_severity(single["fraction_missing"]),
            value_contrast_fraction=single.get("value_contrast_fraction"),
        )
    return out


_AVAILABILITY_SOURCES: ContextVar[dict | None] = ContextVar(
    "easyicu_availability_sources", default=None,
)


@contextmanager
def availability_source_snapshot(database: str):
    """Reuse packaged metadata during one capability-menu projection.

    Dependency recursion reads the same dictionary and registry. The snapshot
    is local to this call context and is released even if projection fails;
    it never caches patient data or changes the existing availability rules.
    """
    from easyicu.resources import load_data_sources, load_dictionary

    db = normalize_database_name(database)
    sources = dict(_AVAILABILITY_SOURCES.get() or {})
    if db not in sources:
        sources[db] = (
            load_dictionary(include_sofa2=True, source_name=db), load_data_sources(),
        )
    token = _AVAILABILITY_SOURCES.set(sources)
    try:
        yield
    finally:
        _AVAILABILITY_SOURCES.reset(token)


@lru_cache(maxsize=4096)
def _explain_concept_availability_cached(
    concept: str,
    database: str,
    requested_concept: str,
) -> ConceptDatabaseAvailability:
    from easyicu.resources import load_data_sources, load_dictionary

    db = normalize_database_name(database)
    canonical = normalize_concept_name(concept)
    if canonical in OUTCOME_CONCEPT_SUPPORTED_DATABASES:
        unavailable = structural_outcome_unavailability(canonical, db)
        return ConceptDatabaseAvailability(
            concept=canonical,
            requested_concept=requested_concept,
            database=db,
            status="blocked" if unavailable else "full",
            available=unavailable is None,
            direct_source=False,
            reason=(unavailable.reason_code if unavailable else "derived_outcome_supported"),
            structural_unavailable=unavailable is not None,
        )
    sources = _AVAILABILITY_SOURCES.get() or {}
    if db in sources:
        dictionary, registry = sources[db]
    else:
        dictionary = load_dictionary(include_sofa2=True, source_name=db)
        registry = load_data_sources()
    definition = dictionary.get(canonical)
    if definition is None:
        composite = _composite_output_availability(
            canonical, db, requested_concept, dictionary
        )
        if composite is not None:
            return composite
        return ConceptDatabaseAvailability(
            concept=canonical,
            requested_concept=requested_concept,
            database=db,
            status="blocked",
            available=False,
            reason="concept_not_found",
        )

    try:
        config = registry.get(db)
    except KeyError:
        config = None

    direct_source = False
    if config is not None:
        try:
            direct_source = bool(definition.for_data_source(config))
        except Exception:
            direct_source = False
    else:
        direct_source = db in getattr(definition, "sources", {})

    if direct_source:
        return ConceptDatabaseAvailability(
            concept=canonical,
            requested_concept=requested_concept,
            database=db,
            status="full",
            available=True,
            direct_source=True,
            reason="direct_source_available",
        )

    dependencies = _concept_dependencies(definition)
    from easyicu.concept_output_sources import recipe_measurement_concepts, required_recipe_concepts

    required = required_recipe_concepts(definition.callback, db)
    measurements = recipe_measurement_concepts(definition.callback)
    dependencies = _unique([*dependencies, *required])
    if not dependencies:
        return ConceptDatabaseAvailability(
            concept=canonical,
            requested_concept=requested_concept,
            database=db,
            status="blocked",
            available=False,
            reason="no_direct_source_or_dependencies",
        )

    dep_cells = [
        _explain_dependency(dep, db)
        for dep in dependencies
        if normalize_concept_name(dep) != canonical
    ]
    if not dep_cells:
        return ConceptDatabaseAvailability(
            concept=canonical,
            requested_concept=requested_concept,
            database=db,
            status="blocked",
            available=False,
            reason="recursive_dependency_cycle_or_empty_dependency_set",
        )

    available_dependencies = [
        cell.concept for cell in dep_cells if cell.status == "full"
    ]
    degraded_dependencies = [
        cell.concept for cell in dep_cells if cell.status == "degraded"
    ]
    missing_dependencies = [
        cell.concept for cell in dep_cells if cell.status == "blocked"
    ]
    blocked_required = [cell for cell in dep_cells if cell.concept in required and cell.status == "blocked"]
    # Name both the intermediate recipe and the actual unavailable input.
    missing_dependencies = _unique([*missing_dependencies, *(dep for cell in blocked_required
                                                             for dep in cell.missing_dependencies)])
    # A recipe whose every measurement input is blocked yields no value even
    # when a modifier input is mapped.
    measurement_cells = [cell for cell in dep_cells if cell.concept in measurements]
    no_measurement = bool(measurement_cells) and all(cell.status == "blocked" for cell in measurement_cells)
    if blocked_required or no_measurement:
        status = "blocked"
        reason = "required_dependency_blocked"
    elif not missing_dependencies and not degraded_dependencies:
        status = "full"
        reason = "all_dependencies_available"
    elif available_dependencies or degraded_dependencies:
        status = "degraded"
        reason = "partial_dependency_availability"
    else:
        status = "blocked"
        reason = "all_dependencies_blocked"

    return ConceptDatabaseAvailability(
        concept=canonical,
        requested_concept=requested_concept,
        database=db,
        status=status,
        available=status != "blocked",
        direct_source=False,
        reason=reason,
        structural_unavailable=any(
            _cell_is_structural_unavailable(cell)
            for cell in [*blocked_required, *(measurement_cells if no_measurement else [])]
        ),
        available_dependencies=available_dependencies,
        degraded_dependencies=degraded_dependencies,
        missing_dependencies=missing_dependencies,
    )


def _explain_dependency(dep: str, database: str) -> ConceptDatabaseAvailability:
    canonical = normalize_concept_name(dep)
    return _explain_concept_availability_cached(canonical, database, dep)


def _composite_output_availability(
    concept: str,
    database: str,
    requested_concept: str,
    dictionary: Any,
) -> Optional[ConceptDatabaseAvailability]:
    """Availability of an output a declared loader emits; None if none does.

    The dictionary has no entry for such an output.  An executable alias, or an
    output of a dictionary concept, is available exactly where its source is.
    An output of a provenance pseudo-loader follows that loader's declaration:
    the databases without its source table, then its required and optional
    inputs.
    """

    from easyicu.concept_output_sources import (
        COMPOSITE_CONCEPT_OUTPUT_SOURCES,
        COMPOSITE_LOADER_SUPPORT,
        CONCEPT_OUTPUT_LOAD_SOURCES,
    )

    source = CONCEPT_OUTPUT_LOAD_SOURCES.get(
        concept
    ) or COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(concept)
    if source is None:
        return None
    if dictionary.get(source) is not None:
        return _explain_dependency(source, database).model_copy(
            update={"concept": concept, "requested_concept": requested_concept}
        )
    support = COMPOSITE_LOADER_SUPPORT.get(source)
    if support is None:
        return None
    if database.removesuffix("_demo") in support.no_source_databases:
        return ConceptDatabaseAvailability(
            concept=concept,
            requested_concept=requested_concept,
            database=database,
            status="blocked",
            available=False,
            reason=support.reason_unavailable(database.removesuffix("_demo")),
            structural_unavailable=True,
        )
    required = [_explain_dependency(dep, database) for dep in support.required_concepts]
    optional = [_explain_dependency(dep, database) for dep in support.optional_concepts]
    cells = [*required, *optional]
    blocked_required = [cell for cell in required if cell.status == "blocked"]
    missing = [cell.concept for cell in cells if cell.status == "blocked"]
    degraded = [cell.concept for cell in cells if cell.status == "degraded"]
    if blocked_required:
        status, reason = "blocked", "required_dependency_blocked"
    elif missing or degraded:
        status, reason = "degraded", "partial_dependency_availability"
    elif cells:
        status, reason = "full", "all_dependencies_available"
    else:
        status, reason = "full", "loader_source_available"
    return ConceptDatabaseAvailability(
        concept=concept,
        requested_concept=requested_concept,
        database=database,
        status=status,
        available=status != "blocked",
        direct_source=False,
        reason=reason,
        structural_unavailable=any(
            _cell_is_structural_unavailable(cell) for cell in blocked_required
        ),
        available_dependencies=[cell.concept for cell in cells if cell.status == "full"],
        degraded_dependencies=degraded,
        missing_dependencies=missing,
    )


def _concept_dependencies(definition: Any) -> List[str]:
    deps: List[str] = []
    for attr in ("sub_concepts", "depends_on"):
        values = getattr(definition, attr, None) or []
        if isinstance(values, str):
            deps.append(values)
        elif isinstance(values, Iterable):
            deps.extend(str(v) for v in values)
    return _unique(deps)


def _normalise_database_list(databases: Optional[Sequence[str]]) -> List[str]:
    if not databases:
        return default_public_databases()
    return _unique(normalize_database_name(db) for db in databases if db)


def _unique(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        key = str(item)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _reason_for_cell(cell: Mapping[str, Any]) -> str:
    concept = str(cell.get("concept") or cell.get("requested_concept") or "concept")
    status = str(cell.get("status") or "unknown")
    missing = cell.get("missing_dependencies") or []
    degraded = cell.get("degraded_dependencies") or []
    reason = str(cell.get("reason") or "")
    parts = [f"{concept}={status}"]
    if missing:
        parts.append("missing=" + ",".join(map(str, missing[:6])))
    if degraded:
        parts.append("degraded=" + ",".join(map(str, degraded[:6])))
    if reason and reason not in {
        "direct_source_available",
        "all_dependencies_available",
    }:
        parts.append(reason)
    return " ".join(parts)


def _cell_is_structural_unavailable(cell: ConceptDatabaseAvailability) -> bool:
    if cell.structural_unavailable:
        return True
    if cell.status != "blocked":
        return False
    return (cell.reason or "") in {
        "concept_not_found",
        "no_direct_source_or_dependencies",
        "recursive_dependency_cycle_or_empty_dependency_set",
        "all_dependencies_blocked",
        "source_unavailable",
        "unmapped",
    }


def _structural_unavailable_note(concepts: Iterable[str]) -> Optional[str]:
    unavailable = sorted(
        normalize_concept_name(concept)
        for concept in concepts
        if str(concept or "").strip()
    )
    if not unavailable:
        return None
    return (
        "structural unavailable concept(s) excluded from missingness denominator: "
        + ", ".join(unavailable)
    )


def _join_notes(*notes: Optional[str]) -> Optional[str]:
    clean = [note for note in notes if note]
    if not clean:
        return None
    return " ".join(clean)


def _column_resolution_note(
    *,
    cell: ConceptDatabaseAvailability,
    concept: str,
    single: Mapping[str, Any],
) -> Optional[str]:
    if cell.status != "full":
        return None
    if single.get("column_resolved"):
        return None
    if int(single.get("denominator_n") or 0) <= 0:
        return None
    if int(single.get("n_present") or 0) != 0:
        return None
    candidates = ", ".join(map(str, single.get("column_candidates") or []))
    suffix = f" checked aliases: {candidates}" if candidates else ""
    return (
        "available concept has no matching exported wide-table column: "
        f"{normalize_concept_name(concept)}.{suffix}"
    )


def _read_prepared_frame(data_path: str | Path) -> Any:
    path = Path(data_path)
    suffix = path.suffix.lower()
    import pandas as pd

    if suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _normalise_analytic_unit(
    analytic_unit: Literal["stay", "patient"],
) -> Literal["stay", "patient"]:
    unit = str(analytic_unit or "stay").strip().lower()
    if unit not in {"stay", "patient"}:
        raise ValueError("analytic_unit must be 'stay' or 'patient'")
    return unit  # type: ignore[return-value]


def _apply_cohort_filter(
    frame: Any,
    cohort: Optional[Mapping[str, Any]],
) -> tuple[Any, str]:
    if not cohort:
        return frame, "none (all rows)"
    mask = None
    parts: List[str] = []
    for column, allowed in cohort.items():
        if column not in frame.columns:
            current = frame.index == "__missing_cohort_column__"
            parts.append(f"{column}=<missing column>")
        elif isinstance(allowed, (list, tuple, set, frozenset)):
            current = frame[column].isin(list(allowed))
            preview = ",".join(map(str, list(allowed)[:5]))
            parts.append(f"{column} in [{preview}]")
        else:
            current = frame[column] == allowed
            parts.append(f"{column}={allowed}")
        mask = current if mask is None else (mask & current)
    if mask is None:
        return frame, "none (empty cohort filter)"
    return frame.loc[mask].copy(), "; ".join(parts)


def _probe_single_concept_from_frame(
    frame: Any,
    *,
    concept: str,
    analytic_unit: Literal["stay", "patient"],
    cohort: Optional[Mapping[str, Any]],
    event_default_false_concepts: Optional[Iterable[str]] = None,
    compute_contrast: bool = False,
) -> Dict[str, Any]:
    filtered, cohort_summary = _apply_cohort_filter(frame, cohort)
    unit = _normalise_analytic_unit(analytic_unit)
    denominator = _denominator_n(filtered, unit)
    column = _resolve_concept_column(filtered, concept)
    column_candidates = _concept_column_candidates(concept)
    event_default_false = _normalise_event_default_false_concepts(
        event_default_false_concepts
    )
    n_present = (
        _n_present(
            filtered,
            column,
            unit,
            event_default_false=_is_event_default_false(
                concept,
                event_default_false,
            ),
        )
        if column is not None
        else 0
    )
    fraction_missing = _fraction_missing(n_present=n_present, denominator_n=denominator)
    value_contrast_fraction = (
        _value_contrast_fraction(
            filtered,
            column,
            event_default_false=_is_event_default_false(concept, event_default_false),
        )
        if compute_contrast and column is not None
        else None
    )
    return {
        "concept": normalize_concept_name(concept),
        "denominator_n": denominator,
        "n_present": n_present,
        "fraction_missing": fraction_missing,
        "cohort_filter_summary": cohort_summary,
        "column_resolved": column is not None,
        "column_candidates": column_candidates,
        "value_contrast_fraction": value_contrast_fraction,
    }


def _value_contrast_fraction(
    frame: Any, column: Any, *, event_default_false: bool = False
) -> Optional[float]:
    """Exposure-side answerability: ``1 - modal share`` over the values.

    A near-zero value means the predictor is essentially constant in the cohort
    (e.g. an intervention present in ~0% or ~100% of units), so there is no
    exposure contrast to estimate an association from no matter how complete the
    data is. ``0.0`` is a degenerate (single-valued) exposure. Returns ``None``
    when nothing is observed (missingness already captures that).

    Computed over the prepared wide cohort table (≈one row per analytic unit).
    Callers gate this to predictor/exposure concepts only: a binary outcome's
    modal share equals its event rate, which the outcome-blind guard forbids.

    For ``event_default_false`` concepts (mech_vent, rrt, ...), event-absent
    units are encoded as NaN — real observed negatives, not missing data (see
    ``_present_mask``). ``dropna()`` would strip them and report a balanced 30/70
    binary exposure as single-valued (contrast 0.0 -> a false-infeasible verdict
    at the human gate). Treat NaN as the absent class over the full denominator
    instead; only measurement concepts drop missing rows.
    """
    if event_default_false:
        series = frame[column].fillna(0)
    else:
        series = frame[column].dropna()
    n = int(len(series))
    if n == 0:
        return None
    modal_count = int(series.value_counts().iloc[0])
    return max(0.0, min(1.0, 1.0 - modal_count / n))


def _probe_joint_from_frame(
    frame: Any,
    *,
    concepts: Sequence[str],
    analytic_unit: Literal["stay", "patient"],
    cohort: Optional[Mapping[str, Any]],
    event_default_false_concepts: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    filtered, _cohort_summary = _apply_cohort_filter(frame, cohort)
    unit = _normalise_analytic_unit(analytic_unit)
    denominator = _denominator_n(filtered, unit)
    unique_concepts = _unique_concepts_preserving_requested_alias(concepts)
    resolved_columns = [
        _resolve_concept_column(filtered, concept) for concept in unique_concepts
    ]
    if (
        denominator == 0
        or not resolved_columns
        or any(col is None for col in resolved_columns)
    ):
        return {
            "n_joint_complete": 0,
            "joint_fraction_complete": 0.0,
        }
    event_default_false = _normalise_event_default_false_concepts(
        event_default_false_concepts
    )
    complete = None
    for concept, column in zip(unique_concepts, resolved_columns):
        assert column is not None
        current = _present_mask(
            filtered,
            column,
            event_default_false=_is_event_default_false(
                concept,
                event_default_false,
            ),
        )
        complete = current if complete is None else (complete & current)
    if complete is None:
        return {
            "n_joint_complete": 0,
            "joint_fraction_complete": 0.0,
        }
    if unit == "patient":
        id_col = _patient_id_column(filtered)
        n_joint = int(filtered.loc[complete, id_col].dropna().nunique())
    else:
        n_joint = int(complete.sum())
    return {
        "n_joint_complete": n_joint,
        "joint_fraction_complete": _fraction_present(
            n_present=n_joint,
            denominator_n=denominator,
        ),
    }


def _zero_joint_from_frame(
    frame: Any,
    *,
    analytic_unit: Literal["stay", "patient"],
    cohort: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    filtered, _cohort_summary = _apply_cohort_filter(frame, cohort)
    _denominator_n(filtered, _normalise_analytic_unit(analytic_unit))
    return {
        "n_joint_complete": 0,
        "joint_fraction_complete": 0.0,
    }


def _blocked_real_data_feasibility(
    *,
    concept: str,
    database: str,
    analytic_unit: Literal["stay", "patient"],
    reason: str,
    time_window: Optional[str],
    aggregation: Optional[str],
    availability_cell: Optional[ConceptDatabaseAvailability] = None,
) -> RealDataConceptFeasibility:
    return RealDataConceptFeasibility(
        concept=normalize_concept_name(concept),
        database=database,
        analytic_unit=analytic_unit,
        denominator_n=0,
        n_present=0,
        fraction_missing=0.0,
        n_joint_complete=0,
        joint_fraction_complete=0.0,
        missingness_applicable=False,
        structural_unavailable=True,
        availability_status=(
            availability_cell.status if availability_cell else "blocked"
        ),
        availability_reason=availability_cell.reason if availability_cell else reason,
        source_missing_tables=(
            list(availability_cell.source_missing_tables) if availability_cell else []
        ),
        structural_unavailable_concepts=[normalize_concept_name(concept)],
        joint_denominator_concepts=[],
        note=_structural_unavailable_note([concept]),
        time_window_requested=str(time_window) if time_window is not None else None,
        aggregation_requested=str(aggregation) if aggregation is not None else None,
        cohort_filter_summary=f"structural_unavailable: {reason}",
        missingness_severity="low",
    )


def _resolve_concept_column(frame: Any, concept: str) -> Optional[Any]:
    candidates = _concept_column_candidates(concept)
    columns_by_key = {_normalise_column_key(column): column for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        match = columns_by_key.get(_normalise_column_key(candidate))
        if match is not None:
            return match
    return None


def _concept_column_candidates(concept: str) -> List[str]:
    requested = str(concept or "").strip()
    canonical = normalize_concept_name(requested)
    candidates = [requested, canonical]
    candidates.extend(_reverse_concept_aliases().get(canonical, ()))
    return _unique(candidates)


@lru_cache(maxsize=1)
def _reverse_concept_aliases() -> Dict[str, tuple[str, ...]]:
    aliases: Dict[str, List[str]] = {}
    for alias, canonical in _CONCEPT_ALIASES.items():
        key = normalize_concept_name(canonical)
        aliases.setdefault(key, []).append(alias)
    return {key: tuple(_unique(values)) for key, values in aliases.items()}


def _normalise_column_key(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def _denominator_n(frame: Any, analytic_unit: Literal["stay", "patient"]) -> int:
    if analytic_unit == "patient":
        id_col = _patient_id_column(frame)
        return int(frame[id_col].dropna().nunique())
    return int(len(frame))


def _n_present(
    frame: Any,
    column: Any,
    analytic_unit: Literal["stay", "patient"],
    *,
    event_default_false: bool = False,
) -> int:
    present = _present_mask(
        frame,
        column,
        event_default_false=event_default_false,
    )
    if analytic_unit == "patient":
        id_col = _patient_id_column(frame)
        return int(frame.loc[present, id_col].dropna().nunique())
    return int(present.sum())


def _present_mask(
    frame: Any,
    column: Any,
    *,
    event_default_false: bool,
) -> Any:
    if event_default_false:
        import pandas as pd

        return pd.Series(True, index=frame.index)
    return frame[column].notna()


def _normalise_event_default_false_concepts(
    concepts: Optional[Iterable[str]],
) -> set[str]:
    raw = _DEFAULT_EVENT_DEFAULT_FALSE_CONCEPTS if concepts is None else concepts
    out: set[str] = set()
    for concept in raw:
        key = str(concept or "").strip()
        if not key:
            continue
        out.add(key)
        out.add(normalize_concept_name(key))
    return out


def _is_event_default_false(concept: str, concepts: set[str]) -> bool:
    key = str(concept or "").strip()
    return bool(key) and (key in concepts or normalize_concept_name(key) in concepts)


def _unique_concepts_preserving_requested_alias(concepts: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for concept in concepts:
        requested = str(concept or "").strip()
        if not requested:
            continue
        canonical = normalize_concept_name(requested)
        if canonical in seen:
            continue
        seen.add(canonical)
        out.append(requested)
    return out


def _patient_id_column(frame: Any) -> str:
    for column in ("patient_id", "subject_id", "uniquepid"):
        if column in frame.columns:
            return column
    raise ValueError(
        "analytic_unit='patient' requires a patient_id, subject_id, or uniquepid column"
    )


def _fraction_missing(*, n_present: int, denominator_n: int) -> float:
    if denominator_n <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - (float(n_present) / float(denominator_n))))


def _fraction_present(*, n_present: int, denominator_n: int) -> float:
    if denominator_n <= 0:
        return 0.0
    return max(0.0, min(1.0, float(n_present) / float(denominator_n)))


def _missingness_severity(fraction_missing: float) -> Literal["low", "medium", "high"]:
    if fraction_missing <= 0.10:
        return "low"
    if fraction_missing <= 0.30:
        return "medium"
    return "high"


__all__ = [
    "ConceptDatabaseAvailability",
    "ConceptSourceUnavailableError",
    "PUBLIC_DATABASES",
    "RealDataConceptFeasibility",
    "concept_changes_mortality_setting",
    "concept_database_availability_from_load_record",
    "cross_database_concept_availability",
    "default_public_databases",
    "explain_concept_availability",
    "hypothesis_cross_database_feasibility",
    "normalize_concept_name",
    "normalize_database_name",
    "real_data_concept_feasibility",
    "require_supported_variable_source",
    "variable_source_unavailability",
]
