"""Pure planning contract for time-anchored cohort definitions.

This module owns the serializable CTAS types, validation rules, named-pattern
registry, and concept-id registry used while planning a cohort. It deliberately
does not read or write run locks, materialize dataframes, or promote evidence;
those lifecycle responsibilities remain in :mod:`..cohort.schema`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from contextlib import contextmanager
from functools import lru_cache
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Dict, Iterable, Iterator, Literal, Optional, Sequence

from pydantic import Field, PlainSerializer
from easyicu.concept.catalog import BOUNDS_AUDIT_CONCEPTS
from easyicu.resources import (
    UnregisteredDefinitionError,
    registered_derived_outcome_ids,
    registered_variant_ids,
)

# Framework-owned anchors stay deliberately small and generic. Disease- or
# intervention-specific anchors such as "sepsis_onset" or "vent_start" are
# case-owned strings declared by the benchmark/run protocol, not by this shared
# contract module.
UNIVERSAL_ANCHORS = frozenset({"icu_admit", "hospital_admit", "index_time"})
TimeAnchor = str
ALLOWED_CTAS_AGGREGATIONS = (
    "max",
    "min",
    "mean",
    "median",
    "last",
    "first",
    "any",
    "all",
    "count",
    "sum",
)
Aggregation = Literal[
    "max",
    "min",
    "mean",
    "median",
    "last",
    "first",
    "any",
    "all",
    "count",
    "sum",
]
CohortSelectionMode = Literal["predicate_filtered", "all_input_rows"]
PredicateOp = Literal[
    "==",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "in",
    "not_in",
    "missing",
    "not_missing",
]

# Compatibility export used by cohort.schema. Definition loading belongs to
# the public registry.
_CONCEPT_DICT_PATH = Path(__file__).resolve().parents[2] / "data" / "concept-dict.json"
_ANY_ALL_ALLOWED_OPS = {"==", "!=", "missing", "not_missing"}


class CohortSchemaError(ValueError):
    """Raised when a cohort definition is ambiguous or invalid."""


class UnregisteredCohortDefinitionError(CohortSchemaError, UnregisteredDefinitionError):
    """A cohort predicate named no registered variant or sealed run column."""

    easyicu_safe_diagnostic = {
        "owner": "easyicu.schema_validation_v1",
        "reason_code": UnregisteredDefinitionError.reason_code,
    }


def _offset_to_json(value: float) -> float | str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


#: Hours from a window's anchor.  JSON has no infinity: a model that
#: serializes a window (a plan's cohort, a robustness override) writes an
#: unbounded end, a criterion over the whole stay, as "inf", as
#: ``TimeWindow.to_dict`` does, so the window reads back.
OffsetHours = Annotated[float, PlainSerializer(_offset_to_json, when_used="json")]


@dataclass(frozen=True)
class TimeWindow:
    """Predicate-level time window for cohort inclusion/exclusion rules.

    Canonical cohort-level analysis windows are owned by
    :class:`..schema.TimeWindow` (name/anchor/start_hours/end_hours).  This
    contract-side type is intentionally distinct: it binds a single predicate
    to an anchor-relative ``[start_offset_hours, end_offset_hours)`` range and
    is consumed by :class:`ConceptPredicate` validation.  Do not merge the two
    signatures; convert explicitly at the boundary when both are needed.
    """

    anchor: TimeAnchor
    start_offset_hours: OffsetHours
    end_offset_hours: OffsetHours

    def __post_init__(self) -> None:
        if not self.anchor:
            raise CohortSchemaError("time_window.anchor is required")
        # NaN is the one value unequal to itself; it compares false with every
        # bound, so the check below would pass.
        if any(
            offset != offset
            for offset in (self.start_offset_hours, self.end_offset_hours)
        ):
            raise CohortSchemaError("time_window offsets must be numbers, not NaN")
        if self.end_offset_hours <= self.start_offset_hours:
            raise CohortSchemaError("time_window.end_offset_hours must be > start")

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["start_offset_hours"] = _offset_to_json(self.start_offset_hours)
        data["end_offset_hours"] = _offset_to_json(self.end_offset_hours)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimeWindow":
        if not isinstance(data, dict):
            raise CohortSchemaError("time_window must be an object")
        required = ("anchor", "start_offset_hours", "end_offset_hours")
        missing = [key for key in required if key not in data]
        if missing:
            raise CohortSchemaError(
                "time_window missing required field(s): " + ", ".join(missing)
            )
        return cls(
            anchor=str(data["anchor"]),
            start_offset_hours=_coerce_offset(data["start_offset_hours"]),
            end_offset_hours=_coerce_offset(data["end_offset_hours"]),
        )


@dataclass(frozen=True)
class ConceptPredicate:
    concept_id: str
    time_window: TimeWindow
    aggregation: Aggregation
    op: PredicateOp
    value: Any = None
    # Optional to preserve the exact serialized identity of historical plans.
    # This is a decision about the final cohort, independent of whether the
    # comparison occurs on the inclusion or exclusion side.
    missing_policy: Annotated[
        Optional[Literal["exclude", "retain", "stop"]],
        Field(exclude_if=lambda value: value is None),
    ] = None

    def __post_init__(self) -> None:
        validate_concept_predicate(self)

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "concept_id": self.concept_id,
            "time_window": self.time_window.to_dict(),
            "aggregation": self.aggregation,
            "op": self.op,
            "value": self.value,
        }
        if self.missing_policy is not None:
            data["missing_policy"] = self.missing_policy
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConceptPredicate":
        if not isinstance(data, dict):
            raise CohortSchemaError("concept predicate must be an object")
        required = ("concept_id", "time_window", "aggregation", "op")
        missing = [key for key in required if key not in data]
        if missing:
            raise CohortSchemaError(
                "concept predicate missing required field(s): " + ", ".join(missing)
            )
        return cls(
            concept_id=str(data["concept_id"]),
            time_window=TimeWindow.from_dict(data["time_window"]),
            aggregation=str(data["aggregation"]),  # type: ignore[arg-type]
            op=str(data["op"]),  # type: ignore[arg-type]
            value=data.get("value"),
            missing_policy=data.get("missing_policy"),
        )


def _criteria(value: Any) -> tuple[str, ...]:
    """Read unapplied population criteria: each a non-empty string."""

    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise CohortSchemaError(
            "unapplied_population_criteria must be a list of non-empty strings"
        )
    return tuple(" ".join(item.split()) for item in value)


@dataclass(frozen=True)
class CohortDefinition:
    name: str
    inclusion: tuple[ConceptPredicate, ...] = ()
    exclusion: tuple[ConceptPredicate, ...] = ()
    derived_from_named: Optional[str] = None
    locked_at: str = "not_locked"
    selection_mode: CohortSelectionMode = "predicate_filtered"
    #: Population criteria the plan states that no predicate applies: no
    #: allowed cohort concept expresses them, or the input does not record
    #: them over the window they state.  They select no row, so
    #: they stay out of ``to_dict`` and the cohort's digest, and a plan
    #: serializes them only when it has one.
    unapplied_population_criteria: Annotated[
        tuple[str, ...], Field(exclude_if=lambda value: not value)
    ] = ()

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "name": self.name,
            "inclusion": [pred.to_dict() for pred in self.inclusion],
            "exclusion": [pred.to_dict() for pred in self.exclusion],
            "derived_from_named": self.derived_from_named,
            "locked_at": self.locked_at,
        }
        # Preserve every legacy predicate-filtered authority digest. The new
        # coordinate is serialized only for an explicit all-row decision.
        if self.selection_mode != "predicate_filtered":
            payload["selection_mode"] = self.selection_mode
        return payload

    def plan_dict(self) -> Dict[str, Any]:
        """The cohort as a plan states it: the record above, and the
        population criteria it does not apply when it has any."""

        payload = self.to_dict()
        if self.unapplied_population_criteria:
            payload["unapplied_population_criteria"] = list(
                self.unapplied_population_criteria
            )
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CohortDefinition":
        if not isinstance(data, dict):
            raise CohortSchemaError("cohort definition must be an object")
        if "from_named" in data:
            return expand_named_cohort(str(data["from_named"]))
        return cls(
            name=str(data.get("name") or "primary"),
            inclusion=tuple(
                ConceptPredicate.from_dict(item)
                for item in data.get("inclusion", []) or []
            ),
            exclusion=tuple(
                ConceptPredicate.from_dict(item)
                for item in data.get("exclusion", []) or []
            ),
            derived_from_named=(
                str(data["derived_from_named"])
                if data.get("derived_from_named") is not None
                else None
            ),
            locked_at=str(data.get("locked_at") or "not_locked"),
            selection_mode=str(
                data.get("selection_mode") or "predicate_filtered"
            ),  # type: ignore[arg-type]
            unapplied_population_criteria=_criteria(
                data.get("unapplied_population_criteria")
            ),
        )


class PatternRegistry:
    """Runtime registry for caller-supplied named cohort patterns."""

    def __init__(self) -> None:
        self._patterns: Dict[str, CohortDefinition] = {}
        self._provenance: Dict[str, str] = {}

    def register(
        self,
        name: str,
        definition: CohortDefinition,
        *,
        provenance: str,
    ) -> None:
        name = str(name).strip()
        if not name:
            raise CohortSchemaError("named cohort pattern requires a name")
        if not provenance:
            raise CohortSchemaError(f"named cohort pattern {name!r} lacks provenance")
        validate_cohort_definition(definition)
        self._patterns[name] = definition
        self._provenance[name] = provenance

    def register_from_file(self, path: Path | str) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_entries = payload.get("patterns", payload.get("cohorts", payload))
        if not isinstance(raw_entries, dict):
            raise CohortSchemaError("pattern file must contain an object of patterns")
        for name, raw in raw_entries.items():
            if not isinstance(raw, dict):
                raise CohortSchemaError(f"named pattern {name!r} must be an object")
            provenance = str(raw.get("provenance") or "").strip()
            definition_payload = raw.get("definition")
            if definition_payload is None:
                definition_payload = {
                    key: value for key, value in raw.items() if key != "provenance"
                }
            definition = CohortDefinition.from_dict(definition_payload)
            self.register(str(name), definition, provenance=provenance)

    def expand(self, name: str) -> CohortDefinition:
        name = str(name).strip()
        definition = self._patterns.get(name)
        if definition is None:
            raise CohortSchemaError(
                f"unknown named cohort pattern: {name}; register it before planning "
                "or supply the full time-window/aggregation predicate tuple"
            )
        return replace(definition, derived_from_named=name)

    def provenance_for(self, name: str) -> Optional[str]:
        return self._provenance.get(name)

    def clear(self) -> None:
        self._patterns.clear()
        self._provenance.clear()


_DEFAULT_PATTERN_REGISTRY = PatternRegistry()


def default_pattern_registry() -> PatternRegistry:
    return _DEFAULT_PATTERN_REGISTRY


def register_pattern(
    name: str,
    definition: CohortDefinition,
    *,
    provenance: str,
    registry: Optional[PatternRegistry] = None,
) -> None:
    (registry or _DEFAULT_PATTERN_REGISTRY).register(
        name,
        definition,
        provenance=provenance,
    )


def register_patterns_from_file(
    path: Path | str,
    *,
    registry: Optional[PatternRegistry] = None,
) -> None:
    (registry or _DEFAULT_PATTERN_REGISTRY).register_from_file(path)


def reset_pattern_registry() -> None:
    """Clear the process-local default registry at a setup/test boundary."""

    _DEFAULT_PATTERN_REGISTRY.clear()


def coerce_cohort_definition(value: Any) -> Optional[CohortDefinition]:
    if value is None:
        return None
    if isinstance(value, CohortDefinition):
        validate_cohort_definition(value)
        return value
    if isinstance(value, str):
        raise CohortSchemaError(
            "cohort must be a CohortDefinition object or {from_named: ...}; "
            "free-text cohort strings are not allowed"
        )
    if isinstance(value, dict):
        definition = CohortDefinition.from_dict(value)
        validate_cohort_definition(definition)
        return definition
    raise CohortSchemaError(f"unsupported cohort definition type: {type(value)!r}")


def ensure_cohort_definition(plan: Any) -> Any:
    definition = coerce_cohort_definition(getattr(plan, "cohort", None))
    if definition is None:
        definition = CohortDefinition(name="primary")
    return plan.model_copy(update={"cohort": definition})


def _event_level(value: Any) -> Optional[int]:
    """The event-status level (0 or 1) a predicate value names, if any."""

    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    return None


def event_status_reading(
    op: str, value: Any
) -> Optional[Literal["occurrence", "absence"]]:
    """Whether a predicate on an event status asks that the event happened, or that it did not.

    An event status takes the levels 0 and 1. An equality predicate naming one
    level reads the event's occurrence (``== 1``, ``!= 0``, ``in [1]``) or its
    absence (``== 0``, ``!= 1``, ``not_in [1]``). Any other predicate -- a
    magnitude filter, a missingness check, a value naming no level or both --
    reads no occurrence, and no event window applies to it.  The cohort
    builder reads a windowed event predicate by this rule, and the time-zero
    rule judges one by it.
    """

    if op in {"==", "!="}:
        values = [value]
    elif op in {"in", "not_in"}:
        values = value if isinstance(value, list) else [value]
    else:
        return None
    levels = {_event_level(item) for item in values}
    if len(levels) != 1 or None in levels:
        return None
    (level,) = levels
    occurs = (level == 1) == (op in {"==", "in"})
    return "occurrence" if occurs else "absence"


def validate_concept_predicate(predicate: ConceptPredicate) -> None:
    if not predicate.concept_id:
        raise CohortSchemaError("concept_id is required")
    if not concept_id_exists(predicate.concept_id):
        raise UnregisteredCohortDefinitionError(predicate.concept_id)
    if predicate.time_window is None:
        raise CohortSchemaError("time_window is required")
    if not predicate.aggregation:
        raise CohortSchemaError("aggregation is required")
    if predicate.missing_policy is not None and (
        not isinstance(predicate.missing_policy, str)
        or predicate.missing_policy not in {"exclude", "retain", "stop"}
    ):
        raise CohortSchemaError("missing_policy must be exclude, retain, or stop")
    if predicate.missing_policy is not None and predicate.op in {"missing", "not_missing"}:
        raise CohortSchemaError("missing_policy cannot override a missingness predicate")
    if (
        predicate.aggregation in {"any", "all"}
        and predicate.op not in _ANY_ALL_ALLOWED_OPS
    ):
        raise CohortSchemaError(
            f"aggregation={predicate.aggregation!r} only supports "
            f"operators {sorted(_ANY_ALL_ALLOWED_OPS)}"
        )


def validate_cohort_definition(definition: CohortDefinition) -> None:
    if not definition.name:
        raise CohortSchemaError("cohort.name is required")
    if definition.selection_mode not in {"predicate_filtered", "all_input_rows"}:
        raise CohortSchemaError("cohort.selection_mode is invalid")
    if definition.selection_mode == "all_input_rows" and (
        definition.inclusion or definition.exclusion
    ):
        raise CohortSchemaError(
            "cohort.selection_mode='all_input_rows' requires empty inclusion "
            "and exclusion predicates"
        )
    for pred in [*definition.inclusion, *definition.exclusion]:
        validate_concept_predicate(pred)


def cohort_definition_concept_ids(
    definition: CohortDefinition | None,
) -> tuple[str, ...]:
    """The concept ids a definition's predicates name, in declared order.

    These are the ids validating the definition needs to know.  A predicate
    may name a materialized column (``<concept>_max``) that only a run-scoped
    registration makes known, so re-reading a plan outside that run's scope
    needs exactly these ids.
    """

    if definition is None:
        return ()
    return tuple(
        dict.fromkeys(
            str(predicate.concept_id)
            for predicate in (*definition.inclusion, *definition.exclusion)
        )
    )


def sealed_cohort_concept_ids(
    context: Any,
    variable_names: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """The cohort concept ids one sealed ``ResearchContext`` makes known.

    Its variable names are physical columns of the run's sealed analysis
    input, a materialized ``<concept>_max`` among them; the source and
    derivation concepts of those variables stay eligible as well.  Planning
    validates a cohort against this roster and the plan lifecycle seals it.
    Parsing a plan again -- a replan, a stored plan or cohort lock read after
    the run's scope closed -- must present the same roster
    (:func:`cohort_concept_id_scope`).  ``variable_names`` narrows it to
    selected variables; by default every variable of the context counts.
    """

    variables = tuple(context.variables)
    names = (
        tuple(variable.name for variable in variables)
        if variable_names is None
        else tuple(variable_names)
    )
    selected = set(names)
    values: list[str] = list(names)
    for variable in variables:
        if variable.name not in selected:
            continue
        values.extend(
            str(value).strip()
            for value in (
                getattr(variable, "source_concept", None),
                *(getattr(variable, "derived_from_concepts", ()) or ()),
            )
            if str(value or "").strip()
        )
    return tuple(dict.fromkeys(values))


def cohort_definition_has_explicit_selection(
    definition: CohortDefinition | None,
) -> bool:
    """Whether a plan selected all rows or supplied filtering predicates."""

    return bool(
        definition is not None
        and (
            definition.selection_mode == "all_input_rows"
            or definition.inclusion
            or definition.exclusion
        )
    )


_PRIMARY_COHORT_OWNER_METHODS = frozenset(
    {
        "cohort_construction",
        "cohort_definition",
        "cohort_definition_and_attrition",
        "eligibility_definition",
        "primary_cohort_definition",
    }
)
_PRIMARY_COHORT_OWNER_PRODUCTS = frozenset(
    {
        "analysis_cohort",
        "attrition",
        "attrition_by_rule",
        "cohort_attrition",
        "cohort_denominator",
        "cohort_denominators",
        "cohort_flow",
        "eligibility_flow",
        "locked_cohort",
    }
)
_STRUCTURED_COHORT_OUTPUT_KINDS = frozenset(
    {"", "statistic", "table", "model", "manifest", "dataset", "artifact"}
)


def _cohort_method_head(method: str) -> str:
    normalized = re.sub(
        r"[^a-z0-9]+", "_", str(method or "").strip().lower()
    ).strip("_")
    return normalized.split("_with_", 1)[0]


def _cohort_output_names(expected_outputs: Sequence[str] | str) -> set[str]:
    values = (
        re.split(r"[\s,]+", expected_outputs)
        if isinstance(expected_outputs, str)
        else [str(value or "") for value in (expected_outputs or [])]
    )
    names: set[str] = set()
    for raw in values:
        value = str(raw or "").strip().lower()
        if not value:
            continue
        kind, separator, product = value.partition(":")
        if separator and kind not in _STRUCTURED_COHORT_OUTPUT_KINDS:
            continue
        name = (product if separator else kind).rsplit("/", 1)[-1]
        names.add(re.sub(r"\.(?:csv|json|parquet)$", "", name))
    return names


def _step_owns_primary_cohort_contract(step: Any) -> bool:
    """Require an exact cohort-owner method and a closed population product."""

    return _cohort_method_head(str(step.method or "")) in (
        _PRIMARY_COHORT_OWNER_METHODS
    ) and bool(
        _cohort_output_names(step.expected_outputs or [])
        & _PRIMARY_COHORT_OWNER_PRODUCTS
    )


def plan_expects_analysis_cohort(plan: Any) -> bool:
    """Return whether the structured plan owns an analysis population."""

    return any(
        _step_owns_primary_cohort_contract(step) for step in plan.steps or []
    )


def cohort_definition_prose(plan: Any) -> str:
    """Return only prose from structured cohort-owner steps."""

    return "\n".join(
        str(step.intent)
        for step in plan.steps or []
        if _step_owns_primary_cohort_contract(step) and step.intent
    )


def cohort_definition_is_empty(plan: Any) -> bool:
    return not cohort_definition_has_explicit_selection(getattr(plan, "cohort", None))


def cohort_definition_contract_issue(plan: Any) -> dict[str, Any] | None:
    """Describe a cohort definition that exists only as free text."""

    if not cohort_definition_is_empty(plan) or not plan_expects_analysis_cohort(plan):
        return None
    return {
        "validator": "cohort_contract",
        "severity": "error",
        "message": (
            "The plan defines an analysis cohort in prose (a cohort / "
            "eligibility / attrition step) but plan.cohort carries no "
            "structured inclusion/exclusion predicates and did not set "
            "cohort.selection_mode='all_input_rows'. The population cannot "
            "be materialised or audited. Express typed predicates "
            "(concept_id, time_window, aggregation, op, value), or explicitly "
            "select every sealed input row."
        ),
        "detail": {"cohort": "empty", "expects_cohort": True},
    }


def expand_named_cohort(
    name: str, registry: Optional[PatternRegistry] = None
) -> CohortDefinition:
    definition = (registry or _DEFAULT_PATTERN_REGISTRY).expand(name)
    validate_cohort_definition(definition)
    return definition


def cohort_definition_sha(definition: CohortDefinition) -> str:
    # Round-trip through the parser so equivalent integer/float time-window
    # literals (``24`` versus ``24.0``) have one durable scientific digest.
    # The definition was validated when it was built; its own concept ids (a
    # column the run materialized among them) stay known for the round trip,
    # which only normalizes literals.
    with cohort_concept_id_scope(cohort_definition_concept_ids(definition)):
        canonical = CohortDefinition.from_dict(definition.to_dict()).to_dict()
    raw = json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Pre-materialised cohort columns are registered per run so planning validation
# can accept them without pretending they are packaged dictionary concepts.
#
# KNOWN DEBT -- the lock below does NOT make this safe for concurrent runs.
# ``register_cohort_concept_ids`` is a permanent process-wide registration, so
# two runs in one process accumulate each other's cohort columns and each will
# validate a plan naming a column only the *other* run materialised.  The lock
# fixes the scoped-replay race (interleaved snapshot/restore); it cannot fix
# cross-run mixing, because there is only one set to mix into.  The real fix is
# an explicit immutable registry threaded through planning validation rather
# than this module-level global.
_EXTRA_COHORT_CONCEPT_IDS: set[str] = set()
#: Guards every mutation of the set above. Re-entrant so a nested scope in
#: the same thread is not a deadlock.
_EXTRA_COHORT_CONCEPT_IDS_LOCK = threading.RLock()


def register_cohort_concept_ids(concept_ids: Any) -> None:
    """Allow ids backed by pre-materialised columns in CTAS validation."""

    with _EXTRA_COHORT_CONCEPT_IDS_LOCK:
        _EXTRA_COHORT_CONCEPT_IDS.update(str(c) for c in concept_ids)


def clear_cohort_concept_ids() -> None:
    with _EXTRA_COHORT_CONCEPT_IDS_LOCK:
        _EXTRA_COHORT_CONCEPT_IDS.clear()


@contextmanager
def cohort_concept_id_scope(concept_ids: Any) -> Iterator[None]:
    """Register ``concept_ids`` for the duration of the block, then restore.

    ``register_cohort_concept_ids`` mutates process-global state and
    ``clear_cohort_concept_ids`` empties it wholesale, so a caller that only
    wants to ask a question ("would this plan validate if these columns
    existed?") has no way to ask it without either leaking its answer into
    every later validation or destroying a registration someone else owns.
    This restores the exact prior set, including ids that were already present
    before the block.

    **The scope is mutually exclusive, and it has to be.** Two threads whose
    snapshot-and-restore interleave restore each other's snapshots: thread A
    snapshots, B snapshots (now including A's ids), A restores (dropping its
    own), B restores (re-adding them permanently). The set is process-global,
    so the only sound answer is that one scoped question runs at a time; the
    lock is re-entrant so nesting in one thread still works. Callers that need
    genuine parallelism want an explicit immutable registry passed down rather
    than this shared set -- this makes the shared-state cost visible instead of
    silently corrupting.
    """

    with _EXTRA_COHORT_CONCEPT_IDS_LOCK:
        previous = set(_EXTRA_COHORT_CONCEPT_IDS)
        _EXTRA_COHORT_CONCEPT_IDS.update(str(c) for c in concept_ids)
        try:
            yield
        finally:
            _EXTRA_COHORT_CONCEPT_IDS.clear()
            _EXTRA_COHORT_CONCEPT_IDS.update(previous)


def concept_id_exists(concept_id: str) -> bool:
    """Answer from a consistent view of the registry.

    Guarding only the writers left the readers outside: a thread that never
    enters a scope could still observe another thread's temporary ids, so a
    hypothetical asked in one place became a real answer in another.  The read
    takes the same lock, which also means a bare reader blocks for the duration
    of a scope rather than seeing half of it.
    """

    if concept_id in known_concept_ids():
        return True
    with _EXTRA_COHORT_CONCEPT_IDS_LOCK:
        return concept_id in _EXTRA_COHORT_CONCEPT_IDS


@lru_cache(maxsize=4)
def known_concept_ids(*, include_audit: bool = True, include_derived_outcomes: bool = False) -> set[str]:
    """Return the registry roster or the filtered Planner menu roster.

    Planner menus omit audit companions. A menu grounded in materialized
    columns can also offer the outcomes published by a separate producer.
    """
    from easyicu.concept.catalog import PLANNER_HIDDEN_CONCEPTS

    ids = set(registered_variant_ids())
    if include_audit:
        return ids
    menu_ids = ids.difference(BOUNDS_AUDIT_CONCEPTS, PLANNER_HIDDEN_CONCEPTS)
    return menu_ids if include_derived_outcomes else menu_ids.difference(registered_derived_outcome_ids())


def default_export_concept_ids(concept_ids: Iterable[str]) -> set[str]:
    """The given concept ids a default export can carry.

    Without sealed columns the Planner menu falls back to the dictionary; a
    concept that only an explicitly selected module exports
    (``concept.catalog.OPT_IN_ONLY_CONCEPTS``) cannot bind there. An export
    that carries such a concept lists it through its sealed columns.
    """
    from easyicu.concept.catalog import OPT_IN_ONLY_CONCEPTS

    return set(concept_ids) - OPT_IN_ONLY_CONCEPTS


def _coerce_offset(value: Any) -> float:
    if isinstance(value, str) and value.lower() in {"inf", "+inf", "infinity"}:
        return math.inf
    try:
        offset = float(value)
    except (TypeError, ValueError) as exc:
        raise CohortSchemaError(f"invalid time offset: {value!r}") from exc
    if math.isnan(offset):
        raise CohortSchemaError(f"invalid time offset: {value!r}")
    return offset


__all__ = [
    "ALLOWED_CTAS_AGGREGATIONS",
    "Aggregation",
    "CohortDefinition",
    "CohortSchemaError",
    "ConceptPredicate",
    "PatternRegistry",
    "PredicateOp",
    "TimeAnchor",
    "TimeWindow",
    "UNIVERSAL_ANCHORS",
    "clear_cohort_concept_ids",
    "coerce_cohort_definition",
    "cohort_definition_sha",
    "cohort_definition_contract_issue",
    "cohort_definition_is_empty",
    "cohort_definition_prose",
    "concept_id_exists",
    "default_pattern_registry",
    "ensure_cohort_definition",
    "event_status_reading",
    "expand_named_cohort",
    "known_concept_ids",
    "plan_expects_analysis_cohort",
    "register_cohort_concept_ids",
    "register_pattern",
    "register_patterns_from_file",
    "reset_pattern_registry",
    "validate_cohort_definition",
    "validate_concept_predicate",
]
