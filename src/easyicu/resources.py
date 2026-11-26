"""Utility helpers for accessing packaged ricu configuration assets."""

from __future__ import annotations

import json
import hashlib
import re
from contextlib import contextmanager
from difflib import SequenceMatcher
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Iterator, Optional, Sequence, Mapping, Any

from .concept import ConceptDictionary
from .concept.catalog import CONCEPT_DICTIONARY
from .concept.schema import ConceptDefinition
from .config import DataSourceRegistry

_DATA_PACKAGE = "easyicu.data"
SIC_CASE_OVERLAY_FILE = "sic-case-duration-overlay.v1.json"
SIC_CASE_OVERLAY_SHA256 = "fa3106b181e1c624a268aeb6d393b78abd4a630c9bbd8c25f552c789a06c9c9b"
SIC_CASE_OVERLAY_CONCEPTS = frozenset({
    "care_unit_to_case_closure_days", "death_during_case", "death_time_during_case_hours",
})


def _sic_case_overlay() -> Mapping[str, Any]:
    """Load the separately versioned SIC definitions only with exact identity."""
    resource = resources.files(_DATA_PACKAGE).joinpath(SIC_CASE_OVERLAY_FILE)
    data = resource.read_bytes()
    if hashlib.sha256(data).hexdigest() != SIC_CASE_OVERLAY_SHA256:
        raise ValueError("sic_case_overlay_identity_mismatch")
    payload = json.loads(data)
    if not isinstance(payload, dict) or set(payload) != SIC_CASE_OVERLAY_CONCEPTS:
        raise ValueError("sic_case_overlay_concept_mismatch")
    if any(not isinstance(value, dict) or set(value.get("sources", {})) != {"sic"}
           for value in payload.values()):
        raise ValueError("sic_case_overlay_source_mismatch")
    return payload


def _is_sic_source(source_name: Optional[str]) -> bool:
    if not source_name:
        return False
    from .databases.profiles import get_database_profile

    try:
        return get_database_profile(source_name).key == "sic"
    except (KeyError, ValueError):
        return False


def require_sic_case_overlay(dictionary: ConceptDictionary) -> None:
    """Reject attempts to replace a pinned SIC source definition in place."""
    expected = ConceptDictionary.from_payload(_sic_case_overlay())
    if any(dictionary.get(name) != expected.get(name) for name in SIC_CASE_OVERLAY_CONCEPTS):
        raise ValueError("sic_case_overlay_definition_mismatch")

@contextmanager
def package_path(filename: str) -> Iterator[Path]:
    """Yield a filesystem path to a bundled data file."""

    resource = resources.files(_DATA_PACKAGE).joinpath(filename)
    if not resource.is_file():
        raise FileNotFoundError(f"{filename} not found in package data directory")

    with resources.as_file(resource) as extracted:
        yield Path(extracted)

def _resolve_external(
    filename: str,
    directories: Optional[Sequence[Path | str]],
) -> Optional[Path]:
    if not directories:
        return None
    for directory in directories:
        candidate = Path(directory) / filename
        if candidate.exists():
            return candidate
    return None

def _load_package_json(filename: str) -> object:
    resource = resources.files(_DATA_PACKAGE).joinpath(filename)
    if not resource.is_file():
        raise FileNotFoundError(f"{filename} not found in package data directory")
    text = resource.read_text(encoding="utf8")
    return json.loads(text)

def _load_json_payload(
    name: str,
    directories: Optional[Sequence[Path | str]] = None,
) -> Mapping[str, Any]:
    """Load JSON payload either from external overrides or bundled data."""

    external = resolve_resource(name, directories)
    if external is not None:
        with open(external, "r", encoding="utf8") as fh:
            return json.load(fh)

    filename = name if name.endswith(".json") else f"{name}.json"
    payload = _load_package_json(filename)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected mapping payload in {filename}, got {type(payload)!r}")
    return payload

def resolve_resource(
    name: str,
    directories: Optional[Sequence[Path | str]] = None,
    *,
    suffix: str = ".json",
) -> Path | None:
    """Resolve a JSON resource by name, searching custom directories first."""

    filename = name if name.endswith(suffix) else f"{name}{suffix}"
    return _resolve_external(filename, directories)

def load_data_sources(
    name: str = "data-sources",
    directories: Optional[Sequence[Path | str]] = None,
) -> DataSourceRegistry:
    """Load the packaged data source registry or a user supplied override."""

    external = resolve_resource(name, directories)
    if external is not None:
        return DataSourceRegistry.from_json(external)

    payload = _load_package_json(
        name if name.endswith(".json") else f"{name}.json"
    )
    return DataSourceRegistry.from_payload(payload)

def load_dictionary(
    name: str = "concept-dict",
    directories: Optional[Sequence[Path | str]] = None,
    *,
    extras: Optional[Sequence[str]] = None,
    include_sofa2: bool = False,
    source_name: Optional[str] = None,
) -> ConceptDictionary:
    """Load the concept dictionary with optional overlays.

    The bundled default also declares computed outcome domains separately
    from its sealed raw-source mappings. Custom dictionaries remain explicit.

    Args:
        name: Base dictionary resource name (default ``concept-dict``).
        directories: Optional custom search directories (checked before bundled data).
        extras: Additional dictionary resources applied as per-concept patches.
            Same-name sources are merged by database; explicitly provided
            metadata fields override the base definition.
        include_sofa2: Convenience flag to append the packaged ``sofa2-dict`` overlay.
        source_name: Optional source identity. The packaged SIC case overlay is
            selected only for SIC; the historic base remains unchanged.

    Returns:
        ConceptDictionary with merged definitions.
    """

    payload = _load_json_payload(name, directories)
    is_packaged_default = name.removesuffix(".json") == "concept-dict" and resolve_resource(name, directories) is None
    if is_packaged_default and _is_sic_source(source_name):
        overlay = _sic_case_overlay()
        if set(payload) & set(overlay):
            raise ValueError("sic_case_overlay_concept_collision")
        payload = {**payload, **overlay}
    dictionary = ConceptDictionary.from_payload(payload)
    if is_packaged_default and "norepi_equiv" in payload:
        dictionary["norepi_equiv"].description += (
            " Opt-in norepi_equiv_definition=norepi_equiv_interval_v1 uses the interval-peak method with "
            "dopamine/150 (mimic-code v3.0.1 uses /100) and extra phenylephrine 229630/229632."
        )
    vent = payload.get("vent_ind", {})
    if "vent_definition" in vent:
        dictionary["vent_ind"].description += " " + " ".join(vent["vent_definition"]["description"])
    # Computed outputs have no raw-source mapping in the sealed dictionary.
    # Declare their domains before applying caller-supplied overlays.
    if is_packaged_default:
        derived = ConceptDictionary.from_payload(_load_package_json("derived-outcome-dict.json"))
        derived.update(dictionary)
        dictionary = derived

    extra_names: list[str] = list(extras or [])
    if (
        name in {"concept-dict", "concept-dict.json"}
        and not directories
        and "community-concept-sources" not in extra_names
    ):
        extra_names.insert(0, "community-concept-sources")
    if include_sofa2 and "sofa2-dict" not in extra_names:
        extra_names.append("sofa2-dict")

    for extra in extra_names:
        overlay = _load_json_payload(extra, directories)
        dictionary.update(ConceptDictionary.from_payload(overlay))

    if is_packaged_default and _is_sic_source(source_name):
        require_sic_case_overlay(dictionary)
        from .concept.sicdb_sources import preserves_raw_cvp

        if preserves_raw_cvp(dictionary.get("cvp_raw"), "sic"):
            dictionary["cvp_raw"].minimum = dictionary["cvp_raw"].maximum = None

    return dictionary


@lru_cache(maxsize=1)
def _registered_dictionary() -> ConceptDictionary:
    # The SIC overlay adds distinct IDs; its source support is still resolved
    # by each database's capability profile.
    return load_dictionary(include_sofa2=True, source_name="sic")


def registered_variant_ids() -> frozenset[str]:
    """Return the registered IDs without evaluating database mappings."""
    return frozenset(_registered_dictionary().keys())


@lru_cache(maxsize=1)
def registered_derived_outcome_ids() -> frozenset[str]:
    """IDs registered by the outcome producer, available when materialized."""
    return frozenset(_load_json_payload("derived-outcome-dict"))


def registered_definition(variant_id: str) -> ConceptDefinition | None:
    """Resolve an exact registered ID without evaluating database mappings."""
    return _registered_dictionary().get(variant_id)


def _terms(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


@lru_cache(maxsize=1)
def _search_terms() -> dict[str, tuple[str, ...]]:
    return {
        name: tuple(_terms(text) for text in (
            name, definition.description or "", *CONCEPT_DICTIONARY.get(name, ())[:2],
        ) if text)
        for name, definition in _registered_dictionary().items()
    }


def matching_concept_variants(text: str) -> list[str]:
    query = _terms(text)
    if not query:
        return []
    tokens = set(query.split())
    ranked = []
    for name, terms in _search_terms().items():
        rank = max(3 if term == query else 2 if query in term
                   else int(tokens <= set(term.split())) for term in terms)
        if rank:
            ranked.append((-rank, _terms(name) != query, name))
    return [name for _, _, name in sorted(ranked)]


def nearest_variants(text: str, *, limit: int = 3) -> tuple[str, ...]:
    """Suggest registered IDs without resolving a misspelled definition."""
    query = _terms(text)
    if not query:
        return ()
    matches = matching_concept_variants(text)
    tokens = set(query.split())
    remaining = sorted(
        registered_variant_ids() - set(matches),
        key=lambda name: (
            -int(set(_terms(name).split()) <= tokens),
            -SequenceMatcher(None, query, _terms(name)).ratio(), name,
        ),
    )
    return tuple((matches + remaining)[:limit])


class UnregisteredDefinitionError(ValueError):
    """An exact definition ID was requested and could not be resolved."""

    reason_code = "unregistered_definition"

    def __init__(self, identifier: str):
        self.identifier = identifier
        self.suggestions = nearest_variants(identifier)
        super().__init__(
            f"unknown concept_id: {identifier}. Registered variants: "
            + ", ".join(self.suggestions)
        )
