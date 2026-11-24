"""Search the definitions shipped by the EasyICU concept dictionary."""

from __future__ import annotations

from typing import Any

from .clinical_contracts import load_clinical_contracts
from .databases.profiles import iter_database_profiles
from .databases.research_capabilities import research_capability_profile
from .resources import (
    UnregisteredDefinitionError,
    matching_concept_variants,
    registered_definition,
)

__all__ = ["UnregisteredDefinitionError", "search", "show"]


def show(concept_or_variant_id: str) -> dict[str, Any]:
    """Return the exact registered variant and its schema-level availability.

    Registered dictionary keys are the variant IDs, including separately
    registered alternatives. Availability describes mappings and derivation
    support, independently of coverage in a particular cohort.
    """
    return _describe_variants([concept_or_variant_id.strip()])[0]


def _describe_variants(names: list[str]) -> list[dict[str, Any]]:
    from .research_agent.concept_availability import availability_source_snapshot

    if not names:
        return []
    contracts = load_clinical_contracts()
    rows = []
    for name in names:
        definition = registered_definition(name)
        if definition is None:
            raise UnregisteredDefinitionError(name)
        contract = contracts.get(definition.clinical_contract_id)
        rows.append({
            "variant_id": name,
            "definition": (
                contract.definition if contract and contract.concepts == (name,)
                else definition.description or name
            ),
            "citation": contract.source_id if contract else definition.definition_source,
            "definition_version": definition.definition_version or (contract.version if contract else None),
            "units": list(definition.units or ()),
            "availability": {},
        })
    databases = [profile.key for profile in iter_database_profiles()]
    # The capability owner explicitly supports this inherited demo schema.
    if "miiv_demo" not in databases:
        databases.append("miiv_demo")
    for database in databases:
        profile = research_capability_profile(database)
        with availability_source_snapshot(profile.schema_database):
            for row in rows:
                cell = profile.concept(row["variant_id"])
                row["availability"][database] = {
                    "mapped": cell.mapped,
                    "source_registered": profile.source_registered,
                    "status": cell.derivation_status or ("full" if cell.mapped else "blocked"),
                    "reason_code": cell.derivation_reason_code,
                    "source": cell.source,
                }
    return rows


def search(text: str) -> list[dict[str, Any]]:
    """Search registered IDs, display names and descriptions."""
    return _describe_variants(matching_concept_variants(text))
