"""Inspect nodes in a strict provider schema with shared definitions."""

from typing import Any


def resolve_local_schema(schema: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    """Follow pure references to named definitions in the root schema."""
    visited: set[str] = set()
    while "$ref" in node:
        reference = node["$ref"]
        assert set(node) == {"$ref"}, "schema reference has sibling keywords"
        prefix = "#/$defs/"
        assert isinstance(reference, str) and reference.startswith(prefix), "expected a local definition reference"
        name = reference.removeprefix(prefix)
        assert name and not any(char in name for char in "/~%"), "expected a direct definition reference"
        assert name not in visited, f"cyclic schema reference: {reference}"
        visited.add(name)
        definitions = schema.get("$defs", {})
        assert name in definitions, f"missing schema definition: {reference}"
        node = definitions[name]
    return node
