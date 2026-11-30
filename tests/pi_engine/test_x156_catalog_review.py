"""Preserve the reviewed constraints in the published tool descriptions."""

import pytest

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.registry import catalog


@pytest.mark.parametrize(
    ("name", "requirement"),
    [
        ("pe_methods_landmark", "Exposure known by then."),
        ("pe_methods_trajectory", "≥2 declared time windows"),
        ("pe_ideas_novelty", "Cite source IDs and verbatim quotes"),
        ("pe_replicate_across_dbs", "in other bound DBs"),
        ("pe_literature_search", "staged offline packet and built-in catalog"),
    ],
)
def test_reviewed_catalog_constraint(name, requirement):
    (tool,) = [row for row in catalog(EngineConfig(engine="pi")) if row["name"] == name]
    assert requirement in tool["description"]
