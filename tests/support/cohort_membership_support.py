"""Shared synthetic fixtures for native cohort review and approval."""

import json
import os
from dataclasses import replace
from pathlib import Path

from easyicu.pi_engine.review_checkpoint import transact
from easyicu.pi_engine.tools_data import input_hashes
from easyicu.research_agent.canonical_json import canonical_sha256
from tests.support.pi_review_fixtures import ARGS as ARGS, BUILD as BUILD, pause as pause

EXPORT = "pe_export_package"


FREEZE = "pe_spec_freeze"
METHOD = "pe_methods_describe"
PROPOSAL = {
    "idea_id": "review",
    "discovery_db": "eicu",
    "kind": "descriptive",
    "question": "Age in the synthetic cohort",
    "population": ARGS["population"],
    "outcome": {"key": "age"},
    "covariates": [],
    "method": {
        "tool": METHOD,
        "arguments": {
            "table_path": "tables/review.parquet",
            "model": {
                "group_by": "age",
                "group_levels": [40, 60],
                "variables": [{"column": "age"}],
            },
        },
    },
}


_PROSE = "We checked the synthetic results against aggregate estimates. " * 3
COMPLETE_MANUSCRIPT = (
    "## Abstract\n\n"
    + "".join(
        f"**{label}:** {_PROSE}\n\n"
        for label in ("Background", "Methods", "Results", "Conclusions")
    )
    + "".join(
        f"## {section}\n\n{_PROSE}\n\n"
        for section in ("Methods", "Results", "Discussion", "Conclusion")
    )
)


def write_synthetic_manuscript(manuscript, text=COMPLETE_MANUSCRIPT):
    import pymupdf

    manuscript.mkdir(exist_ok=True)
    (manuscript / "manuscript.md").write_text(text)
    with pymupdf.open() as document:
        document.new_page()
        document.save(manuscript / "manuscript.pdf")
    (manuscript / "references.bib").write_text("")


def decide(ctx, decision):
    return {"code": transact(ctx, decision=decision).get("error_code")}


def confirm(ctx, digest):
    return decide(ctx, {"action": "confirm", "digest": digest})


def bind_fixture(ctx):
    registry = Path(os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"])
    (entry,) = json.loads(registry.read_bytes())
    entry["manifest"] = input_hashes(Path(ctx.source["path"]))
    registry.write_text(json.dumps([entry]))
    return replace(
        ctx, source=ctx.source | {"registry_entry_sha256": canonical_sha256(entry)}
    )
