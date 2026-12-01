"""Shared synthetic fixtures for native cohort review and approval."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.review_checkpoint import REQUIRED, pending, transact
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.research_agent.canonical_json import canonical_sha256

BUILD = "pe_data_build_table"
EXPORT = "pe_export_package"
ARGS = {"name": "review", "population": {"age_min": 40}, "concepts": [{"key": "age"}]}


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


@pytest.fixture
def context(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir(mode=0o700)
    pd.DataFrame(
        {"patientunitstayid": range(100, 144), "age": range(36, 80)}
    ).to_parquet(source / "patient.parquet", index=False)
    entry = SnapshotEntry(
        snapshot_id="review-synthetic",
        database="eicu",
        release="synthetic",
        restriction="synthetic",
        role="evolve",
        path=str(source),
        manifest=input_hashes(source),
    )
    registry = tmp_path / "snapshots.json"
    registry.write_text(json.dumps([entry.model_dump()]))
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "baseline"))
    work = tmp_path / "work"
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    return ToolContext(
        "pi-synthetic-review",
        "synthetic-review",
        work,
        {
            "database": "eicu",
            "path": str(source),
            "format": "parquet",
            "binding": "evaluator_snapshot",
            "snapshot_id": entry.snapshot_id,
            "registry_entry_sha256": canonical_sha256(entry.model_dump()),
        },
        EngineConfig(engine="pi"),
        work / "guard_log.jsonl",
        private_dir=private,
        review_mode="interactive",
    )


def decide(ctx, decision):
    return {"code": transact(ctx, decision=decision).get("error_code")}


def confirm(ctx, digest):
    return decide(ctx, {"action": "confirm", "digest": digest})


def pause(ctx, tool=BUILD, args=ARGS):
    result = dispatch_recorded(tool, args, ctx)
    assert result.get("error_code") == REQUIRED
    assert result["guard"] == "passed"
    return pending(ctx.private_dir)


def bind_fixture(ctx):
    registry = Path(os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"])
    (entry,) = json.loads(registry.read_bytes())
    entry["manifest"] = input_hashes(Path(ctx.source["path"]))
    registry.write_text(json.dumps([entry]))
    return replace(
        ctx, source=ctx.source | {"registry_entry_sha256": canonical_sha256(entry)}
    )
