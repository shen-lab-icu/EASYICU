"""Synthetic inputs for native Pi review and hosted freeze tests."""

import json

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.review_checkpoint import REQUIRED, pending
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.schema import ResearchContext

BUILD = "pe_data_build_table"
ARGS = {"name": "review", "population": {"age_min": 40}, "concepts": [{"key": "age"}]}
DRAFT = {
    "idea_id": "finding",
    "discovery_db": "eicu",
    "population": {"age_min": 40},
    "outcome": {"key": "age"},
    "covariates": [],
    "kind": "descriptive",
    "method": {
        "tool": "pe_methods_describe",
        "arguments": {
            "table_path": "tables/finding.parquet",
            "model": {
                "group_by": "age",
                "group_levels": [40, 60],
                "variables": ["age"],
            },
        },
    },
}


@pytest.fixture
def native_review_context(tmp_path, monkeypatch):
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


def pause(ctx, tool=BUILD, args=ARGS):
    result = dispatch_recorded(tool, args, ctx)
    assert result.get("error_code") == REQUIRED
    assert result["guard"] == "passed"
    return pending(ctx.private_dir)


def write_review_artifact(ctx, path, data):
    artifact = ctx.workspace / path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(
        data if isinstance(data, str) else json.dumps(data), encoding="utf-8"
    )
    return artifact


def synthetic_research_context(*variables, **changes):
    cohort = {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100}
    cohort.update(changes.pop("cohort", {}))
    return ResearchContext.model_validate(
        {
            "research_question": "How do the observed groups differ?",
            "cohort": cohort,
            "variables": [{"dtype": "float64", **v} for v in variables],
            **changes,
        }
    )


def write_analysis_script(ctx, text, context=None):
    write_review_artifact(ctx, "code/analysis.py", text)
    return {
        "script_path": "code/analysis.py",
        **({"context": context.model_dump(mode="json")} if context else {}),
    }
