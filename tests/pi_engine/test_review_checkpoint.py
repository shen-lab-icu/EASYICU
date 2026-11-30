"""Synthetic native PI checkpoint, operator restart and refusal contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine import review_checkpoint
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.reproducible_project import ARCHIVE
from easyicu.pi_engine.review_checkpoint import REFUSED, REQUIRED, STATE, operator
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.pi_engine.tools_results import _EXPORT_RECEIPT, _EXPORT_RESULTS
from easyicu.research_agent.canonical_json import canonical_sha256

BUILD = "pe_data_build_table"
EXPORT = "pe_export_package"
ARGS = {"name": "review", "population": {"age_min": 40}, "concepts": [{"key": "age"}]}
LAUNCHER = Path(__file__).resolve().parents[2] / "tools/pi_engine/launch_pi.py"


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
    )


def launch(ctx, decision=None):
    text = json.dumps(decision) if decision is not None else ""
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "review", str(ctx.workspace.parent)],
        cwd=LAUNCHER.parents[2],
        input=text,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def confirm(ctx, digest):
    return operator(ctx.private_dir, {"action": "confirm", "digest": digest})


def pause(ctx, tool=BUILD, args=ARGS):
    result = dispatch_recorded(tool, args, ctx)
    assert result.get("error_code") == REQUIRED
    assert result["guard"] == "passed"
    return operator(ctx.private_dir)


def flow_totals(card):
    return [row[3] for row in card["flow"]["rows"] if type(row[3]) is int]


def test_edit_changes_digest_and_restarts_exact_build(context):
    table = context.workspace / "tables/review.parquet"
    first = pause(context)
    assert not table.exists()
    assert first["kind"] == "cohort"
    assert any(item.startswith("age@") for item in first["definition"])
    assert first["outputs"] == ["ZIP", "figures", "tables", "manuscript"]
    assert first["flow"]["rows"][1][2] == "<10"
    assert all(value % 10 == 0 for value in flow_totals(first))
    assert "patientunitstayid" not in json.dumps(first)
    assert confirm(context, "b" * 64) == {"code": REFUSED}
    assert launch(
        context,
        {
            "action": "edit",
            "digest": first["digest"],
            "changes": {"population": {"age_min": 60}},
        },
    ) == {"code": REQUIRED}
    amended = launch(context)
    assert amended["digest"] != first["digest"]
    assert amended["eligibility"]["age_min_years"] == 60
    assert flow_totals(amended) != flow_totals(first)
    assert confirm(context, first["digest"]) == {"code": REFUSED}
    assert not table.exists()
    assert launch(context, {"action": "confirm", "digest": amended["digest"]}) == {
        "code": None
    }
    assert table.is_file()
    assert operator(context.private_dir) is None
    assert confirm(context, amended["digest"]) == {"code": REFUSED}


def test_expired_and_other_workspace_approval_refused(context, monkeypatch):
    first = pause(context)
    other = context.private_dir.parent / "other"
    other.mkdir()
    (other / STATE).write_bytes((context.private_dir / STATE).read_bytes())
    assert operator(other, {"action": "confirm", "digest": first["digest"]}) == {
        "code": REFUSED
    }
    later = review_checkpoint.time() + 86401
    monkeypatch.setattr(review_checkpoint, "time", lambda: later)
    assert confirm(context, first["digest"]) == {"code": REFUSED}
    assert not (context.workspace / "tables/review.parquet").exists()


def test_first_dispatch_provisions_private_review_storage(context):
    context.private_dir.rmdir()
    invalid = dispatch_recorded("pe_concepts_get", {}, context)
    assert invalid["error_code"] == "pe_invalid_arguments"
    assert pause(context)["kind"] == "cohort"


def test_explicit_protocol_freeze_uses_eligibility_preview(context):
    proposal = {
        "idea_id": "review",
        "discovery_db": "eicu",
        "population": {"age_min": 40},
        "outcome": {"key": "age"},
        "covariates": [],
        "kind": "descriptive",
        "question": "Age in the synthetic cohort",
        "method": {
            "tool": "pe_methods_describe",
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
    first = pause(context, "pe_spec_freeze", proposal)
    frozen = context.workspace / "results/specs/review.json"
    assert first["kind"] == "cohort" and first["flow"]["rows"]
    assert not frozen.exists()
    assert confirm(context, first["digest"]) == {"code": None}
    assert frozen.is_file()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"action": "confirm"},
        {"action": "confirm", "digest": ""},
        {"action": "confirm", "digest": "current", "changes": {}},
        {"action": "edit", "digest": "current"},
        {"action": "edit", "digest": "current", "changes": {}},
        {"action": "edit", "digest": "current", "changes": {"name": "other"}},
        {"action": "cancel", "digest": "current"},
    ],
)
def test_bad_decisions_leave_pending_untouched(context, bad):
    first = pause(context)
    assert operator(
        context.private_dir,
        {
            key: first["digest"] if value == "current" else value
            for key, value in bad.items()
        },
    ) == {"code": REFUSED}
    assert operator(context.private_dir) == first
    assert not (context.workspace / "tables/review.parquet").exists()


@pytest.mark.parametrize("mode", ["json", "blank", "symlink", "fifo", "hardlink"])
def test_bad_checkpoint_storage_refuses(context, mode):
    state = context.private_dir / STATE
    other = context.workspace / "untrusted"
    if mode in {"json", "blank"}:
        state.write_text('{"pending":' if mode == "json" else "")
    elif mode == "symlink":
        state.symlink_to(other)
    elif mode == "hardlink":
        other.write_text("{}")
        os.link(other, state)
    else:
        os.mkfifo(state)
    assert dispatch_recorded(BUILD, ARGS, context)["error_code"] == REFUSED
    assert operator(context.private_dir) == {"code": REFUSED}


def test_export_pauses_before_files_are_published(context):
    assert dispatch_recorded(EXPORT, {}, context)["error_code"] == REFUSED
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    result = dispatch_recorded(
        "pe_results_record",
        {"question": "Synthetic cohort", "database": "eicu"},
        context,
    )
    assert result["status"] == "ok"
    manuscript = context.workspace / "manuscript"
    manuscript.mkdir(exist_ok=True)
    (manuscript / "manuscript.md").write_text("Synthetic cohort.")
    (manuscript / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (manuscript / "references.bib").write_text("")
    archive = context.workspace / ARCHIVE
    archive.write_bytes(b"prior synthetic archive")
    checkpoint = pause(context, EXPORT, {})
    assert checkpoint["kind"] == "export"
    assert not (context.workspace / _EXPORT_RECEIPT).exists()
    assert not (context.workspace / _EXPORT_RESULTS).exists()
    assert archive.read_bytes() == b"prior synthetic archive"
    (manuscript / "manuscript.md").write_text("Revised synthetic cohort.")
    assert confirm(context, checkpoint["digest"]) == {"code": REFUSED}
    assert not (context.workspace / _EXPORT_RECEIPT).exists()
    assert archive.read_bytes() == b"prior synthetic archive"
    edited = operator(context.private_dir)
    assert edited["digest"] != checkpoint["digest"]
    assert confirm(context, edited["digest"]) == {"code": None}
    assert (context.workspace / _EXPORT_RECEIPT).is_file()
    assert (context.workspace / _EXPORT_RESULTS).is_file()
