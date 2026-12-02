"""Completed, guarded Pi analysis remains fixed across a planner amendment."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from easyicu.pi_engine import registry, review_checkpoint as review
from easyicu.pi_engine.receipts import dispatch_recorded
from tests.support.cohort_membership_support import (
    ARGS,
    BUILD,
    FREEZE,
    METHOD,
    PROPOSAL,
    bind_fixture,
    pause,
)
from tests.support.node import run_node

LITERATURE = "pe_literature_search"
JOURNAL = "receipts/analysis_calls.json"
PREDECESSOR = "results/specs/review.json"
AMENDMENT = "results/specs/additional-summary.json"
LEDGER = "results/ideas/ledger.jsonl"


def approve(ctx, tool, args):
    card = pause(ctx, tool, published_amendment(args) if tool == FREEZE else args)
    result = review.transact(
        ctx, decision={"action": "confirm", "digest": card["digest"]}
    )
    assert (result.get("error_code"), result["guard"]) == (None, "passed")
    return result


@pytest.fixture
def completed_study(context):
    pd.DataFrame(
        {
            "patientunitstayid": range(44),
            "age": [40, 60] * 22,
            "gender": ["Female"] * 22 + ["Male"] * 22,
        }
    ).to_parquet(Path(context.source["path"]) / "patient.parquet", index=False)
    context = bind_fixture(context)
    literature = dispatch_recorded(LITERATURE, {"query": "STROBE"}, context)
    assert "strobe_2007" in literature["data"]["citations"]
    original_method = PROPOSAL["method"]["arguments"] | {
        "model": {
            "group_by": "sex",
            "group_levels": ["Female", "Male"],
            "variables": [{"column": "age", "summary": "mean_sd"}],
        }
    }
    predecessor = PROPOSAL | {
        "exposure": {"key": "sex"},
        "method": {"tool": METHOD, "arguments": original_method},
    }
    original = approve(context, FREEZE, predecessor)
    build = pause(
        context, args=ARGS | {"concepts": [*ARGS["concepts"], {"key": "sex"}]}
    )
    assert (
        review.transact(
            context, decision={"action": "confirm", "digest": build["digest"]}
        )["status"]
        == "ok"
    )
    result = dispatch_recorded(
        METHOD,
        dict(original_method, idea_id="review", spec_hash=original["data"]["sha256"]),
        context,
    )
    assert result.get("error_code") is None
    assert result["guard"] in {"passed", "redacted"}
    return context, result, predecessor


def proposed_amendment(completed_study):
    ctx, result, predecessor = completed_study
    request = result["data"].get("revision_request")
    assert request is not None and request["agent"] == "planner"
    assert request["revision"]["literature_keys"] == ["strobe_2007"]
    original_method = predecessor["method"]["arguments"]
    args = original_method | {
        "model": original_method["model"]
        | {"variables": [{"column": "age", "summary": "median_iqr"}]}
    }
    return ctx, predecessor | {
        "idea_id": "additional-summary",
        "amends": request["amends"],
        "revision": deepcopy(request["revision"]),
        "method": {"tool": METHOD, "arguments": args},
    }


def published_amendment(amendment):
    fields = amendment.copy()
    if "revision" in fields:
        method = fields["method"]
        arguments = method["arguments"] | {"revision": fields.pop("revision")}
        fields["method"] = method | {"arguments": arguments}
    return fields


def test_planner_amendment_passes_pinned_pi_argument_validation(completed_study):
    ctx, amendment = proposed_amendment(completed_study)
    tool = next(tool for tool in registry.catalog(ctx.config) if tool["name"] == FREEZE)
    request = published_amendment(amendment)
    node_app = (
        Path(__file__).resolve().parents[2]
        / "src/easyicu/webserver/pi_copilot/node_app"
    )
    process = run_node(
        "node",
        """import { validateToolArguments } from "@earendil-works/pi-ai";
           const { tool, args } = JSON.parse(process.argv[1]);
           const parsed = validateToolArguments(tool, { name: tool.name, arguments: args });
           if (JSON.stringify(parsed.method.arguments.revision) !== JSON.stringify(args.method.arguments.revision)) process.exit(1);""",
        json.dumps(dict(tool=tool, args=request)),
        cwd=node_app,
        module=True,
    )
    assert process.returncode == 0, process.stderr


def test_revision_freezes_a_new_protocol_and_preserves_completed_bytes(completed_study):
    ctx, amendment = proposed_amendment(completed_study)
    predecessor = ctx.workspace / PREDECESSOR
    journal = ctx.workspace / JOURNAL
    table = ctx.workspace / amendment["method"]["arguments"]["table_path"]
    original_bytes = predecessor.read_bytes(), journal.read_bytes(), table.read_bytes()
    confirmed = approve(ctx, FREEZE, amendment)
    assert (ctx.workspace / AMENDMENT).is_file()
    with (ctx.workspace / LEDGER).open() as stream:
        events = [json.loads(line) for line in stream]
    assert events[-1]["event"] == "deviation"
    assert events[-1]["amends"] == "review"
    assert events[-1]["spec_hash"] == confirmed["data"]["sha256"]
    assert (
        predecessor.read_bytes(),
        journal.read_bytes(),
        table.read_bytes(),
    ) == original_bytes


def test_revision_runs_only_its_remaining_method(completed_study):
    ctx, amendment = proposed_amendment(completed_study)
    journal = ctx.workspace / JOURNAL
    prior = json.loads(journal.read_bytes())
    confirmed = approve(ctx, FREEZE, amendment)
    result = confirmed["data"]
    next_call = result["remaining_work"]
    binding = dict(idea_id=next_call["idea_id"], spec_hash=result["sha256"])
    repeated = dispatch_recorded(
        METHOD, completed_study[2]["method"]["arguments"] | binding, ctx
    )
    assert repeated.get("error_code") == "revision_remaining_work_only"
    assert json.loads(journal.read_bytes()) == prior

    args = amendment["method"]["arguments"] | binding
    assert dispatch_recorded(next_call["tool"], args, ctx)["status"] == "ok"
    appended = json.loads(journal.read_bytes())
    assert appended["analyses"][:-1] == prior["analyses"]
    assert len(appended["analyses"]) == len(prior["analyses"]) + 1
    retry = dispatch_recorded(next_call["tool"], args, ctx)
    assert retry.get("error_code") == "revision_remaining_work_only"
    assert json.loads(journal.read_bytes()) == appended


def test_revision_method_identified_by_hash_only_runs_once(completed_study):
    ctx, amendment = proposed_amendment(completed_study)
    confirmed = approve(ctx, FREEZE, amendment)
    tool = confirmed["data"]["remaining_work"]["tool"]
    args = amendment["method"]["arguments"] | {"spec_hash": confirmed["data"]["sha256"]}
    journal, ledger = ctx.workspace / JOURNAL, ctx.workspace / LEDGER
    before = journal.read_bytes()

    result = dispatch_recorded(tool, args, ctx)
    assert result["status"] == "ok"
    assert result["guard"] in {"passed", "redacted"}
    completed = journal.read_bytes(), ledger.read_bytes()
    assert completed[0] != before

    retry = dispatch_recorded(tool, args, ctx)
    assert retry.get("error_code") == "revision_remaining_work_only"
    assert (journal.read_bytes(), ledger.read_bytes()) == completed


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("run_ref", "different-run", "cross_run"),
        ("receipt_ref", "previous-receipt", "stale_receipt"),
        ("literature_keys", ["unverified_article"], "unverified_literature"),
        ("literature_keys", [""], "unverified_literature"),
        ("literature_keys", ["strobe_2007", "strobe_2007"], "unverified_literature"),
        ("completed", ["different-step"], "completed_step_changed"),
        ("completed", None, "invalid_discovery_spec"),
        ("completed", [], "invalid_discovery_spec"),
    ],
)
def test_revision_requires_verified_receipt_fields(
    completed_study, field, value, reason
):
    ctx, amendment = proposed_amendment(completed_study)
    amendment["revision"][field] = value
    expected = reason if reason == "invalid_discovery_spec" else f"revision_{reason}"
    before = (ctx.workspace / JOURNAL).read_bytes()
    result = dispatch_recorded(FREEZE, published_amendment(amendment), ctx)
    assert result.get("error_code") == expected
    assert not (ctx.workspace / AMENDMENT).exists()
    assert (ctx.workspace / JOURNAL).read_bytes() == before
    assert review.pending(ctx.private_dir) is None


def test_revision_refuses_a_receipt_from_another_run(completed_study, tmp_path):
    ctx, amendment = proposed_amendment(completed_study)
    workspace, private = tmp_path / "another-work", tmp_path / "another-private"
    workspace.mkdir()
    private.mkdir()
    another_run = replace(
        ctx,
        workspace=workspace,
        private_dir=private,
        guard_log=workspace / "guard.log",
        run_id="another-run",
    )
    approve(another_run, FREEZE, completed_study[2])
    result = dispatch_recorded(FREEZE, published_amendment(amendment), another_run)
    assert result.get("error_code") == "revision_cross_run"
    assert not (workspace / AMENDMENT).exists()


def test_interactive_amendment_offers_review_and_preserves_completed_analysis(
    completed_study,
):
    ctx, amendment = proposed_amendment(completed_study)
    del amendment["revision"]
    journal = ctx.workspace / JOURNAL
    completed = journal.read_bytes()
    card = pause(ctx, FREEZE, amendment)
    assert not (ctx.workspace / AMENDMENT).exists()
    assert journal.read_bytes() == completed
    result = review.transact(
        ctx, decision={"action": "confirm", "digest": card["digest"]}
    )
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert "remaining_work" not in result["data"]
    assert (ctx.workspace / AMENDMENT).is_file()
    assert journal.read_bytes() == completed


@pytest.mark.parametrize("change", ["seal", "journal", "truncated_journal"])
def test_revision_refuses_receipts_after_approved_evidence_changes(
    completed_study, change
):
    ctx, amendment = proposed_amendment(completed_study)
    if change == "seal":
        approve(ctx, BUILD, ARGS | {"name": "secondary"})
    else:
        journal = ctx.workspace / JOURNAL
        journal.write_bytes(
            journal.read_bytes() + b" " if change == "journal" else b"{"
        )
    reason = (
        review.INPUT_MISMATCH
        if change == "truncated_journal"
        else "revision_stale_receipt"
    )
    assert (
        dispatch_recorded(FREEZE, published_amendment(amendment), ctx).get("error_code")
        == reason
    )
    assert not (ctx.workspace / AMENDMENT).exists()


@pytest.mark.parametrize("change", ["method", "population", "completed_order"])
def test_revision_refuses_to_rewrite_completed_work(completed_study, change):
    ctx, amendment = proposed_amendment(completed_study)
    if change == "method":
        amendment["method"] = completed_study[2]["method"]
    elif change == "population":
        amendment["population"] = amendment["population"] | {"age_min": 45}
    else:
        completed = amendment["revision"]["completed"]
        amendment["revision"]["completed"] = ["prior-step", *completed]
    assert (
        dispatch_recorded(FREEZE, published_amendment(amendment), ctx).get("error_code")
        == "revision_completed_step_changed"
    )
    assert not (ctx.workspace / AMENDMENT).exists()
