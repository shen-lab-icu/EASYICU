"""Native approval and analysis handoff on a synthetic cohort."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from easyicu.pi_engine import cohort_membership, review_checkpoint, tools_data
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.registry import dispatch
from test_planlock_resume import FREEZE, METHOD, PROPOSAL, bind_fixture
from test_review_checkpoint import ARGS, BUILD, confirm, context as context, pause

MISMATCH = "pe_cohort_membership_mismatch"
TABLE = PROPOSAL["method"]["arguments"]["table_path"]


def change_selection(monkeypatch, change):
    select = tools_data._select_stays

    def changed(*args):
        members, flow = select(*args)
        if change == "replace":
            # This synthetic source row exists but failed the approved age filter.
            return [100, *members[1:]], flow
        return members[::-1], flow

    monkeypatch.setattr(tools_data, "_select_stays", changed)


@pytest.mark.parametrize("change", ["replace", "reorder"])
@pytest.mark.parametrize("tool", [BUILD, FREEZE])
def test_confirmation_rejects_membership_drift(context, monkeypatch, tool, change):
    card = pause(context, tool, ARGS if tool == BUILD else PROPOSAL)
    change_selection(monkeypatch, change)
    assert confirm(context, card["digest"]) == {"code": MISMATCH}
    assert not (context.workspace / TABLE).exists()
    assert not (context.workspace / "results/specs/review.json").exists()
    assert review_checkpoint.pending(context.private_dir) is None


@pytest.mark.parametrize("change", ["replace", "reorder", "selector", "source"])
def test_frozen_membership_binds_later_build(context, monkeypatch, change):
    frozen = pause(context, FREEZE, PROPOSAL)
    assert confirm(context, frozen["digest"]) == {"code": None}
    args = ARGS
    if change == "selector":
        args = ARGS | {"population": ARGS["population"] | {"age_max": 99}}
    elif change == "source":
        patient = Path(context.source["path"]) / "patient.parquet"
        frame = pd.read_parquet(patient).assign(unused=1)
        frame.to_parquet(patient, index=False)
        context = bind_fixture(context)
    else:
        change_selection(monkeypatch, change)
    result = dispatch_recorded(BUILD, args, replace(context))
    assert result["error_code"] == MISMATCH
    assert not (context.workspace / TABLE).exists()
    assert review_checkpoint.pending(context.private_dir) is None


@pytest.mark.parametrize("change", ["missing", "blank", "partial"])
def test_pending_approval_without_complete_proof_cannot_publish(context, change):
    pause(context)
    path = context.private_dir / review_checkpoint.STATE
    state = review_checkpoint.load(context.private_dir)
    item = state["pending"]
    if change == "missing":
        item.pop("membership", None)
    elif change == "blank":
        item["membership"] = ""
    else:
        item["membership"] = {"path": TABLE}
    path.write_text(json.dumps(state))
    card = review_checkpoint.pending(context.private_dir)
    assert confirm(context, card["digest"]) == {"code": MISMATCH}
    assert not (context.workspace / TABLE).exists()


@pytest.mark.parametrize(
    "change", ["replace", "reorder", "symlink", "hardlink", "fifo"]
)
def test_approved_analysis_refuses_changed_artifact(context, change):
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    table = context.workspace / TABLE
    if change in {"replace", "reorder"}:
        frame = pd.read_parquet(table)
        if change == "replace":
            frame.loc[frame.index[0], "patientunitstayid"] = 100
        else:
            frame = frame.iloc[::-1]
        frame.to_parquet(table, index=False)
    else:
        moved = table.with_suffix(".backup")
        table.rename(moved)
        if change == "symlink":
            table.symlink_to(moved)
        elif change == "hardlink":
            table.hardlink_to(moved)
        else:
            os.mkfifo(table)
    args = PROPOSAL["method"]["arguments"] | {"table_path": "./" + TABLE}
    result = dispatch_recorded(METHOD, args, replace(context))
    assert (result.get("error_code"), result["guard"], result["files"]) == (
        MISMATCH,
        "blocked",
        [],
    )


def test_frozen_build_and_methods_keep_proof_private(context):
    patient = Path(context.source["path"]) / "patient.parquet"
    pd.DataFrame(
        {
            "patientunitstayid": range(44),
            "age": [40, 60] * 22,
            "gender": ["Female"] * 22 + ["Male"] * 22,
        }
    ).to_parquet(patient, index=False)
    context = bind_fixture(context)
    args = PROPOSAL["method"]["arguments"] | {
        "model": {
            "group_by": "sex",
            "group_levels": ["Female", "Male"],
            "variables": [{"column": "age"}],
        }
    }
    proposal = PROPOSAL | {
        "exposure": {"key": "sex"},
        "method": {"tool": METHOD, "arguments": args},
    }
    frozen = pause(context, FREEZE, proposal)
    assert confirm(context, frozen["digest"]) == {"code": None}
    build = pause(
        replace(context), args=ARGS | {"concepts": [*ARGS["concepts"], {"key": "sex"}]}
    )
    result = review_checkpoint.transact(
        context, decision={"action": "confirm", "digest": build["digest"]}
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")
    # A later approval for another table must not replace the first table's proof.
    other = pause(context, args=ARGS | {"name": "secondary"})
    assert confirm(context, other["digest"]) == {"code": None}
    analysis = dispatch_recorded(METHOD, args, replace(context))
    baseline = dispatch(METHOD, args, replace(context, review_mode="off"))
    assert analysis["status"] == baseline["status"] == "ok"
    assert analysis["guard"] == baseline["guard"]
    authority = review_checkpoint.load(context.private_dir)["memberships"][TABLE]
    digest = authority["membership"]["digest"]
    for value in (frozen, build, result, other, analysis):
        assert digest not in json.dumps(value)
    for path in (
        "guard_log.jsonl",
        "receipts/discovery.jsonl",
        "results/cohort_flow_review.json",
    ):
        assert digest not in (context.workspace / path).read_text()
    for receipt in (context.workspace / "receipts").glob("*.json"):
        assert digest not in receipt.read_text()
    table = context.workspace / TABLE
    frame = pd.read_parquet(table)
    frame.iloc[::-1].to_parquet(table, index=False)
    assert dispatch_recorded(METHOD, args, context)["error_code"] == MISMATCH


def test_missing_approved_binding_requires_a_new_review(context):
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    path = context.private_dir / review_checkpoint.STATE
    state = review_checkpoint.load(context.private_dir)
    state["cohort"].pop("membership")
    state.pop("memberships")
    path.write_text(json.dumps(state))
    result = dispatch_recorded(METHOD, PROPOSAL["method"]["arguments"], context)
    assert result["error_code"] == MISMATCH
    assert confirm(context, pause(context)["digest"]) == {"code": None}


@pytest.mark.parametrize("age_min", [76, 100])
def test_valid_small_and_empty_cohorts_pass_the_guard(context, age_min):
    card = pause(context, args=ARGS | {"population": {"age_min": age_min}})
    result = review_checkpoint.transact(
        context, decision={"action": "confirm", "digest": card["digest"]}
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")


@pytest.mark.parametrize(
    "members",
    [[1, 1.0], [None], [""], ["  "], [True], [1.5], [pd.Timestamp("2020-01-01")]],
)
def test_proof_refuses_invalid_or_ambiguous_members(members):
    assert cohort_membership.proof(TABLE, {}, members) is None


def test_proof_preserves_empty_selection_and_normalizes_integral_float():
    assert cohort_membership.proof(TABLE, {}, [1, 2]) == cohort_membership.proof(
        TABLE, {}, [1.0, 2.0]
    )
    assert cohort_membership.proof(TABLE, {}, []) is not None
