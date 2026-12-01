"""Native approval and analysis handoff on a synthetic cohort."""

import ast
import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from easyicu.pi_engine import cohort_membership, review_checkpoint, tools_data
from easyicu.pi_engine.methods_ext._survival_table_binding import build_table_key
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import dispatch
from tests.support.cohort_membership_support import (
    ARGS, BUILD, FREEZE, METHOD, PROPOSAL, bind_fixture, confirm, decide, pause,
)
from tests.support.cohort_membership_support import context as context

MISMATCH = "pe_cohort_membership_mismatch"
TABLE = PROPOSAL["method"]["arguments"]["table_path"]
EXTENSION = "pe_methods_ext"
MISSINGNESS = {"method": "missingness_audit", "params": {"table_path": TABLE, "columns": ["age"]}}


@pytest.fixture
def grouped_context(context):
    patient = Path(context.source["path"]) / "patient.parquet"
    pd.DataFrame(
        {
            "patientunitstayid": range(44),
            "age": [40, 60] * 22,
            "gender": ["Female"] * 22 + ["Male"] * 22,
        }
    ).to_parquet(patient, index=False)
    return bind_fixture(context)


GROUPED_BUILD = ARGS | {"concepts": [*ARGS["concepts"], {"key": "sex"}]}
GROUPED_METHOD = PROPOSAL["method"]["arguments"] | {
    "model": {
        "group_by": "sex",
        "group_levels": ["Female", "Male"],
        "variables": [{"column": "age"}],
    }
}


def reverse_approved_table(workspace, path):
    table = workspace / path
    generation = table.stat()
    pd.read_parquet(table).iloc[::-1].to_parquet(table, index=False)
    os.utime(table, ns=(generation.st_atime_ns, generation.st_mtime_ns))


def assert_membership_refusal(result):
    assert result["status"] == "error"
    assert (result.get("error_code"), result["guard"], result["files"]) == (MISMATCH, "blocked", [])


@pytest.mark.parametrize("decision", ["cancel", "confirm"])
def test_other_review_preserves_legacy_approval_requirement(grouped_context, decision):
    context = grouped_context
    assert confirm(context, pause(context, args=GROUPED_BUILD)["digest"]) == {"code": None}
    state = review_checkpoint.load(context.private_dir)
    state["cohort"].pop("membership")
    state.pop("memberships")
    (context.private_dir / review_checkpoint.STATE).write_text(json.dumps(state))

    other = pause(context, args=ARGS | {"name": "secondary"})
    assert decide(context, {"action": decision, "digest": other["digest"]}) == {"code": None}
    assert review_checkpoint.pending(context.private_dir) is None
    assert_membership_refusal(dispatch_recorded(METHOD, GROUPED_METHOD, context))
    assert confirm(context, pause(context, args=GROUPED_BUILD)["digest"]) == {"code": None}
    assert dispatch_recorded(METHOD, GROUPED_METHOD, context)["status"] == "ok"


@pytest.mark.parametrize("field", ["digest", "selector"])
def test_recorded_fit_requires_well_formed_private_proof_digests(grouped_context, field):
    context = grouped_context
    assert confirm(context, pause(context, args=GROUPED_BUILD)["digest"]) == {"code": None}
    assert dispatch_recorded(METHOD, GROUPED_METHOD, context)["status"] == "ok"
    state = review_checkpoint.load(context.private_dir)
    path = context.private_dir / review_checkpoint.STATE
    for invalid in (True, 123, None, "", "abc", "z" * 64):
        state["memberships"][TABLE]["membership"][field] = invalid
        path.write_text(json.dumps(state))
        assert_membership_refusal(dispatch_recorded(METHOD, GROUPED_METHOD, context))


def test_extension_refuses_reordered_approved_table(context):
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    assert dispatch_recorded(EXTENSION, MISSINGNESS, context)["status"] == "ok"
    reverse_approved_table(context.workspace, TABLE)
    assert_membership_refusal(dispatch_recorded(EXTENSION, MISSINGNESS, context))


def test_extension_checks_its_training_table_as_well_as_its_analysis_table(grouped_context):
    context = grouped_context
    assert confirm(context, pause(context, args=GROUPED_BUILD)["digest"]) == {"code": None}
    training_build = GROUPED_BUILD | {"name": "training"}
    assert confirm(context, pause(context, args=training_build)["digest"]) == {"code": None}
    training = "tables/training.parquet"
    reverse_approved_table(context.workspace, training)
    args = {"method": "feature_attribution", "params": {
        "table_path": TABLE, "training_table_path": training, "features": ["age"],
        "target": "sex", "tree": "DecisionTreeRegressor",
    }}
    assert_membership_refusal(dispatch_recorded(EXTENSION, args, context))


def test_extension_checks_approved_table_referenced_by_opaque_build_key(context):
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    key = build_table_key(read_analysis(context)["tables"][TABLE])
    reverse_approved_table(context.workspace, TABLE)
    args = {"method": "event_time_reconciliation", "params": {"table_path": key, "model": {
        "event_column": "status", "time_column": "followup", "event_levels": [0, 1],
        "censored_level": 0,
    }}}
    assert_membership_refusal(dispatch_recorded(EXTENSION, args, context))


@pytest.mark.parametrize("change", ["contents", "registration"])
def test_confirmation_rechecks_live_source_scope_before_publication(context, monkeypatch, change):
    card = pause(context)
    load_column = tools_data._load_column

    def load_then_change_source(*args, **kwargs):
        column = load_column(*args, **kwargs)
        if change == "contents":
            source = Path(context.source["path"]) / "patient.parquet"
            pd.read_parquet(source).assign(unused=1).to_parquet(source, index=False)
            assert bind_fixture(context).source != context.source
        else:
            registry = Path(os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"])
            entries = json.loads(registry.read_bytes())
            entries[0]["release"] = "synthetic-revision"
            registry.write_text(json.dumps(entries))
        return column

    monkeypatch.setattr(tools_data, "_load_column", load_then_change_source)
    assert confirm(context, card["digest"]) == {"code": MISMATCH}
    assert not (context.workspace / TABLE).exists()


@pytest.mark.parametrize("invalid_member", ["duplicate", "blank", "missing"])
def test_invalid_selected_members_are_refused_before_concept_extraction(context, monkeypatch, invalid_member):
    card = pause(context)
    select = tools_data._select_stays
    load_column = tools_data._load_column
    concept_reads = []

    def select_invalid_members(*args):
        members, flow = select(*args)
        invalid = {"duplicate": members[1], "blank": "", "missing": None}
        return [invalid[invalid_member], *members[1:]], flow

    def observe_column_load(*args, **kwargs):
        concept_reads.append(True)
        return load_column(*args, **kwargs)

    monkeypatch.setattr(tools_data, "_select_stays", select_invalid_members)
    monkeypatch.setattr(tools_data, "_load_column", observe_column_load)
    assert confirm(context, card["digest"]) == {"code": MISMATCH}
    assert not concept_reads
    assert not (context.workspace / TABLE).exists()


def test_membership_tests_import_fixtures_from_support_modules():
    imports = ast.walk(ast.parse(Path(__file__).read_text()))
    assert not any(
        isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1].startswith("test_")
        for node in imports
    )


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


def test_frozen_build_and_methods_keep_proof_private(grouped_context):
    context, args = grouped_context, GROUPED_METHOD
    proposal = PROPOSAL | {
        "exposure": {"key": "sex"},
        "method": {"tool": METHOD, "arguments": args},
    }
    frozen = pause(context, FREEZE, proposal)
    assert confirm(context, frozen["digest"]) == {"code": None}
    build = pause(replace(context), args=GROUPED_BUILD)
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
