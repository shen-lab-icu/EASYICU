import inspect
import json
import os
from pathlib import Path

import pytest

from tools.evo import edits, runner
from tools.evo.oracle import BudgetedOracle


def candidate(name="alpha", item="EVX01"):
    path = f"skills/{name}.md"
    diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-before\n+fixed\n"
    return runner.Candidate(diff, [(item, "target")], "synthetic", "fake", "signed")


@pytest.fixture
def scenario(tmp_path):
    source = tmp_path / "skills"
    source.mkdir()
    for name in ("alpha", "beta"):
        (source / (name + ".md")).write_text("before\n")
    root = tmp_path / "root"
    base = edits.init_root(source, None, root)
    applier = edits.GitApplier(["skills/alpha.md", "skills/beta.md"])
    return root, base, applier


def execute(tmp_path, scenario, candidates=None, *, accept=False, **options):
    root, _, applier = scenario
    work = tmp_path / "work"
    log_path = tmp_path / "ledger.jsonl"
    items = ["EVX01", "EVX02", "EVX03"]
    default_tasks = {item: work / "tasks" / item for item in items}
    task_dirs = options.get("tasks", default_tasks)
    probe = (task_dirs["EVX01"] / "original", "target")
    second = (task_dirs["EVX02"] / "second", "target")
    scores = {}

    def run(item, tree, task, out):
        fixed = any(p.read_text() == "fixed\n" for p in (tree / "skills").glob("*.md"))
        scores[out] = {
            "target": fixed or item == "EVX03",
            "stable": not fixed or item != "EVX03",
        }
        return out

    def propose(evidence):
        if candidates is None:
            return [candidate(item=evidence["item_id"])]
        return candidates

    state = tmp_path / "oracle"
    sign = options.pop("signed_manifest", None)
    if sign is None:
        sign = applier.manifest(root)
    opts = {"max_rounds": 1, "signed_manifest": sign, "stub": True, **options}
    # The failing-first run exercises the old implementation where the API permits it.
    supported = inspect.signature(runner.run_rounds).parameters
    result = runner.run_rounds(
        root,
        items,
        run,
        scores.__getitem__,
        lambda *_: {"cause": "window", "signoff_id": "signed"},
        lambda _: runner.ProbeSet(probe, probe, probe, second),
        propose,
        applier,
        BudgetedOracle(lambda *_: (1 if accept else -1, (0, 1)), 3, state),
        work,
        runner.Ledger(log_path),
        audit=lambda _: {},
        **{k: v for k, v in opts.items() if k in supported},
    )
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    journal = state / "queries.jsonl"
    return (
        result,
        rows,
        len(journal.read_text().splitlines()) if journal.exists() else 0,
    )


def test_single_rejection_charges_once(tmp_path, scenario):
    _, rows, charged = execute(tmp_path, scenario)
    assert charged == 1
    assert sum(row["kind"] == "oracle_query" for row in rows) == 1


def test_reproposed_tree_is_not_queried(tmp_path, scenario):
    _, rows, charged = execute(tmp_path, scenario, max_rounds=2)
    assert charged == 1
    assert sum(row["kind"] == "oracle_query" for row in rows) == 1


@pytest.mark.parametrize(("scope", "regressions"), [("probes", 0), ("evolve", 1)])
def test_evolve_regression_is_diagnostic(tmp_path, scenario, scope, regressions):
    result, rows, charged = execute(
        tmp_path, scenario, accept=True, regress_scope=scope
    )
    assert charged == 1 and result.incumbent != scenario[1]
    (probe,) = [row for row in rows if row["kind"] == "probe"]
    assert probe["passed"] is True
    assert probe["evolve_regressions"] == regressions


def test_promotion_verifies_before_updating(tmp_path, scenario, monkeypatch):
    root, base, applier = scenario
    verify = applier.verify

    def verify_after_merge(tree, expected):
        if tree == root and runner._git(root, "rev-parse", "HEAD") != base:
            (root / "skills/alpha.md").write_text("tamper\n")
            (root / "untracked").touch()
        verify(tree, expected)

    monkeypatch.setattr(applier, "verify", verify_after_merge)
    result, rows, _ = execute(tmp_path, scenario, accept=True)
    assert (result.stop_reason, result.incumbent) == ("integrity", base)
    assert runner._git(root, "rev-parse", "HEAD") == base
    assert runner._git(root, "status", "--porcelain") == ""
    assert all(row["kind"] != "promote" for row in rows)


def test_unsigned_incumbent_is_not_recomputed(tmp_path, scenario):
    root, _, applier = scenario
    signed = applier.manifest(root)
    (root / "skills/alpha.md").write_text("tamper\n")
    result, rows, charged = execute(tmp_path, scenario, signed_manifest=signed)
    assert result.stop_reason == "integrity" and charged == 0
    assert [row["kind"] for row in rows] == ["stop"]


def test_signed_manifest_has_no_default():
    assert (
        inspect.signature(runner.run_rounds).parameters["signed_manifest"].default
        is inspect.Parameter.empty
    )


def test_bundle_apply_refusal_falls_back(tmp_path, scenario, monkeypatch):
    _, base, applier = scenario
    apply = applier.apply

    def fail_bundle(root, diff, message):
        if "bundle" in root.parts:
            raise edits.EditRefused("synthetic staging refusal")
        return apply(root, diff, message)

    monkeypatch.setattr(applier, "apply", fail_bundle)
    result, rows, charged = execute(
        tmp_path, scenario, [candidate(), candidate("beta")], accept=True
    )
    assert result.incumbent != base and charged == 1
    assert any(
        row["kind"] == "reject" and row["reason"] == "synthetic staging refusal"
        for row in rows
    )


def test_failure_ids_recorded(tmp_path, scenario):
    _, rows, _ = execute(tmp_path, scenario)
    [record] = [row for row in rows if row["kind"] == "candidate"]
    assert record["failure_ids"] == [["EVX01", "target"]]


def test_foreign_failure_ids_stop_before_candidate(tmp_path, scenario):
    result, rows, charged = execute(tmp_path, scenario, [candidate(item="OUTSIDE")])
    assert result.stop_reason == "isolation" and charged == 0
    assert all(row["kind"] not in {"candidate", "probe"} for row in rows)


@pytest.mark.parametrize("field", ["Delta", "HOLDOUT_id", "CI95_PP"])
def test_private_guard_is_case_insensitive(tmp_path, field):
    ledger = runner.Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError):
        ledger.append("oracle_query", receipt={field: "synthetic"})


def test_ledger_fsync_before_tip_swap(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    events = []
    original_fsync, original_replace = os.fsync, Path.replace

    def fsync(fd):
        assert os.readlink(f"/proc/self/fd/{fd}") == str(path)
        assert path.read_bytes().endswith(b"\n")
        events.append("fsync")
        original_fsync(fd)

    def replace(self, target):
        events.append("replace")
        return original_replace(self, target)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(Path, "replace", replace)
    runner.Ledger(path).append("stop", reason="synthetic")
    assert events == ["fsync", "replace"]


def test_linked_skills_root_stops(tmp_path, scenario):
    root, base, applier = scenario
    link = tmp_path / "link"
    link.symlink_to(root)
    result, rows, charged = execute(
        tmp_path, (link, base, applier), signed_manifest=applier.manifest(root)
    )
    assert result.stop_reason == "integrity" and charged == 0
    assert [row["kind"] for row in rows] == ["stop"]


def test_explicit_task_mount_can_probe(tmp_path, scenario):
    tasks = {item: tmp_path / "external" / item for item in ["EVX01", "EVX02", "EVX03"]}
    _, _, charged = execute(tmp_path, scenario, tasks=tasks)
    assert charged == 1


@pytest.mark.parametrize("role", ["evolve", "dev", "held_out", None])
def test_snapshot_role_checked_before_engine(tmp_path, scenario, role):
    tasks = {
        item: tmp_path / "work" / "tasks" / item for item in ["EVX01", "EVX02", "EVX03"]
    }
    for task_dir in tasks.values():
        task_dir.mkdir(parents=True)
        (task_dir / "task.json").write_text(json.dumps({"snapshot_id": "synthetic"}))
        for probe in ("original", "second"):
            (task_dir / probe).mkdir()
            (task_dir / probe / "task.json").write_text(
                json.dumps({"snapshot_id": "synthetic"})
            )
    registry = tmp_path / "registry.json"
    snapshots = {} if role is None else {"synthetic": {"role": role}}
    registry.write_text(json.dumps({"snapshots": snapshots}))
    result, rows, charged = execute(
        tmp_path, scenario, tasks=tasks, stub=False, registry_path=registry
    )
    if role in {"evolve", "dev"}:
        assert charged == 1
    else:
        assert result.stop_reason == "isolation" and charged == 0
        assert [row["kind"] for row in rows] == ["stop"]


def test_empty_proposal_stops_without_query(tmp_path, scenario):
    result, rows, charged = execute(tmp_path, scenario, [])
    assert result.stop_reason == "no_eligible" and charged == 0
    assert all(row["kind"] != "bundle" for row in rows)


@pytest.mark.parametrize("remove_anchor", [False, True])
def test_truncated_ledger_or_missing_anchor(tmp_path, remove_anchor):
    path = tmp_path / "ledger.jsonl"
    runner.Ledger(path).append("stop")
    if remove_anchor:
        path.with_suffix(".sha256").unlink()
    else:
        path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.verify_ledger(path)
