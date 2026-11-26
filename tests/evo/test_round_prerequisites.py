import json
from hashlib import sha256
from unittest.mock import Mock

import pytest

from tools.evo import decide, edits, locks, runner
from tools.evo.oracle import BudgetedOracle


@pytest.mark.parametrize("fault", "none receipt signoff cause audit EVX01 R1A".split())
def test_round(tmp_path, fault):
    root, work = tmp_path / "skills", tmp_path / "work"
    paths = ("skills/a.md", "skills/b.md")
    for path in paths:
        (tmp_path / path.removeprefix("skills/")).write_text("base\n")
    edits.init_root(tmp_path, None, root)
    applier = edits.GitApplier(paths)
    log, item = tmp_path / "ledger", "EVX01"
    task = (work / "tasks" / item, "target")
    study = dict(
        snapshot_id="synthetic",
        role="evolve",
        registry_entry_sha256="r",
        manifest_sha256="m",
    )
    pre = json.dumps({"studies": {"synthetic": study}})
    (tmp_path / "pre.lock").write_text(pre)
    (tmp_path / "post.lock").write_text("post")
    for number in () if fault == "receipt" else (10, 2):
        receipt = tmp_path / f"runs/{number}/work/receipts/run_receipt.json"
        receipt.parent.mkdir(parents=True)
        identity = dict(sent_system_sha256="a" * 64, sent_system_bytes=number)
        receipt.write_text(json.dumps(dict(engine_identity=identity)))
    run = Mock(return_value=tmp_path)

    def propose(evidence):
        assert evidence.keys() == {"item_id", "check_id", "cause", "pointers"}
        audit = ("fake", "" if fault == "audit" else "signed")
        text = fault if fault in {"EVX01", "R1A"} else "fixed"
        for p in paths:
            diff = f"--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-base\n+{text}\n"
            yield runner.Candidate(diff, [(item, "target")], "", *audit)

    verdict = dict(cause="bad" if fault == "cause" else "unit", out_dir=tmp_path)
    verdict["signoff_id"] = "" if fault == "signoff" else "signed"
    score = Mock(side_effect=lambda _: {"target": run.call_args.args[1] != root})
    hooks = run, score, lambda *_: verdict
    probes = (lambda _: runner.ProbeSet(task, task, task, task), propose)
    oracle = BudgetedOracle(lambda *_: False, 1, tmp_path / "oracle")
    case = (root, [item], *hooks, *probes, applier, oracle, work, runner.Ledger(log))
    options = dict(signed_manifest=applier.manifest(root), audit=locks.run_audit)
    if fault == "none":
        with pytest.raises(locks.IntegrityError):
            runner.run_rounds(*case, stub=False, **(options | {"audit": None}))
        assert not run.called and not (tmp_path / "oracle/queries.jsonl").exists()
    result = runner.run_rounds(*case, **options)
    by_kind = {r["kind"]: r for r in map(json.loads, log.read_text().splitlines())}
    if fault in {"receipt", "signoff", "cause"}:
        assert result.stop_reason == "integrity"
    elif fault != "none":
        reason = "audit_fields" if fault == "audit" else "edit_refused"
        assert by_kind["reject"]["reason"] == reason
    else:
        assert sum(call.args[1] == root for call in run.call_args_list) == 2
        assert by_kind["failure_selected"]["signoff_id"] == "signed"
        commit = runner._git(root, "rev-parse", "refs/evo/r1/bundle")
        assert by_kind["oracle_query"]["commit"] == commit
        entry = by_kind["run"]
        assert entry["sent_system_bytes"] == [2, 10]
        assert entry["sent_system_sha256"] == ["a" * 64] * 2
        for kind in ("pre", "post"):
            assert (
                entry[f"{kind}_lock_sha256"]
                == sha256((pre if kind == "pre" else kind).encode()).hexdigest()
            )


@pytest.mark.parametrize("fault", ["inside", "empty", "link", "bool"])
def test_custody(tmp_path, fault):
    private, link = tmp_path / "private", tmp_path / "link"
    private.mkdir(mode=0o700)
    link.symlink_to(private)
    roots = () if fault == "empty" else (tmp_path / "run",)
    opts = dict(seed=1, resamples=True if fault == "bool" else 1, runner_roots=roots)
    with pytest.raises(ValueError if fault == "bool" else decide.IntegrityError):
        if fault == "inside":
            decide.private_path(private, (tmp_path,))
        decide.make_evaluate(None, link if fault == "link" else private, **opts)
