import json
from hashlib import sha256

import pytest

from tools.evo import decide, edits, locks, runner
from tools.evo.oracle import BudgetedOracle


@pytest.mark.parametrize("fault", "none receipt signoff cause audit EVX01 R1A".split())
def test_round(tmp_path, monkeypatch, fault):
    root, work = tmp_path / "skills", tmp_path / "work"
    paths = ("skills/a.md", "skills/b.md")
    for path in paths:
        (tmp_path / path.removeprefix("skills/")).write_text("base\n")
    edits.init_root(tmp_path, None, root)
    applier = edits.GitApplier(paths)
    ledger, calls = runner.Ledger(tmp_path / "ledger"), []
    item, output = "EVX01", work / "runs/1"
    task = (work / "tasks" / item, "target")
    output.mkdir(parents=True)
    (output / "pre.lock").write_text("pre")
    (output / "post.lock").write_text("post")
    for number in () if fault == "receipt" else (10, 2):
        receipt = output / f"runs/{number}/work/receipts/run_receipt.json"
        receipt.parent.mkdir(parents=True)
        identity = dict(sent_system_sha256="a" * 64, sent_system_bytes=number)
        receipt.write_text(json.dumps(dict(engine_identity=identity)))

    def run(_, tree, *_args):
        calls.append(tree)
        return output

    def propose(evidence):
        assert evidence.keys() == {"item_id", "check_id", "cause", "pointers"}
        audit = ("fake", "" if fault == "audit" else "signed")
        text = fault if fault in {"EVX01", "R1A"} else "fixed"
        for p in paths:
            diff = f"--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-base\n+{text}\n"
            yield runner.Candidate(diff, [(item, "target")], "", *audit)

    verdict = dict(cause="bad" if fault == "cause" else "unit", out_dir=output)
    verdict["signoff_id"] = "" if fault == "signoff" else "signed"
    hooks = (run, lambda _: {"target": calls[-1] != root}, lambda *_: verdict)
    probes = (lambda _: runner.ProbeSet(task, task, task, task), propose)
    oracle = BudgetedOracle(lambda *_: False, 1, tmp_path / "oracle")
    case = (root, [item], *hooks, *probes, applier, oracle, work, ledger)
    monkeypatch.setattr(runner, "snapshot_allowed", lambda *_: True)
    options = dict(signed_manifest=applier.manifest(root), audit=locks.run_audit)
    result = runner.run_rounds(*case, **options)
    records = ledger.path.read_text().splitlines()
    by_kind = {r["kind"]: r for r in map(json.loads, records)}
    if fault in {"receipt", "signoff", "cause"}:
        assert result.stop_reason == "integrity"
    elif fault != "none":
        reason = "audit_fields" if fault == "audit" else "edit_refused"
        assert by_kind["reject"]["reason"] == reason
    else:
        assert calls.count(root) == 2
        assert by_kind["failure_selected"]["signoff_id"] == "signed"
        commit = runner._git(root, "rev-parse", "refs/evo/r1/bundle")
        assert by_kind["oracle_query"]["commit"] == commit
        entry = by_kind["run"]
        assert entry["sent_system_bytes"] == [2, 10]
        assert entry["sent_system_sha256"] == ["a" * 64] * 2
        for kind in ("pre", "post"):
            assert entry[f"{kind}_lock_sha256"] == sha256(kind.encode()).hexdigest()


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
