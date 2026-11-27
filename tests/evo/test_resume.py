import json
from functools import partial
from runpy import run_path
from unittest.mock import Mock

import pytest

from tools.evo import oracle, run_round, runner
from tools.evo.locks import IntegrityError

ITEM, INC, TREE = "EVX01", "inc", "tree"
RECEIPT = dict(receipt_id="synthetic", accept=False, query_index=1, budget_left=2)


@pytest.fixture
def state(tmp_path, monkeypatch):
    root = tmp_path / "skills_root"
    root.mkdir()
    ledger = runner.Ledger(tmp_path / "work/ledger/ledger.jsonl")
    ledger.path.parent.mkdir(parents=True)
    source = tmp_path / "pack" / ITEM / "engine"
    source.mkdir(parents=True)
    (source / "task.json").write_text("{}")
    (source / "prompt.md").write_text("synthetic")
    charge, refs = Mock(return_value=(-1, -2, 0)), []
    decision = oracle.BudgetedOracle(charge, 3, tmp_path / "oracle_dir")

    def git(path, command, *args):
        if command == "for-each-ref":
            return "\n".join(refs)
        return TREE if args == ("HEAD^{tree}",) else INC if path == root else str(path)

    monkeypatch.setattr(runner, "_git", git)
    engine = Mock(side_effect=lambda item, tree, task, out: tree)
    applier = Mock(manifest=lambda _: {}, changed_units=lambda *_: {"skill"})
    probes = Mock(return_value=runner.ProbeSet(*[(tmp_path, "a")] * 4))
    score = Mock(side_effect=lambda tree: dict.fromkeys("ab", tree != root))
    propose = Mock(return_value=[runner.Candidate("diff", [(ITEM, "a")], "synthetic")])
    hooks = engine, score, Mock(return_value="window"), probes, propose
    args = root, [ITEM], *hooks, applier, decision, tmp_path
    opts = dict(ledger=ledger, tasks={ITEM: tmp_path}, stub=True, signed_manifest={})
    return ledger, decision, charge, refs, partial(runner.run_rounds, *args, **opts)


@pytest.mark.parametrize(
    "case",
    "stopped verification legacy_run legacy_tree unsettled budget head ref journal".split(),
)
def test_refusals(state, case, tmp_path, monkeypatch):
    ledger, _, charge, refs, execute = state
    ledger.append("baseline", round=1, commit="other" if case == "head" else INC)
    receipt = RECEIPT | {"budget_left": 0 if case == "budget" else 2}
    query = dict(incumbent=INC, commit="candidate", receipt=receipt)
    pending = ("oracle_query", query | {"tree": TREE})
    settled = (pending, ("reject", {"commit": "candidate"}))
    rows = {
        "stopped": [("stop", {})],
        "legacy_run": [("run", {})],
        "legacy_tree": [("oracle_query", query)],
        "unsettled": [pending],
        **dict.fromkeys(("budget", "journal"), settled),
    }
    for kind, fields in rows.get(case, ()):
        ledger.append(kind, round=1, **fields)
    monkeypatch.setattr(ledger, "tip", "old" if case == "verification" else ledger.tip)
    refs[:] = ["orphan"] if case == "ref" else []
    before = ledger.tip, ledger.path.read_bytes(), charge.call_count
    reason = f"^resume_{case.split('_')[0]}$"
    with pytest.raises(IntegrityError, match=reason):
        execute()
    if case == "verification":
        append = runner.Ledger(ledger.path).append
        monkeypatch.setattr(
            run_round.edits.GitApplier, "manifest", lambda *_: append("stop", round=1)
        )
    paths = {key: tmp_path / key for key in "work skills_root pack oracle_dir".split()}
    monkeypatch.setattr(
        "argparse.ArgumentParser.parse_args", lambda *_: Mock(**paths, max_rounds=1)
    )
    monkeypatch.setattr(run_round.locks, "load_evolve_manifest", lambda _: ([ITEM], 3))
    with pytest.raises(SystemExit, match=reason):
        run_path(run_round.__file__, run_name="__main__")
    assert not any((paths["work"] / "tasks").glob("*"))
    if case != "verification":
        assert before == (ledger.tip, ledger.path.read_bytes(), charge.call_count)


@pytest.mark.parametrize("gap", ["settled", "journal"])
def test_double_charge(state, tmp_path, gap, monkeypatch):
    ledger, decision, charge, _, execute = state
    ledger.append("run_started", round=1, attempt=1, item_id=ITEM)
    (tmp_path / "runs" / "1").mkdir(parents=True)

    def crash(kind, append=ledger.append, **fields):
        if (gap, kind) == ("journal", "oracle_query"):
            raise KeyboardInterrupt
        append(kind, **fields)
        if kind == "reject":
            raise KeyboardInterrupt

    monkeypatch.setattr(ledger, "append", crash)
    with pytest.raises(KeyboardInterrupt):
        execute()
    journal = (decision._state_dir / "queries.jsonl").read_bytes
    saved, before = journal(), ledger.path.read_bytes()
    ((incumbent, commit, receipt),) = decision.public_queries()
    assert (incumbent, commit) == charge.call_args.args
    assert set(vars(receipt)) == set(RECEIPT) and journal() == saved
    restarted = runner.Ledger(ledger.path)
    if gap == "journal":
        with pytest.raises(IntegrityError, match="^resume_journal$"):
            execute(ledger=restarted)
        assert ledger.path.read_bytes() == before
    else:
        execute(ledger=restarted)
        resumed = ledger.path.read_bytes()[len(before) :].splitlines()
        run, *rest = map(json.loads, resumed)
        keyed = {row["kind"]: row for row in reversed(rest)}
        assert (run["round"], run["attempt"]) == (3, 8)
        assert keyed["failure_selected"]["check_id"] == "b"
        assert keyed["bundle"]["commit"] != commit
    assert charge.call_count == 1


@pytest.mark.parametrize("case", ["identical", "differ", "missing"])
def test_pack_reuse(state, tmp_path, case):
    prompt = tmp_path / "target/engine/prompt.md"
    copy = partial(run_round._copy_task, tmp_path / "pack", ITEM, tmp_path / "target")
    copy()
    assert prompt.read_text() == "synthetic"
    if case == "identical":
        return copy()
    prompt.write_text("changed") if case == "differ" else prompt.unlink()
    with pytest.raises(IntegrityError):
        copy()
