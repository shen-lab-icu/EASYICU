import json
from functools import partial
from unittest.mock import Mock, patch

import pytest

from tools.evo import oracle, run_round, runner
from tools.evo.locks import IntegrityError

ITEM, INC, TREE = "EVX01", "inc", "tree"
RECEIPT = dict(receipt_id="synthetic", accept=False, query_index=1, budget_left=2)


@pytest.fixture
def state(tmp_path, monkeypatch):
    root, ledger = tmp_path / "skills", runner.Ledger(tmp_path / "ledger.jsonl")
    charge, refs = Mock(return_value=(-1, (-2, 0))), []
    decision = oracle.BudgetedOracle(charge, 3, tmp_path / "oracle")

    def git(path, command, *args):
        if command == "for-each-ref":
            return "\n".join(refs)
        return TREE if args == ("HEAD^{tree}",) else INC if path == root else str(path)

    def engine(item, tree, task, out):
        out.mkdir(parents=True)
        return tree

    monkeypatch.setattr(runner, "_git", git)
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
def test_refusals(state, case):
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
    if case == "verification":
        ledger.anchor.write_text("tampered")
    refs[:] = ["orphan"] if case == "ref" else []
    before = ledger.tip, ledger.path.read_bytes()
    with pytest.raises(IntegrityError, match=f"^resume_{case.split('_')[0]}$"):
        execute()
    assert before == (ledger.tip, ledger.path.read_bytes())
    charge.assert_not_called()


@pytest.mark.parametrize("gap", ["settled", "journal"])
def test_double_charge(state, tmp_path, gap):
    ledger, decision, charge, _, execute = state
    ledger.append("run_started", round=1, attempt=1, item_id=ITEM)
    (tmp_path / "runs" / "1").mkdir(parents=True)
    append = ledger.append

    def crash(kind, **fields):
        if (gap, kind) == ("journal", "oracle_query"):
            raise KeyboardInterrupt
        append(kind, **fields)
        if kind == "reject":
            raise KeyboardInterrupt

    with patch.object(ledger, "append", crash), pytest.raises(KeyboardInterrupt):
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
        resumed = ledger.path.read_bytes()[len(before) :]
        run, *rest = map(json.loads, resumed.splitlines())
        keyed = {row["kind"]: row for row in reversed(rest)}
        assert (run["round"], run["attempt"]) == (3, 8)
        assert keyed["failure_selected"]["check_id"] == "b"
        assert keyed["bundle"]["commit"] != commit
    assert charge.call_count == 1


@pytest.mark.parametrize("case", ["identical", "differ", "missing"])
def test_pack_reuse(tmp_path, case):
    pack, target = tmp_path / "pack", tmp_path / "target"
    source, prompt = pack / ITEM / "engine", target / "engine" / "prompt.md"
    source.mkdir(parents=True)
    (source / "task.json").write_text("{}")
    (source / "prompt.md").write_text("synthetic")
    copy = partial(run_round._copy_task, pack, ITEM, target)
    copy()
    assert prompt.read_text() == "synthetic"
    if case == "identical":
        return copy()
    prompt.write_text("changed") if case == "differ" else prompt.unlink()
    with pytest.raises(IntegrityError):
        copy()
