import json
from pathlib import Path

import pytest

from tools.evo.decide import IntegrityError, make_evaluate
from tools.evo.oracle import BudgetedOracle
from tools.evo.runner import PRIVATE_FIELDS, Ledger, verify_ledger


def check(group, item, check_id, agree, *, eligible=True):
    return dict(
        study_group=group,
        item_id=item,
        check_id=check_id,
        eligible=eligible,
        agree=agree,
    )


def evaluator(private, rows, **options):
    private.mkdir(mode=0o700)
    return make_evaluate(rows.__getitem__, private, seed=42, **options)


def three_studies():
    return [
        *(check("a", "EVX01", f"check{i}", 1) for i in range(4)),
        check("a", "EVX02", "target", 0),
        check("b", "EVX03", "target", 0),
        check("c", "EVX04", "target", 1),
    ]


def test_equal_study_delta(tmp_path):
    candidate = three_studies()
    before = [dict(row, agree=int(row["study_group"] == "b")) for row in candidate]
    evaluate = evaluator(
        tmp_path / "oracle_private", {"before": before, "after": candidate}
    )
    result = evaluate("before", "after")
    assert result[0] == pytest.approx((50 - 100 + 100) / 3)
    assert result.eligible_checks == 7
    assert result.study_groups == 3


def test_missing_and_invalid_agreement_are_zero(tmp_path):
    invalid = [None, "1", 1.0, True, 2]
    before = [check("a", "EVX01", f"check{i}", 1) for i in range(6)]
    after = [dict(row, agree=value) for row, value in zip(before, invalid)]
    after += [check("a", "EVX02", "target", 1)]
    evaluate = evaluator(
        tmp_path / "oracle_private", {"before": before, "after": after}
    )
    result = evaluate("before", "after")
    assert result[0] == 0
    assert result.eligible_checks == 7


def test_ineligible_items_only_contribute_to_coverage(tmp_path):
    before = [
        check("a", "EVX01", "target", 0),
        check("a", "EVX02", "target", 0, eligible=False),
    ]
    after = [dict(before[0], agree=1), check("b", "EVX03", "target", 1, eligible=False)]
    evaluate = evaluator(
        tmp_path / "oracle_private", {"before": before, "after": after}
    )
    result = evaluate("before", "after")
    assert (
        result[0],
        result.eligible_checks,
        result.study_groups,
        result.coverage,
    ) == (100, 1, 1, 3)


def test_bootstrap_uses_whole_studies_and_is_order_independent(tmp_path):
    candidate = three_studies()
    before = [dict(row, agree=int(row["study_group"] == "b")) for row in candidate]
    rows = {
        "before": before,
        "after": candidate,
        "before-reversed": before[::-1],
        "after-reversed": candidate[::-1],
    }
    private = tmp_path / "oracle_private"
    evaluate = evaluator(
        private,
        rows,
    )
    result = evaluate("before", "after")
    assert result[1] == (-100, 100)
    small = make_evaluate(rows.__getitem__, private, seed=42, resamples=7)
    assert small("before", "after") == small("before-reversed", "after-reversed")


def test_bootstrap_uses_recorded_seed_and_constant_groups(tmp_path):
    candidate = three_studies()
    before = [dict(row, agree=int(row["study_group"] == "b")) for row in candidate]
    rows = {
        "before": before,
        "after": candidate,
        "constant": [dict(row, agree=0) for row in before],
    }
    private = tmp_path / "oracle_private"
    evaluate = evaluator(private, rows, resamples=7)
    alternate = make_evaluate(rows.__getitem__, private, seed=91, resamples=7)
    assert evaluate("before", "after")[1] != alternate("before", "after")[1]
    assert evaluate("before", "after") == evaluate("before", "after")
    assert evaluate("constant", "constant")[1] == (0, 0)
    assert evaluate("before", "constant")[0] < 0
    constant_gain = [
        check(f"study{i}", f"EVX{i}", f"check{j}", int(j == 0))
        for i in range(2)
        for j in range(3)
    ]
    paired = {
        "before": [dict(row, agree=0) for row in constant_gain],
        "after": constant_gain,
    }
    result = make_evaluate(paired.__getitem__, private, seed=42)("before", "after")
    assert result == (100 / 3, (100 / 3, 100 / 3))


def test_oracle_accepts_small_positive_delta_with_ci_crossing_zero(tmp_path, capsys):
    before = [
        check("a", "EVX01", "target", 0),
        check("b", "EVX02", "target", 1),
        *(check("c", "EVX03", f"check{i}", 0) for i in range(101)),
    ]
    after = [dict(row, agree=int(i in {0, 2})) for i, row in enumerate(before)]
    private = tmp_path / "oracle_private"
    evaluate = evaluator(
        private, {"before": before, "after": after, "same": before, "worse": []}
    )
    oracle = BudgetedOracle(evaluate, 3, private)
    unchanged = oracle.query("before", "same")
    assert unchanged.accept is False
    gain = oracle.query("before", "after")
    assert gain.accept is True
    loss = oracle.query("after", "worse")
    assert loss.accept is False
    receipts = (unchanged, gain, loss)
    journal = [
        json.loads(line)
        for line in (private / "queries.jsonl").read_text().splitlines()
    ]
    effect = journal[1]
    assert 0 < effect["delta_pp"] < 0.5
    assert effect["ci95"][0] < 0 < effect["ci95"][1]
    log = Ledger(tmp_path / "ledger.jsonl")
    for receipt in receipts:
        log.append("oracle_query", receipt=vars(receipt))
    verify_ledger(log.path)
    for line in log.path.read_text().splitlines():
        row = json.loads(line)
        assert not (row.keys() | row["receipt"].keys()) & PRIVATE_FIELDS
        assert set(row["receipt"]) == {
            "receipt_id",
            "accept",
            "query_index",
            "budget_left",
        }
    with pytest.raises(ValueError):
        log.append("oracle_query", receipt={"delta_pp": effect["delta_pp"]})
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("violation", ["inside", "mode", "relative", "owner"])
def test_custody_refusal_charges_nothing(tmp_path, monkeypatch, violation):
    work = tmp_path / "work"
    work.mkdir()
    private = (work if violation == "inside" else tmp_path) / "oracle_private"
    private.mkdir(mode=0o755 if violation == "mode" else 0o700)
    configured = private
    if violation == "relative":
        monkeypatch.chdir(tmp_path)
        configured = Path(private.name)
    if violation == "owner":
        from tools.evo import decide

        monkeypatch.setattr(decide.os, "getuid", lambda: private.stat().st_uid + 1)
    alias = tmp_path / "work_mount"
    alias.symlink_to(work)
    with pytest.raises(IntegrityError):
        evaluate = make_evaluate(
            lambda _: [], configured, seed=42, runner_roots=(alias,)
        )
        BudgetedOracle(evaluate, 3, private).query("before", "after")
    assert not (private / "queries.jsonl").exists()
