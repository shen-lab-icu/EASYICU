import json
from stat import S_IMODE

import pytest

from tools.evo.oracle import BudgetedOracle


def make_oracle(tmp_path, feedback):
    return BudgetedOracle(lambda *_: feedback, 3, tmp_path / "state")


def read_query(tmp_path):
    lines = (tmp_path / "state" / "queries.jsonl").read_text().splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


@pytest.mark.parametrize("value", [True, False, object()])
def test_bad_evaluator_output_charged(tmp_path, value):
    receipt = make_oracle(tmp_path, (value, (0, 1))).query("base", "candidate")
    assert receipt.budget_left == 2 and not receipt.accept
    assert read_query(tmp_path)["reason"] == "evaluate_error"


def test_float_subclass_is_converted_before_comparison(tmp_path):
    class EvaluatorFloat(float):
        def __gt__(self, other):
            raise AssertionError("comparison requires conversion")

    feedback = EvaluatorFloat(0.5), (EvaluatorFloat(0.1), EvaluatorFloat(0.9))
    receipt = make_oracle(tmp_path, feedback).query("base", "candidate")
    assert receipt.accept and receipt.query_index == 1
    row = read_query(tmp_path)
    assert row["ci95"] == [0.1, 0.9]
    assert row["delta_pp"] == 0.5


def test_failed_ci_conversion_is_charged(tmp_path):
    class BrokenCI(float):
        def __float__(self):
            raise TypeError()

    receipt = make_oracle(tmp_path, (0.5, (BrokenCI(0.1), 1))).query(
        "base", "candidate"
    )
    assert not receipt.accept and receipt.budget_left == 2
    assert read_query(tmp_path)["reason"] == "evaluate_error"


def test_three_part_evaluator_return_is_charged(tmp_path):
    receipt = make_oracle(tmp_path, (True, 0.5, (0.1, 0.9))).query("base", "candidate")
    assert not receipt.accept and receipt.budget_left == 2
    assert read_query(tmp_path)["reason"] == "evaluate_error"


@pytest.mark.parametrize("budget", [0, -1])
def test_nonpositive_budget_refused_at_construction(tmp_path, budget):
    with pytest.raises(ValueError):
        BudgetedOracle(lambda *_: None, budget, tmp_path / "state")
    assert not (tmp_path / "state").exists()


def test_truncated_journal_is_not_reused(tmp_path):
    oracle = make_oracle(tmp_path, (0.5, (0.1, 0.9)))
    oracle.query("base", "candidate")
    path = tmp_path / "state" / "queries.jsonl"
    cut = path.read_bytes()[:-2]
    path.write_bytes(cut)
    with pytest.raises(RuntimeError, match="journal"):
        oracle.query("base", "candidate")
    assert path.read_bytes() == cut


def test_private_journal_mode(tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o755)
    oracle = make_oracle(tmp_path, (0.5, (0.1, 0.9)))
    assert S_IMODE(state.stat().st_mode) == 0o700
    oracle.query("base", "candidate")
    path = state / "queries.jsonl"
    assert S_IMODE(path.stat().st_mode) == 0o600
    path.chmod(0o644)
    oracle.query("base", "candidate")
    assert S_IMODE(path.stat().st_mode) == 0o600
