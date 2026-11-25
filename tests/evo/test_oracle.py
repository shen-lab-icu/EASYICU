import hashlib
import json
import multiprocessing
from dataclasses import FrozenInstanceError, asdict
from importlib import import_module
from multiprocessing.connection import wait

import pytest


def _race_query(state_dir, candidate, channel):
    oracle = import_module("tools.evo.oracle")

    def evaluate(incumbent, candidate):
        channel.send("evaluating")
        if not channel.poll(10):
            raise TimeoutError
        channel.recv()
        return 0.0, (0.0, 0.0)

    service = oracle.BudgetedOracle(evaluate, 3, state_dir)
    channel.send("ready")
    if not channel.poll(10):
        return
    channel.recv()
    try:
        result = service.query("base", candidate)
    except oracle.BudgetExhausted:
        result = "exhausted"
    channel.send(result)


def test_budget_stops_evaluation_and_survives_restart(tmp_path):
    oracle = import_module("tools.evo.oracle")
    calls = []

    def evaluate(incumbent, candidate):
        calls.append((incumbent, candidate))
        return 1.0, (0.0, 2.0)

    service = oracle.BudgetedOracle(evaluate, 3, tmp_path)
    pairs = [("base", "first"), ("first", "second"), ("second", "third")]
    for index, (incumbent, candidate) in enumerate(pairs, start=1):
        receipt = service.query(incumbent, candidate)
        assert (receipt.query_index, receipt.budget_left) == (index, 3 - index)

    with pytest.raises(oracle.BudgetExhausted):
        service.query("third", "fourth")
    with pytest.raises(oracle.BudgetExhausted):
        oracle.BudgetedOracle(evaluate, 3, tmp_path).query("third", "fourth")
    with pytest.raises(oracle.BudgetExhausted):
        oracle.BudgetedOracle(evaluate, 4, tmp_path).query("third", "fourth")
    assert calls == pairs


def test_receipt_exposes_only_the_decision_and_metadata(tmp_path, capsys):
    oracle = import_module("tools.evo.oracle")
    delta, ci = 3.142, (-2.718, 9.87)
    service = oracle.BudgetedOracle(lambda *_: (delta, ci), 1, tmp_path)
    receipt = service.query("base", "candidate")
    with pytest.raises(oracle.NotCurrentIncumbent) as stale:
        service.query("base", "other")
    with pytest.raises(oracle.BudgetExhausted) as exhausted:
        service.query("candidate", "other")

    payload = asdict(receipt)
    stdout, stderr = capsys.readouterr()
    public = (
        str(receipt),
        repr(receipt),
        str(payload),
        stdout,
        stderr,
        str(stale.value),
        str(exhausted.value),
    )
    assert all(str(number) not in value for number in (delta, *ci) for value in public)
    assert payload.keys() == {"receipt_id", "accept", "query_index", "budget_left"}
    with pytest.raises(FrozenInstanceError):
        receipt.accept = False

    row = json.loads((tmp_path / "queries.jsonl").read_text())
    identity = json.dumps(("base", "candidate", 1), separators=(",", ":")).encode()
    assert (
        receipt.receipt_id
        == row["receipt_id"]
        == hashlib.sha256(identity).hexdigest()[:16]
    )
    assert row["delta_pp"] == delta
    assert row["ci95"] == list(ci)


def test_identical_retry_reuses_original_receipt(tmp_path):
    oracle = import_module("tools.evo.oracle")
    calls = []

    def evaluate(incumbent, candidate):
        calls.append((incumbent, candidate))
        return 1.0, (0.0, 2.0)

    service = oracle.BudgetedOracle(evaluate, 2, tmp_path)
    first = service.query("base", "first")
    assert service.query("base", "first") == first
    service.query("first", "second")
    restarted = oracle.BudgetedOracle(evaluate, 2, tmp_path)
    assert restarted.query("base", "first") == first
    assert calls == [("base", "first"), ("first", "second")]
    assert len((tmp_path / "queries.jsonl").read_text().splitlines()) == 2


def test_accepts_only_positive_finite_unrounded_deltas(tmp_path):
    oracle = import_module("tools.evo.oracle")
    cases = (
        (1e-9, True),
        (0.0, False),
        (-1e-9, False),
        (float("nan"), False),
        (float("inf"), False),
        (float("-inf"), False),
        (0.004, True),
    )
    service = oracle.BudgetedOracle(
        lambda _, candidate: (float(candidate), (-2.0, -1.0)), len(cases), tmp_path
    )
    incumbent = "base"
    for index, (delta, expected) in enumerate(cases, start=1):
        candidate = str(delta)
        receipt = service.query(incumbent, candidate)
        assert receipt.accept is expected
        assert receipt.query_index == index
        if expected:
            incumbent = candidate


def test_evaluate_exception_is_charged_without_message(tmp_path, capsys):
    oracle = import_module("tools.evo.oracle")
    message = "private synthetic evaluator error"

    def evaluate(*_):
        raise ValueError(message)

    service = oracle.BudgetedOracle(evaluate, 1, tmp_path)
    result = service.query("base", "error")
    assert result.accept is False
    assert result.budget_left == 0
    assert service.query("base", "error") == result
    with pytest.raises(oracle.BudgetExhausted) as exhausted:
        service.query("base", "other")
    ledger = (tmp_path / "queries.jsonl").read_text()
    row = json.loads(ledger)
    assert row["reason"] == "evaluate_error"
    assert row["error_type"] == "ValueError"
    assert message not in ledger
    assert message not in repr(result)
    assert message not in str(exhausted.value)
    assert message not in "".join(capsys.readouterr())


def test_only_current_incumbent_can_spend(tmp_path):
    oracle = import_module("tools.evo.oracle")
    calls = []

    def evaluate(incumbent, candidate):
        calls.append((incumbent, candidate))
        return float(candidate == "promote"), (0.0, 2.0)

    service = oracle.BudgetedOracle(evaluate, 3, tmp_path)
    assert service.query("base", "reject").accept is False
    assert service.query("base", "promote").accept is True
    restarted = oracle.BudgetedOracle(evaluate, 3, tmp_path)
    with pytest.raises(oracle.NotCurrentIncumbent):
        restarted.query("base", "other")
    receipt = restarted.query("promote", "other")
    assert (receipt.query_index, receipt.budget_left) == (3, 0)
    assert calls == [("base", "reject"), ("base", "promote"), ("promote", "other")]


def test_processes_cannot_both_spend_last_query(tmp_path):
    oracle = import_module("tools.evo.oracle")
    service = oracle.BudgetedOracle(lambda *_: (0.0, (0.0, 0.0)), 3, tmp_path)
    service.query("base", "first")
    service.query("base", "second")

    context = multiprocessing.get_context("fork")
    workers = []
    try:
        for candidate in ("third", "fourth"):
            receiver, sender = context.Pipe()
            process = context.Process(
                target=_race_query, args=(tmp_path, candidate, sender)
            )
            process.start()
            sender.close()
            workers.append((process, receiver))
        channels = [receiver for _, receiver in workers]
        for channel in channels:
            assert channel.poll(10)
            assert channel.recv() == "ready"
        for channel in channels:
            channel.send("query")

        ready = wait(channels, timeout=10)
        assert ready
        first = ready[0]
        second = next(channel for channel in channels if channel is not first)
        assert first.recv() == "evaluating"
        # Hold the first evaluation open so a second unlocked evaluator overlaps it.
        if second.poll(2):
            assert second.recv() == "evaluating"
            second.send("finish")
        first.send("finish")

        outcomes = []
        for channel in channels:
            assert channel.poll(10)
            outcomes.append(channel.recv())
        assert sum(isinstance(outcome, oracle.Receipt) for outcome in outcomes) == 1
        assert outcomes.count("exhausted") == 1
        assert len((tmp_path / "queries.jsonl").read_text().splitlines()) == 3
    finally:
        for process, channel in workers:
            channel.close()
            process.join(15)
    assert all(process.exitcode == 0 for process, _ in workers)
