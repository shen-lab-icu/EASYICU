import json

import pytest

from tools.evo.decide import IntegrityError, report
from tools.evo.runner import Ledger


def test_round_report_joins_queries_and_suppresses_counts_and_ids(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for _ in range(19):
        ledger.append("candidate", round=1, item_id="EVX01", check_id="check-secret")
    for _ in range(10):
        ledger.append("failure_selected", round=1, cause="window", item_id="EVX01")
        ledger.append("reject", round=1, reason="probe")
        ledger.append("bundle", round=1)
        ledger.append("promote", round=2)
    for n in (9, 12):
        ledger.append("probe", round=1, evolve_regressions=n)
    ledger.append("failure_selected", round=2, cause="unit")
    ledger.append("reject", round=2, reason="unit_conflict")
    ledger.append(
        "oracle_query",
        round=1,
        receipt={"receipt_id": "bundle-receipt", "accept": True},
    )
    ledger.append(
        "oracle_query",
        round=1,
        receipt={"receipt_id": "single-receipt", "accept": False},
    )
    queries = tmp_path / "queries.jsonl"
    rows = [
        dict(receipt_id="single-receipt", accept=True, delta_pp=2.5, ci95=[-1, 6]),
        dict(receipt_id="bundle-receipt", accept=False, delta_pp=-3, ci95=[-5, 2]),
        dict(receipt_id="unused-receipt", accept=True, delta_pp=99, ci95=[99, 99]),
    ]
    queries.write_text(
        "".join(
            json.dumps(dict(row, study_group="study-secret")) + "\n" for row in rows
        )
    )
    rounds = report(ledger.path, queries)
    assert rounds[1]["candidates"] == 10
    assert rounds[1]["probe_rejections"] == 10
    assert rounds[1]["causes"]["window"] == 10
    assert rounds[1]["bundles"] == 10
    assert rounds[1]["evolve_regressions"] == 20
    assert rounds[1]["promotes"] is None
    assert rounds[2]["promotes"] == 10
    assert rounds[2]["causes"]["unit"] is None
    assert rounds[2]["probe_rejections"] is None
    assert rounds[2]["queries"] == []
    assert rounds[1]["queries"] == [
        {"accept": False, "delta_pp": -3, "ci95": [-5, 2]},
        {"accept": True, "delta_pp": 2.5, "ci95": [-1, 6]},
    ]
    output = json.dumps(rounds)
    for secret in (
        "EVX01",
        "check-secret",
        "study-secret",
        "receipt",
        "item_id",
        "check_id",
        "study_group",
    ):
        assert secret not in output


def test_round_report_verifies_ledger_and_limits_effect_fields(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append("oracle_query", round=1, receipt={"receipt_id": "synthetic"})
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        '{"receipt_id":"synthetic","accept":false,"delta_pp":"EVX01","ci95":["nan",null]}\n'
    )
    assert report(ledger.path, queries)[1]["queries"] == [
        {"accept": False, "delta_pp": None, "ci95": None}
    ]
    ledger.anchor.write_text("tampered")
    with pytest.raises(IntegrityError):
        report(ledger.path, queries)
