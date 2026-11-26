"""Budgeted decision queries with an evaluator-private journal."""

import fcntl
import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TextIO


class BudgetExhausted(RuntimeError):
    """No decision queries remain."""


class NotCurrentIncumbent(RuntimeError):
    """The query does not use the current incumbent."""


@dataclass(frozen=True)
class Receipt:
    receipt_id: str
    accept: bool
    query_index: int
    budget_left: int


class Oracle(Protocol):
    def query(self, incumbent: str, candidate: str) -> Receipt: ...


def _read_queries(journal: TextIO) -> list[dict]:
    journal.seek(0)
    try:
        contents = journal.read()
        if not contents or contents.endswith("\n"):
            return [json.loads(line) for line in contents.splitlines()]
    except ValueError:
        pass
    raise RuntimeError("Invalid oracle query journal")


def _receipt(row: dict, budget: int) -> Receipt:
    index = row["query_index"]
    return Receipt(row["receipt_id"], row["accept"], index, budget - index)


def _json_number(value: float) -> float | str:
    return value if math.isfinite(value) else str(value)


def _private_file(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


class BudgetedOracle:
    def __init__(
        self,
        evaluate: Callable[[str, str], tuple[float, tuple[float, float]]],
        budget: int,
        state_dir: Path,
    ) -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        self._evaluate = evaluate
        self._budget = budget
        self._state_dir = Path(state_dir)
        self._state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._state_dir.chmod(0o700)

    def public_queries(self) -> list[tuple[str, str, Receipt]]:
        journal = self._state_dir / "queries.jsonl"
        lock_path = journal.with_suffix(".lock")
        if not (journal.exists() or lock_path.exists()):
            return []
        with open(lock_path, opener=_private_file) as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if not journal.exists():
                return []
            with open(journal, encoding="utf-8", opener=_private_file) as stream:
                return [
                    (r["incumbent"], r["candidate"], _receipt(r, r["budget"]))
                    for r in _read_queries(stream)
                ]

    def query(self, incumbent: str, candidate: str) -> Receipt:
        with (self._state_dir / "queries.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with open(
                self._state_dir / "queries.jsonl",
                "a+",
                encoding="utf-8",
                opener=_private_file,
            ) as journal:
                os.fchmod(journal.fileno(), 0o600)
                rows = _read_queries(journal)
                budget = rows[0]["budget"] if rows else self._budget
                current = rows[0]["incumbent"] if rows else incumbent
                for row in rows:
                    if (row["incumbent"], row["candidate"]) == (incumbent, candidate):
                        return _receipt(row, budget)
                    if row["accept"]:
                        current = row["candidate"]
                if incumbent != current:
                    raise NotCurrentIncumbent("Query requires the current incumbent")
                if len(rows) >= budget:
                    raise BudgetExhausted("Decision query budget exhausted")

                row = self._evaluate_query(incumbent, candidate, len(rows) + 1, budget)
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                return _receipt(row, budget)

    def _evaluate_query(
        self, incumbent: str, candidate: str, index: int, budget: int
    ) -> dict:
        identity = json.dumps((incumbent, candidate, index), separators=(",", ":"))
        row = {
            "receipt_id": hashlib.sha256(identity.encode()).hexdigest()[:16],
            "incumbent": incumbent,
            "candidate": candidate,
            "query_index": index,
            "budget": budget,
            "accept": False,
            "delta_pp": None,
            "ci95": None,
        }
        try:
            # The evaluator adapts (accept, delta, ci) to this hook's (delta_pp, (lo, hi)).
            delta, (lo, hi) = self._evaluate(incumbent, candidate)
            if isinstance(delta, bool):
                raise TypeError("boolean delta")
            delta, lo, hi = float(delta), float(lo), float(hi)
            row.update(
                accept=bool(math.isfinite(delta) and delta > 0),
                delta_pp=_json_number(delta),
                ci95=(_json_number(lo), _json_number(hi)),
            )
        except Exception as error:
            row.update(reason="evaluate_error", error_type=type(error).__name__)
        row["ts"] = datetime.now(UTC).isoformat()
        return row
