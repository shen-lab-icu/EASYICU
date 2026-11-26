from functools import partial

from . import runner
from .locks import IntegrityError, _gate
from .oracle import Receipt


class ResumeRefused(IntegrityError): ...


require = partial(_gate, error=ResumeRefused)


def snapshot(path, tip=None):
    rows = []
    try:
        ledger = runner.Ledger(path, rows=rows)
    except (OSError, ValueError, KeyError, TypeError):
        raise ResumeRefused("resume_verification") from None
    require(tip in (None, ledger.tip), "resume_verification")
    require(not any(row["kind"] == "stop" for row in rows), "resume_stopped")
    return ledger, rows


def hydrate(ledger, oracle, root):
    _, rows = snapshot(ledger.path, ledger.tip)
    head = incumbent = runner._git(root, "rev-parse", "HEAD")
    attempts, used, asked, queries = 0, set(), set(), []
    for before, row, after in zip([{}, *rows], rows, [*rows[1:], {}]):
        kind = row["kind"]
        if kind == "run_started":
            attempts = max(attempts, row["attempt"])
        elif kind == "run":
            require(before.get("kind") == "run_started", "resume_legacy")
        elif kind == "failure_selected":
            used.add((row["item_id"], row["check_id"]))
        elif kind in ("baseline", "promote"):
            incumbent = row["commit"]
        elif kind == "oracle_query":
            require("tree" in row, "resume_legacy")
            commit, receipt = row["commit"], Receipt(**row["receipt"])
            outcome = "promote" if receipt.accept else "reject"
            actual = (after.get("kind"), after.get("commit"), after.get("round"))
            require(actual == (outcome, commit, row["round"]), "resume_unsettled")
            queries.append((row["incumbent"], commit, receipt))
            asked.add((row["incumbent"], row["tree"]))
    require(not queries or queries[-1][2].budget_left > 0, "resume_budget")
    require(incumbent == head, "resume_head")
    try:
        journal = getattr(oracle, "public_queries", lambda: None if rows else [])()
    except (OSError, RuntimeError, KeyError, TypeError, ValueError):
        raise ResumeRefused("resume_journal") from None
    require(journal == queries, "resume_journal")
    refs = runner._git(root, "for-each-ref", "--format=%(objectname)", "refs/evo/")
    commits = {commit for _, commit, _ in queries}
    require(set(refs.splitlines()) <= commits, "resume_ref")
    return head, attempts, max((r["round"] for r in rows), default=0), used, asked
