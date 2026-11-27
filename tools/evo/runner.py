"""Evaluate evolve edits on isolated skills trees."""

import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .locks import IntegrityError, _Stop, run_binding
from . import resume

CAUSES = frozenset(
    "cohort_definition variable_mapping window unit estimator ci_method "
    "data_release api_gap unresolvable".split()
)
REPAIRABLE_DEFAULT = CAUSES - {"data_release", "api_gap", "unresolvable"}
RECEIPT_FIELDS = ("receipt_id", "accept", "query_index", "budget_left")
ZERO = "0" * 64
STOP_ERRORS = {
    "IntegrityError": "integrity",
    "BudgetExhausted": "budget",
    "NotCurrentIncumbent": "not_current_incumbent",
}
PRIVATE_FIELDS = {"delta", "delta_pp", "ci", "ci95", "ci95_pp"}


@dataclass(frozen=True)
class Failure:
    item_id: str
    check_id: str
    cause: str
    out_dir: Path | None


@dataclass(frozen=True)
class ProbeSet:
    original: tuple[Path, str]
    paraphrase_1: tuple[Path, str]
    paraphrase_2: tuple[Path, str]
    second_paper: tuple[Path, str]


@dataclass(frozen=True)
class Candidate:
    diff: str
    failure_ids: list[tuple[str, str]]
    rationale: str
    proposer_model: str = ""
    review_receipt: str = ""


@dataclass(frozen=True)
class RoundResult:
    incumbent: str
    stop_reason: str


def _guard_fields(fields):
    keys = {key.lower() for key in fields}
    if keys & PRIVATE_FIELDS or any(key.startswith("holdout") for key in keys):
        raise ValueError("private ledger field")
    return fields


def _ledger_state(path, rows=None):
    seq, tip = 0, ZERO
    with path.open("rb") as stream:
        for seq, line in enumerate(stream, 1):
            row = json.loads(line, object_hook=_guard_fields)
            if row["seq"] != seq or row["prev_sha256"] != tip:
                raise ValueError("invalid ledger chain")
            tip = sha256(line).hexdigest()
            if rows is not None:
                rows.append(row)
    if path.with_suffix(".sha256").read_text() != tip:
        raise ValueError("invalid ledger tip")
    return seq, tip


def verify_ledger(path):
    _ledger_state(Path(path))


class Ledger:
    def __init__(self, path, *, rows=None):
        self.path = Path(path)
        self.anchor = self.path.with_suffix(".sha256")
        self.seq, self.tip = (0, ZERO)
        if self.path.exists() or self.anchor.exists():
            self.seq, self.tip = _ledger_state(self.path, rows)

    def append(self, kind, **fields):
        row = {"round": 0} | fields
        row.update(seq=self.seq + 1, ts=datetime.now(timezone.utc).isoformat())
        row.update(kind=kind, prev_sha256=self.tip)
        line = (json.dumps(row) + "\n").encode()
        json.loads(line, object_hook=_guard_fields)
        with self.path.open("ab") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        tip = sha256(line).hexdigest()
        pending = self.anchor.with_suffix(".pending")
        pending.write_text(tip)
        pending.replace(self.anchor)
        self.seq, self.tip = row["seq"], tip


def _git(root, *args, patch=None):
    command = ["git", "-C", str(root), *args]
    result = subprocess.run(command, input=patch, capture_output=True, check=True)
    return result.stdout.decode().strip()


def run_rounds(
    skills_root,
    evolve_items: list[str],
    run,
    score,
    classify,
    probes,
    propose,
    applier,
    oracle,
    work_dir,
    ledger,
    max_rounds=4,
    max_candidates=6,
    max_attempts=260,
    repairable=REPAIRABLE_DEFAULT,
    regress_scope="probes",
    *,
    audit=None,
    signed_manifest: dict[str, str],
    tasks: dict[str, Path] | None = None,
    stub: bool = False,
    prepare=None,
):
    if not stub and audit is None:
        raise IntegrityError("audit is required for non-stub rounds")
    root, work = Path(skills_root).absolute(), Path(work_dir).resolve()
    tasks = {
        item: work / "tasks" / item if tasks is None else Path(tasks[item]).resolve()
        for item in sorted(evolve_items)
    }
    work.mkdir(parents=True, exist_ok=True)
    incumbent, attempts, last_round, used, asked = resume.hydrate(ledger, oracle, root)
    probes = prepare() if prepare is not None else probes

    def note(kind, **fields):
        if kind in {"baseline", "promote"}:
            fields.update(commit=incumbent, tree=_git(root, "rev-parse", "HEAD^{tree}"))
        if kind in {"baseline", "probe"}:
            fields.update(seed_honoured=False, stub=stub)
        ledger.append(kind, round=number, **fields)

    def verify(tree):
        applier.verify(tree, manifests[tree])

    def limit():
        if attempts >= max_attempts:
            raise _Stop("attempts")

    def evaluate(tree, item, task=None):
        task = task or tasks[item]
        nonlocal attempts
        limit()
        attempts += 1
        verify(tree)
        run_dir, out = work / "runs" / str(attempts), None
        try:
            note("run_started", attempt=attempts, item_id=item)
            out = run(item, tree, task, run_dir)
        finally:
            verify(tree)
            bindings = {"stub": True} if stub else run_binding(run_dir, out)
        if audit:
            note("run", item_id=item, seed_honoured=False, **bindings, **audit(out))
        checks = score(out)
        return out, {key for key in checks if checks[key]}, set(checks)

    def stage(folder, diffs, **fields):
        tree = Path(scratch) / folder.name
        verify(root)
        _git(root, "clone", "--local", str(root), str(tree))
        applier.verify(tree, manifests[root])
        units = set()
        try:
            for diff in diffs:
                units.update(applier.changed_units(tree, diff))
                applier.apply(tree, diff, f"Evolve {number} {folder.name}")
        except RuntimeError as error:
            if type(error).__name__ != "EditRefused":
                raise
            reason = "edit_refused" if fields else str(error)
            note("reject", reason=reason, **fields)
            return None, set()
        manifests[tree] = applier.manifest(tree)
        return tree, units

    def probe(tree, cases):
        gain, passed = 0, True
        for index, (task, check) in enumerate(vars(cases).values()):
            task = Path(task).resolve()
            owners = [item for item, base in tasks.items() if task.is_relative_to(base)]
            if len(owners) != 1:
                raise _Stop("isolation")
            item = owners.pop()
            _, before, checks = incumbent_probe(root, item, task)
            _, after, _ = evaluate(tree, item, task)
            fixed = (after - before) & checks
            gain += len(fixed)
            passed &= before <= after and check in (after if index == 3 else fixed)
        regressions = 0
        if passed and regress_scope == "evolve":
            for item, task in tasks.items():
                regressions += len(baseline[item][1] - evaluate(tree, item, task)[1])
        return passed, gain, regressions

    reason, number = "max_rounds", last_round
    stop_fields = {}
    try:
        if not repairable <= CAUSES:
            raise _Stop("integrity")
        manifests = {root: dict(signed_manifest)}
        verify(root)
        for number in range(last_round + 1, max_rounds + 1):
            baseline = {item: evaluate(root, item) for item in tasks}
            note("baseline")
            selected = None
            for item, (out, passed, checks) in baseline.items():
                for check in sorted(checks - passed):
                    verdict = classify(item, check, out)
                    cause = verdict.get("cause") if audit else verdict
                    if not isinstance(cause, str) or cause not in CAUSES:
                        raise _Stop("integrity")
                    if cause in repairable and (item, check) not in used:
                        selected = Failure(item, check, cause, out)
                        break
                if selected:
                    break
            if selected is None or selected.item_id not in tasks:
                raise _Stop("isolation" if selected else "no_eligible")
            if audit and not (signoff := verdict.get("signoff_id")):
                raise _Stop("integrity")
            used.add((item, check))
            fields = dict(item_id=item, check_id=check, cause=cause)
            note("failure_selected", **fields, signoff_id=signoff if audit else None)
            if audit:
                fields["pointers"] = verdict.get("pointers", [])
            evidence = fields if audit else [Failure(item, check, cause, None)]
            candidates = list(propose(evidence))[: min(max_candidates, 6)]
            incumbent_probe = lru_cache(None)(evaluate)
            cases = probes(selected) if candidates else None
            folder = work / f"r{number}"
            with TemporaryDirectory(dir=work) as scratch:
                diffs, occupied, singles = [], set(), {}
                for k, candidate in enumerate(candidates, 1):
                    if any(item not in tasks for item, _ in candidate.failure_ids):
                        raise _Stop("isolation")
                    path = folder / f"c{k}"
                    cid = {"candidate": path.name}
                    model, review = candidate.proposer_model, candidate.review_receipt
                    if audit and not (model and review):
                        note("reject", reason="audit_fields", **cid)
                        continue
                    path.mkdir(parents=True)
                    patch = candidate.diff.encode()
                    (path / "patch.diff").write_bytes(patch)
                    tree, units = stage(path, [candidate.diff], **cid)
                    if tree is None:
                        continue
                    note(
                        "candidate",
                        commit=_git(tree, "rev-parse", "HEAD"),
                        failure_ids=candidate.failure_ids,
                        proposer_model=model,
                        review_receipt=review,
                        unit_ids=sorted(units),
                        diff_sha256=sha256(patch).hexdigest(),
                        diff_size=len(patch),
                        **cid,
                    )
                    passed, gain, regressions = probe(tree, cases)
                    result = {"passed": passed, "gain": gain}
                    note("probe", evolve_regressions=regressions, **result, **cid)
                    if not passed or occupied & units:
                        reason = "unit_conflict" if passed else "probe"
                        note("reject", reason=reason, **cid)
                        continue
                    diffs.append(candidate.diff)
                    occupied.update(units)
                    singles[tree] = (gain, -len(patch))
                if not diffs:
                    raise _Stop("no_eligible")
                best = max(singles, key=singles.__getitem__)
                bundle, units = stage(folder / "bundle", diffs)
                if bundle:
                    sha = _git(bundle, "rev-parse", "HEAD")
                    note("bundle", commit=sha, unit_ids=sorted(units), size=len(diffs))
                for name, tree in (("bundle", bundle or best), ("best-single", best)):
                    limit()
                    verify(root)
                    verify(tree)
                    tree_id = _git(tree, "rev-parse", "HEAD^{tree}")
                    if (pair := (incumbent, tree_id)) in asked:
                        continue
                    asked.add(pair)
                    commit = _git(tree, "rev-parse", "HEAD")
                    _git(root, "fetch", str(tree), f"HEAD:refs/evo/r{number}/{name}")
                    receipt = oracle.query(incumbent, commit)
                    fields = {key: getattr(receipt, key) for key in RECEIPT_FIELDS}
                    query = {"incumbent": incumbent, "commit": commit, "tree": tree_id}
                    note("oracle_query", **query, receipt=fields)
                    if receipt.accept:
                        verify(root)
                        verify(tree)
                        _git(root, "merge", "--ff-only", commit)
                        try:
                            applier.verify(root, manifests[tree])
                        except RuntimeError:
                            _git(root, "reset", "--hard", incumbent)
                            _git(root, "clean", "-ffdx")
                            raise
                        incumbent, manifests[root] = commit, manifests[tree]
                        note("promote")
                    else:
                        note("reject", commit=commit, reason="oracle")
                    if receipt.budget_left == 0:
                        raise _Stop("budget")
                    if receipt.accept:
                        break
    except _Stop as error:
        reason, *detail = error.args
        stop_fields = {"engine_reason": detail[0]} if detail else {}
    except RuntimeError as error:
        reason = STOP_ERRORS.get(type(error).__name__)
        if reason is None:
            raise
    note("stop", reason=reason, commit=incumbent, **stop_fields)
    return RoundResult(incumbent, reason)
