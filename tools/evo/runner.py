"""Evaluate evolve edits on isolated skills trees."""

import json
import shutil
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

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
    out_dir: Path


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


@dataclass(frozen=True)
class RoundResult:
    incumbent: str
    stop_reason: str


def _guard_fields(fields):
    if any(key in PRIVATE_FIELDS or key.startswith("holdout") for key in fields):
        raise ValueError("private ledger field")
    return fields


def _ledger_state(path):
    seq, tip = 0, ZERO
    with path.open("rb") as stream:
        for seq, line in enumerate(stream, 1):
            row = json.loads(line, object_hook=_guard_fields)
            if row["seq"] != seq or row["prev_sha256"] != tip:
                raise ValueError("invalid ledger chain")
            tip = sha256(line).hexdigest()
    if path.with_suffix(".sha256").read_text() != tip:
        raise ValueError("invalid ledger tip")
    return seq, tip


def verify_ledger(path):
    _ledger_state(Path(path))


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.anchor = self.path.with_suffix(".sha256")
        self.seq, self.tip = (0, ZERO)
        if self.path.exists() or self.anchor.exists():
            self.seq, self.tip = _ledger_state(self.path)

    def append(self, kind, **fields):
        row = {"round": 0} | fields
        row.update(seq=self.seq + 1, ts=datetime.now(timezone.utc).isoformat())
        row.update(kind=kind, prev_sha256=self.tip)
        line = (json.dumps(row) + "\n").encode()
        json.loads(line, object_hook=_guard_fields)
        with self.path.open("ab") as stream:
            stream.write(line)
        tip = sha256(line).hexdigest()
        pending = self.anchor.with_suffix(".pending")
        pending.write_text(tip)
        pending.replace(self.anchor)
        self.seq, self.tip = row["seq"], tip


def _git(root, *args, patch=None):
    command = ["git", "-C", str(root), *args]
    result = subprocess.run(command, input=patch, capture_output=True, check=True)
    return result.stdout.decode().strip()


class _Stop(RuntimeError):
    pass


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
):
    """Resolve probe tasks within the evolve directories under work_dir/tasks."""
    root, work = Path(skills_root).resolve(), Path(work_dir).resolve()
    tasks = {item: work / "tasks" / item for item in sorted(evolve_items)}
    work.mkdir(parents=True, exist_ok=True)
    incumbent = _git(root, "rev-parse", "HEAD")
    attempts, number, used = 0, 0, set()

    def note(kind, **fields):
        if kind in {"baseline", "probe"}:
            fields["seed_honoured"] = False
        ledger.append(kind, round=number, **fields)

    def note_incumbent(kind):
        note(kind, commit=incumbent, tree=_git(root, "rev-parse", "HEAD^{tree}"))

    def verify(tree):
        applier.verify(tree, manifests[tree])

    def limit():
        if attempts >= max_attempts:
            raise _Stop("attempts")

    def evaluate(tree, item, task):
        nonlocal attempts
        limit()
        attempts += 1
        verify(tree)
        try:
            out = run(item, tree, task, work / "runs" / str(attempts))
        finally:
            verify(tree)
        checks = score(out)
        return out, {key for key in checks if checks[key]}, set(checks)

    def stage(folder, diffs):
        tree = folder / "skills"
        tree.mkdir(parents=True)
        staging.callback(shutil.rmtree, tree, ignore_errors=True)
        verify(root)
        _git(root, "clone", "--local", str(root), str(tree))
        applier.verify(tree, manifests[root])
        units = set()
        for diff in diffs:
            units.update(applier.changed_units(tree, diff))
            applier.apply(tree, diff, f"Evolve {number} {folder.name}")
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
            _, before, checks = evaluate(root, item, task)
            _, after, _ = evaluate(tree, item, task)
            fixed = (after - before) & checks
            gain += len(fixed)
            passed &= before <= after and check in (after if index == 3 else fixed)
        if passed and regress_scope == "evolve":
            for item, task in tasks.items():
                _, after, _ = evaluate(tree, item, task)
                passed &= baseline[item][1] <= after
        return passed, gain

    reason = "max_rounds"
    try:
        manifests = {root: applier.manifest(root)}
        for number in range(1, max_rounds + 1):
            baseline = {
                item: evaluate(root, item, task) for item, task in tasks.items()
            }
            note_incumbent("baseline")
            selected = None
            for item, (out, passed, checks) in baseline.items():
                for check in sorted(checks - passed):
                    cause = classify(item, check, out)
                    if (
                        selected is None
                        and cause in repairable
                        and (item, check) not in used
                    ):
                        selected = Failure(item, check, cause, out)
            if selected is None:
                raise _Stop("no_eligible")
            if selected.item_id not in tasks:
                raise _Stop("isolation")
            used.add((selected.item_id, selected.check_id))
            note(
                "failure_selected",
                item_id=selected.item_id,
                check_id=selected.check_id,
                cause=selected.cause,
            )
            candidates = propose([selected])[: min(max_candidates, 6)]
            cases = probes(selected) if candidates else None
            folder = work / f"r{number}"
            with ExitStack() as staging:
                diffs, occupied, singles = [], set(), {}
                for k, candidate in enumerate(candidates, 1):
                    path = folder / f"c{k}"
                    path.mkdir(parents=True)
                    patch = candidate.diff.encode()
                    (path / "patch.diff").write_bytes(patch)
                    cid = {"candidate": path.name}
                    try:
                        tree, units = stage(path, [candidate.diff])
                    except RuntimeError as error:
                        if type(error).__name__ != "EditRefused":
                            raise
                        note("reject", reason="edit_refused", **cid)
                        continue
                    commit = _git(tree, "rev-parse", "HEAD")
                    note(
                        "candidate",
                        commit=commit,
                        unit_ids=sorted(units),
                        diff_sha256=sha256(patch).hexdigest(),
                        diff_size=len(patch),
                        **cid,
                    )
                    passed, gain = probe(tree, cases)
                    note("probe", passed=passed, gain=gain, **cid)
                    if not passed or occupied & units:
                        note(
                            "reject",
                            reason="unit_conflict" if passed else "probe",
                            **cid,
                        )
                        continue
                    diffs.append(candidate.diff)
                    occupied.update(units)
                    singles[tree] = (gain, -len(patch))
                if not diffs:
                    raise _Stop("no_eligible")
                bundle, units = stage(folder / "bundle", diffs)
                commit = _git(bundle, "rev-parse", "HEAD")
                note("bundle", commit=commit, unit_ids=sorted(units), size=len(diffs))
                for tree in (bundle, max(singles, key=singles.get)):
                    limit()
                    verify(root)
                    verify(tree)
                    commit = _git(tree, "rev-parse", "HEAD")
                    receipt = oracle.query(incumbent, commit)
                    fields = {key: getattr(receipt, key) for key in RECEIPT_FIELDS}
                    note("oracle_query", incumbent=incumbent, commit=commit, **fields)
                    if receipt.accept:
                        verify(root)
                        verify(tree)
                        _git(root, "fetch", str(tree), commit)
                        _git(root, "merge", "--ff-only", commit)
                        incumbent = commit
                        applier.verify(root, manifests[tree])
                        manifests[root] = applier.manifest(root)
                        note_incumbent("promote")
                    else:
                        note("reject", commit=commit, reason="oracle")
                    if receipt.budget_left == 0:
                        raise _Stop("budget")
                    if receipt.accept:
                        break
    except _Stop as error:
        reason = str(error)
    except RuntimeError as error:
        reason = STOP_ERRORS.get(type(error).__name__)
        if reason is None:
            raise
    note("stop", reason=reason, commit=incumbent)
    return RoundResult(incumbent, reason)
