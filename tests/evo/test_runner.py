import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ITEMS = [f"EVX{i:02}" for i in range(1, 5)]
TARGET = "target"
OTHER = "other"
REPO = Path(__file__).resolve().parents[2]
BASE_SKILL = "base\nalpha context\nseparator\nbeta context\nbase\n"


class IntegrityError(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


class EditRefused(RuntimeError):
    pass


def git(root, *args, patch=None):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        input=patch,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Applier:
    def __init__(self):
        self.signatures = []

    def manifest(self, root):
        signed = {path.name: digest(path) for path in (root / "skills").glob("*.md")}
        self.signatures.append((root, signed))
        return signed

    def verify(self, root, signed):
        current = {path.name: digest(path) for path in (root / "skills").glob("*.md")}
        if current != signed:
            raise IntegrityError

    def changed_units(self, root, diff):
        return {
            Path(line.split()[1]).stem
            for line in diff.splitlines()
            if line.startswith("+++ ")
        }

    def apply(self, root, diff, message):
        git(root, "apply", "-", patch=diff)
        git(root, "commit", "-qam", message)
        return git(root, "rev-parse", "HEAD")


class Oracle:
    def __init__(self):
        self.calls = []
        self.decisions = [(True, 2)]

    def query(self, incumbent, candidate):
        self.calls.append((incumbent, candidate))
        if not self.decisions:
            raise BudgetExhausted
        accept, budget_left = self.decisions.pop(0)
        return SimpleNamespace(
            receipt_id="synthetic",
            accept=accept,
            query_index=len(self.calls),
            budget_left=budget_left,
        )


@pytest.fixture
def runner():
    from tools.evo import runner

    return runner


@pytest.fixture
def scenario(tmp_path, monkeypatch, runner):
    monkeypatch.setenv("GIT_AUTHOR_NAME", "EVO")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "evo@example.invalid")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "EVO")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "evo@example.invalid")
    root = tmp_path / "incumbent"
    root.mkdir()
    git(root, "init", "-q")
    skills = root / "skills"
    skills.mkdir()
    for name in ("alpha", "beta"):
        (skills / f"{name}.md").write_text(BASE_SKILL)
    git(root, "add", ".")
    git(root, "commit", "-qm", "synthetic skills")

    applier, oracle = Applier(), Oracle()
    work, log = tmp_path / "work", tmp_path / "ledger.jsonl"
    tasks = [work / "tasks" / item for item in ITEMS]
    evidence, markers, candidates, runs, scored = [], {}, [], [], {}
    baseline = [{TARGET: False, OTHER: True} for _ in tasks]

    def run(item, skills_dir, task_dir, out_dir):
        runs.append((item, skills_dir, task_dir))
        is_variant = task_dir.name == "variant"
        task_index = tasks.index(task_dir.parent if is_variant else task_dir)
        active = {
            marker
            for path in (skills_dir / "skills").glob("*.md")
            for marker in path.read_text().splitlines()
        }
        checks = dict(baseline[task_index])
        for marker in sorted(active & markers.keys()):
            checks.update(markers[marker][task_index])
        if is_variant:
            checks[OTHER] = True
        scored[out_dir] = checks
        return out_dir

    def propose(failures):
        evidence.extend(failures)
        return candidates

    def add(
        marker, unit="alpha", *, misses=(), regress=None, gain=False, second_hunk=False
    ):
        improvement = [{TARGET: i not in misses} for i in range(len(tasks))]
        if regress is not None:
            improvement[regress][OTHER] = False
        if gain:
            for checks in improvement:
                checks["bonus"] = True
            for checks in baseline:
                checks["bonus"] = False
        markers[marker] = improvement
        patch = f"--- a/skills/{unit}.md\n+++ b/skills/{unit}.md\n"
        if second_hunk:
            patch += f"@@ -4,2 +4,2 @@\n beta context\n-base\n+{marker}\n"
        else:
            patch += f"@@ -1,2 +1,2 @@\n-base\n+{marker}\n alpha context\n"
        candidates.append(runner.Candidate(patch, [(ITEMS[0], TARGET)], "synthetic"))

    def execute(**updates):
        options = dict(
            skills_root=root,
            evolve_items=ITEMS,
            run=run,
            score=scored.__getitem__,
            classify=lambda *_: "window",
            probes=lambda _: runner.ProbeSet(*[(task, TARGET) for task in tasks]),
            propose=propose,
            applier=applier,
            oracle=oracle,
            work_dir=work,
            ledger=runner.Ledger(log),
            max_rounds=1,
        )
        return runner.run_rounds(**(options | updates))

    return SimpleNamespace(
        add=add,
        execute=execute,
        root=root,
        skills=skills,
        work=work,
        tasks=tasks,
        log=log,
        applier=applier,
        oracle=oracle,
        evidence=evidence,
        runs=runs,
        run=run,
        score=scored.__getitem__,
        baseline=baseline,
        initial=git(root, "rev-parse", "HEAD"),
        rows=lambda kind: [
            row
            for line in log.read_text().splitlines()
            if (row := json.loads(line))["kind"] == kind
        ],
    )


@pytest.mark.parametrize(
    ("misses", "regress", "passes"),
    [((2,), None, False), ((3,), None, False), ((), 2, False), ((), None, True)],
    ids=["paraphrase", "second-paper", "regression", "clean"],
)
def test_probe(scenario, misses, regress, passes):
    scenario.add("fix", misses=misses, regress=regress)
    scenario.execute()
    assert [row["passed"] for row in scenario.rows("probe")] == [passes]
    assert bool(scenario.oracle.calls) == passes
    if passes:
        assert scenario.rows("probe")[0]["gain"] == 4
    assert scenario.rows("baseline")[0].get("seed_honoured") is False
    assert scenario.rows("probe")[0].get("seed_honoured") is False


def test_target_must_start_failed(scenario):
    scenario.baseline[1][TARGET] = True
    scenario.add("fix")
    scenario.execute()
    assert not scenario.rows("probe")[0]["passed"]


@pytest.mark.parametrize(("scope", "passes"), [("probes", True), ("evolve", False)])
def test_evolve_regression_scope(scenario, runner, scope, passes):
    scenario.add("fix", regress=3)
    paths = scenario.tasks[:3] + [scenario.tasks[3] / "variant"]
    scenario.execute(
        probes=lambda _: runner.ProbeSet(*[(path, TARGET) for path in paths]),
        regress_scope=scope,
    )
    assert [row["passed"] for row in scenario.rows("probe")] == [passes]


@pytest.mark.parametrize("same_unit", [False, True], ids=["disjoint", "conflict"])
def test_bundle(scenario, same_unit):
    scenario.add("first")
    scenario.add("second", "alpha" if same_unit else "beta", second_hunk=same_unit)
    result = scenario.execute()
    assert len(scenario.oracle.calls) == 1
    assert scenario.oracle.calls[0] == (scenario.initial, result.incumbent)
    assert result.incumbent == git(scenario.root, "rev-parse", "HEAD")
    alpha = (scenario.skills / "alpha.md").read_text().splitlines()
    beta = (scenario.skills / "beta.md").read_text().splitlines()
    assert alpha[0] == "first"
    assert alpha[-1] == "base"
    assert beta[0] == ("base" if same_unit else "second")
    assert [row["reason"] for row in scenario.rows("reject")] == (
        ["unit_conflict"] if same_unit else []
    )


@pytest.mark.parametrize(
    ("higher_gain", "remaining"),
    [(True, 1), (False, 1), (True, 0)],
    ids=["gain", "smaller-diff", "no-budget"],
)
def test_bundle_fallback(scenario, higher_gain, remaining):
    scenario.add("x")
    scenario.add("longer-fix", "beta", gain=higher_gain)
    scenario.oracle.decisions = [(False, remaining), (True, 0)]
    result = scenario.execute()
    assert len(scenario.oracle.calls) == (2 if remaining else 1)
    assert result.stop_reason == "budget"
    if not remaining:
        assert result.incumbent == scenario.initial
        return
    best_root = scenario.work / "r1" / ("c2" if higher_gain else "c1")
    best = next(
        row["commit"]
        for row in scenario.rows("candidate")
        if row["candidate"] == best_root.name
    )
    assert scenario.oracle.calls[1] == (scenario.initial, best)
    assert result.incumbent == best


def test_budget_exception(scenario):
    scenario.add("fix")
    scenario.oracle.decisions.clear()
    result = scenario.execute(max_rounds=3)
    assert result.stop_reason == "budget"
    assert len(scenario.rows("baseline")) == len(scenario.oracle.calls) == 1


def test_stale_incumbent_stops_rounds(scenario, monkeypatch):
    class NotCurrentIncumbent(RuntimeError):
        pass

    def query(incumbent, candidate):
        scenario.oracle.calls.append((incumbent, candidate))
        raise NotCurrentIncumbent

    scenario.add("fix")
    monkeypatch.setattr(scenario.oracle, "query", query)
    result = scenario.execute(max_rounds=4)

    assert result.stop_reason == "not_current_incumbent"
    assert len(scenario.oracle.calls) == len(scenario.rows("baseline")) == 1
    assert not scenario.rows("oracle_query")
    assert not scenario.rows("promote")
    assert (
        result.incumbent == git(scenario.root, "rev-parse", "HEAD") == scenario.initial
    )
    assert scenario.rows("stop")[0]["reason"] == "not_current_incumbent"


def test_attempt_cap(scenario):
    scenario.add("fix")
    result = scenario.execute(max_attempts=2)
    assert result.stop_reason == "attempts"
    assert len(scenario.runs) == 2
    assert not scenario.oracle.calls


@pytest.mark.parametrize("timing", ["between", "during-incumbent", "during-candidate"])
def test_integrity(scenario, timing):
    scored = []

    def run(item, root, task, out):
        result = scenario.run(item, root, task, out)
        if (timing == "during-incumbent" and root == scenario.root) or (
            timing == "during-candidate" and root != scenario.root
        ):
            (root / "skills" / "alpha.md").write_text("tampered\n")
        return result

    def score(out):
        scored.append(out)
        if timing == "between" and len(scenario.runs) == 1:
            (scenario.skills / "alpha.md").write_text("tampered\n")
        return scenario.score(out)

    scenario.add("fix")
    result = scenario.execute(run=run, score=score)
    assert result.stop_reason == "integrity"
    assert not scenario.oracle.calls
    assert scenario.rows("stop")[0]["reason"] == "integrity"
    if timing == "between":
        assert len(scenario.runs) == 1
    else:
        assert len(scored) == len(scenario.runs) - 1


@pytest.mark.parametrize("change", ["edit", "delete", "swap", "delete-tip", "edit-tip"])
def test_ledger_chain(tmp_path, runner, change):
    path = tmp_path / "ledger.jsonl"
    ledger = runner.Ledger(path)
    ledger.append("baseline")
    ledger.append("reject")
    first, second = path.read_bytes().splitlines(keepends=True)
    assert json.loads(first)["prev_sha256"] == "0" * 64
    assert json.loads(second)["prev_sha256"] == hashlib.sha256(first).hexdigest()
    runner.verify_ledger(path)
    with path.open("wb") as stream:
        stream.write(
            {
                "edit": first.replace(b"baseline", b"candidate") + second,
                "delete": second,
                "swap": second + first,
                "delete-tip": first,
                "edit-tip": first + second.replace(b"reject", b"accept"),
            }[change]
        )
    with pytest.raises(ValueError):
        runner.verify_ledger(path)


@pytest.mark.parametrize(
    "field", ["delta", "delta_pp", "ci", "ci95", "ci95_pp", "holdout_private"]
)
def test_ledger_private_fields(tmp_path, runner, field):
    path = tmp_path / "ledger.jsonl"
    ledger = runner.Ledger(path)
    ledger.append("baseline")
    original = path.read_bytes()
    with pytest.raises(ValueError):
        ledger.append("oracle_query", **{field: True})
    with pytest.raises(ValueError):
        ledger.append("oracle_query", receipt={field: True})
    assert path.read_bytes() == original
    runner.verify_ledger(path)


def test_proposer_isolation(scenario):
    scenario.add("fix")
    scenario.execute()
    assert [failure.item_id for failure in scenario.evidence] == [ITEMS[0]]
    assert set(vars(scenario.evidence[0])) == {
        "item_id",
        "check_id",
        "cause",
        "out_dir",
    }


def test_proposer_rejects_foreign_item(scenario, runner, monkeypatch):
    make_failure = runner.Failure
    monkeypatch.setattr(
        runner,
        "Failure",
        lambda _, check, cause, out: make_failure("FOREIGN", check, cause, out),
    )
    result = scenario.execute()
    assert result.stop_reason == "isolation"
    assert not scenario.evidence


def test_probe_rejects_foreign_task(scenario, runner):
    scenario.add("fix")
    paths = scenario.tasks[:3] + [scenario.work / "tasks" / "FOREIGN"]
    result = scenario.execute(
        probes=lambda _: runner.ProbeSet(*[(path, TARGET) for path in paths])
    )
    assert result.stop_reason == "isolation"
    assert not scenario.oracle.calls
    assert all(item in ITEMS for item, *_ in scenario.runs)


def test_no_private_dependencies():
    source = (REPO / "tools" / "evo" / "runner.py").read_text()
    for name in ("split_frozen", "sealed_ref", "build_ref", "HO30", "scorer"):
        assert name not in source


@pytest.mark.parametrize("accept", [False, True], ids=["reject", "accept"])
def test_promotion_and_cleanup(scenario, accept):
    scenario.add("fix")
    scenario.add("bad", "beta", misses=(2,))
    scenario.oracle.decisions = [(accept, 0)]
    result = scenario.execute()
    assert (result.incumbent != scenario.initial) == accept
    assert git(scenario.root, "rev-parse", "HEAD") == result.incumbent
    git(
        scenario.root, "merge-base", "--is-ancestor", scenario.initial, result.incumbent
    )
    assert not list(scenario.work.glob("r*/*/skills"))
    assert len(list(scenario.work.glob("r*/c*/patch.diff"))) == 2
    signed = [
        manifest
        for root, manifest in scenario.applier.signatures
        if root == scenario.root or (accept and root.parent.name == "bundle")
    ]
    assert len(signed) == (2 if accept else 1)
    assert signed[-1]["alpha.md"] == digest(scenario.skills / "alpha.md")


@pytest.mark.slow
def test_stub_end_to_end(tmp_path, runner):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.evo.stub_round",
            "--stub",
            "--synthetic",
            "--work",
            str(tmp_path),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        timeout=420,
    )
    assert result.returncode == 0
    assert (
        "stop reason: budget" in result.stdout
        or "stop reason: no_eligible" in result.stdout
    )
    log = tmp_path / "ledger" / "ledger.jsonl"
    runner.verify_ledger(log)
    kinds = {json.loads(line)["kind"] for line in log.read_text().splitlines()}
    assert {"probe", "oracle_query"} <= kinds
    assert any((tmp_path / "runs").glob("*/events.jsonl"))
