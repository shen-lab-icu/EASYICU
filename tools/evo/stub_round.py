import argparse
import json
import os
import subprocess
import sys
from contextlib import suppress
from functools import partial
from os import killpg
from pathlib import Path
from signal import SIGKILL
from subprocess import DEVNULL
from time import sleep

from . import edits
from .locks import _Stop
from .oracle import BudgetedOracle
from .runner import Candidate, Ledger, ProbeSet, _git, run_rounds


RUN_TIMEOUT = 14_400


def write_task(task_dir, item_id, *, snapshot_id, stub=False, data_root=None):
    """Stub-only task writer. The ev7b pack builder writes non-stub task.json."""
    if data_root is not None and not stub:
        raise ValueError("data_root requires stub mode")
    task = {"item_id": item_id, "snapshot_id": snapshot_id}
    if data_root is not None:
        task["data_root"] = str(data_root)
    task_dir /= "engine"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.json").write_text(json.dumps(task))


def run_engine(item, skills_dir, task_dir, out_dir, *, stub=False, timeout=RUN_TIMEOUT):
    tree = _git(skills_dir, "rev-parse", "HEAD^{tree}")
    cmd = [sys.executable, "-m", "easyicu.pi_engine.evo", "run", "--item", item]
    dirs = dict(skills=skills_dir, task=task_dir / "engine", out=out_dir)
    for name, path in dirs.items():
        cmd.extend((f"--{name}-dir", str(path)))
    cmd += ["--stub"] if stub else []
    proc = None
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        stderr = open(f"{out_dir}.stderr", "xb", opener=partial(os.open, mode=0o600))
        popen_options = dict(stdout=DEVNULL, start_new_session=True)
        with stderr, subprocess.Popen(cmd, stderr=stderr, **popen_options) as proc:
            try:
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                raise _Stop("engine_timeout") from None
            finally:
                with suppress(ProcessLookupError):
                    killpg(proc.pid, SIGKILL)
        if returncode:
            raise subprocess.CalledProcessError(returncode, cmd)
        pre = json.loads((out_dir / "pre.lock").read_text())
        post = json.loads((out_dir / "post.lock").read_text())
        if pre["skills"]["tree"] == tree and post["sha256"]:
            return out_dir
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
        pass
    finally:
        if proc is not None:
            with suppress(ProcessLookupError):
                for _ in range(20):
                    killpg(proc.pid, 0)
                    sleep(0.05)
                raise _Stop("engine_group_not_empty") from None
    raise edits.IntegrityError("engine locks")


def _synthetic(work, regress_scope):
    source, root, task = work / "source", work / "skills", work / "task"
    source.mkdir(parents=True)
    for name in ("alpha", "beta"):
        (source / f"{name}.md").write_text("before\n" * 3)
    rules = Path(__file__).parents[2] / "src/easyicu/pi_engine/rules"
    edits.init_root(source, rules, root)
    applier = edits.GitApplier(row["path"] for row in edits.inventory(root))
    catalog = work / "tool_catalog.json"
    applier.catalog = (catalog, catalog.stat().st_size) if catalog.is_file() else None
    items = [f"EVX{i:02}" for i in range(1, 5)]
    (task / "engine").mkdir(parents=True)
    (task / "engine/prompt.md").write_text("Compute synthetic summaries.")
    study = dict.fromkeys(("snapshot", "release", "restriction"), "synthetic")
    study.update(database="miiv", data_root=None, check_ids=["b1.1"])
    spec = {"seed": 1, "studies": {"synthetic": study}}
    (task / "engine/task.json").write_text(json.dumps(spec))
    cache, scores = {}, {}

    def run(item, skills, _task, out):
        tree = _git(skills, "rev-parse", "HEAD^{tree}")
        if tree not in cache:
            cache[tree] = run_engine(item, skills, task, out, stub=True)
        files = (skills / "skills").glob("*.md")
        fixed = sum(p.read_text().count("fixed") for p in files)
        passed = item == items[-1] or fixed >= 2 * int(item[-1]) - 1
        scores[cache[tree]] = {"target": passed}
        return cache[tree]

    def propose(evidence):
        ids = [(evidence[0].item_id, evidence[0].check_id)]
        for file in sorted((root / "skills").glob("*.md")):
            path = file.relative_to(root).as_posix()
            count = file.read_text().count("fixed")
            header = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}"
            hunk = " fixed\n" * count + "-before\n+fixed\n" + " before\n" * (2 - count)
            yield Candidate(f"{header}\n@@ -1,3 +1,3 @@\n{hunk}", ids, "synthetic")

    def probes(failure):
        first = work / "tasks" / failure.item_id, "target"
        return ProbeSet(first, first, first, (work / "tasks" / items[-1], "target"))

    (work / "ledger").mkdir()
    ledger = Ledger(work / "ledger/ledger.jsonl")
    hooks = (run, scores.__getitem__, lambda *_: "window", probes, propose)
    oracle = BudgetedOracle(lambda *_: (1.0, (0.0, 2.0)), 3, work / "oracle_private")
    inputs = (root, items, *hooks, applier, oracle, work, ledger)
    settings = {"signed_manifest": applier.manifest(root), "stub": True}
    result = run_rounds(*inputs, regress_scope=regress_scope, **settings)
    print(f"stop={result.stop_reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("stub", "synthetic", "dry-run"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.dry_run and args.manifest:
        try:
            items, budget = edits.load_evolve_manifest(args.manifest)
        except (OSError, ValueError, KeyError, IndexError, edits.IntegrityError):
            parser.error("manifest integrity")
        print(f"evolve_count={len(items)} budget={budget}")
    elif args.stub and args.synthetic and args.work:
        _synthetic(args.work.resolve(), "probes")
    else:
        parser.error("use --stub --synthetic --work or --dry-run --manifest")
