"""Hooks take named JSON inputs and return score or cause objects, candidate lists, or [delta, [lo, hi]] on stdout."""

import argparse
from json import dumps, loads
from pathlib import Path
from shlex import split
from subprocess import PIPE, check_output

from tools.evo import decide, edits, locks, oracle, resume, runner, stub_round


def _locked_bytes(path):
    if path != path.resolve() or not path.is_file() or path.stat().st_nlink != 1:
        raise locks.IntegrityError("pack link or missing file")
    return path.read_bytes()


def _copy_task(pack, path, target):
    source, engine = pack / path / "engine", target / "engine"
    decide.private_path(engine, (pack,))
    task, prompt = map(_locked_bytes, (source / "task.json", source / "prompt.md"))
    loads(task, object_hook=lambda d: locks._gate("data_root" not in d, "data_root"))
    if engine.exists() or engine.is_symlink():
        existing = [_locked_bytes(engine / key) for key in ("task.json", "prompt.md")]
        locks._gate(existing == [task, prompt], "pack_mismatch", locks.IntegrityError)
        return
    engine.mkdir(parents=True)
    (engine / "task.json").write_bytes(task)
    (engine / "prompt.md").write_bytes(prompt)


def build_packs(pack, tasks):
    probes = {}
    for item, target in tasks.items():
        if not item or Path(item).name != item or item == "..":
            raise locks.IntegrityError("pack item")
        _copy_task(pack, item, target)
        index = pack / item / "probes.json"
        if not (index.exists() or index.is_symlink()):
            continue
        for slot, (check, pairs) in enumerate(loads(_locked_bytes(index)).items()):
            entries = [(Path(path), key) for path, key in pairs]
            if len(entries) != 4 or len({path for path, _ in entries}) != 4:
                raise locks.IntegrityError("probe dirs")
            owners = [path.parts[0] if path.parts else None for path, _ in entries]
            if (owners[0], entries[0][1]) != (item, check) or owners[-1] == item:
                raise locks.IntegrityError("probe selection")
            cases = []
            for number, ((path, key), owner) in enumerate(zip(entries, owners)):
                dest = tasks[owner] / "probes" / item / str(slot) / str(number)
                _copy_task(pack, path, dest)
                cases.append((dest, key))
            probes[item, check] = runner.ProbeSet(*cases)
    return lambda failure: probes[failure.item_id, failure.check_id]


def parser():
    class RoundParser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError

    cli = RoundParser(add_help=False, allow_abbrev=False)
    for name in ("manifest", "work", "skills-root", "pack", "oracle-dir"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("score", "classify", "propose", "decide"):
        cli.add_argument(f"--{name}-cmd", required=True)
    cli.add_argument("--max-rounds", type=int, required=True)
    return cli


def command(text, *keys, rows=None):
    def invoke(*values):
        payload = dumps(dict(zip(keys, values)), default=str).encode()
        output = loads(check_output(split(text), input=payload, stderr=PIPE))
        return [rows(**entry) for entry in output] if rows else output

    return invoke


def main(argv=None):
    args = parser().parse_args(argv)
    (rounds := args.max_rounds) > 0 or parser().error("--max-rounds must be positive")
    work, root, pack = args.work.resolve(), args.skills_root, args.pack.absolute()
    roots = (work, root, pack, work / "runs", Path.cwd())
    oracle_dir = decide.private_path(args.oracle_dir.absolute(), roots)
    items, budget = locks.load_evolve_manifest(args.manifest)
    tasks = {item: work / "tasks" / item for item in items}
    score = command(args.score_cmd, "out_dir")
    classify = command(args.classify_cmd, "item_id", "check_id", "out_dir")
    propose = command(args.propose_cmd, "evidence", rows=runner.Candidate)
    decision = command(args.decide_cmd, "incumbent", "candidate")
    evaluate = decide.make_evaluate(decision, oracle_dir, seed=None, runner_roots=roots)
    git = edits.GitApplier(entry["path"] for entry in edits.inventory(root))
    budgeted = oracle.BudgetedOracle(evaluate, budget, oracle_dir)
    ledger = work / "ledger/ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    state = git, budgeted, work, resume.snapshot(ledger)[0]
    hooks = stub_round.run_engine, score, classify, None, propose
    opts = dict(tasks=tasks, audit=locks.run_audit, signed_manifest=git.manifest(root))
    opts["prepare"] = lambda: build_packs(pack, tasks)
    return runner.run_rounds(root, items, *hooks, *state, max_rounds=rounds, **opts)


if __name__ == "__main__":
    try:
        raise SystemExit(int(main().stop_reason in {"isolation", "integrity"}))
    except resume.ResumeRefused as error:
        raise SystemExit(str(error)) from None
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
