import argparse
import subprocess
from pathlib import Path

from . import edits
from .oracle import BudgetedOracle
from .runner import Candidate, Ledger, ProbeSet, _git, run_rounds


def _synthetic(work: Path, regress_scope: str) -> None:
    root, source = work / "skills", work / "source"
    for directory in ("skills", "rules"):
        (source / directory).mkdir(parents=True)
    for skill in ("alpha", "beta"):
        (source / "skills" / f"{skill}.md").write_text("base\n")
    rule = '{"rule_id":"rule","validator":"synthetic","kind":"mapping","data":{}}'
    (source / "rules" / "rule.json").write_text(rule)
    edits.init_root(source / "skills", source / "rules", root)
    items = [f"EVX{i:02}" for i in range(1, 5)]
    engine = Path(__file__).resolve().parents[1] / "pi_engine" / "run_engine_pi.sh"
    cache, scores = {}, {}

    applier = edits.GitApplier(entry["path"] for entry in edits.inventory(root))

    def run(item, skills_dir, task_dir, out_dir):
        key = _git(skills_dir, "rev-parse", "HEAD^{tree}")
        if key not in cache:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(engine), "DE1", str(out_dir), "--stub", "--synthetic"]
            subprocess.run(cmd, check=True, capture_output=True)
            cache[key] = out_dir
        out = cache[key]
        catalog = out / "pi_config/tool_catalog.json"
        cap = applier.catalog[1] if applier.catalog else catalog.stat().st_size
        applier.catalog = catalog, cap
        fixed = sum(
            p.read_text().count("fixed") for p in skills_dir.glob("skills/*.md")
        )
        needed = 2 * int(item[-1]) - 1
        scores[out] = {"target": item == items[-1] or fixed >= needed}
        return out

    def propose(evidence):
        ids = [(f.item_id, f.check_id) for f in evidence]
        for path in sorted(root.glob("skills/*.md")):
            unit = path.relative_to(root).as_posix()
            before = path.read_text().splitlines()[-1]
            after = f"fixed {before}"
            header = f"diff --git a/{unit} b/{unit}\n--- a/{unit}\n+++ b/{unit}\n"
            diff = header + f"@@ -1 +1 @@\n-{before}\n+{after}\n"
            yield Candidate(diff, ids, "synthetic marker")

    def probes(failure):
        first = (work / "tasks" / failure.item_id, "target")
        return ProbeSet(first, first, first, (work / "tasks" / items[-1], "target"))

    run(items[0], root, None, work / "bootstrap")
    (work / "ledger").mkdir()
    log = Ledger(work / "ledger" / "ledger.jsonl")
    result = run_rounds(
        root,
        items,
        run,
        scores.__getitem__,
        lambda *_: "unit",
        probes,
        lambda evidence: list(propose(evidence)),
        applier,
        BudgetedOracle(lambda *_: (1, (0, 1)), 3, work / "oracle_private"),
        work,
        log,
        regress_scope=regress_scope,
    )
    print(f"stop reason: {result.stop_reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--work", type=Path)
    parser.add_argument(
        "--regress-scope", choices=("probes", "evolve"), default="probes"
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        if not args.dry_run:
            parser.error("--manifest requires --dry-run")
        try:
            items, budget = edits.load_evolve_manifest(args.manifest)
        except (edits.IntegrityError, OSError, ValueError, KeyError, TypeError):
            parser.error("evolve manifest integrity check failed")
        print(f"evolve_count={len(items)} budget={budget}")
    elif args.stub and args.synthetic and args.work and not args.dry_run:
        _synthetic(args.work.resolve(), args.regress_scope)
    else:
        parser.error("use --manifest with --dry-run or --stub --synthetic --work")
