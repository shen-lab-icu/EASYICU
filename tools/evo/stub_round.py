import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from tools.evo.runner import Candidate, Ledger, ProbeSet, _git, run_rounds


class _FakeApplier:
    def manifest(self, root):
        files = list((root / "skills").glob("*.md")) + list(
            (root / "rules").glob("*.json")
        )
        return {
            str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in files
        }

    def verify(self, root, signed):
        if self.manifest(root) != signed:
            raise IntegrityError

    def changed_units(self, root, diff):
        return {
            Path(line.split()[1]).stem
            for line in diff.splitlines()
            if line.startswith("+++ ")
        }

    def apply(self, root, diff, message):
        _git(root, "apply", "-", patch=diff.encode())
        _git(root, "commit", "-qam", message)
        return _git(root, "rev-parse", "HEAD")


class IntegrityError(RuntimeError):
    pass


class _FakeOracle:
    def query(self, incumbent, candidate=None):
        return SimpleNamespace(
            receipt_id="synthetic", accept=True, query_index=1, budget_left=0
        )


def _synthetic(work, regress_scope):
    root = work / "skills"
    for directory in ("skills", "rules"):
        (root / directory).mkdir(parents=True)
    for skill in ("alpha", "beta"):
        (root / "skills" / f"{skill}.md").write_text("base\n")
    (root / "rules" / "rule.json").write_text("{}\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "Synthetic skills")
    items = [f"EVX{i:02}" for i in range(1, 5)]
    engine = Path(__file__).resolve().parents[1] / "pi_engine" / "run_engine_pi.sh"
    cache, markers = {}, {}

    def run(item, skills_dir, task_dir, out_dir):
        key = (_git(skills_dir, "rev-parse", "HEAD^{tree}"), item)
        if key not in cache:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(engine), "DE1", str(out_dir), "--stub", "--synthetic"]
            subprocess.run(cmd, check=True, capture_output=True)
            cache[key] = out_dir
            markers[out_dir] = (
                (skills_dir / "skills/alpha.md").read_text().strip(),
                item,
            )
        return cache[key]

    def score(out_dir):
        marker, item = markers[out_dir]
        return {
            "target": marker != "base" or item == items[-1],
            "other": marker != "regress",
        }

    def propose(evidence):
        ids = [(f.item_id, f.check_id) for f in evidence]
        diff = "--- a/skills/alpha.md\n+++ b/skills/alpha.md\n@@ -1 +1 @@\n-base\n+"
        return [
            Candidate(diff + marker + "\n", ids, marker)
            for marker in ("fix", "regress")
        ]

    log = Ledger(work / "ledger.jsonl")
    cases = ProbeSet(*[(work / "tasks" / item, "target") for item in items])
    run_rounds(
        root,
        items,
        run,
        score,
        lambda *_: "unit",
        lambda _: cases,
        propose,
        _FakeApplier(),
        _FakeOracle(),
        work,
        log,
        regress_scope=regress_scope,
    )
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    checked = [row["passed"] for row in rows if row["kind"] == "probe"]
    size = [row["size"] for row in rows if row["kind"] == "bundle"]
    bits = [row["accept"] for row in rows if row["kind"] == "oracle_query"]
    print(
        f"rounds: {rows[-1]['round']}, candidates probed / passed: {len(checked)} / {sum(checked)}"
    )
    print(f"bundle size: {size}, receipt accept bits: {bits}")
    print(f"stop reason: {rows[-1]['reason']}, ledger rows: {len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", required=True)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--regress-scope", choices=("probes", "evolve"), default="probes"
    )
    args = parser.parse_args()
    _synthetic(args.work.resolve(), args.regress_scope)
