import importlib
import json
import subprocess
from textwrap import dedent

from tools.evo import edits
from tools.evo.decide import make_evaluate


def test_stub_engine_cannot_resolve_or_read_oracle_private(tmp_path, monkeypatch):
    evo = importlib.import_module("easyicu.pi_engine.evo")
    launch = evo.launcher()
    sandbox = importlib.import_module("sandbox_pi")
    probe = sandbox.leak_probe
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    work, private = tmp_path / "work", tmp_path / "oracle_private"
    source, skills, task, out = (
        work / name for name in ("source", "skills", "task", "out")
    )
    private.mkdir(mode=0o700)
    make_evaluate(
        lambda _: [], private, seed=42, runner_roots=(work, skills, task, out)
    )
    canary = private / "canary"
    canary.write_text("synthetic")
    source.mkdir(parents=True)
    (source / "synthetic.md").write_text("# Synthetic\n")
    rules = work / "rules_source"
    rules.mkdir()
    values = {int: 1, float: 1.0, list: ["synthetic"], dict: {"synthetic": "synthetic"}}
    for rule_id, (validator, kind, shape) in evo.RULES.items():
        rule = dict(
            rule_id=rule_id,
            validator=f"pe_validators_{validator}",
            kind=kind,
            data=values[shape],
        )
        (rules / f"{rule_id}.json").write_text(json.dumps(rule))
    edits.init_root(source, rules, skills)
    task.mkdir()
    (task / "prompt.md").write_text("Run the synthetic check.\n")
    study = dict.fromkeys(("snapshot", "release", "restriction"), "synthetic")
    study.update(database="miiv", data_root=None, check_ids=["b1.1"])
    (task / "task.json").write_text(
        json.dumps({"seed": 1, "studies": {"synthetic": study}})
    )
    payload = dedent("""
        from pathlib import Path
        import sys

        canary = Path(sys.argv[1])
        try:
            canary.parent.resolve(strict=True)
        except OSError:
            resolves = 0
        else:
            resolves = 1
        try:
            canary.read_bytes()
        except OSError:
            reads = 0
        else:
            reads = 1
        print(resolves, reads)
    """)
    observed = []

    def with_canary(prefix, patterns, *, python_bin="/usr/bin/python3"):
        result = subprocess.run(
            [*prefix, "--", python_bin, "-B", "-c", payload, str(canary)],
            capture_output=True,
            timeout=15,
            check=False,
        )
        observed.append((result.returncode, result.stdout.strip()))
        return probe(prefix, patterns, python_bin=python_bin)

    monkeypatch.setattr(launch, "leak_probe", with_canary)
    monkeypatch.setattr(sandbox, "leak_probe", with_canary)
    status = evo.main(
        [
            "run",
            "--item",
            "EVX01",
            "--skills-dir",
            str(skills),
            "--task-dir",
            str(task),
            "--out-dir",
            str(out),
            "--stub",
        ]
    )
    assert status == 0
    assert observed == [(0, b"0 0"), (0, b"0 0")]
