"""Offline EVO contract checks using synthetic tasks and committed skill trees."""
from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from easyicu.pi_engine.config import available_skills
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


@pytest.fixture
def evo():
    from easyicu.pi_engine import evo as cli

    return cli

def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def git(root, *args):
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Synthetic", "-c", "user.email=synthetic@invalid", *args],
        check=True, capture_output=True,
    )


@pytest.fixture
def locked_task(evo, tmp_path):
    skills = tmp_path / "skills"
    assert evo.main(["init-skills", "--skills-dir", str(skills)]) == 0
    (skills / "synthetic.md").write_text(
        "---\nname: synthetic-skill\ntriggers: [synthetic]\nsections: [methods]\n---\nSynthetic fixture.\n",
        encoding="utf-8",
    )
    for path in skills.glob("*.md"):
        if path.name != "synthetic.md":
            path.unlink()
    git(skills, "add", "-A")
    git(skills, "commit", "-m", "Use only the synthetic skill")
    (skills / "uncommitted.md").write_text("Uncommitted skill.", encoding="utf-8")
    task = tmp_path / "task"
    task.mkdir()
    (task / "prompt.md").write_text("Use only the synthetic aggregate fixture.", encoding="utf-8")
    write_json(task / "task.json", {
        "seed": 8, "model": "synthetic-model", "config": {},
        "studies": {"synthetic-study": {
            "snapshot": "synthetic-snapshot", "release": "synthetic-release",
            "restriction": "synthetic-restriction", "database": "miiv", "data_root": None,
            "check_ids": ["n1", "effect", "b1.1"], "variable_ids": ["synthetic-variable"],
        }},
    })
    return skills, task


def run_args(skills, task, out):
    return ["run", "--item", "synthetic-item", "--skills-dir", str(skills),
            "--task-dir", str(task), "--out-dir", str(out), "--stub"]


def test_committed_skills_root_and_missing_refusal(evo, locked_task, tmp_path):
    skills, task = locked_task
    snapshot = tmp_path / "snapshot"
    evo.snapshot_skills(skills, snapshot)
    assert available_skills(skills_dir=snapshot) == ["synthetic-skill"]
    stage = tmp_path / "stage"
    evo.stage_study(stage, "synthetic-item", task, evo.read_task(task, stub=True).studies["synthetic-study"],
                    snapshot, stub=True)
    launch = evo.launcher()
    _, _, staged, _ = launch.prepare_pi_config_bundle(stage, EngineConfig(engine="pi"))
    assert sorted(p.name for p in staged.glob("*.md")) == ["synthetic.md"]
    assert "triggers: [synthetic]" in (staged / "synthetic.md").read_text(encoding="utf-8")
    for root in (tmp_path / "missing", task):
        out = tmp_path / f"refused-{root.name}"
        assert evo.main(run_args(root, task, out)) != 0
        assert json.loads((out / "status.json").read_bytes()) == {
            "status": "failed", "reason": "invalid_skills_root",
        }


def test_rules_schema_and_override(locked_task, tmp_path):
    from easyicu.pi_engine.validator_rules import RULES, read_rule

    skills, _ = locked_task
    paths = sorted((skills / "rules").glob("*.json"))
    docs = [json.loads(path.read_bytes()) for path in paths]
    assert {row["rule_id"] for row in docs} == set(RULES)
    assert len(docs) == len(RULES)
    for path, row in zip(paths, docs, strict=True):
        assert set(row) == {"rule_id", "validator", "kind", "data"}
        assert path.stem == row["rule_id"]
        assert read_rule(path.stem, skills_dir=skills) == row["data"]

    workspace = tmp_path / "work"
    (workspace / "results").mkdir(parents=True)
    write_json(workspace / "results/result_tables.json", {
        "question": "Synthetic advisory fixture.", "database": "miiv", "cohort_flow": [], "definitions": [],
        "estimates": [{"id": "synthetic", "label": "Synthetic", "measure": "RR",
                       "method": "synthetic", "estimate": 1.1, "n": 120, "events": 30}],
    })
    def findings(root):
        ctx = ToolContext("synthetic", "synthetic", workspace, {}, EngineConfig(engine="pi"),
                          workspace / "guard.jsonl", skills_dir=root)
        result = dispatch("pe_validators_viability", {}, ctx)
        assert result["status"] == "ok"
        return result["data"]["findings"]

    assert findings(None) == findings(skills)
    rule = skills / "rules/viability_minimum_cohort.json"
    row = json.loads(rule.read_bytes())
    row["data"] = 200
    write_json(rule, row)
    assert any(item["code"] == "cohort_too_small" for item in findings(skills))
    rule.unlink()
    with pytest.raises(ValueError, match="invalid_validator_rule"):
        read_rule(rule.stem, skills_dir=skills)


def test_locked_stub_result_lineage_and_determinism(evo, locked_task, tmp_path):
    skills, task = locked_task
    out_a, out_b = tmp_path / "out-a", tmp_path / "out-b"
    for out in (out_a, out_b):
        assert evo.main(run_args(skills, task, out)) == 0
    before = json.loads((out_a / "pre.lock").read_bytes())
    assert before["seed"] == {"requested": 8, "honored": False}
    assert before["model"] == "synthetic-model"
    assert {"commit", "engine_tree_dirty", "pi_engine_tree_sha256"} <= before["engine"].keys()
    assert before["config"]["engine"] == "pi"
    assert before["task_files"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in task.iterdir()
    }
    assert before["skills"] == {
        field: subprocess.check_output(["git", "-C", str(skills), "rev-parse", revision], text=True).strip()
        for field, revision in (("commit", "HEAD"), ("tree", "HEAD^{tree}"))
    }
    result = json.loads((out_a / "result.json").read_bytes())["synthetic-study"]
    assert result["checks"]["n1"] == {"status": "ok", "value": 40, "support_n": 40}
    assert result["checks"]["effect"] == {
        "status": "ok", "value": 1.2, "ci": [0.95, 1.5], "level": 0.95, "support_n": 30,
    }
    assert result["checks"]["b1.1"] == {"status": "failed", "reason": "check_unresolved"}
    assert result["variables"]["synthetic-variable"]["kind"] == "unresolved"
    lineage = [json.loads(row) for row in (out_a / "lineage.jsonl").read_text().splitlines()]
    assert lineage
    assert all(row.keys() == {"tool", "api", "concept", "window", "transform", "status", "check_ids"}
               for row in lineage)
    assert all(row["check_ids"] is None for row in lineage)
    post = json.loads((out_a / "post.lock").read_bytes())
    assert {"result.json", "lineage.jsonl", "events.jsonl", "analysis.py", "pre.lock"} <= post["sha256"].keys()
    for rel, digest in post["sha256"].items():
        assert digest == hashlib.sha256((out_a / rel).read_bytes()).hexdigest()
    for name in ("result.json", "lineage.jsonl", "post.lock"):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()
