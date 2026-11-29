"""PMR tests: vendored subagent integrity, role agents, tool allow-lists, and workflow template."""

from __future__ import annotations

from tests.support.node import run_node

import hashlib
import json
import os
import re
from pathlib import Path
from typing import get_args

import pytest

from easyicu.pi_engine.contracts import ENGINE_TOOL_PREFIX, ToolGroup

REPO_ROOT = Path(__file__).resolve().parents[2]
PI_ENGINE_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine"
SUBAGENT_DIR = PI_ENGINE_DIR / "extensions" / "subagent"
AGENTS_DIR = PI_ENGINE_DIR / "agents"
PROMPTS_DIR = PI_ENGINE_DIR / "prompts"
CONFIRM_EXT = PI_ENGINE_DIR / "extensions" / "confirm_points.ts"

EXPECTED_ROLES = {"planner", "reviewer", "analyst", "writer", "auditor", "idea_miner"}
VALID_GROUPS = set(get_args(ToolGroup))
FORBIDDEN_BUILTINS = {"read", "bash", "edit", "write", "grep", "find", "ls"}
EXPECTED_ROLE_GROUPS = {
    "planner": {"data", "concepts", "methods"},
    "reviewer": {"concepts", "results", "literature", "validators"},
    "analyst": {"data", "methods", "sandbox", "results"},
    "writer": {"results", "literature"},
    "auditor": {"validators", "numeric_audit"},
    "idea_miner": {"data", "concepts", "literature"},
}


def _find_pi_node_modules() -> Path:
    candidates = [
        REPO_ROOT / "src/easyicu/webserver/pi_copilot/node_app/node_modules",
        Path.home() / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules",
    ]
    for candidate in candidates:
        if (candidate / "@earendil-works/pi-coding-agent").exists():
            return candidate
    pytest.skip("pi 1.6.0 node_modules not available")


def _parse_frontmatter(md_path: Path) -> tuple[dict[str, str], str]:
    text = md_path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    assert match is not None, f"Missing YAML frontmatter in {md_path.name}"
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, match.group(2).strip()


def _extract_group(tool_pattern: str) -> str:
    assert tool_pattern.startswith(ENGINE_TOOL_PREFIX), f"Non-pe_ tool in allow-list: {tool_pattern}"
    rest = tool_pattern[len(ENGINE_TOOL_PREFIX) :]
    # Match longest group name first (handles numeric_audit).
    for group in sorted(VALID_GROUPS, key=len, reverse=True):
        if rest == group or rest.startswith(f"{group}_"):
            return group
    raise AssertionError(f"Tool entry {tool_pattern!r} does not reference a valid ToolGroup ({sorted(VALID_GROUPS)})")


def test_vendored_subagent_integrity() -> None:
    vendored_md = SUBAGENT_DIR / "VENDORED.md"
    assert vendored_md.exists()
    content = vendored_md.read_text(encoding="utf-8")
    assert "1.6.0" in content

    rows = re.findall(
        r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|\s*`([0-9a-f]{64})`\s*\|\s*([^|]+)\|",
        content,
        re.MULTILINE,
    )
    assert len(rows) == 10, f"Expected 10 vendored files recorded in VENDORED.md, got {len(rows)}"

    for rel_path, upstream_sha, vendored_sha, diff_summary in rows:
        target = SUBAGENT_DIR / rel_path
        assert target.exists(), f"Missing vendored file: {rel_path}"
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_sha == vendored_sha, f"SHA-256 mismatch for {rel_path}"
        if diff_summary.strip() == "unchanged":
            assert actual_sha == upstream_sha, f"File marked unchanged differs from upstream: {rel_path}"


def test_agent_files_parse_python_and_pi_loader(tmp_path: Path) -> None:
    md_files = sorted(AGENTS_DIR.glob("*.md"))
    assert {p.stem for p in md_files} == EXPECTED_ROLES

    for md_path in md_files:
        meta, body = _parse_frontmatter(md_path)
        assert meta.get("name") == md_path.stem
        assert meta.get("description"), f"Empty description in {md_path.name}"
        assert meta.get("tools"), f"Missing tools allow-list in {md_path.name}"
        assert meta.get("model") == "gpt-6-luna:medium"
        assert len(body) > 40

    # Also verify pi 1.6.0's own discoverAgents() in vendored agents.ts parses every role cleanly.
    node_modules = _find_pi_node_modules()
    pi_pkg = node_modules / "@earendil-works/pi-coding-agent/dist/index.js"
    empty_agent_dir = tmp_path / "empty_agent_dir"
    empty_agent_dir.mkdir()

    script = f"""
import * as fs from "node:fs";
import * as path from "node:path";
import {{ parseFrontmatter }} from {json.dumps(str(pi_pkg))};

const dir = {json.dumps(str(AGENTS_DIR))};
const parsed = [];
for (const entry of fs.readdirSync(dir).sort()) {{
  if (!entry.endsWith(".md")) continue;
  const content = fs.readFileSync(path.join(dir, entry), "utf-8");
  const {{ frontmatter, body }} = parseFrontmatter(content);
  parsed.push({{ file: entry, frontmatter, bodyLen: body.trim().length }});
}}
console.log(JSON.stringify(parsed));
"""
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(empty_agent_dir), "NODE_PATH": str(node_modules)}
    proc = run_node("node", script, module=True, check=True, env=env)
    loaded = json.loads(proc.stdout)
    assert {item["frontmatter"]["name"] for item in loaded} == EXPECTED_ROLES
    for item in loaded:
        fm = item["frontmatter"]
        assert fm["model"] == "gpt-6-luna:medium"
        assert isinstance(fm["tools"], str) and fm["tools"].strip()
        assert item["bodyLen"] > 40


def test_agent_tool_allowlists_reference_only_existing_groups() -> None:
    for role, expected_groups in EXPECTED_ROLE_GROUPS.items():
        meta, body = _parse_frontmatter(AGENTS_DIR / f"{role}.md")
        tools = [t.strip() for t in meta["tools"].split(",") if t.strip()]
        assert tools, f"Empty tool list for {role}"
        assert not (set(tools) & FORBIDDEN_BUILTINS), f"Role {role} includes built-in tool"
        actual_groups = {_extract_group(t) for t in tools}
        assert actual_groups <= VALID_GROUPS
        assert actual_groups == expected_groups, f"Role {role}: expected {expected_groups}, got {actual_groups}"
        if role == "reviewer":
            assert [t for t in tools if _extract_group(t) == "validators"] == [
                "pe_validators_manuscript_completeness"
            ]
            assert "never gate" in body.lower() or "never gate" in meta["description"].lower()


def test_workflow_template_references_only_defined_roles_and_max_three_confirms() -> None:
    workflow_path = PROMPTS_DIR / "research_workflow.md"
    assert workflow_path.exists()
    meta, body = _parse_frontmatter(workflow_path)
    assert meta.get("description")
    assert meta.get("argument-hint")
    assert "${@" in body or "$@" in body

    defined_roles = {p.stem for p in AGENTS_DIR.glob("*.md")}
    referenced_agents = set(re.findall(r'agent:\s*"([a-z0-9_-]+)"', body))
    # Also check chain step headings (`1. \`planner\`:`, `2. \`reviewer\`:`)
    referenced_chain = set(re.findall(r"^\d+\.\s+`([a-z0-9_-]+)`:", body, re.MULTILINE))
    all_referenced = referenced_agents | referenced_chain
    assert all_referenced, "Workflow template should reference subagent roles"
    assert all_referenced <= defined_roles, f"Undefined roles in template: {all_referenced - defined_roles}"
    # Core 5 roles must all appear in the workflow
    assert {"planner", "reviewer", "analyst", "writer", "auditor"} <= all_referenced

    # Confirm points: strictly the 3 allowed confirm points
    confirm_points = re.findall(r'confirm_point:\s*"([a-z0-9_-]+)"', body)
    assert confirm_points == ["data_source", "study_design", "export"]
    assert len(confirm_points) <= 3

    # Reviewer must be explicitly advisory / non-gating
    assert "advisory" in body.lower()
    assert "never gate" in body.lower()


def test_pmr_loc_and_markdown_budgets() -> None:
    md_files = list(AGENTS_DIR.glob("*.md")) + [PROMPTS_DIR / "research_workflow.md"]
    total_md_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in md_files)
    assert total_md_lines <= 400, f"Agents+prompts md lines ({total_md_lines}) exceeded budget 400"

    confirm_lines = len(CONFIRM_EXT.read_text(encoding="utf-8").splitlines())
    assert confirm_lines <= 250, f"confirm_points.ts ({confirm_lines}) should stay compact (overall budget <= 300)"
