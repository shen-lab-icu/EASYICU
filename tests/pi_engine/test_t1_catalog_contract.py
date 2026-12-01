from __future__ import annotations

from tests.support.node import run_node

import json
from hashlib import sha256
from pathlib import Path

from jsonschema import Draft202012Validator

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.registry import catalog
from tools.pi_engine.sandbox_pi import pi_node_modules

_ROOT = Path(__file__).resolve().parents[2]
_SNAPSHOT = Path(__file__).with_name("t1_catalog_contract.json")
_STATIC_BYTES = 117_066
_CATALOG_BYTES = 87_786


def _schema_contract(schema):
    if isinstance(schema, bool):
        return schema
    contract = {}
    for key, value in schema.items():
        if key in {"title", "description", "examples"}:
            continue
        if key in {"$defs", "properties", "patternProperties", "dependentSchemas"}:
            value = {name: _schema_contract(child) for name, child in value.items()}
        elif key in {"anyOf", "oneOf", "allOf", "prefixItems"}:
            value = [_schema_contract(child) for child in value]
        elif key in {"items", "additionalProperties", "propertyNames", "contains", "not", "if", "then", "else"}:
            value = _schema_contract(value)
        elif key in {"enum", "required", "type"} and isinstance(value, list):
            value = sorted(value, key=json.dumps)
        elif type(value) is int and abs(value) >= 10**6:
            # Preserve exact comparison without storing long integer literals.
            value = {"sha256": sha256(str(value).encode()).hexdigest()}
        contract[key] = value
    return contract


def _catalog_contract(published):
    contract = {tool["name"]: {"mutating": tool.get("mutating"), **_schema_contract(tool["parameters"])} for tool in published}
    for tool in published:
        name = tool["name"]
        if name in {"pe_data_build_table", "pe_results_record"}:
            contract[name]["description_sha256"] = sha256(tool["description"].encode()).hexdigest()
    return contract


def test_published_catalog_contract():
    published = catalog(EngineConfig(engine="pi"))
    for tool in published:
        Draft202012Validator.check_schema(tool["parameters"])
    replication, = (tool for tool in published if tool["name"] == "pe_replicate_across_dbs")
    assert "in other bound DBs" in replication["description"]
    expected = json.loads(_SNAPSHOT.read_text(encoding="utf-8"))
    assert len(published) == len(expected)
    assert _catalog_contract(published) == expected


def test_turn1_static_total_and_skill_bodies():
    # Exercise the runner's collector without loading the provider or starting a session.
    script = r"""
const fs = require("node:fs");
const path = require("node:path");
const runner = fs.readFileSync("tools/pi_engine/pi_runner.mjs", "utf8");
const [collector] = runner.match(/^function collectSkillPrompts\([^]*?^}/m);
const collect = new Function("fs", "path", `${collector}\nreturn collectSkillPrompts;`)(fs, path);
const root = "src/easyicu/pi_engine";
const sections = collect(path.join(root, "skills"));
const leadingFrontMatter = sections.filter(section => /^# Skill: [^\n]+\n\n---\r?\n/.test(section)).length;
const system = fs.readFileSync(path.join(root, "system_prompt.md"), "utf8");
const sentSystemBytes = Buffer.byteLength([system, ...sections].join("\n\n"));
console.log(JSON.stringify([sections.length, leadingFrontMatter, sentSystemBytes]));
"""
    result = run_node("node", script, cwd=_ROOT, check=True)
    skill_sections, leading_front_matter, sent_system_bytes = json.loads(result.stdout)
    assert skill_sections == len(list((_ROOT / "src/easyicu/pi_engine/skills").rglob("*.md")))
    assert leading_front_matter == 0
    published = catalog(EngineConfig(engine="pi"))
    catalog_bytes = len(json.dumps(published, separators=(",", ":")).encode())
    assert catalog_bytes == _CATALOG_BYTES
    assert sent_system_bytes + catalog_bytes <= _STATIC_BYTES


def test_pi_stub_accepts_as_recorded_absence():
    (tool,) = (
        item
        for item in catalog(EngineConfig(engine="pi"))
        if item["name"] == "pe_data_build_table"
    )
    args = {
        "name": "synthetic",
        "concepts": [
            {
                "key": "sep3",
                "window": {"start_hours": 0, "end_hours": 24},
                "aggregation": "max",
                "absence": "as_recorded",
            }
        ],
    }
    validator = pi_node_modules() / "@earendil-works/pi-ai/dist/utils/validation.js"
    script = """
        import { readFileSync } from "node:fs";
        import { pathToFileURL } from "node:url";
        try {
            const { tool, args } = JSON.parse(readFileSync(0, "utf8"));
            const { validateToolArguments } = await import(pathToFileURL(process.argv[1]));
            const call = { name: tool.name, arguments: args };
            const checked = validateToolArguments(tool, call);
            if (checked.concepts?.[0]?.absence !== "as_recorded") throw new Error();
            console.log("pi_validation_retains_override true");
        } catch (error) {
            console.log(error.name);
            process.exitCode = 1;
        }
    """
    result = run_node(
        "node", script, str(validator), module=True,
        stdin_data=json.dumps({"tool": tool, "args": args}), cwd=_ROOT,
    )
    assert result.returncode == 0, result.stdout.strip()
    assert result.stdout.strip() == "pi_validation_retains_override true"
