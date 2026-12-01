"""G6b tests for skill front-matter schema, section headings, and S2015 mutation proof."""

from __future__ import annotations

import fnmatch
import re
import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from easyicu.pi_engine.builder_definitions import _rule_family
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.registry import all_tools
from easyicu.resources import (
    registered_definition,
    registered_derived_outcome_ids,
    registered_variant_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "skills"

ALLOWED_FAMILIES = frozenset(
    family
    for key in registered_variant_ids() | registered_derived_outcome_ids()
    if (family := _rule_family(key, registered_definition(key), for_skill=True)) is not None
)
ALLOWED_METHODS = frozenset(
    {"survival", "causal", "prediction", "missing", "multiplicity", "descriptive"}
)
REQUIRED_TRIGGER_KEYS = frozenset({"tools", "families", "methods"})

ANCHOR_RE = re.compile(r"^[a-z0-9_]+$")
HEADING_RE = re.compile(r"^#{2,3}\s+(.+?)\s*$", re.MULTILINE)
TOOL_GLOB_RE = re.compile(r"^pe_[a-z0-9_*?\[\]-]+$")

EXPECTED_DEFINITION_FAMILY_ANCHORS = (
    "windowed_default",
    "family_labs",
    "family_vitals",
    "family_aki",
    "family_sepsis",
    "family_ventilation",
    "family_vasopressors",
    "family_output",
    "family_outcome",
)

EXPECTED_RULE_SLOTS = (
    "validity_filter",
    "source_precedence",
    "window",
    "tie_break",
    "weighting",
    "censoring",
    "missingness",
    "code_list",
)


def parse_frontmatter(raw: str) -> tuple[dict, str]:
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not text.startswith("---\n"):
        raise ValueError("Missing opening YAML front-matter delimiter")
    end = text.find("\n---", 4)
    if end == -1:
        raise ValueError("Missing closing YAML front-matter delimiter")
    data = yaml.safe_load(text[4:end])
    if not isinstance(data, dict):
        raise ValueError("Front-matter must parse to a YAML mapping")
    body = text[end + 4 :].lstrip("\n")
    return data, body


def validate_skill_frontmatter(path: Path) -> list[str]:
    errors: list[str] = []
    raw = path.read_text(encoding="utf-8")
    if "aki_ascertainment" in raw.lower():
        errors.append(f"{path.name}: contains stale identifier aki_ascertainment")
    try:
        fm, body = parse_frontmatter(raw)
    except (ValueError, yaml.YAMLError) as exc:
        return [f"{path.name}: {exc}"]

    name = fm.get("name")
    if not isinstance(name, str) or name != path.stem:
        errors.append(f"{path.name}: name {name!r} must match stem {path.stem!r}")

    desc = fm.get("description")
    if not isinstance(desc, str) or not desc.strip():
        errors.append(f"{path.name}: missing non-empty description")

    triggers = fm.get("triggers")
    if not isinstance(triggers, dict):
        errors.append(f"{path.name}: triggers must be a mapping")
    else:
        keys = set(triggers.keys())
        if keys != REQUIRED_TRIGGER_KEYS:
            errors.append(
                f"{path.name}: triggers keys {sorted(keys)} != {sorted(REQUIRED_TRIGGER_KEYS)}"
            )
        for key in sorted(REQUIRED_TRIGGER_KEYS & keys):
            val = triggers[key]
            if key == "methods":
                if not isinstance(val, dict) or val.keys() - ALLOWED_METHODS:
                    errors.append(f"{path.name}: invalid method families")
                elif any(
                    not isinstance(names, list)
                    or not names
                    or any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
                           for name in names)
                    for names in val.values()
                ):
                    errors.append(f"{path.name}: invalid method names")
                continue
            if not isinstance(val, list) or not all(
                isinstance(item, str) and item.strip() for item in val
            ):
                errors.append(
                    f"{path.name}: triggers.{key} must be a list of non-empty strings"
                )
                continue
            if key == "tools":
                for glob in val:
                    if not TOOL_GLOB_RE.fullmatch(glob):
                        errors.append(f"{path.name}: invalid tool glob {glob!r}")
            elif key == "families":
                bad = set(val) - ALLOWED_FAMILIES
                if bad:
                    errors.append(f"{path.name}: unknown families {sorted(bad)}")

    sections = fm.get("sections")
    headings = {m.group(1).strip() for m in HEADING_RE.finditer(body)}
    if not isinstance(sections, dict) or not sections:
        errors.append(f"{path.name}: sections must be a non-empty mapping")
    else:
        for anchor, heading in sections.items():
            if not isinstance(anchor, str) or not ANCHOR_RE.fullmatch(anchor):
                errors.append(f"{path.name}: invalid anchor {anchor!r}")
            if not isinstance(heading, str) or heading not in headings:
                errors.append(
                    f"{path.name}: section {anchor!r} -> {heading!r} not found in headings"
                )

    return errors


def validate_skills_dir(skills_dir: Path) -> list[str]:
    paths = sorted(p for p in skills_dir.glob("*.md") if not p.name.startswith("."))
    if not paths:
        return ["No skill markdown files found"]
    errors: list[str] = []
    for path in paths:
        errors.extend(validate_skill_frontmatter(path))
    return errors


def test_all_skills_pass_g6b_frontmatter_schema() -> None:
    errors = validate_skills_dir(SKILLS_DIR)
    assert errors == [], "\n".join(errors)


def test_no_aki_ascertainment_anywhere_under_skills() -> None:
    for path in sorted(SKILLS_DIR.rglob("*")):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert "aki_ascertainment" not in text.lower(), (
                f"Stale aki_ascertainment found in {path.name}"
            )


def test_definitions_has_all_nine_family_sections_within_excerpt_limit() -> None:
    path = SKILLS_DIR / "easyicu-definitions.md"
    fm, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    sections = fm["sections"]
    for anchor in EXPECTED_DEFINITION_FAMILY_ANCHORS:
        assert anchor in sections, f"Missing family anchor {anchor!r}"

    for slot in EXPECTED_RULE_SLOTS:
        assert slot in body, (
            f"Missing rule-element slot {slot!r} in easyicu-definitions.md"
        )
    for field in (
        "window.clip",
        "aggregation",
        "absence",
        "missing_components",
        "declare{",
    ):
        assert field in body, f"Missing typed field/slot hint {field!r}"

    parts = re.split(r"(?m)^(?=### )", body)
    by_heading = {part.splitlines()[0][4:].strip(): part.strip() for part in parts[1:]}
    for anchor in EXPECTED_DEFINITION_FAMILY_ANCHORS:
        heading = sections[anchor]
        assert heading in by_heading, f"Heading {heading!r} missing from body"
        assert len(by_heading[heading]) <= 600, (
            f"Section {anchor!r} exceeds 600-char excerpt limit"
        )


def test_tool_globs_match_expected_spine_dispatch() -> None:
    skills = {}
    for path in sorted(SKILLS_DIR.glob("*.md")):
        fm, _ = parse_frontmatter(path.read_text(encoding="utf-8"))
        skills[fm["name"]] = fm["triggers"]

    def matched_by_tool(tool_name: str) -> set[str]:
        return {
            name
            for name, trig in skills.items()
            if any(fnmatch.fnmatchcase(tool_name, pat) for pat in trig["tools"])
        }

    assert {"easyicu-data", "easyicu-definitions"} <= matched_by_tool(
        "pe_data_build_table"
    )
    assert "easyicu-study-design" in matched_by_tool("pe_methods_cox")
    assert {"easyicu-deliverables", "easyicu-disclosure"} <= matched_by_tool(
        "pe_results_write_manuscript"
    )
    assert {"easyicu-deliverables", "easyicu-disclosure"} <= matched_by_tool(
        "pe_export_package"
    )


def test_per_file_and_total_skill_budgets() -> None:
    paths = sorted(p for p in SKILLS_DIR.glob("*.md") if not p.name.startswith("."))
    total_lines = 0
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        nbytes = len(raw.encode("utf-8"))
        assert 15 <= len(lines) <= 60, (
            f"{path.name}: {len(lines)} lines outside [15, 60]"
        )
        assert nbytes <= 8192, f"{path.name}: {nbytes} bytes > 8192"
        total_lines += len(lines)
    assert total_lines <= 600, f"Total lines {total_lines} > 600"


@pytest.mark.parametrize(
    ("mutant_id", "filename", "mutator"),
    [
        (
            "M1_break_section_heading",
            "easyicu-definitions.md",
            lambda s: s.replace("### KDIGO / AKI", "### KDIGO / AKI Altered", 1),
        ),
        (
            "M2_drop_triggers_methods_key",
            "easyicu-data.md",
            lambda s: s.replace("  methods: {}\n", "", 1),
        ),
        (
            "M3_invalid_family_value",
            "easyicu-definitions.md",
            lambda s: s.replace('"aki"', '"unknown_family"', 1),
        ),
        (
            "M4_invalid_anchor_name",
            "easyicu-deliverables.md",
            lambda s: s.replace("finish_sequence:", "Finish-Sequence:", 1),
        ),
        (
            "M5_reintroduce_aki_ascertainment",
            "easyicu-disclosure.md",
            lambda s: s.replace("missing_components", "aki_ascertainment", 1),
        ),
        (
            "M6_invalid_method_family",
            "easyicu-study-design.md",
        lambda s: s.replace("    multiplicity: ", "    invented_family: ", 1),
        ),
    ],
)
def test_s2015_mutation_proof_kills_schema_and_heading_mutants(
    tmp_path: Path, mutant_id: str, filename: str, mutator
) -> None:
    scratch_skills = tmp_path / "skills"
    shutil.copytree(SKILLS_DIR, scratch_skills)
    target = scratch_skills / filename
    original = target.read_text(encoding="utf-8")
    mutated = mutator(original)
    assert mutated != original, f"{mutant_id}: mutator did not alter {filename}"
    target.write_text(mutated, encoding="utf-8")

    errors = validate_skills_dir(scratch_skills)
    assert errors, f"{mutant_id}: mutant survived validation!"


def test_registered_method_families_are_closed():
    skill = SKILLS_DIR / "easyicu-study-design.md"
    meta, _ = parse_frontmatter(skill.read_text(encoding="utf-8"))
    mapping = meta["triggers"]["methods"]
    assert isinstance(mapping, dict)
    registered = {
        tool.name for tool in all_tools(EngineConfig(engine="pi"))
        if tool.name.startswith("pe_methods_") and tool.name != "pe_methods_ext"
    }
    for family, names in mapping.items():
        assert family in meta["sections"]
        assert isinstance(names, list) and names
        assert all(isinstance(name, str) for name in names)
    assert Counter(f"pe_methods_{name}" for names in mapping.values() for name in names) == Counter(registered)
