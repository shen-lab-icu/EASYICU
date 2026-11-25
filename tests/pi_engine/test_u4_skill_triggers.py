"""U4 tests: verify pi_engine skills name decision-point triggers and cover audited safeguards."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.pi_engine.test_pm2_skills import (
    EXPECTED_SKILLS,
    FORBIDDEN_BENCHMARK_PATTERNS,
    MAX_BYTES,
    MAX_DESCRIPTION_LENGTH,
    MAX_LINES,
    MIN_LINES,
    SKILLS_DIR,
    TOTAL_MAX_LINES,
    parse_pi_frontmatter,
)

TIMING_CUE_RE = re.compile(r"\b(?:consult\s+before|before\s+(?:calling|choosing|finalizing|selecting)|when\s+to\s+use)\b", re.I)
WHEN_TO_USE_RE = re.compile(r"^When to use:\s+.+\bpe_[a-z0-9_*]+", re.M)

# Every skill's front-matter description must explicitly name its tool/method decision point.
REQUIRED_DESCRIPTION_TRIGGERS: dict[str, tuple[re.Pattern[str], ...]] = {
    "easyicu-data": (
        re.compile(r"\bpe_data_sources\b"),
        re.compile(r"\bpe_concepts_\*"),
        re.compile(r"\bpe_data_build_table\b"),
        re.compile(r"builder defaults?", re.I),
    ),
    "easyicu-definitions": (
        re.compile(r"\bpe_concepts_\*"),
        re.compile(r"\bpe_data_build_table\b"),
        re.compile(r"\bkdigo\b", re.I),
        re.compile(r"\bmissing_components\b"),
        re.compile(r"chronic[- ]dialysis", re.I),
    ),
    "easyicu-study-design": (
        re.compile(r"\bpe_methods_\*"),
        re.compile(r"time zero", re.I),
        re.compile(r"landmark", re.I),
        re.compile(r"risk[- ]set", re.I),
    ),
    "easyicu-deliverables": (
        re.compile(r"\bpe_results_record\b"),
        re.compile(r"\bpe_validators_\*"),
        re.compile(r"\bpe_results_write_manuscript\b"),
        re.compile(r"\bpe_export_package\b"),
    ),
    "easyicu-disclosure": (
        re.compile(r"\bpe_results_record\b"),
        re.compile(r"\bpe_results_write_manuscript\b"),
        re.compile(r"\bpe_export_package\b"),
        re.compile(r"builder defaults?", re.I),
        re.compile(r"landmark", re.I),
        re.compile(r"chronic[- ]dialysis", re.I),
    ),
}

# Audited methodological safeguards (a)-(d) and their required skill homes.
SAFEGUARD_REQUIREMENTS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "builder_defaults_disclosure": (
        ("easyicu-data", re.compile(r"disclose builder defaults", re.I)),
        ("easyicu-data", re.compile(r"pe_data_build_table.*default", re.I)),
        ("easyicu-disclosure", re.compile(r"pe_data_build_table.*default", re.I)),
    ),
    "landmark_risk_set_choice": (
        ("easyicu-study-design", re.compile(r"landmark.*risk[- ]set|risk[- ]set.*\[0,\s*l\]", re.I)),
        ("easyicu-study-design", re.compile(r"starting follow-up at `L`, excluding prior events", re.I)),
        ("easyicu-disclosure", re.compile(r"landmark time `L`.*risk-set", re.I)),
    ),
    "kdigo_missing_component_handling": (
        ("easyicu-definitions", re.compile(r"missing_components", re.I)),
        ("easyicu-definitions", re.compile(r"urine output,\s*creatinine,\s*or rrt is missing", re.I)),
        ("easyicu-disclosure", re.compile(r"kdigo component availability", re.I)),
    ),
    "chronic_dialysis_screening": (
        ("easyicu-definitions", re.compile(r"chronic[- ]dialysis\s*/\s*esrd screening", re.I)),
        ("easyicu-definitions", re.compile(r"maintenance[- ]dialysis|maintenance rrt", re.I)),
        ("easyicu-disclosure", re.compile(r"chronic[- ]dialysis\s*/\s*esrd screening", re.I)),
    ),
}


def validate_skill_trigger(skill_name: str, raw_content: str) -> list[str]:
    """Return trigger/format violations for one skill file (empty list means valid)."""
    errors: list[str] = []
    try:
        frontmatter, body = parse_pi_frontmatter(raw_content)
    except AssertionError as exc:
        return [str(exc)]

    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        return [f"{skill_name}: missing front-matter description"]

    if len(description) > MAX_DESCRIPTION_LENGTH:
        errors.append(f"{skill_name}: description exceeds {MAX_DESCRIPTION_LENGTH} chars")

    if TIMING_CUE_RE.search(description) is None:
        errors.append(f"{skill_name}: description lacks a timing/decision-point cue")

    for pattern in REQUIRED_DESCRIPTION_TRIGGERS[skill_name]:
        if pattern.search(description) is None:
            errors.append(
                f"{skill_name}: description missing required decision-point trigger {pattern.pattern!r}"
            )

    for forbidden in FORBIDDEN_BENCHMARK_PATTERNS:
        if forbidden.search(description) is not None or forbidden.search(body) is not None:
            errors.append(f"{skill_name}: contains forbidden benchmark wording {forbidden.pattern!r}")

    top_body = "\n".join(body.splitlines()[:8])
    if WHEN_TO_USE_RE.search(top_body) is None:
        errors.append(f"{skill_name}: missing top 'When to use:' line naming a pe_* tool")

    return errors


def validate_skill_safeguard_coverage(skill_texts: dict[str, str]) -> list[str]:
    """Return missing safeguard errors across the five carry-over skills."""
    errors: list[str] = []
    for safeguard, checks in SAFEGUARD_REQUIREMENTS.items():
        for skill_name, pattern in checks:
            text = skill_texts.get(skill_name, "")
            if pattern.search(text) is None:
                errors.append(
                    f"{safeguard}: {skill_name} missing pattern {pattern.pattern!r}"
                )
    return errors


def _load_all_skills(skills_dir: Path = SKILLS_DIR) -> dict[str, str]:
    return {
        name: (skills_dir / f"{name}.md").read_text(encoding="utf-8")
        for name in EXPECTED_SKILLS
    }


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_skill_description_and_header_name_decision_point(skill_name: str) -> None:
    raw = (SKILLS_DIR / f"{skill_name}.md").read_text(encoding="utf-8")
    assert validate_skill_trigger(skill_name, raw) == []


def test_all_four_audited_safeguards_covered() -> None:
    assert validate_skill_safeguard_coverage(_load_all_skills()) == []


def test_skill_budgets_preserved_after_trigger_fixes() -> None:
    total_lines = 0
    for name, raw in _load_all_skills().items():
        lines = raw.splitlines()
        byte_len = len(raw.encode("utf-8"))
        assert MIN_LINES <= len(lines) <= MAX_LINES, f"{name}: {len(lines)} lines"
        assert byte_len <= MAX_BYTES, f"{name}: {byte_len} bytes"
        total_lines += len(lines)
    assert total_lines <= TOTAL_MAX_LINES, f"total lines {total_lines} > {TOTAL_MAX_LINES}"


def _drop_line_matching(raw: str, needle: str) -> str:
    return "\n".join(ln for ln in raw.splitlines() if needle.lower() not in ln.lower()) + "\n"


@pytest.mark.parametrize(
    ("mutant_id", "skill_name", "mutator", "check_kind"),
    [
        (
            "M1_drop_data_decision_point",
            "easyicu-data",
            lambda s: re.sub(
                r'^description:.*$',
                'description: "General ICU data utilities and tables (数据源)."',
                s,
                count=1,
                flags=re.M,
            ),
            "trigger",
        ),
        (
            "M2_drop_definitions_when_to_use",
            "easyicu-definitions",
            lambda s: _drop_line_matching(s, "When to use:"),
            "trigger",
        ),
        (
            "M3_drop_builder_defaults_rule",
            "easyicu-data",
            lambda s: _drop_line_matching(s, "Disclose builder defaults"),
            "safeguard",
        ),
        (
            "M4_drop_landmark_risk_set_trigger",
            "easyicu-study-design",
            lambda s: re.sub(r"landmark risk-set choice", "cohort design choice", s, flags=re.I),
            "trigger",
        ),
        (
            "M5_drop_kdigo_missing_component_rule",
            "easyicu-definitions",
            lambda s: _drop_line_matching(s, "missing_components"),
            "safeguard",
        ),
        (
            "M6_drop_chronic_dialysis_screening",
            "easyicu-definitions",
            lambda s: _drop_line_matching(s, "Chronic-dialysis"),
            "safeguard",
        ),
        (
            "M7_drop_deliverables_finish_tools",
            "easyicu-deliverables",
            lambda s: re.sub(
                r'^description:.*$',
                'description: "Consult before writing manuscripts and figures (结果文档)."',
                s,
                count=1,
                flags=re.M,
            ),
            "trigger",
        ),
        (
            "M8_inject_benchmark_phrase",
            "easyicu-disclosure",
            lambda s: s.replace("builder defaults", "dev9 benchmark defaults", 1),
            "trigger",
        ),
    ],
)
def test_s2015_mutation_proof_kills_trigger_and_safeguard_mutants(
    mutant_id: str,
    skill_name: str,
    mutator,
    check_kind: str,
) -> None:
    skills = _load_all_skills()
    original = skills[skill_name]
    mutated = mutator(original)
    assert mutated != original, f"{mutant_id}: mutant did not alter {skill_name}"

    if check_kind == "trigger":
        violations = validate_skill_trigger(skill_name, mutated)
    else:
        mutated_skills = dict(skills)
        mutated_skills[skill_name] = mutated
        violations = validate_skill_safeguard_coverage(mutated_skills)

    assert violations, f"{mutant_id}: mutant survived {check_kind} validation!"
