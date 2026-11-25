"""Tests for cross-database replication skill and workflow lines."""

from __future__ import annotations

import re
from pathlib import Path

from tests.support.pi_skills import (
    FORBIDDEN_BENCHMARK_PATTERNS,
    ID_VALUE_PATTERN,
    LONG_INTEGER_PATTERN,
    MAX_BYTES,
    MAX_LINES,
    MIN_LINES,
    PI_ENGINE_DIR,
    SKILLS_DIR,
    TOTAL_MAX_LINES,
    _skill_paths,
)

from tests.pi_engine.test_pm2_skills import PROMPT_ONLY_PATTERNS

STUDY_DESIGN_SKILL = SKILLS_DIR / "easyicu-study-design.md"
DELIVERABLES_SKILL = SKILLS_DIR / "easyicu-deliverables.md"
DISCLOSURE_SKILL = SKILLS_DIR / "easyicu-disclosure.md"
SYSTEM_PROMPT = PI_ENGINE_DIR / "system_prompt.md"

REPLICATION_SKILLS: tuple[Path, ...] = (
    STUDY_DESIGN_SKILL,
    DELIVERABLES_SKILL,
    DISCLOSURE_SKILL,
)
MAX_REPLICATION_SKILL_LINES = 8
MAX_SYSTEM_PROMPT_LINES = 80
REPLICATION_LINE_RE = re.compile(
    r"pe_replicate_across_dbs|cross-database replication|cross-database heterogeneity",
    re.IGNORECASE,
)


def _replication_lines(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if REPLICATION_LINE_RE.search(line)
    ]


def test_replication_skill_lines_exist_and_are_conditional() -> None:
    study_lines = _replication_lines(STUDY_DESIGN_SKILL)
    deliverable_lines = _replication_lines(DELIVERABLES_SKILL)
    disclosure_lines = _replication_lines(DISCLOSURE_SKILL)

    total_added = len(study_lines) + len(deliverable_lines) + len(disclosure_lines)
    assert study_lines, "easyicu-study-design.md must define cross-database replication"
    assert deliverable_lines, (
        "easyicu-deliverables.md must define replication reporting"
    )
    assert disclosure_lines, "easyicu-disclosure.md must define replication disclosure"
    assert total_added <= MAX_REPLICATION_SKILL_LINES, (
        f"Replication skill lines ({total_added}) exceed cap ({MAX_REPLICATION_SKILL_LINES})"
    )

    study_text = "\n".join(study_lines).lower()
    assert "pe_replicate_across_dbs" in study_text
    assert "supported primary estimate" in study_text
    assert "by default" in study_text
    assert "when the tool is available" in study_text
    assert "supporting evidence" in study_text
    assert "primary" in study_text and "estimand" in study_text

    deliv_text = "\n".join(deliverable_lines).lower()
    assert "pe_replicate_across_dbs" in deliv_text
    assert "results/replication/<id>.json" in deliv_text
    assert "when the tool is available" in deliv_text
    assert "per-database" in deliv_text
    assert "pooled" in deliv_text
    assert "results or the supplement" in deliv_text
    assert "supporting evidence" in deliv_text

    disc_text = "\n".join(disclosure_lines).lower()
    assert "when the tool is available" in disc_text
    assert "coverage gaps" in disc_text
    assert "could not be used" in disc_text and "reason" in disc_text
    assert "not replicated" in disc_text
    assert "discordant" in disc_text
    assert "insufficient" in disc_text
    assert "never omitted or softened" in disc_text
    assert "heterogeneity" in disc_text and "i²" in disc_text
    assert "heterogeneous" in disc_text and "not as one effect" in disc_text

    for path in REPLICATION_SKILLS:
        for line in _replication_lines(path):
            lower = line.lower()
            if "pe_replicate_across_dbs" in lower:
                assert "when the tool is available" in lower, (
                    f"{path.name} must gate pe_replicate_across_dbs on availability"
                )
            assert not re.search(
                r"\b(?:always|must)\s+(?:call|run)\s+`?pe_replicate_across_dbs`?",
                lower,
            ), f"{path.name} must not force pe_replicate_across_dbs when disabled"


def test_system_prompt_has_replication_step_after_primary_estimate() -> None:
    text = SYSTEM_PROMPT.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= MAX_SYSTEM_PROMPT_LINES, (
        f"system_prompt.md has {len(lines)} lines (> {MAX_SYSTEM_PROMPT_LINES})"
    )

    numbered = [
        (int(m.group(1)), line)
        for line in lines
        if (m := re.match(r"^\s*(\d+)\.\s+(.*)$", line))
    ]
    assert numbered, "system_prompt.md must have a numbered workflow"

    primary_steps = [
        step
        for step, line in numbered
        if "pe_methods_*" in line and "primary estimate" in line.lower()
    ]
    replicate_steps = [
        step for step, line in numbered if "pe_replicate_across_dbs" in line
    ]
    record_steps = [step for step, line in numbered if "pe_results_record" in line]
    assert primary_steps, "Primary estimate workflow step missing"
    assert replicate_steps, "Replication workflow step missing"
    assert record_steps, "Results recording workflow step missing"
    assert primary_steps[0] < replicate_steps[0] < record_steps[0], (
        "Replication step must sit after the primary estimate and before recording results"
    )

    rep_line = next(
        line for _, line in numbered if "pe_replicate_across_dbs" in line
    ).lower()
    assert "when the tool is available" in rep_line
    assert "supported primary estimate" in rep_line
    assert "by default" in rep_line


def test_replication_lines_stay_generic() -> None:
    for path in (*REPLICATION_SKILLS, SYSTEM_PROMPT):
        text = path.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_BENCHMARK_PATTERNS:
            assert not pattern.search(text), (
                f"{path.name} matched forbidden pattern {pattern.pattern}"
            )
        assert not LONG_INTEGER_PATTERN.search(text), (
            f"{path.name} contains long integer"
        )
        assert not ID_VALUE_PATTERN.search(text), f"{path.name} contains ID literal"

    prompt_text = SYSTEM_PROMPT.read_text(encoding="utf-8")
    for pattern in PROMPT_ONLY_PATTERNS:
        assert not pattern.search(prompt_text), (
            f"system_prompt.md matched prompt-only pattern {pattern.pattern}"
        )

    for path in REPLICATION_SKILLS:
        for line in _replication_lines(path):
            for pattern in PROMPT_ONLY_PATTERNS:
                assert not pattern.search(line), (
                    f"{path.name} replication line matched dataset/case pattern {pattern.pattern}"
                )


def test_skill_budget_limits_hold() -> None:
    paths = _skill_paths()
    assert paths, "No skill files found"
    total_lines = 0
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        line_count = len(raw.splitlines())
        byte_count = len(raw.encode("utf-8"))
        total_lines += line_count
        assert MIN_LINES <= line_count <= MAX_LINES, (
            f"{path.name}: {line_count} lines outside [{MIN_LINES}, {MAX_LINES}]"
        )
        assert byte_count <= MAX_BYTES, (
            f"{path.name}: {byte_count} bytes exceeds {MAX_BYTES}"
        )
    assert total_lines <= TOTAL_MAX_LINES, (
        f"Total skill lines {total_lines} exceeds {TOTAL_MAX_LINES}"
    )
