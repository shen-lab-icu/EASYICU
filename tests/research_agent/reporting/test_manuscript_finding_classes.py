"""Failing-first tests for manuscript audit finding classification (U17)."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

from easyicu.research_agent.reporting import manuscript_finding_classes as mfc


def test_editorial_and_integrity_tables_are_disjoint_and_complete():
    assert mfc.EDITORIAL_FINDING_CODES
    assert mfc.INTEGRITY_FINDING_CODES
    assert mfc.EDITORIAL_FINDING_CODES.isdisjoint(mfc.INTEGRITY_FINDING_CODES)
    for code in mfc.EDITORIAL_FINDING_CODES:
        assert mfc.classify_finding_code(code) == "editorial"
        assert mfc.FINDING_CLASS_BY_CODE[code] == "editorial"
        assert code in mfc.EDITORIAL_OPEN_ITEM_INSTRUCTIONS
    for code in mfc.INTEGRITY_FINDING_CODES:
        assert mfc.classify_finding_code(code) == "integrity"
        assert mfc.FINDING_CLASS_BY_CODE[code] == "integrity"


@pytest.mark.parametrize(
    "code",
    [
        "MANUSCRIPT_REPEATED_SENTENCE",
        "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY",
        "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION",
        "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY",
        "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY",
        "MANUSCRIPT_SECTION_TRUNCATED",
        mfc.REQUIRED_SECTION_INCOMPLETE,
        "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE",
        "MANUSCRIPT_INTERNAL_TERM_EXPOSED",
        "MANUSCRIPT_REPEATED_PARAGRAPH",
        "MANUSCRIPT_DISPLAY_NOT_CALLED_OUT",
        "MANUSCRIPT_TITLE_MISSING",
        "MANUSCRIPT_KEYWORDS_MISSING",
    ],
)
def test_known_editorial_codes_classify_editorial_without_integrity_facts(code):
    verdict = mfc.classify_finding(code, {"excerpts": ["See Figure 1 for cohort overview."]})
    assert verdict.finding_class == "editorial"
    assert not verdict.blocking


@pytest.mark.parametrize(
    "code",
    [
        "MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE",
        "MANUSCRIPT_UNREGISTERED_EVIDENCE_PLACEHOLDER_REMOVED",
        "MANUSCRIPT_BINDING_DEPENDENT_SENTENCE_REMOVED",
        "MANUSCRIPT_BINDING_FILTER_LOSS_STOP",
        "MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED",
        "MANUSCRIPT_AUDIT_NON_REPAIRABLE",
        "MANUSCRIPT_AUDIT_REPAIR_FAILED",
        "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
        "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY",
        "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
        "MANUSCRIPT_REPORTED_RESULT_DISCLAIMED",
        "MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE",
        "OWNER_CLAIM_TARGET_ABSENT",
        "MANUSCRIPT_EXACT_LITERATURE_BINDING_INCOMPLETE",
        "MANUSCRIPT_EDITORIAL_FINDING",
    ],
)
def test_known_integrity_codes_always_block(code):
    verdict = mfc.classify_finding(code, {})
    assert verdict.finding_class == "integrity"
    assert verdict.blocking


@pytest.mark.parametrize("code", ["MANUSCRIPT_NOVEL_UNKNOWN_CODE", "CUSTOM_AUDIT_FAILURE", ""])
def test_unknown_codes_default_to_integrity_blocking(code):
    assert mfc.classify_finding_code(code) == "integrity"
    verdict = mfc.classify_finding(code, {"excerpts": ["Harmless synthetic prose."]})
    assert verdict.finding_class == "integrity"
    assert verdict.blocking
    assert verdict.reason == "unknown_code"


def test_editorial_code_with_unbound_number_in_excerpt_is_blocking():
    verdict = mfc.classify_finding(
        "MANUSCRIPT_REPEATED_SENTENCE",
        {"excerpts": ["The synthetic cohort had 48.2% mortality across all wards."]},
    )
    assert verdict.finding_class == "integrity"
    assert verdict.blocking
    assert verdict.reason == "unbound_number_in_excerpt"

    # Even when bound_literals are provided, an unlisted number stays blocking.
    verdict_other = mfc.classify_finding(
        "MANUSCRIPT_REPEATED_SENTENCE",
        {"excerpts": ["The synthetic cohort had 987 stays and 48.2% mortality."]},
        bound_literals=frozenset({"987"}),
    )
    assert verdict_other.finding_class == "integrity"
    assert verdict_other.blocking
    assert verdict_other.reason == "unbound_number_in_excerpt"


def test_editorial_code_with_bound_number_in_excerpt_stays_editorial():
    # Inline claim marker directly proves numeric binding.
    inline = mfc.classify_finding(
        "MANUSCRIPT_REPEATED_SENTENCE",
        {"excerpts": ["The synthetic cohort included 240[^claim_1] encounters."]},
    )
    assert inline.finding_class == "editorial"
    assert not inline.blocking

    # Verified bound_literals from a clean numeric binding map allow reader excerpts.
    from_binding = mfc.classify_finding(
        "MANUSCRIPT_REPEATED_SENTENCE",
        {"excerpts": ["The synthetic cohort included 240 encounters."]},
        bound_literals=frozenset({"240"}),
    )
    assert from_binding.finding_class == "editorial"
    assert not from_binding.blocking

    # But if that value is marked untraced, it stays blocking.
    untraced = mfc.classify_finding(
        "MANUSCRIPT_REPEATED_SENTENCE",
        {"excerpts": ["The synthetic cohort included 240[^claim_1] encounters."]},
        untraced_numerics=frozenset({"240"}),
    )
    assert untraced.finding_class == "integrity"
    assert untraced.blocking


@pytest.mark.parametrize(
    "facts, expected_reason",
    [
        ({"excerpts": ["Result was [evidence missing: step_x]."]}, "unresolved_placeholder_in_excerpt"),
        ({"excerpts": ["Result was <!-- evidence missing: step_x -->."]}, "unresolved_placeholder_in_excerpt"),
        ({"excerpts": ["Result was [TBD] pending analysis."]}, "unresolved_placeholder_in_excerpt"),
        ({"excerpts": ["Value from {evidence:step_x} was not bound."]}, "unresolved_placeholder_in_excerpt"),
        ({"untraced_numerics": ["12.3"]}, "integrity_fact_present"),
        ({"missing_evidence_ids": ["step_x"]}, "integrity_fact_present"),
        ({"removed_sentences": ["Dropped sentence."]}, "integrity_fact_present"),
        ({"authority_failure": {"check": "section_tokens"}}, "integrity_fact_present"),
    ],
)
def test_editorial_code_with_integrity_facts_or_placeholders_stays_blocking(facts, expected_reason):
    verdict = mfc.classify_finding("MANUSCRIPT_SECTION_TRUNCATED", facts)
    assert verdict.finding_class == "integrity"
    assert verdict.blocking
    assert verdict.reason == expected_reason


def test_writer_question_part_uncovered_requires_host_repair_facts_to_be_editorial():
    no_fact = mfc.classify_finding("writer_question_part_uncovered", {"repair_facts": []})
    assert no_fact.finding_class == "integrity"
    assert no_fact.blocking
    assert no_fact.reason == "missing_host_repair_facts"

    with_fact = mfc.classify_finding(
        "writer_question_part_uncovered",
        {
            "repair_facts": [
                {
                    "claim_placeholder": "{claim:step_a.synthetic_metric}",
                    "subsection": "Primary association",
                    "text": "The synthetic exposure prevalence was recorded.",
                }
            ]
        },
    )
    assert with_fact.finding_class == "editorial"
    assert not with_fact.blocking


def test_all_editorial_instructions_contain_no_digits_or_multiline_excerpts():
    for code, instruction in mfc.EDITORIAL_OPEN_ITEM_INSTRUCTIONS.items():
        assert instruction and "\n" not in instruction
        assert re.search(r"\d", instruction) is None, f"Digit in instruction for {code}: {instruction}"
        assert len(instruction) <= 180


def test_finding_classes_module_does_not_import_code_owners():
    module_path = Path(mfc.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    forbidden = {
        "manuscript_audit_repair",
        "manuscript_quality",
        "manuscript_sections",
        "write_phase",
        "readiness",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
            imported.update(alias.name for alias in node.names)
    for name in imported:
        parts = set(name.split("."))
        assert parts.isdisjoint(forbidden), f"Forbidden reverse import in manuscript_finding_classes: {name}"
