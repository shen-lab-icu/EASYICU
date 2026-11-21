"""A Planner's over-long explanation no longer fails the plan; it is cut and kept whole (0.1.5).

Dev9 M1 and E3: a note over 300 characters on a question requirement ended the
structured retry after three attempts (``string_too_long`` at
``question_requirements[i].note``).  A note and a gap's detail only explain a
declaration, so the host cuts them at a word boundary with an ellipsis and keeps
the full text in a field no Planner schema offers.  A quote, an id or a closed
value is never cut.  Synthetic text only.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from easyicu.research_agent.planning.progressive_contract import ProgressiveCapabilityGap, fit_explanatory_text
from easyicu.research_agent.planning.question_requirements import QuestionRequirement

LONG = " ".join(f"word{index}" for index in range(120))


def _requirement(**extra):
    return QuestionRequirement.model_validate(
        {"id": "r1", "kind": "analysis", "quote": "summarize outcomes by shift", "coverage": "plan", **extra}
    )


def test_a_long_note_is_cut_at_a_word_and_kept_whole():
    requirement = _requirement(note=LONG)

    assert len(requirement.note) <= 300 and requirement.note.endswith("…")
    assert not requirement.note.rstrip("…").endswith("wor")  # no word is split
    assert requirement.note_full == LONG
    assert requirement.model_dump(mode="json")["note_full"] == LONG
    assert (requirement.id, requirement.kind, requirement.quote, requirement.coverage) == (
        "r1", "analysis", "summarize outcomes by shift", "plan",
    )


def test_a_note_that_fits_is_untouched_and_carries_no_full_copy():
    requirement = _requirement(note="reads the shift column")

    assert requirement.note == "reads the shift column"
    assert "note_full" not in requirement.model_dump(mode="json")


def test_text_without_spaces_is_cut_at_the_limit():
    text = "班" * 500
    fitted, full = fit_explanatory_text(text, 300)

    assert len(fitted) == 300 and fitted.endswith("…") and full == text


def test_a_quote_or_an_id_is_never_cut():
    with pytest.raises(ValidationError):
        _requirement(quote="x" * 241)
    with pytest.raises(ValidationError):
        QuestionRequirement.model_validate({"id": "r9", "kind": "analysis", "quote": "ok quote", "coverage": "plan"})


def test_no_planner_schema_offers_the_full_text_fields():
    assert "note_full" not in QuestionRequirement.model_json_schema()["properties"]
    assert "detail_full" not in ProgressiveCapabilityGap.model_json_schema()["properties"]


def test_a_long_gap_detail_is_cut_and_kept_whole():
    gap = ProgressiveCapabilityGap.model_validate({
        "requirement": "design_element_unsupported", "concept": "temp", "element": "outcome", "detail": LONG,
    })

    assert len(gap.detail) <= 300 and gap.detail.endswith("…") and gap.detail_full == LONG
