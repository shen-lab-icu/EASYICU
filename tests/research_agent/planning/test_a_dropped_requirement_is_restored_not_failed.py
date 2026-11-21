"""A repair that drops an unanswered requirement does not fail the plan; the host restores it (0.1.5).

A repaired draft that no longer carries a requirement the host judged
unanswered used to end plan compilation (``progressive_question_requirement_
repair_omitted``): Dev9 E2 and H3.  The host now puts the requirement back
from the previous draft, marked as its doing, into the review record and the
approval stop, so the plan still cannot be approved while the question asks for
what no step answers, and the researcher sees a plan card instead of a dead end.
Synthetic requirements only.
"""

from __future__ import annotations

import json

from easyicu.research_agent.authority.plan_review import HumanReviewRequest
from easyicu.research_agent.orchestration.workflow import (
    check_plan_requirements_for_repair,
    planning_repair_prompt,
    restored_requirements_request,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning.question_requirements import QUESTION_REQUIREMENTS_REVIEW_FILENAME

NOT_COVERED = "question_requirement_not_covered"
GAP = "question_requirement_capability_gap"
QUOTE = "Summarize outcomes by laboratory shift"


def _row(quote=QUOTE, **extra):
    return {"id": "r1", "quote": quote, "disposition": "not_covered", "verified_by_host": True, **extra}


def _drive(tmp_path, *drafts):
    """Run the repair loop over drafts; return what each check restored and the receipt."""

    restored: list = []
    responses = iter(drafts)

    def run():
        planning_repair_prompt()
        rows, reason = next(responses)
        (tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(json.dumps({"judged": rows}), encoding="utf-8")
        request = HumanReviewRequest.create(
            kind="scientific_stop", summary=reason, authority_sha256="a" * 64, payload={"reason": reason},
        )
        restored.append(check_plan_requirements_for_repair(tmp_path, (request,)))
        return reason

    outcome = run_plan_with_repairs(run, check_failure=lambda _error: {}, notify=lambda _n: None)
    return outcome, restored


def test_a_dropped_requirement_is_restored_into_the_review_record(tmp_path):
    (reason, receipt), restored = _drive(tmp_path, ([_row()], NOT_COVERED), ([], NOT_COVERED))

    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())
    (row,) = record["judged"]
    assert row["quote"] == QUOTE and row["disposition"] == "not_covered"
    assert row["restored_by_host"] is True and row["verified_by_host"] is True
    assert [item["quote"] for item in restored[-1]] == [QUOTE]
    assert receipt["outcome"] == "repeated_failure"


def test_a_requirement_that_stays_is_not_marked_restored(tmp_path):
    _outcome, restored = _drive(tmp_path, ([_row()], NOT_COVERED), ([_row()], NOT_COVERED))

    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())
    assert restored[-1] == ()
    assert "restored_by_host" not in record["judged"][0]


def test_a_dropped_unverified_gap_keeps_its_gap_and_its_host_verdict(tmp_path):
    gap = {"requirement": "design_element_unsupported", "concept": "temp"}
    claim = _row(disposition="capability_gap", verified_by_host=False, gap=gap,
                 gap_verification="unverified", gap_fact="the study offers the registered concept 'temp'")
    _outcome, restored = _drive(tmp_path, ([claim], GAP), ([], GAP))

    (row,) = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())["judged"]
    assert row["disposition"] == "capability_gap" and row["gap"] == gap
    assert row["gap_verification"] == "unverified" and row["verified_by_host"] is False
    assert len(restored[-1]) == 1


def test_the_restored_stop_cannot_be_approved_and_says_the_host_restored_it():
    request = restored_requirements_request(
        [{"requirement_id": "r1", "quote": QUOTE, "gap": None}], {"plan_sha256": "b" * 64},
    )

    assert request.payload["reason"] == NOT_COVERED
    assert request.payload["approval_allowed"] is False and request.payload["restored_by_host"] is True
    assert QUOTE in request.summary and "restored it from the previous draft" in request.summary
    assert request.payload["plan_sha256"] == "b" * 64


def test_only_gaps_restored_stop_as_a_capability_gap():
    request = restored_requirements_request(
        [{"requirement_id": "r1", "quote": QUOTE, "gap": {"requirement": "x"}}], {},
    )

    assert request.payload["reason"] == GAP
    assert "cannot answer" in request.summary


def test_the_card_projection_marks_a_restored_item():
    from easyicu.webserver.pi_copilot.question_requirement_notes import project_question_requirement_notes

    review = {"judged_on_plan_under_review": True, "judged": [_row(restored_by_host=True), _row("Other", id="r2")]}
    notes = project_question_requirement_notes({QUESTION_REQUIREMENTS_REVIEW_FILENAME: review})

    assert [item.get("restored_by_host", False) for item in notes["items"]] == [True, False]
