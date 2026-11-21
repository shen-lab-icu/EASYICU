"""A requirement whose judgment changed in repair is not a dropped requirement (U2).

Two real plan-repair cases are not drops:
- E2: a host-verified ``not_covered`` row becomes ``attested`` (the plan's own
  unverified claim).  The unverified claim cannot resolve the host-verified row,
  so the host restores it — replacing the attested row in place instead of
  appending a duplicate, keeping the plan's claim in ``plan_claim`` and keeping
  the approval stop.
- H3: a host-verified ``not_covered`` row (with multiple uncovered clauses)
  becomes a host-verified ``exposure_choice`` row (0 clauses), which produces
  its own human-choice stop.  It satisfies the prior row and is neither counted
  omitted nor restored.

Synthetic requirements only.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from easyicu.research_agent.authority.plan_review import HumanReviewRequest
from easyicu.research_agent.orchestration.workflow import (
    check_plan_requirements_for_repair,
    human_review_requests_for_plan,
    planning_repair_prompt,
    restored_requirements_request,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning.question_requirements import QUESTION_REQUIREMENTS_REVIEW_FILENAME
from easyicu.research_agent.schema import AnalysisPlan
from easyicu.webserver.pi_copilot.question_requirement_notes import project_question_requirement_notes

NOT_COVERED = "question_requirement_not_covered"
EXPOSURE_CHOICE_REASON = "question_named_exposure_choice_required"


def _row(quote: str, *, requirement_id: str = "r1", disposition: str = "not_covered", **extra):
    return {
        "id": requirement_id,
        "quote": quote,
        "disposition": disposition,
        "verified_by_host": disposition in {"covered", "not_covered"},
        **extra,
    }


def _drive(tmp_path, *drafts):
    """Run the repair loop over scripted drafts; return outcome, restored list, prompts, notices."""

    restored: list = []
    prompts: list[str] = []
    notices: list[int] = []
    responses = iter(drafts)

    def run():
        prompts.append(planning_repair_prompt())
        rows, reason = next(responses)
        (tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(
            json.dumps({"judged": rows}), encoding="utf-8",
        )
        request = HumanReviewRequest.create(
            kind="scientific_stop",
            summary=reason,
            authority_sha256="a" * 64,
            payload={"reason": reason},
        )
        restored.append(check_plan_requirements_for_repair(tmp_path, (request,)))
        return reason

    outcome = run_plan_with_repairs(run, check_failure=lambda _error: {}, notify=notices.append)
    return outcome, restored, prompts, notices


def test_attested_downgrade_replaces_row_with_plan_claim_and_keeps_stop(tmp_path):
    """E2: not_covered -> attested keeps the row unresolved, replaces in place, stores plan_claim."""

    covered = _row("Summarize baseline age", requirement_id="r1", disposition="covered", kind="analysis")
    quote = "Stratify discharge outcomes by laboratory shift"
    uncovered = _row(quote, requirement_id="r2", disposition="not_covered", kind="analysis")
    attested = _row(
        quote,
        requirement_id="r2",
        disposition="attested",
        kind="analysis",
        reason_code="question_requirement_attested",
        claimed_coverage="plan",
        reading_step_ids=["primary"],
        note="Primary step reads laboratory shift.",
    )

    (reason, receipt), restored, _prompts, notices = _drive(
        tmp_path,
        ([covered, uncovered], NOT_COVERED),
        ([covered, attested], "operator_plan_approval_required"),
    )

    assert receipt == {"repairs": 1, "limit": 2, "outcome": "repeated_failure"}
    assert notices == [1]
    assert [item["quote"] for item in restored[-1]] == [quote]

    judged = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))["judged"]
    assert [row["id"] for row in judged] == ["r1", "r2"]
    replaced = judged[1]
    assert replaced["disposition"] == "not_covered"
    assert replaced["verified_by_host"] is True
    assert replaced["restored_by_host"] is True
    assert replaced["plan_claim"]["disposition"] == "attested"
    assert replaced["plan_claim"]["verified_by_host"] is False
    assert replaced["plan_claim"]["reading_step_ids"] == ["primary"]
    assert replaced["plan_claim"]["note"] == "Primary step reads laboratory shift."

    stop = restored_requirements_request(restored[-1], {"plan_sha256": "b" * 64})
    assert stop.payload["reason"] == NOT_COVERED
    assert stop.payload["approval_allowed"] is False
    assert stop.payload["restored_by_host"] is True


def test_attested_downgrade_with_renumbered_id_and_true_drop(tmp_path):
    """Renumbered attested row is replaced without duplicate ids; a true drop in the same draft still appends."""

    quote_attested = "Report discharge outcomes by laboratory shift"
    quote_dropped = "Compare afternoon and overnight monitoring intervals"
    quote_other = "Summarize baseline cohort demographics"

    draft_1 = [
        _row(quote_attested, requirement_id="r1", disposition="not_covered", kind="analysis"),
        _row(quote_dropped, requirement_id="r2", disposition="not_covered", kind="analysis"),
    ]
    draft_2 = [
        _row(quote_other, requirement_id="r1", disposition="covered", kind="analysis"),
        _row(
            f"  {quote_attested.upper()}  ",
            requirement_id="r4",
            disposition="attested",
            kind="analysis",
            reason_code="question_requirement_attested",
            reading_step_ids=["primary"],
        ),
    ]

    (_reason, receipt), restored, _prompts, _notices = _drive(
        tmp_path,
        (draft_1, NOT_COVERED),
        (draft_2, "operator_plan_approval_required"),
    )

    assert receipt["outcome"] == "repeated_failure"
    assert len(restored[-1]) == 2

    judged = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))["judged"]
    ids = [row["id"] for row in judged]
    assert len(ids) == len(set(ids)) == 3

    by_quote = {row["quote"]: row for row in judged}
    row_attested = by_quote[quote_attested]
    assert row_attested["id"] == "r4"
    assert row_attested["disposition"] == "not_covered"
    assert row_attested["verified_by_host"] is True
    assert row_attested["restored_by_host"] is True
    assert row_attested["plan_claim"]["disposition"] == "attested"

    row_dropped = by_quote[quote_dropped]
    assert row_dropped["id"] == "r2"
    assert row_dropped["disposition"] == "not_covered"
    assert row_dropped["verified_by_host"] is True
    assert row_dropped["restored_by_host"] is True
    assert "plan_claim" not in row_dropped


def test_human_review_requests_for_plan_keeps_stop_without_duplicate_on_attested_downgrade(tmp_path):
    """End-to-end through human_review_requests_for_plan: attested downgrade keeps approval blocked."""

    quote = "Stratify recovery counts by collection shift"
    drafts = iter([
        (
            [_row(quote, requirement_id="r2", disposition="not_covered", kind="analysis")],
            [SimpleNamespace(
                validator="question_requirements",
                severity="error",
                message="Unanswered question requirement.",
                evidence_ids=["analysis_plan"],
                detail={"reason": NOT_COVERED, "approval_allowed": False, "human_review_required": True},
            )],
        ),
        (
            [_row(quote, requirement_id="r2", disposition="attested", kind="analysis", reading_step_ids=["primary"])],
            [],
        ),
    ])

    plan = AnalysisPlan(research_question=quote, steps=[]).model_dump(mode="json")

    def run():
        planning_repair_prompt()
        rows, findings = next(drafts)
        (tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(
            json.dumps({"judged": rows}), encoding="utf-8",
        )
        return human_review_requests_for_plan(
            findings=findings,
            plan=plan,
            evidence=SimpleNamespace(root=tmp_path, records=lambda: ()),
            require_plan_review=True,
        )

    requests, receipt = run_plan_with_repairs(run, check_failure=lambda _error: {}, notify=lambda _n: None)

    assert receipt == {"repairs": 1, "limit": 2, "outcome": "repeated_failure"}
    assert any(
        req.payload.get("reason") == NOT_COVERED
        and req.payload.get("approval_allowed") is False
        and req.payload.get("restored_by_host") is True
        for req in requests
    )
    assert not all(req.payload.get("approval_allowed") is not False for req in requests)

    judged = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))["judged"]
    assert len(judged) == 1
    assert judged[0]["id"] == "r2"
    assert judged[0]["disposition"] == "not_covered"
    assert judged[0]["restored_by_host"] is True
    assert judged[0]["plan_claim"]["disposition"] == "attested"


def test_exposure_choice_satisfies_prior_multi_clause_uncovered_row(tmp_path):
    """H3: not_covered with 4 clauses -> exposure_choice row (0 clauses) is not omitted and returns normally."""

    quote = "Compare marker alpha and marker beta across baseline window, units, repeat admissions, and missingness"
    prior = _row(
        quote,
        requirement_id="r3",
        disposition="not_covered",
        kind="analysis",
        clauses=[
            {"quote": "baseline window", "disposition": "not_covered"},
            {"quote": "units", "disposition": "not_covered"},
            {"quote": "repeat admissions", "disposition": "not_covered"},
            {"quote": "missingness", "disposition": "not_covered"},
        ],
    )
    choice = _row(
        quote,
        requirement_id="r3",
        disposition="not_covered",
        kind="analysis",
        reason_code=EXPOSURE_CHOICE_REASON,
        exposure_choice={
            "primary_exposure": "marker_alpha",
            "additional_exposures": ["marker_beta"],
            "options": ["analyse_both", "primary_and_secondary", "only_primary"],
        },
    )

    (reason, receipt), restored, prompts, notices = _drive(
        tmp_path,
        ([prior], NOT_COVERED),
        ([choice], NOT_COVERED),
    )

    assert (reason, receipt) == (NOT_COVERED, None)
    assert restored == [()]
    assert len(prompts) == 2
    assert notices == [1]

    judged = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))["judged"]
    assert len(judged) == 1
    assert judged[0]["id"] == "r3"
    assert judged[0]["exposure_choice"]["primary_exposure"] == "marker_alpha"
    assert "restored_by_host" not in judged[0]


def test_exposure_choice_matches_across_rounds_even_with_kind_and_concepts_shift(tmp_path):
    """H3 with a sibling repair: exposure_choice matches prior 4-clause row even if kind/concepts changed."""

    quote_r1 = "Provide sensitivity analyses for the synthetic cohort"
    quote_r3 = "Report marker alpha and marker beta in a result table across four protocol clauses"
    r1_missing = _row(quote_r1, requirement_id="r1", disposition="not_covered", kind="analysis")
    r1_covered = _row(quote_r1, requirement_id="r1", disposition="covered", kind="analysis")
    r3_missing = _row(
        quote_r3,
        requirement_id="r3",
        disposition="not_covered",
        kind="analysis",
        clauses=[
            {"quote": "clause one", "disposition": "not_covered"},
            {"quote": "clause two", "disposition": "not_covered"},
            {"quote": "clause three", "disposition": "not_covered"},
            {"quote": "clause four", "disposition": "not_covered"},
        ],
    )
    r3_choice = _row(
        quote_r3,
        requirement_id="r3",
        disposition="not_covered",
        kind="estimand",
        concepts=["marker_alpha", "marker_beta"],
        reason_code=EXPOSURE_CHOICE_REASON,
        exposure_choice={
            "primary_exposure": "marker_alpha",
            "additional_exposures": ["marker_beta"],
            "options": ["analyse_both", "primary_and_secondary", "only_primary"],
        },
    )

    (reason, receipt), restored, prompts, notices = _drive(
        tmp_path,
        ([r1_missing, r3_missing], NOT_COVERED),
        ([r1_missing, r3_choice], NOT_COVERED),
        ([r1_covered, r3_choice], NOT_COVERED),
    )

    assert (reason, receipt) == (NOT_COVERED, None)
    assert restored == [()]
    assert len(prompts) == 3
    assert notices == [1, 2]
    latest = json.loads(prompts[-1].split("\n", 1)[1])[-1]["requirements"]
    assert [row["requirement_id"] for row in latest] == ["r1"]

    judged = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8"))["judged"]
    assert len(judged) == 2
    assert all("restored_by_host" not in row for row in judged)


def test_card_projection_exposes_plan_claim_on_restored_row():
    """question_requirement_notes exposes plan_claim (display-only) on a restored row."""

    row = _row(
        "Stratify discharge outcomes by laboratory shift",
        requirement_id="r2",
        disposition="not_covered",
        kind="analysis",
        restored_by_host=True,
        plan_claim={
            "disposition": "attested",
            "verified_by_host": False,
            "reading_step_ids": ["primary"],
            "note": "Primary step reads shift.",
        },
    )
    review = {"judged_on_plan_under_review": True, "judged": [row]}
    notes = project_question_requirement_notes({QUESTION_REQUIREMENTS_REVIEW_FILENAME: review})

    assert notes is not None
    (item,) = notes["items"]
    assert item["disposition"] == "not_covered"
    assert item["source"] == "host_verified"
    assert item["restored_by_host"] is True
    assert item["plan_claim"] == {
        "disposition": "attested",
        "note": "Primary step reads shift.",
        "reading_step_ids": ["primary"],
    }
