"""Guarded native finding producers and review decisions use one transaction."""

import json

import pytest

from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.review_checkpoint import REFUSED, REQUIRED, pending, transact

from tests.support.pi_review_fixtures import (
    ARGS,
    BUILD,
    DRAFT,
    pause,
    synthetic_research_context,
    write_analysis_script,
)
from tests.support.pi_review_fixtures import native_review_context as context

FREEZE = "pe_spec_freeze"


def edit(ctx, card, choice):
    return transact(
        ctx,
        decision={
            "action": "edit",
            "digest": card["digest"],
            "changes": {"option_id": choice},
        },
    )


def endpoint(key, priority):
    return {
        "id": priority,
        "priority": priority,
        "kind": "descriptive",
        "measure": "mean_difference",
        "outcome": {"key": key},
    }


def test_capability_stop_has_no_generic_confirmation(context):
    args = DRAFT | {"method": DRAFT["method"] | {"tool": "pe_methods_unregistered"}}
    card = pause(context, FREEZE, args)
    assert card["kind"] == "finding" and card["finding"] == "capability_gap"
    assert [item["option_id"] for item in card["options"]] == ["stop_and_review"]
    assert (
        transact(context, decision={"action": "confirm", "digest": card["digest"]})[
            "error_code"
        ]
        == REFUSED
    )
    assert (
        transact(context, decision={"action": "cancel", "digest": card["digest"]})[
            "status"
        ]
        == "ok"
    )
    assert pending(context.private_dir) is None
    assert not (context.workspace / "results/specs/finding.json").exists()


def test_issued_stop_choice_cancels_the_exact_finding(context):
    args = DRAFT | {"method": DRAFT["method"] | {"tool": "pe_methods_unregistered"}}
    card = pause(context, FREEZE, args)
    option = card["options"][0]["option_id"]
    assert option == "stop_and_review"
    assert edit(context, card | {"digest": "0" * 64}, option)["error_code"] == REFUSED
    assert pending(context.private_dir) == card
    assert edit(context, card, option)["status"] == "ok"
    assert pending(context.private_dir) is None
    assert edit(context, card, option)["error_code"] == REFUSED
    next_card = pause(context, FREEZE, DRAFT)
    assert next_card["kind"] == "cohort"
    assert edit(context, next_card, option)["error_code"] == REFUSED
    assert pending(context.private_dir) == next_card
    assert not (context.workspace / "results/specs/finding.json").exists()


def test_covariate_choice_amends_both_draft_and_model(context):
    args = DRAFT | {
        "kind": "confirmatory",
        "exposure": {"key": "weight"},
        "covariates": ["unregistered_marker"],
        "method": {
            "tool": "pe_methods_linear",
            "arguments": {
                "table_path": "tables/finding.parquet",
                "model": {
                    "outcome": "age",
                    "covariates": ["weight", "unregistered_marker"],
                },
            },
        },
    }
    card = pause(context, FREEZE, args)
    assert card["finding"] == "covariate"
    assert edit(context, card, "keep_remaining_endpoints")["error_code"] == REFUSED
    assert edit(context, card, "omit_unavailable_covariate")["error_code"] == REQUIRED
    next_card = pending(context.private_dir)
    assert next_card["kind"] == "cohort"
    assert edit(context, card, "omit_unavailable_covariate")["error_code"] == REFUSED
    assert (
        transact(
            context, decision={"action": "confirm", "digest": next_card["digest"]}
        )["status"]
        == "ok"
    )
    frozen = json.loads((context.workspace / "results/specs/finding.json").read_text())
    assert frozen["covariates"] == []
    assert frozen["method"]["arguments"]["model"]["covariates"] == ["weight"]


@pytest.mark.parametrize("priority", ["primary", "secondary"])
def test_roster_option_preserves_primary_endpoint(context, priority):
    primary = endpoint("age", "primary")
    other = endpoint("unregistered_endpoint", priority) | {"id": "additional"}
    card = pause(context, FREEZE, DRAFT | {"endpoints": [primary, other]})
    assert card["finding"] == "roster"
    result = edit(context, card, "keep_remaining_endpoints")
    if priority == "primary":
        assert result["error_code"] == REFUSED
        assert pending(context.private_dir) == card
    else:
        assert result["error_code"] == REQUIRED
        next_card = pending(context.private_dir)
        assert next_card["kind"] == "cohort"
        assert (
            transact(
                context, decision={"action": "confirm", "digest": next_card["digest"]}
            )["status"]
            == "ok"
        )
        frozen = json.loads(
            (context.workspace / "results/specs/finding.json").read_text()
        )
        assert [item["id"] for item in frozen["endpoints"]] == ["primary"]


@pytest.mark.parametrize(
    "changes",
    [
        None,
        {},
        {"option_id": ""},
        {"option_id": []},
        {"option_id": "keep_remaining_endpoints", "population": {}},
        {"option_id": "keep_remaining_endpoints", "digest": "partial"},
    ],
)
def test_finding_rejects_malformed_or_unissued_options(context, changes):
    args = DRAFT | {
        "endpoints": [
            endpoint("age", "primary"),
            endpoint("not_registered", "secondary"),
        ]
    }
    card = pause(context, FREEZE, args)
    decision = {"action": "edit", "digest": card["digest"], "changes": changes}
    assert transact(context, decision=decision)["error_code"] == REFUSED
    assert pending(context.private_dir) == card
    assert not (context.workspace / "results/specs/finding.json").exists()


def test_survival_finding_does_not_accept_a_free_form_timing_change(context):
    args = ARGS | {
        "landmark_hours": 24,
        "outcomes": ["aki"],
        "population": {"los_min_hours": 48},
    }
    card = pause(context, BUILD, args)
    assert card["finding"] == "survival"
    assert [row["option_id"] for row in card["options"]] == [
        "align_minimum_stay",
        "stop_and_review",
    ]
    assert edit(context, card, "omit_unavailable_covariate")["error_code"] == REFUSED
    with pytest.MonkeyPatch.context() as patch:
        from easyicu.pi_engine import finding_review

        seen = []
        original = finding_review.choices

        def capture(tool, args, result):
            seen.append(args["population"])
            return original(tool, args, result)

        patch.setattr(finding_review, "choices", capture)
        result = edit(context, card, "align_minimum_stay")
    assert result.get("error_code") != REFUSED
    assert seen == [{"los_min_hours": 24}]


@pytest.mark.parametrize("landmark", [{}, {"landmark_hours": None}])
def test_survival_without_a_landmark_offers_only_stop(context, landmark):
    args = (
        ARGS
        | landmark
        | {
            "outcomes": ["aki"],
            "population": {"los_min_hours": 48},
        }
    )
    card = pause(context, BUILD, args)
    assert card["finding"] == "survival"
    assert [row["option_id"] for row in card["options"]] == ["stop_and_review"]
    assert edit(context, card, "align_minimum_stay")["error_code"] == REFUSED
    assert pending(context.private_dir) == card


def test_valid_draft_uses_native_cohort_review(context):
    assert dispatch_recorded(FREEZE, DRAFT, context)["error_code"] == REQUIRED
    assert pending(context.private_dir)["kind"] == "cohort"


def test_trajectory_producer_issues_stop_only(context):
    scientific = synthetic_research_context(
        {
            "name": "marker_h0_6",
            "fixed_window_trajectory": {
                "family": "marker",
                "window_start_hours": 0,
                "window_end_hours": 6,
                "window_width_hours": 6,
                "representation_kind": "continuous_window_summary",
            },
        }
    )
    tool = "pe_validators_trajectory"
    args = write_analysis_script(context, 'data[["marker_h0_6"]].bfill()', scientific)
    card = pause(context, tool, args)
    assert card["finding"] == "trajectory"
    assert [item["option_id"] for item in card["options"]] == ["stop_and_review"]
    assert edit(context, card, "align_minimum_stay")["error_code"] == REFUSED
    assert (
        transact(context, decision={"action": "cancel", "digest": card["digest"]})[
            "status"
        ]
        == "ok"
    )
    args = write_analysis_script(context, 'data[["marker_h0_6"]].dropna()', scientific)
    assert dispatch_recorded(tool, args, context)["data"]["findings"] == []
    assert pending(context.private_dir) is None
