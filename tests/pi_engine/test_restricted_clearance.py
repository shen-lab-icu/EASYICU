"""X210 checks at the registered PI entry points using synthetic metadata."""

import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path / "source")},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


@pytest.fixture
def source_gate(monkeypatch):
    visited = []

    def unverified(_):
        visited.append(True)
        return None

    monkeypatch.setattr(tools_data, "verified_public_demo_raw", unverified)
    monkeypatch.setattr(
        tools_data, "_select_stays", lambda *_: pytest.fail("extraction began")
    )
    return visited


def _freeze(ctx, question, primary, *, table="study", secondary=None):
    spec = dict(
        idea_id=table,
        question=question,
        discovery_db="miiv",
        population={},
        exposure={"key": "age"},
        outcome={"key": primary},
        covariates=[],
        method={
            "tool": "pe_methods_linear",
            "arguments": {
                "table_path": f"tables/{table}.parquet",
                "model": {"outcome": primary, "covariates": ["age"]},
            },
        },
    )
    if secondary:
        spec["endpoints"] = [
            dict(
                id="secondary",
                priority="secondary",
                kind="effect",
                measure="RR",
                outcome={"key": secondary},
            )
        ]
    reply = dispatch("pe_spec_freeze", spec, ctx)
    assert (reply["status"], reply["guard"]) == ("ok", "passed")
    return ctx.workspace / reply["files"][0]


_ICU = "ICU mortality"
_HOSPITAL = "in-hospital mortality"
_FIXED = "28-day mortality"
_BOTH = "ICU and in-hospital mortality"


@pytest.mark.parametrize(
    "question,primary,built,secondary,refused",
    [
        (_ICU, "death", ["death"], None, True),
        (_HOSPITAL, "icu_death", ["icu_death"], None, True),
        (_FIXED, "mort_90d", ["mort_90d"], None, True),
        (_FIXED, "mort_28d", ["mort_90d"], None, True),
        (_FIXED, "mort_28d", ["followup_days_28d"], None, True),
        (
            "28-day in-hospital mortality",
            "death",
            ["death", "mort_28d"],
            "mort_28d",
            True,
        ),
        (_BOTH, "icu_death", ["icu_death"], "death", True),
        (_BOTH, "icu_death", ["death", "icu_death"], "death", False),
        (
            f"{_ICU} and {_FIXED}",
            "icu_death",
            ["icu_death", "mort_28d"],
            "mort_28d",
            False,
        ),
        ("three-month mortality", "mort_90d", ["mort_90d"], None, False),
        (_HOSPITAL, "death", ["death"], None, False),
        (
            "mortality in ICU patients after a 7-day course",
            "death",
            ["death"],
            None,
            False,
        ),
        (_ICU, "icu_death", [], None, False),
    ],
)
def test_frozen_endpoint_clearance(
    ctx, source_gate, question, primary, built, secondary, refused
):
    _freeze(ctx, f"Does age predict {question}?", primary, secondary=secondary)
    # A frozen sibling with a different question must never decide this build.
    _freeze(ctx, "Does age predict 365-day mortality?", "mort_365d", table="sibling")
    args = {"name": "study", "concepts": [{"key": key} for key in ["age", *built]]}
    result = dispatch("pe_data_build_table", args, ctx)
    assert (result["status"], result["guard"]) == ("error", "passed")
    assert result["files"] == []
    assert bool(source_gate) is not refused
    if refused:
        assert result["error_code"] == "pe_outcome_definition_mismatch"
    else:
        assert result["summary"] == "A verified, bound analysis source is required."


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_or_corrupt_frozen_authority_refuses_before_source(
    ctx, source_gate, corrupt
):
    path = _freeze(ctx, "Does age predict 28-day mortality?", "mort_28d")
    if corrupt:
        path.write_text("{", encoding="utf-8")
    else:
        path.unlink()
    args = {"name": "study", "outcomes": ["mort_28d"]}
    result = dispatch("pe_data_build_table", args, ctx)
    assert result["error_code"] == "pe_outcome_authority_unavailable"
    assert result["guard"] == "passed"
    assert not source_gate


@pytest.mark.parametrize("end,refused", [(6, False), (7, True)])
def test_target_trial_predicate_is_bound_to_time_zero(ctx, end, refused):
    context = dict(
        research_question="Does early vasopressor treatment change 28-day mortality in shock?",
        cohort=dict(cohort_name="synthetic", database="miiv", n_stays=100),
        variables=[
            {
                "name": "shock",
                "dtype": "int64",
                "analysis_window": f"icu_admission[0,{end}]h",
                "observed_domain": {"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            }
        ],
    )
    criterion = dict(
        id="c1",
        quote="shock",
        source="question",
        role="include",
        kind="condition_present",
        concepts_all_of=["shock"],
        window={"start_hours": 0, "end_hours": end},
    )
    stated = {"source": "question"}
    trial = dict(
        treatment=dict(
            stated,
            quote="early vasopressor",
            concepts=["vaso_ind", "other_vaso"],
            treatment_class="vasoactive",
        ),
        strategies=dict(
            stated,
            quote="early vs defer",
            initiate_label="early",
            defer_label="defer",
        ),
        time_zero=dict(stated, quote="Six hours", hours_after_icu_admission=6),
        grace_period=dict(stated, quote="One day", hours=24),
        outcome=dict(stated, quote="28-day mortality", endpoint="mort_28d"),
        indication=dict(stated, quote="shock", criterion_ids=["c1"]),
    )
    result = dispatch(
        "pe_validators_target_trial",
        {
            "context": context,
            "population": {"criteria": [criterion]},
            "trial": trial,
        },
        ctx,
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")
    details = {item["location"] for item in result["data"]["findings"]}
    finding = "analysis_plan/target_trial/element/tte_eligibility_after_time_zero"
    assert (finding in details) is refused
