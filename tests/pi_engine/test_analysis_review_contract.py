"""Public Pi findings for synthetic scripts and manuscripts."""

from pathlib import Path

import pytest

from easyicu.pi_engine.registry import dispatch
from tests.pi_engine.test_w2b_validators import _code, _context, _manuscript
from tests.pi_engine.test_w2b_validators import ctx as ctx


def _review_findings(ctx, validator, arguments):
    review = dispatch(f"pe_validators_{validator}", arguments, ctx)
    assert (review["status"], review["guard"]) == ("ok", "passed")
    return review["data"]["findings"]


@pytest.mark.parametrize(
    ("variable", "incompatible", "compatible"),
    [
        pytest.param(
            {"name": "grade", "is_ordinal": True},
            'KMeans(n_clusters=3).fit(data[["grade"]])',
            'data["grade"].value_counts()',
            id="ordinal-clustering",
        ),
        pytest.param(
            {"name": "marker"},
            "silhouette_score(matrix, labels)",
            "silhouette_score(matrix, labels, sample_size=2000, random_state=7)",
            id="bounded-silhouette",
        ),
        pytest.param(
            {"name": "lact"},
            'pearsonr(data["lact"], data["marker"])',
            'spearmanr(data["lact"], data["marker"])',
            id="skewed-lab-correlation",
            marks=pytest.mark.xfail(
                strict=True, reason="X12 C10: Pearson rule is absent"
            ),
        ),
    ],
)
def test_review_flags_incompatible_methods(ctx, variable, incompatible, compatible):
    context = _context(variable, cohort={"n_stays": 20_000})
    for script, expected in (
        (compatible, []),
        (incompatible, ["variable_method_mismatch"]),
    ):
        findings = _review_findings(
            ctx, "method_compatibility", _code(ctx, script, context)
        )
        assert [finding["code"] for finding in findings] == expected


def test_imputation_review_accepts_a_fitted_preprocessing_pipeline(ctx):
    pipeline = 'Pipeline([("fill", SimpleImputer(strategy="median"))]).fit(training)'
    for script, expected in (
        (pipeline, []),
        ("training.fillna(training.median())", ["single_imputation_aggregate_fill"]),
        ("def invalid(", ["analysis_script_unreadable"]),
    ):
        findings = _review_findings(ctx, "single_imputation", _code(ctx, script))
        assert [finding["code"] for finding in findings] == expected


@pytest.mark.xfail(strict=True, reason="X12 C15: sensitivity exemption is absent")
def test_imputation_review_honors_declared_sensitivity(ctx):
    arguments = _code(ctx, "training.fillna(training.median())")
    arguments["step"] = {
        "step_id": "median_sensitivity",
        "intent": "Compare the primary fit with prespecified median imputation",
        "planned_analysis_role": "sensitivity",
        "sensitivity_spec_ids": ["median_fill"],
    }
    assert _review_findings(ctx, "single_imputation", arguments) == []


@pytest.mark.parametrize(
    ("design", "database", "coordinate"),
    [
        ("prediction", None, "tripod_ai/1"),
        ("association", "miiv", "record/1.1"),
        ("target_trial", None, "target/T2"),
        ("phenotyping", None, "internal_phenotype/P2"),
    ],
)
def test_reporting_review_applies_guideline(ctx, design, database, coordinate):
    args = _manuscript(ctx, "# Cohort analysis\n\n## Results\n\nGroups differed.")
    args.update(task_kind=design, database=database)
    (finding,) = _review_findings(
        ctx, "reporting_checklist", {**args, "items": [coordinate]}
    )
    assert finding["code"] == "reporting_checklist_item_open"
    assert finding["location"] == f"manuscript/manuscript.md#{coordinate}"
    (unavailable,) = _review_findings(
        ctx, "reporting_checklist", {**args, "items": ["unregistered/item"]}
    )
    assert unavailable["code"] == "reporting_checklist_item_unavailable"


@pytest.mark.parametrize(
    ("caption", "flagged"),
    [
        ("Distribution by category 1", True),
        ("分组分布", True),
        ("Distribution by early group", False),
    ],
    ids=["undefined-category", "wrong-display-language", "reader-facing-label"],
)
def test_reader_review_checks_caption_language_and_levels(ctx, caption, flagged):
    context = _context({"name": "category", "observed_domain": {"levels": [0, 1]}})
    args = _manuscript(
        ctx,
        "## Results\n\nThe early and delayed groups were compared.",
        context=context.model_dump(mode="json"),
        language="en",
        group_scopes=["category"],
        figure_captions=[caption],
    )
    findings = _review_findings(ctx, "reader_labels", args)
    expected = [("reader_display_label_issue", "figures/")] if flagged else []
    assert [(finding["code"], finding["location"]) for finding in findings] == expected


def test_replication_review_requires_attribution_of_original_figure_results(ctx):
    for caption, expected in (
        ("Figure from the original paper.", ["replication_disclosure_issue"]),
        ("Figure summarizes results the original paper reported.", []),
    ):
        draft = f"This EasyICU replication is retrospective.\n\n## Results\n\n{caption}"
        args = _manuscript(ctx, draft, deviations={})
        findings = _review_findings(ctx, "replication_claims", args)
        assert [finding["code"] for finding in findings] == expected


def test_workflow_groups_multiple_endpoints_into_one_design_confirmation():
    engine = Path(__file__).resolve().parents[2] / "src/easyicu/pi_engine"
    workflow = (engine / "prompts/research_workflow.md").read_text(encoding="utf-8")
    design = workflow.split("## Confirm Point 2", 1)[1].split("## Stage 2", 1)[0]
    confirm = 'confirm_point: "study_design"'
    assert workflow.count(confirm) == design.count(confirm) == 1
    assert "multiple exposures or competing endpoints" in design
    assert (
        "one primary exposure/endpoint, separate primary and secondary models, or both"
        in design
    )
    writer = (engine / "agents/writer.md").read_text(encoding="utf-8")
    assert "every primary and secondary study aim" in writer
    assert "both the Abstract and Results sections" in writer
