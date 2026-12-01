"""Synthetic, owner-aligned coverage of the W2b advisory tools."""

from __future__ import annotations

import ast
import json
from dataclasses import replace

import pytest

from easyicu.pi_engine import validators_w2b
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.audits import manuscript_claims, nominal_groups, validators
from easyicu.research_agent.contracts.exposure_group_rules import EXPOSURE_GROUP_TRANSFORM_ID
from easyicu.research_agent.gates import concept, interval_method, method_compatibility, preflight
from easyicu.research_agent.planning import population_compile, robustness_independence, target_trial_compile
from easyicu.research_agent.planning.population_spec import PopulationSpec
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.target_trial_spec import TargetTrialSpec
from easyicu.research_agent.reporting import manuscript_labels, manuscript_quality, robustness_consistency
from easyicu.research_agent.review.step_semantics import decide_step_scientific_review
from easyicu.research_agent.robustness.panel import RobustnessPanel
from easyicu.research_agent.schema import AnalysisStep, ResearchContext
from easyicu.research_agent.trajectory.contract import trajectory_script_findings

_STEP = AnalysisStep(step_id="review", intent="Review an analysis")
_FINDING_FIELDS = set("severity code message fix_hint location finding_class".split())


@pytest.fixture
def ctx(tmp_path):
    return ToolContext("session", "run", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")


def _write(ctx, path, data):
    artifact = ctx.workspace / path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return artifact


def _context(*variables, **changes):
    cohort = {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100}
    cohort.update(changes.pop("cohort", {}))
    return ResearchContext.model_validate({
        "research_question": "How do the observed groups differ?",
        "cohort": cohort,
        "variables": [{"dtype": "float64", **v} for v in variables],
        **changes,
    })


def _note(ctx, tool, code, bad, good):
    name = f"pe_validators_{tool}"
    bad_args = bad()
    result = dispatch(name, bad_args, ctx)
    assert code in {item["code"] for item in result.get("data", {}).get("findings", [])}
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert all(item.keys() == _FINDING_FIELDS for item in result["data"]["findings"])
    disabled = replace(ctx, config=ctx.config.model_copy(update={"disabled_tools": (name,)}))
    assert dispatch(name, bad_args, disabled)["error_code"] == "pe_tool_unavailable"
    clean = dispatch(name, good(), ctx)
    assert clean["status"] == "ok"
    assert clean["guard"] == "passed"
    assert clean["data"]["findings"] == []
    return result["data"]["findings"]


def _code(ctx, text, context=None):
    _write(ctx, "code/analysis.py", text)
    return {"script_path": "code/analysis.py", **({"context": context.model_dump(mode="json")} if context else {})}


_COERCION = """
def reconcile(data):
    raw = data["marker"]
    parsed = pd.to_numeric(raw, errors="coerce")
    rejected = int((raw.notna() & parsed.isna()).sum())
    return parsed
"""
_COERCION_GOOD = _COERCION.replace("    return parsed", "    if rejected > 0:\n        raise ValueError('Invalid measurement')\n    return parsed")
_MASK_BAD = 'n = int(data["marker"].notna() & data["value"].isna().sum())'
_MASK_GOOD = 'n = int((data["marker"].notna() & data["value"].isna()).sum())'
_INTERVAL = """
import statsmodels.api as sm
model = sm.Logit(outcome, design).fit()
intervals = model.conf_int()
metadata = {"ci_method": "profile_normal"}
"""


@pytest.mark.parametrize(("tool", "code", "bad", "good", "owner"), [
    ("coercion", "lossy_numeric_coercion", _COERCION, _COERCION_GOOD, preflight._lossy_numeric_coercion_findings),
    ("coercion", "scalar_cast_before_reduction", _MASK_BAD, _MASK_GOOD, preflight._scalar_cast_before_reduction_findings),
    ("single_imputation", "single_imputation_aggregate_fill", "x.fillna(x.median())", "x.dropna()", lambda tree: preflight._single_imputation_findings(tree, _STEP)),
    ("interval_method", "confidence_interval_method_mislabeled", _INTERVAL, _INTERVAL.replace("profile_normal", "Wald"), interval_method.confidence_interval_method_findings),
], ids=["coercion", "mask", "imputation", "interval"])
def test_script_owner(ctx, tool, code, bad, good, owner):
    _note(ctx, tool, code, lambda: _code(ctx, bad), lambda: _code(ctx, good))
    assert owner(ast.parse(bad))
    assert owner(ast.parse(good)) == []


@pytest.mark.parametrize(("tool", "code", "variable", "bad", "good"), [
    ("aggregations", "variable_aggregation_mismatch", {"name": "grade", "role": "ordinal_score", "is_ordinal": True}, 'data["grade"].mean()', 'data["grade"].median()'),
    ("nominal_groups", "nominal_group_used_as_linear_term", {"name": "group_code", "unit_normalization": EXPOSURE_GROUP_TRANSFORM_ID}, 'smf.logit("endpoint ~ group_code", data)', 'smf.logit("endpoint ~ C(group_code)", data)'),
    ("method_compatibility", "variable_method_mismatch", {"name": "grade", "role": "ordinal_score", "is_ordinal": True}, 'PCA().fit(data[["grade"]])', 'data["grade"].median()'),
    ("trajectory", "trajectory_zero_imputation", {"name": "marker_h0_6", "fixed_window_trajectory": {
        "family": "marker", "window_start_hours": 0, "window_end_hours": 6,
        "window_width_hours": 6, "representation_kind": "continuous_window_summary",
    }}, 'data[["marker_h0_6"]].fillna(0)', 'data[["marker_h0_6"]].dropna()'),
    ("trajectory", "trajectory_future_imputation", {"name": "marker_h0_6", "fixed_window_trajectory": {
        "family": "marker", "window_start_hours": 0, "window_end_hours": 6,
        "window_width_hours": 6, "representation_kind": "continuous_window_summary",
    }}, 'data[["marker_h0_6"]].bfill()', 'data[["marker_h0_6"]].dropna()'),
], ids=["aggregation", "nominal", "method", "trajectory_zero", "trajectory_future"])
def test_typed_script_owner(ctx, tool, code, variable, bad, good):
    context = _context(variable)
    _note(ctx, tool, code, lambda: _code(ctx, bad, context), lambda: _code(ctx, good, context))

    def owner(script):
        if tool == "aggregations":
            return validators.ConceptUsageAuditor().audit(context=context, script_text=script)
        if tool == "nominal_groups":
            return nominal_groups.nominal_group_findings(
                context=context, step=None, tree=ast.parse(script), alias_map={}, validator="test",
            )
        if tool == "method_compatibility":
            return method_compatibility.detect_forbidden_pattern_usage(script, context)
        return trajectory_script_findings(context=context, step=None, script_text=script)

    assert owner(bad)
    assert not owner(good)


@pytest.mark.parametrize("incompatible,compatible,variable", [
    ('pearsonr(data["lactate"], other)', 'spearmanr(data["lactate"], other)', {"name": "lactate", "role": "lab"}),
    ('data[["lactate"]].corr(min_periods=20)', 'data[["lactate"]].corr(method="spearman")', {"name": "lactate", "role": "lab"}),
    ('data[["lactate"]].corr("pearson")', 'data[["lactate"]].corr("kendall")', {"name": "lactate", "role": "lab"}),
    ('KMeans().fit(data[["grade"]])', 'KMeans().fit(data[["marker"]])', {"name": "grade", "is_ordinal": True}),
    ('euclidean_distances(data[["grade"]])', 'euclidean_distances(data[["marker"]])', {"name": "grade", "is_ordinal": True}),
    ('silhouette_score(x, labels)', 'silhouette_score(x, labels, sample_size=5000, random_state=0)', {"name": "marker"}),
], ids=["pearson", "default-pearson", "explicit-pearson", "ordinal-kmeans", "ordinal-distance", "bounded-silhouette"])
def test_estimators_respect_variable_scale_and_cohort_size(ctx, incompatible, compatible, variable):
    context = _context(variable, cohort={"n_stays": 10_001})
    _note(ctx, "method_compatibility", "variable_method_mismatch",
          lambda: _code(ctx, incompatible, context), lambda: _code(ctx, compatible, context))


@pytest.mark.parametrize(
    "script,expected",
    [
        pytest.param('data[["lactate", "marker"]].corr(method="spearman").to_numpy()', [],
                     id="spearman-matrix-converts-to-array"),
        pytest.param('data[["lactate", "marker"]].rank().corr()', [],
                     id="ranked-columns-support-correlation"),
        pytest.param(
            'from scipy.spatial import distance\n'
            'lower = data.loc[data["grade"] == 1, "marker"]\n'
            'upper = data.loc[data["grade"] == 2, "marker"]\n'
            'distance.euclidean(lower, upper)\n', [], id="ordinal-filter-keeps-continuous-distance",
        ),
        pytest.param('distance.euclidean(data.loc[mask, "grade"], upper)',
                     ["variable_method_mismatch"], id="ordinal-values-still-trigger-distance-finding"),
    ],
)
def test_estimator_findings_follow_the_invoking_call(ctx, script, expected):
    context = _context({"name": "lactate", "role": "lab"}, {"name": "grade", "is_ordinal": True})
    result = dispatch("pe_validators_method_compatibility", _code(ctx, script, context), ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert [item["code"] for item in result["data"]["findings"]] == expected
    findings = concept.deterministic_code_gate_findings(context=context, step=_STEP, script_text=script)
    assert [item.severity for item in findings if item.validator == "method_compatibility"] == (
        ["error"] if expected else []
    )


@pytest.mark.parametrize("role,method,aggregate,flagged", [
    *(("sensitivity", f"{fill}_imputation", fill, False) for fill in ("mean", "median", "mode")),
    ("sensitivity", "mean_imputation", "median", True),
    ("primary", "median_imputation", "median", True),
    ("sensitivity", "quantile_imputation", "quantile", True),
])
def test_aggregate_fill_requires_matching_declared_sensitivity(ctx, role, method, aggregate, flagged):
    step = AnalysisStep(step_id="fit", intent="Fit a model", planned_analysis_role=role, method=method)
    args = dict(_code(ctx, f"x.fillna(x.{aggregate}())"), step=step.model_dump(mode="json"))
    result = dispatch("pe_validators_single_imputation", args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert [item["code"] for item in result["data"]["findings"]] == (
        ["single_imputation_aggregate_fill"] if flagged else []
    )


@pytest.mark.parametrize("count,expected", [("<10", ["event_timing_indeterminate"]), (0, []), ("<invalid", [])])
def test_draft_event_timing_suppression(ctx, count, expected):
    args = {"summary": {"observation_semantics_audit": {"marker": {"event_time_before_origin_n": count}}}}
    response = dispatch("pe_validators_event_semantics", args, ctx)
    assert (response["status"], response["guard"]) == ("ok", "passed")
    assert [(item["code"], item["severity"]) for item in response["data"]["findings"]] == [
        (code, "warning") for code in expected
    ]
    assert response["data"]["review_status"] == "pass"


@pytest.mark.parametrize(("field", "code"), [
    ("before_origin_n", "event_time_before_origin_reported"),
    ("contradictory_event_absent_with_time_n", "event_absent_with_time"),
    ("invalid_pair_n", "event_receipt_contradictory"),
], ids=["before-origin", "absent-with-time", "positive-only"])
def test_event_receipt(ctx, field, code):
    binary = field == "invalid_pair_n"
    receipt = (
        {"observation_semantics": "binary_event_presence", "event_present_n": 30, "event_absent_n": 70}
        if binary else {"observation_semantics": "conditional_event_time", "eligible_event_n": 30,
                        "not_applicable_event_absent_n": 70, "observed_event_time_n": 20, "missing_event_time_n": 10}
    )

    def summary(bad):
        return {"observation_semantics_audit": {"synthetic_marker": {
            **receipt, "n_total": 100, field: int(bad),
            **({"absence_semantics": "absent_row_is_unmeasured"} if bad else {}),
        }}}

    findings = _note(ctx, "event_semantics", code, lambda: {"summary": summary(True)}, lambda: {"summary": summary(False)})
    assert "synthetic_marker" not in str(findings)
    for bad in (False, True):
        direct = decide_step_scientific_review(step_summary=summary(bad), deterministic_findings=(), evidence_present=True)
        assert any(code in concern for concern in direct.concerns) is bad


def test_physiologic_zero(ctx):
    def context(bad):
        return _context({"name": "marker", "source_concept": "marker"},
                        cohort={"provenance": {"registered_exact_zero_counts": {"marker": "suppressed"} if bad else {}}})

    _note(ctx, "physiologic_zeros", "registered_physiologic_exact_zero",
          lambda: {"context": context(True).model_dump(mode="json")},
          lambda: {"context": context(False).model_dump(mode="json")})
    assert manuscript_quality._physiologic_zero_open_items(context(True))
    assert not manuscript_quality._physiologic_zero_open_items(context(False))


def test_target_trial(ctx):
    spec = TargetTrialSpec.model_validate({
        "treatment": {"quote": "Vasoactive support", "source": "question", "concepts": ["vaso_ind", "other_vaso"], "treatment_class": "vasoactive"},
        "strategies": {"quote": "Start or defer", "source": "question", "initiate_label": "Early start", "defer_label": "Defer"},
        "time_zero": {"quote": "Six hours", "source": "question", "hours_after_icu_admission": 6},
        "grace_period": {"quote": "One day", "source": "question", "hours": 24},
        "outcome": {"quote": "Death by day 28", "source": "question", "endpoint": "mort_28d"},
        "indication": {"quote": "Shock", "source": "question", "criterion_ids": ["c1"]},
        "confounders": [{"name": "age", "source": "question", "clinical_rationale": "Age informs treatment and risk."}],
    })
    population = PopulationSpec.model_validate({"criteria": [{
        "id": "c1", "quote": "Shock", "kind": "condition_present", "source": "question",
        "role": "include", "concepts_all_of": ["shock"], "window": {"start_hours": 0, "end_hours": 6},
    }]})
    binary = {"dtype": "int64", "observed_domain": {"n_unique": 2, "is_binary": True, "levels": [0, 1]}}
    characteristics = [
        {"name": "stay_id", "role": "id"},
        {"name": "age", "role": "demographic", "unit": "years"},
        {"name": "los_icu", "role": "outcome", "unit": "days"},
        {"name": "death", "role": "outcome", **binary},
        {"name": "mort_28d", "role": "outcome", **binary},
        {"name": "followup_days_28d", "role": "outcome", "unit": "days"},
        {"name": "death_time", "observation_semantics": {"kind": "conditional_event_time", "event_status_column": "death",
         "representative_column": "death_time", "time_origin": "icu_admission", "time_unit": "h"}},
        {"name": "shock", "analysis_window": "icu_admission[0,6]h", **binary},
        *({"name": f"{concept}_onset_time", "analysis_window": "icu_admission[0,30]h"} for concept in spec.treatment.concepts),
    ]

    def context(bad):
        return _context(*characteristics, cohort={"database": "unknown" if bad else "miiv", "id_columns": ["stay_id"],
                        "n_patients": 100, "outcome_columns": ["mort_28d"]}, target_outcome="mort_28d")

    def args(bad):
        return {"context": context(bad).model_dump(mode="json"), "trial": spec.model_dump(mode="json"),
                "population": population.model_dump(mode="json")}

    _note(ctx, "target_trial", "target_trial_binding_incomplete", lambda: args(True), lambda: args(False))
    for bad in (False, True):
        current = context(bad)
        compiled = population_compile.compile_population(population, current, time_zero_hours=6)
        assert target_trial_compile.compile_target_trial(spec, current, population=compiled).approvable is not bad


def test_robustness_independence(ctx):
    context = _context({"name": "endpoint"}, {"name": "related_endpoint"}, target_outcome="endpoint")

    def spec(bad):
        return RobustnessSpec("variant", "outcome", "Change endpoint",
                              outcome_override={"column": "endpoint" if bad else "related_endpoint"})

    def args(bad):
        return {"context": context.model_dump(mode="json"), "variants": [spec(bad).to_dict()]}

    _note(ctx, "robustness_independence", "robustness_variant_repeats_primary", lambda: args(True), lambda: args(False))
    assert not robustness_independence.robustness_spec_is_independent(spec(True), context=context)
    assert robustness_independence.robustness_spec_is_independent(spec(False), context=context)


def _manuscript(ctx, text, **args):
    _write(ctx, "manuscript/manuscript.md", text)
    return args


def test_method_definitions(ctx):
    context = _context({"name": "signal_rise", "description": "Signal rise was defined as at least 4 mmol/L within 12 hours."},
                       primary_exposure="signal_rise")
    good = "## Methods\n\nSignal rise was defined as at least 4 mmol/L within 12 hours.\n"
    bad = good.replace("4 mmol/L", "7 mmol/L").replace("12 hours", "24 hours")
    _note(ctx, "method_definitions", "recorded_definition_mismatch",
          lambda: _manuscript(ctx, bad, context=context.model_dump(mode="json")),
          lambda: _manuscript(ctx, good, context=context.model_dump(mode="json")))
    assert manuscript_labels.audit_recorded_definitions(bad, context)
    assert not manuscript_labels.audit_recorded_definitions(good, context)


def test_calibration_direction(ctx):
    _write(ctx, "results/result_tables.json", {
        "question": "Evaluate predictions", "database": "miiv", "cohort_flow": [], "definitions": [],
        "estimates": [{"id": "cal", "label": "Calibration slope", "measure": "calibration_slope", "estimate": 0.8, "method": "logistic"}],
    })
    good = "## Results\n\nThe calibration slope was below ideal.\n"
    bad = good.replace("below", "above")
    _note(ctx, "calibration_direction", "calibration_direction_mismatch",
          lambda: _manuscript(ctx, bad), lambda: _manuscript(ctx, good))
    metric = manuscript_claims.PredictionMetricId.CALIBRATION_SLOPE
    assert manuscript_claims.calibration_direction(metric, 0.8) == manuscript_claims.MetricDirection.BELOW


def test_sensitivity_counts(ctx):
    panel = {"rows": [
        {"spec_id": "primary", "axis": "primary", "converged": True, "point_estimate": 1.1},
        {"spec_id": "variant", "axis": "outcome", "converged": True, "point_estimate": 1.2},
        {"spec_id": "duplicate", "axis": "cohort", "converged": True, "point_estimate": 1.1, "independent_variant": False},
        {"spec_id": "unestimated", "axis": "cohort", "converged": False},
    ]}
    good = "We performed one independent sensitivity analysis."
    bad = "We performed two independent sensitivity analyses."
    _note(ctx, "sensitivity_counts", "sensitivity_count_mismatch",
          lambda: _manuscript(ctx, f"## Results\n\n{bad}", panel=panel),
          lambda: _manuscript(ctx, f"## Results\n\n{good}", panel=panel))
    parsed = RobustnessPanel.from_dict(panel)
    candidates = robustness_consistency.independent_panel_rows(parsed)
    assert candidates is not None and len(candidates) == 2 and parsed.n_variants == 1
    assert robustness_consistency.sensitivity_sentence_counts(bad)[0].value != parsed.n_variants


def test_reader_labels(ctx):
    labels = {"signal_rise": "Signal rise"}
    bad = "## Results\n\nThe signal_rise was recorded.\n"
    good = bad.replace("signal_rise", "signal rise")
    _note(ctx, "reader_labels", "reader_display_label_issue",
          lambda: _manuscript(ctx, bad, labels=labels), lambda: _manuscript(ctx, good, labels=labels))
    assert manuscript_labels.audit_reader_display_labels(bad, labels)
    assert not manuscript_labels.audit_reader_display_labels(good, labels)


def test_manuscript_completeness(ctx):
    content = "The study used a predefined comparison with documented eligibility and reviewed source definitions. " * 2
    abstract = (
        "**Background:** Clinical measurements inform the question about comparative outcomes.\n\n"
        "**Methods:** Participants entered through a prespecified cohort screening rule.\n\n"
        "**Results:** The observed measurements characterized the enrolled population across both comparison groups.\n\n"
        "**Conclusions:** Further work should evaluate the observed associations in other settings."
    )
    good = "\n\n".join([f"## Abstract\n\n{abstract}", *(
        f"## {section}\n\n{content}" for section in ("Methods", "Results", "Discussion", "Conclusion")
    )])
    bad = good.replace("**Conclusions:**", "**Summary:**")
    _note(ctx, "manuscript_completeness", "manuscript_section_incomplete",
          lambda: _manuscript(ctx, bad), lambda: _manuscript(ctx, good))
    for text, expected in ((bad, True), (good, False)):
        report = manuscript_quality.audit_manuscript_quality(text, require_section_completeness=True)
        assert any(item.code == "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY" for item in report.findings) is expected


def test_manuscript_literature(ctx):
    from easyicu.research_agent.literature import LiteratureBundle
    from easyicu.research_agent.reporting import manuscript_literature

    good = "## Introduction\nEvidence [@study].\n## Methods\nEvidence [@study].\n## Discussion\nEvidence [@study]."
    bad = good.replace("[@study]", "[@unknown]", 1)

    def bundle(bad):
        return LiteratureBundle.model_validate({
            "research_question": "Study reported associations",
            "citations": [{"key": "study", "title": "An independent study", "year": "unknown" if bad else "2020",
                           "venue": "Synthetic Journal"}],
            "screening_decisions": [{"citation_key": "study", "source": "fixture", "disposition": "include",
                                     "evidence_role": "related_context", "rationale": "Relevant context"}],
        })

    findings = _note(ctx, "literature_completeness", "unknown_literature_citation",
                     lambda: _manuscript(ctx, bad, literature=bundle(True).model_dump(mode="json")),
                     lambda: _manuscript(ctx, good, literature=bundle(False).model_dump(mode="json")))
    assert {item["code"] for item in findings} == {"incomplete_literature_reference", "unknown_literature_citation"}
    assert manuscript_literature.audit_manuscript_literature(bad, bundle(True)).unknown_keys
    assert manuscript_literature.verify_literature_reference_completeness(bundle(True))
    assert not manuscript_literature.audit_manuscript_literature(good, bundle(False)).unknown_keys
    assert not manuscript_literature.verify_literature_reference_completeness(bundle(False))


def test_reporting_checklist(ctx):
    from easyicu.research_agent.reporting import reporting_checklist
    from easyicu.research_agent.schema import EvidenceRecord

    good = "# Retrospective cohort study\n\n## Abstract\n\nWe conducted a retrospective cohort study."
    bad = "# Observations\n\n## Abstract\n\nWe compared several measurements."
    records = [EvidenceRecord(evidence_id="manuscript_scaffold_bound", relative_path="manuscript/manuscript.md",
                              kind="log", description="Bound draft", sha256="a" * 64)]
    args = {"items": ["strobe/1a"], "evidence_records": [row.model_dump(mode="json") for row in records]}
    _note(ctx, "reporting_checklist", "reporting_checklist_item_open",
          lambda: _manuscript(ctx, bad, **args), lambda: _manuscript(ctx, good, **args))
    for text, addressed in ((bad, False), (good, True)):
        report = reporting_checklist.build_strobe_checklist(evidence_records=records, bound_manuscript=text)
        assert (report.items[0].status == "addressed") is addressed


@pytest.mark.parametrize("item,selector,alias,prose", [
    ("tripod_ai/1", {"task_kind": "prediction"}, "manuscript_scaffold_bound", "We developed a prediction model."),
    ("record/1.1", {"database": "miiv"}, "manuscript_scaffold_bound", "We used a registry database."),
    ("target/T2", {"task_kind": "target_trial"}, "target_trial_protocol", "We determined trial eligibility using a prespecified protocol."),
    ("internal_phenotype/P1", {"task_kind": "subphenotype_clustering"}, "analysis_plan", "The cluster profiles were hypothesis-generating."),
])
def test_checklist_extensions(ctx, item, selector, alias, prose):
    record = dict(evidence_id=alias, relative_path="evidence/design.json",
                  kind="log", description="Recorded design", sha256="a" * 64)
    text = f"## Abstract\n\n{prose}"
    findings = _note(ctx, "reporting_checklist", "reporting_checklist_item_open",
                     lambda: _manuscript(ctx, text, items=[item], **selector),
                     lambda: _manuscript(ctx, text, items=[item], evidence_records=[record], **selector))
    assert {row["location"] for row in findings} == {f"manuscript/manuscript.md#{item}"}


@pytest.mark.parametrize(("column", "unsafe"), [
    ("n", 3), ("group", "2025-04-12T14:55:03"), ("stay_id", "sample"),
], ids=["small-cell", "timestamp", "identifier"])
def test_figure_privacy(ctx, column, unsafe):
    from easyicu.research_agent.gates.figure_privacy import _ValueScanner, _column_findings

    def table(name, cell):
        return {"id": "plot", "title": "Group summary", "columns": [name], "rows": [[cell]]}

    _note(ctx, "figure_privacy", "figure_privacy_issue",
          lambda: {"source": table(column, unsafe)}, lambda: {"source": table("n", 40)})
    for name, cell, expected in ((column, unsafe, True), ("n", 40, False)):
        scanner = _ValueScanner()
        scanner.add(name, cell)
        assert bool(_column_findings([name]) or scanner.reasons()) is expected


def test_figure_reconciliation(ctx):
    import pandas as pd

    from easyicu.research_agent.audits.figures import FigureSourceDataValidator

    def table(value):
        return {"id": "plot", "title": "Group summary", "columns": ["term", "estimate"], "rows": [["Marker", value]]}

    _write(ctx, "results/result_tables.json", {
        "question": "Compare groups", "database": "miiv", "cohort_flow": [], "definitions": [],
        "estimates": [], "tables": [table(5.0)],
    })
    _note(ctx, "figure_reconciliation", "figure_source_mismatch",
          lambda: {"source": table(7.0), "upstream_table": "plot"},
          lambda: {"source": table(5.0), "upstream_table": "plot"})
    upstream = _write(ctx, "results/group_summary.csv", "term,estimate\nMarker,5.0\n")
    for value, matches in ((7.0, False), (5.0, True)):
        result = FigureSourceDataValidator._compare_source_to_upstream(
            source_df=pd.DataFrame(table(value)["rows"], columns=table(value)["columns"]),
            source_path=ctx.workspace / "figures/plot.csv", upstream_path=upstream,
        )
        assert result["ok"] is matches


def test_figure_boundaries(ctx):
    from easyicu.research_agent.reporting.figure_claim_boundaries import build_figure_claim_boundary_audit

    def report(bad):
        _write(ctx, "publication_figures/plot.figure_contract.json", {
            "figure_id": "plot", "core_claim": "Observed difference",
            "panels": [{"panel_id": "plot_panel", "claim": "" if bad else "Compare observed groups"}],
        })
        return build_figure_claim_boundary_audit(plan=None, run_dir=ctx.workspace)

    _note(ctx, "figure_boundaries", "figure_claim_boundary_incomplete",
          lambda: {"audit": report(True).model_dump(mode="json")},
          lambda: {"audit": report(False).model_dump(mode="json")})
    assert report(True).status == "incomplete"
    assert report(False).status == "legacy_analysis_only"


def test_figure_visual_layout(ctx):
    from easyicu.research_agent.gates.visual_qa import audit_svg_text_layout

    bad = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"><text x="195" y="40">Long axis label</text></svg>'
    good = bad.replace('x="195"', 'x="30"')

    def params(svg):
        _write(ctx, "figures/chart.svg", svg)
        return {"figure_path": "figures/chart.svg"}

    _note(ctx, "visual_qa", "figure_svg_layout_issue", lambda: params(bad), lambda: params(good))
    assert audit_svg_text_layout(_write(ctx, "figures/chart.svg", bad))
    assert not audit_svg_text_layout(_write(ctx, "figures/chart.svg", good))


def test_question_requirements(ctx):
    from easyicu.research_agent.planning.question_requirements import (
        QUESTION_REQUIREMENTS_SCHEMA_VERSION, judge_recorded_requirements,
    )
    from easyicu.research_agent.schema import AnalysisPlan

    question = "Provide result tables"
    record = {
        "schema_version": QUESTION_REQUIREMENTS_SCHEMA_VERSION, "route": "family_template",
        "question": question, "named_concepts": [], "denoted_columns": {}, "sealed": [], "judged": [],
        "coverage": {"context_sha256": "b" * 64},
        "stated": [{"id": "r1", "kind": "delivery", "quote": question, "coverage": "plan",
                    "deliverable_kinds": ["result_tables"]}],
    }

    def plan(bad):
        return AnalysisPlan(research_question=question, steps=[] if bad else [
            AnalysisStep(step_id="summarize", intent="Produce the analysis table", expected_outputs=["table:estimates"]),
        ])

    _note(ctx, "question_requirements", "question_requirement_unanswered",
          lambda: {"record": record, "plan": plan(True).model_dump(mode="json")},
          lambda: {"record": record, "plan": plan(False).model_dump(mode="json")})
    for bad in (True, False):
        assert bool(judge_recorded_requirements(record, plan=plan(bad)).omissions(())) is bad


def test_typed_requirement(ctx):
    from easyicu.research_agent.planning.requirement_typing import contract, matcher

    authority = contract.FactAuthority(plan_sha256="a" * 64, context_sha256=None, dictionary_version="synthetic")
    dictionary = contract.DictionarySnapshot(version="synthetic", concept_ids={"marker"},
                                              anchor_ids={"origin"}, population_ids=set())
    key = contract.RequirementKey(
        bindings=(contract.Binding(concept_id="marker", role="exposure"),
                  contract.Binding(concept_id="origin", role="time_anchor")),
        time=contract.Point(anchor="origin", unit="h", offset=4), facet=contract.TimeZero(),
    )
    provenance = contract.Provenance(source_field="plan.time_zero", authority=authority)
    fact = contract.HostFact(key=key, provenance=provenance)

    def args(bad):
        return {"requirement": key.model_dump(mode="json"), "authority": authority.model_dump(mode="json"),
                "dictionary": dictionary.model_dump(mode="json"), "facts": [] if bad else [fact.model_dump(mode="json")]}

    _note(ctx, "typed_requirement", "typed_requirement_not_covered", lambda: args(True), lambda: args(False))
    assert matcher.match(key, authority=authority, dictionary=dictionary, facts=()).state == "not_covered"
    assert matcher.match(key, authority=authority, dictionary=dictionary, facts=(fact,)).state == "covered"


def test_requested_deliverables(ctx):
    from easyicu.research_agent.contracts.product_files import DeliveryRequest, delivery_requests

    question = "Provide the manuscript PDF, but do not provide the references."
    args = {"question": question}
    findings = _note(ctx, "requested_deliverables", "requested_deliverable_missing",
                     lambda: {**args, "present": ["references"]}, lambda: {**args, "present": ["manuscript_pdf"]})
    assert {item["code"] for item in findings} == {"requested_deliverable_missing", "excluded_deliverable_present"}
    assert delivery_requests(question)["manuscript_pdf"] is DeliveryRequest.REQUESTED
    assert delivery_requests(question)["references"] is DeliveryRequest.NOT_REQUESTED


def test_replication_claims(ctx):
    from easyicu.research_agent.audits.publication import PublicationClaimAuditor
    from easyicu.research_agent.schema import ReplicationDeviationReport

    report = ReplicationDeviationReport()
    good = "## Methods\n\nThis replication used the EasyICU cohort."
    bad = "## Methods\n\nThis study used the EasyICU cohort."
    args = {"deviations": report.model_dump(mode="json")}
    _note(ctx, "replication_claims", "replication_disclosure_issue",
          lambda: _manuscript(ctx, bad, **args), lambda: _manuscript(ctx, good, **args))
    assert PublicationClaimAuditor().audit(manuscript_text=bad, deviation_report=report)
    assert not PublicationClaimAuditor().audit(manuscript_text=good, deviation_report=report)


def test_original_figure_attribution(ctx):
    text = "## Results\n\nThis EasyICU replication compared profiles.\n\nFigure A shows what the original paper {}."
    findings = _note(ctx, "replication_claims", "replication_disclosure_issue",
                     lambda: _manuscript(ctx, text.format("measured"), deviations={}),
                     lambda: _manuscript(ctx, text.format("reported"), deviations={}))
    assert [item["severity"] for item in findings] == ["warning"]


def test_dictionary_drift(ctx):
    from easyicu.research_agent.concept_dict_audit import compute_concept_dict_fingerprint, verify_recorded_dict_match

    fingerprint = compute_concept_dict_fingerprint().to_dict()
    good = {"concept_dict_fingerprint": fingerprint}
    bad = {"concept_dict_fingerprint": {**fingerprint, "concept_dict_sha": "0" * 64}}
    _note(ctx, "dictionary_drift", "concept_dictionary_drift",
          lambda: {"manifest": bad}, lambda: {"manifest": good})
    assert verify_recorded_dict_match(bad, mode="soft")
    assert not verify_recorded_dict_match(good, mode="soft")


def test_interval_display_label(ctx):
    bad = _INTERVAL.replace("profile_normal", "profile-likelihood")
    _note(ctx, "interval_method", "confidence_interval_method_mislabeled",
          lambda: _code(ctx, bad), lambda: _code(ctx, bad.replace("profile-likelihood", "Wald")))
    assert interval_method.confidence_interval_method_findings(ast.parse(_INTERVAL))


def test_bound_calibration_direction(ctx):
    from dataclasses import asdict

    from easyicu.research_agent.authority.numeric_claim_identity import NumericClaim

    claim = NumericClaim(value="0.8", canonical=0.8, evidence_id="calibration", step_id="validation",
                         source_field="calibration_slope")
    path = "evidence/calibration.csv"
    good = f"## Results\n\nThe calibration slope was below ideal [calibration]({path}).\n"
    bad = good.replace("below", "above")
    args = {"claims": [asdict(claim)], "evidence_by_path": {path: claim.evidence_id}}
    _note(ctx, "calibration_direction", "calibration_direction_mismatch",
          lambda: _manuscript(ctx, bad, **args), lambda: _manuscript(ctx, good, **args))
    assert manuscript_claims.audit_calibration_directions(bad, [claim], evidence_by_path=args["evidence_by_path"])
    assert not manuscript_claims.audit_calibration_directions(good, [claim], evidence_by_path=args["evidence_by_path"])


def test_reader_display_labels(ctx):
    from types import SimpleNamespace

    labels = {"signal_rise": "Signal rise"}
    text = "## Results\n\nThe groups differed."
    bad, good = "signal_rise", "Signal rise"

    def params(label):
        _write(ctx, "results/result_tables.json", {
            "question": "Compare the observed groups", "database": "miiv", "cohort_flow": [],
            "definitions": [], "estimates": [],
            "tables": [{"id": "summary", "title": "Summary", "columns": [label], "rows": [["One group"]]}],
        })
        return _manuscript(ctx, text, labels=labels, figure_captions=[f"Distribution of {label}"])

    findings = _note(ctx, "reader_labels", "reader_display_label_issue", lambda: params(bad), lambda: params(good))
    assert {item["location"] for item in findings} == {"results/result_tables.json", "figures/"}
    for label, expected in ((bad, True), (good, False)):
        table = SimpleNamespace(caption="Summary", columns=[label], rows=[["One group"]], notes=())
        owner = manuscript_labels.audit_reader_display_labels(
            text, labels, tables=[table], figure_captions=[f"Distribution of {label}"],
        )
        assert bool(owner) is expected


def test_reader_language_and_undefined_category(ctx):
    context = _context({"name": "grade", "observed_domain": {"levels": [0, 1]}})
    args = {"language": "en", "context": context.model_dump(mode="json")}
    text = "## Results\n\nWe compared the observed groups."
    for caption in ("分组", "Grade 1"):
        findings = _note(ctx, "reader_labels", "reader_display_label_issue",
                         lambda: _manuscript(ctx, text, figure_captions=[caption], **args),
                         lambda: _manuscript(ctx, text, figure_captions=["High grade"], labels={"grade=1": "High grade"}, **args))
        assert [item["location"] for item in findings] == ["figures/"]


def test_manuscript_internal_phrase_and_empty_adjustment(ctx):
    text = ("## Methods\n\nThe model was adjusted for none. "
            "We compared the prespecified groups.\n\n## Results\n\n"
            "After adjustment for age and sex, the contrast was similar.")
    bad = text.replace("prespecified groups", "locked specification grid")
    _note(ctx, "reader_labels", "reader_display_label_issue",
          lambda: _manuscript(ctx, bad), lambda: _manuscript(ctx, text))
    report = manuscript_quality.audit_manuscript_quality(bad)
    assert "MANUSCRIPT_INTERNAL_TERM_EXPOSED" in {item.code for item in report.findings}
    assert report.adjustment_sets == {"Results": ("age", "sex")}


def test_figure_svg_numeric_annotations(ctx):
    from easyicu.research_agent.gates.visual_qa import _audit_svg_numeric_consistency

    good = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"><text x="30" y="40">Fit: 0.8</text></svg>'
    bad = good.replace("0.8", "0.7")
    expected = {"fit": 0.8}

    def params(svg):
        _write(ctx, "figures/chart.svg", svg)
        return {"figure_path": "figures/chart.svg", "expected_numeric": expected}

    _note(ctx, "visual_qa", "figure_svg_value_missing", lambda: params(bad), lambda: params(good))
    for text, mismatch in ((bad, True), (good, False)):
        svg = _write(ctx, "figures/chart.svg", text)
        assert bool(_audit_svg_numeric_consistency(svg, validator="test", expected_numeric=expected)) is mismatch


@pytest.mark.parametrize("version", ["2", "3"], ids=["archived-context", "current-context"])
def test_versioned_research_context(ctx, version):
    from easyicu.research_agent.cohort import materializer as cohort_materializer
    from easyicu.research_agent.research_context.builder import build_research_context
    from easyicu.research_agent.research_context.typed import parse_research_context
    from tests.support.typed_export import typed_export

    source = typed_export(ctx.workspace / "export")
    paths = cohort_materializer.materialize_to_parquet(
        ctx.workspace / "materialized", data_path=source, database="miiv",
        static_concepts=("age",), feature_concepts=("lact",), outcome_concepts=("death",),
    )
    context = build_research_context(
        research_question="Which recorded measurements require a coding review?",
        cohort=paths["parquet"], cohort_name="synthetic", database="miiv", id_columns=("stay_id",),
        outcome_columns=("death",), target_outcome="death",
    )

    def payload(bad):
        data = context.model_dump(mode="json")
        data["schema_version"] = f"easyicu.research_context/{version}"
        if version == "2":
            for variable in data["variables"]:
                if variable.get("analysis_window_role") == "outer_observation_window":
                    variable["analysis_window_role"] = None
        data["cohort"]["provenance"]["registered_exact_zero_counts"] = {"lact_max": "suppressed"} if bad else {}
        return data

    _note(ctx, "physiologic_zeros", "registered_physiologic_exact_zero",
          lambda: {"context": payload(True)}, lambda: {"context": payload(False)})
    assert manuscript_quality._physiologic_zero_open_items(parse_research_context(payload(True)))
    assert not manuscript_quality._physiologic_zero_open_items(parse_research_context(payload(False)))


@pytest.mark.parametrize("adapter", sorted(validators_w2b._RECORD_ADAPTERS))
def test_manual_adapter_schema_hints(ctx, adapter):
    tool = f"pe_validators_{adapter}"
    args = {"from_records": False}
    spec = next(spec for spec in validators_w2b.TOOLS if spec.name == tool)
    if adapter == "calibration_direction":
        empty = dispatch(tool, args, ctx)
        assert empty["status"] == "ok" and empty["data"]["not_applicable"] == "no_manuscript"
        args["claims"] = "SaffronDiagnosticError"
        required = {"claims"}
    else:
        legacy_schema = spec.params.__base__.model_json_schema()
        required = set(legacy_schema["required"])
    result = dispatch(tool, args, ctx)
    assert (result["status"], result["error_code"], result["guard"]) == (
        "error", "pe_invalid_arguments", "passed"
    )
    fields = result["data"]["invalid_fields"]
    paths = {field.split(":")[0] for field in fields}
    assert paths == ({"script_path"} if "script_path" in required else required)
    assert all("Expected " in field for field in fields)
    assert "SaffronDiagnosticError" not in json.dumps(result)


def test_record_adapter_validation_keeps_internal_details_private(ctx, monkeypatch):
    class PrivateRecord:
        def __repr__(self):
            return "SaffronDiagnosticError"

    # Fault-inject at the artifact loader. The real adapter still validates its inputs.
    monkeypatch.setattr(validators_w2b, "_record_inputs", lambda *_: {"context": PrivateRecord()})
    result = dispatch("pe_validators_event_semantics", {"from_records": True}, ctx)
    assert (result["status"], result["error_code"], result["guard"]) == (
        "error", "pe_invalid_arguments", "passed"
    )
    assert result["data"] == {"error_class": "ValidationError"}
