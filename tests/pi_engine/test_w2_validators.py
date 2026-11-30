"""Synthetic acceptance tests for advisory W2 tools via guarded dispatch."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from easyicu.pi_engine import registry
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext, ToolResult
from easyicu.pi_engine.registry import all_tools, catalog, dispatch

RESULTS = "results/result_tables.json"
MANUSCRIPT = "manuscript/manuscript.md"
EXPOSURE = "custom:signal"
OUTCOME = "custom:endpoint"
COVARIATE = "custom:adjuster"


@pytest.fixture
def review(tmp_path):
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {"database": "miiv"},
                      EngineConfig(engine="pi"), tmp_path / "guard_log.jsonl")

    def run(tool, args=None, *, patch=None, estimate=None, manuscript=None, malformed=False, severity=None):
        document = {
            "question": "Compare the synthetic groups.",
            "database": "miiv",
            "definitions": [{"role": role, "key": key} for role, key in (
                ("exposure", EXPOSURE), ("outcome", OUTCOME), ("covariate", COVARIATE)
            )],
            "cohort_flow": [{"step": "Source", "n": 220}, {"step": "Analysis", "n": 200, "excluded": 20}],
            "estimates": [{"id": "primary", "label": "signal", "measure": "OR",
                           "method": "logistic", "estimate": 1.2, "ci_low": 1.1, "ci_high": 1.3,
                           "n": 200, "events": 60, **(estimate or {})}],
            **(patch or {}),
        }
        results_path = tmp_path / RESULTS
        results_path.parent.mkdir(exist_ok=True)
        results_path.write_text("{" if malformed else ResultsDocument.model_validate(document).model_dump_json(),
                                encoding="utf-8")
        if manuscript is not None:
            manuscript_path = tmp_path / MANUSCRIPT
            manuscript_path.parent.mkdir(exist_ok=True)
            manuscript_path.write_text(manuscript, encoding="utf-8")
        result = dispatch(f"pe_validators_{tool}", args or {}, ctx)
        assert (result["status"], result["guard"]) == ("ok", "passed")
        findings = result["data"]["findings"]
        assert all(item["location"] and item["fix_hint"] for item in findings)
        return {item["code"] for item in findings if severity is None or item["severity"] == severity}

    return run


def window(start, end, origin="entry"):
    return {"start_hours": start, "end_hours": end, "origin": origin}


def timing(*, exposure=None, outcome=None, eligibility=(), adjusters=(), **kwargs):
    return {
        "time_zero": "entry",
        "windows": {EXPOSURE: exposure or window(-4, 0), OUTCOME: outcome or window(0, 24)},
        "eligibility": list(eligibility),
        "covariates": list(adjusters),
        **kwargs,
    }


@pytest.mark.parametrize(("code", "bad", "good"), [
    ("post_time_zero_exposure", timing(exposure=window(0, 4)), timing()),
    ("post_time_zero_eligibility", timing(eligibility=[{"available_at_hours": 4}]),
     timing(eligibility=[{"available_at_hours": 0}])),
    ("outcome_based_eligibility", timing(eligibility=[{"key": OUTCOME, "available_at_hours": 0}]), timing()),
    ("time_anchor_mismatch", timing(exposure=window(-4, 0, "another origin")), timing()),
    ("invalid_time_window", timing(exposure=window(0, -4)), timing()),
    ("prediction_risk_set_precedes_entry", timing(prediction="static", earliest_followup_end_hours=-2),
     timing(prediction="static", earliest_followup_end_hours=0)),
], ids=lambda value: value if isinstance(value, str) else None)
def test_timing(review, code, bad, good):
    assert code in review("timing", bad)
    assert code not in review("timing", good)


def test_explicit_time_varying_exposure(review):
    args = timing(exposure=window(0, 4), exposure_assignment="time_varying")
    args["windows"].update({
        "time_anchor:operational_definition": window(0, 4),
        "time_anchor:observation_window": window(0, 4),
    })
    assert review("timing", args) == set()


def covariate(key=COVARIATE, role="baseline", measurement=None):
    return {"key": key, "role": role, "window": measurement or window(-2, 0)}


@pytest.mark.parametrize(("code", "bad"), [
    ("outcome_feature_leakage", timing(adjusters=[covariate(key=OUTCOME)])),
    ("outcome_concept_leakage", timing(adjusters=[covariate(role="outcome")])),
    ("outcome_window_leakage", timing(adjusters=[covariate(measurement=window(-2, 4))])),
    ("mediator_adjustment", timing(adjusters=[covariate(role="mediator")])),
    ("collider_adjustment", timing(adjusters=[covariate(role="collider")])),
    ("exposure_component_adjustment", timing(adjusters=[covariate()], exposure_components=[COVARIATE])),
    ("post_prediction_time_feature", timing(outcome=window(4, 24), prediction="static",
                                            adjusters=[covariate(measurement=window(0, 4))])),
], ids=lambda value: value if isinstance(value, str) else None)
def test_adjustment(review, code, bad):
    assert code in review("adjustment", bad)
    assert code not in review("adjustment", timing(adjusters=[covariate()]))


@pytest.mark.parametrize(("code", "bad", "args"), [
    ("events_exceed_n", {"events": 210}, {}),
    ("negative_result_count", {"events": -20}, {}),
    ("invalid_confidence_interval", {"ci_low": 1.3, "ci_high": 1.1}, {}),
    ("invalid_confidence_interval", {"ci_low": 1.2, "ci_high": 1.2}, {}),
    ("estimate_outside_interval", {"estimate": 1.4}, {}),
    ("low_events_per_variable", {"events": 20}, {"parameter_count": 4}),
    ("nonpositive_ratio", {"estimate": 0.0}, {}),
    ("invalid_proportion", {"measure": "proportion", "estimate": 12}, {}),
    ("invalid_percentage", {"measure": "percentage", "estimate": 120}, {}),
    ("invalid_p_value", {"p_value": 1.2}, {}),
], ids=lambda value: value if isinstance(value, str) else None)
def test_plausibility(review, code, bad, args):
    assert code in review("plausibility", args, estimate=bad)
    assert code not in review("plausibility", args)


def test_observed_prevalence_scale(review):
    observed = {"measure": "proportion", "method": "observed prevalence", "estimate": 0.3,
                "ci_low": 0.2, "ci_high": 0.4}
    wrong = observed | {"measure": "percentage", "ci_low": 0.1, "ci_high": 0.5}
    assert "observed_rate_count_mismatch" in review("plausibility", estimate=wrong)
    assert review("plausibility", estimate=observed) == set()


def table_one(*, overall=200, group_n=100):
    return {"id": "table_one", "title": "Table 1. Baseline", "columns": ["group", "n"],
            "rows": [["overall", overall], ["arm_a", 100], ["arm_b", group_n]]}


@pytest.mark.parametrize(("code", "table", "estimate"), [
    ("table_one_analysis_n_mismatch", table_one(overall=170), {}),
    ("table_one_flow_n_mismatch", table_one(), {"n": 220}),
    ("table_one_group_n_mismatch", table_one(group_n=70), {}),
], ids=lambda value: value if isinstance(value, str) else None)
def test_table_one(review, code, table, estimate):
    assert code in review("table_one", patch={"tables": [table]}, estimate=estimate)
    assert review("table_one", patch={"tables": [table_one()]}) == set()


def test_table_one_native_counts_and_declared_scope(review):
    native = {"id": "table_one", "title": "Grouped Table 1", "columns": ["variable", "group", "n"],
              "rows": [["signal", "group_1", 80], ["signal", "group_2", 70]]}
    groups = {"id": "analysis_groups", "title": "Analysis group counts", "columns": ["group", "n"],
              "rows": [["group_1", 110], ["group_2", 110]]}
    args = {"table_flow_step": "Source"}
    assert "table_one_analysis_n_mismatch" in review("table_one", patch={"tables": [native, groups]})
    assert review("table_one", args, patch={"tables": [native, groups]}) == set()


def test_effect_measure(review):
    args = {"requested_measures": ["RR"]}
    assert "requested_effect_measure_missing" in review("effect_measure", args)
    assert "requested_effect_measure_missing" in review(
        "effect_measure", args, estimate={"measure": "RR", "estimate": None}
    )
    assert review("effect_measure", args, estimate={"measure": "risk ratio"}) == set()


def test_effect_measure_binds_primary_contrast(review):
    first = {"id": "primary", "label": "primary contrast", "measure": "OR", "method": "logistic", "estimate": 1.2}
    second = first | {"id": "secondary", "label": "secondary contrast", "measure": "RR"}
    patch = {"estimates": [first, second]}
    args = {"requested_measures": ["RR"]}
    assert "requested_effect_measure_missing" in review("effect_measure", args, patch=patch)
    assert review("effect_measure", args | {"estimate_ids": ["secondary"]}, patch=patch) == set()


def ph_table(*, term="signal", p_value=0.2):
    return {"id": "ph_test", "title": "Proportional hazards diagnostics",
            "columns": ["term", "statistic", "p_value"], "rows": [[term, 1.0, p_value]]}


@pytest.mark.parametrize("tables", [[], [ph_table(term="another term")], [ph_table(p_value=1.2)]])
def test_cox_diagnostics(review, tables):
    cox = {"measure": "HR", "method": "cox_ph_patient_sandwich"}
    assert "cox_ph_check_missing" in review("cox_ph", patch={"tables": tables}, estimate=cox)
    assert review("cox_ph", patch={"tables": [ph_table()]}, estimate=cox) == set()
    assert review("cox_ph") == set()


def test_cox_checks_each_model(review):
    def fit(key, term):
        return {"id": key, "model_id": key, "label": term, "measure": "HR", "method": "landmark_cox",
                "estimate": 1.2, "n": 200}
    fits = {"estimates": [fit("fit_a", "signal"), fit("fit_b", "signal")]}
    assert "cox_ph_check_missing" in review("cox_ph", patch=fits | {"tables": [ph_table()]})
    bound = ph_table()
    bound["columns"].append("model_id")
    bound["rows"] = [bound["rows"][0] + [key] for key in ("fit_a", "fit_b")]
    assert review("cox_ph", patch=fits | {"tables": [bound]}) == set()


def viability_args():
    return {"predictor_coverage": {f"custom:feature_{i}": 0.9 for i in range(5)},
            "exposure_levels": 2, "outcome_levels": 2}


@pytest.mark.parametrize(("code", "args", "estimate"), [
    ("cohort_too_small", viability_args(), {"n": 80, "events": 30}),
    ("minority_outcome_too_small", viability_args(), {"events": 200}),
    ("too_few_observed_predictors", viability_args() | {"predictor_coverage": {"custom:feature": 0.9}}, {}),
    ("primary_contrast_no_variation", viability_args() | {"exposure_levels": 1}, {}),
    ("primary_contrast_no_variation", viability_args() | {"outcome_levels": 1}, {}),
], ids=lambda value: value if isinstance(value, str) else None)
def test_viability(review, code, args, estimate):
    assert code in review("viability", args, estimate=estimate)
    assert review("viability", viability_args()) == set()


def test_bound_source(review):
    assert "results_source_mismatch" in review("source", patch={"database": "eicu"})
    assert review("source", patch={"database": "MIMIC-IV"}) == set()


def test_requested_outcome_definition(review):
    args = {"expected_outcome_key": OUTCOME}
    alternate = [{"role": "outcome", "key": OUTCOME, "variant": "custom:alternate_window"}]
    assert "outcome_definition_mismatch" in review("source", args, patch={"definitions": alternate})
    assert review("source", args) == set()


def test_validity_balance(review):
    fit = {"method": "stabilized_iptw_sandwich", "measure": "risk_ratio"}
    table = {"id": "balance", "title": "IPTW standardized differences (treated minus control)",
             "columns": ["covariate", "smd_before", "smd_after"], "rows": [["signal", 0.4, -0.2]]}
    assert "post_adjustment_imbalance" in review("validity", patch={"tables": [table]}, estimate=fit)
    assert "adjusted_balance_unavailable" in review("validity", estimate=fit)
    table["rows"] = [["signal", 0.4, 0.1]]
    assert review("validity", patch={"tables": [table]}, estimate=fit) == set()
    assert review("validity") == set()


@pytest.mark.parametrize(("code", "split"), [
    ("prediction_subject_overlap", {"unit": "patient", "patient_overlap": True}),
    ("prediction_split_unit", {"unit": "stay"}),
], ids=lambda value: value if isinstance(value, str) else None)
def test_validity_prediction_split(review, code, split):
    assert code in review("validity", {"prediction_split": split})
    assert review("validity", {"prediction_split": {"unit": "patient", "patient_overlap": False}}) == set()


@pytest.mark.parametrize(("code", "operators", "cutoffs", "fallback", "domain_min"), [
    ("exposure_group_rules_overlap", ["<=", ">="], [2, 2], False, 0),
    ("exposure_group_gap", ["<", ">"], [2, 2], False, 0),
    ("exposure_group_unreachable", ["<", ">="], [2, 2], False, 2),
    ("exposure_group_unreachable", ["<", ">="], [2, 2], True, 0),
], ids=lambda value: value if isinstance(value, str) else None)
def test_grouping(review, code, operators, cutoffs, fallback, domain_min):
    base = {"exposure_key": EXPOSURE, "domain_min": domain_min, "domain_max": 10}
    rules = [{"operator": op, "cutoff": cutoff} for op, cutoff in zip(operators, cutoffs, strict=True)]
    assert code in review("exposure_groups", base | {"thresholds": rules, "otherwise": fallback})
    good = [{"operator": "<", "cutoff": 3}, {"operator": ">=", "cutoff": 3}]
    assert review("exposure_groups", base | {"thresholds": good}) == set()


@pytest.mark.parametrize(("point", "tier"), [
    (1.23, "direction_and_magnitude_consistent"), (1.4, "direction_consistent_magnitude_differs"),
    (0.9, "direction_opposite"),
])
def test_robustness_tier(review, point, tier):
    primary = {"id": "primary", "label": "contrast", "measure": "OR", "method": "logistic",
               "estimate": 1.2, "ci_low": 1.1, "ci_high": 1.3}
    variant = primary | {"id": "sensitivity", "estimate": point, "ci_low": 0.8, "ci_high": 1.6}
    patch = {"estimates": [primary, variant]}
    declaration = {"estimate_id": "sensitivity", "tier": tier, "ci_includes_null": True}
    wrong_tier = "direction_opposite" if tier != "direction_opposite" else "direction_and_magnitude_consistent"
    assert "robustness_tier_mismatch" in review("robustness", {"variants": [declaration | {"tier": wrong_tier}]}, patch=patch)
    assert "robustness_null_inclusion_mismatch" in review(
        "robustness", {"variants": [declaration | {"ci_includes_null": False}]}, patch=patch
    )
    assert review("robustness", {"variants": [declaration]}, patch=patch) == set()


def test_unreadable_artifact_returns_feedback(review):
    assert review("plausibility", malformed=True) == {"results_unreadable"}


def test_advisory_fields_pass_the_same_privacy_guard(tmp_path, monkeypatch):
    config = EngineConfig(engine="pi")
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {}, config, tmp_path / "guard_log.jsonl")
    tools = {spec.name: spec for spec in all_tools(config)}
    assert "pe_validators_timing" in tools
    tool = tools["pe_validators_timing"]

    def run(_params, _ctx):
        return ToolResult(status="ok", summary="Advisory feedback.", data={"findings": [{
            "severity": "warning", "code": "synthetic_finding", "message": "subject_id=synthetic",
            "fix_hint": "Review this item.", "location": RESULTS,
        }]})

    monkeypatch.setattr(registry, "all_tools", lambda _config: [replace(tool, run=run)])
    result = dispatch(tool.name, {"time_zero": "entry"}, ctx)
    assert (result["status"], result["guard"], result["data"]) == ("error", "blocked", {})


_CAUSAL_CASES = json.loads((Path(__file__).parent / "paraphrase" / "overclaim.json").read_bytes())


@pytest.mark.parametrize("case", _CAUSAL_CASES, ids=[f"paraphrase-{i}" for i in range(len(_CAUSAL_CASES))])
def test_causal_paraphrases(review, case):
    codes = review("causal_language", {"study_design": "observational"},
                   patch=case["results_json_fragment"], manuscript=case["text"])
    assert ("observational_causal_overclaim" in codes) == (case["expected"] == "finding")


@pytest.mark.parametrize("text", [
    "We cannot infer a causal effect from these data.",
    "A causal conclusion cannot be drawn.",
    "The groups differed in risk, rather than showing a causal effect.",
    "本研究不能证明信号具有因果效应。",
    "这种设计无法确立因果关系。",
])
def test_causal_disclaimers(review, text):
    assert review("causal_language", {"study_design": "observational"}, manuscript=text) == set()


def test_randomized_design_is_clear(review):
    assert review("causal_language", {"study_design": "randomized"},
                  manuscript="The intervention prevented the outcome.") == set()


def test_ablation_hides_tools(tmp_path):
    config = EngineConfig(engine="pi")
    enabled = {item["name"] for item in catalog(config)}
    assert "pe_validators_timing" in enabled
    disabled = EngineConfig(engine="pi", disabled_tool_groups=("validators_w2",))
    remaining = {item["name"] for item in catalog(disabled)}
    assert enabled - remaining == {
        "pe_validators_timing", "pe_validators_adjustment", "pe_validators_plausibility",
        "pe_validators_table_one", "pe_validators_causal_language", "pe_validators_effect_measure",
        "pe_validators_cox_ph", "pe_validators_viability", "pe_validators_source", "pe_validators_validity",
        "pe_validators_exposure_groups", "pe_validators_robustness",
    }
    assert "pe_validators_definitions" in remaining
    assert all(item.group == "validators" for item in all_tools(config) if item.name in enabled - remaining)
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {}, config, tmp_path / "guard_log.jsonl")
    assert dispatch("pe_validators_timing", {}, replace(ctx, config=disabled))["error_code"] == "pe_tool_unavailable"


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"p_value": 2.5, "test_name": "welch_t"}, "p_value"),
        ({"p_value": 0.2, "test_name": "unregistered"}, "test"),
        ({"p_value": None, "test_name": "not_testable_fake"}, "test"),
        ({"count": 20}, "denominator"),
        ({"missing_n": 50}, "denominator"),
        ({"smd": 9.9}, "smd"),
        ({}, None),
        ({"p_value": None, "test_name": "not_reported_data_derived_groups"}, None),
    ],
)
def test_table_one_projection_contract(review, change, expected):
    groups = {"id": "analysis_groups", "title": "Groups", "columns": ["group", "n"],
              "rows": [["group_1", 70], ["group_2", 70], ["group_3", 60]]}
    cell = dict(variable="signal", category="level_1", n=60, missing_n=10, count=60, smd=None)
    rows = [dict(cell, group=f"group_{i}") for i in (1, 2, 3)]
    rows[2].update(n=50, count=50)
    rows[0].update(change)
    if "p_value" in change:
        for row in rows[1:]:
            row.update(p_value=None, test_name="not_reported_data_derived_groups")
    columns = list(rows[0])
    table = {"id": "table_one", "title": "Table 1", "columns": columns,
             "rows": [[row[key] for key in columns] for row in rows]}
    findings = review("table_one", patch={"tables": [table, groups]})
    assert ("table_one_contract" in findings) is (expected is not None)


@pytest.mark.parametrize("smd", [0.0, 9.9, "Infinity"])
def test_two_group_smd_without_receipt(review, smd):
    table = dict(id="table_one", title="Table 1", columns=["variable", "group", "n", "mean", "sd", "smd"],
                 rows=[["score", "group_1", 60, 10, 2, smd], ["score", "group_2", 60, 10, 2, smd]])
    findings = review("table_one", patch={"tables": [table]}, severity="error")
    assert ("table_one_contract" in findings) is (smd != 0.0)


@pytest.mark.parametrize("change", ["inference", "negative", "coverage"])
def test_table_one_variable_contract(review, change):
    columns = ["variable", "group", "n", "missing_n", "count", "p_value", "test_name"]
    rows = [["score", f"group_{i}", 60, 0, 60, 0.1, "welch_t"] for i in (1, 2)]
    if change == "inference":
        rows[1][-1] = "mann_whitney_u"
    elif change == "negative":
        rows[0][2:5] = [120, -20, 130]
        rows.insert(1, [*rows[0][:4], -10, *rows[0][5:]])
    else:
        rows.append(["other", *rows[0][1:]])
    table = dict(id="table_one", title="Table 1", columns=columns, rows=rows)
    assert "table_one_contract" in review("table_one", patch={"tables": [table]}, severity="error")


@pytest.mark.parametrize("groups,test", [(3, "welch_t"), (2, "welch_anova"), (2, "welch_t")])
def test_table_one_arity_and_null_denominator(review, groups, test):
    columns = ["variable", "group", "n", "missing_n", "p_value", "test_name"]
    rows = [["score", f"group_{i + 1}", 120 // groups, 0, 0.04, test] for i in range(groups)]
    tables = [dict(id="table_one", title="Table 1", columns=columns, rows=rows)]
    if groups == 2 and test == "welch_t":
        rows[0][2:4], rows[1][2:4] = [20, None], [100, None]
        tables.append(dict(id="analysis_groups", title="Groups", columns=["group", "n"],
                           rows=[["group_1", 100], ["group_2", 100]]))
    assert "table_one_contract" in review("table_one", patch={"tables": tables})


def test_table_one_categorical_smd_without_receipt(review):
    columns = ["variable", "group", "n", "category", "count", "percentage", "smd"]
    rows = [["sex", f"group_{g}", 60, f"level_{c}", 30, 50.0, 9.9] for g, c in [(1, 1), (1, 2), (2, 1), (2, 2)]]
    table = dict(id="table_one", title="Table 1", columns=columns, rows=rows)
    assert "table_one_contract" in review("table_one", patch={"tables": [table]})
