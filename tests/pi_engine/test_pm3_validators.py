from __future__ import annotations

import dataclasses
import json
from importlib import import_module

import pytest

from easyicu.concept.schema import ConceptDefinition
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext


@pytest.fixture
def delivery(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "manuscript").mkdir()
    return ToolContext("session", "run", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard_log.jsonl")


def _write_results(ctx, **changes):
    data = {
        "question": "How do the example outcomes compare?",
        "database": "miiv_demo",
        "cohort_flow": [
            {"step": "Available", "n": 1240},
            {"step": "Analysed", "n": 1203, "excluded": 37},
        ],
        "definitions": [{"role": "exposure", "key": "fixture_signal"}],
        "estimates": [
            {
                "id": "signal",
                "label": "Signal effect",
                "measure": "HR",
                "estimate": 1.245,
                "ci_low": 1.014,
                "ci_high": 1.998,
                "p_value": 0.00049,
                "n": 1203,
                "events": 42,
                "method": "example",
            },
            {
                "id": "risk",
                "label": "Risk difference",
                "measure": "RD",
                "estimate": -0.0764,
                "method": "example",
                "n": 1203,
            },
        ],
        "tables": [
            {"id": "rates", "title": "Group rates", "columns": ["Group", "Percentage"], "rows": [["All", 12.34]]},
        ],
    }
    document = ResultsDocument.model_validate(data | changes)
    (ctx.workspace / "results/result_tables.json").write_text(document.model_dump_json(), encoding="utf-8")
    return document


def _write_manuscript(ctx, text):
    (ctx.workspace / "manuscript/manuscript.md").write_text(text, encoding="utf-8")


def _run(ctx, name):
    module = import_module("easyicu.pi_engine.validators")
    spec = next(tool for tool in module.TOOLS if tool.name == f"pe_{name}")
    assert spec.group == ("numeric_audit" if name.startswith("numeric_audit") else "validators")
    assert not spec.mutating
    result = spec.run(spec.params.model_validate({}), ctx)
    assert result.status == "ok"
    assert not result.files
    assert not ctx.guard_log.exists()
    for finding in result.data["findings"]:
        assert set(finding) == {"severity", "code", "message", "fix_hint", "location", "finding_class"}
    return result


def _codes(result):
    return [item["code"] for item in result.data["findings"]]


def test_definitions_require_registered_variants_and_disclosure(delivery, monkeypatch):
    from easyicu import resources

    registry = {
        "fixture_signal": ConceptDefinition("fixture_signal", {}, family="fixture_signal"),
        "fixture_signal_alternative": ConceptDefinition(
            "fixture_signal_alternative", {}, family="fixture_signal", canonical_definition=False,
        ),
        "fixture_other": ConceptDefinition("fixture_other", {}, family="fixture_other"),
    }
    monkeypatch.setattr(resources, "registered_definition", registry.get)
    private_key = "synthetic_private_definition"
    _write_results(
        delivery,
        definitions=[
            {"role": "population", "key": "custom:eligible", "note": "Rows with complete covariates."},
            {"role": "exposure", "key": "fixture_signal", "variant": "fixture_signal_alternative", "note": "Any window."},
            {"role": "outcome", "key": private_key},
            {"role": "covariate", "key": "fixture_signal", "variant": "fixture_other", "note": "Any window."},
            {"role": "covariate", "key": "fixture_signal", "variant": "fixture_missing", "note": "Any window."},
            {"role": "other", "key": "custom:response", "note": "  "},
            {"role": "other", "key": "fixture_signal", "variant": "fixture_signal_alternative"},
            {"role": "other", "key": "fixture_signal_alternative"},
        ],
    )
    result = _run(delivery, "validators_definitions")
    assert _codes(result) == [
        "unregistered_definition",
        "unregistered_variant",
        "unregistered_variant",
        "definition_disclosure_missing",
        "definition_disclosure_missing",
        "definition_disclosure_missing",
    ]
    assert private_key not in result.model_dump_json()


def test_flow_checks_every_supported_estimate_and_broken_step(delivery):
    document = _write_results(delivery)
    document.estimates[1].n = 1180
    document.cohort_flow[1].excluded = 50
    document.estimates.append(document.estimates[0].model_copy(update={"n": None, "supported": False}))
    _write_results(delivery, **document.model_dump())
    result = _run(delivery, "validators_flow")
    assert _codes(result) == ["flow_arithmetic_mismatch", "analysis_n_mismatch"]
    assert "1180" not in result.model_dump_json()


def test_flow_identifies_missing_exclusions_and_analysis_n(delivery):
    document = _write_results(delivery)
    document.cohort_flow[1].excluded = None
    document.estimates[0].n = None
    _write_results(delivery, **document.model_dump())
    assert _codes(_run(delivery, "validators_flow")) == ["flow_count_unavailable", "analysis_n_unavailable"]


def test_flow_requires_a_supported_denominator(delivery):
    _write_results(delivery, estimates=[])
    assert _codes(_run(delivery, "validators_flow")) == ["analysis_n_unavailable"]


def test_small_cells_scan_typed_counts_and_table_cells(delivery):
    document = _write_results(delivery)
    document.estimates[0].events = 7
    document.cohort_flow[1].excluded = 0
    document.tables[0].columns = ["Category", "n (%)", "Rate", "Details", "Number of eligible stays"]
    document.tables[0].rows = [
        ["One", "8 (3.1%)", 0.2, {"missing_n": [10, 4]}, 6],
        ["Two", "<10", 1.4, {"estimate": 1.02}, 20],
        ["Three", 10, 2.3, None, 10],
    ]
    _write_results(delivery, **document.model_dump())
    result = _run(delivery, "validators_small_cells")
    assert _codes(result) == ["small_cell_statistics"] * 5
    assert [item["location"] for item in result.data["findings"]] == [
        "results/result_tables.json#/cohort_flow/1/excluded",
        "results/result_tables.json#/estimates/0/events",
        "results/result_tables.json#/tables/0/rows/0/1",
        "results/result_tables.json#/tables/0/rows/0/3/0/1",
        "results/result_tables.json#/tables/0/rows/0/4",
    ]


@pytest.mark.parametrize(
    ("prose", "codes"),
    [
        pytest.param("We analysed 1,200 stays after exclusions.", [], id="rounded-count"),
        pytest.param("The hazard ratio was 1.24 with limits of 1.01–2.00.", [], id="paraphrased-interval"),
        pytest.param("The effect was 1.25.", [], id="rounding-tie"),
        pytest.param("纳入１，２０３例，风险差为百分之−７．６。", [], id="chinese-percent"),
        pytest.param("共纳入一千二百零三例。风险降低了百分之七点六。", [], id="chinese-written-numbers"),
        pytest.param("The risk difference was −7.64 percent.", [], id="signed-english-percent"),
        pytest.param("风险下降7.64个百分点。", [], id="chinese-percentage-points"),
        pytest.param("比例约为0.123，且Ｐ＜５ｅ−３。", [], id="proportion-and-p-threshold"),
        pytest.param("The effect was 1.24 [citation](https://example.invalid/ref/923).", [], id="markdown-link"),
        pytest.param("风险降低了42％。", ["number_unbound"], id="count-is-not-percent"),
        pytest.param("随访了９８７天。", ["number_unbound"], id="untraced-chinese-number"),
        pytest.param("纳入十九例。", ["number_unbound"], id="untraced-written-number"),
        pytest.param("且Ｐ＜３ｅ−４。", ["number_unbound"], id="wrong-p-threshold"),
    ],
)
def test_numeric_audit_reconciles_displayed_numbers(delivery, prose, codes):
    _write_results(delivery)
    _write_manuscript(delivery, prose)
    result = _run(delivery, "numeric_audit_manuscript")
    assert _codes(result) == codes
    assert prose not in result.model_dump_json()


def test_numeric_audit_does_not_use_private_counts_or_record_values(delivery):
    document = _write_results(
        delivery,
        tables=[{"id": "example", "title": "Examples", "columns": ["Patient ID", "Value"], "rows": [["example", 4100]]}],
    )
    document.estimates[0].events = 7
    _write_results(delivery, **document.model_dump())
    _write_manuscript(delivery, "The total was 4,100. There were 7 patients.")
    assert _codes(_run(delivery, "numeric_audit_manuscript")) == ["number_unbound", "number_unbound"]


def test_privacy_finds_schema_prose_and_record_shapes(delivery):
    secret = "SYNTHETIC-PRIVATE-ROW"
    _write_results(
        delivery,
        tables=[
            {"id": "example", "title": "Rows", "columns": ["Patient ID", "Value"], "rows": [[secret, 4100]]},
            {"id": "nested", "title": "Details", "columns": ["Payload"], "rows": [[[{"measurement": 4100}]]]},
            {"id": "safe", "title": "Summary", "columns": ["Group", "Median"], "rows": [["Total", 4100]]},
        ],
    )
    _write_manuscript(delivery, f"Patient ID: {secret}\nPatient 807 had an event.\nThe aggregate results were similar.")
    result = _run(delivery, "validators_privacy")
    assert _codes(result) == [
        "identifier_in_results", "row_values_in_results", "identifier_in_manuscript", "row_values_in_manuscript",
    ]
    assert secret not in result.model_dump_json()


def test_duplicate_results_are_findings_without_input_details(delivery):
    document = _write_results(delivery, question="private_one")
    path = delivery.workspace / "results/result_tables.json"
    path.write_text('{"question":"private_two",' + document.model_dump_json()[1:], encoding="utf-8")
    result = _run(delivery, "validators_flow")
    assert _codes(result) == ["results_unreadable"]
    assert "private_" not in json.dumps(result.model_dump())


def test_missing_manuscript_is_advisory(delivery):
    _write_results(delivery)
    assert _codes(_run(delivery, "numeric_audit_manuscript")) == ["manuscript_missing"]


def test_present_pdf_with_unavailable_extractor_is_a_finding(delivery, monkeypatch):
    def unavailable(_content):
        raise FileNotFoundError

    monkeypatch.setattr(import_module("easyicu.pi_engine.validators"), "_pdf_text", unavailable)
    _write_results(delivery)
    _write_manuscript(delivery, "There were 1,203 patients.")
    (delivery.workspace / "manuscript/manuscript.pdf").write_bytes(b"synthetic PDF placeholder")
    result = _run(delivery, "numeric_audit_manuscript")
    assert _codes(result) == ["manuscript_unreadable"]
    assert result.data["findings"][0]["location"] == "manuscript/manuscript.pdf"


def test_privacy_declines_symlinked_manuscript(delivery):
    _write_results(delivery)
    unregistered = delivery.workspace / "outside.txt"
    unregistered.write_text("IPD payload placeholder.", encoding="utf-8")
    (delivery.workspace / "manuscript/manuscript.md").symlink_to(unregistered)
    assert _codes(_run(delivery, "validators_privacy")) == ["manuscript_unreadable"]


@pytest.mark.parametrize(("prose", "codes"), [
    ("Adjusted model showed OR 0.42.", ["number_role_mismatch"]),
    ("The hazard ratio was 1.85.", ["number_role_mismatch"]),
    ("The hazard ratio was 1.01.", ["number_role_mismatch"]),
    ("Adjusted model showed OR 9.99.", ["number_unbound"]),
    ("Model showed OR 1.85 (p = 0.42) or 1.24.", []),
    ("Change in HR of 0.10.", []),
    ("Vitals: mean HR 92 bpm, RR 22 breaths/min.", []),
    ("Table 1: HR 92, RR 22 (MAP 75 mmHg).", []),
    ("Heart rate risk: HR 1.85 (95% CI, 1.01-2.00).", ["number_role_mismatch"]),
    ("Cox age HR 1.35 (95% CI, 1.12-1.63).", []),
    ("Cox age OR 1.35 (95% CI, 1.12-1.63).", ["number_role_mismatch"]),
    ("The hazard ratio (HR) was 1.85.", ["number_role_mismatch"]),
    ("Adjusted odds ratio was 1.85.", []),
    ("Adjusted HR was 1.24 (95% CI, 1.01-2.00).", []),
])
def test_row71_role_bound_prose_numbers(delivery, prose, codes):
    doc = _write_results(delivery)
    e0 = doc.estimates[0]
    e0.measure, e0.estimate, e0.p_value = "OR (adjusted)", 1.85, 0.42
    doc.estimates.append(e0.model_copy(update={"id": "e2", "measure": "HR", "estimate": 1.24, "p_value": 0.04}))
    t0 = doc.tables[0]
    t0.title, t0.columns = "Table 1", ["Var", "Mean", "SD", "window_hours"]
    t0.rows = [["Heart rate (bpm)", 92, 18, 95], ["Respiratory rate", 22, 5, 95], ["MAP (mmHg)", 75, 0.10, 95]]
    doc.tables.append(t0.model_copy(update={"id": "t2", "title": "Table 2", "columns": ["Var", "HR", "CI_low", "CI_high"], "rows": [["Age", 1.35, 1.12, 1.63]]}))
    _write_results(delivery, **doc.model_dump())
    _write_manuscript(delivery, prose)
    assert _codes(_run(delivery, "numeric_audit_manuscript")) == codes


@pytest.mark.parametrize(("cols", "row", "prose", "codes"), [
    (["M", "window_hours"], ["Exp", 24], "Overall mortality was 24%.", ["quantity_kind_mismatch"]),
    (["M", "window_hours"], ["Exp", 24], "Included 24 patients aged 24 years.", ["quantity_kind_mismatch"] * 2),
    (["M", "score"], ["Exp", 12.5], "Included 12.5 patients.", ["quantity_kind_mismatch"]),
    (["G", "window_hours", "mortality_rate", "age_years"], ["All", 24, 0.24, 64], "Within 24 hours, mortality was 24% among 1203 patients aged 64 years.", []),
    (["G", "horizon", "mortality_rate"], ["All", 28, 0.24], "28-day mortality was 24%.", []),
])
def test_row72_quantity_kind_identity(delivery, cols, row, prose, codes):
    doc = _write_results(delivery)
    doc.tables[0].columns, doc.tables[0].rows = cols, [row]
    _write_results(delivery, **doc.model_dump())
    _write_manuscript(delivery, prose)
    assert _codes(_run(delivery, "numeric_audit_manuscript")) == codes


@pytest.mark.parametrize(("prose", "codes"), [
    ("Model achieved AUROC 0.81 (0.75-0.89).", ["ci_claim_mismatch"]),
    ("Calibration yielded Brier score 0.25.", ["metric_claim_mismatch"]),
    ("AUROC 0.81 (95% CI, 0.70-0.89), Brier score 0.14 (0.11-0.17), delta AUROC 0.03.", []),
    ("AUROC 0.81 (95% CI, 0.70-0.89); PR-AUC 0.45 (95% CI, 0.40-0.50).", []),
    ("AUPRC 0.45 (95% CI, 0.40-0.50).", []),
    ("AUROC 0.45 (95% CI, 0.40-0.50).", ["metric_claim_mismatch"]),
    ("AUPRC 0.81 (95% CI, 0.70-0.89).", ["metric_claim_mismatch"]),
    ("XGB AUROC 0.78 and Brier score 0.19.", []),
    ("XGB AUROC 0.19 and Brier score 0.78.", ["metric_claim_mismatch"] * 2),
    ("AUROC (95% CI) of 0.81 (0.70-0.89).", []),
])
def test_row73_paired_auroc_brier_ci_claims(delivery, prose, codes):
    doc = _write_results(delivery)
    e0 = doc.estimates[0]
    specs = (("a", "AUROC", 0.812, 0.701, 0.889, 0.25), ("b", "brier_score", 0.141, 0.112, 0.169, None), ("c", "PR-AUC", 0.452, 0.401, 0.503, None))
    doc.estimates = [e0.model_copy(update=dict(zip(("id", "measure", "estimate", "ci_low", "ci_high", "p_value"), s))) for s in specs]
    doc.tables[0].columns, doc.tables[0].rows = ["Model", "AUROC", "Brier", "window_hours"], [["XGB", 0.78, 0.19, 95], ["Ref", 0.75, 0.03, 95]]
    _write_results(delivery, **doc.model_dump())
    _write_manuscript(delivery, prose)
    assert _codes(_run(delivery, "numeric_audit_manuscript")) == codes


@pytest.mark.parametrize(("db", "src", "ev", "codes"), [
    ("undeclared_hospital_db", None, 4, ["disclosure_profile_undeclared", "small_cell_statistics"]),
    ("miiv, unknown_cohort", None, 20, ["disclosure_profile_undeclared"]),
    ("   ", None, 20, ["disclosure_profile_undeclared"]),
    ("miiv", "undeclared_source", 20, ["disclosure_profile_undeclared"]),
    ("miiv", None, 20, []), ("MIMIC-IV", None, 20, []), ("AmsterdamUMCdb", None, 20, []),
    ("miiv, eICU-CRD", None, 20, []), ("synthetic", None, 20, []),
    ("MIMIC-IV and eICU-CRD", None, 20, []), ("MIMIC-IV v2.2", None, 20, []),
    ("MIMIC-IV v2.2 and eICU-CRD v2.0", None, 20, []),
    ("MIMIC-IV and bad_db", None, 20, ["disclosure_profile_undeclared"]),
])
def test_row89_licence_disclosure_profiles(delivery, db, src, ev, codes):
    ctx = dataclasses.replace(delivery, source={"database": src}) if src else delivery
    doc = _write_results(ctx, database=db)
    doc.estimates[0].events = ev
    _write_results(ctx, **doc.model_dump())
    assert _codes(_run(ctx, "validators_small_cells")) == codes


def test_vital_exemption_requires_claim_evidence(delivery):
    doc, m = _write_results(delivery), ["number_role_mismatch"]
    t, (e0, e1) = doc.tables[0], doc.estimates
    e0.measure, e0.estimate, e0.p_value = "OR", 1.85, 0.42
    e0.ci_low, e0.ci_high, e1.measure, e1.estimate = 1.05, 2.40, "HR", 1.24
    t.title, t.columns = "Table 1. Baseline characteristics", ["Var", "Mean", "SD"]
    t.rows = [["Lactate (mmol/L)", 1.85, 0.6], ["Heart rate (bpm)", 92, 18]]
    t.rows.append(["Respiratory rate", 18, 4])
    p1 = "Cox regression showed HR 1.85 (1.05-2.40).\nMultivariable Cox model showed HR 1.85 (p = 0.42).\nThe adjusted RR was 1.85.\nThe adjusted HR was 1.85.\nHR 92 bpm and RR 18 breaths/min."
    p2 = "Adjusted for Table 1 covariates, HR was 1.85 (p = 0.42).\nBaseline heart rate predicted mortality (HR 1.85, 1.05-2.40).\nElevated respiratory rate yielded RR 1.85 (p = 0.42)."
    for tbls, prose, want in (([t], p1, m * 4), ([], p2, m * 3)):
        doc.tables = tbls
        _write_results(delivery, **doc.model_dump())
        _write_manuscript(delivery, prose)
        assert _codes(_run(delivery, "numeric_audit_manuscript")) == want


def test_aux_column_header_token_boundaries(delivery):
    doc = _write_results(delivery, estimates=[])
    t, r1 = doc.tables[0], [["AUROC", 0.82, 0.81, 0.79]]
    c1 = ["Metric", "MIMIC-IV", "HiRID", "Sensitivity"]
    c2 = ["Metric", "Sepsis cohort", "Baseline", "95% CI lower", "SE"]
    r2 = [["Hazard ratio", 1.35, 1.20, 1.05, 0.12], ["AUROC", 0.81, 0.77, 0.70, 0.04]]
    p1 = "MIMIC-IV AUROC was 0.82.\nHiRID AUROC was 0.81.\nSensitivity analysis AUROC was 0.79."
    p2 = "In the sepsis cohort, HR was 1.35.\nIn the sepsis cohort, AUROC was 0.81.\nBaseline HR was 1.20 and AUROC was 0.77.\nAUROC was 0.70.\nHR was 0.12.\nAUROC was 0.04."
    w2 = ["metric_claim_mismatch", "number_role_mismatch", "metric_claim_mismatch"]
    c3 = "Metric|Sepsis|Clinical|Highest lactate|Low-dose|Baseline|Seizure".split("|")
    r3 = [["AUROC", 0.81, 0.82, 0.83, 0.84, 0.85, 0.86], ["Hazard ratio", 1.11, 1.22, 1.33, 1.44, 1.55, 1.66]]
    p3 = "Sepsis AUROC 0.81, Clinical AUROC 0.82, Highest lactate AUROC 0.83, Low-dose AUROC was 0.84 and HR was 1.44, Baseline AUROC 0.85, Seizure AUROC 0.86 and HR 1.66."
    c4 = "Metric|Low-dose|High-dose|High-risk|Low-flow|High flow|CI low|CI high|95% CI upper|Lower 95%|low|high".split("|")
    r4 = [["AUROC", 0.84, 0.83, 0.82, 0.81, 0.80, 0.71, 0.91, 0.92, 0.72, 0.73, 0.93]]
    p4 = "Low-dose AUROC 0.84, High-dose AUROC 0.83, High-risk AUROC 0.82, Low-flow AUROC 0.81, High flow AUROC 0.80.\n" + "\n".join(f"AUROC was {v}." for v in (0.71, 0.91, 0.92, 0.72, 0.73, 0.93))
    for cols, rows, prose, want in ((c1, r1, p1, []), (c2, r2, p2, w2), (c3, r3, p3, []), (c4, r4, p4, ["metric_claim_mismatch"] * 6)):
        t.title, t.columns, t.rows = "Table 2", cols, rows
        _write_results(delivery, **doc.model_dump())
        _write_manuscript(delivery, prose)
        assert _codes(_run(delivery, "numeric_audit_manuscript")) == want

