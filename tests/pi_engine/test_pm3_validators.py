from __future__ import annotations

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
