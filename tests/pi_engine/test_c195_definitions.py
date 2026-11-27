"""Synthetic checks for builder-owned definitions and AKI ascertainment."""

from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.pi_engine import tools_data, tools_results
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded, read_receipt
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.acquisition.first_icu_stay import (
    COORDINATE_FLAG_COLUMN,
    COORDINATE_STAY_COLUMN,
)
from easyicu.table import ICUTable

BUILD = "pe_data_build_table"
STAGES = ("aki_stage_creat_reference", "aki_stage_uo_reference", "aki_stage_rrt_reference")
EVIDENCE = ("creatinine_evidence_status", "urine_evidence_status", "rrt_evidence_status")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    stays = list(range(50))
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {"database": "miiv", "path": str(tmp_path)},
                      EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    for folder in ("receipts", "results"):
        (tmp_path / folder).mkdir()
    keys = {"synthetic_signal", "sep3_sofa1", "kdigo_aki", "aki_reference", "esrd_dialysis"}
    monkeypatch.setattr(tools_data, "_profile", lambda _: SimpleNamespace(
        schema_database="miiv", concept=lambda key: SimpleNamespace(defined=key in keys, mapped=key in keys),
    ))
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "PatientFilter", lambda **_: SimpleNamespace(
        filter=lambda **_: stays, last_selection_steps=lambda: [],
    ))
    monkeypatch.setattr(tools_data, "derive_raw_source_first_icu_stay", lambda **_: (
        SimpleNamespace(frame=pd.DataFrame({COORDINATE_STAY_COLUMN: stays,
                                            COORDINATE_FLAG_COLUMN: [True] * len(stays)}),
                        receipt={"order_rule": "earliest_order_time_per_patient",
                                 "order_column": "synthetic_clock", "scope": "source_global",
                                 "tie_policy": "fail_closed"}),
        {},
    ))

    def load(key, **kwargs):
        requested = kwargs["patient_ids"]["stay_id"]
        kwargs["availability_sink"][key] = ConceptAvailabilityRecord(key, "miiv", "mapped_present")
        frame = pd.DataFrame({"stay_id": requested})
        if key in ("esrd_dialysis", "renal_excl"):
            frame[key] = frame["stay_id"].ge(40)
            return {key: ICUTable(frame, id_columns=["stay_id"], value_column=key)}
        frame["fixture_time"] = 1.0
        value = key
        if key == "kdigo_aki":
            group = frame["stay_id"].map(lambda stay: 0 if stay < 16 else 1 if stay < 22 else 2 if stay < 40 else 3)
            frame[STAGES[0]] = group.map({0: 2, 1: 3, 2: 0, 3: 0})
            frame[STAGES[1]] = group.map({2: 0})
            frame[STAGES[2]] = group.map({2: 0, 3: 3})
            frame[EVIDENCE[0]] = group.map({0: "positive", 2: "negative", 3: "negative"}).fillna("indeterminate")
            frame[EVIDENCE[1]] = group.map({2: "negative"}).fillna("indeterminate")
            frame[EVIDENCE[2]] = group.map({2: "negative", 3: "positive"}).fillna("indeterminate")
            value = "aki_stage_reference"
            frame[value] = group.map({0: 2, 1: 0, 2: 0, 3: 3})
            frame["aki_reference"] = frame[value].gt(0)
        else:
            frame[key] = 1.0
            frame.attrs.update(linkage="synthetic_linkage", baseline="synthetic_baseline", units=["synthetic_units"])
        return {key: ICUTable(frame, id_columns=["stay_id"], index_column="fixture_time",
                              value_column=value, time_basis=tools_data.RELATIVE_HOURS)}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    return ctx


def _build(ctx, *, key="synthetic_signal", exclusions=None, end=2, aggregation="max", mode=None,
           first=False, name="synthetic_table", recorded=False, extra=(), outcome=False):
    population = {"icu_stays": "first" if first else "all", "adult": True}
    if exclusions is not None:
        population["exclude_chronic_dialysis"] = exclusions
    column = {"key": key, "window": {"start_hours": 0, "end_hours": end}, "aggregation": aggregation}
    args = {"name": name, "population": population, "concepts": [column, *extra]}
    if outcome:
        args.update(concepts=list(extra), outcomes=[column])
    if mode is not None:
        args["missing_components"] = mode
    return (dispatch_recorded if recorded else dispatch)(BUILD, args, ctx)


def _manuscript(ctx, monkeypatch):
    def pdf(tex_path):
        destination = tex_path.with_suffix(".pdf")
        destination.write_bytes(b"synthetic PDF")
        return SimpleNamespace(success=True, pdf_path=destination)

    monkeypatch.setattr(tools_results, "render_pdf_for_run", pdf)
    assert dispatch("pe_results_record", {"question": "Synthetic study", "database": "miiv"}, ctx)["status"] == "ok"
    sections = dict.fromkeys(("abstract", "introduction", "results", "discussion", "limitations"), "Synthetic prose.")
    sections.update(title="Synthetic study", methods="Agent-authored methods.")
    result = dispatch("pe_results_write_manuscript", {"sections": sections}, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    return (ctx.workspace / "manuscript/manuscript.md").read_text(encoding="utf-8")


def test_definitions_cover_columns_and_population(synthetic):
    result = _build(synthetic, extra=({"key": "sep3_sofa1", "window": {"start_hours": 0, "end_hours": 2},
                                      "aggregation": "max"},))
    assert (result["status"], result["guard"]) == ("ok", "passed")
    definitions = result["data"]["definitions"]
    assert {row["key"] for row in definitions} == {"synthetic_signal", "sep3_sofa1", "population"}
    assert len(definitions) == len(result["data"]["columns"]) + 1
    assert all(row["population_rules"]["adult_threshold_years"] == 18 for row in definitions)
    column = next(row for row in definitions if row["key"] == "synthetic_signal")
    assert column["linkage"] == "synthetic_linkage"
    assert column["baseline"] == "synthetic_baseline"
    assert column["units"] == ["synthetic_units"]
    assert column["absence_semantics"] is None and column["null_reasons"]["absence_semantics"]


def test_alias_records_its_producer(synthetic):
    result = _build(synthetic, key="sep3_sofa1")
    definitions = result["data"].get("definitions", [])
    assert any(row["key"] == "sep3_sofa1" and row["source_concept"] == "sep3" for row in definitions)


@pytest.mark.parametrize(("key", "override", "field", "before", "after"), [
    ("synthetic_signal", {"end": 4}, "window", "end hours = 2.0", "end hours = 4.0"),
    ("synthetic_signal", {"aggregation": "min"}, "aggregation", "Aggregation = max", "Aggregation = min"),
    ("synthetic_signal", {"first": True}, "population_rules", "icu stays = all", "order column = synthetic_clock"),
    ("kdigo_aki", {"mode": "all_required"}, "missing_components", "available_criteria", "all_required"),
    ("kdigo_aki", {"exclusions": False}, "population_rules", "status = applied", "status = disabled"),
], ids=("window", "aggregation", "first_stay", "missing_components", "chronic_dialysis"))
def test_builder_choices_change_methods(synthetic, monkeypatch, key, override, field, before, after):
    outcome = "exclusions" in override
    original = _build(synthetic, key=key, name="original", recorded=True, outcome=outcome)
    revised = _build(synthetic, key=key, name="revised", recorded=True, outcome=outcome, **override)
    assert original["status"] == revised["status"] == "ok"
    first, second = (next(row for row in build["data"]["definitions"] if row["key"] == key)
                     for build in (original, revised))
    assert first[field] != second[field]
    manuscript = _manuscript(synthetic, monkeypatch)
    methods = manuscript.split("## Methods", 1)[1].split("## Results", 1)[0]
    assert before in methods and after in methods
    assert "Agent-authored methods." in methods
    assert "### Definitions" in methods


@pytest.mark.parametrize(("mode", "expected"), [
    ("available_criteria", (2, None, 0)), ("all_required", (None, None, 0)), ("coalesced", (2, 0, 0)),
])
def test_kdigo_modes_on_observed_criteria(synthetic, mode, expected):
    result = _build(synthetic, key="kdigo_aki", mode=mode)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    values = pd.read_parquet(synthetic.workspace / result["files"][0])["kdigo_aki"]
    for group, stage in zip((values.iloc[:16], values.iloc[16:22], values.iloc[22:]), expected, strict=True):
        matches = group.isna().all() if stage is None else group.notna().all() and group.eq(stage).all()
        assert matches


def test_available_criteria_counts_are_guarded_aggregates(synthetic):
    result = _build(synthetic, key="kdigo_aki", outcome=True)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    column = next(row for row in result["data"]["definitions"] if row["key"] == "kdigo_aki")
    counts = {row["label"]: row["n"] for row in column["criterion_combinations"]}
    assert counts["creatinine"] == 20
    assert counts["none"] == "<10"
    assert counts["creatinine + urine + rrt"] == 20
    _, decision = guard_output(result, synthetic)
    assert decision == "passed"


def test_dialysis_defaults_filter_before_aki_staging(synthetic, monkeypatch):
    original_loader = tools_data.api.load_concepts
    aki_scopes = []

    def capture_scope(key, **kwargs):
        if key in {"kdigo_aki", "aki_reference"}:
            aki_scopes.append(len(kwargs["patient_ids"]["stay_id"]))
        return original_loader(key, **kwargs)

    monkeypatch.setattr(tools_data.api, "load_concepts", capture_scope)
    aki = _build(synthetic, key="aki_reference", name="aki", outcome=True)
    general = _build(synthetic, name="general")
    included = _build(synthetic, key="aki_reference", name="included", exclusions=False, outcome=True)
    assert all(result["status"] == "ok" and result["guard"] == "passed" for result in (aki, general, included))
    assert aki["data"]["cohort_flow"]["chronic_dialysis"] == {"n": 40, "excluded": 10}
    assert "chronic_dialysis" not in general["data"]["cohort_flow"]
    aki_column = next(row for row in aki["data"]["definitions"] if row["key"] == "aki_reference")
    screen = aki_column["population_rules"]["chronic_dialysis"]
    assert screen["used"] == ["esrd_dialysis"]
    assert "ph_dialysis" in screen["unavailable"]
    assert aki_scopes == [40, 50]
    comparison = pd.read_parquet(synthetic.workspace / included["files"][0])["aki_reference"]
    assert comparison.iloc[-10:].eq(True).all()


def test_run_receipt_persists_only_guarded_successful_definitions(synthetic):
    result = _build(synthetic)
    assert result["status"] == "ok"
    receipt = RunReceipt(synthetic, {}, {BUILD})
    receipt.record_tool(BUILD, result)
    receipt.record_tool(BUILD, {**result, "guard": "blocked"})
    success, blocked = read_receipt(synthetic.workspace)["tools_called"]
    assert "definitions" in success and success["definitions"] == result["data"].get("definitions")
    assert "definitions" not in blocked


def test_timed_aki_outcome_uses_screen_and_column_mode(synthetic):
    result = dispatch(BUILD, {
        "name": "synthetic_outcome",
        "missing_components": "all_required",
        "outcomes": [{"key": "aki_reference", "window": {"start_hours": 0, "end_hours": 2},
                      "aggregation": "max", "missing_components": "available_criteria"}],
    }, synthetic)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    column = next(row for row in result["data"]["definitions"] if row["key"] == "aki_reference")
    assert column["missing_components"]["mode"] == "available_criteria"
    assert column["population_rules"]["chronic_dialysis"]["status"] == "applied"


def test_dialysis_uses_registered_composite_fallback(synthetic, monkeypatch):
    monkeypatch.setattr(tools_data, "_profile", lambda _: SimpleNamespace(
        schema_database="miiv", concept=lambda key: SimpleNamespace(defined=True, mapped=key == "renal_excl"),
    ))
    result = _build(synthetic, key="kdigo_aki", outcome=True)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    population = next(row for row in result["data"]["definitions"] if row["key"] == "population")
    screen = population["population_rules"]["chronic_dialysis"]
    assert screen["used"] == ["renal_excl"] and "kidney transplant" in screen["rule"]
    assert "esrd_dialysis" in screen["unavailable"]


def test_aki_screen_discloses_unavailable_history(synthetic, monkeypatch):
    monkeypatch.setattr(tools_data, "_profile", lambda _: SimpleNamespace(
        schema_database="miiv", concept=lambda _: SimpleNamespace(defined=True, mapped=False),
    ))
    result = _build(synthetic, key="kdigo_aki", outcome=True)
    assert result["status"] == "ok" and result["guard"] == "passed"
    population = next(row for row in result["data"]["definitions"] if row["key"] == "population")
    screen = population["population_rules"]["chronic_dialysis"]
    assert screen["status"] == "unavailable" and screen["reason"]
    assert "chronic_dialysis" in result["data"]["cohort_flow"]


def test_definitions_survive_cohort_suppression_without_bypassing_guard(synthetic, monkeypatch):
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: ([1], {"source_icu_stays": {"n": 1}}))
    result = _build(synthetic)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert result["data"]["n_rows"] == "<10"
    definitions = result["data"]["definitions"]
    assert {row["key"] for row in definitions} == {"synthetic_signal", "population"}
    definitions[0]["population_rules"]["stay_id"] = 1
    _, decision = guard_output(result, synthetic)
    assert decision == "blocked"


def test_public_definition_ids(synthetic):
    from easyicu.concept.definition_identity import resolve_definition_id
    from easyicu.pi_engine.builder_definitions import definition_record

    expected = {
        "lact": "lact@v1",
        "sep3": "sep3@2016-v2",
        "sep3_sofa1": "sep3@2016-v2",
        "kdigo_aki": "kdigo_aki@reference_and_source_native_v2",
        "sofa2": "sofa2@2025-v2",
    }
    for key, definition_id in expected.items():
        assert (
            definition_record(key, population_rules=None)["definition_id"]
            == definition_id
        )
    for key in ("population", "synthetic_signal"):
        record = definition_record(key, population_rules=None)
        assert (
            "definition_id" not in record
            and "definition_id" not in record["null_reasons"]
        )
    version = resolve_definition_id("crrt_mode_input").rsplit("@", 1)[1]
    record = definition_record("crrt_mode_input", population_rules={})
    assert record["definition_id"] == f"crrt_mode_input@sha1-{version[:12]}"
    assert (
        record["rule_elements"]["code_list"]["value"]["definition_id"]
        == record["definition_id"]
    )
    payload = _build(synthetic)
    payload["data"]["definitions"] = [record]
    projected, guard = guard_output(payload, synthetic)
    assert guard == "passed"
    assert (
        projected["data"]["definitions"][0]["definition_id"] == record["definition_id"]
    )


def test_receipts_and_methods_only_disclose_guarded_concepts(synthetic, monkeypatch):
    from easyicu.pi_engine.builder_definitions import definition_record
    from easyicu.pi_engine.receipts import read_analysis, record_analysis

    receipt = RunReceipt(synthetic, {}, {BUILD})
    assert "concept_definitions" not in read_receipt(synthetic.workspace)
    legacy = _build(synthetic, recorded=True)
    receipt.record_tool(BUILD, legacy)
    assert "concept_definitions" not in read_receipt(synthetic.workspace)
    assert "concept_definitions" not in read_analysis(synthetic)

    alias = _build(synthetic, key="sep3_sofa1", name="alias_table", recorded=True)
    assert alias["guard"] == "passed"
    receipt.record_tool(BUILD, alias)
    blocked_data = {
        **alias["data"],
        "definitions": [definition_record("sofa2", population_rules={})],
    }
    for status, guard in (("ok", "blocked"), ("error", "passed")):
        rejected = {**alias, "status": status, "guard": guard, "data": blocked_data}
        receipt.record_tool(BUILD, rejected)
        record_analysis(synthetic, BUILD, {}, rejected)
    expected = {"sep3_sofa1": "sep3@2016-v2"}
    assert read_receipt(synthetic.workspace)["concept_definitions"] == expected
    assert read_analysis(synthetic)["concept_definitions"] == expected
    methods = _manuscript(synthetic, monkeypatch)
    assert "- `sep3_sofa1` (`sep3@2016-v2`)" in methods
    assert "Definition id =" not in methods
