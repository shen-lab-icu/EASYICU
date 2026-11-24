import json
from datetime import datetime, timezone

import pandas as pd
import pytest


@pytest.fixture
def registered_fixture_variants(monkeypatch):
    from easyicu import resources
    from easyicu.concept.schema import ConceptDictionary
    from easyicu.research_agent.planning.cohort_contract import known_concept_ids

    dictionary = ConceptDictionary.from_payload({
        "fixture_chemistry": {"description": "Synthetic assay", "category": "chemistry", "min": 0},
        "fixture_chemistry_venous": {"description": "Synthetic venous assay", "category": "chemistry", "min": 0},
        "fixture_dose": {
            "description": "Synthetic dose", "category": "cardiovascular", "min": 0, "unit": "mcg/kg/min",
        },
        "fixture_positive_bound": {"description": "Synthetic assay", "category": "chemistry", "min": 1},
    })
    monkeypatch.setattr(resources, "_registered_dictionary", lambda: dictionary, raising=False)
    known_concept_ids.cache_clear()
    yield
    known_concept_ids.cache_clear()
    if hasattr(resources, "_search_terms"):
        resources._search_terms.cache_clear()


def test_lookup_search_show_and_cli(capsys):
    from easyicu import concepts
    from easyicu.scripts.extract_features import main

    variants = concepts.search("Sepsis-3")
    assert {"sep3", "sep3_sofa2"} <= {row["variant_id"] for row in variants}
    row = concepts.show("sep3")
    assert row["variant_id"] == "sep3"
    assert row["definition"]
    assert "PMID:" in row["citation"]
    assert isinstance(row["availability"]["eicu_demo"]["mapped"], bool)
    assert "mmol/L" in concepts.show("lact")["units"]
    assert main(["concepts", "search", "Sepsis-3"]) == 0
    assert json.loads(capsys.readouterr().out) == variants
    assert main(["concepts", "show", "sep3"]) == 0
    assert json.loads(capsys.readouterr().out) == row


def test_lookup_surfaces_registered_windows_and_component_rules():
    from easyicu import concepts

    sepsis = concepts.show("sep3")
    assert sepsis["time_window"]["definition_time_anchor"] == "suspected_infection_onset"
    assert sepsis["time_window"]["score_owner_defaults"]["si_lwr"] == "2 days 00:00:00"
    suspected_infection = sepsis["components"]["susp_inf"]["definition"]
    assert "72h of culture" in suspected_infection and "24h of antibiotics" in suspected_infection

    aki = concepts.show("kdigo_aki")
    assert aki["components"]["kdigo_creatinine_input"]["pre_admission_lookback_hours"] == 168
    assert "6, 12 and 24 hours" in aki["output_definitions"]["aki_stage_uo_reference"]
    assert "Stage 3" in aki["output_definitions"]["aki_stage_rrt_reference"]


def test_planner_refuses_unregistered_definition_with_suggestions(registered_fixture_variants):
    from easyicu.research_agent.agents.planner import PlannerAgent
    from easyicu.research_agent.schema import CohortDescriptor, ResearchContext

    context = ResearchContext(
        research_question="Describe the cohort.",
        cohort=CohortDescriptor(cohort_name="fixture", database="synthetic", n_stays=20),
        variables=[],
    )
    payload = {
        "steps": [],
        "cohort": {
            "name": "fixture",
            "inclusion": [{
                "concept_id": "fixture_chemistry_unregistered",
                "time_window": {
                    "anchor": "icu_admit",
                    "start_offset_hours": 0,
                    "end_offset_hours": 24,
                },
                "aggregation": "any",
                "op": "==",
                "value": True,
            }],
        },
    }
    with pytest.raises(ValueError, match="unknown concept_id") as caught:
        PlannerAgent(llm=None)._parse(json.dumps(payload), context)
    assert getattr(caught.value, "reason_code", None) == "unregistered_definition"
    assert caught.value.suggestions[0] == "fixture_chemistry"


def test_results_json_records_selected_variant(tmp_path, registered_fixture_variants):
    from easyicu.research_agent.orchestration import finalize
    from easyicu.research_agent.schema import (
        AnalysisManifest, AnalysisPlan, CohortDescriptor, ConceptDescriptor, ResearchContext,
    )

    context = ResearchContext(
        research_question="Describe the cohort.",
        cohort=CohortDescriptor(cohort_name="fixture", database="synthetic", n_stays=20),
        variables=[
            ConceptDescriptor(name="fixture_exposure", dtype="float64", source_concept="fixture_chemistry_venous"),
            ConceptDescriptor(name="fixture_unused", dtype="float64", source_concept="fixture_chemistry"),
        ],
    )
    plan = AnalysisPlan.model_validate({
        "research_question": context.research_question,
        "steps": [{
            "step_id": "fixture_summary", "intent": "Summarize the exposure.",
            "method": "descriptive", "inputs": ["fixture_exposure"],
            "expected_outputs": [], "planned_analysis_role": "secondary",
        }],
    })
    results = AnalysisManifest(
        run_id="fixture", research_question=context.research_question,
        started_at=datetime.now(timezone.utc), context_path="context.json",
    )
    path = tmp_path / "manifest.json"
    write = getattr(finalize, "write_final_run_manifest", None)
    if write is None:
        finalize.write_run_checkpoint(path, results.model_dump(mode="json"))
    else:
        write(path, results, plan=plan, context=context)
    assert json.loads(path.read_text())["concept_variant_ids"] == {"fixture_exposure": "fixture_chemistry_venous"}


def test_writer_zero_count_is_an_open_item_and_values_are_retained(monkeypatch, registered_fixture_variants):
    from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
    from easyicu.research_agent.research_context import builder

    def metadata(name):
        if name in {"fixture_chemistry", "fixture_chemistry_venous", "fixture_dose", "fixture_positive_bound"}:
            return {"name": name}
        return None

    monkeypatch.setattr(builder, "_safe_get_concept_info", metadata)
    source = pd.DataFrame({
        "fixture_chemistry_max": [0.0] * 14 + [0.000001, None] + [1.0] * 4,
        "fixture_chemistry_venous": [0.0] + [1.0] * 19,
        "fixture_chemistry_n": [0] * 20,
        "fixture_dose": [0.0] * 20,
        "fixture_positive_bound": [0.0] * 20,
    })
    context = builder.build_research_context(
        research_question="Describe a physiologic measurement.",
        cohort=source, cohort_name="fixture", database="synthetic",
    )
    audit = audit_manuscript_quality("", context=context, require_administrative_sections=False)
    assert audit.to_dict().get("open_items") == (
        {
            "code": "REGISTERED_PHYSIOLOGIC_EXACT_ZERO",
            "column": "fixture_chemistry_max",
            "variant_id": "fixture_chemistry",
            "exact_zero_n": 10,
        },
        {
            "code": "REGISTERED_PHYSIOLOGIC_EXACT_ZERO",
            "column": "fixture_chemistry_venous",
            "variant_id": "fixture_chemistry_venous",
            "exact_zero_n": "suppressed",
        },
    )
    assert source["fixture_chemistry_max"].eq(0).sum() == 14
