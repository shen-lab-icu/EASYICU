from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting.registered_plan_sources import _registered_plan
from easyicu.research_agent.schema import ResearchContext


def test_registered_plan_rejects_a_concept_outside_the_sealed_run_roster(tmp_path):
    declared = "synthetic_materialized_flag"
    unknown = "synthetic_unregistered_flag"
    question = "Describe the flagged records."
    context = ResearchContext(
        research_question=question,
        cohort={"cohort_name": "example", "database": "synthetic", "n_stays": 20},
        variables=[{"name": declared, "dtype": "float64", "description": "Flag"}],
    )
    evidence = EvidenceStore(tmp_path)

    def register(name, payload):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        evidence.register_file(
            kind="log",
            source_path=path,
            description=f"Registered {name}",
            evidence_id=name,
            producer="pipeline",
            generation_mode="system",
        )

    register("research_context", context.model_dump(mode="json"))
    payload = {
        "research_question": question,
        "steps": [],
        "cohort": {
            "name": "flagged",
            "inclusion": [
                {
                    "concept_id": declared,
                    "time_window": {
                        "anchor": "icu_admission",
                        "start_offset_hours": 0,
                        "end_offset_hours": 24,
                    },
                    "aggregation": "any",
                    "op": "==",
                    "value": 1,
                }
            ],
        },
    }
    register("analysis_plan", payload)

    payload["cohort"]["inclusion"][0]["concept_id"] = unknown
    register("analysis_plan_revision_1", payload)
    with pytest.raises(ValidationError, match=f"unknown concept_id: {unknown}") as error:
        _registered_plan(evidence, evidence.records(), with_model=True)
    assert error.value.errors()[0]["loc"] == ("cohort",)

    # The same run accepts the original predicate once read from its own context.
    initial_records = [record for record in evidence.records()
                       if record.evidence_id != "analysis_plan_revision_1"]
    _, plan = _registered_plan(evidence, initial_records, with_model=True)
    assert plan.cohort.inclusion[0].concept_id == declared
