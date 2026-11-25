from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import jsonschema
import pytest

from easyicu.pi_engine import ideas_cli, tools_ideas
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import all_tools, catalog, dispatch
from easyicu.research_agent.discovery.idea_mining_feasibility_tier import SourceItemIndex
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient

SCHEMA_PATH = Path(__file__).resolve().parent / "fixtures" / "evidence.schema.json"
MODEL_REV = "gpt-6-luna-2026-11-01"
COMMIT_SHA = "bdeb229e4"


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


PILOT_FIXTURES = (
    {
        "seed": 101,
        "name": "Enteral nutrition",
        "exposure_concept": "enteral_nutrition",
        "outcome_concept": "feeding_intolerance",
        "pmid": "901",
        "source_title": "Enteral dose and feeding intolerance",
        "source_quote": "initiation of any enteral nutrition by ICU hour 24 versus none",
        "source_text": (
            "An observational study of adults on their first ICU stay compared "
            "initiation of any enteral nutrition by ICU hour 24 versus none for "
            "feeding intolerance through hour 48."
        ),
        "signal": {
            "population": "Adults on their first ICU stay",
            "exposure": "Start any enteral nutrition by ICU hour 24",
            "comparator_or_unit": "Start versus receive no enteral nutrition by ICU hour 24",
            "outcome": "Binary feeding intolerance documented after hour 24 through hour 48",
            "time_zero": "ICU admission (hour 0)",
            "exposure_window_hours": [0, 24],
            "outcome_window_hours": [24, 48],
            "direction": "higher",
            "estimand": "age_sex_adjusted_logistic_or",
        },
        "expected_tier": "executable",
        "available_concepts": ["enteral_nutrition", "feeding_intolerance", "age", "sex"],
        "source_items": [],
        "claims": [
            {"database": "MIMIC-IV", "construct": "eligibility", "status": "available", "evidence": "first ICU stay"},
            {"database": "MIMIC-IV", "construct": "exposure", "status": "available", "evidence": "first-24h feed"},
            {"database": "MIMIC-IV", "construct": "outcome", "status": "available", "evidence": "intolerance flag"},
            {"database": "MIMIC-IV", "construct": "adjustment", "status": "available", "evidence": "age and sex"},
            {"database": "eICU-CRD", "construct": "eligibility", "status": "available", "evidence": "first ICU stay"},
            {"database": "eICU-CRD", "construct": "exposure", "status": "available", "evidence": "first-24h feed"},
            {"database": "eICU-CRD", "construct": "outcome", "status": "available", "evidence": "intolerance flag"},
            {"database": "eICU-CRD", "construct": "adjustment", "status": "available", "evidence": "age and sex"},
        ],
    },
    {
        "seed": 102,
        "name": "Temperature management",
        "exposure_concept": "esophageal_temperature",
        "outcome_concept": "shivering",
        "pmid": "902",
        "source_title": "Esophageal temperature burden in adult ICU stays",
        "source_quote": "esophageal temperature burden outside target in the first 24 ICU hours",
        "source_text": (
            "An observational association study of adults on their first ICU stay "
            "examined esophageal temperature burden outside target in the first 24 ICU hours "
            "and subsequent shivering through hour 48."
        ),
        "signal": {
            "population": "Adults on their first ICU stay",
            "exposure": "Esophageal temperature burden outside target in the first 24 ICU hours",
            "comparator_or_unit": "Per degree-hour of esophageal temperature burden outside target",
            "outcome": "Binary shivering documented after hour 24 through hour 48",
            "time_zero": "ICU admission (hour 0)",
            "exposure_window_hours": [0, 24],
            "outcome_window_hours": [24, 48],
            "direction": "higher",
            "estimand": "age_sex_adjusted_logistic_or",
        },
        "expected_tier": "T3_not_in_db",
        "available_concepts": ["shivering", "age", "sex"],
        "source_items": [
            {"itemid": 1, "label": "Skin surface probe", "table": "chartevents", "category": "vitals"}
        ],
        "claims": [
            {"database": "MIMIC-IV", "construct": "eligibility", "status": "available", "evidence": "first ICU stay"},
            {"database": "MIMIC-IV", "construct": "exposure", "status": "absent", "evidence": "skin surface only"},
            {"database": "MIMIC-IV", "construct": "outcome", "status": "available", "evidence": "shivering"},
            {"database": "MIMIC-IV", "construct": "adjustment", "status": "available", "evidence": "age and sex"},
            {"database": "eICU-CRD", "construct": "eligibility", "status": "available", "evidence": "first ICU stay"},
            {"database": "eICU-CRD", "construct": "exposure", "status": "absent", "evidence": "skin surface only"},
            {"database": "eICU-CRD", "construct": "outcome", "status": "available", "evidence": "shivering"},
            {"database": "eICU-CRD", "construct": "adjustment", "status": "available", "evidence": "age and sex"},
        ],
    },
)


def _topic_for(fx: dict[str, Any]) -> str:
    return f"{fx['name']}. Submit one synthetic observational idea. Use this exact primary_signal object: {_canonical(fx['signal'])}"


def _validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def _stub_llm(payload: Any) -> ScriptedMockLLMClient:
    llm = ScriptedMockLLMClient([json.dumps(payload)], repeat_last=True)
    llm.model_version = MODEL_REV  # type: ignore[attr-defined]
    return llm


class _StubSearchClient:
    def __init__(self, fx: dict[str, Any], *, include_pmid: bool = True) -> None:
        self.fx = fx
        self.include_pmid = include_pmid
        self.calls = 0

    def search(self, query: str, *, max_results: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls += 1
        rec: dict[str, Any] = {
            "key": f"stub_{self.fx['seed']}",
            "title": self.fx["source_title"],
            "venue": "Synthetic ICU Review",
            "year": "2025",
            "abstract": self.fx["source_text"],
        }
        if self.include_pmid:
            rec["pmid"] = self.fx["pmid"]
        return [rec]


def _full_llm_payload(fx: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "citation_key": f"stub_{fx['seed']}",
            "population": fx["signal"]["population"],
            "exposure_or_predictor": fx["exposure_concept"],
            "outcome": fx["outcome_concept"],
            "rationale": f"Synthetic rationale for {fx['name']}.",
            "source_quote": fx["source_title"],
            "analysis_family": "association",
            "exposure_core_concept": fx["exposure_concept"],
            "outcome_core_concept": fx["outcome_concept"],
        }
    ]


def _topic_only_llm_payload(fx: dict[str, Any], *, hallucinate: bool = False) -> dict[str, Any]:
    idea: dict[str, Any] = {
        "idea_id": f"topic-only-{fx['seed']}-1",
        "title": f"{fx['name']} synthetic proposal",
        "rationale": f"Topic-only rationale for {fx['name']}.",
        "material_differentiator": f"Topic-only differentiator for {fx['name']}.",
        "primary_signal": fx["signal"],
    }
    if hallucinate:
        idea["cited_pmids"] = ["999"]
        idea["availability_claims"] = [
            {"database": "MIMIC-IV", "construct": "exposure", "status": "available", "evidence": "invented"}
        ]
        idea["go_no_go"] = "recommend"
        idea["feasibility_tier"] = "executable"
    return {"ideas": [idea]}


def _make_ctx(tmp_path: Path, source: dict[str, Any], config: EngineConfig | None = None) -> ToolContext:
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    return ToolContext("sess-pm8", "run-pm8", tmp_path, source, config or EngineConfig(engine="pi"), tmp_path / "guard_log.jsonl")


@pytest.mark.parametrize("fx", PILOT_FIXTURES, ids=["enteral_nutrition", "temperature_management"])
def test_schema_validates_both_arms_on_pilot_fixtures(tmp_path: Path, fx: dict[str, Any]) -> None:
    validator = _validator()
    topic = _topic_for(fx)
    search = _StubSearchClient(fx)
    probe_calls: list[dict[str, Any]] = []

    def _feas_probe(**kwargs: Any) -> dict[Any, Any]:
        probe_calls.append(dict(kwargs))
        return {
            (fx["exposure_concept"], fx["outcome_concept"]): {
                "joint_fraction_complete": 0.9,
                "n_joint_complete": 200,
                "denominator_n": 220,
                "source": "synthetic_probe",
            }
        }

    def _avail_probe(**kwargs: Any) -> list[dict[str, Any]]:
        return list(fx["claims"])

    def _df_feas(*, concepts: Any, databases: Any) -> dict[str, Any]:
        return {"cross_database_feasibility": {db: {"all_available": True} for db in databases}}

    full_source = {
        "llm": _stub_llm(_full_llm_payload(fx)),
        "search_client": search,
        "available_concepts": fx["available_concepts"],
        "outcome_determinability": {fx["outcome_concept"]: "known_0_1"},
        "predictor_concepts": [fx["exposure_concept"]],
        "outcome_concepts": [fx["outcome_concept"]],
        "data_first_feasibility_fn": _df_feas,
        "feasibility_probe": _feas_probe,
        "availability_probe": _avail_probe,
        "source_item_index": SourceItemIndex(fx["source_items"]),
        "engine_commit_sha": COMMIT_SHA,
    }
    ctx_full = _make_ctx(tmp_path / "full", full_source)
    res_full = dispatch(
        "pe_ideas_generate",
        {"topic": topic, "seed": fx["seed"], "arm": "full", "databases": ["MIMIC-IV", "eICU-CRD"]},
        ctx_full,
    )
    assert res_full["status"] == "ok"
    assert res_full["guard"] == "passed"
    assert res_full["data"]["engine_commit_sha"] == COMMIT_SHA
    assert res_full["data"]["model_version"] == MODEL_REV
    assert search.calls >= 1

    ev_full_path = ctx_full.workspace / res_full["data"]["evidence_path"]
    assert ev_full_path == ctx_full.workspace / "results" / "ideas" / f"full-{fx['seed']}.json"
    ev_full = json.loads(ev_full_path.read_text(encoding="utf-8"))
    validator.validate(ev_full)
    assert ev_full["backbone"] == "gpt-6-luna"
    assert COMMIT_SHA in ev_full["model_version"]
    assert MODEL_REV in ev_full["model_version"]
    assert len(ev_full["ideas"]) == 1
    assert ev_full["ideas"][0]["cited_pmids"] == [fx["pmid"]]
    assert ev_full["ideas"][0]["feasibility_tier"] == fx["expected_tier"]
    assert len(ev_full["ideas"][0]["availability_claims"]) == 8

    # Topic-only arm via headless CLI (using the same registry.dispatch path)
    req_file = tmp_path / f"topic-only-{fx['seed']}.request.json"
    out_file = tmp_path / f"topic-only-{fx['seed']}.json"
    req_file.write_text(json.dumps({"topic": topic, "seed": fx["seed"]}), encoding="utf-8")
    rc = ideas_cli.main(
        ["--request", str(req_file), "--out", str(out_file)],
        source_overrides={"llm": _stub_llm(_topic_only_llm_payload(fx)), "engine_commit_sha": COMMIT_SHA},
    )
    assert rc == 0
    ev_to = json.loads(out_file.read_text(encoding="utf-8"))
    validator.validate(ev_to)
    assert ev_to["model_version"] == ev_full["model_version"]
    assert len(ev_to["ideas"]) == 1
    assert ev_to["ideas"][0]["cited_pmids"] == []
    assert ev_to["ideas"][0]["availability_claims"] == []
    assert ev_to["ideas"][0]["go_no_go"] is None
    assert ev_to["ideas"][0]["feasibility_tier"] is None


def test_topic_only_makes_no_retrieval_or_data_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("retrieval or data step must not be called in topic_only arm")

    monkeypatch.setattr(tools_ideas, "fetch_literature_funnel_source_materials", _boom)
    monkeypatch.setattr(tools_ideas, "generate_data_first_candidates", _boom)
    monkeypatch.setattr(tools_ideas, "run_idea_mining_dry_run", _boom)
    monkeypatch.setattr(tools_ideas, "load_concept_catalog", _boom)

    class _TripwireSearch:
        def search(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("search_client.search must not be called in topic_only arm")

    for fx in PILOT_FIXTURES:
        source = {
            "llm": _stub_llm(_topic_only_llm_payload(fx)),
            "search_client": _TripwireSearch(),
            "feasibility_probe": _boom,
            "availability_probe": _boom,
            "data_first_feasibility_fn": _boom,
            "engine_commit_sha": COMMIT_SHA,
        }
        ctx = _make_ctx(tmp_path / f"to_{fx['seed']}", source)
        res = dispatch("pe_ideas_generate", {"topic": _topic_for(fx), "seed": fx["seed"], "arm": "topic_only"}, ctx)
        assert res["status"] == "ok"
        ev = json.loads((ctx.workspace / res["data"]["evidence_path"]).read_text(encoding="utf-8"))
        _validator().validate(ev)


def test_disabled_tool_groups_hides_ideas_tool(tmp_path: Path) -> None:
    enabled_cfg = EngineConfig(engine="pi")
    assert any(t.name == "pe_ideas_generate" and t.group == "ideas" for t in all_tools(enabled_cfg))
    assert any(entry["name"] == "pe_ideas_generate" for entry in catalog(enabled_cfg))

    disabled_cfg = EngineConfig.model_validate({"engine": "pi", "disabled_tool_groups": ["ideas"]})
    assert all(t.name != "pe_ideas_generate" for t in all_tools(disabled_cfg))
    assert all(entry["name"] != "pe_ideas_generate" for entry in catalog(disabled_cfg))

    ctx = _make_ctx(tmp_path, {"llm": _stub_llm(_topic_only_llm_payload(PILOT_FIXTURES[0]))}, disabled_cfg)
    res = dispatch(
        "pe_ideas_generate",
        {"topic": _topic_for(PILOT_FIXTURES[0]), "seed": 101, "arm": "topic_only"},
        ctx,
    )
    assert res["status"] == "error"
    assert not (ctx.workspace / "results" / "ideas").exists()


def test_unknown_fields_are_null_not_invented(tmp_path: Path) -> None:
    fx = PILOT_FIXTURES[0]
    # 1. topic_only must discard hallucinated PMIDs, availability, go_no_go, and tier
    ctx_to = _make_ctx(
        tmp_path / "to_halluc",
        {"llm": _stub_llm(_topic_only_llm_payload(fx, hallucinate=True)), "engine_commit_sha": COMMIT_SHA},
    )
    res_to = dispatch("pe_ideas_generate", {"topic": _topic_for(fx), "seed": fx["seed"], "arm": "topic_only"}, ctx_to)
    assert res_to["status"] == "ok"
    ev_to = json.loads((ctx_to.workspace / res_to["data"]["evidence_path"]).read_text(encoding="utf-8"))
    _validator().validate(ev_to)
    idea_to = ev_to["ideas"][0]
    assert idea_to["cited_pmids"] == []
    assert idea_to["availability_claims"] == []
    assert idea_to["go_no_go"] is None
    assert idea_to["feasibility_tier"] is None

    # 2. full arm with no PMIDs, no availability_probe, and no source_item_index must not invent them
    ctx_full = _make_ctx(
        tmp_path / "full_unknown",
        {
            "llm": _stub_llm(_full_llm_payload(fx)),
            "search_client": _StubSearchClient(fx, include_pmid=False),
            "available_concepts": fx["available_concepts"],
            "engine_commit_sha": COMMIT_SHA,
        },
    )
    res_full = dispatch("pe_ideas_generate", {"topic": _topic_for(fx), "seed": fx["seed"], "arm": "full"}, ctx_full)
    assert res_full["status"] == "ok"
    ev_full = json.loads((ctx_full.workspace / res_full["data"]["evidence_path"]).read_text(encoding="utf-8"))
    _validator().validate(ev_full)
    idea_full = ev_full["ideas"][0]
    assert idea_full["cited_pmids"] == []
    assert idea_full["availability_claims"] == []
    assert idea_full["feasibility_tier"] is None


def test_guard_blocks_unsafe_availability_probe(tmp_path: Path) -> None:
    fx = PILOT_FIXTURES[0]

    def _unsafe_avail_probe(**kwargs: Any) -> list[dict[str, Any]]:
        return [{"database": "MIMIC-IV", "construct": "exposure", "status": "available", "stay_id": "PLACEHOLDER_ID"}]

    def _small_cell_feas_probe(**kwargs: Any) -> dict[Any, Any]:
        return {
            (fx["exposure_concept"], fx["outcome_concept"]): {
                "joint_fraction_complete": 0.5,
                "n_joint_complete": 5,
                "denominator_n": 100,
                "source": "small_cell_probe",
            }
        }

    ctx = _make_ctx(
        tmp_path / "guarded",
        {
            "llm": _stub_llm(_full_llm_payload(fx)),
            "search_client": _StubSearchClient(fx),
            "available_concepts": fx["available_concepts"],
            "outcome_determinability": {fx["outcome_concept"]: "known_0_1"},
            "feasibility_probe": _small_cell_feas_probe,
            "availability_probe": _unsafe_avail_probe,
            "engine_commit_sha": COMMIT_SHA,
        },
    )
    res = dispatch("pe_ideas_generate", {"topic": _topic_for(fx), "seed": fx["seed"], "arm": "full"}, ctx)
    assert res["status"] == "ok"
    ev = json.loads((ctx.workspace / res["data"]["evidence_path"]).read_text(encoding="utf-8"))
    _validator().validate(ev)
    assert ev["ideas"][0]["availability_claims"] == []
    guard_lines = [json.loads(line) for line in ctx.guard_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    statuses = {entry["tool"]: entry["status"] for entry in guard_lines}
    assert statuses.get("pe_ideas_generate:availability_claims") == "blocked"
    assert statuses.get("pe_ideas_generate:availability_probe") == "redacted"


def test_headless_cli_module_entry_respects_disabled_group(tmp_path: Path) -> None:
    fx = PILOT_FIXTURES[0]
    req_file = tmp_path / "full-101.request.json"
    out_file = tmp_path / "full-101.json"
    req_file.write_text(json.dumps({"topic": _topic_for(fx), "seed": fx["seed"]}), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "easyicu.pi_engine.ideas_cli",
            "--request",
            str(req_file),
            "--out",
            str(out_file),
            "--config-json",
            json.dumps({"engine": "pi", "disabled_tool_groups": ["ideas"]}),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    assert not out_file.exists()

