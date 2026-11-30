"""Tests for read-only concept category, alias, and per-DB clinical definition projection."""

from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine import concept_projection as cp, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.concept_catalog import ConceptCatalog


def _ctx(tmp_path, db="miiv"):
    cfg = EngineConfig(engine="pi")
    return ToolContext("s", "r", tmp_path, {"database": db}, cfg, tmp_path / "g.jsonl")


@pytest.mark.parametrize(
    ("query", "expected_key", "expected_cat"),
    [
        ("noradrenaline", "norepi_rate", "medications"),
        ("adrenaline", "epi_rate", "medications"),
        ("frusemide", "loop_diuretic", "medications"),
        ("UCR", "bun_creatinine_ratio", "renal"),
        ("  PF-Ratio  ", "pafi", "respiratory"),
        ("argipressin", "adh_rate", "medications"),
        ("neosynephrine", "phn_rate", "medications"),
        ("dobutrex", "dobu_rate", "medications"),
        ("acute renal failure", "kdigo_aki", "renal"),
    ],
)
def test_search_alias_expansion_and_category(
    tmp_path, query, expected_key, expected_cat
):
    res = dispatch("pe_concepts_search", {"query": query, "limit": 5}, _ctx(tmp_path))
    assert (res["status"], res["guard"]) == ("ok", "passed")
    concepts = res["data"]["concepts"]
    assert expected_key in concepts and len(concepts) <= 5
    row = concepts[expected_key]
    assert row["category"] == expected_cat
    assert isinstance(row["aliases"], list) and row["aliases"]


def test_search_limit_construct_strategy_and_punctuation_query(tmp_path):
    ctx = _ctx(tmp_path)
    lim = dispatch("pe_concepts_search", {"query": "noradrenaline", "limit": 1}, ctx)
    assert (lim["status"], lim["guard"]) == ("ok", "passed")
    assert list(lim["data"]["concepts"]) == ["norepi_rate"]

    punct = dispatch("pe_concepts_search", {"query": "!!!"}, ctx)
    assert (punct["status"], punct["guard"]) == ("ok", "passed")
    assert punct["data"]["concepts"] == {}

    args = {"query": "rass", "strategy": "construct_answerability"}
    c = dispatch("pe_concepts_search", args, ctx)
    assert (c["status"], c["guard"]) == ("ok", "passed")
    assert "concepts" not in c["data"] and c["data"]["verdict"] == "needs_review"


def test_get_per_db_clinical_definition_and_demo_normalization(tmp_path):
    sic = dispatch("pe_concepts_get", {"key": "sofa2"}, _ctx(tmp_path, "sic"))
    assert (sic["status"], sic["guard"]) == ("ok", "passed")
    assert sic["data"]["category"] == "outcome"
    cd_sic = sic["data"]["clinical_definition"]
    assert cd_sic["database"] == "sic" and cd_sic["usable"] is False
    assert cd_sic["structurally_unavailable_components"] == ["sofa2_cns"]
    assert cd_sic["component_availability"]["sofa2_cns"] == "blocked"

    for raw_db in ("miiv", "miiv_demo", "  mimic_iv  "):
        res = dispatch("pe_concepts_get", {"key": "kdigo_aki"}, _ctx(tmp_path, raw_db))
        assert (res["status"], res["guard"]) == ("ok", "passed")
        cd = res["data"]["clinical_definition"]
        assert cd["database"] == "miiv" and cd["usable"] is True
        assert cd["database_conformance"] == "algorithm_golden"
        assert cd["aki_profiles"] and cd["owner_source_tables"]

    for raw_db in ("eicu", "eicu_demo"):
        res = dispatch("pe_concepts_get", {"key": "kdigo_aki"}, _ctx(tmp_path, raw_db))
        assert (res["status"], res["guard"]) == ("ok", "passed")
        cd = res["data"]["clinical_definition"]
        assert cd["database_conformance"] == "mapping_only"
        assert cd["component_availability"]["crrt_mode_input"] == "blocked"

    cd_sep = dispatch("pe_concepts_get", {"key": "sep3"}, _ctx(tmp_path))["data"][
        "clinical_definition"
    ]
    assert cd_sep["time_anchor"] == "suspected_infection_onset"
    assert cd_sep["contract"]["status"] == "source_bound_golden"
    assert cd_sep["window_defaults"]


def test_guard_unsafe_raw_aliases_filtered_and_exact_get_strict(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, "miiv")
    catalog = ConceptCatalog(
        ("norepi_rate",), {"norepi_rate": ["synth-alias", "2026-07-17", ""]}
    )
    monkeypatch.setattr(cp.cat, "load_concept_catalog", lambda: catalog)
    cp._catalog.cache_clear()
    try:
        hit = dispatch("pe_concepts_search", {"query": "synth alias"}, ctx)
        assert (hit["status"], hit["guard"]) == ("ok", "passed")
        assert hit["data"]["concepts"]["norepi_rate"]["aliases"] == ["synth-alias"]
        miss = dispatch("pe_concepts_search", {"query": "ynth"}, ctx)
        assert miss["data"]["concepts"] == {}
    finally:
        cp._catalog.cache_clear()

    # pe_concepts_get remains exact and never silently resolves an alias key.
    assert (
        dispatch("pe_concepts_get", {"key": "noradrenaline"}, ctx)["status"] == "error"
    )


def test_read_only_no_patient_rows_and_malformed_inputs(tmp_path, monkeypatch):
    def _forbid(*_a, **_kw):
        pytest.fail("concept projection must never read patient rows")

    monkeypatch.setattr(pq, "read_table", _forbid)
    monkeypatch.setattr(tools_data, "PatientFilter", _forbid)
    ctx = _ctx(tmp_path, "miiv")
    r1 = dispatch("pe_concepts_search", {"query": "noradrenaline"}, ctx)
    r2 = dispatch("pe_concepts_get", {"key": "sep3_sofa1"}, ctx)
    assert r1["status"] == "ok" and r2["data"]["category"] == "outcome"

    # Malformed / None / unknown-DB inputs return typed ToolResult without crashing.
    bad = ToolResult.model_construct(status="ok", summary="ok", data=None)
    assert cp.project_concept_result("pe_concepts_get", None, ctx, bad) is bad
    blank = ToolResult(
        status="ok", summary="ok", data={"key": "  ", "database": "miiv"}
    )
    assert cp.project_concept_result("pe_concepts_get", None, ctx, blank) is blank
    unk = ToolResult(
        status="ok", summary="ok", data={"key": "sofa2", "database": "bad"}
    )
    proj = cp.project_concept_result("pe_concepts_get", SimpleNamespace(), ctx, unk)
    assert "clinical_definition" not in proj.data and proj.data["category"] == "outcome"
    other = ToolResult(status="ok", summary="ok", data={"n": 20})
    assert cp.project_concept_result("pe_concepts_other", None, ctx, other) is other


@pytest.mark.parametrize(
    "arguments", [{}, {"query": None}, {"query": ""}, {"query": "pafi", "limit": 0}]
)
def test_search_validates_before_projecting(tmp_path, arguments, monkeypatch):
    monkeypatch.setattr(
        cp, "project_concept_result", lambda *_: pytest.fail("unexpected projection")
    )
    reply = dispatch("pe_concepts_search", arguments, _ctx(tmp_path))
    assert reply["error_code"] == "pe_invalid_arguments"
