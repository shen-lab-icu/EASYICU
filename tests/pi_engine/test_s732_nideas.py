from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest

from easyicu.pi_engine import tools_ideas
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.bibliographic_metadata import CitationRecord
from easyicu.research_agent.discovery.idea_mining_feasibility_tier import (
    SourceItemIndex,
)
from easyicu.research_agent.discovery.idea_mining_funnel import _coerce_citation
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient

SCHEMA_PATH = Path(__file__).resolve().parent / "fixtures" / "evidence.schema.json"
SYN_ABSTRACT = (
    "Early Biomarker Alpha Elevation predicts Event Beta in synthetic cohort."
)
SYN_SIGNAL: dict[str, Any] = {
    "population": "Synthetic adult widget cohort",
    "exposure": "Elevated biomarker alpha in first 24h",
    "comparator_or_unit": "Elevated versus normal biomarker alpha",
    "outcome": "Binary event beta between hours 24 and 48",
    "time_zero": "Cohort entry (hour 0)",
    "exposure_window_hours": [0, 24],
    "outcome_window_hours": [24, 48],
    "direction": "higher",
    "estimand": "age_sex_adjusted_logistic_or",
}
SYN_TOPIC = f"Synthetic widget question. {json.dumps(SYN_SIGNAL)}"


class _SynSearch:
    def search(
        self, query: str, *, max_results: int = 10, **kwargs: Any
    ) -> list[dict[str, Any]]:
        return [
            {
                "key": "syn_1",
                "pmid": "801",
                "title": "Synthetic Widget Study",
                "venue": "SynJ",
                "year": "2026",
                "abstract": SYN_ABSTRACT,
            }
        ]


def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(
        json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    )


def _run(
    tmp_path: Path,
    quote: str,
    *,
    avail_probe: Any = None,
    feas_probe: Any = None,
    dbs: list[str] | None = None,
    extra_src: dict[str, Any] | None = None,
    citation_key="syn_1",
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = [
        {
            "citation_key": citation_key,
            "population": SYN_SIGNAL["population"],
            "exposure_or_predictor": "biomarker_alpha",
            "outcome": "event_beta",
            "rationale": "Synthetic rationale.",
            "source_quote": quote,
            "analysis_family": "association",
            "exposure_core_concept": "biomarker_alpha",
            "outcome_core_concept": "event_beta",
        }
    ]
    src: dict[str, Any] = {
        "llm": ScriptedMockLLMClient([json.dumps(payload)], repeat_last=True),
        "search_client": _SynSearch(),
        "available_concepts": ["biomarker_alpha", "event_beta", "age", "sex"],
        "outcome_determinability": {"event_beta": "known_0_1"},
        "engine_commit_sha": "abcdef12",
    }
    if avail_probe is not None:
        src["availability_probe"] = avail_probe
    if feas_probe is not None:
        src["feasibility_probe"] = feas_probe
    src.update(extra_src or {})
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    ctx = ToolContext(
        workspace=tmp_path,
        session_id="s1",
        run_id="r1",
        guard_log=tmp_path / "guard.jsonl",
        config=EngineConfig(engine="pi"),
        source=src,
    )
    res = dispatch(
        "pe_ideas_generate",
        {
            "topic": SYN_TOPIC,
            "seed": 7,
            "arm": "full",
            "databases": dbs if dbs is not None else ["MIMIC-IV", "eICU-CRD"],
        },
        ctx,
    )
    assert res["status"] == "ok" and res["guard"] == "passed"
    ev = json.loads(
        (tmp_path / res["data"]["evidence_path"]).read_text(encoding="utf-8")
    )
    _validator().validate(ev)
    return res, ev


def test_row101_verbatim_quote_case_and_whitespace(tmp_path: Path) -> None:
    res_ok, ev_ok = _run(tmp_path / "ok", "Early   Biomarker\nAlpha Elevation")
    assert len(ev_ok["ideas"]) == 1
    chk_ok = res_ok["data"]["idea_checks"][ev_ok["ideas"][0]["idea_id"]]
    assert chk_ok["quote_verified"] is True and chk_ok["quote_reason"] == "ok"

    res_case, ev_case = _run(tmp_path / "case", "early biomarker alpha elevation")
    assert len(ev_case["ideas"]) == 1
    chk_case = res_case["data"]["idea_checks"][ev_case["ideas"][0]["idea_id"]]
    assert (
        chk_case["quote_verified"] is False
        and chk_case["quote_reason"] == "case_mismatch"
    )


def test_row101_claim_quote_check_keeps_unverified_claim(tmp_path: Path) -> None:
    def _avail(**kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "database": "MIMIC-IV",
                "construct": "exposure",
                "status": "available",
                "evidence": "ok",
                "citation_key": "syn_1",
                "source_quote": "Biomarker Alpha Elevation",
            },
            {
                "database": "MIMIC-IV",
                "construct": "outcome",
                "status": "available",
                "evidence": "bad",
                "citation_key": "syn_1",
                "source_quote": "fabricated phrase absent",
            },
        ]

    res, ev = _run(tmp_path / "claims", "Biomarker Alpha Elevation", avail_probe=_avail)
    assert len(ev["ideas"][0]["availability_claims"]) == 2
    c_chks = res["data"]["idea_checks"][ev["ideas"][0]["idea_id"]]["claim_quote_checks"]
    assert c_chks["MIMIC-IV:exposure"] == {"quote_verified": True, "quote_reason": "ok"}
    assert c_chks["MIMIC-IV:outcome"] == {
        "quote_verified": False,
        "quote_reason": "quote_not_found",
    }

    direct: dict[str, dict[str, Any]] = {}
    kept = tools_ideas._clean_claims(
        [
            {
                "database": "MIMIC-IV",
                "construct": "eligibility",
                "status": "available",
                "evidence": "x",
                "citation_key": "syn_1",
                "source_quote": "",
            },
            {
                "database": "eICU-CRD",
                "construct": "adjustment",
                "status": "available",
                "evidence": "y",
                "citation_key": "missing_key",
                "source_quote": "any",
            },
        ],
        {"MIMIC-IV", "eICU-CRD"},
        {"syn_1": SYN_ABSTRACT},
        direct,
    )
    assert len(kept) == 2
    assert direct["MIMIC-IV:eligibility"]["quote_reason"] == "missing_quote"
    assert direct["eICU-CRD:adjustment"]["quote_reason"] == "missing_source"


def test_row100_workflow_checks_target_db_and_feasibility_probe(tmp_path: Path) -> None:
    def _avail_ok(**kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "database": "MIMIC-IV",
                "construct": "exposure",
                "status": "available",
                "evidence": "ok",
            }
        ]

    def _feas_ok(**kwargs: Any) -> dict[Any, Any]:
        return {
            "biomarker_alpha": {
                "joint_fraction_complete": 0.9,
                "n_joint_complete": 120,
                "denominator_n": 140,
                "source": "syn_probe",
            }
        }

    res_ok, ev_ok = _run(
        tmp_path / "wf_ok",
        "Biomarker Alpha Elevation",
        avail_probe=_avail_ok,
        feas_probe=_feas_ok,
    )
    wf_ok = res_ok["data"]["idea_checks"][ev_ok["ideas"][0]["idea_id"]]
    assert len(ev_ok["ideas"]) == 1 and wf_ok["target_databases"] == ["MIMIC-IV"]
    assert (
        wf_ok["feasibility_probed"] is True
        and wf_ok["workflow_ok"] is True
        and wf_ok["workflow_issues"] == []
    )

    def _avail_bad(**kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "database": "OTHER-DB",
                "construct": "exposure",
                "status": "available",
                "evidence": "x",
            }
        ]

    res_bad, ev_bad = _run(
        tmp_path / "wf_bad",
        "Biomarker Alpha Elevation",
        avail_probe=_avail_bad,
        dbs=["MIMIC-IV"],
    )
    wf_bad = res_bad["data"]["idea_checks"][ev_bad["ideas"][0]["idea_id"]]
    assert (
        len(ev_bad["ideas"]) == 1
        and wf_bad["target_databases"] == []
        and wf_bad["feasibility_probed"] is False
    )
    assert wf_bad["workflow_ok"] is False and wf_bad["workflow_issues"] == [
        "missing_target_db",
        "missing_feasibility_probe",
    ]
    res_empty, ev_empty = _run(
        tmp_path / "wf_empty", "Biomarker Alpha Elevation", dbs=[]
    )
    wf_empty = res_empty["data"]["idea_checks"][ev_empty["ideas"][0]["idea_id"]]
    assert (
        wf_empty["target_databases"] == []
        and "missing_target_db" in wf_empty["workflow_issues"]
    )


def test_fix1_attributable_text_and_excerpt_boundaries(tmp_path: Path) -> None:
    blank = [
        {
            "key": "syn_1",
            "pmid": "801",
            "title": "Synthetic Widget Study",
            "venue": "SynJ",
            "year": "2026",
            "abstract": "",
            "relevance": "Meta note",
        }
    ]
    for tag, q in (
        ("blank_title", "Synthetic Widget Study"),
        ("meta_seam", "Synthetic Widget Study SynJ"),
        ("meta_note", "Meta note"),
    ):
        res, ev = _run(
            tmp_path / tag, q, extra_src={"search_client": lambda *_a, **_kw: blank}
        )
        assert (
            len(ev["ideas"]) == 1
            and res["data"]["idea_checks"][ev["ideas"][0]["idea_id"]]["quote_reason"]
            == "missing_source"
        )
    res_dj, ev_dj = _run(
        tmp_path / "disjoint",
        "gap. Second",
        extra_src={
            "text_client": lambda *_a, **_kw: (
                "First limitation gap.\n\nSecond limitation gap."
            )
        },
    )
    assert (
        res_dj["data"]["idea_checks"][ev_dj["ideas"][0]["idea_id"]]["quote_reason"]
        == "quote_not_found"
    )
    res_ok, ev_ok = _run(
        tmp_path / "contig",
        "First limitation gap.",
        extra_src={
            "text_client": lambda *_a, **_kw: (
                "First limitation gap.\n\nSecond limitation gap."
            )
        },
    )
    assert (
        res_ok["data"]["idea_checks"][ev_ok["ideas"][0]["idea_id"]]["quote_reason"]
        == "ok"
    )


def test_fix2_bound_source_wins_over_inline_source_text(tmp_path: Path) -> None:
    rows = [
        {
            "database": "MIMIC-IV",
            "construct": "exposure",
            "status": "available",
            "evidence": "a",
            "citation_key": "syn_1",
            "source_quote": "inline lie",
            "source_text": "inline lie",
        },
        {
            "database": "MIMIC-IV",
            "construct": "outcome",
            "status": "available",
            "evidence": "b",
            "citation_key": "unbound",
            "source_quote": "inline lie",
            "source_text": "inline lie",
        },
        {
            "database": "eICU-CRD",
            "construct": "eligibility",
            "status": "available",
            "evidence": "c",
            "source_quote": "inline lie",
            "source_text": "inline lie",
        },
    ]
    res, ev = _run(
        tmp_path / "inline", "Biomarker Alpha Elevation", avail_probe=lambda **kw: rows
    )
    assert len(ev["ideas"][0]["availability_claims"]) == 3
    cc = res["data"]["idea_checks"][ev["ideas"][0]["idea_id"]]["claim_quote_checks"]
    assert cc["MIMIC-IV:exposure"] == {
        "quote_verified": False,
        "quote_reason": "quote_not_found",
    }
    assert cc["MIMIC-IV:outcome"] == {
        "quote_verified": False,
        "quote_reason": "missing_source",
    }
    assert cc["eICU-CRD:eligibility"] == {
        "quote_verified": False,
        "quote_reason": "missing_source",
    }


def test_fix3_per_citation_text_read_error_continues(tmp_path: Path) -> None:
    recs = [
        {
            "key": "syn_1",
            "pmid": "801",
            "title": "Study One",
            "venue": "SynJ",
            "year": "2026",
            "abstract": SYN_ABSTRACT,
        },
        {
            "key": "syn_2",
            "pmid": "802",
            "title": "Study Two",
            "venue": "SynJ",
            "year": "2026",
            "abstract": "Other.",
        },
    ]

    def _tc(cit: Any, **kw: Any) -> str:
        if cit.key == "syn_1":
            raise OSError("unreadable synthetic text")
        return "Second limitation gap excerpt."

    items = [
        {
            "citation_key": k,
            "population": SYN_SIGNAL["population"],
            "exposure_or_predictor": p,
            "outcome": "event_beta",
            "rationale": "R.",
            "source_quote": q,
            "analysis_family": "association",
            "exposure_core_concept": "biomarker_alpha",
            "outcome_core_concept": "event_beta",
        }
        for k, p, q in (
            ("syn_1", "biomarker_alpha", "Biomarker Alpha Elevation"),
            ("syn_2", "biomarker_alpha_two", "Second limitation gap excerpt."),
        )
    ]
    res, ev = _run(
        tmp_path / "oserr",
        "unused",
        extra_src={
            "search_client": lambda q, **kw: recs,
            "text_client": _tc,
            "llm": ScriptedMockLLMClient([json.dumps(items)], repeat_last=True),
        },
    )
    assert len(ev["ideas"]) == 2
    by_pmid = {
        i["cited_pmids"][0]: res["data"]["idea_checks"][i["idea_id"]]["quote_reason"]
        for i in ev["ideas"]
    }
    assert by_pmid == {"801": "missing_source", "802": "ok"}


def test_fix4_probe_provenance_rejects_tier_catalog_and_false(tmp_path: Path) -> None:
    res, ev = _run(
        tmp_path / "tier_only",
        "Biomarker Alpha Elevation",
        avail_probe=lambda **kw: [
            {
                "database": "MIMIC-IV",
                "construct": "exposure",
                "status": "available",
                "evidence": "ok",
            }
        ],
        extra_src={"source_item_index": SourceItemIndex([])},
    )
    wf = res["data"]["idea_checks"][ev["ideas"][0]["idea_id"]]
    assert (
        ev["ideas"][0]["feasibility_tier"] == "executable"
        and wf["feasibility_probed"] is False
        and wf["feasibility_tier_only"] is True
    )
    assert wf["workflow_ok"] is False and wf["workflow_issues"] == [
        "missing_feasibility_probe",
        "tier_only_feasibility",
    ]
    for df in (
        {"coverage_source": False, "n_joint_complete": False, "denominator_n": False},
        {"coverage_source": "variable_missingness"},
    ):
        c = tools_ideas._check_workflow(
            [{"database": "MIMIC-IV"}],
            {"MIMIC-IV"},
            SimpleNamespace(database_feasibility=df, feasibility_tier=None),
        )
        assert c["feasibility_probed"] is False and c["workflow_ok"] is False


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("pubmed", "ok"),
        ("relevance", "missing_source"),
        ("keyless", "ok"),
        ("generator", "ok"),
        ("paragraph", "ok"),
        ("retained", "ok"),
        ("discarded", "quote_not_found"),
        ("failed", "missing_source"),
    ],
)
def test_search_abstracts(tmp_path, mode, reason):
    early, late = "Early Biomarker Alpha Elevation", "Discarded abstract text"
    abstract = "Early Biomarker\n\nAlpha Elevation" if mode == "paragraph" else early
    record = dict(
        title=f"{early}. {late}.", year="2026", venue="SynJ", abstract=abstract
    )
    if mode != "keyless":
        record["key"] = "syn_1"
    key = _coerce_citation(record).key
    if mode in {"pubmed", "relevance"}:
        prefix = "Study-design excerpt: " if mode == "pubmed" else "Metadata: "
        record = CitationRecord(
            title=record["title"],
            year=record["year"],
            venue=record["venue"],
            key=key,
            relevance=prefix + early,
        )
    text_reads = []

    def search(*args, **kwargs):
        candidate = (
            {**record, "abstract": late}
            if text_reads and mode in {"retained", "discarded"}
            else record
        )
        return iter([candidate]) if mode == "generator" else [candidate]

    def text_client(citation, route):
        text_reads.append(route)
        if mode == "failed" and len(text_reads) == 1:
            raise OSError("unreadable synthetic text")
        return ""

    tc = text_client if mode in {"retained", "discarded", "failed"} else None
    res, ev = _run(
        tmp_path,
        late if mode == "discarded" else early,
        extra_src={"search_client": search, "text_client": tc},
        citation_key=key,
    )
    assert not text_reads or len(text_reads) > 1
    assert len(ev["ideas"]) == 1
    assert (
        res["data"]["idea_checks"][ev["ideas"][0]["idea_id"]]["quote_reason"] == reason
    )
