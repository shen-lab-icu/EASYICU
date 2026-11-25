from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from easyicu.pi_engine import ideas_signals, registry
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


@pytest.fixture(autouse=True)
def _block_live_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden in unit tests.")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", None)
    monkeypatch.setattr(ideas_signals, "_MODEL_COMPLETER", None)


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        session_id="sess_im1",
        run_id="run_im1",
        workspace=tmp_path,
        source={"database": "miiv"},
        config=EngineConfig(engine="pi"),
        guard_log=tmp_path / "guard.jsonl",
    )


GUIDELINE_ABSTRACT = (
    "Sepsis resuscitation guidelines summarize hemodynamic targets. "
    "A major research gap remains unclear regarding optimal fluid-sparing vasopressor timing in septic shock."
)
REVIEW_ABSTRACT = (
    "This meta-analysis pooled recent intensive care trials. "
    "Further research is needed in 150 patients (n=150) to confirm mortality benefit across subgroups."
)
PRIOR_PUBMED_ABSTRACT = (
    "Early norepinephrine initiation in adult septic shock reduced prolonged hypotension duration. "
    "Hospital mortality remained comparable across multicenter observational cohorts."
)
MEDRXIV_ABSTRACT = (
    "Target trial emulation of early vasopressor escalation in ICU septic shock demonstrated lower renal injury."
)
CT_BRIEF_SUMMARY = (
    "Randomized clinical trial comparing early norepinephrine versus standard fluid resuscitation for 28-day mortality."
)


def _pubmed_xml(pmid: str, title: str, year: str, abstract: str, pub_type: str = "Journal Article") -> bytes:
    return (
        f"<PubmedArticleSet><PubmedArticle><MedlineCitation>"
        f"<PMID>{pmid}</PMID><Article><ArticleTitle>{title}.</ArticleTitle>"
        f"<Journal><JournalIssue><PubDate><Year>{year}</Year></PubDate></JournalIssue></Journal>"
        f"<Abstract><AbstractText>{abstract}</AbstractText></Abstract>"
        f"<PublicationTypeList><PublicationType>{pub_type}</PublicationType></PublicationTypeList>"
        f"</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
    ).encode("utf-8")


def _make_demand_fixture(captured_urls: list[str]):
    def _fetch(url: str, _timeout: float) -> bytes | None:
        captured_urls.append(url)
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if "esearch.fcgi" in url:
            term = qs.get("term", [""])[0]
            if "Practice Guideline" in term:
                return json.dumps({"esearchresult": {"count": "12", "idlist": ["90001"]}}).encode()
            if "Systematic Review" in term:
                return json.dumps({"esearchresult": {"count": "8", "idlist": ["90002"]}}).encode()
            return json.dumps({"esearchresult": {"count": "0", "idlist": []}}).encode()
        if "esummary.fcgi" in url:
            ids = qs.get("id", [""])[0].split(",")
            res = {"uids": ids}
            if "90001" in ids:
                res["90001"] = {"uid": "90001", "title": "Surviving Sepsis Guideline Update.", "pubdate": "2024 Jan", "authors": [{"name": "Smith A"}], "articleids": []}
            if "90002" in ids:
                res["90002"] = {"uid": "90002", "title": "Vasopressor Timing Systematic Review.", "pubdate": "2025 Mar", "authors": [{"name": "Lee B"}], "articleids": []}
            return json.dumps({"result": res}).encode()
        if "efetch.fcgi" in url:
            ids = qs.get("id", [""])[0]
            if "90001" in ids:
                return _pubmed_xml("90001", "Surviving Sepsis Guideline Update", "2024", GUIDELINE_ABSTRACT, "Practice Guideline")
            if "90002" in ids:
                return _pubmed_xml("90002", "Vasopressor Timing Systematic Review", "2025", REVIEW_ABSTRACT, "Systematic Review")
        if "clinicaltrials.gov/api/v2/studies" in url:
            return json.dumps({
                "totalCount": 3,
                "studies": [{
                    "protocolSection": {
                        "identificationModule": {"nctId": "NCT00001001", "briefTitle": "Early Norepinephrine in Septic Shock Trial"},
                        "statusModule": {"overallStatus": "RECRUITING", "startDateStruct": {"date": "2025-02-01"}},
                        "conditionsModule": {"conditions": ["Septic Shock"]},
                        "armsInterventionsModule": {
                            "interventions": [{"name": "Early Norepinephrine"}],
                            "armGroups": [
                                {"label": "Early Vasopressor", "type": "EXPERIMENTAL"},
                                {"label": "Standard Fluid First", "type": "ACTIVE_COMPARATOR"},
                            ],
                        },
                        "outcomesModule": {"primaryOutcomes": [{"measure": "28-day all-cause mortality"}]},
                        "descriptionModule": {"briefSummary": CT_BRIEF_SUMMARY},
                    }
                }],
            }).encode()
        return None

    return _fetch


def _make_novelty_fixture(captured_urls: list[str]):
    def _fetch(url: str, _timeout: float) -> bytes | None:
        captured_urls.append(url)
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"count": "5", "idlist": ["90003"]}}).encode()
        if "esummary.fcgi" in url:
            return json.dumps({
                "result": {
                    "uids": ["90003"],
                    "90003": {"uid": "90003", "title": "Early Norepinephrine Observational Cohort.", "pubdate": "2023 Jun", "authors": [], "articleids": []},
                }
            }).encode()
        if "efetch.fcgi" in url:
            return _pubmed_xml("90003", "Early Norepinephrine Observational Cohort", "2023", PRIOR_PUBMED_ABSTRACT)
        if "api.biorxiv.org/details/medrxiv" in url:
            return json.dumps({
                "collection": [
                    {
                        "doi": "10.1101/2025.01.01.90001",
                        "title": "Early Vasopressor Escalation Target Trial Emulation in Septic Shock",
                        "date": "2025-04-10",
                        "abstract": MEDRXIV_ABSTRACT,
                    },
                    {
                        "doi": "10.1101/2025.01.02.90002",
                        "title": "Unrelated Dermatology Preprint",
                        "date": "2025-04-11",
                        "abstract": "Topical ointment for mild rash.",
                    },
                ]
            }).encode()
        if "clinicaltrials.gov/api/v2/studies" in url:
            return json.dumps({
                "totalCount": 1,
                "studies": [{
                    "protocolSection": {
                        "identificationModule": {"nctId": "NCT00001002", "briefTitle": "Vasopressor Timing Pilot RCT"},
                        "statusModule": {"overallStatus": "COMPLETED", "startDateStruct": {"date": "2022-05-01"}},
                        "conditionsModule": {"conditions": ["Septic Shock"]},
                        "armsInterventionsModule": {"interventions": [{"name": "Norepinephrine"}]},
                        "outcomesModule": {"primaryOutcomes": [{"measure": "Shock reversal"}]},
                        "descriptionModule": {"briefSummary": CT_BRIEF_SUMMARY},
                    }
                }],
            }).encode()
        return None

    return _fetch


def test_demand_parsing_each_source_etiquette_and_guard_pass(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []
    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _make_demand_fixture(urls))

    out = registry.dispatch(
        "pe_ideas_demand",
        {
            "topic": "early norepinephrine septic shock",
            "request_id": "sepsis_demand",
            "recency_years": 5,
            "predictor": "lact",
            "outcome": "death",
            "feasibility_n": 124,
            "feasibility_events": 23,
        },
        ctx,
    )
    assert out["status"] == "ok"
    assert out["guard"] == "passed"
    assert out["data"]["demand_score"] == pytest.approx(0.5, abs=1e-4)
    assert out["data"]["feasibility"] == {"label": "executable", "n": 120, "events": 20}

    pubmed_urls = [u for u in urls if "eutils.ncbi.nlm.nih.gov" in u]
    assert pubmed_urls
    for u in pubmed_urls:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
        assert qs.get("tool") == ["easyicu-eval"]
        assert "email" not in qs

    # Verify guideline filter and systematic review recency window
    esearch_terms = [urllib.parse.parse_qs(urllib.parse.urlparse(u).query)["term"][0] for u in pubmed_urls if "esearch.fcgi" in u]
    assert any('"Practice Guideline"[pt]' in t and '"Guideline"[pt]' in t for t in esearch_terms)
    assert any('"Systematic Review"[pt]' in t and '"Meta-Analysis"[pt]' in t and "[dp]" in t for t in esearch_terms)

    signals_path = ctx.workspace / "results/ideas/sepsis_demand.signals.json"
    doc = json.loads(signals_path.read_text(encoding="utf-8"))
    idea = doc["ideas"][0]
    by_source = {s["source"]: s for s in idea["demand"]["sources"]}
    assert set(by_source) == {"pubmed_guideline", "pubmed_review", "clinicaltrials"}

    g = by_source["pubmed_guideline"]
    assert g["id"] == "PMID:90001"
    assert g["year"] == 2024
    assert g["quote_field"] == "abstract"
    assert GUIDELINE_ABSTRACT[g["quote_offset"] : g["quote_offset"] + len(g["quote"])] == g["quote"]
    assert "research gap" in g["quote"].lower()

    r = by_source["pubmed_review"]
    assert r["id"] == "PMID:90002"
    assert REVIEW_ABSTRACT[r["quote_offset"] : r["quote_offset"] + len(r["quote"])] == r["quote"]
    assert "further research is needed" in r["quote"].lower()

    ct = by_source["clinicaltrials"]
    assert ct["nct_id"] == "NCT00001001"
    assert ct["condition"] == "Septic Shock"
    assert ct["intervention"] == "Early Norepinephrine"
    assert ct["comparator"] == "Standard Fluid First"
    assert ct["primary_outcome"] == "28-day all-cause mortality"
    assert ct["status"] == "RECRUITING"
    assert CT_BRIEF_SUMMARY[ct["quote_offset"] : ct["quote_offset"] + len(ct["quote"])] == ct["quote"]

    guard_entries = [json.loads(line) for line in ctx.guard_log.read_text(encoding="utf-8").splitlines()]
    assert guard_entries[-1]["status"] == "passed"


@pytest.mark.parametrize(
    ("model_grade", "proposed_quote", "expected_quote"),
    [
        ("addressed", "Early norepinephrine initiation in adult septic shock reduced prolonged hypotension duration.", "Early norepinephrine initiation in adult septic shock reduced prolonged hypotension duration."),
        ("partially_addressed", "FABRICATED QUOTE NOT IN ABSTRACT", "Early norepinephrine initiation in adult septic shock reduced prolonged hypotension duration."),
        ("novel", None, "Early norepinephrine initiation in adult septic shock reduced prolonged hypotension duration."),
    ],
)
def test_novelty_grade_product_model_rerank_and_quote_traceability(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    model_grade: str,
    proposed_quote: str | None,
    expected_quote: str,
) -> None:
    urls: list[str] = []
    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _make_novelty_fixture(urls))

    def _stub_model(system_prompt: str, user_prompt: str) -> str:
        if "queries" in system_prompt:
            return json.dumps({
                "queries": [
                    "early norepinephrine septic shock mortality",
                    "immediate vasopressor initiation ICU septic shock",
                    "fluid sparing norepinephrine timing septic shock cohort",
                ]
            })
        cands = json.loads(user_prompt)["candidates"]
        pm_idx = next(c["idx"] for c in cands if c["id"] == "PMID:90003")
        return json.dumps({"grade": model_grade, "best_idx": pm_idx, "quote": proposed_quote})

    monkeypatch.setattr(ideas_signals, "_MODEL_COMPLETER", _stub_model)

    out = registry.dispatch(
        "pe_ideas_novelty",
        {
            "idea": "Early norepinephrine initiation vs fluid-first resuscitation in septic shock",
            "population": "septic shock",
            "exposure": "norepinephrine",
            "outcome": "death",
            "request_id": f"nov_{model_grade}",
        },
        ctx,
    )
    assert out["status"] == "ok"
    assert out["guard"] == "passed"
    assert out["data"]["novelty_grade"] == model_grade
    assert out["data"]["reranker"] == "product_model"
    assert 3 <= len(out["data"]["queries"]) <= 5

    doc = json.loads((ctx.workspace / f"results/ideas/nov_{model_grade}.signals.json").read_text(encoding="utf-8"))
    nov = doc["ideas"][0]["novelty"]
    assert nov["grade"] == model_grade
    nearest = nov["nearest_prior_work"]
    assert nearest["id"] == "PMID:90003"
    assert nearest["year"] == 2023
    assert nearest["quote"] == expected_quote
    assert PRIOR_PUBMED_ABSTRACT[nearest["quote_offset"] : nearest["quote_offset"] + len(nearest["quote"])] == nearest["quote"]
    sources_seen = {q["source"] for q in nov["quotes"]}
    assert {"pubmed", "medrxiv", "clinicaltrials"} <= sources_seen


def test_query_log_fields_for_all_sources(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []
    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _make_demand_fixture(urls))
    registry.dispatch("pe_ideas_demand", {"topic": "septic shock", "request_id": "log_check"}, ctx)

    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _make_novelty_fixture(urls))
    registry.dispatch("pe_ideas_novelty", {"idea": "early norepinephrine septic shock mortality", "request_id": "log_check"}, ctx)

    log_path = ctx.workspace / "results/ideas/query_log.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 6
    for row in rows:
        assert set(row.keys()) == {"timestamp", "source", "query", "hit_count"}
        assert row["timestamp"].endswith("Z")
        assert isinstance(row["query"], str) and row["query"]
        assert isinstance(row["hit_count"], int) and row["hit_count"] >= 0
    assert {"pubmed_guideline", "pubmed_review", "pubmed", "medrxiv", "clinicaltrials"} <= {r["source"] for r in rows}


def test_suppression_and_rounding_below_ten(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _make_demand_fixture([]))

    small = registry.dispatch(
        "pe_ideas_demand",
        {
            "topic": "septic shock",
            "request_id": "small_cell",
            "predictor": "lact",
            "outcome": "death",
            "feasibility_n": 7,
            "feasibility_events": 3,
        },
        ctx,
    )
    assert small["status"] == "ok"
    assert small["guard"] == "passed"
    assert small["data"]["feasibility"] == {"label": "executable", "n": "<10", "events": "<10"}
    doc = json.loads((ctx.workspace / "results/ideas/small_cell.signals.json").read_text(encoding="utf-8"))
    assert doc["ideas"][0]["feasibility"] == {"tier": "executable", "n": "<10", "events": "<10"}

    small_n_large_ev = registry.dispatch(
        "pe_ideas_demand",
        {"topic": "septic shock", "request_id": "small_n", "feasibility_n": 9, "feasibility_events": 12},
        ctx,
    )
    assert small_n_large_ev["data"]["feasibility"] == {"n": "<10", "events": "<10"}


def test_disabled_tool_groups_ideas_toggle(ctx: ToolContext) -> None:
    enabled_names = {spec.name for spec in registry.all_tools(EngineConfig(engine="pi"))}
    assert {"pe_ideas_demand", "pe_ideas_novelty"} <= enabled_names

    disabled_cfg = EngineConfig(engine="pi", disabled_tool_groups=("ideas",))
    disabled_names = {spec.name for spec in registry.all_tools(disabled_cfg)}
    assert "pe_ideas_demand" not in disabled_names
    assert "pe_ideas_novelty" not in disabled_names

    disabled_ctx = ToolContext(
        session_id=ctx.session_id,
        run_id=ctx.run_id,
        workspace=ctx.workspace,
        source=ctx.source,
        config=disabled_cfg,
        guard_log=ctx.guard_log,
    )
    res = registry.dispatch("pe_ideas_demand", {"topic": "septic shock"}, disabled_ctx)
    assert res["status"] == "error"
    assert res["error_code"] == "pe_tool_unavailable"


def test_unknown_fields_are_null_and_outage_never_invents(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Sparse trial record with missing comparator, primary_outcome, year, summary
    def _sparse_fetch(url: str, _timeout: float) -> bytes | None:
        if "clinicaltrials.gov" in url:
            return json.dumps({
                "totalCount": 1,
                "studies": [{"protocolSection": {"identificationModule": {"nctId": "NCT00001099"}}}],
            }).encode()
        return None

    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", _sparse_fetch)
    res = registry.dispatch("pe_ideas_demand", {"topic": "sparse topic", "request_id": "sparse"}, ctx)
    assert res["status"] == "ok"
    assert res["guard"] == "passed"
    doc = json.loads((ctx.workspace / "results/ideas/sparse.signals.json").read_text(encoding="utf-8"))
    idea = doc["ideas"][0]
    assert idea["feasibility"] == {"tier": None, "n": None, "events": None}
    trial = idea["demand"]["target_trial_candidates"][0]
    assert trial["nct_id"] == "NCT00001099"
    for missing_field in ("title", "condition", "intervention", "comparator", "primary_outcome", "status", "year", "quote"):
        assert trial[missing_field] is None

    # 2. Complete outage: demand score and novelty grade must be null, zero fabricated IDs
    monkeypatch.setattr(ideas_signals, "_HTTP_FETCHER", lambda _u, _t: None)
    d_out = registry.dispatch("pe_ideas_demand", {"topic": "outage topic", "request_id": "outage"}, ctx)
    n_out = registry.dispatch("pe_ideas_novelty", {"idea": "outage topic", "request_id": "outage"}, ctx)
    assert d_out["status"] == "ok" and d_out["guard"] == "passed"
    assert n_out["status"] == "ok" and n_out["guard"] == "passed"
    out_doc = json.loads((ctx.workspace / "results/ideas/outage.signals.json").read_text(encoding="utf-8"))
    assert len(out_doc["ideas"]) == 1
    out_idea = out_doc["ideas"][0]
    assert out_idea["demand"]["score"] is None
    assert out_idea["demand"]["sources"] == []
    assert out_idea["novelty"]["grade"] is None
    assert out_idea["novelty"]["nearest_prior_work"] is None
    assert out_idea["novelty"]["quotes"] == []
