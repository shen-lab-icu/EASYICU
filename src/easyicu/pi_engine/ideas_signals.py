from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any, Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from easyicu.databases.research_capabilities import research_capability_profile
from easyicu.research_agent.discovery.idea_mining_feasibility_tier import classify_feasibility_tier
from easyicu.research_agent.discovery.idea_mining_pubmed import (
    _clean_literature_phrase,
    _prior_art_phrase_facets,
    _prior_art_synonym_phrases,
    _pubmed_phrase_clause,
)
from easyicu.research_agent.literature import PubMedLiteratureClient, parse_pubmed_esummary
from easyicu.research_agent.providers.factory import authorized_complete, build_provider_client
from easyicu.research_agent.providers.protocol import LLMMessage
from easyicu.resources import registered_definition

from . import guard, tools_data
from .contracts import ToolContext, ToolResult, ToolSpec
from .workspace import atomic_write

_TOOL_NAME = "easyicu-eval"
_CT_GOV_URL = "https://clinicaltrials.gov/api/v2/studies"
_MEDRXIV_URL = "https://api.biorxiv.org/details/medrxiv"
_SIGNALS_SCHEMA = "easyicu.pi_engine.ideas_signals/1"
_GAP_PHRASES = (
    "research gap", "evidence gap", "knowledge gap", "further research", "future studies", "future trials",
    "larger trials", "more evidence", "insufficient evidence", "lack of evidence", "remains unclear",
    "remains uncertain", "uncertain", "inconclusive", "warranted", "needed to determine", "needed to confirm",
    "priority", "low-certainty", "weak recommendation", "conditional recommendation", "evidence is limited",
)
_REVIEW_GAP_PHRASES = (
    "further research", "future trials", "future studies", "larger trials", "more evidence", "warranted",
    "insufficient evidence", "remains uncertain", "inconclusive", "evidence is limited", "needed to confirm",
    "high-quality", "well-designed studies",
)
_STOPWORDS = frozenset(
    "the and for with that this from into among after during using based between within versus associated "
    "effect effects study studies trial trials clinical patients patient adult adults intensive care unit icu critically ill".split()
)
_PACE_LOCK = Lock()
_NEXT_EXTERNAL_AT = 0.0
_PACE_INTERVAL_SECONDS = 0.35
_HTTP_FETCHER: Callable[[str, float], bytes | None] | None = None
_MODEL_COMPLETER: Callable[[str, str], str | None] | None = None


class _SignalBaseParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str | None = Field(default=None, max_length=64)
    idea_key: str | None = Field(default=None, max_length=300)
    outcome: str | None = Field(default=None, max_length=160)
    feasibility_n: int | None = Field(default=None, ge=0)
    feasibility_events: int | None = Field(default=None, ge=0)
    probe_demo: bool = False


class DemandParams(_SignalBaseParams):
    topic: str = Field(min_length=2, max_length=300)
    recency_years: int = Field(default=5, ge=1, le=20)
    max_results: int = Field(default=5, ge=1, le=20)
    predictor: str | None = Field(default=None, max_length=120)


class NoveltyParams(_SignalBaseParams):
    idea: str = Field(min_length=3, max_length=500)
    population: str | None = Field(default=None, max_length=160)
    exposure: str | None = Field(default=None, max_length=160)
    max_results_per_query: int = Field(default=5, ge=1, le=15)
    medrxiv_days: int = Field(default=180, ge=7, le=3650)


def _http_get_bytes(url: str, timeout: float = 15.0) -> bytes | None:
    global _NEXT_EXTERNAL_AT
    if _HTTP_FETCHER is not None:
        return _HTTP_FETCHER(url, timeout)
    with _PACE_LOCK:
        if (delay := _NEXT_EXTERNAL_AT - time.monotonic()) > 0:
            time.sleep(delay)
        _NEXT_EXTERNAL_AT = time.monotonic() + _PACE_INTERVAL_SECONDS
    req = urllib.request.Request(url, headers={"User-Agent": _TOOL_NAME, "Accept": "application/json,text/xml"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def _pubmed_client() -> PubMedLiteratureClient:
    client = PubMedLiteratureClient(tool=_TOOL_NAME, email=None, api_key=None, timeout=15.0)
    if _HTTP_FETCHER is not None:
        client._http_get = lambda path, params: _HTTP_FETCHER(f"{client.base_url}/{path}?{urllib.parse.urlencode(params)}", client.timeout)  # type: ignore[method-assign]
    return client


def _safe_request_id(request_id: str | None, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", (request_id or fallback).strip().lower()).strip("_-")[:40]
    if not slug or not slug[0].isalnum() or guard._identifier(slug) or guard._blob(slug):
        slug = f"req_{slug or 'idea'}"[:48]
    return slug if guard.safe_file_part(f"{slug}.signals.json") else "req_ideas"


def _log_query(workspace: Path, source: str, query: str, hit_count: int | None) -> str:
    rel = "results/ideas/query_log.jsonl"
    path = workspace / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"timestamp": ts, "source": source, "query": query, "hit_count": hit_count}, ensure_ascii=False) + "\n")
    return rel


def _parse_year(raw: Any) -> int | None:
    if isinstance(raw, int) and 1900 <= raw <= 2100:
        return raw
    return int(m.group(0)) if isinstance(raw, str) and (m := re.search(r"\b(19|20)\d{2}\b", raw)) else None


def _extract_verbatim_quote(
    text: str | None, phrases: Sequence[str], field: str, fallback_text: str | None = None, fallback_field: str | None = None
) -> tuple[str | None, str | None, int | None]:
    if text:
        spans = [(m.start(), m.group(0).strip()) for m in re.finditer(r"[^.!?\n]+[.!?]?", text)]
        low_phrases = [p.lower() for p in phrases if p]
        for start, trimmed in spans:
            if trimmed and any(p in trimmed.lower() for p in low_phrases):
                return trimmed[:400], field, max(0, text.find(trimmed, start))
        for start, trimmed in spans:
            if len(trimmed) >= 15:
                return trimmed[:400], field, max(0, text.find(trimmed, start))
    return (clean, fallback_field, 0) if fallback_text and (clean := fallback_text.strip()[:400]) else (None, None, None)


def _pubmed_query_records(
    client: PubMedLiteratureClient, workspace: Path, source_tag: str, query: str, retmax: int
) -> tuple[list[dict[str, Any]], int | None]:
    def _etq(params: dict[str, str]) -> dict[str, str]:
        merged = client._with_etiquette(params)
        merged.pop("email", None)
        return merged

    body = client._http_get("esearch.fcgi", _etq({"db": "pubmed", "term": query, "retmode": "json", "retmax": str(retmax), "sort": "relevance"}))
    try:
        esr = (json.loads(body).get("esearchresult") or {}) if body else None
        if esr is None:
            raise ValueError("empty")
        pmids = [str(x) for x in esr.get("idlist", []) if x]
        hit_count = int(esr["count"]) if esr.get("count") is not None else len(pmids)
    except Exception:
        _log_query(workspace, source_tag, query, None)
        return [], None
    _log_query(workspace, source_tag, query, hit_count)
    if not pmids:
        return [], hit_count

    summary_by_pmid: dict[str, Any] = {}
    if sum_body := client._http_get("esummary.fcgi", _etq({"db": "pubmed", "id": ",".join(pmids), "retmode": "json"})):
        try:
            summary_by_pmid = {str(r.pmid): r for r in parse_pubmed_esummary(json.loads(sum_body)) if r.pmid}
        except Exception:
            pass
    abstracts: dict[str, dict[str, Any]] = {}
    if xml_body := client._http_get("efetch.fcgi", _etq({"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})):
        try:
            for art in ET.fromstring(xml_body).findall(".//PubmedArticle"):
                if pmid := "".join(art.findtext(".//PMID", default="").split()):
                    parts = [" ".join("".join(n.itertext()).split()) for n in art.findall(".//Abstract/AbstractText")]
                    tnode = art.find(".//ArticleTitle")
                    abstracts[pmid] = {
                        "abstract": " ".join(p for p in parts if p) or None,
                        "title": " ".join("".join(tnode.itertext()).split()).rstrip(".") if tnode is not None else None,
                        "year": _parse_year(art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate")),
                    }
        except Exception:
            pass
    return [
        {
            "id": f"PMID:{p}", "source": source_tag,
            "title": abstracts.get(p, {}).get("title") or (summary_by_pmid[p].title if p in summary_by_pmid else None),
            "year": abstracts.get(p, {}).get("year") or (_parse_year(summary_by_pmid[p].year) if p in summary_by_pmid else None),
            "abstract": abstracts.get(p, {}).get("abstract"),
        }
        for p in pmids
    ], hit_count


def _clinicaltrials_query(workspace: Path, query: str, max_results: int, ongoing_only: bool = False) -> tuple[list[dict[str, Any]], int | None]:
    params = {"query.term": query, "pageSize": str(max_results), "countTotal": "true", "format": "json"}
    if ongoing_only:
        params["filter.overallStatus"] = "RECRUITING,ACTIVE_NOT_RECRUITING,ENROLLING_BY_INVITATION,NOT_YET_RECRUITING,COMPLETED"
    body = _http_get_bytes(f"{_CT_GOV_URL}?{urllib.parse.urlencode(params)}")
    try:
        payload = json.loads(body) if body else None
        if not isinstance(payload, dict):
            raise ValueError("empty")
        studies = payload.get("studies") or []
        hit_count = int(payload["totalCount"]) if isinstance(payload.get("totalCount"), int) else len(studies)
    except Exception:
        _log_query(workspace, "clinicaltrials", query, None)
        return [], None
    _log_query(workspace, "clinicaltrials", query, hit_count)

    out: list[dict[str, Any]] = []
    for st in studies[:max_results]:
        ps = st.get("protocolSection") or {}
        ident, st_mod, arms, outs = ps.get("identificationModule") or {}, ps.get("statusModule") or {}, ps.get("armsInterventionsModule") or {}, ps.get("outcomesModule") or {}
        nct_id, title = ident.get("nctId") or None, ident.get("briefTitle") or ident.get("officialTitle") or None
        condition = "; ".join(c for c in (ps.get("conditionsModule") or {}).get("conditions") or [] if isinstance(c, str) and c.strip()) or None
        intervention = "; ".join(i["name"] for i in (arms.get("interventions") or [])[:3] if isinstance(i, dict) and i.get("name")) or None
        comparator = next((a.get("label") or a.get("description") or a.get("type") for a in arms.get("armGroups") or [] if isinstance(a, dict) and any(k in str(a.get("type") or "").upper() for k in ("COMPARATOR", "PLACEBO", "SHAM", "NO_INTERVENTION"))), None)
        primary_outcome = next((o["measure"] for o in outs.get("primaryOutcomes") or [] if isinstance(o, dict) and o.get("measure")), None)
        summary = (ps.get("descriptionModule") or {}).get("briefSummary") or None
        quote, qfield, qoffset = _extract_verbatim_quote(summary, [primary_outcome or "", condition or "", intervention or ""], "brief_summary", title, "title")
        out.append({
            "id": nct_id, "nct_id": nct_id, "source": "clinicaltrials", "title": title, "condition": condition,
            "intervention": intervention, "comparator": comparator, "primary_outcome": primary_outcome,
            "status": st_mod.get("overallStatus") or None,
            "year": _parse_year((st_mod.get("startDateStruct") or {}).get("date") or (st_mod.get("studyFirstPostDateStruct") or {}).get("date")),
            "abstract": summary, "quote": quote, "quote_field": qfield, "quote_offset": qoffset,
        })
    return out, hit_count


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if t not in _STOPWORDS}


def _medrxiv_query(workspace: Path, queries: Sequence[str], days: int, max_results: int) -> tuple[list[dict[str, Any]], int | None]:
    end_d, query_label = date.today(), " | ".join(queries[:3])
    body = _http_get_bytes(f"{_MEDRXIV_URL}/{(end_d - timedelta(days=days)).isoformat()}/{end_d.isoformat()}/0")
    try:
        coll = json.loads(body).get("collection") if body else None
        if not isinstance(coll, list):
            raise ValueError("invalid collection")
    except Exception:
        _log_query(workspace, "medrxiv", query_label, None)
        return [], None
    q_tokens = set().union(*(_content_tokens(q) for q in queries))
    min_overlap = max(1, min(2, len(q_tokens)))
    scored = sorted(
        (
            (ov, {"id": f"DOI:{it['doi']}" if it.get("doi") else None, "source": "medrxiv", "title": it.get("title") or None, "year": _parse_year(it.get("date")), "abstract": it.get("abstract") or None})
            for it in coll if isinstance(it, dict) and (ov := len(q_tokens & _content_tokens(f"{it.get('title') or ''} {it.get('abstract') or ''}"))) >= min_overlap
        ),
        key=lambda pair: pair[0], reverse=True,
    )
    _log_query(workspace, "medrxiv", query_label, len(scored))
    return [item for _, item in scored[:max_results]], len(scored)


def _call_product_model_json(system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
    raw: str | None = None
    if _MODEL_COMPLETER is not None:
        try:
            raw = _MODEL_COMPLETER(system_prompt, user_prompt)
        except Exception:
            return None
    else:
        env = os.environ
        provider = (env.get("EASYICU_PI_PROVIDER") or ("openai" if env.get("PI_ENGINE_RELAY_BASE_URL") else "")).strip()
        model = (env.get("EASYICU_PI_MODEL") or env.get("PI_ENGINE_MODEL") or "").strip()
        base_url = (env.get("EASYICU_PI_BASE_URL") or env.get("PI_ENGINE_RELAY_BASE_URL") or "").strip()
        api_key = (env.get("EASYICU_PI_API_KEY") or env.get("PI_ENGINE_RELAY_API_KEY") or "").strip()
        if provider and model and (api_key or base_url):
            try:
                patched = {**env, **({f"{provider.upper()}_API_KEY": api_key} if api_key and provider in ("openai", "openrouter") else {})}
                client = build_provider_client(provider=provider, model=model, request_timeout=30.0, title="easyicu-ideas-signals", environment=patched, base_url_override=base_url or None)
                raw = authorized_complete(client, [LLMMessage(role="system", content=system_prompt), LLMMessage(role="user", content=user_prompt)], max_tokens=600, temperature=0.0)
            except Exception:
                return None
    if not raw or "{" not in raw or "}" not in raw:
        return None
    try:
        obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_novelty_queries(params: NoveltyParams) -> list[str]:
    parsed = _call_product_model_json(
        'Return JSON {"queries": [3 to 5 distinct semantic literature search queries]} for clinical ICU novelty search.',
        json.dumps({"idea": params.idea, "population": params.population, "exposure": params.exposure, "outcome": params.outcome}),
    )
    queries = list(dict.fromkeys(q.strip() for q in (parsed or {}).get("queries", []) if isinstance(q, str) and q.strip()))
    if len(queries) < 3:
        base, exp, out, pop = _clean_literature_phrase(params.idea), _clean_literature_phrase(params.exposure or ""), _clean_literature_phrase(params.outcome or ""), _clean_literature_phrase(params.population or "intensive care")
        exp_syns = _prior_art_synonym_phrases(exp) if exp else _prior_art_phrase_facets(base)[:2]
        out_syns = _prior_art_synonym_phrases(out) if out else []
        for cand in (base, f"{_pubmed_phrase_clause(exp or base)} AND {_pubmed_phrase_clause(out or pop)}", f"{' '.join(exp_syns[:2]) or base} {out_syns[0] if out_syns else out} {pop}", f"{base} cohort OR randomized controlled trial", f"{exp or base} {out} critical care mortality OR outcome"):
            if (cleaned := " ".join(cand.split())) and cleaned not in queries:
                queries.append(cleaned)
    return queries[:5]


def _verify_quote(candidate: dict[str, Any], proposed: str | None) -> tuple[str | None, str | None, int | None]:
    default_field = "brief_summary" if candidate.get("source") == "clinicaltrials" else "abstract"
    if isinstance(proposed, str) and (p := proposed.strip()):
        for key in ("abstract", "title"):
            if isinstance(src := candidate.get(key), str) and (idx := src.find(p)) >= 0:
                return p, ("title" if key == "title" else default_field), idx
    return _extract_verbatim_quote(candidate.get("abstract"), [], default_field, candidate.get("title"), "title")


def _rerank_novelty(
    idea: str, candidates: list[dict[str, Any]]
) -> tuple[Literal["novel", "partially_addressed", "addressed"], dict[str, Any] | None, list[dict[str, Any]], str]:
    if not candidates:
        return "novel", None, [], "lexical_fallback"
    idea_toks = _content_tokens(idea)
    ranked = sorted(((len(idea_toks & _content_tokens(f"{c.get('title') or ''} {c.get('abstract') or ''}")) / max(1, len(idea_toks)), c) for c in candidates), key=lambda pair: pair[0], reverse=True)
    compact = [{"idx": i, "id": c.get("id"), "title": c.get("title"), "year": c.get("year"), "text": (c.get("abstract") or c.get("title") or "")[:600]} for i, (_, c) in enumerate(ranked[:8])]
    parsed = _call_product_model_json(
        'Rerank prior works for novelty. Return JSON: {"grade": "novel"|"partially_addressed"|"addressed", "best_idx": int, "quote": verbatim substring}.',
        json.dumps({"idea": idea, "candidates": compact}),
    )
    grade: Literal["novel", "partially_addressed", "addressed"] | None = None
    best, proposed_quote, reranker = None, None, "lexical_fallback"
    if parsed and parsed.get("grade") in ("novel", "partially_addressed", "addressed") and isinstance(idx := parsed.get("best_idx"), int) and 0 <= idx < len(compact):
        grade, best, reranker = parsed["grade"], ranked[idx][1], "product_model"
        proposed_quote = parsed.get("quote") if isinstance(parsed.get("quote"), str) else None
    if grade is None:
        top_score, best = ranked[0]
        grade = "addressed" if top_score >= 0.7 else ("partially_addressed" if top_score >= 0.35 else "novel")
    ordered = ([best] if best else []) + [c for _, c in ranked if c is not best]
    quotes = [
        {"id": c.get("id"), "source": c.get("source"), "title": c.get("title"), "year": c.get("year"), "quote": q, "quote_field": qf, "quote_offset": qo}
        for pos, c in enumerate(ordered[:5])
        for q, qf, qo in (_verify_quote(c, proposed_quote if pos == 0 else None),)
    ]
    return grade, (quotes[0] if quotes else None), quotes, reranker


def _public_feasibility(ctx: ToolContext, predictor: str | None, outcome: str | None, n_raw: int | None, events_raw: int | None, probe_demo: bool) -> dict[str, Any]:
    tier: str | None = None
    profile = research_capability_profile(str(ctx.source.get("database") or "")) if ctx.source.get("database") else None
    if predictor or outcome:
        pred_key = predictor if predictor and registered_definition(predictor) is not None else None
        out_key = outcome if outcome and registered_definition(outcome) is not None else None
        executable = bool(pred_key and out_key and (profile is None or (profile.concept(pred_key).defined and profile.concept(out_key).defined)))
        tier = classify_feasibility_tier(SimpleNamespace(executable=executable, resolved_predictor_concept=pred_key, resolved_outcome_concept=out_key, predictor_label=predictor or "", outcome_label=outcome or ""), source_index=None).tier
    n_val: int | str | None = tools_data._public_count(n_raw, ctx) if n_raw is not None else None
    ev_val: int | str | None = tools_data._public_count(events_raw, ctx) if events_raw is not None else None
    if n_val is None and probe_demo and predictor and outcome and ctx.source:
        res = tools_data._build_table(tools_data.BuildTableParams(name="ideas_probe", population=tools_data.Population(), concepts=[tools_data.ConceptColumn(key=predictor)], outcomes=[outcome]), ctx)
        if res.status == "ok":
            flow = res.data.get("flow")
            n_val = res.data.get("n") if "n" in res.data else (flow[-1].get("n") if isinstance(flow, list) and flow else None)
            ev_val = res.data.get("events")
    min_label = f"<{max(10, ctx.config.min_cell)}"
    if n_val == min_label and ev_val is not None:
        ev_val = min_label
    return {"tier": tier, "n": n_val, "events": ev_val}


def _update_signals_file(workspace: Path, request_id: str, idea_key: str, patch: Mapping[str, Any]) -> str:
    rel = f"results/ideas/{request_id}.signals.json"
    path = workspace / rel
    doc: dict[str, Any] = {"schema_version": _SIGNALS_SCHEMA, "request_id": request_id, "ideas": []}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("ideas"), list):
                doc = loaded
        except Exception:
            pass
    entry = next((it for it in doc["ideas"] if isinstance(it, dict) and it.get("idea") == idea_key), None)
    if entry is None:
        entry = {"idea": idea_key, "demand": {"score": None, "sources": []}, "novelty": {"grade": None, "nearest_prior_work": None, "quotes": []}, "feasibility": {"tier": None, "n": None, "events": None}}
        doc["ideas"].append(entry)
    entry.update({k: v for k, v in patch.items() if v is not None})
    atomic_write(path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return rel


def _guard_safe_str(value: str | None) -> str | None:
    if value is None or not (clean := " ".join(str(value).split())[:500]):
        return None
    if not guard._unsafe_text(clean):
        return clean
    sanitized = re.sub(r"\b(?:(?:patient|subject|stay|hadm|record|row|case)_?)?id\s*[:=]\s*\S+", "[ref]", guard._INLINE_COUNT.sub("[count]", clean), flags=re.I)
    return "[see signals artifact]" if guard._unsafe_text(sanitized) else sanitized


def _guard_safe_source(item: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ref": _guard_safe_str(item.get("id")), "source": _guard_safe_str(item.get("source")),
        "title": _guard_safe_str(item.get("title")), "year": item.get("year") if isinstance(item.get("year"), int) else None,
        "quote": _guard_safe_str(item.get("quote")), "quote_field": _guard_safe_str(item.get("quote_field")),
        "quote_offset": item.get("quote_offset") if isinstance(item.get("quote_offset"), int) else None,
    }
    return {**out, **{k: _guard_safe_str(item.get(k)) for k in ("nct_id", "condition", "intervention", "comparator", "primary_outcome", "status") if k in item}}


def _guard_safe_feasibility(feas: Mapping[str, Any]) -> dict[str, Any]:
    return {"n": feas.get("n"), "events": feas.get("events"), **({"label": feas["tier"]} if feas.get("tier") is not None else {})}


def _run_demand(params: DemandParams, ctx: ToolContext) -> ToolResult:
    request_id, idea_key = _safe_request_id(params.request_id, params.topic), params.idea_key or params.topic
    client, topic_clause, max_y = _pubmed_client(), _pubmed_phrase_clause(params.topic) or params.topic, date.today().year
    min_y = max_y - params.recency_years + 1
    g_recs, g_hits = _pubmed_query_records(client, ctx.workspace, "pubmed_guideline", f'({topic_clause}) AND ("Practice Guideline"[pt] OR "Guideline"[pt])', params.max_results)
    r_recs, r_hits = _pubmed_query_records(client, ctx.workspace, "pubmed_review", f'({topic_clause}) AND ("Systematic Review"[pt] OR "Meta-Analysis"[pt]) AND ("{min_y}/01/01"[dp] : "{max_y}/12/31"[dp])', params.max_results)
    ct_recs, ct_hits = _clinicaltrials_query(ctx.workspace, params.topic, params.max_results, ongoing_only=True)

    sources, counts = [], {"pubmed_guideline": 0, "pubmed_review": 0}
    for tag, recs, phrases in (("pubmed_guideline", g_recs, _GAP_PHRASES), ("pubmed_review", r_recs, _REVIEW_GAP_PHRASES)):
        for rec in recs:
            q, qf, qo = _extract_verbatim_quote(rec.get("abstract"), phrases, "abstract", rec.get("title"), "title")
            counts[tag] += int(bool(q and any(p in q.lower() for p in phrases)))
            sources.append({"id": rec.get("id"), "source": tag, "title": rec.get("title"), "year": rec.get("year"), "quote": q, "quote_field": qf, "quote_offset": qo})

    trials = [{k: rec.get(k) for k in ("id", "nct_id", "source", "title", "condition", "intervention", "comparator", "primary_outcome", "status", "year", "quote", "quote_field", "quote_offset")} for rec in ct_recs]
    sources.extend(trials)
    score = None if (g_hits is None and r_hits is None and ct_hits is None) else round(
        0.40 * min(1.0, counts["pubmed_guideline"] / 2.0) + 0.35 * min(1.0, counts["pubmed_review"] / 2.0) + 0.25 * min(1.0, len(trials) / 2.0), 4
    )
    feas = _public_feasibility(ctx, params.predictor, params.outcome, params.feasibility_n, params.feasibility_events, params.probe_demo)
    rel = _update_signals_file(ctx.workspace, request_id, idea_key, {"demand": {"score": score, "sources": sources, "target_trial_candidates": trials}, "feasibility": feas})
    return ToolResult(
        status="ok", summary="Collected demand signals across guidelines, reviews, and trials.",
        data={
            "request_key": request_id, "demand_score": score,
            "sources": {f"src_{i}": _guard_safe_source(s) for i, s in enumerate(sources)},
            "target_trial_candidates": {t.get("nct_id") or f"trial_{i}": _guard_safe_source(t) for i, t in enumerate(trials)},
            "feasibility_tier": feas["tier"], "feasibility": _guard_safe_feasibility(feas),
        },
        files=[rel, "results/ideas/query_log.jsonl"],
    )


def _run_novelty(params: NoveltyParams, ctx: ToolContext) -> ToolResult:
    request_id, idea_key = _safe_request_id(params.request_id, params.idea), params.idea_key or params.idea
    queries, client, candidates, seen, any_ok = _build_novelty_queries(params), _pubmed_client(), [], set(), False

    def _add(items: Sequence[dict[str, Any]], hits: int | None) -> None:
        nonlocal any_ok
        any_ok = any_ok or (hits is not None)
        for it in items:
            if (key := it.get("id") or f"{it.get('source')}:{it.get('title')}") and key not in seen:
                seen.add(key)
                candidates.append(it)

    for q in queries:
        _add(*_pubmed_query_records(client, ctx.workspace, "pubmed", q, params.max_results_per_query))
        _add(*_clinicaltrials_query(ctx.workspace, q, params.max_results_per_query, ongoing_only=False))
    _add(*_medrxiv_query(ctx.workspace, queries, params.medrxiv_days, params.max_results_per_query))

    grade, nearest, quotes, reranker = _rerank_novelty(params.idea, candidates) if any_ok else (None, None, [], "unavailable")
    feas = _public_feasibility(ctx, params.exposure, params.outcome, params.feasibility_n, params.feasibility_events, params.probe_demo)
    rel = _update_signals_file(ctx.workspace, request_id, idea_key, {"novelty": {"grade": grade, "nearest_prior_work": nearest, "quotes": quotes, "queries": queries, "reranker": reranker}, "feasibility": feas})
    return ToolResult(
        status="ok", summary="Completed semantic novelty search across PubMed, medRxiv, and trials.",
        data={
            "request_key": request_id, "novelty_grade": grade, "reranker": reranker,
            "queries": [_guard_safe_str(q) or "" for q in queries],
            "nearest_prior_work": _guard_safe_source(nearest) if nearest else None,
            "quotes": {f"q_{i}": _guard_safe_source(item) for i, item in enumerate(quotes)},
            "feasibility_tier": feas["tier"], "feasibility": _guard_safe_feasibility(feas),
        },
        files=[rel, "results/ideas/query_log.jsonl"],
    )


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("pe_ideas_demand", "ideas", "Demand: guideline gaps, recent systematic reviews, ClinicalTrials.gov RCTs. Verbatim source quotes.", DemandParams, _run_demand, mutating=True),
    ToolSpec("pe_ideas_novelty", "ideas", "Semantic novelty search + product-model reranking (PubMed, ClinicalTrials.gov, medRxiv), verbatim "
                                          "quotes. Rank demand x novelty x feasibility. Sources required. Drop addressed ideas or reframe as "
                                          "replication.", NoveltyParams, _run_novelty, mutating=True),
)
