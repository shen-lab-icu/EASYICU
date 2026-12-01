from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from functools import lru_cache, partial
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from easyicu.datasource import registered_source_config
from easyicu.research_agent import concept_availability as availability
from easyicu.research_agent.concept_catalog import load_concept_catalog
from easyicu.research_agent.discovery.idea_mining import run_idea_mining_dry_run
from easyicu.research_agent.discovery.idea_mining_data_first import generate_data_first_candidates
from easyicu.research_agent.discovery.idea_mining_funnel import (
    LiteratureFunnelSpec,
    _call_text_client,
    _coerce_citation,
    fetch_literature_funnel_source_materials,
)
from easyicu.research_agent.discovery.idea_scope import LiteratureScopeSpec
from easyicu.research_agent.literature import PubMedLiteratureClient
from easyicu.research_agent.providers.factory import authorized_complete, build_provider_client
from easyicu.research_agent.providers.protocol import LLMMessage
from easyicu.resources import registered_definition
from easyicu.storage_layout import bucket_source_files

from . import guard, tools_data
from .contracts import ToolContext, ToolResult, ToolSpec
from .discovery_handoff import _database, project_candidate, publish
from .tools_results import _open_artifact

EVIDENCE_SCHEMA_VERSION = "easyicu.s2432.i-core.evidence/1"
DEFAULT_BACKBONE = "gpt-6-luna"
_PMID_RE = re.compile(r"^[1-9][0-9]*$")
_VER_RE = re.compile(r"[^A-Za-z0-9._/-]+")
_GO_NO_GO = frozenset({"recommend", "hold", "db-cannot-do"})
_TIERS = frozenset({"executable", "T1_reextract", "T2_new_concept", "T3_not_in_db", "unresolved"})
_PILOT_DB = {"mimic-iv": "MIMIC-IV", "miiv": "MIMIC-IV", "eicu-crd": "eICU-CRD", "eicu": "eICU-CRD"}
_SHORT_DB = {"mimic-iv": "miiv", "miiv": "miiv", "eicu-crd": "eicu", "eicu": "eicu"}
_CONSTRUCTS = frozenset({"eligibility", "exposure", "outcome", "adjustment"})
_STATUSES = frozenset({"available", "derivable", "absent", "unknown"})
_SIG_KEYS = ("population", "exposure", "comparator_or_unit", "outcome", "time_zero")
_QUOTE_KEYS = ("citation_key", "source_text", "source_quote", "quote")


class IdeasGenerateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(min_length=1, max_length=4000)
    seed: int = Field(ge=0)
    arm: Literal["full", "topic_only"]
    databases: list[str] | None = None
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,78}$")


@lru_cache(maxsize=1)
def _git_sha() -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=5, check=False)
        return proc.stdout.strip()[:16] if proc.returncode == 0 and proc.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def _resolve_model(src: Mapping[str, Any]) -> tuple[Any, str]:
    bb = str(src.get("backbone") or src.get("model") or os.environ.get("PI_ENGINE_IDEAS_BACKBONE") or DEFAULT_BACKBONE).strip() or DEFAULT_BACKBONE
    if src.get("llm") is not None:
        return src["llm"], bb
    effort = str(src.get("effort") or os.environ.get("PI_ENGINE_IDEAS_EFFORT") or "medium").strip() or "medium"
    provider = str(src.get("provider") or os.environ.get("PI_ENGINE_IDEAS_PROVIDER") or "openai")
    return build_provider_client(provider=provider, model=bb, request_timeout=float(src.get("request_timeout", 120.0)), title="EasyICU PI Ideas", extra_body={"reasoning": {"effort": effort}}), bb


def _extract_signal(topic: str) -> dict[str, Any] | None:
    dec, idx = json.JSONDecoder(), topic.find("{")
    while idx != -1:
        try:
            obj, _ = dec.raw_decode(topic[idx:])
            if isinstance(obj, dict) and "estimand" in obj:
                return obj
        except ValueError:
            pass
        idx = topic.find("{", idx + 1)
    return None


def _clean_signal(raw: Any, fallback: dict[str, Any] | None) -> dict[str, Any] | None:
    src = raw if isinstance(raw, Mapping) else fallback
    if not isinstance(src, Mapping):
        return None
    out: dict[str, Any] = {}
    for k in _SIG_KEYS:
        if not isinstance(v := src.get(k), str) or not v.strip():
            return _clean_signal(fallback, None) if src is not fallback else None
        out[k] = v.strip()
    for wk in ("exposure_window_hours", "outcome_window_hours"):
        w = src.get(wk)
        if not isinstance(w, Sequence) or isinstance(w, (str, bytes)) or len(w) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in w) or w[0] > w[1]:
            return _clean_signal(fallback, None) if src is not fallback else None
        out[wk] = [w[0], w[1]]
    if src.get("direction") not in ("higher", "lower") or src.get("estimand") != "age_sex_adjusted_logistic_or":
        return _clean_signal(fallback, None) if src is not fallback else None
    return {**out, "direction": src["direction"], "estimand": src["estimand"]}


def _verify_quote(quote: Any, source: Any) -> dict[str, Any]:
    if not isinstance(source, str) or not source.strip():
        return {"quote_verified": False, "quote_reason": "missing_source"}
    if not isinstance(quote, str) or not quote.strip():
        return {"quote_verified": False, "quote_reason": "missing_quote"}
    q = " ".join(quote.split())
    segs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", source) if p.strip()]
    if any(q in s for s in segs):
        return {"quote_verified": True, "quote_reason": "ok"}
    ql = q.lower()
    why = "case_mismatch" if any(ql in s.lower() for s in segs) else "quote_not_found"
    return {"quote_verified": False, "quote_reason": why}


def _src_text(m: Any, abstracts: Mapping[str, str] | None = None) -> str:
    if getattr(m, "source_text_role", None) == "fulltext_hash_only":
        return ""
    txt = str(getattr(m, "source_text", None) or "").strip()
    return txt or (abstracts or {}).get(m.citation.key, "")


def _check_workflow(claims: Sequence[Any], dbs: set[str], rec: Any) -> dict[str, Any]:
    tdbs = sorted({c["database"] for c in claims if c["database"] in dbs})
    raw_df = rec.database_feasibility
    df = raw_df if isinstance(raw_df, Mapping) else {}
    cs = df.get("coverage_source")
    nj, dn = df.get("n_joint_complete"), df.get("denominator_n")
    ok_n = type(nj) is int and type(dn) is int and nj >= 0 and dn > 0
    probed = cs == "pair_joint_feasibility" or (cs in (None, "") and ok_n)
    tier_only = not probed and rec.feasibility_tier in (_TIERS - {"unresolved"})
    issues = [] if tdbs else ["missing_target_db"]
    if not probed:
        issues.append("missing_feasibility_probe")
    if tier_only:
        issues.append("tier_only_feasibility")
    return {
        "target_databases": tdbs,
        "feasibility_probed": probed,
        "feasibility_tier_only": tier_only,
        "workflow_ok": not issues,
        "workflow_issues": issues,
    }


def _clean_claims(
    raw: Any,
    allowed_dbs: set[str],
    src_texts: Mapping[str, str] | None = None,
    checks: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    claims, seen = [], set()
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        db = _PILOT_DB.get(str(item.get("database") or "").strip().lower())
        c, st, ev = str(item.get("construct") or "").strip(), str(item.get("status") or "").strip(), item.get("evidence")
        ev_clean = ev.strip() if isinstance(ev, str) and ev.strip() else None
        if db and db in allowed_dbs and c in _CONSTRUCTS and st in _STATUSES and (db, c) not in seen:
            seen.add((db, c))
            claims.append({"database": db, "construct": c, "status": st, "evidence": ev_clean})
            if checks is not None and any(k in item for k in _QUOTE_KEYS):
                ck = str(item.get("citation_key") or "").strip()
                q = item.get("source_quote") or item.get("quote")
                txt = (src_texts or {}).get(ck) if ck else None
                checks[f"{db}:{c}"] = _verify_quote(q, txt)
    return claims


def _guard_probe(payload: Mapping[str, Any], ctx: ToolContext, label: str) -> tuple[dict[str, Any], str]:
    flat = {("|".join(k) if isinstance(k, tuple) else str(k)): v for k, v in payload.items()}
    guarded, status = guard.guard_output({"status": "ok", "summary": label, "data": flat, "files": []}, ctx)
    guard.log_guard(ctx, f"pe_ideas_generate:{label}", status, {})
    return (dict(guarded.get("data") or {}) if status != "blocked" else {}), status


def _wrap_probe(raw_probe: Any, ctx: ToolContext) -> Any:
    if raw_probe is None:
        return None
    def _guarded(**kwargs: Any) -> dict[Any, Any]:
        raw = raw_probe(**kwargs)
        if not isinstance(raw, Mapping):
            return {}
        data, status = _guard_probe(raw, ctx, "availability_probe")
        if status == "blocked":
            return {}
        return {
            (tuple(k.split("|", 1)) if "|" in k else k): (
                {ck: (None if isinstance(cv, str) and cv.startswith("<") else cv) for ck, cv in v.items()} if isinstance(v, Mapping) else v
            )
            for k, v in data.items()
        }
    return _guarded


def _prepared_projection(path, concepts):
    import pandas as pd
    import pyarrow.parquet as pq

    normalize = availability._normalise_column_key
    aliases = availability._concept_column_candidates
    keys = {normalize(alias) for concept in concepts for alias in aliases(concept)}
    with _open_artifact(path.parent, path.name) as stream:
        if path.suffix.lower() == ".parquet":
            parquet = pq.ParquetFile(stream)
            columns = [name for name in parquet.schema_arrow.names if normalize(name) in keys]
            return parquet.read(columns=columns).to_pandas(ignore_metadata=True), {}
        return pd.read_csv(stream, usecols=lambda name: normalize(name) in keys), {}


def _confirmed_projection(ctx, path, database, concepts, usable_concepts):
    """Project direct stay-table measurements from the confirmed conversion."""
    import pandas as pd
    import pyarrow.parquet as pq

    versions = tools_data.local_source_binding(ctx)
    config = registered_source_config(database)
    stay = config.id_configs["icustay"]
    if not stay.table or concepts != usable_concepts:
        raise ValueError("Each requested concept needs a mapped stay column.")
    columns = {}
    for concept in concepts:
        definition = registered_definition(availability.normalize_concept_name(concept))
        if not definition or definition.target != "id_tbl":
            raise ValueError("Stay-level concepts are required.")
        (mapping,) = definition.for_data_source(config)
        if (mapping.table, mapping.class_name) != (stay.table, "col_itm"):
            raise ValueError("Direct stay-table columns are required.")
        columns[mapping.value_var or ""] = concept
    if "" in columns or stay.id in columns or len(columns) != len(concepts):
        raise ValueError("Distinct measurement columns are required.")
    frames = []
    for member in bucket_source_files(path, stay.table):
        with _open_artifact(path, member.relative_to(path).as_posix()) as handle:
            before = tools_data._stat_signature(os.fstat(handle.fileno()))
            if (*before[2:], before[1], before[0]) != versions[str(member)]:
                raise ValueError("Confirmed conversion changed.")
            table = pq.ParquetFile(handle).read(columns=[stay.id, *columns])
            if tools_data._stat_signature(os.fstat(handle.fileno())) != before:
                raise ValueError("Confirmed conversion changed.")
            if sorted(table.column_names) != sorted([stay.id, *columns]):
                raise ValueError("Distinct measurement columns are required.")
            frames.append(table.to_pandas(ignore_metadata=True))
    frame = pd.concat(frames, ignore_index=True)
    stays = frame.pop(stay.id)
    if stays.hasnans or not stays.is_unique:
        raise ValueError("One measurement row per stay is required.")
    return frame.rename(columns=columns).replace(r"^\s*$", pd.NA, regex=True), {}


def _bound_probe(ctx, *, data_path, concepts, database, **kwargs):
    keys = set(map(availability.normalize_concept_name, concepts))
    if keys & tools_data._FIXED_FOLLOWUP or any(map(tools_data._is_stay_outcome, keys)):
        return {}
    try:
        path = Path(data_path)
        projection = partial(_prepared_projection, path)
        if ctx.source.get("local_content") is not None:
            projection = partial(_confirmed_projection, ctx, path, database, concepts)
        elif path.suffix.lower() not in {".csv", ".parquet"}:
            return {}
        row = availability.real_data_concept_feasibility(
            concepts, database, projection
        )[concepts[0]]
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return {}
    joint, total = row.n_joint_complete, row.denominator_n
    counts, _ = _guard_probe(
        {"n_joint_complete": joint, "denominator_n": total, "n_missing": total - joint},
        ctx, "availability_probe",
    )
    joint, total = counts.get("n_joint_complete"), counts.get("denominator_n")
    if not (type(joint) is type(total) is int and 0 < joint <= total):
        return {}
    return {concepts[0]: dict(counts, joint_fraction_complete=joint / total)}


def _run_topic_only(params: IdeasGenerateParams, llm: Any) -> list[dict[str, Any]]:
    embedded = _extract_signal(params.topic)
    prompt = f'Generate up to 3 observational ICU study ideas as JSON {{"ideas": [{{"idea_id", "title", "rationale", "material_differentiator", "primary_signal"}}]}}.\nSeed: {params.seed}\nTopic: {params.topic}'
    raw = authorized_complete(llm, [LLMMessage(role="system", content="Return strict JSON only."), LLMMessage(role="user", content=prompt)], max_tokens=2048, temperature=0.2)
    parsed = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.S))
    items = parsed.get("ideas", []) if isinstance(parsed, Mapping) else parsed
    ideas = []
    for idx, item in enumerate(items[:3] if isinstance(items, list) else (), start=1):
        if not isinstance(item, Mapping) or (sig := _clean_signal(item.get("primary_signal"), embedded)) is None:
            continue
        ideas.append({
            "idea_id": str(item.get("idea_id") or f"topic-only-{params.seed}-{idx}").strip(),
            "title": str(item.get("title") or params.topic[:120]).strip(),
            "rationale": str(item.get("rationale") or item.get("title") or params.topic[:200]).strip(),
            "material_differentiator": str(item.get("material_differentiator") or item.get("title") or "Topic-only proposal").strip(),
            "cited_pmids": [], "availability_claims": [], "go_no_go": None, "feasibility_tier": None, "primary_signal": sig,
        })
    return ideas


def _run_full(params, ctx, llm, checks_out, candidates) -> list[dict[str, Any]]:
    src = ctx.source
    embedded = _extract_signal(params.topic) or src.get("primary_signal")
    bound_db = None
    with suppress(KeyError):
        bound_db = _database(src.get("database", ""))
    raw_dbs = params.databases or list(src.get("databases") or ("MIMIC-IV", "eICU-CRD"))
    if params.databases is None and bound_db:
        raw_dbs = [bound_db, *raw_dbs]
    short_dbs = [_SHORT_DB.get(d.strip().lower(), d.strip().lower()) for d in raw_dbs if d.strip()] or ["miiv", "eicu"]
    short_dbs = list(dict.fromkeys(short_dbs))
    pilot_dbs = {_PILOT_DB[d.strip().lower()] for d in raw_dbs if d.strip().lower() in _PILOT_DB}
    search = src.get("search_client") or PubMedLiteratureClient()
    terms = [t.strip() for t in re.split(r"[.;\n]", params.topic) if t.strip()][:2] or [params.topic[:80]]
    raw_tc = src.get("text_client")
    candidate_text: dict[int, str] = {}
    failed_text: set[str] = set()

    def _search(q, **kw):
        recs = (search.search if hasattr(search, "search") else search)(q, **kw)
        prefix = "Study-design excerpt: "
        citations = []
        for r in recs:
            citation = _coerce_citation(r)
            if isinstance(r, Mapping):
                ab = r.get("abstract")
            else:
                text = citation.relevance or ""
                ab = text.removeprefix(prefix) if text.startswith(prefix) else ""
            # Each candidate replaces any prior entry with the same object identity.
            candidate_text[id(citation)] = " ".join(ab.split()) if isinstance(ab, str) else ""
            citations.append(citation)
        return citations

    def _read_text(cit: Any, route: Any = None):
        try:
            return _call_text_client(raw_tc, cit, route)
        except Exception:
            failed_text.add(cit.key)
            return ""
    materials = fetch_literature_funnel_source_materials(LiteratureFunnelSpec(base_scope=LiteratureScopeSpec(topic_terms=terms)), _search, text_client=_read_text if raw_tc is not None else None, retmax_per_route=int(src.get("retmax_per_route", 10)))
    abstracts = {
        m.citation.key: candidate_text[id(m.citation)]
        for m in materials
        if m.citation.key not in failed_text
    }
    if not materials:
        return []
    concepts = src.get("available_concepts")
    if concepts is None:
        concepts = load_concept_catalog().available_concepts
    df_notes: dict[tuple[str, str], str] = {}
    if src.get("predictor_concepts") and src.get("outcome_concepts"):
        df_kw: dict[str, Any] = {"predictor_concepts": list(src["predictor_concepts"]), "outcome_concepts": list(src["outcome_concepts"]), "databases": short_dbs, "min_harmonized_dbs": 1, "limit": 3}
        if src.get("data_first_feasibility_fn") is not None:
            df_kw["feasibility_fn"] = src["data_first_feasibility_fn"]
        df_notes = {(c.predictor, c.outcome): c.differentiator_note for c in generate_data_first_candidates(**df_kw)}
    data_path = src.get("path") if short_dbs[0] == bound_db else None
    probe = _wrap_probe(src.get("feasibility_probe"), ctx)
    with tempfile.TemporaryDirectory(prefix="pi_ideas_") as tmpdir:
        dry = run_idea_mining_dry_run(
            materials=materials, llm=llm, available_concepts=concepts, output_dir=Path(tmpdir),
            database=short_dbs[0], data_path=data_path, outcome_determinability=src.get("outcome_determinability"),
            feasibility_probe=probe or (partial(_bound_probe, ctx) if data_path else None),
            prior_art_search_client=search, source_item_index=src.get("source_item_index"),
            cross_db_targets=short_dbs, untraceable_quote_policy="skip", malformed_extraction_batch_policy="skip", top_k=3,
        )
    lit_map = {i.literature_idea_id: i for i in dry.literature_ideas}
    src_pmid = {m.citation.key: m.citation.pmid for m in materials if m.citation.pmid}
    src_texts = {k: _src_text(m, abstracts) for m in materials if (k := m.citation.key)}
    avail_probe, ideas = src.get("availability_probe"), []
    for rec in dry.discovery_records[:3]:
        if (sig := _clean_signal(None, embedded)) is None:
            continue
        lit = lit_map.get(rec.literature_idea_id)
        pmid_pool = [src_pmid.get(rec.citation_key), *rec.prior_art.direct_same_topic_pmids, *(p for qr in rec.prior_art.query_records for p in qr.pmids)]
        pmids = list(dict.fromkeys(s for v in pmid_pool if _PMID_RE.fullmatch(s := str(v or "").strip())))
        raw_claims: list[Any] = []
        if callable(avail_probe):
            probed = avail_probe(topic=params.topic, databases=sorted(pilot_dbs), record=rec)
            if isinstance(probed, Sequence) and not isinstance(probed, (str, bytes)):
                gmap, st = _guard_probe({f"c{i}": c for i, c in enumerate(probed)}, ctx, "availability_claims")
                raw_claims = list(gmap.values()) if st != "blocked" else []
        pair = (lit.exposure_or_predictor, lit.outcome) if lit else ("", "")
        diff = (rec.prior_art.differentiators[0] if rec.prior_art.differentiators else None) or df_notes.get(pair) or rec.go_no_go_reason or rec.candidate_topic
        c_chk: dict[str, dict[str, Any]] = {}
        claims = _clean_claims(raw_claims, pilot_dbs, src_texts, c_chk)
        q = (lit.source_quote if lit else None) or rec.gap_evidence_quote
        chk = _verify_quote(q, src_texts.get(rec.citation_key))
        chk.update(_check_workflow(claims, pilot_dbs, rec), claim_quote_checks=c_chk)
        checks_out[rec.literature_idea_id] = chk
        if ctx.private_dir is not None:
            candidates.append(project_candidate(dry, rec, short_dbs[0], chk["quote_verified"]))
        ideas.append({
            "idea_id": rec.literature_idea_id, "title": rec.candidate_topic,
            "rationale": (lit.rationale if lit else rec.go_no_go_reason) or rec.candidate_topic,
            "material_differentiator": str(diff).strip(), "cited_pmids": pmids,
            "availability_claims": claims,
            "go_no_go": rec.go_no_go if rec.go_no_go in _GO_NO_GO else None,
            "feasibility_tier": rec.feasibility_tier if rec.feasibility_tier in _TIERS else None,
            "primary_signal": sig,
        })
    return ideas


def _generate_ideas(params: IdeasGenerateParams, ctx: ToolContext) -> ToolResult:
    llm, backbone = _resolve_model(ctx.source)
    sha = re.sub(r"[^A-Za-z0-9._-]+", "", str(ctx.source.get("engine_commit_sha") or "").strip() or _git_sha())[:16] or "unknown"
    idea_checks: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    ideas = _run_topic_only(params, llm) if params.arm == "topic_only" else _run_full(params, ctx, llm, idea_checks, candidates)
    mv = next((v.strip() for v in (getattr(llm, "last_model_version", None), getattr(llm, "model_version", None), getattr(llm, "model", None), ctx.source.get("model_version"), backbone) if isinstance(v, str) and v.strip()), backbone)
    base_mv = _VER_RE.sub("-", mv).strip("/") or DEFAULT_BACKBONE
    ev_mv = base_mv[:100] if base_mv.endswith(f"/{sha}") else f"{base_mv[: max(1, 100 - len(sha) - 1)]}/{sha}"
    req_id = params.request_id or f"{params.arm.replace('_', '-')}-{params.seed}"
    rel_path = f"results/ideas/{req_id}.json"
    evidence = {"schema_version": EVIDENCE_SCHEMA_VERSION, "topic": params.topic, "seed": params.seed, "backbone": backbone, "model_version": ev_mv, "ideas": ideas}
    handoffs = publish(ctx, req_id, evidence, candidates)
    return ToolResult(
        status="ok", summary=f"Generated ideas evidence for {params.arm} arm.",
        data={"request_id": req_id, "arm": params.arm, "backbone": backbone, "model_version": mv, "engine_commit_sha": sha, "evidence_path": rel_path, "idea_checks": idea_checks, **handoffs},
        files=[rel_path],
    )


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("pe_ideas_generate", "ideas", "Generate ICU study ideas with optional triage into I-core evidence JSON.", IdeasGenerateParams, _generate_ideas),
)
