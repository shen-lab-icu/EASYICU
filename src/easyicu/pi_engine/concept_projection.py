"""Read-only concept category, alias, and per-DB clinical definition projection."""

from functools import lru_cache

from easyicu import resources as res
from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES as _COMP
from easyicu.research_agent import concept_availability as avail, concept_catalog as cat

from . import tools_data as td
from .guard import _time_val, safe_text


def _safe(s):
    return isinstance(s, str) and bool(s.strip()) and safe_text(s) and not _time_val(s)


@lru_cache(maxsize=1)
def _catalog():
    c, raw, tf = cat.load_concept_catalog(), {}, res._terms
    for src, vals in c.concept_aliases.items():
        for k in {src, avail.normalize_concept_name(src)} - {""}:
            raw.setdefault(k, []).extend(vals)
    s = {k: tuple(dict.fromkeys(a for a in v if _safe(a))) for k, v in raw.items()}
    n = {k: tuple({tf(a): 0 for a in v if tf(a)}) for k, v in raw.items()}
    return c.concept_categories, s, n


def _row(key, row):
    cats, smap, _, g = *_catalog(), res.registered_definition
    out = row | ({"aliases": list(smap[key])} if smap.get(key) else {})
    for t in (key, _COMP.get(key, key)):
        if _safe(v := getattr(g(t), "category", None) or cats.get(t)):
            return out | {"category": v.strip().lower()}
    return out


@lru_cache(maxsize=512)
def _clinical_def(key, norm):
    for cand in (c for c in dict.fromkeys((norm, norm.removesuffix("_demo"))) if c):
        try:
            item = cat.clinical_definitions([key], database=cand)["items"][0]
            break
        except cat.DefinitionProjectionError:
            pass
    else:
        return None
    db_key, db, tw = *next(iter(item["databases"].items())), item["time_window"]
    cc, bs = item.get("clinical_contract") or {}, db["owner_source_bindings"].items()
    tbls = {c: sorted({b["table"] for b in v if b.get("table")}) for c, v in bs}
    cav = {c: v["status"] for c, v in db["component_availability"].items()}
    profs = [p["profile_id"] for p in db["aki_profiles"] if p.get("profile_id")]
    ct = {k: cc[k] for k in ("status", "validation_status") if _safe(cc.get(k))}
    dk = ("usable", "structurally_unavailable_components", "substitution_policy")
    out = {"database": db_key, "component_availability": cav, **{k: db[k] for k in dk}}
    out |= {"source_concept": item["source_concept"], "components": item["components"]}
    out["owner_source_tables"] = {c: t for c, t in tbls.items() if t}
    opts = {"database_conformance": db.get("database_conformance"), "contract": ct}
    opts |= {"aki_profiles": profs, "time_anchor": tw["definition_time_anchor"]}
    return out | {k: v for k, v in opts.items() if v}


def project_concept_result(name, params, ctx, res_obj):
    data = res_obj.data if isinstance(res_obj.data, dict) else {}
    concepts = data.get("concepts") if name == "pe_concepts_search" else None
    if isinstance(concepts, dict) and getattr(params, "strategy", "search") == "search":
        merged, limit = dict(concepts), getattr(params, "limit", len(concepts))
        q, hits = res._terms(str(getattr(params, "query", "") or "")), []
        toks, allowed = set(q.split()), set(_COMP) | res.registered_variant_ids()
        for k, ts in _catalog()[2].items() if q and len(merged) < limit else ():
            if k in allowed and ts and k not in merged:
                r = max(2 + (t == q) if q in t else toks <= set(t.split()) for t in ts)
                hits.extend([(-int(r), k)] if r else ())
        if hits:
            prof = td._profile(ctx)
            with avail.availability_source_snapshot(prof.schema_database):
                for _, key in sorted(hits)[: limit - len(merged)]:
                    merged[key] = td._definition_row(prof, key)
        rows = {k: _row(k, v) if isinstance(v, dict) else v for k, v in merged.items()}
        return res_obj.model_copy(update={"data": {**data, "concepts": rows}})
    key = data.get("key") if name == "pe_concepts_get" else None
    if isinstance(key, str) and key.strip():
        raw = str(data.get("database") or ctx.source.get("database") or "").strip()
        clin = _clinical_def(key, avail.normalize_database_name(raw))
        out = _row(key, data) | ({"clinical_definition": dict(clin)} if clin else {})
        return res_obj.model_copy(update={"data": out})
    return res_obj
