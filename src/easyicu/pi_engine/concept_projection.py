"""Read-only concept category, alias, and per-DB clinical definition projection."""

from functools import lru_cache

from easyicu import resources as res
from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES as _COMP
from easyicu.research_agent import concept_availability as avail, concept_catalog as cat

from . import tools_data as td
from .guard import _time_val, safe_text


@lru_cache(maxsize=1)
def _catalog():
    catalog = cat.load_concept_catalog()
    aliases = {}
    for source, phrases in catalog.concept_aliases.items():
        safe = [a for a in phrases if a.strip() and safe_text(a) and not _time_val(a)]
        for key in (source, avail.normalize_concept_name(source)):
            aliases.setdefault(key, {}).update(dict.fromkeys(safe))
    return catalog.concept_categories, aliases


def _row(key, row):
    categories, aliases = _catalog()
    out = row | ({"aliases": list(aliases[key])} if aliases.get(key) else {})
    for owner in (key, _COMP.get(key, key)):
        category = getattr(res.registered_definition(owner), "category", None)
        if category := category or categories.get(owner):
            return out | {"category": category.strip().lower()}
    return out


def _clinical_def(key, norm):
    for database in dict.fromkeys((norm, norm.removesuffix("_demo"))):
        try:
            item = cat.clinical_definitions([key], database=database)["items"][0]
            break
        except cat.DefinitionProjectionError:
            pass
    else:
        return None
    db_key, db = next(iter(item["databases"].items()))
    tw = item["time_window"]
    cc, bs = item.get("clinical_contract") or {}, db["owner_source_bindings"].items()
    cav = {c: v["status"] for c, v in db["component_availability"].items()}
    profs = [p["profile_id"] for p in db["aki_profiles"] if p.get("profile_id")]
    ct = {k: cc[k] for k in ("status", "validation_status") if cc.get(k)}
    dk = ("usable", "structurally_unavailable_components", "substitution_policy")
    out = {"database": db_key, "component_availability": cav, **{k: db[k] for k in dk}}
    out |= {"source_concept": item["source_concept"], "components": item["components"]}
    out["owner_source_tables"] = {
        c: sorted({b["table"] for b in v if b.get("table")}) for c, v in bs
    }
    opts = {"database_conformance": db.get("database_conformance"), "contract": ct}
    opts |= {"aki_profiles": profs, "time_anchor": tw["definition_time_anchor"]}
    opts["window_defaults"] = tw["score_owner_defaults"]
    return out | {k: v for k, v in opts.items() if v}


def project_concept_result(name, params, ctx, res_obj):
    data = res_obj.data if isinstance(res_obj.data, dict) else {}
    concepts = data.get("concepts") if name == "pe_concepts_search" else None
    if isinstance(concepts, dict) and params.strategy == "search":
        merged, limit = dict(concepts), params.limit
        q, hits = res._terms(params.query), []
        allowed = res.registered_variant_ids() | _COMP.keys()
        for key, aliases in _catalog()[1].items() if q and len(merged) < limit else ():
            if key in allowed and key not in merged:
                terms = {res._terms(alias) for alias in aliases}
                if any(f" {q} " in f" {term} " for term in terms):
                    hits.append((q not in terms, key))
        if hits:
            prof = td._profile(ctx)
            with avail.availability_source_snapshot(prof.schema_database):
                for _, key in sorted(hits)[: limit - len(merged)]:
                    merged[key] = td._definition_row(prof, key)
        rows = {k: _row(k, v) if isinstance(v, dict) else v for k, v in merged.items()}
        return res_obj.model_copy(update={"data": {**data, "concepts": rows}})
    key = data.get("key") if name == "pe_concepts_get" else None
    if isinstance(key, str) and key.strip():
        database = avail.normalize_database_name(str(data.get("database") or ""))
        clinical = _clinical_def(key, database) if database else None
        out = _row(key, data) | ({"clinical_definition": clinical} if clinical else {})
        return res_obj.model_copy(update={"data": out})
    return res_obj
