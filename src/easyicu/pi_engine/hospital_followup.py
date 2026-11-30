"""Authorized raw-source hospital-mortality follow-up for pi_engine."""

from pathlib import Path
from easyicu.research_agent.acquisition import hospital_mortality_followup as h
from easyicu.webserver import raw_source_authority as r

KEYS = frozenset({"hospital_death", "death_time_hours", "hospital_followup_time_hours"})
Err = r.RawSourceAuthorityError


def check(outcomes, registered, renal):
    for c in outcomes:
        if c.key in KEYS and (c.window or c.absence or c.definition_versions):
            return "Hospital follow-up outcomes must be stay-level."
        if c.key not in KEYS and c.key not in registered and not renal(c.key):
            return "outcomes must be registered outcome or renal concepts"


def derive(data_path, database, outcome_keys):
    if not (keys := sorted(outcome_keys & KEYS)):
        return None
    db = str(database or "").strip().lower().replace("-", "_")
    fam = r._DATABASE_ALIASES.get("miiv" if db == "miiv_demo" else db)
    if not (prof := r._HOSPITAL_SOURCE_PROFILES.get(fam)):
        raise r._hospital_followup_unsupported(db or "unknown")
    root = r._regular_directory(Path(data_path or ""), label="raw source root")
    fs = []
    for t in prof["tables"]:
        p = r._regular_descendant(root, f"{t}.parquet", label=f"{t} table")
        cols, sha = r._table_schema_and_digest(p, table=t, database=fam)
        cols = r._table_read_columns(t, r._require_table_schema(set(cols), table=t))
        fs.append(r._read_verified_table(p, sha, table=t, columns=cols))
    try:
        if fam == "eicu":
            fup = h.derive_eicu_hospital_mortality_followup(fs[0], database=db)
        else:
            fup = h.derive_mimic_iv_hospital_mortality_followup(*fs)
    except h.HospitalMortalityFollowupError as exc:
        raise Err("raw_source_authority_hospital_followup_invalid", str(exc)) from exc
    return fam, prof["materializer"], fup, keys


def attach(table, flow, res, id_col, ctx, pub):
    fam, mat, fup, keys = res
    idx, e, ids = fup.frame.set_index("stay_id"), fup.exclusions, table[id_col]
    bad = ids.dtype in (bool, "boolean") or bool in map(type, ids)
    if bad or not set(ids) <= set(idx.index) | set(e.stay_id):
        raise Err("hospital_followup_source_coverage_incomplete", "gap")
    known = ids.isin(idx.index)
    kept = table.loc[known].join(idx[keys], on=id_col)
    flow["hospital_followup"] = {"n": len(kept), "excluded": int((~known).sum())}
    ex = e.loc[e.stay_id.isin(ids[~known]), "reason_code"].value_counts()
    rs = [{"label": str(k), "n": pub(int(v), ctx)} for k, v in sorted(ex.items())]
    meta = {"database": fam, "materializer": mat, "time_origin": "icu_admission"}
    out = meta | {"time_unit": "hours", "exclusion_reasons": rs}
    return kept, out if len(kept) >= ctx.config.min_cell else None
