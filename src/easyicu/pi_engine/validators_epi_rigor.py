"""Clinical-epidemiology rigor validators (X169/N08; legacy clinical.py:119)."""

import json
import math
import re
from pathlib import Path

from .advisories import _EVENT, _footer
from .guard import _identifier, safe_text
from .receipts import read_analysis
from .validators import _RESULTS, _finding, _manuscript_sources, _text

_SKIP = {"describe", "missing_data", "ipw_missing", "multiple_testing", "prevalence"}
_MISS = r"\b(?:multiple\s+imputation|mice|rubin|ipw\s+missing|fiml|tipping\s+point)\b"
_DESC = r"\b(?:observed|crude|binomial|wilson|jeffreys|descriptive|summary|kaplan|km)\b"
_TT = r"\b(?:target\s+trial|clone\s+censor\w*|ccw|sequential\s+trial)\b"
_GM = r"\b(?:g\s*(?:formula|comp\w*|estimation|method\w*)|marginal\s+structural|msm)\b"
_PS = r"\b(?:psm|propensity(?:\s+score)?\s+match\w*|ps\s+match\w*)\b"
_IP = r"\b(?:iptw|aiptw|aipw|tmle|doubly\s+robust|overlap\s+weight\w*|ps\s+weight\w*|propensity(?:\s+score)?\s+weight\w*|inverse\s+probability(?:\s+of)?\s+treatment)\b"
_CFAM = (("target trial", _TT), ("g-methods", _GM), ("PSM", _PS), ("IPTW", _IP))
_REFS = r"(?im)^[ \t]*#{1,6}[ \t]+(?:references|bibliography|参考文献)\b.*$"
_NEG = r"\b(?:did\s+not|do\s+not|does\s+not|without|omit\w*|lack\w*|never)\s+(?:\w+\s+){0,3}(?:causal\s+)?(?:identif\w*\s+)?assumptions?\b"
_EXID = r"\b(?:(?:untestable\s+)?causal(?:\s+identif\w*)?|identif(?:ication|ying|iability))\s+assumptions?\b|因果识别假设|识别假设"
_EXCH = r"\b(?:conditional\s+)?exchangeab\w*\b|\b(?:strong\s+)?ignorab\w*\b|\bunconfounded\w*\b|\bno\s+(?:unmeasured|residual)\s+confound\w*\b|可交换性|无未测(?:量)?混杂"
_NPOS = r"\b(?:blood\s+culture|culture|test|screen\w*|assay|swab|pcr|covid|sars|gram|microb\w*|pathogen|viral|bacterial|fungal|antigen|antibody|biomarker|sepsis|false|true)\s+positivity\b"
_POS = r"\bpositivity\b|\bcommon\s+support\b|\bpropensity(?:\s+score)?\s+overlap\b|正值性|阳性假设|共同支撑"
_CONS = r"\bsutva\b|\bno\s+interference\b|\bwell[- ]defined\s+(?:intervention|treatment|exposure)s?\b|\bconsistency\b(?=.{0,60}\b(?:assumption|exchangeab|positivity|identif|causal|sutva|ignorab))|\b(?:assumption|exchangeab|positivity|identif|causal|sutva|ignorab)\w*.{0,60}\bconsistency\b|一致性假设|稳定单位处理值"
_ABS = b"easyicu.pi_engine.absence_semantics"


def _n(v):
    return " ".join(re.split(r"[\s_\-]+", _text(v).strip().casefold()))


def _safe(v):
    s = v.strip() if isinstance(v, str) else ""
    ok = s and len(s) <= 64 and not _identifier(s) and safe_text(s)
    return s if ok else "a model covariate"


def _warn(c, m, f, loc):
    return _finding(c, m, f, loc, severity="warning")


def _journal(ctx):
    calls = []
    try:
        j = read_analysis(ctx) if ctx else {}
        for c in j.get("analyses") or ():
            t, a = c.get("tool", ""), c.get("effective_arguments") or c.get("arguments")
            if t.startswith("pe_methods_") and t[11:] not in _SKIP and a:
                m = a.get("model") or {}
                xs = m.get("covariates") or m.get("confounders") or m.get("predictors")
                cs = [x for x in (xs or ()) if isinstance(x, str) and x.strip()]
                calls.append((t[11:], a.get("table_path"), cs))
        return j, calls
    except Exception:
        return {}, []


def _tbl_pcts(doc):
    out, vcols = {}, ("variable", "covariate", "feature", "column", "name", "key")
    for ti, tbl in enumerate(doc.tables):
        cs = [_n(c) for c in tbl.columns]
        mc = (None, 0.0)
        for c, raw in zip(cs, tbl.columns):
            if "missing" in c and (re.search(r"pct|percent", c) or "%" in raw):
                mc = (c, 100.0)
                break
            if "missing" in c and re.search(r"frac|rate|prop", c):
                mc = (c, 1.0)
        tk = "total n" if "total n" in cs else "n total" if "n total" in cs else None
        grp = {}
        for r in tbl.rows:
            if len(r) != len(cs):
                continue
            row = dict(zip(cs, r))
            vn = next((row[k] for k in vcols if isinstance(row.get(k), str)), "")
            if not vn.strip():
                continue
            gk = _n(row["group"]) if isinstance(row.get("group"), str) else ""
            raw, cap = (row[mc[0]], mc[1]) if mc[0] else (None, 0.0)
            v = float(raw) if type(raw) in (int, float) and math.isfinite(raw) else -1
            if v < 0 and cap == 100.0 and isinstance(raw, str):
                m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*%\s*$", raw)
                v = float(m[1]) if m else -1
            p = v * (100.0 / cap) if cap > 0 and 0 <= v <= cap else None
            if p is None:
                mn, nv = row.get("missing n", row.get("missing")), row.get(tk or "n")
                if type(mn) is int and type(nv) is int and mn >= 0 and nv >= 0:
                    den = nv if tk else nv + mn
                    p = 100.0 * mn / den if den > 0 and mn <= den else None
            if p is not None:
                grp.setdefault(_n(vn), {}).setdefault(gk, p)
        for vk, gs in grp.items():
            ov = next(
                (v for g, v in gs.items() if g in {"all", "total", "overall", ""}), None
            )
            val = ov if ov is not None else sum(gs.values()) / len(gs)
            out.setdefault(vk, (val, f"{_RESULTS}#/tables/{ti}"))
    return out


def complete_case_missingness_findings(doc, ctx):
    if doc is None:
        return
    j, calls = _journal(ctx)
    seen = {c.get("tool") for c in (j.get("analyses") or ()) if isinstance(c, dict)}
    seen.update(j.get("advisory_methods") or ())
    ts = [f"{e.method} {e.label}" for e in doc.estimates if e.supported]
    ts += [f"{t.id} {t.title}" for t in doc.tables]
    if seen & {"pe_methods_missing_data", "pe_methods_ipw_missing"}:
        return
    if any(re.search(_MISS, _n(t)) for t in ts):
        return
    covs = [c for _, _, cs in calls for c in cs]
    if not covs:
        es = [e for e in doc.estimates if e.supported and e.method.strip()]
        if any(not re.search(_DESC, _n(e.method)) for e in es):
            covs = [d.key for d in doc.definitions if d.role == "covariate"]
    tpcts, ppcts, done = _tbl_pcts(doc) if covs else {}, {}, set()
    for _, tp, _ in calls if ctx and covs else ():
        try:
            meta = _footer(Path(tp), ctx) if isinstance(tp, str) else None
            tags = json.loads((meta.metadata or {}).get(_ABS, b"{}")) if meta else {}
            if not meta or meta.num_rows < max(ctx.config.min_cell, 10):
                continue
            for i in range(meta.num_columns):
                k = meta.schema.column(i).path
                if _identifier(k) or tags.get(k) in _EVENT:
                    continue
                rgs = range(meta.num_row_groups)
                st = [meta.row_group(r).column(i).statistics for r in rgs]
                if st and all(s and s.has_null_count for s in st):
                    pct = 100.0 * sum(s.null_count for s in st) / meta.num_rows
                    ppcts.setdefault(_n(k), pct)
        except Exception:
            continue
    for var in dict.fromkeys(covs):
        vk = _n(var)
        pct, loc = tpcts.get(vk, (ppcts.get(vk), "receipts/analysis_calls.json"))
        if vk not in done and pct is not None and pct > 20.0 + 1e-9:
            done.add(vk)
            lbl = f"{round(pct)}%" if round(pct) > 20 else ">20%"
            msg = f"Covariate '{_safe(var)}' has {lbl} missingness (>20%) under complete-case analysis."
            fix = "Run MI/IPW sensitivity analysis and disclose complete-case bias."
            yield _warn("complete_case_high_missingness", msg, fix, loc)


def post_treatment_adjustment_findings(doc, params, _ctx=None):
    tz = _n(getattr(params, "time_zero", "") or "") if params else ""
    if doc is None or not tz:
        return
    outs, exps, ptrs = set(), set(), {}
    for i, d in enumerate(doc.definitions):
        for k in (d.key, d.variant):
            if k:
                ptrs[k] = f"/definitions/{i}"
                (outs if d.role == "outcome" else exps).add(k) if d.role in (
                    "outcome",
                    "exposure",
                ) else None

    def ok(w):
        s, e = getattr(w, "start_hours", None), getattr(w, "end_hours", None)
        o = getattr(w, "origin", None)
        if type(s) not in (int, float) or type(e) not in (int, float):
            return False
        if not (math.isfinite(s) and math.isfinite(e) and e >= s):
            return False
        return isinstance(o, str) and _n(o) == tz

    wins = getattr(params, "windows", None) or {}
    ends = [w.end_hours for k, w in wins.items() if k in exps and ok(w)]
    cut = min(0.0, *ends) if ends else 0.0
    for term in getattr(params, "covariates", None) or ():
        k, w = getattr(term, "key", ""), getattr(term, "window", None)
        if k in outs | exps or getattr(term, "role", None) == "outcome":
            continue
        if ok(w) and w.start_hours > cut:
            msg = f"Covariate '{_safe(k)}' window starts after exposure or time zero."
            fix = "Remove post-treatment covariates or use a longitudinal design."
            loc = f"{_RESULTS}#{ptrs.get(k, '/definitions')}"
            yield _warn("post_treatment_adjustment", msg, fix, loc)


def causal_identification_findings(doc, ctx, *, manuscript=None):
    if doc is None:
        return
    ms = [_n(e.method) for e in doc.estimates if e.supported]
    ms += [_n(t) for t, _, _ in _journal(ctx)[1]]
    fam = None
    for m in ms:
        fam = next((lbl for lbl, pat in _CFAM if re.search(pat, m)), None)
        if fam is None and re.search(r"\bipw\b", m) and "missing" not in m:
            fam = "IPTW"
        if fam:
            break
    if fam is None:
        return
    srcs = []
    if isinstance(manuscript, str) and manuscript.strip():
        srcs = [("manuscript/manuscript.md", manuscript)]
    elif manuscript is None and ctx is not None:
        srcs = [(p, c) for p, c in _manuscript_sources(ctx) if isinstance(c, str)]
        srcs = [(p, c) for p, c in srcs if c.strip()]
    for _, text in srcs:
        body = re.sub(r"```[\s\S]*?```|<!--[\s\S]*?-->", " ", _text(text))
        body = body[: m.start()] if (m := re.search(_REFS, body)) else body
        if re.search(_EXID, re.sub(_NEG, " ", body, flags=re.I), re.I):
            return
        n_pos = re.sub(_NPOS, " ", body, flags=re.I)
        h1, h2 = bool(re.search(_EXCH, body, re.I)), bool(re.search(_POS, n_pos, re.I))
        if h1 + h2 + bool(re.search(_CONS, body, re.I | re.S)) >= 2:
            return
    if srcs:
        msg = f"Causal estimand ({fam}) lacks identification-assumptions disclosure in Methods/manuscript."
        fix = "Disclose causal identification assumptions (exchangeability, positivity, consistency) in Methods."
        yield _warn("causal_identification_disclosure_missing", msg, fix, srcs[0][0])


def validity_epi_rigor_findings(doc, ctx):
    yield from complete_case_missingness_findings(doc, ctx)
    yield from causal_identification_findings(doc, ctx)
