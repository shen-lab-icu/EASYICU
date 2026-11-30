"""Clinical-epidemiology advisories over aggregate results and declared timing."""

import re
from collections import defaultdict

from easyicu.research_agent.contracts import manuscript_sentence_context

from .guard import safe_file_part, safe_text
from .validators import _RESULTS, _finding, _manuscript_sources, _text

_TERM_ID = r"^(?:linear|logistic|cox)_\d+$"
_REGRESSION = {"logistic", "linear", "cox ph", "cox ph patient sandwich"}
_COMPLETE = r"\b(complete cases?|listwise deletion|psm paired|iptw sandwich)\b"
_IMPUTED = r"\b(?:imput\w*|mice|fiml|ipw missing|observed data)\b"
_OVERALL = {"", "all", "overall", "total"}
_CAUSAL = (
    r"\b(?:iptw|aiptw|psm|tte|ccw|msm|target trial|clone censor\w*|"
    r"g ?(?:formula|comp\w*|estimation|methods?)|marginal structural models?|"
    r"propensity(?: score)? (?:match\w*|weight\w*)|"
    r"inverse probability (?:of )?treatment weight\w*)\b"
)
_ASSUMPTION = (
    r"\b(?:conditional exchangeability|no unmeasured confounding|ignorability|"
    r"sutva|no interference|common support|propensity score overlap|"
    r"(?:positivity|consistency|exchangeability) assumption|"
    r"assum\w* (?:positivity|consistency|exchangeability)|"
    r"exchangeability.{0,40}\bpositivity)\b|可交换性|无未测量?混杂|正值性|一致性假设"
)
_OMISSION = r"\b(?:(?:did|do|were|was|are|is) not|without assessing|no discussion of)\b"
_REFS = r"(?im)^\s*#*\s*(?:references|bibliography|参考文献)\s*$"


def _normalize(value):
    return re.sub(r"[\s_-]+", " ", _text(value).casefold()).strip()


def _label(key):
    candidate = key.removeprefix("custom:").replace(" ", "_")
    if candidate[:1].isalpha() and safe_file_part(candidate) and safe_text(key):
        return key
    return "a model covariate"


def _missing_stat(row, minimum, overall):
    missing = row.get("missing n")
    if "missing n" not in row and overall:
        pct = row.get("missing pct", row.get("missing percent", row.get("missing %")))
        if isinstance(pct, str) and re.fullmatch(r"\s*\d{1,3}(?:\.\d+)?\s*%\s*", pct):
            pct = float(pct.strip()[:-1])
        if type(pct) in (int, float) and 0 <= pct <= 100:
            return pct, 100
    if type(missing) is not int:
        return None
    observed = row.get("n")
    if "total n" in row:
        total = row["total n"]
        observed = total - missing if type(total) is int else None
    if type(observed) is not int or missing + observed <= 0:
        return None
    if all(n == 0 or n >= minimum for n in (missing, observed)):
        return missing, missing + observed


def _missing_rates(table, minimum):
    columns = [_normalize(col) for col in table.columns]
    if len(set(columns)) != len(columns):
        return
    by_term = defaultdict(lambda: defaultdict(set))
    for cells in table.rows:
        row = dict(zip(columns, cells))
        term, group = row.get("variable", row.get("covariate")), row.get("group", "")
        if not isinstance(term, str):
            continue
        valid = isinstance(group, str) and len(cells) == len(columns)
        group = _normalize(group) if valid else ""
        overall = group in _OVERALL
        stat = _missing_stat(row, minimum, overall) if valid else None
        by_term[_normalize(term)]["" if overall else group].add(stat)
    for term, groups in by_term.items():
        selected = [groups[""]] if "" in groups else groups.values()
        if all(len(group) == 1 and None not in group for group in selected):
            missing, total = map(sum, zip(*(next(iter(group)) for group in selected)))
            yield term, 100 * missing / total


def complete_case_missingness_findings(document, ctx):
    terms = set()
    for estimate in document.estimates:
        method = _normalize(estimate.method)
        complete = method in _REGRESSION or re.search(_COMPLETE, method)
        if estimate.supported and complete and not re.search(_IMPUTED, method):
            terms.update(d.key for d in document.definitions if d.role == "covariate")
            if method in _REGRESSION and re.fullmatch(_TERM_ID, estimate.id):
                terms.add(estimate.label)
    remaining = {_normalize(term): term for term in sorted(terms) if term.strip()}
    minimum = max(document.min_cell, ctx.config.min_cell)
    for i, table in enumerate(document.tables if remaining else ()):
        for term, rate in _missing_rates(table, minimum):
            if term in remaining and rate > 20:
                label = _label(remaining.pop(term))
                yield _finding(
                    "complete_case_high_missingness",
                    f"Covariate '{label}' exceeds 20% missingness (rounded {rate:.0f}%) under complete-case analysis.",
                    "Report a missing-data sensitivity analysis and assess complete-case bias.",
                    f"{_RESULTS}#/tables/{i}",
                    severity="warning",
                )


def post_treatment_findings(document, params, valid_window):
    roles = {d.key: d.role for d in document.definitions}
    roles.update({d.variant: d.role for d in document.definitions if d.variant})
    cutoff = 0
    for key, window in params.windows.items():
        if roles.get(key) == "exposure" and valid_window(window, params.time_zero):
            cutoff = min(cutoff, window.end_hours)
    for term in params.covariates or ():
        role = roles.get(term.key, term.role)
        if role in {"exposure", "outcome"} or term.role == "outcome":
            continue
        window = term.window or params.windows.get(term.key)
        if not window or not valid_window(window, params.time_zero):
            continue
        if window.start_hours > cutoff:
            yield _finding(
                "post_treatment_adjustment",
                f"Covariate '{_label(term.key)}' starts after exposure or time zero.",
                "Remove downstream adjustment terms or justify a longitudinal design.",
                f"{_RESULTS}#/definitions",
                severity="warning",
            )


def causal_identification_findings(document, ctx):
    methods = (_normalize(e.method) for e in document.estimates if e.supported)
    if not any(re.search(_CAUSAL, method) for method in methods):
        return
    for path, content in _manuscript_sources(ctx):
        if not content:
            continue
        body = re.split(_REFS, content, maxsplit=1)[0]
        for region in manuscript_sentence_context.manuscript_regions(body):
            if region.kind != "prose":
                continue
            prose = body[region.start : region.end]
            for sentence in re.split(r"[.!?。！？;]", _normalize(prose)):
                disclosed = re.search(_ASSUMPTION, sentence)
                if disclosed and not re.search(_OMISSION, sentence):
                    return
        yield _finding(
            "causal_identification_disclosure_missing",
            "The causal analysis lacks identification-assumptions disclosure in the manuscript.",
            "State the identifying assumptions, including exchangeability, positivity, and consistency.",
            path,
            severity="warning",
        )
        return
