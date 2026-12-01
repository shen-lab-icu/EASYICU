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
    r"positivity|consistency|exchangeability)\b|可交换性|无未测量?混杂|正值性|一致性假设"
)
_DISCLOSURE = (
    r"^\s*(?:(?:in|for) (?:our|this) [^,]+,\s*)?(?:we|(?:our|this|the(?: present| current)?) (?:analysis|study)|identification)"
    r"(?: (?:[a-z]+ly|also|therefore|thus|further|a priori))* (?:assum\w*|requires?|rel(?:y|ies|ied) on)\b|^\s*本(?:研究|分析)假设"
)
_EXTERNAL_STUDY = (
    r"(?i:\b(?:prior|previous|earlier|other|another|published|separate)[\s-]+"
    r"(?:(?!(?:a|an|and|as|at|by|for|from|in|of|on|or|our|that|the|this|to|with)\s)"
    r"[a-z]+(?:-[a-z]+)*\s+)*(?:work|stud(?:y|ies)|trials?|research|analys(?:is|es)|articles?)\b)|"
    r"\b(?!(?:A|An|The|This|Our|That|Current|Present)\b)[A-Z][\w-]*\s+(?i:study|trial)\b"
)
_AMBIGUOUS = r"^(?:(?:the|that) (?:analysis|study|trial|authors)|they|identification)\b"
_OMISSION = r"\b(?:not|never|without assessing|no discussion of|according to|(?:prior|previous|earlier|other) (?:work|study|studies|trials?|research|analys(?:is|es)))\b"
_REFS = r"(?im)^\s*#*\s*(?:references|bibliography|参考文献)\s*$"


def _normalize(value):
    return re.sub(r"[\s_-]+", " ", _text(value).casefold()).strip()


def _label(key):
    candidate = key.removeprefix("custom:").replace(" ", "_")
    if candidate[:1].isalpha() and safe_file_part(candidate) and safe_text(key):
        return key
    return "a model covariate"


def _missing_stat(row, minimum, overall, count_range):
    missing = row.get("missing n")
    if "missing n" not in row and overall:
        pct = row.get("missing pct", row.get("missing percent", row.get("missing %")))
        if isinstance(pct, str) and re.fullmatch(r"\s*\d{1,3}(?:\.\d+)?\s*%\s*", pct):
            pct = float(pct.strip()[:-1])
        denominator = row.get("total n", row.get("n"))
        n = row.get("n", denominator)
        if type(n) is not int or n != denominator:
            return None
        if type(pct) in (int, float) and 20 < pct < 100 and type(denominator) is int:
            low, observed_high = count_range(denominator)
            share = pct / (100 - pct)
            if "total n" in row:
                share = min(pct, 100 - pct) / 100
                num, den = (100 - pct).as_integer_ratio()
                observed_high = observed_high * num // (100 * den)
            if low >= max(minimum, minimum / share):
                return pct, 100, pct - 20, observed_high
    if type(missing) is not int:
        return None
    observed = row.get("n")
    if "total n" in row:
        total = row["total n"]
        observed = total - missing if type(total) is int else None
    if type(observed) is not int or missing + observed <= 0:
        return None
    if all(n == 0 or n >= minimum for n in (missing, observed)):
        low = count_range(missing)[0]  # Test the lower bound against one fifth.
        if "total n" in row:
            high = count_range(total)[1]
            return missing, total, 5 * low - high, high - low
        high = count_range(observed)[1]
        return missing, missing + observed, 4 * low - high, high


def _missing_rates(table, minimum, count_range):
    columns = [_normalize(col) for col in table.columns]
    if len(set(columns)) != len(columns):
        return
    by_term = defaultdict(lambda: defaultdict(set))
    partitions = defaultdict(set)
    for cells in table.rows:
        row = dict(zip(columns, cells))
        term, group = row.get("variable", row.get("covariate")), row.get("group", "")
        model = row.get("model id")
        if not isinstance(term, str) or not isinstance(model, str):
            continue
        valid = isinstance(group, str) and len(cells) == len(columns)
        group = _normalize(group) if valid else ""
        overall = group in _OVERALL
        stat = _missing_stat(row, minimum, overall, count_range) if valid else None
        partitions[model].add(group if valid else None)
        by_term[model, _normalize(term)]["" if overall else group].add(stat)
    for (model, term), groups in by_term.items():
        if "" not in groups and partitions[model] - _OVERALL != groups.keys():
            continue
        selected = [groups[""]] if "" in groups else groups.values()
        if all(len(group) == 1 and None not in group for group in selected):
            stats = (next(iter(group)) for group in selected)
            missing, total, margin, observed_high = map(sum, zip(*stats))
            if margin > 0:
                yield (model, term), 100 * missing / total, observed_high


def complete_case_missingness_findings(document, ctx, count_range):
    remaining = {}
    for estimate in document.estimates:
        method = _normalize(estimate.method)
        complete = method in _REGRESSION or re.search(_COMPLETE, method)
        term_id = estimate.id.removeprefix(f"{estimate.model_id}_")
        if estimate.supported and complete and not re.search(_IMPUTED, method):
            if re.fullmatch(_TERM_ID, term_id) and (term := _normalize(estimate.label)):
                fit_low = count_range(estimate.n)[0] if estimate.n is not None else 0
                remaining[estimate.model_id or estimate.id, term] = estimate.label, fit_low
    minimum = max(document.min_cell, ctx.config.min_cell)
    for i, table in enumerate(document.tables if remaining else ()):
        for term, rate, observed_high in _missing_rates(table, minimum, count_range):
            if term in remaining and remaining[term][1] <= observed_high:
                label = _label(remaining.pop(term)[0])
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
    if "exposure" not in roles.values():
        return
    cutoff = 0
    for key, window in params.windows.items():
        if roles.get(key) == "exposure" and valid_window(window, params.time_zero):
            cutoff = min(cutoff, window.start_hours)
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
                "Timing relative to successive treatment decisions is unknown. Establish when measurements were available."
                if params.exposure_assignment == "time_varying"
                else "Remove downstream adjustment terms or justify a longitudinal design.",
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
        external = False
        for region in manuscript_sentence_context.manuscript_regions(content):
            prose = content[region.start : region.end]
            if region.kind == "heading" and re.fullmatch(_REFS, prose):
                break
            if region.kind != "prose":
                continue
            prose = manuscript_sentence_context.SENTENCE_CITATIONS_RE.sub(" ", prose)
            for text in re.findall(r"[^.!?。！？;\s][^.!?。！？;]*", prose):
                sentence = _normalize(text)
                if external and re.match(_AMBIGUOUS, sentence):
                    continue
                external = bool(re.search(_EXTERNAL_STUDY, text))
                disclosure = re.search(_DISCLOSURE, sentence)
                if not disclosure:
                    continue
                disclosed = re.search(_ASSUMPTION, sentence)
                negated = re.match(
                    r"(?:\s+that\b)?(?:\s*,[^,]+,)?\s*neither\b.*\bnor\b",
                    sentence[disclosure.end() :],
                )
                if disclosed and not negated and not re.search(_OMISSION, sentence):
                    return
        yield _finding(
            "causal_identification_disclosure_missing",
            "The causal analysis lacks identification-assumptions disclosure in the manuscript.",
            "State the identifying assumptions, including exchangeability, positivity, and consistency.",
            path,
            severity="warning",
        )
        return
