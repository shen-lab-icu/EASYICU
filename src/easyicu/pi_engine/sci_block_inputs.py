"""Review typed aggregate evidence and candidate content before publication."""

import re
from collections.abc import Iterator

from . import guard, validators
from .contracts import ResultsDocument, ToolContext
from .validators_w2 import _count_range, _PlausibilityParams, _plausibility, _rate_scale

_COUNT_CODES = {"negative_result_count", "events_exceed_n"}
_SCALE_CODES = {
    "invalid_confidence_interval",
    "estimate_outside_interval",
    "nonpositive_ratio",
    "invalid_proportion",
    "invalid_percentage",
    "invalid_p_value",
    "observed_rate_count_mismatch",
}
_DOI = r"10\.\d{4,9}/(?:\\[_&%#$]|[\w.()/:-])+"
_BIB_ID = re.compile(
    rf"(?i)\bPMID\s*:\s*\d{{5,10}}\b|\bDOI\s*:\s*{_DOI}|https?://(?:(?:www\.)?ncbi\.nlm\.nih\.gov/(?:pubmed/\d{{5,10}}|pmc/articles/PMC\d{{5,10}})|(?:pubmed|pmc)\.ncbi\.nlm\.nih\.gov/(?:\d{{5,10}}|articles/PMC\d{{5,10}})|(?:dx\.)?doi\.org/{_DOI})/?(?![\w?=&])"
)
_HEAD = re.compile(r"(?i)^@[a-z]+\s*\{\s*[^,\s{}]+\s*,$")
_FLD = re.compile(
    r"(?i)^(doi|url|note|howpublished|pmid)\s*=\s*[\{\"'](.*)[\}\"']\s*,?$"
)
_REF = re.compile(r"(?i)^(?:references|bibliography|参考文献)$")
_SEC = re.compile(
    r"(?i)^(?:cohort accounting|tables?|figures?|appendix|队列核对说明|附表|\d+\. [A-Z])$"
)


def _clean(lines: list[str], kind: str) -> list[str]:
    if kind == "auto":
        first = next((s.strip() for s in lines if s.lstrip()[:1] not in ("", "%")), "")
        kind = "bibtex" if _HEAD.match(first) else "markdown"
    if kind not in {"bibtex", "pdf"}:
        return lines
    on, out = False, []
    for s in lines:
        t = s.strip()
        if kind == "bibtex":
            on = bool(_HEAD.match(t)) or (on and t != "}")
            if on and (m := _FLD.match(t)):
                f = m[1].lower()
                s = f"{f} = {{{_BIB_ID.sub('', f'{f}:{m[2]}' if f in {'doi', 'pmid'} else m[2])}}}"
        else:
            on = bool(_REF.match(t)) or (on and not _SEC.match(t))
            if on or re.match(r"^\[\d+\]\s+", t):
                s = _BIB_ID.sub("", s)
        out.append(s)
    return out


def aggregate_findings(doc: ResultsDocument, ctx: ToolContext) -> Iterator[str]:
    keys = [(item.id, item.endpoint_id, item.variant_id) for item in doc.estimates]
    if len(keys) != len(set(keys)) or any(not key[0].strip() for key in keys):
        yield "evidence_unavailable"
    prior = bound = None
    for step in doc.cohort_flow:
        if any(n is not None and n < 0 for n in (step.n, step.excluded)):
            yield "cohort_flow_mismatch"
        if prior is not None and step.n is not None and step.excluded is not None:
            p, n, e = (
                _count_range(v, ctx.config.round_to)
                for v in (prior, step.n, step.excluded)
            )
            if p[1] < n[0] + e[0] or p[0] > n[1] + e[1]:
                yield "cohort_flow_mismatch"
        elif bound is not None and step.n is not None:
            r = ctx.config.round_to
            if _count_range(bound, r)[1] < _count_range(step.n, r)[0]:
                yield "cohort_flow_mismatch"
        prior, bound = step.n, bound if step.n is None else step.n
    for issue in _plausibility(doc, _PlausibilityParams(), ctx):
        if issue["code"] in _COUNT_CODES:
            yield "cohort_flow_mismatch"
        if issue["code"] in _SCALE_CODES:
            yield "unit_scale_mismatch"
    floor = max(ctx.config.min_cell, doc.min_cell)
    nums = validators._result_numbers(doc)
    small = any(s == "count" and 0 < v < floor and v == int(v) for v, s, _ in nums)
    issues = validators._small_cell_issues(doc, ctx)
    undecl = any(i["code"] == "disclosure_profile_undeclared" for i in issues)
    if next(validators._privacy_issues(doc, ctx), None) or small or undecl:
        yield "aggregate_disclosure"


def text_findings(text: str, ctx: ToolContext, *, kind: str = "auto") -> Iterator[str]:
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > validators._MAX_TEXT_BYTES
    ):
        yield "evidence_unavailable"
    elif next(validators._metadata_privacy(text, ""), None) or guard.scan_text_lines(
        _clean(text.splitlines(), kind), min_cell=ctx.config.min_cell
    ):
        yield "aggregate_disclosure"


def summary_findings(summaries) -> Iterator[str]:
    for summary in summaries:
        d, n = summary.denominator, summary.numerator
        if n is not None and d is not None and n > d:
            yield "cohort_flow_mismatch"
        for label, value in summary.statistics.items():
            scale = _rate_scale(summary.units or label)
            if (
                scale
                and value is not None
                and not 0 <= value <= (100 if scale == "percent" else 1)
            ):
                yield "unit_scale_mismatch"
