"""Review typed aggregate evidence and candidate content before publication."""

from collections.abc import Iterator

from . import guard, validators
from .contracts import ResultsDocument, ToolContext
from .validators_w2 import _count_range, _PlausibilityParams, _plausibility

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


def aggregate_findings(doc: ResultsDocument, ctx: ToolContext) -> Iterator[str]:
    keys = [(item.id, item.endpoint_id, item.variant_id) for item in doc.estimates]
    if len(keys) != len(set(keys)) or any(not key[0].strip() for key in keys):
        yield "evidence_unavailable"
    prior = None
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
        prior = step.n
    for issue in _plausibility(doc, _PlausibilityParams(), ctx):
        if issue["code"] in _COUNT_CODES:
            yield "cohort_flow_mismatch"
        if issue["code"] in _SCALE_CODES:
            yield "unit_scale_mismatch"
    if next(validators._privacy_issues(doc, ctx), None):
        yield "aggregate_disclosure"


def text_findings(text: str, ctx: ToolContext) -> Iterator[str]:
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > validators._MAX_TEXT_BYTES
    ):
        yield "evidence_unavailable"
    elif next(validators._metadata_privacy(text, ""), None) or guard.scan_text_lines(
        text.splitlines(), min_cell=ctx.config.min_cell
    ):
        yield "aggregate_disclosure"


def summary_findings(summaries) -> Iterator[str]:
    for summary in summaries:
        d, n = summary.denominator, summary.numerator
        if n is not None and d is not None and n > d:
            yield "cohort_flow_mismatch"
        for label, value in summary.statistics.items():
            unit = (summary.units or label).strip().casefold()
            upper = {
                "proportion": 1,
                "fraction": 1,
                "percent": 100,
                "percentage": 100,
                "%": 100,
            }.get(unit)
            if upper is not None and value is not None and not 0 <= value <= upper:
                yield "unit_scale_mismatch"
