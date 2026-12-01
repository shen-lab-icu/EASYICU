"""Review typed aggregate evidence and candidate content before publication."""

import re
from collections.abc import Iterator
from itertools import dropwhile
from unicodedata import normalize

from . import guard, validators
from .contracts import ResultsDocument, ToolContext
from .tools_results import _parse_bibtex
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
    rf"(?i)\b(?:PMID\s*:\s*\d{{5,10}}\b|DOI\s*:\s*{_DOI}|https?://"
    rf"(?:(?:www\.ncbi\.nlm\.nih\.gov/pubmed|pubmed\.ncbi\.nlm\.nih\.gov)/\d{{5,10}}"
    rf"|(?:dx\.)?doi\.org/{_DOI})/?)(?![\w/?=&])"
)
_BIB_FIELD = re.compile(r"(doi|url|note)\s*=\s*\{(.*)\},?", re.I)
_PDF_LINES = re.compile(r"(?m)^ *\[\d+\] +\S.*(?:\n {3,}(?!\[\d+\])\S.*)*|^.*")


def _citation_lines(text: str, kind: str, bib: bytes) -> Iterator[str]:
    identifier_end = re.compile(_BIB_ID.pattern + r"\.?\s*\Z")

    def canonical_entry(body: str, *, pdf=False) -> tuple[str, str]:
        # Keep the identifier literal while reconciling renderer typography.
        identifier = identifier_end.search(body)
        prose = body[: identifier.start()] if identifier else body
        ident = identifier[0].strip() if identifier else ""
        if pdf:
            parts = re.split(r"(?<=[^\W\d_])(---?|[-‐‑‒–—―−])\n +(?=[^\W\d_])", prose)
            parts[::2] = [re.escape(canonical_prose(part)) for part in parts[::2]]
            parts[1::2] = ["-?" if dash in "-‐" else "- ?" for dash in parts[1::2]]
            return "".join(parts), ident
        return canonical_prose(prose), ident

    def canonical_prose(prose: str) -> str:
        prose = re.sub(r"---?", "-", prose)
        prose = prose.replace("``", '"').replace("''", '"')
        prose = prose.translate(str.maketrans("`‘’“”‐‑‒–—―−", "'''\"\"-------"))
        prose = re.sub(r"[ﬀ-ﬆ]", lambda m: normalize("NFKC", m[0]), prose)
        return " ".join(prose.split())

    bibliography, starts = False, set()
    bib_ok = kind == "bibtex" and _parse_bibtex(text, starts=starts)[0]
    valid, entries = _parse_bibtex(bib.decode()) if kind == "pdf" else (False, [])
    tails = []
    for _, _, f in entries if valid else ():
        ident = "doi:" + f["doi"] if "doi" in f else f.get("note", "").split("; ")[0]
        authors = f.get("author", "").strip("{}").replace("} and {", "; ")
        venue = f.get("journal") or f.get("howpublished") or f.get("booktitle")
        parts = (authors, f.get("title", "").strip("{}"), venue, f.get("year"))
        if parts[1] and _BIB_ID.fullmatch(ident):
            body = ". ".join(filter(None, (*parts, ident.replace(" ", "")))) + "."
            tails.append(canonical_entry(re.sub(r"\\([&%$#_{}])", r"\1", body)))
    for match in _PDF_LINES.finditer(text):
        line = match[0]
        stripped = line.strip()
        if kind == "bibtex":
            field = _BIB_FIELD.fullmatch(stripped) if bib_ok else None
            if field and match.end() - len(line.lstrip()) in starts:
                name, value = field.groups()
                tagged = f"doi:{value}" if name.lower() == "doi" else value
                pieces = tagged.split("; ") if name.lower() == "note" else [tagged]
                line = "; ".join(dropwhile(_BIB_ID.fullmatch, pieces))
        elif kind == "pdf" and stripped:
            if bibliography and re.match(r"^\[\d+\] ", stripped):
                body = stripped.split(maxsplit=1)[1]
                pattern, ident = canonical_entry(body, pdf=True)
                if any(ident == i and re.fullmatch(pattern, p) for p, i in tails):
                    line = identifier_end.sub("", line)
            else:
                bibliography = stripped.casefold() in (
                    "references",
                    "bibliography",
                    "参考文献",
                )
        yield from line.splitlines()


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
    counts = validators._result_numbers(doc)
    issue = next(validators._small_cell_issues(doc, ctx), {})
    small = any(s == "count" and 0 < v < floor and v == int(v) for v, s, _ in counts)
    if (
        small
        or issue.get("location", "").endswith("#/database")
        or next(validators._privacy_issues(doc, ctx), None)
    ):
        yield "aggregate_disclosure"


def text_findings(
    text: str, ctx: ToolContext, *, kind: str = "markdown", bib: bytes = b""
) -> Iterator[str]:
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > validators._MAX_TEXT_BYTES
    ):
        yield "evidence_unavailable"
    elif next(validators._metadata_privacy(text, ""), None) or guard.scan_text_lines(
        _citation_lines(text, kind, bib), min_cell=ctx.config.min_cell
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
