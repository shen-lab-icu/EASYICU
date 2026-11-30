"""Scientific preflight for manuscript and export under the results lock."""

import json
from hashlib import sha256
from itertools import chain
from subprocess import SubprocessError

from . import validators as audit
from .contracts import ResultsDocument
from .sci_block import refusal
from .sci_block_bindings import bound_findings
from .sci_block_inputs import aggregate_findings, summary_findings, text_findings

RENDER_SEAL = "manuscript/scientific-review.json"
_MANUSCRIPT = (audit._MANUSCRIPT, audit._PDF, audit._BIB)
_ERRORS = (OSError, ValueError, TypeError, AttributeError, KeyError, SubprocessError)
_UNAVAILABLE = "evidence_unavailable"


def _digest(payload):
    return sha256(payload).hexdigest()


def _json(payload):
    result = json.loads(
        payload,
        object_pairs_hook=audit._unique_fields,
        parse_constant=audit._finite_float,
        parse_float=audit._finite_float,
    )
    if not isinstance(result, dict):
        raise ValueError("Invalid review document")
    return result


def review_manuscript(ctx, document, markdown, artifacts=None, *, stage="manuscript"):
    """Return a refusal, a staged render seal, or None for pre-render approval."""
    try:
        if not isinstance(document, ResultsDocument) or ctx.config.round_to < 1:
            return refusal(_UNAVAILABLE, stage)
        try:
            evidence = audit._read(ctx.workspace, "receipts/analysis_calls.json")
        except FileNotFoundError:
            evidence = b'{"analyses":[]}'
        checks = chain(
            aggregate_findings(document, ctx),
            text_findings(markdown, ctx, kind="markdown"),
            bound_findings(document, ctx, _json(evidence)),
        )
        if rule := next(checks, None):
            return refusal(rule, stage)
        if artifacts is None:
            return None
        md, pdf, bib = (artifacts[path] for path in _MANUSCRIPT)
        if md != markdown.encode() or max(len(pdf), len(bib)) > audit._MAX_PDF_BYTES:
            return refusal(_UNAVAILABLE, stage)
        for kind, text in (("pdf", audit._pdf_text(pdf)), ("bibtex", bib.decode())):
            if text.strip() and (
                rule := next(text_findings(text, ctx, kind=kind), None)
            ):
                return refusal(rule, stage)
        parts = (document.model_dump_json().encode(), evidence, md, pdf, bib)
        return json.dumps(["scientific-review/1", *map(_digest, parts)]).encode()
    except (*_ERRORS, RecursionError):
        return refusal(_UNAVAILABLE, stage)


def review_export(ctx, document, params, aggregate, entries):
    try:
        summaries = chain(params.exposure_summaries.values(), params.outcomes.values())
        if rule := next(summary_findings(summaries), None):
            return refusal(rule, "export")
        if next(audit._metadata_privacy(_json(aggregate), ""), None):
            return refusal("aggregate_disclosure", "export")
        artifacts = {
            p: audit._read(ctx.workspace, p, audit._MAX_PDF_BYTES) for p in _MANUSCRIPT
        }
        markdown = artifacts[audit._MANUSCRIPT].decode()
        seal = review_manuscript(ctx, document, markdown, artifacts, stage="export")
        if not isinstance(seal, bytes):
            return seal
        if seal != audit._read(ctx.workspace, RENDER_SEAL) or any(
            [e["sha256"] for e in entries if e["path"] == p] != [_digest(b)]
            for p, b in artifacts.items()
        ):
            return refusal(_UNAVAILABLE, "export")
        return {
            "scientific_review_seal": _digest(
                seal + aggregate + json.dumps(entries).encode()
            )
        }
    except (*_ERRORS, RecursionError):
        return refusal(_UNAVAILABLE, "export")
