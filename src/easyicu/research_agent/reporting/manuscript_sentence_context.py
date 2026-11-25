"""Locate and edit sentences in Writer Markdown using the shared context contract."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ..authority.evidence_store import EvidenceEnforcementError
from ..bounded_repair import RepairFeedback
from ..contracts.manuscript_sentence_context import (
    AUDIT_SENTENCE_CITATIONS_RE,
    EVIDENCE_LINK_PATTERN,
    EVIDENCE_TOKEN_PATTERN,
    ContextualSentenceDeletion,
    coalesced_sentence_deletions,
    contextual_sentence_deletion,
    has_dependent_opener,
    manuscript_regions,
    prose_label_end,
    prose_sentences,
    sentence_deletion_bounds,
)
from .manuscript_surface import MANUSCRIPT_SECTION_LENGTH_TARGETS, manuscript_section_key

__all__ = [
    "ContextualSentenceDeletion",
    "LOSS_STOP",
    "NUMERIC_REMOVAL",
    "SentenceDeletionEdit",
    "SentenceSpan",
    "contextual_sentence_deletion",
    "delete_spans",
    "has_dependent_opener",
    "sentence_deletion_edits",
    "sentence_key",
    "sentence_spans",
]

NUMERIC_REMOVAL = "MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE"
LOSS_STOP = "MANUSCRIPT_BINDING_FILTER_LOSS_STOP"

_SECTION_KEYS = frozenset((*MANUSCRIPT_SECTION_LENGTH_TARGETS, "title", "conclusion"))
_EVIDENCE_REFERENCE = re.compile(rf"(?P<token>{EVIDENCE_TOKEN_PATTERN})|(?P<link>{EVIDENCE_LINK_PATTERN})")


def sentence_key(text: str) -> str:
    """Normalize scaffolds and rendered citations to the same internal key."""
    text = AUDIT_SENTENCE_CITATIONS_RE.sub("", text)
    return _normalized_text(text).casefold()


def _normalized_text(text: str) -> str:
    return " ".join(re.sub(r"\s+([.!?。！？])", r"\1", text).split())


def _sentence_evidence_names(text: str) -> frozenset[str]:
    names = set()
    for reference in _EVIDENCE_REFERENCE.finditer(text):
        if token := reference["token"]:
            names.add(token[len("{evidence:"):-1].strip())
        else:
            # Binding preserves the requested name as the link label, even
            # when the evidence path contains a different canonical ID.
            names.add(reference["link"].split("](", 1)[0][1:])
    return frozenset(names)


@dataclass(frozen=True)
class SentenceSpan:
    section: str
    start: int
    end: int
    key: str
    evidence_ids: frozenset[str] = frozenset()
    structural: bool = False
    section_heading: str | None = None


def _heading_owner(heading: str) -> tuple[str, str]:
    """Resolve an H2 alias or an exact section name before a colon."""
    key = manuscript_section_key(heading)
    if key in _SECTION_KEYS:
        return key, heading.strip()
    label = re.split(r"[:：]", heading, maxsplit=1)[0].strip()
    owner = manuscript_section_key(label)
    return (owner, label) if owner in _SECTION_KEYS else (key, "")


def sentence_spans(
    text: str, *, include_structural: bool = False, inline_sections: bool = False,
) -> tuple[SentenceSpan, ...]:
    """Locate prose and optionally complete Markdown lines in source coordinates."""
    sentences = []
    section = "title"
    for region in manuscript_regions(text):
        raw = text[region.start:region.end]
        if region.kind == "blank":
            continue
        if region.kind == "prose":
            body_start = prose_label_end(raw)
            body = raw[body_start:]
            owner = section
            if inline_sections and section == "abstract" and body_start:
                owner = manuscript_section_key(raw[:body_start].strip(" *\t:："))
            for sentence in prose_sentences(body):
                fragment = body[sentence.start:sentence.end]
                if key := sentence_key(fragment):
                    offset = region.start + body_start
                    sentences.append(SentenceSpan(
                        owner, offset + sentence.start, offset + sentence.end, key,
                        _sentence_evidence_names(fragment),
                    ))
            continue
        heading_label = None
        if region.heading is not None:
            section, heading_label = _heading_owner(region.heading)
        if include_structural and region.complete:
            sentences.append(SentenceSpan(
                section, region.start, region.end, sentence_key(raw),
                _sentence_evidence_names(raw), structural=True, section_heading=heading_label,
            ))
    return tuple(sentences)


def _section_heading_replacement(span: SentenceSpan) -> str:
    """Keep a rejected H2's section delimiter when its owner is unambiguous."""
    if span.section_heading:
        return "## " + span.section_heading
    raise EvidenceEnforcementError(
        f"{LOSS_STOP}: a rejected section heading has no Writer section owner.",
        detail={"code": LOSS_STOP, "losses": [], "removals": [
            RepairFeedback(NUMERIC_REMOVAL, "manuscript").as_dict(),
        ]},
    )


@dataclass(frozen=True)
class SentenceDeletionEdit:
    start: int
    end: int
    replacement: str
    owners: tuple[SentenceSpan, ...]
    dependent_sentences: tuple[str, ...] = ()


def sentence_deletion_edits(
    text: str, spans: Sequence[SentenceSpan], *, extend_context: bool = False,
) -> Iterator[SentenceDeletionEdit]:
    ordered = sorted(spans, key=lambda span: span.start)
    ranges = ((span.start, span.end) for span in ordered)
    for start, end, group in coalesced_sentence_deletions(text, ranges):
        owners = tuple(ordered[group])
        first = owners[0]
        # Headings live on their own line and keep any recognized section owner.
        if first.section_heading is not None:
            yield SentenceDeletionEdit(start, end, _section_heading_replacement(first), owners)
            continue
        dependent = ()
        if extend_context and not first.structural:
            deletion = contextual_sentence_deletion(text, start, end)
            end, dependent = deletion.end, deletion.dependent_sentences
        start, end = sentence_deletion_bounds(text, start, end)
        yield SentenceDeletionEdit(start, end, "", owners, dependent)


def delete_spans(text: str, spans: Sequence[SentenceSpan]) -> str:
    pieces = []
    cursor = 0
    for edit in sentence_deletion_edits(text, spans):
        pieces.extend((text[cursor:edit.start], edit.replacement))
        cursor = edit.end
    return "".join((*pieces, text[cursor:]))
