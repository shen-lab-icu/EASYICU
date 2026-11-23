"""Conservative manuscript-surface projections and shared display targets.

This leaf module never composes scientific prose.  It owns deterministic
reader cleanup and the advisory length targets already stated by the Writer's
section instructions so reporting layers can share them without importing one
another.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from easyicu.synthetic_source_provenance import mark_report
from typing import Any, Mapping, Sequence

from ..contracts.manuscript_sentence_context import (
    AUDIT_MARKUP_RE,
    CLAIM_MARKER_PATTERN,
    EVIDENCE_LINK_PATTERN,
    manuscript_regions,
    prose_sentences,
    sentence_deletion_bounds,
)
from .administrative_authority import project_legacy_model_disclosure

EDITORIAL_APPENDIX_TITLE = "Items for the researcher to complete"
RESEARCHER_COMPLETION_PLACEHOLDER_RE = re.compile(
    r"\[to be completed by the researcher:\s*[^\]\n]+\]",
    flags=re.IGNORECASE,
)
_EDITORIAL_CODE_PREFIX = re.compile(
    r"(?m)^- `?(?P<code>[A-Za-z][A-Za-z0-9_]*_[A-Za-z0-9_]+)`? \((?P<section>[^)\n]+)\): "
)
EDITORIAL_APPENDIX_RE = re.compile(
    rf"(?ms)^## {EDITORIAL_APPENDIX_TITLE}[ \t]*\n(?P<body>.*?)(?=^#{{1,2}}[ \t]+|\Z)",
)
_EDITORIAL_ENTRY = re.compile(_EDITORIAL_CODE_PREFIX.pattern + r"[^\n]*\n?")


def _remove_stray_editorial_entries(text: str) -> str:
    from .manuscript_finding_classes import EDITORIAL_OPEN_ITEM_INSTRUCTIONS

    return _EDITORIAL_ENTRY.sub(
        lambda entry: "" if entry["code"] in EDITORIAL_OPEN_ITEM_INSTRUCTIONS else entry[0], text,
    )


def clean_editorial_markers(text: str) -> str:
    """Hide host completion markers and legacy diagnostic labels in reader views."""
    text = RESEARCHER_COMPLETION_PLACEHOLDER_RE.sub("", text)
    appendix = EDITORIAL_APPENDIX_RE.search(text)
    if not appendix:
        return _remove_stray_editorial_entries(text)
    start, end = appendix.span("body")
    return (
        _remove_stray_editorial_entries(text[:start])
        + _EDITORIAL_CODE_PREFIX.sub(r"- **\g<section>.** ", text[start:end])
        + _remove_stray_editorial_entries(text[end:])
    )


_AUDIT_SECTION_HEADING_RE = re.compile(
    r"^(?P<hashes>#{1,6})[ \t]+(?P<title>Audit|Numeric provenance|Provenance|审计|数值溯源)[ \t]*$",
    re.I | re.M,
)
_ANY_HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})[ \t]+\S", re.M)
_FOOTNOTE_DEFINITION_RE = re.compile(
    r"(?m)^[ \t]*\[\^(?P<id>[A-Za-z0-9_-]+)\]:[ \t]*(?P<text>.*)$"
)
_INLINE_FOOTNOTE_MARKER_RE = re.compile(r"[ \t]*\[\^[A-Za-z0-9_-]+\](?!:)")
_EVIDENCE_TOKEN_RE = re.compile(r"\{(?:evidence|claim):[^}\n]+\}")
_EVIDENCE_LINK_STRIP_RE = re.compile(r'\[[^\]]+\]\(evidence/[^\n)]*(?:"[^"]*")?\)')
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_SHA256_LINE_RE = re.compile(
    r"(?mi)^[ \t]*(?:source\s+sha-?256|来源\s*sha-?256|sha-?256)\s*[:：]\s*[0-9a-fA-F]{40,}[ \t]*\.?[ \t]*$"
)
_INLINE_SHA256_TOKEN_RE = re.compile(
    r"(?i)\bsha-?256\s*[:=]\s*[0-9a-fA-F]{40,}\b|\b[0-9a-fA-F]{40,}\b"
)
_SHA256_KEYWORD_RE = re.compile(r"\bsha-?256\b", re.I)
_HEX40_RE = re.compile(r"\b[0-9a-fA-F]{40,}\b")
_TEX_AUDIT_HEADING_RE = re.compile(
    r"\\(?:sub)*section\*?\{(?:Audit|Numeric provenance|Provenance|审计|数值溯源)\}",
    re.I,
)
_PDF_AUDIT_HEADING_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:\d+(?:\.\d+)*[ \t]+)?(?:Audit|Numeric provenance|审计|数值溯源)[ \t]*$",
    re.I,
)
_CLAIM_OR_EVIDENCE_HIT_RE = re.compile(
    r"\[\^[^\]]+\]|\{evidence:[^}\n]+\}|\{claim:[^}\n]+\}"
)
_ALPHABETIC_WORD = r"[^\W\d_]+"
_QUALIFIER = rf"{_ALPHABETIC_WORD}(?:[ -]{_ALPHABETIC_WORD})+"
_SOFT_SPACE = r"(?:[ \t]+|[ \t]*\n[ \t]*)"
_REPEATED_QUALIFIER = re.compile(
    rf"(?<![\w-])(?P<qualifier>{_QUALIFIER}){_SOFT_SPACE}(?P=qualifier)(?![\w-])", re.I,
)
_INLINE_MARKUP = re.compile(r"(`+[^`\n]+`+|\[[^\]\n]+\](?:\([^\n)]*\))?)")


def omit_existing_label_qualifier(label: str, preceding: str) -> str:
    """Expand a registered label without restating a qualifier already present."""
    if not preceding.endswith((" ", "\t", "\n")):
        return label
    for split in reversed(tuple(re.finditer(r" ", label))):
        prefix = label[:split.start()]
        if re.fullmatch(_QUALIFIER, prefix) and re.search(
            rf"(?<![\w-]){re.escape(prefix)}{_SOFT_SPACE}\Z", preceding, re.I,
        ):
            return label[split.end():]
    return label


def _collapse_reader_qualifiers(text: str) -> str:
    """Collapse adjacent spelling-identical qualifiers in visible prose."""
    pieces = []
    cursor = 0
    for region in manuscript_regions(text):
        pieces.append(text[cursor:region.start])
        paragraph = text[region.start:region.end]
        if region.kind == "prose":
            runs = _INLINE_MARKUP.split(paragraph)
            for index in range(0, len(runs), 2):
                previous = None
                while previous != runs[index]:
                    previous = runs[index]
                    runs[index] = _REPEATED_QUALIFIER.sub(r"\g<qualifier>", previous)
            paragraph = "".join(runs)
        pieces.append(paragraph)
        cursor = region.end
    return "".join((*pieces, text[cursor:]))

READER_INTERNAL_TERMS = (
    (r"locked[\s-]+specification(?:s|[\s-]+grid)", "prespecified sensitivity analyses"),
    (r"locked[\s-]+specification", "prespecified sensitivity analysis"),
    (r"model[\s-]+identity", "model specification"),
)
READER_INTERNAL_TERMS_RE = re.compile(
    r"\b(?:" + "|".join(pattern for pattern, _ in READER_INTERNAL_TERMS) + r")\b",
    re.I,
)


@dataclass(frozen=True)
class ReaderHygieneSplit:
    """Clean reader markdown paired with the relocated audit/provenance appendix."""

    reader_markdown: str
    audit_appendix_markdown: str
    relocated_audit_sections: tuple[str, ...] = ()
    relocated_footnote_definitions: tuple[str, ...] = ()
    relocated_hash_notes: tuple[str, ...] = ()


def is_audit_section_title(title: str) -> bool:
    """Return True if a heading names an internal audit/provenance section."""

    normalized = " ".join(str(title or "").strip().casefold().split())
    return normalized in {
        "audit",
        "numeric provenance",
        "provenance",
        "审计",
        "数值溯源",
    }


def strip_hash_notes(
    notes: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Separate reader-safe table notes from SHA-256 / >=40-hex hash notes."""

    clean: list[str] = []
    relocated: list[str] = []
    for raw in notes:
        note = str(raw or "").strip()
        if not note:
            continue
        if _SHA256_KEYWORD_RE.search(note) or _HEX40_RE.search(note):
            relocated.append(note)
        else:
            clean.append(note)
    return tuple(clean), tuple(relocated)


def strip_audit_and_provenance_for_reader(
    bound_text: str,
    *,
    preserve_numeric_markers: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Strip audit sections, provenance footnotes, evidence tokens, and hashes.

    Numbers, clinical prose, and literature citations are preserved untouched.
    Every removed audit/provenance construct is returned in ``relocated`` so the
    caller can write it to ``manuscript_audit_appendix.md`` without losing data.
    """

    text = project_legacy_model_disclosure(str(bound_text or ""))
    relocated_sections: list[str] = []
    relocated_footnotes: list[str] = []
    relocated_hashes: list[str] = []

    def _take_footnote(match: re.Match[str]) -> str:
        relocated_footnotes.append(match.group(0).strip())
        return ""

    text = _FOOTNOTE_DEFINITION_RE.sub(_take_footnote, text)

    while True:
        audit_match = _AUDIT_SECTION_HEADING_RE.search(text)
        if audit_match is None:
            break
        level = len(audit_match.group("hashes"))
        end = len(text)
        for next_heading in _ANY_HEADING_RE.finditer(text, audit_match.end()):
            if len(next_heading.group("hashes")) <= level:
                end = next_heading.start()
                break
        section_block = text[audit_match.start() : end].strip()
        if section_block:
            relocated_sections.append(section_block)
        text = text[: audit_match.start()] + "\n" + text[end:]

    text = _HTML_COMMENT_RE.sub("", text)
    if not preserve_numeric_markers:
        text = _EVIDENCE_LINK_STRIP_RE.sub("", text)
        text = _INLINE_FOOTNOTE_MARKER_RE.sub("", text)
    text = _EVIDENCE_TOKEN_RE.sub("", text)
    text = clean_editorial_markers(text)

    def _take_hash_line(match: re.Match[str]) -> str:
        relocated_hashes.append(match.group(0).strip())
        return ""

    text = _SHA256_LINE_RE.sub(_take_hash_line, text)

    def _take_inline_hash(match: re.Match[str]) -> str:
        relocated_hashes.append(match.group(0).strip())
        return ""

    text = _INLINE_SHA256_TOKEN_RE.sub(_take_inline_hash, text)

    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _collapse_reader_qualifiers(text)

    return text, {
        "audit_sections": tuple(relocated_sections),
        "footnote_definitions": tuple(relocated_footnotes),
        "hashes": tuple(relocated_hashes),
    }


def split_reader_and_audit_content(
    bound_text: str,
    *,
    tables: Sequence[Any] = (),
    figures: Sequence[Any] = (),
    title: str | None = None,
) -> ReaderHygieneSplit:
    """Produce both clean reader markdown and a full audit/provenance appendix."""

    reader_md, relocated = strip_audit_and_provenance_for_reader(bound_text)
    table_digests: list[str] = []
    relocated_table_notes: list[str] = []
    for idx, table in enumerate(tables, start=1):
        caption = getattr(table, "caption", None) or f"Table {idx}"
        source_sha = getattr(table, "source_sha256", None)
        if source_sha:
            table_digests.append(
                f"- Table {idx} ({caption}): Source SHA-256: {source_sha}"
            )
        _, hash_notes = strip_hash_notes(getattr(table, "notes", ()) or ())
        for note in hash_notes:
            relocated_table_notes.append(f"- Table {idx} ({caption}): {note}")

    figure_digests: list[str] = []
    main_idx = 0
    supp_idx = 0
    for figure in figures:
        placement = getattr(figure, "placement", "main")
        if placement == "supplementary":
            supp_idx += 1
            label = f"Figure S{supp_idx}"
        else:
            main_idx += 1
            label = f"Figure {main_idx}"
        ev_id = getattr(figure, "evidence_id", "")
        fig_sha = getattr(figure, "figure_sha256", None)
        contract_sha = getattr(figure, "contract_sha256", None)
        pieces = [f"{label} ({ev_id})"]
        if fig_sha:
            pieces.append(f"figure_sha256={fig_sha}")
        if contract_sha:
            pieces.append(f"contract_sha256={contract_sha}")
        figure_digests.append("- " + "; ".join(pieces))

    appendix_parts: list[str] = [
        "# Manuscript Audit and Provenance Appendix",
        "",
    ]
    if title:
        appendix_parts.extend([f"**Manuscript:** {title}", ""])
    appendix_parts.extend(
        [
            "This file stores audit notes, cryptographic digests, and numeric "
            "provenance records relocated from the reader-facing PDF.",
            "",
        ]
    )

    if relocated["audit_sections"]:
        appendix_parts.extend(["## Relocated Audit Notes", ""])
        for section in relocated["audit_sections"]:
            appendix_parts.extend([section, ""])

    if relocated["footnote_definitions"]:
        appendix_parts.extend(["## Numeric and Claim Provenance", ""])
        appendix_parts.extend(relocated["footnote_definitions"])
        appendix_parts.append("")

    if table_digests or relocated_table_notes:
        appendix_parts.extend(["## Table Source Digests", ""])
        appendix_parts.extend(table_digests)
        for item in relocated_table_notes:
            if item not in table_digests:
                appendix_parts.append(item)
        appendix_parts.append("")

    if figure_digests:
        appendix_parts.extend(["## Figure Source Digests", ""])
        appendix_parts.extend(figure_digests)
        appendix_parts.append("")

    if relocated["hashes"]:
        appendix_parts.extend(["## Relocated Inline Digests", ""])
        appendix_parts.extend(f"- {item}" for item in relocated["hashes"])
        appendix_parts.append("")

    appendix_md = "\n".join(appendix_parts).rstrip() + "\n"
    return ReaderHygieneSplit(
        reader_markdown=reader_md.strip() + "\n" if reader_md.strip() else "",
        audit_appendix_markdown=appendix_md,
        relocated_audit_sections=relocated["audit_sections"],
        relocated_footnote_definitions=relocated["footnote_definitions"],
        relocated_hash_notes=tuple([*relocated["hashes"], *relocated_table_notes]),
    )


def write_manuscript_audit_appendix(
    run_dir: Path,
    *,
    bound_text: str,
    tables: Sequence[Any] = (),
    figures: Sequence[Any] = (),
    title: str | None = None,
    evidence: Any = None,
    filename: str = "manuscript_audit_appendix.md",
) -> Path:
    """Write ``manuscript_audit_appendix.md`` next to the PDF and ``.bib``."""

    split = split_reader_and_audit_content(
        bound_text, tables=tables, figures=figures, title=title
    )
    target = Path(run_dir) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(split.audit_appendix_markdown, encoding="utf-8")
    if evidence is not None and callable(getattr(evidence, "register_file", None)):
        evidence.register_file(
            kind="log",
            description=(
                "Audit, hash, and numeric provenance appendix relocated from the "
                "reader-facing PDF."
            ),
            source_path=target,
            evidence_id="manuscript_audit_appendix",
            producer="pipeline",
            generation_mode="system",
            on_sha_change="new_id",
        )
    return target


def audit_reader_pdf_hygiene(text: str) -> tuple[dict[str, str], ...]:
    """Return any leaked audit, hash, or provenance hits in reader text/LaTeX/PDF."""

    content = str(text or "")
    hits: list[dict[str, str]] = []
    for match in _SHA256_KEYWORD_RE.finditer(content):
        hits.append({"kind": "sha256_token", "match": match.group(0)})
    for match in _HEX40_RE.finditer(content):
        hits.append({"kind": "hex_digest_40plus", "match": match.group(0)})
    for pattern in (
        _AUDIT_SECTION_HEADING_RE,
        _TEX_AUDIT_HEADING_RE,
        _PDF_AUDIT_HEADING_LINE_RE,
    ):
        for match in pattern.finditer(content):
            hits.append({"kind": "audit_heading", "match": match.group(0).strip()})
    for match in _CLAIM_OR_EVIDENCE_HIT_RE.finditer(content):
        hits.append({"kind": "claim_or_evidence_token", "match": match.group(0)})
    for match in READER_INTERNAL_TERMS_RE.finditer(content):
        hits.append({"kind": "internal_reader_term", "match": match.group(0)})
    return tuple(hits)


_REGION = re.compile(r"(?=^#{1,6} |^\*\*(?:Background|Methods|Results|Conclusions):\*\*)", re.M)
_CLAIM = re.compile(r"\{claim:[^{}\s]+\}[.!?]?")
_EVIDENCE_LINK_RE = re.compile(EVIDENCE_LINK_PATTERN)
_CLAIM_MARKER_RE = re.compile(CLAIM_MARKER_PATTERN)
_CLAIM_PLACEHOLDER_RE = re.compile(
    r"\{claim:[A-Za-z0-9_-]+\.[a-z][a-z0-9_]*\}"
)
_CLAIM_DEFINITION_RE = re.compile(r"^\[\^[A-Za-z0-9_-]+\]:.*$", flags=re.M)
_ANY_FOOTNOTE_MARKER_RE = re.compile(r"[ \t]*\[\^[A-Za-z0-9_-]+\](?!:)")
# An evidence placeholder with doubled braces can leave this orphan when its
# inner evidence link has already been projected. It is not a literature cite.
_ORPHAN_EVIDENCE_REFERENCE_RE = re.compile(r"\{\[\d+\]\}")


# Each value is ``(word_target, paragraph_target)``.  ``None`` means the
# Writer instruction states no numeric bound; no target is inferred.  These
# targets are advisory and never replace the scientific-maturity anti-stub
# floors.
MANUSCRIPT_SECTION_LENGTH_TARGETS: Mapping[
    str,
    tuple[tuple[int, int] | None, tuple[int, int] | None],
] = {
    "abstract": ((200, 300), (4, 4)),
    "introduction": ((300, 500), (3, 5)),
    "methods": ((400, 600), None),
    "results": ((400, 600), None),
    "discussion": ((400, 650), (4, 5)),
    "limitations": ((150, 250), (1, 1)),
}

_PROSE_SECTION_ALIASES = {
    "abstract": {"abstract"},
    "introduction": {"introduction", "background"},
    "methods": {"methods", "method", "materials and methods"},
    "results": {"results"},
    "discussion": {"discussion"},
    "limitations": {"limitations", "strengths and limitations"},
    "conclusion": {"conclusion", "conclusions"},
}


def _strip_audit_markup(text: str) -> str:
    # Footnote definitions are whole lines; the inline markup is the one that
    # contextual deletion reads past (``contracts.manuscript_sentence_context``).
    cleaned = _CLAIM_DEFINITION_RE.sub("", text)
    cleaned = AUDIT_MARKUP_RE.sub("", cleaned)
    cleaned = _ANY_FOOTNOTE_MARKER_RE.sub("", cleaned)
    cleaned = _ORPHAN_EVIDENCE_REFERENCE_RE.sub("", cleaned)
    return _CLAIM_PLACEHOLDER_RE.sub("", cleaned)


# Uppercase words commonly pronounced as words in scientific prose.
_SPOKEN_ACRONYMS = frozenset({"AIDS", "APACHE", "AUC", "HER2", "NASA", "NATO", "NIHSS", "SARS", "SOFA"})
_ARTICLE_WORD = re.compile(r"[A-Za-z]+[0-9]*")
_ARTICLE_PAIR = re.compile(
    r"(?<![\w/.-])(?P<article>[Aa]n?)(?P<gap>(?:[ \t]+|[ \t]*\n[ \t]*)(?:[*_]{1,3}|[“\"‘'])?)"
    r"(?P<word>[A-Za-z]+[0-9]*)(?![\w/])"
)
_NON_PROSE_MARKDOWN = re.compile(
    r"```[^\n]*\n.*?^```[ \t]*$|<!--.*?-->|\`[^`\n]+\`"
    r"|\{(?:evidence|claim):[^}\n]*\}|\[(?:@|\^)[^]\n]*\]"
    r"|(?<=\])\([^\n)]*\)|https?://[^\s<>]+|^\[\^[^]\n]+\]:[^\n]*$",
    re.M | re.S,
)
_LETTER_CONTEXT = re.compile(
    r"\b(?:appendix|class|cohort|figure|grade|group|panel|phase|stage|table|type|vitamin)\s*$",
    re.I,
)


_LETTER_FOLLOW = frozenset({
    "and", "or", "versus", "vs", "is", "was", "has", "had", "can", "could", "would",
})


def indefinite_article(phrase: str) -> str:
    """Choose the article from the usual English pronunciation of the first word."""
    match = _ARTICLE_WORD.search(phrase)
    if not match:
        return "a"
    word = match.group()
    lower = word.casefold()
    if word.isupper() and word not in _SPOKEN_ACRONYMS:
        return "an" if word[0] in "AEFHILMNORSX" else "a"
    if lower.startswith(("hour", "honest", "honor", "honour", "heir", "herb")):
        return "an"
    if lower.startswith((
        "euro", "ewe", "eul", "euph", "one", "once", "ubiq", "uniax", "unic",
        "unidirection", "unidimension", "unif", "unil", "unimodal", "union", "uniqu",
        "unis", "unit", "univ", "use", "usual", "util", "user", "utop", "urol", "urea",
    )) and not lower.startswith(("uninfect", "uninform")):
        return "a"
    return "an" if lower[0] in "aeiou" else "a"


@dataclass(frozen=True)
class ReaderArticleRepair:
    article: str
    replacement: str
    following_word: str


def repair_indefinite_articles(text: str) -> tuple[str, tuple[ReaderArticleRepair, ...]]:
    """Audit and replace only article tokens in prose, preserving all other text."""
    protected = [(match.start(), match.end()) for match in _NON_PROSE_MARKDOWN.finditer(text)]
    repairs: list[ReaderArticleRepair] = []
    pieces: list[str] = []
    cursor = 0
    region = 0
    for match in _ARTICLE_PAIR.finditer(text):
        start, stop = match.span("article")
        while region < len(protected) and protected[region][1] <= start:
            region += 1
        if region < len(protected) and match.end() > protected[region][0]:
            continue
        article, word = match.group("article", "word")
        if article == "A" and (
            word.casefold() in _LETTER_FOLLOW or _LETTER_CONTEXT.search(text[max(0, start - 24):start])
        ):
            continue
        replacement = indefinite_article(word)
        if replacement == article.casefold():
            continue
        if article[0].isupper():
            replacement = replacement.capitalize()
        pieces.extend((text[cursor:start], replacement))
        cursor = stop
        repairs.append(ReaderArticleRepair(article, replacement, word))
    pieces.append(text[cursor:])
    return "".join(pieces), tuple(repairs)


def _deduplicate_reader_contrasts(text: str) -> str:
    contrast = re.compile(r"\b(?:contrasts?|(?:odds|hazard|risk) ratio)\b", re.I)
    seen: set[str] = set()
    conclusion: set[str] = set()
    duplicates = []
    section = None
    for region in manuscript_regions(text):
        if region.heading is not None:
            section = region.heading
        is_conclusion = (section or "").casefold() in _PROSE_SECTION_ALIASES["conclusion"] | {"结论"}
        if region.kind != "prose" or (section not in {"Results", "Discussion"} and not is_conclusion):
            continue
        paragraph = text[region.start:region.end]
        for sentence in prose_sentences(paragraph):
            key = " ".join(paragraph[sentence.start:sentence.end].split())
            is_contrast = sentence.terminal is not None and bool(contrast.search(key))
            if (is_contrast and key in seen) or (is_conclusion and key in conclusion):
                duplicates.append(sentence_deletion_bounds(
                    text, region.start + sentence.start, region.start + sentence.end,
                ))
            if is_contrast:
                seen.add(key)
            if is_conclusion:
                conclusion.add(key)
    for start, end in reversed(duplicates):
        text = text[:start] + text[end:]
    return text


def render_reader_manuscript(bound_text: str, *, deduplicate_contrasts: bool = True) -> str:
    """Remove audit-only markup, audit sections, hashes, and provenance footnotes."""

    cleaned, _relocated = strip_audit_and_provenance_for_reader(str(bound_text or ""))
    cleaned = _strip_audit_markup(cleaned)
    if deduplicate_contrasts:
        cleaned = _deduplicate_reader_contrasts(cleaned)
    cleaned = re.sub(r"[ \t]+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned, _repairs = repair_indefinite_articles(cleaned)
    return mark_report(cleaned.strip() + "\n")


def manuscript_section_prose_metrics(manuscript: str) -> dict[str, dict[str, int]]:
    """Measure reader-facing prose without crediting audit-only markup."""

    reader = render_reader_manuscript(manuscript)
    matches = list(
        re.finditer(r"^(?P<marks>#{1,3})\s+(?P<title>.+?)\s*$", reader, re.MULTILINE)
    )
    measured: dict[str, dict[str, int]] = {}
    for index, match in enumerate(matches):
        normalized = " ".join(
            re.sub(
                r"[^a-z0-9\u4e00-\u9fff]+",
                " ",
                match.group("title").casefold(),
            ).split()
        )
        section = next(
            (
                key
                for key, values in _PROSE_SECTION_ALIASES.items()
                if normalized in values
            ),
            None,
        )
        if section is None:
            continue
        level = len(match.group("marks"))
        end = len(reader)
        for candidate in matches[index + 1 :]:
            if len(candidate.group("marks")) <= level:
                end = candidate.start()
                break
        body = reader[match.end() : end]
        paragraphs = [block for block in re.split(r"\n\s*\n", body) if block.strip()]
        measured[section] = {
            "words": len(re.findall(r"\b[\w'-]+\b", body)),
            "paragraphs": len(paragraphs),
        }
    return measured


def manuscript_section_target_deviations(
    manuscript: str,
) -> list[dict[str, Any]]:
    """Compare reader prose with the Writer's non-gating length targets."""

    measured = manuscript_section_prose_metrics(manuscript)
    deviations: list[dict[str, Any]] = []
    for key, (word_target, paragraph_target) in MANUSCRIPT_SECTION_LENGTH_TARGETS.items():
        section = measured.get(key)
        if section is None:
            continue
        issues: list[str] = []
        if word_target:
            low, high = word_target
            if section["words"] < low:
                issues.append("below_word_target")
            elif section["words"] > high:
                issues.append("above_word_target")
        if paragraph_target:
            low, high = paragraph_target
            if section["paragraphs"] < low:
                issues.append("below_paragraph_target")
            elif section["paragraphs"] > high:
                issues.append("above_paragraph_target")
        if issues:
            deviations.append(
                {
                    "section": key,
                    "observed_words": section["words"],
                    "observed_paragraphs": section["paragraphs"],
                    "word_target": list(word_target) if word_target else None,
                    "paragraph_target": (
                        list(paragraph_target) if paragraph_target else None
                    ),
                    "issues": issues,
                    "gating": False,
                }
            )
    return deviations


#: Capitalized words a label keeps inside a sentence: eponyms, and population
#: and insurance categories that style guides capitalize.
_PROPER_LABEL_WORDS = frozenset({
    "African", "American", "Apgar", "Asian", "Berlin", "Black", "Braden", "Caprini",
    "Charlson", "Cox", "Elixhauser", "Glasgow", "Hispanic", "Horowitz", "Kaplan",
    "Killip", "Latino", "Medicaid", "Medicare", "Native", "Pacific", "Ramsay",
    "Richmond", "Wells", "White",
})


#: Words that may legitimately stand twice in a row ("in in-hospital death").
_FUNCTION_WORDS = frozenset({
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "no", "not", "of", "on",
    "or", "per", "the", "to", "with", "within", "without",
})


def in_sentence_label(label: str) -> str:
    """A reader label as it reads inside a sentence.

    Labels are written like headings ("Death by 28 days"), so mid-sentence the
    heading capital drops ("associated with death by 28 days").  An acronym
    (ICU, SOFA score), a mixed-case term (pH, eGFR), a title-case name
    (Sequential Organ Failure Assessment) or an eponym (Charlson comorbidity
    index) keeps its capitals.  A sentence-initial use is the caller's to
    capitalize.
    """

    words = str(label).split(" ")
    first = words[0]
    if (
        not re.fullmatch(r"[A-Z][a-z]+(?:-[a-z]+)*", first)
        or first.split("-")[0] in _PROPER_LABEL_WORDS
        or (len(words) > 1 and re.match(r"[A-Z]", words[1]))
    ):
        return str(label)
    return first.lower() + str(label)[len(first):]


def collapse_repeated_label_prefix(text: str, labels) -> tuple[str, tuple[dict[str, str], ...]]:
    """Remove a duplicated prefix of a complete source-bound label.

    A raw field embedded in prose may already have part of its expanded label
    before it ("patient age" becoming "patient Patient age at baseline").  Only
    exact alphabetic prefixes of a label of at least three words are handled;
    there is no synonym matching, numerical cleanup or scientific paraphrase.
    The caller keeps evidence/citation tokens out of these visible text pieces.
    """
    repairs = []
    for label in sorted(set(labels), key=len, reverse=True):
        if not re.fullmatch(r"[A-Za-z]+(?:[ -]+[A-Za-z]+){2,}", label):
            continue
        words = re.split(r"[ -]+", label)
        full = r"[ -]+".join(map(re.escape, words))
        for length in range(len(words) - 1, 0, -1):
            if length == 1 and words[0].casefold() in _FUNCTION_WORDS:
                continue  # "a difference in in-hospital death" is English.
            prefix = r"[ -]+".join(map(re.escape, words[:length]))
            pattern = re.compile(r"(?<![A-Za-z0-9_])" + prefix + r"[ -]+(?P<label>" + full + r")(?![A-Za-z0-9_])", re.I)
            text, count = pattern.subn(lambda match: match["label"], text)
            if count:
                repairs.append({"code": "MANUSCRIPT_REPEATED_LABEL_PREFIX_REMOVED",
                                "source": " ".join(words[:length]) + " " + label,
                                "replacement": label, "count": str(count)})
    return text, tuple(repairs)


def deduplicate_claim_paragraphs(text: str) -> str:
    """Repeat a claim across sections if needed, but once within each block."""
    regions = _REGION.split(text)
    for index, region in enumerate(regions):
        seen = set()
        removed = False
        parts = re.split(r"(\n\s*\n)", region)
        for i in range(0, len(parts), 2):
            token = parts[i].strip()
            if not _CLAIM.fullmatch(token):
                continue
            if token in seen:
                parts[i] = ""
                removed = True
            seen.add(token)
        if removed:
            regions[index] = re.sub(r"\n{3,}", "\n\n", "".join(parts))
    return "".join(regions)


def claim_token_stands_in_block(
    text: str,
    start: int,
    end: int,
    token: str,
    *,
    excluded: Sequence[tuple[int, int]] = (),
) -> bool:
    """Whether ``token`` already stands in the block holding ``text[start:end]``.

    Blocks are the ones ``deduplicate_claim_paragraphs`` keeps a claim once
    in: a heading or a structured-abstract label opens one.  The span itself
    is not searched, so the text a caller is about to replace never counts,
    and neither does an ``excluded`` span: text the caller will also replace
    or remove cannot keep the claim.
    """
    starts = [match.start() for match in _REGION.finditer(text)]
    block_start = max((index for index in starts if index <= start), default=0)
    block_end = min((index for index in starts if index > start), default=len(text))
    skipped = ((start, end), *excluded)
    position = text.find(token, block_start, block_end)
    while position >= 0:
        stop = position + len(token)
        if not any(position < span_end and span_start < stop for span_start, span_end in skipped):
            return True
        position = text.find(token, position + 1, block_end)
    return False


_DANGLING_REFERENT_OPENER_RE = re.compile(
    r"^(?:"
    r"Those\b"
    r"|These\s+(?:studies|analyses|findings|results|reports|data|observations|cohorts|models|"
    r"values|estimates|measures|representations|comparisons|patterns|trends|associations|"
    r"outcomes|patients|stays|differences|intervals|effects)\b"
    r"|Such\s+(?:studies|analyses|findings|results|reports|data|observations|cohorts|models|"
    r"associations|patterns|comparisons|approaches|estimates|methods|differences|discrepancies)\b"
    r"|It\b|Its\b|They\b|Their\b"
    r"|This\s+(?:value|estimate|measure|representation|finding|result|comparison|pattern|association)\b"
    r"|The\s+(?:former|latter)\b"
    r")",
    re.I,
)
_DANGLING_SPLIT_RE = re.compile(r"(?<=[.!?])(?=[ \t]+(?:\S))")


def _norm_dangling_sentence(sentence: str) -> str:
    visible = _strip_audit_markup(sentence)
    visible = re.sub(r"\[@[^\]\n]+\]", "", visible)
    visible = re.sub(r"\s+([.!?])", r"\1", visible)
    return " ".join(visible.split()).casefold()


def _is_dangling_referent_sentence(sentence: str) -> bool:
    visible = _strip_audit_markup(sentence).lstrip()
    visible = re.sub(r"^\*\*[^*\n]+:\*\*\s*", "", visible).lstrip()
    return bool(_DANGLING_REFERENT_OPENER_RE.match(visible))


def _prose_sentence_list(text: str) -> list[str]:
    out: list[str] = []
    for block in re.split(r"\n\s*\n", str(text or "")):
        stripped = block.strip()
        if not stripped or stripped.startswith(("#", "|", "![", "[^", "- ", "* ")):
            continue
        for sentence in _DANGLING_SPLIT_RE.split(stripped):
            piece = sentence.strip()
            if piece:
                out.append(piece)
    return out


def remove_dangling_referent_sentences(
    text: str, *, before_filter: str
) -> tuple[str, tuple[str, ...]]:
    """Remove sentences whose immediate antecedent was deleted by filtering.

    Only removes sentences opening with an anaphoric referent (``Those ...``,
    ``These findings/studies/...``, ``Such ...``, ``It/They/...``) when their
    immediate preceding sentence in ``before_filter`` is no longer present in
    ``text``. Never invents numbers or alters self-contained sentences.
    """

    current = str(text or "")
    prior = str(before_filter or "")
    if not current or not prior or current == prior:
        return current, ()

    prior_sentences = _prose_sentence_list(prior)
    if len(prior_sentences) < 2:
        return current, ()

    surviving_norms = {_norm_dangling_sentence(s) for s in _prose_sentence_list(current)}
    orphaned_norms: set[str] = set()
    prev_removed = False
    for sentence in prior_sentences:
        norm = _norm_dangling_sentence(sentence)
        if not norm:
            prev_removed = False
            continue
        if norm not in surviving_norms:
            prev_removed = True
            continue
        if prev_removed and _is_dangling_referent_sentence(sentence):
            orphaned_norms.add(norm)
            # Cascade if another dependent sentence immediately follows.
            prev_removed = True
        else:
            prev_removed = False

    if not orphaned_norms:
        return current, ()

    removed: list[str] = []
    parts = re.split(r"(\n{2,})", current)
    rebuilt: list[str] = []
    for part in parts:
        if not part or part.startswith("\n") or part.lstrip().startswith(("#", "|", "![", "[^")):
            rebuilt.append(part)
            continue
        sentences = _DANGLING_SPLIT_RE.split(part)
        kept: list[str] = []
        for sentence in sentences:
            if _norm_dangling_sentence(sentence) in orphaned_norms:
                removed.append(sentence.strip())
            else:
                kept.append(sentence)
        joined = "".join(kept).lstrip(" \t")
        rebuilt.append(joined)

    cleaned = "".join(rebuilt)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, tuple(removed)


def repair_filtered_section_openers(text: str, *, before_filter: str) -> str:
    """Remove dangling referents and connectives only when filtering removed their antecedent.

    The surviving sentence must have lost its immediate antecedent from
    ``before_filter``; authored self-contained sentences and all numerical or
    citation content are untouched.
    """
    text, _removed = remove_dangling_referent_sentences(text, before_filter=before_filter)
    headings = list(re.finditer(r"^## ([^\n]+)\n", text, re.M))
    for i, heading in reversed(list(enumerate(headings))):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[heading.end():end]
        sentence = re.split(r"(?<=[.!?])\s+", body.strip(), maxsplit=1)[0]
        prior = re.search(r"^## " + re.escape(heading.group(1)) + r"\n(.*?)(?=^## |\Z)",
                          before_filter, re.M | re.S)
        if not sentence or prior is None or prior.group(1).strip().startswith(sentence):
            continue
        if sentence not in prior.group(1):
            continue
        repaired = re.sub(r"\b(is|are|was|were|findings|results) therefore\b", r"\1", sentence, flags=re.I)
        if repaired != sentence:
            text = text[:heading.end()] + body.replace(sentence, repaired, 1) + text[end:]
    return text


def repeated_reader_paragraphs(section: str) -> tuple[str, ...]:
    """Exact long paragraph duplicates, scoped to one heading/abstract block."""
    duplicates = []
    for region in _REGION.split(section):
        seen = set()
        for paragraph in re.split(r"\n\s*\n", region):
            normalized = " ".join(paragraph.split())
            if len(normalized) < 80 or normalized.startswith("#"):
                continue
            if normalized in seen:
                duplicates.append(normalized)
            seen.add(normalized)
    return tuple(duplicates)


_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?。！？])\s+")
# Match the host's same-section threshold for exact cross-section repeats too.
_REPEATED_SENTENCE_MIN_CHARS = 20


def repeated_reader_sentences(sections: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    """Long prose sentences said again, as ``(section, sentence)`` pairs.

    ``sections`` maps reader section names to their reader text in manuscript
    order.  Headings, tables, figures and footnotes are not prose.  The first
    occurrence stands; each later one is reported in its own section.
    """

    seen: set[str] = set()
    repeated: list[tuple[str, str]] = []
    for name, body in sections.items():
        for paragraph in re.split(r"\n\s*\n", body):
            lines = [
                line.strip() for line in paragraph.splitlines()
                if line.strip() and line.strip()[0] not in "#|!" and not line.strip().startswith("[^")
            ]
            for sentence in _SENTENCE_BREAK_RE.split(" ".join(" ".join(lines).split())):
                if len(sentence) < _REPEATED_SENTENCE_MIN_CHARS:
                    continue
                key = sentence.casefold()
                if key in seen:
                    repeated.append((name, sentence))
                seen.add(key)
    return tuple(repeated)


# A parenthesis that opens with an effect measure and closes its sentence
# promises that measure's value: "(adjusted hazard ratio for days 0 to 7
# after the landmark)." reads as an estimate whose number was lost.
_NAMED_ESTIMATE_RE = re.compile(
    r"\((?P<inner>(?:(?:adjusted|unadjusted|crude)\s+)?(?:"
    r"(?:subdistribution\s+)?(?:hazard|odds|risk|rate)\s+ratios?"
    r"|relative\s+risks?|(?:risk|mean)\s+differences?"
    r"|restricted\s+mean\s+survival\s+time\s+differences?"
    r")\b[^()]*)\)(?=\s*(?:[.;!?]|$))",
    re.I | re.M,
)
_ESTIMATE_VALUE_RE = re.compile(r"\d\.\d|\bCI\b|\d\s*%|\bp\s*[<=>]", re.I)


def estimates_without_values(text: str) -> tuple[str, ...]:
    """Sentence-closing parentheses that name an effect estimate without a value."""

    return tuple(dict.fromkeys(
        match.group(0) for match in _NAMED_ESTIMATE_RE.finditer(text)
        if _ESTIMATE_VALUE_RE.search(match["inner"]) is None
    ))
