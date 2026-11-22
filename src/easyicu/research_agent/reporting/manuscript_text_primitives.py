"""Section and prose primitives shared by manuscript quality and report-fact builders (leaf)."""

from __future__ import annotations

from .manuscript_surface import _CLAIM_PLACEHOLDER_RE
from .manuscript_surface import _strip_audit_markup
import re


_LITERATURE_CITATION_RE = re.compile(
    r"\[@[A-Za-z0-9_.:-]+(?:\s*;\s*@[A-Za-z0-9_.:-]+)*\]"
)


def _sections(text: str) -> dict[str, str]:
    matches = list(re.finditer(r"^##\s+([^\n]+?)\s*$", text, flags=re.M))
    return {
        match.group(1).strip(): text[
            match.end() : matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        ].strip()
        for index, match in enumerate(matches)
    }


def _has_prose(text: str) -> bool:
    visible = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    cleaned = _strip_audit_markup(visible)
    cleaned = _LITERATURE_CITATION_RE.sub("", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+.*$", "", cleaned, flags=re.M)
    # Chinese writer mode is a supported production mode; CJK prose is prose.
    # Without this, every zh section looks empty and the bounded repair loop
    # can never satisfy the reader-quality contract.
    #
    # A complete claim token will become prose at binding; a citation or an
    # evidence identifier alone never will. The authority owner validates the
    # claim separately, so this structural check does not grant permission.
    return bool(
        re.search(r"[A-Za-z]{2,}", cleaned)
        or re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", cleaned)
        or re.search(
            rf"^\s*{_CLAIM_PLACEHOLDER_RE.pattern}[.!?]?\s*$", visible, re.M,
        )
    )


def _section_bounds(text: str, heading: str) -> tuple[int, int] | None:
    """Locate the body span of an H2 section, stopping before footnotes or next H2."""

    match = re.search(
        rf"(?ms)^##[ \t]+{re.escape(heading)}[ \t]*\n(?P<body>.*?)(?=^##[ \t]+|^\[\^[A-Za-z0-9_-]+\]:|\Z)",
        text,
    )
    if match is None:
        return None
    return match.start("body"), match.end("body")


def _replace_section_body_safe(text: str, heading: str, new_body: str) -> str:
    bounds = _section_bounds(text, heading)
    if bounds is None:
        return text
    start, end = bounds
    normalized = new_body.strip("\n")
    replacement = f"\n{normalized}\n\n" if normalized else "\n"
    return text[:start] + replacement + text[end:]
