"""Lossless projection of evidence and literature for writer roles."""

from __future__ import annotations

import re
from typing import Optional, Sequence


def _cited_writer_evidence_ids(evidence_ids: Sequence[str], *sources: str) -> tuple[str, ...]:
    """Keep every offered citation named by the digest or repair instructions."""

    cited = {
        match
        for source in sources
        for match in re.findall(r"\{evidence:([^{}\s]+)\}", source)
    }
    return tuple(name for name in dict.fromkeys(evidence_ids) if name in cited)


def _group_writer_numeric_citations(digest: str) -> str:
    """Factor consecutive identical owners without dropping any numeric fact."""

    lines = digest.splitlines(keepends=True)
    output: list[str] = []
    index = 0
    pattern = re.compile(r"^  (\S[^\n]*); cite=(\{evidence:[^{}\s]+\})(\n?)$")
    while index < len(lines):
        match = pattern.fullmatch(lines[index])
        if match is None:
            output.append(lines[index])
            index += 1
            continue
        end = index + 1
        rows = [match]
        while end < len(lines):
            following = pattern.fullmatch(lines[end])
            if following is None or following[2] != match[2]:
                break
            rows.append(following)
            end += 1
        if len(rows) > 1:
            output.append(f"  Citation for every value in this block: {match[2]}\n")
            output.extend(f"    {row[1]}{row[3]}" for row in rows)
        else:
            output.append(lines[index])
        index = end
    return "".join(output)


def _project_writer_evidence_digest(
    section_name: str,
    evidence_digest: Optional[str],
) -> str:
    """Project the lossless evidence subset required by one manuscript role."""

    digest = str(evidence_digest or "")
    execution_marker = "## EXECUTED METHOD BOUNDARY"
    execution_start = digest.find(execution_marker)
    if execution_start >= 0:
        # The digest preamble repeats the separately supplied reporting context
        # and carries no evidence citations.  Start at the host-issued execution
        # boundary so every method, claim, and numeric owner remains available
        # without paying twice for the same study coordinates.
        digest = digest[execution_start:]
    digest = "".join(
        line
        for line in digest.splitlines(keepends=True)
        if not line.startswith("Writer instruction:")
    )
    if str(section_name).strip().casefold() in {"abstract", "results"}:
        # Abstract methods and result interpretation need the same execution
        # boundary and owner-issued claims as Methods. Repetition of citation
        # owners can be factored; the methods themselves must not be removed.
        return _group_writer_numeric_citations(digest)
    marker = "\n## secondary numbers"
    if marker not in digest:
        return digest
    return digest.split(marker, 1)[0].rstrip() + "\n"


def _project_writer_literature_digest(
    section_name: str,
    literature_digest: Optional[str],
) -> str:
    """Keep prior-study material out of the current-study Results section."""

    if str(section_name).strip().casefold() == "results":
        return ""
    return str(literature_digest or "")
