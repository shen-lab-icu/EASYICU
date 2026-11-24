"""Build the Writer's bounded views of the saved evidence and literature."""

from __future__ import annotations

import json
import re
from typing import Optional, Sequence

from ..scalar_utils import _flatten_scalar_dict

_EVIDENCE_TOKEN = re.compile(r"\{evidence:([^{}\s]+)\}")
_LITERATURE_TOKEN = re.compile(r"(?<=[\[;\s])@([A-Za-z0-9_.:-]+)")
_STEP_STATUS = re.compile(r"- \S+ \[[\w-]+\]")
_SECONDARY_VALUE = re.compile(r"  ([\w.\[\]-]+)=.+")
_NUMERIC_OWNER = re.compile(r"^  (\S[^\n]*); cite=(\{evidence:[^{}\s]+\})(\n?)$")
_CANONICAL_NUMERIC_TAIL = re.compile(
    r"(?m)^(  [\w.\[\]-]+=\S+) \(canonical=[-+\d.eE]+\)(; cite=\{evidence:[^{}\s]+\})$"
)


def _cited_writer_evidence_ids(evidence_ids: Sequence[str], *sources: str) -> tuple[str, ...]:
    """Keep every offered citation named by the digest or repair instructions."""
    cited = writer_evidence_citations(*sources)
    return tuple(name for name in dict.fromkeys(evidence_ids) if name in cited)


def writer_evidence_citations(*sources: str) -> set[str]:
    return {key for source in sources for key in _EVIDENCE_TOKEN.findall(source)}


def _group_writer_numeric_citations(digest: str, *, only_if_smaller: bool = False) -> str:
    """Factor consecutive identical owners without dropping any numeric fact."""
    lines = digest.splitlines(keepends=True)
    output: list[str] = []
    index = 0
    while index < len(lines):
        match = _NUMERIC_OWNER.fullmatch(lines[index])
        if match is None:
            output.append(lines[index])
            index += 1
            continue
        end = index + 1
        rows = [match]
        while end < len(lines):
            following = _NUMERIC_OWNER.fullmatch(lines[end])
            if following is None or following[2] != match[2]:
                break
            rows.append(following)
            end += 1
        grouped = [f"  Citation for every value in this block: {match[2]}\n"]
        grouped.extend(f"    {row[1]}{row[3]}" for row in rows)
        if len(rows) > 1 and (
            not only_if_smaller or sum(map(len, grouped)) <= sum(map(len, lines[index:end]))
        ):
            output.extend(grouped)
            index = end
        else:
            output.append(lines[index])
            index += 1
    return "".join(output)


def _evidence_lines(digest: str) -> list[str]:
    lines = digest.splitlines(keepends=True)
    if lines and lines[0].strip() == "RUN_CONTEXT":
        # The export coordinates are repeated in context. Primary step rows in
        # the saved digest sit between those coordinates and the method block.
        for index, line in enumerate(lines[1:], start=1):
            if _STEP_STATUS.fullmatch(line.strip()) or line.startswith("## "):
                protected = [
                    row for row in lines[1:index]
                    if _EVIDENCE_TOKEN.search(row) or "{claim:" in row
                ]
                lines = protected + lines[index:]
                break
    return [
        line for line in lines
        if not line.startswith("Writer instruction:") or _EVIDENCE_TOKEN.search(line)
    ]


def _compact_evidence_row(line: str) -> str:
    prefix = line[:2]
    if prefix not in {"  ", "- "} or not line[2:].startswith("{"):
        return line
    try:
        row = json.loads(line[2:])
    except ValueError:
        return line
    if not isinstance(row, dict):
        return line
    columns = row.get("adjustment_columns")
    if (
        isinstance(columns, list) and columns and all(isinstance(item, str) for item in columns)
        and row.get("adjustment_statement") == "Model adjusted for " + ", ".join(columns) + "."
    ):
        # The host inserts the binding roster. Its wording duplicates the
        # typed columns and the adjustment status needed by the Writer.
        row["adjustment_statement"] = "Adjusted model."
    return prefix + json.dumps(row, ensure_ascii=False, separators=(",", ":")) + (
        "\n" if line.endswith("\n") else ""
    )


def _without_duplicate_reportable_values(lines: list[str]) -> list[str]:
    """Keep one exact copy of a typed result when the owning citation is unambiguous."""
    primary = {}
    owners = {}
    block = step = ""
    output = []
    for line in lines:
        if line.startswith("## "):
            block = line[3:].strip()
            step = ""
        elif not block or block.startswith("primary numbers"):
            if _STEP_STATUS.fullmatch(line.strip()):
                step = line.split()[1]
            elif step and line.startswith("  {"):
                try:
                    primary[step] = _flatten_scalar_dict(json.loads(line))
                except ValueError:
                    pass
        elif block == "numeric citation authority" and line.startswith("- "):
            citations = _EVIDENCE_TOKEN.findall(line)
            if len(citations) == 1:
                owners[line[2:].partition(": ")[0]] = citations[0]
        elif block.startswith("secondary numbers"):
            if line.startswith("- "):
                step = line[2:].strip()
            elif _has_typed_duplicate(line, primary.get(step, {}), owners.get(step)):
                continue
        elif block in {"reader tables", "reader figures"} and line.startswith("- "):
            # The registered reader prints the full caption. Writer prose
            # needs the label, placement, owning subsection and citation.
            label, separator, caption = line.partition(": ")
            prose, suffix, reference = caption.rpartition("; subsection=")
            if separator and suffix and not _EVIDENCE_TOKEN.search(prose) and "{claim:" not in prose:
                line = label + ": subsection=" + reference
        output.append(line)
    return output


def _has_typed_duplicate(line: str, facts: dict, owner: str | None) -> bool:
    match = _NUMERIC_OWNER.fullmatch(line)
    if owner is None or match is None or _EVIDENCE_TOKEN.fullmatch(match[2])[1] != owner:
        return False
    field, _, literal = match[1].partition("=")
    if not field.startswith("reportable_") or type(facts.get(field)) not in {float, int}:
        return False
    value = str(facts[field])
    return literal in {value, f"{value} (canonical={value})"}


def _optional_evidence_rows(lines, cited_ids, protected_steps, *, results):
    """Classify only optional, non-reportable numeric leaves."""
    block = step = ""
    for index, line in enumerate(lines):
        if line.startswith("## "):
            block = line.removeprefix("## ")
            step = ""
        elif block.startswith("secondary numbers"):
            if line.startswith("- "):
                step = line[2:].strip()
            elif (match := _SECONDARY_VALUE.fullmatch(line.rstrip("\n"))) and not (
                match[1].startswith("reportable_") or step in protected_steps
                or cited_ids.intersection(_EVIDENCE_TOKEN.findall(line)) or "{claim:" in line
            ):
                yield index
            elif (
                not results and block.strip() == "secondary numbers" and not step
                and not _EVIDENCE_TOKEN.search(line) and "{claim:" not in line
            ):
                yield index


def writer_initial_section_uses_prior_citations(spec, common, scaffold, advisory, limits) -> bool:
    """Determine whether another section can change a first-attempt request."""
    from ..research_context.outbound import project_outbound_count_text

    literature = common.get("literature_digest") or ""
    if literature and (spec.key == "results" or len(literature.encode()) > limits["literature"]):
        return True
    return _writer_evidence_uses_prior_citations(
        spec.section_name, project_outbound_count_text(common.get("evidence_digest") or ""),
        existing_citations=writer_evidence_citations(scaffold, spec.instruction, advisory),
        protected_steps=tuple(
            step.step_id for step in getattr(common.get("analysis_plan"), "steps", ())
            if step.planned_analysis_role in {"primary", "secondary"}
        ),
        byte_limit=limits["evidence"],
    )


def _writer_evidence_uses_prior_citations(
    section_name: str, digest: str, *, existing_citations: set[str],
    protected_steps: Sequence[str], byte_limit: int,
) -> bool:
    """Check whether another section can change the initial evidence block."""
    lines = _without_duplicate_reportable_values([
        _compact_evidence_row(line) for line in _evidence_lines(digest)
    ])
    results = section_name.strip().casefold() in {"abstract", "results"}
    if results and sum(len(line.encode()) for line in lines) <= byte_limit:
        return False
    return any(
        _EVIDENCE_TOKEN.search(lines[index])
        for index in _optional_evidence_rows(
            lines, existing_citations, set(protected_steps), results=results,
        )
    )


def _fit_rows(lines: list[str], optional: list[int], limit: int, *, kind: str) -> str:
    """Allocate room for mandatory rows first, then whole optional rows in priority order."""
    keep = set(range(len(lines))).difference(optional)
    remaining = limit - sum(len(lines[index].encode()) for index in keep)
    if sum(len(lines[index].encode()) for index in optional) <= remaining:
        return "".join(lines)
    # Reserve the longest possible count line before admitting optional rows.
    summary = "\n" + json.dumps({f"omitted_{kind}_count": len(optional)}) + "\n"
    remaining -= len(summary.encode())
    for index in optional:
        size = len(lines[index].encode())
        if size <= remaining:
            keep.add(index)
            remaining -= size
    output = "".join(line for index, line in enumerate(lines) if index in keep)
    omitted = len(lines) - len(keep)
    if omitted and len(output.encode()) + len(summary.encode()) <= limit:
        output += "\n" + json.dumps({f"omitted_{kind}_count": omitted}) + "\n"
    return output


def _project_writer_evidence_digest(
    section_name: str,
    evidence_digest: Optional[str],
    *,
    byte_limit: int | None = None,
    scaffold_citations: set[str] | None = None,
    protected_steps: Sequence[str] = (),
) -> str:
    """Build the evidence block. An oversized required core is passed to preflight."""
    lines = _evidence_lines(str(evidence_digest or ""))
    if byte_limit is None:  # Compatibility projection for callers inspecting saved digests.
        digest = "".join(lines)
        if section_name.strip().casefold() in {"abstract", "results"}:
            return _group_writer_numeric_citations(digest)
        return digest.split("\n## secondary numbers", 1)[0].rstrip() + ("\n" if digest else "")

    lines = _without_duplicate_reportable_values([_compact_evidence_row(line) for line in lines])
    results = section_name.strip().casefold() in {"abstract", "results"}
    optional = list(_optional_evidence_rows(lines, scaffold_citations or set(), set(protected_steps), results=results))
    if not results:
        # Outside results, keep protected secondary facts and every subsequent
        # owner block, including the approved scope and registered labels.
        skipped = set(optional)
        lines = [line for index, line in enumerate(lines) if index not in skipped]
        optional = []
        for index, line in enumerate(lines):
            if line.startswith("## secondary numbers") and (
                index == len(lines) - 1 or lines[index + 1].startswith("## ")
            ):
                lines[index] = ""
    fitted = _fit_rows(lines, optional, byte_limit, kind="evidence_rows")
    grouped = _group_writer_numeric_citations(fitted, only_if_smaller=True)
    if len(grouped.encode()) <= byte_limit:
        return grouped
    # The binder owns canonical precision. The prompt still carries each
    # registered display literal, field and citation, including cited rows.
    compacted = _CANONICAL_NUMERIC_TAIL.sub(r"\1\2", fitted)
    return _group_writer_numeric_citations(compacted, only_if_smaller=True)


def _project_writer_literature_digest(
    section_name: str,
    literature_digest: Optional[str],
    *,
    byte_limit: int | None = None,
    scaffold: str = "",
) -> str:
    """Budget the Writer's source menu independently of the exact citation audit."""
    digest = str(literature_digest or "")
    cited = set(_LITERATURE_TOKEN.findall(scaffold))
    if section_name.strip().casefold() == "results" and not cited:
        return ""
    if byte_limit is None or len(digest.encode()) <= byte_limit:
        return digest

    lines = digest.splitlines(keepends=True)
    optional: list[int] = []
    cited_rows: list[int] = []
    governing: list[int] = []
    roles: set[str] = set()
    for index, line in enumerate(lines):
        if line.startswith("- step="):
            governing.append(index)
        if not line.startswith("- [@"):
            continue
        parts = line.rstrip("\r\n").split(" | ")
        if len(parts) < 4:
            continue
        role = parts[2]
        # Title, key and bibliographic notices travel together. Relevance is
        # optional prompt detail even for keys used in previous sections.
        # Leave ambiguous rows intact when a source field contains a separator.
        if len(parts) == 5 or (len(parts) == 6 and parts[-1].startswith("bibliographic_notice=")):
            lines[index] = " | ".join(parts[:4] + parts[5:]) + ("\n" if line.endswith("\n") else "")
        if role not in roles and (role == "direct_comparator" or role.startswith("method:")):
            governing.append(index)
        elif cited.intersection(_LITERATURE_TOKEN.findall(parts[0])):
            cited_rows.append(index)
        else:
            optional.append(index)
        roles.add(role)
    fitted = _fit_rows(lines, optional, byte_limit, kind="literature_records")
    if len(fitted.encode()) <= byte_limit:
        return fitted

    # A large menu can leave some sources out of this request. The binding
    # audit still sees the entire run bundle and any citations already written.
    note = (
        "Source menu abbreviated. If the supplied sources do not support a comparison, "
        "state that limitation in the section.\n"
    )
    remaining = byte_limit - len(note.encode())
    if remaining < 0:
        return ""
    ranked = governing + cited_rows + optional
    headers = sorted(set(range(len(lines))).difference(ranked))
    return note + _fit_rows(lines, headers + ranked, remaining, kind="literature_records")


def writer_request_receipt(section, *, ceiling, compacted, instruction, evidence, context, literature, messages):
    """Account for message content. Shared policy, menus and separators belong to other."""
    sizes = {
        "evidence": len(evidence.encode()),
        "context": len(context.encode()),
        "literature": len(literature.encode()),
        "instructions": len(instruction.encode()),
    }
    total = sum(len(message.content.encode()) for message in messages)
    sizes["other"] = total - sum(sizes.values())
    return {
        "section": section, "prompt_bytes": total, "ceiling_bytes": ceiling,
        "compacted": compacted, "fallback": False, "section_bytes": sizes,
    }
