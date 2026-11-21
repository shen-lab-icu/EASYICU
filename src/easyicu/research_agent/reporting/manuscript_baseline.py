"""Reader mention requirements from the existing accepted baseline contract.

This is a completeness check, not evidence that a baseline was computed or
that its definition is clinically valid. Execution and source authorities
remain separate; Writer must describe only the executed representation.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from ..planning.baseline_requirements import baseline_requirement_projection
from ..schema import ResearchContext


def baseline_naming_instruction(mentions: Mapping[str, Sequence[str]]) -> str:
    """Expose the same accepted names checked downstream, without new authority."""

    if not mentions:
        return ""
    return (
        "ACCEPTED BASELINE NAMING CONTRACT:\n"
        "In Methods/Variables describe every accepted baseline using an exact "
        "clinical reader name from its list below. Keys and raw column codes are "
        "internal coordinates, not required prose. Include the executed representation; "
        "missingness alone is not a method description. These names do not authorize "
        "an unexecuted method or a different clinical definition.\n"
        + json.dumps(dict(mentions), ensure_ascii=False) + "\n\n"
    )


def missing_baseline_method_mentions(
    prose: str, expected: Mapping[str, Sequence[str]],
) -> tuple[str, ...]:
    """A data-availability result alone is not a description of a variable.

    This narrow completeness check does not verify that a stated representation
    matches execution; that remains the responsibility of source authority.
    """

    sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n", prose)
    method_sentences = [sentence for sentence in sentences if not (
        re.search(r"\b(?:missing(?:ness)?|completeness|availability)\b", sentence, re.I)
        and not re.search(
            r"\b(?:defined|represented|derived|calculated|measured|collected|obtained)\b|"
            r"\b(?:first|last|mean|maximum|minimum|median)\s+(?:recorded\s+)?value\b",
            sentence, re.I,
        )
    )]
    return tuple(
        name for name, aliases in expected.items()
        if not any(
            re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", sentence, re.I)
            for sentence in method_sentences for alias in aliases if alias
        )
    )


def baseline_reporting_mentions(
    context: ResearchContext | None,
    reader_display_labels: Mapping[str, str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Return source names and approved reader labels for every accepted row."""

    if not isinstance(context, ResearchContext):
        return {}
    labels = reader_display_labels or {}
    variables = {variable.name: variable for variable in context.variables}
    mentions: dict[str, tuple[str, ...]] = {}
    for table in baseline_requirement_projection(context)["tables"]:
        for row in table["variables"]:
            required = row["required"]
            aliases = [required, *row["available_columns"]]
            aliases.extend(labels.get(name, "") for name in row["available_columns"])
            for name in row["available_columns"]:
                # The sealed source catalog already names these concepts in
                # reader language. Do not force Writer to expose raw codes
                # merely because a Planner omitted an optional display label.
                description = " ".join(str(variables[name].description or "").split())
                if description and len(description) <= 100 and not re.search(r"[.;\n]", description):
                    aliases.append(description)
                    # 'patient admission type' and 'admission type' name the
                    # same attribute. Never shorten clinical modifiers or use
                    # arbitrary fuzzy/token matching between concepts.
                    aliases.append(re.sub(r"^patient\s+", "", description, flags=re.I))
            mentions[required] = tuple(dict.fromkeys(
                " ".join(alias.split()) for alias in aliases if alias.strip()
            ))
    return mentions


_BASELINE_CONTRACT_MARKER = "ACCEPTED BASELINE NAMING CONTRACT:\n"
_UNSAFE_BASELINE_LABEL_RE = re.compile(r"[\d%_{}\[\]<>`*#\n\r;.]")
_BASELINE_INTERNAL_PHRASES = (
    "analysis role:",
    "bound typed cohort",
    "host-bound",
    "host-materialized",
    "machine digest",
    "source aware analysis set",
)
_BASELINE_DISALLOWED_WORDS_RE = re.compile(
    r"\b(?:missing(?:ness)?|completeness|availability|"
    r"caused|causal|attributable|due\s+to|leads?\s+to|drives?)\b",
    re.I,
)


def extract_baseline_mentions_from_feedback(
    messages: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """Recover accepted baseline mention aliases emitted inside Methods audit feedback."""

    merged: dict[str, list[str]] = {}
    for message in messages:
        text = str(message or "")
        pos = 0
        while (idx := text.find(_BASELINE_CONTRACT_MARKER, pos)) >= 0:
            tail = text[idx + len(_BASELINE_CONTRACT_MARKER) :]
            for line in tail.splitlines():
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError:
                    break
                if isinstance(payload, Mapping):
                    for key, aliases in payload.items():
                        if isinstance(key, str) and isinstance(aliases, Sequence) and not isinstance(aliases, str):
                            bucket = merged.setdefault(key, [])
                            for alias in aliases:
                                cleaned = " ".join(str(alias).split())
                                if cleaned and cleaned not in bucket:
                                    bucket.append(cleaned)
                break
            pos = idx + len(_BASELINE_CONTRACT_MARKER)
    return {key: tuple(values) for key, values in merged.items() if values}


def _select_safe_baseline_reader_label(
    required: str,
    aliases: Sequence[str],
    preferred_labels: set[str],
) -> str | None:
    """Choose one number-free, reader-facing alias that passes STRICT claim policy."""

    from ..authority.manuscript_claim_policy import (
        _looks_qualitative_scientific_assertion,
    )

    preferred: list[str] = []
    descriptive: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()
    for raw in aliases:
        alias = " ".join(str(raw or "").split())
        if not alias or alias.casefold() in seen:
            continue
        seen.add(alias.casefold())
        if alias.casefold() in preferred_labels:
            preferred.append(alias)
        elif alias.casefold() != required.casefold():
            descriptive.append(alias)
        else:
            fallback.append(alias)

    for candidate in (*preferred, *descriptive, *fallback):
        if len(candidate) > 100 or _UNSAFE_BASELINE_LABEL_RE.search(candidate):
            continue
        lowered = candidate.casefold()
        if any(phrase in lowered for phrase in _BASELINE_INTERNAL_PHRASES):
            continue
        if _BASELINE_DISALLOWED_WORDS_RE.search(candidate):
            continue
        probe = (
            "Baseline cohort variables represented from the recorded cohort data "
            f"included {candidate}."
        )
        if _looks_qualitative_scientific_assertion(probe):
            continue
        return candidate
    return None


def _select_baseline_evidence_id(allowed_evidence_ids: Sequence[str]) -> str | None:
    """Choose a verified registered evidence owner for baseline variable descriptions."""

    allowed = tuple(
        dict.fromkeys(str(eid).strip() for eid in allowed_evidence_ids if str(eid).strip())
    )
    if not allowed:
        return None
    for exact in ("table_one", "research_context"):
        if exact in allowed:
            return exact
    for eid in allowed:
        lowered = eid.casefold()
        if any(token in lowered for token in ("table_one", "cohort_summary", "baseline")):
            return eid
    return None


def _format_english_list(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def render_baseline_methods_statement(
    missing_names: Sequence[str],
    expected_mentions: Mapping[str, Sequence[str]],
    *,
    evidence_id: str,
    reader_display_labels: Mapping[str, str] | None = None,
    language: str = "en",
) -> tuple[str | None, tuple[str, ...]]:
    """Build a deterministic, number-free, evidence-bound Methods/Variables sentence."""

    eid = str(evidence_id or "").strip()
    if not eid or not missing_names:
        return None, ()
    preferred_labels = {
        " ".join(str(label).split()).casefold()
        for label in (reader_display_labels or {}).values()
        if str(label or "").strip()
    }
    chosen_labels: list[str] = []
    covered: list[str] = []
    seen_labels: set[str] = set()
    for name in missing_names:
        aliases = expected_mentions.get(name, ())
        label = _select_safe_baseline_reader_label(name, aliases, preferred_labels)
        if label is None:
            continue
        covered.append(name)
        if label.casefold() not in seen_labels:
            seen_labels.add(label.casefold())
            chosen_labels.append(label)
    if not chosen_labels:
        return None, ()
    if str(language or "en").strip().lower().startswith(("zh", "cn", "chinese")):
        joined = "、".join(chosen_labels)
        sentence = f"记录队列数据中纳入表征的基线变量包括{joined} {{evidence:{eid}}}。"
    else:
        joined = _format_english_list(chosen_labels)
        sentence = (
            "Baseline cohort variables represented from the recorded cohort data "
            f"included {joined} {{evidence:{eid}}}."
        )
    return sentence, tuple(covered)


def fill_missing_baseline_methods_statement(
    manuscript: str,
    *,
    expected_mentions: Mapping[str, Sequence[str]] | None = None,
    context: ResearchContext | None = None,
    reader_display_labels: Mapping[str, str] | None = None,
    allowed_evidence_ids: Sequence[str] = (),
    language: str = "en",
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Deterministically fill omitted baseline variable mentions in Methods/Variables.

    Fails closed (returns the manuscript unchanged) when no verified registered
    evidence owner exists, when no safe reader label exists, or when `## Methods`
    is absent. Never alters existing text or binding tokens.
    """

    from .manuscript_surface import _strip_audit_markup

    mentions: dict[str, tuple[str, ...]] = {}
    if context is not None:
        mentions.update(baseline_reporting_mentions(context, reader_display_labels))
    for key, aliases in (expected_mentions or {}).items():
        merged = list(mentions.get(key, ()))
        for alias in aliases:
            cleaned = " ".join(str(alias).split())
            if cleaned and cleaned not in merged:
                merged.append(cleaned)
        if merged:
            mentions[key] = tuple(merged)
    if not mentions:
        return manuscript, ()

    evidence_id = _select_baseline_evidence_id(allowed_evidence_ids)
    if evidence_id is None:
        return manuscript, ()

    methods_match = re.search(
        r"(?ms)(^##\s+Methods\s*$)(?P<body>.*?)(?=^##\s+|\Z)",
        str(manuscript or ""),
    )
    if methods_match is None:
        return manuscript, ()

    methods_body = methods_match.group("body")
    vars_match = re.search(
        r"(?ms)(^###\s+Variables\s*$)(?P<body>.*?)(?=^###\s+|\Z)",
        methods_body,
    )
    existing_vars_body = vars_match.group("body") if vars_match is not None else ""
    variable_prose = " ".join(
        re.sub(r"<!--.*?-->", "", _strip_audit_markup(existing_vars_body), flags=re.S).split()
    )
    missing = missing_baseline_method_mentions(variable_prose, mentions)
    if not missing:
        return manuscript, ()

    sentence, covered = render_baseline_methods_statement(
        missing,
        mentions,
        evidence_id=evidence_id,
        reader_display_labels=reader_display_labels,
        language=language,
    )
    if sentence is None or not covered:
        return manuscript, ()

    if vars_match is not None:
        existing_trimmed = existing_vars_body.strip()
        new_vars_body = (
            f"\n{existing_trimmed}\n\n{sentence}\n\n"
            if existing_trimmed
            else f"\n{sentence}\n\n"
        )
        updated_methods_body = (
            methods_body[: vars_match.start("body")]
            + new_vars_body
            + methods_body[vars_match.end("body") :]
        )
    else:
        stat_match = re.search(r"(?m)^###\s+Statistical analysis\s*$", methods_body)
        block = f"\n\n### Variables\n{sentence}\n\n"
        if stat_match is not None:
            updated_methods_body = (
                methods_body[: stat_match.start()].rstrip()
                + block
                + methods_body[stat_match.start() :]
            )
        else:
            updated_methods_body = methods_body.rstrip() + block

    updated = (
        manuscript[: methods_match.start("body")]
        + updated_methods_body
        + manuscript[methods_match.end("body") :]
    )
    receipt = {
        "code": "MANUSCRIPT_BASELINE_METHODS_HOST_FILLED",
        "section": "Methods",
        "subsection": "Variables",
        "evidence_id": evidence_id,
        "variables": list(covered),
    }
    return updated, (receipt,)
