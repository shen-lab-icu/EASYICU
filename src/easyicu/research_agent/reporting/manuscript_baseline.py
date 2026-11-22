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
from .manuscript_labels import (
    DEFINITION_ABSENT_FROM_DICTIONARY,
    DEFINITION_NOT_FROM_DICTIONARY,
    DefinitionAuditFinding,
    RecordedConceptDefinition,
    audit_recorded_definitions,
    extract_recorded_definitions,
    has_cjk,
    host_recorded_definition_sentence,
    normalize_paper_language,
    researcher_definition_placeholder,
    select_definition_evidence_id,
)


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


def _filter_mentions_to_table_one(
    mentions: Mapping[str, Sequence[str]],
    table_one_variables: Sequence[str],
    context: ResearchContext | None = None,
) -> dict[str, tuple[str, ...]]:
    """Restrict baseline mention targets to variables present in Table 1."""

    table_set = {str(v).strip().casefold() for v in table_one_variables if str(v).strip()}
    if not table_set:
        return {}
    by_name: dict[str, Any] = {}
    if isinstance(context, ResearchContext):
        by_name = {v.name.casefold(): v for v in context.variables}
    table_concepts = set(table_set)
    for var_key in list(table_set):
        desc = by_name.get(var_key)
        src = getattr(desc, "source_concept", None) if desc is not None else None
        if src:
            table_concepts.add(str(src).strip().casefold())
    filtered: dict[str, tuple[str, ...]] = {}
    for required, aliases in mentions.items():
        candidates = {str(required).strip().casefold()}
        candidates.update(str(a).strip().casefold() for a in aliases if str(a).strip())
        if candidates & table_concepts:
            filtered[required] = tuple(aliases)
    return filtered


def baseline_reporting_mentions(
    context: ResearchContext | None,
    reader_display_labels: Mapping[str, str] | None = None,
    *,
    table_one_variables: Sequence[str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Return source names and approved reader labels for every accepted row.

    When ``table_one_variables`` is provided (the executed Table 1 variable
    roster), only baseline variables actually represented in Table 1 are
    returned so Methods never claims a variable that Table 1 lacks.
    """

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
    if table_one_variables is not None:
        return _filter_mentions_to_table_one(mentions, table_one_variables, context)
    return mentions


def methods_baseline_variables_absent_from_table_one(
    methods_variables_prose: str,
    *,
    table_one_variables: Sequence[str],
    expected_baseline_mentions: Mapping[str, Sequence[str]] | None = None,
    reader_display_labels: Mapping[str, str] | None = None,
    context: ResearchContext | None = None,
) -> tuple[str, ...]:
    """Return baseline variables named in Methods/Variables that Table 1 lacks."""

    table_set = {str(v).strip().casefold() for v in table_one_variables if str(v).strip()}
    if not table_set or not str(methods_variables_prose or "").strip():
        return ()

    candidates: dict[str, tuple[str, ...]] = {}
    if context is not None:
        candidates.update(baseline_reporting_mentions(context, reader_display_labels))
    for key, aliases in (expected_baseline_mentions or {}).items():
        merged = list(candidates.get(key, ()))
        for alias in aliases:
            cleaned = " ".join(str(alias).split())
            if cleaned and cleaned not in merged:
                merged.append(cleaned)
        if merged:
            candidates[key] = tuple(merged)
    if not candidates:
        return ()

    in_table = set(_filter_mentions_to_table_one(candidates, table_one_variables, context))
    prose = str(methods_variables_prose)
    absent_named: list[str] = []
    for name, aliases in candidates.items():
        if name in in_table:
            continue
        if any(
            re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", prose, re.I)
            for alias in aliases
            if alias
        ):
            absent_named.append(name)
    return tuple(dict.fromkeys(absent_named))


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
    *,
    language: str = "en",
) -> str | None:
    """Choose one number-free, reader-facing alias that passes STRICT claim policy."""

    from ..authority.manuscript_claim_policy import (
        _looks_qualitative_scientific_assertion,
    )

    paper_lang = normalize_paper_language(language)
    preferred: list[str] = []
    descriptive: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()
    for raw in aliases:
        alias = " ".join(str(raw or "").split())
        if not alias or alias.casefold() in seen:
            continue
        if paper_lang == "en" and has_cjk(alias):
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
        label = _select_safe_baseline_reader_label(
            name, aliases, preferred_labels, language=language,
        )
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


def _mentions_from_table_one_variables(
    table_one_variables: Sequence[str],
    context: ResearchContext | None = None,
    reader_display_labels: Mapping[str, str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build reader mention aliases directly from executed Table 1 variables."""

    labels = reader_display_labels or {}
    by_name = (
        {v.name: v for v in context.variables}
        if isinstance(context, ResearchContext)
        else {}
    )
    mentions: dict[str, tuple[str, ...]] = {}
    for raw_name in table_one_variables:
        name = str(raw_name or "").strip()
        if not name:
            continue
        aliases = [name]
        if labels.get(name):
            aliases.append(str(labels[name]))
        desc_obj = by_name.get(name)
        if desc_obj is not None:
            description = " ".join(str(desc_obj.description or "").split())
            if description and len(description) <= 100 and not re.search(r"[.;\n]", description):
                aliases.append(description)
                aliases.append(re.sub(r"^patient\s+", "", description, flags=re.I))
        mentions[name] = tuple(dict.fromkeys(" ".join(a.split()) for a in aliases if a.strip()))
    return mentions


def fill_missing_baseline_methods_statement(
    manuscript: str,
    *,
    expected_mentions: Mapping[str, Sequence[str]] | None = None,
    context: ResearchContext | None = None,
    reader_display_labels: Mapping[str, str] | None = None,
    allowed_evidence_ids: Sequence[str] = (),
    language: str = "en",
    table_one_variables: Sequence[str] | None = None,
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Deterministically fill omitted baseline variable mentions in Methods/Variables.

    Fails closed (returns the manuscript unchanged) when no verified registered
    evidence owner exists, when no safe reader label exists, or when `## Methods`
    is absent. Never alters existing text or binding tokens. When
    ``table_one_variables`` is provided, only variables represented in Table 1
    are included in the generated baseline sentence.
    """

    from .manuscript_surface import _strip_audit_markup

    mentions: dict[str, tuple[str, ...]] = {}
    if context is not None:
        mentions.update(
            baseline_reporting_mentions(
                context,
                reader_display_labels,
                table_one_variables=table_one_variables,
            )
        )
    for key, aliases in (expected_mentions or {}).items():
        merged = list(mentions.get(key, ()))
        for alias in aliases:
            cleaned = " ".join(str(alias).split())
            if cleaned and cleaned not in merged:
                merged.append(cleaned)
        if merged:
            mentions[key] = tuple(merged)
    if table_one_variables is not None:
        mentions = _filter_mentions_to_table_one(mentions, table_one_variables, context)
        if not mentions:
            mentions = _mentions_from_table_one_variables(
                table_one_variables,
                context=context,
                reader_display_labels=reader_display_labels,
            )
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


_INLINE_LIT_CITE_RE = re.compile(r"\[@[A-Za-z0-9_.:-]+(?:\s*;\s*@[A-Za-z0-9_.:-]+)*\]")
_BOLD_LABEL_PREFIX_RE = re.compile(r"^(\s*\*\*[^*\n]+:\*\*\s*)")
_METHOD_FACT_LINE_PREFIX_RE = re.compile(
    r"^Recorded\s+[^:\n]{1,100}\s+for\s+the\s+(?:selected exposure|primary outcome|grouped exposure)\s*:",
    re.I,
)
_SECTION_HEADING_BY_KEY = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "methods": "Methods",
    "discussion": "Discussion",
}
_STRIP_FOR_MATCH_RE = re.compile(
    r"<!--.*?-->|\{evidence:[^{}\n]+\}|\{claim:[^{}\n]+\}|\[[^\]\n]*\]\(evidence/[^)\s]+(?:\s+\"[^\"\n]*\")?\)|\[\^claim_\d+\]|\[@[^\]\n]+\]",
    re.S,
)


def _norm_sentence_for_match(text: str) -> str:
    cleaned = _STRIP_FOR_MATCH_RE.sub("", str(text or ""))
    cleaned = _BOLD_LABEL_PREFIX_RE.sub("", cleaned)
    return " ".join(re.sub(r"\s+([.!?])", r"\1", cleaned).split()).casefold()


def _attach_literature_citations(sentence: str, citations: Sequence[str]) -> str:
    missing = [cite for cite in dict.fromkeys(citations) if cite not in sentence]
    if not missing:
        return sentence
    joined = " ".join(missing)
    stripped = sentence.rstrip()
    if stripped.endswith((".", "!", "?")):
        return f"{stripped[:-1]} {joined}{stripped[-1]}"
    return f"{stripped} {joined}"


def _ensure_methods_variables_definition(
    manuscript: str,
    sentence: str,
) -> tuple[str, bool]:
    """Insert a verbatim host definition line in Methods/Variables if absent."""

    if sentence in manuscript:
        return manuscript, False
    methods_match = re.search(
        r"(?ms)(^##[ \t]+Methods[ \t]*$)(?P<body>.*?)(?=^##[ \t]+|\Z)",
        manuscript,
    )
    if methods_match is None:
        return manuscript, False
    methods_body = methods_match.group("body")
    vars_match = re.search(
        r"(?ms)(^###[ \t]+Variables[ \t]*$)(?P<body>.*?)(?=^###[ \t]+|\Z)",
        methods_body,
    )
    if vars_match is not None:
        existing = vars_match.group("body")
        if sentence in existing:
            return manuscript, False
        trimmed = existing.strip()
        new_vars = f"\n{sentence}\n\n{trimmed}\n\n" if trimmed else f"\n{sentence}\n\n"
        updated_methods = (
            methods_body[: vars_match.start("body")]
            + new_vars
            + methods_body[vars_match.end("body") :]
        )
    else:
        stat_match = re.search(r"(?m)^###[ \t]+Statistical analysis[ \t]*$", methods_body)
        block = f"\n\n### Variables\n{sentence}\n\n"
        if stat_match is not None:
            updated_methods = (
                methods_body[: stat_match.start()].rstrip()
                + block
                + methods_body[stat_match.start() :]
            )
        else:
            updated_methods = methods_body.rstrip() + block
    updated = (
        manuscript[: methods_match.start("body")]
        + updated_methods
        + manuscript[methods_match.end("body") :]
    )
    return updated, True


def _replace_sentence_in_section(
    manuscript: str,
    *,
    section_key: str,
    offending_sentence: str,
    replacement: str,
    standalone_paragraph: bool = False,
) -> tuple[str, bool]:
    heading = _SECTION_HEADING_BY_KEY.get(section_key.casefold())
    if not heading:
        return manuscript, False
    sec_match = re.search(
        rf"(?ms)(^##[ \t]+{re.escape(heading)}[ \t]*\n)(?P<body>.*?)(?=^##[ \t]+|\Z)",
        manuscript,
    )
    if sec_match is None:
        return manuscript, False
    body = sec_match.group("body")

    target = offending_sentence
    if target not in body:
        # Match by citation/footnote-stripped normalized text when finding came from bound text.
        wanted_norm = _norm_sentence_for_match(offending_sentence)
        found = None
        for line in body.splitlines():
            for piece in re.split(r"(?<=[.!?])\s+", line.strip()):
                if piece and _norm_sentence_for_match(piece) == wanted_norm:
                    found = piece
                    break
            if found is not None:
                break
        if found is None:
            return manuscript, False
        target = found

    label_match = _BOLD_LABEL_PREFIX_RE.match(target)
    prefix = label_match.group(1) if label_match is not None else ""
    lit_cites = _INLINE_LIT_CITE_RE.findall(target)

    if standalone_paragraph:
        rendered = replacement
    else:
        rendered = replacement
        if lit_cites and not rendered.startswith("[Researcher to complete:"):
            rendered = _attach_literature_citations(rendered, lit_cites)
        rendered = f"{prefix}{rendered}"

    idx = body.find(target)
    if idx < 0:
        return manuscript, False
    before = body[:idx]
    after = body[idx + len(target) :]

    already_present = replacement in body
    if already_present and standalone_paragraph:
        before_clean = before.rstrip(" \t")
        after_clean = after.lstrip(" \t")
        if before_clean.endswith("\n") and after_clean.startswith("\n"):
            after_clean = after_clean.lstrip("\n")
        new_body = f"{before_clean}{after_clean}"
    elif standalone_paragraph:
        before_clean = before.rstrip(" \t")
        after_clean = after.lstrip(" \t")
        sep_before = "" if not before_clean or before_clean.endswith("\n\n") else ("\n" if before_clean.endswith("\n") else "\n\n")
        sep_after = "" if not after_clean or after_clean.startswith("\n\n") else ("\n" if after_clean.startswith("\n") else "\n\n")
        new_body = f"{before_clean}{sep_before}{rendered}{sep_after}{after_clean}"
    else:
        new_body = f"{before}{rendered}{after}"

    updated = manuscript[: sec_match.start("body")] + new_body + manuscript[sec_match.end("body") :]
    return updated, updated != manuscript


def render_host_definition_sentence(
    concept: RecordedConceptDefinition,
    *,
    section: str,
    allowed_evidence_ids: Sequence[str],
    plan_exact_phrases: Sequence[str] = (),
) -> tuple[str | None, str | None]:
    """Render a deterministic, evidence-bound host definition sentence and its evidence ID."""

    needs_def_owner = (
        bool(re.search(r"\d|%", str(concept.definition_text or "")))
        and not concept.positive_only_event
        and section.casefold() == "methods"
    )
    eid = select_definition_evidence_id(
        allowed_evidence_ids,
        require_definition_owner=needs_def_owner,
    )
    if eid is None:
        return None, None
    sentence = host_recorded_definition_sentence(
        concept,
        section=section,
        evidence_id=eid,
        plan_exact_phrases=plan_exact_phrases,
    )
    return sentence, (eid if sentence else None)


def apply_host_recorded_definition_repairs(
    manuscript: str,
    *,
    context: Any,
    findings: Sequence[DefinitionAuditFinding] | None = None,
    allowed_evidence_ids: Sequence[str] = (),
    evidence: Any = None,
    plan: Any = None,
    only_kinds: Sequence[str] | None = None,
) -> tuple[str, tuple[dict[str, Any], ...], tuple[str, ...]]:
    """Apply deterministic host definition replacements or absent-dictionary placeholders.

    - When the dictionary has a recorded definition, replaces writer paraphrases,
      contradictions, or diagnosis conflations with the host-owned evidence-bound
      dictionary sentence, and ensures ``Methods / Variables`` states the verbatim
      recorded definition.
    - When the dictionary lacks a definition, removes unsupported definitional
      prose and leaves a visible researcher-to-complete placeholder.
    - Fails closed (leaves offending prose unchanged) when no verified evidence ID
      can authorize a dictionary-backed host sentence.
    """

    if context is None or not manuscript:
        return manuscript, (), ()

    active_findings = (
        tuple(findings)
        if findings is not None
        else audit_recorded_definitions(
            manuscript,
            context,
            evidence=evidence,
            plan=plan,
            allowed_evidence_ids=allowed_evidence_ids,
        )
    )
    if only_kinds is not None:
        allowed_kinds = set(only_kinds)
        active_findings = tuple(f for f in active_findings if f.kind in allowed_kinds)
    if not active_findings:
        return manuscript, (), ()

    concepts = extract_recorded_definitions(context, evidence=evidence, plan=plan)
    by_name = {c.variable_name: c for c in concepts if c.variable_name}

    updated = manuscript
    receipts: list[dict[str, Any]] = []
    changed_sections: list[str] = []

    for finding in active_findings:
        if finding.kind == "absent_from_dictionary":
            placeholder = researcher_definition_placeholder(finding.reader_label or finding.concept_name)
            next_text, changed = _replace_sentence_in_section(
                updated,
                section_key=finding.section,
                offending_sentence=finding.offending_sentence,
                replacement=placeholder,
                standalone_paragraph=False,
            )
            if changed:
                updated = next_text
                changed_sections.append(finding.section)
                receipts.append(
                    {
                        "code": DEFINITION_ABSENT_FROM_DICTIONARY,
                        "section": _SECTION_HEADING_BY_KEY.get(finding.section, finding.section),
                        "concept": finding.concept_name,
                        "action": "removed_unsupported_prose_and_inserted_placeholder",
                    }
                )
            continue

        # Dictionary-backed host replacement (paraphrase, contradiction, positive_only_diagnosis).
        replacement = finding.required_sentence
        concept = by_name.get(finding.concept_name)
        if not replacement and concept is not None:
            replacement, _ = render_host_definition_sentence(
                concept,
                section=finding.section,
                allowed_evidence_ids=allowed_evidence_ids,
            )
        if not replacement:
            continue

        is_method_fact = bool(_METHOD_FACT_LINE_PREFIX_RE.match(replacement))
        next_text, changed = _replace_sentence_in_section(
            updated,
            section_key=finding.section,
            offending_sentence=finding.offending_sentence,
            replacement=replacement,
            standalone_paragraph=is_method_fact,
        )
        if changed:
            updated = next_text
            changed_sections.append(finding.section)
            receipts.append(
                {
                    "code": "MANUSCRIPT_DEFINITION_HOST_REPLACED",
                    "section": _SECTION_HEADING_BY_KEY.get(finding.section, finding.section),
                    "concept": finding.concept_name,
                    "finding_kind": finding.kind,
                    "replaced_code": DEFINITION_NOT_FROM_DICTIONARY,
                }
            )
            # Ensure Methods / Variables also carries the verbatim host definition sentence.
            if finding.section != "methods" and concept is not None:
                methods_sentence = concept.method_fact_scaffold
                if not methods_sentence:
                    methods_sentence, _ = render_host_definition_sentence(
                        concept,
                        section="methods",
                        allowed_evidence_ids=allowed_evidence_ids,
                    )
                if methods_sentence:
                    next_with_methods, inserted = _ensure_methods_variables_definition(
                        updated, methods_sentence,
                    )
                    if inserted:
                        updated = next_with_methods
                        changed_sections.append("methods")
                        receipts.append(
                            {
                                "code": "MANUSCRIPT_DEFINITION_HOST_INSERTED",
                                "section": "Methods",
                                "subsection": "Variables",
                                "concept": finding.concept_name,
                            }
                        )

    return updated, tuple(receipts), tuple(dict.fromkeys(changed_sections))
