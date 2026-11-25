"""Language-aware display of sealed variable definitions, without translation guesses."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import html
import json
import math
import re
from typing import Any, Literal
from uuid import uuid4

from easyicu.concept.catalog import registered_concept_short_label

from ..authority.evidence_store import prose_requires_numeric_provenance
from ..contracts.manuscript_sentence_context import AUDIT_MARKUP_RE
from ..contracts.registered_event_labels import RegisteredEventGroupLabels
from .manuscript_sentence_context import sentence_spans
from .manuscript_surface import in_sentence_label

PaperLanguage = Literal["en", "zh"]
# The admission-type catalog concept shares these codes across its source adapters.
_ADMISSION_TYPE_LABELS = {
    "en": {"med": "Medical", "surg": "Surgical", "other": "Other admission type"},
    "zh": {"med": "内科", "surg": "外科", "other": "其他入院类型"},
}
_CJK_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U0003347f]"
)


class RegisteredLabelSpans:
    """Carry label boundaries from host rendering through numeric binding."""

    def __init__(self) -> None:
        nonce = uuid4().hex.translate(str.maketrans("0123456789", "ghijklmnop"))
        self._open = f"<!--label:{nonce}-->"
        self._close = f"<!--/label:{nonce}-->"
        self._pattern = re.compile(re.escape(self._open) + r"[^\r\n]*?" + re.escape(self._close))

    def mark(self, label: str) -> str:
        if re.search(r"\d", label):
            return f"{self._open}{label}{self._close}"
        return label

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in self._pattern.finditer(text)]

    def release(self, text: str) -> str:
        return text.replace(self._open, "").replace(self._close, "")


def normalize_paper_language(language: Any) -> PaperLanguage:
    """Canonical owner for manuscript/PDF paper language (never UI locale)."""
    text = str(language or "en").strip().lower()
    if text.startswith(("zh", "cn")) or "chinese" in text:
        return "zh"
    return "en"


def has_cjk(text: Any) -> bool:
    """Return True when ``text`` contains any CJK Unified Ideograph."""
    return bool(_CJK_RE.search(str(text or "")))


def _humanized_english_key(key: str) -> str:
    words = " ".join(re.sub(r"[_-]+", " ", key).split())
    return words[:1].upper() + words[1:] if not has_cjk(words) else ""


def _dictionary_concept_label(
    concept_id: str,
    *,
    language: PaperLanguage,
) -> str | None:
    """Look up a short label from the registered catalog."""
    return registered_concept_short_label(concept_id, language=language)


def is_derived_flag(variable: Any) -> bool:
    """Recognize a binary variable with declared upstream concepts."""
    if _is_row_identity(variable):
        return False
    concept = getattr(variable, "source_concept", None) or variable.name
    from easyicu.concept.loader import _load_concept_dict_cached

    metadata = _load_concept_dict_cached().get(concept, {})
    components = getattr(variable, "derived_from_concepts", ()) or metadata.get("concepts", ())
    domain = getattr(variable, "observed_domain", None) or {}
    binary = (domain.get("is_binary") is True
              or str(getattr(variable, "dtype", "")).lower() in {"bool", "boolean"}
              or metadata.get("outcome_type") == "binary")
    return bool(binary and any(component != concept for component in components))


def _recorded_flag_labels(variables, labels, language):
    result = dict(labels)
    for name, variable in variables.items():
        if name not in labels or not is_derived_flag(variable):
            continue
        label = labels[name]
        if language == "zh":
            term = label.removeprefix("记录的").removesuffix("标志").strip()
            result[name] = f"记录的{term}标志"
        elif not has_cjk(label):
            term = re.sub(r"^recorded\s+|\s+(?:flag(?: status)?|status)$", "", label, flags=re.I).strip()
            result[name] = f"Recorded {term} flag"
    return result


def _shorten_source_description(variable, label, language):
    """Keep authored labels while shortening registered dictionary descriptions."""
    from easyicu.concept.catalog import CONCEPT_DESCRIPTIONS
    from easyicu.concept.loader import _load_concept_dict_cached

    concept = getattr(variable, "source_concept", None)
    label = " ".join(str(label or "").split())
    if not concept or not label:
        return label
    raw = _load_concept_dict_cached().get(concept) or {}
    for description in (*(CONCEPT_DESCRIPTIONS.get(concept) or ()), raw.get("description")):
        description = " ".join(str(description or "").split())
        if not description or not label.casefold().endswith(description.casefold()):
            continue
        prefix = label[:-len(description)]
        if not prefix or prefix.endswith(": "):
            short = registered_concept_short_label(concept, language=language)
            return prefix + short if short else label
    return label


_GROUP_EXPRESSION = re.compile(r"(?P<scope>[\w-]+)\s*(?P<operator>>=|<=|≥|≤|>|<|=)\s*(?P<value>[^=<>≤≥]+)")
_GROUP_RULE_WORDS = {
    "en": {"=": "equal to", "<": "below", ">": "above", "<=": "at most", ">=": "at least", "≤": "at most", "≥": "at least"},
    "zh": {"=": "等于", "<": "小于", ">": "大于", "<=": "不超过", ">=": "至少", "≤": "不超过", "≥": "至少"},
}


def _registered_group_labels(variables, labels, language):
    result = dict(labels)
    for name, variable in variables.items():
        if event := RegisteredEventGroupLabels.from_variable(variable):
            for code, label in event.levels_for(language).items():
                key = f"{name}={code}"
                old = event.definition_levels.get(code)
                if result.get(key, key).casefold() in {key.casefold(), code, (old or key).casefold()}:
                    result[key] = label
    for key, label in tuple(result.items()):
        match = _GROUP_EXPRESSION.fullmatch(key)
        if match is None or label.casefold() != key.casefold():
            continue
        scope, operator, value = (match[field].strip() for field in ("scope", "operator", "value"))
        if operator == "=" and (alias := result.get(f"{scope}={_reader_level_code(value)}")) and alias != key:
            result[key] = alias
        elif scope in variables and (term := result.get(scope)) and _READER_NUMBER.fullmatch(value):
            result[key] = f"{term} {_GROUP_RULE_WORDS[language][operator]} {value}"
    return result


def paper_language_display_labels(
    context: Any,
    labels: Mapping[str, str] | None,
    *,
    language: Any = "en",
    include_unlabeled: bool = False,
    allow_code_fallback: bool = True,
) -> dict[str, str]:
    """Resolve reader display labels strictly in the chosen paper language.

    A CJK concept label resolves to its registered English name, a source-bound
    name, or a humanized source concept key. Typed event labels keep their
    recorded-event meaning. CJK level labels require an English source-bound
    form. Chinese papers retain the supplied labels.
    """
    lang = normalize_paper_language(language)
    raw_labels = {
        str(k): " ".join(str(v).split())
        for k, v in (labels or {}).items()
        if str(k).strip() and str(v or "").strip()
    }
    variables = {
        getattr(var, "name", ""): var
        for var in (getattr(context, "variables", None) or ())
        if getattr(var, "name", "")
    }
    for name, variable in variables.items():
        if name in raw_labels:
            raw_labels[name] = _shorten_source_description(variable, raw_labels[name], lang)
        if getattr(variable, "source_concept", None) != "adm":
            continue
        levels = (getattr(variable, "observed_domain", None) or {}).get("levels") or ()
        for level in levels:
            key = f"{name}={level}"
            label = _ADMISSION_TYPE_LABELS[lang].get(str(level))
            if label and raw_labels.get(key, str(level)).casefold() == str(level).casefold():
                raw_labels[key] = label
    concept_counts: dict[str, int] = {}
    for var in variables.values():
        sc = str(getattr(var, "source_concept", "") or "").strip()
        if sc:
            concept_counts[sc] = concept_counts.get(sc, 0) + 1

    if lang == "zh":
        result = dict(raw_labels)
        if include_unlabeled:
            for name, var in variables.items():
                if _is_row_identity(var):
                    continue
                if name in result and result[name] != name:
                    continue
                zh_label = _dictionary_concept_label(name, language="zh")
                if not zh_label:
                    sc = str(getattr(var, "source_concept", "") or "").strip()
                    if sc and concept_counts.get(sc, 0) <= 1:
                        zh_label = _dictionary_concept_label(sc, language="zh")
                if zh_label:
                    result[name] = zh_label
        return _registered_group_labels(variables, _recorded_flag_labels(variables, result, lang), lang)

    resolved = source_bound_manuscript_labels(
        context, raw_labels, language="en", include_unlabeled=include_unlabeled,
    )
    if include_unlabeled:
        for name, var in variables.items():
            description = getattr(var, "description", None)
            if name not in resolved and not _is_row_identity(var) and has_cjk(description):
                resolved[name] = description
    cleaned: dict[str, str] = {}
    for key, val in resolved.items():
        label = " ".join(str(val or "").split())
        # A supplied label identical to its identifier is the author's choice (C30);
        # a case-changed rendering of the identifier is a code, so expand it (C145).
        if label != key and key.casefold() == label.casefold() and key in variables and not _is_row_identity(variables[key]):
            variable = variables[key]
            definition = _dictionary_concept_label(variable.source_concept or key, language="en")
            description = " ".join(str(variable.description or "").split())
            label = definition or description or label
        if not (has_cjk(label) or has_cjk(raw_labels.get(key))):
            if label:
                cleaned[key] = label
            continue
        name, sep, _ = key.partition("=")
        if sep:
            if label and not has_cjk(label):
                cleaned[key] = label
            continue
        var = variables.get(name)
        concept = str(getattr(var, "source_concept", "") or "").strip()
        if var is not None and _is_row_identity(var):
            continue
        english = label if label and not has_cjk(label) else None
        # An event name carries observation semantics. Aliased source concepts
        # may also describe multiple distinct derived columns.
        shared_concept = concept_counts.get(concept, 0) > 1
        registered = _dictionary_concept_label(name, language="en")
        if not registered and concept and not shared_concept:
            registered = _dictionary_concept_label(concept, language="en")
        fallback_key = name if shared_concept else concept
        fallback = _humanized_english_key(fallback_key) if allow_code_fallback else None
        replacement = (
            (english if var is not None and _recorded_term(var) else None)
            or registered
            or (english if shared_concept else None)
            or fallback
            or english
            or (name if allow_code_fallback and not has_cjk(name) else None)
        )
        if replacement:
            cleaned[key] = replacement
    return _registered_group_labels(variables, _recorded_flag_labels(variables, cleaned, lang), lang)


def host_fact_display_labels(context, labels, *, language="en") -> dict[str, str]:
    """Resolve prose labels from registered names or source metadata without guessing codes."""
    names = paper_language_display_labels(
        context, labels, language=language, include_unlabeled=True, allow_code_fallback=False,
    )
    if normalize_paper_language(language) == "en":
        for variable in getattr(context, "variables", ()) or ():
            if getattr(variable, "observation_semantics", None) is None:
                continue
            source = RegisteredEventGroupLabels.from_variable(variable)
            if source is not None and not has_cjk(source.term):
                for code, label in source.levels.items():
                    names.setdefault(f"{variable.name}={code}", label)
    return names


def sealed_source_reader_labels(context: Any, keys: Collection[str]) -> dict[str, str]:
    """English defaults for materialized columns with a source definition."""
    if not keys:
        return {}
    resolved = paper_language_display_labels(context, {}, include_unlabeled=True)
    result: dict[str, str] = {}
    for variable in context.variables:
        key = variable.name
        if key not in keys or _is_row_identity(variable):
            continue
        description = str(variable.description or "").strip()
        concept = str(getattr(variable, "source_concept", "") or "").strip()
        registered = _dictionary_concept_label(key, language="en")
        source_label = _dictionary_concept_label(concept, language="en")
        if not (registered or (description and description.casefold() != key.casefold())
                or source_label):
            continue
        label = resolved.get(key) if _recorded_term(variable) else registered or resolved.get(key)
        if (getattr(variable.role, "value", variable.role) == "time" and source_label
                and label and label.casefold() == source_label.casefold() and key != concept):
            label = _humanized_english_key(key)
        if not label or label.casefold() == key.casefold():
            label = _humanized_english_key(key)
        if label:
            result[key] = " ".join(label.split())
    return result


def paper_display_text_projector(
    context: Any,
    labels: Mapping[str, str] | None,
    *,
    language: Any,
    registered_codes: bool = False,
    protected_lines: Collection[str] = (),
    label_spans: RegisteredLabelSpans | None = None,
) -> Callable[[str], str]:
    """Project unambiguous registered label aliases in reader captions and notes."""
    lang = normalize_paper_language(language)
    supplied = labels or {}
    aliases = [(key, label) for key, label in supplied.items() if has_cjk(label)]
    for var in (getattr(context, "variables", ()) or ()):
        description = getattr(var, "description", None)
        if not _is_row_identity(var) and has_cjk(description) and (lang == "en" or var.name not in supplied):
            aliases.append((var.name, description))
    english_labels = paper_language_display_labels(
        context, {key: supplied.get(key) or label for key, label in aliases},
    )
    candidates: dict[str, set[str | None]] = {}
    for key, label in aliases:
        label = " ".join(label.split())
        english = english_labels.get(key)
        if english == key:
            english = None
        source, target = (label, english) if lang == "en" else (english, label)
        if source and source != target:
            candidates.setdefault(source, set()).add(target)
    replacements = {}
    for source, targets in candidates.items():
        if len(targets) == 1 and None not in targets:
            replacements[source] = next(iter(targets))
    if registered_codes:
        labels = paper_language_display_labels(context, supplied, language=lang, include_unlabeled=True)
        flag_alias_candidates: dict[str, set[str]] = {}
        for var in (getattr(context, "variables", ()) or ()):
            target = labels.get(var.name)
            if not target or not is_derived_flag(var):
                continue
            term = target.removeprefix("Recorded ").removesuffix(" flag")
            for source in (supplied.get(var.name), var.description, term, f"Recorded {term} status", f"{term} flag"):
                if source and source.casefold() != target.casefold():
                    flag_alias_candidates.setdefault(source.casefold(), set()).add(target)
        return _registered_reader_text_projector(
            labels, replacements, language=lang, protected_lines=protected_lines, label_spans=label_spans,
            internal_aliases=_reader_internal_aliases(context, supplied, labels, language=lang),
            flag_aliases={key: next(iter(values)) for key, values in flag_alias_candidates.items() if len(values) == 1},
        )
    if not replacements:
        return lambda text: text
    alternatives = sorted(replacements, key=lambda label: (-len(label), label))
    pattern = re.compile(
        AUDIT_MARKUP_RE.pattern + r"|(?<!\w)(?:" + "|".join(map(re.escape, alternatives)) + r")(?!\w)",
        AUDIT_MARKUP_RE.flags,
    )
    return lambda text: pattern.sub(lambda match: replacements.get(match[0], match[0]), text)


def paper_table_text_projector(context, labels, *, language):
    """Expand exact source concept cells, alongside the ordinary reader labels."""
    lang = normalize_paper_language(language)
    project = paper_display_text_projector(context, labels, language=lang, registered_codes=True)
    concepts = {}
    for variable in getattr(context, "variables", ()):
        concept = getattr(variable, "source_concept", None)
        if concept and not _is_row_identity(variable):
            key = concept.casefold()
            if key not in concepts:
                concepts[key] = _dictionary_concept_label(key, language=lang)

    def project_cell(text: str) -> str:
        projected = project(text)
        return (concepts.get(text.strip().casefold()) or projected) if projected.casefold() == text.casefold() else projected

    return project_cell


def _recorded_term(variable):
    semantics = getattr(variable, "observation_semantics", None)
    definition = getattr(variable, "clinical_definition", None)
    domain = getattr(variable, "observed_domain", None) or {}
    if (getattr(semantics, "kind", None) != "positive_only_event"
            or definition is None or domain.get("is_binary") is not True
            or set(domain.get("levels") or []) != {0, 1}):
        return None
    term = str(definition.definition or "").strip()
    return term if term and not has_cjk(term) else None


def _is_row_identity(variable) -> bool:
    # A row identity is never a reader-facing variable, and the host writes its
    # description for the agent (how to derive the patient cluster), not for a
    # reader.  Its description must not become a display label.
    role = getattr(variable, "role", None)
    return str(getattr(role, "value", role) or "").strip().lower() == "id"


def source_bound_manuscript_labels(context, labels: Mapping[str, str], *, language="en", include_unlabeled=False):
    """Use existing English source metadata when the UI label is Chinese.

    Only typed positive-only binary event records admit the recorded/not-recorded
    projection. Zero must never become clinical absence for an arbitrary code.
    The plan, cohort, source labels and scientific definition remain unchanged.
    Unknown translations retain their supplied label for explicit review.
    """
    result = dict(labels)
    if context is None or not str(language).lower().startswith("en"):
        return result
    variables = {
        variable.name: variable
        for variable in (getattr(context, "variables", None) or ())
        if getattr(variable, "name", None)
    }
    for name, variable in variables.items():
        if not include_unlabeled and name not in result:
            continue
        # A supplied English word can also be the variable name. Only a raw
        # underscore-delimited code is a placeholder for reader-label recovery.
        if name in result and not _INTERNAL_LABEL_SHAPE.search(result[name]) and (
            "_" not in name or result[name].strip().casefold() != name.casefold()
        ):
            continue
        if _is_row_identity(variable):
            continue
        description = _shorten_source_description(variable, getattr(variable, "description", None), "en")
        if not description or description.casefold() == name.casefold() or _INTERNAL_LABEL_SHAPE.search(description):
            description = _dictionary_concept_label(name, language="en") or ""
            concept = str(getattr(variable, "source_concept", "") or "").strip()
            if not description and concept and sum(
                getattr(other, "source_concept", None) == concept for other in variables.values()
            ) == 1:
                description = _dictionary_concept_label(concept, language="en") or ""
        if description and not has_cjk(description) and not _INTERNAL_LABEL_SHAPE.search(description):
            term = _recorded_term(variable)
            if term and _INTERNAL_LABEL_SHAPE.search(term):
                term = description
            result[name] = f"Recorded {term} status" if term else description
    if include_unlabeled:
        # Audit products identify the source concept rather than a particular
        # aggregation. Only the typed event representative can supply this alias.
        for name, variable in variables.items():
            semantics = getattr(variable, "observation_semantics", None)
            concept = getattr(variable, "source_concept", None)
            term = _recorded_term(variable)
            if concept and term and getattr(semantics, "representative_column", None) == name:
                result.setdefault(concept, f"Recorded {term} status")
    for key, label in labels.items():
        if not has_cjk(label):
            continue
        name, separator, level = key.partition("=")
        variable = variables.get(name)
        if variable is None or _is_row_identity(variable):
            continue
        description = _shorten_source_description(variable, getattr(variable, "description", None), "en")
        if not separator:
            if description and not has_cjk(description):
                term = _recorded_term(variable)
                result[key] = f"Recorded {term} status" if term else description
            continue
        semantics = variable.observation_semantics
        definition = variable.clinical_definition
        domain = variable.observed_domain or {}
        if (semantics is None or semantics.kind != "positive_only_event"
                or definition is None or level not in {"0", "1"}
                or domain.get("is_binary") is not True
                or set(domain.get("levels") or []) != {0, 1}):
            continue
        term = str(definition.definition or "").strip()
        if term and not has_cjk(term):
            result[key] = ("No recorded " if level == "0" else "Recorded ") + term
    return result


# A reader name sits inside a host sentence, next to Markdown and authority
# placeholders; these characters could change what that sentence means.
_UNSAFE_READER_NAME_RE = re.compile(r"[{}\[\]<>`\\*_#|]")


def reader_claim_labels(context, labels: Mapping[str, str]) -> dict[str, str]:
    """Reader names for host-rendered scientific claim sentences.

    Claim sentences are English host templates, so their names are the
    English source-bound labels whatever the manuscript language.  A name is
    left out, and the claim keeps the variable key, when it is not English
    text, could break Markdown or a placeholder, or would carry a value that
    the numeric binder must trace.  Every caller that expands claims and every
    caller that checks the expanded Results builds its labels here.

    A claim names its variables inside its sentence, so each name is the
    in-sentence form ("associated with death by 28 days"); the claim
    capitalizes a name that opens it.
    """
    result: dict[str, str] = {}
    # Without the run's variable definitions, claim labels can only come
    # from the supplied text. A matching catalog key does not bind a claim.
    named = labels if context is None else paper_language_display_labels(
        context, labels, language="en", include_unlabeled=True,
    )
    for key, label in named.items():
        name = " ".join(str(label or "").split())
        if (
            not name or name == key or len(name) > 80
            or has_cjk(name)
            or _UNSAFE_READER_NAME_RE.search(name)
            or prose_requires_numeric_provenance(name)
        ):
            continue
        result[str(key)] = in_sentence_label(name)
    return result


RAW_READER_LABEL = "MANUSCRIPT_REGISTERED_LABEL_LEAK"
MISSING_READER_LABEL = "MANUSCRIPT_DISPLAY_LABEL_MISSING"
MISSING_CATEGORY_DEFINITION = "MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING"
CJK_READER_LABEL = "MANUSCRIPT_DISPLAY_LANGUAGE_MISMATCH"
UNREGISTERED_READER_CODE = "MANUSCRIPT_UNREGISTERED_READER_CODE"
ReaderLabelCode = Literal[
    "MANUSCRIPT_REGISTERED_LABEL_LEAK", "MANUSCRIPT_DISPLAY_LABEL_MISSING",
    "MANUSCRIPT_DISPLAY_LANGUAGE_MISMATCH", "MANUSCRIPT_UNREGISTERED_READER_CODE",
    "MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING",
]

_UNNAMED_DISPLAY = {"en": "unnamed study label", "zh": "未命名的研究标签"}
_INTERNAL_LABEL_SHAPE = re.compile(
    r"\A(?i:[a-z][a-z0-9]*(?:_[a-z0-9]+)+)\Z|\s[a-z]{2,}\d+\Z",
)
_VALIDATION_STATUS_NAMES = {
    "automated_golden": "passed automated reference checks",
    "automated_spec_runtime_and_resolver_golden": "passed automated specification, runtime and resolver checks",
    "experimental": "experimental",
    "independent_clinical_review_pending": "awaiting independent clinical review",
}
_DATABASE_CONFORMANCE_NAMES = {
    "not_assessed": "not assessed",
    "mapping_only": "source mapping only",
    "algorithm_golden": "passed algorithm reference checks",
}


def _validation_status_name(status):
    parts = str(status or "").split("; ")
    if all(part in _VALIDATION_STATUS_NAMES for part in parts):
        return " and ".join(_VALIDATION_STATUS_NAMES[part] for part in parts)
    return None


def project_internal_display_label(value: str, display: str | None, *, language="en") -> str:
    """Project a registered label slot, without interpreting prose or measurements."""
    label = str(display or value).strip()
    if _INTERNAL_LABEL_SHAPE.search(label):
        language = normalize_paper_language(language)
        return _dictionary_concept_label(label, language=language) or _UNNAMED_DISPLAY[language].capitalize()
    return label


def _reader_internal_aliases(context, supplied, resolved, *, language) -> dict[str, str | None]:
    """Collect shaped aliases only from registered concept and status coordinates."""
    targets: dict[str, set[str | None]] = {}

    def add(value, label, *, status=False):
        if not isinstance(value, str):
            return
        value = " ".join(value.split())
        if not value or not (_INTERNAL_LABEL_SHAPE.search(value) or (status and " " in value)):
            return
        key = value.casefold()
        target = label if (label and label.casefold() != key and not _INTERNAL_LABEL_SHAPE.search(label)
                           and not _UNSAFE_READER_NAME_RE.search(label)) else None
        targets.setdefault(key, set()).add(target)
        if status:
            targets.setdefault(key.replace("_", " "), set()).add(target)

    for key, value in supplied.items():
        # The slot owner has already resolved the scope when this is a level label.
        add(value, resolved.get(key))
    concepts = set()
    for var in getattr(context, "variables", ()) or ():
        if _is_row_identity(var):
            continue
        label = resolved.get(var.name)
        definition = getattr(var, "clinical_definition", None)
        concept = getattr(var, "source_concept", None)
        # A column without a concept, definition, or display name still uses
        # the existing unregistered-reader-code audit.
        if concept or definition or (label and label.casefold() != var.name.casefold()):
            if var.name != concept:
                add(var.name, label)
        if concept:
            concepts.add(concept)
        for alias in (getattr(var, "description", None), getattr(definition, "definition", None)):
            add(alias, label)
        add(getattr(definition, "version", None), label)
        validation = getattr(definition, "validation_status", None)
        add(validation, resolved.get(validation) or _validation_status_name(validation)
            or _UNNAMED_DISPLAY[language].capitalize(), status=True)
        for status in (getattr(definition, "database_conformance", None) or {}).values():
            add(status, resolved.get(status) or _DATABASE_CONFORMANCE_NAMES.get(status), status=True)
    for concept in concepts:
        add(concept, resolved.get(concept)
            or registered_concept_short_label(concept, language=language, source_bound=True))
    return {key: next(iter(labels)) if len(labels) == 1 else None for key, labels in targets.items()}


@dataclass(frozen=True)
class ReaderLabelFinding:
    """An unresolved category coordinate or a leak of a registered reader name."""

    surface: str
    key: str
    code: ReaderLabelCode
    section: str | None = field(default=None, compare=False)
    excerpt: str = field(default="", compare=False)
    sentence_index: int | None = field(default=None, compare=False)

    @property
    def blocking(self) -> bool:
        return self.code not in {MISSING_READER_LABEL, MISSING_CATEGORY_DEFINITION}


@dataclass(frozen=True)
class ReaderFigureText:
    text: str
    group_variable: str | None = None
    is_level: bool = False
    is_variable_axis: bool = False


_READER_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
_READER_HEADER_COUNT = re.compile(r"\s*\(n\s*=\s*[\d,]+\)\s*$", re.I)
_READER_LINK_MARKUP = re.compile(r"(?<=\])\([^\n)]*\)|\[(?:@|\^)[^\]\n]+\]")
_READER_GROUP = re.compile(r"(?:groups?|categor(?:y|ies)|levels?|strata|stratum|组别|分组)", re.I)


def _reader_token_pattern(value: str) -> str:
    return r"(?<![\w])" + re.escape(value) + r"(?![\w])"


def _reader_coordinate_pattern(value: str) -> str:
    coordinate = _GROUP_EXPRESSION.fullmatch(value)
    if coordinate is None:
        return _reader_token_pattern(value)
    scope, operator, level = (re.escape(coordinate[field].strip()) for field in ("scope", "operator", "value"))
    return rf"(?<!\w){scope}[ \t]*{operator}[ \t]*{level}(?![\w]|\.\d)"


def _reader_level_code(value: Any) -> str:
    text = str(value).strip().casefold()
    if text in {"true", "false"}:
        return "1" if text == "true" else "0"
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", text):
        return str(int(text.partition(".")[0]))
    return text


def _registered_reader_text_projector(
    labels: Mapping[str, str], aliases: Mapping[str, str], *, language: PaperLanguage,
    protected_lines: Collection[str], label_spans: RegisteredLabelSpans | None,
    internal_aliases: Mapping[str, str | None],
    flag_aliases: Mapping[str, str],
) -> Callable[[str], str]:
    """Resolve names in prose while preserving numeric values and audit syntax."""
    from ..planning.method_vocabulary import VARIANCE_ESTIMATOR_DISPLAY_NAMES
    from .manuscript_surface import READER_INTERNAL_TERMS, omit_existing_label_qualifier

    names = {**VARIANCE_ESTIMATOR_DISPLAY_NAMES, **labels}
    sources: dict[str, set[str]] = {}
    for key, label in {**names, **aliases, **flag_aliases}.items():
        scope, sep, level = key.partition("=")
        if (coordinate := _GROUP_EXPRESSION.fullmatch(key.casefold())) and label.casefold() != key.casefold():
            normalized = "".join(coordinate[field].strip() for field in ("scope", "operator", "value"))
            sources.setdefault(normalized, set()).add(label)
        source = level if sep else scope
        if not source or source.casefold() == label.casefold():
            continue
        if sep and (re.search(r"\d", source) or source.casefold() in {"true", "false", "no", "yes", "none", "unknown", "other", "missing"}):
            continue
        sources.setdefault(source.casefold(), set()).add(label)
    replacements = {
        key: next(iter(values)) for key, values in sources.items() if len(values) == 1
        and not _UNSAFE_READER_NAME_RE.search(next(iter(values)))
        and (_GROUP_EXPRESSION.fullmatch(key) or not prose_requires_numeric_provenance(key))
        and (label_spans is not None or _GROUP_EXPRESSION.fullmatch(key)
             or not prose_requires_numeric_provenance(next(iter(values))))
        and (language != "en" or not has_cjk(next(iter(values))))
    }
    safe = {label.casefold() for key, label in names.items() if label and key.casefold() != label.casefold()}
    safe.difference_update(internal_aliases)
    for label in safe:
        replacements.pop(label, None)
    terms = sorted(safe | replacements.keys() | internal_aliases.keys(), key=lambda term: (-len(term), term))
    internal = tuple((re.compile(rf"\b{pattern}\b", re.I), label) for pattern, label in READER_INTERNAL_TERMS)
    protected = "|".join(sorted({re.escape(line) for line in protected_lines if line}))
    overlaps = sorted({prefix[3:] + " " + label for label in safe
                       if (prefix := label.partition(" ")[0]).startswith("in-")
                       and prefix[3:].isalpha() and " " in label})
    pattern = re.compile(
        (rf"(?P<protected>^(?-i:{protected})$)|" if protected else "")
        # Match the complete definition before AUDIT_MARKUP_RE can consume its marker alone.
        + r"^\[\^[^\n]+|" + AUDIT_MARKUP_RE.pattern
        + r"|\{claim:[^}\n]+\}|\[(?:@|\^)[^\]\n]+\]|\[[^\]\n]+\]\([^\n)]*\)"
        + ("|(?P<overlap>" + "|".join(map(_reader_token_pattern, overlaps)) + ")" if overlaps else "")
        + ("|" + "|".join(map(_reader_coordinate_pattern, terms)) if terms else "")
        + "|" + "|".join(regex.pattern for regex, _ in internal),
        AUDIT_MARKUP_RE.flags | re.M | re.I,
    )

    def replace(match: re.Match[str]) -> str:
        token = match[0]
        if match.lastgroup == "protected":
            return token
        if match.lastgroup == "overlap":
            return token.partition(" ")[2]
        key = token.casefold()
        if coordinate := _GROUP_EXPRESSION.fullmatch(key):
            key = "".join(coordinate[field].strip() for field in ("scope", "operator", "value"))
        registered = replacements.get(key)
        if key in internal_aliases:
            registered = internal_aliases[key]
            if language == "en" and has_cjk(registered):
                registered = None
        label = registered or next(
            (label for regex, label in internal if regex.fullmatch(token)), None,
        )
        before = match.string[:match.start()].rstrip(" \t*_`\"“(")
        if label is None:
            label = token
        rendered = label if not before or before[-1] in ".!?:\n-|" else in_sentence_label(label)
        if label == token:
            rendered = token
        if (re.search(r"\b(?:completeness|availability) of(?: the)?$", before[-25:], re.I)
                and re.fullmatch(r"Recorded .+ flag", rendered, re.I)
                and not re.match(r"\s+status\b", match.string[match.end():], re.I)):
            rendered += " status"
        if registered:
            rendered = omit_existing_label_qualifier(rendered, match.string[:match.start()])
        return label_spans.mark(rendered) if registered and label_spans is not None else rendered

    def project(text: str) -> str:
        # A clinical term can independently name a condition elsewhere in full
        # manuscript prose. Qualify display-name aliases in Methods and exhibits.
        headings = list(re.finditer(r"(?m)^##[ \t]+([^\n]+)", text)) if flag_aliases else []
        if not headings:
            return pattern.sub(replace, text)
        method_spans = [(heading.end(), headings[index + 1].start() if index + 1 < len(headings) else len(text))
                        for index, heading in enumerate(headings) if heading[1].strip() in {"Methods", "方法"}]
        method_spans.extend(match.span() for match in re.finditer(r"(?mi)^\*\*(?:Methods[:：]|方法[:：])\*\*[^\n]*", text))
        return pattern.sub(lambda match: match[0] if (
            match[0].casefold() in flag_aliases and not any(start <= match.start() < end for start, end in method_spans)
        ) else replace(match), text)

    return project


def audit_reader_display_labels(
    manuscript: str,
    labels: Mapping[str, str],
    *,
    context: Any = None,
    group_scopes: Sequence[str] = (),
    tables: Sequence[Any] = (),
    figure_captions: Sequence[str] = (),
    figure_labels: Sequence[str | ReaderFigureText] = (),
    language: str | None = None,
) -> tuple[ReaderLabelFinding, ...]:
    """Audit reader text and typed display slots without interpreting outcome numbers as levels."""
    from ..planning.method_vocabulary import VARIANCE_ESTIMATOR_DISPLAY_NAMES
    from .manuscript_surface import (
        READER_INTERNAL_TERMS_RE, strip_audit_and_provenance_for_reader, strip_hash_notes,
        without_executed_model_disclosure,
    )

    findings: dict[tuple, ReaderLabelFinding] = {}
    english = language is not None and normalize_paper_language(language) == "en"
    names = {**VARIANCE_ESTIMATOR_DISPLAY_NAMES, **labels}
    internal_aliases = _reader_internal_aliases(context, labels, labels, language=normalize_paper_language(language))
    missing_aliases = {label for label, target in internal_aliases.items() if not target}
    threshold_patterns = tuple(
        (key, re.compile(_reader_coordinate_pattern(key), re.I))
        for key, label in names.items()
        if label != key and (match := _GROUP_EXPRESSION.fullmatch(key)) and match["operator"] != "="
    )
    missing_pattern = re.compile("|".join(map(_reader_token_pattern, sorted(
        missing_aliases | set(_UNNAMED_DISPLAY.values()), key=lambda value: (-len(value), value),
    ))), re.I)
    levels: dict[str, dict[str, tuple[str, str]]] = {}
    keys: dict[str, str] = {}
    unlabeled_variables: dict[str, str] = {}
    for key, label in names.items():
        scope, sep, level = key.partition("=")
        if sep:
            levels.setdefault(scope, {})[_reader_level_code(level)] = (key, label)
        elif label and key.casefold() != label.casefold():
            keys[key.casefold()] = key
    for variable in getattr(context, "variables", ()) or ():
        scope = variable.name
        if "_" in scope and not _is_row_identity(variable):
            label = names.get(scope)
            if not label or label.casefold() == scope.casefold():
                unlabeled_variables[scope.casefold()] = scope
        domain = getattr(variable, "observed_domain", None) or {}
        for level in domain.get("levels") or ():
            levels.setdefault(scope, {}).setdefault(_reader_level_code(level), (f"{scope}={level}", ""))

    group_scopes = tuple(dict.fromkeys(scope for scope in group_scopes if scope in levels))
    default_scope = group_scopes[0] if len(group_scopes) == 1 else None
    # Text levels that are ambiguous across variables require a scoped mention.
    bare: dict[str, list[str]] = {}
    for scope, scoped in levels.items():
        for level, (key, label) in scoped.items():
            spelling = key.partition("=")[2]
            if (label or "_" in spelling) and not _READER_NUMBER.fullmatch(level) and spelling.casefold() != label.casefold():
                bare.setdefault(spelling.casefold(), []).append(scope)
    words = sorted(set(keys) | set(bare) | set(unlabeled_variables), key=lambda word: (-len(word), word))
    raw_tokens = re.compile("|".join(map(_reader_token_pattern, words)), re.I) if words else None
    display_names = sorted({
        value for key, value in names.items() if value and value.casefold() != key.casefold()
    }, key=lambda label: (-len(label), label))
    safe_names = re.compile("|".join(map(_reader_token_pattern, display_names)), re.I) if display_names else None

    def note(surface, key, code, section, excerpt, sentence_index):
        findings[surface, key, code, section, sentence_index, excerpt] = ReaderLabelFinding(
            surface, key, code, section, excerpt, sentence_index,
        )

    def check_level(emit, scope: str, token: str) -> None:
        entry = levels.get(scope, {}).get(_reader_level_code(token))
        if entry is None:
            return
        key, label = entry
        if not label:
            emit(key, UNREGISTERED_READER_CODE if "_" in token else MISSING_READER_LABEL)
        elif label.casefold() != token.strip().casefold():
            emit(key, RAW_READER_LABEL)

    # Contextual numeric coordinates can be named in prose and in captions.
    # Requiring the group word or variable name keeps measured values, counts,
    # table/figure numbers and confidence limits out of the level audit.
    coordinate_patterns = {}
    for scope, scoped in levels.items():
        tokens = []
        for level in scoped:
            if _READER_NUMBER.fullmatch(level):
                suffix = r"(?:\.0+)?" if "." not in level else ""
                tokens.append(re.escape(level) + suffix)
        tokens.extend(re.escape(value) for value in ("true", "false") if {"1", "0"} <= scoped.keys())
        tokens.extend(re.escape(level) for level in scoped if not _READER_NUMBER.fullmatch(level))
        if not tokens:
            continue
        aliases = [re.escape(scope)]
        if "_" in scope:
            aliases.append(re.escape(scope.replace("_", " ")))
        if names.get(scope) and names[scope].casefold() != scope.casefold():
            aliases.append(re.escape(names[scope]))
        if scope == default_scope:
            aliases.append(_READER_GROUP.pattern)
        token = r'["\']?(' + "|".join(sorted(set(tokens), key=lambda item: (-len(item), item))) + r')["\']?(?![\w]|\.\d)'
        coordinate_patterns[scope] = re.compile(
            r"(?<!\w)(?:" + "|".join(aliases) + r")"
            r"(?:\s*(?:=|:|：)\s*|\s+(?:(?:group|level|category)\s+)?)" + token
            + r"(?:\s+(?:versus|vs\.?|(?:was\s+)?compared\s+(?:with|to))\s+" + token + r")?",
            re.I,
        )

    def visit(surface: str, value: str, scope: str | None = None, *, exact_level: bool = False,
              registered_labels: re.Pattern[str] | None = None, section=None, excerpt=None, sentence_index=None) -> None:
        text = _READER_LINK_MARKUP.sub("", str(value or "")).strip()
        if not text:
            return

        def emit(key, code):
            note(surface, key, code, section or surface, excerpt or value.strip(), sentence_index)

        for missing in missing_pattern.finditer(text):
            key = missing[0].casefold()
            emit(key, UNREGISTERED_READER_CODE if key in missing_aliases else MISSING_READER_LABEL)
        if surface == "prose" and (rule := _UNIT_RULE_LINE.match(text)):
            emit(rule["rule"], UNREGISTERED_READER_CODE)
        for key, pattern in threshold_patterns:
            if pattern.search(text):
                emit(key, RAW_READER_LABEL)
        for match in READER_INTERNAL_TERMS_RE.finditer(text):
            emit(match.group(0).casefold(), RAW_READER_LABEL)
        if english and surface != "prose" and has_cjk(text):
            emit("", CJK_READER_LABEL)
        if registered_labels:
            text = registered_labels.sub(" ", text).strip()
        if exact_level and scope:
            exact = _READER_HEADER_COUNT.sub("", text)
            if exact.casefold() not in {label.casefold() for _, label in levels.get(scope, {}).values()}:
                exact = re.sub(r"^(?:group|level|category|分组)\s+", "", exact, flags=re.I)
                check_level(emit, scope, exact)
        for group, pattern in coordinate_patterns.items():
            for coordinate in pattern.finditer(text):
                if coordinate.group().casefold() in {label.casefold() for _, label in levels[group].values()}:
                    continue
                for token in coordinate.groups():
                    if token is not None:
                        check_level(emit, group, token)
        scan = safe_names.sub(" ", text) if safe_names else text
        if raw_tokens:
            for token in raw_tokens.finditer(scan):
                raw = token[0].casefold()
                if raw in keys:
                    emit(keys[raw], RAW_READER_LABEL)
                if raw in unlabeled_variables:
                    emit(unlabeled_variables[raw], UNREGISTERED_READER_CODE)
                choices = bare.get(raw, [])
                if scope in choices:
                    check_level(emit, scope, token[0])
                elif len(choices) == 1 and raw not in {"no", "yes", "none", "unknown", "other", "missing"}:
                    check_level(emit, choices[0], token[0])

    reader, _ = strip_audit_and_provenance_for_reader(
        without_executed_model_disclosure(manuscript), preserve_numeric_markers=True,
    )
    # The software subsection explicitly identifies extraction catalog entries.
    # That named identifier slot has meaning only when the context declares it.
    concept_ids = {getattr(variable, "source_concept", None) for variable in getattr(context, "variables", ())}
    software = re.search(r"(?ms)^### Software and reproducibility[ \t]*\r?\n(.*?)(?=^#{2,3}[ \t]|\Z)", reader)
    coordinate = 0
    for span in sentence_spans(reader, include_structural=True, inline_sections=True):
        excerpt = reader[span.start:span.end]
        text = " ".join(excerpt.splitlines())
        if software and software.start(1) <= span.start < software.end(1):
            text = re.sub(
                r"^The registered extraction concept identifier “(?P<code>[A-Za-z][A-Za-z0-9_-]*)”(?= denotes )",
                lambda match: "The registered extraction concept" if match["code"] in concept_ids else match[0],
                text,
            )
        if not span.structural:
            coordinate += 1
        visit("prose", text, section=span.section, excerpt=excerpt,
              sentence_index=None if span.structural else coordinate)
    for table in tables:
        scope = getattr(table, "group_variable", None) or default_scope
        local_labels = sorted(getattr(table, "registered_display_labels", ()), key=lambda label: (-len(label), label))
        registered = re.compile("|".join(map(_reader_token_pattern, local_labels)), re.I) if local_labels else None
        visit("table caption", table.caption, scope, registered_labels=registered)
        for header in table.columns:
            visit("table header", header, scope, exact_level=True, registered_labels=registered)
        for row in table.rows:
            for cell in row:
                visit("table cell", cell, registered_labels=registered)
        notes, _ = strip_hash_notes(table.notes)
        for note_text in notes:
            visit("table note", note_text, scope, registered_labels=registered)
        for variable, level in getattr(table, "unlabeled_levels", ()):
            entry = levels.get(variable, {}).get(_reader_level_code(level))
            if entry is None or not entry[1]:
                note("table category", f"{variable}={level}", MISSING_READER_LABEL, "table category", table.caption, None)
    for caption in figure_captions:
        visit("figure caption", caption, default_scope)
    # A data-quality row label can name a separate timestamp whose source
    # name contains the outcome code. Match the whole typed variable name,
    # allowing the renderer's missingness-note marker.
    time_names = {
        _humanized_english_key(variable.name)
        for variable in getattr(context, "variables", ()) or ()
        if getattr(variable.role, "value", variable.role) == "time"
        and getattr(variable, "source_concept", None) and re.fullmatch(r"[a-z]+(?:_[a-z]+)+", variable.name, re.I)
    } if english else set()
    time_names.discard("")
    timestamp_tick = re.compile(
        r"^(?:" + "|".join(map(re.escape, sorted(time_names))) + r")(?:\s+†)?$", re.I,
    ) if time_names else None
    for label in figure_labels:
        if isinstance(label, ReaderFigureText):
            visit("figure label", label.text, label.group_variable, exact_level=label.is_level,
                  registered_labels=timestamp_tick if label.is_variable_axis else None)
        else:
            visit("figure label", label, default_scope, exact_level=True)
    return tuple(findings.values())


_UNIT_RULE_LINE = re.compile(
    r'^The registered unit rule for [^\n]+? was “(?P<rule>[a-z][a-z0-9]*(?:_[a-z0-9]+)+)”', re.M,
)
_UNIT_RULE_NAMES = {
    "stay_level_unique_value": "a single distinct value per stay",
    "whole_stay_any_truthy": "any positive observation during the stay",
    "first_truthy_event_time": "time of the first positive observation",
    "window_nonnull_count": "count of nonmissing observations in the window",
    "window_measurement_status": "whether any nonmissing observation was recorded in the window",
    "window_first_time": "time of the first observation in the window",
    "window_last_time": "time of the last observation in the window",
    "hospital_followup_event_status": "whether the event was recorded during hospital follow-up",
    "hospital_followup_event_time": "elapsed time from ICU admission to the hospital event",
    "hospital_followup_observation_duration": "elapsed hospital observation time after ICU admission",
}
_WINDOW_RULE = re.compile(r"window_(?P<kind>presence|numeric)_(?P<operation>max|min|mean|first|last|sum)")
_AGGREGATION_NAMES = {"max": "maximum", "min": "minimum", "mean": "mean", "first": "first", "last": "last", "sum": "sum"}


def registered_unit_rule_label(rule: str) -> str:
    """Project the registered materialization rule from a source Methods slot."""
    from ..contracts.host_derivations import host_derived_transform

    if rule in _UNIT_RULE_NAMES:
        return _UNIT_RULE_NAMES[rule]
    if match := _WINDOW_RULE.fullmatch(rule):
        if match["kind"] == "presence" and match["operation"] == "max":
            return "any positive observation in the window"
        value = "recorded indicator" if match["kind"] == "presence" else "recorded value"
        return f'{_AGGREGATION_NAMES[match["operation"]]} {value} in the window'
    if host_derived_transform(rule):
        return rule.replace("_", " ")
    return rule


_ESTIMAND_LEVELS = re.compile(
    r"\(levels? (?P<levels>[^();\n]+); reference (?P<reference>[^,();\n]+), "
    r"primary contrast (?P<contrast>[^();\n]+)\)"
)


def registered_estimand_group_labels(text: str, scope: str, labels: Mapping[str, str]) -> str:
    """Expand the signed categorical estimand's level codes as one complete rule."""
    def replace(match: re.Match[str]) -> str:
        def label(value):
            value = value.strip()
            return labels.get(f"{scope}={value}") or labels.get(f"{scope}={_reader_level_code(value)}")

        levels = [label(value) for value in match["levels"].split(",")]
        reference, contrast = label(match["reference"]), label(match["contrast"])
        if not (all(levels) and reference and contrast):
            return match[0]
        return f"(groups {', '.join(levels)}; reference {reference}, primary contrast {contrast})"

    return _ESTIMAND_LEVELS.sub(replace, text)


def replace_registered_reader_codes(
    text: str, findings: Sequence[ReaderLabelFinding], labels: Mapping[str, str], *, language: str,
) -> str:
    """Replace audited prose terms using their exact registered display coordinate."""
    from ..planning.method_vocabulary import VARIANCE_ESTIMATOR_DISPLAY_NAMES

    names = {**VARIANCE_ESTIMATOR_DISPLAY_NAMES, **labels}
    level_names: dict[str, set[str]] = {}
    for name, label in names.items():
        scope, separator, level = name.partition("=")
        if separator:
            level_names.setdefault(level.casefold(), set()).add(label)
    edits = {}
    estimand_scopes = set()
    unit_rules = set()
    for finding in sorted(findings, key=lambda item: "=" not in item.key):
        if finding.surface == "prose" and finding.code == UNREGISTERED_READER_CODE:
            if _UNIT_RULE_LINE.match(finding.excerpt):
                unit_rules.add(finding.key)
        if finding.surface == "prose" and finding.code == RAW_READER_LABEL and "=" in finding.key:
            if "The prespecified estimand was" in finding.excerpt:
                estimand_scopes.add(finding.key.partition("=")[0])
        if finding.surface != "prose" or finding.code != RAW_READER_LABEL:
            continue
        label = names.get(finding.key)
        if not label or _UNSAFE_READER_NAME_RE.search(label) or prose_requires_numeric_provenance(label):
            continue
        scope, separator, level = finding.key.partition("=")
        if language == "en" and has_cjk(label):
            continue
        if not separator:
            pattern = _reader_token_pattern(scope)
        elif not _READER_NUMBER.fullmatch(level) and len(level_names[level.casefold()]) == 1:
            pattern = _reader_token_pattern(level)
        else:
            # Numeric and ambiguous levels need their registered scope.
            scopes = {scope, scope.replace("_", " "), names.get(scope, scope)}
            pattern = (
                r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(scopes))) + r")"
                r"(?:\s*[=:：]\s*|\s+(?:(?:group|level|category)\s+)?)"
                + re.escape(level) + r"(?![\w]|\.\d)"
            )
        edits[pattern] = label
    if len(estimand_scopes) == 1:
        scope = next(iter(estimand_scopes))
        def edit_estimand(match):
            return registered_estimand_group_labels(match[0], scope, names)
        text = re.sub(r"The prespecified estimand was [^\n]+", edit_estimand, text)
    if unit_rules:
        def edit_unit_rule(match):
            rule = match["rule"]
            if rule not in unit_rules:
                return match[0]
            return match[0].replace(f"“{rule}”", f"“{registered_unit_rule_label(rule)}”")
        text = _UNIT_RULE_LINE.sub(edit_unit_rule, text)
    if not edits:
        return text
    pattern = re.compile(
        r"(?P<markup>\{[^{}\n]+\}|\[[^\]\n]+\](?:\([^\n)]*\))?)|"
        + "|".join(f"(?P<term{index}>{term})" for index, term in enumerate(edits)),
        re.I,
    )
    replacements = tuple(edits.values())
    return pattern.sub(
        lambda match: match[0] if match.lastgroup == "markup" else replacements[int(match.lastgroup[4:])],
        text,
    )


DEFINITION_NOT_FROM_DICTIONARY = "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY"
DEFINITION_ABSENT_FROM_DICTIONARY = "MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY"
RESEARCHER_DEFINITION_PLACEHOLDER_PREFIX = (
    "[Researcher to complete: supply the verified clinical definition for "
)

DefinitionFindingKind = Literal[
    "paraphrase",
    "contradiction",
    "absent_from_dictionary",
    "positive_only_diagnosis",
]


@dataclass(frozen=True)
class DefinitionThreshold:
    """One normalized quantitative threshold from a definition or prose sentence."""

    operator: str | None
    value: float
    unit: str | None = None


@dataclass(frozen=True)
class DefinitionWindow:
    """One normalized time-window duration in canonical hours."""

    hours: float


@dataclass(frozen=True)
class DefinitionConstructs:
    """Structured thresholds and windows extracted from a definition or sentence."""

    thresholds: tuple[DefinitionThreshold, ...] = ()
    windows: tuple[DefinitionWindow, ...] = ()


@dataclass(frozen=True)
class RecordedConceptDefinition:
    """Sealed dictionary/plan definition view for one concept in a ResearchContext."""

    variable_name: str
    reader_label: str
    aliases: tuple[str, ...]
    role: str | None
    definition_text: str | None
    source_kind: Literal["clinical_definition", "description", "grouping", "plan", "absent"]
    positive_only_event: bool = False
    clinical_definition_name: str | None = None
    unit: str | None = None
    analysis_window: str | None = None
    constructs: DefinitionConstructs = field(default_factory=DefinitionConstructs)
    method_fact_scaffold: str | None = None


@dataclass(frozen=True)
class DefinitionAuditFinding:
    """One audited definitional-prose finding against the variable dictionary."""

    kind: DefinitionFindingKind
    section: str
    concept_name: str
    reader_label: str
    offending_sentence: str
    recorded_definition: str | None
    required_sentence: str | None
    code: str
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)


def researcher_definition_placeholder(reader_label: str) -> str:
    """Build a visible, number-free, STRICT-safe placeholder for a researcher-to-complete definition."""

    cleaned = re.sub(r"[\d%_{}\[\]<>`\\*#|]+", " ", str(reader_label or "").replace("_", " "))
    cleaned = " ".join(cleaned.split()).strip(" .,:;")
    if not cleaned:
        cleaned = "the study concept"
    return f"{RESEARCHER_DEFINITION_PLACEHOLDER_PREFIX}{cleaned} from the variable dictionary.]"


_SECTION_SCAN_RE = re.compile(
    r"(?ms)^##[ \t]+(Abstract|Introduction|Methods|Discussion)\s*\n(.*?)(?=^##[ \t]+|\Z)"
)
_INLINE_EVIDENCE_OR_MARKUP_RE = re.compile(
    r"<!--.*?-->"
    r"|\{evidence:[^{}\n]+\}"
    r"|\{claim:[^{}\n]+\}"
    r"|\[[^\]\n]*\]\(evidence/[^)\s]+(?:\s+\"[^\"\n]*\")?\)"
    r"|\[\^claim_\d+\]"
    r"|\[@[^\]\n]+\]",
    re.S,
)
_LEADING_BOLD_LABEL_RE = re.compile(r"^\s*\*\*[^*\n]+:\*\*\s*")
_POSITIVE_ONLY_DIAGNOSIS_RE = re.compile(
    r"diagnosis status|anchored to (?:that|the) clinical definition",
    re.I,
)
_OPERATIONAL_QUALIFIER_RE = re.compile(
    r"\brecorded\b|\boperational(?:ized|ization)?\b|\bproxy\b|not (?:a |an )?(?:independent|confirmed)",
    re.I,
)
_HOST_DEFINITION_MARKER_RE = re.compile(
    r"(?:^Recorded\s+[^:\n]{1,100}\s+for\s+the\s+(?:selected exposure|primary outcome|grouped exposure)\s*:)"
    r"|(?:^Executed\s+(?:time design|class model|survival design|target trial design|data preparation)\s*:)"
    r"|recorded dictionary definition"
    r"|source-recorded operational criteria rather than an independent clinical diagnosis"
    r"|operational status from source records rather than confirmed clinical diagnosis"
    r"|\[Researcher to complete:\s+supply the verified clinical definition for\b",
    re.I,
)
_LITERATURE_ONLY_RE = re.compile(
    r"^(?:Prior|Previous|Published|Earlier|Existing)\s+(?:studies|work|research|guidelines?|reports?|criteria)\b",
    re.I,
)
_CURRENT_STUDY_MARKER_RE = re.compile(
    r"\b(?:we|our|this study|present study|in this cohort|in this analysis|here)\b",
    re.I,
)
_DEFINITIONAL_VERB_RE = re.compile(
    r"\b(?:"
    r"(?:was|were|is|are)\s+(?:defined|operationalized|classified|categorized|"
    r"dichotomized|stratified|ascertained|identified|specified)\s+(?:as|by|at|using|with|into)\b"
    r"|(?:we|this study|the study)\s+(?:defined|operationalized|classified|"
    r"categorized|dichotomized|stratified|ascertained)\b"
    r"|defined\s+(?:as|by)\b"
    r"|operationalized\s+(?:as|by)\b"
    r"|(?:cut[- ]?off|cut\s+point|threshold|boundary|criteria|criterion|definition)\s*"
    r"(?:of|for|was|were|is|are|at|=|:)\b"
    r"|(?:was|were|is|are)\s+(?:represented|determined|diagnosed)\s+as\b"
    r")",
    re.I,
)
_STATISTIC_PROSE_RE = re.compile(
    r"\b(?:[ac]?(?:OR|HR|RR)|CI|SD|IQR|AUROC|AUPRC)\b"
    r"|\b(?i:odds ratio|hazard ratio|risk ratio|relative risk|confidence interval|"
    r"mean|median|standard deviation|interquartile range|p[\s-]*value|prevalence|"
    r"incidence|mortality\s+was|rate\s+was|proportion\s+was)\b"
    r"|\b(?i:[pn])\s*[<>=≤≥:]"
    r"|\d+(?:\.\d+)?\s*%",
)

_UNIT_ALIASES: Mapping[str, str] = {
    "point": "points",
    "points": "points",
    "pt": "points",
    "pts": "points",
    "hour": "hours",
    "hours": "hours",
    "hr": "hours",
    "hrs": "hours",
    "h": "hours",
    "day": "days",
    "days": "days",
    "d": "days",
    "week": "weeks",
    "weeks": "weeks",
    "wk": "weeks",
    "wks": "weeks",
    "month": "months",
    "months": "months",
    "mo": "months",
    "mos": "months",
    "year": "years",
    "years": "years",
    "yr": "years",
    "yrs": "years",
    "y": "years",
    "minute": "minutes",
    "minutes": "minutes",
    "min": "minutes",
    "mins": "minutes",
    "mg/dl": "mg/dl",
    "mmol/l": "mmol/l",
    "umol/l": "umol/l",
    "mmhg": "mmhg",
    "kpa": "kpa",
    "g/dl": "g/dl",
    "g/l": "g/l",
    "u/l": "u/l",
    "iu/l": "iu/l",
    "meq/l": "meq/l",
    "cells/ul": "cells/ul",
    "ml/kg/h": "ml/kg/h",
    "ml/kg/hr": "ml/kg/h",
    "ng/ml": "ng/ml",
    "pg/ml": "pg/ml",
    "ug/l": "ug/l",
    "ug/dl": "ug/dl",
    "bpm": "bpm",
    "kg": "kg",
    "%": "%",
}
_UNIT_TOKEN_PATTERN = (
    r"(?:ml/kg/hrs?|ml/kg/h|cells/[µμu]l|mg/dL|mmol/L|[µμu]mol/L|mmHg|kPa|g/dL|g/L|"
    r"IU/L|U/L|mEq/L|ng/mL|pg/mL|[µμu]g/L|[µμu]g/dL|points?|pts?|years?|yrs?|"
    r"months?|mos?|weeks?|wks?|days?|hours?|hrs?|minutes?|mins?|bpm|kg|%)"
)
_WINDOW_RANGE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:to|[-–—])\s*(\d+(?:\.\d+)?)\s*"
    r"(minutes?|mins?|hours?|hrs?|h|days?|d|weeks?|wks?)\b",
    re.I,
)
_WINDOW_PREP_RE = re.compile(
    r"\b(?:within|in|during|over|across|for)\s+(?:the\s+)?"
    r"(?:(?:first|initial|prior|preceding|past|rolling)\s+)?"
    r"(\d+(?:\.\d+)?)\s*-?\s*(minutes?|mins?|hours?|hrs?|h|days?|d|weeks?|wks?)\b",
    re.I,
)
_WINDOW_ADJECTIVE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*-\s*(minute|min|hour|hr|h|day|d|week|wk)\s+"
    r"(?:window|period|interval|observation|horizon)\b",
    re.I,
)
_WINDOW_WORD_RE = re.compile(
    r"\b(?:within|in|during)\s+(?:the\s+)?first\s+"
    r"(?:(?P<one_day>(?:one\s+)?day)|(?P<two_days>(?:two|2)\s+days)|"
    r"(?P<three_days>(?:three|3)\s+days)|(?P<one_week>(?:one\s+)?week))\b",
    re.I,
)
_ANALYSIS_WINDOW_RE = re.compile(
    r"\[(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\](h|d|m)\b",
    re.I,
)
_PREFIX_THRESHOLD_RE = re.compile(
    r"(?:(?P<ge>>=|≥|\bat\s+least\b|\bno\s+less\s+than\b|\bgreater\s+than\s+or\s+equal\s+to\b|\bat\s+or\s+above\b)"
    r"|(?P<le><=|≤|\bat\s+most\b|\bno\s+more\s+than\b|\bless\s+than\s+or\s+equal\s+to\b|\bat\s+or\s+below\b)"
    r"|(?P<ne>!=|≠|\bnot\s+equal\s+to\b)"
    r"|(?P<gt>>|\bgreater\s+than\b|\bmore\s+than\b|\babove\b|\bover\b|\bhigher\s+than\b|\bexceed(?:s|ing)?\b|\bolder\s+than\b)"
    r"|(?P<lt><|\bless\s+than\b|\bbelow\b|\bunder\b|\blower\s+than\b|\bfewer\s+than\b|\byounger\s+than\b)"
    r"|(?P<eq>==|=(?!=)|\bequal\s+to\b|\bexactly\b))"
    r"\s*(?:of\s+)?(?P<value>\d+(?:\.\d+)?)"
    rf"(?:\s*-?\s*(?P<unit>{_UNIT_TOKEN_PATTERN})(?![A-Za-z/]))?",
    re.I,
)
_SUFFIX_THRESHOLD_RE = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:\.\d+)?)"
    rf"(?:\s*-?\s*(?P<unit>{_UNIT_TOKEN_PATTERN})(?![A-Za-z/]))?"
    r"\s+(?:or|and)\s+(?:(?P<ge>higher|greater|more|above|older)|(?P<le>lower|less|fewer|below|younger))\b",
    re.I,
)
_BARE_CUTOFF_RE = re.compile(
    r"\b(?:cut[- ]?off|cut\s+point|threshold|boundary)\s*(?:of|at|was|is|=|:)\s*"
    r"(?P<value>\d+(?:\.\d+)?)"
    rf"(?:\s*-?\s*(?P<unit>{_UNIT_TOKEN_PATTERN})(?![A-Za-z/]))?",
    re.I,
)
_OP_GROUP_MAP = {"ge": ">=", "le": "<=", "ne": "!=", "gt": ">", "lt": "<", "eq": "=="}


def _normalize_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("µ", "u").replace("μ", "u").casefold()
    return _UNIT_ALIASES.get(cleaned, cleaned or None)


def _to_hours(value: float, unit_raw: str) -> float:
    unit = _normalize_unit(unit_raw) or "hours"
    if unit == "minutes":
        return value / 60.0
    if unit == "days":
        return value * 24.0
    if unit == "weeks":
        return value * 168.0
    return value


def _strip_markup(text: str) -> str:
    cleaned = html.unescape(str(text or ""))
    cleaned = _INLINE_EVIDENCE_OR_MARKUP_RE.sub("", cleaned)
    cleaned = _LEADING_BOLD_LABEL_RE.sub("", cleaned)
    return " ".join(cleaned.split()).strip()


def extract_definition_constructs(
    text: str,
    *,
    default_unit: str | None = None,
    analysis_window: str | None = None,
) -> DefinitionConstructs:
    """Extract normalized thresholds, inequalities, units, and time windows."""

    prose = _strip_markup(text)
    windows: list[DefinitionWindow] = []
    window_spans: list[tuple[int, int]] = []

    def _add_window(hours: float, span: tuple[int, int] | None = None) -> None:
        if hours > 0 and not any(math.isclose(w.hours, hours, rel_tol=1e-6, abs_tol=1e-6) for w in windows):
            windows.append(DefinitionWindow(hours=round(hours, 6)))
        if span is not None:
            window_spans.append(span)

    if analysis_window:
        for match in _ANALYSIS_WINDOW_RE.finditer(str(analysis_window)):
            start_v, end_v, unit_c = float(match.group(1)), float(match.group(2)), match.group(3)
            span_val = abs(end_v - start_v)
            unit_name = {"h": "hours", "d": "days", "m": "minutes"}.get(unit_c.lower(), "hours")
            _add_window(_to_hours(span_val, unit_name))

    for match in _WINDOW_RANGE_RE.finditer(prose):
        start_v, end_v = float(match.group(1)), float(match.group(2))
        if end_v > start_v:
            _add_window(_to_hours(end_v - start_v, match.group(3)), match.span())
    for match in _WINDOW_PREP_RE.finditer(prose):
        if not any(s <= match.start() < e for s, e in window_spans):
            _add_window(_to_hours(float(match.group(1)), match.group(2)), match.span())
    for match in _WINDOW_ADJECTIVE_RE.finditer(prose):
        if not any(s <= match.start() < e for s, e in window_spans):
            _add_window(_to_hours(float(match.group(1)), match.group(2)), match.span())
    for match in _WINDOW_WORD_RE.finditer(prose):
        if match.group("one_day"):
            _add_window(24.0, match.span())
        elif match.group("two_days"):
            _add_window(48.0, match.span())
        elif match.group("three_days"):
            _add_window(72.0, match.span())
        elif match.group("one_week"):
            _add_window(168.0, match.span())

    def _in_window(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in window_spans)

    thresholds: list[DefinitionThreshold] = []
    threshold_spans: list[tuple[int, int]] = []
    norm_default = _normalize_unit(default_unit)

    def _add_threshold(op: str | None, value: float, unit_raw: str | None, span: tuple[int, int]) -> None:
        unit = _normalize_unit(unit_raw) or norm_default
        # Skip plain p-values ("p < 0.05") or sample counts ("n = 240")
        prefix = prose[max(0, span[0] - 8) : span[0]]
        if re.search(r"\b[pn]\s*$", prefix, re.I):
            return
        if unit in {"hours", "days", "weeks", "minutes"} and _in_window(span[0], span[1]):
            return
        item = DefinitionThreshold(operator=op, value=value, unit=unit)
        if item not in thresholds:
            thresholds.append(item)
        threshold_spans.append(span)

    for match in _PREFIX_THRESHOLD_RE.finditer(prose):
        if _in_window(match.start("value"), match.end("value")):
            continue
        op = next(
            (_OP_GROUP_MAP[name] for name in _OP_GROUP_MAP if match.group(name)),
            None,
        )
        _add_threshold(op, float(match.group("value")), match.group("unit"), match.span())

    for match in _SUFFIX_THRESHOLD_RE.finditer(prose):
        if _in_window(match.start("value"), match.end("value")):
            continue
        if any(s <= match.start("value") < e for s, e in threshold_spans):
            continue
        op = ">=" if match.group("ge") else "<="
        _add_threshold(op, float(match.group("value")), match.group("unit"), match.span())

    for match in _BARE_CUTOFF_RE.finditer(prose):
        if _in_window(match.start("value"), match.end("value")):
            continue
        if any(s <= match.start("value") < e for s, e in threshold_spans):
            continue
        _add_threshold(None, float(match.group("value")), match.group("unit"), match.span())

    return DefinitionConstructs(thresholds=tuple(thresholds), windows=tuple(windows))


def _compare_constructs(
    sealed: DefinitionConstructs,
    prose: DefinitionConstructs,
    *,
    has_recorded_definition: bool,
) -> str | None:
    """Return a contradiction reason if prose constructs conflict with sealed constructs."""

    if sealed.thresholds and prose.thresholds:
        for pt in prose.thresholds:
            matched = any(
                math.isclose(st.value, pt.value, rel_tol=1e-6, abs_tol=1e-9)
                and (pt.operator is None or st.operator is None or st.operator == pt.operator)
                and (pt.unit is None or st.unit is None or st.unit == pt.unit)
                for st in sealed.thresholds
            )
            if not matched:
                same_val_unit = any(
                    math.isclose(st.value, pt.value, rel_tol=1e-6, abs_tol=1e-9)
                    and (pt.unit is None or st.unit is None or st.unit == pt.unit)
                    for st in sealed.thresholds
                )
                if same_val_unit:
                    return "operator_mismatch"
                same_val_op = any(
                    math.isclose(st.value, pt.value, rel_tol=1e-6, abs_tol=1e-9)
                    and (pt.operator is None or st.operator is None or st.operator == pt.operator)
                    for st in sealed.thresholds
                )
                if same_val_op:
                    return "unit_mismatch"
                return "threshold_mismatch"
    elif has_recorded_definition and not sealed.thresholds and prose.thresholds:
        return "criterion_mismatch"

    if sealed.windows and prose.windows:
        for pw in prose.windows:
            if not any(math.isclose(sw.hours, pw.hours, rel_tol=1e-6, abs_tol=1e-6) for sw in sealed.windows):
                return "window_mismatch"
    return None


def _load_verified_plan_payload(evidence: Any, plan: Any) -> dict[str, Any]:
    if plan is not None:
        if hasattr(plan, "model_dump"):
            return plan.model_dump(mode="json")
        if isinstance(plan, Mapping):
            return dict(plan)
    if evidence is None or not callable(getattr(evidence, "records", None)):
        return {}
    root = getattr(evidence, "root", None)
    if root is None:
        return {}
    candidates: list[tuple[tuple[int, int], Any]] = []
    for record in evidence.records():
        eid = str(getattr(record, "evidence_id", "") or "")
        approved = re.fullmatch(r"approved_executable_plan_revision_(\d+)", eid)
        if approved and (
            getattr(record, "producer", None),
            getattr(record, "generation_mode", None),
        ) == ("plan_lifecycle_authority", "human_confirmed"):
            candidates.append(((1, int(approved.group(1))), record))
        elif eid == "analysis_plan" and getattr(record, "kind", None) == "log":
            candidates.append(((0, 0), record))
    if not candidates:
        return {}
    latest_key, record = max(candidates, key=lambda item: item[0])
    rel = getattr(record, "relative_path", None)
    sha = getattr(record, "sha256", None)
    if not rel or not sha:
        return {}
    path = root / rel
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            return {}
        payload = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return {}
    if latest_key[0] and isinstance(payload, Mapping) and isinstance(payload.get("plan_payload"), Mapping):
        return dict(payload["plan_payload"])
    return dict(payload) if isinstance(payload, Mapping) else {}


def _method_fact_scaffolds_by_role(evidence: Any) -> dict[tuple[str, str], str]:
    if evidence is None or not callable(getattr(evidence, "manuscript_method_facts", None)):
        return {}
    try:
        facts = evidence.manuscript_method_facts()
    except Exception:
        return {}
    mapping: dict[tuple[str, str], str] = {}
    for fact in facts or ():
        if getattr(fact, "section", None) != "variables":
            continue
        source_field = str(getattr(fact, "source_field", "") or "")
        text = str(getattr(fact, "text", "") or "")
        scaffold = str(getattr(fact, "scaffold", "") or "")
        if source_field.endswith(".description") and scaffold:
            if "for the selected exposure:" in text:
                mapping[("selected exposure", "description")] = scaffold
            elif "for the primary outcome:" in text:
                mapping[("primary outcome", "description")] = scaffold
    return mapping


def _plan_exact_phrases(plan_payload: Mapping[str, Any]) -> frozenset[str]:
    phrases: set[str] = set()
    for value in (plan_payload.get("display_labels") or {}).values():
        if isinstance(value, str) and value.strip():
            phrases.add(value.strip())
    for step in plan_payload.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        spec = step.get("cohort_definition_spec") or {}
        for criterion in spec.get("eligibility_criteria") or ():
            if isinstance(criterion, Mapping) and isinstance(criterion.get("description"), str):
                text = criterion["description"].strip()
                if text:
                    phrases.add(text)
    return frozenset(phrases)


def extract_recorded_definitions(
    context: Any,
    *,
    evidence: Any = None,
    plan: Any = None,
) -> tuple[RecordedConceptDefinition, ...]:
    """Collect sealed dictionary and plan definitions (and absent-definition concepts)."""

    if context is None:
        return ()
    variables = tuple(getattr(context, "variables", ()) or ())
    if not variables:
        return ()

    primary_exposure = getattr(context, "primary_exposure", None)
    target_outcome = getattr(context, "target_outcome", None)
    plan_payload = _load_verified_plan_payload(evidence, plan)
    display_labels = (
        plan_payload.get("display_labels")
        if isinstance(plan_payload.get("display_labels"), Mapping)
        else {}
    )
    method_scaffolds = _method_fact_scaffolds_by_role(evidence)

    # Index typed grouping thresholds from cohort provenance when present.
    cohort = getattr(context, "cohort", None)
    provenance = getattr(cohort, "provenance", None) or {}
    grouping_by_key: dict[str, list[DefinitionThreshold]] = {}
    if isinstance(provenance, Mapping):
        raw_groups = provenance.get("exposure_group_labels")
        if isinstance(raw_groups, list):
            for row in raw_groups:
                if not isinstance(row, Mapping):
                    continue
                params = row.get("parameters")
                if not isinstance(params, Mapping):
                    continue
                keys = {
                    str(k).strip().casefold()
                    for k in (row.get("variable"), row.get("concept"))
                    if isinstance(k, str) and k.strip()
                }
                for group in params.get("groups") or ():
                    if not isinstance(group, Mapping):
                        continue
                    rule = group.get("rule")
                    if not isinstance(rule, Mapping):
                        continue
                    val = rule.get("value")
                    op = rule.get("op")
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and isinstance(op, str):
                        t = DefinitionThreshold(
                            operator=op,
                            value=float(val),
                            unit=_normalize_unit(rule.get("unit")),
                        )
                        for key in keys:
                            grouping_by_key.setdefault(key, []).append(t)

    # Index plan inclusion/exclusion predicates by concept_id.
    plan_thresholds_by_concept: dict[str, list[DefinitionThreshold]] = {}
    plan_cohort = plan_payload.get("cohort") if isinstance(plan_payload.get("cohort"), Mapping) else {}
    for side in ("inclusion", "exclusion"):
        for pred in plan_cohort.get(side) or ():
            if not isinstance(pred, Mapping):
                continue
            cid = str(pred.get("concept_id") or "").strip().casefold()
            op = pred.get("op")
            val = pred.get("value")
            if cid and isinstance(op, str) and isinstance(val, (int, float)) and not isinstance(val, bool):
                plan_thresholds_by_concept.setdefault(cid, []).append(
                    DefinitionThreshold(operator=op, value=float(val), unit=None)
                )

    results: list[RecordedConceptDefinition] = []
    for variable in variables:
        if _is_row_identity(variable):
            continue
        name = str(getattr(variable, "name", "") or "").strip()
        source_concept = str(getattr(variable, "source_concept", "") or "").strip()
        description = " ".join(str(getattr(variable, "description", "") or "").split()).strip()
        clin_def = getattr(variable, "clinical_definition", None)
        clin_def_text = (
            " ".join(str(getattr(clin_def, "definition", "") or "").split()).strip()
            if clin_def is not None
            else ""
        )
        semantics = getattr(variable, "observation_semantics", None)
        is_positive_only = getattr(semantics, "kind", None) == "positive_only_event"
        unit = str(getattr(variable, "unit", "") or "").strip() or None
        analysis_window = str(getattr(variable, "analysis_window", "") or "").strip() or None
        degraded = bool(getattr(variable, "concept_enrichment_degraded", False))

        role: str | None = None
        if name and name == primary_exposure:
            role = "selected exposure"
        elif name and name == target_outcome:
            role = "primary outcome"

        # Gather structured thresholds from grouping / plan / dictionary text.
        extra_thresholds: list[DefinitionThreshold] = []
        for lookup in (name.casefold(), source_concept.casefold()):
            if lookup:
                extra_thresholds.extend(grouping_by_key.get(lookup, ()))
                for t in plan_thresholds_by_concept.get(lookup, ()):
                    extra_thresholds.append(
                        DefinitionThreshold(t.operator, t.value, t.unit or _normalize_unit(unit))
                    )

        plan_label = ""
        plan_level_labels: list[str] = []
        if name and isinstance(display_labels.get(name), str):
            plan_label = " ".join(display_labels[name].split()).strip()
        for dl_key, dl_val in display_labels.items():
            if not isinstance(dl_key, str) or not isinstance(dl_val, str):
                continue
            base_key, sep, _level = dl_key.partition("=")
            if sep and base_key.strip().casefold() in {
                k.casefold() for k in (name, source_concept) if k
            }:
                cleaned_dl = " ".join(dl_val.split()).strip()
                if cleaned_dl and cleaned_dl not in plan_level_labels:
                    plan_level_labels.append(cleaned_dl)

        bare_names = {
            item.casefold()
            for item in (name, name.replace("_", " "), source_concept, source_concept.replace("_", " "))
            if item
        }
        has_substantive_desc = bool(description) and (
            description.casefold() not in bare_names or bool(clin_def_text) or bool(extra_thresholds)
        )

        definition_text: str | None = None
        source_kind: Literal["clinical_definition", "description", "grouping", "plan", "absent"] = "absent"
        if clin_def_text and has_substantive_desc:
            desc_constructs = extract_definition_constructs(description, default_unit=unit, analysis_window=analysis_window)
            clin_constructs = extract_definition_constructs(clin_def_text, default_unit=unit, analysis_window=analysis_window)
            if (desc_constructs.thresholds or desc_constructs.windows) and not (
                clin_constructs.thresholds or clin_constructs.windows
            ):
                definition_text = description
                source_kind = "description"
            else:
                definition_text = clin_def_text
                source_kind = "clinical_definition"
        elif clin_def_text:
            definition_text = clin_def_text
            source_kind = "clinical_definition"
        elif has_substantive_desc and not (degraded and not description):
            definition_text = description
            source_kind = "description"
        elif extra_thresholds:
            definition_text = plan_label or description or None
            source_kind = "grouping" if grouping_by_key.get(name.casefold()) else "plan"
        elif plan_label and plan_label.casefold() not in bare_names:
            definition_text = plan_label
            source_kind = "plan"
        else:
            definition_text = None
            source_kind = "absent"

        # Merge constructs from all sealed dictionary/plan text fields.
        text_parts = [
            part
            for part in (definition_text, description, clin_def_text, plan_label, *plan_level_labels)
            if part
        ]
        combined_constructs = extract_definition_constructs(
            " ; ".join(dict.fromkeys(text_parts)),
            default_unit=unit,
            analysis_window=analysis_window,
        )
        all_thresholds = list(combined_constructs.thresholds)
        for t in extra_thresholds:
            if t not in all_thresholds:
                all_thresholds.append(t)
        constructs = DefinitionConstructs(
            thresholds=tuple(all_thresholds),
            windows=combined_constructs.windows,
        )

        # The host names the variable with its registered display label while
        # quoting the recorded definition verbatim.
        if (
            plan_label and not has_cjk(plan_label)
            and not _UNSAFE_READER_NAME_RE.search(plan_label)
            and not re.search(r"[\d%]", plan_label)
        ):
            reader_label = in_sentence_label(plan_label)
        elif clin_def_text and len(clin_def_text) <= 60 and not re.search(r"[<>=≤≥]", clin_def_text):
            reader_label = clin_def_text
        elif name:
            reader_label = name.replace("_", " ")
        elif source_concept:
            reader_label = source_concept.replace("_", " ")
        else:
            reader_label = ""

        alias_candidates: list[str] = []
        for raw_alias in (
            name,
            name.replace("_", " ") if name else "",
            source_concept,
            source_concept.replace("_", " ") if source_concept else "",
            clin_def_text if len(clin_def_text) <= 60 else "",
            plan_label if len(plan_label) <= 60 else "",
            description if len(description) <= 45 and not re.search(r"[<>=≤≥]", description) else "",
        ):
            cleaned = " ".join(str(raw_alias or "").split()).strip()
            if cleaned and len(cleaned) >= 3 and cleaned.casefold() not in {a.casefold() for a in alias_candidates}:
                alias_candidates.append(cleaned)

        method_scaffold = method_scaffolds.get((role, "description")) if role else None
        results.append(
            RecordedConceptDefinition(
                variable_name=name,
                reader_label=reader_label,
                aliases=tuple(sorted(alias_candidates, key=lambda a: (-len(a), a.casefold()))),
                role=role,
                definition_text=definition_text,
                source_kind=source_kind,
                positive_only_event=is_positive_only,
                clinical_definition_name=clin_def_text or None,
                unit=unit,
                analysis_window=analysis_window,
                constructs=constructs,
                method_fact_scaffold=method_scaffold,
            )
        )
    return tuple(results)


def select_definition_evidence_id(
    allowed_evidence_ids: Sequence[str],
    *,
    preferred_ids: Sequence[str] = (),
    require_definition_owner: bool = False,
) -> str | None:
    """Choose a verified registered evidence ID that may cite a recorded definition."""

    allowed = tuple(dict.fromkeys(str(eid).strip() for eid in allowed_evidence_ids if str(eid).strip()))
    if not allowed:
        return None
    for candidate in preferred_ids:
        if candidate in allowed:
            return candidate
    if "research_context" in allowed:
        return "research_context"
    approved = sorted(
        (eid for eid in allowed if re.fullmatch(r"approved_executable_plan_revision_\d+", eid)),
        key=lambda eid: int(eid.rsplit("_", 1)[1]),
        reverse=True,
    )
    if approved:
        return approved[0]
    if "analysis_plan" in allowed:
        return "analysis_plan"
    if require_definition_owner:
        return None
    for exact in ("table_one",):
        if exact in allowed:
            return exact
    return allowed[0]


def host_recorded_definition_sentence(
    concept: RecordedConceptDefinition,
    *,
    section: str,
    evidence_id: str | None,
    plan_exact_phrases: Collection[str] = (),
) -> str | None:
    """Render the deterministic, evidence-bound host sentence for a recorded definition.

    Returns ``None`` (fail closed) when the dictionary lacks a definition, when
    no verified ``evidence_id`` is available, or when verbatim numeric content
    cannot be bound safely in ``section`` under STRICT rules.
    """

    defn = str(concept.definition_text or "").strip()
    eid = str(evidence_id or "").strip()
    if not defn or not eid:
        return None
    sec = str(section or "").strip().casefold()
    label = concept.reader_label or concept.variable_name.replace("_", " ") or "the study exposure"
    safe_label = re.sub(r"[\d%_{}\[\]<>`\\*#|]+", " ", label)
    safe_label = " ".join(safe_label.split()).strip() or "the study exposure"
    has_digits = bool(re.search(r"\d|%", defn))
    needs_numeric_bind = prose_requires_numeric_provenance(defn)
    released_in_plan = defn in plan_exact_phrases

    if sec == "methods" and concept.method_fact_scaffold:
        return concept.method_fact_scaffold

    if concept.positive_only_event:
        term = concept.clinical_definition_name or defn
        term_has_digits = bool(re.search(r"\d|%", term))
        if sec == "discussion":
            if not prose_requires_numeric_provenance(term):
                return (
                    f"Throughout this discussion, findings pertain to recorded {term} operational status "
                    "from source records rather than confirmed clinical diagnosis; lack of a positive record "
                    f"does not establish clinical absence {{evidence:{eid}}}."
                )
        elif sec == "methods":
            if not term_has_digits:
                return (
                    f"For this analysis, {safe_label} was operationalized strictly as recorded {term} status "
                    "rather than an independent clinical diagnosis; absence of a positive record does not "
                    f"establish clinical absence {{evidence:{eid}}}."
                )
            return (
                f"For this analysis, {safe_label} was operationalized strictly as recorded source status "
                "rather than an independent clinical diagnosis; absence of a positive record does not "
                f"establish clinical absence {{evidence:{eid}}}."
            )
        else:
            if not prose_requires_numeric_provenance(term):
                return (
                    f"In this study, recorded {term} status reflects source-recorded operational criteria "
                    "rather than an independent clinical diagnosis; absence of a positive record does not "
                    f"establish clinical absence {{evidence:{eid}}}."
                )
        return (
            f"In this study, {safe_label} reflects source-recorded operational status from the variable "
            "dictionary rather than an independent clinical diagnosis; absence of a positive record does "
            f"not establish clinical absence {{evidence:{eid}}}."
        )

    if sec == "methods":
        if has_digits and not released_in_plan:
            return None
        return (
            f"For this analysis, {safe_label} followed the recorded dictionary definition: "
            f"“{defn}” {{evidence:{eid}}}."
        )

    if not needs_numeric_bind or released_in_plan:
        if sec == "abstract":
            return (
                f"In this cohort, {safe_label} was operationalized using the recorded dictionary "
                f"definition: “{defn}” {{evidence:{eid}}}."
            )
        if sec == "discussion":
            return (
                f"Interpretation reflects {safe_label} operationalized by the recorded dictionary "
                f"definition: “{defn}” {{evidence:{eid}}}."
            )
        return (
            f"In this study, {safe_label} was operationalized according to the recorded dictionary "
            f"definition: “{defn}” {{evidence:{eid}}}."
        )

    if sec == "abstract":
        return (
            f"In this cohort, {safe_label} was operationalized strictly using the recorded dictionary "
            f"definition specified in Methods {{evidence:{eid}}}."
        )
    if sec == "discussion":
        return (
            f"Interpretation reflects {safe_label} operationalized strictly by the recorded dictionary "
            f"definition stated in Methods rather than an altered criterion {{evidence:{eid}}}."
        )
    return (
        f"In this study, {safe_label} was operationalized strictly according to the recorded dictionary "
        f"definition detailed in Methods {{evidence:{eid}}}."
    )


def _split_section_sentences(body: str) -> list[str]:
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        for line in paragraph.splitlines():
            clean_line = line.strip()
            if not clean_line or clean_line.startswith("#"):
                continue
            for piece in re.split(r"(?<=[.!?])\s+", clean_line):
                piece_clean = piece.strip()
                if piece_clean:
                    sentences.append(piece_clean)
    return sentences


def _evidence_ids_from_store(evidence: Any) -> tuple[str, ...]:
    if evidence is None or not callable(getattr(evidence, "records", None)):
        return ()
    ids: list[str] = []
    for rec in evidence.records():
        eid = str(getattr(rec, "evidence_id", "") or "").strip()
        if eid and eid not in ids:
            ids.append(eid)
    return tuple(ids)


def _alias_matches(prose: str, aliases: Sequence[str]) -> bool:
    for alias in aliases:
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", prose, re.I):
            return True
    return False


def _verbatim_definition_present(prose: str, definition_text: str) -> bool:
    norm_prose = " ".join(prose.split())
    norm_def = " ".join(definition_text.split())
    if not norm_def:
        return False
    if norm_def in norm_prose:
        return True
    if norm_def[0].isalpha():
        swapped = norm_def[0].swapcase() + norm_def[1:]
        if swapped in norm_prose:
            return True
    return False


def _is_substantive_recorded_definition(concept: RecordedConceptDefinition) -> bool:
    if concept.definition_text is None:
        return False
    if concept.constructs.thresholds or concept.constructs.windows:
        return True
    if concept.clinical_definition_name or concept.positive_only_event:
        return True
    return len(concept.definition_text.split()) >= 4


def audit_recorded_definitions(
    manuscript: str,
    context: Any,
    *,
    evidence: Any = None,
    plan: Any = None,
    allowed_evidence_ids: Sequence[str] = (),
) -> tuple[DefinitionAuditFinding, ...]:
    """Audit manuscript sections against sealed dictionary and plan definitions."""

    if context is None or not manuscript:
        return ()
    variables = tuple(getattr(context, "variables", ()) or ())
    if not variables:
        return ()

    concepts = extract_recorded_definitions(context, evidence=evidence, plan=plan)
    has_positive_only = any(
        getattr(getattr(variable, "observation_semantics", None), "kind", None) == "positive_only_event"
        for variable in variables
    )
    positive_concepts = tuple(c for c in concepts if c.positive_only_event)
    plan_payload = _load_verified_plan_payload(evidence, plan)
    exact_phrases = _plan_exact_phrases(plan_payload)

    verified_ids = tuple(
        dict.fromkeys((*allowed_evidence_ids, *_evidence_ids_from_store(evidence)))
    )
    findings: list[DefinitionAuditFinding] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for match in _SECTION_SCAN_RE.finditer(manuscript):
        section = match.group(1).strip().casefold()
        body = match.group(2)
        for raw_sentence in _split_section_sentences(body):
            prose = _strip_markup(raw_sentence)
            if not prose or _HOST_DEFINITION_MARKER_RE.search(prose):
                continue
            if (
                _LITERATURE_ONLY_RE.match(prose)
                and "[@" in raw_sentence
                and not _CURRENT_STUDY_MARKER_RE.search(prose)
            ):
                continue

            # 1. Positive-only event diagnosis conflation check.
            if (
                has_positive_only
                and _POSITIVE_ONLY_DIAGNOSIS_RE.search(prose)
                and not _OPERATIONAL_QUALIFIER_RE.search(prose)
            ):
                matched_pos = next(
                    (c for c in positive_concepts if c.aliases and _alias_matches(prose, c.aliases)),
                    positive_concepts[0] if len(positive_concepts) == 1 else None,
                )
                eid = select_definition_evidence_id(verified_ids)
                required = (
                    host_recorded_definition_sentence(
                        matched_pos,
                        section=section,
                        evidence_id=eid,
                        plan_exact_phrases=exact_phrases,
                    )
                    if matched_pos is not None and matched_pos.definition_text
                    else None
                )
                key = (section, raw_sentence, "positive_only_diagnosis")
                if key not in seen_keys:
                    seen_keys.add(key)
                    findings.append(
                        DefinitionAuditFinding(
                            kind="positive_only_diagnosis",
                            section=section,
                            concept_name=matched_pos.variable_name if matched_pos else "",
                            reader_label=matched_pos.reader_label if matched_pos else "",
                            offending_sentence=raw_sentence,
                            recorded_definition=matched_pos.definition_text if matched_pos else None,
                            required_sentence=required,
                            code=DEFINITION_NOT_FROM_DICTIONARY,
                            reason="positive_only_as_diagnosis",
                        )
                    )
                continue

            # 2. Concept-linked definitional prose check.
            has_def_verb = bool(_DEFINITIONAL_VERB_RE.search(prose))
            prose_constructs = extract_definition_constructs(prose)
            has_non_stat_threshold = bool(prose_constructs.thresholds) and not bool(
                _STATISTIC_PROSE_RE.search(prose)
            )
            if not (has_def_verb or has_non_stat_threshold):
                continue

            matched_concept = next(
                (c for c in concepts if c.aliases and _alias_matches(prose, c.aliases)),
                None,
            )
            if matched_concept is None:
                continue

            # 2A. Dictionary (and plan) has NO definition for this concept.
            if matched_concept.source_kind == "absent":
                if not has_def_verb:
                    continue
                key = (section, raw_sentence, "absent_from_dictionary")
                if key not in seen_keys:
                    seen_keys.add(key)
                    findings.append(
                        DefinitionAuditFinding(
                            kind="absent_from_dictionary",
                            section=section,
                            concept_name=matched_concept.variable_name,
                            reader_label=matched_concept.reader_label,
                            offending_sentence=raw_sentence,
                            recorded_definition=None,
                            required_sentence=None,
                            code=DEFINITION_ABSENT_FROM_DICTIONARY,
                            reason="dictionary_definition_absent",
                        )
                    )
                continue

            # 2B. Dictionary HAS a recorded definition: compare verbatim & constructs.
            defn = matched_concept.definition_text or ""
            contradiction = _compare_constructs(
                matched_concept.constructs,
                prose_constructs,
                has_recorded_definition=True,
            )
            # A registered name can appear in a sentence with a changed threshold.
            if contradiction is None and any(
                _verbatim_definition_present(prose, phrase)
                and _alias_matches(phrase, matched_concept.aliases)
                for phrase in exact_phrases
            ):
                continue
            verbatim_ok = _verbatim_definition_present(prose, defn)
            if verbatim_ok and contradiction is None:
                continue
            if contradiction is None and not _is_substantive_recorded_definition(matched_concept):
                continue

            finding_kind: DefinitionFindingKind = (
                "contradiction" if contradiction is not None else "paraphrase"
            )
            reason = contradiction or "paraphrase_of_recorded_definition"
            needs_def_owner = bool(re.search(r"\d|%", defn)) and not matched_concept.positive_only_event
            eid = select_definition_evidence_id(
                verified_ids,
                require_definition_owner=needs_def_owner and section == "methods",
            )
            required = host_recorded_definition_sentence(
                matched_concept,
                section=section,
                evidence_id=eid,
                plan_exact_phrases=exact_phrases,
            )
            key = (section, raw_sentence, finding_kind)
            if key not in seen_keys:
                seen_keys.add(key)
                findings.append(
                    DefinitionAuditFinding(
                        kind=finding_kind,
                        section=section,
                        concept_name=matched_concept.variable_name,
                        reader_label=matched_concept.reader_label,
                        offending_sentence=raw_sentence,
                        recorded_definition=defn,
                        required_sentence=required,
                        code=DEFINITION_NOT_FROM_DICTIONARY,
                        reason=reason,
                    )
                )

    return tuple(findings)


def format_definition_repair_instruction(finding: DefinitionAuditFinding) -> str:
    """Format a bounded repair instruction naming the sealed wording and required host sentence."""

    if finding.kind == "positive_only_diagnosis":
        base = (
            f"{DEFINITION_NOT_FROM_DICTIONARY}: This section treats a positive-only source record "
            "as a clinical diagnosis. Make a limited correction using the existing source definitions: "
            "the executed grouping is recorded status, and no positive record does not establish "
            "clinical absence. Do not claim independent clinical confirmation. Retain the existing "
            "citations and other supported prose; do not add new analyses or literature. Describe "
            "source operationalization separately from the clinical definition used in background literature."
        )
    elif finding.kind == "contradiction":
        base = (
            f"{DEFINITION_NOT_FROM_DICTIONARY}: Prose contradicts the sealed variable-dictionary "
            f"definition ({finding.reason}). Replace the contradicting prose with the verbatim "
            "recorded dictionary definition without altering thresholds, inequalities, windows, or units."
        )
    else:
        base = (
            f"{DEFINITION_NOT_FROM_DICTIONARY}: Prose paraphrases the sealed variable-dictionary "
            "definition in the writer's own words. Replace the paraphrase with the required "
            "host-owned recorded definition sentence verbatim."
        )
    parts = [base]
    if finding.recorded_definition:
        bounded_def = " ".join(finding.recorded_definition.split())[:260]
        parts.append(f'Sealed dictionary definition: "{bounded_def}".')
    if finding.required_sentence:
        bounded_req = " ".join(finding.required_sentence.split())[:400]
        parts.append(f'Required sentence: "{bounded_req}"')
    return " ".join(parts)


def recorded_definition_section_errors(
    manuscript: str,
    context: Any,
    *,
    evidence: Any = None,
    plan: Any = None,
    allowed_evidence_ids: Sequence[str] = (),
) -> dict[str, tuple[str, ...]]:
    """Flag sections whose prose alters, paraphrases, or contradicts sealed definitions."""

    findings = audit_recorded_definitions(
        manuscript,
        context,
        evidence=evidence,
        plan=plan,
        allowed_evidence_ids=allowed_evidence_ids,
    )
    grouped: dict[str, list[str]] = {}
    for finding in findings:
        if finding.code != DEFINITION_NOT_FROM_DICTIONARY:
            continue
        msg = format_definition_repair_instruction(finding)
        bucket = grouped.setdefault(finding.section, [])
        if msg not in bucket:
            bucket.append(msg)
    return {section: tuple(messages) for section, messages in grouped.items()}
