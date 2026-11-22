"""Host-owned database names and provenance for registered demo releases."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from easyicu import official_demo_sources
from easyicu.databases.profiles import database_display_name, get_database_profile
from ..research_context.export_selection import SourceIdentity
from .manuscript_labels import normalize_paper_language

# Protected spans that carry audit/code/citation syntax and must never be
# rewritten during prose database-name normalization.
_PROTECTED_SPAN_RE = re.compile(
    r"```[\s\S]*?```"
    r"|<!--[\s\S]*?-->"
    r"|^\[\^[^\]]+\]:.*$"
    r"|\{(?:evidence|claim):[^}\n]+\}"
    r"|\[@[^\]\n]+\]"
    r"|\[[^\]\n]*\]\([^)\n]+\)"
    r"|`[^`\n]+`",
    re.MULTILINE,
)

# Short or ordinary-word aliases that must only match in explicit uppercase or
# database-naming context (never Latin "[sic]" or the English verb "mimic").
_CONTEXT_SENSITIVE_ALIASES = frozenset({"sic", "mimic", "amsterdam"})
_DB_CONTEXT_FOLLOW_RE = re.compile(
    r"^\s*(?:intensive\s+care|icu|database|dataset|cohort|registry|data\b|数据库|队列)",
    re.I,
)
_DB_CONTEXT_PRECEDE_RE = re.compile(
    r"(?:from\s+(?:the\s+)?|in\s+(?:the\s+)?|using\s+(?:the\s+)?|database\s+|来自|基于)\s*$",
    re.I,
)

DEMO_SOURCE_MISSING = "MANUSCRIPT_REGISTERED_DEMO_SOURCE_MISSING"
_ABSTRACT_HEADING = r"(?:Abstract|摘要)"
_METHODS_HEADING = r"(?:Methods|Materials and Methods|方法)"
_ABSTRACT_METHODS = re.compile(
    r"(?im)^\*\*(?:Design and setting|Methods|设计与研究场所|设计与场所|方法)[:：]\*\*[ \t]*"
)
_STUDY_DESIGN = re.compile(
    r"(?im)^###[ \t]+(?:Study design and cohort|研究设计与队列)[ \t]*\n"
)
_SOURCE_LINE = re.compile(
    r"^[ \t]*(?:\*\*(?:Data source|数据来源)[:：]\*\*"
    r"|\*\*(?:Data source|数据来源)\*\*[:：]|(?:Data source|数据来源)[:：]).*(?:\n|$)",
    re.I | re.M,
)
_SOURCE_SUBSECTION = re.compile(
    r"(?ims)^###[ \t]+(?:Data source|数据来源)[ \t]*\n.*?(?=^###[ \t]+|\Z)"
)


@dataclass(frozen=True)
class RegisteredDemoSource:
    title: str
    identifier: str
    version: str | None
    origin: str
    official: bool

    @property
    def label(self) -> str:
        return f"{self.title} v{self.version}" if self.version else self.title

    def description(self, language: str) -> str:
        if language == "zh":
            kind = "官方演示版" if self.official else "已登记演示版"
            version = "" if self.version else "，版本未登记"
            return f"{self.origin} 的{kind} {self.label}（{self.identifier}{version}）"
        kind = "the official demo release" if self.official else "the registered demo export"
        version = "" if self.version else ", release version unrecorded"
        return f"{kind} {self.label} ({self.identifier}{version}) from {self.origin}"


def registered_demo_source(context: Any) -> RegisteredDemoSource | None:
    """Resolve the frozen registration and match official releases to the allowlist."""
    cohort = getattr(context, "cohort", None)
    provenance = getattr(cohort, "provenance", None)
    if not isinstance(provenance, Mapping) or provenance.get("source_kind") == "synthetic":
        return None
    identity = SourceIdentity.from_record(provenance.get("source_identity"))
    if identity is None or identity.database != getattr(cohort, "database", None):
        return None
    try:
        release = official_demo_sources.get_source(identity.source_id)
    except KeyError:
        release = None
    if release is not None:
        if (
            release.database != identity.database
            or release.version != identity.version
            or (release.archive_sha256 and release.archive_sha256 != identity.archive_sha256)
        ):
            return None
        return RegisteredDemoSource(
            release.title, release.id, identity.version,
            urlsplit(release.landing_page).hostname or release.landing_page, True,
        )
    try:
        profile = get_database_profile(identity.database)
    except KeyError:
        return None
    if profile.is_public:
        return None
    parent = database_display_name(profile.parent_key, include_demo_release=False)
    return RegisteredDemoSource(
        profile.display_name, identity.source_id or profile.key, identity.version,
        parent or profile.display_name, False,
    )


def _source_section(text: str, heading: str) -> re.Match[str] | None:
    return re.search(rf"(?ims)^##[ \t]+{heading}[ \t]*\n(?P<body>.*?)(?=^##[ \t]+|\Z)", text)


def _replace_source_section(text: str, section: re.Match[str], body: str) -> str:
    return text[: section.start("body")] + body + text[section.end("body") :]


def strip_writer_demo_source_fields(text: str) -> str:
    """Clear dedicated source fields before passing Writer prose to the binder."""
    first_section = re.search(r"(?m)^##[ \t]+", text)
    if first_section is None:
        return text
    start = first_section.start()
    text = _SOURCE_LINE.sub("", text[:start]) + text[start:]
    for heading in (_ABSTRACT_HEADING, _METHODS_HEADING):
        section = _source_section(text, heading)
        if section is not None:
            body = _SOURCE_SUBSECTION.sub("", section.group("body"))
            text = _replace_source_section(text, section, _SOURCE_LINE.sub("", body))
    return text


def mask_registered_demo_identifier(text: str, context: Any) -> str:
    """Keep the public registry identifier out of internal-code terminology scans."""
    demo = registered_demo_source(context)
    if demo is not None:
        for language in ("en", "zh"):
            description = demo.description(language)
            masked = description.replace(demo.identifier, demo.title)
            text = text.replace(description, masked)
    return text


def _project_demo_source(text: str, demo: RegisteredDemoSource, language: str) -> str:
    description = demo.description(language)
    title = (
        f"{description}。分析单位为 ICU 入住。" if language == "zh"
        else f"{description[0].upper()}{description[1:]}. The analysis unit was the ICU stay."
    )
    # Use the dedicated Data source fields in all three surfaces. A Writer's
    # structured Methods/Results prose around those fields is kept intact.
    text = strip_writer_demo_source_fields(text)
    text, _ = _replace_or_insert_title_data_source(text, canonical=title, language=language)
    abstract = _source_section(text, _ABSTRACT_HEADING)
    if abstract is not None:
        body = abstract.group("body")
        methods = _ABSTRACT_METHODS.search(body)
        sentence = (
            f"数据来源：以 ICU 入住为单位分析了 {description} 的数据。" if language == "zh"
            else f"Data source: We analyzed ICU stays from {description}."
        )
        if methods is None:
            label = "**方法：**" if language == "zh" else "**Methods:** "
            body = f"\n{label}\n\n{sentence}\n\n" + body.lstrip("\n")
        else:
            lead = body[: methods.end()].rstrip()
            content = body[methods.end():].lstrip()
            body = f"{lead}\n\n{sentence}\n\n{content}"
        text = _replace_source_section(text, abstract, body)

    methods = _source_section(text, _METHODS_HEADING)
    if methods is not None:
        body = methods.group("body")
        design = _STUDY_DESIGN.search(body)
        start = design.end() if design is not None else 0
        sentence = (
            f"数据来源：研究所用数据导出自 {description}，分母按 ICU 入住次数计算。"
            if language == "zh" else
            f"Data source: The study export came from {description}, and the denominator counted ICU stays."
        )
        body = body[:start] + f"\n{sentence}\n\n" + body[start:].lstrip("\n")
        text = _replace_source_section(text, methods, body)
    return text


def missing_demo_source_sections(text: str, context: Any) -> tuple[str, ...]:
    """Check each reader-facing source statement for the registered public identifier."""
    demo = registered_demo_source(context)
    if demo is None:
        return ()
    abstract = _source_section(text, _ABSTRACT_HEADING)
    methods = _source_section(text, _METHODS_HEADING)
    lead = re.split(r"(?m)^##[ \t]+", text, maxsplit=1)[0]
    identifier = re.compile(rf"(?<![\w.-]){re.escape(demo.identifier)}(?![\w.-])")
    return tuple(
        section for section, body in (
            ("Title", lead), ("Abstract", abstract.group("body") if abstract else ""),
            ("Methods", methods.group("body") if methods else ""),
        )
        if not identifier.search(body)
    )


def registered_source_database_name(
    database: Any,
    *,
    include_demo_release: bool = False,
) -> str | None:
    """Return the canonical registered display name for manuscript surfaces.

    Defaults to ``include_demo_release=False`` so host-placed prose for demo
    sources stays number-free under STRICT numeric provenance binding.
    """

    return database_display_name(database, include_demo_release=include_demo_release)


def _alias_variants(profile: Any, canonical: str) -> tuple[str, ...]:
    candidates: list[str] = [str(profile.key or "").strip()]
    candidates.extend(str(alias or "").strip() for alias in (profile.aliases or ()))
    # Include space/underscore/hyphenless spellings of the display name itself.
    if "-" in canonical:
        candidates.append(canonical.replace("-", " "))
        candidates.append(canonical.replace("-", "_"))
        candidates.append(canonical.replace("-", ""))
    if " " in canonical:
        candidates.append(canonical.replace(" ", "_"))
        candidates.append(canonical.replace(" ", "-"))
    deduped = sorted(
        {item for item in candidates if item and item != canonical},
        key=lambda item: (-len(item), item.casefold()),
    )
    return tuple(deduped)


def normalize_source_database_mentions(
    text: str,
    *,
    database: Any,
) -> tuple[str, tuple[dict[str, str], ...]]:
    """Replace raw/mangled keys for the active database with its registered name."""

    raw = str(text or "")
    key = str(database or "").strip()
    if not raw or not key:
        return raw, ()
    try:
        profile = get_database_profile(key)
    except KeyError:
        return raw, ()
    canonical = str(profile.display_name or "").strip()
    if not canonical:
        return raw, ()

    variants = _alias_variants(profile, canonical)
    if not variants:
        return raw, ()

    pattern = re.compile(
        r"(?<![A-Za-z0-9_-])(?:"
        + "|".join(re.escape(variant) for variant in variants)
        + r")(?![A-Za-z0-9_-])",
        re.I,
    )

    pieces = _PROTECTED_SPAN_RE.split(raw)
    protected = _PROTECTED_SPAN_RE.findall(raw)
    counts: dict[str, int] = {}

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token == canonical:
            return token
        lowered = token.casefold()
        if lowered in _CONTEXT_SENSITIVE_ALIASES:
            before = match.string[: match.start()]
            after = match.string[match.end() :]
            # Never touch bracketed editorial "[sic]".
            if before.rstrip().endswith("[") and after.lstrip().startswith("]"):
                return token
            is_upper_key = token.isupper() and lowered in {"sic", "mimic"}
            has_db_context = bool(
                _DB_CONTEXT_FOLLOW_RE.search(after)
                or (is_upper_key and _DB_CONTEXT_PRECEDE_RE.search(before))
            )
            if not (is_upper_key or has_db_context):
                return token
        counts[token] = counts.get(token, 0) + 1
        return canonical

    updated_pieces = [pattern.sub(_replace, piece) for piece in pieces]
    repaired = "".join(
        part + (protected[index] if index < len(protected) else "")
        for index, part in enumerate(updated_pieces)
    )
    repairs = tuple(
        {
            "code": "MANUSCRIPT_SOURCE_DATABASE_NORMALIZED",
            "source": source_token,
            "replacement": canonical,
            "count": str(count),
        }
        for source_token, count in counts.items()
    )
    return repaired, repairs


def _replace_or_insert_title_data_source(
    text: str,
    *,
    canonical: str,
    language: str,
) -> tuple[str, bool]:
    """Ensure the leading H1 title block carries the registered Data source fact."""

    match = re.match(r"\A(?P<h1_line># [^\n]+\n)(?P<lead>.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    if match is None:
        return text, False
    h1_line = match.group("h1_line")
    lead = match.group("lead")
    prefix = "**数据来源：**" if language == "zh" else "**Data source:** "
    fact_line = f"{prefix}{canonical}"

    existing_re = re.compile(
        r"^(?:\*\*(?:Data source|数据来源)[:：]\*\*|\*\*(?:Data source|数据来源)\*\*[:：]).*$",
        re.I | re.M,
    )
    existing = existing_re.search(lead)
    if existing is not None:
        if existing.group(0).strip() == fact_line:
            return text, False
        new_lead = existing_re.sub(fact_line, lead, count=1)
        return h1_line + new_lead + text[match.end() :], True

    stripped_lead = lead.strip()
    if stripped_lead:
        new_lead = f"\n{fact_line}\n\n{stripped_lead}\n\n"
    else:
        new_lead = f"\n{fact_line}\n\n"
    return h1_line + new_lead + text[match.end() :], True


def _ensure_abstract_source_fact(
    text: str,
    *,
    canonical: str,
    language: str,
) -> tuple[str, bool]:
    """Ensure Abstract's Methods / Design-and-setting block names the registered source."""

    sec_re = re.compile(
        r"(?ms)^##[ \t]+(?:Abstract|摘要)[ \t]*\n(?P<body>.*?)(?=^##[ \t]+|\Z)"
    )
    sec_match = sec_re.search(text)
    if sec_match is None:
        return text, False
    body = sec_match.group("body")

    # Prefer the structured Methods / Design-and-setting label so STRICT
    # abstract_findings remains False (Methods is context, not findings).
    methods_re = re.compile(
        r"(?ms)(?P<label>^\*\*(?:Design and setting|Methods|设计与研究场所|设计与场所|方法)[:：]\*\*[ \t]*)(?P<content>.*?)(?=^\*\*[^*\n]+[:：]\*\*|\Z)"
    )
    methods_match = methods_re.search(body)
    if methods_match is not None:
        content = methods_match.group("content")
        if canonical in content:
            return text, False
        sentence = (
            f"设计与研究场所：本研究重症监护数据来自 {canonical}。"
            if language == "zh"
            else f"Design and setting: Intensive care data were drawn from {canonical}. "
        )
        new_content = sentence + content.lstrip()
        new_body = (
            body[: methods_match.start("content")]
            + new_content
            + body[methods_match.end("content") :]
        )
        return text[: sec_match.start("body")] + new_body + text[sec_match.end("body") :], True

    if canonical in body:
        return text, False
    fallback = (
        f"**设计与研究场所：**本研究重症监护数据来自 {canonical}。\n\n"
        if language == "zh"
        else f"**Design and setting:** Intensive care data were drawn from {canonical}.\n\n"
    )
    new_body = "\n" + fallback + body.lstrip("\n")
    return text[: sec_match.start("body")] + new_body + text[sec_match.end("body") :], True


def _ensure_methods_source_fact(
    text: str,
    *,
    canonical: str,
    language: str,
) -> tuple[str, bool]:
    """Ensure Methods (Study design and cohort) names the registered source."""

    sec_re = re.compile(
        r"(?ms)^##[ \t]+(?:Methods|Materials and Methods|方法)[ \t]*\n(?P<body>.*?)(?=^##[ \t]+|\Z)"
    )
    sec_match = sec_re.search(text)
    if sec_match is None:
        return text, False
    body = sec_match.group("body")
    sentence = (
        f"数据来源：本研究分析所用重症监护记录来自 {canonical}。"
        if language == "zh"
        else f"Data source: Intensive care records for this study were obtained from {canonical}."
    )

    sub_re = re.compile(
        r"(?ms)(?P<head>^###[ \t]+(?:Study design and cohort|研究设计与队列)[ \t]*\n)(?P<subbody>.*?)(?=^###[ \t]+|\Z)"
    )
    sub_match = sub_re.search(body)
    if sub_match is not None:
        subbody = sub_match.group("subbody")
        if canonical in subbody:
            return text, False
        new_subbody = "\n" + sentence + "\n\n" + subbody.lstrip("\n")
        new_body = (
            body[: sub_match.start("subbody")]
            + new_subbody
            + body[sub_match.end("subbody") :]
        )
        return text[: sec_match.start("body")] + new_body + text[sec_match.end("body") :], True

    if canonical in body:
        return text, False
    new_body = "\n" + sentence + "\n\n" + body.lstrip("\n")
    return text[: sec_match.start("body")] + new_body + text[sec_match.end("body") :], True


def ensure_registered_source_database_facts(
    text: str,
    *,
    database: Any,
    language: str = "en",
    context: Any = None,
) -> tuple[str, tuple[dict[str, str], ...]]:
    """Normalize raw DB keys and guarantee registered source facts in Title, Abstract, and Methods."""

    repaired, norm_repairs = normalize_source_database_mentions(text, database=database)
    demo = registered_demo_source(context)
    if demo is not None and (
        _source_section(repaired, _ABSTRACT_HEADING) or _source_section(repaired, _METHODS_HEADING)
    ):
        projected = _project_demo_source(repaired, demo, normalize_paper_language(language))
        if projected != repaired:
            return projected, (*norm_repairs, {"code": "MANUSCRIPT_REGISTERED_DEMO_SOURCE_PLACED"})
        return projected, norm_repairs
    canonical = registered_source_database_name(database, include_demo_release=False)
    if not canonical or not repaired.strip():
        return repaired, norm_repairs
    # Only project page/section facts onto actual manuscripts (not paused/blocked stubs).
    if not re.search(r"(?m)^##[ \t]+(?:Abstract|Methods|Materials and Methods|摘要|方法)[ \t]*$", repaired):
        return repaired, norm_repairs

    lang = normalize_paper_language(language)
    repairs = list(norm_repairs)

    repaired, title_changed = _replace_or_insert_title_data_source(
        repaired, canonical=canonical, language=lang
    )
    if title_changed:
        repairs.append(
            {
                "code": "MANUSCRIPT_TITLE_SOURCE_DATABASE_PLACED",
                "section": "Title",
                "replacement": canonical,
            }
        )

    repaired, abstract_changed = _ensure_abstract_source_fact(
        repaired, canonical=canonical, language=lang
    )
    if abstract_changed:
        repairs.append(
            {
                "code": "MANUSCRIPT_ABSTRACT_SOURCE_DATABASE_PLACED",
                "section": "Abstract",
                "replacement": canonical,
            }
        )

    repaired, methods_changed = _ensure_methods_source_fact(
        repaired, canonical=canonical, language=lang
    )
    if methods_changed:
        repairs.append(
            {
                "code": "MANUSCRIPT_METHODS_SOURCE_DATABASE_PLACED",
                "section": "Methods",
                "replacement": canonical,
            }
        )

    return repaired, tuple(repairs)


__all__ = [
    "ensure_registered_source_database_facts",
    "normalize_source_database_mentions",
    "registered_source_database_name",
]
