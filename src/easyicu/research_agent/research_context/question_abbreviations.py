"""Resolve statistical abbreviations that also name clinical concepts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal


StatisticalTerm = Literal["proportional_hazards", "hazard_ratio", "positive_likelihood_ratio"]
AbbreviationMeaning = Literal["clinical", "statistical", "ambiguous"]


@dataclass(frozen=True)
class AbbreviationReading:
    token: str
    start: int
    end: int
    meaning: AbbreviationMeaning
    clinical_concept: str
    statistical_term: StatisticalTerm


@dataclass(frozen=True)
class _AbbreviationRule:
    token: str
    clinical_concept: str
    statistical_term: StatisticalTerm
    clinical_context: str
    statistical_context: str
    clinical_prefix: str


_SURVIVAL = (
    r"(?<![a-z0-9])(?:survival|cox|hazards?|kaplan[-\s]+meier|km|schoenfeld)(?![a-z0-9])"
    r"|生存|比例风险|风险比"
)
_CONSTANT_HR = r"\bconstant\s+(?:hr|hazard\s+ratio)\b|恒定\s*hr(?![a-z0-9])"
_RULES: tuple[_AbbreviationRule, ...] = (
    _AbbreviationRule(
        token="ph",
        clinical_concept="ph",
        statistical_term="proportional_hazards",
        clinical_context=r"\b(?:arterial|venous|blood\s+gas(?:es)?|blood\s+ph|lab(?:oratory)?s?|acid[-\s]+base)\b|血气|酸碱|血液|动脉血|静脉血",
        statistical_context=(
            rf"{_SURVIVAL}|{_CONSTANT_HR}|\b(?:assumptions?|violations?|holds?|fails?|failed)\b"
            r"|假设|不成立|违反"
        ),
        clinical_prefix=r"(?:\b(?:arterial|venous|blood(?:\s+gases?)?)\s+|血(?:液|气)?\s*)$",
    ),
    _AbbreviationRule(
        token="hr",
        clinical_concept="hr",
        statistical_term="hazard_ratio",
        clinical_context=r"\b(?:bpm|pulse|heart\s+rate|beats\s+per\s+minute|vital\s+signs?)\b|心率|脉搏|每分钟心跳",
        statistical_context=rf"{_SURVIVAL}|{_CONSTANT_HR}",
        clinical_prefix=r"(?:\b(?:heart\s+rate|pulse)\b|心率|脉搏)\s*\(?\s*$",
    ),
    _AbbreviationRule(
        token="plr",
        clinical_concept="plr",
        statistical_term="positive_likelihood_ratio",
        clinical_context=r"\b(?:platelets?|lymphocytes?|blood\s+counts?|cbc|hematology)\b|血常规|血小板|淋巴细胞",
        statistical_context=r"\b(?:likelihood\s+ratios?|diagnostic\s+accuracy|specificity|post[-\s]+test)\b|似然比|诊断准确性|特异度",
        clinical_prefix=r"(?:platelet[-\s]+to[-\s]+lymphocyte\s+ratio|血小板.{0,6}淋巴细胞比值)\s*\(?\s*$",
    ),
)

_CLAUSE_EDGE = re.compile(r"[,.;:!?，。；：！？\n]|\b(?:and|then)\b|以及|并", re.IGNORECASE)
_PROPORTIONAL_HAZARDS = re.compile(r"\bproportional[-\s]+hazards?\b|比例风险", re.IGNORECASE)
_DIAGNOSTIC = re.compile(
    r"\b(?:assumptions?|tests?|testing|checks?|checking|diagnostics?|diagnoses|"
    r"violat\w*|fail\w*|holds?|rejected)\b|检验|检查|诊断|假设|成立|违反",
    re.IGNORECASE,
)
_CONSTANT_HAZARD_RATIO = re.compile(r"\bconstant\s+hazard\s+ratio\b", re.IGNORECASE)


def _token_pattern(token: str) -> str:
    # ASCII boundaries also allow abbreviations adjacent to Chinese text.
    return rf"(?<![a-z0-9]){token}(?![a-z0-9])"


def clinical_abbreviation_patterns() -> tuple[tuple[str, str], ...]:
    """Candidate name patterns for the clinical extractor to resolve in context."""
    return tuple((_token_pattern(rule.token), rule.clinical_concept) for rule in _RULES)


def _meaning(rule: _AbbreviationRule, text: str, local: str, before: str) -> AbbreviationMeaning:
    if re.search(rule.clinical_prefix, before, re.IGNORECASE):
        return "clinical"
    for context in (local, text):
        clinical = bool(re.search(rule.clinical_context, context, re.IGNORECASE))
        statistical = bool(re.search(rule.statistical_context, context, re.IGNORECASE))
        if clinical and statistical:
            break
        if clinical:
            return "clinical"
        if statistical:
            return "statistical"
    return "ambiguous"


@lru_cache(maxsize=64)
def question_abbreviation_readings(text: str) -> tuple[AbbreviationReading, ...]:
    """Read each token in its clause, falling back to the question for context."""
    readings = []
    for rule in _RULES:
        for match in re.finditer(_token_pattern(rule.token), text, re.IGNORECASE):
            start, end = match.span()
            before = _CLAUSE_EDGE.split(text[:start])[-1]
            after = _CLAUSE_EDGE.split(text[end:], maxsplit=1)[0]
            local = before + match[0] + after
            readings.append(AbbreviationReading(
                match[0], start, end, _meaning(rule, text, local, before),
                rule.clinical_concept, rule.statistical_term,
            ))
    return tuple(sorted(readings, key=lambda reading: reading.start))


def statistical_only_clinical_alias(text: str, term: StatisticalTerm) -> str | None:
    """Return the clinical alias when every use of its abbreviation is statistical."""
    rule = next(rule for rule in _RULES if rule.statistical_term == term)
    matches = [reading for reading in question_abbreviation_readings(text) if reading.statistical_term == term]
    if matches and all(reading.meaning == "statistical" for reading in matches) and not re.search(
        rule.clinical_context, text, re.IGNORECASE
    ):
        return rule.clinical_concept
    return None


def ph_diagnostics_requested(text: str, *, start: int = 0, end: int | None = None) -> bool:
    """Recognize a PH test or the reporting policy when PH fails in this span."""
    end = len(text) if end is None else end
    quote = text[start:end]
    terms = {
        reading.statistical_term for reading in question_abbreviation_readings(text)
        if start <= reading.start and reading.end <= end and reading.meaning == "statistical"
    }
    return bool(
        _CONSTANT_HAZARD_RATIO.search(quote)
        or ("hazard_ratio" in terms and re.search(_CONSTANT_HR, quote, re.IGNORECASE))
        or (_DIAGNOSTIC.search(quote) and (
            _PROPORTIONAL_HAZARDS.search(quote) or "proportional_hazards" in terms
        ))
    )
