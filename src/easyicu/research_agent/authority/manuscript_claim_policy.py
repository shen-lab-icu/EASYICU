"""Pure manuscript grammar for evidence-bound and scientific-claim prose.

The policy distinguishes structural Markdown, manuscript metadata, numeric
results, qualitative scientific assertions, and complete host-issued claim
tokens.  It receives a claim resolver from the evidence owner and never reads
or mutates EvidenceStore state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Callable, Mapping, Optional, Sequence

from .reader_numeric_display import round_reader_numeric_display
from .scientific_claims import ScientificClaim
from .manuscript_method_facts import ManuscriptMethodFact, is_method_fact_candidate
from ..contracts.manuscript_result_structure import (
    COHORT_RESULT_HEADING,
    PLAN_RESULT_HEADINGS,
    PRIMARY_RESULT_HEADINGS,
    PRIMARY_RESULT_HEADINGS_BY_FAMILY,
    RESULT_HEADINGS_BY_ROLE,
)
from ..contracts.manuscript_sentence_context import (
    INLINE_SECTION_LABEL_RE, contextual_sentence_deletion, manuscript_regions, prose_sentences,
)

ClaimResolver = Callable[[str], Optional[ScientificClaim]]
EvidenceResolver = Callable[[str], bool]

_NUMERIC_PROVENANCE_FOOTNOTE_RE = re.compile(r"\[\^claim_\d+\]")


@dataclass(frozen=True)
class ScaffoldPolicyResult:
    scaffold: str
    filtered_sentences: tuple[str, ...]
    removed_result_sentences: tuple[str, ...]
    unsupported_scientific_claim_sentences: tuple[str, ...]


@dataclass(frozen=True)
class ScientificClaimExpansion:
    scaffold: str
    missing_claim_refs: tuple[str, ...]
    malformed_sentences: tuple[str, ...]


@dataclass(frozen=True)
class ScientificClaimPlacement:
    scaffold: str
    inserted_claim_refs: tuple[str, ...]
    missing_claim_refs: tuple[str, ...]
    # Claims the Writer reported elsewhere in Results but not in the
    # subsection that the reviewed plan assigns to their role.
    role_subsection_claim_refs: tuple[str, ...] = ()


_RESULT_TOKEN_RE = re.compile(
    r"(\bOR\b|\bHR\b|\bRR\b|\bAUC\b|\bAUROC\b|\bBrier\b|\bcalibration\b|"
    r"\bdiscrimination\b|\bperformance\b|\brobust(?:ness)?\b|"
    r"\boverfitting\b|\bmiscalibration\b|\bmissingness\b|\bconsistent\b|"
    r"\bgeneralisa(?:bility|ble)\b|"
    r"\bgeneraliza(?:bility|ble)\b|"
    r"\bmedian\b|\bmean\b|\bincidence\b|\bmortality\b|\bhazard\b|"
    r"\bconfidence interval\b|\bCI\b|\bp\s*[<=>]|%|\d)",
    re.I,
)
_SCIENTIFIC_CLAIM_TOKEN_RE = re.compile(
    r"\{claim:(?P<ref>[A-Za-z0-9_-]+\.[a-z][a-z0-9_]*)\}"
)
_SCIENTIFIC_CLAIM_SENTENCE_RE = re.compile(
    r"\s*\{claim:(?P<ref>[A-Za-z0-9_-]+\.[a-z][a-z0-9_]*)\}[.!?。！？]?\s*"
)
_VALID_CLAIM_TOKEN_RE = re.compile(
    r"(?<!\{)\{claim:[A-Za-z0-9_-]+\.[a-z][a-z0-9_]*\}(?!\})"
)
_VALID_EVIDENCE_TOKEN_RE = re.compile(
    r"(?:\{\{evidence:[A-Za-z0-9][A-Za-z0-9_.-]*"
    r"(?:\s*,\s*(?:evidence:)?[A-Za-z0-9][A-Za-z0-9_.-]*)*\}\}|"
    r"(?<!\{)\{evidence:[A-Za-z0-9][A-Za-z0-9_.-]*"
    r"(?:\s*,\s*(?:evidence:)?[A-Za-z0-9][A-Za-z0-9_.-]*)*\}(?!\}))"
)
_LITERATURE_CITATION_MARKER_RE = re.compile(
    r"\[[^\[\]]*@[A-Za-z0-9_.:-]+[^\[\]]*\]"
)
_AUTHORITY_PLACEHOLDER_PREFIX_RE = re.compile(r"\{+\s*(?:claim|evidence)\s*:", re.I)
_QUALITATIVE_SCIENTIFIC_ASSERTION_RE = re.compile(
    r"\b(?:independently\s+)?associated\s+with\b|"
    r"\b(?:no\s+(?:clear\s+)?)?association\s+with\b|"
    r"\bcorrelat(?:ed|es|ing)\s+with\b|"
    r"\b(?:caus(?:e|ed|es|ing)|prevent(?:ed|s|ing)?)\b|"
    r"\bpredict(?:ed|s|ing)\b|"
    r"\b(?:higher|lower|greater|less|elevated|unchanged|similar)\b|"
    r"\b(?:increas(?:e|ed|es|ing)|decreas(?:e|ed|es|ing)|"
    r"reduc(?:e|ed|es|ing)|declin(?:e|ed|es|ing)|"
    r"improv(?:e|ed|es|ing)|worsen(?:ed|s|ing)?)\b|"
    r"\b(?:consistent\s+with|may\s+reflect|could\s+reflect)\b|"
    r"\b(?:linked\s+to|suggest(?:ed|s|ing)(?:\s+(?:that|an?|the))?)\b|"
    r"\bconfer(?:red|s|ring)\s+(?:an?\s+)?(?:benefit|harm)\b|"
    r"\bsurvival\s+benefit\b|"
    r"\b(?:protective|harmful)(?:\s+(?:against|for|to))?\b|"
    r"\bfared\s+(?:better|worse)\b|"
    r"\bexperienced\s+(?:excess\s+)?(?:mortality|harm|benefit)\b|"
    r"\badversely\s+affect(?:ed|s|ing)\s+(?:the\s+)?outcomes?\b",
    re.I,
)
# An effect estimate needs a scientific claim even in discussion or a
# methods paragraph. A generic statistic citation cannot identify a contrast.
_NUMERIC_EFFECT_ASSERTION_RE = re.compile(
    r"\b(?:(?:odds|hazard|risk)\s+ratios?|(?-i:a?(?:OR|HR|RR)s?))\b"
    r"(?:\s+|[^.!?\n]{0,100}?(?:\b(?:was|were|of|is|are|equal(?:s|ed)?)\s+|[=:,]\s*))"
    r"(?:\*{1,2})?[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![\d-]|\.\d|\s*%)",
    re.I,
)
_MANUSCRIPT_METADATA_PREFIX_RE = re.compile(
    r"^\s*(?:\*\*)?"
    r"(?:keywords?|key words|funding|conflicts?\s+of\s+interest|"
    r"data\s+(?:and\s+code\s+)?availability|code\s+availability|"
    r"ethics\s+approval|acknowledg(?:e)?ments?)"
    r"\s*(?:\*\*)?\s*[:：]",
    re.I,
)
_KEYWORD_ASSERTION_VERB_RE = re.compile(
    r"\b(?:associated\s+with|correlat(?:ed|es|ing)\s+with|predict(?:ed|s|ing)|"
    r"conferred|fared|experienced|adversely\s+affect(?:ed|s|ing)|"
    r"caus(?:e|ed|es|ing)|prevent(?:ed|s|ing)?|"
    r"was|were|had|showed|demonstrated)\b",
    re.I,
)
_AVAILABILITY_BOILERPLATE_RE = re.compile(
    r"\b(?:generated scripts?|sha-?256|evidence store|reproducibility envelope|"
    r"strobe checklist|supplementary tables?|released alongside|available from|"
    r"data availability|code availability)\b",
    re.I,
)
_AVAILABILITY_ACTION_RE = re.compile(
    r"\b(?:released|available|deposited|archived|provided|shared|included)\b",
    re.I,
)
_HEADING_RESULT_ASSERTION_RE = re.compile(
    r"\b(?:higher|lower|greater|less|increas(?:e|ed|es|ing)|"
    r"decreas(?:e|ed|es|ing)|reduc(?:e|ed|es|ing)|elevated|"
    r"declin(?:e|ed|es|ing)|improv(?:e|ed|es|ing)|worsen(?:ed|s|ing)?|"
    r"associated|correlated|predicted|significant(?:ly)?|unchanged|similar|"
    r"beneficial|harmful|better|worse|benefit|harm|yield(?:ed|s|ing))\b",
    re.I,
)
_HEADING_RESULT_CONTEXT_RE = re.compile(
    r"\b(?:OR|HR|RR|AUC|AUROC|Brier|calibration|discrimination|"
    r"median|mean|incidence|mortality|hazard|confidence interval|CI|p)\b",
    re.I,
)
_HEADING_NUMERIC_RE = re.compile(r"(?:\d|%|\bp\s*[<=>])", re.I)
_VERSIONED_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*-\d+\b")
# A time window says when a study variable is observed ("6-hour window",
# "30-day follow-up", "within 48 hours"): a study coordinate, not a reported
# value.  Only a hyphenated duration modifier or a window preposition marks a
# window, so a stated duration ("a median stay of 6 days") keeps its digits.
_TIME_WINDOW_TERM_RE = re.compile(
    r"\b\d+(?:\.\d+)?-(?:hours?|hrs?|h|days?|d|weeks?|wks?|months?|mo|years?|yrs?)\b"
    r"|\b(?:within|first|after|before|by|during|over|following)\s+"
    r"\d+(?:\.\d+)?\s*(?:hours?|hrs?|h|days?|weeks?|wks?|months?|years?|yrs?)\b",
    re.I,
)
_HEADING_RESULT_VERB_RE = re.compile(
    r"\b(?:was|were|had|showed|demonstrated|differ(?:ed|s)?|varied)\b",
    re.I,
)
# An hour span a sentence states for a window, from its time origin: "0-24 h",
# "0 to 24 hours", "-12 to 36 hours", "first 24 hours", "zero-to-24-hour",
# "admission-to-24-hour"; or a window's length alone, "a 24-hour window".
# Digits only.  "Within 24 hours of" usually states a duration and is not read.
_WINDOW_WORD_RE = re.compile(r"\bwindows?\b|窗", re.I)
_HOUR_UNIT = r"(?:(?:hours?|hrs?|h)(?![A-Za-z])|小时)"
_HOUR_RANGE_RE = re.compile(
    r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:–|—|-|\bto\b|至|到)\s*(-?\d+(?:\.\d+)?)[\s-]*"
    + _HOUR_UNIT,
    re.I,
)
_HOURS_FROM_ORIGIN_RE = re.compile(
    r"(?:\bfirst\s+|前\s*|\b(?:zero|admission)[\s-]+to[\s-]+)(\d+(?:\.\d+)?)[\s-]*"
    + _HOUR_UNIT,
    re.I,
)
_HOUR_LENGTH_WINDOW_RE = re.compile(
    r"(?<![\d.–—-])(\d+(?:\.\d+)?)[\s-]*" + _HOUR_UNIT + r"[\s-]+(?:\w+\s+){0,2}windows?\b",
    re.I,
)
_RESULTS_HEADING_RE = re.compile(r"^##\s+results\s*$", re.I | re.MULTILINE)
_NEXT_H2_RE = re.compile(r"^##\s+.+$", re.MULTILINE)

# Findings have a closed admission grammar. The qualitative word list remains
# a diagnostic defence for other prose; it is not the authority for deciding
# that an arbitrary sentence in Results is safe just because no word matched.
_FINDINGS_HEADINGS = frozenset({
    "results", "findings", "results and discussion", "mortality results", "abstract", "conclusion",
    "conclusions", "figure legends", "figure captions", "table legends",
    "table captions", "结果", "研究结果", "摘要", "结论", "图注", "表注",
})
_CONTEXT_HEADINGS = frozenset({
    "introduction", "background", "methods", "materials and methods",
    "methods and analysis", "discussion", "limitations", "references",
    "data availability", "data and code availability", "code availability",
    "funding", "conflicts of interest", "acknowledgments", "ethics approval",
    "背景", "引言", "方法", "讨论", "局限性", "参考文献",
})
_RESULT_STRUCTURE_HEADINGS = (
    _FINDINGS_HEADINGS
    | frozenset(name.casefold() for name in PLAN_RESULT_HEADINGS)
    | frozenset({
        "cohort", "cohort construction", "primary outcome", "primary model", "missingness",
        "sensitivity analyses", "subgroup analyses", "robustness",
        "icu-specific quality control", "calibration", "discrimination",
    })
)
RESULT_ORGANIZATION_SENTENCES = (
    "This study describes baseline characteristics.",
    "This section explains the prespecified study design.",
    "Context for the analysis is described here.",
    "The prespecified analysis was performed.",
    "Independent validation is required.",
)
SCIENTIFIC_CLAIM_WRITER_RULES = (
    "SCIENTIFIC CLAIM RULE:\n"
    "- The machine digest may contain a `host-authorized scientific claims` "
    "block. For any current-study direction, comparison, or qualitative "
    "interpretation covered by that block, output the exact "
    "`{claim:<step>.<claim>}` token as the complete standalone sentence, "
    "alone on its own line with a blank line before and after it. The host "
    "deletes any line on which a claim token shares space with other text, "
    "together with that text.\n"
    "- In Conclusion and Abstract Conclusions, the host renders the same token "
    "as its bounded interpretation without repeating the result estimate or "
    "interval. It preserves the population, contrast and adjustment scope.\n"
    "- Do not paraphrase a host claim and do not replace `{claim:...}` with "
    "`{evidence:...}`. Evidence citations authorize numeric facts; they do not "
    "authorize independently worded scientific conclusions.\n"
    "- A claim token cannot be attached to a heading, label, or other prose. "
    "If no exact host claim applies, omit the qualitative assertion.\n"
    "- Results, Abstract results, Conclusion and figure/table captions admit "
    "complete claim tokens, cited neutral numeric facts, and registered display "
    "callouts such as `See Table 1 {evidence:table_one}.` Use the requested "
    "display-callout form rather than a new explanatory sentence. For a "
    "registered result count, use `The recorded sensitivity analysis result "
    "count was <n> {evidence:<owner>}.` only with the exact count and owner "
    "supplied in the digest; a missing result count does not establish model "
    "nonconvergence, successful validation, or lack of a need for sensitivity "
    "analysis. Use ordinary numeric descriptions of the cohort, events, "
    "denominators and proportions, without an interpretation. For example, "
    "`The level <code> group included <n> stays (<pct>% of the cohort) "
    "{evidence:<owner>}.` or `The observed mortality was <events> of "
    "<denominator> stays (<pct>%) in the level <code> group "
    "{evidence:<owner>}.` Replace slots only with the exact supplied values. "
    "Use the recorded group codes in such numeric sentences; clinical group "
    "definitions belong in Methods and the bound table. Use an exact claim "
    "token for a clinical group interpretation instead of paraphrasing it. "
    "Use the requested "
    "structural subsection headings. Do not add free-form finding sentences or "
    "claim-bearing headings, even with an evidence or literature citation. "
    "Preserve the supplied confidence level; never assume 95%. For neutral "
    "organization, these sentences are allowed: "
    + " ".join(RESULT_ORGANIZATION_SENTENCES)
    + "\n\n"
)
_ABSTRACT_LABEL_RE = re.compile(
    r"^\s*(?:\*\*)?(?P<label>background|methods|results|findings|conclusions?)"
    r"\s*:(?:\*\*)?\s*(?P<body>.*)$", re.I,
)
_CAPTION_LABEL_RE = re.compile(
    r"^\s*(?:\*\*)?(?:figure|table)\s+S?\d+[a-z]?[.:]?(?:\*\*)?\s*", re.I,
)
_RESULT_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# Only noninterpretive statistical vocabulary is admitted around numbers.
# Novel scientific descriptions use a registered claim or remain in the
# evidence table; a valid numeric citation cannot authorize arbitrary verbs.
_RESULT_FACT_WORDS = frozenset("""
    the a an of in at for and with from to versus was were is are
    cohort analysis model included comprised contained patients participants
    recorded result results
    admissions stays observations rows total n sample size events deaths
    observed overall hospital icu in-hospital mortality incidence prevalence
    absolute risk event rate percentage percent points mean median age years
    days hours minutes sd iqr range standard deviation error ci confidence
    interval adjusted unadjusted odds ratio hazard coefficient or hr rr auc
    auroc auprc brier score sensitivity specificity accuracy precision recall
    calibration discrimination intercept slope p value estimate estimates
    male males female females sex count counts missing missingness
    restricted survival time rmst horizon exposed comparator reference comparison
    difference differences signed interval-specific baseline follow-up group groups
    level levels stratum strata trend test log-rank wald adjusted unadjusted
    length stay los medians iqrs continuous binary ordinal outcome outcomes
    cluster clusters clustering rand index ari silhouette entropy bic aic
    akaike bayesian information criterion criteria standardized e-value
""".split())


def _normalized_heading(value: str) -> str:
    value = re.sub(r"\s+#+\s*$", "", value.strip()).strip("*_` :：")
    return re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", value).casefold()


def _neutral_findings_text(sentence: str) -> bool:
    plain = _VALID_EVIDENCE_TOKEN_RE.sub(
        "", _LITERATURE_CITATION_MARKER_RE.sub("", sentence)
    ).strip()
    label = _ABSTRACT_LABEL_RE.match(plain)
    if label is not None:
        plain = label.group("body").strip()
        if not plain:
            return True
    plain = _CAPTION_LABEL_RE.sub("", plain).strip()
    plain = re.sub(r"\s+([.,;:!?])", r"\1", plain)
    if not plain or plain in RESULT_ORGANIZATION_SENTENCES:
        return True
    if re.fullmatch(
        r"(?:See|Reported in|As shown in) (?:Table|Figure) S?\d+[a-z]?"
        r"(?: and (?:Table|Figure) S?\d+[a-z]?)?[.!]?", plain, re.I,
    ):
        return True
    if _RESULT_NUMBER_RE.search(plain) is None:
        return False
    residue = _RESULT_NUMBER_RE.sub(" ", plain)
    # These are noun-phrase spellings of the already admitted ICU coordinate,
    # not additional clinical assertions or permission to use a new value.
    # Leave the original sentence intact for exact numeric-source binding.
    residue = re.sub(r"\bintensive care(?: unit)?\b", "ICU", residue, flags=re.I)
    words = re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", residue.casefold())
    return bool(words) and all(word in _RESULT_FACT_WORDS for word in words)


def _looks_manuscript_metadata_sentence(sentence: str) -> bool:
    stripped = sentence.strip()
    prefix_match = _MANUSCRIPT_METADATA_PREFIX_RE.search(stripped)
    metadata_form = bool(prefix_match) or bool(
        _AVAILABILITY_BOILERPLATE_RE.search(stripped)
        and _AVAILABILITY_ACTION_RE.search(stripped)
    )
    if not metadata_form:
        return False
    if prefix_match and "keyword" in prefix_match.group(0).lower():
        return _KEYWORD_ASSERTION_VERB_RE.search(stripped[prefix_match.end() :]) is None
    return not _contains_scientific_clause(stripped)


def _contains_scientific_clause(sentence: str) -> bool:
    if _QUALITATIVE_SCIENTIFIC_ASSERTION_RE.search(sentence):
        return True
    return bool(
        _HEADING_RESULT_CONTEXT_RE.search(sentence)
        and _HEADING_RESULT_VERB_RE.search(sentence)
    )


def _contains_malformed_authority_placeholder(sentence: str) -> bool:
    without_valid = _VALID_CLAIM_TOKEN_RE.sub("", sentence)
    without_valid = _VALID_EVIDENCE_TOKEN_RE.sub("", without_valid)
    return _AUTHORITY_PLACEHOLDER_PREFIX_RE.search(without_valid) is not None


def malformed_authority_placeholder_sentences(scaffold: str) -> tuple[str, ...]:
    """Return sentences containing claim/evidence candidates outside the grammar."""

    malformed: list[str] = []
    for line in scaffold.splitlines():
        for sentence in _split_sentences(line):
            if _contains_malformed_authority_placeholder(sentence):
                malformed.append(sentence.strip())
    return tuple(malformed)


def _looks_qualitative_scientific_assertion(sentence: str) -> bool:
    if _looks_manuscript_metadata_sentence(sentence):
        return False
    return bool(_QUALITATIVE_SCIENTIFIC_ASSERTION_RE.search(sentence))


def _reports_numeric_effect(sentence: str) -> bool:
    return bool(_NUMERIC_EFFECT_ASSERTION_RE.search(_without_citation_identifiers(sentence)))


def _without_citation_identifiers(sentence: str) -> str:
    """The sentence's prose without its literature keys and evidence tokens.

    A year or version embedded only in an exact run-bound literature key is
    citation metadata, not a reported manuscript value, and so is the digest
    in a step artifact's evidence id (``statistic_step_summary_3f9a...``).  The
    literature and evidence owners separately reject unknown keys and ids.
    Only the closed ``[@key]`` and ``{evidence:...}`` forms are stripped;
    numeric or interpretive prose around them remains subject to the
    unchanged result/claim gates.
    """

    return _VALID_EVIDENCE_TOKEN_RE.sub(
        "", _LITERATURE_CITATION_MARKER_RE.sub("", sentence)
    )


def _looks_result_like_sentence(sentence: str) -> bool:
    if _looks_manuscript_metadata_sentence(sentence):
        return False
    return bool(_RESULT_TOKEN_RE.search(_without_citation_identifiers(sentence)))


_NUMERIC_VALUE_TOKEN_RE = re.compile(r"\d|%")


def _carries_numeric_value(sentence: str) -> bool:
    """Whether a sentence states a number outside its citation identifiers.

    ``_looks_result_like_sentence`` also fires on interpretive vocabulary
    (mortality, mean, missingness); this narrower test isolates the numeric
    method details that only an exact ``ManuscriptMethodFact`` may admit.
    """

    return bool(_NUMERIC_VALUE_TOKEN_RE.search(_without_citation_identifiers(sentence)))


def _hour_span(start: float, end: float) -> tuple[float, float]:
    return (round(float(start), 6), round(float(end), 6))


def _states_unexecuted_window(
    sentence: str, executed_spans: frozenset[tuple[float, float]],
) -> bool:
    """Whether a window sentence states an hour span no executed design ran on.

    The research context's time window describes the cohort an owner read,
    not the grid it executed; a sentence citing the context could otherwise
    present that window as the analysis window.  Only a sentence that names a
    window and states an hour span or a window length is tested; a stated
    duration ("died within 24 hours of admission") keeps its words.
    """

    if not executed_spans:
        return False
    prose = _without_citation_identifiers(sentence)
    if _WINDOW_WORD_RE.search(prose) is None:
        return False
    stated = [_hour_span(*match.groups()) for match in _HOUR_RANGE_RE.finditer(prose)]
    stated.extend(
        _hour_span(0.0, match.group(1)) for match in _HOURS_FROM_ORIGIN_RE.finditer(prose)
    )
    lengths = {round(end - start, 6) for start, end in executed_spans}
    return any(span not in executed_spans for span in stated) or any(
        round(float(match.group(1)), 6) not in lengths
        for match in _HOUR_LENGTH_WINDOW_RE.finditer(prose)
    )


def _evidence_refs(sentence: str) -> tuple[str, ...]:
    refs: list[str] = []
    for match in _VALID_EVIDENCE_TOKEN_RE.finditer(sentence):
        body = match.group(0).strip("{}").strip()
        for item in body.split(","):
            ref = item.strip()
            if ref.lower().startswith("evidence:"):
                ref = ref.split(":", 1)[1].strip()
            if ref:
                refs.append(ref)
    return tuple(dict.fromkeys(refs))


def _has_registered_evidence(
    sentence: str,
    *,
    resolve_evidence: EvidenceResolver | None,
) -> bool:
    if resolve_evidence is None:
        return False
    refs = _evidence_refs(sentence)
    return bool(refs) and any(resolve_evidence(ref) for ref in refs)


def _has_nonnumeric_literature_context(sentence: str) -> bool:
    if _LITERATURE_CITATION_MARKER_RE.search(sentence) is None:
        return False
    prose = _VALID_EVIDENCE_TOKEN_RE.sub(
        "", _LITERATURE_CITATION_MARKER_RE.sub("", sentence)
    )
    prose = _VERSIONED_TERM_RE.sub("", prose)
    return _HEADING_NUMERIC_RE.search(prose) is None


def _canonical_duplicate_claim_token(
    sentence: str,
    *,
    resolve_claim: ClaimResolver,
) -> str | None:
    """Collapse exact host prose followed by its duplicate claim token.

    A bounded repair may conservatively emit both the digest's exact rendered
    sentence and the token that represents it.  Keeping both would duplicate
    the claim, while rejecting the entire manuscript loses valid host-owned
    prose.  Canonicalize only an exact normalized text match; any paraphrase or
    additional assertion remains malformed and fail-closed.
    """

    matches = list(_SCIENTIFIC_CLAIM_TOKEN_RE.finditer(sentence))
    if len(matches) != 1:
        return None
    match = matches[0]
    suffix = sentence[match.end() :].strip()
    if suffix and suffix not in {".", "!", "?", "。", "！", "？"}:
        return None
    claim = resolve_claim(match.group("ref"))
    if claim is None:
        return None
    observed = _VALID_EVIDENCE_TOKEN_RE.sub("", sentence[: match.start()])

    def normalized(value: str) -> str:
        without_terminal_punctuation = re.sub(
            r"(?:[.!?。！？]\s*)+$",
            "",
            value.strip(),
        )
        return " ".join(without_terminal_punctuation.split())

    if normalized(observed) != normalized(claim.render_text()):
        return None
    return f"{{claim:{claim.claim_ref}}}"


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    caption_start: int | None = None
    for span in prose_sentences(text):
        sentence = text[span.start:span.end]
        if caption_start is not None:
            sentences.append(text[caption_start:span.end])
            caption_start = None
        elif _CAPTION_LABEL_RE.fullmatch(sentence):
            caption_start = span.start
        else:
            sentences.append(sentence)
    if caption_start is not None:
        sentences.append(text[caption_start:].rstrip())
    # Keep malformed syntax available to the authority check when an
    # annotation lies outside the visible prose ranges.
    if _contains_malformed_authority_placeholder(text) and not any(
        _contains_malformed_authority_placeholder(sentence) for sentence in sentences
    ):
        return [text.strip()]
    return sentences


def _split_markdown_structure_prefix(line: str) -> tuple[str, str]:
    cursor = len(line) - len(line.lstrip())
    marker_re = re.compile(r"(?:>\s*|[-+*]\s+|\d+[.)]\s+)")
    while match := marker_re.match(line, cursor):
        cursor = match.end()
    # The manuscript owner requires these neutral abstract labels. Preserve
    # them as structure in both filtering and expansion; arbitrary bold text
    # remains prose and cannot wrap a claim to smuggle in another assertion.
    if match := INLINE_SECTION_LABEL_RE.match(line, cursor):
        cursor = match.end()
        if newline := re.match(r"\r?\n", line[cursor:]):
            cursor += newline.end()
    return line[:cursor], line[cursor:]


def _split_markdown_heading_prefix(content: str) -> tuple[str, str]:
    match = re.match(r"^(\s*#{1,6}(?:\s+|$))", content)
    if match is None:
        return "", content
    return match.group(1), content[match.end() :]


def _results_section_span(manuscript: str) -> tuple[int, int] | None:
    heading = _RESULTS_HEADING_RE.search(manuscript or "")
    if heading is None:
        return None
    next_heading = _NEXT_H2_RE.search(manuscript, heading.end())
    return heading.end(), next_heading.start() if next_heading else len(manuscript)


# Writer headings that predate the plan-derived labels keep their placement.
_ROLE_HEADING_FALLBACK_PATTERNS = {
    "secondary": r"^###\s+.*\bsecondary\b.*$",
    "sensitivity": r"^###\s+.*(?:sensitivity|robustness).*$",
}
_NEXT_RESULT_SUBSECTION_RE = re.compile(r"^#{1,3}\s", re.MULTILINE)


def _claim_result_role(
    claim: ScientificClaim,
    planned_step_roles: Mapping[str, str],
) -> str | None:
    """Return the role whose plan-derived Results subsection reports a claim.

    The claim's own role wins when it owns such a subsection, so a sensitivity
    contrast compiled inside a primary step stays a sensitivity result.
    Otherwise the reviewed plan role of the producing step decides: the plan
    made that subsection required, and a fixed role label in a claim adapter
    must not move the step's result out of it.
    """

    for role in (claim.analysis_role, planned_step_roles.get(claim.step_id)):
        normalized = str(role or "").strip().lower()
        if normalized in RESULT_HEADINGS_BY_ROLE:
            return normalized
    return None


def _role_heading(results_section: str, role: str) -> re.Match[str] | None:
    exact = re.search(
        rf"^###\s+{re.escape(RESULT_HEADINGS_BY_ROLE[role])}[ \t]*$",
        results_section,
        re.I | re.MULTILINE,
    )
    if exact is not None:
        return exact
    fallback = _ROLE_HEADING_FALLBACK_PATTERNS.get(role)
    if fallback is None:
        return None
    return re.search(fallback, results_section, re.I | re.MULTILINE)


def _role_subsection_body(results_section: str, role: str) -> str | None:
    heading = _role_heading(results_section, role)
    if heading is None:
        return None
    following = _NEXT_RESULT_SUBSECTION_RE.search(results_section, heading.end())
    return results_section[
        heading.end() : following.start() if following else len(results_section)
    ]


def _claim_target_position(
    results_section: str,
    *,
    claim: ScientificClaim,
    role: str | None = None,
) -> int:
    if role is not None:
        heading = _role_heading(results_section, role)
        if heading is not None:
            return heading.end()
        if role == "sensitivity":
            return 0
    if claim.rule_outcome is not None:
        # A rule outcome reports where its rule belongs: eligibility with the
        # cohort, a solution rule under the family's primary heading.
        headings = (
            (COHORT_RESULT_HEADING,)
            if claim.rule_outcome.report_section == "cohort"
            else PRIMARY_RESULT_HEADINGS
        )
        for name in headings:
            heading = re.search(
                rf"^###\s+{re.escape(name)}[ \t]*$", results_section, re.I | re.MULTILINE,
            )
            if heading is not None:
                return heading.end()
        return 0
    if claim.claim_type in {"association", "target_trial_estimate"}:
        # The family's primary subsection reports its association, or an
        # emulated trial's estimate, whatever the family names it ("Primary
        # association", "Survival results", "Primary results").
        for name in PRIMARY_RESULT_HEADINGS:
            heading = re.search(
                rf"^###\s+{re.escape(name)}[ \t]*$", results_section, re.I | re.MULTILINE,
            )
            if heading is not None:
                return heading.end()
        heading = re.search(
            r"^###\s+.*(?:primary\s+association|association|primary\s+model).*$",
            results_section, re.I | re.MULTILINE,
        )
        return heading.end() if heading is not None else 0
    for pattern in (
        rf"^###\s+{re.escape(PRIMARY_RESULT_HEADINGS_BY_FAMILY['descriptive_epidemiology'])}[ \t]*$",
        r"^###\s+.*(?:primary\s+outcome|outcome).*$",
        r"^###\s+.*cohort.*$",
    ):
        heading = re.search(pattern, results_section, re.I | re.MULTILINE)
        if heading is not None:
            return heading.end()
    return 0


def place_scientific_claim_tokens_in_results(
    scaffold: str,
    *,
    claims: Sequence[ScientificClaim],
    planned_step_roles: Mapping[str, str] | None = None,
) -> ScientificClaimPlacement:
    """Ensure every host-authorized claim is represented inside Results.

    A Writer may repeat a claim in the Abstract or Conclusion while omitting
    it from the actual Results section.  The claim registry already defines
    the reportable set, so placement is structural rather than scientific:
    this function inserts only complete host-owned claim tokens and never
    authors prose or derives a value.

    ``planned_step_roles`` maps each step whose reviewed plan role owns a
    Results subsection to that role.  Such a claim is placed in that
    subsection, and a token reported only elsewhere in Results is repeated
    there without removing the Writer's placement: the subsection the plan
    made required must report the step that made it required.  Without a
    plan-derived subsection the claim-type placement is unchanged.
    """

    ordered_claims = list(claims)
    span = _results_section_span(scaffold)
    if span is None:
        return ScientificClaimPlacement(
            scaffold=scaffold,
            inserted_claim_refs=(),
            missing_claim_refs=tuple(claim.claim_ref for claim in ordered_claims),
        )
    start, end = span
    results_section = scaffold[start:end]
    roles = dict(planned_step_roles or {})
    existing_refs = {
        match.group("ref")
        for match in _SCIENTIFIC_CLAIM_TOKEN_RE.finditer(results_section)
    }
    placements: list[tuple[ScientificClaim, str | None]] = []
    role_subsection_refs: list[str] = []
    for claim in ordered_claims:
        role = _claim_result_role(claim, roles)
        if claim.claim_ref not in existing_refs:
            placements.append((claim, role))
            continue
        body = _role_subsection_body(results_section, role) if role else None
        if body is not None and claim.claim_ref not in {
            match.group("ref") for match in _SCIENTIFIC_CLAIM_TOKEN_RE.finditer(body)
        }:
            placements.append((claim, role))
            role_subsection_refs.append(claim.claim_ref)
    if not placements:
        return ScientificClaimPlacement(
            scaffold=scaffold,
            inserted_claim_refs=(),
            missing_claim_refs=(),
        )

    insertions: dict[int, list[str]] = {}
    for claim, role in placements:
        position = _claim_target_position(results_section, claim=claim, role=role)
        insertions.setdefault(position, []).append(claim.placeholder)
    repaired_results = results_section
    for position in sorted(insertions, reverse=True):
        block = "\n\n" + "\n\n".join(insertions[position])
        repaired_results = (
            repaired_results[:position] + block + repaired_results[position:]
        )
    return ScientificClaimPlacement(
        scaffold=scaffold[:start] + repaired_results + scaffold[end:],
        inserted_claim_refs=tuple(
            claim.claim_ref
            for claim, _ in placements
            if claim.claim_ref not in existing_refs
        ),
        missing_claim_refs=(),
        role_subsection_claim_refs=tuple(role_subsection_refs),
    )


def missing_scientific_claims_in_results(
    manuscript: str,
    *,
    claims: Sequence[ScientificClaim],
    reader_labels: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return host-authorized claims absent from the final Results prose.

    ``reader_labels`` must be the labels the claims were expanded with; the
    check looks for the sentence the reader actually sees.  Letter case is
    not compared: a variable name opening a sentence is capitalized there.
    """

    span = _results_section_span(manuscript)
    if span is None:
        return tuple(claim.claim_ref for claim in claims)
    start, end = span
    normalized_results = " ".join(
        _NUMERIC_PROVENANCE_FOOTNOTE_RE.sub("", manuscript[start:end]).split()
    ).casefold()
    return tuple(
        claim.claim_ref
        for claim in claims
        if " ".join(
            round_reader_numeric_display(
                claim.render_reader_text(labels=reader_labels)
            )[0].split()
        ).casefold()
        not in normalized_results
    )


# What binding attaches to a host sentence: provenance footnotes and evidence
# citations, as tokens or as resolved links.
_FACT_BINDING_MARK_RE = re.compile(
    r"\[\^claim_\d+\]|\{evidence:[^}\n]+\}|\[[^\]]+\]\(evidence/[^\n)]*\)"
)


def fact_sentence_visible(body: str, sentence: str) -> bool:
    """Whether a host fact sentence reads verbatim in ``body``.

    Hidden text (HTML comments, fenced code) and footnote definitions do not
    count.  The footnotes and evidence citations binding attaches are removed
    first, so the sentence is read as the reader reads it; only spacing is
    normalized.
    """

    visible = re.sub(r"<!--.*?-->|```.*?```", "", body, flags=re.S)
    visible = re.sub(r"^\[\^claim_\d+\]:.*$", "", visible, flags=re.M)
    visible = _FACT_BINDING_MARK_RE.sub("", visible)
    return " ".join(sentence.split()) in " ".join(visible.split())


def fact_sentence_in_results(manuscript: str, sentence: str) -> bool:
    """Whether the Results section the claim check reads shows ``sentence``."""

    span = _results_section_span(manuscript)
    return span is not None and fact_sentence_visible(
        manuscript[span[0] : span[1]], sentence
    )


def _heading_requires_evidence(content: str) -> bool:
    stripped = content.strip()
    if not stripped:
        return False
    semantic = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", stripped, count=1)
    if _contains_scientific_clause(semantic):
        return True
    if _HEADING_RESULT_ASSERTION_RE.search(semantic):
        return True
    if _HEADING_RESULT_CONTEXT_RE.search(semantic) and _HEADING_RESULT_VERB_RE.search(
        semantic
    ):
        return True
    # Versioned clinical or data terms such as ``Sepsis-3`` and ``SOFA-2``
    # identify the study coordinate; their suffix is not a reported numeric
    # result, and neither is a time window.  Any surrounding assertion ("was
    # higher", "20%") remains caught by the unchanged assertion and numeric
    # checks.
    numeric_semantic = _TIME_WINDOW_TERM_RE.sub(
        "", _VERSIONED_TERM_RE.sub("", semantic)
    )
    return bool(
        _HEADING_NUMERIC_RE.search(numeric_semantic)
        and _HEADING_RESULT_CONTEXT_RE.search(semantic)
    )


#: The (section, subsection) headings a host method fact is admitted under.
_METHOD_FACT_PLACES = {
    "cohort": ("## Methods", "### Study design and cohort"),
    "variables": ("## Methods", "### Variables"),
    "limitations": ("## Limitations", ""),
}


def _abstract_section_label(prefix: str, content: str) -> str:
    match = INLINE_SECTION_LABEL_RE.search(prefix) or _ABSTRACT_LABEL_RE.match(content)
    return match.group("label").casefold() if match else ""


@dataclass(frozen=True)
class _ScaffoldScope:
    section: str = ""
    subsection: str = ""
    findings_depth: int | None = None
    in_abstract: bool = False
    abstract_findings: bool = True

    def after_line(self, line: str, kind: str) -> _ScaffoldScope:
        if kind != "heading":
            if self.in_abstract and kind in {"prose", "structural"}:
                label = _abstract_section_label(*_split_markdown_structure_prefix(line))
                if label:
                    return replace(
                        self,
                        abstract_findings=label not in {"background", "methods", "背景", "方法"},
                    )
            return self

        stripped = line.strip()
        prefix, content = _split_markdown_heading_prefix(stripped)
        name = _normalized_heading(content)
        depth = prefix.count("#")
        section, subsection = self.section, self.subsection
        if re.fullmatch(r"##\s+.+", stripped):
            section, subsection = stripped, ""
        elif re.fullmatch(r"###\s+.+", stripped):
            subsection = stripped

        findings_depth = self.findings_depth
        in_abstract = self.in_abstract
        abstract_findings = self.abstract_findings
        if (
            in_abstract and findings_depth is not None and depth > findings_depth
            and name in {"background", "methods", "results", "findings", "conclusion", "conclusions"}
        ):
            abstract_findings = name not in {"background", "methods"}
        elif name in _FINDINGS_HEADINGS:
            findings_depth = depth
            in_abstract = name in {"abstract", "摘要"}
            abstract_findings = True
        elif findings_depth is not None and depth <= findings_depth and name in _CONTEXT_HEADINGS:
            findings_depth = None
            in_abstract = False

        return _ScaffoldScope(section, subsection, findings_depth, in_abstract, abstract_findings)


def _restricted_prose(scope: _ScaffoldScope, prefix: str, content: str) -> bool:
    return bool(
        (scope.findings_depth is not None and (not scope.in_abstract or scope.abstract_findings))
        or _abstract_section_label(prefix, content)
        in {"results", "findings", "conclusion", "conclusions", "结果", "结论"}
        or _CAPTION_LABEL_RE.match(content)
    )


def filter_evidence_bound_scaffold(
    scaffold: str,
    *,
    resolve_claim: ClaimResolver,
    resolve_evidence: EvidenceResolver | None = None,
    method_facts: Sequence[ManuscriptMethodFact] = (),
) -> ScaffoldPolicyResult:
    """Filter unsupported result prose while preserving Markdown structure."""

    removed: list[str] = []
    unsupported_scientific_claims: list[str] = []
    filtered_claims: list[str] = []
    filtered_lines: list[str] = []
    method_lines = {fact.scaffold: fact.section for fact in method_facts}
    executed_spans = frozenset(
        _hour_span(*span) for fact in method_facts for span in fact.executed_hour_spans
    )
    scope = _ScaffoldScope()
    paragraph_restriction: bool | None = None
    for region in manuscript_regions(scaffold):
        block = scaffold[region.start:region.end]
        opaque = region.kind in {"fence", "html"}
        # Complete sentences on separate source lines can be separate logical
        # regions while still belonging to the same Markdown paragraph.
        if region.kind != "prose" or INLINE_SECTION_LABEL_RE.match(block.lstrip()):
            paragraph_restriction = None
        hard_break = region.kind == "prose" and block.endswith(("  ", "\\"))
        if not region.complete:
            unsupported_scientific_claims.append(block)
            filtered_claims.append(block)
            filtered_lines.append("")
            continue
        first_claim, first_line = len(filtered_claims), len(filtered_lines)
        candidate_scope = scope
        for raw_line in block.splitlines() if opaque else (block,):
            line = raw_line.rstrip()
            stripped = line.strip()
            if line in method_lines and (scope.section, scope.subsection) == _METHOD_FACT_PLACES[
                method_lines[line]
            ]:
                filtered_lines.append(line)
                continue
            structure_prefix, content = _split_markdown_structure_prefix(line)
            if not opaque and paragraph_restriction is None:
                candidate_scope = scope.after_line(line, region.kind)
            # A top-level abstract label remains even if its entire body fails admission.
            abstract_label_line = (
                structure_prefix.rstrip()
                if scope.in_abstract and region.kind == "prose"
                and INLINE_SECTION_LABEL_RE.fullmatch(structure_prefix.strip())
                else ""
            )
            if is_method_fact_candidate(line):
                rejected = content.strip() if abstract_label_line else stripped
                unsupported_scientific_claims.append(rejected)
                filtered_claims.append(rejected)
                filtered_lines.append(abstract_label_line)
                continue
            if stripped.startswith(("```", "~~~")) or not stripped:
                filtered_lines.append(line)
                continue
            heading_prefix, heading_content = _split_markdown_heading_prefix(content)
            heading_requires_claim = False
            if heading_prefix:
                name = _normalized_heading(heading_content)
                # A quoted context heading can survive inside the current section.
                quoted_heading = region.kind == "structural" and ">" in structure_prefix
                restricted_heading = (
                    candidate_scope.findings_depth is not None
                    and name not in _RESULT_STRUCTURE_HEADINGS
                    and not ((candidate_scope.in_abstract or quoted_heading) and name in _CONTEXT_HEADINGS)
                    and _CAPTION_LABEL_RE.fullmatch(heading_content) is None
                )
                if not restricted_heading and not _heading_requires_evidence(heading_content):
                    filtered_lines.append(line)
                    continue
                heading_requires_claim = True
                structure_prefix += heading_prefix
                content = heading_content
            if not content.strip():
                filtered_lines.append(line)
                continue
            canonical_line_claim = _canonical_duplicate_claim_token(
                content,
                resolve_claim=resolve_claim,
            )
            if canonical_line_claim is not None:
                content = canonical_line_claim
            elif (
                _SCIENTIFIC_CLAIM_TOKEN_RE.search(content) is not None
                and _SCIENTIFIC_CLAIM_SENTENCE_RE.fullmatch(content.strip()) is None
            ):
                rejected = content.strip()
                unsupported_scientific_claims.append(rejected)
                filtered_claims.append(rejected)
                filtered_lines.append(abstract_label_line)
                continue
            sentences = _split_sentences(content)
            sentence_scope = not opaque and region.kind != "heading"
            kept: list[str] = []
            restricted_line = paragraph_restriction
            for sentence in sentences:
                if paragraph_restriction is None and not kept:
                    leading_content = sentence if sentence_scope else content
                    if sentence_scope:
                        candidate_scope = scope.after_line(
                            structure_prefix + sentence, region.kind,
                        )
                    restricted_line = _restricted_prose(
                        candidate_scope, structure_prefix, leading_content,
                    )
                if _states_unexecuted_window(sentence, executed_spans):
                    # An executed design states the windows the analysis ran on
                    # (exact Methods facts); any other window is not the analysis.
                    rejected = sentence.strip()
                    removed.append(rejected)
                    filtered_claims.append(rejected)
                    continue
                if (
                    len(sentences) == 1
                    and not heading_requires_claim
                    and not _looks_result_like_sentence(sentence)
                    and not _looks_qualitative_scientific_assertion(sentence)
                    and not _reports_numeric_effect(sentence)
                    and not _contains_malformed_authority_placeholder(sentence)
                    and _SCIENTIFIC_CLAIM_TOKEN_RE.search(sentence) is None
                    and (not restricted_line or _neutral_findings_text(sentence))
                ):
                    kept.append(content)
                    break
                literature_background = bool(
                    not restricted_line
                    and _has_nonnumeric_literature_context(sentence)
                    and re.match(
                        r"^(?:Prior|Previous|Published) (?:studies|research|work)\b",
                        sentence, re.I,
                    )
                    and re.search(r"\b(?:our|we|this study|present study)\b", sentence, re.I)
                    is None
                )
                canonical_claim = _canonical_duplicate_claim_token(
                    sentence,
                    resolve_claim=resolve_claim,
                )
                if canonical_claim is not None:
                    sentence = canonical_claim
                if _contains_malformed_authority_placeholder(sentence):
                    rejected = sentence.strip()
                    unsupported_scientific_claims.append(rejected)
                    filtered_claims.append(rejected)
                    continue
                claim_match = _SCIENTIFIC_CLAIM_SENTENCE_RE.fullmatch(sentence.strip())
                if claim_match is not None:
                    if resolve_claim(claim_match.group("ref")) is None:
                        rejected = sentence.strip()
                        unsupported_scientific_claims.append(rejected)
                        filtered_claims.append(rejected)
                        continue
                    kept.append(sentence.strip())
                    continue
                if heading_requires_claim:
                    rejected = sentence.strip()
                    unsupported_scientific_claims.append(rejected)
                    filtered_claims.append(rejected)
                    continue
                if _reports_numeric_effect(sentence) or _SCIENTIFIC_CLAIM_TOKEN_RE.search(
                    sentence
                ) or (
                    _looks_qualitative_scientific_assertion(sentence)
                    and not literature_background
                ) or (
                    restricted_line and not _neutral_findings_text(sentence)
                ):
                    rejected = sentence.strip()
                    unsupported_scientific_claims.append(rejected)
                    filtered_claims.append(rejected)
                    continue
                if _looks_result_like_sentence(sentence):
                    if candidate_scope.section == "## Methods" and _carries_numeric_value(sentence):
                        # Numeric method details are admitted only through an exact
                        # host-registered ManuscriptMethodFact (handled above).
                        # A generic evidence id proves that an artifact exists; it
                        # does not prove that this sentence describes that artifact.
                        # Non-numeric method prose (outcome definitions, missing-
                        # data handling) keeps the registered-evidence route below.
                        rejected = sentence.strip()
                        removed.append(rejected)
                        filtered_claims.append(rejected)
                        continue
                    # Registered evidence may authorize a numeric fact; the later
                    # numeric-provenance gate still binds every value to its exact
                    # owner and refuses foreign or ambiguous citations.  Exact
                    # literature keys may authorize nonnumeric background context,
                    # while numeric literature claims remain fail-closed.  Neither
                    # route bypasses the qualitative scientific-claim gate above.
                    if _has_registered_evidence(
                        sentence,
                        resolve_evidence=resolve_evidence,
                    ) or _has_nonnumeric_literature_context(sentence):
                        kept.append(sentence.strip())
                        continue
                    rejected = sentence.strip()
                    removed.append(rejected)
                    filtered_claims.append(rejected)
                    continue
                kept.append(sentence.strip())
            previous_line = filtered_lines[-1].strip() if filtered_lines else ""
            at_paragraph_start = not previous_line or bool(re.match(r"^#{1,6}\s", previous_line))
            if (
                not opaque and (scope.section, scope.subsection) == ("## Methods", "### Variables")
                and not structure_prefix and at_paragraph_start and kept
            ):
                # The same context rule used by explicit evidence repair also
                # applies to automatic filtering. Never leave a dependent fragment
                # after deleting its opener, invent an antecedent, or cross a line.
                opener_end = content.find(kept[0])
                if opener_end > 0:
                    deletion = contextual_sentence_deletion(content, 0, opener_end)
                    for dependent in deletion.dependent_sentences:
                        if not kept or kept[0] != dependent:
                            break
                        kept.pop(0)
                        removed.append(dependent)
                        filtered_claims.append(dependent)
            kept_content = " ".join(kept)
            filtered_lines.append(
                f"{structure_prefix}{kept_content}" if kept_content else abstract_label_line
            )
        if opaque:
            # Apply the admission checks inside the block without borrowing
            # section state or emitting a partially edited fence or HTML block.
            filtered_lines[first_line:] = [block if len(filtered_claims) == first_claim else ""]
        elif retained_line := filtered_lines[-1]:
            if paragraph_restriction is None:
                # Commit the transition represented by the emitted Markdown,
                # including when only the abstract label survives.
                scope = (
                    candidate_scope if retained_line == line
                    else scope.after_line(retained_line, region.kind)
                )
                if region.kind == "prose":
                    prefix, content = _split_markdown_structure_prefix(retained_line)
                    paragraph_restriction = _restricted_prose(scope, prefix, content)
            if hard_break and not retained_line.endswith("\\"):
                filtered_lines[-1] = retained_line + "  "
        elif paragraph_restriction is not None and not hard_break:
            # A rejected continuation does not insert a new paragraph boundary.
            filtered_lines.pop()
        if hard_break:
            paragraph_restriction = None
    return ScaffoldPolicyResult(
        scaffold="\n".join(filtered_lines).strip() + "\n",
        filtered_sentences=tuple(filtered_claims),
        removed_result_sentences=tuple(removed),
        unsupported_scientific_claim_sentences=tuple(
            unsupported_scientific_claims
        ),
    )


_INTERPRETATION_HEADINGS = frozenset(
    {"discussion", "讨论", "conclusion", "conclusions", "结论"}
)


def expand_scientific_claim_tokens(
    scaffold: str,
    *,
    resolve_claim: ClaimResolver,
    reader_labels: Mapping[str, str] | None = None,
    current_evidence_ids: Optional[set[str]] = None,
) -> ScientificClaimExpansion:
    """Replace complete claim-token sentences with host-rendered prose.

    ``reader_labels`` name the claims' variables for readers; a caller that
    later checks the Results passes the same labels.
    """

    out: list[str] = []
    missing: list[str] = []
    malformed: list[str] = []
    # Discussion and Conclusion interpret a result the Results already state:
    # there the host renders the claim's bounded interpretation, not the
    # result sentence a second time.
    interpretation_depth: int | None = None
    abstract_conclusion = False
    for raw_line in scaffold.splitlines():
        structure_prefix, content = _split_markdown_structure_prefix(raw_line)
        heading_prefix, heading_content = _split_markdown_heading_prefix(content)
        if heading_prefix:
            depth = heading_prefix.count("#")
            name = _normalized_heading(heading_content)
            if name in _INTERPRETATION_HEADINGS:
                interpretation_depth = depth
            elif interpretation_depth is not None and depth <= interpretation_depth:
                interpretation_depth = None
            abstract_conclusion = False
        label = INLINE_SECTION_LABEL_RE.search(structure_prefix)
        if label is not None:
            abstract_conclusion = label.group("label").casefold() in {
                "conclusion", "conclusions", "结论",
            }
        token_match = _SCIENTIFIC_CLAIM_SENTENCE_RE.fullmatch(content.strip())
        if token_match is None:
            if _SCIENTIFIC_CLAIM_TOKEN_RE.search(
                content
            ) or _contains_malformed_authority_placeholder(content):
                malformed.append(content.strip())
            out.append(raw_line)
            continue
        claim_ref = token_match.group("ref")
        claim = resolve_claim(claim_ref)
        if claim is None or (
            current_evidence_ids is not None
            and claim.evidence_id not in current_evidence_ids
        ):
            missing.append(claim_ref)
            out.append(f"{structure_prefix}[scientific claim missing: {claim_ref}]")
            continue
        # Format only this host-rendered reader sentence before numeric binding.
        # Never round the scaffold wholesale: canonical footnotes, evidence IDs
        # and source URLs are provenance, not display values.
        reader_text, _ = round_reader_numeric_display(claim.render_reader_text(
            include_estimate=not (interpretation_depth is not None or abstract_conclusion),
            labels=reader_labels,
        ))
        out.append(
            f"{structure_prefix}{reader_text} "
            f"{{evidence:{claim.evidence_id}}}"
        )
    return ScientificClaimExpansion(
        scaffold="\n".join(out),
        missing_claim_refs=tuple(missing),
        malformed_sentences=tuple(malformed),
    )


__all__ = [
    "SCIENTIFIC_CLAIM_WRITER_RULES",
    "ScaffoldPolicyResult",
    "ScientificClaimExpansion",
    "ScientificClaimPlacement",
    "expand_scientific_claim_tokens",
    "fact_sentence_in_results",
    "fact_sentence_visible",
    "filter_evidence_bound_scaffold",
    "malformed_authority_placeholder_sentences",
    "missing_scientific_claims_in_results",
    "place_scientific_claim_tokens_in_results",
]
