"""Deterministic reader-facing quality audit for bound manuscripts.

The evidence-bound manuscript remains the authoritative audit surface.  This
module derives a cleaner reader view without rewriting scientific prose and
checks a small set of structural and cross-section contracts that do not need
another model call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..authority.reader_numeric_display import (
    OVERPRECISE_READER_DECIMAL_RE,
    round_reader_numeric_display,
)
from ..contracts.manuscript_sentence_context import has_dependent_opener
from .manuscript_baseline import (
    methods_baseline_variables_absent_from_table_one,
    missing_baseline_method_mentions,
)
from .manuscript_figures import ReaderFigureCallout, order_reader_figure_callouts
from .manuscript_finding_classes import (
    REQUIRED_SECTION_INCOMPLETE,
    RESEARCHER_COMPLETION_PLACEHOLDER_RE,
    _BOUND_CLAIM_LITERAL_RE,
)
from .manuscript_result_structure import (
    PRIMARY_RESULT_HEADINGS,
    primary_result_heading,
    required_result_subsections,
)
from .manuscript_surface import (
    READER_INTERNAL_TERMS,
    READER_INTERNAL_TERMS_RE,
    _CLAIM_MARKER_RE,
    _CLAIM_PLACEHOLDER_RE,
    _EVIDENCE_LINK_RE,
    _strip_audit_markup,
    render_reader_manuscript,
)
from ..schema import AnalysisPlan, ResearchContext
from .manuscript_text_primitives import _LITERATURE_CITATION_RE, _has_prose, _sections  # noqa: F401

if TYPE_CHECKING:
    from ..authority.scientific_claims import ScientificClaim
    from .manuscript_tables import ReaderTableCallout

_REQUIRED_SECTIONS: Mapping[str, tuple[str, ...]] = {
    "Abstract": (),
    "Introduction": (),
    "Methods": (
        "Study design and cohort",
        "Variables",
        "Statistical analysis",
        "Software and reproducibility",
    ),
    "Results": (
        "Cohort characteristics",
        "Primary outcome",
        "Primary association",
        "Sensitivity and subgroup analyses",
    ),
    "Discussion": (),
    "Limitations": (),
    "Conclusion": (),
    "Data and code availability": (),
    "Funding": (),
    "Ethics approval": (),
    "Conflicts of interest": (),
    "Supplementary artifact release": (),
}
_ABSTRACT_LABELS = ("Background", "Methods", "Results", "Conclusions")
# Final writer anti-stub checks. The submission-readiness floors are separate.
_REQUIRED_PROSE_FLOORS = {
    "Abstract": 24, "Methods": 24, "Results": 24, "Discussion": 8, "Conclusion": 8,
}
_READER_FACING_SECTIONS = frozenset(
    {
        "Abstract",
        "Introduction",
        "Methods",
        "Results",
        "Discussion",
        "Limitations",
        "Conclusion",
    }
)
_INTERNAL_PHRASES = (
    "analysis role:",
    "bound typed cohort",
    "host-bound",
    "host-materialized",
    "machine digest",
    "source aware analysis set",
)
_INTERNAL_PHRASE_REPLACEMENTS = (
    ("analysis role:", "analysis:"),
    ("bound typed cohort", "analysis cohort"),
    ("host-materialized", "precomputed"),
    ("machine digest", "registered evidence"),
    ("source aware analysis set", "analysis set"),
)
_INTERNAL_TOKEN_REPLACEMENTS = (
    ("table_one", "Table 1"),
    ("publication_figure_contract", "Figure 1"),
    ("reportable_descriptive_results", "descriptive results"),
    ("reportable_secondary_results", "secondary results"),
    ("reportable_survival_results", "survival results"),
    ("outcome_rate", "outcome incidence"),
    ("primary_association", "primary association"),
    ("model_performance", "model performance"),
    ("source_aware_analysis_set", "analysis set"),
)
_NAMED_METRIC_TERMS = (
    "adjusted rand index",
    "ari",
    "area under the receiver operating characteristic curve",
    "auroc",
    "auc",
    "bayesian information criterion",
    "bic",
    "brier score",
    "calibration intercept",
    "calibration slope",
    "c-index",
    "coefficient",
    "hazard ratio",
    "mean difference",
    "odds ratio",
    "risk difference",
    "risk ratio",
    "silhouette",
)
_OVERPRECISE_DECIMAL_RE = OVERPRECISE_READER_DECIMAL_RE
_COMPLETE_CASE = r"\bcomplete[ -]case\b"
_COMPLETE_CASE_ANALYSIS = rf"{_COMPLETE_CASE}\s+(?:sensitivity(?:\s+analys(?:is|es))?|analys(?:is|es)|models?|refits?)\b"
_RESULT_TERM = r"(?:results?|findings?|estimates?|performance|differences?|effects?|associations?|contrasts?)"
# Tie the result to the analysis itself. The population of a primary claim can
# be complete-case even when its estimand (e.g. a robust interval) is unrelated
# to the complete-case sensitivity analysis.
_COMPLETE_CASE_RESULT_REFERENCE_RE = re.compile(
    rf"{_COMPLETE_CASE}(?:\s+sensitivity)?\s+{_RESULT_TERM}\b"
    rf"|\b(?:{_RESULT_TERM}|similar|robust)\s+(?:from|in|of|under|for)\s+(?:(?:a|the|our)\s+)?"
    rf"{_COMPLETE_CASE_ANALYSIS}"
    rf"|{_COMPLETE_CASE_ANALYSIS}(?:\s*,\s*|\s+)(?:(?:the|also|likewise)\s+)?"
    rf"(?:{_RESULT_TERM}|showed|found|yielded|produced|confirmed|supported|suggested|reported|"
    r"demonstrated|provided|agreed|(?:was|were|remained) similar)\b",
    re.I,
)


@dataclass(frozen=True)
class ManuscriptQualityFinding:
    """One stable, owner-attributable writing-quality finding."""

    code: str
    severity: str
    section: str
    message: str
    excerpts: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhysiologicZeroOpenItem:
    code: str
    column: str
    variant_id: str
    exact_zero_n: int | str


def _physiologic_zero_open_items(context: ResearchContext | None) -> tuple[PhysiologicZeroOpenItem, ...]:
    if context is None:
        return ()
    counts = context.cohort.provenance.get("registered_exact_zero_counts")
    if not isinstance(counts, Mapping):
        return ()
    return tuple(
        PhysiologicZeroOpenItem(
            code="REGISTERED_PHYSIOLOGIC_EXACT_ZERO",
            column=variable.name,
            variant_id=variable.source_concept,
            exact_zero_n=count,
        )
        for variable in context.variables
        if variable.source_concept
        and ((count := counts.get(variable.name)) == "suppressed"
             or (type(count) is int and count >= 10 and count % 10 == 0))
    )


@dataclass(frozen=True)
class ManuscriptQualityAudit:
    """Serializable result of the deterministic manuscript audit."""

    schema_version: str
    status: str
    source_sha256: str
    reader_sha256: str
    section_word_counts: Mapping[str, int]
    adjustment_sets: Mapping[str, tuple[str, ...]]
    internal_evidence_link_count: int
    numeric_claim_marker_count: int
    expected_display_labels: tuple[str, ...]
    observed_display_labels: tuple[str, ...]
    findings: tuple[ManuscriptQualityFinding, ...]
    open_items: tuple[PhysiologicZeroOpenItem, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not self.open_items:
            payload.pop("open_items")
        return payload


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()




def _subsections(text: str) -> dict[str, str]:
    matches = list(re.finditer(r"^###\s+([^\n]+?)\s*$", text, flags=re.M))
    return {
        match.group(1).strip(): text[
            match.end() : matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        ].strip()
        for index, match in enumerate(matches)
    }




def _abstract_label_has_prose(abstract: str, label: str) -> bool:
    """Check the label's block, without borrowing prose from another label."""

    match = re.search(
        rf"^\*\*{re.escape(label)}:\*\*(?P<body>.*?)"
        r"(?=^\*\*[^*\n]+:\*\*|^#{1,6}\s|\Z)",
        abstract,
        flags=re.I | re.M | re.S,
    )
    return bool(match and _has_prose(match.group("body")))


def _words(text: str) -> int:
    return len(re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text))


def _completeness_prose(text: str) -> str:
    text = RESEARCHER_COMPLETION_PLACEHOLDER_RE.sub("", text)
    text = re.sub(r"(?ms)(^```.*?^```[^\n]*|^~~~.*?^~~~[^\n]*|<!--.*?-->)", "", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}[ \t].*|\[\^[^\]]+\]:.*)$", "", text)
    text = re.sub(r"(?mi)^\*\*(?:Background|Methods|Results|Conclusions):\*\*[ \t]*", "", text)
    return re.sub(r"(?mi)^\s*(?:See|Reported in|As shown in) (?:Table|Figure) S?\d+[a-z]?\.?\s*$", "", text)


def _section_completeness_findings(
    bound_sections: Mapping[str, str],
    reader_sections: Mapping[str, str],
    analysis_plan: AnalysisPlan | None,
) -> tuple[ManuscriptQualityFinding, ...]:
    findings = []
    for section, floor in _REQUIRED_PROSE_FLOORS.items():
        body = _completeness_prose(reader_sections.get(section, ""))
        body = _LITERATURE_CITATION_RE.sub("", body)
        # Chinese prose has no space-delimited words. Count its visible characters.
        words = _words(body) + len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", body))
        message = ""
        if words < floor:
            message = f"Required section {section!r} is below the minimum of {floor} words of substantive prose."
        elif (
            section == "Results" and analysis_plan is not None
            and primary_result_heading(analysis_plan) == "Model performance"
        ):
            # A single number-bearing sentence can be just the cohort size or an
            # isolated metric. Display ordinals and identifiers are not results.
            bound_body = bound_sections.get(section, "")
            bound = _completeness_prose(bound_body)
            performance = _completeness_prose(_subsections(bound_body).get("Model performance", ""))
            statements = re.split(r"(?<=[.!?。！？])\s+|\n\s*\n", bound)
            numeric_statements = {
                _strip_audit_markup(statement).strip().casefold()
                for statement in statements if _BOUND_CLAIM_LITERAL_RE.search(statement)
            }
            if len(numeric_statements) < 2 or not _BOUND_CLAIM_LITERAL_RE.search(performance):
                message = (
                    "Report at least two distinct evidence-bound numeric result sentences, "
                    "including a registered metric in Model performance."
                )
        if message:
            findings.append(ManuscriptQualityFinding(REQUIRED_SECTION_INCOMPLETE, "error", section, message))
    return tuple(findings)


def repair_section_opening_connectors(manuscript: str) -> str:
    """Remove an unanchored inference connector, without supplying a premise.

    Only the first sentence of Introduction/Discussion is eligible. Interior
    causal reasoning, numeric statements and source citations stay untouched.
    """
    pattern = r"(^## (?:Introduction|Discussion)[ \t]*\n\s*)([^\n.!?]+)"
    def repair(match):
        sentence = re.sub(r"\b(?:therefore|thus|consequently)\b[, ]*", "", match.group(2), count=1, flags=re.I)
        if sentence and match.group(2)[0].isupper():
            sentence = sentence[0].upper() + sentence[1:]
        return match.group(1) + sentence
    return re.sub(pattern, repair, manuscript, flags=re.M)


def _replace_section_body(text: str, section: str, body: str) -> str:
    pattern = re.compile(
        rf"(^##\s+{re.escape(section)}\s*$)(.*?)(?=^##\s+|\Z)",
        flags=re.M | re.S,
    )
    return pattern.sub(
        lambda match: f"{match.group(1)}\n\n{body.strip()}\n\n",
        text,
        count=1,
    )


def _replace_subsection_body(
    text: str,
    section: str,
    subsection: str,
    body: str,
) -> str:
    section_body = _sections(text).get(section)
    if section_body is None:
        return text
    pattern = re.compile(
        rf"(^###\s+{re.escape(subsection)}\s*$)(.*?)(?=^###\s+|\Z)",
        flags=re.M | re.S,
    )
    replaced = pattern.sub(
        lambda match: f"{match.group(1)}\n\n{body.strip()}\n\n",
        section_body,
        count=1,
    )
    if replaced == section_body:
        return text
    return _replace_section_body(text, section, replaced)


def _primary_result_headings(analysis_plan: AnalysisPlan | None) -> tuple[str, ...]:
    """The plan family's primary heading; without a plan, every family's."""

    if analysis_plan is None:
        return PRIMARY_RESULT_HEADINGS
    return (primary_result_heading(analysis_plan),)


def repair_registered_display_callouts(
    manuscript: str,
    *,
    expected_display_labels: Sequence[str],
    analysis_plan: AnalysisPlan | None = None,
    reader_tables: Sequence[ReaderTableCallout] = (),
    reader_figures: Sequence[ReaderFigureCallout] = (),
) -> tuple[str, tuple[Mapping[str, str], ...]]:
    """Add neutral Results callouts only for host-registered displays.

    Every declared reader table and registered figure (main and supplementary)
    is called by the reader's number for it, in its Results subsection, citing
    the registered product it formats.
    """

    repaired = str(manuscript or "")
    existing_subsections = _subsections(_sections(repaired).get("Results", ""))
    primary_heading = next(
        (
            heading for heading in _primary_result_headings(analysis_plan)
            if heading in existing_subsections
        ),
        "Primary association" if analysis_plan is None else primary_result_heading(analysis_plan),
    )
    templates = {
        "Table 1": (
            "Cohort characteristics",
            "See Table 1 {evidence:table_one}.",
        ),
        "Figure 1": (
            primary_heading,
            "See Figure 1 {evidence:publication_figure_contract}.",
        ),
    }
    templates.update(
        (table.label, (table.subsection, f"See {table.label} {{evidence:{table.evidence_id}}}."))
        for table in reader_tables
    )
    templates.update(
        (fig.label, (fig.subsection, f"See {fig.label} {{evidence:{fig.evidence_id}}}."))
        for fig in reader_figures
    )
    repairs: list[Mapping[str, str]] = []
    for raw_label in expected_display_labels:
        label = str(raw_label).strip()
        target = templates.get(label)
        results = _sections(repaired).get("Results")
        if target is None or results is None:
            continue
        if re.search(rf"\b{re.escape(label)}\b", results, flags=re.I):
            continue
        subsection, sentence = target
        sub_map = _subsections(results)
        subsection_body = sub_map.get(subsection)
        if subsection_body is None and label.startswith("Figure ") and sub_map:
            # Fall back to primary heading or last available Results subsection
            # so registered main/supplementary figures are never silently omitted.
            fallback_sub = primary_heading if primary_heading in sub_map else list(sub_map)[-1]
            subsection = fallback_sub
            subsection_body = sub_map[fallback_sub]
        if subsection_body is None:
            continue
        repaired = _replace_subsection_body(
            repaired,
            "Results",
            subsection,
            "\n\n".join(part for part in (subsection_body.strip(), sentence) if part),
        )
        repairs.append(
            {
                "code": "MANUSCRIPT_DISPLAY_CALLOUT_RESTORED",
                "source": "registered_display_authority",
                "label": label,
            }
        )
    return order_reader_figure_callouts(repaired, reader_figures), tuple(repairs)


def remove_empty_optional_subsections(manuscript: str) -> str:
    """Drop only empty, non-required wrappers left by strict prose filtering.

    Required headings stay visible and fail their existing completeness gate.
    No sentence, citation or nonempty scientific content is removed here.
    """

    text = str(manuscript or "")
    headings = list(re.finditer(r"^(#{2,3})[ \t]+([^\n]+?)[ \t]*$", text, re.M))
    current_section = ""
    removals = []
    for index, heading in enumerate(headings):
        name = heading.group(2)
        if heading.group(1) == "##":
            current_section = name
            continue
        if current_section not in _READER_FACING_SECTIONS:
            continue
        if name in _REQUIRED_SECTIONS.get(current_section, ()):
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        if not text[heading.end():end].strip():
            removals.append((heading.start(), end))
    for start, end in reversed(removals):
        text = text[:start] + text[end:]
    return text


def _primary_result_claim_tokens(
    results: str, analysis_plan: AnalysisPlan | None,
) -> list[str]:
    """The host claim tokens of the family's primary Results subsection.

    That subsection answers the question; a cohort claim placed before it is
    not the study's conclusion.  Without it, the whole Results section.
    """

    subsections = _subsections(results)
    primary = next(
        (subsections[heading] for heading in _primary_result_headings(analysis_plan)
         if heading in subsections and _CLAIM_PLACEHOLDER_RE.search(subsections[heading])),
        "",
    )
    return [
        sentence.strip()
        # Placed host tokens are paragraphs without a full stop.
        for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", primary or results)
        if _has_prose(sentence)
        and (
            _CLAIM_PLACEHOLDER_RE.fullmatch(sentence.rstrip(".!?"))
        )
    ]


def _primary_estimate_tokens(
    tokens: Sequence[str], claims: Sequence["ScientificClaim"],
) -> dict[str, str]:
    """The tokens of primary estimates, by claim reference, in Results order.

    A study can answer with several primary estimates: when the
    proportional-hazards test rejects, every interval's hazard ratio is
    primary, and so is every point contrast of a spline model.  A rule
    outcome, such as the test that chose the estimates, is not one.
    """

    by_ref = {claim.claim_ref: claim for claim in claims}
    estimates: dict[str, str] = {}
    for token in tokens:
        ref = _CLAIM_PLACEHOLDER_RE.search(token).group(0)[len("{claim:"):-1]
        claim = by_ref.get(ref)
        if claim is not None and claim.analysis_role == "primary" and claim.rule_outcome is None:
            estimates.setdefault(ref, token)
    return estimates


def _conclusion_claim_tokens(
    tokens: Sequence[str], claims: Sequence["ScientificClaim"],
) -> list[str]:
    """The claim tokens a restored Conclusion states, in Results order.

    The first primary estimate alone states part of the answer as the whole,
    so the Conclusion reads every primary estimate its source reports.
    Without the run's claims, or without a primary estimate, the first token
    stands for the answer.
    """

    return list(_primary_estimate_tokens(tokens, claims).values()) or list(tokens[:1])


def _completed_conclusion(conclusion: str, estimates: Mapping[str, str]) -> str | None:
    """A Conclusion that cites part of the primary estimates, with the rest.

    Each estimate the Writer left out is stated beside the nearest one it
    cites: after the paragraph citing the closest earlier estimate in Results
    order, or before the paragraph citing the first one when none is earlier.
    So the estimates still read in Results order (an interval never precedes
    an earlier one it follows) and the Writer's paragraphs keep their words
    and order.  ``None`` when it cites none of them, or all.
    """

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", conclusion) if part.strip()]
    cited: dict[str, int] = {}
    for index, paragraph in enumerate(paragraphs):
        for match in _CLAIM_PLACEHOLDER_RE.finditer(paragraph):
            cited.setdefault(match.group(0)[len("{claim:"):-1], index)
    order = list(estimates)
    if not any(ref in cited for ref in order) or all(ref in cited for ref in order):
        return None
    before: dict[int, list[str]] = {}
    after: dict[int, list[str]] = {}
    for position, ref in enumerate(order):
        if ref in cited:
            continue
        earlier = [cited[name] for name in order[:position] if name in cited]
        if earlier:
            after.setdefault(earlier[-1], []).append(estimates[ref])
        else:
            later = next(cited[name] for name in order[position + 1:] if name in cited)
            before.setdefault(later, []).append(estimates[ref])
    completed: list[str] = []
    for index, paragraph in enumerate(paragraphs):
        completed += [*before.get(index, ()), paragraph, *after.get(index, ())]
    return "\n\n".join(completed)


def repair_reader_structure_from_existing_prose(
    manuscript: str,
    *,
    analysis_plan: AnalysisPlan | None = None,
    claims: Sequence["ScientificClaim"] = (),
) -> tuple[str, tuple[Mapping[str, str], ...]]:
    """Restore required wrappers using only prose already in the draft.

    With a plan, a restored Conclusion takes its claim from the plan family's
    primary subsection, not from another family's heading the draft also uses.
    With the run's claims it states every primary estimate found there, and a
    Conclusion the Writer wrote that cites part of them gains the rest.
    """

    repaired = str(manuscript or "")
    repairs: list[Mapping[str, str]] = []

    rounded_count = 0
    for section in _READER_FACING_SECTIONS:
        body = _sections(repaired).get(section)
        if body is None:
            continue
        rounded, section_count = round_reader_numeric_display(body)
        rounded_count += section_count
        if rounded != body:
            repaired = _replace_section_body(repaired, section, rounded)
    if rounded_count:
        repairs.append(
            {
                "code": "MANUSCRIPT_NUMERIC_DISPLAY_ROUNDED",
                "source": "existing_evidence_bound_numeric_prose",
                "count": str(rounded_count),
            }
        )

    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    if (
        abstract is not None
        and not _abstract_label_has_prose(abstract, "Conclusions")
        and _abstract_label_has_prose(abstract, "Background")
    ):
        background_match = re.search(
            r"(?mi)^\*\*Background:\*\*\s*(?P<body>[^\n]+)$",
            abstract,
        )
        background_body = (
            background_match.group("body").strip() if background_match else ""
        )
        if re.search(
            r"\b(?:external|independent)\s+validation\b.*\b"
            r"(?:warranted|required|needed)\b",
            background_body,
            flags=re.I,
        ):
            abstract = (
                abstract[: background_match.start()]
                + "**Conclusions:** "
                + background_body
                + abstract[background_match.end() :]
            )
            repaired = _replace_section_body(repaired, "Abstract", abstract)
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_CONCLUSION_RELABELLED",
                    "source": "existing_validation_conclusion_prose",
                }
            )

    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    if abstract is not None and not _abstract_label_has_prose(
        abstract, "Background"
    ):
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", abstract)]
        # An unlabeled paragraph after a label continues that label's block
        # (e.g. an owner-projected Results sentence). Only prose before the
        # first label can be a Background whose label was omitted.
        first_label = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if re.match(
                    r"\*\*(?:Background|Methods|Results|Conclusions):\*\*",
                    paragraph,
                    flags=re.I,
                )
            ),
            len(paragraphs),
        )
        candidate_index = next(
            (
                index
                for index, paragraph in enumerate(paragraphs[:first_label])
                if _has_prose(paragraph) and not paragraph.startswith("#")
            ),
            None,
        )
        if candidate_index is not None:
            paragraphs[candidate_index] = (
                "**Background:** " + paragraphs[candidate_index]
            )
            repaired = _replace_section_body(
                repaired,
                "Abstract",
                "\n\n".join(paragraphs),
            )
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_LABEL_RESTORED",
                    "source": "existing_abstract_prose",
                }
            )

    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    if abstract is not None and not _abstract_label_has_prose(
        abstract, "Background"
    ):
        introduction = section_map.get("Introduction", "")
        candidate = next(
            (
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", introduction)
                if _has_prose(sentence)
                and (
                    "{evidence:" in sentence
                    or "{claim:" in sentence
                    or _EVIDENCE_LINK_RE.search(sentence) is not None
                    or _LITERATURE_CITATION_RE.search(sentence) is not None
                )
            ),
            None,
        )
        if candidate is not None:
            populated = re.sub(
                r"^\*\*Background:\*\*[^\n]*$",
                lambda _match: f"**Background:** {candidate}",
                abstract,
                count=1,
                flags=re.I | re.M,
            )
            if populated == abstract:
                populated = f"**Background:** {candidate}\n\n{abstract.lstrip()}"
            repaired = _replace_section_body(repaired, "Abstract", populated)
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_BACKGROUND_RESTORED",
                    "source": "existing_introduction_evidence_sentence",
                }
            )

    section_map = _sections(repaired)
    results = section_map.get("Results")
    if results is not None:
        subsections = _subsections(results)
        primary_outcome = subsections.get("Primary outcome")
        primary_association = subsections.get("Primary association", "")
        if primary_outcome is not None and not _has_prose(primary_outcome):
            candidate = next(
                (
                    sentence.strip()
                    for sentence in re.split(
                        r"(?<=[.!?])\s+|\n\s*\n", primary_association
                    )
                    if _has_prose(sentence)
                    and (
                        "{evidence:" in sentence
                        or "{claim:" in sentence
                        or _EVIDENCE_LINK_RE.search(sentence) is not None
                    )
                ),
                None,
            )
            if candidate is not None:
                repaired = _replace_subsection_body(
                    repaired,
                    "Results",
                    "Primary outcome",
                    candidate,
                )
                repairs.append(
                    {
                        "code": "MANUSCRIPT_PRIMARY_OUTCOME_RESTORED",
                        "source": "existing_primary_association_evidence_sentence",
                    }
                )

    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    if abstract is not None and not _abstract_label_has_prose(abstract, "Results"):
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", abstract)]
        methods_index = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if paragraph.casefold().startswith("**methods:**")
            ),
            None,
        )
        conclusions_index = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if paragraph.casefold().startswith("**conclusions:**")
            ),
            len(paragraphs),
        )
        unlabeled_index = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if methods_index is not None
                and methods_index < index < conclusions_index
                and _has_prose(paragraph)
                and not re.match(r"\*\*[A-Za-z ]+:\*\*", paragraph)
            ),
            None,
        )
        if unlabeled_index is not None:
            paragraphs[unlabeled_index] = "**Results:** " + paragraphs[unlabeled_index]
            repaired = _replace_section_body(
                repaired,
                "Abstract",
                "\n\n".join(paragraphs),
            )
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_RESULTS_RELABELED",
                    "source": "existing_post_methods_abstract_prose",
                }
            )

    section_map = _sections(repaired)
    conclusion = section_map.get("Conclusion")
    # A claim token is already the interpretation the caveat lacks. The audit
    # markup strip removes tokens, so test for them first; otherwise every
    # call would prepend the same claim again.
    conclusion_caveat_only = (
        bool(conclusion)
        and _CLAIM_PLACEHOLDER_RE.search(conclusion) is None
        and bool(re.fullmatch(
            r"Independent validation is required\s*\.?",
            _strip_audit_markup(conclusion or "").strip(), flags=re.I,
        ))
    )
    if conclusion is not None and (not _has_prose(conclusion) or conclusion_caveat_only):
        tokens = _primary_result_claim_tokens(section_map.get("Results", ""), analysis_plan)
        if tokens:
            candidate = "\n\n".join(_conclusion_claim_tokens(tokens, claims))
            if conclusion_caveat_only:
                candidate = f"{candidate}\n\n{conclusion.strip()}"
            repaired = _replace_section_body(repaired, "Conclusion", candidate)
            repairs.append(
                {
                    "code": "MANUSCRIPT_CONCLUSION_RESTORED",
                    "source": "existing_results_claim_token",
                }
            )
    elif conclusion:
        # A Conclusion the Writer wrote can cite part of the answer: when the
        # PH test rejects, its first interval alone states days 0 to 7 as the
        # whole result.  It gains the primary estimates it leaves out.
        completed = _completed_conclusion(conclusion, _primary_estimate_tokens(
            _primary_result_claim_tokens(section_map.get("Results", ""), analysis_plan), claims,
        ))
        if completed is not None:
            repaired = _replace_section_body(repaired, "Conclusion", completed)
            repairs.append(
                {
                    "code": "MANUSCRIPT_CONCLUSION_COMPLETED",
                    "source": "existing_results_claim_token",
                }
            )

    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    if abstract is not None and not _abstract_label_has_prose(abstract, "Conclusions"):
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", abstract)]
        results_index = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if paragraph.casefold().startswith("**results:**")
            ),
            None,
        )
        unlabeled_index = next(
            (
                index
                for index in range(len(paragraphs) - 1, -1, -1)
                if results_index is not None
                and index > results_index
                and _has_prose(paragraphs[index])
                and not re.match(r"\*\*[A-Za-z ]+:\*\*", paragraphs[index])
            ),
            None,
        )
        if unlabeled_index is not None:
            paragraphs[unlabeled_index] = (
                "**Conclusions:** " + paragraphs[unlabeled_index]
            )
            repaired = _replace_section_body(
                repaired,
                "Abstract",
                "\n\n".join(paragraphs),
            )
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_CONCLUSIONS_RELABELED",
                    "source": "existing_post_results_abstract_prose",
                }
            )

    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    abstract_conclusion = _abstract_blocks(abstract or "").get("conclusions", "")
    caveat_only = _CLAIM_PLACEHOLDER_RE.search(abstract_conclusion) is None and bool(re.fullmatch(
        r"Independent validation is required\s*\.?",
        _strip_audit_markup(abstract_conclusion).strip(), flags=re.I,
    ))
    if abstract is not None and (
        not _abstract_label_has_prose(abstract, "Conclusions") or caveat_only
    ):
        conclusion = section_map.get("Conclusion", "")
        # Do not fill an interpretation gap by copying a numeric Results
        # sentence. Only reuse an existing complete Conclusion claim.
        source = conclusion
        candidates = tuple(
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", source)
                if _has_prose(sentence)
                and (
                    _CLAIM_PLACEHOLDER_RE.fullmatch(sentence.rstrip(".!?"))
                )
        )
        if candidates:
            candidate = "\n\n".join(dict.fromkeys(candidates))
            populated = re.sub(
                r"(\*\*Conclusions:\*\*)[\s\S]*\Z" if caveat_only else
                r"(\*\*Conclusions:\*\*)\s*(?=\n\s*\n|\Z)",
                lambda match: f"{match.group(1)}\n\n{candidate}" +
                ("\n\n" + abstract_conclusion.strip() if caveat_only else ""),
                abstract,
                count=1,
                flags=re.I,
            )
            if populated != abstract:
                repaired = _replace_section_body(repaired, "Abstract", populated)
                repairs.append(
                    {
                        "code": "MANUSCRIPT_ABSTRACT_CONCLUSIONS_RESTORED",
                        "source": "existing_conclusion_claim_token",
                    }
                )
    return repaired, tuple(repairs)


def _upsert_abstract_label(
    abstract: str,
    label: str,
    body: str,
    *,
    multiline: bool = False,
    replace_caveat: bool = False,
    replace_body: bool = False,
) -> str:
    """Populate an existing empty Abstract label or insert it in canonical order."""

    sep = "\n\n" if multiline else " "
    pattern = re.compile(
        rf"(^\*\*{re.escape(label)}:\*\*)(?P<existing>.*?)(?=^\*\*[^*\n]+:\*\*|^#{1,6}\s|\Z)",
        flags=re.I | re.M | re.S,
    )
    match = pattern.search(abstract)
    if match is not None:
        existing = match.group("existing").strip()
        if existing and not (replace_caveat or replace_body):
            return abstract
        replacement_tail = f"{sep}{body.strip()}" + (
            f"\n\n{existing}" if replace_caveat and existing else ""
        )
        suffix = "\n\n" if match.end() < len(abstract) else ""
        return (
            abstract[: match.start()]
            + f"{match.group(1)}{replacement_tail}{suffix}"
            + abstract[match.end() :].lstrip("\n")
        ).strip()

    block = f"**{label}:**{sep}{body.strip()}"
    order = _ABSTRACT_LABELS
    target_index = order.index(label) if label in order else len(order)
    for following in order[target_index + 1 :]:
        next_match = re.search(
            rf"(?mi)^\*\*{re.escape(following)}:\*\*",
            abstract,
        )
        if next_match is not None:
            prefix = abstract[: next_match.start()].rstrip()
            rest = abstract[next_match.start() :].lstrip("\n")
            return (f"{prefix}\n\n{block}\n\n{rest}" if prefix else f"{block}\n\n{rest}").strip()
    trimmed = abstract.rstrip()
    return f"{trimmed}\n\n{block}".strip() if trimmed else block


def fill_descriptive_baseline_conclusion(
    manuscript: str,
    *,
    allow_descriptive_baseline_conclusion: bool = False,
) -> tuple[str, tuple[Mapping[str, str], ...]]:
    """Fill an empty or caveat-only Conclusion for verified baseline-only studies.

    Uses only the policy-admitted neutral organization sentence from
    ``RESULT_ORGANIZATION_SENTENCES`` and never fires unless explicitly gated
    on verified descriptive/baseline study evidence with no inferential claims.
    """

    if not allow_descriptive_baseline_conclusion:
        return manuscript, ()
    from ..authority.manuscript_claim_policy import RESULT_ORGANIZATION_SENTENCES

    repaired = str(manuscript or "")
    conclusion = _sections(repaired).get("Conclusion")
    if conclusion is None or _CLAIM_PLACEHOLDER_RE.search(conclusion) is not None:
        return repaired, ()
    stripped = _strip_audit_markup(conclusion).strip()
    caveat_only = bool(
        stripped
        and re.fullmatch(
            r"Independent validation is required\s*\.?",
            stripped,
            flags=re.I,
        )
    )
    if _has_prose(conclusion) and not caveat_only:
        return repaired, ()
    sentence = RESULT_ORGANIZATION_SENTENCES[0]
    body = f"{sentence}\n\n{conclusion.strip()}" if caveat_only else sentence
    repaired = _replace_section_body(repaired, "Conclusion", body)
    return repaired, (
        {
            "code": "MANUSCRIPT_CONCLUSION_HOST_FILLED",
            "section": "Conclusion",
            "source": "policy_admitted_baseline_scope_sentence",
        },
    )


def fill_missing_abstract_labels_from_bound_sections(
    manuscript: str,
    *,
    primary_result_facts: Sequence[Any] = (),
    allow_descriptive_baseline_conclusion: bool = False,
) -> tuple[str, tuple[Mapping[str, str], ...]]:
    """Deterministically fill missing or empty Abstract labels from bound sections.

    Preserves all existing prose and binding tokens, enforces STRICT evidence
    and neutral-findings rules for every copied sentence, and inserts omitted
    label headers in canonical order (`Background`, `Methods`, `Results`,
    `Conclusions`). Fails closed when no bound sentence or verified fact exists.
    """

    from ..authority.manuscript_claim_policy import (
        RESULT_ORGANIZATION_SENTENCES,
        _carries_numeric_value,
        _looks_qualitative_scientific_assertion,
        _looks_result_like_sentence,
        _neutral_findings_text,
    )

    repaired = str(manuscript or "")
    repairs: list[Mapping[str, str]] = []
    section_map = _sections(repaired)
    abstract = section_map.get("Abstract")
    if abstract is None:
        return repaired, ()

    def _has_citation(sentence: str) -> bool:
        return (
            "{evidence:" in sentence
            or "{claim:" in sentence
            or _EVIDENCE_LINK_RE.search(sentence) is not None
            or _LITERATURE_CITATION_RE.search(sentence) is not None
        )

    def _is_bare_callout(sentence: str) -> bool:
        visible = _strip_audit_markup(sentence).strip()
        stripped = re.sub(
            r"\b(?:See|Reported in|As shown in)\s+(?:Figure|Table)\s+[A-Z]?\d+[a-z]?\s*[.!]?",
            "",
            visible,
            flags=re.I,
        )
        return not _has_prose(stripped)

    # 1. Background
    if not _abstract_label_has_prose(abstract, "Background"):
        intro = section_map.get("Introduction", "")
        candidate = next(
            (
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", intro)
                if _has_prose(sentence)
                and _has_citation(sentence)
                and not _looks_qualitative_scientific_assertion(sentence)
                and not _carries_numeric_value(sentence)
            ),
            None,
        )
        if candidate is not None:
            abstract = _upsert_abstract_label(abstract, "Background", candidate)
            repaired = _replace_section_body(repaired, "Abstract", abstract)
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_BACKGROUND_HOST_FILLED",
                    "section": "Abstract",
                    "source": "bound_introduction_sentence",
                }
            )

    # 2. Methods
    if not _abstract_label_has_prose(abstract, "Methods"):
        methods_body = section_map.get("Methods", "")
        methods_subs = _subsections(methods_body)
        ordered_blocks = [
            methods_subs.get(name, "")
            for name in ("Study design and cohort", "Statistical analysis", "Variables")
        ]
        if not any(ordered_blocks):
            ordered_blocks = [methods_body]
        candidate = None
        for block in ordered_blocks:
            for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", block):
                cleaned = sentence.strip()
                if not cleaned or cleaned.startswith("#") or not _has_prose(cleaned):
                    continue
                if has_dependent_opener(_strip_audit_markup(cleaned)):
                    continue
                if _carries_numeric_value(cleaned):
                    continue
                if _looks_qualitative_scientific_assertion(cleaned):
                    continue
                if _looks_result_like_sentence(cleaned) and not (
                    "{evidence:" in cleaned or _EVIDENCE_LINK_RE.search(cleaned) is not None
                ):
                    continue
                candidate = cleaned
                break
            if candidate is not None:
                break
        if candidate is not None:
            abstract = _upsert_abstract_label(abstract, "Methods", candidate)
            repaired = _replace_section_body(repaired, "Abstract", abstract)
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_METHODS_HOST_FILLED",
                    "section": "Abstract",
                    "source": "bound_methods_sentence",
                }
            )

    # 3. Results
    if not _abstract_label_has_prose(abstract, "Results"):
        candidate = None
        is_claim = False
        for fact in primary_result_facts or ():
            eid = str(getattr(fact, "evidence_id", "") or "").strip()
            fact_text = str(
                getattr(fact, "abstract_text", None) or getattr(fact, "text", "") or ""
            ).strip()
            if not eid or not fact_text:
                continue
            formatted = f"{fact_text} {{evidence:{eid}}}."
            if _neutral_findings_text(formatted):
                candidate = formatted
                break
        if candidate is None:
            results_body = section_map.get("Results", "")
            results_subs = _subsections(results_body)
            ordered_results = [
                *(results_subs[name] for name in ("Cohort characteristics", *PRIMARY_RESULT_HEADINGS) if name in results_subs),
                *(body for name, body in results_subs.items() if name not in {"Cohort characteristics", *PRIMARY_RESULT_HEADINGS}),
            ] or [results_body]
            for block in ordered_results:
                for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", block):
                    cleaned = sentence.strip()
                    if not cleaned or cleaned.startswith("#") or not _has_prose(cleaned):
                        continue
                    if _CLAIM_PLACEHOLDER_RE.fullmatch(cleaned.rstrip(".!?")):
                        candidate = cleaned
                        is_claim = True
                        break
                    if _is_bare_callout(cleaned):
                        continue
                    if not ("{evidence:" in cleaned or _EVIDENCE_LINK_RE.search(cleaned) is not None):
                        continue
                    if not _neutral_findings_text(cleaned):
                        continue
                    candidate = cleaned
                    break
                if candidate is not None:
                    break
        if candidate is not None:
            abstract = _upsert_abstract_label(abstract, "Results", candidate, multiline=is_claim)
            repaired = _replace_section_body(repaired, "Abstract", abstract)
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_RESULTS_HOST_FILLED",
                    "section": "Abstract",
                    "source": "verified_primary_result_fact" if primary_result_facts else "bound_results_sentence",
                }
            )

    # 4. Conclusions
    abstract_conclusion = _abstract_blocks(abstract).get("conclusions", "")
    caveat_only = _CLAIM_PLACEHOLDER_RE.search(abstract_conclusion) is None and bool(
        re.fullmatch(
            r"Independent validation is required\s*\.?",
            _strip_audit_markup(abstract_conclusion).strip(),
            flags=re.I,
        )
    )
    if not _abstract_label_has_prose(abstract, "Conclusions") or caveat_only:
        conclusion_body = section_map.get("Conclusion", "")
        results_norm = re.sub(
            r"\s+", " ", _strip_audit_markup(section_map.get("Results", "")),
        ).casefold()
        claim_candidates = tuple(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", conclusion_body)
            if _has_prose(sentence) and _CLAIM_PLACEHOLDER_RE.fullmatch(sentence.rstrip(".!?"))
        )
        if claim_candidates:
            abstract = _upsert_abstract_label(
                abstract,
                "Conclusions",
                "\n\n".join(dict.fromkeys(claim_candidates)),
                multiline=True,
                replace_caveat=caveat_only,
            )
            repaired = _replace_section_body(repaired, "Abstract", abstract)
            repairs.append(
                {
                    "code": "MANUSCRIPT_ABSTRACT_CONCLUSIONS_HOST_FILLED",
                    "section": "Abstract",
                    "source": "existing_conclusion_claim_token",
                }
            )
        else:
            neutral_candidate = next(
                (
                    sentence.strip()
                    for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", conclusion_body)
                    if _has_prose(sentence)
                    and not re.fullmatch(
                        r"Independent validation is required\s*\.?",
                        _strip_audit_markup(sentence).strip(),
                        flags=re.I,
                    )
                    and _neutral_findings_text(sentence)
                    and re.sub(r"\s+", " ", _strip_audit_markup(sentence)).strip(" .").casefold()
                    not in results_norm
                ),
                None,
            )
            if neutral_candidate is None and allow_descriptive_baseline_conclusion:
                neutral_candidate = RESULT_ORGANIZATION_SENTENCES[0]
            if neutral_candidate is not None:
                abstract = _upsert_abstract_label(
                    abstract,
                    "Conclusions",
                    neutral_candidate,
                    replace_caveat=caveat_only,
                )
                repaired = _replace_section_body(repaired, "Abstract", abstract)
                repairs.append(
                    {
                        "code": "MANUSCRIPT_ABSTRACT_CONCLUSIONS_HOST_FILLED",
                        "section": "Abstract",
                        "source": "bound_conclusion_or_baseline_scope_sentence",
                    }
                )

    return repaired, tuple(repairs)


_ADJUSTMENT_SET_QUALIFIER = (
    r"(?:exact|full|complete|same|prespecified|pre-specified|declared|sealed|following)"
)
_ADJUSTMENT_SET_NOUN = r"(?:covariates|variables|confounders)"
# A phrase that names the set before listing it ("the exact set of", "the
# prespecified covariates", "the following covariates:") is not a covariate.
_ADJUSTMENT_SET_DESCRIPTOR_RE = re.compile(
    rf"^(?:the\s+)?(?:{_ADJUSTMENT_SET_QUALIFIER}\s+)*"
    rf"(?:(?:set|list)\s+of\s+(?:(?:the\s+)?(?:{_ADJUSTMENT_SET_QUALIFIER}\s+)*"
    rf"{_ADJUSTMENT_SET_NOUN}\b\s*)?|{_ADJUSTMENT_SET_NOUN}\b)\s*:?\s*",
    re.I,
)


def _normalise_adjustment_set(
    raw: str,
    reader_display_labels: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    cleaned = _strip_audit_markup(raw).replace("`", "")
    labels = {
        str(label).strip(): str(key).strip()
        for key, label in dict(reader_display_labels or {}).items()
        if str(label).strip() and str(key).strip()
    }
    replacements: dict[str, str] = {}
    for label, key in labels.items():
        replacements[label] = key
        for prefix in ("the ", "patient "):
            if label.casefold().startswith(prefix):
                replacements[label[len(prefix) :]] = key
    for label, key in sorted(replacements.items(), key=lambda item: -len(item[0])):
        cleaned = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(label)}(?![A-Za-z0-9_])",
            key,
            cleaned,
            flags=re.I,
        )
    # A stated exclusion ("..., without X adjustment", "..., excluding X") names what the model
    # did NOT adjust for; it never belongs to the adjustment set.
    cleaned = re.split(
        r",?\s+(?:without|excluding|but\s+not|with\s+no)\s+(?!additional\b)",
        cleaned,
        maxsplit=1,
        flags=re.I,
    )[0]
    cleaned = re.split(
        r",?\s+with no additional (?:covariates|variables|adjustment terms)\b",
        cleaned,
        maxsplit=1,
        flags=re.I,
    )[0]
    # Model implementation clauses can follow the covariate list without
    # becoming adjustment variables themselves.
    cleaned = re.split(
        r",?\s+(?:we\s+)?used\s+(?:patient[- ])?cluster[- ]robust\s+"
        r"variance\s+estimation\b",
        cleaned,
        maxsplit=1,
        flags=re.I,
    )[0]
    cleaned = re.split(
        r",?\s+(?:and\s+)?began\s+at\s+(?:the\s+)?\d+-hour\s+landmark\b",
        cleaned,
        maxsplit=1,
        flags=re.I,
    )[0]
    cleaned = _ADJUSTMENT_SET_DESCRIPTOR_RE.sub("", cleaned.strip(), count=1)
    cleaned = re.sub(r"\[@[^\]]+\]", "", cleaned)
    cleaned = re.sub(r"\band\b", ",", cleaned, flags=re.I)
    values: list[str] = []
    for part in cleaned.split(","):
        value = re.sub(r"^(?:the\s+)?", "", part.strip(), flags=re.I)
        value = re.sub(r"\s+", " ", value).strip(" .;:").casefold()
        value = re.sub(r"_(?:first|last|max|mean|median|min)$", "", value)
        value = re.sub(
            r"\b(?:comorbidity|index|patient|score)\b",
            "",
            value,
        )
        value = re.sub(r"\s+", " ", value).strip()
        if value and value not in values:
            values.append(value)
    return tuple(sorted(values))


_EMPTY_ADJUSTMENT_CLAUSE_RE = re.compile(
    r"^(?:none|nothing|empty|absent|omitted|unadjusted|not\s+applicable|n/a|"
    r"no\s+(?:covariates?|variables?|confounders?|adjustment|model|terms?)|"
    r"not\s+(?:performed|applied|included|used|undertaken|conducted|adjusted))\b|"
    r"\b(?:was|were)\s+not\s+(?:performed|applied|included|used|undertaken|conducted|fitted|estimated|adjusted)\b|"
    r"^(?:included|used|applied|performed|specified|declared|fitted|estimated|required)(?:\s+in\b.*)?$",
    re.I,
)
_EMPTY_ADJUSTMENT_TOKENS = frozenset({
    "none",
    "nothing",
    "empty",
    "absent",
    "omitted",
    "unadjusted",
    "not applicable",
    "n/a",
    "no covariates",
    "no variables",
    "no confounders",
    "no adjustment",
})


def _is_empty_or_negated_adjustment_clause(raw: str) -> bool:
    cleaned = re.sub(r"\s+", " ", _strip_audit_markup(raw).replace("`", "")).strip(" .;:")
    if not cleaned:
        return True
    if _EMPTY_ADJUSTMENT_CLAUSE_RE.search(cleaned):
        return True
    return cleaned.casefold() in _EMPTY_ADJUSTMENT_TOKENS


def _is_unadjusted_descriptive_plan(analysis_plan: AnalysisPlan | None) -> bool:
    if analysis_plan is None:
        return False
    if primary_result_heading(analysis_plan) != "Descriptive results":
        return False
    for step in getattr(analysis_plan, "steps", ()) or ():
        for req in getattr(step, "model_requirements", ()) or ():
            if getattr(req, "covariates", None):
                return False
    return True


def _adjustment_sets(
    sections: Mapping[str, str],
    reader_display_labels: Mapping[str, str] | None = None,
) -> dict[str, tuple[str, ...]]:
    found: dict[str, tuple[str, ...]] = {}
    methods = _strip_audit_markup(sections.get("Methods", ""))
    method_patterns = (
        r"(?<!\bno\s)(?<!\bwithout\s)\badjustment covariates were\s+([^.;\n]+)",
        r"(?<!\bno\s)\badjustment set (?:comprised|included|was)\s+([^.;\n]+)",
        r"(?<!\bno\s)\bmodel was adjusted for\s+([^.;\n]+)",
    )
    method_sets = {
        _normalise_adjustment_set(match.group(1), reader_display_labels)
        for pattern in method_patterns
        for match in re.finditer(pattern, methods, flags=re.I)
        if not _is_empty_or_negated_adjustment_clause(match.group(1))
    }
    method_sets.discard(())
    if len(method_sets) == 1:
        found["Methods"] = next(iter(method_sets))

    results = _strip_audit_markup(sections.get("Results", ""))
    result_sets = {
        _normalise_adjustment_set(match.group(1), reader_display_labels)
        for match in re.finditer(
            r"(?<!\bno\s)(?<!\bwithout\s)(?<!\bnot\s)\bafter adjustment for\s+([^.;\n]+?),\s+[^,.;\n]+?\s+"
            r"(?:was|were|had|showed)\b",
            results,
            flags=re.I,
        )
        if not _is_empty_or_negated_adjustment_clause(match.group(1))
    }
    result_sets.update(
        _normalise_adjustment_set(match.group(1), reader_display_labels)
        for match in re.finditer(
            r",\s+(?<!\bwithout\s)after adjustment for\s+([^.;\n]+)",
            results,
            flags=re.I,
        )
        if not _is_empty_or_negated_adjustment_clause(match.group(1))
    )
    result_sets.discard(())
    if len(result_sets) == 1:
        found["Results"] = next(iter(result_sets))
    return found


def _internal_excerpts(section_text: str) -> tuple[str, ...]:
    # Literature keys and evidence metadata are audit syntax rather than
    # reader prose.  Remove them before scanning so a legitimate citation key
    # such as ``johnson_mimiciv_2023`` is not mistaken for a leaked runtime
    # variable.  Any snake_case token left in the visible prose is an
    # implementation identifier and must be rewritten by the section owner.
    visible_text = _LITERATURE_CITATION_RE.sub("", _strip_audit_markup(section_text))
    excerpts: list[str] = []
    seen_bare: set[str] = set()
    for match in re.finditer(
        r"`([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+)`", visible_text
    ):
        bare = match.group(1)
        if bare not in seen_bare:
            seen_bare.add(bare)
            excerpts.append(match.group(0))
    for match in re.finditer(
        r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b", visible_text
    ):
        token = match.group(0)
        if token not in seen_bare:
            seen_bare.add(token)
            excerpts.append(token)
    lowered = visible_text.casefold()
    for phrase in _INTERNAL_PHRASES:
        if phrase in lowered:
            excerpts.append(phrase)
    excerpts.extend(
        re.sub(r"[\s-]+", " ", match.group(0).lower()).removesuffix(" grid").removesuffix("s")
        for match in READER_INTERNAL_TERMS_RE.finditer(visible_text)
    )
    return tuple(dict.fromkeys(excerpts))


def repair_reader_internal_phrases(
    manuscript: str,
    *,
    reader_display_labels: Mapping[str, str] | None = None,
    manuscript_language: str = "en",
) -> tuple[str, tuple[dict[str, str], ...]]:
    """Replace a small closed set of engineering phrases with reader prose.

    These substitutions do not change a variable, method, number, contrast, or
    evidence reference.  They therefore belong to the deterministic renderer,
    not to another model retry.  Unknown raw identifiers remain fail-closed and
    continue to require a section-owner rewrite.
    """

    repaired = str(manuscript or "")
    repairs: list[dict[str, str]] = []
    patterns = (
        *((re.escape(source), label) for source, label in _INTERNAL_PHRASE_REPLACEMENTS),
        *((rf"\b{source}\b", label) for source, label in READER_INTERNAL_TERMS),
    )
    for pattern, reader_facing in patterns:
        matches = list(re.finditer(pattern, repaired, flags=re.I))
        count = len(matches)
        if not count:
            continue
        repaired = re.sub(pattern, reader_facing, repaired, flags=re.I)
        repairs.append(
            {
                "code": "MANUSCRIPT_INTERNAL_PHRASE_REPLACED",
                "source": matches[0][0],
                "replacement": reader_facing,
                "count": str(count),
            }
        )
    for internal, reader_facing in _INTERNAL_TOKEN_REPLACEMENTS:
        pattern = re.compile(rf"`{re.escape(internal)}`", flags=re.I)
        count = len(pattern.findall(repaired))
        if not count:
            continue
        repaired = pattern.sub(reader_facing, repaired)
        repairs.append(
            {
                "code": "MANUSCRIPT_INTERNAL_TOKEN_REPLACED",
                "source": internal,
                "replacement": reader_facing,
                "count": str(count),
            }
        )
    labels = {
        str(key).strip(): " ".join(str(value).split())
        for key, value in dict(reader_display_labels or {}).items()
        if str(key).strip()
        and " ".join(str(value).split())
        and str(key).strip() != " ".join(str(value).split())
    }
    if str(manuscript_language or "en").lower().startswith("en"):
        # Planner display labels follow the UI/question locale, while the
        # manuscript may intentionally be English.  Never mechanically inject
        # a CJK UI label into English prose; the Writer is responsible for the
        # semantics-preserving translation it was explicitly prompted to use.
        labels = {
            key: value
            for key, value in labels.items()
            if not re.search(r"[\u3400-\u9fff]", value)
        }
    if labels:
        # Claim/evidence/literature tokens are immutable audit syntax. Replace
        # planner-authorized variable and level names only in visible prose.
        audit_token = re.compile(
            r"\{(?:evidence|claim):[^}\n]+\}|\[@[^\]\n]+\]"
        )
        pieces = audit_token.split(repaired)
        tokens = audit_token.findall(repaired)
        # Match ready labels before any shorter key they contain. A single
        # pass cannot recursively expand its own output (e.g. age inside
        # "Patient age in years"), and repeated rendering is idempotent.
        terms = [(value, None) for value in set(labels.values())]
        terms.extend((key, key) for key in labels)
        terms.sort(key=lambda item: (-len(item[0]), item[0], item[1] is not None))
        branches = [
            f"(?P<label_{index}>{'(?i:' + re.escape(term) + ')' if key is None else re.escape(term)})"
            for index, (term, key) in enumerate(terms)
        ]
        pattern = re.compile(
            r"(?<![A-Za-z0-9_])`?(?:" + "|".join(branches) + r")`?(?![A-Za-z0-9_])"
        )
        counts = dict.fromkeys(labels, 0)

        from .manuscript_surface import collapse_repeated_label_prefix, in_sentence_label

        def replace_label(match: re.Match[str]) -> str:
            key = terms[int(match.lastgroup.removeprefix("label_"))][1]
            if key is None:
                return match.group(0)
            counts[key] += 1
            # A label opening a sentence, line or table cell keeps its
            # heading capital; inside a sentence it reads in lower case.
            before = match.string[:match.start()].rstrip(" \t*_`\"“(")
            if not before or before[-1] in ".!?:\n-|":
                return labels[key]
            return in_sentence_label(labels[key])

        pieces = [pattern.sub(replace_label, piece) for piece in pieces]

        for index, piece in enumerate(pieces):
            pieces[index], prefix_repairs = collapse_repeated_label_prefix(piece, labels.values())
            repairs.extend(prefix_repairs)
        repaired = "".join(
            part + (tokens[index] if index < len(tokens) else "")
            for index, part in enumerate(pieces)
        )
        for key, count in counts.items():
            if count:
                repairs.append(
                    {
                        "code": "MANUSCRIPT_READER_DISPLAY_LABEL_APPLIED",
                        "source": key,
                        "replacement": labels[key],
                        "count": str(count),
                    }
                )
    return repaired, tuple(repairs)


def repair_incompatible_reader_labels(
    manuscript: str,
    *,
    reader_display_labels: Mapping[str, str] | None = None,
    manuscript_language: str = "en",
) -> tuple[str, tuple[dict[str, str], ...]]:
    """Retain source-bound clinical meanings when translation is unavailable.

    An English paragraph with a verified Chinese label is preferable to losing
    its endpoint or group definition. Report the language boundary for review;
    never replace a clinical label by an anonymous category or raw column key.
    """

    repaired = str(manuscript or "")
    if not str(manuscript_language or "en").lower().startswith("en"):
        return repaired, ()
    repairs: list[dict[str, str]] = []
    for raw_key, raw_label in dict(reader_display_labels or {}).items():
        key = str(raw_key or "").strip()
        label = " ".join(str(raw_label or "").split())
        if not key or not label or not re.search(r"[\u3400-\u9fff]", label):
            continue
        count = repaired.count(label)
        if not count:
            continue
        repairs.append(
            {
                "code": "MANUSCRIPT_SOURCE_LABEL_PRESERVED_PENDING_TRANSLATION",
                "source": label,
                "replacement": label,
                "count": str(count),
            }
        )
    return repaired, tuple(repairs)


def _sentences(text: str) -> tuple[str, ...]:
    cleaned = _strip_audit_markup(text)
    return tuple(
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned)
        if sentence.strip()
    )


def _abstract_blocks(abstract: str) -> Mapping[str, str]:
    matches = list(
        re.finditer(
            r"\*\*(Background|Methods|Results|Conclusions):\*\*",
            abstract,
            flags=re.I,
        )
    )
    blocks: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(abstract)
        blocks[match.group(1).casefold()] = abstract[match.end() : end].strip()
    return blocks


def _unnamed_metric_excerpts(section_text: str) -> tuple[str, ...]:
    excerpts: list[str] = []
    for sentence in _sentences(section_text):
        lowered = re.sub(
            r"\[[^\[\]]*@[A-Za-z0-9_.:-]+[^\[\]]*\]",
            "",
            sentence,
        ).casefold()
        has_unlabelled_numeric_summary = (
            "point estimate" in lowered
            or (
                re.search(
                    r"\brobustness\b[^.!?]*"
                    r"(?:value|estimate|score|metric|range|ranged|reported)"
                    r"[^.!?]*[-+]?\d+(?:\.\d+)?",
                    lowered,
                )
                is not None
            )
        )
        if not has_unlabelled_numeric_summary:
            continue
        if any(
            re.search(rf"\b{re.escape(term)}\b", lowered) is not None
            for term in _NAMED_METRIC_TERMS
        ):
            continue
        excerpts.append(sentence[:300])
    return tuple(excerpts)


#: Sentence-final marks that end a complete section. The full-width forms are
#: not decoration: ``WriterAgent(language="zh")`` is a supported writer mode, and
#: an ASCII-only set flagged every Chinese section as truncated -- which spent
#: the one targeted repair retry and then failed the whole manuscript closed.
_TERMINAL_PUNCTUATION = ".!?)]}" + "。！？）］｝】〕」』"


def _section_has_truncated_ending(section_text: str) -> bool:
    # A complete host claim token is a valid terminal sentence in the canonical
    # pre-binding draft. ``_strip_audit_markup`` removes it as audit markup, so
    # preserve its sentence boundary before the reader-surface projection.
    visible = re.sub(r"<!--.*?-->", "", section_text, flags=re.S)
    visible = _CLAIM_PLACEHOLDER_RE.sub(".", visible)
    prose = _strip_audit_markup(visible).rstrip()
    if not prose:
        return False
    return prose[-1] not in _TERMINAL_PUNCTUATION


def expected_manuscript_display_labels(
    evidence_ids: Sequence[str],
    reader_tables: Sequence[ReaderTableCallout] = (),
    *,
    reader_figures: Sequence[ReaderFigureCallout] = (),
) -> tuple[str, ...]:
    """Map verified evidence identities to reader-facing display labels.

    Every declared reader table and registered reader figure (main and
    supplementary) is expected under the reader's number for it while the
    product it formats is current.
    """

    names = {str(item).strip() for item in evidence_ids if str(item).strip()}
    labels: list[str] = []
    if "table_one" in names:
        labels.append("Table 1")
    labels.extend(table.label for table in reader_tables if table.evidence_id in names)
    if reader_figures:
        for fig in reader_figures:
            if fig.evidence_id in names or (
                fig.contract_evidence_id and fig.contract_evidence_id in names
            ):
                labels.append(fig.label)
    elif "publication_figure_contract" in names:
        labels.append("Figure 1")
    return tuple(dict.fromkeys(labels))


def _repeated_sentence_earlier_sections(
    sections: Mapping[str, str],
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Map each repeated ``(section, casefolded_sentence)`` to earlier sections."""
    from .manuscript_surface import _REPEATED_SENTENCE_MIN_CHARS, _SENTENCE_BREAK_RE

    seen: dict[str, list[str]] = {}
    earlier: dict[tuple[str, str], list[str]] = {}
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
                    bucket = earlier.setdefault((name, key), [])
                    for prev in seen[key]:
                        if prev not in bucket:
                            bucket.append(prev)
                if name not in seen.setdefault(key, []):
                    seen[key].append(name)
    return {coord: tuple(names) for coord, names in earlier.items()}


def audit_manuscript_quality(
    bound_text: str,
    *,
    expected_display_labels: Sequence[str] = (),
    reader_display_labels: Mapping[str, str] | None = None,
    expected_baseline_mentions: Mapping[str, Sequence[str]] | None = None,
    expected_primary_result_facts: Sequence = (),
    require_administrative_sections: bool = True,
    analysis_plan: AnalysisPlan | None = None,
    registered_diagnostic_kinds: Sequence[str] | frozenset[str] | set[str] | None = None,
    table_one_variables: Sequence[str] | None = None,
    require_section_completeness: bool = False,
    context: ResearchContext | None = None,
) -> ManuscriptQualityAudit:
    """Audit structure, terminology, and one high-confidence consistency rule."""

    text = str(bound_text or "")
    reader = render_reader_manuscript(text, deduplicate_contrasts=False)
    section_map = _sections(text)
    findings: list[ManuscriptQualityFinding] = []
    from .descriptive_report_facts import missing_primary_result_facts
    from .manuscript_finding_classes import LANDMARK_POPULATION_REPORT_MISSING, LANDMARK_REGISTRATION_MISSING
    from .manuscript_source_name import DEMO_SOURCE_MISSING, mask_registered_demo_identifier, missing_demo_source_sections
    from .manuscript_surface import (
        estimates_without_values,
        repeated_reader_paragraphs,
        repeated_reader_sentences,
        repair_indefinite_articles,
    )

    _, article_repairs = repair_indefinite_articles(text)
    if article_repairs:
        findings.append(ManuscriptQualityFinding(
            code="MANUSCRIPT_READER_ARTICLE_REPAIRED", severity="info", section="Manuscript",
            message="The reader projection corrected indefinite articles using the following word.",
        ))

    reader_sections = _sections(reader)
    for section in missing_demo_source_sections(reader, context):
        findings.append(ManuscriptQualityFinding(
            code=DEMO_SOURCE_MISSING, severity="error", section=section,
            message="The registered demo release identifier is missing from the data source statement.",
        ))
    from .prediction_report_facts import COMPLETE_CASE_HEADING, PREDICTION_PERFORMANCE_PRODUCT
    from .prediction_manuscript_methods import admission_prediction_sentence
    from ..contracts.manuscript_sentence_context import prose_sentences

    discussion = reader_sections.get("Discussion", "")
    complete_case = "\n".join(
        body for heading, body in _subsections(reader_sections.get("Results", "")).items()
        if re.search(_COMPLETE_CASE, heading, re.I)
    )
    for sentence in prose_sentences(discussion):
        excerpt = discussion[sentence.start:sentence.end]
        if (not _has_prose(complete_case) or re.search(r"\bnot estimable\b", complete_case, re.I)) and (
            _COMPLETE_CASE_RESULT_REFERENCE_RE.search(excerpt)
            and not re.search(r"\b(?:not estimable|could not|was unavailable|was not performed)\b", excerpt, re.I)
        ):
            findings.append(ManuscriptQualityFinding(
                code="MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE", severity="error", section="Discussion",
                message=f"The Discussion refers to findings absent from {COMPLETE_CASE_HEADING}.",
                excerpts=(excerpt,),
            ))
        if (
            re.search(r"\bprediction landmark was (?!0(?:\.0+)?\b)\d+(?:\.\d+)? hours", reader_sections.get("Methods", ""))
            and admission_prediction_sentence(excerpt)
        ):
            findings.append(ManuscriptQualityFinding(
                code="MANUSCRIPT_PREDICTION_TIME_CONFLICT", severity="error", section="Discussion",
                message="The Discussion places prediction at admission despite the registered later landmark.",
                excerpts=(excerpt,),
            ))
    if require_section_completeness:
        findings.extend(_section_completeness_findings(section_map, reader_sections, analysis_plan))
    for section, body in reader_sections.items():
        duplicates = repeated_reader_paragraphs(body)
        if duplicates:
            findings.append(ManuscriptQualityFinding(
                code="MANUSCRIPT_REPEATED_PARAGRAPH", severity="error", section=section,
                message="The same paragraph is repeated within one reader section.",
                excerpts=duplicates,
            ))
    # The Abstract restates results by design; elsewhere a sentence said again
    # (one claim closing both Discussion and Conclusion) reads as a template.
    repeated_sections = {
        name: body for name, body in reader_sections.items()
        if name in _READER_FACING_SECTIONS and name != "Abstract"
    }
    repeated = repeated_reader_sentences(repeated_sections)
    earlier_by_repeat = _repeated_sentence_earlier_sections(repeated_sections) if repeated else {}
    for section in dict.fromkeys(name for name, _sentence in repeated):
        section_sentences = tuple(
            dict.fromkeys(sentence for name, sentence in repeated if name == section)
        )[:8]
        earlier = tuple(dict.fromkeys(
            prev
            for sentence in section_sentences
            for prev in earlier_by_repeat.get((section, sentence.casefold()), ())
        ))
        where = ", ".join(earlier) if earlier else "the manuscript"
        findings.append(ManuscriptQualityFinding(
            code="MANUSCRIPT_REPEATED_SENTENCE", severity="warning", section=section,
            message=(
                f"A sentence stated earlier in {where} is repeated verbatim; state it "
                "once, then refer back to it or interpret it in new words."
            ),
            excerpts=section_sentences,
        ))
    reader_abstract = _abstract_blocks(reader_sections.get("Abstract", ""))
    for section, body in (
        ("Abstract", "\n\n".join(reader_abstract.get(block, "") for block in ("results", "conclusions"))),
        *((name, reader_sections.get(name, "")) for name in ("Results", "Discussion", "Conclusion")),
    ):
        lost = estimates_without_values(body)
        if lost:
            findings.append(ManuscriptQualityFinding(
                code="MANUSCRIPT_ESTIMATE_WITHOUT_VALUE", severity="error", section=section,
                message=(
                    "A sentence closes with an effect measure in parentheses but no value, which "
                    "reads as a lost estimate. Give the estimate with its interval, or name the "
                    "measure in words without parentheses."
                ),
                excerpts=lost[:8],
            ))

    required_prediction = [fact for fact in expected_primary_result_facts
                           if fact.product_id == PREDICTION_PERFORMANCE_PRODUCT
                           and "Abstract" in fact.required_result_sections]
    admitted_fields = {field for fact in required_prediction for field in fact.source_fields}
    if required_prediction and not {"auroc", "auroc_ci_low", "auroc_ci_high",
                                    "validation_n", "validation_event_n"} <= admitted_fields:
        findings.append(ManuscriptQualityFinding(
            code="MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE", severity="error", section="Abstract",
            message="The registered prediction outputs lack a complete held-out AUROC interval or outcome frequency.",
        ))

    landmark_facts = tuple(fact for fact in expected_primary_result_facts if fact.product_id == "landmark_population")
    if landmark_facts and not re.search(
        r"\bAt the landmark, \d+(?:\.\d+)? hours after ICU admission, eligibility required\b",
        reader_sections.get("Methods", ""),
    ):
        findings.append(ManuscriptQualityFinding(
            code=LANDMARK_REGISTRATION_MISSING, severity="error", section="Methods",
            message="The executed eligibility landmark and observation clock are unavailable in Methods.",
        ))
    for section in missing_primary_result_facts(text, landmark_facts):
        findings.append(ManuscriptQualityFinding(
            code=LANDMARK_POPULATION_REPORT_MISSING, severity="error", section=section,
            message="State the omitted population or attrition facts from the registered landmark ledger.",
        ))
    for section, missing in missing_primary_result_facts(
        text, tuple(fact for fact in expected_primary_result_facts if fact not in landmark_facts),
    ).items():
        findings.append(ManuscriptQualityFinding(
            code="MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE",
            severity="error", section=section,
            message=(
                "The section omits admitted primary result metrics or levels. "
                "A different result number, a methods description or a generic "
                "validation caveat does not answer the omitted primary question."
            ),
            excerpts=tuple(fact.scaffold for fact in missing),
        ))

    if registered_diagnostic_kinds is not None:
        from .cohort_and_diagnostic_facts import audit_methods_to_results_coverage

        for code, section, message, excerpts in audit_methods_to_results_coverage(
            text, registered_diagnostic_kinds=registered_diagnostic_kinds
        ):
            findings.append(
                ManuscriptQualityFinding(
                    code=code,
                    severity="error",
                    section=section,
                    message=message,
                    excerpts=excerpts,
                )
            )

    if not re.search(r"^#\s+\S+", text, flags=re.M):
        findings.append(
            ManuscriptQualityFinding(
                code="MANUSCRIPT_TITLE_MISSING",
                severity="error",
                section="Title",
                message="The manuscript has no level-one title.",
            )
        )
    if not re.search(r"^\*\*Keywords:\*\*\s+\S+", text, flags=re.M | re.I):
        findings.append(
            ManuscriptQualityFinding(
                code="MANUSCRIPT_KEYWORDS_MISSING",
                severity="error",
                section="Title",
                message="The manuscript has no populated Keywords line.",
            )
        )

    required_sections = dict(_REQUIRED_SECTIONS)
    if analysis_plan is not None:
        required_sections["Results"] = required_result_subsections(analysis_plan)
    if not require_administrative_sections:
        for section in (
            "Data and code availability",
            "Funding",
            "Ethics approval",
            "Conflicts of interest",
            "Supplementary artifact release",
        ):
            required_sections.pop(section, None)
    for section, required_subsections in required_sections.items():
        body = section_map.get(section)
        if body is None:
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_SECTION_MISSING",
                    severity="error",
                    section=section,
                    message=f"Required section {section!r} is missing.",
                )
            )
            continue
        if not _has_prose(body):
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_SECTION_EMPTY",
                    severity="error",
                    section=section,
                    message=f"Required section {section!r} has no substantive prose.",
                )
            )
        subsection_map = _subsections(body)
        for subsection in required_subsections:
            subsection_body = subsection_map.get(subsection)
            if subsection_body is None or not _has_prose(subsection_body):
                findings.append(
                    ManuscriptQualityFinding(
                        code="MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY",
                        severity="error",
                        section=section,
                        message=(
                            f"Required subsection {subsection!r} is missing or empty."
                        ),
                        excerpts=(subsection,),
                    )
                )
            elif analysis_plan is not None and section == "Results":
                # A valid display pointer is useful navigation, not an answer
                # to the research question. Keep citation validation separate.
                substantive = _strip_audit_markup(subsection_body)
                substantive = re.sub(
                    r"\bSee\s+(?:Figure|Table)\s+[A-Z]?\d+[a-z]?\s*[.!]?",
                    "", substantive, flags=re.I,
                )
                if not _has_prose(substantive) and not _CLAIM_PLACEHOLDER_RE.search(subsection_body):
                    findings.append(ManuscriptQualityFinding(
                        code="MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY",
                        severity="error", section="Results",
                        message=f"Required subsection {subsection!r} contains only a display callout, not a result.",
                        excerpts=(subsection,),
                    ))

    abstract = section_map.get("Abstract")
    if abstract is not None:
        abstract_blocks = _abstract_blocks(abstract)
        for label in _ABSTRACT_LABELS:
            body = abstract_blocks.get(label.casefold(), "")
            short_findings = (
                require_section_completeness and label in {"Results", "Conclusions"}
                and not _CLAIM_PLACEHOLDER_RE.search(body)
                and _words(_strip_audit_markup(body)) < _REQUIRED_PROSE_FLOORS["Conclusion"]
                and not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", body)
            )
            if not _abstract_label_has_prose(abstract, label) or short_findings:
                findings.append(
                    ManuscriptQualityFinding(
                        code="MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY",
                        severity="error",
                        section="Abstract",
                        message=f"Abstract label {label!r} is missing or lacks substantive prose.",
                        excerpts=(label,),
                    )
                )
        abstract_results = abstract_blocks.get("results", "")
        abstract_conclusions = abstract_blocks.get("conclusions", "")
        normalized_results = re.sub(
            r"\s+", " ", _strip_audit_markup(abstract_results)
        ).strip().casefold()
        normalized_conclusions = re.sub(
            r"\s+", " ", _strip_audit_markup(abstract_conclusions)
        ).strip().casefold()
        if normalized_results and normalized_results == normalized_conclusions:
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_ABSTRACT_CONCLUSION_DUPLICATES_RESULTS",
                    severity="error",
                    section="Abstract",
                    message=(
                        "Abstract Conclusions repeats Results verbatim instead of "
                        "stating the bounded interpretation."
                    ),
                )
            )

    # A disclaimer alone, or a subset of the result sentences, is not a
    # conclusion. Check both the pre-binding scaffold and the reader surface;
    # complete claim tokens remain pending the separate authority check.
    results_text = section_map.get("Results", "")
    for section, body in (
        ("Abstract", _abstract_blocks(abstract or "").get("conclusions", "")),
        ("Conclusion", section_map.get("Conclusion", "")),
    ):
        if not _has_prose(body) or _CLAIM_PLACEHOLDER_RE.search(body):
            continue
        visible = _LITERATURE_CITATION_RE.sub("", _strip_audit_markup(body))
        visible = re.sub(r"\bIndependent validation is required\s*\.", "", visible, flags=re.I)
        sentences = [re.sub(r"\s+", " ", sentence).strip(" .\n").casefold()
                     for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", visible)
                     if re.search(r"[A-Za-z]{2,}", sentence)]
        normalized_results = re.sub(r"\s+", " ", _strip_audit_markup(results_text)).casefold()
        if not sentences or all(sentence in normalized_results for sentence in sentences):
            findings.append(ManuscriptQualityFinding(
                code="MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION",
                severity="error", section=section,
                message=(
                    "Conclusions contains only a generic validation caveat or copied result sentences. "
                    "Use a complete supplied host claim token to preserve the bounded study interpretation; "
                    "do not invent a causal or adjusted comparison."
                ),
            ))

    adjustments = _adjustment_sets(section_map, reader_display_labels)
    variables = _subsections(section_map.get("Methods", "")).get("Variables", "")
    variable_prose = " ".join(re.sub(
        r"<!--.*?-->", "", _strip_audit_markup(variables), flags=re.S,
    ).split())
    missing_baselines = missing_baseline_method_mentions(variable_prose, expected_baseline_mentions or {})
    if missing_baselines:
        findings.append(ManuscriptQualityFinding(
            code="MANUSCRIPT_BASELINE_METHODS_INCOMPLETE",
            severity="error", section="Methods",
            message=(
                "Methods/Variables omits accepted baseline content: "
                + ", ".join(missing_baselines)
                + ". Describe the executed representations using the supplied reader labels; "
                "a mention elsewhere in the manuscript does not satisfy this requirement."
                " A missingness or availability count alone is not a method description."
            ),
            excerpts=missing_baselines,
        ))
    resolved_table_one_vars = table_one_variables
    if resolved_table_one_vars is None and analysis_plan is not None:
        plan_t1_vars = [
            item.name
            for step in analysis_plan.steps
            if step.table_one_spec is not None
            for item in step.table_one_spec.variables
        ]
        if plan_t1_vars:
            resolved_table_one_vars = tuple(dict.fromkeys(plan_t1_vars))
    if resolved_table_one_vars:
        absent_from_t1 = methods_baseline_variables_absent_from_table_one(
            variable_prose,
            table_one_variables=resolved_table_one_vars,
            expected_baseline_mentions=expected_baseline_mentions,
            reader_display_labels=reader_display_labels,
        )
        if absent_from_t1:
            findings.append(ManuscriptQualityFinding(
                code="MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE",
                severity="error",
                section="Methods",
                message=(
                    "Methods/Variables names baseline variable(s) absent from Table 1: "
                    + ", ".join(absent_from_t1)
                    + ". Align Methods with the executed Table 1 variable list."
                ),
                excerpts=absent_from_t1,
            ))
    dependent_paragraphs = [
        paragraph.strip() for paragraph in re.split(r"\n\s*\n", variables)
        if has_dependent_opener(_strip_audit_markup(paragraph))
    ]
    if dependent_paragraphs:
        findings.append(
            ManuscriptQualityFinding(
                code="MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING",
                severity="error",
                section="Methods",
                message=(
                    "A Variables paragraph starts with a dependent statement "
                    "without introducing its variable; provenance-safe deletion "
                    "does not establish a complete methods description."
                ),
                excerpts=tuple(paragraph[:500] for paragraph in dependent_paragraphs),
            )
        )
    if (
        not _is_unadjusted_descriptive_plan(analysis_plan)
        and "Methods" in adjustments
        and "Results" in adjustments
        and adjustments["Methods"] != adjustments["Results"]
    ):
        findings.append(
            ManuscriptQualityFinding(
                code="MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
                severity="error",
                section="Methods/Results",
                message="Methods and Results report different adjustment sets.",
                excerpts=(
                    "Methods: " + ", ".join(adjustments["Methods"]),
                    "Results: " + ", ".join(adjustments["Results"]),
                ),
            )
        )

    for section in _READER_FACING_SECTIONS:
        section_text = section_map.get(section, "")
        if section_text and _section_has_truncated_ending(section_text):
            tail = _strip_audit_markup(section_text).rstrip()
            # Cut at whitespace so a clipped decimal cannot appear as a new number.
            excerpt = re.sub(r"^\S*\s+", "", tail[-161:], count=1) if len(tail) > 160 else tail
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_SECTION_TRUNCATED",
                    severity="error",
                    section=section,
                    message=(
                        "The section ends without terminal punctuation and may be "
                        "truncated. Regenerate the complete section."
                    ),
                    excerpts=(excerpt,),
                )
            )
        excerpts = _internal_excerpts(mask_registered_demo_identifier(section_text, context))
        if excerpts:
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_INTERNAL_TERM_EXPOSED",
                    severity="error",
                    section=section,
                    message=(
                        "Reader-facing prose exposes raw runtime identifiers or "
                        "engineering terminology. Methods may describe a variable "
                        "concept and analysis window, but not its implementation name."
                    ),
                    excerpts=excerpts[:12],
                )
            )
        unnamed_metrics = _unnamed_metric_excerpts(section_text)
        if unnamed_metrics:
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_METRIC_UNNAMED",
                    severity="error",
                    section=section,
                    message=(
                        "A reader-facing numeric result is reported without naming "
                        "its exact statistical metric."
                    ),
                    excerpts=unnamed_metrics[:8],
                )
            )
        overprecise = tuple(
            dict.fromkeys(
                _OVERPRECISE_DECIMAL_RE.findall(_strip_audit_markup(section_text))
            )
        )
        if overprecise:
            findings.append(
                ManuscriptQualityFinding(
                    code="MANUSCRIPT_NUMERIC_OVERPRECISION",
                    severity="error",
                    section=section,
                    message=(
                        "Reader-facing prose exposes machine precision rather than "
                        "a publication-scale display value."
                    ),
                    excerpts=overprecise[:12],
                )
            )

    raw_results_text = section_map.get("Results", "")
    normalized_expected_displays = tuple(
        dict.fromkeys(
            str(label).strip()
            for label in expected_display_labels
            if str(label).strip()
        )
    )
    observed_displays = tuple(
        label
        for label in normalized_expected_displays
        if re.search(rf"\b{re.escape(label)}\b", raw_results_text, flags=re.I)
    )
    for label in normalized_expected_displays:
        if label in observed_displays:
            continue
        findings.append(
            ManuscriptQualityFinding(
                code="MANUSCRIPT_DISPLAY_NOT_CALLED_OUT",
                severity="error",
                section="Results",
                message=(
                    f"A registered manuscript display ({label}) is not called out "
                    "in Results."
                ),
                excerpts=(label,),
            )
        )
    results_text = _strip_audit_markup(raw_results_text).casefold()
    discussion_text = _strip_audit_markup(section_map.get("Discussion", "")).casefold()
    reports_risk_difference = (
        "risk difference" in results_text
        or re.search(
            r"\{claim:[^}\n]*risk_difference[^}\n]*\}",
            raw_results_text,
            flags=re.I,
        )
        is not None
    )
    if reports_risk_difference and re.search(
        r"(?:no|not|does not|did not).{0,80}basis.{0,80}(?:absolute )?risk difference",
        discussion_text,
    ):
        findings.append(
            ManuscriptQualityFinding(
                code="MANUSCRIPT_REPORTED_RESULT_DISCLAIMED",
                severity="error",
                section="Discussion",
                message=(
                    "Discussion says a risk difference is unavailable although "
                    "Results reports one."
                ),
            )
        )

    return ManuscriptQualityAudit(
        schema_version="manuscript-quality-audit-v4",
        status="pass"
        if not any(item.severity == "error" for item in findings)
        else "changes_required",
        source_sha256=_sha256(text),
        reader_sha256=_sha256(reader),
        section_word_counts={name: _words(body) for name, body in section_map.items()},
        adjustment_sets=adjustments,
        internal_evidence_link_count=len(_EVIDENCE_LINK_RE.findall(text)),
        numeric_claim_marker_count=len(_CLAIM_MARKER_RE.findall(text)),
        expected_display_labels=normalized_expected_displays,
        observed_display_labels=observed_displays,
        findings=tuple(findings),
        open_items=_physiologic_zero_open_items(context),
    )


__all__ = [
    "ManuscriptQualityAudit",
    "ManuscriptQualityFinding",
    "audit_manuscript_quality",
    "expected_manuscript_display_labels",
    "fill_descriptive_baseline_conclusion",
    "fill_missing_abstract_labels_from_bound_sections",
    "repair_registered_display_callouts",
    "repair_reader_internal_phrases",
    "repair_incompatible_reader_labels",
    "repair_reader_structure_from_existing_prose",
    "render_reader_manuscript",
]
