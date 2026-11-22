"""AnalyzerAgent and WriterAgent (interpretation + manuscript)."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from ..providers.protocol import LLMClient, LLMMessage
from ..providers.clients import (
    clear_provider_call_receipt,
    current_provider_call_receipt,
    safe_provider_finish_reason,
)
from ..providers.factory import authorized_complete
from ..research_context.prompt_scope import (
    scoped_coder_context,
    scoped_reporting_context,
)
from ..research_context.outbound import format_outbound_safe_context
from ..authority.provider_budget import (
    StepProviderCallBudget,
    complete_with_provider_budget,
)
from ..authority.manuscript_claim_policy import SCIENTIFIC_CLAIM_WRITER_RULES
from ..schema import (
    AnalysisPlan,
    AnalysisStep,
    ResearchContext,
)
from ..reporting.manuscript_literature import normalize_literature_citation_wrappers
from ..reporting.manuscript_sections import (
    ManuscriptSectionTruncatedError,
    repair_named_manuscript_sections,
    repair_existing_manuscript_sections,
    render_manuscript_sections,
)
from ..reporting.administrative_authority import ManuscriptAdministrativeAuthority

from ._support import (
    _NATURE_WRITING_GUIDE,
    _enforce_reporting_prompt_budget,
    ReportingPromptBudgetError as ReportingPromptBudgetError,
    require_context_clearance,
    _SYSTEM_GUIDE,
    _WRITER_GUIDE,
    _format_context,
    _strip_code_fence,
)
from . import writer_display_labels as _writer_display

# ---------------------------------------------------------------------------
# Analyzer (interpretation)
# ---------------------------------------------------------------------------


_ANALYZER_PROMPT_BYTE_LIMIT = 48_000
_WRITER_PROMPT_BYTE_LIMIT = 64_000
# Repair feedback has its own transport allowance; evidence keeps its original
# ceiling and the provider's governed token/call limits still apply unchanged.
_WRITER_REPAIR_FEEDBACK_BYTE_LIMIT = 8_000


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


class AnalyzerAgent:
    """Turns step outputs into a short, evidence-grounded interpretation."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def run(
        self,
        *,
        context: ResearchContext,
        step: AnalysisStep,
        step_summary: Dict[str, Any],
        evidence_ids: Sequence[str],
        provider_budget: Optional[StepProviderCallBudget] = None,
    ) -> str:
        from ..research_context.outbound import project_outbound_step_summary

        safe_step_summary = project_outbound_step_summary(step_summary)
        reporting_context = scoped_coder_context(
            context,
            step,
            max_variables=20,
        )
        messages = [
            LLMMessage(role="system", content=_SYSTEM_GUIDE),
            LLMMessage(
                role="user",
                content=(
                    f"INTERPRET the results of step {step.step_id}.\n"
                    f"Step intent: {step.intent}\n"
                    "Numeric summary (host-projected, machine-readable): "
                    f"{json.dumps(safe_step_summary, default=str)}\n"
                    f"Evidence ids you may cite verbatim: {list(evidence_ids)}\n\n"
                    "Constraints:\n"
                    "- Cite at least one evidence_id for every numeric claim, "
                    "in the form {evidence:<id>}.\n"
                    "- Do not introduce numbers that are not in the summary.\n"
                    "- 4 sentences max. No clinical recommendations.\n\n"
                    "RESEARCH CONTEXT:\n"
                    + _format_context(
                        reporting_context,
                        include_method_constraints=False,
                    )
                ),
            ),
        ]
        _enforce_reporting_prompt_budget(
            messages,
            role="Analyzer",
            limit_bytes=_ANALYZER_PROMPT_BYTE_LIMIT,
        )
        interpretation = complete_with_provider_budget(
            budget=provider_budget,
            category="analyzer",
            call=lambda: authorized_complete(
                self.llm, messages, max_tokens=512, temperature=0.2
            ),
        ).strip()
        if not interpretation or interpretation.lower().startswith("(analyzer failed:"):
            raise ValueError("Analyzer returned an empty or failed interpretation")
        return interpretation


# ---------------------------------------------------------------------------
# Writer (manuscript scaffolder)
# ---------------------------------------------------------------------------


class WriterAgent:
    """Produces a full manuscript by writing each section in a separate
    LLM call, then concatenating. This avoids the "lazy middle"
    problem where small models truncate Introduction / Discussion.

    Each section call gets:
    - a role-scoped research context (study coordinates, not every source column),
    - the machine evidence digest (numbers to cite),
    - the list of available evidence ids,
    - a section-specific instruction with word-count target.

    The downstream causal-audit + critic loop reject drafts that use
    causal language for associations or cite non-existent evidence ids.
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        language: str = "en",
        nature_writing_enabled: bool = True,
        user_writing_advisory: str = "",
    ) -> None:
        self.llm = llm
        lang = (language or "en").lower()
        self.language = "zh" if lang.startswith(("zh", "cn", "chinese")) else "en"
        self.nature_writing_enabled = bool(nature_writing_enabled)
        self.user_writing_advisory = str(user_writing_advisory or "")

    def _call_section(
        self,
        *,
        section_name: str,
        instruction: str,
        context: ResearchContext,
        evidence_ids: Sequence[str],
        evidence_digest: Optional[str],
        literature_digest: Optional[str] = None,
        reader_display_labels: Optional[Mapping[str, str]] = None,
        language: Optional[str] = None,
        max_tokens: int = 2048,
        analysis_plan: AnalysisPlan | None = None,
        repair_feedback: str = "",
    ) -> str:
        require_context_clearance(context, self.llm)
        from ..research_context.outbound import project_outbound_count_text

        evidence_digest = project_outbound_count_text(evidence_digest or "")
        repair_feedback = project_outbound_count_text(repair_feedback)
        lang_inst = _writer_display.writer_language_instruction(language or self.language)
        evidence_list = ", ".join(str(eid) for eid in evidence_ids) or "(none)"
        reporting_context = scoped_reporting_context(context)
        section_evidence_digest = _project_writer_evidence_digest(
            section_name,
            evidence_digest,
        )
        section_literature_digest = _project_writer_literature_digest(
            section_name,
            literature_digest,
        )
        display_labels = _writer_display.normalise_reader_display_labels(
            reader_display_labels
        )
        from ..reporting.manuscript_baseline import baseline_naming_instruction, baseline_reporting_mentions

        baseline_instruction = (
            baseline_naming_instruction(baseline_reporting_mentions(context, reader_display_labels))
            if str(section_name).strip().casefold() == "methods" else ""
        )
        messages = [
            LLMMessage(
                role="system",
                content=(
                    _SYSTEM_GUIDE
                    + _WRITER_GUIDE
                    + (
                        "\n\n" + _NATURE_WRITING_GUIDE
                        if self.nature_writing_enabled
                        else ""
                    )
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"Write ONLY the **{section_name}** section of an ICU research "
                    "manuscript in markdown. Do NOT write any other section.\n\n"
                    f"{instruction}\n\n"
                    f"{lang_inst}\n\n"
                    + baseline_instruction
                    + (
                        self.user_writing_advisory + "\n\n"
                        if self.user_writing_advisory
                        else ""
                    )
                    + "CITATION RULE:\n"
                    "- `{evidence:<id>}` is an inline citation (like a footnote number).\n"
                    "- Write the actual number in prose, then cite: "
                    "`mortality was 12% {evidence:outcome_rate}`.\n"
                    "- Use exactly single braces: `{evidence:<id>}`, not "
                    "`{{evidence:<id>}}`.\n"
                    "- For multiple sources, repeat separate tokens, for example "
                    "`{evidence:first_id} {evidence:second_id}`; never put a "
                    "semicolon or a list of ids inside one token.\n"
                    "- Every current-study empirical sentence about cohort composition, "
                    "exposure prevalence, outcome frequency, model estimates, "
                    "sensitivity/robustness, missingness, or data quality must include "
                    "at least one `{evidence:<id>}` citation.\n"
                    "- Keywords, Data/code availability, Funding, and Conflicts of "
                    "interest are manuscript metadata and do not need evidence citations.\n"
                    "- NEVER use a placeholder as a noun. If a number is unavailable, omit the sentence.\n"
                    f"- Only use ids from this list: {evidence_list}\n\n"
                    "NUMERIC AUTHORITY RULE:\n"
                    "- Copy a current-study number only when that exact literal value "
                    "appears in the MACHINE EVIDENCE DIGEST, and use the exact "
                    "`{evidence:<id>}` citation shown for its owning fact.\n"
                    "- Do not calculate, infer, transform, or reconstruct a new count, "
                    "rate, difference, interval, or other numeric value from values in "
                    "the digest or RESEARCH CONTEXT. Standard display rounding is "
                    "allowed because the Host verifies the displayed literal against "
                    "the canonical claim: use integer counts, normally one decimal for "
                    "percentages, and normally two or three decimals for estimates and "
                    "confidence limits. Never print machine-precision tails.\n"
                    "- Name every reported statistic in the same sentence (for example, "
                    "odds ratio, AUROC, Brier score, calibration slope, adjusted Rand "
                    "index, or Bayesian information criterion). Never write only "
                    "`point estimate`, `score`, or `range` when the metric is known.\n"
                    "- RESEARCH CONTEXT supplies study semantics only; it never "
                    "authorizes a numeric claim. A derived value is usable only when "
                    "the host has registered it explicitly in the evidence digest.\n"
                    "- If an exact value-and-owner pair is absent, omit the numeric "
                    "sentence rather than estimating it.\n\n"
                    "EXECUTION AUTHORITY RULE:\n"
                    "- Treat only entries in the MACHINE EVIDENCE DIGEST section "
                    "`EXECUTED METHOD BOUNDARY` as methods executed in the "
                    "current study. If that section says `none`, make no "
                    "completed-method claim.\n"
                    "- A plan intent, literature application, sensitivity id, or "
                    "research-context preference is not proof that a method was "
                    "executed. State that landmarking, time-varying analysis, "
                    "matching, weighting, imputation, flexible functional forms, "
                    "subgroups, or sensitivity variants were implemented only when "
                    "the MACHINE EVIDENCE DIGEST supplies an executed result or "
                    "typed execution contract for that method.\n"
                    "- Phrases such as `aligned with`, `following`, `consistent "
                    "with`, or `using the principles of` still claim method "
                    "implementation. Do not use them for a method absent from "
                    "the executed-method boundary.\n"
                    "- When planned and executed methods differ, report only the "
                    "executed method and state the resulting interpretation limit; "
                    "never promote planned prose into a completed-method claim.\n"
                    "- Do not claim that an LLM generated analysis code unless the "
                    "machine digest explicitly records that generation mode.\n\n"
                    + SCIENTIFIC_CLAIM_WRITER_RULES
                    + "LITERATURE RULE:\n"
                    "- Cite prior work only with an exact `[@key]` from the "
                    "run-bound literature digest below.\n"
                    "- Claims about prior studies or plausible clinical mechanisms "
                    "require an exact `[@key]`; a current-run evidence id cannot "
                    "substitute for literature support. A sentence comparing the "
                    "current result with prior work needs both citation types.\n"
                    "- Statements about mechanisms, strengths, or limitations must "
                    "use the exact applicable source: `[@key]` for prior knowledge "
                    "and `{evidence:<id>}` for a current-run empirical fact. Omit "
                    "the statement when neither supplied source supports it.\n"
                    "- If the digest contains a `direct_comparator`, Introduction and "
                    "Discussion must each cite at least one such key. Methods must cite "
                    "at least one `method:<layer>` key when one is available.\n"
                    "- When the digest contains `Run-bound typed methodology "
                    "applications`, Methods must cite at least one exact key from that "
                    "block next to the specific design or reporting choice it governs.\n"
                    "- `{evidence:literature_prisma}` supports the search process, "
                    "not what an individual paper found.\n"
                    "- Never invent an author, paper, comparison, mechanism, or "
                    "citation key; omit unsupported literature claims.\n\n"
                    "OUTPUT DISCIPLINE:\n"
                    "- Output ONLY finished, publishable manuscript prose. Do NOT include "
                    "your reasoning, planning, working notes, or meta-commentary about the "
                    "evidence digest — e.g. no lines such as 'First, extract ...', 'Let me "
                    "...', 'Actually, X says ...', a trailing 'no number?', or bullet lists "
                    "that restate the digest.\n"
                    "- If you cannot support a sentence from the listed evidence, omit it "
                    "silently; do not narrate the gap.\n\n"
                    "PROBLEM-SPECIFIC NARRATIVE RULE:\n"
                    "- Organize the section around the ANALYZED POPULATION above and this "
                    "question's time zero, exposure or representation, estimand, and failure modes. "
                    "Do not pad the section with generic pipeline praise or sentences "
                    "that could be transplanted unchanged into an unrelated ICU study.\n"
                    "- When the primary clinical contrast is unavailable or blocked, "
                    "state the scientific boundary once, explain its consequence, and "
                    "do not repeat the same refusal throughout the section.\n\n"
                    + _writer_display.reader_display_label_instruction(display_labels, plan=analysis_plan, context=context)
                    + "LANGUAGE POLICY:\n"
                    "- Use ONLY associational phrasing. Forbidden: 'caused by', 'causal', "
                    "'attributable to', 'effect of', 'due to', 'leads to', 'drives'.\n"
                    "- Allowed: 'was associated with', 'correlated with', 'observed alongside', "
                    "'consistent with', 'may reflect'.\n\n"
                    "SECTION-SPECIFIC LENGTH TARGET:\n"
                    f"- {section_name}: follow the requested length and paragraph structure exactly.\n\n"
                    "MACHINE EVIDENCE DIGEST:\n"
                    + (section_evidence_digest or "(none)")
                    + "\n\nRUN-BOUND LITERATURE DIGEST:\n"
                    + (section_literature_digest or "(none required for this section)")
                    + "\n\nRESEARCH CONTEXT:\n"
                    + format_outbound_safe_context(
                        reporting_context,
                        include_exploratory_profiles=False,
                        compact_variables=True,
                    )
                ),
            ),
        ]
        _enforce_reporting_prompt_budget(
            messages,
            role="Writer",
            limit_bytes=_WRITER_PROMPT_BYTE_LIMIT,
        )
        if repair_feedback:
            feedback = LLMMessage(role="user", content=repair_feedback)
            _enforce_reporting_prompt_budget(
                [feedback], role="Writer repair feedback",
                limit_bytes=_WRITER_REPAIR_FEEDBACK_BYTE_LIMIT,
            )
            messages.append(feedback)
            _enforce_reporting_prompt_budget(
                messages, role="Writer repair",
                limit_bytes=_WRITER_PROMPT_BYTE_LIMIT + _WRITER_REPAIR_FEEDBACK_BYTE_LIMIT,
            )
        clear_provider_call_receipt()
        raw = authorized_complete(
            self.llm, messages, max_tokens=max_tokens, temperature=0.3
        ).strip()
        cleaned = normalize_literature_citation_wrappers(_strip_code_fence(raw))
        if str(language or self.language).lower().startswith("en"):
            from ..reporting.manuscript_surface import repair_indefinite_articles

            cleaned, _article_repairs = repair_indefinite_articles(cleaned)
        receipt = current_provider_call_receipt()
        finish_reason = (
            receipt.finish_reason
            if receipt is not None
            else safe_provider_finish_reason(getattr(self.llm, "last_finish_reason", None))
        )
        if finish_reason == "length":
            raise ManuscriptSectionTruncatedError(
                section_name=section_name,
                max_tokens=max_tokens,
                finish_reason=finish_reason,
                partial_text=cleaned,
            )
        return cleaned

    def run(
        self,
        *,
        context: ResearchContext,
        evidence_ids: Sequence[str],
        evidence_digest: Optional[str] = None,
        literature_digest: Optional[str] = None,
        reader_display_labels: Optional[Mapping[str, str]] = None,
        administrative_authority: ManuscriptAdministrativeAuthority | None = None,
        analysis_plan: AnalysisPlan | None = None,
        checkpoint: Callable[[str], None] | None = None,
    ) -> str:
        self.structural_repair_receipts = []
        return render_manuscript_sections(
            checkpoint=checkpoint, call_section=self._call_section, repair_receipts=self.structural_repair_receipts,
            common={
                "context": context,
                "analysis_plan": analysis_plan,
                "evidence_ids": evidence_ids,
                "evidence_digest": evidence_digest,
                "literature_digest": literature_digest,
                "reader_display_labels": reader_display_labels or {},
                "language": self.language,
            },
            administrative_authority=administrative_authority,
        )

    def repair_existing(
        self,
        manuscript: str,
        *,
        context: ResearchContext,
        evidence_ids: Sequence[str],
        evidence_digest: Optional[str] = None,
        literature_digest: Optional[str] = None,
        reader_display_labels: Optional[Mapping[str, str]] = None,
        administrative_authority: ManuscriptAdministrativeAuthority | None = None,
        analysis_plan: AnalysisPlan | None = None,
        checkpoint: Callable[[str], None] | None = None,
    ) -> tuple[str, tuple[str, ...]]:
        return repair_existing_manuscript_sections(
            manuscript,
            checkpoint=checkpoint,
            call_section=self._call_section,
            common={
                "context": context,
                "analysis_plan": analysis_plan,
                "evidence_ids": evidence_ids,
                "evidence_digest": evidence_digest,
                "literature_digest": literature_digest,
                "reader_display_labels": reader_display_labels or {},
                "language": self.language,
            },
            administrative_authority=administrative_authority,
        )

    def repair_sections(
        self,
        manuscript: str,
        *,
        section_errors: Dict[str, tuple[str, ...]],
        context: ResearchContext,
        evidence_ids: Sequence[str],
        evidence_digest: Optional[str] = None,
        literature_digest: Optional[str] = None,
        reader_display_labels: Optional[Mapping[str, str]] = None,
        administrative_authority: ManuscriptAdministrativeAuthority | None = None,
        analysis_plan: AnalysisPlan | None = None,
    ) -> tuple[str, tuple[str, ...]]:
        """Repair section owners rejected by an adjacent deterministic gate."""

        return repair_named_manuscript_sections(
            manuscript,
            section_errors=section_errors,
            call_section=self._call_section,
            common={
                "context": context,
                "analysis_plan": analysis_plan,
                "evidence_ids": evidence_ids,
                "evidence_digest": evidence_digest,
                "literature_digest": literature_digest,
                "reader_display_labels": reader_display_labels or {},
                "language": self.language,
            },
            administrative_authority=administrative_authority,
        )
