"""Deterministic section specification and assembly for manuscript writing.

The writer agent owns one model call per section.  This module owns which
manuscript sections are requested, their bounded instructions, budget-safe
dispatch, required-subsection validation, bounded targeted repair, and
fixed-order assembly.  Keeping that contract outside the agent prevents the
model-facing class from also becoming a manuscript workflow coordinator.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import json
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .administrative_authority import (
    ManuscriptAdministrativeAuthority,
    render_manuscript_administrative_sections,
)
from .manuscript_baseline import baseline_naming_instruction, baseline_reporting_mentions
from .manuscript_result_structure import required_result_subsections, result_section_instruction
from .manuscript_surface import MANUSCRIPT_SECTION_LENGTH_TARGETS
from .population_selection import analyzed_population, writer_population_block
from ..planning.analysis_types import canonical_analysis_family
from ..bounded_repair import (
    BoundedRepair,
    DEFAULT_REPAIR_ATTEMPTS,
    RepairFeedback,
    bound_feedback_excerpt,
    bound_feedback_excerpts,
)
from ..contracts.control_signals import ProgressControlSignal, RETRYABLE_WRITER_OUTCOMES
from ..providers.structured_retry import automatic_retry_limit
from ..schema import AnalysisPlan

if TYPE_CHECKING:
    from .manuscript_quality import ManuscriptQualityFinding


@dataclass(frozen=True)
class ManuscriptSectionSpec:
    """One immutable writer request in final manuscript order."""

    key: str
    section_name: str
    instruction: str
    max_tokens: int
    required_subsections: tuple[str, ...] = ()
    # The length bound the instruction already states in prose. Carrying it as
    # data lets `scientific_maturity` report whether the Writer honoured its own
    # request. These advisory targets are separate from the final writer
    # completeness and submission-readiness floors.
    # ``None`` means the instruction states no numeric bound; none is inferred.
    word_target: tuple[int, int] | None = None
    paragraph_target: tuple[int, int] | None = None


class ManuscriptSectionContractError(RuntimeError):
    """A Writer section is missing required prose."""

    def __init__(
        self, *, section_name: str, missing_subsections: tuple[str, ...],
        repair_receipt: Mapping[str, Any] | None = None,
    ):
        self.section_name = section_name
        self.missing_subsections = missing_subsections
        self.repair_receipt = repair_receipt
        super().__init__(
            f"Writer section {section_name!r} has missing or empty required "
            f"subsections: {', '.join(missing_subsections)}"
        )


class ManuscriptSectionTruncatedError(ManuscriptSectionContractError):
    """A Writer section was truncated by a token budget or ended mid-sentence."""

    code = "MANUSCRIPT_SECTION_TRUNCATED"
    writer_provider_outcome = "output_limit"

    def __init__(
        self,
        *,
        section_name: str,
        max_tokens: int,
        finish_reason: str | None = "length",
        partial_text: str = "",
        repair_receipt: Mapping[str, Any] | None = None,
    ):
        self.section_name = section_name
        self.section_key = manuscript_section_key(section_name)
        self.max_tokens = int(max_tokens)
        self.finish_reason = finish_reason
        self.partial_text = str(partial_text or "")
        self.missing_subsections: tuple[str, ...] = ()
        self.repair_receipt = repair_receipt
        reason = (
            f"finish_reason={finish_reason!r}"
            if finish_reason
            else "incomplete ending without terminal punctuation"
        )
        RuntimeError.__init__(
            self,
            f"MANUSCRIPT_SECTION_TRUNCATED: Writer section {section_name!r} "
            f"was truncated ({reason}, max_tokens={self.max_tokens}).",
        )


_MAX_SECTION_REPAIR_TOKENS = 16384
_MAX_TITLE_REPAIR_TOKENS = 2048
_REPAIR_FEEDBACK_SAFE_BYTE_LIMIT = 7_600


def _repair_initial_max_tokens(spec: ManuscriptSectionSpec) -> int:
    if spec.key == "title":
        return min(1024, max(512, 2 * spec.max_tokens))
    return min(8192, max(2048, 2 * spec.max_tokens))


def _escalated_section_max_tokens(spec: ManuscriptSectionSpec, current_max_tokens: int) -> int:
    cap = _MAX_TITLE_REPAIR_TOKENS if spec.key == "title" else _MAX_SECTION_REPAIR_TOKENS
    floor = 512 if spec.key == "title" else 2048
    return min(cap, max(floor, int(current_max_tokens) * 2))


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = " ...[truncated]"
    keep = max(0, max_bytes - len(suffix.encode("utf-8")))
    return encoded[:keep].decode("utf-8", errors="ignore").rstrip() + suffix


def _bound_repair_feedback_text(
    *,
    prefix: str,
    detail: str,
    suffix: str,
    max_bytes: int = _REPAIR_FEEDBACK_SAFE_BYTE_LIMIT,
) -> str:
    """Keep repair feedback within the Writer repair transport byte budget.

    Preserves the repair contract rules, target headings/labels, and verbatim
    token list by trimming only verbose offending-excerpt lines first.
    """

    full = prefix + detail + suffix
    if len(full.encode("utf-8")) <= max_bytes:
        return full
    fixed_bytes = len((prefix + suffix).encode("utf-8"))
    detail_budget = max(256, max_bytes - fixed_bytes)
    lines = detail.splitlines()
    if lines:
        kept_lines: list[str] = []
        used = 0
        per_line_cap = max(160, detail_budget // max(1, len(lines)))
        for line in lines:
            bounded_line = _truncate_utf8(line, per_line_cap)
            step = len((bounded_line + "\n").encode("utf-8"))
            if used + step > detail_budget:
                break
            kept_lines.append(bounded_line)
            used += step
        bounded_detail = "\n".join(kept_lines) if kept_lines else _truncate_utf8(detail, detail_budget)
    else:
        bounded_detail = _truncate_utf8(detail, detail_budget)
    combined = prefix + bounded_detail + suffix
    if len(combined.encode("utf-8")) <= max_bytes:
        return combined
    return _truncate_utf8(combined, max_bytes)


def _call_section_with_truncation_recovery(
    spec: ManuscriptSectionSpec,
    *,
    call_section: Callable[..., str],
    instruction: str,
    max_tokens: int,
    common: Mapping[str, Any],
    repair_feedback: str = "",
    receipts: list[Mapping[str, Any]] | None = None,
) -> str:
    """Repair output truncation and allow one reduced request on a local budget stop."""
    repair = BoundedRepair(automatic_retry_limit(DEFAULT_REPAIR_ATTEMPTS))
    current_tokens = max_tokens
    current_instruction = instruction
    current_feedback = repair_feedback
    first_prompt_budget = None
    truncation_note = (
        "\n\nTRUNCATION CONTRACT REPAIR:\n"
        "MANUSCRIPT_SECTION_TRUNCATED: The previous response hit the output "
        "token budget before finishing this section. Regenerate the complete "
        "section concisely so every required heading, label, and subsection "
        "ends in complete sentences with terminal punctuation."
    )
    while True:
        kwargs: dict[str, Any] = {
            "section_name": spec.section_name,
            "instruction": current_instruction,
            "max_tokens": current_tokens,
            **common,
        }
        if current_feedback:
            kwargs["repair_feedback"] = current_feedback
        if first_prompt_budget is not None:
            kwargs["compact_for_prompt_budget"] = True
        try:
            completed = call_section(**kwargs)
        except Exception as exc:
            truncated = isinstance(exc, ManuscriptSectionTruncatedError)
            outcome = getattr(exc, "writer_provider_outcome", None)
            prompt_budget = getattr(exc, "writer_prompt_budget", None)
            retryable = first_prompt_budget is None and (
                prompt_budget is not None or truncated or outcome in RETRYABLE_WRITER_OUTCOMES
            )
            next_tokens = _escalated_section_max_tokens(spec, current_tokens) if truncated else current_tokens
            if prompt_budget is not None:
                feedback = RepairFeedback("WRITER_PROMPT_BUDGET_EXCEEDED", spec.key, prompt_budget)
            elif truncated:
                feedback = RepairFeedback("MANUSCRIPT_SECTION_TRUNCATED", spec.key, {
                    "finish_reason": exc.finish_reason or "length",
                    "max_tokens": current_tokens,
                    "next_max_tokens": next_tokens,
                })
            else:
                feedback = RepairFeedback("MANUSCRIPT_SECTION_CALL_FAILED", spec.key, {
                    "provider_outcome": outcome,
                })
            if repair.active:
                repair.finish("rejected", findings=(feedback,))
            if not retryable or not repair.available:
                exc.writer_attempt_count = 1 + len(repair.receipt["attempts"])
                if first_prompt_budget is not None:
                    exc.writer_prompt_budget = {
                        **(prompt_budget or first_prompt_budget),
                        "first_actual_bytes": first_prompt_budget["actual_bytes"],
                    }
                if truncated:
                    exc.repair_receipt = repair.receipt
                raise
            if receipts is not None and not repair.receipt["attempts"]:
                receipts.append(repair.receipt)
            repair.begin(
                (feedback,), section_key=spec.key,
                previous_max_tokens=current_tokens, next_max_tokens=next_tokens,
            )
            if prompt_budget is not None:
                first_prompt_budget = prompt_budget
            current_tokens = next_tokens
            if truncated:
                if repair_feedback:
                    current_feedback = _bound_repair_feedback_text(
                        prefix="", detail=repair_feedback, suffix=truncation_note,
                    )
                else:
                    current_instruction = instruction + truncation_note
        else:
            if repair.active:
                repair.finish("resolved")
            return completed


class ManuscriptReaderQualityContractError(RuntimeError):
    """Bounded section repairs did not close deterministic reader errors."""

    def __init__(
        self, *, findings: tuple[tuple[str, str, str], ...], manuscript: str = "",
        repaired_section_keys: tuple[str, ...] = (),
    ):
        self.findings = findings
        # Diagnostic candidate only; raising still blocks manuscript authority.
        self.manuscript = manuscript
        self.repaired_section_keys = repaired_section_keys
        detail = "; ".join(
            f"{code} ({section}): {message}" for code, section, message in findings
        )
        super().__init__(
            "Writer sections still fail deterministic reader-quality checks "
            f"after bounded targeted repairs: {detail}"
        )


def completed_section_repair_candidate(
    exc: Exception, *, expected_section_keys: Sequence[str] | None = None,
) -> tuple[str, tuple[str, ...]] | None:
    """Return a completed draft only for the caller's final binding and audits."""
    if (
        isinstance(exc, ManuscriptReaderQualityContractError)
        and exc.manuscript.strip()
        and exc.repaired_section_keys
        and (expected_section_keys is None
             or set(exc.repaired_section_keys) == set(expected_section_keys))
    ):
        return exc.manuscript, exc.repaired_section_keys
    return None


MANUSCRIPT_SECTION_SPECS = (
    ManuscriptSectionSpec(
        key="title",
        section_name="Title and Keywords",
        instruction=(
            "Write:\n"
            "1. `# <title>` — 12-20 words, include study design + the analyzed "
            "population by the population name ANALYZED POPULATION gives (without "
            "one, as it states the population, naming the exact registered Source "
            "database when ANALYZED POPULATION supplies one) + "
            "primary scientific question, but no numeric result, effect direction, "
            "association claim, or verdict.\n"
            "2. On the next line: `**Keywords:** keyword1, keyword2, ...` "
            "(5-7 keywords).\n"
            "Nothing else."
        ),
        max_tokens=256,
    ),
    ManuscriptSectionSpec(
        key="abstract",
        section_name="Abstract",
        word_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["abstract"][0],
        paragraph_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["abstract"][1],
        instruction=(
            "Write `## Abstract` with four labelled paragraphs:\n"
            "- **Background:** 2-3 sentences (clinical importance, knowledge "
            "gap).\n"
            "- **Methods:** 3-4 sentences (design and setting naming the exact "
            "registered Source database from ANALYZED POPULATION when supplied, "
            "the analyzed population as ANALYZED POPULATION states it, primary "
            "analysis, ICU-aware aggregation).\n"
            "- **Results:** Report N, the endpoint summary, and the primary "
            "result appropriate to the approved analysis. Include effect sizes, "
            "confidence intervals, and p-values only when explicitly supplied "
            "and authorized by the machine digest. Preserve the supplied "
            "confidence level; never assume 95%. For descriptive counts-only "
            "results, report observed events, denominators, and proportions "
            "without inferential or causal comparisons. Do not invent missing "
            "estimates, uncertainty, tests, or supporting findings.\n"
            "  When the digest supplies complete primary-result claim tokens, "
            "place those tokens as standalone paragraphs within Results. Do not "
            "replace their numeric effects or uncertainty with free-form prose. "
            "Use a supplied descriptive claim for its own population and denominator.\n"
            "- **Conclusions:** 1-2 sentences using supplied complete claim tokens. "
            "Match the approved analysis: descriptive evidence is not an association. "
            "A validation caveat alone is incomplete.\n"
            "Use an exact standalone `{claim:<step>.<claim>}` sentence, alone on its "
            "own line, for any "
            "current-study qualitative direction or comparison when the machine "
            "digest supplies one; emit only the token and do not paraphrase or "
            "attach an evidence token. In Conclusions, use a complete host claim "
            "for the study interpretation; for the validation caveat use the "
            "neutral sentence `Independent validation is required.` with an "
            "exact supporting literature key when available. Do not restate "
            "the current-study direction in free text.\n"
            "Use reader-facing clinical labels; do not expose raw snake_case "
            "identifiers, internal reason codes, or host/runtime terminology.\n"
            "Target: 200-300 words total."
        ),
        max_tokens=2048,
    ),
    ManuscriptSectionSpec(
        key="introduction",
        section_name="Introduction",
        word_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["introduction"][0],
        paragraph_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["introduction"][1],
        instruction=(
            "Write `## Introduction` with 3-5 concise paragraphs (roughly 300-500 words; "
            "scale to the question, not a mandatory quota):\n"
            "- Para 1: Clinical importance of the ICU question and why it "
            "matters now.\n"
            "- Para 2: Prior evidence on the key predictor / score / exposure. "
            "Use evidence ids from the digest when possible and cite literature "
            "if available.\n"
            "- Para 3: What prior studies did well, and where they still leave "
            "uncertainty.\n"
            "- Para 4: The specific gap in the literature that this study "
            "addresses.\n"
            "- Para 5: One sentence on the objective, one sentence on the "
            "hypothesis, and one sentence on the expected contribution.\n"
            "Requirements: write full prose (no bullets), avoid generic filler, "
            "and include at least one evidence citation or literature citation "
            "in each paragraph when evidence is available. Do not collapse the "
            "introduction into two sentences. Cite at least one exact "
            "direct-comparator key when the literature digest provides one. "
            "Use reader-facing clinical labels; do not expose raw snake_case "
            "identifiers, internal reason codes, or host/runtime terminology."
        ),
        max_tokens=4096,
    ),
    ManuscriptSectionSpec(
        key="methods",
        section_name="Methods",
        word_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["methods"][0],
        instruction=(
            "Write `## Methods` with sub-sections:\n"
            "### Study design and cohort\n"
            "  Database (using the exact registered Source database display name "
            "from ANALYZED POPULATION when supplied; never raw database keys), "
            "setting, and time period. State the analyzed population "
            "exactly as ANALYZED POPULATION does: the criteria the source export "
            "applied and the plan's predicates, or that every input row was "
            "analyzed. State no inclusion or exclusion criterion it does not list.\n"
            "### Variables\n"
            "  State the primary exposure or predictor and outcome. The host states "
            "which adjustment covariates or predictors the primary model used. Do not "
            "enumerate either list. For each variable you describe, state only the "
            "verified precomputed representation and analysis window. A "
            "precomputed maximum, minimum, mean, or first value must not be "
            "reinterpreted using the source concept's default aggregation rule.\n"
            "  Include every baseline variable listed in the verified "
            "EXECUTED METHOD BOUNDARY, not only model adjustment covariates. "
            "Use its exact executed representation and the supplied reader label; "
            "mentioning a variable only in Introduction or Table 1 is insufficient. "
            "A missingness or availability count alone does not describe its representation. "
            "Name each accepted baseline in a separate, number-free sentence with "
            "its executed representation and owning evidence citation. The host places "
            "numeric source definitions and windows separately. Do not replace the "
            "accepted names with generic lists such as vital signs or laboratory tests.\n"
            "  Attach an exact allowed {evidence:<id>} token to each current-study "
            "method sentence, including variable introductions and analysis choices; "
            "a citation on a later sentence does not authorize an earlier one.\n"
            "  Introduce the named variable in every Variables paragraph; do not "
            "start one with an unanchored pronoun or 'the representation'. "
            "Recorded source definitions are not independent clinical validation.\n"
            "  An observation window is not a landmark design. Describe a "
            "landmark, exclusion, follow-up origin or time-varying analysis only "
            "when the executed method boundary explicitly records it. A binary "
            "hospitalization outcome remains a hospitalization outcome even when "
            "its precomputed column was materialized in an early observation window.\n"
            "### Statistical analysis\n"
            "  Model family (logistic regression / Cox / clustering), adjustment "
            "set, sensitivity analyses (multiple-testing correction, subgroup "
            "analysis, ICU-rule-specific strata or missingness-pattern audits "
            "raised by the research context).\n"
            "  Copy the executed adjustment set from the machine digest exactly "
            "and keep that same set in Results; do not infer or substitute a "
            "different covariate.\n"
            "### Software and reproducibility\n"
            "  State that analyses were conducted through the EasyICU "
            "research-agent pipeline and describe only run artifacts named in "
            "the machine digest. Do not claim that any artifact is released, "
            "public, or supplementary material; the host owns release facts.\n"
            "Numbers in Methods: the host places exact sentences for the recorded "
            "exposure and outcome definitions and windows, and for each owner's "
            "executed design (its time grid or landmark, follow-up, model, test "
            "alpha and cutpoints), under Variables. The host deletes any other "
            "Methods sentence that states a number, so describe those choices in "
            "words without restating their numbers.\n"
            "Target: 400-600 words. Cite at least one exact method-source key "
            "from the literature digest when available; do not cite a disease "
            "definition paper as statistical-method authority. Use reader-facing "
            "clinical labels; never expose raw variable names, snake_case ids, "
            "reason codes, or host/runtime terminology."
        ),
        max_tokens=4096,
        required_subsections=(
            "Study design and cohort",
            "Variables",
            "Statistical analysis",
            "Software and reproducibility",
        ),
    ),
    ManuscriptSectionSpec(
        key="results",
        section_name="Results",
        word_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["results"][0],
        instruction=(
            "Write `## Results` with sub-sections:\n"
            "### Cohort characteristics\n"
            "  State stepwise cohort attrition (each registered exclusion rule with "
            "its excluded count and remaining count), cohort N, and main baseline "
            "distribution summaries. When `table_one` is available, call the "
            "display `Table 1` in prose and cite {evidence:table_one}.\n"
            "### Primary outcome\n"
            "  Report the overall outcome count and proportion from the digest, "
            "with its exact owning evidence id, or use the supplied outcome "
            "claim token. Do not invent an outcome_rate alias. This subsection "
            "needs a supported outcome fact, not only a definition of the endpoint.\n"
            "### Primary association\n"
            "  Report the approved primary analysis, citing its registered "
            "evidence. Include effect sizes and confidence intervals only when "
            "explicitly supplied and authorized by the machine digest. Preserve "
            "the supplied confidence level; never assume 95%. For "
            "descriptive counts-only results, report observed events, "
            "denominators, and proportions here; do not imply an estimated "
            "association. Do not invent missing estimates, uncertainty, "
            "tests, or evidence ids.\n"
            "  Report a p-value only when the machine digest names the exact "
            "test and its scientific role. Report every registered model diagnostic "
            "(such as nonlinearity Wald tests or AIC/BIC comparisons) and every "
            "registered sensitivity analysis promised in Methods; never relabel a "
            "non-linearity, functional-form, calibration, or goodness-of-fit p-value "
            "as the primary association test.\n"
            "  Name the exact metric and contrast for every reported value; "
            "never use an unlabelled `point estimate`, `score`, or `range`.\n"
            "  When the machine digest supplies a host-authorized scientific "
            "claim, use its exact `{claim:<step>.<claim>}` token as a standalone "
            "sentence alone on its own line, as its own paragraph, instead of "
            "independently wording the direction. Emit only "
            "the token; never reproduce its digest prose.\n"
            "  When the machine digest supplies a `reportable_survival_results` "
            "block, report the RMST horizon, exposed and comparator RMST, signed "
            "RMST difference and its confidence interval here in one numeric "
            "sentence. Its adjusted hazard ratios and proportional-hazards decision "
            "are host claims: place their tokens and never word a hazard ratio or "
            "its direction yourself. Do not report an unauthorized constant hazard "
            "ratio.\n"
            "### Sensitivity and subgroup analyses\n"
            "  When the digest records zero sensitivity result rows, report "
            "only that registered count using `The recorded sensitivity "
            "analysis result count was <n> {evidence:<owner>}.` Do not claim "
            "that an unexecuted sensitivity analysis was performed, that "
            "estimates were stable, or that a model failed to converge. "
            "Do not turn a planned method into an executed result.\n"
            "  Multiple-testing result, subgroup heterogeneity, E-value if "
            "available. When the machine digest supplies a "
            "`reportable_descriptive_results` block, report its overall outcome "
            "count/risk and the question-relevant exposure-source or exposure-level "
            "groups, including their supplied uncertainty, without calculating "
            "contrasts. When the machine digest supplies a "
            "`reportable_secondary_results` block, report its level-specific "
            "risks with their intervals, the crude Cochran-Armitage trend test, "
            "the adjusted per-level ratio with its interval and, only when the "
            "block has them, the continuous-outcome medians and IQRs with their "
            "crude Jonckheere-Terpstra test. Call each test crude or adjusted as "
            "the block labels it and preserve its interpretation ceilings; do "
            "not calculate or infer an unsupported direction.\n"
            "### ICU-specific quality control\n"
            "  Report any ICU-rule-specific finding raised by the "
            "research-context validators (e.g. a stratum where a derived score "
            "collapsed to a degenerate value, a missingness pattern that "
            "violated an aggregation rule). Cite the corresponding registered "
            "evidence id. Omit this subsection if no such finding was produced.\n"
            "When `publication_figure_contract` is available, call the canonical "
            "result display `Figure 1` at least once in the Results subsection "
            "whose claim it supports. Do not invent a table or figure callout "
            "when its evidence id is absent.\n"
            "Target: 400-600 words. Every numeric claim MUST have an "
            "{evidence:id} citation. Use reader-facing clinical labels; do not "
            "expose raw snake_case identifiers, internal reason codes, or "
            "host/runtime terminology. Use integer counts, two-decimal "
            "percentages, and at most three decimals for effects and confidence "
            "limits."
        ),
        max_tokens=4096,
        required_subsections=(
            "Cohort characteristics",
            "Primary outcome",
            "Primary association",
            "Sensitivity and subgroup analyses",
        ),
    ),
    ManuscriptSectionSpec(
        key="discussion",
        section_name="Discussion",
        word_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["discussion"][0],
        paragraph_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["discussion"][1],
        instruction=(
            "Write `## Discussion` with 4-5 concise paragraphs (roughly 400-650 words; "
            "do not inflate a descriptive study to meet a quota):\n"
            "- Para 1: Restate the main finding and interpret it cautiously in "
            "the context of the results. When the digest supplies its "
            "`{claim:<step>.<claim>}` token, give the token alone as its own "
            "paragraph and interpret it "
            "in the next paragraph without repeating its estimate, interval or "
            "direction.\n"
            "- Para 2: Compare with prior literature and explain where this "
            "study agrees or diverges.\n"
            "- Para 3: Discuss alternative explanations only if supported by the "
            "supplied literature. Do not invent mechanisms or imply that a descriptive "
            "analysis tested those explanations. Omit this paragraph if unsupported.\n"
            "- Para 4: Clinical implications, limits to generalisability, and why "
            "the result should not be over-interpreted.\n"
            "- Para 5: Methodological strengths, evidence traceability, ICU-aware "
            "rules, and the reproducibility conditions that materially affect "
            "interpretation. Do not list artifacts or praise the pipeline.\n"
            "Requirements: full prose only, no bullets, no recommendations or "
            "causal claims, and at least one evidence citation or literature "
            "citation in each paragraph when available. Do not collapse the "
            "discussion into a two-sentence stub. Cite a screened direct "
            "comparator when available, and state the specific population, "
            "time-zero, estimand, or analysis difference instead of claiming "
            "novelty from database choice alone. Use reader-facing clinical "
            "labels; do not expose raw snake_case identifiers, internal reason "
            "codes, or host/runtime terminology. Avoid generic prose that could "
            "be copied unchanged into an unrelated ICU study. Name the exact "
            "statistical metric and comparison for every current-study number; "
            "omit an evidence value when its metric is not identified."
        ),
        max_tokens=4096,
    ),
    ManuscriptSectionSpec(
        key="limitations",
        section_name="Limitations",
        word_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["limitations"][0],
        paragraph_target=MANUSCRIPT_SECTION_LENGTH_TARGETS["limitations"][1],
        instruction=(
            "Write `## Limitations` — one paragraph, 150-250 words. Include at "
            "least:\n"
            "1. Observational design → no causal inference, residual "
            "confounding.\n"
            "2. Single database cohort → limited external "
            "generalisability.\n"
            "3. One ICU-specific limitation drawn from the registered evidence, "
            "expressed in concept-neutral terms — e.g. component-level "
            "missingness in a derived-score input, ordinal-score aggregation "
            "choice, time-window definition. Do not invent an ICU limitation "
            "that is not supported by a registered audit finding.\n"
            "4. Automated-pipeline limitation: execution artifacts and adapters "
            "require independent review. Mention LLM-generated analysis code only "
            "when the machine digest explicitly records that generation mode.\n"
            "Do not place `{claim:...}` tokens here: a host claim reports a result, "
            "not a limitation. State the limit itself, with its evidence citation."
        ),
        max_tokens=1024,
    ),
    ManuscriptSectionSpec(
        key="conclusion",
        section_name="Conclusion",
        instruction=(
            "## Conclusion\n"
            "1-2 sentences. A generic validation caveat alone is incomplete. "
            "Use a complete host-authorized claim token for the "
            "study interpretation. An evidence citation alone does not authorize "
            "a free-form conclusion. For a validation caveat use the neutral "
            "sentence `Independent validation is required.` with an exact "
            "supporting evidence or literature citation when available.\n\n"
            "If a host-authorized scientific claim is supplied, place its exact "
            "`{claim:<step>.<claim>}` token alone on its own line for the current-study "
            "conclusion; the host will render and cite it. Do not write funding, "
            "ethics, conflicts, data/code availability, or release statements; "
            "the host owns those administrative facts. Use reader-facing "
            "clinical labels; do not expose raw snake_case identifiers, internal "
            "reason codes, or host/runtime terminology. Name the exact "
            "statistical metric and comparison for every numeric result; omit "
            "an evidence value when its metric is not identified."
        ),
        max_tokens=512,
    ),
)


MANUSCRIPT_WRITER_CONTRACT_VERSION = "41"


def manuscript_section_specs(analysis_plan: AnalysisPlan | None = None):
    """Share the exact plan-derived Results contract across all Writer paths."""
    if analysis_plan is None:
        return MANUSCRIPT_SECTION_SPECS
    prediction = canonical_analysis_family(analysis_plan.analysis_type) == "prediction_model"
    return tuple(
        replace(
            spec, instruction=result_section_instruction(analysis_plan),
            required_subsections=required_result_subsections(analysis_plan),
        ) if spec.key == "results" else replace(
            spec, instruction=spec.instruction + (
                "\nFor prediction, Abstract Results must carry the held-out discrimination metric and "
                "its registered confidence interval, plus the frequency of the outcome in the same "
                "validation set. Give one sentence interpreting the held-out metric in Conclusions "
                "within the study cohort. Use the registered prediction landmark in Methods."
            ),
        ) if spec.key == "abstract" and prediction else spec
        for spec in MANUSCRIPT_SECTION_SPECS
    )


def manuscript_writer_contract_sha256() -> str:
    """Return the stable identity of the reader-facing Writer contract.

    Report-only resume may reuse a prior free-form scaffold only while both
    the executed analysis ledger and this contract remain unchanged.  The
    explicit version covers shared Writer policy outside the section specs;
    it must be bumped whenever that policy changes.
    """

    payload = {
        "contract_version": MANUSCRIPT_WRITER_CONTRACT_VERSION,
        "sections": [
            {
                "key": spec.key,
                "section_name": spec.section_name,
                "instruction": spec.instruction,
                "max_tokens": spec.max_tokens,
                "required_subsections": list(spec.required_subsections),
            }
            for spec in MANUSCRIPT_SECTION_SPECS
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ensure_section_heading(spec: ManuscriptSectionSpec, text: str) -> str:
    """Restore only the mechanical heading owned by the section contract."""

    stripped = str(text or "").strip()
    if not stripped:
        return stripped
    if spec.key == "title":
        if stripped.startswith("# "):
            return stripped
        first, *rest = stripped.splitlines()
        return "\n".join([f"# {first.lstrip('# ').strip()}", *rest]).strip()
    expected = f"## {spec.section_name}"
    if any(line.strip() == expected for line in stripped.splitlines()):
        return stripped
    return f"{expected}\n\n{stripped}"


def disclose_executed_models(manuscript: str, models: Sequence[str], *, language: str = "en") -> str:
    """Render the legacy disclosure format for archived manuscript replay."""
    methods = re.search(r"^##[ \t]+(?:Methods|方法)[ \t]*$", manuscript, flags=re.MULTILINE | re.IGNORECASE)
    if not methods or not models:
        return manuscript
    identities = ", ".join(f"`{model}`" for model in models)
    disclosure = (
        f"本次运行记录的语言模型为 {identities}。" if language == "zh"
        else f"The language model identities recorded for this EasyICU run were {identities}."
    )
    return f"{manuscript[:methods.end()]}\n\n{disclosure}{manuscript[methods.end():]}"


def _missing_required_subsections(
    spec: ManuscriptSectionSpec,
    text: str,
) -> tuple[str, ...]:
    """Return required level-three headings that are absent or have no prose."""

    lines = str(text or "").splitlines()
    missing: list[str] = []
    if spec.key != "title":
        prose = "\n".join(
            line for line in lines if not line.lstrip().startswith("#") and line.strip()
        )
        prose = re.sub(r"<!--.*?-->", "", prose, flags=re.S)
        if not re.search(r"[A-Za-z]{2,}", prose):
            missing.append("section body")
    for subsection in spec.required_subsections:
        expected = f"### {subsection}".casefold()
        heading_index = next(
            (
                index
                for index, line in enumerate(lines)
                if line.strip().casefold() == expected
            ),
            None,
        )
        if heading_index is None:
            missing.append(subsection)
            continue
        next_heading_index = next(
            (
                index
                for index in range(heading_index + 1, len(lines))
                if lines[index].lstrip().startswith("#")
            ),
            len(lines),
        )
        if not any(
            line.strip() for line in lines[heading_index + 1 : next_heading_index]
        ):
            missing.append(subsection)
    return tuple(missing)


def _assemble_scientific_sections(sections: Mapping[str, str]) -> str:
    return "\n\n".join(
        sections[spec.key].strip()
        for spec in MANUSCRIPT_SECTION_SPECS
        if sections.get(spec.key, "").strip()
    )


_SENTENCE_EXCERPT_CODES = frozenset({
    "MANUSCRIPT_REPEATED_SENTENCE",
    "MANUSCRIPT_REPEATED_PARAGRAPH",
    "MANUSCRIPT_METRIC_UNNAMED",
    "MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING",
    "MANUSCRIPT_SECTION_TRUNCATED",
})
_SUBSECTION_EXCERPT_CODES = frozenset({
    "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY",
    "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY",
})


def _quality_repair_specs(
    scientific: str,
    *,
    expected_display_labels: tuple[str, ...] = (),
    reader_display_labels: Mapping[str, str] | None = None,
    expected_baseline_mentions: Mapping[str, tuple[str, ...]] | None = None,
    expected_primary_result_facts: Sequence = (),
    analysis_plan: AnalysisPlan | None = None,
    repairable_warning_codes: frozenset[str] = frozenset(),
    registered_diagnostic_kinds: Sequence[str] | frozenset[str] | set[str] | None = None,
    require_section_completeness: bool = False,
    review_findings: Sequence[ManuscriptQualityFinding] | None = None,
) -> tuple[tuple[ManuscriptSectionSpec, str], ...]:
    """Map deterministic manuscript findings to their section owners."""

    from .manuscript_quality import audit_manuscript_quality

    by_key = {spec.key: spec for spec in manuscript_section_specs(analysis_plan)}
    section_keys = {
        "Title": ("title",),
        "Abstract": ("abstract",),
        "Introduction": ("introduction",),
        "Methods": ("methods",),
        "Results": ("results",),
        "Discussion": ("discussion",),
        "Limitations": ("limitations",),
        "Conclusion": ("conclusion",),
        "Methods/Results": ("methods", "results"),
    }
    from .manuscript_finding_classes import ADVISORY_STYLE_CODES

    findings = review_findings if review_findings is not None else audit_manuscript_quality(
        scientific,
        expected_primary_result_facts=expected_primary_result_facts,
        analysis_plan=analysis_plan,
        expected_display_labels=expected_display_labels,
        reader_display_labels=reader_display_labels,
        expected_baseline_mentions=expected_baseline_mentions,
        require_administrative_sections=False,
        registered_diagnostic_kinds=registered_diagnostic_kinds,
        require_section_completeness=require_section_completeness,
    ).findings
    repair_findings = [
        finding for finding in findings
        if finding.severity == "error" and finding.section in section_keys
        and (review_findings is None or finding.code not in ADVISORY_STYLE_CODES)
    ]
    # An allowlisted warning can use the revision already prompted by an error.
    if repair_findings and repairable_warning_codes:
        repair_findings.extend(
            finding for finding in findings
            if (finding.severity == "warning" and finding.code in repairable_warning_codes)
            or (review_findings is not None and finding.severity == "error"
                and finding.code in ADVISORY_STYLE_CODES)
        )
    messages: dict[str, list[str]] = {}
    for finding in repair_findings:
        owner_keys = section_keys.get(finding.section, ())
        if finding.code == "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT":
            # Results are the executed-result reporting surface.  When the two
            # sections disagree, repair the Methods description to the exact
            # machine digest instead of paying for a second free-form Results
            # rewrite that could move the reported estimate.
            owner_keys = ("methods",)
        for key in owner_keys:
            detail = f"{finding.code}: {finding.message}"
            if finding.excerpts:
                bounded = bound_feedback_excerpts(finding.excerpts)
                separator = " | " if finding.code in _SENTENCE_EXCERPT_CODES else "; "
                detail += " Offending text: " + separator.join(bounded)
            if finding.code == "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE":
                detail += "\n" + baseline_naming_instruction({
                    name: aliases for name, aliases in (expected_baseline_mentions or {}).items()
                    if name in finding.excerpts
                })
            messages.setdefault(key, []).append(detail)
    return tuple(
        (by_key[key], "\n".join(f"- {message}" for message in values))
        for key, values in messages.items()
    )


def quality_repair_section_keys(
    manuscript: str,
    *,
    expected_display_labels: tuple[str, ...] = (),
    reader_display_labels: Mapping[str, str] | None = None,
    expected_baseline_mentions: Mapping[str, tuple[str, ...]] | None = None,
    analysis_plan: AnalysisPlan | None = None,
) -> tuple[str, ...]:
    """Return the Writer section owners selected by the quality contract.

    This read-only projection lets report-only migration tools explain which
    sections would be regenerated without duplicating the finding-to-owner
    policy or issuing a Provider request.
    """

    return tuple(
        spec.key
        for spec, _detail in _quality_repair_specs(
            manuscript,
            analysis_plan=analysis_plan,
            expected_display_labels=expected_display_labels,
            reader_display_labels=reader_display_labels,
            expected_baseline_mentions=expected_baseline_mentions,
        )
    )


def quality_repair_section_errors(
    manuscript: str,
    *,
    expected_display_labels: tuple[str, ...] = (),
    reader_display_labels: Mapping[str, str] | None = None,
    expected_baseline_mentions: Mapping[str, tuple[str, ...]] | None = None,
    expected_primary_result_facts: Sequence = (),
    analysis_plan: AnalysisPlan | None = None,
    repairable_warning_codes: frozenset[str] = frozenset(),
    registered_diagnostic_kinds: Sequence[str] | frozenset[str] | set[str] | None = None,
    require_section_completeness: bool = False,
    review_findings: Sequence[ManuscriptQualityFinding] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Map errors and any accompanying allowed warnings to their section owners."""

    return {
        spec.key: (detail,)
        for spec, detail in _quality_repair_specs(
            manuscript,
            analysis_plan=analysis_plan,
            expected_primary_result_facts=expected_primary_result_facts,
            expected_display_labels=expected_display_labels,
            reader_display_labels=reader_display_labels,
            expected_baseline_mentions=expected_baseline_mentions,
            repairable_warning_codes=repairable_warning_codes,
            registered_diagnostic_kinds=registered_diagnostic_kinds,
            require_section_completeness=require_section_completeness,
            review_findings=review_findings,
        )
    }


def _remaining_quality_errors(
    scientific: str,
    *,
    expected_display_labels: tuple[str, ...] = (),
    reader_display_labels: Mapping[str, str] | None = None,
    expected_baseline_mentions: Mapping[str, tuple[str, ...]] | None = None,
    analysis_plan: AnalysisPlan | None = None,
) -> tuple[tuple[str, str, str], ...]:
    from .manuscript_quality import audit_manuscript_quality

    return tuple(
        (
            finding.code,
            finding.section,
            finding.message
            + (
                " Offending text: " + "; ".join(finding.excerpts)
                if finding.excerpts
                else ""
            ),
        )
        for finding in audit_manuscript_quality(
            scientific,
            analysis_plan=analysis_plan,
            expected_display_labels=expected_display_labels,
            reader_display_labels=reader_display_labels,
            expected_baseline_mentions=expected_baseline_mentions,
            require_administrative_sections=False,
        ).findings
        if finding.severity == "error"
    )


def _baseline_mentions_for_common(common: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    return baseline_reporting_mentions(
        common.get("context"), common.get("reader_display_labels"),
    )


def _leading_with_analyzed_population(
    call_section: Callable[..., str], common: Mapping[str, Any],
) -> Callable[..., str]:
    """Lead every section request with the population the instructions name.

    The instructions ask for the analyzed population as ANALYZED POPULATION
    states it.  The block is built once per manuscript from the plan and
    context the requests already carry, so a draft, its structural retry and
    each bounded repair read the same population.
    """

    plan = common.get("analysis_plan")
    block = writer_population_block(
        analyzed_population(plan=plan, context=common.get("context")),
        downstream_landmark=any(
            step.method == "signed_landmark_analysis_cohort"
            for step in getattr(plan, "steps", ())
        ),
    )

    def call(*, instruction: str, **kwargs: Any) -> str:
        return call_section(instruction=block + instruction, **kwargs)

    return call


def _existing_scientific_sections(manuscript: str, *, accept_aliases: bool = False) -> dict[str, str]:
    """Project an existing scaffold back onto the eight Writer owners."""

    text = str(manuscript or "")
    sections: dict[str, str] = {}
    first_level_two = re.search(r"^##\s+", text, flags=re.M)
    title = text[: first_level_two.start() if first_level_two else len(text)].strip()
    if title:
        sections["title"] = title
    matches = list(re.finditer(r"^##\s+([^\n]+?)\s*$", text, flags=re.M))
    key_by_name = {
        spec.section_name.casefold(): spec.key
        for spec in MANUSCRIPT_SECTION_SPECS
        if spec.key != "title"
    }
    if accept_aliases:
        key_by_name.update(_WRITER_SECTION_ALIASES)
    for index, match in enumerate(matches):
        key = key_by_name.get(match.group(1).strip().casefold())
        if key is None:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[key] = text[match.start() : end].strip()
    return sections


def repair_existing_manuscript_sections(
    manuscript: str,
    *,
    call_section: Callable[..., str],
    common: Mapping[str, Any],
    administrative_authority: ManuscriptAdministrativeAuthority | None = None,
    checkpoint: Callable[[str], None] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Regenerate only section owners named by deterministic quality errors."""

    call_section = _leading_with_analyzed_population(call_section, common)
    from .manuscript_quality import (
        repair_reader_internal_phrases,
        repair_reader_structure_from_existing_prose,
        repair_registered_display_callouts,
    )

    manuscript, _structural_repairs = repair_reader_structure_from_existing_prose(
        manuscript, analysis_plan=common.get("analysis_plan"),
    )
    manuscript, _phrase_repairs = repair_reader_internal_phrases(
        manuscript,
        reader_display_labels=common.get("reader_display_labels", {}),
        manuscript_language=str(common.get("language") or "en"),
    )
    sections = _existing_scientific_sections(manuscript)
    from .manuscript_quality import expected_manuscript_display_labels

    display_labels = expected_manuscript_display_labels(
        tuple(common.get("evidence_ids") or ())
    )
    manuscript, _display_repairs = repair_registered_display_callouts(
        manuscript,
        expected_display_labels=display_labels,
        analysis_plan=common.get("analysis_plan"),
    )
    sections = _existing_scientific_sections(manuscript)
    repaired_keys: list[str] = []
    scientific = _assemble_scientific_sections(sections)
    for attempt in range(2):
        repair_specs = _quality_repair_specs(
            scientific,
            analysis_plan=common.get("analysis_plan"),
            expected_display_labels=display_labels,
            reader_display_labels=common.get("reader_display_labels", {}),
            expected_baseline_mentions=_baseline_mentions_for_common(common),
        )
        if not repair_specs:
            administrative = render_manuscript_administrative_sections(
                administrative_authority
            )
            return "\n\n".join((scientific, administrative)), tuple(repaired_keys)
        for spec, error_detail in repair_specs:
            repair_instruction = (
                "READER-QUALITY CONTRACT MIGRATION:\n"
                + f"Fix these section-owned errors:\n{error_detail}\n"
                + "Regenerate the complete section from the same evidence. Do not add "
                + "results, change executed methods, repeat excerpts, expose raw ids, "
                + "or mention this repair. Use clinical concepts and analysis windows. "
                + "Name the exact digest metric instead of `point estimate` or numeric "
                + "`robustness`; omit unsupported sentences. Preserve required headings "
                + "and every evidence-supported Table/Figure callout. Use integer "
                + "counts, two-decimal percentages, and at most three decimals for "
                + "effects and confidence limits. Emit claim tokens alone; never copy "
                + "their digest prose."
                + (
                    " This is the final bounded repair attempt; verify every "
                    "offending term is absent before returning."
                    if attempt == 1
                    else ""
                )
            )
            repaired = _ensure_section_heading(
                spec,
                _call_section_with_truncation_recovery(
                    spec,
                    call_section=call_section,
                    instruction=spec.instruction,
                    repair_feedback=repair_instruction,
                    max_tokens=_repair_initial_max_tokens(spec),
                    common=common,
                ),
            )
            missing_subsections = _missing_required_subsections(spec, repaired)
            if missing_subsections:
                raise ManuscriptSectionContractError(
                    section_name=spec.section_name,
                    missing_subsections=missing_subsections,
                )
            sections[spec.key] = repaired
            if checkpoint:
                checkpoint(_assemble_scientific_sections(sections))
            if spec.key not in repaired_keys:
                repaired_keys.append(spec.key)
        scientific = _assemble_scientific_sections(sections)
        scientific, _repair_rounding = repair_reader_structure_from_existing_prose(
            scientific, analysis_plan=common.get("analysis_plan"),
        )
        scientific, _phrase_repairs = repair_reader_internal_phrases(
            scientific,
            reader_display_labels=common.get("reader_display_labels", {}),
            manuscript_language=str(common.get("language") or "en"),
        )
        scientific, _display_repairs = repair_registered_display_callouts(
            scientific,
            expected_display_labels=display_labels,
            analysis_plan=common.get("analysis_plan"),
        )
        sections = _existing_scientific_sections(scientific)

    remaining = _remaining_quality_errors(
        scientific,
        analysis_plan=common.get("analysis_plan"),
        expected_display_labels=display_labels,
        reader_display_labels=common.get("reader_display_labels", {}),
        expected_baseline_mentions=_baseline_mentions_for_common(common),
    )
    administrative = render_manuscript_administrative_sections(administrative_authority)
    candidate = "\n\n".join((scientific, administrative))
    if remaining:
        raise ManuscriptReaderQualityContractError(
            findings=remaining, manuscript=candidate,
            repaired_section_keys=tuple(repaired_keys),
        )
    return candidate, tuple(repaired_keys)


_NUMBER_OUTSIDE_TOKEN = re.compile(r"(?<![\w.])[+−-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?!\w)")
_PRESERVED_VALUE = re.compile(r"\{(?:manuscript|audit)_value:[^{}]*\}")
_BINDING_TOKEN_RE = re.compile(r"\{(?:evidence|claim):[^{}\s]+\}|\[@[^\]\n]+\]")


def manuscript_binding_tokens(text: str) -> list[str]:
    """Exact binding identities shared by the repair prompt and its guard."""
    return _BINDING_TOKEN_RE.findall(text)


_WRITER_SECTION_ALIASES = {
    "摘要": "abstract",
    "background": "introduction",
    "背景": "introduction",
    "引言": "introduction",
    "method": "methods",
    "materials and methods": "methods",
    "methods and analysis": "methods",
    "方法": "methods",
    "findings": "results",
    "结果": "results",
    "研究结果": "results",
    "讨论": "discussion",
    "strengths and limitations": "limitations",
    "局限性": "limitations",
    "conclusions": "conclusion",
    "结论": "conclusion",
}


def manuscript_section_key(section_name: str) -> str:
    """Locate contract feedback on the same section key the Writer receives."""
    name = section_name.strip().casefold()
    return next(
        (spec.key for spec in MANUSCRIPT_SECTION_SPECS if spec.section_name.casefold() == name),
        _WRITER_SECTION_ALIASES.get(name, name),
    )


_FINDING_LINE_SPLIT_RE = re.compile(
    r"\n(?=[ \t]*-[ \t]+(?:MANUSCRIPT_[A-Z0-9_]+|OWNER_CLAIM_TARGET_ABSENT)\b)"
)
_REPEATED_EARLIER_RE = re.compile(r"stated earlier in ([^;]+) is repeated verbatim")
_REQUIRED_SUBSECTION_RE = re.compile(r"Required subsection '([^']+)'")


def _feedback_facts_from_entry(code: str, section: str, entry: str) -> dict[str, Any]:
    head = entry.splitlines()[0] if entry else ""
    facts: dict[str, Any] = {}
    excerpts: tuple[str, ...] = ()
    if " Offending text: " in head:
        raw_excerpts = head.split(" Offending text: ", 1)[1]
        parts = (
            raw_excerpts.split(" | ")
            if code in _SENTENCE_EXCERPT_CODES
            else raw_excerpts.split("; ")
        )
        excerpts = bound_feedback_excerpts(parts)
        if excerpts:
            facts["excerpts"] = list(excerpts)
    if code in _SUBSECTION_EXCERPT_CODES:
        subsection = excerpts[0] if excerpts else ""
        if not subsection and (match := _REQUIRED_SUBSECTION_RE.search(head)):
            subsection = match.group(1)
        if subsection:
            facts["subsection"] = bound_feedback_excerpt(subsection)
    if code == "MANUSCRIPT_REPEATED_SENTENCE":
        owner = next(
            (spec.section_name for spec in MANUSCRIPT_SECTION_SPECS if spec.key == section),
            section,
        )
        earlier: list[str] = []
        if match := _REPEATED_EARLIER_RE.search(head):
            raw_where = match.group(1).strip()
            if raw_where.casefold() != "the manuscript":
                earlier = [part.strip() for part in raw_where.split(",") if part.strip()]
        facts["sections"] = list(bound_feedback_excerpts((*earlier, owner)))
    return facts


def manuscript_repair_feedback(
    errors: Mapping[str, Sequence[str]],
) -> tuple[RepairFeedback, ...]:
    items: list[RepairFeedback] = []
    for section, rows in errors.items():
        for row in rows:
            for entry in _FINDING_LINE_SPLIT_RE.split(row):
                codes = (
                    re.findall(r"\b(?:MANUSCRIPT_[A-Z0-9_]+|OWNER_CLAIM_TARGET_ABSENT)\b", entry)
                    or ["MANUSCRIPT_EDITORIAL_FINDING"]
                )
                for code in codes:
                    items.append(
                        RepairFeedback(code, section, _feedback_facts_from_entry(code, section, entry))
                    )
    return tuple(items)


def manuscript_repair_regressions(
    before: Sequence[RepairFeedback], after: Sequence[RepairFeedback],
) -> tuple[RepairFeedback, ...]:
    previous = Counter((item.code, item.path) for item in before)
    candidate = Counter((item.code, item.path) for item in after)
    return tuple(
        RepairFeedback("MANUSCRIPT_REPAIR_REGRESSION", section, {"finding": code, "count": count})
        for (code, section), count in (candidate - previous).items()
    )


def _masked_section_values(text: str, *, prefix: str = "manuscript") -> tuple[str, dict[str, str]]:
    """Keep prior numeric literals local while a Writer revises their prose.

    The current section may contain host-projected small cells that the outbound
    digest intentionally suppresses. Send position-only opaque markers instead;
    restore the exact literals before any section, numeric or evidence checks.
    Audit tokens keep their exact identities and are never parsed as values.
    """
    from ..contracts.manuscript_sentence_context import (
        CLAIM_MARKER_PATTERN, EVIDENCE_LINK_PATTERN, EVIDENCE_TOKEN_PATTERN,
    )

    tokens = re.compile("|".join((
        EVIDENCE_TOKEN_PATTERN, EVIDENCE_LINK_PATTERN, CLAIM_MARKER_PATTERN,
        r"\{claim:[^{}\s]+\}", r"\[@[^\]\n]+\]",
    )))
    values: dict[str, str] = {}
    def mask(match: re.Match[str]) -> str:
        ordinal = format(len(values), "x").translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))
        marker = "{" + prefix + "_value:v" + ordinal + "}"
        values[marker] = match[0]
        return marker

    output, position = [], 0
    for token in tokens.finditer(text):
        output.extend((_NUMBER_OUTSIDE_TOKEN.sub(mask, text[position:token.start()]), token[0]))
        position = token.end()
    output.append(_NUMBER_OUTSIDE_TOKEN.sub(mask, text[position:]))
    return "".join(output), values


def report_only_authority_changes(before: str, after: str) -> tuple[str, ...]:
    """Locate changed literals or lost bindings in a report-only revision.

    The migration has no numeric binder for newly written literals. New facts
    can enter through registered claim tokens expanded by the host.
    """
    original, candidate = _existing_scientific_sections(before), _existing_scientific_sections(after)
    changed = []
    for key in sorted(original.keys() | candidate.keys()):
        previous, revised = original.get(key, ""), candidate.get(key, "")
        old_values = Counter(_masked_section_values(previous)[1].values())
        new_values = Counter(_masked_section_values(revised)[1].values())
        missing_bindings = Counter(manuscript_binding_tokens(previous)) - Counter(manuscript_binding_tokens(revised))
        if old_values != new_values or missing_bindings:
            changed.append(key)
    return tuple(changed)


def repair_named_manuscript_sections(
    manuscript: str,
    *,
    section_errors: Mapping[str, tuple[str, ...]],
    call_section: Callable[..., str],
    common: Mapping[str, Any],
    administrative_authority: ManuscriptAdministrativeAuthority | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Regenerate explicitly named Writer owners for an adjacent contract.

    The caller owns the adjacent validator and supplies only its rejected
    sentence excerpts. This function retains section dispatch, structural
    checks and final reader-quality validation in the manuscript owner.
    """

    call_section = _leading_with_analyzed_population(call_section, common)
    sections = _existing_scientific_sections(manuscript, accept_aliases=True)
    specs = {spec.key: spec for spec in manuscript_section_specs(common.get("analysis_plan"))}
    unknown = sorted(set(section_errors) - set(specs))
    if unknown:
        raise ValueError(
            "unknown manuscript section owner keys: " + ", ".join(unknown)
        )
    repaired_keys: list[str] = []
    for spec in specs.values():
        errors = tuple(section_errors.get(spec.key) or ())
        if not errors:
            continue
        detail, _feedback_values = _masked_section_values(
            "\n".join(
                item if item.lstrip().startswith("- ") else f"- {item}"
                for item in errors[:12]
            ),
            prefix="audit",
        )
        current_section, preserved_values = _masked_section_values(sections.get(spec.key, ""))
        protected_tokens = Counter(manuscript_binding_tokens(current_section))
        target_structure_block = ""
        if spec.key == "abstract":
            target_structure_block = (
                "\nTARGET REQUIRED LABELS (every label must appear with non-empty "
                "evidence-bound prose): **Background:**, **Methods:**, **Results:**, "
                "**Conclusions:**."
            )
        elif spec.required_subsections:
            target_structure_block = (
                "\nTARGET REQUIRED SUBSECTIONS (every heading must appear with "
                "substantive evidence-bound prose): "
                + ", ".join(f"`### {name}`" for name in spec.required_subsections)
                + "."
            )
        prefix = (
            "EVIDENCE-AUTHORITY CONTRACT REPAIR:\n"
            + "The adjacent deterministic claim policy rejected these sentences "
            + "owned by this section:\n"
        )
        suffix = (
            "\nRegenerate the complete section. For a numeric result or scientific "
            + "conclusion represented by a supplied claim, emit only its exact "
            + "`{claim:<step>.<claim>}` token, alone on its own line as its own "
            + "paragraph; the host supplies its "
            + "evidence citation. Other current-study methods or numeric facts "
            + "require an exact allowed `{evidence:<id>}` token. Do not paraphrase "
            + "a supplied result claim or append its token to prose. If a flagged claim sentence "
            + "has no registered evidence or host claim token, delete it completely rather than "
            + "rewriting it. Preserve required headings and do not mention "
            + "this repair. Preserve every existing numeric literal and its exact "
            + "evidence or claim token; do not substitute another registered value. "
            + "Add missing prose only from the same registered evidence. Finish "
            + "every required subsection and end in complete sentences. "
            + "The CURRENT SECTION uses opaque `{manuscript_value:...}` markers "
            + "for its existing numbers. Keep each marker exactly once, in its "
            + "original subsection; the host restores the literal before validation. "
            + "Do not copy `{audit_value:...}` diagnostic markers into the section."
            + target_structure_block
            + "\nTOKENS TO KEEP VERBATIM (retain at least these occurrence counts in this section):\n"
            + "\n".join(f"- {token}: {count} occurrence(s)" for token, count in protected_tokens.items())
            + "\nA correction changes only the rejected prose; keep the "
            + "existing evidence/claim tokens and other subsections verbatim."
        )
        instruction = _bound_repair_feedback_text(
            prefix=prefix,
            detail=detail,
            suffix=suffix,
        )
        repair_max_tokens = _repair_initial_max_tokens(spec)
        if any("MANUSCRIPT_SECTION_TRUNCATED" in item for item in errors):
            repair_max_tokens = _escalated_section_max_tokens(spec, repair_max_tokens)
        repaired = _ensure_section_heading(
            spec,
            _call_section_with_truncation_recovery(
                spec,
                call_section=call_section,
                instruction=spec.instruction + "\n\nCURRENT SECTION (retain its bound facts):\n" + current_section,
                repair_feedback=instruction,
                max_tokens=repair_max_tokens,
                common=common,
            ),
        )
        # A section response may contain additional level-two headings.
        # Only its requested section can participate in the repair checks.
        repaired = _existing_scientific_sections(repaired).get(spec.key, repaired)
        for marker, literal in preserved_values.items():
            repaired = repaired.replace(marker, literal)
        if _PRESERVED_VALUE.search(repaired):
            raise ValueError("MANUSCRIPT_REPAIR_AUTHORITY_CHANGED: unknown preserved-number marker")
        missing = _missing_required_subsections(spec, repaired)
        if missing:
            raise ManuscriptSectionContractError(
                section_name=spec.section_name,
                missing_subsections=missing,
            )
        from .manuscript_quality import _section_has_truncated_ending

        if spec.key != "title" and _section_has_truncated_ending(repaired):
            raise ManuscriptSectionTruncatedError(
                section_name=spec.section_name,
                max_tokens=repair_max_tokens,
                finish_reason=None,
                partial_text=repaired,
            )
        sections[spec.key] = repaired
        repaired_keys.append(spec.key)
    scientific = _assemble_scientific_sections(sections)
    from .manuscript_quality import (
        expected_manuscript_display_labels,
        repair_reader_internal_phrases,
        repair_reader_structure_from_existing_prose,
        repair_registered_display_callouts,
    )

    display_labels = expected_manuscript_display_labels(
        tuple(common.get("evidence_ids") or ())
    )
    scientific, _repair_rounding = repair_reader_structure_from_existing_prose(
        scientific, analysis_plan=common.get("analysis_plan"),
    )
    scientific, _display_repairs = repair_registered_display_callouts(
        scientific,
        expected_display_labels=display_labels,
        analysis_plan=common.get("analysis_plan"),
    )
    scientific, _phrase_repairs = repair_reader_internal_phrases(
        scientific,
        reader_display_labels=common.get("reader_display_labels", {}),
        manuscript_language=str(common.get("language") or "en"),
    )
    remaining = _remaining_quality_errors(
        scientific,
        analysis_plan=common.get("analysis_plan"),
        expected_display_labels=display_labels,
        reader_display_labels=common.get("reader_display_labels", {}),
        expected_baseline_mentions=_baseline_mentions_for_common(common),
    )
    administrative = render_manuscript_administrative_sections(administrative_authority)
    candidate = "\n\n".join((scientific, administrative))
    if remaining:
        # The adjacent owner may bind this completed draft and run its final
        # audits, or send their findings into its remaining bounded repair pass.
        # This exception does not establish manuscript or publication authority.
        raise ManuscriptReaderQualityContractError(
            findings=remaining, manuscript=candidate,
            repaired_section_keys=tuple(repaired_keys),
        )
    return candidate, tuple(repaired_keys)


def _repair_section_structure(
    spec: ManuscriptSectionSpec, section: str, *, call_section: Callable[..., str],
    common: Mapping[str, Any], receipts: list[Mapping[str, Any]] | None,
) -> str:
    missing = _missing_required_subsections(spec, section)
    if not missing:
        return section
    repair = BoundedRepair(automatic_retry_limit(DEFAULT_REPAIR_ATTEMPTS))
    if receipts is not None:
        receipts.append(repair.receipt)
    code = "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY"
    while missing and repair.available:
        feedback = RepairFeedback(code, spec.key, {"missing_subsections": list(missing)})
        repair.begin((feedback,))
        headings = ", ".join("the main section body" if name == "section body" else f"`### {name}`"
                             for name in missing)
        instruction = (
            spec.instruction + "\n\nSTRUCTURAL CONTRACT REPAIR:\n"
            + f"{feedback.code}: The previous draft omitted or left these subsections empty: {headings}. "
            "Regenerate the complete section with evidence-bound manuscript prose in every required subsection. "
            "Write the manuscript section without process notes."
        )
        try:
            section = _ensure_section_heading(
                spec,
                _call_section_with_truncation_recovery(
                    spec,
                    call_section=call_section,
                    instruction=instruction,
                    max_tokens=_repair_initial_max_tokens(spec),
                    common=common,
                    receipts=receipts,
                ),
            )
        except BaseException as exc:
            repair.finish("rejected", findings=(RepairFeedback(
                "MANUSCRIPT_SECTION_REPAIR_INTERRUPTED", spec.key, {"error_type": type(exc).__name__},
            ),))
            raise
        missing = _missing_required_subsections(spec, section)
        next_findings = (RepairFeedback(code, spec.key, {"missing_subsections": list(missing)}),) if missing else ()
        repair.finish("rejected" if missing else "resolved", findings=next_findings)
    if missing:
        raise ManuscriptSectionContractError(
            section_name=spec.section_name, missing_subsections=missing, repair_receipt=repair.receipt,
        )
    return section


def manuscript_attempt_batches(specs, workers, depends_on_prefix):
    """Keep citation-dependent attempts behind the prefix they can consume."""
    remaining = iter(specs)
    spec = next(remaining, None)
    while spec is not None:
        batch = [spec]
        spec = next(remaining, None)
        while spec is not None and len(batch) < workers and not depends_on_prefix(spec):
            batch.append(spec)
            spec = next(remaining, None)
        yield batch


def use_prefetched_manuscript_section(future, receipts, call_section, request_receipts, remember):
    """Resolve one prefetched attempt and send any retries through the regular caller."""
    first = iter((future,))

    def consume(**kwargs):
        prefetched = next(first, None)
        if prefetched is None:
            return call_section(**kwargs)
        try:
            cleaned = prefetched.result()
        finally:
            request_receipts.extend(receipts)
        remember(cleaned)
        return cleaned

    return consume


def drain_prefetched_manuscript_sections(pool, pending, request_receipts):
    """Retain receipts for sent work and let a control stop abort the run."""
    for future, _ in pending:
        future.cancel()
    pool.shutdown(wait=True)
    for _, receipts in pending:
        request_receipts.extend(receipts)
    for future, _ in pending:
        if not future.cancelled() and isinstance(error := future.exception(), ProgressControlSignal):
            raise error


def render_manuscript_sections(
    *,
    call_section: Callable[..., str],
    common: Mapping[str, Any],
    administrative_authority: ManuscriptAdministrativeAuthority | None = None,
    checkpoint: Callable[[str], None] | None = None,
    repair_receipts: list[Mapping[str, Any]] | None = None,
    dispatch_initial_sections: Callable[..., Any] | None = None,
) -> str:
    """Resolve section drafts in publication order before manuscript-wide checks."""

    call_section = _leading_with_analyzed_population(call_section, common)
    sections: dict[str, str] = {}
    from .manuscript_quality import expected_manuscript_display_labels

    display_labels = expected_manuscript_display_labels(
        tuple(common.get("evidence_ids") or ())
    )
    specs = manuscript_section_specs(common.get("analysis_plan"))
    dispatch = (
        dispatch_initial_sections(specs, call_section, common) if dispatch_initial_sections
        else nullcontext((spec, call_section) for spec in specs)
    )
    with dispatch as scheduled:
        for spec, section_call in scheduled:
            section = _ensure_section_heading(spec, _call_section_with_truncation_recovery(
                spec,
                call_section=section_call,
                instruction=spec.instruction,
                max_tokens=spec.max_tokens,
                common=common,
                receipts=repair_receipts,
            ))
            sections[spec.key] = _repair_section_structure(
                spec, section, call_section=call_section, common=common, receipts=repair_receipts,
            )
            if checkpoint:
                checkpoint(_assemble_scientific_sections(sections))

    scientific = _assemble_scientific_sections(sections)
    from .manuscript_quality import (
        repair_reader_internal_phrases,
        repair_reader_structure_from_existing_prose,
        repair_registered_display_callouts,
    )

    scientific, _structural_repairs = repair_reader_structure_from_existing_prose(
        scientific, analysis_plan=common.get("analysis_plan"),
    )
    scientific, _display_repairs = repair_registered_display_callouts(
        scientific,
        expected_display_labels=display_labels,
        analysis_plan=common.get("analysis_plan"),
    )
    scientific, _phrase_repairs = repair_reader_internal_phrases(
        scientific,
        reader_display_labels=common.get("reader_display_labels", {}),
        manuscript_language=str(common.get("language") or "en"),
    )
    sections = _existing_scientific_sections(scientific)
    # Small-model output can repeat one offending runtime phrase even after a
    # targeted rewrite.  Give only the still-failing section one final bounded
    # attempt, and reapply deterministic display rounding after every rewrite.
    # The quality gate remains fail-closed if either attempt leaves an error.
    for attempt in range(2):
        repair_specs = _quality_repair_specs(
            scientific,
            analysis_plan=common.get("analysis_plan"),
            expected_display_labels=display_labels,
            reader_display_labels=common.get("reader_display_labels", {}),
            expected_baseline_mentions=_baseline_mentions_for_common(common),
        )
        if not repair_specs:
            break
        for spec, error_detail in repair_specs:
            repair_instruction = (
                "READER-QUALITY CONTRACT REPAIR:\n"
                + "The assembled draft failed these deterministic checks owned by "
                + f"this section:\n{error_detail}\n"
                + "Regenerate the complete section from the same machine evidence. "
                + "Resolve every listed error without adding an unsupported result, "
                + "changing the executed method, exposing runtime identifiers, or "
                + "mentioning this repair. Preserve all required headings and labels."
                + (
                    " This is the final bounded repair attempt; verify every "
                    "offending excerpt is absent before returning."
                    if attempt == 1
                    else ""
                )
            )
            repaired = _ensure_section_heading(
                spec,
                _call_section_with_truncation_recovery(
                    spec,
                    call_section=call_section,
                    instruction=spec.instruction,
                    repair_feedback=repair_instruction,
                    max_tokens=(
                        _escalated_section_max_tokens(spec, _repair_initial_max_tokens(spec))
                        if "MANUSCRIPT_SECTION_TRUNCATED" in error_detail
                        else _repair_initial_max_tokens(spec)
                    ),
                    common=common,
                    receipts=repair_receipts,
                ),
            )
            missing_subsections = _missing_required_subsections(spec, repaired)
            if missing_subsections:
                raise ManuscriptSectionContractError(
                    section_name=spec.section_name,
                    missing_subsections=missing_subsections,
                )
            sections[spec.key] = repaired
            if checkpoint:
                checkpoint(_assemble_scientific_sections(sections))
        scientific = _assemble_scientific_sections(sections)
        scientific, _repair_rounding = repair_reader_structure_from_existing_prose(
            scientific, analysis_plan=common.get("analysis_plan"),
        )
        scientific, _phrase_repairs = repair_reader_internal_phrases(
            scientific,
            reader_display_labels=common.get("reader_display_labels", {}),
            manuscript_language=str(common.get("language") or "en"),
        )
        sections = _existing_scientific_sections(scientific)

    remaining = _remaining_quality_errors(
        scientific,
        analysis_plan=common.get("analysis_plan"),
        expected_display_labels=display_labels,
        reader_display_labels=common.get("reader_display_labels", {}),
        expected_baseline_mentions=_baseline_mentions_for_common(common),
    )
    administrative = render_manuscript_administrative_sections(administrative_authority)
    candidate = "\n\n".join(part for part in (scientific, administrative) if part)
    if remaining:
        raise ManuscriptReaderQualityContractError(
            findings=remaining, manuscript=candidate,
            repaired_section_keys=tuple(sections),
        )
    return candidate


__all__ = [
    "MANUSCRIPT_SECTION_SPECS",
    "MANUSCRIPT_WRITER_CONTRACT_VERSION",
    "ManuscriptReaderQualityContractError",
    "ManuscriptSectionContractError",
    "ManuscriptSectionTruncatedError",
    "ManuscriptSectionSpec",
    "manuscript_writer_contract_sha256",
    "quality_repair_section_keys",
    "repair_named_manuscript_sections",
    "repair_existing_manuscript_sections",
    "quality_repair_section_errors",
    "render_manuscript_sections",
]
