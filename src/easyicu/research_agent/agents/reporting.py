"""AnalyzerAgent and WriterAgent (interpretation + manuscript)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from ..providers.protocol import LLMClient, LLMMessage
from ..providers.clients import (
    clear_provider_call_receipt,
    current_provider_call_receipt,
    safe_provider_finish_reason,
)
from ..providers.factory import authorized_complete
from ..providers.llm import llm_is_mockish
from ..providers.structured_diagnostics import safe_provider_request_error_category
from ..contracts.control_signals import ProgressControlSignal, WriterEmptyOutput, scientific_stage_concurrency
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
    drain_prefetched_manuscript_sections,
    manuscript_attempt_batches,
    repair_named_manuscript_sections,
    repair_existing_manuscript_sections,
    render_manuscript_sections,
    use_prefetched_manuscript_section,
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
from .writer_digest_projection import (
    _cited_writer_evidence_ids,
    _project_writer_evidence_digest,
    _project_writer_literature_digest,
    writer_evidence_citations,
    writer_initial_section_uses_prior_citations,
    writer_request_receipt,
)

_ANALYZER_PROMPT_BYTE_LIMIT = 48_000
_WRITER_HOST_CEILING = 64_000
_WRITER_PROMPT_BYTE_LIMIT = _WRITER_HOST_CEILING
# Base request: 20 KB evidence + 12 KB context + 5 KB literature + 19 KB
# for the section instruction, registered labels, citation menu and guides.
# The remaining 8 KB is reserved exclusively for bounded repair feedback.
_WRITER_BLOCK_BYTE_LIMITS = {"evidence": 20_000, "context": 12_000, "literature": 5_000}
_WRITER_REPAIR_FEEDBACK_BYTE_LIMIT = 8_000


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


class WriterAgent:
    """Draft each scientific section against its bounded, registered inputs."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        language: str = "en",
        nature_writing_enabled: bool = True,
        user_writing_advisory: str = "",
        request_receipts: list[dict] | None = None,
    ) -> None:
        self.llm = llm
        lang = (language or "en").lower()
        self.language = "zh" if lang.startswith(("zh", "cn", "chinese")) else "en"
        self.nature_writing_enabled = bool(nature_writing_enabled)
        self.user_writing_advisory = str(user_writing_advisory or "")
        self.request_receipts = [] if request_receipts is None else request_receipts
        self._scaffold_citations = ""
        self.failed_request_receipt = None

    def _build_section_request(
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
        compact_for_prompt_budget: bool = False,
        scaffold_snapshot: str | None = None,
    ) -> tuple[list[LLMMessage], dict]:
        from ..research_context.outbound import project_outbound_count_text

        evidence_digest = project_outbound_count_text(evidence_digest or "")
        repair_feedback = project_outbound_count_text(repair_feedback)
        scaffold = self._scaffold_citations if scaffold_snapshot is None else scaffold_snapshot
        citation_sources = (scaffold, instruction, repair_feedback, self.user_writing_advisory)
        if compact_for_prompt_budget:
            evidence_ids = _cited_writer_evidence_ids(
                evidence_ids, evidence_digest, *citation_sources,
            )
        lang_inst = _writer_display.writer_language_instruction(language or self.language)
        evidence_list = ", ".join(str(eid) for eid in evidence_ids) or "(none)"
        section_context = format_outbound_safe_context(
            scoped_reporting_context(context), include_exploratory_profiles=False,
            compact_variables=True, writer_byte_limit=_WRITER_BLOCK_BYTE_LIMITS["context"],
        )
        section_evidence_digest = _project_writer_evidence_digest(
            section_name, evidence_digest, byte_limit=_WRITER_BLOCK_BYTE_LIMITS["evidence"],
            scaffold_citations=writer_evidence_citations(*citation_sources),
            protected_steps=tuple(
                step.step_id for step in getattr(analysis_plan, "steps", ())
                if step.planned_analysis_role in {"primary", "secondary"}
            ),
        )
        section_literature_digest = _project_writer_literature_digest(
            section_name, literature_digest, byte_limit=_WRITER_BLOCK_BYTE_LIMITS["literature"],
            scaffold="\n".join(citation_sources),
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
                        if self.nature_writing_enabled and not compact_for_prompt_budget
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
                    "- Use exactly single braces: `{evidence:<id>}`. Use one ID per token. "
                    "Never use a placeholder as a noun. "
                    "Keywords, Data/code availability, Funding, and Conflicts of interest need no evidence citation.\n"
                    f"- Only use ids from this list: {evidence_list}\n\n"
                    "NUMERIC AUTHORITY RULE:\n"
                    "- Copy a current-study number only when that exact literal value appears "
                    "in the MACHINE EVIDENCE DIGEST and cite its owner. Standard display rounding is allowed "
                    "and checked against the canonical claim. Use integer counts, normally one "
                    "decimal for percentages and two or three for estimates and intervals. Never print "
                    "machine-precision tails. Name the exact statistic in the same sentence. "
                    "Do not calculate, infer, transform, or reconstruct numbers. "
                    "RESEARCH CONTEXT supplies study semantics only. Copy a derived value only "
                    "when the host has registered it explicitly in the evidence digest.\n\n"
                    "EXECUTION AUTHORITY RULE:\n"
                    "- Claim a method ran only when `EXECUTED METHOD BOUNDARY` supplies its executed "
                    "result or typed execution contract. If it says `none`, make no completed-method claim. "
                    "A plan, literature application, sensitivity ID or preference is not proof that a method was executed. "
                    "'Aligned with', 'following', 'consistent with' and 'using the principles of' still claim "
                    "method implementation. If planned and executed methods differ, describe what ran and "
                    "the resulting interpretation limit. Do not claim that an LLM generated analysis code unless the "
                    "machine digest records that generation mode.\n\n"
                    + SCIENTIFIC_CLAIM_WRITER_RULES
                    + "LITERATURE RULE:\n"
                    "- Use exact run-bound `[@key]` citations for prior work and plausible "
                    "mechanisms. A comparison with the current study needs both citation types. "
                    "For mechanisms, strengths, or limitations, use `[@key]` for prior knowledge "
                    "and `{evidence:<id>}` for a current-run fact. "
                    "`{evidence:literature_prisma}` supports only the search process.\n"
                    "- Introduction and Discussion each cite an available `direct_comparator`. "
                    "Methods cites an available `method:<layer>` source and at least one exact key from "
                    "Run-bound typed methodology applications when present, beside the choice it governs. "
                    "Never invent an author, paper, comparison, mechanism, or citation key.\n\n"
                    "OUTPUT DISCIPLINE:\n"
                    "- Return finished prose without reasoning, plans, notes, digest commentary or digest bullets. "
                    "Silently omit unsupported sentences.\n\n"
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
                    "MACHINE EVIDENCE DIGEST:\n"
                    + (section_evidence_digest or "(none)")
                    + "\n\nRUN-BOUND LITERATURE DIGEST:\n"
                    + (section_literature_digest or "(none required for this section)")
                    + "\n\nRESEARCH CONTEXT:\n"
                    + section_context
                ),
            ),
        ]
        if repair_feedback:
            messages.append(LLMMessage(role="user", content=repair_feedback))
        receipt = writer_request_receipt(
            section_name, ceiling=_WRITER_PROMPT_BYTE_LIMIT, compacted=compact_for_prompt_budget,
            instruction=instruction + repair_feedback, evidence=section_evidence_digest,
            context=section_context, literature=section_literature_digest, messages=messages,
        )
        return messages, receipt

    def _call_section(
        self, *, context: ResearchContext, max_tokens: int = 2048,
        scaffold_snapshot: str | None = None, receipts: list[dict] | None = None, **kwargs: Any,
    ) -> str:
        require_context_clearance(context, self.llm)
        clear_provider_call_receipt()
        messages, receipt = self._build_section_request(context=context, scaffold_snapshot=scaffold_snapshot, **kwargs)
        (self.request_receipts if receipts is None else receipts).append(receipt)
        feedback_bytes = len(messages[-1].content.encode()) if len(messages) == 3 else 0
        stop, overflow = self._request_budget_overflow(receipt, feedback_bytes=feedback_bytes)
        try:
            if stop is not None:
                raise stop
            raw = authorized_complete(self.llm, messages, max_tokens=max_tokens, temperature=0.3)
        except ProgressControlSignal:
            raise
        except ReportingPromptBudgetError as exc:
            exc.writer_provider_outcome = "provider_budget"
            exc.writer_prompt_budget = {
                "actual_bytes": exc.actual_bytes,
                "limit_bytes": exc.limit_bytes,
                "requested_output_tokens": max_tokens,
            }
            if overflow:
                exc.writer_prompt_budget.update({
                    "owner": overflow, "protected_bytes": receipt["section_bytes"][overflow],
                    "owner_limit_bytes": _WRITER_BLOCK_BYTE_LIMITS[overflow],
                })
            raise
        except Exception as exc:
            exc.writer_provider_outcome = safe_provider_request_error_category(exc)
            raise
        cleaned = normalize_literature_citation_wrappers(_strip_code_fence((raw or "").strip()))
        if str(kwargs.get("language") or self.language).lower().startswith("en"):
            from ..reporting.manuscript_surface import repair_indefinite_articles

            cleaned, _article_repairs = repair_indefinite_articles(cleaned)
        provider_receipt = current_provider_call_receipt()
        finish_reason = (
            provider_receipt.finish_reason
            if provider_receipt is not None
            else safe_provider_finish_reason(getattr(self.llm, "last_finish_reason", None))
        )
        if finish_reason == "length":
            raise ManuscriptSectionTruncatedError(
                section_name=receipt["section"],
                max_tokens=max_tokens,
                finish_reason=finish_reason,
                partial_text=cleaned,
            )
        if not cleaned.strip():
            raise WriterEmptyOutput()
        if scaffold_snapshot is None:
            self._remember_section(cleaned)
        return cleaned

    def _remember_section(self, response: str) -> None:
        self._scaffold_citations += "\n" + response

    @contextmanager
    def _dispatch_initial_sections(self, specs, call_section, common):
        workers = scientific_stage_concurrency()
        # Ordered fixtures consume a shared response queue. An active task
        # stop-loss reserves across calls, so its admitted requests are ordered.
        if workers == 1 or llm_is_mockish(self.llm) or getattr(self.llm, "_task", None) is not None:
            yield ((spec, call_section) for spec in specs)
            return

        pending = {}

        def depends_on_prefix(spec):
            return writer_initial_section_uses_prior_citations(
                spec, common, self._scaffold_citations, self.user_writing_advisory, _WRITER_BLOCK_BYTE_LIMITS,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            def dispatch():
                for batch in manuscript_attempt_batches(specs, workers, depends_on_prefix):
                    if len(batch) == 1:
                        yield batch[0], call_section
                        continue
                    for item in batch:
                        receipts: list[dict] = []
                        future = pool.submit(
                            copy_context().run, call_section,
                            section_name=item.section_name, instruction=item.instruction, max_tokens=item.max_tokens,
                            scaffold_snapshot=self._scaffold_citations, receipts=receipts, **common,
                        )
                        pending[item.key] = (future, receipts)
                    for item in batch:
                        future, receipts = pending.pop(item.key)
                        yield item, use_prefetched_manuscript_section(
                            future, receipts, call_section, self.request_receipts, self._remember_section,
                        )

            try:
                yield dispatch()
            except BaseException:
                self.failed_request_receipt = self.request_receipts[-1] if self.request_receipts else None
                raise
            finally:
                if pending:
                    drain_prefetched_manuscript_sections(pool, pending.values(), self.request_receipts)

    @staticmethod
    def _request_budget_overflow(receipt: dict, *, feedback_bytes: int = 0):
        sizes = receipt["section_bytes"]
        owner = next((key for key, limit in _WRITER_BLOCK_BYTE_LIMITS.items() if sizes[key] > limit), None)
        total, ceiling = receipt["prompt_bytes"], receipt["ceiling_bytes"]
        base_limit = min(ceiling, _WRITER_HOST_CEILING - _WRITER_REPAIR_FEEDBACK_BYTE_LIMIT)
        limits = [
            ("Writer", total - feedback_bytes, base_limit),
            ("Writer repair feedback", feedback_bytes, _WRITER_REPAIR_FEEDBACK_BYTE_LIMIT),
            ("Writer", total, ceiling),
        ]
        if owner:
            limits.append((f"Writer {owner}", sizes[owner], _WRITER_BLOCK_BYTE_LIMITS[owner]))
        for role, size, limit in limits:
            if size > limit:
                return ReportingPromptBudgetError(role=role, actual_bytes=size, limit_bytes=limit), owner
        return None, None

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
        self._scaffold_citations = ""
        self.failed_request_receipt = None
        return render_manuscript_sections(
            checkpoint=checkpoint, call_section=self._call_section, repair_receipts=self.structural_repair_receipts,
            dispatch_initial_sections=self._dispatch_initial_sections,
            common=self._section_inputs(
                context, analysis_plan, evidence_ids, evidence_digest, literature_digest, reader_display_labels,
            ),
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
        self._scaffold_citations = manuscript
        return repair_existing_manuscript_sections(
            manuscript,
            checkpoint=checkpoint,
            call_section=self._call_section,
            common=self._section_inputs(
                context, analysis_plan, evidence_ids, evidence_digest, literature_digest, reader_display_labels,
            ),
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

        self._scaffold_citations = manuscript
        return repair_named_manuscript_sections(
            manuscript,
            section_errors=section_errors,
            call_section=self._call_section,
            common=self._section_inputs(
                context, analysis_plan, evidence_ids, evidence_digest, literature_digest, reader_display_labels,
            ),
            administrative_authority=administrative_authority,
        )

    def _section_inputs(self, context, plan, evidence_ids, evidence_digest, literature_digest, display_labels):
        return {
            "context": context, "analysis_plan": plan, "evidence_ids": evidence_ids,
            "evidence_digest": evidence_digest, "literature_digest": literature_digest,
            "reader_display_labels": display_labels or {}, "language": self.language,
        }
