"""Deterministic post-exhaustion host convergence for evidence-bound manuscripts.

After the bounded Writer LLM repair budget is exhausted, this module performs
strictly deterministic, zero-invention host cleanups before the FULL unchanged
binding and quality audit are re-run:
  (a) delete sentences that fail unchanged STRICT evidence/numeric binding,
  (b) replace an adjustment-set conflict sentence with the host's registered
      adjustment-set sentence (or delete it when unadjusted / unregistered),
  (c) deduplicate verbatim repeated sentences/paragraphs across reader sections,
  (d) fill removed required Abstract labels / subsections / sections with
      evidence-bound host sentences or explicit researcher placeholders
      ``[to be completed by the researcher: <label>]``.

It never invents scientific claims or numbers, never alters numeric-bearing
sentences during adjustment or deduplication cleanup, and never weakens STRICT
numeric/evidence verification.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any, Protocol

from ..authority.manuscript_claim_policy import (
    fact_sentence_in_results,
    place_scientific_claim_tokens_in_results,
)
from ..bounded_repair import RepairFeedback
from .administrative_authority import (
    load_manuscript_administrative_authority,
    render_manuscript_administrative_sections,
)
from .benchmark_report_facts import benchmark_window_limitations
from .descriptive_report_facts import (
    fill_baseline_cohort_subsection_from_facts,
    place_descriptive_report_facts,
    place_primary_result_summaries,
)
from .manuscript_baseline import (
    _format_english_list,
    _replace_sentence_in_section,
    apply_host_recorded_definition_repairs,
    baseline_reporting_mentions,
    extract_baseline_mentions_from_feedback,
    fill_missing_baseline_methods_statement,
)
from .manuscript_finding_classes import (
    RESEARCHER_COMPLETION_PLACEHOLDER_PREFIX,
    RESEARCHER_COMPLETION_PLACEHOLDER_RE,
)
from .manuscript_labels import (
    DEFINITION_ABSENT_FROM_DICTIONARY,
    DEFINITION_NOT_FROM_DICTIONARY,
    audit_recorded_definitions,
    researcher_definition_placeholder,
)
from .manuscript_quality import (
    _ABSTRACT_LABELS,
    _REQUIRED_PROSE_FLOORS,
    _abstract_blocks,
    _abstract_label_has_prose,
    _adjustment_sets,
    _has_prose,
    _sections,
    _subsections,
    _upsert_abstract_label,
    _words,
    fill_descriptive_baseline_conclusion,
    fill_missing_abstract_labels_from_bound_sections,
)
from .manuscript_surface import (
    _REPEATED_SENTENCE_MIN_CHARS,
    _strip_audit_markup,
    render_reader_manuscript,
)
from .manuscript_result_facts import result_fact_carriage, result_fact_rows
from .manuscript_result_structure import (
    planned_result_roles,
    primary_result_heading,
    required_result_subsections,
)
from .prediction_report_facts import prediction_conclusion, prediction_performance_report_facts
from .manuscript_text_primitives import _replace_section_body_safe, _section_bounds  # noqa: F401
from .manuscript_method_facts import (
    project_source_method_facts, registered_sentence_facts, safe_covariate_label,
)
from .plan_review_limitations import writer_plan_review_limitations

_METHODS_ADJUSTMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\bno\s)(?<!\bwithout\s)\badjustment covariates were\s+([^.;\n]+)", re.I),
    re.compile(r"(?<!\bno\s)\badjustment set (?:comprised|included|was)\s+([^.;\n]+)", re.I),
    re.compile(r"(?<!\bno\s)\bmodel was adjusted for\s+([^.;\n]+)", re.I),
)
_RESULTS_ADJUSTMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<!\bno\s)(?<!\bwithout\s)(?<!\bnot\s)\bafter adjustment for\s+([^.;\n]+?),\s+[^,.;\n]+?\s+"
        r"(?:was|were|had|showed)\b",
        re.I,
    ),
    re.compile(r",\s+(?<!\bwithout\s)after adjustment for\s+([^.;\n]+)", re.I),
)
_EVIDENCE_TOKEN_RE = re.compile(r"\{evidence:[^{}\s]+\}")
_LITERATURE_CITE_RE = re.compile(r"\[@[A-Za-z0-9_.:-]+(?:\s*;\s*@[A-Za-z0-9_.:-]+)*\]")
_UNSAFE_PLACEHOLDER_LABEL_RE = re.compile(r"[\d\[\]{}<>*`#;\n\r]+")

# Unrestricted sections where STRICT claim policy permits a number-free
# researcher-completion placeholder before binding.
_UNRESTRICTED_ABSTRACT_LABELS: tuple[str, ...] = ("Background", "Methods")
_UNRESTRICTED_REQUIRED_SECTIONS: tuple[str, ...] = ("Introduction", "Discussion", "Limitations")
_REQUIRED_METHODS_SUBSECTIONS: tuple[str, ...] = (
    "Study design and cohort",
    "Variables",
    "Statistical analysis",
    "Software and reproducibility",
)
_ALL_REQUIRED_SECTIONS: tuple[str, ...] = (
    "Introduction",
    "Methods",
    "Results",
    "Discussion",
    "Limitations",
    "Conclusion",
)
_READER_NON_ABSTRACT_SECTIONS: frozenset[str] = frozenset(
    {"introduction", "methods", "results", "discussion", "limitations", "conclusion"}
)


class SentenceEditing(Protocol):
    """Sentence-span editing owned by the audit repair loop (injected: this module stays a leaf)."""

    def delete_spans(self, text: str, spans: Sequence[Any]) -> str: ...

    def sentence_key(self, text: str) -> str: ...

    def sentence_spans(self, text: str, *, include_structural: bool = False) -> tuple[Any, ...]: ...


def researcher_completion_placeholder(label: str) -> str:
    """Return a digit-free, terminal-punctuated editorial completion placeholder."""

    cleaned = str(label or "").replace("_", " ")
    cleaned = _UNSAFE_PLACEHOLDER_LABEL_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" .:-")
    if not cleaned or not re.search(r"[A-Za-z]{2,}", cleaned):
        cleaned = "section"
    return f"{RESEARCHER_COMPLETION_PLACEHOLDER_PREFIX} {cleaned}]"


def _ensure_report_section(text: str, heading: str) -> str:
    if heading in _sections(text):
        return text
    following = {
        "Abstract": r"Introduction|Methods|Results|Discussion|Limitations|Conclusion",
        "Results": r"Discussion|Limitations|Conclusion",
        "Conclusion": r"Data and code availability|Funding|Ethics approval|Conflicts of interest",
    }[heading]
    boundary = re.search(rf"(?m)^## (?:{following})[ \t]*$", text)
    index = boundary.start() if boundary else len(text)
    return f"{text[:index].rstrip()}\n\n## {heading}\n\n{text[index:]}"


def _place_primary_estimates(scaffold, claims, plan):
    """Report an estimate in the section that owns its scientific role."""
    if plan is None:
        return scaffold, ()
    owners = {step.step_id for step in plan.steps}
    primary = tuple(claim for claim in claims if claim.step_id in owners
                    and claim.analysis_role == "primary" and claim.claim_type == "association"
                    and claim.point_estimate is not None)
    heading = primary_result_heading(plan)
    results = _sections(scaffold).get("Results", "")
    anchor = re.search(rf"(?m)^### {re.escape(heading)}[ \t]*$", results)
    if not primary or anchor is None:
        return scaffold, ()
    for claim in primary:
        results = re.sub(rf"(?m)^[ \t]*{re.escape(claim.placeholder)}[ \t]*\n?", "", results)
    anchor = re.search(rf"(?m)^### {re.escape(heading)}[ \t]*$", results)
    payload = "\n\n".join(claim.placeholder for claim in primary)
    results = results[:anchor.end()] + "\n\n" + payload + results[anchor.end():]
    return _replace_section_body_safe(scaffold, "Results", results), primary


def refill_registered_result_sections(
    scaffold: str, *, sections: Collection[str], primary_result_facts: Sequence[Any],
    evidence: Any, records: Sequence[Mapping[str, Any]], plan: Any,
    claim_labels: Mapping[str, str],
) -> str:
    """Project host facts after Writer grammar and before STRICT binding."""
    claims = tuple(evidence.authoritative_scientific_claims(records))
    primary_heading = primary_result_heading(plan) if plan is not None else "Model performance"
    performance = tuple(
        fact for fact in prediction_performance_report_facts(evidence, records, subsection=primary_heading, plan=plan)
        if "Results" in fact.required_result_sections and fact.subsection == primary_heading
    )
    registered_results = tuple(
        fact for fact in primary_result_facts if "Results" in fact.required_result_sections
    )
    facts = tuple(dict.fromkeys((*registered_results, *performance))) if "results" in sections else performance
    if facts or ("results" in sections and claims):
        scaffold = _ensure_report_section(scaffold, "Results")
        body = _sections(scaffold)["Results"]
        headings = tuple(dict.fromkeys((
            *(required_result_subsections(plan) if plan is not None else ()),
            *(fact.subsection for fact in facts),
        )))
        existing = _subsections(body)
        body = "\n\n".join((body, *(f"### {name}" for name in headings if name not in existing)))
        scaffold = _replace_section_body_safe(scaffold, "Results", body)
        scaffold = place_descriptive_report_facts(scaffold, facts)
    carried_claims = result_fact_carriage(
        scaffold, facts=result_fact_rows(registered_results), claims=claims, evidence=evidence,
    ).carried
    primary_estimates = ()
    if "results" in sections and claims:
        scaffold, primary_estimates = _place_primary_estimates(scaffold, claims, plan)
        scaffold = place_scientific_claim_tokens_in_results(
            scaffold, claims=tuple(claim for claim in claims
                                   if claim.claim_ref not in carried_claims and claim not in primary_estimates),
            planned_step_roles=planned_result_roles(plan),
        ).scaffold

    if not {"abstract", "conclusion"}.intersection(sections):
        return scaffold
    conclusion = _sections(scaffold).get("Conclusion", "")
    reported_claims = [
        claim for claim in claims
        if claim.analysis_role == "primary"
        and (fact_sentence_in_results(scaffold, claim.placeholder) or claim.claim_ref in carried_claims
             or fact_sentence_in_results(scaffold, claim.render_reader_text(labels=claim_labels)))
    ]
    statements = [
        # Interpretation can retain a registered window or contrast coordinate.
        # Every number it carries must already occur in the same result claim.
        claim.placeholder for claim in reported_claims
        if set(_DEDUP_NUMBER_RE.findall(claim.render_reader_text(include_estimate=False, labels=claim_labels)))
        <= set(_DEDUP_NUMBER_RE.findall(claim.render_reader_text(labels=claim_labels)))
    ]
    reported = [fact for fact in performance if fact_sentence_in_results(scaffold, fact.text)]
    if not statements:
        if reported:
            fields = {field for fact in reported for field in fact.source_fields}
            topics = []
            if fields & {"auroc", "average_precision"}:
                topics.append("discrimination")
            if "brier_score" in fields:
                topics.append("prediction error")
            if fields & {"calibration_intercept", "calibration_slope"}:
                topics.append("calibration")
            citations = " ".join(dict.fromkeys(f"{{evidence:{fact.evidence_id}}}" for fact in reported))
            statements.append(
                f"The held-out evaluation characterizes model {_format_english_list(topics)} "
                f"within the study cohort {citations}."
            )
    if "conclusion" in sections:
        interpretation = prediction_conclusion(evidence, records, plan, reported, claim_labels)
        protected = _carries_numeric_or_claim(conclusion)
        if interpretation or (statements and not protected):
            scaffold = _ensure_report_section(scaffold, "Conclusion")
            body = interpretation or "\n\n".join(dict.fromkeys(statements))
            if interpretation and protected:
                body += "\n\n" + conclusion
            scaffold = _replace_section_body_safe(scaffold, "Conclusion", body)
    scaffold = _refill_abstract_findings(
        scaffold, reported_claims, statements, required_estimates=primary_estimates if "abstract" in sections else (),
    )
    if "abstract" in sections:
        abstract_facts = {section for fact in primary_result_facts for section in fact.required_result_sections}
        if abstract_facts.intersection({"Abstract", "Abstract Conclusions"}):
            scaffold = _ensure_report_section(scaffold, "Abstract")
            abstract = _sections(scaffold)["Abstract"]
            for section, label in (("Abstract", "Results"), ("Abstract Conclusions", "Conclusions")):
                if section in abstract_facts and label.casefold() not in _abstract_blocks(abstract):
                    abstract = _upsert_abstract_label(abstract, label, "", multiline=True)
            scaffold = _replace_section_body_safe(scaffold, "Abstract", abstract)
            scaffold = place_primary_result_summaries(scaffold, primary_result_facts)
    return scaffold


def build_registered_writer_fallback(
    *, evidence: Any, records: Sequence[Mapping[str, Any]], context: Any,
    claim_labels: Mapping[str, str], language: str,
) -> str:
    """Seed the strict binder with verified Methods and slots for its result refill."""
    coordinates = registered_sentence_facts(evidence, records).coordinates
    design = coordinates.get("design")
    if design is None or design.template is None:
        return ""
    statistics = "\n\n".join(
        fact.template for key in ("model", "missing", "covariates")
        if (fact := coordinates.get(key)) is not None and fact.template
    ) or design.template
    scaffold = (
        "# Evidence-bound draft for researcher review\n\n"
        f"## Abstract\n\n**Methods:** {design.template}\n\n**Results:**\n\n**Conclusions:**\n\n"
        "## Introduction\n\n"
        "## Methods\n\n### Study design and cohort\n\n### Variables\n\n"
        f"### Statistical analysis\n\n{statistics}\n\n### Software and reproducibility\n\n"
        "## Results\n\n## Discussion\n\n## Limitations\n\n## Conclusion\n"
    )
    if authority := load_manuscript_administrative_authority(evidence.root):
        scaffold += "\n" + render_manuscript_administrative_sections(authority) + "\n"
    review_limitations, _ = writer_plan_review_limitations(evidence)
    window_limitations = benchmark_window_limitations(
        records, evidence=evidence, context=context, manuscript_language=language,
        reader_display_labels=claim_labels,
    )
    return project_source_method_facts(
        scaffold, evidence=evidence, per_step_records=records,
        extra_facts=(*review_limitations, *window_limitations),
    )[0]


def _refill_abstract_findings(
    scaffold: str, claims: Sequence[Any], interpretations: Sequence[str], *, required_estimates: Sequence[Any] = (),
) -> str:
    if not (claims or interpretations):
        return scaffold
    scaffold = _ensure_report_section(scaffold, "Abstract")
    abstract = _sections(scaffold)["Abstract"]
    blocks = _abstract_blocks(abstract)
    if required_estimates:
        existing = blocks.get("results", "")
        estimates = [claim.placeholder for claim in required_estimates if claim.placeholder not in existing]
        if estimates:
            results = "\n\n".join(part for part in (existing, *estimates) if part)
            abstract = _upsert_abstract_label(abstract, "Results", results, multiline=True, replace_body=True)
            blocks = _abstract_blocks(abstract)
    candidates = {
        "Results": [claim.placeholder for claim in claims],
        "Conclusions": interpretations,
    }
    # Keep existing evidence tokens and numbers. A stub remains an open item if
    # a verified replacement cannot be expressed in the restricted slot.
    for label, statements in candidates.items():
        existing = blocks.get(label.casefold(), "")
        if (statements and not _carries_numeric_or_claim(existing) and "{evidence:" not in existing
                and _words(_strip_audit_markup(existing)) < _REQUIRED_PROSE_FLOORS["Conclusion"]):
            abstract = _upsert_abstract_label(
                abstract, label, "\n\n".join(dict.fromkeys(statements)), multiline=True, replace_body=True,
                replace_caveat=existing.rstrip(".").casefold() == "independent validation is required",
            )
    return _replace_section_body_safe(scaffold, "Abstract", abstract)


def _carries_numeric_or_claim(sentence: str) -> bool:
    from ..authority.manuscript_claim_policy import _carries_numeric_value

    text = str(sentence or "")
    if "{claim:" in text or "[^claim_" in text:
        return True
    return bool(_carries_numeric_value(text))


_LEADING_BOLD_LABEL_RE = re.compile(r"^\s*\*\*[^*\n]+:\*\*\s*")
_STANDALONE_CLAIM_SPAN_RE = re.compile(r"^\s*\{claim:([^{}\s]+)\}[.!?。！？]?\s*$")


def delete_failed_binding_sentences(
    scaffold: str,
    rejected_sentences: Sequence[str],
    *,
    protected_keys: Collection[str] = (),
    ops: "SentenceEditing",
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Step (a): Delete exact sentences rejected by unchanged STRICT binding checks."""

    delete_spans, sentence_key, sentence_spans = ops.delete_spans, ops.sentence_key, ops.sentence_spans

    if not scaffold or not rejected_sentences:
        return scaffold, ()
    wanted_keys: dict[str, int] = {}
    wanted_norm: dict[str, int] = {}
    for raw in rejected_sentences:
        text = str(raw or "").strip()
        if not text:
            continue
        stripped = _LEADING_BOLD_LABEL_RE.sub("", text).strip() or text
        key = sentence_key(stripped)
        norm = " ".join(stripped.split()).casefold()
        if key:
            wanted_keys[key] = wanted_keys.get(key, 0) + 1
        if norm:
            wanted_norm[norm] = wanted_norm.get(norm, 0) + 1
    if not wanted_keys and not wanted_norm:
        return scaffold, ()

    protected = {str(k).strip().casefold() for k in protected_keys if str(k).strip()}
    selected = []
    actions: list[dict[str, Any]] = []
    for span in sentence_spans(scaffold, include_structural=True):
        if span.section_heading is not None:
            continue
        raw_fragment = scaffold[span.start : span.end]
        if raw_fragment.lstrip().startswith("# "):
            continue
        if any(pkey and pkey in span.key for pkey in protected):
            continue
        raw_norm = " ".join(raw_fragment.split()).casefold()
        matched = False
        if raw_norm and wanted_norm.get(raw_norm, 0) > 0:
            wanted_norm[raw_norm] -= 1
            if span.key and wanted_keys.get(span.key, 0) > 0:
                wanted_keys[span.key] -= 1
            matched = True
        elif span.key and wanted_keys.get(span.key, 0) > 0:
            wanted_keys[span.key] -= 1
            matched = True
        if matched:
            selected.append(span)
            actions.append(
                {
                    "step": "a_delete_failed_binding",
                    "section": span.section,
                    "action": "deleted_rejected_sentence",
                }
            )
    if not selected:
        return scaffold, ()
    updated = delete_spans(scaffold, selected)
    updated = re.sub(r"(?m)^[ \t]*(?:[-*+]|\d+[.)])[ \t]*\n", "", updated)
    return updated, tuple(actions)


def repair_non_dictionary_definitions(
    scaffold: str,
    *,
    context: Any,
    evidence: Any = None,
    allowed_evidence_ids: Sequence[str] = (),
    allow_placeholder_fallback: bool = True,
) -> tuple[str, tuple[dict[str, Any], ...], tuple[RepairFeedback, ...]]:
    """Step (b-def): Replace/remove non-dictionary definitions with host U22 prose or placeholder.

    Uses the existing U22 recorded-definition tools:
    - Dictionary has a recorded definition and a host sentence can be rendered ->
      replaces offending prose with the verbatim host recorded-definition sentence.
    - Dictionary lacks a definition -> removes unsupported prose and inserts the
      visible researcher-to-complete placeholder.
    - Dictionary definition exists but cannot be rendered cleanly in that section
      (while verified evidence exists) -> replaces offending prose with the
      researcher-to-complete placeholder rather than retaining a bad definition.
    """

    if context is None or not scaffold:
        return scaffold, (), ()
    def_findings = audit_recorded_definitions(
        scaffold,
        context,
        evidence=evidence,
        allowed_evidence_ids=allowed_evidence_ids,
    )
    if not def_findings:
        return scaffold, (), ()

    updated, receipts, _changed_sections = apply_host_recorded_definition_repairs(
        scaffold,
        context=context,
        findings=def_findings,
        allowed_evidence_ids=allowed_evidence_ids,
        evidence=evidence,
    )
    actions: list[dict[str, Any]] = []
    open_feedback: list[RepairFeedback] = []
    for row in receipts:
        code = str(row.get("code") or "")
        sec = str(row.get("section") or "methods").strip().casefold()
        concept = str(row.get("concept") or "")
        actions.append({"step": "b_recorded_definition", **dict(row)})
        if code == DEFINITION_ABSENT_FROM_DICTIONARY:
            open_feedback.append(
                RepairFeedback(
                    DEFINITION_ABSENT_FROM_DICTIONARY,
                    sec,
                    {"concept": concept, "placeholder_inserted": True},
                )
            )
        elif code == "MANUSCRIPT_DEFINITION_HOST_REPLACED":
            open_feedback.append(
                RepairFeedback(
                    "MANUSCRIPT_HOST_REPLACED_RECORDED_DEFINITION",
                    sec,
                    {"concept": concept, "host_replaced": True},
                )
            )

    if allow_placeholder_fallback and allowed_evidence_ids:
        remaining = tuple(
            item
            for item in audit_recorded_definitions(
                updated,
                context,
                evidence=evidence,
                allowed_evidence_ids=allowed_evidence_ids,
            )
            if item.code == DEFINITION_NOT_FROM_DICTIONARY
        )
        for finding in remaining:
            placeholder = researcher_definition_placeholder(
                finding.reader_label or finding.concept_name
            )
            next_text, changed = _replace_sentence_in_section(
                updated,
                section_key=finding.section,
                offending_sentence=finding.offending_sentence,
                replacement=placeholder,
                standalone_paragraph=False,
            )
            if changed:
                updated = next_text
                actions.append(
                    {
                        "step": "b_recorded_definition",
                        "section": finding.section,
                        "concept": finding.concept_name,
                        "action": "replaced_with_researcher_placeholder",
                    }
                )
                open_feedback.append(
                    RepairFeedback(
                        DEFINITION_ABSENT_FROM_DICTIONARY,
                        finding.section,
                        {"concept": finding.concept_name, "placeholder_inserted": True},
                    )
                )

    return updated, tuple(actions), tuple(open_feedback)


def resolve_registered_adjustment_set(
    context: Any,
    *,
    evidence: Any = None,
) -> tuple[str, ...]:
    """Return the host's registered exact adjustment covariates, or empty if unadjusted."""

    if context is not None:
        try:
            from ..planning.adjustment_authority import AdjustmentSetAuthority

            authority = AdjustmentSetAuthority.from_context(context)
            if authority.selection == "exact" and authority.covariates:
                return tuple(authority.covariates)
        except Exception:
            pass
        prefs = getattr(context, "user_preferences", None)
        selection = str(getattr(prefs, "covariate_selection", "") or "").strip()
        covs = tuple(
            str(v or "").strip()
            for v in (getattr(prefs, "covariates", ()) or ())
            if str(v or "").strip()
        )
        if selection == "exact" and covs:
            return covs

    if evidence is not None and callable(getattr(evidence, "get", None)):
        plan_rec = evidence.get("analysis_plan")
        plan_path = getattr(plan_rec, "path", None) if plan_rec is not None else None
        root = getattr(evidence, "root", None)
        if plan_path and root is not None:
            full = Path(root) / str(plan_path)
            if full.is_file():
                try:
                    payload = json.loads(full.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    payload = None
                if isinstance(payload, Mapping):
                    found: list[str] = []
                    for step in payload.get("steps") or ():
                        if not isinstance(step, Mapping):
                            continue
                        for req in step.get("model_requirements") or ():
                            if not isinstance(req, Mapping):
                                continue
                            for cov in req.get("covariates") or ():
                                text = str(cov or "").strip()
                                if text and text not in found:
                                    found.append(text)
                    if found:
                        return tuple(found)
    return ()


def _render_registered_adjustment_sentence(
    covariates: Sequence[str],
    *,
    context: Any = None,
    reader_display_labels: Mapping[str, str] | None = None,
    preserved_tokens: Sequence[str] = (),
    preserved_cites: Sequence[str] = (),
) -> str | None:
    labels: list[str] = []
    for cov in covariates:
        label = safe_covariate_label(
            cov, context=context, reader_display_labels=reader_display_labels
        )
        if label is None:
            return None
        if label.casefold() not in {existing.casefold() for existing in labels}:
            labels.append(label)
    if not labels:
        return None
    joined = _format_english_list(labels)
    extras = [*dict.fromkeys(preserved_cites), *dict.fromkeys(preserved_tokens)]
    suffix = (" " + " ".join(extras)) if extras else ""
    return f"The adjustment set comprised {joined}{suffix}."


def repair_adjustment_set_conflict(
    scaffold: str,
    *,
    context: Any = None,
    evidence: Any = None,
    reader_display_labels: Mapping[str, str] | None = None,
    force: bool = False,
    ops: "SentenceEditing",
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Step (b): Replace conflicting Methods adjustment-set sentence or delete it.

    Never alters or deletes any sentence carrying a numeric value or ``{claim:...}``
    placeholder, preserving strict numeric/definition authority invariants.
    """

    delete_spans, sentence_spans = ops.delete_spans, ops.sentence_spans

    if not scaffold:
        return scaffold, ()
    sections = _sections(scaffold)
    adjustments = _adjustment_sets(sections, reader_display_labels)
    has_scaffold_conflict = (
        "Methods" in adjustments
        and "Results" in adjustments
        and adjustments["Methods"] != adjustments["Results"]
    )
    if not force and not has_scaffold_conflict:
        return scaffold, ()

    registered = resolve_registered_adjustment_set(context, evidence=evidence)
    spans = [
        span
        for span in sentence_spans(scaffold)
        if span.section == "methods"
        and any(pat.search(_strip_audit_markup(scaffold[span.start : span.end])) for pat in _METHODS_ADJUSTMENT_PATTERNS)
    ]
    if not spans:
        return scaffold, ()

    # Apply edits from right to left so offsets remain exact.
    updated = scaffold
    actions: list[dict[str, Any]] = []
    deletions = []
    for span in reversed(spans):
        raw = updated[span.start : span.end]
        if _carries_numeric_or_claim(raw):
            continue
        if registered:
            tokens = _EVIDENCE_TOKEN_RE.findall(raw)
            cites = _LITERATURE_CITE_RE.findall(raw)
            replacement = _render_registered_adjustment_sentence(
                registered,
                context=context,
                reader_display_labels=reader_display_labels,
                preserved_tokens=tokens,
                preserved_cites=cites,
            )
            if replacement is not None and replacement != raw:
                updated = updated[: span.start] + replacement + updated[span.end :]
                actions.append(
                    {
                        "step": "b_adjustment_set_conflict",
                        "section": "Methods",
                        "action": "replaced_with_registered_adjustment_set",
                        "covariates": list(registered),
                    }
                )
                continue
        deletions.append(span)

    if deletions and updated == scaffold:
        updated = delete_spans(scaffold, deletions)
        actions.append(
            {
                "step": "b_adjustment_set_conflict",
                "section": "Methods",
                "action": "deleted_conflicting_adjustment_sentence",
                "count": len(deletions),
            }
        )
    elif deletions:
        # Re-resolve remaining deletion spans on updated text when mixed.
        remaining_spans = [
            span
            for span in sentence_spans(updated)
            if span.section == "methods"
            and not _carries_numeric_or_claim(updated[span.start : span.end])
            and any(
                pat.search(_strip_audit_markup(updated[span.start : span.end]))
                for pat in _METHODS_ADJUSTMENT_PATTERNS
            )
        ]
        if not registered and remaining_spans:
            updated = delete_spans(updated, remaining_spans)
            actions.append(
                {
                    "step": "b_adjustment_set_conflict",
                    "section": "Methods",
                    "action": "deleted_conflicting_adjustment_sentence",
                    "count": len(remaining_spans),
                }
            )
    return updated, tuple(actions)


_DEDUP_DISPLAY_CALLOUT_RE = re.compile(
    r"^(?:see\s+)?(?:supplementary\s+)?(?:figure|table)\s+[a-z]?\d+[a-z]?$",
    re.I,
)
_DEDUP_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_DEDUP_CLAIM_TOKEN_RE = re.compile(r"\{claim:([^}\s]+)\}")
_DEDUP_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![A-Za-z0-9_])"
)
_DEDUP_LEADING_CONNECTOR_RE = re.compile(
    r"^(?:additionally|furthermore|moreover|however|nevertheless|second|third|finally|"
    r"in\s+addition|as\s+a\s+result|for\s+this\s+reason|overall|importantly|notably)\s*,?\s+",
    re.I,
)
_DEDUP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "because", "been", "being",
        "by", "for", "from", "had", "has", "have", "in", "into", "is", "it",
        "its", "of", "on", "or", "our", "since", "that", "the", "their", "these",
        "this", "those", "to", "was", "we", "were", "which", "while", "with",
        "also", "additionally", "furthermore", "moreover", "however", "overall",
        "thus", "therefore", "here", "there", "such",
    }
)
_DEDUP_SPELLING_NORMALIZATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgeneralisability\b", re.I), "generalizability"),
    (re.compile(r"\bgeneralise([ds]?)\b", re.I), r"generalize\1"),
    (re.compile(r"\bstandardis(e[ds]?|ation|ing)\b", re.I), r"standardiz\1"),
    (re.compile(r"\bnormalis(e[ds]?|ation|ing)\b", re.I), r"normaliz\1"),
    (re.compile(r"\banalys(e[ds]?)\b", re.I), r"analyz\1"),
    (re.compile(r"\bcharacteris(e[ds]?|ation)\b", re.I), r"characteriz\1"),
    (re.compile(r"\bsummaris(e[ds]?|ing)\b", re.I), r"summariz\1"),
    (re.compile(r"\bmodelled\b", re.I), "modeled"),
    (re.compile(r"\bmodelling\b", re.I), "modeling"),
)
_DEDUP_SAME_SECTION_MIN_CHARS = 20
_DEDUP_CROSS_SECTION_MIN_CHARS = _REPEATED_SENTENCE_MIN_CHARS
_DEDUP_ADJACENT_WINDOW = 3


def _dedup_claim_signature(raw: str) -> tuple[str, ...]:
    return tuple(sorted(set(_DEDUP_CLAIM_TOKEN_RE.findall(raw or ""))))


def _dedup_numeric_signature(raw: str) -> tuple[tuple[float, bool], ...]:
    cleaned = _LITERATURE_CITE_RE.sub(" ", raw or "")
    cleaned = _strip_audit_markup(cleaned)
    cleaned = _DEDUP_LIST_PREFIX_RE.sub("", cleaned)
    values: list[tuple[float, bool]] = []
    for match in _DEDUP_NUMBER_RE.finditer(cleaned):
        token = match.group(0)
        is_pct = token.endswith("%")
        raw_num = token.rstrip("%").replace(",", "")
        try:
            values.append((round(float(raw_num), 9), is_pct))
        except ValueError:
            continue
    return tuple(values)


def _dedup_normalize_surface(raw: str) -> tuple[str, frozenset[str], int]:
    """Return ``(normalized_text, content_tokens, word_count)`` for dedup."""

    text = _LITERATURE_CITE_RE.sub(" ", raw or "")
    text = render_reader_manuscript(text)
    text = _DEDUP_LIST_PREFIX_RE.sub("", text).strip()
    for pat, repl in _DEDUP_SPELLING_NORMALIZATIONS:
        text = pat.sub(repl, text)
    text = re.sub(r"[-–—/]+", " ", text)
    text = re.sub(r"[^\w\s%]", " ", text)
    text = " ".join(text.casefold().split())
    text = _DEDUP_LEADING_CONNECTOR_RE.sub("", text).strip()
    words = text.split()
    content = frozenset(
        w for w in words if w not in _DEDUP_STOPWORDS and len(w) > 1
    )
    return text, content, len(words)


def _dedup_is_near_duplicate(
    *,
    norm_a: str,
    content_a: frozenset[str],
    nums_a: tuple[tuple[float, bool], ...],
    claims_a: tuple[str, ...],
    norm_b: str,
    content_b: frozenset[str],
    nums_b: tuple[tuple[float, bool], ...],
    claims_b: tuple[str, ...],
    allow_near: bool,
    in_limitations: bool,
) -> bool:
    """Strictly require identical numbers & claims before matching duplicates."""

    if nums_a != nums_b or claims_a != claims_b:
        return False
    if norm_a == norm_b:
        return True
    if not allow_near or not content_a or not content_b:
        return False
    union = content_a | content_b
    if not union:
        return False
    inter = content_a & content_b
    jaccard = len(inter) / len(union)
    only_a = content_a - content_b
    only_b = content_b - content_a
    # Never treat sentences that substitute one content word for another
    # (e.g., "Group alpha" vs "Group beta", "higher" vs "lower") as duplicates,
    # except in Limitations when at least 80% of content tokens match and neither
    # sentence carries any numeric value or claim token.
    if only_a and only_b:
        if in_limitations and not nums_a and not claims_a and jaccard >= 0.78:
            return True
        return False
    min_overlap = 0.75 if in_limitations else 0.78
    if jaccard >= min_overlap and len(inter) >= 4:
        return True
    if (
        len(inter) >= 5
        and max(len(only_a), len(only_b)) <= 2
        and (len(inter) / min(len(content_a), len(content_b))) >= 0.85
    ):
        return True
    return False


def _dedup_limitations_list_items(
    scaffold: str,
    seen_records: list[tuple[str, str, frozenset[str], tuple[tuple[float, bool], ...], tuple[str, ...]]],
) -> tuple[str, list[dict[str, Any]]]:
    """Deduplicate repeated/near-duplicate bullet or numbered items inside Limitations."""

    bounds = _section_bounds(scaffold, "Limitations")
    if bounds is None:
        return scaffold, []
    body_start, body_end = bounds
    body = scaffold[body_start:body_end]
    lines = body.splitlines(keepends=True)
    kept_lines: list[str] = []
    actions: list[dict[str, Any]] = []
    lim_seen: list[
        tuple[str, frozenset[str], tuple[tuple[float, bool], ...], tuple[str, ...]]
    ] = [
        (norm, content, nums, claims)
        for sec, norm, content, nums, claims in seen_records
        if sec == "limitations"
    ]
    for line in lines:
        stripped = line.strip()
        if not _DEDUP_LIST_PREFIX_RE.match(stripped):
            kept_lines.append(line)
            continue
        norm, content, word_count = _dedup_normalize_surface(stripped)
        if len(norm) < _DEDUP_SAME_SECTION_MIN_CHARS or word_count < 4:
            kept_lines.append(line)
            continue
        if _DEDUP_DISPLAY_CALLOUT_RE.fullmatch(norm):
            kept_lines.append(line)
            continue
        nums = _dedup_numeric_signature(stripped)
        claims = _dedup_claim_signature(stripped)
        is_dup = any(
            _dedup_is_near_duplicate(
                norm_a=prev_norm,
                content_a=prev_content,
                nums_a=prev_nums,
                claims_a=prev_claims,
                norm_b=norm,
                content_b=content,
                nums_b=nums,
                claims_b=claims,
                allow_near=True,
                in_limitations=True,
            )
            for prev_norm, prev_content, prev_nums, prev_claims in lim_seen
        )
        if is_dup:
            actions.append(
                {
                    "step": "c_deduplicate_repeated_sentence",
                    "section": "limitations",
                    "action": "deleted_duplicate_limitation_item",
                }
            )
            continue
        lim_seen.append((norm, content, nums, claims))
        kept_lines.append(line)
    if not actions:
        return scaffold, []
    new_body = "".join(kept_lines)
    new_body = re.sub(r"\n{3,}", "\n\n", new_body)
    return scaffold[:body_start] + new_body + scaffold[body_end:], actions


def deduplicate_repeated_sentences(
    scaffold: str,
    *,
    ops: "SentenceEditing",
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Step (c): Remove repeated and near-duplicate sentences safely.

    Normalises literature citation tokens (``[@...]``), evidence/audit markup,
    list prefixes, minor spelling/punctuation variants, and whitespace. Handles
    repeated short cohort-definition sentences within a section, near-duplicate
    adjacent sentences, and repeated/near-duplicate items in ``## Limitations``.

    Safety invariant: NEVER deletes a sentence that carries a different numeric
    value or a different ``{claim:...}`` token than the earlier sentence, nor a
    sentence that substitutes a distinct content word (e.g., another group or
    direction).
    """

    delete_spans, sentence_spans = ops.delete_spans, ops.sentence_spans

    if not scaffold:
        return scaffold, ()

    # Track kept entries: (section, section_index, norm, content, nums, claims)
    kept: list[
        tuple[str, int, str, frozenset[str], tuple[tuple[float, bool], ...], tuple[str, ...]]
    ] = []
    spans = sentence_spans(scaffold)
    conclusion_claims = {
        match[1] for span in spans if span.section == "conclusion"
        and (match := _STANDALONE_CLAIM_SPAN_RE.fullmatch(scaffold[span.start:span.end]))
    }
    seen_standalone_claims: set[tuple[str, str]] = set()
    section_counters: dict[str, int] = {}
    to_delete = []
    actions: list[dict[str, Any]] = []

    for span in spans:
        if span.section not in _READER_NON_ABSTRACT_SECTIONS:
            continue
        raw = scaffold[span.start : span.end]
        claim_match = _STANDALONE_CLAIM_SPAN_RE.fullmatch(raw)
        if claim_match is not None:
            # Results renders the estimate. When Discussion and Conclusion
            # share an interpretation, keep it in Conclusion.
            claim_ref = (span.section, claim_match.group(1))
            if claim_ref in seen_standalone_claims or (span.section == "discussion" and claim_ref[1] in conclusion_claims):
                to_delete.append(span)
                actions.append(
                    {
                        "step": "c_deduplicate_repeated_sentence",
                        "section": span.section,
                        "action": "deleted_duplicate_claim_token",
                    }
                )
            else:
                seen_standalone_claims.add(claim_ref)
            continue
        # Skip bullet/numbered list lines inside Limitations here; they are
        # handled atomically as complete list items below so no orphan marker
        # ("- ") is ever left behind.
        line_start = scaffold.rfind("\n", 0, span.start) + 1
        line_prefix = scaffold[line_start : span.start]
        if span.section == "limitations" and _DEDUP_LIST_PREFIX_RE.match(line_prefix + raw):
            continue

        norm, content, word_count = _dedup_normalize_surface(raw)
        if not norm or word_count < 4 or _DEDUP_DISPLAY_CALLOUT_RE.fullmatch(norm):
            continue
        if norm == "independent validation is required":
            continue
        nums = _dedup_numeric_signature(raw)
        claims = _dedup_claim_signature(raw)
        sec_idx = section_counters.get(span.section, 0)
        section_counters[span.section] = sec_idx + 1
        in_limitations = span.section == "limitations"

        matched = False
        for prev_sec, prev_idx, prev_norm, prev_content, prev_nums, prev_claims in kept:
            same_section = prev_sec == span.section
            min_chars = (
                _DEDUP_SAME_SECTION_MIN_CHARS
                if (same_section or in_limitations)
                else _DEDUP_CROSS_SECTION_MIN_CHARS
            )
            if len(norm) < min_chars:
                continue
            allow_near = same_section and (
                in_limitations
                or (sec_idx - prev_idx) <= _DEDUP_ADJACENT_WINDOW
            )
            if _dedup_is_near_duplicate(
                norm_a=prev_norm,
                content_a=prev_content,
                nums_a=prev_nums,
                claims_a=prev_claims,
                norm_b=norm,
                content_b=content,
                nums_b=nums,
                claims_b=claims,
                allow_near=allow_near,
                in_limitations=in_limitations,
            ):
                matched = True
                break

        if matched:
            to_delete.append(span)
            actions.append(
                {
                    "step": "c_deduplicate_repeated_sentence",
                    "section": span.section,
                    "action": "deleted_duplicate_sentence",
                }
            )
        else:
            kept.append((span.section, sec_idx, norm, content, nums, claims))

    updated = delete_spans(scaffold, to_delete) if to_delete else scaffold
    # Clean any empty bullet line left behind if a list item's sole sentence was removed.
    if to_delete:
        updated = re.sub(r"(?m)^[ \t]*(?:[-*+]|\d+[.)])[ \t]*\n", "", updated)
    updated, lim_actions = _dedup_limitations_list_items(
        updated,
        [(sec, norm, content, nums, claims) for sec, _idx, norm, content, nums, claims in kept],
    )
    actions.extend(lim_actions)
    return updated, tuple(actions)


def _insert_placeholder_into_subsection(
    section_body: str,
    subsection: str,
    placeholder: str,
    *,
    create_if_missing: bool = False,
) -> tuple[str, bool]:
    pattern = re.compile(
        rf"(?ms)(^###[ \t]+{re.escape(subsection)}[ \t]*\n)(?P<body>.*?)(?=^###[ \t]+|\Z)"
    )
    match = pattern.search(section_body)
    if match is not None:
        sub_body = match.group("body")
        if _has_prose(sub_body) or RESEARCHER_COMPLETION_PLACEHOLDER_RE.search(sub_body):
            return section_body, False
        updated = (
            section_body[: match.start("body")]
            + f"{placeholder}\n\n"
            + section_body[match.end("body") :]
        )
        return updated, True
    if not create_if_missing:
        return section_body, False
    trimmed = section_body.rstrip()
    block = f"\n\n### {subsection}\n{placeholder}\n" if trimmed else f"### {subsection}\n{placeholder}\n"
    return trimmed + block, True


def fill_removed_required_slots_for_bind(
    scaffold: str,
    *,
    errors: Mapping[str, Sequence[str]],
    primary_result_facts: Sequence[Any] = (),
    verified_ids: Sequence[str] = (),
    context: Any = None,
    evidence: Any = None,
    descriptive_baseline: bool = False,
) -> tuple[str, tuple[dict[str, Any], ...], tuple[RepairFeedback, ...]]:
    """Step (d) pre-bind: evidence-bound host fills + unrestricted editorial placeholders.

    Restricted sections (Abstract Results/Conclusions, Results subsections,
    Conclusion) are only filled here when a verified evidence-bound sentence is
    available; otherwise they remain empty during STRICT re-binding so unchanged
    claim policy runs cleanly, and receive explicit researcher placeholders
    post-bind inside ``maybe_deliver_editorial_draft``.
    """

    updated = str(scaffold or "")
    actions: list[dict[str, Any]] = []
    placeholder_feedback: list[RepairFeedback] = []

    # 1. Existing evidence-bound structural fills (cohort, baseline methods, conclusion, abstract)
    filled, cohort_fills = fill_baseline_cohort_subsection_from_facts(
        updated, primary_result_facts, evidence=evidence, context=context,
    )
    if cohort_fills and filled != updated:
        updated = filled
        actions.extend(dict(item) for item in cohort_fills)

    methods_msgs = tuple(errors.get("methods", ()))
    expected_baseline = extract_baseline_mentions_from_feedback(methods_msgs)
    if context is not None:
        for key, aliases in baseline_reporting_mentions(context).items():
            expected_baseline.setdefault(key, aliases)
    if expected_baseline:
        filled, baseline_fills = fill_missing_baseline_methods_statement(
            updated,
            expected_mentions=expected_baseline,
            context=context,
            allowed_evidence_ids=verified_ids,
        )
        if baseline_fills and filled != updated:
            updated = filled
            actions.extend(dict(item) for item in baseline_fills)

    if descriptive_baseline:
        filled, conc_fills = fill_descriptive_baseline_conclusion(
            updated, allow_descriptive_baseline_conclusion=True,
        )
        if conc_fills and filled != updated:
            updated = filled
            actions.extend(dict(item) for item in conc_fills)

    filled, abs_fills = fill_missing_abstract_labels_from_bound_sections(
        updated,
        primary_result_facts=primary_result_facts,
        allow_descriptive_baseline_conclusion=descriptive_baseline,
    )
    if abs_fills and filled != updated:
        updated = filled
        actions.extend(dict(item) for item in abs_fills)

    # 2. Unrestricted Abstract labels (Background, Methods) still missing or empty
    section_map = _sections(updated)
    abstract = section_map.get("Abstract")
    if abstract is not None:
        abstract_changed = False
        for label in _UNRESTRICTED_ABSTRACT_LABELS:
            if not _abstract_label_has_prose(abstract, label):
                placeholder = researcher_completion_placeholder(label)
                abstract = _upsert_abstract_label(abstract, label, placeholder)
                abstract_changed = True
                actions.append(
                    {
                        "step": "d_fill_required_slot",
                        "section": "Abstract",
                        "label": label,
                        "action": "inserted_researcher_placeholder",
                    }
                )
                placeholder_feedback.append(
                    RepairFeedback(
                        "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY",
                        "abstract",
                        {"label": label, "placeholder_inserted": True},
                    )
                )
        if abstract_changed:
            updated = _replace_section_body_safe(updated, "Abstract", abstract)

    # 3. Unrestricted Methods subsections that are present-and-empty or missing
    section_map = _sections(updated)
    methods_body = section_map.get("Methods")
    if methods_body is not None:
        methods_changed = False
        existing_subs = _subsections(methods_body)
        for sub in _REQUIRED_METHODS_SUBSECTIONS:
            if sub in existing_subs and not _has_prose(existing_subs[sub]):
                placeholder = researcher_completion_placeholder(sub)
                methods_body, changed = _insert_placeholder_into_subsection(
                    methods_body, sub, placeholder, create_if_missing=False
                )
                if changed:
                    methods_changed = True
                    actions.append(
                        {
                            "step": "d_fill_required_slot",
                            "section": "Methods",
                            "subsection": sub,
                            "action": "inserted_researcher_placeholder",
                        }
                    )
                    placeholder_feedback.append(
                        RepairFeedback(
                            "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY",
                            "methods",
                            {"subsection": sub, "placeholder_inserted": True},
                        )
                    )
        if methods_changed:
            updated = _replace_section_body_safe(updated, "Methods", methods_body)

    # 4. Unrestricted top-level sections (Introduction, Discussion, Limitations) that became empty
    section_map = _sections(updated)
    for sec in _UNRESTRICTED_REQUIRED_SECTIONS:
        body = section_map.get(sec)
        if body is not None and not _has_prose(body):
            placeholder = researcher_completion_placeholder(sec)
            updated = _replace_section_body_safe(updated, sec, placeholder)
            actions.append(
                {
                    "step": "d_fill_required_slot",
                    "section": sec,
                    "action": "inserted_researcher_placeholder",
                }
            )
            placeholder_feedback.append(
                RepairFeedback(
                    "MANUSCRIPT_SECTION_EMPTY",
                    sec.lower(),
                    {"section": sec, "placeholder_inserted": True},
                )
            )

    return updated, tuple(actions), tuple(placeholder_feedback)


def fill_empty_slots_for_delivered_draft(
    bound_text: str,
    *,
    quality_entries: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Step (d) post-bind: place digit-free researcher placeholders into still-empty slots.

    Runs strictly AFTER full unchanged binding, STRICT numeric verification, and
    editorial eligibility have passed with zero integrity findings, before the
    bound digest is computed and persisted.
    """

    updated = str(bound_text or "")
    actions: list[dict[str, Any]] = []

    # 1. Any still-empty required Abstract label (Background, Methods, Results, Conclusions)
    bounds = _section_bounds(updated, "Abstract")
    if bounds is not None:
        abstract = updated[bounds[0] : bounds[1]]
        abstract_changed = False
        for label in _ABSTRACT_LABELS:
            if not _abstract_label_has_prose(abstract, label):
                placeholder = researcher_completion_placeholder(label)
                abstract = _upsert_abstract_label(abstract, label, placeholder)
                abstract_changed = True
                actions.append(
                    {
                        "step": "d_delivered_placeholder",
                        "section": "Abstract",
                        "label": label,
                    }
                )
        if abstract_changed:
            updated = _replace_section_body_safe(updated, "Abstract", abstract)

    # 2. Missing or empty required subsections in Methods and Results
    missing_subs_by_section: dict[str, list[str]] = {}
    for entry in quality_entries:
        if str(entry.get("code") or "").strip() != "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY":
            continue
        sec = str(entry.get("section") or "").strip()
        raw_excerpts = entry.get("excerpts") or ()
        if isinstance(raw_excerpts, Sequence) and not isinstance(raw_excerpts, (str, bytes)):
            for ex in raw_excerpts:
                sub_name = str(ex or "").strip()
                if sub_name and sec in {"Methods", "Results"}:
                    bucket = missing_subs_by_section.setdefault(sec, [])
                    if sub_name not in bucket:
                        bucket.append(sub_name)

    for sec in ("Methods", "Results"):
        bounds = _section_bounds(updated, sec)
        if bounds is None:
            continue
        body = updated[bounds[0] : bounds[1]]
        sec_changed = False
        existing_subs = _subsections(body)
        # Fill any existing empty H3 headings first
        for sub_name, sub_body in existing_subs.items():
            if not _has_prose(sub_body):
                placeholder = researcher_completion_placeholder(sub_name)
                body, changed = _insert_placeholder_into_subsection(
                    body, sub_name, placeholder, create_if_missing=False
                )
                if changed:
                    sec_changed = True
                    actions.append(
                        {
                            "step": "d_delivered_placeholder",
                            "section": sec,
                            "subsection": sub_name,
                        }
                    )
        # Create + fill any missing required subsections reported by audit_manuscript_quality
        for sub_name in missing_subs_by_section.get(sec, ()):
            placeholder = researcher_completion_placeholder(sub_name)
            body, changed = _insert_placeholder_into_subsection(
                body, sub_name, placeholder, create_if_missing=True
            )
            if changed:
                sec_changed = True
                actions.append(
                    {
                        "step": "d_delivered_placeholder",
                        "section": sec,
                        "subsection": sub_name,
                    }
                )
        if sec_changed:
            updated = _replace_section_body_safe(updated, sec, body)

    # 3. Any still-empty required top-level section
    for sec in _ALL_REQUIRED_SECTIONS:
        bounds = _section_bounds(updated, sec)
        if bounds is None:
            continue
        body = updated[bounds[0] : bounds[1]]
        if not _has_prose(body):
            placeholder = researcher_completion_placeholder(sec)
            updated = _replace_section_body_safe(updated, sec, placeholder)
            actions.append(
                {
                    "step": "d_delivered_placeholder",
                    "section": sec,
                }
            )

    return updated, tuple(actions)


__all__ = [
    "deduplicate_repeated_sentences",
    "delete_failed_binding_sentences",
    "fill_empty_slots_for_delivered_draft",
    "fill_removed_required_slots_for_bind",
    "repair_adjustment_set_conflict",
    "repair_non_dictionary_definitions",
    "researcher_completion_placeholder",
    "resolve_registered_adjustment_set",
]
