"""Carry registered primary answers and timing-audit flags to the reader."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re

from ..authority.evidence_store import EvidenceEnforcementError, EvidenceEnforcementMode
from ..authority.manuscript_claim_policy import fact_sentence_visible
from ..authority.numeric_claim_identity import NumericClaim
from ..authority.reported_numbers import sentence_numbers
from ..authority.runtime_artifacts import current_evidence_records, current_step_records, verified_run_evidence_path
from ..bounded_repair import RepairFeedback
from ..contracts.prediction_execution import PREDICTION_PERFORMANCE_PRODUCT
from ..planning.question_requirements import (
    QUESTION_REQUIREMENTS_FILENAME,
    QUESTION_REQUIREMENTS_SCHEMA_VERSION,
    QuestionRequirement,
    question_requirement_is_primary,
)
from .descriptive_report_facts import _compile_study_population_occurrence_report_facts, _primary_result_regions
from .manuscript_finding_classes import (
    PRIMARY_AIM_RESULT_UNAVAILABLE,
    TIMING_AUDIT_RESULT_UNAVAILABLE,
    TIMING_HANDLING_UNRECORDED,
)
from .manuscript_labels import host_fact_display_labels, source_bound_manuscript_labels
from .manuscript_method_facts import place_manuscript_method_facts
from .manuscript_post import bind_numeric_values
from .manuscript_surface import _EVIDENCE_LINK_RE, render_reader_manuscript

_OCCURRENCE = "exposure_distribution"
_AIM_KINDS = {"analysis", "estimand", "phenotyping", "prediction_model", "benchmark", "subgroup"}
_HEADER = re.compile(r"(?ms)^## (?P<section>Methods|Conclusion)[ \t]*\r?\n(?P<body>.*?)(?=^##[ \t]|^\[\^|\Z)")
_AUDIT_FILENAMES = ("event_timing_audit.csv", "measurement_source_audit.csv", "missingness_measurement_audit.csv")
_AUDIT_FIELDS = {
    "concept", "variable", "observation_label", "value_column", "n_total", "event_present_n",
    "event_absent_n", "event_status_unknown_n", "qualifier_counts", "indicator_semantics",
    "partition_identities", "missingness_kind", "handling_rule",
}
_FLAGS = {
    "before_origin_within_present": "timestamps before the audit origin",
    "missing_event_time_within_present": "missing timestamps",
}
_QUALIFIERS = re.compile(r"before_origin_within_present=(\d+); missing_event_time_within_present=(\d+)", re.ASCII)
_WIDE_AUDIT_FIELDS = _AUDIT_FIELDS | {
    "label", "event_status_known_n", "timestamp_observed_n", "measured_one_n", "measured_one_pct",
    "value_missing_n", "value_missing_pct", "measured_n", "n_nonmissing", "missing_n", "missing_pct",
    "measured_pct", "eligible_n", "not_applicable_n", "applicable_pct", "available_within_applicable_pct",
    "missing_within_applicable_pct", "event_present_pct", "before_origin_n", "value_present_but_measured_zero_n",
    "measured_but_value_missing_n", "raw_value_missing_n", "raw_indicator_one_n", "event_count_column",
    "has_measured_indicator",
}
_CONFIDENCE_LABEL = re.compile(r"\b\d{1,2}%\s+CI\b", re.I)


@dataclass(frozen=True)
class Aim:
    owners: frozenset[str]
    concepts: frozenset[str]
    kind: str
    effect_measure: str | None
    required: bool = True


@dataclass(frozen=True)
class Answer:
    source_id: str
    text: str
    scaffold: str
    fields: tuple[str, ...] = ()
    supporting_ids: tuple[str, ...] = ()
    qualitative: str = ""


@dataclass(frozen=True)
class TimingAuditFact:
    text: str
    source_sha256: str
    evidence_id: str
    numeric_claims: tuple[NumericClaim, ...]
    section = "timing"
    typed_values = ()

    @property
    def source_field(self) -> str:
        return self.numeric_claims[0].source_field

    @property
    def scaffold(self) -> str:
        return f"{self.text} {{evidence:{self.evidence_id}}}."


def _planning_record(evidence, plan):
    if plan is None:
        return {}
    source = Path(evidence.root) / QUESTION_REQUIREMENTS_FILENAME
    try:
        if source.is_symlink():
            return {}
        record = json.loads(source.read_bytes())
    except (OSError, ValueError):
        return {}
    return record if (
        isinstance(record, dict)
        and record.get("schema_version") == QUESTION_REQUIREMENTS_SCHEMA_VERSION
        and record.get("question") == plan.research_question
    ) else {}


def _aims(record, plan):
    if not record or not all(isinstance(record.get(key), list) for key in ("stated", "judged")):
        return ()
    try:
        stated = [QuestionRequirement.model_validate(row) for row in record["stated"]]
    except ValueError:
        return ()
    steps = {step.step_id for step in plan.steps}
    primary_steps = {step.step_id for step in plan.steps if step.planned_analysis_role == "primary"}
    judged = {row["id"]: row for row in record["judged"]
              if isinstance(row, dict) and isinstance(row.get("id"), str)}
    denoted = record.get("denoted_columns")
    denoted = denoted if isinstance(denoted, dict) else {}
    aims = []
    for requirement in stated:
        if requirement.kind not in _AIM_KINDS:
            continue
        row = judged.get(requirement.id, {})
        owner_ids = row.get("owner_step_ids") or row.get("reading_step_ids") or ()
        owners = steps.intersection(key for key in owner_ids if isinstance(key, str)) if isinstance(owner_ids, list) else set()
        primary = question_requirement_is_primary(requirement.kind, requirement.aim_role, plan.analysis_type)
        if requirement.aim_role is None and requirement.kind in {"analysis", "estimand"}:
            primary = bool(owners & primary_steps)
        if primary:
            concepts = set(requirement.concepts)
            for concept in requirement.concepts:
                columns = denoted.get(concept)
                if isinstance(columns, list):
                    concepts.update(column for column in columns if isinstance(column, str))
            aims.append(Aim(frozenset(owners), frozenset(concepts), requirement.kind, requirement.effect_measure))
    return tuple(aims)


def _primary_variables(plan, context):
    exposure = {getattr(context, "primary_exposure", None)}
    endpoint = getattr(context, "endpoint", None) or getattr(plan, "endpoint", None)
    outcome = {getattr(context, "target_outcome", None), getattr(endpoint, "name", None),
               getattr(endpoint, "event_column", None), getattr(endpoint, "time_column", None)}
    for step in getattr(plan, "steps", ()):
        if step.planned_analysis_role != "primary":
            continue
        distribution = step.exposure_outcome_distribution_spec
        if distribution is not None:
            exposure.add(distribution.exposure)
            outcome.add(distribution.outcome)
        for model in step.model_requirements:
            if model.analysis_role == "primary":
                outcome.add(model.outcome)
                exposure.add(model.exposure_source)
        family = step.family_primary_result_requirement
        if family is not None:
            outcome.update((family.outcome, family.event_column, family.time_column))
            exposure.add(family.exposure_source)
    return exposure - {None, ""}, outcome - {None, ""}


def _with_distribution_aims(aims, facts, plan):
    """A reviewed distribution can enrich the draft without adding a new obligation."""
    available = {fact.step_id for fact in facts if fact.outcome == _OCCURRENCE}
    return (*aims, *(Aim(frozenset({step.step_id}), frozenset({spec.exposure}), "analysis", None, required=False)
                    for step in getattr(plan, "steps", ())
                    if step.planned_analysis_role == "primary"
                    and step.step_id in available
                    and (spec := step.exposure_outcome_distribution_spec) is not None
                    and not any(step.step_id in aim.owners and aim.effect_measure is None
                                and aim.kind in {"analysis", "estimand"}
                                and spec.exposure in aim.concepts and spec.outcome not in aim.concepts
                                for aim in aims)))


def _source(fact, verified, root):
    record = verified.get(fact.evidence_id)
    return record if (
        record is not None and record.sha256 == fact.source_sha256
        and verified_run_evidence_path(root, record) is not None
    ) else None


def _answers(aim, *, facts, claims, verified, exposure, outcome, labels, root, section):
    occurrence = (
        aim.kind in {"analysis", "estimand"} and aim.effect_measure is None
        and bool(aim.concepts & exposure) and not aim.concepts & outcome
    )
    fact_answers = []
    for fact in facts:
        source = _source(fact, verified, root)
        if source is None or (fact.step_id or source.produced_by_step) not in aim.owners or not fact.text:
            continue
        if occurrence:
            matches = fact.outcome == _OCCURRENCE
        elif aim.kind == "prediction_model":
            required = "Abstract Conclusions" if section == "Conclusion" else "Abstract"
            matches = fact.product_id == PREDICTION_PERFORMANCE_PRODUCT and required in fact.required_result_sections
        elif aim.kind == "benchmark":
            matches = "Abstract" in fact.required_result_sections and any(".auroc" in field for field in fact.source_fields)
        else:
            matches = fact.outcome not in {None, _OCCURRENCE} and (
                not aim.concepts or fact.outcome in aim.concepts
            )
        if matches:
            fact_answers.append(Answer(
                fact.evidence_id, fact.text, fact.scaffold, fact.source_fields, fact.supporting_evidence_ids,
            ))
    if occurrence or aim.kind in {"benchmark", "prediction_model"}:
        return tuple(dict.fromkeys(fact_answers))

    # Prefer the registered contrast to descriptive group risks when the aim
    # asks for a contrast and the execution owner supplied one.
    candidates = [claim for claim in claims if claim.step_id in aim.owners and claim.analysis_role == "primary"
                  and claim.rule_outcome is None and claim.evidence_id in verified
                  and (not aim.concepts or claim.outcome in aim.concepts)]
    contrasts = [claim for claim in candidates if claim.claim_type != "descriptive_absolute_risk"]
    if not contrasts and fact_answers:
        return tuple(dict.fromkeys(fact_answers))
    return tuple(Answer(
        claim.evidence_id, claim.render_reader_text(labels=labels), claim.placeholder,
        qualitative=claim.render_reader_text(include_estimate=False, labels=labels),
    ) for claim in contrasts or candidates)


def _visible(body, answer, *, qualitative=False):
    def visible(sentence):
        return fact_sentence_visible(body.casefold(), re.sub(r"<!--.*?-->", "", sentence).casefold())

    return visible(answer.text) or (
        qualitative and answer.qualitative and visible(answer.qualitative)
    )


def _insert(text, end, lines):
    position = len(text[:end].rstrip())
    return text[:position] + "\n\n" + "\n\n".join(lines) + "\n\n" + text[end:]


def _aim_projection(text, aims, *, evidence, records, facts, verified, variables, labels, validate,
                    unavailable_adjusted_owners=frozenset()):
    if not aims:
        return text, (), frozenset()
    claims = evidence.authoritative_scientific_claims(records)
    sections = {label: (start, end) for label, start, end in _primary_result_regions(text)
                if label == "Abstract"}
    sections.update({match["section"]: match.span("body") for match in _HEADER.finditer(text)
                     if match["section"] == "Conclusion"})
    reader = render_reader_manuscript(text)
    reader_conclusion = next((match["body"] for match in _HEADER.finditer(reader)
                              if match["section"] == "Conclusion"), "")
    repairs = {}
    editorial = []
    for aim in aims:
        if aim.kind in {"analysis", "estimand"} and aim.owners & unavailable_adjusted_owners:
            continue
        for section in ("Abstract", "Conclusion"):
            answers = _answers(aim, facts=facts, claims=claims, verified=verified,
                               exposure=variables[0], outcome=variables[1], labels=labels, root=evidence.root,
                               section=section)
            start, end = sections.get(section, (0, 0))
            body = reader_conclusion if section == "Conclusion" else text[start:end]
            unresolved = not answers
            for answer in answers:
                if _visible(body, answer, qualitative=section == "Conclusion"):
                    continue
                line = validate(answer, section) if end > start else None
                if line:
                    repairs.setdefault(end, set()).add(line)
                else:
                    unresolved = True
            if unresolved and aim.required:
                editorial.append(RepairFeedback(PRIMARY_AIM_RESULT_UNAVAILABLE, section.lower()))
    for end, lines in sorted(repairs.items(), reverse=True):
        text = _insert(text, end, sorted(lines))
    return text, tuple(dict.fromkeys((item.code, item.path) for item in editorial)), frozenset(
        line for lines in repairs.values() for line in lines
    )


def _audit_rows(evidence, record, *, compact):
    path = verified_run_evidence_path(evidence.root, record)
    if path is None:
        return ()
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record.sha256:
            return ()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
        fields = reader.fieldnames or ()
        allowed = _AUDIT_FIELDS if compact else _WIDE_AUDIT_FIELDS
        if len(fields) != len(set(fields)) or not set(fields) <= allowed:
            return ()
        return tuple(reader)
    except (OSError, ValueError, csv.Error):
        return ()


def _audit_label(row, coordinates, labels, exposure):
    for name in (row.get("concept"), row.get("variable"), row.get("value_column"), *sorted(coordinates)):
        label = " ".join(labels.get(name, "").split())
        if label and not re.search(r"[{}\[\]<>\x60*_\\]|\d", label):
            return label
    return "the primary exposure" if coordinates & exposure else "the primary outcome"


def _handling_rule(row):
    # Free text in an aggregate product may give a handling statement. A rule
    # containing numeric parameters needs typed authority for those parameters.
    rule = " ".join((row.get("handling_rule") or "").split()).rstrip(".")
    if not rule or len(rule) > 240 or re.search(r"[{}\[\]<>\x60*_\\.!?]|\d", rule):
        return ""
    return rule


def _audit_products(records):
    """Use the narrow timing view when a step also registers a wide audit."""
    by_step = {}
    for record in records:
        name = Path(record.relative_path).name
        prefix = f"{record.evidence_id}__"
        filename = name.removeprefix(prefix) if name.startswith(prefix) else ""
        if (
            filename not in _AUDIT_FILENAMES or record.kind != "table" or record.producer != "runner"
            or record.generation_mode != "deterministic_standard" or not record.produced_by_step
        ):
            continue
        rank = _AUDIT_FILENAMES.index(filename)
        previous = by_step.get(record.produced_by_step)
        if previous is None or rank < previous[0]:
            by_step[record.produced_by_step] = (rank, record)
    return tuple(by_step.values())


def _flag_counts(row, compact):
    if compact:
        match = _QUALIFIERS.fullmatch(row.get("qualifier_counts") or "")
        values = match.groups() if match else ()
        fields = tuple(f"qualifier_counts.{name}" for name in _FLAGS)
    else:
        fields = ("before_origin_n", "value_missing_n")
        values = tuple(row.get(field) or "" for field in fields)
    total = row.get("event_present_n") or ""
    if not values or any(not re.fullmatch(r"[0-9]{1,15}", value) for value in (*values, total)):
        return ()
    counts = tuple(map(int, values))
    if sum(counts) > int(total) or not any(counts):
        return ()
    return tuple(zip(fields, _FLAGS.values(), counts, strict=True))


def timing_audit_facts(evidence, verified, *, plan, context):
    """Read only the deterministic owner's immutable aggregate timing table."""
    exposure, outcome = _primary_variables(plan, context)
    primary = exposure | outcome
    if not primary:
        return ()
    aliases = {key: {key} for key in primary}
    for variable in getattr(context, "variables", ()):
        semantics = getattr(variable, "observation_semantics", None)
        if semantics is not None and semantics.event_status_column in aliases:
            aliases[semantics.event_status_column].add(variable.name)
    labels = None
    facts = []
    for rank, record in _audit_products(verified.values()):
        clauses, claims = [], []
        unresolved = False
        for index, row in enumerate(_audit_rows(evidence, record, compact=rank == 0)):
            keys = {row.get("concept"), row.get("variable"), row.get("value_column")}
            coordinates = {key for key, names in aliases.items() if keys & names}
            if not coordinates or row.get("indicator_semantics") != "conditional_event_time":
                continue
            flags = _flag_counts(row, rank == 0)
            if not flags:
                continue
            parts = []
            for field, name, count in flags:
                if count:
                    parts.append(f"{count:,} {name}")
                    claims.append(NumericClaim(
                        value=str(count), canonical=count, evidence_id=record.evidence_id,
                        step_id=record.produced_by_step, source_field=f"rows[{index}].{field}",
                    ))
            if labels is None:
                labels = host_fact_display_labels(context, getattr(plan, "display_labels", {}) or {}, language="en")
            label = _audit_label(row, coordinates, labels, exposure)
            rule = _handling_rule(row)
            unresolved |= not rule
            handling = f"the registered handling rule was “{rule}”" if rule else "the handling rule was unrecorded"
            clauses.append(f"for {label}, the timing audit recorded {' and '.join(parts)}, and {handling}")
        if claims:
            text = "; ".join(clauses)
            text = text[:1].upper() + text[1:]
            facts.append((TimingAuditFact(text, record.sha256, record.evidence_id, tuple(claims)), unresolved))
    return tuple(facts)


def _bound_line(text, evidence, records, labels):
    line = evidence.bind_manuscript(text, per_step_records=records, reader_labels=labels).strip()
    if re.search(r"\{(?:evidence|claim):|\[EVIDENCE MISSING:|<!--\s*MANIFEST", line):
        raise EvidenceEnforcementError("A reader repair could not be bound to current evidence.")
    return line


def _answer_number_regions(text, answers):
    """Read short counts in exact admitted lines, retaining fixed CI labels."""
    for match in re.finditer(r"^.+$", text, re.M):
        if match[0] not in answers:
            continue
        start = match.start()
        for label in _CONFIDENCE_LABEL.finditer(text, start, match.end()):
            yield start, label.start()
            start = label.end()
        yield start, match.end()


def _valid_answer(answer, section, *, evidence, records, labels, numeric_sources, literature):
    try:
        # The existing claim renderer supplies a scientific claim's wording.
        # Binding it in Results preserves its numerical estimate in either summary.
        scaffold = f"## Results\n\n{answer.scaffold}"
        line = _bound_line(scaffold, evidence, records, labels).partition("\n\n")[2]
        if not line:
            return None
        # The reader removes verbatim contrasts across main-text sections.
        # Keep the registered sentence intact within a section-specific lead-in.
        lead = "The study found that " if section == "Abstract" else "The primary findings show that "
        line = lead + re.sub(r"^[A-Z](?=[a-z])", lambda match: match[0].lower(), line)
        checked, numbers, _ = bind_numeric_values(
            line, evidence=evidence, per_step_records=records, literature=literature,
            enforcement_mode=EvidenceEnforcementMode.STRICT, **numeric_sources,
            extra_numeric_regions=tuple(_answer_number_regions(line, {line})),
        )
    except EvidenceEnforcementError:
        return None
    label_spans = numeric_sources.get("label_spans")
    for start, end in reversed(label_spans.spans(checked) if label_spans else ()):
        checked = checked[:start] + checked[end:]
    prose = _EVIDENCE_LINK_RE.sub("", checked.split("\n\n", 1)[0])
    refs = re.findall(r"\[\^(claim_\d+)\]", prose)
    without_refs = re.sub(r"\[\^claim_\d+\]", "", prose)
    # A fixed confidence level is an interval label in the ordinary binder.
    unbound_labels = _CONFIDENCE_LABEL.findall(prose)
    if len(sentence_numbers(without_refs)) != len(refs) + len(unbound_labels) or any(
        (claim.evidence_id == answer.source_id and answer.fields and claim.source_field not in answer.fields)
        or claim.evidence_id not in {answer.source_id, *answer.supporting_ids}
        for claim in numbers.values()
    ):
        return None
    return line


def bind_with_reader_coverage(
    text, *, evidence, per_step_records, enforcement_mode, literature, numeric_sources,
    facts, plan, context, claim_labels, bind_numeric=bind_numeric_values, original_binding=None,
):
    """Apply bounded optional repairs, then use the ordinary strict binder."""
    records = per_step_records
    registered = _planning_record(evidence, plan)
    verified = {row.evidence_id: row for row in current_evidence_records(evidence.records(), records)}
    labels = numeric_sources.get("label_spans")
    occurrence_records = (
        row for row in records if isinstance(row.get("step_summary"), dict)
        and row["step_summary"].get("typed_cohort_input") == "artifact:analysis_cohort"
    )
    occurrence = _compile_study_population_occurrence_report_facts(
        occurrence_records,
        evidence, source_bound_manuscript_labels(context, getattr(plan, "display_labels", {}) or {}),
        context=context, label_spans=labels, plan=plan,
    )
    facts = (*facts, *occurrence)
    aims = _with_distribution_aims(_aims(registered, plan), facts, plan)
    reader_labels = {key: labels.mark(value) for key, value in claim_labels.items()} if labels else claim_labels
    from .completion import adjusted_model_completion_projection

    latest = {row["step_id"]: row for row in current_step_records(records)}
    unavailable, _ = adjusted_model_completion_projection(plan, latest) if plan is not None else ((), ())
    projected, unresolved, answer_lines = _aim_projection(
        text, aims, evidence=evidence, records=records, facts=facts, verified=verified,
        variables=_primary_variables(plan, context), labels=reader_labels,
        unavailable_adjusted_owners=frozenset(
            row["step_id"] for row in unavailable if row["analysis_role"] == "primary"
        ),
        validate=lambda answer, section: _valid_answer(
            answer, section, evidence=evidence, records=records, labels=reader_labels,
            numeric_sources=numeric_sources, literature=literature,
        ),
    )
    audit_facts = timing_audit_facts(evidence, verified, plan=plan, context=context)
    methods, original_methods = [], []
    for fact, no_rule in audit_facts:
        try:
            line = _bound_line(fact.scaffold, evidence, records, {})
        except EvidenceEnforcementError:
            unresolved += ((TIMING_AUDIT_RESULT_UNAVAILABLE, "methods"),)
            continue
        target, placed = place_manuscript_method_facts(projected, (fact,))
        # Place the evidence-bound text in the exact source-fact location.
        if placed:
            projected = target.replace(fact.scaffold, line, 1)
            methods.append(fact)
        elif line in projected.splitlines():
            methods.append(fact)
            original_methods.append(fact)
        else:
            unresolved += ((TIMING_AUDIT_RESULT_UNAVAILABLE, "methods"),)
        if no_rule:
            unresolved += ((TIMING_HANDLING_UNRECORDED, "methods"),)

    def bind(candidate, sources, *, mode=enforcement_mode):
        return bind_numeric(
            candidate, evidence=evidence, enforcement_mode=mode, per_step_records=records,
            literature=literature, **sources,
        )

    original = original_binding
    if original is None or original_methods:
        original = bind(text, {
            **numeric_sources, "method_facts": (*numeric_sources["method_facts"], *original_methods),
        })
    if projected != text and not original[2]:
        try:
            result = bind(projected, {
                **numeric_sources, "method_facts": (*numeric_sources["method_facts"], *methods),
                "extra_numeric_regions": tuple(_answer_number_regions(projected, answer_lines)),
            }, mode=EvidenceEnforcementMode.STRICT)
            return (*result, tuple(RepairFeedback(*key) for key in dict.fromkeys(unresolved)))
        except EvidenceEnforcementError:
            # The unmodified candidate must still pass its original binding rules.
            if any(aim.required for aim in aims):
                unresolved += tuple((PRIMARY_AIM_RESULT_UNAVAILABLE, section)
                                    for section in ("abstract", "conclusion"))
            if methods:
                unresolved += ((TIMING_AUDIT_RESULT_UNAVAILABLE, "methods"),)
    return (*original, tuple(RepairFeedback(*key) for key in dict.fromkeys(unresolved)))
