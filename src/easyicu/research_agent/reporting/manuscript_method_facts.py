"""Place source-owned method facts and audit their post-filter coverage."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..authority.evidence_store import EvidenceEnforcementError, EvidenceStore, prose_requires_numeric_provenance
from ..authority.landmark_manuscript_methods import read_landmark_spline_receipt
from ..authority.manuscript_claim_policy import _looks_qualitative_scientific_assertion
from ..authority.manuscript_method_facts import (
    ManuscriptMethodFact, MethodFactAuthorityError, _quoted_source, baseline_availability_rows,
    baseline_availability_text as _availability_text,
)
from ..authority.provenance import (
    RUN_REPRODUCIBILITY_EVIDENCE_ID, RunDataProvenance, RunDataProvenanceV2,
    read_run_reproducibility, registered_database_release,
)
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..authority.ordered_stratified_step_spec import ordered_stratified_spec_for_step
from ..bounded_repair import RepairFeedback
from ..contracts.exposure_group_rules import EXPOSURE_GROUP_LABELS_KEY
from ..contracts.manuscript_sentence_context import prose_sentences
from ..contracts.executed_method_design import (
    DataPreparationDesign, LandmarkContinuousSurvivalDesign, LandmarkSurvivalDesign, TargetTrialDesign,
)
from ..contracts.model_tokens import SURVIVAL_COX_ESTIMATOR
from ..authority.numeric_claim_identity import NumericClaim
from ..planning.analysis_types import canonical_analysis_family
from ..research_context.export_selection import SourceIdentity
from ..schema import AnalysisPlan, EvidenceRecord, ResearchContext, ValidationFinding
from .manuscript_labels import (
    RegisteredLabelSpans, _dictionary_concept_label, has_cjk, host_fact_display_labels,
    is_derived_flag, normalize_paper_language, paper_display_text_projector, paper_language_display_labels, project_internal_display_label,
    registered_estimand_group_labels, registered_unit_rule_label,
)
from .manuscript_finding_classes import (
    CovariateRoster, RecordedCoordinate, RegisteredSentenceFacts, _MODELS, _database_key, _model, _words,
)
from .manuscript_state import RegisteredRecord
from .manuscript_source_name import registered_demo_source, registered_source_database_name
from .manuscript_surface import DERIVED_FLAG_HANDLING_UNREGISTERED
from .registered_plan_sources import _registered_context, _registered_plan


_KEYWORDS = re.compile(r"(?mi)^\*\*Keywords:\*\*[ \t]*(?P<content>[^\r\n]*)$")
_SAFE_SOURCE_TEXT = re.compile(r"[^{}\[\]<>\x60\\\r\n|]+")


def _fact(record, field, text, section):
    if _SAFE_SOURCE_TEXT.fullmatch(text):
        return ManuscriptMethodFact(
            field, text, record.sha256, record.evidence_id,
            section=section, required=False, verbatim=True,
        )
    return None


def _study_definition(study):
    selection = study.get("design_selection") or {}
    selected = [(index, row) for index, row in enumerate(selection.get("candidates") or ())
                if row.get("disposition") == "selected"]
    if len(selected) != 1:
        return
    index, design = selected[0]
    yield index, "estimand", "The prespecified estimand was", design.get("estimand"), ("abstract", "statistics")
    yield index, "time_zero", "The prespecified time origin was", design.get("time_zero"), ("abstract", "statistics")


def _registered_data_provenance(evidence, context_sha256, *, include_v1):
    record = evidence.get("data_provenance")
    if record is None or (record.kind, record.producer, record.generation_mode, record.produced_by_step) != (
        "log", "pipeline", "system", None,
    ):
        return None, None
    path = verified_run_evidence_path(evidence.root, record)
    if path is None:
        return None, None
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != record.sha256:
        return None, None
    provenance = json.loads(payload)
    schema = provenance.get("schema_version")
    if schema == "easyicu.run-data-provenance/2":
        model = RunDataProvenanceV2
    elif include_v1 and schema == "easyicu.run-data-provenance/1":
        model = RunDataProvenance
    else:
        return None, None
    data = model.model_validate(provenance)
    return (record, data) if data.research_context_sha256 == context_sha256 else (None, None)


def _run_reproducibility_facts(evidence, source, context):
    source_identity = context.cohort.provenance.get("source_identity")
    identity = SourceIdentity.from_record(source_identity)
    record = evidence.get(RUN_REPRODUCIBILITY_EVIDENCE_ID)
    data_record, data = _registered_data_provenance(evidence, source.sha256, include_v1=record is not None)
    if record is None:
        if identity is not None and identity.database == context.cohort.database:
            database = registered_source_database_name(identity.database) or identity.database
            release = f", release {identity.version}" if identity.version else " (release unrecorded)"
            yield _fact(source, "cohort.provenance.source_identity",
                        f"The registered database was {database}{release}", "software")
    elif data_record is not None and (registered := read_run_reproducibility(
        evidence, record, context_sha256=source.sha256, provenance_sha256=data_record.sha256,
    )) is not None and registered.database_release == registered_database_release(context.cohort.database, source_identity):
        database = registered_source_database_name(context.cohort.database) or context.cohort.database
        release = registered.database_release
        if database:
            wording = f", release {release}" if isinstance(release, str) else " (release not recorded by the source)"
            yield _fact(record, "database_release", f"The registered database was {database}{wording}", "software")
        if isinstance(registered.easyicu_version, str):
            yield _fact(record, "easyicu_version", f"The EasyICU version was {registered.easyicu_version}", "software")
        if isinstance(registered.source_commit, str):
            modified = " with recorded source modifications" if registered.source_tree_modified else ""
            yield _fact(record, "source_commit",
                        f"The EasyICU source commit was {registered.source_commit[:12]} (abbreviated){modified}", "software")
        if isinstance(registered.runner_image, str):
            image_id = registered.runner_image.partition(":")[2][:12]
            yield _fact(record, "runner_image",
                        f"The validated analysis runner image ID at run initialization was {image_id} (abbreviated)", "software")
        if isinstance(registered.easyicu_version, str) or isinstance(registered.source_commit, str):
            return
    else:
        return
    if isinstance(data, RunDataProvenanceV2):
        yield _fact(
            data_record, "materialization.producer_implementation_sha256",
            f"The cohort materialization implementation is identified by the digest recorded in the run data provenance "
            f"{data.materialization.producer_implementation_sha256}",
            "software",
        )


def _registered_source_facts(evidence, source, context, labels, names):
    yield from _run_reproducibility_facts(evidence, source, context)
    for index, variable in enumerate(context.variables):
        if variable.name not in names or variable.name not in labels or variable.role == "id":
            continue
        label = labels[variable.name]
        if variable.source_concept and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", variable.source_concept):
            yield _fact(source, f"variables[{index}].source_concept",
                        f"The registered extraction concept identifier “{variable.source_concept}” denotes {label}",
                        "software")
        if variable.item_ids:
            items = ", ".join(variable.item_ids)
            yield _fact(source, f"variables[{index}].item_ids", f"Registered source item identifiers for {label} were {items}", "software")
        if unit_rule := variable.unit_normalization or variable.unit:
            yield _fact(source, f"variables[{index}].{'unit_normalization' if variable.unit_normalization else 'unit'}",
                        f"The registered unit rule for {label} was “{registered_unit_rule_label(unit_rule.rstrip('.'))}”", "software")


def _registered_spline_facts(evidence, steps):
    for record in evidence.current_verified_records(steps):
        if not (record.kind == "statistic" and record.generation_mode == "deterministic_standard"
                and record.produced_by_step and record.relative_path.endswith("step_summary.json")):
            continue
        path = verified_run_evidence_path(evidence.root, record)
        if path is None:
            continue
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != record.sha256:
            continue
        summary = json.loads(payload)
        receipt = read_landmark_spline_receipt(summary) if isinstance(summary, dict) else None
        if receipt is None:
            continue
        knots = ", ".join(map(str, receipt.observed_knots))
        yield _fact(record, "scientific_runtime_receipt.observed_knots",
                    f"The fitted restricted cubic spline used knots at {knots}", "software")
        adjustment = " + linear terms for the recorded adjustment covariates" if receipt.adjustment_columns else ""
        yield _fact(record, "scientific_runtime_receipt.adjustment_columns",
                    "The fitted formula was logit of the outcome probability = intercept "
                    f"+ restricted cubic spline of the exposure{adjustment}", "software")


def registered_study_facts(evidence, steps, *, language=None):
    records = evidence.records()
    source, context = _registered_context(evidence, records)
    if context is None:
        return (), ()
    language = language or getattr(context.user_preferences, "manuscript_language", None) or "en"
    registered = _registered_plan(evidence, records)
    _, study, _ = registered or (None, {}, "")
    labels = host_fact_display_labels(context, study.get("display_labels"), language=language)
    names = {context.primary_exposure, context.target_outcome}
    names.update(name for step in study.get("steps", ()) for name in step.get("inputs", ()))
    facts = list(_registered_source_facts(evidence, source, context, labels, names))
    facts.extend(_registered_spline_facts(evidence, steps))
    keywords = ()
    if registered:
        plan_record, study, prefix = registered
        project = paper_display_text_projector(
            context, labels, language=language, registered_codes=True,
        )
        for index, field, introduction, value, sections in _study_definition(study):
            if not isinstance(value, str) or not _SAFE_SOURCE_TEXT.fullmatch(value):
                continue
            if field == "estimand" and context.primary_exposure:
                value = registered_estimand_group_labels(value, context.primary_exposure, labels)
            text = f"{introduction} “{project(value.rstrip('.'))}”"
            facts.extend(_fact(plan_record, f"{prefix}design_selection.candidates[{index}].{field}",
                               text, section) for section in sections)
        keywords = tuple(dict.fromkeys(
            labels[key] for key in (context.primary_exposure, context.target_outcome)
            if key in labels and _SAFE_SOURCE_TEXT.fullmatch(labels[key])
        ))
    return tuple(fact for fact in facts if fact is not None), keywords


def fill_registered_keywords(scaffold, keywords):
    if not keywords:
        return scaffold
    line = "**Keywords:** " + ", ".join(keywords)
    match = _KEYWORDS.search(scaffold)
    if match:
        if match["content"].strip() not in {"", "[to be completed by the researcher: Keywords]"}:
            return scaffold
        return scaffold[:match.start()] + line + scaffold[match.end():]
    title = re.match(r"^# [^\r\n]+", scaffold)
    if title:
        return scaffold[:title.end()] + "\n\n" + line + scaffold[title.end():]
    return scaffold


class SourceFact(Protocol):
    """A host sentence its section carries exactly as its source states it.

    A ``ManuscriptMethodFact`` is one; so is a limitation the approved plan
    review left to the study (``reporting.plan_review_limitations``).
    """

    @property
    def section(self) -> str: ...

    @property
    def scaffold(self) -> str: ...

    @property
    def source_field(self) -> str: ...

    @property
    def source_sha256(self) -> str: ...


class NumericSourceFact(SourceFact, Protocol):
    """A source sentence with numeric values admitted at its exact line."""

    @property
    def text(self) -> str: ...

    @property
    def evidence_id(self) -> str: ...

    @property
    def numeric_claims(self) -> tuple[NumericClaim, ...]: ...

    @property
    def typed_values(self) -> tuple[float, ...]: ...

@dataclass(frozen=True)
class _RegisteredMethodLine:
    scaffold: str
    section: str
    source_field: str = ""
    source_sha256: str = ""


def _limitations_span(scaffold: str) -> tuple[int, int] | None:
    limitations = re.search(r"^## Limitations[ \t]*$", scaffold, re.M)
    if limitations is None:
        return None
    following = re.search(r"^##\s+", scaffold[limitations.end() :], re.M)
    end = limitations.end() + following.start() if following else len(scaffold)
    return limitations.end(), end


def _methods_subsection_span(scaffold: str, heading: str) -> tuple[int, int] | None:
    methods = re.search(r"^## Methods[ \t]*$", scaffold, re.M)
    if methods is None:
        return None
    following = re.search(r"^##\s+", scaffold[methods.end() :], re.M)
    end = methods.end() + following.start() if following else len(scaffold)
    subsection = re.search(rf"^### {heading}[ \t]*$", scaffold[methods.end() : end], re.M)
    if subsection is None:
        return None
    position = methods.end() + subsection.end()
    following_subsection = re.search(r"^###\s+", scaffold[position:end], re.M)
    return (
        position,
        position + following_subsection.start() if following_subsection else end,
    )


def _timing_span(scaffold: str) -> tuple[int, int] | None:
    variables = _methods_subsection_span(scaffold, "Variables")
    if variables is not None:
        return variables
    for title in ("Methods", "Results"):
        match = re.search(rf"^## {title}[ \t]*\r?\n(?P<body>.*?)(?=^##[ \t]|\Z)", scaffold, re.M | re.S)
        if match is not None:
            return match.span("body")
    return None


_SECTION_SPANS = {
    "abstract": lambda scaffold: _section_body_span(scaffold, "Abstract"),
    "cohort": lambda scaffold: _methods_subsection_span(scaffold, "Study design and cohort"),
    "variables": lambda scaffold: _methods_subsection_span(scaffold, "Variables"),
    "statistics": lambda scaffold: _methods_subsection_span(scaffold, "Statistical analysis") or _timing_span(scaffold),
    "software": lambda scaffold: _methods_subsection_span(scaffold, "Software and reproducibility"),
    "limitations": _limitations_span,
    "timing": _timing_span,
}


def _section_body_span(scaffold: str, title: str) -> tuple[int, int] | None:
    result = re.search(rf"^## {title}[ \t]*$(?P<body>.*?)(?=^##[ \t]|\Z)", scaffold, re.M | re.S)
    return result.span("body") if result else None


def place_manuscript_method_facts(
    scaffold: str,
    facts: Sequence[SourceFact],
) -> tuple[str, tuple[str, ...]]:
    """Place exact source facts in their sections without rewriting Writer prose."""

    placed: list[str] = []
    for section, span_of in _SECTION_SPANS.items():
        span = span_of(scaffold)
        if span is None:
            continue
        position, section_end = span
        existing = scaffold[position:section_end].splitlines()
        missing = [
            fact
            for fact in facts
            if fact.section == section and fact.scaffold not in existing
        ]
        if not missing:
            continue
        block = "\n\n" + "\n\n".join(fact.scaffold for fact in missing) + "\n\n"
        scaffold = scaffold[:position] + block + scaffold[position:].lstrip("\n")
        placed.extend(fact.source_field for fact in missing)
    return scaffold, tuple(placed)


def place_registered_method_lines(scaffold: str, lines: Sequence[tuple[str, str]]) -> str:
    facts = [_RegisteredMethodLine(line, section) for line, section in dict.fromkeys(lines)]
    return place_manuscript_method_facts(scaffold, facts)[0]


def has_method_fact_section(scaffold: str, subsection: str) -> bool:
    return _SECTION_SPANS[subsection](scaffold) is not None


def missing_bound_method_facts(
    bound: str,
    facts: Sequence[SourceFact],
    bind: Callable[[str], str],
) -> tuple[str, ...]:
    """Fail closed if a later provenance filter removed a required source fact."""

    lines: dict[str, list[str]] = {}
    for section, span_of in _SECTION_SPANS.items():
        span = span_of(bound)
        lines[section] = bound[span[0] : span[1]].splitlines() if span else []
    return tuple(
        fact.source_field
        for fact in facts
        if bind(fact.scaffold) not in lines[fact.section]
    )


def released_fact_lines(
    text: str,
    facts: Sequence[NumericSourceFact],
    bind: Callable[[str], str] | None = None,
) -> tuple[tuple[int, int, NumericSourceFact], ...]:
    """Find exact typed rules and quoted source definitions in their sections."""

    found: list[tuple[int, int, NumericSourceFact]] = []
    for section, span_of in _SECTION_SPANS.items():
        by_line = {
            (bind(fact.scaffold) if bind is not None else fact.scaffold): fact
            for fact in facts
            if fact.section == section and (fact.numeric_claims or fact.typed_values or is_verbatim_method_fact(fact) or (
                fact.source_field.endswith((".description", ".clinical_definition.definition"))
                and re.search(r"\d", fact.text)
            ))
        }
        span = span_of(text) if by_line else None
        if span is None:
            continue
        position = span[0]
        for line in text[span[0] : span[1]].splitlines(keepends=True):
            bare = line.rstrip("\r\n")
            fact = by_line.get(bare)
            if fact is not None:
                found.append((position, position + len(bare), fact))
            position += len(line)
    return tuple(found)


def is_verbatim_method_fact(fact: NumericSourceFact) -> bool:
    return isinstance(fact, ManuscriptMethodFact) and fact.verbatim


def method_fact_binding(
    evidence: EvidenceStore,
    per_step_records: Sequence[Mapping[str, Any]],
    *,
    extra_facts: Sequence[NumericSourceFact] = (),
    label_spans: RegisteredLabelSpans | None = None,
) -> dict[str, Any]:
    """The verified facts and their evidence-bound lines for the numeric binder."""

    replay_facts = registered_study_facts(evidence, per_step_records)[0] if label_spans is None else ()
    return {
        "method_facts": (
            *(fact for fact in evidence.manuscript_method_facts(per_step_records)
              if label_spans is None or not fact.archived_availability),
            *extra_facts, *replay_facts,
        ),
        "label_spans": label_spans,
        "bind_fact": lambda text: evidence.bind_manuscript(
            text,
            per_step_records=per_step_records,
            reader_labels=None,
        ),
    }


def prepare_baseline_availability(
    scaffold: str, *, evidence: EvidenceStore, records, context, labels, language,
    label_spans: RegisteredLabelSpans, plan: AnalysisPlan | None = None,
) -> tuple[str, tuple[ManuscriptMethodFact, ...]]:
    """Replace legacy host availability lines with source-bound facts for placement."""
    study_facts, keywords = registered_study_facts(evidence, records, language=language)
    scaffold = fill_registered_keywords(scaffold, keywords)
    if not has_method_fact_section(scaffold, "variables"):
        return scaffold, study_facts
    labels = host_fact_display_labels(context, labels, language=language)
    current = evidence.current_verified_records(records)
    facts = list(_registered_category_facts(evidence, current, plan, language))
    legacy_lines = set()
    for record, index, variable, total, observed in baseline_availability_rows(
        evidence.root, current,
    ):
        # Checkpoints from before the owner projected labels may already
        # contain this exact host line. Clear it before re-rendering.
        legacy = _availability_text(_quoted_source(variable.replace("_", " ")), total, observed)
        legacy_lines.add(f"{legacy} {{evidence:{record.evidence_id}}}.")
        label = labels.get(variable)
        if not label or label.casefold() == variable.casefold():
            label = _dictionary_concept_label(variable, language=normalize_paper_language(language))
        if not label:
            continue
        quoted = _quoted_source(label)
        text = _availability_text(label_spans.mark(quoted), total, observed)
        legacy_lines.add(f"{_availability_text(quoted, total, observed)} {{evidence:{record.evidence_id}}}.")
        with evidence.success_publication_transaction():
            claims = tuple(evidence.register_numeric_claim(
                value=str(value), canonical=value, evidence_id=record.evidence_id,
                step_id=record.produced_by_step, source_field=f"table_one.rows[{index}].{field}",
            ) for field, value in (("nonmissing_n", observed), ("denominator_n", total)))
        facts.append(ManuscriptMethodFact(
            claims[0].source_field, text, record.sha256, record.evidence_id, numeric_claims=claims,
        ))
    if legacy_lines:
        scaffold = "".join(line for line in scaffold.splitlines(keepends=True) if line.strip() not in legacy_lines)
    return scaffold, (*study_facts, *facts)


def displayed_stratification_variables(plan, context, records) -> tuple[str, ...]:
    """Select registered categorical axes whose displays have current evidence."""
    if plan is None:
        return ()
    active = {record.produced_by_step for record in records if record.kind in {"table", "figure"}}
    groups = []
    for step in plan.steps:
        if step.step_id not in active:
            continue
        if distribution := step.exposure_outcome_distribution_spec:
            groups.append(distribution.exposure)
        if ordered := ordered_stratified_spec_for_step(step, plan=plan):
            groups.append(ordered.ordered_exposure)
    subgroup = plan.subgroup_analysis_spec
    if subgroup and any((record.metadata or {}).get("schema_version") == "easyicu.subgroup_analysis_receipt/1"
                        for record in records):
        groups.extend(variable.name for variable in getattr(context, "variables", ())
                      if variable.name in subgroup.subgroup_columns
                      and ((variable.observed_domain or {}).get("levels") or variable.is_ordinal
                           or variable.dtype.lower().startswith(("object", "str", "category", "bool"))))
    return tuple(dict.fromkeys(groups))


def category_definition_facts(*, context, source, tables, distribution_groups, display_labels=None, language="en"):
    """Reproduce registered category definitions for the variables the reader sees."""
    names = dict.fromkeys((*(name for table in tables for name in table.categorical_variables), *distribution_groups))
    unlabeled = {name for table in tables for name, _ in getattr(table, "unlabeled_levels", ())}
    by_name = {variable.name: (index, variable) for index, variable in enumerate(getattr(context, "variables", ()))}
    provenance = getattr(getattr(context, "cohort", None), "provenance", None) or {}
    grouped = {item.get("variable") for item in provenance.get(EXPOSURE_GROUP_LABELS_KEY, ()) or ()
               if isinstance(item, Mapping) and item.get("parameters") is not None}
    labels = display_labels or {}
    facts = []
    gaps = []
    for name in names:
        if name in grouped:
            continue  # The registered grouping-rule owner already places these definitions.
        match = by_name.get(name)
        if match is None:
            gaps.append(name)
            continue
        index, variable = match
        field = "description"
        description = str(variable.description or "").strip()
        if not description or _words(description) == _words(name):
            definition = getattr(variable, "clinical_definition", None)
            description = str(getattr(definition, "definition", "") or "").strip()
            field = "clinical_definition.definition"
        if not description or _words(description) == _words(name):
            gaps.append(name)
            continue
        label = project_internal_display_label(name, labels.get(name), language=language)
        try:
            subject, definition = _quoted_source(label), _quoted_source(description)
        except MethodFactAuthorityError:
            gaps.append(name)
            continue
        if name in unlabeled:
            gaps.append(name)
        if source is not None:
            text = (f"{subject}的登记分类定义为{definition}" if normalize_paper_language(language) == "zh"
                    else f"Recorded category definition for {subject}: {definition}")
            facts.append(ManuscriptMethodFact(
                source_field=f"variables[{index}].{field}", text=text,
                source_sha256=source.sha256, evidence_id=source.evidence_id, required=False,
            ))
    return tuple(facts), tuple(gaps)


def _registered_category_facts(evidence, records, plan, language):
    from .manuscript_tables import ManuscriptTableProjectionError, build_manuscript_tables

    if plan is None:
        return ()
    source, context = _registered_context(evidence, records)
    if context is None:
        return ()
    try:
        tables = build_manuscript_tables(plan=plan, evidence_records=records, run_dir=evidence.root,
                                         context=context, language=language)
    except ManuscriptTableProjectionError:
        tables = ()  # The existing reader projection owns this error.
    return category_definition_facts(
        context=context, source=source, tables=tables, language=language,
        distribution_groups=displayed_stratification_variables(plan, context, records),
        display_labels=host_fact_display_labels(context, plan.display_labels, language=language),
    )[0]


def project_source_method_facts(
    scaffold: str,
    *,
    evidence: EvidenceStore,
    per_step_records: Sequence[Mapping[str, Any]],
    extra_facts: Sequence[SourceFact] = (),
) -> tuple[str, ValidationFinding | None]:
    """Place the run's source facts, then ``extra_facts``, in one ordered block."""

    facts = (
        *(fact for fact in evidence.manuscript_method_facts(per_step_records) if fact.required),
        *extra_facts,
    )
    scaffold, fields = place_manuscript_method_facts(scaffold, facts)
    if not fields:
        return scaffold, None
    sections = {fact.section for fact in facts if fact.source_field in fields}
    restored = " and ".join(
        text
        for section, text in (
            ("cohort", "registered landmark rules in Methods"),
            ("variables", "exact source definitions in Methods"),
            ("limitations", "exact source limitations in Limitations"),
        )
        if section in sections
    )
    return scaffold, ValidationFinding(
        validator="evidence_bound_writer",
        severity="info",
        message=f"Restored {restored}; no clinical or result authority was added.",
        detail={
            "reason_code": "writer_source_method_facts_placed",
            "source_fields": list(fields),
            "source_sha256": facts[0].source_sha256,
        },
    )


def audit_bound_source_method_facts(
    bound: str,
    *,
    evidence: EvidenceStore,
    per_step_records: Sequence[Mapping[str, Any]],
) -> ValidationFinding | None:
    # A method fact cites evidence and never carries a scientific claim, so no
    # claim labels apply.
    missing = missing_bound_method_facts(
        bound,
        tuple(fact for fact in evidence.manuscript_method_facts(per_step_records) if fact.required),
        lambda text: evidence.bind_manuscript(
            text, per_step_records=per_step_records, reader_labels=None,
        ),
    )
    if not missing:
        return None
    return ValidationFinding(
        validator="evidence_bound_writer",
        severity="error",
        message="Required source definitions did not survive manuscript provenance validation.",
        detail={
            "reason_code": "writer_source_method_facts_missing",
            "source_fields": list(missing),
        },
    )


def _bound_template(prose: str, record) -> str | None:
    # Numeric method lines have their own exact source binding. Free-text
    # metadata is eligible here only when it cannot introduce a number or markup.
    if record is None or not prose or re.search(r"[\d%{}\[\]<>\x60\\\n]", prose):
        return None
    return f"{prose.rstrip('.')} {{evidence:{record.evidence_id}}}."


_FLAG_MISSING_COMPONENT = re.compile(
    r"\b(?:missing|unavailable|unobserved)\b.{0,30}?\bcomponents?\b"
    r"|\bcomponents?\b.{0,25}?\b(?:missing|unavailable|unobserved)\b", re.I,
)
_FLAG_COMPONENT_RULE = re.compile(
    r"\b(?:null|unknown|not met|unclassified|excluded|imput\w+|zero|negative|unscored|omitted)\b", re.I,
)
_FLAG_BASELINE_RULE = re.compile(
    r"\bbaseline\b.{0,60}\b(?:set|assum\w+|defin\w+|assign\w+|measur\w+|obtain\w+|"
    r"calculat\w+|select\w+|came from|was taken|used|equal\w+|fixed|derived)\b", re.I,
)
_CLUSTERED_VARIANCE_SENTENCE = (
    "Clustering accounts for within-patient dependence in the uncertainty estimate "
    "and does not address confounding"
)


def _registered_flag_policy(variable):
    fields = [("missingness_semantics", variable.missingness_semantics)]
    definition = variable.clinical_definition
    if definition is not None:
        fields.extend((f"clinical_definition.ascertainment_limitations[{i}]", value)
                      for i, value in enumerate(definition.ascertainment_limitations))
    for field, value in fields:
        prose = " ".join(str(value or "").split())
        component = _FLAG_MISSING_COMPONENT.search(prose)
        baseline = _FLAG_BASELINE_RULE.search(prose)
        if (component and baseline and len(tuple(prose_sentences(prose))) == 1
                and _FLAG_COMPONENT_RULE.search(
                    prose, component.end(), baseline.start() if component.end() < baseline.start() else len(prose),
                )):
            yield field, prose


def _flag_policy_facts(context, source, plan):
    if context is None:
        return (), ()
    analysis_variables = {context.primary_exposure, context.target_outcome}
    if plan is not None:
        analysis_variables.update(name for step in plan.execution_steps for name in step.inputs)
    facts, open_items = [], []
    for index, variable in enumerate(context.variables):
        if variable.name not in analysis_variables or not is_derived_flag(variable):
            continue
        for field, prose in _registered_flag_policy(variable):
            if template := _bound_template(prose, source):
                facts.append(_RegisteredMethodLine(template, "timing", f"variables[{index}].{field}", source.sha256))
                break
        else:
            open_items.append(RepairFeedback(DERIVED_FLAG_HANDLING_UNREGISTERED, "Methods"))
    return tuple(facts), tuple(open_items)


def _clustered_variance_field(plan):
    if plan is None:
        return None
    for index, step in enumerate(plan.steps):
        if step.runtime_dependence_contract is not None:
            return f"steps[{index}].runtime_dependence_contract.dependence"
        distribution = step.exposure_outcome_distribution_spec
        if distribution is not None and distribution.dependence is not None:
            return f"steps[{index}].exposure_outcome_distribution_spec.dependence"
        for model_index, model in enumerate(step.model_requirements):
            if model.dependence is not None:
                return f"steps[{index}].model_requirements[{model_index}].dependence"
    return None


def project_registered_estimand_methods(scaffold, *, evidence):
    """Bind derived-flag handling and patient-clustered variance to run authority."""
    records = evidence.records()
    source, context = _registered_context(evidence, records)
    registered = _registered_plan(evidence, records, with_model=True)
    plan = registered[1] if registered else None
    facts, open_items = _flag_policy_facts(context, source, plan)
    if field := _clustered_variance_field(plan):
        record, _, prefix = registered[0]
        section = "limitations" if _limitations_span(scaffold) else "timing"
        template = _bound_template(_CLUSTERED_VARIANCE_SENTENCE, record)
        if not re.search(rf"(?m)^{re.escape(_CLUSTERED_VARIANCE_SENTENCE)}\.$", scaffold):
            facts = (*facts, _RegisteredMethodLine(template, section, prefix + field, record.sha256))
    return place_manuscript_method_facts(scaffold, facts)[0], open_items


def _source_names(context):
    if context is None:
        return frozenset(), None
    database = context.cohort.database
    identity = SourceIdentity.from_record(context.cohort.provenance.get("source_identity"))
    demo = registered_demo_source(context)
    names = {_database_key(database)}
    if demo:
        names.update((_database_key(demo.title), _database_key(demo.identifier)))
    version = identity.version if identity and identity.database == database else None
    return frozenset(names), version


def _cohort_coordinates(add, context_source, labels, method_facts):
    record, context = context_source
    if context is None:
        return
    for kind in ("inclusion", "exclusion"):
        criteria = getattr(context.cohort, f"{kind}_criteria")
        if criteria:
            add(kind, [frozenset(_words(item) for item in criteria)],
                f"The recorded {kind} criteria were {', '.join(criteria)}", record, field=f"cohort.{kind}_criteria")
    outcome = next((variable for variable in context.variables if variable.name == context.target_outcome), None)
    if outcome:
        values = {_words(value) for value in (outcome.name, outcome.description, labels.get(outcome.name)) if value}
        add("outcome", values, None, record, field="target_outcome")
    if context.endpoint:
        kind = context.endpoint.kind
        add("outcome_type", [kind], f"The recorded primary endpoint type was {_words(kind)}", record, field="endpoint.kind")
    window_facts = {fact.source_field: fact for fact in method_facts if not fact.required}
    for index, window in enumerate(context.time_windows):
        anchor = _words(window.anchor)
        span = (anchor, window.start_hours, window.end_hours)
        template = window_facts.get(f"time_windows[{index}]")
        location = {"template": template.scaffold, "subsection": template.section} if template else {}
        add("window_" + _words(window.name), [span], None, record, field=f"time_windows[{index}]", **location)
        if len(context.time_windows) == 1:
            add("window", [span], None, record, field=f"time_windows[{index}]", **location)
    anchor_field = "time_windows"
    if context.endpoint and context.endpoint.time_origin:
        anchor_field = "endpoint.time_origin"
        anchor = _words(context.endpoint.time_origin)
    elif len(anchors := {window.anchor for window in context.time_windows}) == 1:
        anchor = _words(next(iter(anchors)))
    else:
        anchor = None
    if anchor:
        add("time_zero", [(anchor, 0.0, 0.0)], f"The recorded time origin was {_reader_anchor(anchor)}", record, field=anchor_field)
    specs = getattr(context.user_preferences, "sensitivity_specs", ())
    if specs:
        strategies = tuple(dict.fromkeys(_words(spec.strategy) for spec in specs))
        add("sensitivity", [frozenset(strategies)],
            f"The registered plan specified the following sensitivity analyses: {', '.join(strategies)}",
            record, field="user_preferences.sensitivity_specs")
    landmarks = {spec.landmark_hours for spec in specs if spec.landmark_hours is not None}
    if len(landmarks) == 1:
        (hour,) = landmarks
        add("landmark", [("icu admission", hour, hour)], None, record, field="user_preferences.sensitivity_specs")


def _reader_anchor(anchor: str) -> str:
    return re.sub(r"\bicu\b", "ICU", anchor)


_UNSAFE_COVARIATE_LABEL_RE = re.compile(r"[\d%_{}\[\]<>`*#\n\r;.]")
_UNSAFE_ROSTER_LABEL = re.compile(r"[%_{}\[\]<>`*#\\|\n\r;.,]|\band\b", re.I)


def safe_covariate_label(
    name: str, *, context: Any = None, reader_display_labels: Mapping[str, str] | None = None,
) -> str | None:
    """Choose the registered reader name used by the host's adjustment sentence."""
    candidates = [str((reader_display_labels or {}).get(name) or "")]
    for variable in getattr(context, "variables", ()) or ():
        if getattr(variable, "name", None) == name:
            description = " ".join(str(getattr(variable, "description", None) or "").split())
            if description and len(description) <= 80 and not re.search(r"[.;\n]", description):
                candidates.append(re.sub(r"^patient\s+", "", description, flags=re.I))
            break
    candidates.append(name.replace("_", " "))
    for raw in candidates:
        label = " ".join(raw.split()).strip(" .;")
        if label and len(label) <= 80 and not (_UNSAFE_COVARIATE_LABEL_RE.search(label) or has_cjk(label)):
            if not _looks_qualitative_scientific_assertion(f"The adjustment set comprised {label}."):
                return label
    return None


def _working_plan_labels(
    evidence: EvidenceStore, records: Sequence[EvidenceRecord], approved: AnalysisPlan,
) -> Mapping[str, str]:
    """Use presentation names only from a verified copy of the same plan."""
    try:
        source = _registered_plan(evidence, records, include_approved=False)
        working = AnalysisPlan.model_validate(source[1]) if source else None
    except (EvidenceEnforcementError, ValueError):
        return {}
    if working is None or working.model_dump(exclude={"display_labels"}) != approved.model_dump(
        exclude={"display_labels"},
    ):
        return {}
    return working.display_labels


def _covariate_ids_by_alias(
    names: Sequence[str], context: ResearchContext | None, *label_sources: Mapping[str, str],
) -> dict[str, str]:
    # Include other context variables so shared labels cannot identify a
    # covariate unless the complete roster was rendered by a registered source.
    known_ids = set(names)
    if context is not None:
        known_ids.update(variable.name for variable in context.variables)
    owners: dict[str, set[str]] = defaultdict(set)
    for name in known_ids:
        owners[_words(name)].add(name)
        for labels in label_sources:
            if label := labels.get(name):
                owners[_words(label)].add(name)
    return {alias: next(iter(ids)) for alias, ids in owners.items() if len(ids) == 1}


def _covariate_coordinates(
    add: Callable[..., None],
    names: Sequence[str],
    record: EvidenceRecord,
    labels: Mapping[str, str],
    context: ResearchContext | None,
    plan_labels: Mapping[str, str],
    working_labels: Mapping[str, str],
    field: str,
    *,
    role: str = "adjustment",
    approved: bool = False,
) -> None:
    approved_names = [labels.get(name, name.replace("_", " ")) for name in names]
    preferred = {**plan_labels, **working_labels}
    display = paper_language_display_labels(context, preferred, include_unlabeled=True) if working_labels else labels
    reader_names = [display.get(name, name.replace("_", " ")) for name in names]
    host_labels = {
        name: label for name in names
        if (label := safe_covariate_label(name, context=context, reader_display_labels=preferred))
    }
    proven_rosters = [frozenset(_words(name) for name in roster) for roster in (names, approved_names)]
    for roster in (reader_names, host_labels.values()):
        # A display roster must name every registered member distinctly.
        projected = frozenset(_words(name) for name in roster)
        if len(projected) == len(names):
            proven_rosters.append(projected)
    context_labels = paper_language_display_labels(context, {}, include_unlabeled=True)
    ids_by_alias = _covariate_ids_by_alias(
        names, context, plan_labels, working_labels, labels, display, host_labels, context_labels,
    )
    if role == "prediction":
        statement = "The executed primary model used these predictors: " + ", ".join(approved_names)
    else:
        statement = ("The registered primary model adjusted for " + ", ".join(approved_names)
                     if names else "The registered primary model was unadjusted")
    host_template = None
    if approved:
        display_labels = host_fact_display_labels(context, preferred)
        host_template = _host_model_roster(names, display_labels, ids_by_alias, role, record.evidence_id)
    add("covariates", proven_rosters, statement, record, field=field,
        covariate_roster=CovariateRoster(frozenset(names), ids_by_alias, role), host_template=host_template)


def _host_model_roster(names, display_labels, ids_by_alias, role, evidence_id):
    resolved = [str(display_labels.get(name) or "").strip() for name in names]
    usable = all(
        label and len(label) <= 80 and ids_by_alias.get(_words(label)) == name
        and not (has_cjk(label) or _UNSAFE_ROSTER_LABEL.search(label) or prose_requires_numeric_provenance(label)
                 or _looks_qualitative_scientific_assertion(f"The model used {label}."))
        for name, label in zip(names, resolved)
    )
    if role == "prediction":
        prose = ("The executed primary model used these predictors: " + ", ".join(resolved)
                 if usable else "The primary model used the registered predictor roster")
    elif not names:
        prose = "The registered primary model was unadjusted"
    else:
        prose = ("The registered primary model adjusted for " + ", ".join(resolved)
                 if usable else "The primary model used the registered adjustment set")
    return f"{prose} {{evidence:{evidence_id}}}."


def _plan_coordinates(add, plan, record, labels, context, working_labels, prefix):
    if plan is None:
        return
    if family := canonical_analysis_family(plan.analysis_type):
        add("design", [family], f"The registered study design was {_words(family)}", record,
            field=prefix + "analysis_type")
    index, primary = next(((i, step) for i, step in enumerate(plan.steps)
                           if step.planned_analysis_role == "primary"), (None, None))
    requirements = [(i, item) for i, item in enumerate(primary.model_requirements)
                    if item.analysis_role == "primary"] if primary else []
    requirement_index, requirement = requirements[0] if len(requirements) == 1 else (None, None)
    requirement_path = f"{prefix}steps[{index}].model_requirements[{requirement_index}]"
    family_path = f"{prefix}steps[{index}].family_primary_result_requirement"
    family_requirement = primary.family_primary_result_requirement if primary else None
    model_name, model_field = "", prefix + "design_selection.selected.primary_method"
    if requirement:
        model_name, model_field = requirement.method_family, requirement_path + ".method_family"
    elif family_requirement:
        model_name, model_field = family_requirement.estimator, family_path + ".estimator"
    if not model_name and plan.design_selection:
        model_name = plan.design_selection.selected.primary_method
        model_field = prefix + "design_selection.selected.primary_method"
    if model := _model(model_name):
        add("model", [model], f"The registered plan specified {_MODELS[model]} for the primary model", record,
            field=model_field)
    if requirement and requirement.analysis_set == "complete_case":
        add("missing", ["complete case"], "The registered plan specified complete-case handling for the primary analysis",
            record, field=requirement_path + ".analysis_set")
    elif family_requirement and (strategy := family_requirement.missing_data_policy):
        add("missing", [_words(strategy)], f"The registered plan specified {_words(strategy)} handling",
            record, field=family_path + ".missing_data_policy")
    proposed = plan.adjustment_proposal
    if requirement:
        names, field = requirement.covariates, requirement_path + ".covariates"
    elif proposed:
        names, field = proposed.covariates, prefix + "adjustment_proposal.covariates"
    elif family_requirement:
        names, field = family_requirement.covariates, family_path + ".covariates"
    else:
        return
    if names is not None and canonical_analysis_family(plan.analysis_type) != "prediction_model":
        _covariate_coordinates(add, names, record, labels, context, plan.display_labels, working_labels, field,
                               approved=bool(prefix))


def registered_sentence_facts(evidence, per_step_records) -> RegisteredSentenceFacts:
    records = evidence.current_verified_records(per_step_records)
    context_source = _registered_context(evidence, records)
    context_record, context = context_source
    registered_plan, plan = _registered_plan(evidence, records, with_model=True) or (None, None)
    plan_record, _, prefix = registered_plan or (None, None, None)
    labels = paper_language_display_labels(context, plan.display_labels if plan else {}, include_unlabeled=True)
    names, version = _source_names(context)
    outcomes = frozenset(
        _words(value) for variable in (context.variables if context else ())
        for value in (variable.name, variable.description, labels.get(variable.name)) if value
    )
    def source_ref(record, field):
        if record is None:
            return None
        if record is context_record:
            kind = "research_context"
        elif record is plan_record:
            kind = "analysis_plan"
        else:
            kind = "execution_record" if record.produced_by_step else "registered_evidence"
        return RegisteredRecord(kind, record.evidence_id, field)

    facts = RegisteredSentenceFacts(
        {}, names, version, bool(context or plan), outcomes,
        source_ref(context_record, "cohort.database"), source_ref(context_record, "cohort.provenance.source_identity.version"),
        verified_evidence_ids=frozenset(record.evidence_id for record in records),
    )

    def add(kind, values, prose, record, *, template=None, subsection=None, covariate_roster=None, field="",
            host_template=None):
        facts.coordinates[kind] = RecordedCoordinate(
            frozenset(values), template or _bound_template(prose or "", record), subsection, covariate_roster,
            source_ref(record, field), host_template,
        )

    method_facts = evidence.manuscript_method_facts(per_step_records)
    _cohort_coordinates(add, context_source, labels, method_facts)
    working_labels = _working_plan_labels(evidence, records, plan) if plan and prefix else {}
    _plan_coordinates(add, plan, plan_record, labels, context, working_labels, prefix or "")
    _prediction_coordinates(add, registered_plan, context_source, evidence, per_step_records, plan, labels, working_labels)
    _executed_coordinates(add, method_facts, records, facts, plan)
    return facts


def _prediction_coordinates(add, plan_source, context_source, evidence, per_step_records, plan, labels, working_labels):
    from .prediction_manuscript_methods import prediction_cohort_methods
    from .prediction_report_facts import _primary_output

    rules, landmark = prediction_cohort_methods(plan_source, context_source)
    if rules and landmark is not None and landmark > 0:
        rule = rules[0]
        source = next(record for record in (plan_source[0], context_source[0])
                      if record is not None and record.evidence_id == rule.evidence_id)
        for kind in ("landmark", "time_zero"):
            add(kind, [("icu admission", landmark, landmark)], None, source,
                template=rule.scaffold, subsection="cohort", field=rule.field)
    if not plan or canonical_analysis_family(plan.analysis_type) != "prediction_model":
        return
    output = _primary_output(evidence, per_step_records, plan)
    if output is None:
        return
    names = output.summary.get("predictor_roster")
    if isinstance(names, list) and names and all(isinstance(name, str) and name.strip() for name in names):
        _covariate_coordinates(add, names, output.summary_record, labels, context_source[1], plan.display_labels,
                               working_labels, "predictor_roster", role="prediction", approved=bool(plan_source[2]))


def _executed_coordinates(add, method_facts, records, facts, plan):
    all_sources = {record.evidence_id: record for record in records}
    landmarks = [fact for fact in method_facts if fact.source_field.endswith(".landmark_hours")
                 and len(fact.typed_values) == 1 and fact.section == "cohort"]
    landmarks = [fact for fact in landmarks if fact.required] or landmarks
    if len(landmarks) == 1:
        (fact,) = landmarks
        (hour,) = fact.typed_values
        add("landmark", [("icu admission", hour, hour)], None, all_sources.get(fact.evidence_id),
            template=fact.scaffold, subsection="cohort", field=fact.source_field)
    for fact in method_facts:
        if fact.text.startswith("Recorded source definition for the primary outcome:"):
            old = facts.coordinates.get("outcome")
            add("outcome", old.values if old else (), None, all_sources.get(fact.evidence_id),
                template=fact.scaffold, subsection="variables", field=fact.source_field)
    primary_steps = {step.step_id for step in plan.steps if step.planned_analysis_role == "primary"} if plan else set()
    source_by_id = {record.evidence_id: record for record in records if record.produced_by_step in primary_steps}
    for fact in method_facts:
        source = source_by_id.get(fact.evidence_id)
        if source is not None:
            _apply_primary_execution_coordinates(add, fact, source)


def _apply_primary_execution_coordinates(add, fact, source):
    design = fact.executed_design
    if isinstance(design, DataPreparationDesign) and design.preparation.missing_data:
        strategy = _words(design.preparation.missing_data.strategy)
        add("missing", [strategy], f"The executed primary analysis used {strategy} handling", source, field=fact.source_field)
    if isinstance(design, (LandmarkSurvivalDesign, LandmarkContinuousSurvivalDesign)):
        anchor = _words(design.time_origin)
        landmark = design.landmark_hours
        add("landmark", [(anchor, landmark, landmark)], None, source,
            template=fact.scaffold, subsection=fact.section, field=fact.source_field)
        add("time_zero", [(anchor, landmark, landmark)], None, source,
            template=fact.scaffold, subsection=fact.section, field=fact.source_field)
        add("model", [SURVIVAL_COX_ESTIMATOR], "The executed primary model was a Cox proportional hazards model",
            source, field=fact.source_field)
    if isinstance(design, TargetTrialDesign):
        hour = float(design.time_zero_hours)
        add("time_zero", [("icu admission", hour, hour)], None, source,
            template=fact.scaffold, subsection=fact.section, field=fact.source_field)
