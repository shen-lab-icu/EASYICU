"""Adapt an allowlisted replay snapshot to the current manuscript write phase."""

from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputAuthorityError
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
)
from easyicu.research_agent.authority.manuscript_method_facts import MethodFactAuthorityError
from easyicu.research_agent.authority.runtime_artifacts import verified_run_evidence_path
from easyicu.research_agent.contracts.exposure_group_rules import (
    EXPOSURE_GROUP_CONTRASTS_KEY,
    EXPOSURE_GROUP_LABELS_KEY,
    read_grouping_rules,
    read_planned_group_columns,
)
from easyicu.research_agent.orchestration.exposure_group_labels import exposure_group_label_rows
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.descriptive_report_facts import DescriptiveReportFactError
from easyicu.research_agent.reporting.manuscript_audit_repair import sentence_spans
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    METHOD_RECORD_CONTRADICTION,
    canonical_section_label,
    classify_registered_sentence,
    sentence_coordinates,
)
from easyicu.research_agent.reporting.manuscript_method_facts import project_source_method_facts, registered_sentence_facts
from easyicu.research_agent.reporting.prediction_manuscript_methods import prediction_cohort_methods
from easyicu.research_agent.reporting.registered_plan_sources import _registered_context, _registered_plan
from easyicu.research_agent.research_context.builder import _exposure_group_projections
from easyicu.research_agent.schema import AnalysisPlan

GROUP_LABELS_FIELD = f"cohort.provenance.{EXPOSURE_GROUP_LABELS_KEY}"
LLM_REQUIRED = "replay_llm_call_required"
LEGACY_INCOMPATIBLE = "legacy_evidence_incompatible"


def _plan_method_fields(plan_source):
    if plan_source is None:
        return {}
    _, payload, prefix = plan_source
    plan = AnalysisPlan.model_validate(payload)
    fields = {"design": "analysis_type"}
    primary = next(((index, step) for index, step in enumerate(plan.steps)
                    if step.planned_analysis_role == "primary"), None)
    if plan.design_selection:
        fields["model"] = "design_selection.selected.primary_method"
    if plan.adjustment_proposal:
        fields["covariates"] = "adjustment_proposal.covariates"
    if primary is not None:
        index, step = primary
        requirements = [i for i, req in enumerate(step.model_requirements) if req.analysis_role == "primary"]
        if len(requirements) == 1:
            requirement = f"steps[{index}].model_requirements[{requirements[0]}]"
            fields.update(model=f"{requirement}.method_family", missing=f"{requirement}.analysis_set",
                          covariates=f"{requirement}.covariates")
        elif step.family_primary_result_requirement:
            requirement = f"steps[{index}].family_primary_result_requirement"
            fields.update(model=f"{requirement}.estimator", missing=f"{requirement}.missing_data_policy")
            fields.setdefault("covariates", f"{requirement}.covariates")
    return {key: prefix + field for key, field in fields.items()}


def _method_source_fields(kind, template, method_facts, plan_source, context_source, prediction_rules):
    if not template:
        return []
    fields = {fact.source_field for fact in method_facts if fact.scaffold == template}
    fields.update(rule.field for rule in prediction_rules if rule.scaffold == template)
    if fields:
        return sorted(fields)
    if plan_source and f"{{evidence:{plan_source[0].evidence_id}}}" in template:
        field = _plan_method_fields(plan_source).get(kind)
        return [field] if field else []
    context_record, context = context_source
    if context_record and f"{{evidence:{context_record.evidence_id}}}" in template:
        if kind == "sensitivity":
            return [f"user_preferences.sensitivity_specs[{i}].strategy"
                    for i, _ in enumerate(context.user_preferences.sensitivity_specs)]
        if kind == "time_zero":
            if context.endpoint and context.endpoint.time_origin:
                return ["endpoint.time_origin"]
            return [f"time_windows[{i}].anchor" for i, _ in enumerate(context.time_windows)]
    if kind == "covariates" and template.startswith("The executed primary model used these predictors:"):
        return ["predictor_roster"]
    return sorted({fact.source_field for fact in method_facts
                   if fact.executed_design is not None and f"{{evidence:{fact.evidence_id}}}" in template})


def _explain_method_contradictions(text, evidence, steps):
    facts = registered_sentence_facts(evidence, steps)
    method_facts = evidence.manuscript_method_facts(steps)
    verified = evidence.current_verified_records(steps)
    plan_source, context_source = _registered_plan(evidence, verified), _registered_context(evidence, verified)
    prediction_rules, _ = prediction_cohort_methods(plan_source, context_source)
    explanations = []
    for span in sentence_spans(text, inline_sections=True):
        raw = text[span.start:span.end]
        decision = classify_registered_sentence(raw, span.section, facts)
        if decision is None or decision.code != METHOD_RECORD_CONTRADICTION:
            continue
        coordinate = next(item for item in sentence_coordinates(raw, span.section) if facts.matches(item) is False)
        explanations.append({
            "section": canonical_section_label(span.section), "kind": coordinate.kind,
            "source_fields": _method_source_fields(
                coordinate.kind, facts.coordinates[coordinate.kind].template, method_facts,
                plan_source, context_source, prediction_rules,
            ),
            "sentence": raw.strip()[:400],
        })
    return explanations


def _compiled_columns(evidence, plan):
    record = evidence.get("exposure_groupings")
    if record is None:
        return []
    path = verified_run_evidence_path(evidence.root, record)
    if (
        path is None or record.kind != "log" or record.producer != "exposure_grouping_phase"
        or record.produced_by_step is not None or record.generation_mode not in {"llm", "system"}
    ):
        raise EvidenceEnforcementError("Registered grouping authority is unavailable.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record.sha256:
        raise EvidenceEnforcementError("Registered grouping authority failed digest verification.")
    payload = json.loads(raw)
    rows = exposure_group_label_rows(payload, record_sha256=record.sha256, plan=plan)
    compiled = {
        item["variable"]: item for item in (payload.get("compiled") or {}).get("groupings", ())
        if item["disposition"] == "applied"
    }
    return [
        {
            "variable": row["variable"], "concept": row["concept"],
            "transform": read_grouping_rules(compiled[row["variable"]]["derivation"]).transform_id,
            "compared": compiled[row["variable"]]["compared"],
            "parameters": compiled[row["variable"]]["derivation"],
            "labels": [{key: level[key] for key in ("code", "group", "label")} for level in row["levels"]]
            if row["status"] == "labelled" else None,
        }
        for row in rows
    ]


def backfill_group_labels(evidence, steps, context):
    """Project only group declarations from the digest-verified replay snapshot."""
    if context is None or EXPOSURE_GROUP_LABELS_KEY in context.cohort.provenance:
        return context, None
    records = evidence.current_verified_records(steps)
    _, registered = _registered_context(evidence, records)
    if registered is None:
        return context, None
    if context != registered:
        raise EvidenceEnforcementError("The saved context disagrees with its registered copy.")
    provenance = registered.cohort.provenance
    planned = provenance.get("exposure_groups")
    planned = [item.record() for item in read_planned_group_columns(planned)] if planned else []
    selected_plan = _registered_plan(evidence, records)
    compiled = _compiled_columns(evidence, selected_plan[1] if selected_plan else None)
    projected = {}
    required = {
        item["variable"] for item in (
            *(provenance.get(EXPOSURE_GROUP_CONTRASTS_KEY) or ()), *planned, *compiled,
        )
    }
    expected = {
        item["variable"]: item for item in provenance.get(EXPOSURE_GROUP_CONTRASTS_KEY, ())
    }
    for declarations in (planned, compiled):
        projection = _exposure_group_projections(None, {"exposure_groups": declarations})
        for contrast in projection.get(EXPOSURE_GROUP_CONTRASTS_KEY, ()):
            previous = expected.setdefault(contrast["variable"], contrast)
            if any(previous[key] != contrast[key] for key in previous.keys() & contrast.keys()):
                raise EvidenceEnforcementError("Registered grouping contrasts disagree.")
            expected[contrast["variable"]] = {**previous, **contrast}
        for row in projection.get(EXPOSURE_GROUP_LABELS_KEY, ()):
            if projected.setdefault(row["variable"], row) != row:
                raise EvidenceEnforcementError("Registered grouping declarations disagree.")
    if not required:
        return context, None
    if required - projected.keys():
        return context, LEGACY_INCOMPATIBLE
    cohort = context.cohort.model_copy(update={
        "provenance": {**context.cohort.provenance, EXPOSURE_GROUP_LABELS_KEY: list(projected.values())},
    })
    return context.model_copy(update={"cohort": cohort}), GROUP_LABELS_FIELD


class ReplayLLMUnavailable(RuntimeError):
    """The live caller must handle a model refusal without any model access."""


class OfflineRoles:
    def __init__(self):
        self.requested = set()

    def unavailable(self, role):
        self.requested.add(role)
        raise ReplayLLMUnavailable(LLM_REQUIRED)

    def review_manuscript(self, **kwargs):
        self.unavailable("critic")

    def repair_draft(self, initial):
        try:
            self.unavailable("writer_repair")
        except ReplayLLMUnavailable:
            # _draft_manuscript returns this failure state on a section-call error.
            return replace(initial, writer_error_message="WriterAgent failed before producing a manuscript scaffold.")


def run_host_repair(root, scaffold, *, evidence, steps, plan, context, literature, language, roles, explanation=None):
    """Supply the archived writer output at the draft callback in the live owner."""
    records = evidence.current_verified_records(steps)
    pipeline = SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT)
    findings = []
    scaffold, finding = project_source_method_facts(scaffold, evidence=evidence, per_step_records=steps)
    if finding is not None:
        findings.append(finding)
    scaffold = write_phase._place_host_claims_and_restore_structure(
        pipeline, scaffold, evidence=evidence, per_step_records=steps, plan=plan,
        findings=findings, defer_validation=True,
    )
    draft = write_phase._DraftStageResult(
        current_verified_evidence_records=records,
        current_evidence_names=evidence.current_resolvable_names(steps),
        manuscript_packet=None, writer_error_message=None, scaffold=scaffold,
        reader_tables=write_phase.declared_table_callouts(
            plan=plan, evidence_records=records, run_dir=root, context=context, language=language,
        ),
        reader_figures=write_phase.declared_figure_callouts(
            evidence_records=records, run_dir=root, analysis_plan=plan, context=context, language=language,
        ),
    )

    def saved_writer_output(*args, section_repair, **kwargs):
        return draft if section_repair is None else roles.repair_draft(draft)

    adjudicate = write_phase.adjudicate_registered_sentences

    def explain_adjudication(text, **kwargs):
        try:
            return adjudicate(text, **kwargs)
        except EvidenceEnforcementError as exc:
            if METHOD_RECORD_CONTRADICTION in exc.detail.get("reason_codes", ()):
                explanation["method_record_contradictions"] = _explain_method_contradictions(text, evidence, steps)
            raise

    try:
        with (
            patch.object(write_phase, "_draft_manuscript", saved_writer_output),
            patch.object(write_phase, "adjudicate_registered_sentences",
                         explain_adjudication if explanation is not None else adjudicate),
        ):
            _, binding = write_phase._draft_bind_and_repair_manuscript(
                pipeline, context=context, agent_context=None, evidence=evidence,
                findings=findings, literature=literature, per_step_records=steps,
                plan_result=SimpleNamespace(resume_state=None), execute_result=SimpleNamespace(plan=plan),
                critic=roles, role_resolver=roles.unavailable, prompt_version="offline_replay",
                runtime_state=None, run_dir=root, run_id=root.name, run_language=language,
                writer_probe_mode=False, writer_probe_failed_steps=(), emit_progress=lambda *args, **kwargs: None,
            )
    except (DescriptiveReportFactError, MethodFactAuthorityError, RegisteredOutputAuthorityError) as exc:
        raise EvidenceEnforcementError(
            "Registered primary result authority is unavailable.",
            detail={"code": "replay_primary_result_authority_unavailable"},
        ) from exc
    return binding
