"""Synthetic Writer, Critic, and deterministic draft-delivery regressions."""

import json
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from easyicu import official_demo_sources
from easyicu.research_agent.agents.roles import CriticAgent
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError, EvidenceEnforcementMode, EvidenceStore,
)
from easyicu.research_agent.authority.evidence_snapshot import EVIDENCE_AUTHORITY_HEAD_FILENAME
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.completion import apply_host_delivery_completion, completion_outcomes
from easyicu.research_agent.reporting.manuscript_audit_repair import REPAIRABLE_MANUSCRIPT_CODES, run_manuscript_audit_repair
from easyicu.research_agent.reporting.manuscript_draft_delivery import readiness_editorial_draft_state
from easyicu.research_agent.reporting.manuscript_finding_classes import FINDING_CLASS_BY_CODE
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_sections import quality_repair_section_errors
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CohortDescriptor, ConceptDescriptor, CritiqueReport, ResearchContext


METHOD = 'Missingness was assessed using the prespecified review workflow.'
SECOND_METHOD = 'Measurement missingness was audited before fitting the model.'
LIMITATION = 'The study may have limited generalizability beyond the source setting.'
METHOD_ONLY_CRITIC = (
    'Missing data and measurement availability were audited per variable and pattern; '
    'the primary association used full model terms with no silent imputation.'
)
BODY = '''# Synthetic study

**Keywords:** observation, monitoring

## Abstract

**Background:** Prior work motivates observation.

**Methods:** The study followed the registered procedure.

**Results:** This study describes baseline characteristics.

**Conclusions:** Independent validation is required.

## Introduction

Prior work described the relevance of monitoring to clinical observation [@synthetic_reference].

## Methods

### Study design and cohort

The protocol described eligible admissions following prior work [@synthetic_reference].

### Variables

Monitoring was described in the protocol. {{evidence:observation}}

### Statistical analysis

{methods}

### Software and reproducibility

The study used the registered software workflow.

## Results

### Cohort characteristics

The prespecified analysis was performed.

### Primary association

The prespecified analysis was performed.

### Secondary analyses

{secondary}

## Discussion

Prior work described comparable settings for monitoring and clinical observation [@synthetic_reference].

## Limitations

{limitations}

## Conclusion

Context for the analysis is described here.
'''


class EditorialCritic:
    def review_manuscript(self, *, scaffold, available_evidence_ids):
        report = CriticAgent().review_manuscript(
            scaffold=scaffold, available_evidence_ids=available_evidence_ids,
        )
        return report.model_copy(update={'status': 'blocked'}) if report.unsupported_claims else report


class UnavailableCritic:
    def review_manuscript(self, **kwargs):
        raise RuntimeError('Synthetic review unavailable')


class MethodCritic:
    def review_manuscript(self, *, scaffold, available_evidence_ids):
        return CritiqueReport(
            reviewer='CriticAgent', status='blocked',
            unsupported_claims=[METHOD_ONLY_CRITIC],
            concerns=['Some result-like sentences were filtered or remain unsupported.'],
        )


def _run(tmp_path, *, methods='The protocol described monitoring.', secondary='The prespecified analysis was performed.',
         limitations='The observation was confined to the source setting.', labels=None, critic=None,
         context=None, change_after_binding=None, tamper=None, section_audit_text=lambda text: text):
    plan = AnalysisPlan(research_question='How was the synthetic observation described?', steps=[
        AnalysisStep(step_id='observe', intent='Describe the synthetic observation.', planned_analysis_role='primary', expected_outputs=['table:observation']),
        AnalysisStep(step_id='describe', intent='Describe the secondary observation.', planned_analysis_role='secondary', expected_outputs=['table:secondary']),
    ], display_labels=labels or {})
    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=EvidenceEnforcementMode.STRICT,
        _enable_latex=True, _enable_pdf_render=True, _latex_draft_watermark=False,
        _latex_venue_template='article', _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    evidence = EvidenceStore(tmp_path, enforcement_mode='strict')
    observation = evidence.register_json(
        kind='statistic', description='Synthetic logistic model',
        payload={'estimand': 'odds_ratio'}, filename='observation.json', evidence_id='observation',
    )
    findings = []
    literature = LiteratureBundle(
        research_question=plan.research_question,
        citations=[CitationRecord(
            key='synthetic_reference', title='Synthetic study methods', authors=['Synthetic, A.'],
            year='2025', venue='Synthetic Methods', doi='10.1000/synthetic',
        )],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key='synthetic_reference', source='synthetic_search', disposition='include',
            evidence_role='related_context', rationale='Synthetic reference for draft rendering.',
        )],
    )
    scaffold = BODY.format(methods=methods, secondary=secondary, limitations=limitations)

    def draft(repair):
        return write_phase._DraftStageResult((), ('observation',), None, 'Synthetic Writer unavailable' if repair else None, scaffold)

    def bind(candidate):
        return write_phase._bind_and_review_manuscript(
            pipeline, critic=critic or EditorialCritic(), evidence=evidence, findings=findings, literature=literature,
            per_step_records=[], current_evidence_names=candidate.current_evidence_names, scaffold=candidate.scaffold,
            writer_error_message=candidate.writer_error_message, writer_probe_mode=False, writer_probe_failed_steps=(),
            run_dir=tmp_path, reader_display_labels=plan.display_labels, manuscript_language='en', plan=plan, context=context,
        )

    draft, binding = run_manuscript_audit_repair(
        draft=draft, bind=bind, section_errors=lambda _, bound: quality_repair_section_errors(
            section_audit_text(bound.bound), analysis_plan=plan, require_section_completeness=True,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
        ), findings=findings, run_dir=tmp_path, evidence=evidence, context=context,
    )
    if tamper == 'artifact':
        (tmp_path / observation.relative_path).write_text('{}\n', encoding='utf-8')
    if tamper == 'ledger':
        (tmp_path / EVIDENCE_AUTHORITY_HEAD_FILENAME).write_text('{}\n', encoding='utf-8')
    if change_after_binding:
        binding = replace(binding, bound=change_after_binding(binding.bound))
        binding.bound_path.write_text(binding.bound, encoding='utf-8')
    delivery, stop = write_phase._prepare_manuscript_delivery(
        pipeline, binding=binding, draft=draft, context=context, plan=plan, evidence=evidence,
        run_dir=tmp_path, findings=findings, literature=literature, per_step_records=[], language='en',
    )
    if not stop and delivery.manuscript_critique.status != 'blocked':
        write_phase._publish_and_audit_manuscript(
            pipeline, bound=delivery.bound, bound_path=delivery.bound_path, context=context, plan=plan,
            current_verified_evidence_records=(), evidence=evidence, findings=findings, literature=literature,
            manuscript_authors=None, manuscript_title='Synthetic study', per_step_records=[],
            repro_envelope=None, run_dir=tmp_path, run_id=tmp_path.name, emit_progress=lambda *a, **kw: None,
        )
    return delivery, findings


@pytest.mark.parametrize(('options', 'code', 'removed'), [
    ({'methods': f'{METHOD} {SECOND_METHOD}'}, 'MANUSCRIPT_UNSUPPORTED_NONNUMERIC_PROSE_REMOVED', METHOD),
    ({'limitations': LIMITATION}, 'MANUSCRIPT_UNSUPPORTED_NONNUMERIC_PROSE_REMOVED', LIMITATION),
    ({'secondary': ''}, 'MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY', None),
    ({'methods': 'The protocol described synthetic_marker.', 'labels': {'synthetic_marker': 'monitoring signal'}},
     'MANUSCRIPT_REGISTERED_LABEL_REPLACED', 'synthetic_marker'),
    ({'limitations': 'The design leaves uncertainty about applicability'},
     'MANUSCRIPT_SECTION_TRUNCATED', None),
    ({'critic': UnavailableCritic()}, 'MANUSCRIPT_CRITIC_REVIEW_UNAVAILABLE', None),
], ids=['methods', 'limitation', 'subsection', 'registered-label', 'style', 'failsafe'])
def test_editorial_delivery(tmp_path, options, code, removed):
    binding, findings = _run(tmp_path, **options)
    axes = dict(execution_complete=True, analysis_validated=True, manuscript_ready=False, numeric_verified=True)
    axes.update(readiness_editorial_draft_state(
        run_dir=tmp_path, manuscript_text=binding.bound, active_findings=findings,
        plan_truncated=False, manuscript_generated=True, missing_evidence_count=0, stop_after_analysis=False,
        writer_probe_mode=False, force_diagnostic_only=False, **axes,
    ))
    apply_host_delivery_completion(axes, plan=None, run_dir=tmp_path)
    outcome = completion_outcomes(axes)['manuscript_outcome']
    assert outcome['status'] == 'draft_with_open_items'
    assert code in outcome['reason_codes']
    assert FINDING_CLASS_BY_CODE[code] == 'editorial'
    if removed:
        assert removed not in binding.bound
    if options.get('methods', '').startswith(METHOD):
        assert SECOND_METHOD not in binding.bound
        assert [item['code'] for item in axes['manuscript_open_editorial_items']].count(code) == 2
    assert (tmp_path / 'manuscript_scaffold.bib').is_file()
    assert (tmp_path / 'manuscript_audit_appendix.md').is_file()
    pdf = tmp_path / 'manuscript_scaffold.pdf'
    assert pdf.read_bytes().startswith(b'%PDF')
    if shutil.which('pdftotext'):
        extracted = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-'], text=True)
        assert 'NOT FOR SUBMISSION' in extracted
        assert 'Items for the researcher to complete' in extracted


@pytest.mark.parametrize(('options', 'code'), [
    ({'methods': 'Missingness was assessed in 73 patients.'}, 'MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE'),
    ({'methods': 'Predictor performance was robust.'}, 'MANUSCRIPT_UNSUPPORTED_RESULT_CLAIM'),
    ({'methods': 'The protocol described monitoring. [evidence missing: absent]'}, 'MANUSCRIPT_UNVERIFIED_EVIDENCE'),
    ({'critic': UnavailableCritic(), 'tamper': 'artifact'}, 'MANUSCRIPT_UNVERIFIED_EVIDENCE'),
    ({'critic': UnavailableCritic(), 'tamper': 'ledger'}, 'MANUSCRIPT_UNVERIFIED_EVIDENCE'),
    ({'methods': 'The protocol described private_runtime_state.'}, 'MANUSCRIPT_UNREGISTERED_READER_CODE'),
    ({'critic': UnavailableCritic(), 'change_after_binding': lambda text: text.replace(
        '[observation]', 'This exposure caused the adverse outcome [observation]',
    )}, 'MANUSCRIPT_CAUSAL_ASSOCIATIONAL_CLAIM'),
], ids=['numeric', 'unsupported-result', 'unverified-evidence', 'tampered-artifact', 'tampered-ledger',
        'unknown-internal-code', 'causal-claim'])
def test_integrity_stop(tmp_path, options, code):
    with pytest.raises(EvidenceEnforcementError) as stop:
        _run(tmp_path, **options)
    assert code in stop.value.detail.get('reason_codes', ())
    assert FINDING_CLASS_BY_CODE[code] == 'integrity'
    assert stop.value.detail['forward_action']
    assert not (tmp_path / 'manuscript_scaffold.pdf').exists()
    assert not (tmp_path / 'manuscript_scaffold.bib').exists()


def test_unregistered_reader_code_stops(tmp_path):
    context = ResearchContext(
        research_question='How was the observation described?',
        cohort=CohortDescriptor(cohort_name='Synthetic', database='fixture', n_stays=120),
        variables=[ConceptDescriptor(name='unlabelled_signal', dtype='float64')],
    )
    with pytest.raises(EvidenceEnforcementError) as stop:
        _run(tmp_path, methods='The protocol describes unlabelled_signal.', context=context)
    assert 'MANUSCRIPT_UNREGISTERED_READER_CODE' in stop.value.detail.get('reason_codes', ())
    assert stop.value.detail['forward_action']
    assert not (tmp_path / 'manuscript_scaffold.pdf').exists()


def test_deterministic_registered_result_conflict_stops(tmp_path, monkeypatch):
    persist = write_phase._persist_manuscript_quality_artifacts

    def audit(**kwargs):
        conflict = audit_manuscript_quality(
            '## Methods\n\nThe adjustment set comprised age.\n\n'
            '## Results\n\nAfter adjustment for body mass, the association was evaluated.\n'
        )
        return (*persist(**kwargs), *(item for item in conflict.findings
                                      if item.code == 'MANUSCRIPT_ADJUSTMENT_SET_CONFLICT'))

    monkeypatch.setattr(write_phase, '_persist_manuscript_quality_artifacts', audit)
    with pytest.raises(EvidenceEnforcementError) as stop:
        _run(tmp_path)
    assert 'MANUSCRIPT_ADJUSTMENT_SET_CONFLICT' in stop.value.detail.get('reason_codes', ())
    assert stop.value.detail['forward_action']
    assert not (tmp_path / 'manuscript_scaffold.pdf').exists()


def test_registered_demo_source_survives_editorial_critique(tmp_path, monkeypatch):
    release = SimpleNamespace(
        id='example_registry_demo', title='Example Registry Demo', version='3.2',
        database='fixture', landing_page='https://example.invalid/registry', archive_sha256='a' * 64,
    )
    monkeypatch.setattr(official_demo_sources, 'SOURCE_BY_ID', {release.id: release})
    context = ResearchContext(
        research_question='How was the synthetic observation described?', variables=[],
        cohort=CohortDescriptor(
            cohort_name='Synthetic', database=release.database, n_stays=120,
            provenance={'source_identity': {
                'database': release.database, 'registration_id': 'registration',
                'source_id': release.id, 'version': release.version, 'archive_sha256': release.archive_sha256,
            }},
        ),
    )
    # Match the production section repair input. The base has no public metadata projection.
    mask = getattr(write_phase, 'mask_registered_demo_identifier', lambda text, _: text)
    binding, _ = _run(
        tmp_path, methods=METHOD_ONLY_CRITIC, critic=MethodCritic(), context=context,
        section_audit_text=lambda text: mask(text, context),
    )
    receipt = json.loads((tmp_path / 'manuscript_audit_repair.json').read_text(encoding='utf-8'))
    assert receipt['status'] == 'delivered_with_open_items'
    assert METHOD_ONLY_CRITIC not in binding.bound
    assert 'official demo release' in binding.bound
    assert not binding.manuscript_critique.unsupported_claims
    assert (tmp_path / 'manuscript_scaffold.pdf').is_file()
    assert (tmp_path / 'manuscript_scaffold.bib').is_file()


def test_open_items_cannot_substitute_for_missing_pdf(tmp_path):
    (tmp_path / 'manuscript_scaffold.bib').write_text('% Synthetic bibliography\n', encoding='utf-8')
    gates = dict(
        execution_complete=True, analysis_validated=True, manuscript_ready=False,
        numeric_verified=True, manuscript_draft_with_open_items=True,
    )
    apply_host_delivery_completion(gates, plan=None, run_dir=tmp_path)
    outcome = completion_outcomes(gates)['manuscript_outcome']
    assert outcome['status'] == 'not_passed'
    assert outcome['reason_code'] == 'research_pipeline_manuscript_pdf_delivery_unverified'
