"""Protected cohort replay contracts using generated fixtures only."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore


@pytest.fixture
def archive(tmp_path):
    run = tmp_path / 'archive'
    run.mkdir()
    store = EvidenceStore(run, enforcement_mode='strict')
    step = 'synthetic'
    records = []
    for name in ('analysis_cohort.parquet', 'cohort_measurements.csv'):
        path = run / name
        if path.suffix == '.parquet':
            pq.write_table(pa.table({'widget': range(20), 'synthetic_key': range(20)}), path)
        else:
            path.write_text('synthetic_key,widget\n0,5\n', encoding='utf-8')
        records.append(store.register_file(
            kind='table', description='Synthetic protected cohort', source_path=path,
            evidence_id=path.stem, produced_by_step=step, script_evidence_id='synthetic_script',
        ))
    steps = [{'step_id': step, 'status': 'ok', 'evidence_ids': [r.evidence_id for r in records]}]
    (run / 'manifest.json').write_text(json.dumps({'per_step_records': steps}), encoding='utf-8')
    return run, records


def test_proof_builder_decodes_no_rows(archive, tmp_path, monkeypatch):
    from tools.build_replay_cohort_proofs import build_proofs

    def forbid(*args, **kwargs):
        pytest.fail('the protected proof builder invoked a row reader')

    monkeypatch.setattr(pq, 'read_table', forbid)
    for name in dir(pq.ParquetFile):
        if name.startswith('read') or name in {'iter_batches', 'scan_contents'}:
            monkeypatch.setattr(pq.ParquetFile, name, forbid)
    monkeypatch.setattr(csv, 'reader', forbid)
    for name in dir(pd):
        if name.startswith('read_'):
            monkeypatch.setattr(pd, name, forbid)
    monkeypatch.setitem(sys.modules, 'duckdb', SimpleNamespace(connect=forbid, read_parquet=forbid, read_csv=forbid, sql=forbid))
    run, records = archive
    snapshot = tmp_path / 'proofs'
    build_proofs(run, snapshot)

    for record, expected_counts in zip(records, ({'rows': 20, 'columns': 2}, 'unavailable'), strict=True):
        relative = Path(record.relative_path)
        immutable_file = run / relative
        proof_file = snapshot / relative
        assert not proof_file.exists()
        assert proof_file.with_suffix(relative.suffix + '.sha256').read_text() == (
            f'{record.sha256} {immutable_file.stat().st_size}\n'
        )
        footer = json.loads(proof_file.with_suffix(relative.suffix + '.footer.json').read_bytes())
        if expected_counts == 'unavailable':
            assert footer == 'unavailable'
        else:
            assert {key: footer[key] for key in expected_counts} == expected_counts


def test_envelope_requires_proof_digest_and_size(archive, tmp_path):
    from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
    from tools.build_replay_cohort_proofs import build_proofs
    from tools.replay_cohort_authority import CohortProofError, protected_cohort_authority
    from tools.replay_manuscript_gates import _snapshot

    run, (record, _) = archive
    root = tmp_path / 'snapshot'
    evidence = _snapshot(run, root)
    proofs = tmp_path / 'proofs'
    artifact_name = 'analysis_cohort.parquet'
    artifact = SimpleNamespace(relative_path=artifact_name, sha256=record.sha256, kind='table',
                               byte_size=(run / record.relative_path).stat().st_size, product_id='table:cohort')
    envelope = SimpleNamespace(step_id='synthetic', artifacts=[artifact])

    def bind():
        with protected_cohort_authority(root, proofs):
            return RegisteredOutputEnvelopeConsumer._writer_artifact_bindings(
                record={'evidence_ids': [record.evidence_id], 'script_evidence_id': 'synthetic_script'},
                envelope=envelope, evidence_store=evidence,
            )

    with pytest.raises(CohortProofError, match='replay_protected_proof_missing'):
        bind()
    build_proofs(run, proofs)
    assert bind()[artifact.product_id]['sha256'] == record.sha256
    location = proofs / f'{record.relative_path}.sha256'
    text = location.read_text()
    head, size = text.split()
    location.write_text(f'{head} {int(size) + 1}\n')
    with pytest.raises(CohortProofError, match='replay_protected_size_mismatch'):
        bind()
    location.write_text(f'{hashlib.sha256(b"changed").hexdigest()} {size}\n')
    with pytest.raises(CohortProofError, match='replay_protected_digest_mismatch'):
        bind()


def _host_archive(run, store):
    cohort = run / 'cohort_analysis.parquet'
    flow = run / 'cohort_analysis_flow.csv'
    pq.write_table(pa.table({'widget': range(20)}), cohort)
    flow.write_text('step_order,predicate_kind,n_before,n_excluded,n_remaining\n0,universe,20,0,20\n')
    cohort_record, flow_record = [store.register_file(
        kind='table', description='Synthetic host artifact', source_path=path, evidence_id=name,
        produced_by_step='synthetic_host', producer='cohort_repair', generation_mode='llm',
        metadata={'reason': 'Synthetic ordered subset'},
    ) for path, name in [(cohort, 'analysis_cohort_execute_repair'), (flow, 'cohort_flow_execute_repair')]]
    return {
        'step_id': 'synthetic_host', 'status': 'ok', 'generation_mode': 'deterministic_cohort_materializer',
        'step_authority_kind': 'host_deterministic_cohort_materializer',
        'cohort_table_evidence_id': cohort_record.evidence_id, 'cohort_flow_evidence_id': flow_record.evidence_id,
        'evidence_ids': [cohort_record.evidence_id, flow_record.evidence_id],
        'step_summary': {
            'n_universe': 20, 'n_analysis_cohort': 20,
            'output_files': {'artifact:analysis_cohort': cohort.name, 'table:cohort_flow': flow.name},
        },
    }


def test_host_uses_canonical_footer_and_registered_flow(tmp_path):
    from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
    from tools.build_replay_cohort_proofs import build_proofs
    from tools.replay_cohort_authority import CohortProofError, protected_cohort_authority
    from tools.replay_manuscript_gates import _snapshot, _snapshot_host_receipts

    run = tmp_path / 'archive'
    run.mkdir()
    steps = [_host_archive(run, EvidenceStore(run, enforcement_mode='strict'))]
    (run / 'manifest.json').write_text(json.dumps({'per_step_records': steps}))
    root = tmp_path / 'snapshot'
    proofs = tmp_path / 'proofs'
    build_proofs(run, proofs)
    evidence = _snapshot(run, root)
    _snapshot_host_receipts(run, root, evidence, steps)
    consumer = RegisteredOutputEnvelopeConsumer()

    def validate():
        with protected_cohort_authority(root, proofs):
            return consumer.authoritative_writer_records(steps, evidence_store=evidence)

    assert validate() == []
    assert (root / 'cohort_analysis_flow.csv').is_file()
    assert not (root / 'cohort_analysis.parquet').exists()
    footer_file = proofs / 'cohort_analysis.parquet.footer.json'
    footer = json.loads(footer_file.read_bytes())
    footer['rows'] += 1
    footer_file.write_text(json.dumps(footer))
    with pytest.raises(CohortProofError, match='replay_protected_row_count_mismatch'):
        validate()


def test_flow_role_rejects_unrecognized_headers(tmp_path):
    from tools.replay_manuscript_gates import ReplayError, _read_archive_file

    relative = Path('evidence', 'synthetic__cohort_flow.csv')
    (tmp_path / relative.parent).mkdir()
    path = tmp_path / relative
    valid = b'step_order,predicate_kind,n_before,n_excluded,n_remaining,landmark_hours\n0,universe,20,0,20,4\n'
    path.write_bytes(valid)
    role = {'product_name': 'cohort_flow.csv', 'flow_digest': hashlib.sha256(valid).hexdigest()}
    assert _read_archive_file(tmp_path, relative, **role) == valid
    with pytest.raises(ReplayError, match='replay_cohort_flow_digest_mismatch'):
        _read_archive_file(tmp_path, relative, **dict(role, flow_digest='a' * 64))
    unsafe = valid.replace(b'landmark_hours', b'widget_timestamp')
    path.write_bytes(unsafe)
    with pytest.raises(ReplayError, match='replay_unsafe_archive_file'):
        _read_archive_file(tmp_path, relative, **dict(role, flow_digest=hashlib.sha256(unsafe).hexdigest()))


def _calibration_archive(root):
    from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
    from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
    from easyicu.research_agent.reporting.administrative_authority import render_manuscript_administrative_sections
    from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
    from easyicu.research_agent.schema import AnalysisPlan

    root.mkdir()
    store = EvidenceStore(root, enforcement_mode='strict')
    host = _host_archive(root, store)
    cohort = root / 'analysis_cohort.parquet'
    pq.write_table(pa.table({'widget': range(240)}), cohort)
    summary = {'cohort_n': 240, 'contrast_estimate': 0.78, 'sensitivity_estimate': 0.67,
               'output_files': {'table:cohort': cohort.name}}
    record = store.register_json(
        kind='statistic', description='Synthetic cohort summary', payload=summary, filename='step_summary.json',
        evidence_id='widget_summary', produced_by_step='widget_step',
    )
    store.register_step_summary_numerics(step_id='widget_step', evidence_id=record.evidence_id, summary=summary)
    artifact = store.register_file(
        kind='table', description='Synthetic protected cohort', source_path=cohort, evidence_id='widget_cohort',
        produced_by_step='widget_step', script_evidence_id='synthetic_script',
    )
    envelope = normalize_step_result_shadow(step_id='widget_step', step_summary=summary, output_dir=root, status='ok')
    sidecar = publish_terminal_step_result_envelope_sidecar(
        snapshot_envelope=envelope, step_id='widget_step', attempt_id='synthetic_attempt',
        checkpoint_id='synthetic_checkpoint', script_evidence_id='synthetic_script', terminal_status='ok',
        evidence_store=store,
    )
    store.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
    steps = [host, {
        'step_id': 'widget_step', 'status': 'ok', 'evidence_ids': [record.evidence_id, sidecar.evidence_id, artifact.evidence_id],
        'step_summary_evidence_id': record.evidence_id, 'step_summary': summary,
        'attempt_id': 'synthetic_attempt', 'checkpoint_id': 'synthetic_checkpoint', 'script_evidence_id': 'synthetic_script',
    }]
    plan = AnalysisPlan(
        research_question='How does the synthetic widget vary in a validation cohort?', analysis_type='association_study',
        display_labels={'widget_internal': 'widget score'}, steps=[],
    )
    (root / 'analysis_plan.json').write_text(plan.model_dump_json())
    (root / 'manifest.json').write_text(json.dumps({'per_step_records': steps}))
    (root / 'run_status.json').write_text(json.dumps({
        'gates': {'execution_complete': True, 'analysis_validated': True}, 'manuscript_outcome': {'status': 'passed'},
    }))
    evidence = "{evidence:widget_summary}"
    scaffold = f"""# Synthetic widget validation in an observational cohort

**Keywords:** widget evaluation, observational analysis, validation cohort, synthetic study

## Abstract

**Background:** Widget evaluation requires transparent reporting in observational analyses.

**Methods:** We assessed widget performance using the registered aggregate summary {evidence}.

**Results:** The validation cohort comprised 240 ICU stays with a recorded widget measurement {evidence}.

**Conclusions:** The analysis describes the widget distribution in the validation cohort.

## Introduction

Transparent reporting of synthetic metrics supports reproducible statistical interpretation [@synth].
The widget was selected as a transparent example for evaluating the reporting workflow.

## Methods

### Study design and cohort
We conducted an observational analysis using a predefined validation cohort {evidence}.

### Variables
The widget score was the registered measurement and event status was recorded separately {evidence}.

### Statistical analysis
The prespecified analysis summarized the distribution of the widget score and reported the contrast estimate {evidence}.

### Software and reproducibility
Analyses used versioned host scripts and registered summary artifacts for reproducibility {evidence}.

## Results

### Cohort characteristics
The validation cohort comprised 240 ICU stays with a recorded widget measurement {evidence}.

### Primary association
The contrast estimate was 0.78 {evidence}.
The prespecified sensitivity estimate was 0.67 for the same contrast in the validation cohort {evidence}.

## Discussion

The analysis describes the observed distribution of the synthetic widget in this cohort.
These findings can guide the design of future validation exercises [@synth].

## Limitations

Independent validation will require a separate sample drawn from a wider population.
The synthetic evaluation also limits generalization to clinical decision making.

## Conclusion

The observed widget distribution provides a descriptive basis for subsequent checks.
Independent cohorts will be needed to evaluate whether the distribution generalizes.
"""
    scaffold += '\n' + render_manuscript_administrative_sections(None)
    linked = store.bind_manuscript(scaffold, per_step_records=steps)
    bound, _, _ = bind_numeric_values(linked, evidence=store, per_step_records=steps)
    (root / 'manuscript_scaffold_bound.md').write_text(bound)


def test_calibration_uses_both_tips_before_replacing_baseline(tmp_path):
    from tools.calibrate_manuscript_replay import _TIPS, calibrate, prepare_corpus
    from tools.replay_manuscript_gates import ReplayError

    corpus = tmp_path / 'corpus.json'
    rows = []
    for index, tip in enumerate(_TIPS):
        run = tmp_path / f'archive-{index}'
        _calibration_archive(run)
        rows.append({'path': str(run), 'original_outcome': 'passed', 'sha': tip})
    corpus.write_text(json.dumps(rows))
    scratch = tmp_path / 'scratch'
    proof_root = tmp_path / 'proofs'
    output = tmp_path / 'baseline.json'
    diagnostics = tmp_path / 'diagnostics.json'
    output.write_text('existing baseline')
    with pytest.raises(ReplayError, match='replay_same_tip_calibration_failed'):
        calibrate(corpus, tmp_path, proof_root, scratch, output, diagnostics=diagnostics)
    assert output.read_text() == 'existing baseline'
    assert not any(scratch.iterdir())
    failures = json.loads(diagnostics.read_bytes())
    assert all(row['outcome'] == 'blocked' for row in failures['runs'].values())

    prepare_corpus(corpus, tmp_path, proof_root)
    result = calibrate(corpus, tmp_path, proof_root, scratch, output)
    assert result['calibration_passed'] is True
    assert {row['replay_at_own_tip']['tip'][:len(_TIPS[0])] for row in result['runs']} == set(_TIPS)
    assert all(row['outcome'] == row['replay_at_own_tip']['outcome'] == 'passed' for row in result['runs'])
    assert not any(scratch.iterdir())
    assert str(tmp_path) not in output.read_text()


def test_materialization_receipt_binds_the_observed_schema(tmp_path):
    from easyicu.research_agent.intake import materialized_metadata as module
    from tools.build_replay_cohort_proofs import _measure
    from tools.replay_cohort_authority import CohortProofError, FileProof, _typed_materialization, copy_materialization_receipts
    from tools.replay_manuscript_gates import _read_archive_file

    source = tmp_path / 'source'
    source.mkdir()
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    product = source / 'cohort_analysis.parquet'
    pq.write_table(pa.table({'widget': range(20)}), product)
    stamp, footer = _measure(source, Path(product.name))
    digest, size = stamp.split()
    file_binding = module.ColumnMetadataFileBinding(product.name, 'synthetic', 'widget', (), {})
    metadata = module.ColumnMetadataSidecar('synthetic', (), module.MATERIALIZED_COHORT_SCOPE, (file_binding,))
    with module.AnchoredDirectory.open(source) as directory:
        columns = module._write_content_addressed_sidecar_at(directory, metadata, stem='cohort_column_metadata')
    authority = module.MaterializedCohortAuthority(
        cohort_file=product.name, cohort_sha256=digest, cohort_size=int(size), cohort_rows=20,
        cohort_columns=('widget',), cohort_schema_sha256=footer['schema_sha256'], identity_column='widget',
        row_identity_sha256='a' * 64, column_metadata=columns, column_metadata_scope=metadata.scope,
        file_metadata_payload_sha256=file_binding.metadata_payload_sha256,
        source_export_authority_sha256='b' * 64, source_column_metadata=columns,
        source_column_metadata_sha256=columns.sha256, producer='analysis_cohort_ordered_subset',
        producer_implementation_sha256='c' * 64, producer_parameters={},
        producer_parameters_sha256=module.canonical_parameters_sha256({}), semantic_provenance={},
        output_derivations=(),
    )
    reference = module._write_authority(source, authority)
    module.materialized_provenance_path(product).write_text(json.dumps({
        'authority_transaction_state': 'committed', 'materialized_authority_required': True,
        'column_metadata': module._descriptor(authority=reference, sidecar=columns, file_binding=file_binding),
    }))
    copy_materialization_receipts(source, snapshot, {'materialized_cohort_authority_ref': reference.to_dict()}, _read_archive_file)
    path = snapshot / product.name
    proof = FileProof(digest, int(size))
    assert not path.exists()
    assert _typed_materialization(path, expected_authority=reference, proof=proof, footer=footer) == authority
    with pytest.raises(CohortProofError, match='replay_protected_schema_mismatch'):
        _typed_materialization(path, expected_authority=reference, proof=proof, footer=dict(footer, schema_sha256='d' * 64))
