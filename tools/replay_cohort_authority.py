"""Digest-only filesystem inputs for the offline manuscript gate replay."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from inspect import getsource
import json
import os
from pathlib import Path
import re
import stat
from textwrap import dedent
from types import CodeType, FunctionType
from unittest.mock import patch

from easyicu.research_agent.audits import envelope_consumers
from easyicu.research_agent.authority import run_input
from easyicu.research_agent.authority.runtime_artifacts import verified_run_evidence_path
from easyicu.research_agent.intake import materialized_metadata as materialized
from easyicu.runtime.platform_compat import SecureDirectory

_DIGEST = r'[0-9a-f]{64}'
_MATERIALIZATION_FILE = re.compile(rf'cohort_authority\.sha256-{_DIGEST}\.json')
_COLUMN_FILE = re.compile(rf'cohort_column_metadata\.sha256-{_DIGEST}\.json')
_HOST_IO_SHA256 = 'a1e8cf406c9b70090a5b3a65e9e38c372881f136d40a4f0346ba6da764276cba'


class CohortProofError(ValueError):
    """A protected-artifact finding whose code is safe for a replay report."""


@dataclass(frozen=True)
class FileProof:
    sha256: str
    size: int


def evidence_relative(record):
    relative = Path((record.get('relative_path') if isinstance(record, dict) else record.relative_path) or '')
    if len(relative.parts) == 1:
        relative = Path('evidence') / relative
    if len(relative.parts) == 2 and relative.parts[0] == 'evidence' and relative.name != '..':
        return relative
    return None


def protected_product(relative):
    return relative.suffix.lower() == '.parquet' or (
        relative.suffix.lower() == '.csv'
        and any(name.startswith('cohort') for name in relative.name.lower().split('__'))
        and not relative.name.lower().endswith(('__cohort_flow.csv', '__cohort_analysis_flow.csv'))
    )


def proof_name(relative, extension):
    return relative.with_name(relative.name + extension)


def read_proof_file(directory, relative, limit):
    if directory is None:
        raise CohortProofError('replay_protected_proof_missing')
    try:
        with SecureDirectory(directory / relative.parent) as folder:
            fd = folder.open(relative.name, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                    raise CohortProofError('replay_protected_proof_invalid')
                raw = stream.read(limit + 1)
                if len(raw) != info.st_size:
                    raise CohortProofError('replay_protected_proof_invalid')
                return raw
    except FileNotFoundError:
        raise CohortProofError('replay_protected_proof_missing') from None
    except OSError:
        raise CohortProofError('replay_protected_proof_invalid') from None


def file_proof(directory, relative, expected_digest):
    raw = read_proof_file(directory, proof_name(relative, '.sha256'), 96)
    match = re.fullmatch(rb'([0-9a-f]{64}) (0|[1-9][0-9]*)\n', raw)
    if match is None:
        raise CohortProofError('replay_protected_proof_invalid')
    digest = match[1].decode('ascii')
    if digest != expected_digest:
        raise CohortProofError('replay_protected_digest_mismatch')
    return FileProof(digest, int(match[2]))


def parquet_footer(directory, relative):
    try:
        raw = read_proof_file(directory, proof_name(relative, '.footer.json'), 512)
        footer = json.loads(raw)
    except CohortProofError:
        raise
    except ValueError:
        raise CohortProofError('replay_protected_footer_invalid') from None
    if footer == 'unavailable':
        raise CohortProofError('replay_protected_footer_unavailable')
    if (
        not isinstance(footer, dict)
        or set(footer) != {'rows', 'columns', 'arrow_columns', 'schema_sha256'}
        or any(type(footer[key]) is not int or footer[key] < 0 for key in ('rows', 'columns', 'arrow_columns'))
        or not isinstance(footer['schema_sha256'], str)
        or not re.fullmatch(_DIGEST, footer['schema_sha256'])
    ):
        raise CohortProofError('replay_protected_footer_invalid')
    return footer


def materialization_metadata(relative):
    return _MATERIALIZATION_FILE.fullmatch(relative.name) or _COLUMN_FILE.fullmatch(relative.name)


def copy_materialization_receipts(source, target, summary, read_archive_file):
    """Retain only the canonical selector and its selected aggregate metadata."""
    path = Path('cohort_analysis_provenance.json')
    raw_selector = read_archive_file(source, path, materialization=True)
    raw_ref = summary.get('materialized_cohort_authority_ref')
    try:
        if raw_selector is not None:
            (target / path).write_bytes(raw_selector)
        selector = json.loads(raw_selector) if raw_selector is not None else {}
        descriptor = selector.get('column_metadata')
        if descriptor is None and raw_ref is None:
            for relative in source.glob('cohort_authority.sha256-*.json'):
                if not _MATERIALIZATION_FILE.fullmatch(relative.name):
                    continue
                raw = read_archive_file(source, Path(relative.name), materialization=True)
                if raw is not None and json.loads(raw).get('cohort_file') == 'cohort_analysis.parquet':
                    raise CohortProofError('replay_materialization_receipt_missing')
            return
        if descriptor is None:
            raise CohortProofError('replay_materialization_receipt_missing')
        reference, columns, _, _ = materialized._parse_descriptor(descriptor)
        if raw_ref is not None and reference != materialized.MaterializedCohortAuthorityRef.from_dict(raw_ref):
            raise ValueError
        for item in (reference, columns):
            relative = Path(item.file)
            raw = read_archive_file(source, relative, materialization=True)
            if raw is None:
                raise CohortProofError('replay_materialization_receipt_missing')
            if len(raw) != item.size or hashlib.sha256(raw).hexdigest() != item.sha256:
                raise ValueError
            (target / relative).write_bytes(raw)
    except CohortProofError:
        raise
    except (materialized.MaterializedMetadataError, AttributeError, TypeError, ValueError):
        raise CohortProofError('replay_materialization_receipt_invalid') from None


def _typed_materialization(path, *, expected_authority=None, proof, footer):
    """Verify the sealed materialization receipt against the observed bytes and footer."""
    provenance_path = materialized.materialized_provenance_path(path)
    if not provenance_path.is_file():
        if expected_authority is None:
            return None
        raise CohortProofError('replay_materialization_receipt_missing')
    try:
        provenance = json.loads(
            provenance_path.read_bytes(), object_pairs_hook=materialized._reject_duplicate_pairs,
            parse_constant=materialized._reject_constant,
        )
        if not isinstance(provenance, dict):
            raise ValueError
        state = provenance.get('authority_transaction_state')
        required = provenance.get('materialized_authority_required')
        descriptor = provenance.get('column_metadata')
        if state not in (None, 'committed') or (required is not None and type(required) is not bool):
            raise ValueError
        if descriptor is None:
            if expected_authority is None and required is not True and state is None:
                return None
            raise ValueError
        if required is not True or not isinstance(descriptor, dict):
            raise ValueError
        ref, columns_ref, name, payload_sha = materialized._parse_descriptor(descriptor)
        if (
            (expected_authority is not None and ref != expected_authority) or name != path.name
            or ref.file != f'cohort_authority.sha256-{ref.sha256}.json'
            or columns_ref.file != f'cohort_column_metadata.sha256-{columns_ref.sha256}.json'
        ):
            raise ValueError
        if not (path.parent / ref.file).is_file():
            raise CohortProofError('replay_materialization_receipt_missing')
        authority = materialized._read_authority(path.parent / ref.file, reference=ref)
        if (
            authority.cohort_file != path.name or authority.column_metadata != columns_ref
            or authority.file_metadata_payload_sha256 != payload_sha
            or any(provenance.get(key) != materialized._thaw_json(value)
                   for key, value in authority.semantic_provenance.items())
            or authority.cohort_sha256 != proof.sha256
        ):
            raise ValueError
        if authority.cohort_size != proof.size:
            raise CohortProofError('replay_protected_size_mismatch')
        if authority.cohort_rows != footer['rows']:
            raise CohortProofError('replay_protected_row_count_mismatch')
        if (
            len(authority.cohort_columns) != footer['arrow_columns']
            or authority.cohort_schema_sha256 != footer['schema_sha256']
        ):
            raise CohortProofError('replay_protected_schema_mismatch')
        sidecar = materialized.read_content_addressed_sidecar(
            path.parent / columns_ref.file, expected_sha256=columns_ref.sha256, expected_size=columns_ref.size,
        )
        if (
            sidecar.scope != materialized.MATERIALIZED_COHORT_SCOPE or len(sidecar.files) != 1
            or sidecar.record_count != columns_ref.record_count
        ):
            raise ValueError
        binding = sidecar.files[0]
        if (
            binding.relative_path != path.name or binding.identity_column != authority.identity_column
            or binding.metadata_payload_sha256 != payload_sha
            or set(binding.columns) != set(authority.cohort_columns) - {authority.identity_column}
        ):
            raise ValueError
        return authority
    except CohortProofError:
        raise
    except (materialized.MetadataSidecarError, TypeError, KeyError, OSError, ValueError):
        raise CohortProofError('replay_materialization_receipt_invalid') from None


def _replace_once(source, before, after):
    if source.count(before) != 1:
        raise CohortProofError('replay_protected_verifier_unsupported')
    return source.replace(before, after, 1)


def _function_code(source, original):
    module = compile(source, original.__code__.co_filename, 'exec')
    return next(code for code in module.co_consts if isinstance(code, CodeType) and code.co_name == original.__name__)


@lru_cache(maxsize=1)
def _replay_host_code():
    # Reuse the selected tip's host contract. Replace only its physical parquet
    # reads and row-consuming materialization loader. Pin the removed block so
    # a later verifier with new checks fails closed until reviewed for replay.
    original = run_input._host_cohort_materializer_authority_error
    source = getsource(original)
    start = source.find('    canonical_path = run_dir / _HOST_COHORT_MATERIALIZER_SOURCE_NAME\n')
    end = source.find('    if actual_rows != n_cohort:\n', start)
    if start < 0 or end < 0 or hashlib.sha256(source[start:end].encode()).hexdigest() != _HOST_IO_SHA256:
        raise CohortProofError('replay_protected_verifier_unsupported')
    source = source[:start] + (
        '    canonical_path = run_dir / _HOST_COHORT_MATERIALIZER_SOURCE_NAME\n'
        '    expected_digest, actual_rows = observed_cohort(canonical_path, authority, n_cohort)\n\n'
    ) + source[end:]
    source = _replace_once(source, '            load_verified_materialized_cohort_authority,\n', '')
    return _function_code(source, original)


@lru_cache(maxsize=1)
def _replay_envelope_code():
    original = envelope_consumers.RegisteredOutputEnvelopeConsumer._writer_artifact_bindings
    source = dedent(getsource(original)).removeprefix('@classmethod\n')
    source = _replace_once(source, 'byte_size = verified_path.stat().st_size', (
        'byte_size = observed_size(verified_path, artifact.byte_size)'
    ))
    return _function_code(source, original)


@contextmanager
def protected_cohort_authority(root, proofs):
    """Install the proof readers only for the offline envelope/host validators."""
    def verified(root_arg, record):
        relative = evidence_relative(record)
        if Path(root_arg) != root or relative is None or not protected_product(relative):
            return verified_run_evidence_path(root_arg, record)
        expected = record['sha256'] if isinstance(record, dict) else record.sha256
        return file_proof(proofs, relative, expected)

    def check_host(**kwargs):
        def observed(path, authority, expected_rows):
            relative = Path(path.name)
            proof = file_proof(proofs, relative, authority['sha256'])
            footer = parquet_footer(proofs, relative)
            if footer['rows'] != expected_rows:
                raise CohortProofError('replay_protected_row_count_mismatch')
            return proof.sha256, footer['rows']

        def load_receipt(path, *, expected_authority=None):
            relative = Path(path.name)
            record = kwargs['records'][kwargs['record']['cohort_table_evidence_id']]
            authority = _typed_materialization(
                path, expected_authority=expected_authority,
                proof=file_proof(proofs, relative, record['sha256']), footer=parquet_footer(proofs, relative),
            )
            return None if authority is None else _Receipt(authority)

        scope = dict(
            vars(run_input), verified_run_evidence_path=verified, observed_cohort=observed,
            load_verified_materialized_cohort_authority=load_receipt,
        )
        original_closure = run_input._evidence_closure_error
        closure = FunctionType(original_closure.__code__, scope)
        closure.__kwdefaults__ = original_closure.__kwdefaults__
        scope[original_closure.__name__] = closure
        return FunctionType(_replay_host_code(), scope)(**kwargs)

    def observed_size(verified_path, expected):
        if not isinstance(verified_path, FileProof):
            return verified_path.stat().st_size
        if verified_path.size != expected:
            raise CohortProofError('replay_protected_size_mismatch')
        return verified_path.size

    consumer = envelope_consumers.RegisteredOutputEnvelopeConsumer
    scope = dict(vars(envelope_consumers), verified_run_evidence_path=verified, observed_size=observed_size)
    binder = FunctionType(_replay_envelope_code(), scope)

    # Only the envelope binding function may use a digest/size as a file
    # observation. Ordinary evidence, Methods and exhibit readers keep their
    # own path verifier and cannot open a sidecar as data.
    with (
        patch.object(consumer, '_writer_artifact_bindings', classmethod(binder)),
        patch.object(envelope_consumers, '_host_cohort_materializer_authority_error', check_host),
    ):
        yield


@dataclass(frozen=True)
class _Receipt:
    authority: materialized.MaterializedCohortAuthority
