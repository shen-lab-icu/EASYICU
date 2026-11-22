#!/usr/bin/env python3
"""Server-side preparation of replay cohort hashes and parquet footer counts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from easyicu.research_agent.authority.runtime_artifacts import (
    current_evidence_records,
    current_successful_step_records,
    load_run_artifact_authority,
)
from easyicu.runtime.platform_compat import SecureDirectory
from tools.replay_cohort_authority import CohortProofError, evidence_relative, proof_name, protected_product
from tools.replay_manuscript_gates import ReplayError, _offline, _private_directory, _snapshot


def _coordinate(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _measure(source, relative):
    with SecureDirectory(source / relative.parent) as directory:
        fd = directory.open(relative.name, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise CohortProofError('replay_protected_source_unsafe')
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            footer = 'unavailable'
            if relative.suffix.lower() == '.parquet':
                try:
                    parquet = pq.ParquetFile(stream)
                    schema = parquet.schema_arrow
                    footer = {
                        'rows': parquet.metadata.num_rows,
                        'columns': parquet.metadata.num_columns,
                        'arrow_columns': len(schema),
                        'schema_sha256': hashlib.sha256(schema.serialize().to_pybytes()).hexdigest(),
                    }
                except (OSError, pa.ArrowException):
                    pass
            if _coordinate(info) != _coordinate(os.fstat(stream.fileno())) or (
                _coordinate(info) != _coordinate(directory.stat(relative.name))
            ):
                raise CohortProofError('replay_protected_source_changed')
            return f'{digest} {info.st_size}\n', footer


def _registered_products(root, evidence):
    steps = (load_run_artifact_authority(root) or {}).get('per_step_records') or []
    protected = set()
    for record in current_evidence_records(evidence.records(), steps):
        relative = evidence_relative(record)
        if relative is not None and protected_product(relative):
            protected.add(relative)
    for step in current_successful_step_records(steps):
        if step.get('step_authority_kind') == 'host_deterministic_cohort_materializer':
            protected.add(Path('cohort_analysis.parquet'))
    return protected


def build_proofs(run_dir: Path, snapshot_dir: Path):
    """Read selected immutable products as bytes and publish an atomic proof bundle."""
    source = Path(run_dir).expanduser().absolute()
    snapshot = Path(snapshot_dir).expanduser().absolute()
    if snapshot.resolve().is_relative_to(source.resolve()) or snapshot == Path(snapshot.anchor):
        raise CohortProofError('replay_proofs_inside_archive')
    if snapshot.is_symlink() or snapshot.parent.resolve() != snapshot.parent:
        raise CohortProofError('replay_protected_proof_invalid')
    parent = _private_directory(snapshot.parent)
    with tempfile.TemporaryDirectory(prefix='cohort-proofs-', dir=parent) as private:
        metadata = Path(private) / 'metadata'
        evidence = _snapshot(source, metadata, authority_only=True)
        staging = Path(private) / 'proofs'
        staging.mkdir(mode=0o700)
        for relative in sorted(_registered_products(metadata, evidence)):
            try:
                stamp, footer = _measure(source, relative)
            except FileNotFoundError:
                # A required missing file remains a typed replay failure.
                continue
            (staging / relative.parent).mkdir(mode=0o700, exist_ok=True)
            (staging / proof_name(relative, '.sha256')).write_text(stamp, encoding='ascii')
            (staging / proof_name(relative, '.footer.json')).write_text(json.dumps(footer) + '\n', encoding='ascii')
        os.replace(staging, snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--snapshot-dir', type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(_offline)
    try:
        build_proofs(args.run_dir, args.snapshot_dir)
    except (CohortProofError, ReplayError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, RuntimeError, ValueError):
        print('replay_proof_preparation_failed', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
