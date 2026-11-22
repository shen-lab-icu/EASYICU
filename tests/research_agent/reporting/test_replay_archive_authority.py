"""Synthetic contracts for the private replay snapshot."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from tools.replay_manuscript_gates import ReplayError, _read_archive_file, _snapshot, _verify_bound_evidence


def test_snapshot_retains_verified_aggregate_step_product(tmp_path):
    source = tmp_path / "archive"
    source.mkdir()
    store = EvidenceStore(source, enforcement_mode="strict")
    output_dir = source / "steps" / "widget" / "outputs"
    output_dir.mkdir(parents=True)
    product = output_dir / "coefficients.csv"
    product.write_text("term,estimate\nwidget,0.5\n", encoding="utf-8")
    registered = store.register_file(
        source_path=product,
        kind="table",
        evidence_id="synthetic__coefficient_table",
        produced_by_step="widget",
        producer="runner",
        generation_mode="deterministic_standard",
        description="Synthetic aggregate coefficients",
    )
    target = tmp_path / "snapshot"

    copied = _snapshot(source, target)

    assert copied.get(registered.evidence_id).sha256 == registered.sha256
    assert (target / registered.relative_path).read_bytes() == product.read_bytes()
    assert (target / product.relative_to(source)).read_bytes() == product.read_bytes()


def test_row_marked_csv_is_refused_before_payload_read(tmp_path, monkeypatch):
    relative = Path("evidence", "synthetic__table_one.csv")
    source = tmp_path / relative
    source.parent.mkdir()
    source.touch()
    opened = []

    class HeaderOnly:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def readline(self, limit):
            return b"subject_id,widget\n"

        def read(self, limit):
            opened.append(True)
            return b"synthetic payload"

    fdopen = os.fdopen
    monkeypatch.setattr(os, "fdopen", lambda *args, **kw: HeaderOnly(fdopen(*args, **kw)))
    with pytest.raises(ReplayError, match="replay_unsafe_archive_file"):
        _read_archive_file(tmp_path, relative, table_one=True)
    assert not opened


def test_row_marked_name_cannot_use_figure_exception(tmp_path, monkeypatch):
    relative = Path("evidence", "synthetic__cohort_analysis.svg")

    def deny_directory(*args):
        pytest.fail("row-marked archive path reached filesystem access")

    monkeypatch.setattr("tools.replay_manuscript_gates.SecureDirectory", deny_directory)
    with pytest.raises(ReplayError, match="replay_unsafe_archive_file"):
        _read_archive_file(tmp_path, relative, figure=True)


def test_hash_only_link_requires_matching_sidecar(tmp_path):
    record = SimpleNamespace(
        evidence_id="synthetic_table", relative_path="evidence/synthetic_table__cohort.parquet",
        produced_by_step="widget", sha256="a" * 64,
    )
    live_summary = SimpleNamespace(relative_path="evidence/synthetic_summary__step_summary.json")
    evidence = SimpleNamespace(root=tmp_path, records=lambda: [record])
    steps = [{"step_id": "widget", "status": "ok", "evidence_ids": [record.evidence_id]}]
    link = f'[cohort]({record.relative_path} "sha256={record.sha256[:8]}")'
    sidecar = tmp_path / (record.relative_path + ".sha256")
    sidecar.parent.mkdir()
    sidecar.write_text(record.sha256 + "\n", encoding="utf-8")
    sealed = SimpleNamespace(
        relative_path=sidecar.relative_to(tmp_path).as_posix(),
        sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest(),
    )

    assert "replay_evidence_source_unavailable" in _verify_bound_evidence(link, evidence, steps, [live_summary])
    assert _verify_bound_evidence(link, evidence, steps, [live_summary, sealed]) == set()

    sidecar.write_text("b" * 64 + "\n", encoding="utf-8")
    sealed.sha256 = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert "replay_evidence_link_unverified" in _verify_bound_evidence(
        link, evidence, steps, [live_summary, sealed]
    )
