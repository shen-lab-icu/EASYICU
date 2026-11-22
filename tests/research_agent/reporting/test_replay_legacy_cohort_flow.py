"""Synthetic contracts for archived aggregate cohort-flow tables."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority import manuscript_method_facts
from tools.replay_manuscript_gates import ReplayError, _read_archive_file


@pytest.mark.parametrize(
    ("case", "payload", "error"),
    [
        ("accepted", b"stage,n\ncohort,20\n", None),
        ("extra", b"stage,n,detail\ncohort,20,x\n", "replay_unsafe_archive_file"),
        ("duplicate", b"stage,n,n\ncohort,20,20\n", "replay_unsafe_archive_file"),
        ("row_id", b"stage,n,patient_id\ncohort,20,x\n", "replay_unsafe_archive_file"),
        ("digest", b"stage,n\ncohort,20\n", "replay_cohort_flow_digest_mismatch"),
    ],
    ids=lambda value: value if isinstance(value, str) and not value.startswith("replay_") else None,
)
def test_legacy_flow_contract(tmp_path, monkeypatch, case, payload, error):
    relative = Path("evidence/synthetic__cohort_flow.csv")
    path = tmp_path / relative
    path.parent.mkdir()
    valid = b"stage,n\ncohort,20\n"
    path.write_bytes(valid)
    role = {"product_name": "cohort_flow.csv", "flow_digest": hashlib.sha256(valid).hexdigest()}
    assert _read_archive_file(tmp_path, relative, **role) == valid

    if case == "accepted":
        monkeypatch.setattr(manuscript_method_facts, "verified_run_evidence_path", lambda *_: path)
        record = SimpleNamespace(sha256=role["flow_digest"])
        assert manuscript_method_facts._registered_csv(tmp_path, record) == ({"stage": "cohort", "n": "20"},)
    else:
        path.write_bytes(payload)
        role["flow_digest"] = "a" * 64 if case == "digest" else hashlib.sha256(payload).hexdigest()
        with pytest.raises(ReplayError, match=error):
            _read_archive_file(tmp_path, relative, **role)
