"""Current V4 projection of the unchanged historical contract; see CI mapping."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.figure2_canonical9.successor_v4 import paper_rubric_v4
from tests.support.figure2_seal import (
    FIGURE2_V4_SEAL_COMMIT,
    FIGURE2_V4_SEAL_DIGEST,
    load_sealed_figure2_rubric,
    sealed_figure2_archive as sealed_figure2_archive,
)
from tests.support.figure2_successor import export_contracts
from tools.run_figure2_sealed_v4_ci import FIGURE2_V4_MANIFEST

export_contracts(
    globals(), "tests/benchmarks/figure2_canonical9/evaluator/test_paper_rubric_v3.py"
)


def test_committed_v4_manifest_records_the_sealed_digest(
    sealed_figure2_archive: Path,
) -> None:
    manifest = paper_rubric_v4.default_figure2_paper_rubric_path().read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == (
        "6151d1edf09648d42d6b99e1de75c7bd9608d43212585d44e3f6a283b934c341"
    )
    assert manifest == (sealed_figure2_archive / FIGURE2_V4_MANIFEST).read_bytes()
    payload = json.loads(manifest)
    assert payload["scorer_tree_sha256"] == FIGURE2_V4_SEAL_DIGEST, (
        FIGURE2_V4_SEAL_COMMIT
    )


# Replace the projected tree check under its existing CI node ID.
def test_committed_v4_manifest_binds_the_current_full_scorer_tree(
    sealed_figure2_archive: Path,
) -> None:
    """The v4 scorer of record is the full tree at the seal commit."""
    manifest = load_sealed_figure2_rubric(sealed_figure2_archive)
    assert manifest["scorer_tree_sha256"] == FIGURE2_V4_SEAL_DIGEST
    assert manifest["computed_scorer_tree_sha256"] == FIGURE2_V4_SEAL_DIGEST


def _assert_rubric_load_matches_seal() -> None:
    manifest = json.loads(
        paper_rubric_v4.default_figure2_paper_rubric_path().read_bytes()
    )
    if paper_rubric_v4.current_core_files() != tuple(manifest["scorer_core_files"]):
        with pytest.raises(
            ValueError, match="Figure 2 paper scorer core membership drifted"
        ) as error:
            paper_rubric_v4.load_figure2_paper_rubric()
        assert issubclass(ValidationError, ValueError)
        assert isinstance(error.value, ValidationError)
    elif paper_rubric_v4.scorer_tree_sha256() != manifest["scorer_tree_sha256"]:
        with pytest.raises(
            ValueError, match=r"^Figure 2 paper scorer tree digest mismatch$"
        ):
            paper_rubric_v4.load_figure2_paper_rubric()
    else:
        assert (
            paper_rubric_v4.load_figure2_paper_rubric().scorer_tree_sha256
            == FIGURE2_V4_SEAL_DIGEST
        )


def test_committed_v4_manifest_refuses_a_tip_that_differs_from_the_seal() -> None:
    _assert_rubric_load_matches_seal()


@pytest.mark.parametrize("drift", ["membership", "digest", "sealed"])
def test_v4_rubric_load_matches_seal_in_each_branch(monkeypatch, drift: str) -> None:
    manifest = json.loads(
        paper_rubric_v4.default_figure2_paper_rubric_path().read_bytes()
    )
    core_files = tuple(manifest["scorer_core_files"])
    digest = manifest["scorer_tree_sha256"]
    if drift == "membership":
        core_files += ("synthetic_extra.py",)
    if drift != "sealed":
        digest = "0" * len(digest)
    monkeypatch.setattr(paper_rubric_v4, "current_core_files", lambda: core_files)
    monkeypatch.setattr(paper_rubric_v4, "scorer_tree_sha256", lambda: digest)

    _assert_rubric_load_matches_seal()
