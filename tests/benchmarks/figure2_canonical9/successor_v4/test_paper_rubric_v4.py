"""Current V4 projection of the unchanged historical contract; see CI mapping."""
import json
from pathlib import Path

import pytest

from benchmarks.figure2_canonical9.successor_v4 import paper_rubric_v4
from tests.support.figure2_seal import (
    FIGURE2_V4_SEAL_COMMIT,
    FIGURE2_V4_SEAL_DIGEST,
    load_sealed_figure2_rubric,
    sealed_figure2_archive as sealed_figure2_archive,
)
from tests.support.figure2_successor import export_contracts

export_contracts(globals(), 'tests/benchmarks/figure2_canonical9/evaluator/test_paper_rubric_v3.py')


def test_committed_v4_manifest_records_the_sealed_digest() -> None:
    payload = json.loads(paper_rubric_v4.default_figure2_paper_rubric_path().read_bytes())
    assert payload["scorer_tree_sha256"] == FIGURE2_V4_SEAL_DIGEST, FIGURE2_V4_SEAL_COMMIT


# Replace the projected tree check under its existing CI node ID.
def test_committed_v4_manifest_binds_the_current_full_scorer_tree(
    sealed_figure2_archive: Path,
) -> None:
    """The v4 scorer of record is the full tree at the seal commit."""
    manifest = load_sealed_figure2_rubric(sealed_figure2_archive)
    assert manifest["scorer_tree_sha256"] == FIGURE2_V4_SEAL_DIGEST
    assert manifest["computed_scorer_tree_sha256"] == FIGURE2_V4_SEAL_DIGEST


def test_committed_v4_manifest_refuses_a_tip_that_differs_from_the_seal() -> None:
    tip_digest = paper_rubric_v4.scorer_tree_sha256()
    if tip_digest != FIGURE2_V4_SEAL_DIGEST:
        with pytest.raises(ValueError, match=r"^Figure 2 paper scorer tree digest mismatch$"):
            paper_rubric_v4.load_figure2_paper_rubric()
    else:
        assert paper_rubric_v4.load_figure2_paper_rubric().scorer_tree_sha256 == tip_digest
