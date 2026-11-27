import json
from pathlib import Path

import pytest

from tools import run_figure2_sealed_v4_ci as runner


REPO = Path(__file__).resolve().parents[2]


def test_v3_seal_binds_manifest_and_archived_scorer(tmp_path):
    runner.extract_seal(
        REPO,
        tmp_path,
        commit=runner.FIGURE2_V3_SEAL_COMMIT,
        tree=runner.FIGURE2_V3_SEAL_TREE,
    )
    digest = runner.verify_v3_seal(REPO, tmp_path)
    manifest = json.loads(
        (REPO / runner.FIGURE2_ROOT / "figure2_paper_rubric_v3.json").read_bytes()
    )
    assert digest == runner.FIGURE2_V3_SEAL_DIGEST == manifest["scorer_tree_sha256"]


@pytest.mark.parametrize("coordinate", ["commit", "tree"])
def test_v3_seal_rejects_wrong_coordinates(tmp_path, coordinate):
    pins = {
        "commit": runner.FIGURE2_V3_SEAL_COMMIT,
        "tree": runner.FIGURE2_V3_SEAL_TREE,
    }
    pins[coordinate] = (
        runner.FIGURE2_V4_SEAL_COMMIT if coordinate == "commit" else "0" * 40
    )
    with pytest.raises((RuntimeError, runner.subprocess.CalledProcessError)):
        runner.extract_seal(REPO, tmp_path, **pins)


def test_v3_seal_rejects_changed_archived_scorer(tmp_path):
    runner.extract_seal(
        REPO,
        tmp_path,
        commit=runner.FIGURE2_V3_SEAL_COMMIT,
        tree=runner.FIGURE2_V3_SEAL_TREE,
    )
    scorer = tmp_path / runner.FIGURE2_ROOT / "evaluator" / "__init__.py"
    scorer.write_bytes(scorer.read_bytes() + b"\n")
    with pytest.raises(AssertionError, match="scorer digest"):
        runner.verify_v3_seal(REPO, tmp_path)
