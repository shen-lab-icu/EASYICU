"""Read the v4 scoring authority from its sealed checkout."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.figure2_successor import ROOT

FIGURE2_V4_SEAL_COMMIT = "bf717c8e88670e8fd60755891084317eadf4ee83"
FIGURE2_V4_SEAL_DIGEST = "c9bb739ae48d40d1906b28b6456193c535008db148c454ece7d07f4d0951e2d6"


@pytest.fixture(scope="module")
def sealed_figure2_archive(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    tmp_path = tmp_path_factory.getbasetemp()
    archive = tmp_path / "figure2-v4-seal"
    assert archive.resolve().is_relative_to(tmp_path.resolve())
    env = dict(os.environ, TMPDIR=str(tmp_path), GIT_NO_LAZY_FETCH="1")
    commit = FIGURE2_V4_SEAL_COMMIT
    status = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=ROOT, env=env, capture_output=True, check=False,
    )
    if status.returncode:
        pytest.fail(f"Missing Figure 2 seal commit {commit}. The test requires local Git history.")

    archive.mkdir()
    try:
        with subprocess.Popen(
            ["git", "archive", commit], cwd=ROOT, env=env, stdout=subprocess.PIPE,
        ) as source:
            assert source.stdout is not None
            try:
                extracted = subprocess.run(
                    ["tar", "-x"], cwd=archive, env=env, stdin=source.stdout, check=False,
                )
            finally:
                source.stdout.close()
            assert source.wait() == 0, f"Could not archive Figure 2 seal commit {commit}"
        extracted.check_returncode()
        yield archive
    finally:
        shutil.rmtree(archive)


def load_sealed_figure2_rubric(archive: Path) -> dict:
    probe = """
import json
from pathlib import Path

from benchmarks.figure2_canonical9.successor_v4 import paper_rubric_v4 as rubric

assert Path(rubric.__file__).resolve().is_relative_to(Path.cwd()), (
    "paper_rubric_v4 imported from outside the Figure 2 seal archive"
)
manifest = rubric.load_figure2_paper_rubric()
print(json.dumps({
    "scorer_tree_sha256": manifest.scorer_tree_sha256,
    "computed_scorer_tree_sha256": rubric.scorer_tree_sha256(),
    "authority_status": manifest.authority_status,
    "rubric_ref": manifest.rubric_ref,
    "scorer_core_files": manifest.scorer_core_files,
}))
"""
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(archive / "src"), str(archive))),
        TMPDIR=str(archive.parent),
    )
    # -P makes the explicit PYTHONPATH choose the import root even with cwd=archive.
    result = subprocess.run(
        [sys.executable, "-B", "-P", "-c", probe],
        cwd=archive, env=env, stdout=subprocess.PIPE, text=True, check=True,
    )
    return json.loads(result.stdout)
