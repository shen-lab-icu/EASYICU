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
from tools.run_figure2_sealed_v4_ci import (
    ARCHIVE_BOOTSTRAP,
    FIGURE2_V4_SEAL_COMMIT as FIGURE2_V4_SEAL_COMMIT,
    FIGURE2_V4_SEAL_DIGEST as FIGURE2_V4_SEAL_DIGEST,
    extract_seal,
)


@pytest.fixture(scope="module")
def sealed_figure2_archive(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    archive = tmp_path_factory.mktemp("figure2-v4-seal").resolve()
    try:
        extract_seal(ROOT, archive)
        yield archive
    finally:
        shutil.rmtree(archive)


def load_sealed_figure2_rubric(archive: Path) -> dict:
    probe = (
        ARCHIVE_BOOTSTRAP
        + """
import json
from benchmarks.figure2_canonical9.successor_v4 import paper_rubric_v4 as rubric

manifest = rubric.load_figure2_paper_rubric()
check_module_origins()
print(json.dumps({
    "scorer_tree_sha256": manifest.scorer_tree_sha256,
    "computed_scorer_tree_sha256": rubric.scorer_tree_sha256(),
    "authority_status": manifest.authority_status,
    "rubric_ref": manifest.rubric_ref,
    "scorer_core_files": manifest.scorer_core_files,
}))
"""
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(archive)],
        cwd=archive.resolve(),
        env=dict(os.environ, TMPDIR=str(archive.parent.resolve())),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)
