"""Verify the broad count scan distinguishes counts from other numbers."""

import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_unrounded_count_comments as checker

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "example",
    [
        pytest.param("row {} was retried for these visits", id="ordinal-reference"),
        pytest.param("source.py:{} documents these records", id="source-location"),
        pytest.param("item IDs {}, 643 for these events", id="identifier-list"),
        pytest.param("observation {} maps to a source code", id="observation-reference"),
        pytest.param("allocate {} bytes for these rows", id="unit"),
        pytest.param("buffer size {} for these rows", id="configuration"),
        pytest.param("subtract -{} from these events", id="signed-scalar"),
        pytest.param("fixture uses `rows: {}`", id="code"),
        pytest.param("keep the rows; retry with {}", id="separate-clause"),
        pytest.param("示例中使用 {} 作为参数", id="classifier"),
    ],
)
def test_broad_scan_leaves_non_count_numbers_alone(example):
    number = "7" + "31"
    assert not checker.matches("# " + example.format(number), broad=True)


def test_broad_scan_keeps_counts_in_mixed_context():
    count = "7" + "31"
    other = "6" + "43"
    clauses = [
        f"item ID {other} applies to {count} eligible rows",
        f"patients (total {count}) and an offset of -{other}",
        f"from {count} to {other} stays",
        f"{count}/{other} stays",
        f"change in cohort size: {count}",
        f"`{count}` eligible admissions",
    ]
    expected = [[count], [count], [count, other], [count, other], [count], [count]]
    actual = [
        [clause[start:end] for start, end in checker.match_numbers(clause, broad=True)]
        for clause in clauses
    ]
    assert actual == expected


def test_repository_broad_count_check():
    outcome = subprocess.run(
        [sys.executable, str(checker.__file__), "--broad"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert outcome.returncode == 0
