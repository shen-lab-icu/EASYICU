import csv
import subprocess
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parent
CHECKER = FOLDER / "check_concept_expert_review.py"
WORKSHEET = FOLDER / "CONCEPT_EXPERT_REVIEW.csv"
HEADER = b"plain_language_definition\n"
EMPTY_OR_CORRUPT = [None, b"", HEADER, b"\xff", HEADER + b'"']
BAD_SHAPE = [HEADER + b",\n", HEADER.rstrip() + b"," + HEADER]


def run_check(path):
    command = [sys.executable, str(CHECKER), str(path)]
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("value, status", [(" ", 1), ("TODO", 0), ("Pre-ICU, µg", 0)])
def test_first_definition(tmp_path, value, status):
    with WORKSHEET.open(encoding="utf-8", newline="") as source:
        rows = list(csv.reader(source))
    rows[1][rows[0].index("plain_language_definition")] = value
    worksheet = tmp_path / "worksheet.csv"
    with worksheet.open("w", encoding="utf-8", newline="") as target:
        csv.writer(target).writerows(rows)
    result = run_check(worksheet)
    assert result.returncode == status
    if status:
        assert result.stderr == "Blank plain_language_definition.\n"


@pytest.mark.parametrize("data", EMPTY_OR_CORRUPT + BAD_SHAPE)
def test_invalid_worksheet(tmp_path, data):
    worksheet = tmp_path / "worksheet.csv"
    if data is not None:
        worksheet.write_bytes(data)
    result = run_check(worksheet)
    assert result.returncode == 1
    assert result.stderr and not result.stdout
