import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tools/conformance/reference_ledger.tsv"
DATA = ROOT / "src/easyicu/data"
STATUSES = {"ALIGNED", "DEFINITION_DIFFERENCE", "NO_REFERENCE", "UNDER_REVIEW"}


def test_definition_id_version_fallback():
    from tools.conformance.export_ledger import definition_id

    for entry in ({}, {"definition_version": None}, {"definition_version": ""}):
        assert definition_id("example", entry) == "example@v1"
    assert definition_id("example", {"definition_version": "v2"}) == "example@v2"


def test_reference_ledger_contract():
    keys = set()
    for filename in ("concept-dict.json", "sofa2-dict.json"):
        keys.update(json.loads((DATA / filename).read_text(encoding="utf-8")))
    with SOURCE.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))

    assert Counter(row["concept_key"] for row in rows) == Counter(keys)
    assert {row["conformance_status"] for row in rows} <= STATUSES
    for row in rows:
        status = row["conformance_status"]
        candidate = row["candidate_reference"]
        if candidate:
            assert status == "NO_REFERENCE"
            assert candidate.startswith("official derived table (candidate): ")
            assert candidate.endswith((" [HIGH]", " [MEDIUM]", " [LOW]"))
        if status == "DEFINITION_DIFFERENCE":
            assert row["reference_source"].strip(), row["concept_key"]
            assert row["difference_reason"].strip(), row["concept_key"]
            assert len(row["difference_reason"].split()) <= 25, row["concept_key"]
        if status == "NO_REFERENCE":
            assert row["reference_source"] == "", row["concept_key"]


def test_release_ledger_is_current():
    subprocess.run(
        [sys.executable, str(SOURCE.with_name("export_ledger.py")), "--check"],
        cwd=ROOT,
        check=True,
    )


def test_release_includes_candidate_references():
    release = ROOT / "docs/conformance_ledger.tsv"
    with SOURCE.open(newline="") as source, release.open(newline="") as output:
        source_reader = csv.DictReader(source, delimiter="\t")
        release_reader = csv.DictReader(output, delimiter="\t")
        assert "candidate_reference" in release_reader.fieldnames
        expected = {
            row["concept_key"]: row["candidate_reference"] for row in source_reader
        }
        actual = {
            row["concept_key"]: row["candidate_reference"] for row in release_reader
        }
    assert actual == expected
