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
