"""Regenerate the release conformance ledger from the reviewed annotations."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/easyicu/data"
SOURCE = ROOT / "tools/conformance/reference_ledger.tsv"
RELEASE = ROOT / "docs/conformance_ledger.tsv"
# EasyICU revision used to verify the source annotations.
VERIFIED_SHA = "6460fbbf81efa49509252dd965ef0e10efa80ad0"
FIELDS = (
    "concept_key",
    "definition_id",
    "conformance_status",
    "reference_source",
    "candidate_reference",
    "difference_reason",
    "verified_sha",
)


def definition_id(key, entry):
    return f"{key}@{entry.get('definition_version') or 'v1'}"


def render():
    entries = json.loads((DATA / "sofa2-dict.json").read_text(encoding="utf-8"))
    entries.update(json.loads((DATA / "concept-dict.json").read_text(encoding="utf-8")))
    with SOURCE.open(encoding="utf-8", newline="") as source:
        annotations = sorted(
            csv.DictReader(source, delimiter="\t"), key=lambda row: row["concept_key"]
        )
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, FIELDS, delimiter="\t", lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for row in annotations:
        key = row["concept_key"]
        row["definition_id"] = definition_id(key, entries[key])
        row["verified_sha"] = VERIFIED_SHA
        writer.writerow(row)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the artifact")
    args = parser.parse_args()
    try:
        expected = render().encode("utf-8")
        if args.check:
            if RELEASE.read_bytes() == expected:
                return 0
            print(
                "The release ledger is stale. Rerun export_ledger.py.",
                file=sys.stderr,
            )
            return 1
        RELEASE.write_bytes(expected)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Ledger export failed ({type(error).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
