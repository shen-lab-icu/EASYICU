# Expert review of ICU concept definitions

Open the [worksheet](CONCEPT_EXPERT_REVIEW.csv) as a UTF-8 comma-delimited file with quoted fields. Review each `definition_id@version` at EasyICU revision `8b66f486b` against the clinical definition, citation, and listed databases. `TODO` marks missing definition text. The `databases` column lists registered schema mappings and fully derivable outputs. A blank `reference` means the registry and lane D supplied no citation.

## Public registry coverage

The worksheet has 445 data rows, one per variant enumerated by `easyicu.resources.registered_variant_ids()`. Resolve the variant key with `registered_definition(key)` and compare its declared version, using `v1` when the metadata leaves the version unset.

The [definition digest lock](../../src/easyicu/data/concept-digests.LOCK.json) has 443 entries. The overlap is 441, with 4 public registry entries outside the lock and 2 lock entries outside the public registry. The union contains 447 entries.

### Not publicly registered

The lock-only entries are `circ_event@v2` and `circ_failure@v2`. At `8b66f486b`, call `resolve_definition_id(key, version="v2")` from `easyicu.concept.definition_identity` to verify each locked identity. The [circulatory failure implementation](../../src/easyicu/scores/circ_failure.py) contains their clinical rules.

## Lane D evidence

Mixed grades prioritize `MISMATCH` first, then `DD`, then `ALIGNED`. Provisional comparisons use the last landed default grade. `NOT_REVIEWED` covers missing grades, including NOREF and guard dispositions.

`DD` means definition difference. The `dd_reason` field describes the difference for each database with a DD grade. Open `def_diff_link` relative to the worksheet folder. These anchors lead to the [bundled evidence](CONCEPT_EXPERT_REVIEW_EVIDENCE.md), which cites the corresponding Lane D Ledger 4 rows and includes the DD rationale and the effective MISMATCH disposition.

## Submit a review

Record the database, clinical concern, and supporting citation in `expert_comment`. Keep patient details out of the file. Set `expert_verdict` to `ACCEPT`, `REVISE`, or `DEFER`. Keep both expert fields blank until review and return the quoted UTF-8 CSV with all columns intact.

## Verify the release bundle

From the repository root, run `python docs/release/check_concept_expert_review.py docs/release/CONCEPT_EXPERT_REVIEW.csv`.
This standard-library check requires a nonblank `plain_language_definition` in every row. Use `TODO` for missing text.

Run this metadata-only check from the repository root with EasyICU importable from the checkout. It checks exact versioned coverage, the two lock-only lookups, the antibiotic reason, and the evidence links in a standalone checkout.

```python
import csv
import json
from pathlib import Path

from easyicu.concept.definition_identity import resolve_definition_id
from easyicu.resources import registered_definition, registered_variant_ids

folder = Path("docs/release")
with (folder / "CONCEPT_EXPERT_REVIEW.csv").open(encoding="utf-8", newline="") as worksheet:
    rows = list(csv.DictReader(worksheet))

variants = registered_variant_ids()
expected = []
for key in sorted(variants):
    definition = registered_definition(key)
    assert definition is not None
    expected.append(f"{key}@{definition.definition_version or 'v1'}")
assert [row["definition_id@version"] for row in rows] == expected

lock = json.loads(Path("src/easyicu/data/concept-digests.LOCK.json").read_text())
assert {lock[key]["definition_id"] for key in lock.keys() - variants} == {
    "circ_event@v2", "circ_failure@v2",
}
for key in ("circ_event", "circ_failure"):
    assert registered_definition(key) is None
    assert resolve_definition_id(key, version="v2") == f"{key}@v2"

antibiotic = next(row for row in rows if row["definition_id@version"] == "abx@v1")
assert "positive dose" in antibiotic["dd_reason"]
assert "raw prescription starts" in antibiotic["dd_reason"]

evidence_path = folder / "CONCEPT_EXPERT_REVIEW_EVIDENCE.md"
headings = set(evidence_path.read_text(encoding="utf-8").splitlines())
for row in rows:
    if row["laneD_status"] in {"DD", "MISMATCH"}:
        assert row["def_diff_link"]
    for target in filter(None, row["def_diff_link"].split(" | ")):
        filename, anchor = target.split("#")
        assert filename == evidence_path.name
        assert f"## {anchor}" in headings
```
