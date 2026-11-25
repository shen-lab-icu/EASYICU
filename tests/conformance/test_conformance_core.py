import pandas as pd
import pytest

from tools.conformance.core import ID, ConceptSpec, metrics, r10


def compare(ref, easy, *, categories=(), diagnose=None):
    stays = pd.Index([f"synthetic-{i}" for i in range(len(ref))], name=ID)
    spec = ConceptSpec("synthetic", "value", (0, 24), "max", None, "", "",
                       categories=categories, confusion=bool(categories))
    return metrics(pd.Series(ref, index=stays), pd.Series(easy, index=stays),
                   stays, spec, diagnose(stays) if diagnose else None)


def diagnostic(stays):
    return {"probe": ("reference-choice", pd.Series(True, index=stays))}


def test_both_missing_counts_as_agreement():
    row = compare([None] * 10 + [1] * 10, [None] * 10 + [2] * 10, diagnose=diagnostic)
    assert row["rate"] == "50.0"
    assert row["both_missing"] == "10"
    assert row["n_both"] == "10"
    assert row["counts"]["probe"] == 10


def test_tolerance_uses_reference_magnitude():
    ref = [200, 200, 200, 0, 0] * 10
    easy = [201, 202, 214, 0.000001, 0.000002] * 10
    row = compare(ref, easy)
    assert row["rate"] == "40.0"
    assert row["counts"]["value_small"] == 20
    assert row["counts"]["value_large"] == 10


def test_categorical_matches_exactly_and_confusion_has_stage_order():
    row = compare([0, 1, 2, 3] * 10, [0, 2, 2, 3] * 10, categories=(0, 1, 2, 3))
    assert row["rate"] == "75.0"
    assert row["counts"]["value_large"] == 10
    assert row["confusion"][1] == ("<10", "<10", "10", "<10")


def test_na_vs_zero_and_recomputed_category_apply_only_to_disagreements():
    row = compare([None, 0, 2, None, 3] * 10, [0, None, None, 1, 3] * 10, diagnose=diagnostic)
    assert row["counts"]["na_vs_zero"] == 20
    assert row["counts"]["missing_ref_only"] == 20
    assert row["counts"]["missing_easy_only"] == 20
    assert row["counts"]["probe"] == 40
    assert row["owners"]["probe"] == "reference-choice"


@pytest.mark.parametrize(("n", "expected"), [(0, "<10"), (9, "<10"), (10, "10"), (19, "10"), (-19, "-10")])
def test_round_and_suppress(n, expected):
    assert r10(n) == expected


def test_small_populations_suppress_rate_and_summary():
    row = compare([1] * 9, [1] * 9)
    assert row["rate"] == "NA"
    assert row["ref_dist"] == "n=<10, suppressed"
