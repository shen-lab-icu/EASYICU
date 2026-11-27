"""Conformance for the default 2021 CKD-EPI creatinine definition."""

import pandas as pd
import pytest

from easyicu.concept.callbacks import ConceptCallbackContext, execute_concept_callback
from easyicu.table import ICUTable


def _table(column, ids, values, times=None):
    data = {"stay_id": ids, column: values}
    if times is not None:
        data["charttime"] = pd.to_timedelta(times, unit="h")
    return ICUTable(
        pd.DataFrame(data),
        id_columns=["stay_id"],
        index_column="charttime" if times is not None else None,
        value_column=column,
    )


def _extract(ids, sex, *, crea=None, ages=None, hours=None):
    sex = dict(sex)
    ages = dict.fromkeys(ids, 70) if ages is None else ages
    tables = {
        "crea": _table("crea", ids, crea or [1.2] * len(ids), hours or [0] * len(ids)),
        "age": _table("age", list(ages), list(ages.values())),
        "sex": _table("sex", list(sex), list(sex.values())),
    }
    ctx = ConceptCallbackContext(
        concept_name="egfr",
        target=None,
        interval=pd.Timedelta(hours=1),
        resolver=None,
        data_source=None,
        patient_ids=None,
    )
    return execute_concept_callback("egfr", tables, ctx)


FEMALE = 48.696581892506416
MALE = 65.0565950204461
FEMALE_LABELS = ["F", " Female ", "\tFeMaLe\n", " f "]
MALE_LABELS = ["M", " Male ", "\tmAlE\n", " m "]
INVALID_LABELS = [
    "",
    "  ",
    "Unknown",
    "feminine",
    "female-other",
    "male-other",
    "X",
    1,
    None,
    pd.NA,
]


def test_egfr_resolves_to_v2():
    from easyicu.concept.definition_identity import resolve_definition_id

    assert resolve_definition_id("egfr") == "egfr@v2"


def test_egfr_retains_only_explicit_sex_and_release_values():
    records = [
        (f"synthetic-label-{i}", label)
        for i, label in enumerate(FEMALE_LABELS + MALE_LABELS + INVALID_LABELS)
    ]
    ids = [key for key, _ in records] + ["synthetic-unmatched"]
    result = _extract(ids, records)
    kept = len(FEMALE_LABELS) + len(MALE_LABELS)
    assert result.data["stay_id"].tolist() == ids[:kept]
    assert result.data["egfr"].tolist() == pytest.approx(
        [FEMALE] * len(FEMALE_LABELS) + [MALE] * len(MALE_LABELS), rel=1e-12
    )


def test_egfr_all_unsupported_has_typed_empty_output():
    result = _extract(
        ["synthetic-unknown", "synthetic-unmatched"],
        {"synthetic-unknown": "female-ish"},
    )
    assert result.data.empty
    assert result.data.columns.tolist() == ["stay_id", "charttime", "egfr"]
    assert result.id_columns == ["stay_id"]
    assert result.index_column == "charttime"
    assert result.value_column == "egfr"


def test_egfr_preserves_repeat_times_and_excludes_missing_age():
    ids = ["synthetic-valid"] * 2 + ["synthetic-no-age"]
    result = _extract(
        ids,
        dict.fromkeys(ids, "M"),
        ages={"synthetic-valid": 70},
        hours=[0, 5, 0],
    )
    assert result.data["stay_id"].tolist() == ids[:2]
    assert result.data["charttime"].tolist() == list(pd.to_timedelta([0, 5], unit="h"))
    assert result.data["egfr"].tolist() == pytest.approx([MALE, MALE], rel=1e-12)


@pytest.mark.parametrize(
    ("raw", "mapping"),
    [
        (["F", "M"], {"F": "Female", "M": "Male"}),
        (["Vrouw", "Man"], {"Vrouw": "Female", "Man": "Male"}),
        ([736, 735], {736: "Female", 735: "Male"}),
    ],
    ids=["mimic-and-hirid", "amsterdam", "sic"],
)
def test_egfr_accepts_mapped_source_labels(raw, mapping):
    from easyicu.utils.callback_utils import apply_map

    ids = ["synthetic-female", "synthetic-male"]
    mapped = apply_map(mapping, "sex")(pd.DataFrame({"sex": raw}), sex="sex")
    result = _extract(ids, zip(ids, mapped["sex"]))
    assert result.data["egfr"].tolist() == pytest.approx([FEMALE, MALE], rel=1e-12)
