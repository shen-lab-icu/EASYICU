import warnings
from datetime import timedelta

import pandas as pd
import pytest

from easyicu import load_concepts
from easyicu.concept.definition_identity import resolve_definition_id
from tests.support.mimic_synthetic_source import mimic_synthetic_source

START = pd.Timestamp("2150-01-01")
DETAIL = [
    "subject_id",
    "emar_id",
    "emar_seq",
    "parent_field_ordinal",
    "dose_given",
    "complete_dose_not_given",
    "route",
]


def _fixture(root, omit=None, *, bucketed=False, aspirin_only=False):
    administrations = [
        (0, "iBuPrOfEn 200 mg", " delayed administered ", "PO", ".5"),
        (1.5, "naproxen / esomeprazole", "Administered", "NG", "1"),
        (2, "aspirin", "Started", "IM", "+2."),
        (3, "Toradol", "Restarted", "", "1"),
        (4, "ketorolac", "Delayed Started", "PO/NG", "1"),
        (5, "celecoxib", "Administered in Other Location", "IVPB PIGGYBACK", "1"),
        (6, "notibuprofen", "Administered", "PO", "1"),
        (32, "ibuprofens", "Administered", "PO", "1"),
        (8, "ibuprofen", "Not Given", "PO", "1"),
        (9, "ibuprofen", "Administered", "PO", "0"),
        (10, "ibuprofen", "Administered", "PO", "1e2"),
        (11, "ibuprofen", "Administered", "PO", None),
        (12, "ibuprofen", "Administered", "PO", "1"),
        (13, "ibuprofen", "Administered", "OS", "1"),
        (14, "ibuprofen", "Administered", "TOPICAL PO", "1"),
        (15, "ibuprofen", "Administered", "", "1"),
        (16, "ibuprofen", "Administered", "", "1"),
        (17, "ibuprofen", "Administered", "", "1"),
        (18, "ibuprofen", "Administered", "PO", "1"),
        (19, "ibuprofen", "Administered", "PO", "inf"),
        (20, "ibuprofen", "Administered", "IV", "1"),
        (21, "ibuprofen", "Administered", "ORAL", "1"),
        (22, "ibuprofen", "Administered", "PO", "1"),
        (-1, "ibuprofen", "Administered", "PO", "1"),
        (24, "ibuprofen", "Administered", "PO", "1"),
        (27, "ibuprofen", "Administered", "PO", "1"),
        (30, "ibuprofen", "Administered", "PO", "1"),
        (7.5, "naproxen", "Partial Administered", "NG", "1"),
    ]
    if aspirin_only:
        administrations = [
            (0, "ibuprofen", "Administered", "PO", "1"),
            (32, "AsPiRiN 81 mg", "Administered", "PO", "1"),
        ]
    rows, details = [], []
    orders = [
        (1, 4, "PO"),
        (1, 14, "PO"),
        (2, 17, "PO"),
        (1, 18, "IV"),
        (1, 18, "TOPICAL"),
    ]
    for seq, (hour, drug, status, route, dose) in enumerate(administrations, 1):
        event = f"E-{seq}" if hour not in {20, 21} else "E-shared"
        rows.append(
            (1, 11, event, seq, seq, drug, status, START + timedelta(hours=hour))
        )
        details.append((1, event, seq, None, "9", "YES" if hour == 12 else "N", route))
        if hour != 21:
            details.append(
                (
                    1 if hour != 22 else 2,
                    event,
                    seq,
                    1,
                    dose,
                    "N",
                    "OS" if hour == 18 else "",
                )
            )
        if hour == 0:
            details.append((1, event, seq, 2, dose, "N", "PO"))
    tables = {
        "emar": pd.DataFrame(
            rows,
            columns=[
                "subject_id",
                "hadm_id",
                "emar_id",
                "emar_seq",
                "pharmacy_id",
                "medication",
                "event_txt",
                "charttime",
            ],
        ),
        "emar_detail": pd.DataFrame(details, columns=DETAIL),
        "prescriptions": pd.DataFrame(
            orders, columns=["subject_id", "pharmacy_id", "route"]
        ),
        "icustays": pd.DataFrame(
            {
                "subject_id": [1, 1],
                "hadm_id": [11, 11],
                "stay_id": [21, 22],
                "intime": [START, START + timedelta(hours=30)],
                "outtime": [START + timedelta(hours=24), START + timedelta(hours=54)],
                "los": [1, 1],
            }
        ),
        "inputevents": pd.DataFrame(
            {
                "subject_id": [1] * 4,
                "hadm_id": [11] * 4,
                "stay_id": [21] * 4,
                "itemid": [229072] * 4,
                "orderid": [1, 2, 3, 4],
                "linkorderid": [1, 2, 3, 4],
                "amount": [1.0, 0.0, 9.0, 0.0],
                "amountuom": ["mg"] * 4,
                "rate": [0.0, 2.0, 0.0, 0.0],
                "rateuom": ["mg/hour"] * 4,
                "starttime": [START + timedelta(hours=h) for h in (1, 23, 7, 6)],
                "endtime": [
                    START + timedelta(hours=h, minutes=10) for h in (1, 23, 7, 6)
                ],
                "statusdescription": [
                    "FinishedRunning",
                    "FinishedRunning",
                    "Rewritten",
                    "FinishedRunning",
                ],
            }
        ),
    }
    if aspirin_only:
        tables["inputevents"] = tables["inputevents"].iloc[:0]
    if omit == "empty_emar":
        tables["emar"] = tables["emar"].iloc[:0]
    elif omit:
        tables.pop(omit)
    stays = tables.pop("icustays")
    mimic_synthetic_source(root, "miiv", bucketed=bucketed, **tables)
    mimic_synthetic_source(root, "miiv", icustays=stays)


def _positive_hours(root):
    table = load_concepts(
        ["nsaid"],
        database="miiv",
        data_path=str(root),
        patient_ids=[21, 22],
        interval="1h",
        merge=False,
        verbose=False,
        memory_efficient=False,
    )
    values = table["nsaid"] if isinstance(table, dict) else table
    if not isinstance(values, pd.DataFrame):
        values = values.data
    positive = values.loc[values["nsaid"].eq(True), ["stay_id", "charttime"]]
    assert not positive.duplicated().any()
    return set(zip(positive["stay_id"], positive["charttime"]))


RELEASE_HOURS = {(21, 1), (21, 23)}
DIRECT_HOURS = {(21, 0), (21, 4), (21, 5), (21, 7), (21, 20), (22, 0)}


def test_aspirin_only_stay_has_no_positive_nsaid_hour(tmp_path):
    _fixture(tmp_path, aspirin_only=True)
    assert _positive_hours(tmp_path) == {(21, 0)}


@pytest.mark.parametrize("bucketed", [False, True])
def test_nsaid_v2_public_hourly_rule(tmp_path, bucketed):
    _fixture(tmp_path, bucketed=bucketed)
    assert resolve_definition_id("nsaid") == "nsaid@v2"
    assert _positive_hours(tmp_path) == RELEASE_HOURS | DIRECT_HOURS | {(21, 3)}


@pytest.mark.parametrize(
    ("omit", "warning"),
    [
        ("emar", "eMAR unavailable"),
        ("emar_detail", "eMAR detail unavailable"),
        ("prescriptions", "prescription route unavailable"),
        ("empty_emar", None),
    ],
)
def test_nsaid_retains_available_sources(tmp_path, omit, warning):
    _fixture(tmp_path, omit)
    expected = (
        RELEASE_HOURS | DIRECT_HOURS if omit == "prescriptions" else RELEASE_HOURS
    )
    if warning:
        with pytest.warns(RuntimeWarning, match=warning):
            assert _positive_hours(tmp_path) == expected
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert _positive_hours(tmp_path) == expected
