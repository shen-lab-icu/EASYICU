from datetime import datetime, timedelta

import pandas as pd
import pytest

from easyicu import load_concepts

KEY = "driving_pres_controlled"
MODE, PEEP, PLATEAU, PIP = 223849, 220339, 224696, 224695
START = datetime(2020, 1, 1, 8, 37, 14)
STAY = 1


def load_native(root, events, *, stays=(STAY,), **kwargs):
    pd.DataFrame(
        [(stay, stay, stay, START, START + timedelta(days=2), 2.0) for stay in (1, 2)],
        columns=["stay_id", "subject_id", "hadm_id", "intime", "outtime", "los"],
    ).to_parquet(root / "icustays.parquet", index=False)
    chart = []
    for seconds, item, value, *other in events:
        stay = other[0] if other else STAY
        unit = other[1] if len(other) > 1 else "cmH2O"
        is_pressure = item in (PEEP, PLATEAU, PIP)
        chart.append(
            (
                stay,
                stay,
                stay,
                START + timedelta(seconds=seconds),
                item,
                str(value),
                float(value) if is_pressure else None,
                unit if is_pressure else None,
            )
        )
    pd.DataFrame(
        chart,
        columns=[
            "stay_id",
            "subject_id",
            "hadm_id",
            "charttime",
            "itemid",
            "value",
            "valuenum",
            "valueuom",
        ],
    ).to_parquet(root / "chartevents.parquet", index=False)
    result = load_concepts(
        [KEY],
        database="miiv",
        data_path=root,
        patient_ids=stays,
        r_compatible=False,
        concept_workers=1,
        parallel_workers=1,
        **kwargs,
    )
    return result


EXTREMA = [
    (0, MODE, "CMV"),
    (60, PEEP, 16),
    (60, PLATEAU, 30),
    (1800, PEEP, 5),
    (1800, PLATEAU, 18),
]
STALE = [
    (0, MODE, "CMV"),
    (0, PEEP, 8),
    (0, PLATEAU, 20),
    (3601, PEEP, 8),
    (3601, PLATEAU, 24),
]


@pytest.mark.parametrize(
    ("events", "expected"),
    [(EXTREMA, [(0, 14)]), (STALE, [(0, 12)])],
    ids=["native-pairs-before-hourly-max", "expire-mode-within-hour"],
)
def test_release_bug_witnesses(tmp_path, events, expected):
    result = load_native(tmp_path, events)
    assert list(zip(result["charttime"], result[KEY])) == expected


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ([(3600, PLATEAU, 22)], [(1, 14)]),
        ([(3601, PLATEAU, 22)], []),
        ([(3540, MODE, "CMV"), (3601, PLATEAU, 22)], []),
        ([(3540, MODE, "CMV"), (3540, PEEP, 9), (3601, PLATEAU, 22)], [(1, 13)]),
        ([(3540, MODE, "PCV+"), (3600, PLATEAU, 22)], []),
        ([(3540, MODE, "unknown"), (3550, MODE, "CMV"), (3600, PLATEAU, 22)], []),
        ([(3540, MODE, "Standby"), (3600, PLATEAU, 22)], []),
        ([(3540, MODE, "Ambient"), (3600, PLATEAU, 22)], []),
        ([(3540, MODE, "CMV"), (3540, MODE, "PCV+"), (3600, PLATEAU, 22)], []),
        (
            [
                (3540, MODE, "CMV"),
                (3540, MODE, "PSV"),
                (3540, PEEP, 9),
                (3540, PLATEAU, 22),
            ],
            [],
        ),
        ([(3600, MODE, "CMV"), (3600, PLATEAU, 22), (3601, PEEP, 5)], [(1, 14)]),
        ([(3602, MODE, "CMV"), (3600, PLATEAU, 22), (3601, PEEP, 5)], [(1, 14)]),
        ([(3600, MODE, "PCV+"), (3600, PEEP, 5), (3600, PLATEAU, 22)], [(1, 17)]),
        ([(3600, PIP, 20.5), (3600, PLATEAU, 22)], []),
        ([(3600, PIP, 20), (3600, PLATEAU, 22)], []),
        ([(3600, PIP, 21), (3600, PLATEAU, 22)], [(1, 14)]),
        ([(3601, PIP, 19), (3600, PLATEAU, 22)], [(1, 14)]),
        ([(3600, PLATEAU, 22), (3600, PLATEAU, 24)], []),
        ([(3600, PLATEAU, 22), (3600, PLATEAU, 22)], [(1, 14)]),
        ([(10, PEEP, 9), (10, PEEP, 10), (10, PLATEAU, 22), (3600, PLATEAU, 22)], []),
        ([(10, PEEP, 9), (10, PEEP, 45), (3600, PLATEAU, 22)], []),
        (
            [(10, PEEP, 9), (10, PEEP, 10), (20, PEEP, 7), (3600, PLATEAU, 22)],
            [(1, 15)],
        ),
        (
            [
                (0, PIP, 21),
                (10, PIP, 20),
                (10, PIP, 22),
                (10, PLATEAU, 22),
                (3600, PLATEAU, 24),
            ],
            [(1, 16)],
        ),
        (
            [(3600, PLATEAU, 10, STAY, "mbar"), (3600, PIP, 10, STAY, "mbar")],
            [(1, pytest.approx(2.19716))],
        ),
        (
            [(3600, PLATEAU, 20), (3600, PEEP, 10, STAY, "mbar")],
            [(1, pytest.approx(9.80284))],
        ),
        ([(3600, PLATEAU, 22, STAY, "unknown")], []),
        ([(3600, PLATEAU, 8)], []),
        ([(3600, PLATEAU, 69)], []),
        ([(3600, PLATEAU, 68)], [(1, 60)]),
        ([(3600, PLATEAU, 110)], []),
    ],
    ids=[
        "inclusive-mode-and-peep",
        "expired-mode",
        "expired-peep",
        "same-mode-renewal",
        "changed-controlled-mode",
        "unknown-reset",
        "standby-reset",
        "ambient-reset",
        "controlled-mode-conflict",
        "conflict-reset",
        "future-peep",
        "future-renewal",
        "same-time-mode-first",
        "pip-qc",
        "pip-qc-plus-two",
        "inclusive-pip-qc",
        "future-pip",
        "pressure-conflict",
        "pressure-duplicate",
        "peep-conflict-clears-prior",
        "peep-conflict-before-bounds",
        "peep-conflict-allows-new-reading",
        "pip-conflict-clears-prior",
        "plateau-and-pip-mbar",
        "peep-mbar",
        "invalid-pressure-unit",
        "zero-difference",
        "excessive-difference",
        "inclusive-difference-bound",
        "invalid-pressure",
    ],
)
def test_native_episode_pairing(tmp_path, extra, expected):
    result = load_native(tmp_path, [(0, MODE, "CMV"), (0, PEEP, 8), *extra])
    assert list(zip(result["charttime"], result[KEY])) == expected


def test_stay_scope_and_grid(tmp_path):
    events = [
        (0, MODE, "CMV"),
        (0, PEEP, 8),
        (20, PLATEAU, 22, 2),
        (3540, PLATEAU, 20),
        (3600, PLATEAU, 22),
    ]
    for index, (interval, expected) in enumerate(
        [("30min", [(0, 12), (1, 14)]), ("2h", [(0, 13)])]
    ):
        root = tmp_path / str(index)
        root.mkdir()
        result = load_native(root, events, stays=(1, 2), interval=interval)
        assert list(zip(result["stay_id"], result["charttime"], result[KEY])) == [
            (STAY, hour, value) for hour, value in expected
        ]


def test_pressure_conflicts_are_stay_local(tmp_path):
    events = [
        (0, MODE, "CMV"),
        (0, MODE, "CMV", 2),
        (0, PEEP, 8, 2),
        (0, PIP, 22, 2),
        (10, PEEP, 8),
        (10, PEEP, 10),
        (10, PIP, 20),
        (10, PIP, 22),
        (30, PLATEAU, 22, 2),
        (60, PLATEAU, 24, 2),
    ]
    result = load_native(tmp_path, events, stays=(1, 2))
    assert list(zip(result["stay_id"], result[KEY])) == [(2, 14)]


def test_miiv_item_specific_mode_map(tmp_path):
    result = load_native(
        tmp_path,
        [
            (0, 227577, "Timed (T)"),
            (0, PEEP, 8),
            (0, PLATEAU, 21),
            (3600, MODE, "Timed (T)"),
            (3600, PEEP, 8),
            (3600, PLATEAU, 24),
        ],
    )
    assert list(zip(result["charttime"], result[KEY])) == [(0, 13)]
