"""vaso_ind covers positive overlaps with [start, start + duration).

2026-11-03 extraction audit round 2 (R2-02): the ricu-style expansion used
the duration as the end time, so an episode starting at hour 10 that lasted
3 hours produced no indicator hour at all.
"""

from __future__ import annotations

from itertools import permutations
from types import SimpleNamespace

import pandas as pd

from easyicu.concept.callbacks import _callback_vaso_ind
from easyicu.table import ICUTable


def _duration_table(name, rows):
    frame = pd.DataFrame(rows, columns=["stay_id", "charttime", name])
    return ICUTable(
        data=frame, id_columns=["stay_id"], index_column="charttime", value_column=name
    )


def test_late_short_episodes_cover_their_own_hours():
    tables = {
        "norepi_dur": _duration_table("norepi_dur", [(1, 10.0, 3.0), (2, 0.0, 0.0)]),
        "epi_dur": _duration_table("epi_dur", [(1, 10.0, 1.5), (3, 5.0, 2.0)]),
    }
    ctx = SimpleNamespace(
        interval=None, resolver=None, data_source=None, patient_ids=None
    )

    out = _callback_vaso_ind(tables, ctx).data

    hours = {k: sorted(g["charttime"].tolist()) for k, g in out.groupby("stay_id")}
    assert hours == {1: [10.0, 11.0, 12.0], 3: [5.0, 6.0]}
    assert out["vaso_ind"].all()


def test_eicu_same_start_keeps_each_drugs_longest_episode_in_either_order():
    ctx = SimpleNamespace(
        interval=None,
        resolver=None,
        data_source=SimpleNamespace(config=SimpleNamespace(name="eicu")),
        patient_ids=None,
    )
    rows = {
        "norepi_dur": [(1, 10.0, 4.0), (2, 10.0, 1.0), (1, 10.0, 1.0), (1, 18.0, 0.5)],
        "epi_dur": [(1, 10.0, 3.0), (1, 11.0, 0.5), (1, 10.0, 2.0)],
        "dopa_dur": [(3, 5.0, "2 hours"), (3, 5.0, "30 minutes")],
    }

    def run(order):
        tables = {
            name: _duration_table(name, order(episodes))
            for name, episodes in rows.items()
        }
        result = _callback_vaso_ind(tables, ctx).data
        return result.sort_values(["stay_id", "charttime"]).reset_index(drop=True)

    original = run(list)
    reversed_input = run(lambda episodes: list(reversed(episodes)))
    pd.testing.assert_frame_equal(original, reversed_input)
    assert original.groupby("stay_id")["charttime"].agg(list).to_dict() == {
        1: [10.0, 11.0, 12.0, 13.0, 18.0],
        2: [10.0],
        3: [5.0, 6.0],
    }
    assert original["vaso_ind"].all()


def test_eicu_same_start_compares_numeric_hours_with_unit_strings():
    ctx = SimpleNamespace(
        interval=None,
        resolver=None,
        data_source=SimpleNamespace(config=SimpleNamespace(name="eicu")),
        patient_ids=None,
    )
    rows = [(1, 3.0, 1), (1, 3.0, "3 hours")]
    for order in permutations(rows):
        result = _callback_vaso_ind(
            {
                "epi_dur": _duration_table("epi_dur", order),
                "dopa_dur": _duration_table("dopa_dur", [(2, 9.0, 1.0)]),
            },
            ctx,
        ).data
        assert result.groupby("stay_id")["charttime"].agg(list).to_dict() == {
            1: [3.0, 4.0, 5.0],
            2: [9.0],
        }
