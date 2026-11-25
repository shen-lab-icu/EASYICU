from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.mimic_ventilation import (
    CHART_VENT_DEFINITION,
    ventilation_episodes,
)

ORIGIN = pd.Timestamp("2000-01-01")
INV = (223849, "CMV")
NIV = (229314, "NIV")
FLOW = (223834, "Flow")
TRACH = (226732, "Trach mask ")


class ChartSource:
    config = SimpleNamespace(name="miiv")

    def __init__(self, observations, outtime):
        self.observations = observations
        self.outtime = outtime

    def _load_raw_frame(self, table, columns, concept_itemid_filter=None):
        if table == "icustays":
            return pd.DataFrame({"stay_id": ["test-stay"], "outtime": [self.outtime]})
        _, pinned_items = concept_itemid_filter
        rows = []
        for hour, (item, label) in self.observations:
            if item in pinned_items:
                at = ORIGIN + pd.Timedelta(hours=hour)
                rows.append(("test-subject", "test-stay", at, at, item, label, 0.0))
        return pd.DataFrame(rows, columns=columns)


def episodes(*observations, outtime=ORIGIN + pd.Timedelta(hours=72)):
    source = ChartSource(observations, outtime)
    frame = ventilation_episodes(source, vent_definition=CHART_VENT_DEFINITION)
    start = (frame.starttime - ORIGIN).dt.total_seconds() / 3600
    end = (frame.endtime - ORIGIN).dt.total_seconds() / 3600
    return sorted(zip(start, end, frame.ventilation_status))


def test_gap_splits_at_fourteen_hours():
    assert episodes((0, INV), (13.75, INV), (27.75, INV), (41.5, INV)) == [
        (0, 13.75, "InvasiveVent"),
        (27.75, 41.5, "InvasiveVent"),
    ]


def test_invasive_has_priority_over_niv():
    assert episodes((0, INV), (0, NIV), (1, INV), (1, NIV)) == [(0, 1, "InvasiveVent")]


def test_tracheostomy_keeps_its_own_class():
    assert episodes(
        (0, INV), (0, FLOW), (0, TRACH), (1, INV), (1, FLOW), (1, TRACH)
    ) == [(0, 1, "Tracheostomy")]
    assert episodes((0, TRACH), (1, TRACH)) == []


def test_endpoint_carries_to_next_classified_observation():
    assert episodes((0, INV), (1, INV), (2, (223848, "CMV")), (3, NIV), (4, NIV)) == [
        (0, 3, "InvasiveVent"),
        (3, 4, "NonInvasiveVent"),
    ]


def test_singleton_is_removed_even_with_an_endpoint():
    assert episodes((0, INV), (1, NIV), (2, NIV)) == [(1, 2, "NonInvasiveVent")]


def test_mode_and_type_use_distinct_items():
    kind = (223848, "CMV")
    assert episodes((0, kind), (1, kind), (2, NIV), (3, NIV), (4, INV), (5, INV)) == [
        (2, 4, "NonInvasiveVent"),
        (4, 5, "InvasiveVent"),
    ]


def test_outtime_clips_or_excludes_intervals():
    outtime = ORIGIN + pd.Timedelta(hours=1)
    assert episodes((0, INV), (2, INV), outtime=outtime) == [(0, 1, "InvasiveVent")]
    assert episodes((0, INV), (2, INV), outtime=pd.NaT) == []


def test_default_does_not_access_data_source():
    assert ventilation_episodes(object()) is None


def test_unknown_option_raises():
    with pytest.raises(ValueError, match="Unknown ventilation definition"):
        ventilation_episodes(object(), vent_definition="chart")


def test_chart_option_requires_mimic_iv():
    source = SimpleNamespace(config=SimpleNamespace(name="eicu"))
    with pytest.raises(ValueError, match="requires a MIMIC-IV source"):
        ventilation_episodes(source, vent_definition=CHART_VENT_DEFINITION)
