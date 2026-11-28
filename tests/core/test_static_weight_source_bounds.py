"""Exercise bounds after conversion and before static weight reduction."""

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.resources import load_dictionary
from tests.support.urine_raw_source import _source


@pytest.mark.parametrize("interval", [pd.Timedelta(hours=1), None])
def test_static_weight_bounds_on_converted_ranked_rows(tmp_path, interval):
    kg, lb, daily = 226512, 226531, 224639
    chart = pd.DataFrame(
        [
            (1, kg, 80.0),
            (1, kg, 600.0),
            (1, daily, 95.0),
            (2, kg, 0.0),
            (2, lb, 600.0),
            (2, lb, 1200.0),
            (3, kg, 0.0),
            (3, kg, 80.0),
            (4, kg, 0.0),
            (4, kg, 600.0),
            (5, kg, 1.0),
            (6, kg, 500.0),
            (7, kg, None),
        ],
        columns=["stay_id", "itemid", "valuenum"],
    )
    origin = pd.Timestamp("2180-01-01")
    chart["charttime"] = origin + pd.to_timedelta(chart.index, unit="min")
    chart["subject_id"] = chart["hadm_id"] = chart["stay_id"]
    chart["value"] = chart["valuenum"].astype(str)
    chart["valueuom"] = chart["itemid"].map({kg: "kg", lb: "lb", daily: "kg"})
    stays = chart[["stay_id", "subject_id", "hadm_id"]].drop_duplicates()
    stays = stays.assign(intime=origin, outtime=origin + pd.Timedelta(days=1))
    source = _source(tmp_path, "miiv", chartevents=chart, icustays=stays)
    result = ConceptResolver(load_dictionary(source_name="miiv")).load_concepts(
        ["weight"],
        source,
        merge=False,
        r_compatible=False,
        interval=interval,
        verbose=False,
        concept_workers=1,
    )["weight"]

    assert result.index_column is None
    weight = result.data.set_index("stay_id")["weight"]
    assert weight.dropna().to_dict() == pytest.approx(
        {1: 80.0, 2: 600.0 * 0.45359237, 3: 80.0, 5: 1.0, 6: 500.0}
    )


def test_static_weight_bounds_on_unranked_grams(tmp_path):
    cases = pd.DataFrame(
        {
            "CaseID": [1, 1, 2, 3],
            "PatientID": [1, 1, 2, 3],
            "ICUOffset": 0.0,
            "TimeOfStay": 86400.0,
            "WeightOnAdmission": [80000.0, 600000.0, 1000.0, None],
        }
    )
    source = _source(tmp_path, "sic", cases=cases)
    result = ConceptResolver(load_dictionary(source_name="sic")).load_concepts(
        ["weight"],
        source,
        merge=False,
        r_compatible=False,
        interval=pd.Timedelta(hours=1),
        verbose=False,
        concept_workers=1,
    )["weight"]

    assert result.data.set_index("CaseID")["weight"].dropna().to_dict() == {
        1: 80.0,
        2: 1.0,
    }
