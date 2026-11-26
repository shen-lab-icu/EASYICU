from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.interval_nee import KEY, interval_nee_peak, load_interval_nee
from easyicu.concept.recorded_norepi import recorded_norepi_peak
from easyicu.table import ICUTable

CLOCK = pd.Timestamp("2000-01-01")
COLUMNS = [
    "stay_id",
    "itemid",
    "starttime",
    "endtime",
    "rate",
    "rateuom",
    "patientweight",
]


def inputs(entries):
    events = pd.DataFrame(
        [
            (
                stay,
                item,
                CLOCK + pd.Timedelta(hours=start),
                CLOCK + pd.Timedelta(hours=end),
                rate,
                unit,
                weight,
            )
            for stay, item, start, end, rate, unit, weight in entries
        ],
        columns=COLUMNS,
    )
    clocks = pd.DataFrame({"stay_id": events["stay_id"].unique(), "intime": CLOCK})
    return events, clocks


def peaks(entries):
    return interval_nee_peak(*inputs(entries)).set_index("stay_id")[KEY].to_dict()


def test_concurrent_sum_uses_only_the_maximum_overlapping_rate_per_drug():
    assert peaks(
        [
            ("synthetic", 221906, -1, 1, 2, "mcg/kg/min", 70),
            ("synthetic", 221906, 0, 2, 1, "mcg/kg/min", 70),
            ("synthetic", 221289, 0.5, 2, 3, "mcg/kg/min", 70),
            ("synthetic", 221289, 2, 3, 4, "mcg/kg/min", 70),
            ("synthetic", 221906, 24, 25, 90, "mcg/kg/min", 70),
        ]
    ) == {"synthetic": 5.0}


def test_dopamine_uses_the_easyicu_divisor():
    assert peaks([("synthetic", 221662, 0, 1, 150, "mcg/kg/min", 70)]) == {
        "synthetic": 1.0
    }


@pytest.mark.parametrize(("unit", "rate"), [("units/hour", 60), ("units/min", 1)])
def test_vasopressin_equivalents_match_for_hourly_and_minute_units(unit, rate):
    stay = "synthetic"
    assert peaks([(stay, 222315, 0, 1, rate, unit, 70)]) == {stay: pytest.approx(2.5)}


@pytest.mark.parametrize("item", [229630, 229632])
def test_extra_phenylephrine_code_participates_in_its_drug_group(item):
    assert peaks(
        [
            ("synthetic", item, 0, 1, 20, "mcg/kg/min", 70),
            ("synthetic", 221749, 0, 1, 10, "mcg/kg/min", 70),
        ]
    ) == {"synthetic": 2.0}


def test_phenylephrine_absolute_rate_requires_nonzero_weight():
    assert peaks(
        [
            ("synthetic-zero", 221749, 0, 1, 100, "mcg/min", 0),
            ("synthetic-valid", 221749, 0, 1, 100, "mcg/min", 20),
        ]
    ) == {"synthetic-valid": 0.5}


def test_recorded_peak_keeps_valid_zero_and_applies_the_weight_sentinel():
    events, clocks = inputs(
        [
            ("synthetic-converted", 221906, -1, 1, 0.01, "mg/kg/min", 70),
            ("synthetic-converted", 221906, 24, 25, 90, "mcg/kg/min", 70),
            ("synthetic-sentinel", 221906, 0, 1, 0.5, "mg/kg/min", 1),
            ("synthetic-zero", 221906, 0, 1, 0, "mcg/kg/min", 70),
            ("synthetic-empty", 221906, 1, 1, 90, "mcg/kg/min", 70),
        ]
    )
    assert recorded_norepi_peak(events, clocks).to_dict() == {
        "synthetic-converted": 10.0,
        "synthetic-sentinel": 0.5,
        "synthetic-zero": 0.0,
    }


def test_adapter_checks_definition_and_source_and_discloses_its_method():
    events, clocks = inputs([("synthetic", 221662, 0, 1, 150, "mcg/kg/min", 70)])
    tables = {"icustays": clocks, "inputevents": events}
    source = SimpleNamespace(
        config=SimpleNamespace(name="miiv"),
        load_table=lambda name, **kwargs: ICUTable(
            tables[name], id_columns=["stay_id"]
        ),
    )
    result = load_interval_nee(source, ["synthetic"], KEY).data
    assert result["norepi_equiv"].tolist() == [1.0]
    assert KEY in result.attrs["definition"]
    assert "dopamine/150" in result.attrs["method"]
    with pytest.raises(ValueError, match="MIMIC-IV"):
        load_interval_nee(source, None, "synthetic-unknown")
    source.config.name = "eicu"
    with pytest.raises(ValueError, match="MIMIC-IV"):
        load_interval_nee(source, None, KEY)
