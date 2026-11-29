"""Native rates use registered limits after active-time summarization."""

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.resources import load_dictionary
from tests.support.eicu_source import _eicu_source
from tests.support.hirid_source import hirid_load, hirid_source_root


@pytest.mark.parametrize(
    ("database", "name"),
    [
        ("eicu", "adh_rate"),
        ("eicu", "adh_rate_max"),
        ("hirid", "dobu_rate"),
        ("hirid", "dobu_rate_max"),
        ("hirid", "epi_rate"),
        ("hirid", "epi_rate_max"),
        ("hirid", "milrinone_rate"),
        ("hirid", "milrinone_rate_max"),
        ("hirid", "norepi_rate"),
        ("hirid", "norepi_rate_max"),
        ("hirid", "propofol_rate"),
    ],
)
@pytest.mark.parametrize("interval", [None, "1h"], ids=["native", "hourly"])
def test_finalized_medication_rate_bounds(tmp_path, database, name, interval):
    dictionary = load_dictionary()
    definition = dictionary[name]
    ceiling = definition.maximum
    if database == "eicu":
        source = _eicu_source(
            tmp_path,
            database,
            infusiondrug=pd.DataFrame(
                {
                    "infusionoffset": [0, 30, 120, 150],
                    "drugrate": [ceiling, 0.0, 2 * ceiling, 0.0],
                    "drugname": "Vasopressin (units/min)",
                }
            ),
        )
        result = (
            ConceptResolver(dictionary)
            .load_concepts(
                [name], source, interval=interval, merge=False, r_compatible=False
            )[name]
            .data
        )
    else:
        # A 15-minute dose fits on the legacy hourly denominator even when
        # the active-time summary exceeds the registered ceiling.
        item = definition.sources[database][0].ids[0]
        rows = [
            {
                "patientid": 1,
                "givenat": time,
                "pharmaid": item,
                "givendose": dose,
                "doseunit": "µg",
                "route": "iv-inf",
                "infusionid": infusion,
                "recordstatus": 0,
            }
            for infusion, hour, rate in [(7, 0.0, ceiling), (8, 2.0, 2 * ceiling)]
            for time, dose in [(hour, 0.0), (hour + 0.25, rate * 15 * 80)]
        ]
        root = hirid_source_root(tmp_path, "pharma", rows)
        weight_path = root / "observations/1.parquet"
        weight = (
            pd.read_parquet(weight_path)
            .iloc[[0]]
            .assign(patientid=1, variableid=10000400, value=80.0)
        )
        weight["datetime"] = pd.read_parquet(root / "general.parquet").admissiontime[0]
        weight.to_parquet(weight_path, index=False)
        result = hirid_load(
            root,
            [name],
            interval=interval,
            r_compatible=False,
            patient_ids={"patientid": [1]},
        )[name]

    assert result[name].tolist() == pytest.approx(
        [ceiling] if interval is None else [ceiling, 2 * ceiling]
    )
    assert not any(column.startswith("_dose_") for column in result)
