from importlib.resources import files

import pandas as pd
import pytest

from easyicu import load_concepts
from easyicu.concept.schema import ConceptDictionary


@pytest.mark.parametrize("source", ["sic", "hirid"])
def test_exact_sample_gap(tmp_path, source):
    sic = source == "sic"
    dictionary = ConceptDictionary.from_json(
        files("easyicu").joinpath("data/concept-dict.json")
    )
    codes = (
        (686, 683, 666)
        if sic
        else [dictionary[k].sources[source][0].ids[0] for k in ("na", "cl", "bicar")]
    )
    panels = {
        120: (139, 100, 24),
        3600: (140, 110, 20),
        3660: (140, 100, 20),
        7260: (140, 100, 20),
        10860: (109, 90, 10),
        14460: (145, 131, 10),
        18060: (140, 100, 4),
        21660: (165, 80, 5),
        25260: (110, 130, 5),
        28860: (110, 80, 5),
        32460: (165, 130, 45),
        36060: (165, 110, 5),
        39660: (160, 100, 50),
        43260: (166, 120, 20),
        46860: (130, 79, 20),
        50460: (160, 100, 51),
    }
    rows = [
        (1, t + (t == 3660 and i == 2), code, value)
        for t, values in panels.items()
        for i, (code, value) in enumerate(zip(codes, values))
    ]
    rows += [rows[0], (1, 7260, codes[0], 141), (2, 3660, codes[2], 20)]
    rows.append((1, 28860, codes[0], 166))
    origin = pd.Timestamp("2020-01-01")
    if sic:
        rows += [(1, 120, 685, 4), (1, 120, 672, 19)]
        columns, table, roster = (
            "CaseID Offset LaboratoryID LaboratoryValue",
            "laboratory",
            "cases",
        )
        stays = dict(CaseID=[1, 2], ICUOffset=30, TimeOfStay=54000)
    else:
        columns, table, roster = (
            "patientid datetime variableid value",
            "observations",
            "general",
        )
        stays = dict(patientid=[1, 2], admissiontime=origin)
    frame = pd.DataFrame(rows, columns=columns.split())
    if not sic:
        for name, code in zip(("na", "cl"), codes):
            other = dictionary[name].sources[source][0].ids[-1]
            mask = frame["datetime"].eq(32460) & frame["variableid"].eq(code)
            frame.loc[mask, "variableid"] = other
        frame["datetime"] = origin + pd.to_timedelta(frame["datetime"] - 30, unit="s")
    frame.to_parquet(tmp_path / f"{table}.parquet")
    pd.DataFrame(stays).to_parquet(tmp_path / f"{roster}.parquet")
    for interval, aggregate, expected in [
        ("1h", None, [15, 25, -10, 50, 10]),
        (None, False, [15, 10, 25, -10, 50, 10]),
    ]:
        result = load_concepts(
            ["anion_gap"],
            database=source,
            data_path=tmp_path,
            interval=interval,
            aggregate=aggregate,
            merge=False,
        )
        assert sorted(result["anion_gap"]) == sorted(expected)
        if interval:
            assert sorted(result["Offset" if sic else "datetime"]) == [0, 8, 9, 10, 11]
