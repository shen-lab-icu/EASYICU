"""Exercise MIMIC-III sampling clocks through the public resolver."""

import pandas as pd
import pytest

from easyicu.api import load_concepts


@pytest.mark.parametrize("layout", ["unaligned", "aligned-unbinned", "default-hourly"])
def test_mimic_sampling_clock(tmp_path, layout):
    start = pd.Timestamp("2180-01-01 09:15:30")
    elapsed = pd.to_timedelta([65_125_000, 85_500_000, 3_600_000_000], unit="us")
    noon = start.normalize() + pd.Timedelta(hours=12)
    pd.DataFrame(
        {
            "icustay_id": [1],
            "hadm_id": [2],
            "subject_id": [3],
            "dbsource": ["carevue"],
            "intime": [start],
            "outtime": [start + pd.Timedelta(days=1)],
            "los": [1.0],
        }
    ).to_parquet(tmp_path / "icustays.parquet", index=False)
    pd.DataFrame(
        {
            "row_id": range(4),
            "hadm_id": 2,
            "subject_id": 3,
            "chartdate": start.normalize(),
            "charttime": [*(start + elapsed), pd.NaT],
            "org_itemid": pd.array([None, 80002, None, None], dtype="Int64"),
        }
    ).to_parquet(tmp_path / "microbiologyevents.parquet", index=False)

    options = {
        "unaligned": {
            "interval": None,
            "aggregate": False,
            "align_to_admission": False,
        },
        "aligned-unbinned": {"interval": None, "aggregate": False},
        "default-hourly": {},
    }
    result = load_concepts(
        "samp",
        database="mimic",
        data_path=tmp_path,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
        **options[layout],
    )["samp"]
    frame = result if isinstance(result, pd.DataFrame) else result.data
    times = frame.sort_values("chartdate")["chartdate"].tolist()
    assert frame["icustay_id"].eq(1).all()
    assert frame["samp"].eq(True).all()
    if layout == "unaligned":
        assert times == [*(start + elapsed), noon]
    elif layout == "aligned-unbinned":
        assert times == pytest.approx(
            [*(elapsed.total_seconds() / 3600), (noon - start).total_seconds() / 3600]
        )
    else:
        assert times == [0.0, 1.0, 2.0]
