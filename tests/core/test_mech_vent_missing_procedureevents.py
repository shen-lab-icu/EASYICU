import pandas as pd
import pytest

from easyicu.api import load_concepts
from easyicu.config import load_src_cfg
from easyicu.datasource import ICUDataSource


@pytest.mark.parametrize("merge", [False, True])
def test_mech_vent_loads_without_procedureevents(tmp_path, merge):
    start = pd.Timestamp("2000-01-01")
    pd.DataFrame(
        {
            "stay_id": [11],
            "subject_id": [22],
            "hadm_id": [33],
            "intime": [start],
            "outtime": [start + pd.Timedelta(hours=12)],
        }
    ).to_parquet(tmp_path / "icustays.parquet")

    result = load_concepts(
        "mech_vent",
        database="miiv",
        data_path=tmp_path,
        patient_ids={"stay_id": [11]},
        merge=merge,
    )

    assert result.empty
    assert result.columns.is_unique
    assert "mech_vent" in result.columns


def test_missing_procedureevents_preserves_starttime_once(tmp_path):
    source = ICUDataSource(load_src_cfg("miiv"), base_path=tmp_path)
    table = source.load_table("procedureevents")

    assert table.data.empty
    assert table.data.columns.is_unique
    assert "starttime" in table.data.columns
