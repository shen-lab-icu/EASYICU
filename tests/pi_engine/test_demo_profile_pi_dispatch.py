import pandas as pd
import pytest

from easyicu.patient_filter import PatientFilter
from easyicu.pi_engine.errors import masked_cause
from easyicu.pi_engine.tools_data import Population, _select_stays


@pytest.mark.parametrize("family", ["eicu", "mimic"])
def test_cohort_uses_profile_family_and_keeps_source_identity(family, tmp_path):
    make_frame = pd.DataFrame
    tables = {
        "patient": make_frame({"patientunitstayid": [7], "unitdischargeoffset": [120]}),
        "icustays": make_frame(
            {"icustay_id": [7], "subject_id": [8], "hadm_id": [9], "los": [2]}
        ),
        "patients": make_frame({"subject_id": [8]}),
        "admissions": make_frame({"subject_id": [8], "hadm_id": [9]}),
    }
    for database in (f"{family}_demo", family):
        for table, frame in tables.items():
            if database == "mimic_demo":
                frame.rename(columns=str.upper).to_csv(
                    tmp_path / f"{table.upper()}.csv", index=False
                )
            else:
                frame.to_parquet(tmp_path / f"{table}.parquet", index=False)
        stays, _ = _select_stays(Population(los_min_hours=1), database, tmp_path)
        assert stays == [7]
        assert PatientFilter(database).database == database


def test_unsupported_source_retains_masked_typed_reason():
    with pytest.raises(ValueError) as caught:
        PatientFilter("synthetic_unknown")
    reason = masked_cause(caught.value)
    assert reason == "ValueError: unsupported_database"
    assert "synthetic_unknown" not in reason
    assert "不支持的数据库" not in reason
