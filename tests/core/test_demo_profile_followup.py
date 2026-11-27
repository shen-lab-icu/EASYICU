import pandas as pd
import pytest

from easyicu.patient_filter import PatientFilter, SourceTableNotInstalled


@pytest.mark.parametrize("database", ["nwicu", "jinhua"])
def test_load_demographics_unsupported_profile_matches_typed_message(
    database, tmp_path
):
    cohort = PatientFilter(database, tmp_path)
    with pytest.raises(ValueError) as caught:
        cohort._load_demographics()
    assert str(caught.value) == (
        f"unsupported_database:{database} (不支持的数据库: {database})"
    )


@pytest.mark.parametrize("ext", [".csv", ".csv.gz"])
def test_mimic_demo_rglob_fallback_reads_nested_uppercase_csv(ext, tmp_path):
    nested = tmp_path / "nested_demo"
    nested.mkdir()
    tables = {
        "ICUSTAYS": pd.DataFrame(
            {"ICUSTAY_ID": [7], "SUBJECT_ID": [8], "HADM_ID": [9], "LOS": [2.0]}
        ),
        "PATIENTS": pd.DataFrame({"SUBJECT_ID": [8]}),
        "ADMISSIONS": pd.DataFrame({"SUBJECT_ID": [8], "HADM_ID": [9]}),
    }
    for name, frame in tables.items():
        frame.to_csv(nested / f"{name}{ext}", index=False)

    assert PatientFilter("mimic_demo", tmp_path).filter(los_min=1) == [7]
    with pytest.raises(SourceTableNotInstalled):
        PatientFilter("mimic", tmp_path)._read_table("icustays")
