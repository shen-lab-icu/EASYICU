import pandas as pd
import pytest

from easyicu.api import load_concepts

ORIGIN = pd.Timestamp("2180-01-01 00:17:00")
HOUR = pd.Timedelta(hours=1)


def write_mimic_creatinine_stay(root):
    visit = dict(subject_id=20, hadm_id=30)
    stay = dict(visit, icustay_id=10)

    def write(table, rows):
        pd.DataFrame(rows).to_parquet(root / f"{table}.parquet", index=False)

    def event(itemid, hour, value, **keys):
        return dict(
            keys,
            itemid=itemid,
            charttime=ORIGIN + hour * HOUR,
            valuenum=value,
            value=str(value),
            valueuom="mg/dL",
        )

    end = ORIGIN + 12 * HOUR
    icu = dict(stay, intime=ORIGIN, outtime=end, dbsource="metavision", los=0.5)
    patient = dict(subject_id=20, dob=ORIGIN - pd.DateOffset(years=60), gender="F")
    write("icustays", [icu])
    write("admissions", [dict(visit, admittime=ORIGIN, dischtime=end)])
    write("patients", [patient])
    write("labevents", [event(50912, 2, 1.1, **visit)])
    write(
        "chartevents",
        [event(791, 4, 2.0, error=0, **stay), event(791, 10, 1.7, error=0, **stay)],
    )


def load_stay(root, concept, aligned):
    return load_concepts(
        concept,
        database="mimic",
        data_path=root,
        interval="1h" if aligned else None,
        align_to_admission=aligned,
        aggregate=False,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
    )[concept].data.sort_values("charttime")


@pytest.mark.parametrize("aligned", [False, True], ids=["absolute", "aligned"])
def test_mimic_egfr_ranks_creatinine_channels(tmp_path, aligned):
    write_mimic_creatinine_stay(tmp_path)
    result = load_stay(tmp_path, "egfr", aligned)
    expected = [2, 10] if aligned else [ORIGIN.floor("h") + h * HOUR for h in (2, 10)]
    assert result.charttime.tolist() == expected
    assert result.egfr.tolist() == pytest.approx([57.52476, 34.11830], rel=1e-3)


@pytest.mark.parametrize("aligned", [False, True], ids=["absolute", "aligned"])
def test_mimic_kdigo_input_uses_the_same_ranked_creatinine(tmp_path, aligned):
    write_mimic_creatinine_stay(tmp_path)
    result = load_stay(tmp_path, "kdigo_creatinine_input", aligned)
    expected = [2, 10] if aligned else [ORIGIN + h * HOUR for h in (2, 10)]
    assert result.charttime.tolist() == expected
    assert result.kdigo_creatinine_input.tolist() == [1.1, 1.7]
