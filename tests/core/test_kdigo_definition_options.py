import easyicu.api as api
from easyicu.api.concepts import load_concepts
from easyicu.scores import kdigo_aki as score
import pandas as pd
import pytest

from easyicu.scores.kdigo_aki import kdigo_creatinine, kdigo_uo

STOCK = "mimic_code_v3_0_1"
STAY = "synthetic-stay"
SUBJECT = "synthetic-subject"
ENTRY = pd.Timestamp("2000-01-01")


def creatinine(history):
    stays = pd.DataFrame(
        {
            "stay_id": [STAY],
            "subject_id": [SUBJECT],
            "intime": [ENTRY],
            "outtime": [ENTRY + pd.Timedelta(days=1)],
        }
    )
    labs = pd.DataFrame(
        [*history, (0, 50912, 3.0)], columns=["charttime", "itemid", "valuenum"]
    )
    labs["charttime"] = ENTRY + pd.to_timedelta(labs.charttime, unit="h")
    labs["subject_id"] = SUBJECT
    return kdigo_creatinine(
        None, history_definition=STOCK, icu_stays=stays, patient_labs=labs
    )


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        pytest.param([(-169, 50912, 0.5), (-168, 50912, 2.0)], 2.0, id="seven-days"),
        pytest.param([(-1, 50912, 2.0), (-2, 50911, 0.5)], 2.0, id="item"),
        pytest.param([(-1, 50912, 150.0), (-2, 50912, 151.0)], 150.0, id="cap"),
        pytest.param([(-1, 50912, 1.0), (-1, 50912, 3.0)], 2.0, id="mean"),
        pytest.param([(-1, 50912, 2.0), (-2, 50912, 0.0)], 2.0, id="positive"),
        pytest.param(
            [(-1, 50912, 149.0), (-1, 50912, 151.0)], 149.0, id="same-time-cap"
        ),
    ],
)
def test_stock_creatinine_history(history, expected):
    frame = creatinine(history)
    assert len(frame) == 1
    assert frame["creat_low_past_7day"].iat[0] == expected
    assert frame["creat_baseline_n_7d"].iat[0] == 1


def urine(times, amounts, spans=None, admission_kg=None):
    frame = pd.DataFrame({"stay_id": STAY, "charttime": times, "urine": amounts})
    weights = pd.DataFrame(spans, columns=["starttime", "endtime", "weight"]).assign(
        stay_id=STAY
    )
    fallback = pd.DataFrame({"stay_id": [STAY], "weight": [admission_kg]})
    return kdigo_uo(
        frame,
        fallback,
        time_unit="hours",
        uo_definition=STOCK,
        weight_durations=weights,
    ).set_index("charttime")


def test_stock_first_row_hour():
    frame = urine(range(7), 50.0, [(0.0, 24.0, 80.0)])
    assert frame.loc[5:6, "uo_rt_6hr"].eq(0.625).all()
    assert frame.loc[:4, "uo_rt_6hr"].isna().all()


def test_stock_tied_weight():
    frame = urine(range(7), 50.0, [(0.0, 24.0, 80.0), (2.0, 2.0, 40.0)])
    assert frame.at[6, "uo_rt_6hr"] == 0.625


def test_stock_converted_fallback():
    frame = urine(range(7), 50.0, [(0.0, 0.0, 1.0)], 180.0 * 0.45359237)
    assert frame.at[6, "uo_rt_6hr"] == 0.6124
    assert bool(frame.at[6, "weight_available"])


def test_stock_six_hour_gate():
    frame = urine([0, 12, 24], 1.0, [(0.0, 30.0, 80.0)])
    assert frame["uo_rt_12hr"].notna().any()
    assert frame["uo_rt_6hr"].isna().all() and frame["aki_stage_uo"].isna().all()


def test_stock_early_zero_and_assessment():
    frame = urine(range(8), 1.0, [(0.0, 24.0, 80.0)])
    assert frame.at[6, "aki_stage_uo"] == 0
    assert frame.at[7, "aki_stage_uo"] == 1
    assert frame.at[6, "uo_assessment_reason"] == "criterion_negative"
    assert bool(frame.at[7, "uo_assessable"])
    assert frame.at[7, "aki_stage_uo_available_at"] == 7


def test_implicit_default():
    events = pd.DataFrame(
        {"stay_id": STAY, "charttime": range(7), "crea": 1.0, "urine": 50.0}
    )
    weight = pd.DataFrame({"stay_id": [STAY], "weight": [80.0]})
    assert kdigo_creatinine(events, time_unit="hours").equals(
        kdigo_creatinine(
            events, time_unit="hours", history_definition="stay_attributed_v1"
        )
    )
    assert kdigo_uo(events, weight, time_unit="hours").equals(
        kdigo_uo(
            events, weight, time_unit="hours", uo_definition="collection_trimmed_v1"
        )
    )


def test_unknown_definition():
    from easyicu.api.concepts import load_concepts

    for name in ("history_definition", "uo_definition"):
        with pytest.raises(ValueError, match="Unknown KDIGO definition"):
            load_concepts("kdigo_aki", **{name: "unknown"})


def test_stock_overlapping_weights():
    with pytest.raises(ValueError):
        urine(range(7), [50.0] * 7, [(0.0, 6.0, 80.0), (5.0, 8.0, 70.0)])


def test_concept_options(monkeypatch, tmp_path):
    stays = pd.DataFrame(
        {
            "stay_id": [STAY],
            "subject_id": [SUBJECT],
            "hadm_id": ["synthetic-admit"],
            "intime": [ENTRY],
            "outtime": [ENTRY + pd.Timedelta(days=1)],
        }
    )
    stays.to_parquet(tmp_path / "icustays.parquet")
    labs = pd.DataFrame(
        {
            "subject_id": SUBJECT,
            "itemid": 50912,
            "valuenum": [1.0, 3.0, 3.0],
            "charttime": ENTRY + pd.to_timedelta([-1, -1, 0], unit="h"),
        }
    )
    weight = pd.DataFrame({"stay_id": [STAY], "weight": [80.0]})
    durations = weight.assign(starttime=0.0, endtime=24.0)
    uo = pd.DataFrame(
        {"stay_id": STAY, "charttime": range(8), "kdigo_urine_input": 1.0}
    )

    def inputs(scope, history, urine):
        assert history and urine
        return None, dict(
            history_inputs=dict(icu_stays=stays, patient_labs=labs),
            weight_durations=durations,
            pounds=pd.Series(dtype=str),
        )

    def components(*, concepts, **kwargs):
        return {"kdigo_urine_input": uo, "weight": weight}.get(
            concepts[0], pd.DataFrame()
        )

    monkeypatch.setattr(score, "stock_inputs_for_path", inputs)
    monkeypatch.setattr(score, "kdigo_component_sources_for_path", lambda *args: None)
    monkeypatch.setattr(api, "load_concepts", components)
    keys = ["kdigo_aki", "kdigo_creat", "kdigo_uo", "creat_low_past_48hr"]
    result = load_concepts(
        keys,
        database="miiv",
        data_path=tmp_path,
        merge=False,
        history_definition=STOCK,
        uo_definition=STOCK,
        r_compatible=False,
    )
    assert result["creat_low_past_48hr"]["creat_low_past_48hr"].dropna().eq(2).any()
    assert result["kdigo_uo"]["kdigo_uo"].eq(1).any()
    assert result["kdigo_aki"]["kdigo_aki"].eq(1).any()
