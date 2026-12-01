import pandas as pd
import pytest

from easyicu.api import load_concept_cached, load_concepts
from easyicu.table import ICUTable

from . import test_definition_variants_s3001 as definition_fixtures
from . import test_kdigo_crrt_only as crrt_fixtures
from .test_definition_variants_s3001 import VARIANTS, load
from .test_mimic_code_sepsis_variant import HOUR, ORIGIN, write

source, records = definition_fixtures.source, crrt_fixtures.records


def add_labs(source, events):
    write(
        source,
        "labevents",
        pd.DataFrame(
            {
                "subject_id": 2,
                "hadm_id": 88,
                "itemid": [item for _, _, item in events],
                "charttime": [ORIGIN + h * HOUR for h, _, _ in events],
                "valuenum": [value for _, value, _ in events],
                "valueuom": "mg/dL",
            }
        ),
    )


def test_reference_creatinine_native_history(source):
    add_labs(
        source,
        [(-48, 3.6, 50912), (-48, 4, 50912), (-48, 0.1, 52546), (0, 4.2, 50912)],
    )
    stage = load("kdigo_aki", source, True, False).set_index("charttime")["kdigo_aki"]
    assert stage.loc[[-48, 0]].tolist() == [0, 1]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("baseline", [0.0, -1.0])
def test_reference_creatinine_keeps_nonpositive_history(source, cached, baseline):
    add_labs(source, [(-24, baseline, 50912), (0, 1.0, 50912)])
    stage = load("kdigo_aki", source, True, cached).set_index("charttime")["kdigo_aki"]
    assert stage.loc[stage.index.isin([-24, 0])].to_dict() == {-24: 0, 0: 3}


@pytest.mark.parametrize("cached", [False, True])
def test_reference_crrt_mode_and_off_at_same_time(source, cached):
    charts = pd.read_parquet(source / "chartevents.parquet")
    off = charts.iloc[[0]].assign(itemid=224146, value="Discontinued")
    later_off = off.assign(charttime=ORIGIN + 3 * HOUR)
    write(source, "chartevents", pd.concat([charts, off, later_off]))
    add_labs(source, [(0, 1.0, 50912), (7, 1.0, 50912), (8, 1.0, 50912)])
    result = load("kdigo_aki", source, True, cached)
    assert result[["charttime", "kdigo_aki", "aki_stage_smoothed"]].values.tolist() == [
        [0, 0, 0],
        [1, 3, 3],
        [7, 0, 3],
        [8, 0, 0],
    ]


def add_urine(source, hours):
    write(
        source,
        "outputevents",
        pd.DataFrame(
            {
                "stay_id": 1,
                "subject_id": 2,
                "hadm_id": 3,
                "itemid": 226559,
                "charttime": [ORIGIN + h * HOUR for h in hours],
                "value": 0.0,
                "valueuom": "mL",
            }
        ),
    )


def test_reference_anuria_and_six_hour_rate_guard(source):
    add_urine(source, [*range(1, 13), 24, 25])
    stage = load("kdigo_aki", source, True, False).set_index("charttime")["kdigo_aki"]
    assert stage.loc[[6, 11, 12, 24, 25]].tolist() == [0, 1, 3, 0, 0]


def test_native_union_zero_and_smoothing(source):
    charts = pd.read_parquet(source / "chartevents.parquet")
    off = charts.iloc[[0]].assign(
        itemid=224146, value="Discontinued", charttime=ORIGIN + 2 * HOUR
    )
    write(source, "chartevents", pd.concat([charts, off]))
    add_urine(source, [3, 7, 8])
    stages = load("kdigo_aki", source, True, False).set_index("charttime")
    assert stages.index.tolist() == [0, 1, 3, 7, 8]
    assert stages.kdigo_aki.tolist() == [0, 3, 0, 0, 1]
    assert stages.aki_stage_smoothed.tolist() == [0, 3, 3, 3, 1]


@pytest.mark.parametrize("cached", [False, True])
def test_subject_smoothing_under_stay_selection(source, cached):
    for table, clocks in (
        ("icustays", ["intime", "outtime"]),
        ("admissions", ["admittime", "dischtime"]),
    ):
        original = pd.read_parquet(source / f"{table}.parquet")
        sibling = original.assign(stay_id=4, hadm_id=5)
        sibling[clocks] += 96 * HOUR
        write(source, table, pd.concat([original, sibling]))
    charts = pd.read_parquet(source / "chartevents.parquet")
    write(
        source,
        "chartevents",
        charts.assign(stay_id=4, hadm_id=5, charttime=charts.charttime + 96 * HOUR),
    )
    add_labs(source, [(2, 1, 50912)])
    for ids, options in (
        ([1], {}),
        (None, {"limit": 1, "sample_strategy": "sorted"}),
        ([1, 4], {}),
        ([1, 4], {"batch_size": 1}),
    ):
        options["definition_versions"] = {"kdigo_aki": VARIANTS["kdigo_aki"]}
        result = load_records(source, "kdigo_aki", cached, patient_ids=ids, **options)
        assert set(result.stay_id) == set(ids or [1])
        columns = ["charttime", "kdigo_aki", "aki_stage_smoothed"]
        selected = result.loc[result.stay_id.eq(1), columns]
        assert selected.values.tolist() == [[2, 0, 3]]


def load_records(records, keys, cached, patient_ids=(101,), **kwargs):
    options = dict(patient_ids=patient_ids, verbose=False, r_compatible=False, **kwargs)
    if cached:
        return load_concept_cached(keys, "miiv", records, align_time=False, **options)
    return load_concepts(keys, database="miiv", data_path=records, **options)


def frame(result):
    return result.data if isinstance(result, ICUTable) else result


@pytest.mark.parametrize("cached", [False, True])
def test_mixed_request_keeps_scoped_rrt_values(records, cached):
    chart = pd.read_parquet(records / "chartevents.parquet")
    add_labs(records, [(0, 1, 50912)])
    write(records, "chartevents", chart.iloc[1:])
    key = "kdigo_aki"
    pins = {key: VARIANTS[key]}
    alone = load_records(records, key, cached, definition_versions=pins)
    mixed = load_records(
        records, [key, "rrt"], cached, definition_versions=pins, merge=False
    )
    pd.testing.assert_frame_equal(alone, mixed[key])
    assert frame(mixed["rrt"]).rrt.any()
    assert not mixed[key][key].eq(3).any()


@pytest.mark.parametrize("cached", [False, True])
def test_missing_chart_scope_keeps_broad_schema(records, cached):
    (records / "chartevents.parquet").unlink()
    key = "kdigo_aki"
    alone = load_records(records, "rrt", cached)
    foreign = load_records(
        records, "rrt", cached, definition_versions={key: "crrt_only"}
    )
    plain = load_records(records, ["rrt"], cached, merge=False)
    mixed = load_records(
        records,
        [key, "rrt"],
        cached,
        definition_versions={key: "crrt_only"},
        merge=False,
    )
    pd.testing.assert_frame_equal(alone, foreign)
    pd.testing.assert_frame_equal(frame(plain["rrt"]), frame(mixed["rrt"]))


def test_warm_missing_chart_preserves_receipt(records, tmp_path):
    (records / "chartevents.parquet").unlink()
    key = "acute_rrt_input"
    cache_dir = tmp_path / "cache"
    options = dict(definition_versions={key: "crrt_only"}, cache_dir=cache_dir)
    assert load_records(records, key, True, **options).empty
    assert list(cache_dir.glob("*.parquet"))
    for _ in range(2):
        sink = {}
        result = load_records(records, key, True, availability_sink=sink, **options)
        assert result.empty
        assert sink[key].reason == "source_unavailable"
