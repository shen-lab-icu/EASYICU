import pandas as pd
import pytest

from easyicu.api import load_concept_cached, load_concepts

PIN = "crrt_only"


@pytest.fixture
def records(tmp_path):
    origin = pd.Timestamp("2100-01-01")
    ids = {"stay_id": 101, "hadm_id": 10, "subject_id": 1}
    charts = pd.DataFrame(
        {"itemid": [227290, 224146, 227290], "value": ["CVVH", "Discontinued", None]}
    ).assign(charttime=pd.date_range(origin + pd.Timedelta("1h"), periods=3, freq="h"))
    procedures = pd.DataFrame(
        [(225441, origin, origin + pd.Timedelta("30min"), 1, "Finished")],
        columns="itemid starttime endtime value statusdescription".split(),
    )
    for name, frame in {
        "icustays": pd.DataFrame([ids]).assign(
            intime=origin, outtime=origin + pd.Timedelta(days=1)
        ),
        "chartevents": charts.assign(**ids, valuenum=float("nan"), valueuom=""),
        "procedureevents": procedures.assign(**ids),
        "outputevents": pd.DataFrame([ids]).assign(
            itemid=226559,
            charttime=origin + pd.Timedelta(hours=3),
            value=30.0,
            valueuom="mL",
        ),
    }.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    return tmp_path


def test_scoped_child_and_parent_on_a_warm_broad_cache(records):
    child, root = "acute_rrt_input", "kdigo_aki"
    options = dict(patient_ids=[101], verbose=False, r_compatible=False)

    def cached(key, variant=None):
        versions = {key: variant} if variant else None
        return load_concept_cached(
            key, "miiv", records, definition_versions=versions, **options
        )

    assert cached(child)[child].sum() == 2
    assert cached(root)["aki_stage_reference"].eq(3).sum() == 2
    assert cached(child, PIN)[child].tolist() == [True, False]
    pinned = cached(root, PIN)
    assert pinned["aki_stage_rrt_reference"].dropna().tolist() == [3, 0]
    assert pinned["aki_stage_rrt_reference"].isna().sum() == 1
    assert pinned["aki_stage_reference"].isna().sum() == 1


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    ("database", "version", "options", "error"),
    [
        ("miiv_demo", PIN, {}, "Unsupported database|MIMIC-IV"),
        ("miiv", "bad_crrt", {}, "selectable versions"),
        ("miiv", PIN, {"rrt_definition": "broad"}, "conflicts with rrt_definition"),
    ],
)
def test_invalid_crrt_pin(tmp_path, cached, database, version, options, error):
    with pytest.raises(ValueError, match=error):
        load = load_concept_cached if cached else load_concepts
        source = {"source" if cached else "database": database}
        request = {"patient_ids": [], "definition_versions": {"kdigo_aki": version}}
        load("kdigo_aki", data_path=tmp_path, **source, **request, **options)


@pytest.mark.parametrize("columnless", [False, True])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("key", ["acute_rrt_input", "kdigo_aki"])
def test_unavailable_chart_source(records, key, cached, columnless):
    chart = records / "chartevents.parquet"
    chart.unlink()
    if columnless:
        pd.DataFrame().to_parquet(chart, index=False)
    load = load_concept_cached if cached else load_concepts
    source = {"source" if cached else "database": "miiv"}
    availability = {}
    options = dict(patient_ids=[101], verbose=False, r_compatible=False)
    options.update(availability_sink=availability, definition_versions={key: PIN})
    result = load(key, data_path=records, **source, **options)
    if key == "acute_rrt_input":
        assert result.empty
        assert availability[key].reason == "source_unavailable"
        assert availability[key].missing_tables == ("chartevents",)
    else:
        assert not result.empty
        assert result["aki_stage_rrt_reference"].isna().all()
        assert result["aki_stage_reference"].isna().all()
        assert result["aki_reference_ascertainment"].eq("indeterminate").all()


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("missing_column", ["itemid", "charttime", "stay_id"])
def test_partial_chart_schema_is_unavailable(records, cached, missing_column):
    chart = records / "chartevents.parquet"
    pd.read_parquet(chart).drop(columns=missing_column).to_parquet(chart)
    load = load_concept_cached if cached else load_concepts
    source = {"source" if cached else "database": "miiv"}
    availability = {}
    for key in ("acute_rrt_input", "kdigo_aki"):
        result = load(
            key,
            data_path=records,
            **source,
            patient_ids=[101],
            r_compatible=False,
            definition_versions={key: PIN},
            availability_sink=availability,
            verbose=False,
        )
        if key == "acute_rrt_input":
            assert result.empty
        else:
            assert len(result)
            assert result["aki_stage_rrt_reference"].isna().all()
            assert result["aki_stage_reference"].isna().all()
            assert result["aki_reference_ascertainment"].eq("indeterminate").all()

    for key in ("acute_rrt_input", "weight", "crrt_mode_input"):
        assert availability[key].reason == "source_unavailable"
        assert "chartevents" in availability[key].missing_tables
