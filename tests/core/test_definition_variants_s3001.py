import pandas as pd
import pytest

from easyicu.api import load_concept_cached, load_concepts
from easyicu.api.concepts import (
    registered_definition_versions,
    resolve_definition_versions,
)
from easyicu.concept.callbacks import ConceptCallbackContext, _callback_sep3
from easyicu.table import ICUTable

VERSION = "mimic_code_v3_0_1"
VARIANTS = {
    "sep3": VERSION,
    "kdigo_aki": VERSION + "_crrt",
    "age": "raw_anchor_age",
}


@pytest.fixture
def source(tmp_path):
    origin = pd.Timestamp("2100-01-01")
    hour = pd.Timedelta(hours=1)
    identifiers = {"stay_id": 1, "subject_id": 2, "hadm_id": 3}
    tables = {
        "icustays": pd.DataFrame(
            [dict(identifiers, intime=origin, outtime=origin + 48 * hour)]
        ),
        "admissions": pd.DataFrame(
            [dict(identifiers, admittime=origin, dischtime=origin + 48 * hour)]
        ),
        "patients": pd.DataFrame(
            [{"subject_id": 2, "anchor_age": 55, "anchor_year": origin.year - 2}]
        ),
        "labevents": pd.DataFrame(
            [
                dict(
                    identifiers,
                    itemid=50912,
                    valuenum=1.0,
                    valueuom="mg/dL",
                    charttime=origin,
                ),
            ]
        ),
        "chartevents": pd.DataFrame(
            [
                dict(
                    identifiers,
                    itemid=227290,
                    value="CVVH",
                    charttime=origin + hour,
                    valuenum=None,
                    valueuom=None,
                ),
                dict(
                    identifiers,
                    itemid=226512,
                    value="70",
                    charttime=origin,
                    valuenum=70.0,
                    valueuom="kg",
                ),
            ]
        ),
    }
    for name, frame in tables.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    return tmp_path


def load(key, data, pinned, cached, source="miiv", **kwargs):
    versions = {key: VARIANTS[key]} if pinned else None
    if source == "miiv_demo" and not pinned:
        source = "miiv"
    options = dict(
        definition_versions=versions,
        patient_ids=[1],
        verbose=False,
        r_compatible=False,
        **kwargs,
    )
    if cached:
        return load_concept_cached(key, source, data, align_time=False, **options)
    return load_concepts(key, database=source, data_path=data, **options)


@pytest.mark.parametrize("source_name", ["miiv", "miiv_demo"])
@pytest.mark.parametrize("first", [False, True])
def test_warm_cache_keeps_variant_and_default_values_separate(
    source, first, source_name
):
    key = "age"
    results = {
        pinned: load(key, source, pinned, True, source_name)[key]
        for pinned in (first, not first)
    }
    expected = {False: [57], True: [55]}
    for pinned, series in results.items():
        assert series.dropna().tolist() == expected[pinned]


@pytest.mark.parametrize("source_name", ["miiv", "miiv_demo"])
@pytest.mark.parametrize("key, version", VARIANTS.items())
def test_discovery_cites_the_reference(key, version, source_name):
    reference = registered_definition_versions(key, source_name)[version]["reference"]
    assert "c7e07560" in reference
    assert ".sql" in reference
    assert version not in registered_definition_versions(key, "eicu")


@pytest.mark.parametrize(
    "key, conflict",
    [
        ("age", {"raw_age": False}),
        ("sep3", {"si_window": "first"}),
        ("kdigo_aki", {"rrt_definition": "broad"}),
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_rejects_cross_source_and_conflicts_before_access(
    tmp_path, monkeypatch, key, conflict, cached
):
    def fail_scan(*args, **kwargs):
        pytest.fail("definition validation must precede a source scan")

    monkeypatch.setattr("easyicu.api.concepts._get_global_loader", fail_scan)
    with pytest.raises(ValueError):
        load(key, tmp_path / "absent", True, cached, source="eicu")
    with pytest.raises(ValueError, match="conflicts"):
        load(key, tmp_path / "absent", True, cached, **conflict)


@pytest.mark.parametrize("cached", [False, True])
def test_lactate_has_no_variant(tmp_path, cached):
    options = dict(data_path=tmp_path, definition_versions={"lact": VERSION})
    with pytest.raises(ValueError, match=r"(?i)version.*lact|lact.*version"):
        if cached:
            load_concept_cached("lact", source="miiv", **options)
        else:
            load_concepts("lact", database="miiv", **options)
    for source_name in ("miiv", "miiv_demo"):
        assert not registered_definition_versions("lact", source_name)


def test_sep3_absolute_sofa_and_later_suspicion():
    def table(name, times, values):
        return ICUTable(
            pd.DataFrame(
                {"stay_id": [1] * len(times), "charttime": times, name: values}
            ),
            id_columns=["stay_id"],
            index_column="charttime",
            value_column=name,
        )

    tables = {
        "sofa": table("sofa", [0, 80], [2, 2]),
        "susp_inf": table("susp_inf", [30, 80], [True, True]),
    }
    options = {}
    resolve_definition_versions({"sep3": VERSION}, options)
    assert _callback_sep3(
        tables,
        ConceptCallbackContext("sep3", "ts_tbl", None, None, None, None, options),
    ).data["sep3"].tolist() == [True]
    assert _callback_sep3(
        tables, ConceptCallbackContext("sep3", "ts_tbl", None, None, None, None, {})
    ).data.empty


@pytest.mark.parametrize("source_name", ["miiv", "miiv_demo"])
@pytest.mark.parametrize("cached", [False, True])
def test_kdigo_composes_the_stock_inputs_with_exact_crrt(source, source_name, cached):
    baseline = load("kdigo_aki", source, False, cached, source_name)
    pinned = load("kdigo_aki", source, True, cached, source_name)
    assert pinned["kdigo_aki"].dropna().tolist() == [0, 3]
    assert "aki_stage_reference" in baseline


def test_reference_stage_projections_live_outside_shared_scores():
    import ast
    import inspect

    from easyicu.scores import kdigo_aki, sepsis

    for score in (sepsis.sep3, kdigo_aki.kdigo_creatinine, kdigo_aki.kdigo_stages):
        tree = ast.parse(inspect.getsource(score))
        assert not any(
            isinstance(node, ast.Constant)
            and node.value in {"mimic_code", "suspected_infection_time", "aki_stage_mimic", "aki_stage_creat_mimic"}
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
        assert all(arg.arg != "reference_variant" for arg in tree.body[0].args.args)
