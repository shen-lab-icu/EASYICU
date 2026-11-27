"""Synthetic conformance fixtures for the D1 definition corrections."""

from types import SimpleNamespace

import pandas as pd
import pyarrow as pa

from easyicu.api import extraction
from easyicu.concept import ConceptResolver
from easyicu.concept.callback_apply import _apply_callback
from easyicu.concept.callbacks import (
    _as_icutbl,
    _callback_bmi,
    _callback_cvp_artefact_filter,
)
from easyicu.concept.definition_identity import resolve_definition_id
from easyicu.config import load_src_cfg
from easyicu.datasource import ICUDataSource
from easyicu.resources import load_dictionary


def test_bmi_declared_limits_match_the_unchanged_callback():
    bmi = load_dictionary(source_name="eicu_demo").get("bmi")
    assert resolve_definition_id("bmi") == "bmi@v2"
    assert (bmi.minimum, bmi.maximum) == (10, 100)

    weights = [8.0, 9.0, 10.0, 70.0, 71.0, 100.0, 101.0]
    tables = {
        key: _as_icutbl(
            pd.DataFrame({"stub_key": range(len(weights)), key: values}),
            id_columns=["stub_key"],
            index_column=None,
            value_column=key,
        )
        for key, values in {"height": [100.0] * len(weights), "weight": weights}.items()
    }
    # The release callback already included both endpoints.
    assert _callback_bmi(tables, None).data["bmi"].tolist() == [10.0, 70.0, 71.0, 100.0]


def test_bmi_native_export_preserves_release_bytes():
    frame = pd.DataFrame({"bmi": [7.0, 8.0, 9.0, 10.0, 70.0, 71.0, 100.0]})
    expected = pd.DataFrame({"bmi": [None, 8.0, 9.0, 10.0, 70.0, None, None]})
    dictionary = load_dictionary(source_name="eicu_demo")
    extraction._enforce_native_export_concept_bounds(
        frame, requested_concepts=["bmi"], dictionary=dictionary
    )
    assert (
        pa.ipc.serialize_pandas(frame).to_pybytes()
        == pa.ipc.serialize_pandas(expected).to_pybytes()
    )


def test_aumc_linked_cvp_retains_an_inclusive_lower_band():
    dictionary = load_dictionary(source_name="aumc")
    direct, linked = dictionary.get("cvp_raw").sources["aumc"]
    readings = pd.DataFrame({"cvp_raw": [-6.0, -5.0, 0.0, 1.0, 8.0]})
    raw = _apply_callback(readings.copy(), linked, "cvp_raw")["cvp_raw"]
    # The archived linked channel retained only 1 and 8 from this fixture.
    assert raw.dropna().tolist() == [-5.0, 0.0, 1.0, 8.0]
    unlinked = _apply_callback(readings.copy(), direct, "cvp_raw")["cvp_raw"]
    assert unlinked.tolist() == readings["cvp_raw"].tolist()

    inputs = {
        "cvp_raw": _as_icutbl(
            pd.DataFrame(
                {
                    "stub_key": ["synthetic"] * len(raw),
                    "clock": range(len(raw)),
                    "cvp_raw": raw,
                }
            ),
            id_columns=["stub_key"],
            index_column="clock",
            value_column="cvp_raw",
        ),
    }
    ctx = SimpleNamespace(
        concept_name="cvp",
        data_source=SimpleNamespace(config=SimpleNamespace(name="aumc")),
        resolver=None,
    )
    clean = _callback_cvp_artefact_filter(inputs, ctx).data["cvp"]
    ctx.concept_name = "cvp_qc"
    quality = _callback_cvp_artefact_filter(inputs, ctx).data["cvp_qc"]
    assert clean.dropna().tolist() == [-5.0, 0.0, 1.0, 8.0]
    assert quality.tolist().count("kept") == 4
    assert all(
        resolve_definition_id(key) == f"{key}@v2"
        for key in ("cvp_raw", "cvp", "cvp_qc")
    )


def test_eicu_demo_death_selector_and_native_export_use_hospital_discharge(tmp_path):
    dictionary = load_dictionary(source_name="eicu_demo")
    pd.DataFrame(
        {
            "patientunitstayid": [1],
            "patienthealthsystemstayid": [1],
            "uniquepid": ["synthetic"],
            "unitvisitnumber": [1],
            "hospitaladmitoffset": [-60],
            "unitdischargeoffset": [8 * 60],
            "hospitaldischargeoffset": [48 * 60],
            "hospitaldischargestatus": ["Expired"],
        }
    ).to_parquet(tmp_path / "patient.parquet", index=False)
    source = ICUDataSource(
        load_src_cfg("eicu_demo"), base_path=tmp_path, enable_cache=False
    )
    result = ConceptResolver(dictionary, cache_dir=tmp_path / "cache").load_concepts(
        ["death"],
        source,
        merge=False,
        verbose=False,
        r_compatible=False,
        concept_workers=1,
    )["death"]
    assert result.data[result.index_column].tolist() == [48.0]
    frame = result.data.rename(columns={result.index_column: "charttime"})
    published = extraction._canonicalise_native_export_frame(
        frame,
        module="outcome",
        requested_concepts=["death"],
        dictionary=dictionary,
        database="eicu_demo",
    )
    published, _ = extraction._enforce_native_export_time_axis(
        published,
        module="outcome",
        stay_time_upper_bounds={1: 32.0},
        database="eicu_demo",
    )
    assert published["death_time"].tolist() == [48.0]
