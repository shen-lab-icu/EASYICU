"""Synthetic witnesses for fixed-union LD5 conformance and opt-in kernels."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.callbacks import ConceptCallbackContext, execute_concept_callback
from easyicu.concept.dose_rate import interval_rates, source_rate_scope
from easyicu.table import ICUTable
from tools.conformance import concepts_d2_ld5 as replay
from tools.conformance.concepts_d2_ld5b import restrict_raw

STAY = "synthetic-stay"
INDEX = "charttime"
HOUR = pd.Timedelta(hours=1)
CLOCK = pd.Timestamp("2000-01-01")
COMPONENTS = (
    "sofa_resp",
    "sofa_coag",
    "sofa_liver",
    "sofa_cardio",
    "sofa_cns",
    "sofa_renal",
)


def chart(key, values, times):
    frame = pd.DataFrame({"stay_id": STAY, INDEX: times, key: values})
    return ICUTable(
        data=frame, id_columns=["stay_id"], index_column=INDEX, value_column=key
    )


def context(key, **kwargs):
    source = SimpleNamespace(config=SimpleNamespace(name="miiv"))
    return ConceptCallbackContext(key, None, HOUR, None, source, [STAY], kwargs)


def callback(key, tables, **kwargs):
    return execute_concept_callback(key, tables, context(key, **kwargs)).data


def si_inputs(sample_hour=2):
    return {
        "abx": chart("abx", [True], [2.0]),
        "samp": chart("samp", [True], [float(sample_hour)]),
    }


def native_pressor(key):
    frame = pd.DataFrame({"stay_id": [STAY, STAY], INDEX: [0.0, 0.5], key: [1.0, 3.0]})
    with source_rate_scope(key, HOUR):
        return interval_rates(
            frame,
            ids=["stay_id"],
            index=INDEX,
            value=key,
            starts=[0.0, 0.5],
            ends=[0.5, 1.0],
        )


def default_frames():
    pafi_inputs = {
        "po2": chart("po2", [90.0, 80.0], [0.0, 3.0]),
        "fio2": chart("fio2", [50.0], [0.0]),
    }
    pafi = execute_concept_callback("pafi", pafi_inputs, context("pafi"))
    respiratory = {
        "pafi": pafi,
        "vent_ind": chart("vent_ind", [True, False], [0.0, 3.0]),
    }
    components = {name: chart(name, [1.0, 2.0], [0.0, 2.0]) for name in COMPONENTS}
    pressors = {
        name: chart(name, [1.0, 2.0], [0.0, 2.0])
        for name in ("epi_rate", "norepi_rate", "dopa_rate", "adh_rate", "phn_rate")
    }
    return {
        "SI": [callback("susp_inf", si_inputs())],
        "NE": [native_pressor(name) for name in ("norepi_rate", "norepi_rate_max")],
        "NEE": [callback("norepi_equiv", pressors)],
        "SOFA_RESP": [pafi.data, callback("sofa_resp", respiratory)],
        "SOFA_TOTAL": [callback("sofa_score", components)],
    }


def synthetic_fingerprints():
    return {
        key: sha256(
            b"".join(
                frame.to_json(orient="table", index=False).encode() for frame in frames
            )
        ).hexdigest()
        for key, frames in default_frames().items()
    }


def raw_events(entries):
    fields = [
        "stay_id",
        "itemid",
        "starttime",
        "endtime",
        "rate",
        "rateuom",
        "patientweight",
    ]
    events = pd.DataFrame(
        [
            (stay, item, CLOCK + lo * HOUR, CLOCK + hi * HOUR, rate, unit, weight)
            for stay, item, lo, hi, rate, unit, weight in entries
        ],
        columns=fields,
    )
    clocks = pd.DataFrame({"stay_id": events["stay_id"].unique(), "intime": CLOCK})
    return events, clocks


def test_wilson_includes_displayed_point_and_suppresses_hidden_errors():
    n = 10**5
    lo, hi = replay.wilson(n, n - 10)
    assert lo <= 99.9 <= hi
    assert replay.wilson(n, n - 1) is None
    assert replay.wilson(90, 40) is None
    suppressed = replay.summary(Counter(n=n, agree=n - 1))
    assert suppressed.startswith("≥98 ")
    assert "[" not in suppressed


def test_fixed_observed_union_and_negative_mismatch():
    keys = pd.Index(
        ["synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d"], name="stay_id"
    )
    ref = pd.Series([1.0, 0.0, None, None], index=keys)
    native = pd.Series([1.0, 1.0, 0.0, None], index=keys)
    trial = pd.Series([1.0, None, None, 1.0], index=keys)
    spec = replay.SPEC["sofa_24h"]
    counts = replay.row_counts(ref, native, trial, spec, None)
    assert (counts["n"], counts["agree"], counts["neg"]) == (3, 1, 1)
    assert (counts["new_only"], counts["abstained"]) == (1, 1)


def test_d1_cutoff_and_onset_tolerance():
    keys = pd.Index(["synthetic-a", "synthetic-b"], name="stay_id")
    series = pd.Series([2.0, 2.0], index=keys)
    onset = replay.SPEC["sep3_onset"]
    assert replay.matching(
        series, series + pd.Series([1.0, 2.0], index=keys), onset
    ).tolist() == [True, False]
    positives = pd.DataFrame(
        {"stay_id": keys, INDEX: [2.0, 4.0], "susp_inf": [True, True]}
    )
    native = replay.d1.first_positive(
        positives,
        "susp_inf",
        (0, 12),
        keys.tolist(),
        los=pd.Series([3.0, 3.0], index=keys),
    )
    assert native.eq(True).tolist() == [True, False]


def test_recorded_rate_guards_change_independent_row_eligibility():
    rows = pd.DataFrame(
        {
            "rate": [0.0, 0.006, 1.0],
            "rateuom": ["mcg/kg/min", "mg/kg/min", "mcg/kg/min"],
            "patientweight": [70, 70, 70],
            "statusdescription": ["FinishedRunning", "FinishedRunning", "Rewritten"],
        }
    )
    guards = replay.recorded_rate_guards(rows)
    assert guards["exclude_rewritten"].tolist() == [True, True, False]
    assert guards["require_positive"].tolist() == [False, True, True]
    assert guards["enforce_bounds"].tolist() == [True, False, True]


def test_native_input_filter_is_scoped_and_keeps_projection():
    rows = pd.DataFrame(
        {"drug": ["synthetic-drug", "synthetic-drug"], "route": ["IV", "OU"]}
    )

    def read(table, columns, *args, **kwargs):
        return rows.loc[:, columns]

    loader = SimpleNamespace(datasource=SimpleNamespace(_load_raw_frame=read))
    restrict_raw(loader, "prescriptions", "route", lambda s: s.eq("IV"))
    restricted = loader.datasource._load_raw_frame("prescriptions", ["drug"])
    unrestricted = loader.datasource._load_raw_frame("unrelated", ["drug"])
    assert (len(restricted), len(unrestricted)) == (1, 2)
    assert list(restricted.columns) == ["drug"]


@pytest.mark.skip(
    reason="parked proposal K-SI: not in product; evaluated in lane D harness only"
)
def test_susp_inf_opt_in_discriminates_ties_and_keeps_outer_bound():
    strict = {"susp_inf_definition": "strict_pair_order_v1"}
    assert len(callback("susp_inf", si_inputs())) > 0
    assert callback("susp_inf", si_inputs(), **strict).empty
    assert len(callback("susp_inf", si_inputs(26), **strict)) > 0
    assert len(callback("susp_inf", si_inputs(-70), **strict)) > 0
    assert callback("susp_inf", si_inputs(27), **strict).empty
    with pytest.raises(ValueError):
        callback("susp_inf", si_inputs(), susp_inf_definition="synthetic-unknown")
    with pytest.raises(ValueError):
        callback("susp_inf", si_inputs(), **strict, si_mode="abx")
    with pytest.raises(ValueError):
        callback("susp_inf", si_inputs(), **strict, abx_min_days=2)


@pytest.mark.skipif(
    find_spec("easyicu.concept.recorded_norepi") is None,
    reason="recorded_norepi module unavailable",
)
def test_recorded_norepi_reduces_only_valid_positive_overlap_without_native_bounds():
    from easyicu.concept.recorded_norepi import recorded_norepi_peak

    events, clocks = raw_events(
        [
            ("synthetic-a", 221906, -1, 1, 0.01, "mg/kg/min", 70),
            ("synthetic-a", 221906, 2, 3, 0.5, "mg/kg/min", 1),
            ("synthetic-a", 221906, 2, 2, 99.0, "mcg/kg/min", 70),
            ("synthetic-a", 221906, 24, 25, 99.0, "mcg/kg/min", 70),
            ("synthetic-a", 221906, -1, 0, 99.0, "mcg/kg/min", 70),
            ("synthetic-b", 221906, 1, 2, 0.0, "mcg/kg/min", 70),
            ("synthetic-c", 221906, 1, 2, 0.5, "mg/kg/min", 1),
        ]
    )
    peak = recorded_norepi_peak(events, clocks)
    assert tuple(peak) == (10.0, 0.0, 0.5)


def test_nee_zero_weight_item_set_factor_and_temporal_reduction():
    if find_spec("easyicu.concept.interval_nee") is None:
        pytest.skip("norepi_equiv_definition option unavailable")

    from easyicu.concept import ConceptDefinition, ConceptDictionary, ConceptResolver
    from easyicu.concept.interval_nee import KEY

    if KEY != "norepi_equiv_interval_v1":
        pytest.skip("norepi_equiv_definition does not support norepi_equiv_interval_v1")

    events, clocks = raw_events(
        [
            ("synthetic-a", 221906, 0, 0.5, 1.0, "mcg/kg/min", 70),
            ("synthetic-a", 221662, 0.5, 1, 150.0, "mcg/kg/min", 70),
            ("synthetic-a", 221749, 0, 1, 100.0, "mcg/min", 0),
            ("synthetic-b", 229630, 0, 1, 10.0, "mcg/kg/min", 70),
            ("synthetic-c", 221749, 0, 1, 100.0, "mcg/min", 0),
        ]
    )

    def load_table(table, *, columns, filters):
        frame = {"inputevents": events, "icustays": clocks}[table]
        return ICUTable(frame.loc[:, columns], id_columns=["stay_id"])

    source = SimpleNamespace(config=SimpleNamespace(name="miiv"), load_table=load_table)
    definition = ConceptDefinition(name="norepi_equiv", sources=[])
    resolver = ConceptResolver(ConceptDictionary({"norepi_equiv": definition}))
    result = resolver.load_concepts(
        ["norepi_equiv"],
        source,
        norepi_equiv_definition=KEY,
        merge=False,
        _skip_concept_cache=True,
    )
    peak = result.set_index("stay_id")["norepi_equiv"]
    assert peak["synthetic-a"] == 1.0
    assert peak["synthetic-b"] == 1.0
    assert "synthetic-c" not in peak


@pytest.mark.skip(
    reason="parked proposal standalone exposure aliases (norepi_rate_recorded_v301 and norepi_equiv_interval_v1): "
    "not in product; evaluated in lane D harness only"
)
def test_exposure_options_refuse_other_database():
    for key in ("norepi_rate_recorded_v301", "norepi_equiv_interval_v1"):
        ctx = replace(
            context(key),
            data_source=SimpleNamespace(config=SimpleNamespace(name="eicu")),
        )
        with pytest.raises(ValueError):
            execute_concept_callback(key, {}, ctx)


@pytest.mark.skip(
    reason="parked proposal SOFA options (fio2_4h_v1 and complete_components_v1): "
    "not in product; evaluated in lane D harness only"
)
def test_sofa_options_change_only_declared_input_or_missingness():
    pafi_inputs = {
        "po2": chart("po2", [90.0], [3.0]),
        "fio2": chart("fio2", [50.0], [0.0]),
    }
    native = callback("pafi", pafi_inputs)
    trial = callback("pafi", pafi_inputs, sofa_resp_pf="fio2_4h_v1")
    assert native["pafi"].count() < trial["pafi"].count()
    with pytest.raises(ValueError):
        callback("pafi", pafi_inputs, sofa_resp_pf="synthetic-unknown")
    with pytest.raises(ValueError):
        callback("pafi", pafi_inputs, sofa_resp_pf="fio2_4h_v1", match_win=3)

    components = {name: chart(name, [1.0], [0.0]) for name in COMPONENTS[:-1]}
    assert callback("sofa_score", components)["sofa"].notna().any()
    assert (
        callback("sofa_score", components, sofa_missing="complete_components_v1")[
            "sofa"
        ]
        .isna()
        .all()
    )
    with pytest.raises(ValueError):
        callback("sofa_score", components, sofa_missing="synthetic-unknown")


if __name__ == "__main__":
    try:
        for name, digest in synthetic_fingerprints().items():
            print(name, digest)
    except BaseException as error:
        print(type(error).__name__)
        raise SystemExit(1) from None
