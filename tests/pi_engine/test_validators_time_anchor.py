"""Synthetic X212 coverage through the registered, guarded timing tool."""

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch

_EXPOSURE = "custom:signal"
_VIEWS = {
    _EXPOSURE: "primary_exposure",
    "time_anchor:operational_definition": "operational_definition",
    "time_anchor:observation_window": "observation_window",
}
_RESULTS = "results/result_tables.json"


@pytest.fixture
def timing(tmp_path):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )

    def run(
        windows, *, origin="ICU admission", exposures=(_EXPOSURE,), from_records=False
    ):
        result = dispatch(
            "pe_results_record",
            {
                "question": "Assess the synthetic signal.",
                "database": "miiv",
                "definitions": [{"role": "exposure", "key": key} for key in exposures],
            },
            ctx,
        )
        assert (result["status"], result["guard"]) == ("ok", "passed")
        return dispatch(
            "pe_validators_timing",
            {"time_zero": origin, "windows": windows, "from_records": from_records},
            ctx,
        )

    return run, tmp_path, ctx


@pytest.fixture
def windows():
    return {
        key: {"origin": "admission", "start_hours": -4, "end_hours": 0}
        for key in _VIEWS
    }


def _errors(result):
    assert (result["status"], result["guard"]) == ("ok", "passed")
    return {
        (item["code"], item["location"])
        for item in result["data"]["findings"]
        if item["severity"] == "error" and item["finding_class"] == "integrity"
    }


@pytest.mark.parametrize("key", list(_VIEWS), ids=list(_VIEWS.values()))
def test_each_view_mismatch_blocks(timing, windows, key):
    run, _, _ = timing
    windows[key]["origin"] = "Hospital Admission"
    assert _errors(run(windows)) == {
        ("time_anchor_mismatch", f"timing.windows.{_VIEWS[key]}")
    }


def test_agreeing_anchors_pass(timing, windows):
    run, _, _ = timing
    windows[_EXPOSURE]["origin"] = "  ICU-Admission "
    windows["time_anchor:observation_window"]["origin"] = "icu_admission"
    result = run(dict(reversed(list(windows.items()))))
    assert _errors(result) == set()
    assert result["data"]["findings"] == []


@pytest.mark.parametrize("origin", ["_admission_", " -\tAdmission_ - "])
def test_surrounding_separators_preserve_admission_alias(timing, windows, origin):
    run, _, _ = timing
    windows["time_anchor:operational_definition"]["origin"] = origin
    result = run(windows)
    assert _errors(result) == set()
    assert result["data"]["findings"] == []


@pytest.mark.parametrize("key", list(_VIEWS), ids=list(_VIEWS.values()))
@pytest.mark.parametrize("blank", [False, True], ids=["absent", "blank"])
def test_unavailable_view_blocks(timing, windows, key, blank):
    run, _, _ = timing
    if blank:
        windows[key]["origin"] = " _- "
    else:
        del windows[key]
    assert _errors(run(windows)) == {
        ("evidence_unavailable", f"timing.windows.{_VIEWS[key]}")
    }


def test_empty_operational_origin_names_missing_view(timing, windows):
    run, _, _ = timing
    windows["time_anchor:operational_definition"]["origin"] = ""
    result = run(windows)
    assert _errors(result) == {
        ("evidence_unavailable", "timing.windows.operational_definition")
    }
    [finding] = result["data"]["findings"]
    assert "operational definition" in finding["message"]


@pytest.mark.parametrize("from_records", [False, True], ids=["declared", "recorded"])
@pytest.mark.parametrize(
    ("primary_origin", "primary_code"),
    [
        (None, "evidence_unavailable"),
        ("admission", None),
        ("hospital admission", "time_anchor_mismatch"),
    ],
    ids=["missing", "matching", "mismatched"],
)
def test_missing_reserved_views_still_check_exposure(
    timing, primary_origin, primary_code, from_records
):
    run, _, _ = timing
    windows = {}
    if primary_origin is not None:
        windows[_EXPOSURE] = {
            "origin": primary_origin,
            "start_hours": -4,
            "end_hours": 0,
        }
    expected = {
        ("evidence_unavailable", "timing.windows.operational_definition"),
        ("evidence_unavailable", "timing.windows.observation_window"),
    }
    if primary_code is not None:
        expected.add((primary_code, "timing.windows.primary_exposure"))
    assert _errors(run(windows, from_records=from_records)) == expected


@pytest.mark.parametrize("origin", ["", "   "], ids=["empty", "whitespace"])
def test_unavailable_study_origin_blocks(timing, windows, origin):
    run, _, _ = timing
    assert _errors(run(windows, origin=origin)) == {
        ("evidence_unavailable", "timing.time_zero")
    }


@pytest.mark.parametrize("exposures", [(), (_EXPOSURE, "custom:another_signal")])
def test_requires_unambiguous_primary_exposure(timing, windows, exposures):
    run, _, _ = timing
    assert _errors(run(windows, exposures=exposures)) == {
        ("evidence_unavailable", "timing.windows.primary_exposure"),
    }


def test_reversed_observation_window_blocks(timing, windows):
    run, _, _ = timing
    windows["time_anchor:observation_window"]["end_hours"] = -5
    assert _errors(run(windows)) == {
        ("invalid_time_window", "timing.windows.observation_window")
    }


@pytest.mark.parametrize(
    "invalid", [None, {}, {"origin": False, "start_hours": -4, "end_hours": 0}]
)
def test_malformed_window_is_a_typed_argument_error(timing, windows, invalid):
    run, _, _ = timing
    windows["time_anchor:observation_window"] = invalid
    assert run(windows)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize("raw", [None, "{"], ids=["missing", "truncated"])
def test_unreadable_results_are_a_typed_finding(timing, raw):
    _, workspace, ctx = timing
    path = workspace / _RESULTS
    path.parent.mkdir(exist_ok=True)
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    assert _errors(dispatch("pe_validators_timing", {}, ctx)) == {
        ("results_unreadable", _RESULTS)
    }
