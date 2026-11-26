import pytest
from test_g4_builder_options import synthetic as window_source  # noqa: F401
from test_g4b_assessable_negative import synthetic as absence_source  # noqa: F401
from easyicu.pi_engine import tools_data
from easyicu.pi_engine.registry import dispatch


def _build(ctx, **options):
    params = {"name": "landmark", "concepts": [{"key": "age"}], "landmark_hours": 24}
    return dispatch("pe_data_build_table", params | options, ctx)


@pytest.mark.parametrize("landmark", [None, 24])
def test_los_min_hours_requires_landmark(window_source, landmark):  # noqa: F811
    ctx, _ = window_source
    result = _build(ctx, landmark_hours=landmark, population={"los_min_hours": 25})
    assert (result["status"], result["error_code"]) == ("error", "pe_landmark_los")
    assert result["guard"] == "passed" and result["files"] == []


@pytest.mark.parametrize("key", ["los_icu", "mort_28d"])
def test_stay_outcome_in_concepts_refused(window_source, key):  # noqa: F811
    ctx, _ = window_source
    result = _build(ctx, concepts=[{"key": key}])
    assert result["error_code"] == "pe_landmark_window" and result["files"] == []
    assert result["status"] == "error" and result["data"]["column"] == key


def test_outcome_in_criteria_refused_before_extraction(window_source, monkeypatch):  # noqa: F811
    ctx, _ = window_source
    monkeypatch.setattr(tools_data, "_select_stays", lambda *args: pytest.fail("extraction began"))
    window = {"start_hours": 0, "end_hours": 24}
    criterion = dict(action="include", key="los_icu", window=window, missing_policy="exclude")
    result = _build(ctx, population={"criteria": [criterion]})
    assert result["error_code"] == "pe_criterion_window" and result["files"] == []
    assert result["status"] == "error" and result["data"]["column"] == "los_icu"


def test_post_landmark_windowed_outcome_allowed(window_source):  # noqa: F811
    ctx, _ = window_source
    window = {"start_hours": 24, "end_hours": 72}
    outcome = {"key": "crea", "window": window, "aggregation": "max"}
    result = _build(ctx, concepts=[], outcomes=[outcome])
    assert (result["status"], result["guard"]) == ("ok", "passed")
    definition = next(d for d in result["data"]["definitions"] if d["key"] == "crea")
    assert all(definition["window"][key] == bound for key, bound in window.items())


def test_landmark_with_sep3_assessable_negative(absence_source):  # noqa: F811
    ctx, _, _ = absence_source
    window = {"start_hours": 0, "end_hours": 24}
    result = _build(ctx, concepts=[dict(key="sep3", window=window, aggregation="max", absence="assessable_negative")])
    assert (result["status"], result["guard"]) == ("ok", "passed")
    definition = next(d for d in result["data"]["definitions"] if d["key"] == "sep3")
    assert result["data"]["cohort_flow"]["landmark"] and definition["absence_assessment"]["assessed_negative_n"] > 0
