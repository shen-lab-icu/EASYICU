import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.concept.callbacks import ConceptCallbackContext, execute_concept_callback
from easyicu.resources import load_dictionary
from easyicu.table import WinTbl
from tests.support.gcs_ricu import airway_windows, component
from tests.support.mimic_synthetic_source import mimic_synthetic_source


def _gcs(source, interval, **options):
    resolver = ConceptResolver(load_dictionary())
    result = resolver.load_concepts(
        ["gcs"], source, interval=interval, merge=False, r_compatible=False, **options
    )["gcs"]
    return result.data.set_index(result.index_column).gcs


def test_subhour_gcs_uses_the_component_grid(tmp_path):
    rows = [
        (minute, item, str(score), score)
        for minute in (60, 92)
        for item, score in [(220739, 2), (223901, 4), (223900, 3)]
    ]
    rows.append((91, 223900, "No Response-ETT", None))
    chart = pd.DataFrame(rows, columns=["offset", "itemid", "value", "valuenum"])
    chart["charttime"] = pd.Timestamp("2150-01-01") + pd.to_timedelta(
        chart.pop("offset"), unit="min"
    )
    chart = chart.assign(stay_id=1, subject_id=11, hadm_id=21, valueuom="", warning=0)
    source = mimic_synthetic_source(tmp_path, "miiv", bucketed=True, chartevents=chart)
    hourly = _gcs(source, "1h")
    assert hourly.to_dict() == {1.0: 15.0}
    pd.testing.assert_series_equal(_gcs(source, "1min"), hourly)
    opted = _gcs(source, "1min", _minute_resolution=True)
    assert {round(t * 60): v for t, v in opted.items()} == {60: 9.0, 92: 15.0}


def test_native_eicu_gcs_projects_rass_cells_and_carries_components():
    inputs = {
        "tgcs": component("tgcs", [60, 75, 120], [8, 9, 7]),
        "egcs": component("egcs", [610], [1]),
        "mgcs": component("mgcs", [610], [2]),
        "vgcs": component("vgcs", [731, 970, 971], [3, 3, 3]),
        "ett_gcs": airway_windows([1.25], [360], [True]),
    }
    ctx = ConceptCallbackContext(
        "gcs", None, None, None, None, None, component_time_unit="min"
    )
    scores = (
        execute_concept_callback("gcs", inputs, ctx).data.set_index("charttime").gcs
    )
    assert scores.to_dict() == {60: 15, 75: 9, 120: 15, 610: 8, 731: 6, 970: 6, 971: 13}


@pytest.mark.parametrize(
    "callback,signal,value,expected",
    [("sofa_resp", "pafi", 90.0, 4), ("supp_o2", "fio2", 21.0, True)],
)
def test_ventilation_windows_join_minute_cells(callback, signal, value, expected):
    ids, key, time = ["patientunitstayid"], "charttime", 92 * (1 / 60)
    windows = pd.DataFrame({ids[0]: [1], key: [91 / 60], "duration": [2 / 60]})
    ctx = ConceptCallbackContext(callback, None, pd.Timedelta("1min"), None, None, None)
    ctx.kwargs["_minute_resolution"] = True
    inputs = {
        signal: component(signal, [time], [value]),
        "vent_ind": WinTbl(windows, ids, key, "duration"),
    }
    frame = execute_concept_callback(callback, inputs, ctx).data
    assert frame.loc[frame[key].eq(time), callback].tolist() == [expected]
