from types import SimpleNamespace

import pandas as pd
import pytest

import easyicu.concept as concept
from easyicu.concept import ConceptResolver
from easyicu.concept.mimic_ventilation import CHART_VENT_DEFINITION
from easyicu.resources import load_dictionary
from easyicu.table import TsTbl


@pytest.fixture
def loader(monkeypatch):
    resolver = ConceptResolver(load_dictionary())
    source = SimpleNamespace(
        config=SimpleNamespace(name="miiv", class_prefix=()),
        resolve_target_files=lambda *args, **kwargs: [],
    )
    start = pd.Timestamp("2000-01-01")
    frames = pd.DataFrame(
        {
            "stay_id": ["synthetic"] * 3,
            "starttime": [start + pd.Timedelta(hours=h) for h in (-2, 4, 6)],
            "endtime": [start + pd.Timedelta(hours=h) for h in (3, 6, 8)],
            "ventilation_status": ["InvasiveVent", "NonInvasiveVent", "Tracheostomy"],
        }
    )
    normal = resolver._load_single_concept

    def single(name, data_source, **kwargs):
        if name == "pafi":
            pf = pd.DataFrame({"stay_id": ["synthetic"], "charttime": [1.0], "pafi": [120.0]})
            return TsTbl(pf, ["stay_id"], "charttime")
        if name == "vent_ind" and not kwargs.get("vent_definition"):
            return TsTbl(
                pd.DataFrame({"stay_id": ["synthetic"], "charttime": [1.0], "vent_ind": [False]}),
                ["stay_id"],
                "charttime",
            )
        if name in {"mech_vent", "vent_ind", "sofa_resp"}:
            return normal(name, data_source, **kwargs)
        empty = pd.DataFrame({"stay_id": [], "charttime": [], name: []})
        return TsTbl(empty, ["stay_id"], "charttime")

    def align(frame, data_source, id_columns, index, *, pre_admission_hours=None):
        hours = (frame[index] - start).dt.total_seconds() / 3600
        clipped = hours.clip(lower=-(pre_admission_hours or 0))
        return frame.assign(starttime=clipped, dur_var=frame.dur_var - (clipped - hours))

    monkeypatch.setattr(resolver, "_load_single_concept", single)
    monkeypatch.setattr(resolver, "_align_time_to_admission", align)
    monkeypatch.setattr(concept, "ventilation_episodes", lambda *a, **kw: frames.copy())

    def load(names, **kwargs):
        request = {"interval": pd.Timedelta("1h"), "aggregate": False, "merge": False}
        return resolver.load_concepts(names, source, r_compatible=False, **request, **kwargs)

    return load, source


def test_chart_windows_and_sofa_use_selected_definition(loader):
    load, _ = loader
    default = load(["vent_ind", "sofa_resp"])
    assert not default["vent_ind"].data.vent_ind.any()
    assert default["sofa_resp"].data.sofa_resp.max() == 2
    chart = load(["vent_ind", "mech_vent", "sofa_resp"], vent_definition=CHART_VENT_DEFINITION)
    assert chart["vent_ind"].data.vent_ind.any()
    assert set(chart["mech_vent"].data.mech_vent) == {"invasive", "noninvasive"}
    assert chart["sofa_resp"].data.sofa_resp.max() == 3


def test_chart_window_inherits_preadmission_policy(loader):
    load, _ = loader
    chart = load(["mech_vent"], vent_definition=CHART_VENT_DEFINITION, _pre_admission_hours=1)
    windows = chart["mech_vent"].data
    assert windows.starttime.min() == -1
    assert windows.loc[windows.mech_vent.eq("invasive"), "dur_var"].item() == 4


@pytest.mark.parametrize(
    "source_name,option", [("miiv", "unknown"), ("eicu", CHART_VENT_DEFINITION)]
)
def test_bad_ventilation_option_fails_closed(loader, source_name, option):
    load, source = loader
    source.config.name = source_name
    with pytest.raises(ValueError):
        load(["vent_ind"], vent_definition=option)
