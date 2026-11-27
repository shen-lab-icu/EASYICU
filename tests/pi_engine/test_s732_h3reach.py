"""Build and fit a synthetic trajectory spanning repeated concept windows."""

from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import discovery_safeguards as discovery
from easyicu.pi_engine import registry, tools_data, validators
from easyicu.pi_engine import tools_replication as repl
from easyicu.pi_engine.contracts import Definition, ResultsDocument
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import RunReceipt
from easyicu.pi_engine.receipts import dispatch_recorded, read_builder_definitions
from easyicu.table import ICUTable


@pytest.fixture
def panel(tmp_path, monkeypatch):
    stays = [f"synthetic-{i}" for i in range(40)]
    observations = [
        (stay, hour, 60 + 40 * (i % 2) + offset)
        for hour, offset in [(0, 0), (24, 10)]
        for i, stay in enumerate(stays)
    ]

    def load(key, **_):
        frame = pd.DataFrame(observations, columns=["stay_id", "charttime", key])
        return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime")}

    demo = SimpleNamespace(database="miiv")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    monkeypatch.setattr(tools_data, "_terminal_clip", lambda *_, **__: (None, None))
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    source = {"database": "miiv", "path": str(tmp_path), "format": "parquet"}
    return ToolContext(
        "s", "r", tmp_path, source, EngineConfig(engine="pi"), tmp_path / "guard.log"
    )


def _build(ctx, *bounds):
    concepts = [
        dict(key="hr", window=dict(start_hours=a, end_hours=b), aggregation="mean")
        for a, b in bounds
    ]
    args = {"name": "panel", "concepts": concepts}
    return dispatch_recorded("pe_data_build_table", args, ctx)


def test_repeated_windows_reach_trajectory(panel):
    result = _build(panel, (24, 48), (0, 24))
    features = ["hr_h24_48", "hr_h0_24"]
    assert result["status"] == "ok"
    assert list(result["data"]["columns"]) == features
    records = read_builder_definitions(panel)[-1]["definitions"][1:]
    for entry, feature, start in zip(records, features, (24, 0), strict=True):
        window = entry["window"]
        assert entry["key"] == feature and window["concept_key"] == "hr"
        assert (window["start_hours"], window["end_hours"]) == (start, start + 24)
    args = {
        "table_path": result["data"]["path"],
        "model": {"features": features, "clusters": 2},
    }
    assert dispatch_recorded("pe_methods_trajectory", args, panel)["status"] == "ok"


@pytest.mark.parametrize("second", [(0, 24), (12, 36)], ids=["duplicate", "overlap"])
def test_repeated_windows_must_be_disjoint(panel, second):
    assert _build(panel, (0, 24), second)["error_code"] == "pe_invalid_arguments"


def test_retry_preserves_the_failed_repeat_window(panel, monkeypatch):
    def unavailable(*args, **kwargs):
        raise tools_data._ColumnError("synthetic unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(tools_data, "_load_column", unavailable)
        assert _build(panel, (24, 48), (0, 24))["error_code"] == "pe_column_unavailable"
    assert _build(panel, (0, 24), (48, 72))["error_code"] == "pe_window_fallback"
    assert _build(panel, (0, 24))["status"] == "ok"
    assert _build(panel, (24, 48), (0, 24))["status"] == "ok"


def _column(key, a, b, aggregation="mean", **kwargs):
    window = dict(start_hours=a, end_hours=b)
    return dict(key=key, window=window, aggregation=aggregation, **kwargs)


def test_frozen_design_tracks_each_repeat(panel, monkeypatch):
    late = _column("hr", 24, 48)
    frozen = dict(name="panel", concepts=[_column("hr", 0, 24), late])
    args = dict(frozen, concepts=[_column("hr", 12, 24), late])
    monkeypatch.setattr(discovery, "registered_variant_ids", lambda: frozenset({"hr"}))
    discovery.observe("pe_data_build_table", args, panel, lambda *_: dict(status="ok"))
    observed = discovery._events(panel, discovery._BINDINGS)[-1]["design"]
    assert set(observed["columns"]) == {"hr_h12_24", "hr_h24_48"}
    assert observed != discovery._table_design(tools_data.BuildTableParams(**frozen))


def test_terminal_clip_distinguishes_renal_predictor(panel, monkeypatch):
    got = []
    patch = monkeypatch.setattr
    patch(tools_data, "_terminal_clip", lambda c, **k: (got.append(k["outcome"]), None))
    early, late = _column("crea", 0, 24), _column("crea", 24, 48, "max")
    args = dict(name="panel", concepts=[early], outcomes=[late])
    assert dispatch_recorded("pe_data_build_table", args, panel)["status"] == "ok"
    assert got == [False, True]


@pytest.fixture
def ventilation(panel):
    opts = dict(aggregation="max", absence="as_recorded")
    cols = [_column("vent_ind", a, a + 24, **opts) for a in (0, 24)]
    args = dict(name="vent", concepts=cols)
    return args, dispatch_recorded("pe_data_build_table", args, panel)


@pytest.mark.parametrize("key", ["vent_ind", "vent_ind_h0_24"])
def test_absence_disclosure_resolves_concept_and_slot(panel, ventilation, key):
    tool = "pe_data_build_table"
    receipt = RunReceipt(panel, dict(provider="stub", id="stub"), {tool})
    receipt.record_tool(tool, ventilation[1])
    entry = Definition(key=key, role="exposure", absence_coded_negative=True)
    fields = dict(database="miiv", question="q", estimates=[], cohort_flow=[])
    doc = ResultsDocument(definitions=[entry], **fields)
    report = panel.workspace / validators._MANUSCRIPT
    report.parent.mkdir(exist_ok=True)
    report.write_text("## Methods\nPatients were grouped by ventilation.\n")
    codes = {
        f["code"] for f in validators._absence_issues(doc, panel, report.read_text())
    }
    assert codes == {"event_absence_disclosure_missing"}
    text = "Stays without a recorded ventilation event in the window were classified"
    report.write_text(f"## Methods\n{text} as negative.\n")
    assert not list(validators._absence_issues(doc, panel, report.read_text()))


def test_replication_checks_repeat_slots(panel, ventilation, monkeypatch):
    args, built = ventilation
    target = deepcopy(built["data"])
    target["columns"]["vent_ind_h24_48"]["non_missing"] = None
    first = target["definitions"][1]
    first.update(units="different_unit", window=first["window"] | dict(start_hours=12))
    params = tools_data.BuildTableParams(**args)
    method = SimpleNamespace(arguments={"table_path": target["path"]})
    spec = SimpleNamespace(method=method, table=lambda: params, endpoints=None)
    monkeypatch.setattr(repl, "bind_demo_source", lambda _: panel.source)
    monkeypatch.setattr(repl, "_coverage", lambda *_: {})
    monkeypatch.setattr(repl, "latest_protocol", lambda *_: spec)
    monkeypatch.setattr(registry, "dispatch", lambda *_: dict(status="ok", data=target))
    call = dict(table=args, arguments=method.arguments, tool="pe_methods_logistic")
    replay = repl._replicate("miiv", panel, call, {}, None)
    assert replay.concept_gaps == {"vent_ind_h24_48": "missing_is_unknown"}
    assert replay.reason == "frozen_definition_mismatch"
    assert "units_mismatch" in replay.definition_differences["vent_ind_h0_24"]
