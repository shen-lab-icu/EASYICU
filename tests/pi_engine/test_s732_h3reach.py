"""Build and fit a synthetic trajectory spanning repeated concept windows."""

from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded, read_builder_definitions
from easyicu.table import ICUTable


@pytest.fixture
def panel(tmp_path, monkeypatch):
    stays = [f"synthetic-{i}" for i in range(40)]
    observations = [(stay, hour, 60 + 40 * (i % 2) + offset)
                    for hour, offset in [(0, 0), (24, 10)] for i, stay in enumerate(stays)]

    def load(key, **_):
        frame = pd.DataFrame(observations, columns=["stay_id", "charttime", key])
        return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime")}

    demo = SimpleNamespace(database="miiv")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    monkeypatch.setattr(tools_data, "_terminal_clip", lambda *_, **__: (None, None))
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    source = {"database": "miiv", "path": str(tmp_path), "format": "parquet"}
    return ToolContext("s", "r", tmp_path, source, EngineConfig(engine="pi"), tmp_path / "guard.log")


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
    args = {"table_path": result["data"]["path"], "model": {"features": features, "clusters": 2}}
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
    assert _build(panel, (24, 48), (0, 24))["status"] == "ok"
