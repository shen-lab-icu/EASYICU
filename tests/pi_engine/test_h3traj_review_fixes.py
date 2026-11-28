from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_methods as methods
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch

TABLE = "tables/synthetic.parquet"


@pytest.fixture
def trajectory(tmp_path, monkeypatch):
    (tmp_path / "tables").mkdir()
    ctx = ToolContext(
        "session",
        "run",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.log",
    )
    monkeypatch.setattr(methods, "_scale_coordinates", Mock(side_effect=ValueError))

    def run(windows, *, total=100, overlap=None, path=TABLE, provenance="present"):
        features = [f"feature_{i}" for i in range(len(windows))]
        frame = pd.DataFrame(
            {feature: np.arange(total, dtype=float) for feature in features}
        )
        if overlap is not None:
            frame.loc[overlap:, features[-1]] = np.nan
        frame.to_parquet(tmp_path / TABLE, index=False)
        definitions = [
            {
                "key": feature,
                "window": {
                    "basis": "hours_from_icu_admission",
                    "start_hours": start,
                    "end_hours": start + 24,
                },
            }
            for feature, start in zip(features, windows)
        ]
        if provenance == "partial":
            definitions[-1].pop("window")
        builds = (
            []
            if provenance == "absent"
            else [{"path": TABLE, "definitions": definitions}]
        )
        lookup = Mock(
            return_value=builds,
            side_effect=OSError if provenance == "unreadable" else None,
        )
        monkeypatch.setattr(methods, "read_builder_definitions", lookup)
        return dispatch(
            "pe_methods_trajectory",
            {"table_path": path, "model": {"features": features, "clusters": 2}},
            ctx,
        )

    return run


def _assert_refused(result, reason):
    assert result["error_code"] == "method_trajectory_single_timepoint"
    assert result["data"] == {"reason": reason}
    assert result["guard"] == "passed"
    assert (
        "one build, with the same concept requested in at least two distinct windows"
        in result["summary"]
    )


@pytest.mark.parametrize(
    "windows,total,overlap",
    [((0, 24), 1000, 10), ((0, 0, 24), 100, 2)],
    ids=["thin-cohort", "duplicate-window"],
)
def test_counts_finite_distinct_windows_and_cohort_fraction(
    trajectory, windows, total, overlap
):
    _assert_refused(
        trajectory(windows, total=total, overlap=overlap),
        "insufficient_longitudinal_stays",
    )


def test_normalizes_table_path_for_receipt_lookup(trajectory):
    _assert_refused(trajectory((0, 0), path=f"./{TABLE}"), "single_time_window")


@pytest.mark.parametrize("provenance", ["absent", "partial", "unreadable"])
def test_missing_builder_record_refuses(trajectory, provenance):
    _assert_refused(
        trajectory((0, 24), provenance=provenance), "missing_builder_record"
    )


def test_catalog_declares_repeated_windows():
    tool = next(tool for tool in methods.TOOLS if tool.name == "pe_methods_trajectory")
    assert "≥2 declared time windows" in tool.description
