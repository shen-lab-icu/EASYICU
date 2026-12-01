"""Synthetic checks at the Pi results recording boundary."""

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch

_COLUMNS = ["Group", "Sample Size", "Event Count"]
_ROWS = [["First", 30, 12], ["Second", 40, 13], ["Combined", 70, 25]]


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(
        "synthetic-session",
        "synthetic-run",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


def _record(ctx, columns, rows, **options):
    return dispatch(
        "pe_results_record",
        {
            "question": "Describe aggregate group sizes",
            "database": "synthetic",
            "tables": [
                {
                    "id": "groups",
                    "title": "Group totals",
                    "columns": columns,
                    "rows": rows,
                }
            ],
            **options,
        },
        ctx,
    )


@pytest.mark.parametrize(
    ("columns", "rows"),
    [
        (_COLUMNS, _ROWS),
        (_COLUMNS, [_ROWS[2], *_ROWS[:2]]),
        (_COLUMNS, [*_ROWS[:2], ["Combined", 70.0, 25.0]]),
        ([*_COLUMNS, "Row-role"], [[*row, " "] for row in _ROWS]),
        pytest.param(
            _COLUMNS,
            [["First", "30", "12"], ["Second", "40", "13"], ["Third", "70", "25"]],
            id="integer_count_strings",
        ),
        (_COLUMNS, [*_ROWS[:2], ["exposure_level", " 7e1 ", "25.0"]]),
        (
            [*_COLUMNS, "Row Role"],
            [[*row, "exposure_level"] for row in _ROWS[:2]] + [[*_ROWS[2], "notes"]],
        ),
        (
            ["Group", "N", "Sample Size"],
            [["First", 30, 31], ["Second", 40, 41], ["Third", 70, 72]],
        ),
        (_COLUMNS, [["First", 30, 30], ["Second", 40, 40], ["Third", 70, 70]]),
        (
            ["Group", "Events", "Event Count"],
            [["First", 30, 31], ["Second", 40, 41], ["Third", 70, 72]],
        ),
        (
            ["Group", "First Events", "Second Event Count"],
            [["First", 30, 30], ["Second", 40, 40], ["Third", 70, 70]],
        ),
    ],
)
def test_unlabelled_total_is_refused_before_recording(ctx, columns, rows):
    result = _record(ctx, columns, rows)
    assert result["status"] == "error"
    assert result["error_code"] == "unlabelled_aggregate_row"
    assert not (ctx.workspace / "results" / "result_tables.json").exists()


@pytest.mark.parametrize(
    ("columns", "rows"),
    [
        (_COLUMNS, [*_ROWS[:2], ["Grand total", 70, 25]]),
        pytest.param(
            ["Sample Size", "Event Count", "Group"],
            [[30, 12, "First"], [40, 13, "Second"], [70, 25, "Grand Total"]],
            id="reordered_group_label",
        ),
        (
            ["Sample Size", "Event Count", "Group-Label"],
            [[30, 12, "First"], [40, 13, "Second"], [70, 25, "Grand Total"]],
        ),
        pytest.param(
            [*_COLUMNS, "Row Role"],
            [
                ["First", 30, 12, "exposure_level"],
                ["Second", 40, 13, "exposure_level"],
                ["Third", 70, 25, "exposure_level"],
            ],
            id="declared_partitions",
        ),
        pytest.param(
            ["Group", "N", "Sample Size"],
            [["First", 30, 30], ["Second", 40, 40], ["Third", 70, 70]],
            id="synonymous_counts",
        ),
        pytest.param(
            ["Group", "Events", "Event Count"],
            [["First", 30, 30], ["Second", 40, 40], ["Third", 70, 70]],
            id="synonymous_event_counts",
        ),
        (
            ["Group", "Adverse Events", "Adverse-Event Count"],
            [["First", 30, 30.0], ["Second", 40, 40.0], ["Third", 70, 70.0]],
        ),
        (
            [*_COLUMNS, "Row-role"],
            [[*row, "level"] for row in _ROWS[:2]] + [[*_ROWS[2], "Overall"]],
        ),
        (
            ["Group", "Sample Size", "Sample-Size"],
            [["First", 30, 30], ["Second", 40, 40], ["Combined", 70, 70]],
        ),
        (_COLUMNS, [["First", 30, 12], ["Empty", 0, 0], ["Another", 30, 12]]),
        (_COLUMNS, [*_ROWS[:2], ["Combined", 70, None]]),
        (_COLUMNS, [*_ROWS[:2], ["Combined", 70, True]]),
        (_COLUMNS, [*_ROWS[:2], ["Combined", 70]]),
        (_COLUMNS, [*_ROWS[:2], ["Combined", 70, "25.00000000000000000001"]]),
        (
            _COLUMNS,
            [["First", 30, "1e30"], ["Second", 40, "1e30"], ["Combined", 70, "2e30"]],
        ),
        (_COLUMNS, []),
    ],
)
def test_valid_or_inconclusive_aggregate_table_is_recorded(ctx, columns, rows):
    assert _record(ctx, columns, rows)["status"] == "ok"


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("Events", "Number of Events", "ok"),
        ("Event Count", "Number of Events", "ok"),
        ("Events", "No. of events", "ok"),
        ("Events", "Total events", "ok"),
        ("Events", "Count of Events", "ok"),
        ("Events N", "N of Events", "ok"),
        ("Sample Size", "Total Sample Size", "ok"),
        ("N", "Sample Size (n)", "ok"),
        ("N", "Patients (n)", "unlabelled_aggregate_row"),
        ("N", "Total Stays", "unlabelled_aggregate_row"),
        ("Events", "Deaths", "unlabelled_aggregate_row"),
        ("Events Total", "Patients", "unlabelled_aggregate_row"),
    ],
)
def test_count_header_measures(ctx, left, right, expected):
    rows = [["First", 30, 30], ["Second", 40, 40], ["Third", 70, 70]]
    result = _record(ctx, ["Group", left, right], rows)
    assert result.get("error_code", result["status"]) == expected
    assert (ctx.workspace / "results/result_tables.json").exists() == (expected == "ok")


def test_refusal_preserves_prior_results(ctx):
    labeled = [*_ROWS[:2], ["Total", 70, 25]]
    assert _record(ctx, _COLUMNS, labeled)["status"] == "ok"
    path = ctx.workspace / "results" / "result_tables.json"
    saved = path.read_bytes()
    assert (
        _record(ctx, _COLUMNS, _ROWS, mode="replace")["error_code"]
        == "unlabelled_aggregate_row"
    )
    assert path.read_bytes() == saved
