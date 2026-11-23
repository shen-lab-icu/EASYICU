"""Exercise strict count matching with synthetic comments."""

import pytest

from tools import check_unrounded_count_comments as checker


@pytest.mark.parametrize(
    ("comment", "counts", "non_counts"),
    [
        pytest.param(
            "# Excluded 2,047 untimed deaths",
            ["2,047"],
            ("# year 2047 deaths were audited",),
            id="year-sized-count",
        ),
        pytest.param(
            "# Eligibility (n = 2047)",
            ["2047"],
            ("# See https://service.example:437/ for the audit",),
            id="year-sized-sample",
        ),
        pytest.param(
            "# 2047 admissions, deaths: 2017",
            ["2047", "2017"],
            ("# Review in 2017 admissions", "# 2025-01 records are in the next export"),
            id="bare-year-sized-tally",
        ),
        pytest.param(
            "# ``summary`` (431 rows), ``detail``",
            ["431"],
            ("# See ``rows: 431`` in the configuration",),
            id="double-backtick-boundary",
        ),
        pytest.param(
            "# Kept 347/429 records",
            ["347", "429"],
            ("# Item IDs 347/429 records use the older mapping",),
            id="count-series",
        ),
        pytest.param(
            "# Scanned 31415927 rows",
            ["31415927"],
            ("# The snapshot from 20250117 stays pinned",),
            id="long-decimal-count",
        ),
        pytest.param(
            "# `stays:eligible` 527, `stays:excluded` 139",
            ["527", "139"],
            ("# Use a window of 527 hours per stay", "# See version 2.1.527 for those stays"),
            id="labelled-count",
        ),
    ],
)
def test_strict_count_spans_preserve_non_count_context(comment, counts, non_counts):
    assert [comment[start:end] for start, end in checker.match_numbers(comment)] == counts
    assert not any(checker.matches(example) for example in non_counts)
