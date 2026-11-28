import pytest
from test_w2_validators import review as review


@pytest.mark.parametrize(
    "missing,pct,companion,error",
    [
        (10, 80.0, True, True),
        (10, 25.0, True, False),
        (10, 80.0, False, True),
        (None, 25.0, True, False),
        (10, None, True, False),
        (10, -1.0, True, True),
    ],
)
def test_table_one_projected_missing_pct(review, missing, pct, companion, error):
    group_rows = [["g1", 40], ["g2", 80], ["g3", 80]]
    groups = dict(
        id="analysis_groups", title="Groups", columns=["group", "n"], rows=group_rows
    )
    columns = "variable group category n missing_n missing_pct smd".split()
    rows = [
        ["score", group, category, n - 10, missing, value, None]
        for group, n in group_rows
        for category, value in [("a", 1000 / n), ("b", pct if n == 40 else 12.5)]
    ]
    table = dict(id="table_one", title="Table 1", columns=columns, rows=rows)
    tables = [table, groups] if companion else [table]
    findings = review("table_one", patch={"tables": tables}, severity="error")
    assert findings == ({"table_one_contract"} if error else set())


@pytest.mark.parametrize(
    "n,cell,pct,error",
    [
        (30, [10], 100 * 12 / 44, False),
        (30, [20], 40.0, False),
        (40, [None], 99.0, True),
        (30, [10.0], 5.0, True),
        (30, [], 80.0, True),
        (30, ["<10"], 40.0, True),
        (30, [10.0], 80.0, True),
        (29, [11], 27.0, True),
        (29, [11], 27.5, False),
    ],
)
def test_missing_pct_count_bounds(review, n, cell, pct, error):
    cols = "variable group n".split() + (["missing_n"] if cell else [])
    peer = ["score", "g2", 30, *([10] if cell else []), 25]
    rows = [["score", "g1", n, *cell, pct], peer]
    counts = [["g1", 40], ["g2", 40]]
    groups = dict(
        id="analysis_groups", title="Groups", columns=["group", "n"], rows=counts
    )
    table = dict(
        id="table_one", title="Table 1", columns=cols + ["missing_pct"], rows=rows
    )
    findings = review("table_one", patch={"tables": [table, groups]}, severity="error")
    assert ("table_one_contract" in findings) is error


@pytest.mark.parametrize("cell", [[None], ["<10"], []])
def test_missing_pct_conflicts(review, cell):
    cols = "variable group category n".split() + (["missing_n"] if cell else [])
    rows = [["score", "g1", "a", 30, *cell, 25], ["score", "g1", "b", 30, *cell, 26]]
    table = dict(
        id="table_one", title="Table 1", columns=cols + ["missing_pct"], rows=rows
    )
    findings = review("table_one", patch={"tables": [table]}, severity="error")
    assert findings == {"table_one_contract"}
