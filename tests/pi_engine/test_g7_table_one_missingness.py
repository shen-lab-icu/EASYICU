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
