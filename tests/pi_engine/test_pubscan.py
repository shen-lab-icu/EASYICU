from pathlib import Path

import pytest

from easyicu.pi_engine.sandbox import SandboxPublishBlockedError, _publish


@pytest.mark.parametrize(
    ("area", "name", "body", "rule"),
    [
        pytest.param("results", "note.md", b"# Aggregate summary\n", None, id="clean"),
        pytest.param("results", "id.csv", b'n,"subject_id"\n20,SYN-PRIVATE\n', "identifier_key", id="identifier"),
        pytest.param("results", "small.csv", b"group,n,mean\nalpha,3,1.2\nbeta,20,4.5\n", "small_cell", id="small-cell"),
        pytest.param("results", "groups.tsv", b"group\tn\nalpha\t12\n", "small_cell", id="configured-floor"),
        pytest.param("results", "counts.csv", b"group,n\nalpha,3e0\n", "row_like", id="noninteger-format"),
        pytest.param("results", "rows.csv", b"age,score\n67,4.2\n54,2.1\n", "row_like", id="row-dump"),
        pytest.param("results", "stats.json", b'{"n":3}', "small_cell", id="json-count"),
        pytest.param("results", "data.parquet", b"synthetic", "unsafe_artifact", id="unsupported"),
        pytest.param("figures", "table.svg", b"<svg><text>group alpha: n=3</text></svg>", "small_cell", id="figure"),
    ],
)
def test_publish_scans_batch(tmp_path, area, name, body, rule):
    stage, workspace = tmp_path / "stage", tmp_path / "workspace"
    payloads = {
        ("results", "aggregate.csv"): b"group,n,mean\nbeta,20,4.49\n",
        ("results", "aggregate.json"): b"{}\n",
        ("figures", "chart.svg"): b"<svg/>\n",
        (area, name): body,
    }
    for (folder, filename), payload in payloads.items():
        path = stage / folder / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    files = [(folder, Path(filename)) for folder, filename in payloads]
    if rule:
        with pytest.raises(SandboxPublishBlockedError) as blocked:
            list(_publish(stage, workspace, "synthetic", files, min_cell=15))
        assert str(blocked.value) == f"{area}/{name}: {rule}"
        assert not workspace.exists()
        assert all((stage / folder / filename).read_bytes() == payload for (folder, filename), payload in payloads.items())
    else:
        published = list(_publish(stage, workspace, "synthetic", files, min_cell=15))
        assert published == [f"{folder}/synthetic/{filename}" for folder, filename in payloads]
        assert all((workspace / folder / "synthetic" / filename).read_bytes() == payload
                   for (folder, filename), payload in payloads.items())
