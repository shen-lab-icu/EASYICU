import json
import re
from pathlib import Path

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.sandbox import SandboxPublishBlockedError, _publish


@pytest.mark.parametrize(
    ("area", "name", "body", "rule"),
    [
        pytest.param("results", "note.md", b"# Aggregate summary\n", None, id="clean"),
        pytest.param(
            "results",
            "id.csv",
            b'n,"subject_id"\n20,SYN-PRIVATE\n',
            "identifier_key",
            id="identifier",
        ),
        pytest.param(
            "results",
            "small.csv",
            b"group,n,mean\nalpha,3,1.2\nbeta,20,4.5\n",
            "small_cell",
            id="small-cell",
        ),
        pytest.param(
            "results",
            "groups.tsv",
            b"group\tn\nalpha\t12\n",
            "small_cell",
            id="configured-floor",
        ),
        pytest.param(
            "results",
            "counts.csv",
            b"group,n\nalpha,3e0\n",
            "row_like",
            id="noninteger-format",
        ),
        pytest.param(
            "results",
            "rows.csv",
            b"age,score\n67,4.2\n54,2.1\n",
            "row_like",
            id="row-dump",
        ),
        pytest.param(
            "results", "stats.json", b'{"n":3}', "small_cell", id="json-count"
        ),
        pytest.param(
            "results", "data.parquet", b"synthetic", "unsafe_artifact", id="unsupported"
        ),
        pytest.param(
            "figures",
            "table.svg",
            b"<svg><text>group alpha: n=3</text></svg>",
            "small_cell",
            id="figure",
        ),
        pytest.param(
            "results",
            "admit_time_n.csv",
            b"admit_time_n,age,lactate\n10000001,67,4.2\n",
            "timestamp_blocked",
            id="h1-time-alias",
        ),
        pytest.param(
            "results",
            "large.csv",
            b"n,age\n10000001,67\n",
            "identifier_key",
            id="h1-oversized-count",
        ),
        pytest.param(
            "results",
            "alias.tsv",
            b"subject_id_n\tage\n10000001\t67\n",
            "identifier_key",
            id="h1-tsv-alias",
        ),
        pytest.param(
            "results",
            "small.txt",
            b"group,n,mean\nalpha,3,1.2\nbeta,20,4.5\n",
            "small_cell",
            id="h2-renamed-csv",
        ),
        pytest.param(
            "results",
            "table.md",
            b"| group | n | mean |\n| --- | ---: | ---: |\n| alpha | 3 | 1.2 |\n| beta | 20 | 4.5 |\n",
            "small_cell",
            id="h2-pipe-table",
        ),
        pytest.param(
            "results",
            "rows.md",
            b"age,sex,lactate\n67,F,4.2\n54,M,2.1\n",
            "row_like",
            id="h2-mixed-rows",
        ),
        pytest.param(
            "results",
            "trailing.txt",
            b"age,subject_id\n67,SYN-A\n",
            "identifier_key",
            id="h2-trailing-id",
        ),
        pytest.param(
            "results",
            "quoted.txt",
            b'{"subject_id":"SYN-A","n":3}',
            "identifier_key",
            id="h2-quoted-id",
        ),
        pytest.param(
            "results",
            "tbl.json",
            b'{"columns":["age","lactate","sofa"],"rows":[[67,4.2,9],[54,2.1,4]]}',
            "row_like",
            id="h3-column-rows",
        ),
        pytest.param(
            "results",
            "dict.json",
            b'{"r1":{"age":67,"sex":"F"},"r2":{"age":54,"sex":"M"}}',
            "row_like",
            id="h3-record-map",
        ),
        pytest.param(
            "results",
            "id.json",
            b'{"id":"SYN-PRIVATE","age":67}',
            "identifier_key",
            id="h3-bare-id",
        ),
        pytest.param(
            "results",
            "subj.json",
            b'{"subject_id":"SYN-PRIVATE","n":20}',
            "identifier_key",
            id="h3-subject-key",
        ),
        pytest.param(
            "results",
            "zero.csv",
            b"group,n\nalpha,0\n",
            "small_cell",
            id="shared-zero-count",
        ),
        pytest.param(
            "results",
            "constant.json",
            b'{"n":20,"stat":NaN}',
            "unsafe_artifact",
            id="h3-nonfinite",
        ),
        pytest.param(
            "results",
            "timestamp.json",
            b'{"admit_time":"synthetic","n":20}',
            "timestamp_blocked",
            id="h3-timestamp",
        ),
        pytest.param(
            "results",
            "leak.csv",
            b"n_subject_id,age,lactate\n10000001,67,4.2\n",
            "identifier_key",
            id="h1-prefix-alias",
        ),
        pytest.param(
            "results",
            "suffix.csv",
            b"subject_id_n,age,lactate\n10000001,67,4.2\n",
            "identifier_key",
            id="h1-suffix-alias",
        ),
        pytest.param(
            "results",
            "time-count.tsv",
            b"admit_time_count\tage\n20\t67\n",
            "timestamp_blocked",
            id="h1-time-count-alias",
        ),
        pytest.param(
            "results",
            "hidden-id.json",
            b'{"columns":["id","n"],"rows":[["SYN-PRIVATE",20]]}',
            "identifier_key",
            id="h3-column-id",
        ),
        pytest.param(
            "results",
            "row-meta.json",
            b'{"r1":{"age":67,"rows":"F"},"r2":{"age":54,"rows":"M"}}',
            "row_like",
            id="h3-record-rows-key",
        ),
        pytest.param(
            "results",
            "wrapped.json",
            b'{"aggregate":{"columns":["group","n"],"rows":[["alpha",20]]}}',
            None,
            id="clean-wrapped-table",
        ),
        pytest.param(
            "results",
            "quoted-count.txt",
            b'{"n":3}',
            "small_cell",
            id="h2-quoted-count",
        ),
        pytest.param(
            "results",
            "mixed.md",
            b"Group report\n\ngroup,n\nalpha,20\n\n| group | n |\n|:---|---:|\n| beta | 3 |\n",
            "small_cell",
            id="h2-mixed-tables",
        ),
        pytest.param(
            "results",
            "aggregate.md",
            b"Group report\n\n| group | n |\n|:---|---:|\n| alpha | 20 |\n",
            None,
            id="clean-pipes",
        ),
        pytest.param(
            "results",
            "aggregate.json",
            b'{"columns":["group","n","mean"],"rows":[["alpha",20,1.2]]}',
            None,
            id="clean-json-table",
        ),
        pytest.param(
            "results",
            "nested.json",
            b'{"alpha":{"n":20,"mean":1.2},"beta":{"n":30,"mean":4.5}}',
            None,
            id="clean-json-map",
        ),
        pytest.param(
            "results",
            "tbl_null.json",
            b'{"columns":["n","age","lactate"],"rows":[[null,67,4.2],[null,54,2.1]]}',
            "row_like",
            id="json-table-null-count",
        ),
        pytest.param(
            "results",
            "list_null.json",
            b'[{"n":null,"age":67,"lactate":4.2},{"n":null,"age":54,"lactate":2.1}]',
            "row_like",
            id="json-list-null-count",
        ),
        pytest.param(
            "results",
            "tbl_mix.json",
            b'{"columns":["group","n","age"],"rows":[["a",20,67],["b",null,54]]}',
            "row_like",
            id="json-table-mixed-count",
        ),
        pytest.param(
            "results",
            "tbl_multi_count.json",
            b'{"columns":["n","other_count"],"rows":[[20,null]]}',
            "row_like",
            id="json-table-null-alongside-count",
        ),
        pytest.param(
            "results",
            "semi_small.txt",
            b"group;n;mean\nalpha;3;1.2\nbeta;20;4.5\n",
            "small_cell",
            id="text-semicolon-small",
        ),
        pytest.param(
            "results",
            "space_small.txt",
            b"group   n   mean\nalpha   3   1.2\nbeta   20   4.5\n",
            "small_cell",
            id="text-space-small",
        ),
        pytest.param(
            "results",
            "indexed.txt",
            b"   group   n  mean\n0  alpha   3   1.2\n1   beta  20   4.5\n",
            "small_cell",
            id="text-pandas-index",
        ),
        pytest.param(
            "results",
            "unaligned.txt",
            b"group  n  mean\nalpha  3   1.2\n beta 20   4.5\n",
            "small_cell",
            id="text-pandas-no-index",
        ),
        pytest.param(
            "results",
            "semi_rows.txt",
            b"age;sex;lactate\n67;F;4.2\n54;M;2.1\n",
            "row_like",
            id="text-semicolon-rows",
        ),
        pytest.param(
            "results",
            "space_rows.txt",
            b"age   sex   lactate\n67    F     4.2\n54    M     2.1\n",
            "row_like",
            id="text-space-rows",
        ),
        pytest.param(
            "results",
            "semi_trailing.txt",
            b"age;subject_id\n67;SYN-A\n",
            "identifier_key",
            id="text-semicolon-trailing",
        ),
        pytest.param(
            "results",
            "space_trailing.txt",
            b"age subject_id\n67 SYN-A\n",
            "identifier_key",
            id="text-space-trailing",
        ),
        pytest.param(
            "results",
            "single_trailing.txt",
            b"age,subject_id\n",
            "identifier_key",
            id="text-single-header-trailing",
        ),
        pytest.param(
            "results",
            "prose.md",
            b"# Summary\n\nIn this cohort, mean age was 65, and mortality was low.\n"
            b"Across groups, lactate was elevated, with stable trends.\n",
            None,
            id="narrative-commas",
        ),
        pytest.param(
            "results",
            "clean_meta.json",
            b'{"n":20,"summary":{"cohort":"sepsis","unit":"mmol/L"}}',
            None,
            id="json-counted-metadata",
        ),
        pytest.param(
            "results",
            "clean_ci.json",
            b'{"n":20,"ci":{"lower":1.1,"upper":2.3}}',
            None,
            id="json-counted-ci",
        ),
        pytest.param(
            "results",
            "counted_rows.json",
            b'{"n":20,"r1":{"age":67,"sex":"F","lactate":4.2},"r2":{"age":54,"sex":"M","lactate":2.1}}',
            "row_like",
            id="counted-json-row-map",
        ),
        pytest.param(
            "results",
            "clean_nested.json",
            b'{"n":20,"summary":{"cohort":"sepsis","unit":"mmol/L"},"ci":{"lower":1.1,"upper":2.3}}',
            None,
            id="counted-json-disjoint-metadata",
        ),
        pytest.param(
            "results",
            "bare_mixed_rows.json",
            b'[["a",20,67],["b",null,54]]',
            "row_like",
            id="bare-json-mixed-rows",
        ),
        pytest.param(
            "results",
            "time_nc.csv",
            b"admit_time_n_count,age,lactate\n20,67,4.2\n",
            "timestamp_blocked",
            id="csv-repeated-count-suffix",
        ),
        pytest.param(
            "results",
            "time_cn.csv",
            b"admit_time_count_n,age\n20,67\n",
            "timestamp_blocked",
            id="csv-reversed-count-suffix",
        ),
        pytest.param(
            "results",
            "time_hours_n.csv",
            b"time_hours_n,mean\n20,4.2\n",
            None,
            id="csv-allowed-duration-count",
        ),
        pytest.param(
            "code",
            "sneaky.svg",
            b'<svg xmlns="http://www.w3.org/2000/svg"><text>n=3</text></svg>',
            "small_cell",
            id="code-figure-small-cell",
        ),
        pytest.param(
            "code",
            "sub/sneaky.svg",
            b'<svg xmlns="http://www.w3.org/2000/svg"><text>n=3</text></svg>',
            "small_cell",
            id="code-nested-figure-small-cell",
        ),
        pytest.param(
            "results",
            "quoted_zero.txt",
            b'{"n":0}',
            "small_cell",
            id="text-quoted-zero",
        ),
        pytest.param(
            "results",
            "quoted_zero_str.txt",
            b'{"n":"0"}',
            "small_cell",
            id="text-quoted-zero-string",
        ),
        pytest.param(
            "results",
            "plain_zero.md",
            b"# Summary\ncount: 0\n",
            "small_cell",
            id="text-plain-zero",
        ),
        pytest.param(
            "results",
            "benign_zero.md",
            b"# Summary\n\nAt hour 0, mean SOFA was 0.0 (IQR 0-2), n=20.\n",
            None,
            id="text-benign-zero-prose",
        ),
        pytest.param(
            "results",
            "secret.json",
            b'{"n":20,"api_key":"sk-1234567890abcdef123456"}',
            "secret_blocked",
            id="json-secret-key",
        ),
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
        assert blocked.value.rule == rule and name not in str(blocked.value)
        assert re.fullmatch(rf"{area}/artifact-\d+", blocked.value.artifact)
        assert not workspace.exists()
        assert all(
            (stage / folder / filename).read_bytes() == payload
            for (folder, filename), payload in payloads.items()
        )
    else:
        published = list(_publish(stage, workspace, "synthetic", files, min_cell=15))
        assert published == [
            f"{folder}/synthetic/{filename}" for folder, filename in payloads
        ]
        assert all(
            (workspace / folder / "synthetic" / filename).read_bytes() == payload
            for (folder, filename), payload in payloads.items()
        )


@pytest.mark.parametrize(("floor", "count"), [(5, 5), (True, 1)])
def test_publish_rejects_invalid_min_cell(tmp_path, floor, count):
    stage = tmp_path / "stage"
    path = stage / "results" / "floor.csv"
    path.parent.mkdir(parents=True)
    path.write_text(f"group,n\nalpha,{count}\n", encoding="utf-8")

    workspace = tmp_path / "workspace"
    with pytest.raises(
        SandboxPublishBlockedError, match=r"^results/artifact-1: unsafe_artifact$"
    ):
        list(
            _publish(
                stage,
                workspace,
                "synthetic",
                [("results", Path(path.name))],
                min_cell=floor,
            )
        )
    assert not workspace.exists()


def test_publish_preserves_figure_size_limit(tmp_path):
    stage = tmp_path / "stage"
    path = stage / "figures" / "large.svg"
    path.parent.mkdir(parents=True)
    with path.open("wb") as target:
        target.write(b'<svg xmlns="http://www.w3.org/2000/svg"><text>Summary</text>')
        for _ in range(33):
            target.write(b" " * (1024**2))
        target.write(b"</svg>")

    files = [("figures", Path(path.name))]
    assert list(
        _publish(stage, tmp_path / "workspace", "synthetic", files, min_cell=10)
    )


def _ctx(tmp_path: Path, min_cell: int = 15) -> ToolContext:
    (tmp_path / "tables").mkdir(exist_ok=True)
    cfg = EngineConfig(engine="pi", min_cell=min_cell)
    return ToolContext("session", "run", tmp_path, {}, cfg, tmp_path / "guard.jsonl")


@pytest.mark.parametrize(
    ("target", "body", "rule", "secret_values"),
    [
        (
            "results/small.csv",
            "group,n,mean\nalpha,3,1.2\nbeta,20,4.5\n",
            "small_cell",
            ("1.2", "4.5", "alpha"),
        ),
        (
            "results/subj.json",
            '{"subject_id":"SYN-PRIVATE","n":20}',
            "identifier_key",
            ("SYN-PRIVATE",),
        ),
        (
            "results/timestamp.json",
            '{"admit_time":"2024-01-02","n":20}',
            "timestamp_blocked",
            ("2024-01-02",),
        ),
        (
            "code/sneaky.svg",
            '<svg xmlns="http://www.w3.org/2000/svg"><text>n=3</text></svg>',
            "small_cell",
            ("n=3",),
        ),
        (
            "results/admit_time_n_count.csv",
            "admit_time_n_count,age,lactate\n20,67,4.2\n",
            "timestamp_blocked",
            ("4.2", "67"),
        ),
        ("results/quoted_zero.txt", '{"n":0}', "small_cell", ('{"n":0}',)),
    ],
)
def test_sandbox_run_python_blocks_unsafe_publication(
    tmp_path, target, body, rule, secret_values
):
    code = (
        "from pathlib import Path\n"
        'Path("results/clean.json").write_text(\'{"n":20}\')\n'
        f"p = Path({target!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text({body!r})\n"
        'print(\'{"aggregates":{"alpha":{"n":20}}}\')'
    )
    result = dispatch("pe_sandbox_run_python", {"code": code}, _ctx(tmp_path))
    assert result["status"] == "error" and result["guard"] == "blocked"
    assert result["error_code"] == "sandbox_artifact_blocked"
    area = target.split("/")[0]
    assert result["data"]["reason"] == rule and Path(target).name not in json.dumps(result)
    assert re.fullmatch(rf"{area}/artifact-\d+", result["data"]["artifact"])
    assert len(result["files"]) == 1 and result["files"][0].endswith("/analysis.py")
    assert not any(list((tmp_path / d).rglob("*.*")) for d in ("results", "figures"))
    assert not list((tmp_path / "code").rglob("generated/*"))
    serialized = json.dumps(result)
    assert all(val not in serialized for val in secret_values)


def test_sandbox_run_python_publishes_clean_batch_including_code_figure(tmp_path):
    code = (
        "from pathlib import Path\n"
        "Path('results/aggregate.csv').write_text('group,n,mean\\nalpha,20,1.2\\n')\n"
        "Path('results/aggregate.json').write_text('{\"n\":20}')\n"
        "Path('results/summary.md').write_text('# Summary\\nAt hour 0, mean was 0.0, n=20.\\n')\n"
        "Path('figures/chart.svg').write_text('<svg/>')\n"
        "Path('code/clean.svg').write_text('<svg/>')\n"
        "Path('code/helper.py').write_text('# synthetic\\n')\n"
        'print(\'{"aggregates":{"alpha":{"n":20}}}\')'
    )
    result = dispatch("pe_sandbox_run_python", {"code": code}, _ctx(tmp_path))
    assert result["status"] == "ok" and result["guard"] == "passed"
    expected = {
        "analysis.py",
        "aggregate.csv",
        "aggregate.json",
        "summary.md",
        "chart.svg",
        "clean.svg",
        "helper.py",
    }
    assert {Path(p).name for p in result["files"]} == expected
    assert any("/generated/clean.svg" in p for p in result["files"])


@pytest.mark.parametrize(
    "bad_artifact",
    [
        "/etc/passwd",
        "results/../tables/x.csv",
        "tables/x.csv",
        "results/subject_id.csv",
        "results/2024-01-01.csv",
        "results/api_key.csv",
        "results/small.csv",
        "results/artifact-1/x",
        "results/",
        None,
        123,
    ],
)
def test_guard_output_drops_unsafe_blocked_artifact_path(tmp_path, bad_artifact):
    payload = {
        "status": "error",
        "error_code": "sandbox_artifact_blocked",
        "files": [],
        "data": {"artifact": bad_artifact, "reason": "leaked=3.71"},
    }
    out, status = guard_output(payload, _ctx(tmp_path, min_cell=10))
    assert status == "blocked" and out["data"] == {"reason": "unsafe_artifact"}


def test_repair_rollback_preserves_typed_publish_refusal(tmp_path):
    source = (
        "pythonimport os\nfrom pathlib import Path\n"
        "Path('code/sneaky.svg').write_text('<svg><text>n=3</text></svg>')\n"
        'print(\'{"aggregates":{"alpha":{"n":20}}}\')\n'
    )
    result = dispatch("pe_sandbox_run_python", {"code": source}, _ctx(tmp_path))
    assert (
        result["status"] == "error"
        and result["error_code"] == "sandbox_artifact_blocked"
    )
    assert result["data"] == {"artifact": "code/artifact-1", "reason": "small_cell"}
    script = tmp_path / result["files"][0]
    assert script.read_text(encoding="utf-8") == source
    records = [
        json.loads(line)
        for line in script.with_name("repair.jsonl").read_text().splitlines()
    ]
    assert [r["outcome"] for r in records] == ["ROLLED_BACK"]
    assert not list((tmp_path / "code").rglob("generated/*"))
