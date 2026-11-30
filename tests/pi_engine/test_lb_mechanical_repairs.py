"""Replay the legacy triggers with isolated synthetic Pi submissions."""

import errno
import json
import os
import resource
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import pytest

from easyicu.pi_engine import sandbox
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.repairs import receipts as repair_receipts
from easyicu.pi_engine.repairs.ast_edits import digest
from easyicu.pi_engine.repairs.records import Attempt
from easyicu.pi_engine.repairs.registry import Rule, propose

TOOL = "pe_sandbox_run_python"
PIPELINE = "tests/research_agent/integration/test_pipeline.py"
PREFIX = "pythonimport os\n"
ENV = 'from os import environ\nenviron["COHORT_PARQUET"] = "synthetic"\n'
READ = 'value = os.environ["COHORT_PARQUET"]\nassert value == "synthetic"\n'
NOBS = """\
from statsmodels.stats.proportion import proportion_confint
events, df = 3, list(range(20))
ci_lower, ci_upper = proportion_confint(count=events, n=len(df), method="wilson")
assert 0 < ci_lower < ci_upper < 1
"""
JSON = """\
import json

def json(value):
    return value

with open("results/step_summary.json", "w") as f:
    json.dump({"ok": True}, f, indent=2)

assert json("unchanged") == "unchanged"
"""
CASES = [
    pytest.param(ENV + READ, "missing_os_import_v1", id=f"{PIPELINE}:2853"),
    pytest.param(PREFIX + ENV + READ, "strip_python_prefix_v1", id=f"{PIPELINE}:2872"),
    pytest.param(NOBS, "proportion_confint_nobs_keyword_v1", id=f"{PIPELINE}:2911"),
    pytest.param(JSON, "restore_shadowed_json_module_v1", id=f"{PIPELINE}:3239"),
]


@pytest.fixture
def ctx(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "tables").mkdir(parents=True)
    (workspace / "tables" / "synthetic.csv").write_text(
        "measure,band\n" + "3.71,beta\n" * 23
    )
    return ToolContext(
        "session",
        "run",
        workspace,
        {},
        EngineConfig(engine="pi"),
        workspace / "guard.jsonl",
    )


def run(ctx, source):
    result = dispatch_recorded(TOOL, {"code": source}, ctx)
    script = ctx.workspace / result["files"][0]
    receipt = script.with_name("repair.jsonl")
    records = (
        [json.loads(line) for line in receipt.read_text().splitlines()]
        if receipt.exists()
        else []
    )
    return result, script.read_bytes(), records


@pytest.mark.parametrize("source,rule_id", CASES)
def test_original_case_replays_idempotently(ctx, source, rule_id, monkeypatch):
    captures = []
    capture = sandbox._capture

    def observed(argv):
        outputs = capture(argv)
        captures.append((outputs[0], sandbox._ACTIVE_RUN.get()[1]))
        return outputs

    monkeypatch.setattr(sandbox, "_capture", observed)
    result, effective, records = run(ctx, source)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert result["data"]["repair"] == rule_id
    assert [pair[0] for pair in captures] == [1, 0]
    assert captures[0][1] == captures[1][1]
    (record,) = records
    assert record["rule_id"] == rule_id
    assert record["outcome"] == "APPLIED"
    assert record["before_ast_hash"] == digest(source)
    assert record["after_ast_hash"] == digest(effective.decode())
    assert record["before_ast_hash"] != record["after_ast_hash"]
    assert set(record) == {
        "rule_id",
        "legacy_class",
        "before_ast_hash",
        "after_ast_hash",
        "outcome",
    }
    assert run(ctx, source)[1:] == (effective, records)
    again, unchanged, no_records = run(ctx, effective.decode())
    assert again["status"] == "ok"
    assert unchanged == effective
    assert no_records == []
    with pytest.raises(FrozenInstanceError):
        Attempt(**record).outcome = "ROLLED_BACK"


MUTANTS = [
    (PREFIX.replace("pythonimport", "pythonfrom"), "", 1),
    ("\n" + PREFIX, "", 2),
    (
        'os = None\nx = os.environ.get("HOME")\n',
        "NameError: name 'os' is not defined",
        2,
    ),
    ("x = os.unrelated()\n", "NameError: name 'os' is not defined", 1),
    (
        NOBS.replace("n=len", "nobs=len"),
        "TypeError: proportion_confint() got an unexpected keyword argument 'n'",
        3,
    ),
    (
        NOBS.replace("statsmodels.stats.proportion", "other_package"),
        "TypeError: proportion_confint() got an unexpected keyword argument 'n'",
        3,
    ),
    (
        JSON.replace("json.dump(", "json.load("),
        "AttributeError: 'function' object has no attribute 'dump'",
        7,
    ),
    (
        JSON.replace("def json(value)", "def other(value)"),
        "AttributeError: 'function' object has no attribute 'dump'",
        7,
    ),
]


def trace(path, line, diagnostic, source_line=""):
    return f'Traceback (most recent call last):\n  File "{path}", line {line}, in <module>\n    {source_line}\n{diagnostic}\n'.encode()


@pytest.mark.parametrize("source,diagnostic,line", MUTANTS)
def test_trigger_near_misses(source, diagnostic, line):
    path = "/synthetic/analysis.py"
    assert (
        propose(
            source,
            trace(path, line, diagnostic, source.splitlines()[line - 1].strip()),
            path,
        )
        is None
    )


@pytest.mark.parametrize(
    "stderr",
    [
        b"",
        b"\n",
        trace("/wrong/analysis.py", 1, "NameError: name 'os' is not defined"),
        trace("/synthetic/analysis.py", 2, "NameError: name 'os' is not defined"),
        trace("/synthetic/analysis.py", 1, "NameError: name 'os' is not defined") * 2,
        b"NameError: name 'os' is not defined",
        b"\xff\n",
    ],
)
def test_partial_duplicate_and_wrong_frame(stderr):
    assert (
        propose("value = os.environ.get('HOME')\n", stderr, "/synthetic/analysis.py")
        is None
    )


VALID = [
    'import json\nimport pandas as pd\nframe = pd.read_csv("tables/synthetic.csv")\n'
    'print(json.dumps({"aggregates": {"beta": {"n": int(len(frame))}}}))\n',
    'import os\nvalue = os.environ.get("HOME")\n',
    'import json\nassert json.dumps({"available": False})\n',
    'import pandas as pd\nassert pd.DataFrame({"range": [1.0, 2.0]}).shape == (2, 1)\n',
    "import pandas as pd\nassert pd.Series([True]).any()\n",
    'import pandas as pd\nassert pd.to_datetime("2001-01-01").year == 2001\n',
    'labels = ["Acute kidney injury", "90-day outcome", "In-hospital mortality"]\n',
    'print(\'{"aggregates":{"alpha":{"n":20},"beta":{"n":30}}}\')\n',
    'print(\'{"aggregates":{"alpha":{"n":0}}}\')\n',
    "print('{\"aggregates\":{}}')\n",
    'import csv\nwith open("results/table.csv", "w") as f:\n'
    '    csv.writer(f).writerows([["Outcomes of follow-up", "count"], ["Group alpha", 20]])\n',
    '"""Unicode café."""\r\nfrom __future__ import annotations\r\nimport os\r\n',
] + [f"value = {number}\nassert value > 0\n" for number in range(1, 10)]


@pytest.mark.parametrize("source", VALID, ids=[f"valid-{n}" for n in range(len(VALID))])
def test_correct_programs_stay_byte_identical(ctx, source):
    result, effective, records = run(ctx, source)
    assert result["status"] == "ok"
    assert effective == source.encode()
    assert records == []


ADVISORY = [
    (
        "numeric",
        "import pandas as pd\n"
        'frame = pd.DataFrame({"measure": ["1", "unknown"]})\n'
        'original = frame["measure"]\n'
        'value = pd.to_numeric(original, errors="coerce")\n'
        "loss_n = int((original.notna() & value.isna()).sum())\n",
        "lossy_numeric_coercion_guard_v1",
    ),
    (
        "bindings",
        "import pandas as pd\n"
        "series = pd.Series([1, 2])\nmask = pd.Series([True])\n"
        "result = series.loc[mask]\n",
        "pandas_boolean_index_alignment_v1",
    ),
    (
        "presentation",
        "import statsmodels.api as sm\n"
        "model = sm.Logit(y, X)\nresult = model.fit(disp=False)\n"
        'ci = result.conf_int()\ninterval_method = "profile_normal"\n',
        "statsmodels_interval_method_label_v1",
    ),
    (
        "method-substitution",
        "import sys\nsys.path[:] = []\nimport seaborn\n",
        "seaborn_matplotlib_fallback_v1",
    ),
]


@pytest.mark.parametrize(
    "family,source,rule_id", ADVISORY, ids=[case[0] for case in ADVISORY]
)
def test_excluded_family_is_advisory_only(ctx, family, source, rule_id):
    result, retained, records = run(ctx, source)
    assert retained == source.encode()
    assert "repair" not in result["data"]
    assert result["data"]["repair_advisories"] == [rule_id]
    (record,) = records
    assert record["rule_id"] == rule_id
    assert record["outcome"] == "ADVISORY"
    assert record["before_ast_hash"] == record["after_ast_hash"]


@pytest.mark.parametrize(
    "tail,code",
    [
        ('raise RuntimeError("synthetic failure")\n', "sandbox_failed"),
        (
            'print(\'{"aggregates":{"alpha":{"n":20,"n":2}}}\')\n',
            "sandbox_output_rejected",
        ),
        ('print(\'{"aggregates":{"alpha":\')\n', "sandbox_output_rejected"),
        (
            'import os as sy\nsy.symlink("elsewhere", "results/block.csv")\n',
            "sandbox_artifact_blocked",
        ),
        (
            'import os as sy\nsy.mkfifo("results/block.csv")\n',
            "sandbox_artifact_blocked",
        ),
        (
            'import os as sy\nsy.link("results/publish.json", "results/block.json")\n',
            "sandbox_artifact_blocked",
        ),
    ],
)
def test_failed_candidate_rolls_back(ctx, tail, code):
    source = (
        "value = os.environ.get('HOME')\n"
        'from pathlib import Path\nPath("results/publish.json").write_text(\'{"count": 20}\')\n'
        + tail
    )
    result, retained, records = run(ctx, source)
    assert result["error_code"] == code
    assert list((ctx.workspace / "results").iterdir()) == []
    assert retained == source.encode()
    assert [item["outcome"] for item in records] == ["ROLLED_BACK"]


@pytest.mark.parametrize(
    "arguments",
    [
        None,
        {},
        {"code": None},
        {"code": ""},
        {"code": "  \n"},
        {"code": "x", "extra": "x"},
    ],
)
def test_invalid_arguments_have_no_side_effects(ctx, arguments):
    result = dispatch_recorded(TOOL, arguments, ctx)
    assert result["status"] == "error"
    assert not (ctx.workspace / "code").exists()


def test_repaired_output_still_gets_small_cell_guard(ctx):
    source = PREFIX + 'print(\'{"aggregates":{"alpha":{"n":3},"beta":{"n":23}}}\')\n'
    result, _, records = run(ctx, source)
    assert result["status"] == "ok"
    assert result["guard"] == "redacted"
    assert result["data"]["aggregates"]["alpha"]["n"] == "<10"
    assert result["data"]["repair"] == "strip_python_prefix_v1"
    assert records[0]["outcome"] == "APPLIED"


def test_late_publication_error_leaves_only_original_script(ctx, monkeypatch):
    publish = sandbox._publish

    def interrupted(*args):
        yield from publish(*args)
        raise OSError("synthetic publication error")

    monkeypatch.setattr(sandbox, "_publish", interrupted)
    source = (
        PREFIX + "from pathlib import Path\n"
        'Path("results/staged.json").write_text(\'{"count": 20}\')\n'
    )
    result, retained, records = run(ctx, source)
    assert result["error_code"] == "sandbox_artifact_blocked"
    assert len(result["files"]) == 1
    assert not list((ctx.workspace / "results").iterdir())
    assert retained == source.encode()
    assert records[0]["outcome"] == "ROLLED_BACK"


def test_date_shaped_multipart_artifact_rolls_back_before_publish(ctx, monkeypatch):
    def unexpected_publish(*args):
        pytest.fail("A guarded artifact must be rejected before publication")

    monkeypatch.setattr(sandbox, "_publish", unexpected_publish)
    source = (
        'pythonimport os\nfrom pathlib import Path\n'
        'Path("results/2024/01").mkdir(parents=True)\n'
        'Path("results/2024/01/15.json").write_text(\'{"count": 20}\')\n'
        'print(\'{"aggregates":{"beta":{"n":20}}}\')\n'
    )
    result, retained, records = run(ctx, source)
    assert result["status"] == "error"
    assert result["guard"] == "blocked"
    assert result["error_code"] == "sandbox_artifact_blocked"
    assert result["data"]["reason"] == "timestamp_blocked"
    assert list((ctx.workspace / "results").rglob("*")) == []
    assert retained == source.encode()
    assert [item["outcome"] for item in records] == ["ROLLED_BACK"]


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "directory"])
@pytest.mark.parametrize("phase", ["repair", "rollback"])
def test_script_writes_refuse_symlink_hardlink_and_fifo(ctx, tmp_path, monkeypatch, kind, phase):
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("UNTOUCHED", encoding="utf-8")
    fifo_fd = None
    capture = sandbox._capture
    calls = 0

    def swap(argv):
        nonlocal calls, fifo_fd
        out = capture(argv)
        calls += 1
        if (phase == "repair" and calls == 1) or (phase == "rollback" and calls == 2):
            script = next(ctx.workspace.glob("code/sandbox-*/analysis.py"))
            script.unlink()
            if kind == "symlink":
                script.symlink_to(victim)
            elif kind == "hardlink":
                os.link(victim, script)
            elif kind == "fifo":
                os.mkfifo(script)
                fifo_fd = os.open(script, os.O_RDWR | os.O_NONBLOCK)
            else:
                script.mkdir()
        return out

    monkeypatch.setattr(sandbox, "_capture", swap)
    tail = 'raise RuntimeError("boom")\n' if phase == "rollback" else 'print(\'{"aggregates":{"a":{"n":20}}}\')\n'
    source = PREFIX + tail
    try:
        result = dispatch_recorded(TOOL, {"code": source}, ctx)
        assert result["status"] == "error"
        assert result["error_code"] == "sandbox_unavailable"
        assert victim.read_text(encoding="utf-8") == "UNTOUCHED"
        assert list((ctx.workspace / "results").rglob("*")) == []
        if fifo_fd is not None:
            with pytest.raises(BlockingIOError):
                os.read(fifo_fd, 64)
    finally:
        if fifo_fd is not None:
            os.close(fifo_fd)


def test_receipt_write_refuses_symlink_and_outside_workspace(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    sym_dir = ws / "sym_dir"
    sym_dir.symlink_to(outside)
    attempt = Attempt.record(Rule("SYNTACTIC", "strip_python_prefix_v1"), PREFIX, "import os\n", "APPLIED")
    with pytest.raises(OSError):
        repair_receipts.write(sym_dir, [attempt])
    assert not (outside / "repair.jsonl").exists()
    sub = outside / "nested"
    sub.mkdir()
    with pytest.raises(OSError):
        repair_receipts.write(sym_dir / "nested", [attempt], root=ws)
    with pytest.raises(OSError):
        repair_receipts.write(outside, [attempt], root=ws)
    assert not (sub / "repair.jsonl").exists()
    assert not (outside / "repair.jsonl").exists()


def test_receipt_write_preserves_existing_destination(tmp_path):
    attempt = Attempt.record(Rule("SYNTACTIC", "strip_python_prefix_v1"), PREFIX, "import os\n", "APPLIED")
    repair_receipts.write(tmp_path, [attempt])
    with pytest.raises(FileExistsError):
        repair_receipts.write(tmp_path, [attempt, attempt])
    (receipt,) = tmp_path.iterdir()
    assert receipt.name == "repair.jsonl"
    assert receipt.read_text().endswith("\n")
    assert [json.loads(line) for line in receipt.read_text().splitlines()] == [asdict(attempt)]


@pytest.mark.parametrize("installed", [False, True], ids=["file-size-limit", "after-rename"])
def test_late_receipt_error_rolls_back(ctx, monkeypatch, installed):
    write = repair_receipts.write

    def fail_late(directory, attempts, *, root):
        assert any((ctx.workspace / "results").glob("*/pub.json"))
        if installed:
            write(directory, attempts, root=root)
            assert (directory / "repair.jsonl").is_file()
            raise OSError("synthetic post-install error")

        (attempt,) = attempts
        cutoff = len(json.dumps(asdict(attempt), sort_keys=True).encode())
        limits = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (cutoff, limits[1]))
        try:
            with pytest.raises(OSError) as caught:
                write(directory, attempts, root=root)
            assert caught.value.errno == errno.EFBIG
            assert not (directory / "repair.jsonl").exists()
            raise caught.value
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)

    monkeypatch.setattr(repair_receipts, "write", fail_late)
    source = (
        PREFIX + 'from pathlib import Path\n'
        'Path("results/pub.json").write_text(\'{"count": 20}\')\n'
    )
    result = dispatch_recorded(TOOL, {"code": source}, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "sandbox_unavailable"
    assert result["files"] == []
    assert not list((ctx.workspace / "results").iterdir())
    (directory,) = (ctx.workspace / "code").iterdir()
    (script,) = directory.iterdir()
    assert script.name == "analysis.py"
    assert script.read_text() == source


def test_rollback_cleans_published_dirs_on_receipt_and_script_oserror(ctx, monkeypatch):
    real_write = repair_receipts.write
    locked: list[Path] = []

    def fail_readonly(directory, attempts, *, root=None):
        script = directory / "analysis.py"
        os.chmod(script, 0o400)
        os.chmod(directory, 0o500)
        locked.append(directory)
        return real_write(directory, attempts, root=root)

    monkeypatch.setattr(repair_receipts, "write", fail_readonly)
    source = (
        PREFIX + 'from pathlib import Path\n'
        'Path("results/pub.json").write_text(\'{"count": 20}\')\n'
        'Path("figures/chart.svg").write_text("<svg/>")\n'
        'Path("code/gen.py").write_text("x = 1\\n")\n'
    )
    try:
        result = dispatch_recorded(TOOL, {"code": source}, ctx)
    finally:
        for d in locked:
            os.chmod(d, 0o700)
            os.chmod(d / "analysis.py", 0o600)
    assert result["status"] == "error"
    assert result["error_code"] == "sandbox_unavailable"
    assert result["files"] == []
    assert list((ctx.workspace / "results").rglob("*")) == []
    assert list((ctx.workspace / "figures").rglob("*")) == []
    assert list(ctx.workspace.glob("code/sandbox-*/generated/gen.py")) == []
    assert len(locked) == 1


def test_advisory_only_receipt_oserror_cleans_published_dirs(ctx, monkeypatch):
    def fail_write(*_args, **_kwargs):
        raise OSError("synthetic receipt error")

    monkeypatch.setattr(repair_receipts, "write", fail_write)
    source = (
        ADVISORY[0][1]
        + 'from pathlib import Path\n'
        + 'Path("results/pub.json").write_text(\'{"count": 20}\')\n'
        + 'Path("figures/chart.svg").write_text("<svg/>")\n'
        + 'Path("code/gen.py").write_text("x = 1\\n")\n'
    )
    result = dispatch_recorded(TOOL, {"code": source}, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "sandbox_unavailable"
    assert result["files"] == []
    assert list((ctx.workspace / "results").rglob("*")) == []
    assert list((ctx.workspace / "figures").rglob("*")) == []
    assert list(ctx.workspace.glob("code/sandbox-*/generated")) == []


SYNTAX_FRAME = b'  File "/synthetic/analysis.py", line 1\n    pythonimport os\n                 ^^\nSyntaxError: invalid syntax\n'


@pytest.mark.parametrize(
    "stderr",
    [
        b"",
        b'  File "/wrong/analysis.py", line 1\n    x\nMemoryError\n',
        SYNTAX_FRAME.replace(b"/synthetic/", b"/wrong/"),
        SYNTAX_FRAME.replace(b"line 1", b"line 2"),
        SYNTAX_FRAME.replace(b"pythonimport os", b"pythonimport sys"),
        b'  File "/synthetic/analysis.py", line 1\n    pythonimport os\nMemoryError\n',
        SYNTAX_FRAME * 2,
        SYNTAX_FRAME.replace(b"    pythonimport os\n", b""),
        SYNTAX_FRAME.replace(b"    pythonimport os\n", b"    extra line\n    pythonimport os\n"),
        SYNTAX_FRAME.replace(b"    pythonimport os\n                 ^^", b"                 ^^\n    pythonimport os"),
        None,
    ],
)
def test_strip_prefix_requires_matching_syntax_error_stderr(stderr):
    assert propose(PREFIX, stderr, "/synthetic/analysis.py") is None


def test_strip_prefix_accepts_matching_syntax_error_stderr():
    proposed = propose(PREFIX, SYNTAX_FRAME, "/synthetic/analysis.py")
    assert proposed is not None
    assert proposed[0].rule_id == "strip_python_prefix_v1"
    assert proposed[1] == "import os\n"


def test_pre_retry_unsafe_artifact_reports_sandbox_artifact_blocked(ctx):
    source = (
        'from pathlib import Path\n'
        'Path("results/evil.json").symlink_to("elsewhere")\n'
        'value = os.environ.get("HOME")\n'
    )
    result, retained, records = run(ctx, source)
    assert result["status"] == "error"
    assert result["error_code"] == "sandbox_artifact_blocked"
    assert result["data"]["reason"] == "unsafe_artifact"
    assert retained == source.encode()
    assert [item["outcome"] for item in records] == ["ROLLED_BACK"]
    assert list((ctx.workspace / "results").rglob("*")) == []
    overflow = dispatch_recorded(TOOL, {"code": 'print("x" * 70000)\n'}, ctx)
    assert overflow["error_code"] == "sandbox_output_blocked"
