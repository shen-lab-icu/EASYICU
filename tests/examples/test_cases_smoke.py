"""Parser checks always run. Public-demo execution requires EASYICU_DEMO_ROOT."""

from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

import pytest

CASES = [
    ("cohort_table1", ("Cohort flow", "Table 1", "median [IQR]")),
    ("icu_exit_survival", ("Kaplan–Meier", "Cox |", "Age |")),
    ("external_validation", ("AUROC |", "Brier score |", "Observed minus mean")),
]


@pytest.mark.parametrize(("script", "_"), CASES)
def test_parser(script, _):
    module = import_module(f"examples.cases.{script}")
    parser = module.make_parser()
    assert parser.parse_args(["--data-root", "prepared"]).data_root == Path("prepared")
    for args in ([], ["--data-root", " "], ["--data-root"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(args)
        assert exc.value.code == 2


def test_missing_preparation(tmp_path, capsys):
    from examples.cases.cohort_table1 import main

    with pytest.raises(SystemExit) as exc:
        main(["--data-root", str(tmp_path)])
    assert exc.value.code == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "with the converter first" in result.err


def test_small_exclusion_is_masked(capsys):
    from examples.cases.cohort_table1 import report_flow

    report_flow([("All", 34), ("Included", 30), ("Analyzed", 15)])
    report = capsys.readouterr().out
    assert "All | suppressed" in report
    assert "Included | 30" in report
    assert "Analyzed | 20" in report


@pytest.mark.parametrize(("script", "headings"), CASES)
def test_demo_run(script, headings):
    root = os.environ.get("EASYICU_DEMO_ROOT")
    if not root:
        pytest.skip(
            "Set EASYICU_DEMO_ROOT to the prepared public-demo parent directory."
        )
    run = subprocess.run(
        [sys.executable, "-m", f"examples.cases.{script}", "--data-root", root],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert run.returncode == 0
    for heading in headings:
        assert heading in run.stdout
    assert run.stderr == ""
