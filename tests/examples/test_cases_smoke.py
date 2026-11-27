from importlib import import_module
import os
from pathlib import Path

import pandas as pd
import pytest

from examples.cases import cohort_table1, icu_exit_survival, prepare_demo

CASES = [
    ("cohort_table1", ("Cohort flow", "Table 1", "median [IQR]")),
    ("icu_exit_survival", ("Kaplan–Meier", "Cox |", "Age |")),
    ("external_validation", ("AUROC |", "Brier score |", "Observed minus mean")),
]


@pytest.mark.parametrize(("script", "headings"), CASES)
def test_parser_and_demo(script, headings, capsys):
    module = import_module(f"examples.cases.{script}")
    parser = module.make_parser()
    assert parser.parse_args(["--data-root", "prepared"]).data_root == Path("prepared")
    failures = ([], ["--data-root", " "], ["--data-root"])
    for args in (*failures, ["--data-root", "~e5_no_such_user"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(args)
        assert exc.value.code == 2
    assert "~e5_no_such_user" not in capsys.readouterr().err
    if root := os.environ.get("EASYICU_DEMO_ROOT"):
        module.main(["--data-root", root])
        run = capsys.readouterr()
        assert all(heading in run.out for heading in headings)
        assert run.err == ""


def test_missing_preparation(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cohort_table1.main(["--data-root", str(tmp_path)])
    assert exc.value.code == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "with the converter first" in result.err


def test_flow_suppression(capsys):
    labels = ("All", "Included", "Analyzed")
    cohort_table1.report_flow(list(zip(labels, (34, 30, 15))))
    assert "All | suppressed\nIncluded | 30\nAnalyzed | 20" in capsys.readouterr().out
    cohort_table1.report_flow(list(zip(labels, (100, 70, 5))))
    assert "All | 100\nIncluded | 70\nAnalyzed | <10" in capsys.readouterr().out


def test_projected_cli_boundaries(tmp_path, capsys):
    dest = tmp_path / "miiv"
    for folder in ("hosp", "icu"):
        (tmp_path / folder).mkdir()
    ids = range(1, 41)
    keys = pd.DataFrame({"subject_id": ids, "hadm_id": ids})
    keys.to_csv(tmp_path / "hosp/admissions.csv.gz", index=False)
    ages = [40] * 15 + [60] * 15 + [float("inf")] * 10
    patients = keys.drop(columns="hadm_id")
    patients = patients.assign(gender="F", anchor_age=ages, anchor_year=2100)
    patients.to_csv(tmp_path / "hosp/patients.csv.gz", index=False)
    exits = ["2100-01-03"] * 15 + ["2100-01-09"] * 25
    stays = keys.assign(stay_id=ids, intime="2100-01-01", outtime=exits)
    stays.to_csv(tmp_path / "icu/icustays.csv.gz", index=False)
    projection = ["miiv", str(tmp_path), str(dest)]
    prepare_demo.main(projection)
    (dest / "unrelated.csv").touch()
    with pytest.raises(SystemExit) as reused:
        prepare_demo.main(projection)
    assert reused.value.code == 2
    assert "must be a new directory" in capsys.readouterr().err
    args = ["--data-root", str(tmp_path)]
    cohort_table1.main(args)
    assert "Keep valid ICU LOS ≥1 day and known sex | 20" in capsys.readouterr().out
    with pytest.raises(SystemExit) as cox:
        icu_exit_survival.main(args)
    report = capsys.readouterr()
    assert cox.value.code == 2 and "did not converge" in report.err
    assert "Kaplan–Meier" in report.out and "Cox |" not in report.out
