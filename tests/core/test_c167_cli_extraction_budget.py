from __future__ import annotations

import json

import pytest

from easyicu import api
from easyicu.api import extraction
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.runtime import memory_manager
from easyicu.scripts import extract_features as cli


@pytest.fixture
def budget_host(monkeypatch):
    memory = memory_manager.EffectiveMemoryInfo(16384, 8192, 12288, 4096, "cgroup_v2")
    monkeypatch.setattr(memory_manager, "get_effective_memory_info", lambda: memory)


@pytest.mark.parametrize("value", ("0", "-12", "nan", "inf"))
def test_extract_parser_rejects_invalid_budgets(value, capsys):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args([
            "extract", "--sources", "eicu", "--data-dirs", ".", "--memory-budget-mb=" + value,
        ])
    assert error.value.code == 2
    assert "invalid positive_memory_budget_mb value" in capsys.readouterr().err


def test_ordinary_extract_commits_its_default_guard_receipt(tmp_path, budget_host, monkeypatch):
    module = "invented_metrics"
    monkeypatch.setitem(CONCEPT_GROUPS_INTERNAL, module, ["age"])
    monkeypatch.setitem(extraction._EICU_ONESHOT_RSS_STOP_GIB, module, 8.0)
    monkeypatch.setattr(extraction, "_EICU_RSS_STOP_COHORT_MIN", 1)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "patient.csv").write_text("patientunitstayid,age\n1,45\n2,57\n")
    groups = tmp_path / "groups.json"
    groups.write_text('{"invented_group": ["age"]}')
    out = tmp_path / "out"
    assert cli.main([
        "extract", "--sources", "eicu", "--data-dirs", str(raw),
        "--output", str(out), "--groups-json", str(groups),
    ]) == 0
    receipt = json.loads((out / "eicu_resource_receipt.json").read_text())
    assert receipt["resource_budget"]["budget_mb"] == 9216
    assert receipt["resource_budget"]["source"] == "detected_default"
    assert receipt["rss_guard"]["invented_group"]["threshold_mb"] == 9216 * 0.84
    assert receipt["rss_guard"]["invented_group"]["resource_execution_limits"]["parallel_max_workers"] == 1
    assert (out / "eicu_invented_group.csv").is_file()


def test_minute_extract_passes_the_flag_and_provenance(tmp_path, budget_host, monkeypatch):
    args = [
        "extract", "--sources", "hirid", "--data-dirs", str(tmp_path),
        "--output", str(tmp_path / "out"), "--modules", "subhour_signals",
        "--memory-budget-mb", "4096.5",
    ]
    called = []
    monkeypatch.setattr(cli, "resolve_datasource", lambda *_: object())
    monkeypatch.setattr(api, "extract_database", lambda *_, **kwargs: called.append(kwargs))
    assert cli.main(args) == 0
    assert called[0]["resource_budget_mb"] == 4096.5
    assert called[0]["resource_budget_provenance"].source == "cli_flag"
