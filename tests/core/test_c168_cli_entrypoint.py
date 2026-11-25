import json

from easyicu.api import extraction
from easyicu.scripts import extract_features as cli


def test_cli_guards_production_and_records_replaced_loader(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    header = ["patientunitstayid", "patienthealthsystemstayid", "unitvisitnumber", "unittype",
              "age", "gender", "hospitaldischargestatus", "unitdischargeoffset"]
    values = ["11", "1", "1", "MICU", "65", "Female", "Alive", "1440"]
    (raw / "patient.csv").write_text(",".join(header) + "\n" + ",".join(values) + "\n")
    groups = {"invented_alpha": ["age"], "invented_beta": ["age"]}
    group_file = tmp_path / "groups.json"
    group_file.write_text(json.dumps(groups))
    calls = []
    original_guard = extraction.run_guarded_extraction

    def guard(*args, **kwargs):
        calls.append(kwargs["module"])
        return original_guard(*args, **kwargs)

    monkeypatch.setattr(extraction, "run_guarded_extraction", guard)
    output = tmp_path / "guarded"
    args = ["extract", "--sources", "eicu", "--data-dirs", str(raw), "--output", str(output),
            "--groups-json", str(group_file)]
    assert cli.main(args) == 0
    receipt = json.loads((output / "eicu_resource_receipt.json").read_text())
    assert calls == list(groups)
    assert all(receipt["rss_guard"][group]["guard_code"] == "resource_budget_rss_monitored"
               for group in groups)

    original_loader = cli.extract_groups
    monkeypatch.setattr(cli, "extract_groups", lambda *a, **kw: original_loader(*a, **kw))
    output = tmp_path / "unguarded"
    args[args.index("--output") + 1] = str(output)
    assert cli.main(args) == 0
    receipt = json.loads((output / "eicu_resource_receipt.json").read_text())
    assert all(receipt["rss_guard"][group] == {
        "guard_code": "in_process_unguarded", "reason": "replaced_loader"
    } for group in groups)
