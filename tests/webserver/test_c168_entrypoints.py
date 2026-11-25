import json

from easyicu import api
from easyicu.api import extraction
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.webserver import dataio
from easyicu.webserver.jobs import JobManager


def _source(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    header = ["patientunitstayid", "patienthealthsystemstayid", "unitvisitnumber", "unittype",
              "age", "gender", "hospitaldischargestatus", "unitdischargeoffset"]
    values = ["11", "1", "1", "MICU", "65", "Female", "Alive", "1440"]
    (raw / "patient.csv").write_text(",".join(header) + "\n" + ",".join(values) + "\n")
    return raw


def test_app_runner_guards_production_and_records_replaced_loader(tmp_path, monkeypatch):
    raw = _source(tmp_path)
    modules = ["invented_alpha", "invented_beta"]
    for module in modules:
        monkeypatch.setitem(CONCEPT_GROUPS_INTERNAL, module, ["age"])
    calls = []
    original_guard = extraction.run_guarded_extraction

    def guard(*args, **kwargs):
        calls.append(kwargs["module"])
        return original_guard(*args, **kwargs)

    monkeypatch.setattr(extraction, "run_guarded_extraction", guard)
    manager = JobManager()
    job = manager.reserve("extract")
    output = tmp_path / "guarded"
    runner = dataio.make_export_runner(str(raw), "eicu", modules=modules, out_dir=str(output),
                                       include_feature_definitions=False)
    manager.run_reserved(job.id, runner)
    assert job.status == "done", job.error
    manifest = json.loads((output / "_manifest.json").read_text())
    assert calls == modules
    assert all(manifest["rss_guard"][module]["guard_code"] == "resource_budget_rss_monitored"
               for module in modules)

    original_loader = api.load_concepts
    monkeypatch.setattr(api, "load_concepts", lambda *a, **kw: original_loader(*a, **kw))
    output = tmp_path / "unguarded"
    job = manager.reserve("extract")
    runner = dataio.make_export_runner(str(raw), "eicu", modules=modules, out_dir=str(output),
                                       include_feature_definitions=False)
    manager.run_reserved(job.id, runner)
    assert job.status == "done", job.error
    manifest = json.loads((output / "_manifest.json").read_text())
    assert all(manifest["rss_guard"][module] == {
        "guard_code": "in_process_unguarded", "reason": "replaced_loader"
    } for module in modules)
