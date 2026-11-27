"""Exercise a portable project through the live guarded dispatcher."""

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from zipfile import ZipFile

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.tools_data import input_hashes
from easyicu.research_agent.canonical_json import canonical_sha256

ARCHIVE = "results/reproducible_project.zip"
MEMBERS = {
    "README.md",
    "receipt.json",
    "definitions/used.md",
    "analysis/run.py",
    "analysis/recipe.json",
    "requirements.txt",
    "config.example.toml",
}
CANARIES = (
    "135792468",
    "2173-02-14",
    "sk-synthetic-sentinel-123456789",
    "synthetic-row-only",
)
MANUSCRIPT = ("manuscript.md", "manuscript.pdf", "references.bib")


def _source(path, extra=0, unused="", chart=False):
    path.mkdir(exist_ok=True)
    n = 43 + extra
    ids = [int(CANARIES[0]) + i for i in range(n)]
    start = pd.Timestamp(CANARIES[1])
    people = dict(subject_id=ids)
    stays = dict(people, hadm_id=ids, stay_id=ids, intime=start)
    admission = dict(people, hadm_id=ids, admittime=start)
    patients = dict(people, anchor_age=[30.0 + i % 17 for i in range(n)])
    patients.update(anchor_year=start.year, gender=["F"] * (n - 5) + ["M"] * 5)
    patients["synthetic_extra"] = CANARIES[2] + CANARIES[3] + unused
    tables = {
        "patients": patients,
        "icustays": dict(stays, outtime=start + pd.Timedelta(days=2)),
        "admissions": dict(admission, dischtime=start + pd.Timedelta(days=3)),
    }
    if chart:
        rows = []
        for item, hour, unit, level in (
            (220045, 1, "bpm", 65),
            (220052, 13, "mmHg", 75),
            (227290, 1, "", 0),
        ):
            rows.append(
                pd.DataFrame(
                    dict(
                        **people,
                        hadm_id=ids,
                        stay_id=ids,
                        itemid=item,
                        valueuom=unit,
                        charttime=start + pd.Timedelta(hours=hour),
                        valuenum=[
                            float(level + (20 if i % 2 else 0) + i % 3)
                            for i in range(n)
                        ],
                        value="CVVH" if item == 227290 else str(level),
                    )
                )
            )
        pd.concat(rows).to_parquet(path / "chartevents.parquet", index=False)
        tables["labevents"] = dict(
            people,
            hadm_id=ids,
            itemid=50912,
            charttime=start,
            valuenum=1.0,
            valueuom="mg/dL",
        )
    for name, columns in tables.items():
        pd.DataFrame(columns).to_parquet(path / f"{name}.parquet", index=False)


@pytest.fixture
def native(tmp_path, monkeypatch, request):
    variant = getattr(request, "param", "")
    path = tmp_path / "original"
    _source(path, chart=variant in ("trajectory", "first_per_hospitalization"))
    entry = dict(snapshot_id="synthetic", database="miiv", release="synthetic")
    entry.update(role="evolve", restriction="fixture", path=str(path))
    entry["manifest"] = input_hashes(path)
    registry = tmp_path / "snapshots.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    work = tmp_path / "work"
    work.mkdir()
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        work,
        entry
        | {
            "binding": "evaluator_snapshot",
            "format": "parquet",
            "registry_entry_sha256": canonical_sha256(entry),
        },
        EngineConfig(engine="pi", disabled_tool_groups=("safeguards",)),
        work / "guard.jsonl",
    )
    concepts = [{"key": "age"}, {"key": "sex"}]
    population = {"age_min": 20, "exclude_chronic_dialysis": False}
    model = dict(
        group_by="sex", group_levels=["Female", "Male"], variables=[{"column": "age"}]
    )
    method = "pe_methods_describe"
    if variant == "first":
        population["icu_stays"] = "first"
        concepts[0]["definition_versions"] = {"age": "raw_anchor_age"}
    if variant == "first_per_hospitalization":
        population["index_stay"] = variant
        concepts.extend(
            [
                dict(
                    key="crrt_mode_input",
                    window=dict(start_hours=0, end_hours=12, clip={"end": "none"}),
                    aggregation="any",
                ),
                dict(
                    key="kdigo_aki",
                    window=dict(start_hours=0, end_hours=24, clip={"end": "none"}),
                    aggregation="max",
                    absence="as_recorded",
                ),
            ]
        )
    if variant == "trajectory":
        concepts = [
            dict(
                key=key,
                window=dict(
                    start_hours=start, end_hours=start + 12, clip={"end": "none"}
                ),
                aggregation="mean",
            )
            for key, start in (("hr", 0), ("map", 12))
        ]
        method = "pe_methods_trajectory"
        model = dict(features=["hr", "map"], clusters=2)
    if variant == "protocol":
        ctx = replace(ctx, config=EngineConfig(engine="pi"))
    build = dispatch_recorded(
        "pe_data_build_table",
        dict(name="analysis", population=population, concepts=concepts),
        ctx,
    )
    assert build["status"] == "ok", (
        build.get("error_code"),
        build["data"].get("reason"),
    )
    args = dict(table_path="tables/analysis.parquet", model=model)
    if variant == "protocol":
        args.update(endpoint_id="primary", variant_id="alternate")
    fit = dispatch_recorded(method, args, ctx)
    assert fit["status"] == "ok", (fit.get("error_code"), fit["summary"])
    result = dispatch_recorded(
        "pe_results_record",
        dict(
            question="Summarize the invented cohort",
            database="MIMIC-IV",
            estimates=[
                row | {"status": "delivered"} if row["supported"] else row
                for row in fit["data"].get("estimates", [])
            ],
            tables=[t for t in fit["data"].get("tables", []) if t["id"] == "table_one"],
        ),
        ctx,
    )
    assert result["status"] == "ok"
    (work / "manuscript").mkdir()
    for name in MANUSCRIPT:
        (work / "manuscript" / name).write_text("Synthetic artifact\n")
    return ctx, path


def _unpack(tmp_path, ctx):
    result = dispatch_recorded("pe_export_package", {}, ctx)
    assert result["status"] == "ok", result.get("error_code")
    assert ARCHIVE in result["files"], result["data"].get("project_error_code")
    destination = tmp_path / "portable"
    with ZipFile(ctx.workspace / ARCHIVE) as archive:
        assert set(archive.namelist()) == MEMBERS
        assert len(archive.namelist()) == len(MEMBERS)
        for name in MEMBERS:
            content = archive.read(name)
            assert all(
                text.encode() not in content for text in (*CANARIES, str(tmp_path))
            )
        archive.extractall(destination)
    return destination


def _rerun(project, *args, python=sys.executable, env=None):
    return subprocess.run(
        [str(python), "analysis/run.py", *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )


def test_portable_roundtrip_and_mismatch(tmp_path, native):
    ctx, path = native
    project = _unpack(tmp_path, ctx)
    relocated = path.rename(tmp_path / "relocated")
    (project / "config.toml").write_text(
        'path = "../relocated"\nformat = "parquet"\n', encoding="utf-8"
    )
    result = _rerun(project)
    assert result.returncode == 0, result.stderr
    receipt = json.loads((project / "receipt.json").read_bytes())
    aggregate = project / "aggregate.json"
    reproduced = json.loads(aggregate.read_bytes())
    assert canonical_sha256(reproduced) == receipt["aggregate_digest"]
    rows = reproduced["tables"][0]["rows"]
    assert any("<10" in row or "suppressed" in row for row in rows)
    assert all(text.encode() not in aggregate.read_bytes() for text in CANARIES)
    delivered = json.loads(
        (ctx.workspace / "deliverables/result_tables.json").read_bytes()
    )
    assert {key: reproduced[key] for key in delivered} == delivered
    _source(relocated, unused="altered unused bytes")
    result = _rerun(project)
    assert result.returncode and result.stderr.strip() == "aggregate_digest_mismatch"
    assert not aggregate.exists()
    aggregate.write_text("{}")
    _source(relocated, extra=12)
    result = _rerun(project)
    assert result.returncode and result.stderr.strip() == "aggregate_digest_mismatch"
    assert not aggregate.exists()


def test_refusals_preserve_legacy_artifacts(tmp_path, native):
    ctx, _ = native
    _unpack(tmp_path, ctx)
    outputs = ("receipts/deliverables.json", "deliverables/result_tables.json")
    legacy = [(ctx.workspace / name).read_bytes() for name in outputs]
    cross = replace(ctx, source=ctx.source | {"database": "eicu"})
    result = dispatch_recorded("pe_export_package", {}, cross)
    assert result["data"]["project_error_code"] == "project_cross_database"
    assert ARCHIVE not in result["files"]
    assert [(ctx.workspace / name).read_bytes() for name in outputs] == legacy
    for params in (
        {"exposure_summaries": {"marker": {"denominator": None}}},
        {"interval_metadata": {"contrast": {"level": 0.95, "method": "Wald"}}},
    ):
        result = dispatch_recorded("pe_export_package", params, ctx)
        assert result["data"]["project_error_code"] == "project_unattributed_numbers"
        assert ARCHIVE not in result["files"]
    result = dispatch_recorded(
        "pe_export_package",
        {"outcomes": {"manual": {"denominator": 40, "statistics": {"mean": 3.25}}}},
        ctx,
    )
    assert result["data"]["project_error_code"] == "project_unattributed_numbers"
    assert ARCHIVE not in result["files"]
    releases = (
        "local copy /private/source",
        "db:/home/alice/mimic",
        "~alice/private/mimic",
        "db,/private/mimic",
        "db|/private/mimic",
        "data-root:/synthetic/private",
        "postgresql://fixture-user:fixture-pass@fixture.invalid/study",
        "fixture n=4",
        "4",
        "ABC-7182",
        *CANARIES,
        "",
    )
    for release in releases:
        bound = replace(ctx, source=ctx.source | {"release": release})
        refused = dispatch_recorded("pe_export_package", {}, bound)
        assert refused["data"]["project_error_code"] == "project_privacy_blocked"
        assert (
            ARCHIVE not in refused["files"] and not (ctx.workspace / ARCHIVE).exists()
        )

    dispatch_recorded("pe_sandbox_run_python", {"code": "print('{}')"}, ctx)
    result = dispatch_recorded("pe_export_package", {}, ctx)
    assert result["data"]["project_error_code"] == "project_sandbox_code"
    assert ARCHIVE not in result["files"]
    assert [(ctx.workspace / name).read_bytes() for name in outputs] == legacy


def test_preflight_rejects_missing_and_unknown_versions_and_order(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    receipt_path = project / "receipt.json"
    original = json.loads(receipt_path.read_bytes())
    # No local configuration is present. Version refusal must precede source access.
    for changed in (None, [["age@unknown", "sex@v1"]]):
        receipt = original.copy()
        if changed is None:
            receipt.pop("concept_definitions")
        else:
            receipt["concept_definitions"] = changed
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        result = _rerun(project)
        assert (
            result.returncode
            and result.stderr.strip() == "definition_version_unavailable"
        )
    recipe_path = project / "analysis/recipe.json"
    valid = recipe_path.read_text(encoding="utf-8")
    receipt_path.write_text(json.dumps(original), encoding="utf-8")
    for broken in ("", "{", "null", "{}", '{"calls":[],"calls":[]}', '{"calls":[]}'):
        recipe_path.write_text(broken, encoding="utf-8")
        result = _rerun(project)
        assert result.returncode and result.stderr.strip() == "project_invalid"
    recipe = json.loads(valid)
    recipe["calls"].reverse()
    original["recipe_digest"] = canonical_sha256(recipe)
    receipt_path.write_text(json.dumps(original), encoding="utf-8")
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    result = _rerun(project)
    assert result.returncode and result.stderr.strip() == "project_invalid"
    assert not (project / "aggregate.json").exists()


def test_refuses_frozen_multi_endpoint_amendment(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    ctx = replace(ctx, config=EngineConfig(engine="pi"))
    recipe = json.loads((project / "analysis/recipe.json").read_bytes())
    tool, arguments = recipe["calls"][-1]
    endpoint = dict(priority="primary", kind="descriptive", measure="proportion")
    spec = dict(
        idea_id="initial",
        discovery_db="miiv",
        population={},
        covariates=[{"key": "sex"}],
        outcome={"key": "age"},
        method=dict(tool=tool, arguments=arguments),
    )
    spec["endpoints"] = [
        endpoint | {"id": name, "outcome": {"key": key}}
        for name, key in (("mean-age", "age"), ("length of stay", "los_icu"))
    ]
    for args in (spec, spec | {"idea_id": "amended", "amends": "initial"}):
        frozen = dispatch_recorded("pe_spec_freeze", args, ctx)
        assert frozen["status"] == "ok", frozen.get("error_code")
    result = dispatch_recorded("pe_export_package", {}, ctx)
    assert result["status"] == "ok"
    assert result["data"]["project_error_code"] == "project_frozen_protocol"
    assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()
    recipe["calls"].insert(0, ["pe_spec_freeze", spec])
    (project / "analysis/recipe.json").write_text(json.dumps(recipe))
    assert _rerun(project).stderr.strip() == "project_frozen_protocol"


@pytest.mark.parametrize("age_min", [None, 41, 100])
def test_refuses_unprojected_delivery(native, age_min):
    ctx, _ = native
    if age_min is not None:
        ctx = replace(ctx, config=ctx.config.model_copy(update={"min_cell": 11}))
        args = dict(
            name="analysis", population={"age_min": age_min}, concepts=[{"key": "age"}]
        )
        assert dispatch_recorded("pe_data_build_table", args, ctx)["status"] == "ok"
        args, code = {"mode": "replace", "cohort_flow": []}, "project_missing_reasons"
    else:
        args = {"definitions": [{"key": "age", "role": "outcome"}]}
        code = "project_delivery_projection"
    assert dispatch_recorded("pe_results_record", args, ctx)["status"] == "ok"
    result = dispatch_recorded("pe_export_package", {}, ctx)
    assert result["status"] == "ok"
    assert result["data"]["project_error_code"] == code
    assert ARCHIVE not in result["files"]


@pytest.mark.parametrize(
    "native", ["first", "first_per_hospitalization", "trajectory"], indirect=True
)
def test_registered_definition_disclosures(tmp_path, native, request):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    notes = (project / "definitions/used.md").read_text()
    receipt = json.loads((project / "receipt.json").read_bytes())
    if request.node.callspec.params["native"] == "first":
        assert "age@raw_anchor_age" in notes and "age@v1" not in notes
        assert "Column only" in notes and "(first)" in notes
    elif request.node.callspec.params["native"] == "first_per_hospitalization":
        assert (
            "(first_per_hospitalization)" in notes and "crrt_mode_input@sha1-" in notes
        )
        assert "kdigo_aki@" in notes
    else:
        assert "/min" in notes
    assert all(pin in notes for pins in receipt["concept_definitions"] for pin in pins)
    (project / "config.toml").write_text('path = "../original"\nformat = "parquet"\n')
    assert _rerun(project).returncode == 0


@pytest.mark.parametrize("native", ["protocol"], indirect=True)
def test_table_only_method_protocol_labels(native):
    from easyicu.pi_engine.receipts import read_analysis

    ctx, _ = native
    (call,) = read_analysis(ctx)["analyses"]
    assert call["endpoint_id"] == "primary" and call["variant_id"] == "alternate"
    out = dispatch_recorded("pe_export_package", {}, ctx)
    assert out["data"]["project_error_code"] == "project_frozen_protocol"


def test_legacy_estimate_with_plain_id(tmp_path, native):
    ctx, _ = native
    # Older recorded estimates could have an ID without a model prefix.
    journal = ctx.workspace / "receipts/analysis_calls.json"
    saved = json.loads(journal.read_bytes())
    estimate = dict(
        id="plainid",
        label="Mean",
        measure="mean",
        estimate=1.5,
        n=40,
        method="describe",
        model_id="m1",
        supported=True,
    )
    saved["analyses"][0]["estimates"] = [estimate]
    journal.write_text(json.dumps(saved))
    args = {"estimates": [estimate | {"status": "delivered"}]}
    assert dispatch_recorded("pe_results_record", args, ctx)["status"] == "ok"
    _unpack(tmp_path, ctx)
