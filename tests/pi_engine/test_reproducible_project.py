"""Exercise a portable project through the live guarded dispatcher."""

import json
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import reproducible_project as portable
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import scan_text_lines
from easyicu.pi_engine.methods_ext._survival_table_binding import build_table_key
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis, record_analysis
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.reproducible_project import Refusal, _db, _preflight
from easyicu.pi_engine.tools_data import input_hashes
from easyicu.research_agent.acquisition import first_icu_stay
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_bytes
from tests.pi_engine.test_w6_tools import ARGS
from tests.support.pi_plan_locks import freeze_protocol, with_plan_authority
from test_m1c_results import COMPLETE_MANUSCRIPT

ARCHIVE = "results/reproducible_project.zip"
CONFIG = 'path = "../original"\nformat = "parquet"\n'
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
PRIVATE_NAME = "cohort_alpha"
SECOND_NAME = "cohort_beta"
PRIVATE_LABEL = "Private synthetic cohort - retrospective review"
MANUSCRIPT = ("manuscript.md", "manuscript.pdf", "references.bib")
ICU_UNITS = [
    "Medical Intensive Care Unit (MICU)",
    "Surgical Intensive Care Unit (SICU)",
]
ADDITIONAL_ICU_UNITS = [
    "Cardiac Vascular Intensive Care Unit (CVICU)",
    "Coronary Care Unit (CCU)",
]


def _source(path, extra=0, unused="", chart=False, unit_levels=(), aki_any=False):
    path.mkdir(exist_ok=True)
    n = 43 + extra
    ids = [int(CANARIES[0]) + i for i in range(n)]
    start = pd.Timestamp(CANARIES[1])
    people = dict(subject_id=ids)
    stays = dict(people, hadm_id=ids, stay_id=ids)
    admission = dict(people, hadm_id=ids, admittime=start)
    patients = dict(people, anchor_age=[30.0 + i % 17 for i in range(n)])
    patients.update(anchor_year=start.year, gender=["F"] * (n - 5) + ["M"] * 5)
    patients["synthetic_extra"] = CANARIES[2] + CANARIES[3] + unused
    tables = {
        "patients": patients,
        "icustays": dict(stays, intime=start, outtime=start + pd.Timedelta(days=2)),
        "admissions": dict(admission, dischtime=start + pd.Timedelta(days=3)),
    }
    if unit_levels:
        tables["icustays"]["first_careunit"] = [unit_levels[i % 2] for i in range(n)]
        tables["services"] = dict(
            hadm_id=ids,
            transfertime=start,
            curr_service=["MED" if i % 4 < 2 else "SURG" for i in range(n)],
        )
    if chart:
        rows = []
        for item, hour, unit, level in (
            (220045, 1, "bpm", 65),
            (220052, 13, "mmHg", 75),
            (227290, 1, "", 0),
        ):
            if aki_any and item != 220045:
                continue
            values = [float(level + (20 if i % 2 else 0) + i % 3) for i in range(n)]
            rows.append(
                pd.DataFrame(
                    dict(
                        stays,
                        itemid=item,
                        valueuom=unit,
                        valuenum=values,
                        charttime=start + pd.Timedelta(hours=hour),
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
        if aki_any:
            baseline = pd.DataFrame(tables["labevents"])
            later = baseline.assign(charttime=start + pd.Timedelta(hours=12))
            later.loc[later.index < n // 2, "valuenum"] = 3.0
            tables["labevents"] = pd.concat([baseline, later])
    for name, columns in tables.items():
        pd.DataFrame(columns).to_parquet(path / f"{name}.parquet", index=False)


@pytest.fixture
def native(tmp_path, monkeypatch, request):
    # The harness imports the checkout before the shared venv's installed wheel.
    checkout = Path(__file__).resolve().parents[2]
    metadata = tomllib.loads((checkout / "pyproject.toml").read_text())["project"]
    version, site = metadata["version"], tmp_path / "editable"
    info = site / f"easyicu-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Name: easyicu\nVersion: {version}\n")
    (info / "direct_url.json").write_text(
        json.dumps(dict(url=checkout.as_uri(), dir_info={"editable": True}))
    )
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("PYTHONPATH", str(site), prepend=os.pathsep)
    variant = getattr(request, "param", "")
    path = tmp_path / "original"
    units = {
        "registered_units": ICU_UNITS,
        "additional_units": ADDITIONAL_ICU_UNITS,
        "unregistered_units": [ICU_UNITS[0], CANARIES[3]],
    }
    _source(
        path,
        chart=variant
        in (
            "extension",
            "trajectory",
            "first_per_hospitalization",
            "aki_any",
            "criteria",
            "aliased_criteria",
        ),
        unit_levels=units.get(variant, ()),
        aki_any=variant == "aki_any",
    )
    entry = dict(
        snapshot_id="synthetic",
        database="miiv",
        release="synthetic",
        role="evolve",
        restriction="fixture",
        path=str(path),
        manifest=input_hashes(path),
    )
    registry = tmp_path / "snapshots.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "baseline"))
    work = tmp_path / "work"
    work.mkdir()
    binding = dict(
        binding="evaluator_snapshot",
        format="parquet",
        registry_entry_sha256=canonical_sha256(entry),
    )
    disabled = () if variant in ("protocol", "advisory") else ("safeguards",)
    config = EngineConfig(engine="pi", disabled_tool_groups=disabled)
    ctx = ToolContext(
        "synthetic", "synthetic", work, entry | binding, config, work / "guard.jsonl"
    )
    concepts = [{"key": "age"}, {"key": "sex"}]
    population = {"age_min": 20, "exclude_chronic_dialysis": False}
    if variant == "empty_population":
        population = {}
    if variant in ("dialysis_unavailable", "dialysis_empty"):
        population["exclude_chronic_dialysis"] = True
        if variant == "dialysis_empty":
            population["age_min"] = 100
    model = dict(
        group_by="sex", group_levels=["Female", "Male"], variables=[{"column": "age"}]
    )
    if variant == "aki_any":
        concepts.append(
            dict(
                key="kdigo_aki",
                aggregation="any",
                absence="as_recorded",
                window=dict(start_hours=0, end_hours=24, clip={"end": "none"}),
            )
        )
        model.update(group_by="kdigo_aki", group_levels=["false", "true"])
    method = "pe_methods_describe"
    if variant == "first":
        population["icu_stays"] = "first"
        population["age_min"] = 34.25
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
    name = PRIVATE_NAME if variant == "portable_names" else "analysis"
    args = dict(name=name, population=population, concepts=concepts)
    if variant in ("criteria", "aliased_criteria"):
        population["criteria"] = [
            dict(
                key=key,
                action="exclude",
                missing_policy="treat_as_not_met",
                window=dict(start_hours=-15.0, end_hours=0.0),
            )
            for key in (
                ("aki_reference", "aki_severe_reference", "aki_stage_reference")
                if variant == "aliased_criteria"
                else ("rrt",)
            )
        ]
    build = dispatch_recorded("pe_data_build_table", args, ctx)
    assert build["status"] == "ok", build.get("error_code")
    if variant == "dialysis_empty":
        return ctx, path
    args = dict(table_path=f"tables/{name}.parquet", model=model)
    if variant == "protocol":
        args.update(endpoint_id="primary", variant_id="alternate")
    fit = dispatch_recorded(method, args, ctx)
    assert fit["status"] == "ok", (fit.get("error_code"), fit["summary"])
    estimates = [
        row | {"status": "delivered"} if row["supported"] else row
        for row in fit["data"].get("estimates", [])
    ]
    tables = [t for t in fit["data"].get("tables", []) if t["id"] == "table_one"]
    delivery = dict(
        question=PRIVATE_LABEL,
        database="MIMIC-IV",
        estimates=estimates,
        tables=tables,
    )
    assert dispatch_recorded("pe_results_record", delivery, ctx)["status"] == "ok"
    (work / "manuscript").mkdir()
    # S2805/LB-13: export tests exercise delivery with a complete synthetic manuscript.
    (work / "manuscript" / "manuscript.md").write_text(
        COMPLETE_MANUSCRIPT, encoding="utf-8"
    )
    (work / "manuscript" / "manuscript.pdf").write_text(
        "Synthetic artifact.", encoding="utf-8"
    )
    (work / "manuscript" / "references.bib").write_text(
        "@misc{synthetic,title={Synthetic example}}\n", encoding="utf-8"
    )
    # S2805/LB-13: acknowledge the one-time nudge triggered by the complete bibliography.
    assert dispatch("pe_export_package", {}, ctx)["status"] == "ok"
    return ctx, path


def _export(ctx, **args):
    return dispatch_recorded("pe_export_package", args, ctx)


def _unpack(tmp_path, ctx):
    result = _export(ctx)
    assert result["status"] == "ok", result.get("error_code")
    assert ARCHIVE in result["files"], result["data"].get("project_error_code")
    destination = tmp_path / "portable"
    with ZipFile(ctx.workspace / ARCHIVE) as archive:
        assert set(archive.namelist()) == MEMBERS
        assert len(archive.namelist()) == len(MEMBERS)
        for name in MEMBERS:
            content = archive.read(name)
            assert all(
                text.encode() not in content
                for text in (
                    *CANARIES,
                    str(tmp_path),
                    PRIVATE_NAME,
                    SECOND_NAME,
                    PRIVATE_LABEL,
                )
            )
        archive.extractall(destination)
    return destination


def _rerun(project, *args, python=sys.executable, env=None):
    cmd = [str(python), "analysis/run.py", *args]
    # Allow cold scientific-library imports and replay under loaded CI workers.
    return subprocess.run(
        cmd, cwd=project, env=env, capture_output=True, text=True, timeout=300
    )


def _json(path):
    return json.loads(path.read_bytes())


def _reconciliation(path, time_column="age"):
    return dict(
        method="event_time_reconciliation",
        params=dict(
            table_path=path,
            model=dict(
                event_column="sex",
                time_column=time_column,
                event_levels=["Female", "Male"],
                censored_level="Female",
            ),
        ),
    )


def test_extension_receipt_binds_canonical_table(native):
    ctx, _ = native
    journal = read_analysis(ctx)
    canonical = "tables/analysis.parquet"
    build = journal["tables"][canonical]
    for invalid in (canonical, "", build_table_key(build | {"name": "other"})):
        refused = dispatch_recorded("pe_methods_ext", _reconciliation(invalid), ctx)
        assert refused["error_code"] == "pe_invalid_arguments"
        assert read_analysis(ctx)["analyses"] == journal["analyses"]
    args = _reconciliation(build_table_key(build))
    result = dispatch_recorded("pe_methods_ext", args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    receipt = read_analysis(ctx)["analyses"][-1]
    assert receipt["arguments"] == args
    assert receipt["effective_arguments"] == _reconciliation(canonical)
    assert receipt["table"] == build


def test_native_survival_receipt_rejects_key_after_rebuild(native):
    ctx, _ = native
    tool = "pe_methods_ext"
    canonical = "tables/analysis.parquet"
    build = read_analysis(ctx)["tables"][canonical]
    args = _reconciliation(build_table_key(build))
    other = dispatch_recorded("pe_data_build_table", build | {"name": "audit"}, ctx)
    assert other["status"] == "ok"

    result = dispatch_recorded(tool, args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert read_analysis(ctx)["analyses"][-1]["table"] == build

    changed = build | {"population": build["population"] | {"age_min": 31}}
    assert dispatch_recorded("pe_data_build_table", changed, ctx)["status"] == "ok"
    rebuilt = read_analysis(ctx)
    with pytest.raises(ValueError, match="Missing canonical survival table"):
        record_analysis(ctx, tool, args, result)
    assert read_analysis(ctx) == rebuilt


def test_auxiliary_extension_refuses_portable_export(native):
    ctx, _ = native
    args = dict(method="evalue", params=dict(estimate=2, estimate_type="rr"))
    result = dispatch_recorded("pe_methods_ext", args, ctx)
    assert result["status"] == "ok"
    receipt = read_analysis(ctx)["analyses"][-1]
    assert receipt["arguments"] == args and receipt["table"] is None
    exported = _export(ctx)
    assert exported["data"].get("project_error_code") == "project_calls_incomplete"
    assert ARCHIVE not in exported["files"] and not (ctx.workspace / ARCHIVE).exists()


def test_unbound_survival_receipt_with_stale_key_refuses_portable_export(native):
    ctx, _ = native
    build = read_analysis(ctx)["tables"]["tables/analysis.parquet"]
    args = _reconciliation(build_table_key(build))
    assert dispatch_recorded("pe_methods_ext", args, ctx)["status"] == "ok"
    journal = read_analysis(ctx)
    journal["analyses"][-1].update(
        table=None,
        effective_arguments=_reconciliation(build_table_key(build | {"name": "other"})),
    )
    (ctx.workspace / "receipts/analysis_calls.json").write_text(json.dumps(journal))
    result = _export(ctx)
    assert result["data"]["project_error_code"] == "project_calls_incomplete"
    assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()


def test_bound_survival_receipt_refuses_inconsistent_binding(native):
    ctx, _ = native
    build = read_analysis(ctx)["tables"]["tables/analysis.parquet"]
    args = _reconciliation(build_table_key(build))
    assert dispatch_recorded("pe_methods_ext", args, ctx)["status"] == "ok"
    journal = read_analysis(ctx)
    row = journal["analyses"][-1]
    for patch in (
        dict(arguments=_reconciliation(build_table_key(build | {"name": "other"}))),
        dict(effective_arguments=_reconciliation("tables/other.parquet")),
        dict(table=build | {"name": "other"}),
    ):
        journal["analyses"][-1] = row | patch
        (ctx.workspace / "receipts/analysis_calls.json").write_text(json.dumps(journal))
        result = _export(ctx)
        assert result["data"].get("project_error_code") == "project_calls_incomplete"
        assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()


@pytest.mark.parametrize("method", ["evalue", "event_time_reconciliation"])
def test_analysis_journal_parsing_respects_native_survival_scope(native, method):
    ctx, _ = native
    journal = read_analysis(ctx)
    args = _reconciliation(build_table_key(journal["tables"]["tables/analysis.parquet"]))
    raw = (path := ctx.workspace / "receipts/analysis_calls.json").read_text()
    if method == "evalue":
        path.write_text('{"tables": {}, ' + raw[1:])
        args = dict(method=method, params=dict(estimate=2, estimate_type="rr"))
        result = dispatch_recorded("pe_methods_ext", args, ctx)
        assert (result["status"], result["guard"]) == ("ok", "passed")
        assert read_analysis(ctx)["analyses"][-1]["arguments"] == args
        return
    for invalid in (raw.rstrip()[:-1], "", "null", "{}", '{"tables": {}, ' + raw[1:]):
        path.write_text(invalid)
        result = dispatch_recorded("pe_methods_ext", args, ctx)
        assert result.get("error_code") == "pe_invalid_arguments"
        assert path.read_text() == invalid
    result = _export(ctx)
    assert result["data"].get("project_error_code") == "project_calls_incomplete"
    assert ARCHIVE not in result["files"]


@pytest.mark.parametrize("native", ["extension"], indirect=True)
def test_project_replays_extension_on_its_bound_build(tmp_path, native):
    ctx, _ = native
    regular = read_analysis(ctx)["analyses"][0]
    heart_rate = dict(
        key="hr", window=dict(start_hours=0, end_hours=12), aggregation="mean"
    )
    concepts = [*regular["table"]["concepts"], heart_rate]
    build = regular["table"] | {"name": "audit", "concepts": concepts}
    assert dispatch_recorded("pe_data_build_table", build, ctx)["status"] == "ok"
    key = build_table_key(read_analysis(ctx)["tables"]["tables/audit.parquet"])
    args = _reconciliation(key, "hr")
    assert dispatch_recorded("pe_methods_ext", args, ctx)["status"] == "ok"
    project = _unpack(tmp_path, ctx)
    recipe_path = project / "analysis/recipe.json"
    recipe = _json(recipe_path)
    assert recipe["calls"][-2][0] == "pe_data_build_table"
    assert recipe["calls"][-2][1]["name"] == "t2"
    assert recipe["calls"][-1] == [
        "pe_methods_ext",
        _reconciliation("tables/t2.parquet", "hr"),
    ]
    assert key not in recipe_path.read_text()
    (project / "config.toml").write_text(CONFIG)
    result = _rerun(project)
    assert result.returncode == 0, result.stderr
    assert (project / "aggregate.json").is_file()

    params = recipe["calls"][-1][1]["params"]
    for invalid in ("tables/t3.parquet", key):
        params["table_path"] = invalid
        with pytest.raises(KeyError):
            _preflight(recipe, ctx.config, "miiv")
    params["table_path"] = "tables/t1.parquet"
    with pytest.raises(Refusal, match="project_privacy_blocked"):
        _preflight(recipe, ctx.config, "miiv")
    params["table_path"] = "tables/t2.parquet"
    model = params["model"]
    model["time_column"] = None
    with pytest.raises(ValidationError):
        _preflight(recipe, ctx.config, "miiv")
    model["time_column"] = CANARIES[-1]
    with pytest.raises(Refusal, match="project_privacy_blocked"):
        _preflight(recipe, ctx.config, "miiv")
    recipe_path.write_text(json.dumps(recipe))
    _expect_refusal(project, "project_privacy_blocked")
    assert not (project / "aggregate.json").exists()


def _expect_refusal(project, code, *args):
    replay = _rerun(project, *args)
    assert replay.returncode and replay.stderr.strip() == code


@pytest.mark.parametrize(
    ("native", "registered", "labels"),
    [
        ("registered_units", True, ICU_UNITS),
        ("unregistered_units", False, [ICU_UNITS[0], CANARIES[3]]),
        ("additional_units", True, ADDITIONAL_ICU_UNITS),
    ],
    indirect=["native"],
)
def test_portable_categorical_projection(tmp_path, native, registered, labels):
    ctx, _ = native
    call = read_analysis(ctx)["analyses"][0]
    build = call["table"] | dict(
        name="categorical",
        concepts=[{"key": key} for key in ("age", "icu_unit_type", "adm")],
    )
    assert dispatch_recorded("pe_data_build_table", build, ctx)["status"] == "ok"
    args = dict(
        table_path="tables/categorical.parquet",
        model=dict(
            group_by="icu_unit_type",
            group_levels=labels,
            p_values_required=True,
            variables=[
                dict(column="age", test="welch_t_or_anova"),
                dict(
                    column="adm",
                    summary="count_percent",
                    levels=["med", "surg"],
                    test="chi_square_with_fisher_exact_for_sparse_2x2",
                ),
            ],
        ),
    )
    fit = dispatch_recorded("pe_methods_describe", args, ctx)
    assert fit["status"] == "ok", fit.get("error_code")
    tables = [t for t in fit["data"]["tables"] if t["id"] == "table_one"]
    assert (
        tables
        and dispatch_recorded(
            "pe_results_record",
            dict(mode="replace", cohort_flow=[], tables=tables),
            ctx,
        )["status"]
        == "ok"
    )
    if not registered:
        result = _export(ctx)
        assert result["status"] == "ok"
        assert result["data"]["project_error_code"] == "project_privacy_blocked"
        assert "deliverables/result_tables.json" in result["files"]
        assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()
        return

    project = _unpack(tmp_path, ctx)
    config = project / "config.toml"
    config.write_text(CONFIG)
    replay = _rerun(project)
    assert replay.returncode == 0, replay.stderr
    receipt = _json(project / "receipt.json")
    assert (
        canonical_sha256(_json(project / "aggregate.json"))
        == receipt["aggregate_digest"]
    )
    assert "icu_unit_type@v1" in receipt["concept_definitions"][-1]
    config.unlink()
    path = project / "analysis/recipe.json"
    recipe = _json(path)
    model = recipe["calls"][-1][1]["model"]
    assert model["group_levels"] == labels
    assert model["variables"][1]["levels"] == ["med", "surg"]
    for values, disallowed in (
        (
            model["group_levels"],
            ["med", "Female", "true", "icu_unit_type", "", CANARIES[1]],
        ),
        (model["variables"][1]["levels"], [labels[0], "Female", CANARIES[2]]),
    ):
        original = values[0]
        for value in disallowed:
            values[0] = value
            path.write_text(json.dumps(recipe))
            _expect_refusal(project, "project_privacy_blocked")
            assert not (project / "aggregate.json").exists()
        values[0] = original
    model["variables"][0]["column"] = "med"
    path.write_text(json.dumps(recipe))
    _expect_refusal(project, "project_privacy_blocked")
    model["variables"][0]["column"] = "age"
    recipe["calls"][-2:] = reversed(recipe["calls"][-2:])
    for broken in ("null", "{", json.dumps(recipe)):
        path.write_text(broken)
        _expect_refusal(project, "project_invalid")


def _portable_recipe(build, method, model):
    args = dict(table_path="tables/t1.parquet", model=model)
    calls = [["pe_data_build_table", build], [f"pe_methods_{method}", args]]
    return dict(calls=calls, estimates=[], tables=[])


def test_portable_named_method_levels():
    config = EngineConfig(engine="pi", disabled_tool_groups=("safeguards",))
    build = dict(name="t1", concepts=[{"key": key} for key in ("age", "sex", "death")])
    sex = dict(name="sex", levels=["Female", "Male"])
    term = sex | dict(
        role="exposure",
        coding="binary",
        reference_level="Female",
        transform="treatment_contrast",
    )
    age = dict(name="age", role="covariate", coding="continuous", transform="identity")
    ipw = dict(
        outcome="death", exposure="sex", estimator="logistic", model_terms=[term, age]
    )
    variable = sex | dict(method="logistic")
    imputation = dict(strategy="multiple_imputation", m=5, iterations=5, seed=42)
    imputation.update(variables=[variable], auxiliaries=["sex"])
    missing = dict(outcome="death", covariates=["age"], imputation=imputation)
    for method, model, categorical in (
        ("ipw_missing", ipw, term),
        ("missing_data", missing, variable),
    ):
        recipe = _portable_recipe(build, method, model)
        _preflight(recipe, config, "miiv")
        categorical["levels"] = ["Female", "age"]
        with pytest.raises(Refusal, match="project_privacy_blocked"):
            _preflight(recipe, config, "miiv")


def test_portable_unit_levels_follow_bound_source():
    config = EngineConfig(engine="pi")
    build = dict(name="t1", concepts=[{"key": key} for key in ("age", "icu_unit_type")])
    model = dict(group_by="icu_unit_type", variables=[{"column": "age"}])
    model["group_levels"] = ["Med-Surg ICU", "MICU"]
    recipe = _portable_recipe(build, "describe", model)
    _preflight(recipe, config, _db(" eicu_demo "))
    for database, labels in first_icu_stay.ICU_UNIT_TYPE_LEVELS.items():
        for left, right in zip(labels, (*labels[1:], labels[0])):
            model["group_levels"] = [left, right]
            _preflight(recipe, config, database)
            with pytest.raises(Refusal, match="project_privacy_blocked"):
                _preflight(recipe, config, "eicu" if database == "miiv" else "miiv")
    window = dict(start_hours=0, end_hours=24)
    build["concepts"][1] = dict(key="vent_mode", window=window, aggregation="count")
    model.update(group_by="vent_mode", group_levels=["volume", "pressure"])
    with pytest.raises(Refusal, match="project_privacy_blocked"):
        _preflight(recipe, config, "miiv")


@pytest.mark.parametrize("native", ["portable_names"], indirect=True)
def test_portable_roundtrip_and_mismatch(tmp_path, native, monkeypatch):
    ctx, path = native
    call = read_analysis(ctx)["analyses"][0]
    population = call["table"]["population"] | {"age_min": 35}
    build = call["table"] | dict(name=SECOND_NAME, population=population)
    assert dispatch_recorded("pe_data_build_table", build, ctx)["status"] == "ok"
    args = call["effective_arguments"] | dict(
        table_path=f"tables/{SECOND_NAME}.parquet"
    )
    fit = dispatch_recorded(call["tool"], args, ctx)
    tables = [t for t in fit["data"]["tables"] if t["id"] == "table_one"]
    args = dict(mode="replace", cohort_flow=[], tables=tables)
    assert dispatch_recorded("pe_results_record", args, ctx)["status"] == "ok"
    project = _unpack(tmp_path, ctx)
    calls = _json(project / "analysis/recipe.json")["calls"]
    notes = (project / "definitions/used.md").read_text()
    for n, name in enumerate(("t1", "t2")):
        assert calls[2 * n][1]["name"] == name
        assert calls[2 * n + 1][1]["table_path"] == f"tables/{name}.parquet" in notes
    relocated = path.rename(tmp_path / "relocated")
    (project / "config.toml").write_text(CONFIG.replace("original", "relocated"))
    with monkeypatch.context() as ambient:
        ambient.setenv("PI_ENGINE_BASELINE_ROOT", str(relocated))
        result = _rerun(project)
    assert result.returncode == 0, result.stderr
    receipt = _json(project / "receipt.json")
    aggregate = project / "aggregate.json"
    reproduced = _json(aggregate)
    assert canonical_sha256(reproduced) == receipt["aggregate_digest"]
    rows = reproduced["tables"][0]["rows"]
    assert any("<10" in row or "suppressed" in row for row in rows)
    assert all(text.encode() not in aggregate.read_bytes() for text in CANARIES)
    delivered = _json(ctx.workspace / "deliverables/result_tables.json")
    assert {key: reproduced[key] for key in delivered} == delivered
    _source(relocated, unused="altered unused bytes")
    _expect_refusal(project, "aggregate_digest_mismatch")
    assert not aggregate.exists()
    aggregate.write_text("{}")
    _source(relocated, extra=12)
    _expect_refusal(project, "aggregate_digest_mismatch")
    assert not aggregate.exists()


def test_refusals_preserve_legacy_artifacts(tmp_path, native):
    ctx, _ = native
    empty = tmp_path / "empty"
    empty.mkdir()
    missing = _export(replace(ctx, workspace=empty))
    assert missing["error_code"] == "export_package_failed" and not missing["data"]
    _unpack(tmp_path, ctx)
    outputs = ("receipts/deliverables.json", "deliverables/result_tables.json")
    legacy = [(ctx.workspace / name).read_bytes() for name in outputs]
    cross = replace(ctx, source=ctx.source | {"database": "eicu"})
    result = _export(cross)
    assert result["data"]["project_error_code"] == "project_cross_database"
    assert ARCHIVE not in result["files"]
    assert [(ctx.workspace / name).read_bytes() for name in outputs] == legacy
    for params in (
        {"exposure_summaries": {"marker": {"denominator": None}}},
        {"interval_metadata": {"contrast": {"level": 0.95, "method": "Wald"}}},
        {"outcomes": {"manual": {"denominator": 40, "statistics": {"mean": 3.25}}}},
    ):
        result = _export(ctx, **params)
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
        refused = _export(bound)
        assert refused["data"]["project_error_code"] == "project_privacy_blocked"
        assert ARCHIVE not in refused["files"]
        assert not (ctx.workspace / ARCHIVE).exists()

    dispatch_recorded("pe_sandbox_run_python", {"code": "print('{}')"}, ctx)
    result = _export(ctx)
    assert result["data"]["project_error_code"] == "project_sandbox_code"
    assert ARCHIVE not in result["files"]
    assert [(ctx.workspace / name).read_bytes() for name in outputs] == legacy


def test_preflight_rejects_missing_and_unknown_versions_and_order(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    receipt_path = project / "receipt.json"
    original = _json(receipt_path)
    # No local configuration is present. Version refusal must precede source access.
    for changed in (None, [["age@unknown", "sex@v1"]]):
        receipt = original.copy()
        if changed is None:
            receipt.pop("concept_definitions")
        else:
            receipt["concept_definitions"] = changed
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        _expect_refusal(project, "definition_version_unavailable")
    recipe_path = project / "analysis/recipe.json"
    valid = recipe_path.read_text(encoding="utf-8")
    receipt_path.write_text(json.dumps(original))
    for broken in ("", "{", "null", "{}", '{"calls":[],"calls":[]}', '{"calls":[]}'):
        recipe_path.write_text(broken, encoding="utf-8")
        _expect_refusal(project, "project_invalid")
    recipe = json.loads(valid)
    recipe["calls"].reverse()
    original["recipe_digest"] = canonical_sha256(recipe)
    receipt_path.write_text(json.dumps(original), encoding="utf-8")
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    _expect_refusal(project, "project_invalid")
    assert not (project / "aggregate.json").exists()


def test_refuses_frozen_multi_endpoint_amendment(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    ctx = with_plan_authority(replace(ctx, config=EngineConfig(engine="pi")))
    recipe = _json(project / "analysis/recipe.json")
    tool, arguments = recipe["calls"][-1]
    arguments["table_path"] = "tables/analysis.parquet"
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
        freeze_protocol(ctx, args)
    result = _export(ctx)
    assert result["status"] == "ok"
    assert result["data"]["project_error_code"] == "project_frozen_protocol"
    assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()
    recipe["calls"].insert(0, ["pe_spec_freeze", spec])
    (project / "analysis/recipe.json").write_text(json.dumps(recipe))
    _expect_refusal(project, "project_frozen_protocol")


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
    result = _export(ctx)
    assert result["status"] == "ok"
    assert result["data"]["project_error_code"] == code
    assert ARCHIVE not in result["files"]


@pytest.mark.parametrize(
    "native",
    ["first", "first_per_hospitalization", "trajectory", "aki_any"],
    indirect=True,
)
def test_registered_definition_disclosures(tmp_path, native, request):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    notes = (project / "definitions/used.md").read_text()
    receipt = _json(project / "receipt.json")
    variant = request.node.callspec.params["native"]
    if variant == "first":
        assert "age@raw_anchor_age" in notes and "age@v1" not in notes
        assert "Column only" in notes and "(first)" in notes
        assert '"age_min_years": 30' in notes and "34.25" not in notes
        assert '"anchor": "icu_admission"' in notes
        assert '"dialysis_status": "disabled"' in notes
    elif variant == "first_per_hospitalization":
        assert f"({variant})" in notes and "crrt_mode_input@sha1-" in notes
        assert "kdigo_aki@" in notes
    elif variant == "trajectory":
        assert "/min" in notes
    assert all(pin in notes for pins in receipt["concept_definitions"] for pin in pins)
    (project / "config.toml").write_text(CONFIG)
    assert _rerun(project).returncode == 0
    if variant == "trajectory":
        delivered = _json(ctx.workspace / "deliverables/result_tables.json")
        replayed = _json(project / "aggregate.json")
        for row, portable in zip(
            delivered["estimates"], replayed["estimates"], strict=True
        ):
            portable.update(id=row["id"], model_id=row["model_id"])
        assert delivered == {k: replayed[k] for k in delivered}


@pytest.mark.parametrize("native", ["criteria"], indirect=True)
def test_portable_criteria_and_time_zero(tmp_path, native, monkeypatch):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    path = project / "definitions/used.md"
    text = path.read_text()
    projection = text.split("```json\n", 1)[1].split("\n```", 1)[0]
    assert json.loads(projection) == dict(
        age_min_years=20,
        time_zero_hours=0,
        anchor="icu_admission",
        binding_policy="candidate",
        dialysis_status="disabled",
        criteria=[
            dict(
                key="rrt",
                action="exclude",
                missing_policy="treat_as_not_met",
                start_hours=-20,
                end_hours=0,
            )
        ],
    )
    assert not scan_text_lines(projection.splitlines())
    (project / "config.toml").write_text(CONFIG)
    assert _rerun(project).returncode == 0

    # Even a self-consistent receipt digest does not authorize a different rule.
    path.write_text(text.replace('"exclude"', '"include"'))
    receipt_path = project / "receipt.json"
    receipt = _json(receipt_path)
    receipt["definitions_digest"] = sha256_bytes(path.read_bytes())
    receipt_path.write_text(json.dumps(receipt))
    replay = _rerun(project)
    assert replay.returncode and replay.stderr.splitlines()[-1] == "project_invalid"
    assert not (project / "aggregate.json").exists()

    def unexpected_source(*args):
        pytest.fail("Local source access preceded note validation")

    monkeypatch.setattr(portable, "_local_source", unexpected_source)
    for changed in (text.replace('"exclude"', '"include"'), text + "\n", text[:-4], ""):
        path.write_text(changed)
        receipt["definitions_digest"] = sha256_bytes(path.read_bytes())
        receipt_path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match="^$"):
            portable._replay(project, tmp_path / "replay")


@pytest.mark.parametrize("native", ["aliased_criteria"], indirect=True)
def test_registered_alias_criteria_export_and_replay(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    notes = (project / "definitions/used.md").read_text()
    criteria = json.loads(notes.split("```json\n")[1].split("\n```")[0])["criteria"]
    assert [row["key"] for row in criteria] == [
        "aki_reference",
        "aki_severe_reference",
        "aki_stage_reference",
    ]
    (project / "config.toml").write_text(CONFIG)
    assert _rerun(project).returncode == 0


@pytest.mark.parametrize("native", ["empty_population"], indirect=True)
def test_empty_population_matches_base_zip(native, monkeypatch):
    ctx, _ = native

    class FixedZip(ZipFile):
        def writestr(self, name, data):
            info = name if isinstance(name, ZipInfo) else ZipInfo(name)
            return super().writestr(info, data)

    # Golden hashes from 8b66f486b with the ZIP clock and runtime receipt fixed.
    monkeypatch.setattr(portable, "ZipFile", FixedZip)
    monkeypatch.setattr(portable, "_runtime", lambda: {"packages": {}})
    result = _export(ctx)
    assert ARCHIVE in result["files"], result["data"].get("project_error_code")
    path = ctx.workspace / ARCHIVE
    with ZipFile(path) as archive:
        notes = archive.read("definitions/used.md")
        definitions_digest = (
            "475d27357ea74e5c7935247e5d26f44e83bc9801e7cc1c5f4d0481ae0e68ce78"
        )
        assert sha256_bytes(notes) == definitions_digest
        assert (
            json.loads(archive.read("receipt.json"))["definitions_digest"]
            == definitions_digest
        )
    assert (
        sha256_bytes(path.read_bytes())
        == "36a79a1ffa8fb0170cdb90d7e7f4858aa5aa9769d1c0f37689a77b109a31b470"
    )


@pytest.mark.parametrize("native", ["dialysis_unavailable"], indirect=True)
def test_portable_dialysis_status(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    notes = (project / "definitions/used.md").read_text()
    assert '"dialysis_status": "unavailable"' in notes
    assert "exclude_chronic_dialysis" not in notes
    (project / "config.toml").write_text(CONFIG)
    assert _rerun(project).returncode == 0


def test_bound_only_population_keeps_the_age_note(tmp_path, native):
    ctx, _ = native
    project = _unpack(tmp_path, ctx)
    notes = (project / "definitions/used.md").read_text()
    assert '"criteria": []' in notes and '"age_min_years": 20' in notes


@pytest.mark.parametrize("native", ["dialysis_empty"], indirect=True)
def test_empty_cohort_dialysis_status(native):
    ctx, _ = native
    notes = portable._population_notes(read_analysis(ctx)["builder_definitions"])
    assert '"dialysis_status": "empty_cohort"' in notes
    assert "exclude_chronic_dialysis" not in notes


@pytest.mark.parametrize("native", ["criteria"], indirect=True)
def test_export_refuses_missing_corrupt_and_private_context(tmp_path, native):
    ctx, _ = native
    _unpack(tmp_path, ctx)
    journal = ctx.workspace / "receipts/analysis_calls.json"
    saved = _json(journal)
    build = saved["builder_definitions"][0]
    context = build.pop("population_context")
    for bad in (
        {},
        *({"population_context": v} for v in (None, {}, {"time_zero": None})),
    ):
        saved["builder_definitions"][0] = build | bad
        journal.write_text(json.dumps(saved))
        result = _export(ctx)
        assert result["data"]["project_error_code"] == "project_calls_incomplete"
        assert ARCHIVE not in result["files"] and not (ctx.workspace / ARCHIVE).exists()
    build["population_context"] = context
    saved["builder_definitions"][0] = build
    rule = context["population"]["criteria"][0]
    for key in ("", PRIVATE_LABEL, CANARIES[0], CANARIES[1], "unregistered_criterion"):
        rule["key"] = key
        journal.write_text(json.dumps(saved))
        result = _export(ctx)
        assert result["data"]["project_error_code"] == "project_privacy_blocked"
        assert ARCHIVE not in result["files"]


@pytest.mark.parametrize("native", ["criteria"], indirect=True)
def test_population_projection_event_rounding_and_text_guard(native):
    ctx, _ = native
    build = read_analysis(ctx)["builder_definitions"][0]
    context = build["population_context"]
    context["time_zero"].update(
        anchor="first_eligible_event",
        binding_policy="first_time_all_criteria_hold",
        event_concept="vaso",
        time_zero_hours=15.0,
    )
    with pytest.raises(Refusal, match="^project_privacy_blocked$"):
        portable._population_notes([build])
    context["time_zero"]["event_concept"] = "vaso_ind"
    notes = portable._population_notes([build])
    note = json.loads(notes.split("```json\n")[1].split("\n```")[0])
    assert note["event_concept"] == "vaso_ind" and note["time_zero_hours"] == 20
    assert note["criteria"][0]["start_hours"] == -20
    context["population"]["bounds"]["los_max_hours"] = 1000000.0
    with pytest.raises(Refusal, match="^project_privacy_blocked$"):
        portable._population_notes([build])


@pytest.mark.parametrize("native", ["protocol"], indirect=True)
def test_table_only_method_protocol_labels(native):
    ctx, _ = native
    (call,) = read_analysis(ctx)["analyses"]
    assert call["endpoint_id"] == "primary" and call["variant_id"] == "alternate"
    out = _export(ctx)
    assert out["data"]["project_error_code"] == "project_frozen_protocol"


@pytest.mark.parametrize("native", ["advisory"], indirect=True)
def test_missing_data_advisory_protocol_binding(native):
    ctx, _ = native
    rng = np.random.default_rng(79)
    sample = pd.DataFrame(rng.normal(size=(2, 400)).T, columns=["score", "other"])
    sample["flag"] = (sample["score"] + rng.normal(size=len(sample)) > 0).astype(int)
    sample.loc[sample.index % 5 == 0, "score"] = np.nan
    sample.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    tool = "pe_methods_missing_data"
    labels = {"endpoint_id": "primary", "variant_id": "alternate"}
    args = ARGS["missing_data"] | labels
    out = dispatch_recorded(tool, args | {"variant_id": ""}, ctx)
    assert out["error_code"] == "pe_invalid_arguments"
    assert not read_analysis(ctx).get("advisory_bindings")
    assert ARCHIVE in _export(ctx)["files"]
    assert dispatch_recorded(tool, args, ctx)["status"] == "ok"
    assert read_analysis(ctx)["advisory_bindings"] == [dict(tool=tool, **labels)]
    out = _export(ctx)
    assert out["status"] == "ok"
    assert out["data"]["project_error_code"] == "project_frozen_protocol"
    assert ARCHIVE not in out["files"] and not (ctx.workspace / ARCHIVE).exists()


@pytest.mark.parametrize("native", ["", "trajectory"], indirect=True)
def test_prefixless_estimate(tmp_path, native, request):
    ctx, _ = native
    journal = ctx.workspace / "receipts/analysis_calls.json"
    saved = read_analysis(ctx)
    call = saved["analyses"][0]
    trajectory = bool(request.node.callspec.params["native"])
    if trajectory:
        selected = next(row for row in call["estimates"] if row["supported"])
        selected["id"] = selected["id"].removeprefix(selected["model_id"] + "_")
    else:
        selected = dict(
            id="plainid",
            label="Mean",
            measure="mean",
            estimate=1.5,
            n=40,
            method="describe",
            model_id="m1",
            supported=True,
        )
        call["estimates"] = [selected]
    journal.write_text(json.dumps(saved))
    args = dict(mode="replace", estimates=[selected | {"status": "delivered"}])
    assert dispatch_recorded("pe_results_record", args, ctx)["status"] == "ok"
    project = _unpack(tmp_path, ctx)
    if not trajectory:
        return
    (project / "config.toml").write_text(CONFIG)
    assert _rerun(project).returncode == 0
    aggregate = _json(project / "aggregate.json")
    (row,) = aggregate["estimates"]
    assert row["id"] == f"{row['model_id']}_{selected['id']}"
    assert row["status"] == "delivered"
    assert (
        canonical_sha256(aggregate)
        == _json(project / "receipt.json")["aggregate_digest"]
    )
