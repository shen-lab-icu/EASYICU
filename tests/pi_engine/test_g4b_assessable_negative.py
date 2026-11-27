"""Synthetic coverage for windowed event absence, KDIGO, and typed receipts."""

import io
import json
import ast
import inspect
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest

from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.pi_engine import builder_aki, tools_data, tools_methods
from easyicu.pi_engine.builder_definitions import render_definitions
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded, read_builder_definitions
from easyicu.table import ICUTable

WINDOW = {"start_hours": 0, "end_hours": 24}
KEYS = ("sep3", "susp_inf", "vaso_ind")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    groups = (
        "positive",
        "observed",
        "none",
        "right_edge",
        "discharged",
        "died",
        "terminal_edge",
    )
    stays = {group: [f"{group}-{index}" for index in range(20)] for group in groups}
    keys = [key for group in groups for key in stays[group]]
    stream_groups = {
        key: group for group, group_keys in stays.items() for key in group_keys
    }
    settings = SimpleNamespace(missing_capture=False, complete=False, early_positive=False, capture_checks=[])
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )

    class SyntheticSource:
        def __init__(self, *_args, **_kwargs):
            pass

        def has_table_source(self, table):
            settings.capture_checks.append(table)
            return not settings.missing_capture or table != "microbiologyevents"

    def deaths(_database, _source, *, patient_ids):
        patient_ids = next(iter(patient_ids.values()))
        return pd.DataFrame(
            {
                "stay_id": patient_ids,
                "icu_death": [
                    stream_groups[key] == "died" and not settings.complete
                    for key in patient_ids
                ],
                "icu_death_time_hours": [
                    12.0
                    if stream_groups[key] == "died" and not settings.complete
                    else None
                    for key in patient_ids
                ],
            }
        )

    def load(concepts, *, patient_ids, availability_sink=None, **_kwargs):
        concepts = [concepts] if isinstance(concepts, str) else concepts
        patient_ids = patient_ids["stay_id"]
        tables = {}
        for concept in concepts:
            if settings.missing_capture and concept in {"sep3", "susp_inf"} and availability_sink is not None:
                availability_sink[concept] = ConceptAvailabilityRecord(
                    concept, "miiv", "data_missing", missing_tables=("microbiologyevents",)
                )
            rows = []
            for index, key in enumerate(patient_ids):
                group = stream_groups[key]
                if concept == "los_icu":
                    duration = 24.0 if group == "terminal_edge" else 48.0
                    if (group == "discharged" and not settings.complete) or (
                        group == "positive" and settings.early_positive
                    ):
                        duration = 12.0
                    rows.append((key, 0, duration / 24))
                elif (
                    concept in KEYS
                    and group == "positive"
                    and (concept == "vaso_ind" or not settings.missing_capture)
                ):
                    rows.append((key, 6, True))
                elif concept == "sofa_resp" and (group != "none" or settings.complete):
                    rows.append(
                        (
                            key,
                            24
                            if group == "right_edge" and not settings.complete
                            else 6,
                            0,
                        )
                    )
                elif concept == "age":
                    rows.append(
                        (key, 0, float(30 + index % 29 + (group == "positive") * 10))
                    )
            frame = pd.DataFrame(rows, columns=["stay_id", "clock", concept])
            indexed = None if concept in {"los_icu", "age"} else "clock"
            tables[concept] = ICUTable(
                frame,
                ["stay_id"],
                index_column=indexed,
                value_column=concept,
                time_basis=tools_data.RELATIVE_HOURS,
            )
        return tables

    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *_: (keys, {"source_icu_stays": {"n": len(keys)}}),
    )
    monkeypatch.setattr(tools_data, "ICUDataSource", SyntheticSource)
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    monkeypatch.setattr(tools_data.icu_mortality, "load_icu_death", deaths)
    return ctx, stays, settings


def build(ctx, name, *keys, absence=None):
    columns = [
        {"key": key, "window": WINDOW, "aggregation": "max"}
        if key in KEYS
        else {"key": key}
        for key in keys
    ]
    if absence is not None:
        for column in columns:
            column["absence"] = absence
    result = dispatch_recorded(
        "pe_data_build_table",
        {"name": name, "population": {"adult": True}, "concepts": columns},
        ctx,
    )
    assert result["status"] == "ok", result.get("error_code")
    data = result["data"]
    return data, pd.read_parquet(ctx.workspace / data["path"])


def definition(data, key):
    return next(row for row in data["definitions"] if row["key"] == key)


@pytest.mark.parametrize("key", KEYS)
def test_default_positive_only(synthetic, key):
    ctx, groups, _ = synthetic
    data, frame = build(ctx, "default", key)
    values = frame.set_index("stay_id")[key]
    assert values.loc[groups["positive"]].eq(1).fillna(False).all()
    assert values.loc[groups["observed"] + groups["terminal_edge"]].eq(0).fillna(False).all()
    assert values.loc[groups["discharged"] + groups["died"]].isna().all()
    absent = values.loc[groups["none"] + groups["right_edge"]]
    assert absent.eq(0).fillna(False).all() if key == "vaso_ind" else absent.isna().all()
    record = definition(data, key)
    assert record["absence"] == "assessable_negative"
    assert not record["absence_rule"].startswith("⚠")
    assert record["defaults"]["absence"] == {"value": "assessable_negative", "reason": "engine_default", "code": "default_assessable_negative"}
    counts = record["absence_assessment"]
    assert counts["unknown_n"] == int(values.isna().sum())
    assert counts["assessable_n"] == int(values.notna().sum())
    assert counts["assessed_negative_n"] == int(values.eq(0).sum())
    flow = json.loads(
        (ctx.workspace / "results" / "cohort_flow_default.json").read_text()
    )
    assert {"step": f"absence:{key}", **counts} in flow


def test_capture_once_and_uncaptured_database(synthetic):
    ctx, _, settings = synthetic
    settings.missing_capture = True
    data, frame = build(ctx, "uncaptured", "sep3", "susp_inf")
    assert frame[["sep3", "susp_inf"]].isna().all().all()
    assert settings.capture_checks.count("microbiologyevents") == 1
    assert not isinstance(
        definition(data, "sep3")["absence_assessment"]["assessable_n"], int
    )


def test_model_refuses_uncaptured_infection(synthetic):
    ctx, _, settings = synthetic
    settings.missing_capture = True
    data, _ = build(ctx, "uncaptured_model", "sep3", "age")
    result = dispatch_recorded(
        "pe_methods_logistic",
        {"table_path": data["path"], "model": {"outcome": "sep3", "covariates": ["age"]}},
        ctx,
    )
    assert result["error_code"] == "method_absence_undeclared"
    assert result["data"]["column"] == "sep3"


@pytest.mark.parametrize("key", ("sep3", "susp_inf"))
def test_unwindowed_sepsis_column_requires_window(synthetic, key):
    ctx, groups, _ = synthetic
    with pytest.raises(tools_data._ColumnError):
        tools_data._load_column(
            tools_data.ConceptColumn(key=key),
            "miiv",
            ctx.workspace,
            "stay_id",
            groups["positive"],
        )


def test_as_recorded_retains_legacy_payload(synthetic):
    ctx, groups, _ = synthetic
    default, _ = build(ctx, "default", "vaso_ind")
    override, _ = build(ctx, "legacy", "vaso_ind", absence="as_recorded")
    column = tools_data.ConceptColumn(key="vaso_ind", window=WINDOW, aggregation="max")
    values, _ = tools_data._load_column(
        column,
        "miiv",
        ctx.workspace,
        "stay_id",
        [key for group in groups.values() for key in group],
    )
    stays = pd.DataFrame(
        {"stay_id": [key for group in groups.values() for key in group]}
    )
    legacy = stays.merge(values, on="stay_id", how="left", validate="one_to_one")
    legacy.attrs.clear()
    table = pq.read_table(ctx.workspace / override["path"])
    metadata = dict(table.schema.metadata)
    metadata.pop(tools_data.ABSENCE_SEMANTICS_METADATA)
    payload = io.BytesIO()
    pq.write_table(table.replace_schema_metadata(metadata), payload)
    assert payload.getvalue() == legacy.to_parquet(index=False)
    assert definition(default, "vaso_ind")["absence"] == "assessable_negative"
    assert definition(override, "vaso_ind")["absence"] == "as_recorded"


def test_explicit_assessment_requires_resolvable_inputs(synthetic):
    ctx, _, _ = synthetic
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": "unsupported",
            "concepts": [{"key": "age", "absence": "assessable_negative"}],
        },
        ctx,
    )
    assert result["error_code"] == "pe_column_unavailable"
    assert result["data"]["column"] == "age"


def test_kdigo_stage_zero_and_required_components():
    frame = pd.DataFrame(
        {
            "creatinine_evidence_status": [
                "unassessed",
                "negative",
                "negative",
                "unassessed",
            ],
            "urine_evidence_status": ["negative", "unassessed", "negative", "positive"],
            "rrt_evidence_status": ["unassessed"] * 4,
            "aki_stage_uo_reference": pd.array([0, None, 0, 2], dtype="Int64"),
            "aki_stage_creat_reference": pd.array([None, 0, 0, None], dtype="Int64"),
            "aki_stage_rrt_reference": pd.array([None] * 4, dtype="Int64"),
        }
    )
    args = (frame, "aki_stage_reference", "stay_id", "clock")
    available, _ = builder_aki.apply_aki_mode(*args, "available_criteria")
    required, _ = builder_aki.apply_aki_mode(*args, "all_required")
    assert pd.isna(available.iloc[0])
    assert available.iloc[1] == 0 and available.iloc[3] == 2
    assert required.isna().tolist() == [True, True, False, True]
    assert required.iloc[2] == 0
    assert "assessed-negative creatinine" in str(
        builder_aki.aki_definition("available_criteria", args[1])
    )


@pytest.mark.parametrize("absence", (None, "as_recorded"))
def test_model_refuses_before_complete_cases(synthetic, monkeypatch, absence):
    ctx, groups, _ = synthetic
    data, frame = build(ctx, "missing", "sep3", "age", absence=absence)
    metadata = pq.read_schema(ctx.workspace / data["path"]).metadata
    modes = json.loads(metadata[tools_data.ABSENCE_SEMANTICS_METADATA])
    assert modes["sep3\0"] == ("as_recorded" if absence == "as_recorded" else "assessable_negative")
    assert all("\0" not in key for key in data["absence_semantics"])
    terminal = groups["discharged"] + groups["died"]
    assert frame.set_index("stay_id").loc[terminal, "sep3"].isna().all()

    def forbidden(*_args):
        pytest.fail("method dropped rows before checking event absence")

    with monkeypatch.context() as patch:
        patch.setattr(tools_methods, "_complete", forbidden)
        result = dispatch_recorded(
            "pe_methods_logistic",
            {
                "table_path": data["path"],
                "model": {"outcome": "sep3", "covariates": ["age"]},
            },
            ctx,
        )
    assert result["error_code"] == "method_absence_undeclared"
    assert result["data"] == {"column": "sep3", "kind": "positive_only_event"}
    if absence == "as_recorded":
        assert 'absence: "assessable_negative"' in result["summary"]
    else:
        assert 'absence: "assessable_negative"' not in result["summary"]
        assert "unknown" in result["summary"].lower()
    assert not any(char.isdigit() for char in result["summary"])

def test_legacy_model_without_metadata_uses_complete_cases(synthetic):
    ctx, _, _ = synthetic
    _, frame = build(ctx, "source", "sep3", "age")
    path = "tables/legacy_method.parquet"
    frame.to_parquet(ctx.workspace / path, index=False)
    result = dispatch_recorded(
        "pe_methods_linear",
        {
            "table_path": path,
            "model": {"outcome": "age", "covariates": ["sep3"]},
        },
        ctx,
    )
    assert result["status"] == "ok", result.get("error_code")
    assert result["data"]["estimates"]


def test_build_model_and_methods_disclose_default(synthetic):
    ctx, _, settings = synthetic
    settings.complete = True
    data, _ = build(ctx, "ready", "sep3", "age")
    result = dispatch_recorded(
        "pe_methods_linear",
        {
            "table_path": data["path"],
            "model": {"outcome": "age", "covariates": ["sep3"]},
        },
        ctx,
    )
    assert result["status"] == "ok", result.get("error_code")
    assert result["data"]["estimates"]
    records = read_builder_definitions(ctx)
    methods = render_definitions(records)
    for phrase in (
        "⚠ Default assessable_negative",
        "assessable n",
        "assessed negative n",
        "unknown n",
        "First suspicion only",
        "cumulative minimum",
    ):
        assert phrase in methods


def test_unknown_infection_database_fails_table(synthetic, monkeypatch):
    ctx, _, _ = synthetic
    database = "synthetic_unregistered"
    monkeypatch.setattr(
        tools_data, "_profile", lambda _: SimpleNamespace(schema_database=database)
    )
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database=database),
    )
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: "stay_id")
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": "unknown_database",
            "concepts": [{"key": "sep3", "window": WINDOW, "aggregation": "max"}],
        },
        ctx,
    )
    assert result["error_code"] == "pe_table_failed"
    assert result["data"]["error_class"] == "KeyError"


def test_infection_registry_has_no_none_fallback():
    tree = ast.parse(inspect.getsource(tools_data._infection_captured))
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            assert not (
                isinstance(node.test.left, ast.Name)
                and node.test.left.id == "config"
                and any(
                    isinstance(value, ast.Constant) and value.value is None
                    for value in node.test.comparators
                )
            )


def test_icd_abx_mode_does_not_assess_microlab_absence(synthetic, monkeypatch):
    ctx, groups, _ = synthetic
    ctx.source["database"] = "eicu"
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="eicu"),
    )
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: "stay_id")
    assert tools_data.suspected_infection_mode("eicu") == "icd_abx"
    assert tools_data.ICUDataSource().has_table_source("microlab")

    load = tools_data.api.load_concepts
    overrides = []

    def record_infection_mode(concepts, **kwargs):
        keys = (concepts,) if isinstance(concepts, str) else concepts
        if any(key in keys for key in ("sep3", "susp_inf")):
            overrides.append(kwargs.get("si_mode", "auto"))
        return load(concepts, **kwargs)

    monkeypatch.setattr(tools_data.api, "load_concepts", record_infection_mode)
    _, frame = build(ctx, "icd_abx", "sep3", "susp_inf")
    values = frame.set_index("stay_id")[["sep3", "susp_inf"]]
    assert bool(values.loc[groups["observed"]].isna().all().all())
    assert not bool(values.eq(0).any().any())
    assert bool(values.loc[groups["positive"]].eq(1).all().all())
    assert len(overrides) == 2 and set(overrides) == {"auto"}


def _load_aki(_concept, *, patient_ids, **_kwargs):
    frame = pd.DataFrame(
        {
            "stay_id": patient_ids["stay_id"],
            "clock": 6,
            "aki_stage_reference": 0,
            "aki_stage_creat_reference": 0,
            "creatinine_evidence_status": "negative",
            "urine_evidence_status": "unknown",
            "rrt_evidence_status": "unknown",
        }
    )
    return {
        "kdigo_aki": ICUTable(
            frame,
            ["stay_id"],
            index_column="clock",
            value_column="aki_stage_reference",
            time_basis=tools_data.RELATIVE_HOURS,
        )
    }


@pytest.mark.parametrize(
    "options", [{"missing_components": "coalesced"}, {"absence": "as_recorded"}]
)
def test_kdigo_disclosure_excludes_recorded_and_coalesced(
    synthetic, monkeypatch, options
):
    ctx, _, _ = synthetic
    load_aki = _load_aki

    monkeypatch.setattr(tools_data.api, "load_concepts", load_aki)
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": "aki_disclosure",
            "population": {"exclude_chronic_dialysis": False},
            "concepts": [
                {"key": "kdigo_aki", "window": WINDOW, "aggregation": "max", **options}
            ],
        },
        ctx,
    )
    assert result["status"] == "ok"
    record = definition(result["data"], "kdigo_aki")
    assert record.get("absence") != "assessable_negative"
    assert "absence_assessment" not in record


def test_kdigo_coalesced_refuses_explicit_assessable_negative(synthetic, monkeypatch):
    ctx, _, _ = synthetic
    monkeypatch.setattr(tools_data.api, "load_concepts", _load_aki)
    concept = {"key": "kdigo_aki", "window": WINDOW, "aggregation": "max"}
    concept |= {"missing_components": "coalesced", "absence": "assessable_negative"}
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": "aki_coalesced",
            "population": {"exclude_chronic_dialysis": False},
            "concepts": [concept],
        },
        ctx,
    )
    assert result["error_code"] == "pe_column_unavailable"

@pytest.mark.parametrize(
    "window",
    [{"start_hours": -24, "end_hours": 0}, {"start_hours": -1, "end_hours": 24}],
)
def test_pre_icu_window_does_not_assess_treatment_absence(synthetic, window):
    ctx, _, _ = synthetic
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": "pre_icu",
            "concepts": [{"key": "vaso_ind", "window": window, "aggregation": "max"}],
        },
        ctx,
    )
    assert result["status"] == "ok"
    data = result["data"]
    values = pd.read_parquet(ctx.workspace / data["path"])["vaso_ind"]
    assert not bool(values.eq(0).any())
    counts = definition(data, "vaso_ind")["absence_assessment"]
    assert not isinstance(counts["assessable_n"], int)


def test_early_positive_is_preserved_outside_assessable_denominator(synthetic):
    ctx, groups, settings = synthetic
    settings.early_positive = True
    data, frame = build(ctx, "early_positive", "vaso_ind")
    values = frame.set_index("stay_id")["vaso_ind"]
    assert bool(values.loc[groups["positive"]].eq(1).all())
    counts = definition(data, "vaso_ind")["absence_assessment"]
    assert counts["assessable_n"] == counts["assessed_negative_n"]


def test_legacy_absence_metadata_with_unknown_mode_has_no_rebuild_hint(synthetic):
    ctx, _, _ = synthetic
    data, _ = build(ctx, "missing", "sep3", "age", absence="as_recorded")
    path = ctx.workspace / data["path"]
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata)
    key = tools_data.ABSENCE_SEMANTICS_METADATA
    semantics = json.loads(metadata[key])
    metadata[key] = json.dumps({k: v for k, v in semantics.items() if "\0" not in k}).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    result = dispatch_recorded(
        "pe_methods_logistic",
        {"table_path": data["path"], "model": {"outcome": "sep3", "covariates": ["age"]}},
        ctx,
    )
    assert result["error_code"] == "method_absence_undeclared"
    assert "unknown" in result["summary"].lower()
    assert "Rebuild" not in result["summary"]


def test_missing_icu_exit_preserves_unknown(synthetic, monkeypatch):
    ctx, _, _ = synthetic
    terminal = tools_data._terminal_series

    def missing_exit(key, *args, **kwargs):
        values = terminal(key, *args, **kwargs)
        if key == "los_icu":
            return pd.Series(pd.NA, index=values.index, dtype="Float64")
        return values

    monkeypatch.setattr(tools_data, "_terminal_series", missing_exit)
    _, frame = build(ctx, "missing_exit", "vaso_ind")
    assert frame["vaso_ind"].isna().any()
    observed = frame["vaso_ind"].dropna()
    assert not observed.empty and observed.all()
