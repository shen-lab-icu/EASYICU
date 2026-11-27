"""Synthetic coverage for WF1 builder options and their recorded choices."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import builder_definitions, tools_data, tools_results
from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.registry import catalog, dispatch
from easyicu.pi_engine.contracts import ToolContext
from easyicu.table import ICUTable

BUILD = "pe_data_build_table"
BENCHMARK_NOTE = "first-day benchmarks that do not clip at ICU exit will differ"


@pytest.fixture()
def synthetic(tmp_path, monkeypatch):
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {"database": "miiv", "path": str(tmp_path)},
                      EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    (tmp_path / "receipts").mkdir()
    ids = [f"case_{i}" for i in range(100)]
    state = SimpleNamespace(id_col="stay_id", history=None, loads=[], ids=ids)
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: state.id_col)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (ids, {"source_icu_stays": {"n": len(ids)}}))

    state.extra_samples = []

    def death(_database, _source, *, patient_ids):
        chosen = patient_ids[state.id_col]
        positions = pd.Series([ids.index(value) for value in chosen])
        active = positions.mod(4).lt(2)
        times = pd.Series(36.0, index=positions.index).mask(positions.lt(10), 5).mask(positions.eq(4), 7)
        return pd.DataFrame({state.id_col: chosen, "icu_death": active, "icu_death_time_hours": times.where(active)})

    def load(key, **kwargs):
        state.loads.append(key)
        chosen = kwargs["patient_ids"][state.id_col]
        positions = pd.Series([ids.index(value) for value in chosen])
        frame = pd.DataFrame({state.id_col: chosen})
        if key in {"los_icu", "los_hosp"}:
            frame[key] = (pd.Series(48.0, index=positions.index).mask(positions.lt(10), 6) if key == "los_icu"
                          else 8.0) / 24
            return {key: frame}
        if key == "death":
            frame[key] = positions.mod(4).lt(2)
            return {key: frame}
        if key in tools_data._DIALYSIS_FLAGS:
            if state.history is None:
                raise FileNotFoundError
            frame[key] = positions.lt(10) & state.history
            return {key: frame}
        samples = [(10, 4), (0, 2), (-2, 1), (5, 3), (6, 7), (8, None)]
        if key == "crea":
            samples.extend(state.extra_samples)
        events = [(value, hour, signal) for value in chosen for hour, signal in samples]
        frame = pd.DataFrame(events, columns=[state.id_col, "hour", key])
        if key == "peep":
            frame[key] = frame[state.id_col].map(
                {subject: (7, 24)[index % 2] for index, subject in enumerate(state.ids)}
            )
        return {key: ICUTable(frame, id_columns=[state.id_col], index_column="hour", value_column=key,
                              time_basis=tools_data.RELATIVE_HOURS)}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    monkeypatch.setattr(tools_data.icu_mortality, "load_icu_death", death)
    return ctx, state


def _column(key, aggregation, clip=None, *, end=24):
    window = {"start_hours": -4, "end_hours": end}
    if clip is not None:
        window["clip"] = clip
    return {"key": key, "window": window, "aggregation": aggregation}


def _build(ctx, name, concepts=(), outcomes=(), **options):
    result = dispatch_recorded(BUILD, {"name": name, "concepts": list(concepts), "outcomes": list(outcomes),
                                       **options}, ctx)
    assert result["status"] == "ok", result.get("error_code")
    return result


def _definition(result, key):
    return next(row for row in result["data"]["definitions"] if row["key"] == key)


def _values(ctx, result, key):
    return pd.read_parquet(ctx.workspace / result["files"][0], columns=[key])[key]


def test_terminal_clip_takes_earliest_bound_and_preserves_lookback(synthetic):
    ctx, _ = synthetic
    clipped = _build(ctx, "clipped", [_column("crea", "max")])
    uncapped = _build(ctx, "scheduled", [_column("crea", "max", {"end": "none"})])
    started = _build(ctx, "icu_start", [_column("crea", "max", {"start": "icu_admission", "end": "death"})])
    clipped_values = _values(ctx, clipped, "crea")
    scheduled_values = _values(ctx, uncapped, "crea")
    assert clipped_values.le(scheduled_values).all()
    assert clipped_values.lt(scheduled_values).any()
    assert _values(ctx, started, "crea").ne(clipped_values).any()
    window = _definition(clipped, "crea")["window"]
    assert window["builder_terminal_clipping"]
    assert window["bounds"] == "half-open"
    assert window["clip"]["end"] == "icu_discharge_or_death"
    assert window["clip"]["applied_end"] == ["icu_discharge", "death"]
    assert window["clip"]["benchmark"] == BENCHMARK_NOTE
    assert not _definition(uncapped, "crea")["window"]["builder_terminal_clipping"]
    assert _definition(started, "crea")["window"]["clip"]["start"] == "icu_admission"


def test_hospitalization_defaults_to_hospital_discharge(synthetic):
    ctx, state = synthetic
    state.id_col = "hadm_id"
    result = _build(ctx, "hospital", [_column("crea", "mean")])
    uncapped = _build(ctx, "hospital_scheduled", [_column("crea", "mean", {"end": "none"})])
    assert _values(ctx, result, "crea").ne(_values(ctx, uncapped, "crea")).all()
    window = _definition(result, "crea")["window"]
    assert window["clip"]["end"] == "hospital_discharge"
    assert window["basis"] == "hours_from_hospital_admission"
    assert "los_icu" not in state.loads


def test_machine_defaults_match_builder_defaults(synthetic):
    ctx, _ = synthetic
    result = _build(ctx, "defaults", [_column("urine", "sum")], ["los_icu"])
    declarations = builder_definitions._WINDOWED
    assert declarations["censoring"]["icu_stay_end"] == _definition(result, "urine")["window"]["clip"]["end"]
    assert declarations["censoring"]["hospitalization_end"] == "hospital_discharge"
    assert isinstance(declarations["tie_break"], str) and "_sum_" in declarations["tie_break"]
    assert _definition(result, "los_icu")["rule_elements"]["censoring"]["value"] == "include"


def test_compact_catalog_keeps_builder_option_types():
    tool = next(row for row in catalog(EngineConfig(engine="pi")) if row["name"] == BUILD)
    defs = tool["parameters"]["$defs"]
    assert defs["WindowClip"]["properties"]["start"]["enum"] == ["none", "icu_admission"]
    assert "los_death" in defs["ConceptColumn"]["properties"]
    assert "title" not in defs["ConceptColumn"]


def test_dialysis_screen_is_scoped_to_renal_outcomes(synthetic):
    ctx, state = synthetic
    state.history = True
    column = _column("crea", "max")
    covariate = _build(ctx, "covariate", [column])
    assert "esrd_dialysis" not in state.loads
    assert len(_values(ctx, covariate, "crea")) == len(state.ids)
    outcome = _build(ctx, "outcome", outcomes=[column])
    rules = _definition(outcome, "population")["population_rules"]
    assert rules["chronic_dialysis"]["status"] == "applied"
    assert len(_values(ctx, outcome, "crea")) == len(state.ids) - 10
    assert _definition(outcome, "crea")["window"]["clip"]["end"] == "none"


def test_dialysis_unavailable_and_explicit_override_are_disclosed(synthetic):
    ctx, state = synthetic
    column = _column("crea", "max")
    result = _build(ctx, "missing_history", outcomes=[column])
    screen = _definition(result, "population")["population_rules"]["chronic_dialysis"]
    assert screen["status"] == "unavailable"
    assert screen["reason"] == "history source not captured in this DB/extract"
    assert len(_values(ctx, result, "crea")) == len(state.ids)
    flow = (ctx.workspace / result["files"][1]).read_text(encoding="utf-8")
    assert flow.count("chronic dialysis screen: unavailable") == 1

    state.loads.clear()
    override = _build(ctx, "override", outcomes=[column], population={"exclude_chronic_dialysis": False})
    screen = _definition(override, "population")["population_rules"]["chronic_dialysis"]
    assert screen["status"] == "disabled"
    assert screen["reason"] == "disabled by analyst"
    assert "esrd_dialysis" not in state.loads


@pytest.mark.parametrize(("aggregation", "expected"), [("first", 1), ("last", 4), ("sum", 17),
                                                        ("count", 5), ("any", True)])
def test_new_aggregation_uses_time_and_observed_values(synthetic, aggregation, expected):
    ctx, _ = synthetic
    result = _build(ctx, "aggregated", [_column("urine", aggregation, {"end": "none"})])
    assert _values(ctx, result, "urine").eq(expected).all()
    assert _definition(result, "urine")["rule_elements"]["tie_break"]["value"] == aggregation


@pytest.mark.parametrize(("option", "applied"), [(None, True), ("survivors_only", True), ("competing_declared", False)])
def test_los_death_censoring(synthetic, option, applied):
    ctx, state = synthetic
    choice = {"key": "los_icu"}
    if option:
        choice["los_death"] = option
    result = _build(ctx, "los", outcomes=[choice])
    rule = _definition(result, "los_icu")["rule_elements"]["censoring"]
    assert rule["value"] == (option or "include")
    assert rule["applied"] is applied
    assert (option or "include") in builder_definitions.render_definitions([result["data"]])
    expected = len(state.ids) // 2 if option == "survivors_only" else len(state.ids)
    assert _values(ctx, result, "los_icu").count() == expected


def test_landmark_build_analysis_and_manuscript_preserve_endpoints_and_choices(synthetic, monkeypatch):
    ctx, state = synthetic
    peep = _column("peep", "max", {"end": "none"})
    peep["window"]["start_hours"] = 0
    endpoints = ("crea", "icu_death", "los_icu")
    built = _build(
        ctx, "landmarked", [_column("urine", "sum"), peep],
        [_column(endpoints[0], "max"), endpoints[1], {"key": endpoints[2], "los_death": "competing_declared"}],
        landmark_hours=24,
    )
    assert len(_values(ctx, built, "icu_death")) == len(state.ids) - 10
    assert _values(ctx, built, "urine").eq(17).all()
    method = dispatch_recorded("pe_methods_logistic", {
        "table_path": built["files"][0],
        "model": {"outcome": "icu_death", "covariates": ["peep"], "risk_set": "landmark",
                  "landmark_hours": 24},
    }, ctx)
    assert method["status"] == "ok", method.get("error_code")
    estimates = method["data"]["estimates"]
    assert any(estimate["supported"] for estimate in estimates)
    descriptive = dispatch_recorded("pe_methods_describe", {
        "table_path": built["files"][0],
        "model": {"group_by": "peep", "group_levels": [7, 24],
                  "variables": [{"column": endpoint, "summary": "mean_sd"} for endpoint in endpoints]},
    }, ctx)
    assert descriptive["status"] == "ok", descriptive.get("error_code")
    recorded = dispatch("pe_results_record", {
        "question": "Is peep duration associated with ICU mortality?",
        "database": "miiv",
        "estimates": estimates,
        "tables": [*method["data"]["tables"], *descriptive["data"]["tables"]],
    }, ctx)
    assert recorded["status"] == "ok"
    document = json.loads((ctx.workspace / recorded["files"][0]).read_text(encoding="utf-8"))
    table = next(entry for entry in document["tables"] if entry["id"] == "table_one")
    assert {row[0] for row in table["rows"]} == set(endpoints)

    def render_pdf(*, tex_path):
        pdf = tex_path.with_suffix(".pdf")
        pdf.write_bytes(b"synthetic PDF")
        return SimpleNamespace(success=True, pdf_path=pdf)

    monkeypatch.setattr(tools_results, "render_pdf_for_run", render_pdf)
    sections = dict.fromkeys(["abstract", "introduction", "methods", "results", "discussion", "limitations"],
                             "Synthetic peep and ICU outcomes.")
    sections["title"] = "Synthetic landmark analysis"
    manuscript = dispatch("pe_results_write_manuscript", {"sections": sections}, ctx)
    assert manuscript["status"] == "ok", manuscript.get("error_code")
    text = (ctx.workspace / "manuscript/manuscript.md").read_text(encoding="utf-8")
    for disclosed in ("icu_discharge_or_death", BENCHMARK_NOTE, "half-open", "competing_declared",
                      "history source not captured in this DB/extract", "icu_death", "peep",
                      "max", "sum"):
        assert disclosed in text
