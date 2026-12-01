import pytest
from pydantic import create_model
from test_g7_methods_renderer import call, render as render, section
from easyicu.pi_engine import discovery_safeguards, tools_results, validators_w2b
from easyicu.pi_engine.builder_definitions import render_definitions
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from tests.support.pi_plan_locks import with_plan_authority

@pytest.fixture
def ctx(tmp_path):
    return with_plan_authority(ToolContext("synthetic", "synthetic", tmp_path, {"database": "mimiciv"}, EngineConfig(engine="pi"), tmp_path / "guard"))

def _freeze(ctx, monkeypatch, exposure=None, trial=None):
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *_: True)
    if trial:
        # This renderer fixture has no native analysis table.
        accepted = ToolResult(status="ok", summary="Synthetic fixture", data={"findings": []})
        monkeypatch.setattr(validators_w2b, "review_recorded_trial", lambda *_: accepted)
    call(ctx, "pe_spec_freeze", {
        "idea_id": "synthetic", "discovery_db": "mimiciv", "population": {}, "kind": "descriptive",
        "exposure": exposure, "outcome": {"key": "synthetic_outcome"}, "covariates": [], "target_trial": trial,
        "method": {"tool": "pe_methods_describe", "arguments": {"table_path": "tables/synthetic.parquet", "model": {
            "variables": [{"column": "synthetic_outcome"}], "group_levels": ["low", "high"],
            "group_by": exposure["key"] if exposure else "synthetic_outcome",
        }}},
    })


@pytest.mark.parametrize("case", ["exposure", "trial", "none"])
def test_design(ctx, render, monkeypatch, case):
    exposure = {"key": "synthetic_exp", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "mean"}
    trial = {"treatment": {"concepts": ["synthetic_trial"], "treatment_class": "synthetic"},
             "strategies": {"initiate_label": "Initiate", "defer_label": "Defer"},
             "time_zero": {"hours_after_icu_admission": 0}, "grace_period": {"hours": 6},
             "outcome": {"endpoint": "synthetic_outcome"}}
    for part in trial.values():
        part.update(quote="Synthetic design choice", source="design_choice")
    _freeze(ctx, monkeypatch, exposure if case == "exposure" else None, trial if case == "trial" else None)
    call(ctx, "pe_results_record", {"question": "Synthetic design", "database": "mimiciv"})
    design = section(render(ctx)[0], "Design")
    assert ("- Exposure:" in design, "- Target trial:" in design) == (case == "exposure", case == "trial")
    details = {"exposure": ("synthetic_exp", "start hours", "mean"), "trial": ("synthetic_trial", "grace period", "Initiate")}
    assert all(item in design for item in details.get(case, ()))

@pytest.mark.parametrize("frozen", [True, False])
def test_roles(ctx, render, monkeypatch, frozen):
    if frozen:
        _freeze(ctx, monkeypatch, {"key": "synthetic_exp"})
    builds = [{"path": "synthetic", "definitions": [{"key": key, "null_reasons": {}} for key in ("synthetic_exp", "other")]}]
    monkeypatch.setattr(tools_results, "read_builder_definitions", lambda _: builds)
    definitions = [] if frozen else [{"key": "synthetic_exp", "role": "exposure"}]
    call(ctx, "pe_results_record", {"question": "Synthetic roles", "database": "mimiciv", "definitions": definitions})
    lines = render(ctx)[0].split("### Definitions", 1)[1].splitlines()
    assert any("synthetic_exp [exposure]" in line for line in lines)
    assert any(line.startswith("-") and "other" in line and "[" not in line for line in lines)
    assert "#### Observation windows" in lines

def test_optional_definition_fields():
    rec = {"key": "synthetic_exp", "role": "exposure", "threshold": {"op": "<=", "value": 2.0},
           "dose_rule": {"unit": "mcg/kg/min"}, "source_tables": ["synthetic_source"], "null_reasons": {}}
    missing = {"key": "other", "threshold": None, "source_tables": None, "null_reasons": {}}
    lines = render_definitions([{"path": "synthetic", "definitions": [rec, missing]}], {"synthetic_exp": "outcome"}).splitlines()
    assert all(item in lines[0] for item in ("[exposure]", "<=", "Dose rule", "Source tables"))
    assert "Threshold" not in lines[1] and "Source tables" not in lines[1]

def test_windows():
    window = {"start_hours": 0, "end_hours": 24, "basis": "icu", "bounds": "half-open", "clip": {"enabled": True}}
    records = [{"key": "synthetic_exp", "role": "exposure", "window": window, "aggregation": "mean", "null_reasons": {}},
               {"key": "other", "window": "stay-level", "null_reasons": {}}]
    fallback_window = {"start_hours": 0, "end_hours": 24, "clip": {"end": "icu_discharge"}}
    fallback = {"key": "k2", "role": "exposure", "window": fallback_window, "aggregation": "mean", "null_reasons": {}}
    multiline = {"key": "k4", "role": "exposure", "threshold": "a\nb", "null_reasons": {}}
    records.extend([fallback, multiline])
    markdown = render_definitions([{"path": "synthetic", "definitions": records}])
    assert "| Concept | Role | Window | Clip | Aggregation | Rule | Source tables |" in markdown
    assert all(item in markdown for item in ("[0, 24) (icu) |", "enabled", "| mean |", "| other | — | stay-level | — |"))
    assert "| --- | --- | --- | --- | --- | --- | --- |" in markdown.splitlines()
    assert "| k2 | exposure | start hours = 0, end hours = 24 | end = icu_discharge | mean | — | — |" in markdown.splitlines()
    assert "| k4 | exposure | — | — | — | threshold = a b | — |" in markdown.splitlines()


@pytest.mark.parametrize("dumped", [True, False], ids=["dict", "model"])
def test_explicit_null_reasons(dumped):
    model = create_model("SynthDef", key=(str, "k1"), threshold=(float | None, None), null_reasons=(dict | None, None))()
    record = model.model_dump() if dumped else model
    assert "- **k1** (t.parquet)." in render_definitions([{"path": "t.parquet", "definitions": [record]}])
