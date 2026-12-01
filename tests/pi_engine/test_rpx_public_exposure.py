import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_c195_definitions import BUILD, synthetic as synthetic
from test_g7_methods_renderer import call, render as render
from easyicu.pi_engine import tools_data
from tests.support.pi_plan_locks import with_plan_authority

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "pi_engine"
WINDOW = dict(start_hours=0, end_hours=24, clip={"end": "none"})
COLUMN = dict(key="lact", window=WINDOW, aggregation="mean")
REPLAY_FIELDS = (None, "units", "absence_semantics", "window", "rule_elements")


def test_exposure_reaches_methods(synthetic, render):
    synthetic = with_plan_authority(synthetic)
    definitions = [dict(key="lact", role="covariate")]
    results = dict(question="Synthetic", database="miiv", definitions=definitions)
    call(synthetic, "pe_results_record", results)
    assert "#### Observation windows" not in render(synthetic)[0]
    build = call(synthetic, BUILD, dict(name="t_real", concepts=[COLUMN]))
    assert "| lact | covariate | [0.0, 24.0)" in render(synthetic)[0]
    model = dict(variables=[{"column": "hr"}], group_by="lact", group_levels=[1, 2])
    args = dict(table_path=build["path"], model=model)
    method = dict(tool="pe_methods_describe", arguments=args)
    spec = dict(idea_id="synthetic", discovery_db="miiv", population={})
    spec.update(exposure=COLUMN, outcome={"key": "hr"}, covariates=[], method=method)
    call(synthetic, "pe_spec_freeze", spec)
    assert "| lact | exposure | [0.0, 24.0)" in render(synthetic)[0]


@pytest.mark.parametrize("field", REPLAY_FIELDS)
def test_real_build_replay(synthetic, monkeypatch, field):
    monkeypatch.syspath_prepend(str(TOOLS))
    from gateway_pi import PiGateway

    run, source = synthetic.workspace, synthetic.source
    (run / "work").mkdir()
    (run / "private").mkdir(mode=0o700)
    gateway = SimpleNamespace(run=run, source=source, config=synthetic.config)
    gateway.allowed_tools, gateway.call_log, gateway.failed_calls = {BUILD}, [], []
    column = dict(COLUMN, absence="as_recorded")
    args = dict(name="t_real", concepts=[column])
    result = PiGateway.dispatch_tool(gateway, BUILD, args)
    assert result["status"] == "ok", result.get("error_code")
    recorded_column = gateway.call_log[0]["arguments"]["concepts"][0]
    load = tools_data.api.load_concepts

    def producer(key, **kwargs):
        tables = load(key, **kwargs)
        tables[key].data.attrs["units"] = ["different_units"]
        return tables

    if field == "units":
        monkeypatch.setattr(tools_data.api, "load_concepts", producer)
    elif field == "absence_semantics":
        semantics = "positive_only_event"
        monkeypatch.setattr(tools_data, "_column_absence", lambda *_: semantics)
    elif field == "window":
        recorded_column["window"] = WINDOW | {"end_hours": 12}
    elif field == "rule_elements":
        recorded_column["aggregation"] = "max"
    PiGateway.write_replay(gateway, script := run / "code/replay.py")
    main = runpy.run_path(str(script))["main"]
    fresh = run / "fresh"
    fresh.mkdir()
    if field is None:
        main(fresh, source_path=source["path"])
    else:
        with pytest.raises(SystemExit, match=f"replay_definition_mismatch.*{field}"):
            main(fresh, source_path=source["path"])
