import hashlib
import json

import support_g7_fixtures as fx

import numpy as np
import pandas as pd
from test_g7_methods_renderer import freeze

from easyicu.pi_engine.receipts import dispatch_recorded
from test_m1c_results import COMPLETE_MANUSCRIPT

pytest_plugins = ["support_g7_fixtures"]
_EXPOSURE = {"key": fx._EXPOSURE, "window": {"start_hours": 0, "end_hours": fx._HOURS}}
_OUTCOME = "icu_death"
_TABLE = "tables/synthetic.parquet"


def _call(ctx, tool, **args):
    result = dispatch_recorded(f"pe_{tool}", args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    return result["data"]


def _build(ctx, hours=None, **overrides):
    outcome = "los_icu" if hours is None else _OUTCOME
    args = dict(name="synthetic", outcomes=[outcome], concepts=[dict(_EXPOSURE, aggregation="mean")], landmark_hours=hours)
    _call(ctx, "data_build_table", **(args | overrides))


def _record(ctx):
    estimate = dict(id="primary", label="HR", measure="HR", method="cox", estimate=1.1,
                    ci_low=0.9, ci_high=1.3, n=80, events=20)
    definitions = [dict(role="exposure", key=fx._EXPOSURE), dict(role="outcome", key=_OUTCOME)]
    _call(ctx, "results_record", question="Synthetic timing study.", database="miiv",
          definitions=definitions, estimates=[estimate])


def _codes(ctx, **kwargs):
    return {f["code"] for f in _call(ctx, "validators_timing", **kwargs)["findings"]}


def test_timing_checks_protocol_against_the_active_build(source, monkeypatch):
    ctx, *_ = source
    freeze(ctx, monkeypatch, idea="lm3_proto")
    _build(ctx)
    _record(ctx)
    assert "time_anchor_mismatch" in _codes(ctx, from_records=True)
    assert "time_anchor_mismatch" not in _codes(ctx, time_zero="icu_admission")
    _build(ctx, fx._HOURS)
    assert "time_anchor_mismatch" not in _codes(ctx)


def test_timing_checks_recorded_risk_set_eligibility_and_windows(source):
    ctx, *_ = source
    _record(ctx)
    assert "definition_window_unavailable" in _codes(ctx)
    path = ctx.workspace / "receipts" / "analysis_calls.json"
    path.parent.mkdir(exist_ok=True)
    criterion = dict(_EXPOSURE, key=_OUTCOME)
    rules = dict(los_min_hours=12, criteria={"criterion_1": criterion})
    build = dict(path=_TABLE, definitions=[dict(key="population", population_rules=rules), _EXPOSURE])
    method = dict(table_path=_TABLE, model=dict(risk_set="landmark", landmark_hours=fx._HOURS))
    path.write_text(json.dumps(dict(builder_definitions=[build], analyses=[dict(tool="pe_methods_cox", arguments=method)])))
    assert {
        "time_anchor_mismatch", "post_time_zero_eligibility", "outcome_based_eligibility",
        "post_time_zero_exposure", "post_prediction_time_feature",
    } <= _codes(ctx, prediction="static")


def test_package_exports_landmark_metadata_and_hashes_the_artifact(source, monkeypatch):
    ctx, *_ = source
    ms = ctx.workspace / "manuscript"
    ms.mkdir()
    (ms / "manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    (ms / "manuscript.pdf").write_bytes(b"%PDF-1.4\n")
    (ms / "references.bib").write_text("@article{k,title={Study},author={D},year={2025}}\n")
    artifact = ctx.workspace / "deliverables" / "result_tables.json"
    _build(
        ctx,
        name='actual',
        population={'los_min_hours': 12},
        landmark_hours=12,
        concepts=[dict(_EXPOSURE, aggregation="mean", window=dict(start_hours=0, end_hours=12))],
    )
    _build(ctx, name="actual")
    _record(ctx)
    _call(ctx, "export_package")
    assert set(json.loads(artifact.read_bytes())) == {
        "cohort_flow", "definition_keys", "exposure_summaries", "outcomes",
        "estimates", "intervals", "missing_reasons",
    }
    freeze(ctx, monkeypatch, idea="lm3_proto")
    _call(ctx, "export_package")
    assert {"landmark_hours", "time_origin"}.isdisjoint(json.loads(artifact.read_bytes()))
    _build(ctx, fx._HOURS, population={"los_min_hours": 12})
    _record(ctx)
    _call(ctx, "export_package")
    raw = artifact.read_bytes()
    data = json.loads(raw)
    assert (data["landmark_hours"], data["time_origin"]) == (fx._HOURS, "icu_landmark")
    receipt = json.loads((ctx.workspace / "receipts/deliverables.json").read_bytes())
    entry = next(f for f in receipt["files"] if f["path"] == "deliverables/result_tables.json")
    assert entry["sha256"] == hashlib.sha256(raw).hexdigest()


def test_method_side_landmark_on_admission_table(source):
    ctx, *_ = source
    _build(ctx, name="adm")
    rng = np.random.default_rng(61)
    arm, follow, flag = np.arange(373) % 2, rng.uniform(1, 35, 373), rng.binomial(1, 0.4, 373)
    path = "tables/adm.parquet"
    pd.DataFrame(dict(arm=arm, follow=follow, flag=flag, observed=np.where(flag, 40.0, follow))).to_parquet(ctx.workspace / path)
    model = dict(event="flag", event_time="follow", observation_duration="observed", group_by="arm",
                 group_levels=[0, 1], evaluation_times=[10, 20], landmark_hours=4)
    _call(ctx, "methods_landmark", table_path=path, model=model)
    _record(ctx)
    assert "time_anchor_mismatch" not in _codes(ctx, from_records=True)


def test_timing_warns_on_invalid_receipts(source):
    ctx, *_ = source
    _record(ctx)
    path = ctx.workspace / "receipts/analysis_calls.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text("{bad json")
    assert "invalid_timing_records" in _codes(ctx, from_records=True)


def test_discharge_ceiling_is_future_eligibility(source):
    ctx, *_ = source
    window = {"start_hours": -12, "end_hours": 0}
    _build(ctx, name="losmax", population={"los_max_hours": 48}, concepts=[dict(_EXPOSURE, window=window, aggregation="mean")])
    _record(ctx)
    origin = "icu_admission"
    anchored = dict(window, origin=origin)
    windows = {
        fx._EXPOSURE: anchored,
        "time_anchor:operational_definition": anchored,
        "time_anchor:observation_window": anchored,
    }
    assert _codes(ctx, from_records=True, time_zero=origin, windows=windows) == {"post_time_zero_eligibility"}
