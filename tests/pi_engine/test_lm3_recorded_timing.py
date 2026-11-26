import hashlib
import json

import support_g7_fixtures as fx

from test_g7_methods_renderer import freeze

from easyicu.pi_engine.receipts import dispatch_recorded

pytest_plugins = ["support_g7_fixtures"]
_EXPOSURE = {"key": fx._EXPOSURE, "window": {"start_hours": 0, "end_hours": fx._HOURS}}
_OUTCOME = "icu_death"
_TABLE = "tables/synthetic.parquet"


def _call(ctx, tool, **args):
    result = dispatch_recorded(f"pe_{tool}", args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    return result["data"]


def _build(ctx, hours=None):
    outcome = "los_icu" if hours is None else _OUTCOME
    _call(ctx, "data_build_table", name="synthetic", outcomes=[outcome],
          concepts=[dict(_EXPOSURE, aggregation="mean")], landmark_hours=hours)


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
    path.write_text(json.dumps(dict(builder_definitions=[build], analyses=[dict(arguments=method)])))
    assert {
        "time_anchor_mismatch", "post_time_zero_eligibility", "outcome_based_eligibility",
        "post_time_zero_exposure", "post_prediction_time_feature",
    } <= _codes(ctx, prediction="static")


def test_package_exports_landmark_metadata_and_hashes_the_artifact(source, monkeypatch):
    ctx, *_ = source
    ms = ctx.workspace / "manuscript"
    ms.mkdir()
    (ms / "manuscript.md").write_text("# Synthetic study\n")
    (ms / "manuscript.pdf").write_bytes(b"%PDF-1.4\n")
    (ms / "references.bib").write_text("@article{k,title={Study},author={D},year={2025}}\n")
    artifact = ctx.workspace / "deliverables" / "result_tables.json"
    _build(ctx)
    _record(ctx)
    _call(ctx, "export_package")
    assert set(json.loads(artifact.read_bytes())) == {
        "cohort_flow", "definition_keys", "exposure_summaries", "outcomes",
        "estimates", "intervals", "missing_reasons",
    }
    freeze(ctx, monkeypatch, idea="lm3_proto")
    _build(ctx, fx._HOURS)
    _record(ctx)
    _call(ctx, "export_package")
    raw = artifact.read_bytes()
    data = json.loads(raw)
    assert (data["landmark_hours"], data["time_origin"]) == (fx._HOURS, "icu_landmark")
    receipt = json.loads((ctx.workspace / "receipts/deliverables.json").read_bytes())
    entry = next(f for f in receipt["files"] if f["path"] == "deliverables/result_tables.json")
    assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
