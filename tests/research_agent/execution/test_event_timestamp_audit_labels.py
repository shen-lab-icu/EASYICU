import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from easyicu.research_agent.execution.runners.association_publication_figure_renderer import (
    _component_completeness,
    _draw_component_completeness,
)
from easyicu.research_agent.execution.runners.deterministic_missingness import (
    missingness_measurement_audit_code,
)
from easyicu.research_agent.execution.runners.missingness_measurement_figure_executor import (
    _validate_audit_rows,
)
from easyicu.research_agent.reporting.writer_evidence import _render_writer_evidence_digest


def _run_audit(tmp_path, monkeypatch, events, times):
    step_id = "measurement_check"
    output = tmp_path / "steps" / step_id / "outputs"
    output.mkdir(parents=True)
    context = {"variables": [{
        "name": "signal_time",
        "observation_semantics": {
            "kind": "conditional_event_time",
            "event_status_column": "signal_occurred",
            "representative_column": "signal_time",
        },
    }]}
    (tmp_path / "research_context.json").write_text(json.dumps(context), encoding="utf-8")
    plan = {"steps": [{
        "step_id": step_id,
        "inputs": ["signal_time", "signal_occurred"],
        "expected_outputs": ["table:missingness_measurement_audit", "table:analytic_denominators"],
    }]}
    (tmp_path / "analysis_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    cohort_path = tmp_path / "cohort.parquet"
    pd.DataFrame({"signal_time": times, "signal_occurred": events}).to_parquet(cohort_path)
    monkeypatch.setenv("STEP_OUT_DIR", str(output))
    monkeypatch.setenv("COHORT_PARQUET", str(cohort_path))
    exec(compile(missingness_measurement_audit_code(), "<audit>", "exec"), {"__name__": "__main__"})
    return output, json.loads((output / "step_summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("event_n", [0, 20])
def test_timestamp_observation_is_conditional_even_when_applicable_times_are_complete(
    tmp_path, monkeypatch, event_n,
):
    study_n = 40
    output, summary = _run_audit(
        tmp_path, monkeypatch, [1] * event_n + [0] * (study_n - event_n),
        [4.0] * event_n + [float("nan")] * (study_n - event_n),
    )
    audit = pd.read_csv(output / "missingness_measurement_audit.csv")
    signal = audit.loc[audit["variable"].eq("signal_time")].iloc[0]
    assert signal["missingness_kind"] == "conditional_event_time"
    assert signal["observation_label"] == "Timestamp observed among events"
    assert signal["event_status_known_n"] == study_n
    assert signal["timestamp_observed_n"] == event_n
    assert signal["eligible_n"] == event_n
    status = audit.loc[audit["variable"].eq("signal_occurred")].iloc[0]
    assert status["observation_label"] == "Event status known"
    assert pd.isna(status["timestamp_observed_n"])

    event_timing = pd.read_csv(output / "event_timing_audit.csv")
    status_timing = event_timing.loc[event_timing["variable"].eq("signal_occurred")].iloc[0]
    assert status_timing["qualifier_counts"] == "Timestamp not audited"

    denominator = pd.read_csv(output / "analytic_denominators.csv")
    time_row = denominator.loc[denominator["required_variables"].eq("signal_time")].iloc[-1]
    assert time_row["analysis_set_label"] == "Complete where applicable"
    assert time_row["n_complete"] == study_n
    assert time_row["timestamp_observed_n"] == event_n

    components = pd.read_csv(output / "exposure_component_completeness_audit.csv")
    time_component = components.loc[components["variable"].eq("signal_time")].iloc[0]
    assert time_component["measured_n"] == event_n
    assert time_component["event_status_known_n"] == study_n
    figure, axes = plt.subplots()
    try:
        _draw_component_completeness(axes, _component_completeness(components))
        assert any("timestamp observed among events" in tick.get_text() for tick in axes.get_yticklabels())
    finally:
        plt.close(figure)

    figure_row = _validate_audit_rows(audit)["signal_time"]
    assert figure_row["observation_label"] == "Timestamp observed among events"
    assert figure_row["available"] == event_n

    digest = _render_writer_evidence_digest([
        {"step_id": "measurement_check", "status": "ok", "step_summary": summary},
    ])
    assert "Timestamp observed among events" in digest
    assert "Event status known" in digest
