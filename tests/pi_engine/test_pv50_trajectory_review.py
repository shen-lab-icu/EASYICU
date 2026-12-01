import json

import pytest

from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace


@pytest.fixture
def run(tmp_path):
    ctx = EngineWorkspace(tmp_path, "p", "s").create_run(
        "s", "r", {}, EngineConfig(engine="pi")
    )
    (ctx.workspace / "code/t.py").write_text("pass\n")
    context = dict(
        research_question="q",
        cohort=dict(cohort_name="c", database="demo", n_stays=80),
        variables=[],
    )

    def invoke(*, estimates=(), tables=(), corrupt=None):
        if estimates or tables:
            document = dict(
                question="q",
                database="demo",
                cohort_flow=[dict(step="a", n=80)],
                definitions=[],
                estimates=estimates,
                tables=tables,
            )
            (ctx.workspace / "results/result_tables.json").write_text(
                json.dumps(document)
            )
        if corrupt:
            path, payload = corrupt
            (ctx.workspace / path).write_text(payload)
        result = dispatch(
            "pe_validators_trajectory",
            {"script_path": "code/t.py", "context": context},
            ctx,
        )
        assert result["status"] == "ok"
        assert result["guard"] == "passed"
        return {finding["code"]: finding for finding in result["data"]["findings"]}

    return invoke


@pytest.mark.parametrize("seed,invalid", [(0, False), (-1, True), ("1", True), (1.0, True), (True, True), (None, True)])
def test_stability_seed_is_nonnegative_integer(run, seed, invalid):
    table = _table("cluster_stability", ["resample_id", "seed", "ari"],
                   [["first", seed, 0.7], ["second", 2, 0.6]])
    findings = run(tables=[table])
    assert ("cluster_stability_provenance_invalid" in findings) is invalid
    if invalid:
        assert findings["cluster_stability_provenance_invalid"]["location"] == "results/result_tables.json#/tables"


def test_trajectory_table_finding_survives_cap(run, monkeypatch):
    from easyicu.pi_engine import validators

    monkeypatch.setattr(validators, "_MAX_FINDINGS", 1)
    table = _table("cluster_stability", ["resample_id", "ari"], [["first", 0.7]])
    findings = run(tables=[table], corrupt=("code/t.py", "def"))
    assert list(findings) == ["cluster_stability_resamples_invalid"]


def _table(name, columns, rows):
    return dict(id=name, title=name, columns=columns, rows=rows)


def test_prefixed_trajectory_estimate_requires_stability(run):
    estimate = dict(
        id="mndickcmm_trajectory_cluster_1_1",
        label="cluster profile",
        measure="mean",
        estimate=1.2,
        n=40,
        method="observed_data_diagonal_gmm_profile",
    )
    assert "cluster_stability_missing" in run(estimates=[estimate])


@pytest.mark.parametrize(
    ("size_table", "size_rows", "rows", "mismatch"),
    [
        (
            "analysis_groups",
            [["cluster_1", 40], ["cluster_2", 40]],
            [["wrong_name", 999, 999, 100, 0.1]],
            True,
        ),
        (
            "cluster_sizes",
            [["c1", 40], ["c2", 40]],
            [["c1", 999, 999, 100, 0.1], ["c2", 10, 10, 5, 0.5]],
            True,
        ),
        ("groups", [["c1", 40], ["c1", 40]], [["c1", 40, 40, 20, 0.5]], True),
        ("groups", [["c1", 40], ["c2"]], [["c1", 40, 40, 20, 0.5]], True),
        ("groups", [["c1", "40"]], [["c1", 40, 40, 20, 0.5]], True),
        ("analysis_groups", [["c1", 40]], [["c1", 40, 40, 20, 0.5]], False),
    ],
)
def test_outcome_cluster_sizes(run, size_table, size_rows, rows, mismatch):
    key = "cluster" if size_table == "cluster_sizes" else "group"
    sizes = _table(size_table, [key, "n"], size_rows)
    outcome = _table(
        "outcome_by_cluster",
        ["cluster", "n", "outcome_n", "event_n", "outcome_rate"],
        rows,
    )
    assert (
        "outcome_by_cluster_replay_mismatch" in run(tables=[sizes, outcome])
    ) == mismatch


@pytest.mark.parametrize(
    ("columns", "rows"),
    [
        (["event_n", "outcome_rate"], [["c1", 40, 0, 0, 0.99], ["c2", 0, 0, 0, 0.8]]),
        (["event_n", "outcome_rate"], [["c2", 0, 0, 0, 0.8]]),
        (["summary_statistic", "value"], [["c1", 40, 0, "mean", 99.0]]),
    ],
)
def test_reported_outcome_requires_observations(run, columns, rows):
    outcome = _table(
        "outcome_by_cluster", ["cluster", "n", "outcome_n", *columns], rows
    )
    assert "outcome_by_cluster_replay_mismatch" in run(tables=[outcome])


@pytest.mark.parametrize(
    ("path", "payload", "code"),
    [
        ("results/result_tables.json", "{bad", "results_unreadable"),
        ("results/result_tables.json", "[]", "results_unreadable"),
        ("receipts/analysis_calls.json", "[]", "analysis_receipts_unreadable"),
        (
            "receipts/analysis_calls.json",
            '{"analyses": {}}',
            "analysis_receipts_unreadable",
        ),
    ],
)
def test_corrupt_optional_trajectory_artifact_is_finding(run, path, payload, code):
    finding = run(corrupt=(path, payload))[code]
    assert finding["finding_class"] == "integrity"
    assert finding["location"] == path
