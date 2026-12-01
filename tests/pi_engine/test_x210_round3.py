"""X210 round 3 reviewer probes (rvlb_x210fx2, rvlb_x210fx2b); synthetic metadata only."""

import hashlib

import pytest

from easyicu.pi_engine import tools_methods
from easyicu.pi_engine.discovery_safeguards import _BINDINGS
from easyicu.pi_engine.registry import dispatch
from tests.pi_engine import test_restricted_clearance as _rc
from tests.pi_engine.test_restricted_clearance import _build, _denial, _freeze, _synthetic_build

ctx, source_gate = _rc.ctx, _rc.source_gate
_Q, _T = "Does age predict 28-day mortality?", "tables/study.parquet"
_bind = lambda spec: {"idea_id": "study", "spec_hash": hashlib.sha256(spec.read_bytes()).hexdigest()}  # noqa: E731


def _reads(monkeypatch):
    visited = []
    def read(*_, **__):
        visited.append(True)
        raise tools_methods._MethodError("Synthetic read boundary.")
    monkeypatch.setattr(tools_methods, "_read", read)
    return visited


@pytest.mark.parametrize("bound,column,refused", [
    (False, "mort_90d", True), (True, "mort_90d", True), (False, "mort_28d", False),
])
def test_describe_without_idea_or_role_clears_the_table_freeze(ctx, monkeypatch, bound, column, refused):
    _synthetic_build(monkeypatch)
    assert _build(ctx, ["age", "sex", "mort_90d"])["status"] == "ok"
    spec = _freeze(ctx, _Q, "mort_28d")
    visited = _reads(monkeypatch)
    model = {"variables": [{"column": column}], "group_by": "sex", "group_levels": ["F", "M"]}
    result = dispatch("pe_methods_describe", {"table_path": _T, "model": model} | (_bind(spec) if bound else {}), ctx)
    assert bool(visited) is not refused
    if refused:
        _denial(result)


@pytest.mark.parametrize("outcome", ["mort_90d", "age"])
def test_torn_ledger_line_never_dispatches_a_method_read(ctx, monkeypatch, outcome):
    spec = _freeze(ctx, _Q, "mort_28d")
    with (ctx.workspace / _BINDINGS).open("a", encoding="utf-8") as stream:
        stream.write('{"event": "bui')
    visited = _reads(monkeypatch)
    model = {"outcome": outcome, "covariates": ["sex"]}
    # The unlabelled call reaches the observer, whose torn-ledger read raises.
    result = dispatch("pe_methods_linear", {"table_path": _T, "model": model} | (_bind(spec) if outcome != "age" else {}), ctx)
    assert result["status"] == "error" and result["guard"] in {"passed", "blocked"} and not visited


@pytest.mark.parametrize("question,secondary,built,refused", [
    ("Compare Kaplan-Meier curves of 28-day mortality by age.", None, "mort_28d", True),
    ("年龄与28天死亡的Cox回归分析", None, "mort_28d", True),
    ("年龄对28天生存的影响（生存分析）", None, "mort_28d", True),
    ("Time to death within 28 days by age, with censoring at discharge.", None, "mort_28d", True),
    ("Does age change the hazard of 28-day and 90-day mortality?", "mort_90d", "mort_90d", True),
    ("Among patients who survived the first 24 hours, does age predict 28-day mortality?", None, "mort_28d", False),
    ("In patients surviving the first 24 h, does age predict 28-day mortality?", None, "mort_28d", False),
    ("Does hazardous alcohol use predict 28-day mortality?", None, "mort_28d", False),
    ("Estimate 28-day mortality, and at 6 and 12 hours predict death in the next 7 days.", None, "mort_28d", False),
    (_Q, None, "mort_28d", False),
])
def test_survival_estimand_not_keywords_decides_followup(ctx, source_gate, question, secondary, built, refused):
    _freeze(ctx, question, "mort_28d", secondary=secondary)
    result = _build(ctx, ["age", built])
    assert bool(source_gate) is not refused
    if refused:
        _denial(result)


@pytest.mark.parametrize("followup", [False, True])
def test_secondary_hazard_ratio_role_needs_its_own_followup(ctx, source_gate, followup):
    endpoint = dict(id="s", priority="secondary", kind="effect", measure="HR", outcome={"key": "mort_90d"})
    _freeze(ctx, "Does age predict 28-day and 90-day mortality?", "mort_28d", endpoints=[endpoint])
    result = _build(ctx, ["age", "mort_90d", *(["followup_days_90d"] if followup else [])])
    assert bool(source_gate) is followup
    assert (result.get("error_code") == "pe_outcome_definition_mismatch") is not followup
