"""X210 round 4 reviewer probes (rvlb_x210fx3, rvlb_x210fx3b); synthetic metadata and tables only."""

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_methods
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.restricted_clearance import method_clearance
from tests.pi_engine import test_restricted_clearance as _rc
from tests.pi_engine.test_restricted_clearance import _build, _denial, _freeze, _synthetic_build

ctx, source_gate = _rc.ctx, _rc.source_gate
_Q, _T = "Does age predict 28-day mortality?", "tables/study.parquet"
_PANEL = dict(followup_path=_T, exposure_concept="lactate", stay="stay_key", time="t", concept="c", value="v",
              state="s", followup_stay="fstay", death="mort_90d", death_time="dt", followup_time="ft")
_VARIANTS = [" mort_90d", "mort_90d ", "\tmort_90d", "mort_90d\n", "mort_90d\u00a0", "\u3000mort_90d", "MORT_90D",
             "\uff4d\uff4f\uff52\uff54_\uff19\uff10\uff44", "mort_90d_assumption_based"]


def _reads(monkeypatch):
    seen = []
    def read(params, _ctx, columns, **kw):
        seen.append((params.table_path, [*columns, *kw.get("private", ())]))
        raise tools_methods._MethodError("Synthetic read boundary.")
    monkeypatch.setattr(tools_methods, "_read", read)
    return seen


@pytest.mark.parametrize("column,refused", [(c, True) for c in _VARIANTS] + [(" mort_28d", False)])
def test_unbound_describe_column_variants_clear_before_any_read(ctx, monkeypatch, column, refused):
    _synthetic_build(monkeypatch)
    assert _build(ctx, ["age", "sex", "mort_90d"])["status"] == "ok"
    _freeze(ctx, _Q, "mort_28d")
    seen = _reads(monkeypatch)
    model = {"variables": [{"column": column}], "group_by": "sex", "group_levels": ["F", "M"]}
    result = dispatch("pe_methods_describe", {"table_path": _T, "model": model}, ctx)
    assert (bool(seen), result.get("error_code") == "pe_outcome_definition_mismatch") == (not refused, refused)


@pytest.mark.parametrize("count,code", [("mort_90d", "pe_outcome_definition_mismatch"),
                                        (" mort_90d", "pe_outcome_definition_mismatch"), ("mort_28d", None)])
def test_validator_event_semantics_uses_the_same_clearance(ctx, count, code):
    _freeze(ctx, _Q, "mort_28d")
    (ctx.workspace / "tables").mkdir(exist_ok=True)
    y = pd.Series(np.random.default_rng(0).integers(0, 2, 200), dtype=float)
    pd.DataFrame({"mort_90d": y, "mort_28d": y}).to_parquet(ctx.workspace / _T)
    columns = {"count_column": count} | dict.fromkeys(["measured_column", "representative_column"], count.strip())
    summary = {"strategy": "binary_event_presence", "table_path": _T, "columns": columns}
    result = dispatch("pe_validators_event_semantics", {"summary": summary}, ctx)
    assert (result.get("error_code"), result["status"] == "ok") == (code, code is None)


def test_panel_followup_table_is_cleared_against_its_own_freeze(ctx, monkeypatch):
    _freeze(ctx, _Q, "mort_28d")
    _freeze(ctx, "Does age predict in-hospital mortality and 90-day mortality?", "death", table="other", secondary="mort_90d")
    seen = _reads(monkeypatch)
    _denial(dispatch("pe_methods_time_varying_panel", {"table_path": "tables/other.parquet", "model": _PANEL}, ctx))
    assert not any(path == _T for path, _ in seen)
    assert method_clearance(ctx, {"table_path": _T, "model": _PANEL | {"death": "mort_28d"}}) is None


@pytest.mark.parametrize("question", [
    "Fit a proportional hazards model of 28-day mortality by age.", "Weibull model of 28-day mortality by age.",
    "Is age associated with death within 28 days, with censored follow-up?", "存活分析：年龄与28天死亡",
    "Time\u2011to\u2011event analysis of 28-day mortality by age."])
def test_survival_synonyms_require_followup(ctx, source_gate, question):
    _freeze(ctx, question, "mort_28d")
    _denial(_build(ctx, ["age", "mort_28d"]))
    assert not source_gate
