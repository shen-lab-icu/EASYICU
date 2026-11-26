import ast
import inspect
from types import SimpleNamespace as NS

import pytest

from easyicu.pi_engine import validators_w2 as w2
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext


def _doc(path, ests=(), tabs=()):
    ctx = ToolContext("s", "s", path, {}, EngineConfig(engine="pi"), path / "g")
    d = dict(question="S", database="s", cohort_flow=[], definitions=[])
    return ctx, ResultsDocument.model_validate(d | dict(estimates=ests, tables=tabs))


def _e(eid, ep=None, var=None, est=1.5, hi=1.8, **kw):
    d = dict(id=eid, label="e", measure="OR", method="fit", estimate=est, ci_low=1.2)
    return d | dict(ci_high=hi, endpoint_id=ep, variant_id=var) | kw


_TIER = "direction_and_magnitude_consistent"
_U, _V = "robustness_variants_undeclared", "robustness_variant_unavailable"
_M1 = [
    ("multi_primary", None, ["v1"], [], set()),
    ("multi_second", "p2", ["v2"], [], set()),
    ("other_no_fail", "p1", [], [], set()),
    ("other_no_satisfy", "p1", ["v2"], ["alt"], {_U, _V}),
    ("unscoped_missing", "p1", [], [], {_U}),
    ("unscoped_claimed", "p1", ["vn"], [], set()),
]


@pytest.mark.parametrize(("case", "pid", "cids", "proto", "want"), _M1)
def test_robustness_endpoint_scoping(
    tmp_path, monkeypatch, case, pid, cids, proto, want
):
    from easyicu.pi_engine import discovery_safeguards as ds

    prot = NS(sensitivity_variants=[NS(id=x) for x in proto]) if proto else None
    monkeypatch.setattr(ds, "latest_protocol", lambda ctx: prot)
    p1, v1 = _e("p1", "ep_a"), _e("v1", "ep_a", "alt", 1.4, 1.7)
    p2, v2 = _e("p2", "ep_b", None, 1.6, 1.9), _e("v2", "ep_b", "alt", 1.5, 1.8)
    vn = _e("vn", None, "alt", 1.4, 1.7)
    by = {"multi": [p1, v1, p2, v2], "other": [p1, v2], "unscoped": [p1, vn]}
    ctx, doc = _doc(tmp_path, by[case.split("_")[0]])
    vs = [dict(estimate_id=x, tier=_TIER, ci_includes_null=False) for x in cids]
    p = w2._RobustnessParams(primary_estimate_id=pid, variants=vs)
    assert {x["code"] for x in w2._robustness(doc, p, ctx)} == want


_FULL = "bin_index n event_n minimum_predicted_probability maximum_predicted_probability".split()
_CAL = [
    (_FULL, [1, 100, 20, 0.9, 0.1], "error"),
    (_FULL, [1, 100, 20, 0.1, 0.4], None),
    ("bin_index n event_n min_prob max_prob".split(), [1, 100, 20, 0.8, 0.2], "error"),
]


@pytest.mark.parametrize(("cols", "row", "sev"), _CAL, ids=["f-rev", "f-ok", "s-rev"])
def test_calibration_prob_bound_aliases(tmp_path, cols, row, sev):
    pred = _e("m1", measure="AUROC", method="sb", est=0.78, ci_low=None, hi=None)
    tbl = dict(id="cal", title="Calibration bins", columns=cols, rows=[row])
    ctx, doc = _doc(tmp_path, [pred | dict(n=100, events=20)], [tbl])
    vp = w2._ValidityParams(
        prediction_split=dict(unit="patient", patient_overlap=False)
    )
    found = {x["code"]: x["severity"] for x in w2._validity(doc, vp, ctx)}
    assert found.get("prediction_table_inconsistent") == sev


_POS = [
    ("No violation in group A; poor overlap in group B", True),
    ("No positivity violation in A; positivity failure in B", True),
    ("Positivity violated in A; no violation in B", True),
    ("No positivity violations observed; no failures", False),
    ("No violation", False),
]


@pytest.mark.parametrize(
    ("text", "flag"), _POS, ids=["poor", "fail", "rev", "mneg", "sneg"]
)
def test_positivity_mixed_negation(tmp_path, text, flag):
    tbl = dict(id="pos", title="Positivity check", columns=["status"], rows=[[text]])
    ctx, doc = _doc(tmp_path, [_e("e1", measure="RD", method="sandbox")], [tbl])
    got = {x["code"] for x in w2._validity(doc, w2._ValidityParams(), ctx)}
    assert ("positivity_violation" in got) is flag


def test_weighting_family_no_dead_psm_branch():
    pairs = [("propensity_score_matching", "psm"), ("matched_cohort", "psm")]
    pairs += [("iptw_ate", "iptw"), ("aiptw", "iptw"), ("cox_ph", None)]
    assert all(w2._weighting_family(k) == v for k, v in pairs)
    tree = ast.parse(inspect.getsource(w2._weighting_family))
    assert not any(isinstance(n, ast.IfExp) for n in ast.walk(tree))
    strs = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    assert sum(isinstance(s, str) and "psm" in s for s in strs) == 2
