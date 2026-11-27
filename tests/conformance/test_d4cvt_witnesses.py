from types import SimpleNamespace

import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcvt as cvt
from tools.conformance.core import metrics


def _spec(name):
    return next(spec for spec in cvt.CONCEPTS if spec.name == name)


@pytest.mark.parametrize(
    "name,ref_value,alternate",
    [
        ("rrt_stock", 0, 1),
        ("supp_o2_24h", 0, 1),
        ("sirs_24h", 4, 2),
        ("vgcs_min", 5, 1),
        ("icp_max", 90, 100),
        ("vent_start_24h", 2, 6),
        ("height_stock", 180, 170),
        ("weight_admit_strict_stock", 100, 80),
    ],
)
def test_witness_requires_alternate_agreement(name, ref_value, alternate, monkeypatch):
    spec = _spec(name)
    stays = pd.RangeIndex(20)
    ref = pd.Series(float(ref_value), index=stays)
    replay = pd.Series(float(alternate), index=stays)
    easy = replay.copy()
    easy.iloc[-10:] += 30
    ctx = SimpleNamespace(layer="L2", stays=stays, scratch={})
    monkeypatch.setattr(cvt, "_alternate", lambda *_: (replay, ref))
    evidence = spec.diagnose(ctx, spec, ref, easy)
    owner, mask = evidence[spec.key]
    assert owner == f"definition:{cvt._OWNERS[spec.key]}"
    assert mask.tolist() == [True] * 10 + [False] * 10
    row = metrics(ref, easy, stays, spec, evidence)
    assert not row["passes"] and row["counts"]["unexplained"] == 10
    ctx.layer = "L1–L2"
    assert spec.diagnose(ctx, spec, ref, easy) == {}


def test_icp_replays_bounds_and_half_open_window(monkeypatch):
    rows = pd.DataFrame(
        {"stay_id": [1, 1, 1, 2], "t": [0, 3, 24, 3], "v": [0, 100, 98, -10]}
    )
    monkeypatch.setattr(cvt, "_source_rows", lambda *_: rows)
    easy, stock = cvt._points(None, "icp", (0, 24))
    assert easy.to_dict() == {1: 100, 2: -10}
    assert stock.empty


def test_gcs_ties_require_a_complete_eligible_assessment(monkeypatch):
    columns = ["stay_id", "eyes", "motor", "verbal"]
    candidates = pd.DataFrame(
        [(1, 2, 5, 3), (1, 3, 5, 2), (2, 2, 5, 3), (2, 3, 5, 2)], columns=columns
    )
    stored = candidates.iloc[[0, 2]]
    minima = pd.DataFrame(
        {"egcs": [3, 2], "mgcs": [5, 5], "vgcs": [2, 2]}, index=[1, 2]
    )
    ctx = SimpleNamespace(
        sql=lambda query: (
            stored.copy() if "first_day_gcs" in query else candidates.copy()
        )
    )
    monkeypatch.setattr(cvt, "_stock_minima", lambda *_: minima)
    selected, tied = cvt._stock_gcs(ctx)
    assert set(tied) == {1, 2}
    assert selected.index.tolist() == [1]
    assert selected.loc[1].tolist() == [3, 5, 2]


def test_unowned_rows_have_no_witness():
    names = "height egcs_min mgcs_min o2_flow_max rrt_modality_24h sex los_hosp".split()
    assert all(_spec(name).diagnose is None for name in names)
