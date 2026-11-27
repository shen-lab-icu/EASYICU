from types import SimpleNamespace

import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcvt as cvt


@pytest.mark.parametrize("name", ["icp_max", "height_stock", "vent_start_stay"])
def test_residual_witness_requires_both_replays(name, monkeypatch):
    spec = next(s for s in cvt.CONCEPTS if s.name == name)
    value = 2.0 if name == "vent_start_stay" else -11.0
    stays = pd.Index(["replayed", "bad_easy", "bad_ref"], name=cvt.ID)
    ctx = SimpleNamespace(stays=stays, layer="L2", scratch={})
    rows = pd.DataFrame({cvt.ID: stays, "t": 2.0, "los": 24, "v": value, "cm": value})
    stock = pd.Series(1 if name.startswith("vent") else None, index=stays, dtype=float)
    easy = pd.Series([value + 1e-12, value + 0.5, value], index=stays)
    monkeypatch.setattr(cvt, "_source_rows", lambda *_: rows)
    monkeypatch.setattr(cvt, "_stock_replay", lambda *_: stock)
    monkeypatch.setattr(cvt, "_ref", lambda *_: stock)
    audit = spec.diagnose(ctx, spec, stock.mask(stays == "bad_ref", 42), easy)
    assert next(iter(audit.values()))[1].tolist() == [True, False, False]
