import pytest

from easyicu import api
from easyicu.pi_engine.tools_data import _ColumnError
from tools.conformance.core import easyicu_arm
from tools.conformance.replay_selftest import check, digest, verify
from tests.conformance.replay_fixtures import cases, synthetic_context


def test_registered_replay_arms(tmp_path):
    with synthetic_context(tmp_path) as ctx:
        rows = list(verify(ctx))
    assert len(dict(rows)) == len(rows) > 0
    assert [row for row in rows if row[1].startswith("FAIL")] == []


def test_scope_and_real_cache_hit(tmp_path, monkeypatch):
    spec, _ = next(cases())
    with synthetic_context(tmp_path) as ctx:
        batch = ctx.stays.tolist()
        with monkeypatch.context() as patch:
            patch.setattr(
                api, "load_concepts", lambda *_a, **_k: pytest.fail("L1 loaded")
            )
            with pytest.raises(_ColumnError):
                easyicu_arm(ctx, spec, batch, layer="L1")
            with pytest.raises(ValueError):
                easyicu_arm(ctx, spec, batch, layer="L1–L2")
        ok, values = check(ctx, spec, "L2")
        assert ok and values.notna().sum() == 3
        opts = dict(
            patient_ids={"stay_id": batch},
            interval=None,
            aggregate=False,
            r_compatible=False,
            align_to_admission=True,
            verbose=False,
            cache_dir=tmp_path / "disk",
        )
        direct = api.load_concept_cached(spec.key, "miiv", ctx.source, **opts)
        monkeypatch.setattr(
            api, "load_concepts", lambda *_a, **_k: pytest.fail("cache miss")
        )
        warm = api.load_concept_cached(spec.key, "miiv", ctx.source, **opts)
        assert digest(warm) == digest(direct)
