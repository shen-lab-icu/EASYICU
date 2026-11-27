from contextlib import nullcontext
from dataclasses import replace

import pandas as pd
import pytest

from easyicu import api
from easyicu.pi_engine.tools_data import _ColumnError
from tools.conformance import core
from tools.conformance import replay_selftest as replay
from tests.conformance.replay_fixtures import cases, synthetic_context


@pytest.fixture
def ctx(tmp_path):
    with synthetic_context(tmp_path) as context:
        yield context


def test_registered_replay_arms(ctx):
    rows = dict(replay.verify(ctx))
    assert len(rows) == sum(1 + s.l1 for s in core.discover()) + len(list(cases()))
    assert [name for name, status in rows.items() if status.startswith("FAIL")] == []
    assert {
        name.split("[")[0] for name, status in rows.items() if status.startswith("SKIP")
    } == {"hospital_mortality"}
    assert all(
        status == "POPULATED"
        for name, status in rows.items()
        if not name.startswith("hospital_mortality[")
    )


def test_scope_and_real_cache_hit(ctx, tmp_path, monkeypatch):
    spec, _ = next(cases())
    batch = ctx.stays.tolist()
    with monkeypatch.context() as patch:
        patch.setattr(api, "load_concepts", lambda *_a, **_k: pytest.fail("L1 loaded"))
        with pytest.raises(_ColumnError):
            core.easyicu_arm(ctx, spec, batch, layer="L1")
        with pytest.raises(ValueError):
            core.easyicu_arm(ctx, spec, batch, layer="L1–L2")
    values, _ = replay.check(ctx, spec, "L2")
    assert values.notna().sum() == 3 and values.loc[1] == 7
    opts = dict(
        patient_ids={"stay_id": batch},
        interval="1h",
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
    assert replay.digest(warm) == replay.digest(direct)


@pytest.mark.parametrize(
    "field,name,error",
    [
        ("keys", "los_icu", "keys"),
        ("database", "los_icu", "database"),
        ("interval", "sirs_24h", "interval"),
        ("window", "hr_max_stock", "projected parquet"),
        ("reducer", "hr_max_stock", "projected parquet"),
        ("sources", "los_icu", "data_path"),
        ("pins", "pinned_heart_rate", "definition_versions"),
        ("cohort", "los_icu", "patient_ids"),
        ("aggregate", "los_icu", "aggregate"),
        ("unknown", "two_draws_and_cross_stay", "unknown mask"),
        ("witness", "rrt_24h", "ConformanceError"),
    ],
)
def test_rejects_mutants(ctx, monkeypatch, field, name, error):
    spec = next(s for s, layer in replay.arms() if s.name == name and layer == "L2")
    original_arm, original_load = core.easyicu_arm, core.Context.load

    def mutate_load(self, keys, batch, **options):
        if field == "keys":
            keys = ["los_hosp"]
        if field == "cohort":
            batch = batch[:-1]
        if field == "sources":
            self = replace(self, source=self.source / "wrong")
        changes = {
            "interval": {"interval": "2h"},
            "aggregate": {"aggregate": None},
            "pins": {"definition_versions": {"hr": None}},
        }
        return original_load(self, keys, batch, **(options | changes.get(field, {})))

    def mutate_arm(ctx, spec, batch, *, layer):
        changes = {"window": {"window": (0, 24)}, "reducer": {"aggregation": "min"}}
        values, unknown = original_arm(
            ctx, replace(spec, **changes.get(field, {})), batch, layer=layer
        )
        return values, unknown & False if field == "unknown" else unknown

    def broken_witness(*_):
        raise AssertionError("witness mutant")

    if field == "database":
        monkeypatch.setattr(core, "DATABASE", "eicu")
    if field == "witness":
        spec = replace(spec, diagnose=broken_witness)
    monkeypatch.setattr(core.Context, "load", mutate_load)
    monkeypatch.setattr(replay, "easyicu_arm", mutate_arm)
    monkeypatch.setattr(replay, "arms", lambda: [(spec, "L2")])
    _, status = next(replay.verify(ctx))
    assert status.startswith("FAIL ") and error in status


@pytest.mark.parametrize("mode", ["empty", "missing", "extra", "duplicate"])
def test_cli_rejects_inventory_mutants(tmp_path, capsys, monkeypatch, mode):
    skips = [(s, layer) for s, layer in replay.arms() if s.key == "death"]
    spec, layer = skips[0]
    variants = {
        "empty": [],
        "missing": skips[1:],
        "extra": skips + [(replace(spec, name="unexpected"), layer)],
        "duplicate": skips + skips[:1],
    }
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(replay, "arms", lambda: variants[mode])
    name = "unexpected" if mode == "extra" else spec.name
    detail = {"extra": "undeclared", "duplicate": "duplicate"}.get(mode, "missing")
    assert replay.main() == 1
    assert (
        f"{name}[None,available_criteria] {layer}/max FAIL {detail} arm"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "fault,detail",
    [
        ("fabricated", "owner"),
        ("mask", "mask"),
        ("cohort", "cohort"),
        ("names", "names"),
        ("type", "mask type"),
    ],
)
def test_cli_rejects_witness_mutants(ctx, capsys, monkeypatch, fault, detail):
    spec = next(s for s in core.discover() if s.name == "rrt_24h")
    observed = pd.Series([True, False, False, False], index=ctx.stays)
    owner = "definition:lane-d-renal-support"
    variants = {
        "fabricated": {"rrt": ("definition:probe", observed | True)},
        "mask": {"rrt": (owner, observed | True)},
        "cohort": {"rrt": (owner, observed.iloc[::-1])},
        "names": {"renamed": (owner, observed)},
        "type": {"rrt": (owner, observed.astype(int))},
    }
    mutant = replace(spec, diagnose=lambda *_: variants[fault])
    monkeypatch.setenv("TMPDIR", str(ctx.source))
    monkeypatch.setattr(replay, "synthetic_context", lambda _: nullcontext(ctx))
    monkeypatch.setattr(replay, "arms", lambda: [(mutant, "L2")])
    rc = replay.main()
    assert (
        f"rrt_24h[(0, 24),available_criteria] L2/max FAIL diagnostic {detail}\n"
        in capsys.readouterr().out
    )
    assert rc == 1


def test_replay_rejects_fabricated_oxygen_witness(ctx, monkeypatch):
    spec = next(s for s in core.discover() if s.name == "supp_o2_24h")
    ctx.layer = "L2"
    reference = spec.reference(ctx, spec)
    values, _ = replay.check(ctx, spec, "L2")
    owner, mask = core.diagnose(ctx, spec, reference, values)[spec.key]
    assert owner == "definition:lane-d-respiratory-support" and not mask.any()
    forged = mask.copy()
    forged.iloc[-1] = True
    mutant = replace(spec, diagnose=lambda *_: {spec.key: (owner, forged)})
    monkeypatch.setattr(replay, "arms", lambda: [(mutant, "L2")])
    _, status = next(replay.verify(ctx))
    assert status == "FAIL diagnostic mask"


def test_medication_membership_survives_cache(ctx, tmp_path, monkeypatch):
    spec = next(s for s in core.discover() if s.name == "cisatracurium_24h")
    raw = pd.DataFrame(
        {
            "stay_id": [1, 1, 2, 3],
            "charttime": [0.0, 1.0, 0.0, 0.0],
            spec.key: [0.0, 2.0, None, 1.0],
        }
    )
    batch = ctx.stays.tolist()
    opts = dict(
        patient_ids={"stay_id": batch},
        interval=None,
        aggregate=False,
        verbose=False,
        cache_dir=tmp_path / "binary-cache",
    )
    monkeypatch.setattr(api, "load_concepts", lambda *_a, **_k: raw)
    cold = api.load_concept_cached(spec.key, "miiv", ctx.source, **opts)
    monkeypatch.setattr(
        api, "load_concepts", lambda *_a, **_k: pytest.fail("cache miss")
    )
    warm = api.load_concept_cached(spec.key, "miiv", ctx.source, **opts)
    for frame in (cold, warm):
        monkeypatch.setattr(ctx, "load", lambda *_a, **_k: {spec.key: frame})
        values, unknown = core.easyicu_arm(ctx, spec, batch, layer="L2")
        assert values.index.tolist() == [1, 2, 3]
        assert values.dropna().tolist() == [0, 1]
        assert unknown.tolist() == [False, True, False, True]


@pytest.mark.parametrize(
    "name,layer,support",
    [
        ("rrt_24h", "L2", 1),
        ("rrt_stock", "L2", 1),
        ("supp_o2_24h", "L2", 1),
        ("sirs_24h", "L1", 2),
        ("sirs_24h", "L2", 2),
        ("sirs_stock", "L2", 3),
        ("weight_admit_strict", "L1", 80),
        ("weight_admit_strict", "L2", 80),
        ("weight_admit_strict_stock", "L1", 80),
        ("weight_admit_strict_stock", "L2", 80),
    ],
)
def test_treatment_witness_needs_independent_support(ctx, name, layer, support):
    spec = next(s for s in core.discover() if s.name == name)
    ctx.layer = layer
    ref = spec.reference(ctx, spec)
    easy = pd.Series(support, index=ctx.stays[:1], dtype=float)

    def signal(values, index=0):
        return bool(spec.diagnose(ctx, spec, ref, values)[spec.key][1].iloc[index])

    assert not signal(easy * float("nan"), 1 if spec.key == "rrt" else 0)
    assert not signal(easy * 0 + (4 if spec.key == "sirs" else 120))
    if spec.key in {"sirs", "supp_o2"}:
        ref = ref.reindex(ctx.stays)
        ref.iloc[0] = 0
    assert signal(easy)
    if spec.key in {"supp_o2", "rrt"}:
        assert not signal(pd.Series([1.0], index=ctx.stays[-1:]), -1)
