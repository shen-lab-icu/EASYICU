from types import SimpleNamespace

import pandas as pd
import pytest

from tools.conformance import concepts_charlson_ldchar as char
from tools.conformance import concepts_cov_ldcvh as hem
from tools.conformance.core import metrics


@pytest.fixture(params=["L1", "L2"])
def ctx(request):
    return SimpleNamespace(layer=request.param)


def test_differential_tags_require_alternate_agreement(ctx):
    ref, easy = pd.Series([1.0, 1.0, 1.0]), pd.Series([2.0, 2.0, 2.0])
    for spec in [s for s in hem.CONCEPTS if s.key in {"lymph_abs", "neut_abs"}]:
        keys = [hem.RI, "additional_easyicu_items", "easyicu_plausibility"]
        if spec.name.endswith("_stock"):
            keys.append("stock_end_boundary")
        alt = pd.DataFrame(dict.fromkeys(keys, [2.0, 1.0, 3.0]))
        ctx.stays, ctx.scratch = ref.index, {"ldcvh_alt": {spec.name: alt}}
        for key, (owner, mask) in spec.diagnose(ctx, spec, ref, easy).items():
            assert owner.startswith("definition:") == (key != "easyicu_plausibility")
            assert mask.tolist() == [True, False, False]


def test_d_dimer_requires_extra_item_and_missing_reference(ctx):
    ref, easy = pd.Series([None, None, 2.0, None]), pd.Series([4.0, 4.0, 4.0, 7.0])
    alt = pd.DataFrame(
        {
            "additional_easyicu_items": [4.0] * 4,
            "d_dimer_extra_only": [4.0, None, 4.0, 7.0],
        }
    )
    for spec in [s for s in hem.CONCEPTS if s.key == "d_dimer"]:
        ctx.stays, ctx.scratch = ref.index, {"ldcvh_alt": {spec.name: alt}}
        masks = spec.diagnose(ctx, spec, ref, easy)
        owner, mask = masks["d_dimer_additional_items"]
        assert owner == "definition:lane-d-hematology"
        assert mask.tolist() == [True, False, False, False]
        assert metrics(ref, easy, ref.index, spec, masks)["counts"]["unexplained"] == 1


def test_charlson_requires_observed_score_and_exact_age_delta(ctx):
    ref, easy = pd.Series([4.0] * 5), pd.Series([2.0, 1.0, None, 4.0, 2.0])
    d = pd.DataFrame(
        {
            "age": [65, 65, 65, 40, 65],
            "ha": [True] * 4 + [False],
            "n_dx": 1,
            "rd": 0,
            "md": 0,
        }
    )
    ctx.stays, ctx.scratch = ref.index, {"ldchar_d": d}
    spec = next(s for s in char.CONCEPTS if s.name == "charlson_index")
    owner, mask = spec.diagnose(ctx, spec, ref, easy)["age_points_omitted"]
    assert owner == "definition:lane-d-comorbidity"
    assert mask.tolist() == [True, False, False, False, False]


@pytest.mark.parametrize(
    "name", ["lymph_abs_min", "neut_abs_max_stock", "d_dimer_max", "d_dimer_max_stock"]
)
def test_scoped_sources_require_pinned_and_alternate_agreement(ctx, monkeypatch, name):
    spec = next(s for s in hem.CONCEPTS if s.name == name)
    ref = pd.Series([1.0, 1.0, 1.0, None, 1.0])
    easy = pd.Series([None, None, 2.0, 4.0, None])
    alt = pd.DataFrame(
        {
            "reference_window": [1.0, 3.0, 1.0, None, 1.0],
            "additional_easyicu_items": ref,
            "d_dimer_extra_only": float("nan"),
        }
    )
    ctx.stays, ctx.scratch = ref.index, {"ldcvh_alt": {name: alt}}
    replay = pd.Series([None, None, 2.0, 4.0, 3.0])
    monkeypatch.setattr(
        hem, "_scoped_sources", lambda ctx, spec, selected: replay.reindex(selected)
    )
    owner, mask = spec.diagnose(ctx, spec, ref, easy)["scoped_source_assignment"]
    absolute = spec.key != "d_dimer"
    assert owner == "definition:lane-d-hematology"
    assert mask.tolist() == [True, False, absolute, absolute, False]
