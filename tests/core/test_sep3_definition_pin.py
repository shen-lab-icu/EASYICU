import pandas as pd
import pytest

from easyicu.api import load_concept_cached, load_concepts
from easyicu.api.concepts import resolve_definition_versions
from easyicu.concept.callbacks import _callback_sep3

from .test_sep3_declared_definitions import _baseline_cohort, _ctx, _onsets

PIN = {"sep3": "zero_baseline"}


@pytest.mark.parametrize("pinned_first", [False, True])
def test_sepsis_pin_is_cached_separately_in_both_orders(
    tmp_path, pinned_first, monkeypatch
):
    loads = []
    pin_id = ("sep3", "sep3@zero_baseline")

    def compute(**kwargs):
        pinned = kwargs.get("baseline_sofa") == "zero"
        assert kwargs.get("_definition_version_pins", ()) == (
            (pin_id,) if pinned else ()
        )
        loads.append(pinned)
        result = _callback_sep3(_baseline_cohort(), _ctx("sep3", kwargs))
        return pd.DataFrame({"positive": [len(_onsets(result, "sep3"))]})

    monkeypatch.setattr("easyicu.api.load_concepts", compute)
    monkeypatch.setattr(
        "easyicu.api._data_path_fingerprint", lambda *_a, **_kw: "synthetic"
    )
    order = [pinned_first, not pinned_first]
    for pinned in order * 2:
        result = load_concept_cached(
            "sep3",
            "miiv",
            tmp_path,
            align_time=False,
            verbose=False,
            definition_versions=PIN if pinned else None,
        )
        assert result["positive"].sum() == (2 if pinned else 1)
    assert loads == order


@pytest.mark.parametrize(
    "root", ["sep3_sofa1", "sep3_sofa2", "sepsis3_sofa1", "sepsis3_sofa2"]
)
def test_pin_rejects_mixed_roots_before_access(tmp_path, root, monkeypatch):
    def no_access(*_args, **_kwargs):
        pytest.fail("reached the cache or loader")

    monkeypatch.setattr("easyicu.api._load_concept_cached_impl", no_access)
    concepts = ["sep3", root]
    with pytest.raises(ValueError, match="another Sepsis-3 baseline consumer"):
        options = {"database": "miiv", "data_path": tmp_path, "patient_ids": []}
        load_concepts(concepts, definition_versions=PIN, **options)
    with pytest.raises(ValueError, match="another Sepsis-3 baseline consumer"):
        load_concept_cached(concepts, "miiv", tmp_path, definition_versions=PIN)


def test_conflicting_explicit_baseline_is_rejected():
    with pytest.raises(ValueError, match="baseline_sofa"):
        resolve_definition_versions(PIN, {"baseline_sofa": "running_min"})
