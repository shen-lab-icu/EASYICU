from copy import deepcopy

import pandas as pd
import pytest

from easyicu.concept import definition_identity as identity
from easyicu.concept.callbacks import (
    NOREPI_EQUIV_DEFINITIONS,
    ConceptCallbackContext,
    _callback_norepi_equiv,
)
from easyicu.table import ICUTable


@pytest.mark.parametrize(
    ("key", "version"),
    [("hr", "v1"), ("kdigo_creat", "2012"), ("sofa2_cardio", "2025")],
)
def test_resolves_current_definition(key, version):
    assert identity.resolve_definition_id(key) == f"{key}@{version}"
    assert identity.resolve_definition_id(key, version=version) == f"{key}@{version}"


def test_overlapping_key_uses_the_default_dictionary():
    from easyicu.resources import _load_package_json

    assert (
        identity._definition_entries()["ecmo"]
        == _load_package_json("concept-dict.json")["ecmo"]
    )


def test_invalid_definition_version_names_key_and_selectable_version():
    with pytest.raises(ValueError, match="hr.*v1"):
        identity.resolve_definition_id("hr", version="unknown")


def test_unknown_concept_key():
    with pytest.raises(KeyError, match="unknown_concept"):
        identity.resolve_definition_id("unknown_concept")
    with pytest.raises(KeyError, match="unknown_concept"):
        identity.concept_definition_digest("unknown_concept")


@pytest.mark.parametrize("key", ["hr", "kdigo_creat", "sofa2_cardio"])
def test_digest_tracks_definition_and_ignores_identity_metadata(monkeypatch, key):
    original = identity.concept_definition_digest(key)
    assert len(original) == 12
    assert int(original, 16) >= 0

    entry = deepcopy(identity._definition_entries()[key])
    monkeypatch.setattr(identity, "_definition_entries", lambda: {key: entry})

    entry.update(definition_id="different", definition_version="other")
    assert identity.concept_definition_digest(key) == original

    entry["aggregate"] = "synthetic_mutation"
    assert identity.concept_definition_digest(key) != original


def test_digest_tracks_bound_callback_code(monkeypatch):
    from easyicu.concept.callbacks import CALLBACK_REGISTRY

    original = identity.concept_definition_digest("norepi_equiv")

    def changed_calculation(tables, ctx):
        return tables["epi_rate"]

    monkeypatch.setitem(CALLBACK_REGISTRY, "norepi_equiv", changed_calculation)
    assert identity.concept_definition_digest("norepi_equiv") != original


@pytest.fixture
def ctx():
    return ConceptCallbackContext(
        concept_name="norepi_equiv",
        target=None,
        interval=None,
        resolver=None,
        data_source=None,
        patient_ids=None,
    )


def test_norepi_equiv_default_is_hourly_mean_with_ricu_factors(ctx):
    tables = {
        "dopa_rate": ICUTable(
            pd.DataFrame({"stay_id": ["synthetic"], "dopa_rate": [150.0]}),
            id_columns=["stay_id"],
            value_column="dopa_rate",
        ),
        "norepi_rate": ICUTable(
            pd.DataFrame({"stay_id": ["synthetic"], "norepi_rate": [0.25]}),
            id_columns=["stay_id"],
            value_column="norepi_rate",
        ),
    }
    implicit = _callback_norepi_equiv(tables, ctx)
    explicit = _callback_norepi_equiv(
        tables, ctx, norepi_equiv_definition=NOREPI_EQUIV_DEFINITIONS[0]
    )
    assert implicit.data["norepi_equiv"].tolist() == [1.25]
    assert implicit.data.equals(explicit.data)


def test_unknown_norepi_equiv_definition(ctx):
    with pytest.raises(ValueError, match="norepi_equiv_definition.*ricu_hourly_mean"):
        _callback_norepi_equiv({}, ctx, norepi_equiv_definition="unknown")
