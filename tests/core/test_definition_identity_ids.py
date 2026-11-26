from copy import deepcopy

import pandas as pd
import pytest

from easyicu.concept import definition_identity as identity
from tests.support.urine_raw_source import _load, _source, _stays


@pytest.mark.parametrize(
    ("key", "version"),
    [
        ("hr", "v1"),
        ("norepi_equiv", "v1"),
        ("kdigo_creat", "2012"),
        ("sofa2_cardio", "2025"),
    ],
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
def norepi_source(tmp_path):
    clock = pd.Timestamp("2000-01-01")
    stays = _stays("miiv", clock)
    selector = identity._definition_entries()["norepi_rate"]["sources"]["miiv"][0]
    events = stays[["stay_id", "subject_id", "hadm_id"]].assign(
        itemid=selector["ids"],
        starttime=clock + pd.Timedelta(minutes=15),
        endtime=clock + pd.Timedelta(hours=2),
        amount=1.0,
        amountuom="mg",
        rate=0.25,
        rateuom="mcg/kg/min",
        patientweight=70.0,
        statusdescription="FinishedRunning",
        orderid=stays["stay_id"],
        linkorderid=stays["stay_id"],
    )
    return _source(tmp_path, "miiv", icustays=stays, inputevents=events)


def test_norepi_equiv_default_is_hourly_mean_with_ricu_factors(norepi_source):
    concepts = ["norepi_equiv"]
    implicit = _load(norepi_source, concepts)["norepi_equiv"].data
    explicit = _load(norepi_source, concepts, norepi_equiv_definition=None)[
        "norepi_equiv"
    ].data
    assert implicit["norepi_equiv"].tolist() == [0.25, 0.25]
    assert implicit.equals(explicit)


def test_unknown_norepi_equiv_definition(norepi_source):
    with pytest.raises(ValueError, match="norepi_equiv_interval_v1"):
        _load(norepi_source, ["norepi_equiv"], norepi_equiv_definition="unknown")
