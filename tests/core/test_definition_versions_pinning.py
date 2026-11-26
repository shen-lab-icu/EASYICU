import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.api import load_concepts
from easyicu.api.cache import get_cache_key, load_concept_cached_impl
from easyicu.api.concepts import resolve_definition_versions
from easyicu.concept import ConceptResolver
from easyicu.concept.interval_nee import KEY as INTERVAL_NEE_KEY
from easyicu.pi_engine.tools_data import ConceptColumn

STOCK_KDIGO = "mimic_code_v3_0_1"
PIN_KEY = "_definition_version_pins"


@pytest.mark.parametrize(
    ("pins", "error"),
    [
        ({"unknown_concept": None}, KeyError),
        ({"hr": "v999"}, ValueError),
        ([], TypeError),
    ],
)
def test_public_loader_validates_pins_before_access(pins, error):
    with pytest.raises(error):
        load_concepts("hr", patient_ids=[], definition_versions=pins)


@pytest.mark.parametrize(
    ("key", "pin", "options"),
    [
        ("kdigo_creat", STOCK_KDIGO, ("history_definition",)),
        ("kdigo_creatinine_input", STOCK_KDIGO, ("history_definition",)),
        ("kdigo_uo", STOCK_KDIGO, ("uo_definition",)),
        ("kdigo_urine_input", STOCK_KDIGO, ("uo_definition",)),
        ("kdigo_aki", STOCK_KDIGO, ("history_definition", "uo_definition")),
        ("norepi_equiv", INTERVAL_NEE_KEY, ("norepi_equiv_definition",)),
    ],
)
def test_routes_and_conflicts(key, pin, options):
    kwargs = {options[0]: pin}
    assert resolve_definition_versions({key: pin}, kwargs) == ((key, f"{key}@{pin}"),)
    assert kwargs == dict.fromkeys(options, pin)
    with pytest.raises(ValueError, match=options[0]):
        load_concepts(key, definition_versions={key: pin}, **{options[0]: "different"})


@pytest.mark.parametrize(
    "pins",
    [None, {}, {"hr": None}, {"hr": "v1"}, {"kdigo_creat": "stay_attributed_v1"}],
)
def test_explicit_defaults_leave_options_and_raw_cache_scope_unchanged(pins):
    kwargs = {}
    assert resolve_definition_versions(pins, kwargs) == ()
    assert kwargs == {}
    scope = ConceptResolver._raw_cache_scope
    assert scope(kwargs) == scope(None)


def test_cached_loader_binds_only_non_default_pins(tmp_path):
    def request(**options):
        keys = []

        def record_key(*args, **kwargs):
            keys.append(get_cache_key(*args, **kwargs))
            return keys[-1]

        load_concept_cached_impl(
            "kdigo_aki",
            source="mimic",
            data_path=str(tmp_path),
            get_cache_key_fn=record_key,
            data_path_fingerprint_fn=lambda *_a, **_kw: "fixture",
            load_concepts_fn=lambda **_kw: pd.DataFrame(),
            align_time_fn=lambda table, **_kw: table,
            cache_dir=tmp_path / "cache",
            verbose=False,
            **options,
        )
        return keys[0]

    default = request()
    assert request(definition_versions=None) == default
    assert request(definition_versions={"hr": "v1"}) == default
    pins = {"kdigo_uo": STOCK_KDIGO, "kdigo_creat": STOCK_KDIGO}
    pinned = request(definition_versions=pins)
    assert pinned != default
    assert request(definition_versions=dict(reversed(pins.items()))) == pinned
    kwargs = {"history_definition": STOCK_KDIGO, "uo_definition": STOCK_KDIGO}
    assert request(**kwargs) != pinned
    baseline_scope = ConceptResolver._raw_cache_scope(kwargs)
    kwargs[PIN_KEY] = resolve_definition_versions(pins, kwargs)
    assert ConceptResolver._raw_cache_scope(kwargs) != baseline_scope


def test_concept_column_accepts_and_validates_hidden_pins():
    default = ConceptColumn(key="hr")
    assert "definition_versions" not in default.model_dump()
    assert "definition_versions" not in default.model_json_schema()["properties"]
    pinned = ConceptColumn(
        key="norepi_equiv", definition_versions={"norepi_equiv": INTERVAL_NEE_KEY}
    )
    assert pinned.model_dump()["definition_versions"] == {
        "norepi_equiv": INTERVAL_NEE_KEY
    }
    with pytest.raises(ValidationError, match="Unknown concept"):
        ConceptColumn(key="hr", definition_versions={"unknown_concept": "v1"})
    with pytest.raises(ValidationError, match="v999"):
        ConceptColumn(key="hr", definition_versions={"hr": "v999"})
