import pytest

from easyicu.pi_engine.contracts import EngineConfig


@pytest.mark.parametrize("value", [9, True, None, 10.0, "10"])
def test_engine_config_rejects_invalid_min_cell(value):
    with pytest.raises(ValueError, match="privacy: min_cell"):
        EngineConfig(min_cell=value)


def test_legacy_json_rejects_lower_min_cell():
    with pytest.raises(ValueError, match="privacy: min_cell"):
        EngineConfig.model_validate_json('{"engine":"legacy","min_cell":9}')


@pytest.mark.parametrize("value", [10, 20])
def test_engine_config_accepts_min_cell_at_or_above_floor(value):
    assert EngineConfig(min_cell=value).min_cell == value
