from __future__ import annotations

import pytest

from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.datasource import registered_source_config
from easyicu.pi_engine import tools_data


def test_column_absence_preserves_source_config_and_absence_classes(tmp_path, monkeypatch):
    calls = []

    def resolve(database):
        calls.append(database)
        return registered_source_config(database)

    record = ConceptAvailabilityRecord("rrt", "eicu_demo", "mapped_present")
    assert tools_data._column_absence("rrt", "synthetic_unregistered", tmp_path, record) == "missing_is_unknown"
    monkeypatch.setattr(tools_data, "registered_source_config", resolve, raising=False)
    monkeypatch.setattr(tools_data, "rrt_modalities_complete", lambda _: True)
    observed_configs = []
    actual_source_resolved = tools_data.rrt_sources_resolved
    monkeypatch.setattr(tools_data.ICUDataSource, "resolve_loader_from_disk", lambda *_: object() if resolved else None)

    def source_resolved(source):
        observed_configs.append(source.config)
        return actual_source_resolved(source)

    monkeypatch.setattr(tools_data, "rrt_sources_resolved", source_resolved)
    for resolved, expected in ((True, "positive_only_event"), (False, "missing_is_unknown")):
        assert tools_data._column_absence("rrt", "eicu_demo", tmp_path, record) == expected
    with pytest.raises(KeyError):
        tools_data._column_absence("rrt", "synthetic_unregistered", tmp_path, record)
    assert observed_configs == [registered_source_config("eicu_demo")] * 2
    assert calls == ["eicu_demo", "eicu_demo", "synthetic_unregistered"]
