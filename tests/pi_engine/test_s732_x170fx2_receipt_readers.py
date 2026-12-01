import pytest
from support_g7_fixtures import _EXPOSURE, _HOURS, source as source
from test_g7_methods_renderer import freeze
from test_g9_review import MANUSCRIPT, codes, write
from test_lm3_recorded_timing import _build, _codes, _record

from easyicu.pi_engine import registry, tools_data


def _build_without_evidence(ctx, monkeypatch):
    original = registry.dispatch

    def omit_definitions(name, arguments, owner):
        result = original(name, arguments, owner)
        if name == "pe_data_build_table" and result["status"] == "ok":
            result["data"].pop("definitions")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(registry, "dispatch", omit_definitions)
        _build(ctx, _HOURS)


@pytest.mark.parametrize("rebuild", [False, True])
def test_recorded_timing_warns_on_empty_landmark_receipt(source, monkeypatch, rebuild):
    ctx, *_ = source
    _record(ctx)
    assert _codes(ctx) == {"definition_window_unavailable", "evidence_unavailable"}
    if rebuild:
        _build(ctx, _HOURS)
        assert _codes(ctx) == {"evidence_unavailable"}
    _build_without_evidence(ctx, monkeypatch)
    assert _codes(ctx) == {"definition_window_unavailable", "evidence_unavailable"}


def test_recorded_manuscript_warns_on_empty_rebuild(source, monkeypatch):
    ctx, *_ = source
    freeze(ctx, monkeypatch, "landmark_study")
    original = tools_data.definition_record

    def define_marker(key, *args, **kwargs):
        row = original(key, *args, **kwargs)
        if key == _EXPOSURE:
            rule = row["rule_elements"]["validity_filter"]
            rule["disclosure"] = "Synthetic marker was defined as at least 4 mmol/L."
        return row

    monkeypatch.setattr(tools_data, "definition_record", define_marker)
    _build(ctx, _HOURS)
    prose = "Synthetic marker was defined as at least 7 mmol/L."
    write(ctx, MANUSCRIPT, f"## Methods\n\n{prose}\n")
    args = (ctx, "method_definitions")
    assert codes(*args, from_records=True) == ["recorded_definition_mismatch"]
    _build_without_evidence(ctx, monkeypatch)
    assert codes(*args, from_records=True) == ["validator_input_missing"]
