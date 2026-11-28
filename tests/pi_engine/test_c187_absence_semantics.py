from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.pi_engine import tools_data, validators
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import RunReceipt, read_receipt
from easyicu.pi_engine.registry import dispatch
from easyicu.table import ICUTable

_BUILD = "pe_data_build_table"
_DEFINITIONS = "pe_validators_definitions"
_POSITIVE = "positive_only_event"
_UNKNOWN = "missing_is_unknown"
_EXPLICIT = "explicit_negative"
_MISSING_DISCLOSURE = "event_absence_disclosure_missing"
_UNKNOWN_NEGATIVE = "unknown_absence_coded_negative"

_DISCLOSURES = (
    "Stays without a recorded fixture_event event in the window were classified as negative.",
    "We coded stays with no documented fixture_event event during the observation window as negative.",
    "Absence of a documented fixture_event event within the study window was treated as a negative.",
    "在观察窗内未记录到 fixture_event 事件的住院均判定为阴性。",
    "对时间窗内没有记载 fixture_event 事件的住院，归为阴性。",
)


@pytest.fixture
def context(tmp_path):
    for name in ("receipts", "results", "manuscript"):
        (tmp_path / name).mkdir()
    return ToolContext("session", "run", tmp_path, {"database": "miiv", "path": str(tmp_path)},
                       EngineConfig(engine="pi"), tmp_path / "guard_log.jsonl")


def test_table_reports_absence_without_filling_synthetic_streams(context, monkeypatch):
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: ([1, 2, 3], {}))
    streams = {
        "sep3": ([1], [True]),
        "vancomycin_piperacillin_tazobactam": ([1], [True]),
        "cam_icu": ([1, 2], [True, False]),
        "remifentanil": ([1, 2], [True, False]),
        "hr": ([1], [75.0]),
        "vaso_ind": ([1], [True]),
    }

    def load(key, **kwargs):
        if key == "vaso_ind":
            kwargs["availability_sink"][key] = ConceptAvailabilityRecord(
                key, "miiv", "mapped_present", missing_tables=("synthetic_source",),
            )
        stays, values = streams[key]
        data = pd.DataFrame({"stay_id": stays, "charttime": [0.0] * len(stays), key: values})
        return {key: ICUTable(data, id_columns=["stay_id"], index_column="charttime", value_column=key)}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    result = dispatch(_BUILD, {
        "name": "synthetic",
        "concepts": [{"key": key, "window": {"start_hours": 0, "end_hours": 1}, "aggregation": "max"}
                     for key in streams],
    }, context)
    assert result["status"] == "ok"
    assert result["data"]["absence_semantics"] == {
        "sep3": _POSITIVE, "vancomycin_piperacillin_tazobactam": _POSITIVE,
        "cam_icu": _UNKNOWN, "remifentanil": _EXPLICIT, "vaso_ind": _UNKNOWN,
    }
    table = pd.read_parquet(context.workspace / result["files"][0])
    untouched = all(
        table[key].iloc[:len(values)].tolist() == values and table[key].iloc[len(values):].isna().all()
        for key, (_, values) in streams.items()
    )
    assert untouched
    _, rejected = guard_output({
        "status": "ok", "data": {"absence_semantics": {"fixture_event": "synthetic_observation"}},
    }, context)
    assert rejected == "blocked"


def test_keep_exemptions_have_reasons_and_preserve_unknowns(context):
    from easyicu.concept.export_metadata import ABSENCE_SEMANTICS_EXEMPTIONS

    names = {
        "cam_icu", "death_during_case", "death_time_during_case_hours", "acute_rrt_input",
        "rrt_modality", "aki_severe", "aki_severe_creat", "aki_severe_uo", "aki_severe_rrt",
        "aki_severe_assessable", "aki_severe_ascertainment", "aki_severe_reference",
        "aki_severe_source_native", "delirium_tx_evidence", "sofa2_cns_ascertainment",
        "sofa2_cns_delirium_tx_ascertainment",
    }
    for key in names:
        assert ABSENCE_SEMANTICS_EXEMPTIONS[key][1].strip()
        assert tools_data._column_absence(key, "miiv", context.workspace, None) == _UNKNOWN


def test_rrt_respects_bound_source_coverage(context, monkeypatch):
    record = ConceptAvailabilityRecord("rrt", "miiv", "mapped_present")
    monkeypatch.setattr(tools_data, "rrt_sources_resolved", lambda _: True)
    assert tools_data._column_absence("rrt", "miiv", context.workspace, record) == _POSITIVE
    assert tools_data._column_absence("rrt", "hirid", context.workspace, record) == _UNKNOWN
    monkeypatch.setattr(tools_data, "rrt_sources_resolved", lambda _: False)
    assert tools_data._column_absence("rrt", "miiv", context.workspace, record) == _UNKNOWN


def _record_table(context, semantics, **overrides):
    receipt = RunReceipt(context, {}, {_BUILD})
    receipt.record_tool(_BUILD, {
        "status": "ok",
        "guard": "passed",
        "data": {"absence_semantics": semantics, "values": "synthetic_observation"},
        **overrides,
    })
    return read_receipt(context.workspace)


def test_receipt_persists_only_typed_absence_on_success(context):
    receipt = _record_table(context, {"fixture_event": _POSITIVE, "fixture_invalid": "synthetic_observation"})
    call = receipt["tools_called"][0]
    assert call["absence_semantics"] == {"fixture_event": _POSITIVE}
    assert set(call) == {"tool", "ts", "guard_status", "absence_semantics"}
    assert "synthetic_observation" not in json.dumps(receipt)
    for override in ({"guard": "blocked"}, {"status": "error"}):
        receipt = _record_table(context, {"fixture_event": _POSITIVE}, **override)
        assert "absence_semantics" not in receipt["tools_called"][0]


def _advice(context, semantics, coded, methods="", discussion="", *, key="fixture_event"):
    _record_table(context, {key: semantics})
    definition = {"role": "exposure", "key": key}
    if coded is not None:
        definition["absence_coded_negative"] = coded
    (context.workspace / "results/result_tables.json").write_text(json.dumps({
        "question": "Synthetic study", "database": "miiv", "cohort_flow": [],
        "definitions": [definition], "estimates": [],
    }), encoding="utf-8")
    (context.workspace / "manuscript/manuscript.md").write_text(
        f"## Methods\n\n{methods}\n\n## Discussion\n\n{discussion}", encoding="utf-8",
    )
    tool = next(spec for spec in validators.TOOLS if spec.name == _DEFINITIONS)
    result = tool.run(tool.params.model_validate({}), context)
    assert result.status == "ok"
    return [item["code"] for item in result.data["findings"] if item["code"] != "unregistered_definition"]


@pytest.mark.parametrize(
    "key, semantics, coded, label, expected",
    [
        ("rrt", _POSITIVE, True, "Renal Replacement Therapy", []),
        ("rrt", _POSITIVE, True, "肾脏替代治疗", []),
        ("rrt", _POSITIVE, True, "boolean", [_MISSING_DISCLOSURE]),
        ("vaso_ind", _UNKNOWN, None, "Vasopressor Indicator", [_UNKNOWN_NEGATIVE]),
        ("vaso_ind", _UNKNOWN, None, "boolean", []),
    ],
)
def test_methods_match_aliases_without_matching_units(
    context, key, semantics, coded, label, expected
):
    methods = f"Stays without a recorded {label} event in the window were classified as negative."
    assert _advice(context, semantics, coded, methods, key=key) == expected


def test_undisclosed_positive_only_coding_requires_methods(context):
    assert _advice(context, _POSITIVE, True, discussion=_DISCLOSURES[0]) == [_MISSING_DISCLOSURE]


def test_unknown_absence_cannot_be_coded_negative(context):
    assert _advice(context, _UNKNOWN, True) == [_UNKNOWN_NEGATIVE]
    assert _advice(context, _UNKNOWN, True, _DISCLOSURES[0]) == [_UNKNOWN_NEGATIVE]


@pytest.mark.parametrize("disclosure", _DISCLOSURES, ids=("en1", "en2", "en3", "zh1", "zh2"))
def test_methods_paraphrase_is_accepted(context, disclosure):
    assert _advice(context, _POSITIVE, True, disclosure) == []


def test_typed_coding_wins_and_methods_can_supply_missing_coding(context):
    assert _advice(context, _UNKNOWN, False, _DISCLOSURES[0]) == []
    assert _advice(context, _UNKNOWN, None, _DISCLOSURES[0]) == [_UNKNOWN_NEGATIVE]


@pytest.mark.parametrize("key", (
    "delirium_positive",
    *tools_data.FIXED_HORIZON_MORTALITY_ENDPOINTS,
    *(f"{key}_assumption_based" for key in tools_data.FIXED_HORIZON_MORTALITY_ENDPOINTS),
))
def test_assessment_and_horizon_columns_preserve_unknowns(context, key):
    assert tools_data._column_absence(key, "miiv", context.workspace, None) == _UNKNOWN
