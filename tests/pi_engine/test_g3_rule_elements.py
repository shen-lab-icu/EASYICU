import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.concept.schema import ConceptDefinition
from easyicu.pi_engine import builder_definitions, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.table import ICUTable

SLOTS = {
    "validity_filter",
    "source_precedence",
    "window",
    "tie_break",
    "weighting",
    "censoring",
    "missingness",
    "code_list",
}


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    stays = [f"fixture-{a}{b}" for a in "abcd" for b in "abcdefghij"]
    definition = ConceptDefinition(
        "synthetic_lab",
        {},
        category="chemistry",
        minimum=0.0,
        maximum=5.0,
        definition_version="2",
    )
    monkeypatch.setattr(
        tools_data,
        "_profile",
        lambda _: SimpleNamespace(
            schema_database="miiv", concept=lambda _: SimpleNamespace(defined=True)
        ),
    )
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    monkeypatch.setattr(
        tools_data, "_screen_dialysis", lambda *args: (stays, {"status": "disabled"})
    )
    monkeypatch.setattr(
        tools_data,
        "registered_definition",
        lambda key: definition if key == definition.name else None,
    )
    monkeypatch.setattr(
        builder_definitions,
        "registered_definition",
        lambda key: definition if key == definition.name else None,
    )
    monkeypatch.setitem(
        tools_data.CONCEPT_GROUPS_INTERNAL,
        "sepsis3_sofa1",
        [*tools_data.CONCEPT_GROUPS_INTERNAL["sepsis3_sofa1"], "synthetic_sepsis"],
    )

    def load(key, **kwargs):
        frame = pd.DataFrame({"stay_id": stays, key: 1.0})
        if key == "synthetic_static":
            return {key: ICUTable(frame, id_columns=["stay_id"], value_column=key)}
        frame["fixture_time"] = 1.0
        if key == "synthetic_lab":
            frame.attrs["linkage"] = "fixture linkage"
            frame.attrs["filter_bounds"] = {"minimum": 0.0, "maximum": 4.0}
        return {
            key: ICUTable(
                frame,
                id_columns=["stay_id"],
                index_column="fixture_time",
                value_column=key,
                time_basis=tools_data.RELATIVE_HOURS,
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    return ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


def column(key, **extra):
    return {
        "key": key,
        "window": {"start_hours": 0, "end_hours": 2},
        "aggregation": "max",
        **extra,
    }


def build(ctx, *columns):
    result = dispatch(
        "pe_data_build_table", {"name": "fixture", "concepts": list(columns)}, ctx
    )
    assert result["status"] == "ok"
    assert result["guard"] in {"passed", "redacted"}
    data = result["data"]
    json.dumps(data, allow_nan=False)
    return {"path": data["path"], "definitions": data["definitions"]}


def test_windowed_lab_records_all_slots_and_origins(synthetic):
    population, record = build(synthetic, column("synthetic_lab"))["definitions"]
    rules = record["rule_elements"]
    assert "rule_elements" not in population
    assert set(rules) == SLOTS
    assert {slot: rule["origin"] for slot, rule in rules.items()} == {
        slot: "engine_default"
        if slot in {"weighting", "missingness", "censoring"}
        else "producer"
        for slot in SLOTS
    }
    assert rules["validity_filter"]["value"] == {"minimum": 0.0, "maximum": 4.0}
    assert rules["source_precedence"]["value"] == "fixture linkage"
    assert rules["window"]["value"]["end_hours"] == 2
    assert rules["censoring"]["value"] == record["window"]["clip"]
    assert rules["censoring"]["value"]["end"] == "icu_discharge_or_death"
    assert "not clipped at ICU discharge" in rules["censoring"]["disclosure"]
    assert rules["code_list"]["value"]["definition_id"] == "synthetic_lab@2"


@pytest.mark.parametrize(
    ("key", "slot", "phrase"),
    [
        ("aki_synthetic_signal", "weighting", "unique"),
        ("synthetic_sepsis", "source_precedence", "antibiotics"),
    ],
)
def test_family_defaults(synthetic, key, slot, phrase):
    record = build(synthetic, column(key))["definitions"][-1]
    rule = record["rule_elements"][slot]
    assert rule["origin"] == "engine_default"
    assert phrase in rule["value"]


def test_declared_tie_break_is_labelled_until_executed(synthetic):
    declare = {"tie_break": "Prefer the maximum"}
    built = build(
        synthetic,
        {"key": "synthetic_static", "declare": declare},
        column("synthetic_lab", declare=declare),
    )
    _, static, timed = built["definitions"]
    pending = static["rule_elements"]["tie_break"]
    applied = timed["rule_elements"]["tie_break"]
    assert (pending["value"], pending["origin"], pending["applied"]) == (
        declare["tie_break"],
        "declared",
        False,
    )
    assert (applied["value"], applied["origin"], applied["applied"]) == (
        declare["tie_break"],
        "declared",
        True,
    )
    rendered = builder_definitions.render_definitions([built])
    assert rendered.count("declared, not applied by the builder") == 1
    assert "Prefer the maximum [declared" in rendered


@pytest.mark.parametrize(
    ("declare", "error_type", "field"),
    [
        ({"made_up_slot": "fixture"}, "literal_error", "made_up_slot"),
        ({"tie_break": "stay_id=fixture-marker"}, "value_error", "tie_break"),
        ({"tie_break": "x" * 301}, "string_too_long", "tie_break"),
    ],
)
def test_invalid_declaration_has_typed_error(synthetic, declare, error_type, field):
    with pytest.raises(ValidationError) as failure:
        tools_data.ConceptColumn.model_validate(
            {"key": "synthetic_static", "declare": declare}
        )
    error = failure.value.errors(include_input=False, include_context=False)[0]
    assert error["type"] == error_type
    assert error["loc"][:2] == ("declare", field)
    result = dispatch(
        "pe_data_build_table",
        {
            "name": "fixture",
            "concepts": [{"key": "synthetic_static", "declare": declare}],
        },
        synthetic,
    )
    assert result["error_code"] == "pe_invalid_arguments"


def test_render_appends_one_slot_row_per_concept(synthetic):
    built = build(synthetic, column("synthetic_lab"), column("aki_synthetic_signal"))
    legacy = {
        **built,
        "definitions": [
            {key: value for key, value in record.items() if key != "rule_elements"}
            for record in built["definitions"]
        ],
    }
    methods = builder_definitions.render_definitions([built])
    rows = methods.splitlines()
    slot_rows = [row for row in rows if "validity_filter:" in row]
    assert len(slot_rows) == 2
    assert all(all(f"{slot}:" in row for slot in SLOTS) for row in slot_rows)
    assert [
        row for row in rows if row not in slot_rows
    ] == builder_definitions.render_definitions([legacy]).splitlines()
