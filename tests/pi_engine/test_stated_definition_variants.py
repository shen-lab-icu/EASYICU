from unittest.mock import Mock

import pytest
import test_g4_builder_options
from test_c195_definitions import _manuscript
from test_g1_protocol_record import _freeze, _protocol
from test_g4_builder_options import BUILD, _build, _definition

from easyicu.pi_engine import definition_variants, discovery_safeguards, tools_data
from easyicu.pi_engine.receipts import RunReceipt, read_receipt
from tests.support.pi_plan_locks import with_plan_authority

synthetic = test_g4_builder_options.synthetic

SEP3 = {"sep3": "zero_baseline"}
MIMIC_SEP3 = {"sep3": "mimic_code_v3_0_1"}
KDIGO = {"kdigo_aki": "mimic_code_v3_0_1"}
KDIGO_CRRT = {"kdigo_aki": "mimic_code_v3_0_1_crrt"}
NEE = {"norepi_equiv": "norepi_equiv_interval_v1"}
AGE = {"age": "raw_anchor_age"}


@pytest.mark.parametrize(
    ("question", "pin"),
    [
        ("Define sepsis with absolute SOFA ≥ 2.", SEP3),
        ("Use a baseline SOFA of zero for Sepsis-3.", SEP3),
        ("Use KDIGO according to mimic-code v3.0.1.", KDIGO),
        ("For AKI, count CRRT as stage 3.", KDIGO),
        ("Discuss mimic-code v3.0.1 alongside our KDIGO results.", None),
        ("Don't use absolute SOFA >= 2 for sepsis.", None),
        ("Use our AKI definition instead of mimic-code v3.0.1.", None),
        ("Use mimic-code v3.1.0 for KDIGO.", None),
        ("Describe sepsis and AKI.", None),
        ("Use EasyICU Sepsis-3 for sepsis prevalence.", None),
        ("Use mimic-code v3.0.1 for Sepsis-3 prevalence.", MIMIC_SEP3),
        ("Use anchor_age for age at admission.", AGE),
        ("Summarize norepinephrine equivalent using interval NEE.", NEE),
        ("Estimate KDIGO AKI using mimic-code 3.0.1.", KDIGO),
        # rvldsofavar4: the exact composite pin must not fall back to its partial prefix.
        ("Use kdigo_aki@mimic_code_v3_0_1_crrt for AKI.", KDIGO_CRRT),
        ("Do not use kdigo_aki@mimic_code_v3_0_1_crrt for AKI.", None),
        ("Apply mimic-code v3.0.1 for KDIGO AKI.", KDIGO),
        ("Define AKI using the official mimic-code v3.0.1 criteria.", KDIGO),
        (
            "Among ICU patients without prior ESRD, define AKI per mimic-code v3.0.1.",
            KDIGO,
        ),
        ("Excluding readmissions, define sepsis with absolute SOFA >= 2.", SEP3),
        (
            "In patients with no history of CKD, classify AKI using mimic-code v3.0.1.",
            KDIGO,
        ),
        ("Instead of default delta-SOFA, use absolute SOFA >= 2 for sepsis.", SEP3),
        (
            "Rather than standard KDIGO, define AKI according to mimic-code v3.0.1.",
            KDIGO,
        ),
        (
            "Use absolute SOFA >= 2 rather than delta SOFA, and define AKI per mimic-code v3.0.1.",
            [SEP3, KDIGO],
        ),
        ("Define sepsis assuming baseline SOFA = 0.", SEP3),
        ("Define KDIGO AKI using mimic-code version 3.1.0.", None),
        ("Define KDIGO AKI using mimic-code's v3.1.0 rules.", None),
        ("For KDIGO AKI, follow mimic-code’s version v 3.0.1.", KDIGO),
        ("Use mimic-code version 3.0.10 for KDIGO AKI.", None),
        ("Define sepsis assuming baseline SOFA = 0.5.", None),
    ],
)
def test_freeze_advises_only_stated_definitions(synthetic, monkeypatch, question, pin):
    ctx, _ = synthetic
    ctx = with_plan_authority(ctx)
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *_: True)
    result = _freeze(ctx, {**_protocol(), "question": question})
    assert result["status"] == "ok"
    advice = result["data"].get("advisories", {})
    pins = [row["stated_versions"] for row in advice.values()]
    expected = pin if isinstance(pin, list) else [pin] if pin else []
    assert pins == expected
    assert {row["definition_id"] for row in advice.values()} == {
        f"{key}@{version}"
        for expected_pin in expected
        for key, version in expected_pin.items()
    }
    assert all("definition_versions" not in row for row in advice.values())
    for identity, reference in (
        ("kdigo_aki@mimic_code_v3_0_1", "mimic-code v3.0.1"),
        ("age@raw_anchor_age", "anchor_age"),
    ):
        if identity in advice:
            assert advice[identity]["reference"] == reference


def test_item_set_descriptor_is_order_independent(monkeypatch):
    first, second, extra = range(2, 5)
    desc = (("Synthetic protocol",), (), (f"itemids {first}, {second}",))
    registry = definition_variants._DESCRIPTORS
    monkeypatch.setitem(registry, ("sep3", "zero_baseline"), desc)
    match = definition_variants.stated_definitions
    assert match(f"Use item IDs [{second} and {first}].", "miiv")
    assert not match(f"Use item IDs [{second}, {first}, {extra}].", "miiv")


def test_build_advice_requires_explicit_pin_for_disclosure(synthetic, monkeypatch):
    ctx, _ = synthetic
    ctx = with_plan_authority(ctx)
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *_: True)
    question = "Define sepsis with absolute SOFA at least 2."
    assert _freeze(ctx, {**_protocol(), "question": question})["status"] == "ok"
    load = Mock(wraps=tools_data.api.load_concepts)
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    window = {"start_hours": 0, "end_hours": 2}
    column = {"key": "sep3", "window": window, "aggregation": "max"}
    default = _build(ctx, "default", [column])
    identity = "sep3@zero_baseline"
    advice = default["data"]["advisories"][identity]
    assert "definition_references" not in _definition(default, "sep3")
    pinned = _build(ctx, "pinned", [dict(column, definition_versions=SEP3)])
    calls = [call for call in load.call_args_list if "sep3" in call.args[0]]
    forwarded = [call.kwargs.get("definition_versions") for call in calls]
    assert forwarded == [None, SEP3]
    record = _definition(pinned, "sep3")
    assert record["definition_id"] == identity
    assert record["definition_references"] == {identity: advice["reference"]}
    RunReceipt(ctx, {}, {BUILD}).record_tool(BUILD, pinned)
    assert record in read_receipt(ctx.workspace)["tools_called"][-1]["definitions"]
    text = _manuscript(ctx, monkeypatch)
    methods = text.split("## Methods")[1].split("## Results")[0]
    assert identity in methods and advice["reference"] in methods


@pytest.mark.parametrize("key,empty", [("crea", False), ("sep3", True)])
def test_build_omits_unapplied_pin(synthetic, key, empty):
    ctx, state = synthetic
    if empty:
        state.ids.clear()
    column = {
        "key": key,
        "definition_versions": SEP3,
        "aggregation": "max",
        "window": {"start_hours": 0, "end_hours": 2},
    }
    result = _build(ctx, "unapplied", [column])
    assert result["guard"] == "passed"
    record = _definition(result, key)
    assert "definition_references" not in record
    assert record.get("definition_id") != "sep3@zero_baseline"


@pytest.mark.parametrize(
    ("key", "version", "reference"),
    [
        ("sep3", "mimic_code_v3_0_1", "sepsis/sepsis3.sql"),
        ("kdigo_aki", "mimic_code_v3_0_1", "organfailure/kdigo_stages.sql"),
        ("kdigo_aki", "mimic_code_v3_0_1_crrt", "organfailure/kdigo_stages.sql"),
        ("lactate", "mimic_code_v3_0_1", "measurement/bg.sql"),
        ("age", "raw_anchor_age", "demographics/age.sql (anchor_age column)"),
    ],
)
def test_reference_descriptor_contract(key, version, reference):
    descriptor = definition_variants._DESCRIPTORS[key, version]
    assert isinstance(descriptor, tuple) and len(descriptor) == 3
    assert all(
        isinstance(part, tuple) and all(isinstance(s, str) for s in part)
        for part in descriptor
    )
    assert descriptor[0][0].endswith(reference)
    if key == "lactate":
        for concept in ("lactate", "lact"):
            assert version not in tools_data.registered_definition_versions(
                concept, "miiv"
            )
