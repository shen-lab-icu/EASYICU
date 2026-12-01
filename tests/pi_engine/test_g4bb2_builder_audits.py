import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import guard, receipts, tools_data, tools_results
from easyicu.pi_engine.contracts import EngineConfig
from test_g4bb1_population_context import synthetic as _synthetic
from test_s732_rvx1_defaults import _tbl


synthetic = _synthetic
NATIVE_LOAD = tools_data._load_column


def attach_context(ctx, build, variables, n=None):
    path = ctx.workspace / build["path"]
    path.parent.mkdir(exist_ok=True)
    path.touch()
    stat = path.stat()
    build["population_context"] = dict(
        schema_version=1,
        generation=f"10/{stat.st_ino:x}-{stat.st_mtime_ns:x}",
        database="miiv",
        population={"index_stay": "all", "bounds": {}, "criteria": []},
        time_zero={
            "anchor": "icu_admission",
            "time_zero_hours": 0.0,
            "binding_policy": "candidate",
        },
        dialysis={"status": "disabled", "used": []},
        cohort_size={"rounded_n": n, "suppressed": n is None},
        variables=variables,
        definitions={},
    )


def call(ctx, tool, **args):
    result = receipts.dispatch_recorded(f"pe_{tool}", args, ctx)
    assert result["status"] == "ok", (
        result.get("error_code"),
        result.get("guard"),
        result.get("data", {}).get("error_class"),
        result.get("data", {}).get("cause"),
    )
    return result["data"]


@pytest.fixture
def build_events(synthetic, monkeypatch):  # noqa: F811
    def build(
        *,
        before=False,
        bound=False,
        missing=False,
        absent=False,
        zero=True,
        native_hour=None,
        repeat=None,
    ):
        landmark = None if native_hour == 0 else 6
        if bound:
            monkeypatch.setattr(
                "easyicu.pi_engine.discovery_safeguards.latest_protocol",
                lambda ctx, path=None: protocol,
            )

        def load(column, database, source, id_col, selected, **kwargs):
            key = column.key
            if key == "rrt" and native_hour is not None:
                native = NATIVE_LOAD(
                    column, database, source, id_col, selected, **kwargs
                )
                event_hours = native[0].attrs["pi_definition"]["event_hours"]
                assert event_hours.empty == (native_hour == 6)
                return native
            values = pd.DataFrame(
                {id_col: selected, key: 0.0 if key == "crea" else not absent}
            )
            if key == "rrt":
                event_hour = 3.0 if before else 6.0
                times = pd.Series(event_hour, index=selected)
                if missing:
                    times.iloc[:10] = float("nan")
                values.attrs["pi_definition"] = {
                    "event_hours": times,
                }
            return values, None

        if native_hour is not None:
            rows = {"stay_id": range(60), "t": native_hour, "rrt": 1}
            monkeypatch.setattr(
                tools_data.api,
                "load_concepts",
                lambda *a, **kw: {"rrt": _tbl(rows, "rrt", "t")},
            )
        monkeypatch.setattr(tools_data, "_load_column", load)
        monkeypatch.setattr(
            tools_data,
            "_column_absence",
            lambda key, *a: "positive_only_event" if key == "rrt" else None,
        )
        kwargs = dict(
            name="events",
            concepts=[
                {
                    "key": "rrt",
                    "absence": "as_recorded",
                    "window": {"start_hours": 0, "end_hours": 6},
                    "aggregation": "max",
                },
                {"key": "crea" if zero else "map"},
            ],
            landmark_hours=landmark,
        )
        protocol = SimpleNamespace(
            population=tools_data.Population(),
            target_trial=SimpleNamespace(
                time_zero=SimpleNamespace(hours_after_icu_admission=landmark or 0),
                treatment=SimpleNamespace(concepts=("rrt",)),
            ),
            method=SimpleNamespace(arguments={"table_path": "tables/events.parquet"}),
        )
        if repeat is not None:
            selected = next(
                item for item in kwargs["concepts"] if item["key"] == repeat
            )
            selected["window"] = {"start_hours": 0, "end_hours": landmark / 2}
            selected["aggregation"] = "max"
            kwargs["concepts"].append(
                {
                    **selected,
                    "window": {"start_hours": landmark / 2, "end_hours": landmark},
                }
            )
        return call(synthetic, "data_build_table", **kwargs)

    return build


@pytest.mark.parametrize(
    "bound,before,missing,anchor",
    [
        (False, False, False, "icu_landmark"),
        (True, False, False, "first_eligible_event"),
        (True, True, False, "icu_landmark"),
        (True, False, True, "icu_landmark"),
    ],
)
def test_binding_requires_frozen_protocol_and_complete_first_event(
    synthetic,
    build_events,
    bound,
    before,
    missing,
    anchor,  # noqa: F811
):  # noqa: F811
    data = build_events(before=before, bound=bound, missing=missing)
    assert data["population_context"]["time_zero"]["anchor"] == anchor


def test_pre_origin_and_registered_zeros_are_read_from_native_receipt(
    synthetic,
    build_events,  # noqa: F811
):  # noqa: F811
    build_events(before=True)
    findings = call(synthetic, "validators_event_semantics", from_records=True)[
        "findings"
    ]
    assert ("event_time_before_origin", "error") in {
        (item["code"], item["severity"]) for item in findings
    }
    findings = call(synthetic, "validators_physiologic_zeros", from_records=True)[
        "findings"
    ]
    assert {item["code"] for item in findings} == {"registered_physiologic_exact_zero"}
    (synthetic.workspace / "tables/events.parquet").unlink()
    assert (
        call(synthetic, "validators_physiologic_zeros", from_records=True)["findings"][
            0
        ]["code"]
        == "validator_input_missing"
    )


def test_results_flow_refreshes_and_owns_typed_order(synthetic, build_events):  # noqa: F811
    old = [{"step": "manual", "n": 20}]
    call(
        synthetic,
        "results_record",
        cohort_flow=old,
        question="Synthetic trial",
        database="miiv_demo",
    )
    build_events()
    call(synthetic, "results_record", cohort_flow=old, mode="append")
    flow = tools_results._read_results(synthetic).cohort_flow
    assert [step.step for step in flow] == [
        step.step for step in tools_results._builder_flow(synthetic)
    ]
    assert all(step.step != "manual" for step in flow)


def test_absent_event_with_time_is_a_contradiction(synthetic, build_events):
    build_events(before=True, absent=True)
    findings = call(synthetic, "validators_event_semantics", from_records=True)[
        "findings"
    ]
    assert [(item["code"], item["severity"]) for item in findings] == [
        ("event_absent_with_time", "error")
    ]


@pytest.mark.parametrize("audit", [None, [], ""])
def test_recorded_event_semantics_rejects_nonobject_audit(synthetic, build_events, audit):
    build_events()
    journal = receipts.read_analysis(synthetic)
    journal["builder_definitions"][-1]["observation_semantics_audit"] = audit
    (synthetic.workspace / "receipts/analysis_calls.json").write_text(json.dumps(journal))
    findings = call(synthetic, "validators_event_semantics", from_records=True)["findings"]
    assert [(item["code"], item["severity"]) for item in findings] == [
        ("validator_input_missing", "warning")
    ]


def test_audited_empty_and_missing_timing_are_nonblocking(synthetic, build_events):
    build_events(missing=True, zero=False)
    assert (
        call(synthetic, "validators_physiologic_zeros", from_records=True)["findings"]
        == []
    )

    assert (
        call(synthetic, "validators_event_semantics", from_records=True)["findings"]
        == []
    )


@pytest.mark.parametrize(
    "time,anchor",
    [(6.0, "icu_landmark"), (3.0, "icu_landmark"), (0.0, "first_eligible_event")],
)
def test_event_clock_uses_native_window(build_events, time, anchor):
    data = build_events(bound=True, native_hour=time)
    assert data["population_context"]["time_zero"]["anchor"] == anchor
    assert data["population_context"]["variables"]["rrt"]["description"]
    audit = data["observation_semantics_audit"]["rrt"]
    assert audit["partition"]["eligible_event_n"] == ("<10" if time == 6 else 60)
    assert audit["findings"] == (["event_time_before_origin"] if time == 3 else [])


@pytest.mark.parametrize("minimum", [10, 50])
def test_exact_zero_counts_are_self_guarded(synthetic, minimum):
    expected = {"crea": 10 if minimum == 10 else "<50", "map": f"<{minimum}"}
    ctx = replace(synthetic, config=EngineConfig(engine="pi", min_cell=minimum))
    data = {"registered_exact_zero_counts": {"crea": 10, "map": 3}}
    projected, _ = guard.guard_output({"status": "ok", "data": data}, ctx)
    assert projected["data"]["registered_exact_zero_counts"] == expected


def test_guard_blocks_unscoped_ordinal_levels(synthetic):
    encoded = [ord(c) - 32 for c in "subject_id=12345678,dod=2026-01-01"]
    for levels in ([0, 1, 1, 0, 2, 5, 12] * 50, encoded):
        payload = {"status": "ok", "data": {"ordinal_levels": levels}}
        projected, decision = guard.guard_output(payload, synthetic)
        assert (decision, projected.get("error_code")) == ("blocked", "privacy_blocked")


def test_guard_preserves_only_declared_builder_ordinal_levels(synthetic):
    data = call(synthetic, "data_build_table", name="scores", concepts=[{"key": "gcs"}])
    variables = data["population_context"]["variables"]
    assert variables["gcs"]["ordinal_levels"] == list(range(3, 16))
    payload = {"status": "ok", "data": data}
    for levels in ([], [3, 3], [4, 3], [3, 4], list(range(26)), [3.0], [True], None):
        variables["gcs"]["ordinal_levels"] = levels
        projected, decision = guard.guard_output(payload, synthetic)
        assert (decision, projected["error_code"]) == ("blocked", "privacy_blocked")


@pytest.mark.parametrize(
    "key,label,definition",
    [
        ("sep3", "Sepsis-3", "SOFA delta >= 2 within 48 hours of suspected infection"),
        ("lact", "Hyperlactatemia", "concentration above 4 mmol/L"),
    ],
)
def test_recorded_method_definitions_use_all_applied_disclosures(
    synthetic, monkeypatch, key, label, definition
):
    if key == "lact":
        original = tools_data.definition_record

        def record_lactate_cutoff(*args, **kwargs):
            record = original(*args, **kwargs)
            if record["key"] == "lact":
                record["rule_elements"]["code_list"] = dict(
                    value="lact>4",
                    origin="declared",
                    applied=True,
                    disclosure="Lactate threshold concentration above 4 mmol/L.",
                )
            return record

        monkeypatch.setattr(tools_data, "definition_record", record_lactate_cutoff)
    window = {"start_hours": 0, "end_hours": 24}
    data = call(
        synthetic,
        "data_build_table",
        name="definitions",
        outcomes=["los_icu"],
        concepts=[{"key": key, "window": window, "aggregation": "max"}],
    )
    rules = data["definitions"][1]["rule_elements"].values()
    expected = " ".join(
        r["disclosure"] for r in rules if r["applied"] and r["disclosure"]
    )
    variables = receipts.read_population_context(synthetic, data["path"])["variables"]
    assert variables[key]["description"] == expected
    manuscript = synthetic.workspace / "manuscript" / "manuscript.md"
    manuscript.parent.mkdir()
    text = f"## Methods\n\n{label} ({key}) was defined as {definition}.\n"
    manuscript.write_text(text)
    protocol = SimpleNamespace(
        population=tools_data.Population(),
        exposure=SimpleNamespace(key=key),
        outcome=SimpleNamespace(key="los_icu"),
        question="Synthetic study",
        method=SimpleNamespace(arguments={"table_path": data["path"]}),
    )
    target = "easyicu.pi_engine.discovery_safeguards.latest_protocol"
    monkeypatch.setattr(target, lambda *a, **kw: protocol)
    result = call(synthetic, "validators_method_definitions", from_records=True)
    assert [item["code"] for item in result["findings"]] == [
        "recorded_definition_mismatch"
    ]


@pytest.mark.parametrize(
    ("key", "field"),
    [("rrt", "observation_semantics_audit"), ("crea", "registered_exact_zero_counts")],
)
def test_repeated_windows_keep_each_audit_slot(build_events, key, field):
    result = build_events(repeat=key)
    assert len(result[field]) == 2


@pytest.mark.parametrize(
    ("hours", "outcome", "extra"),
    [(0.5, "mort_28d", None), (73, "mort_28d", "rrt"), (73, "los_icu", "kdigo_aki")],
)
def test_outside_context_window_suppresses_definition_disclosure(
    synthetic, monkeypatch, hours, outcome, extra
):
    fallback = tools_data._load_column

    def load(column, database, source, id_col, selected, **kwargs):
        if column.key not in {"rrt", "kdigo_aki"}:
            return fallback(column, database, source, id_col, selected)
        values = pd.DataFrame({id_col: selected, column.key: [1] * len(selected)})
        if column.key == "rrt":
            values.attrs["event_hours"] = pd.Series(2.0, index=selected)
        else:
            values.attrs["observed"] = pd.DataFrame(
                {"creatinine": True, "urine": False, "rrt": False}, index=selected
            )
        return values, None

    monkeypatch.setattr(tools_data, "_load_column", load)
    concepts = [{"key": "age"}]
    if extra:
        column = {
            "key": extra,
            "window": {"start_hours": 0, "end_hours": 24},
            "aggregation": "max",
        }
        if extra == "kdigo_aki":
            column["missing_components"] = "available_criteria"
        concepts.append(column)

    data = call(
        synthetic,
        "data_build_table",
        name="outside_context",
        landmark_hours=hours,
        concepts=concepts,
        outcomes=[outcome],
    )
    assert "population_context" not in data
    receipt = receipts.read_builder_definitions(synthetic)[0]
    assert (
        not {
            "population_context",
            "observation_semantics_audit",
            "registered_exact_zero_counts",
        }
        & receipt.keys()
    )
    for definitions in (data["definitions"], receipt["definitions"]):
        assert definitions
        assert all(not {"source_support", "timing"} & row.keys() for row in definitions)
