"""Exercise a synthetic trial through the native builder, guard and freeze."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import guard, receipts, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.research_agent.acquisition.first_icu_stay import derive_first_icu_stay
from test_s732_rvx1_defaults import _tbl
from tests.support.pi_plan_locks import with_plan_authority


BASELINE = {"start_hours": 0, "end_hours": 6}
GRACE = {"start_hours": 0, "end_hours": 30}
ONSET = {"key": "vaso_ind_onset_time", "window": GRACE, "aggregation": "first"}
OTHER_ONSET = ONSET | {"key": "other_vaso_onset_time"}
AGE = {"key": "age"}
OUTCOMES = ["mort_28d", "followup_days_28d", "death", "death_time", "los_icu"]
POPULATION = {
    "index_stay": "first",
    "criteria": [
        {
            "key": "rrt",
            "action": "include",
            "window": BASELINE,
            "missing_policy": "complete_case",
        }
    ],
}


@pytest.fixture
def synthetic_trial(tmp_path, monkeypatch):
    ctx = with_plan_authority(ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv_demo", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    ))
    ids = range(120)
    state = {
        "basis": tools_data.RELATIVE_HOURS,
        "status": "boolean",
        "empty": False,
        "clock": 48.0,
        "partial_rrt": False,
    }
    data = pd.DataFrame(
        {
            "stay_id": ids,
            "subject_id": [i % 60 for i in ids],
            "intime": [
                pd.Timestamp("2020-01-01") + pd.Timedelta(days=i // 60) for i in ids
            ],
        }
    )

    class SyntheticFilter:
        def __init__(self, **kwargs):
            pass

        def filter(self, **kwargs):
            return [] if state["empty"] else list(ids)

        def last_selection_steps(self):
            return ()

    def first_stay(**kwargs):
        coord = derive_first_icu_stay(
            data,
            stay_column="stay_id",
            patient_column="subject_id",
            order_column="intime",
            identity_table_name="icustays",
        )
        return coord, {}

    def load(key, **kwargs):
        selected = kwargs["patient_ids"]["stay_id"]
        if key in {"vaso_ind", "other_vaso"}:
            inside = selected[::2]
            edge = selected[1::2]
            rows = {
                "stay_id": inside * 3 + edge * 2,
                "t": [12] * len(inside)
                + [8] * len(inside)
                + [1] * len(inside)
                + [30] * len(edge)
                + [-1] * len(edge),
                key: [1] * (2 * len(inside))
                + [0] * len(inside)
                + [1] * (2 * len(edge)),
            }
            return {key: _tbl(rows, key, "t")}
        if key == "rrt" and state["partial_rrt"]:
            third = len(selected) // 3
            rows = {
                "stay_id": selected[: 2 * third],
                "t": 2,
                key: [1.0] * third + [0.0] * third,
            }
            return {key: _tbl(rows, key, "t")}
        if key in {"rrt", "vent_ind"}:
            return {key: _tbl({"stay_id": selected, "t": 2, key: 1.0}, key, "t")}
        if key == "death":
            flags = pd.Series([i % 3 == 0 for i in selected], dtype="boolean")
            frame = pd.DataFrame({"stay_id": selected, key: flags})
            frame["t"] = pd.Series(state["clock"], index=frame.index).where(flags.eq(1))
            return {
                key: SimpleNamespace(
                    data=frame, index_column="t", time_basis=state["basis"]
                )
            }
        values = {
            "age": 50,
            "los_icu": 4,
            "followup_days_28d": 28,
            "mort_28d": pd.Series(
                [i % 3 == 0 for i in selected], dtype=state["status"]
            ),
        }
        if key == "mort_28d" and state["status"] == "int64":
            values[key] = values[key] * 2
        return {key: pd.DataFrame({"stay_id": selected, key: values[key]})}

    def landmark_flags(database, source, *, patient_ids):
        selected = patient_ids["stay_id"]
        return pd.DataFrame(
            {
                "stay_id": selected,
                "icu_death": False,
                "icu_death_time_hours": float("nan"),
            }
        )

    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(tools_data, "PatientFilter", SyntheticFilter)
    monkeypatch.setattr(tools_data, "derive_raw_source_first_icu_stay", first_stay)
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    monkeypatch.setattr(tools_data.icu_mortality, "load_icu_death", landmark_flags)
    return ctx, state


def build(ctx, **overrides):
    args = dict(
        name="trial",
        concepts=[ONSET, OTHER_ONSET, AGE],
        outcomes=OUTCOMES,
        landmark_hours=6,
        population=POPULATION,
    )
    return receipts.dispatch_recorded("pe_data_build_table", args | overrides, ctx)


def protocol():
    trial = {
        "treatment": {
            "concepts": ["vaso_ind", "other_vaso"],
            "treatment_class": "vasoactive",
        },
        "strategies": {"initiate_label": "Initiate", "defer_label": "Defer"},
        "time_zero": {"hours_after_icu_admission": 6},
        "grace_period": {"hours": 24},
        "outcome": {"endpoint": "mort_28d"},
        "indication": {"criterion_ids": ["c1"]},
    }
    for part in trial.values():
        part.update(quote="Synthetic design choice", source="design_choice")
    trial["confounders"] = [
        {
            "name": "age",
            "source": "design_choice",
            "clinical_rationale": "Age informs treatment and risk.",
        }
    ]
    return dict(
        idea_id="trial",
        discovery_db="mimiciv",
        kind="descriptive",
        population=deepcopy(POPULATION),
        outcome={"key": "mort_28d"},
        covariates=[ONSET, OTHER_ONSET, AGE],
        target_trial=trial,
        method={
            "tool": "pe_methods_describe",
            "arguments": {
                "table_path": "tables/trial.parquet",
                "model": {
                    "variables": [{"column": key} for key in ["mort_28d", "age"]],
                    "group_by": "mort_28d",
                    "group_levels": [False, True],
                },
            },
        },
    )


def freeze(ctx, spec=None):
    return receipts.dispatch_recorded("pe_spec_freeze", spec or protocol(), ctx)


@pytest.mark.parametrize("dtype", ["float64", "boolean"])
def test_builder_to_freeze(synthetic_trial, dtype):
    ctx, state = synthetic_trial
    state["status"] = dtype
    result = build(ctx)
    assert result["status"] == "ok", result
    assert result["guard"] == "passed"
    assert result["data"]["columns"]["death"]["is_binary"] is True
    frozen = freeze(ctx)
    assert frozen["status"] == "ok", frozen
    assert frozen["guard"] == "passed"
    validated = receipts.dispatch_recorded(
        "pe_validators_target_trial", {"from_records": True}, ctx
    )
    assert validated["status"] == "ok" and validated["data"]["findings"] == []
    assert validated["guard"] == "passed"


def test_onset_window_is_half_open_and_baseline_stays_bounded(synthetic_trial):
    ctx, _ = synthetic_trial
    baseline = {"key": "vaso_ind", "window": GRACE, "aggregation": "max"}
    assert build(ctx, concepts=[baseline, ONSET])["error_code"] == "pe_landmark_window"
    assert build(ctx)["status"] == "ok"
    onset = pd.read_parquet(
        ctx.workspace / "tables/trial.parquet", columns=[ONSET["key"]]
    ).iloc[:, 0]
    assert onset.notna().sum() == 30
    assert onset.dropna().eq(8).all()
    baseline = baseline | {"window": BASELINE, "absence": "as_recorded"}
    assert build(ctx, concepts=[baseline, ONSET])["status"] == "ok"


@pytest.mark.parametrize(
    "bad",
    [
        "wrong_table",
        "wrong_db",
        "wrong_time",
        "wrong_window",
        "repeated",
        "missing_pair",
        "missing_clock",
        "no_criterion",
        "replaced",
        "empty",
        "non_binary",
        "corrupt",
    ],
)
def test_unbound_spec_leaves_no_freeze(synthetic_trial, bad):
    ctx, state = synthetic_trial
    spec, opts = protocol(), {}
    if bad == "wrong_table":
        spec["method"]["arguments"]["table_path"] = "tables/other.parquet"
    elif bad == "wrong_db":
        spec["discovery_db"] = "eicu"
    elif bad == "wrong_time":
        spec["target_trial"]["time_zero"]["hours_after_icu_admission"] = 8
    elif bad == "wrong_window":
        spec["covariates"] = [ONSET | {"window": BASELINE}, AGE]
    elif bad == "repeated":
        opts["population"] = spec["population"] = POPULATION | {"index_stay": "all"}
    elif bad == "missing_pair":
        opts["outcomes"] = [key for key in OUTCOMES if key != "followup_days_28d"]
    elif bad == "missing_clock":
        opts["outcomes"] = [key for key in OUTCOMES if key != "death_time"]
    elif bad == "no_criterion":
        opts["population"] = spec["population"] = {"index_stay": "first"}
    elif bad == "empty":
        state["empty"] = True
    elif bad == "non_binary":
        state["status"] = "int64"
    result = build(ctx, **opts)
    assert result["status"] == "ok", result
    if bad == "corrupt":
        (ctx.workspace / "receipts/analysis_calls.json").write_text("{")
    if bad == "replaced":
        artifact = ctx.workspace / "tables/trial.parquet"
        artifact.touch()
    assert freeze(ctx, spec)["error_code"] == "pe_invalid_arguments"
    assert not (ctx.workspace / "results/specs/trial.json").exists()


@pytest.mark.parametrize("clock", ["wrong_basis", "datetime"])
def test_rejects_unverified_all_cause_clock(synthetic_trial, clock):
    ctx, state = synthetic_trial
    if clock == "wrong_basis":
        state["basis"] = "absolute"
    else:
        state["clock"] = pd.Timestamp("2020-02-01")
    result = build(ctx)
    assert result["error_code"] == "pe_column_unavailable"
    assert not (ctx.workspace / "tables/trial.parquet").exists()


@pytest.mark.parametrize(
    ("clock", "accepted"),
    [(5.0, False), (6.0, False), (6.5, True), (672.0, True), (673.0, False)],
)
def test_fixed_horizon_status_agrees_with_admission_clock(synthetic_trial, clock, accepted):
    ctx, state = synthetic_trial
    state["clock"] = clock
    built = build(ctx)
    assert built["status"] == "ok" and built["guard"] == "passed"
    assert built["data"]["columns"]["mort_28d"]["clock_consistent"] is accepted
    assert (freeze(ctx)["status"] == "ok") is accepted
    assert (ctx.workspace / "results/specs/trial.json").exists() is accepted


@pytest.mark.parametrize("clock, accepted", [("death_time", True), ("mort_28d", False)])
def test_freeze_clone_censor_binds_hourly_clock_by_role(synthetic_trial, clock, accepted):
    ctx, _ = synthetic_trial
    spec = protocol()
    spec["exposure"] = ONSET
    spec["covariates"] = [OTHER_ONSET, AGE, {"key": "los_icu"}]
    spec["method"] = {
        "tool": "pe_methods_tte",
        "arguments": {
            "table_path": "tables/trial.parquet",
            "model": {
                "strategy": "clone_censor",
                "stay_id": "stay_id",
                "onset_hours": "vaso_ind_onset_time",
                "death_hours": clock,
                "icu_exit_hours": "los_icu",
                "endpoint_observed": "mort_28d",
                "covariates": ["age"],
                "time_zero_hours": 6,
                "grace_period_hours": 24,
                "horizon_hours": 672,
                "onset_window_hours": [0, 30],
            },
        },
    }
    assert build(ctx)["guard"] == "passed"
    frozen = freeze(ctx, spec)
    assert (frozen["status"] == "ok") is accepted
    assert (ctx.workspace / "results/specs/trial.json").exists() is accepted


@pytest.mark.parametrize(
    "clock",
    ["2020-01-01", 1600000000, {"dtype": "float64", "unscoped_value": 48}],
)
def test_clock_metadata_does_not_admit_private_values(synthetic_trial, clock):
    ctx, _ = synthetic_trial
    payload = {"status": "ok", "data": {"columns": {"death_time": clock}}}
    assert guard.guard_output(payload, ctx)[1] == "blocked"


@pytest.mark.parametrize("binary", [48.5, 1, None, "true"])
def test_native_clock_descriptor_requires_boolean_flag(synthetic_trial, binary):
    ctx, _ = synthetic_trial
    result = build(ctx)
    assert result["guard"] == "passed"
    result["data"]["columns"]["death_time"]["is_binary"] = binary
    assert guard.guard_output(result, ctx)[1] == "blocked"


def test_clock_descriptor_requires_native_projection(synthetic_trial):
    ctx, _ = synthetic_trial
    descriptor = {"dtype": "float64", "non_missing": 20}
    payload = {"status": "ok", "data": {"columns": {"death_time": descriptor}}}
    assert guard.guard_output(payload, ctx)[1] == "blocked"


def test_freeze_keeps_eligibility_and_analysis_windows_separate(synthetic_trial):
    from easyicu.pi_engine.discovery_safeguards import latest_protocol
    from easyicu.pi_engine.target_trial_binding import recorded_inputs

    ctx, _ = synthetic_trial
    spec = protocol()
    spec["covariates"].append(
        {"key": "rrt", "window": {"start_hours": 0, "end_hours": 3}, "aggregation": "max"}
    )
    assert build(ctx, concepts=spec["covariates"])["guard"] == "passed"
    assert freeze(ctx, spec)["status"] == "ok"
    context, criteria, eligibility = recorded_inputs(latest_protocol(ctx), ctx)
    rrt = next(v for v in context["variables"] if v["name"] == "rrt")
    assert rrt["analysis_window"] == "icu_admission[0,3]h"
    assert eligibility["variables"][0]["analysis_window"] == "icu_admission[0,6]h"
    assert criteria[0]["window"] == BASELINE


@pytest.mark.parametrize(
    ("action", "missing_policy", "projected", "remaining"),
    [
        ("include", "treat_as_not_met", "exclude", 20),
        ("exclude", "treat_as_not_met", "retain", 40),
        ("include", "complete_case", "exclude", 20),
        ("exclude", "complete_case", "exclude", 20),
        ("include", "exclude", "exclude", 20),
        ("exclude", "exclude", "exclude", 20),
    ],
)
def test_recorded_trial_projects_applied_missing_policy(
    synthetic_trial, action, missing_policy, projected, remaining
):
    from easyicu.pi_engine.discovery_safeguards import latest_protocol
    from easyicu.pi_engine.target_trial_binding import recorded_inputs

    ctx, state = synthetic_trial
    state["partial_rrt"] = True
    spec = protocol()
    criteria = spec["population"]["criteria"]
    criteria[0].update(action=action, missing_policy=missing_policy)
    if action == "exclude":
        criteria.insert(0, POPULATION["criteria"][0] | {"key": "vent_ind"})
    built = build(ctx, population=spec["population"])
    assert (built["status"], built["guard"]) == ("ok", "passed")
    assert built["data"]["cohort_flow"][f"criterion_{len(criteria)}"]["n"] == remaining
    frozen = freeze(ctx, spec)
    assert (frozen["status"], frozen["guard"]) == ("ok", "passed")
    _, applied, _ = recorded_inputs(latest_protocol(ctx), ctx)
    assert applied[-1]["missing_policy"] == projected


def test_interrupted_freeze_rechecks_the_trial_table(synthetic_trial, monkeypatch):
    ctx, _ = synthetic_trial
    assert build(ctx)["status"] == "ok"

    def fail_index(directory, name, payload, **kwargs):
        if name == "index.json":
            raise OSError("synthetic interruption")
        return replace_bytes(directory, name, payload, **kwargs)

    from easyicu.pi_engine.discovery_safeguards import AnchoredDirectory

    replace_bytes = AnchoredDirectory.replace_bytes
    with monkeypatch.context() as patch:
        patch.setattr(AnchoredDirectory, "replace_bytes", fail_index)
        assert freeze(ctx)["status"] == "error"
    events = ctx.workspace / "receipts/discovery.jsonl"
    before = events.read_bytes()
    rebuilt = build(ctx, outcomes=[key for key in OUTCOMES if key != "death_time"])
    assert rebuilt["error_code"] == "plan_lock_mismatch"
    table = ctx.workspace / protocol()["method"]["arguments"]["table_path"]
    pd.read_parquet(table).drop(columns="death_time").to_parquet(table, index=False)
    assert freeze(ctx)["error_code"] == "pe_invalid_arguments"
    assert events.read_bytes() == before
    assert not (ctx.private_dir / "plan_locks/index.json").exists()
