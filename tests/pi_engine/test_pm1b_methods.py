"""Synthetic-only tests for the pi-engine method adapters."""

from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.contracts import EngineConfig, Estimate, ResultTable, ToolContext
import support_g7_fixtures

frame = support_g7_fixtures.frame


@pytest.fixture
def methods():
    return import_module("easyicu.pi_engine.tools_methods")


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "tables").mkdir()
    return ToolContext("session", "run", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")




DESCRIBE = {"group_by": "arm", "group_levels": [0, 1], "variables": [{"column": "score"}]}
KM = {"group_by": "arm", "group_levels": [0, 1], "duration": "follow",
      "event": "flag", "evaluation_times": [10, 20]}
COX = {"duration": "follow", "event": "flag", "covariates": ["score", "adjustment"]}
LOGISTIC = {"outcome": "flag", "covariates": ["score", "adjustment"]}
LINEAR = {"outcome": "response", "covariates": ["score", "adjustment"]}
LANDMARK = {
    "group_by": "arm", "group_levels": [0, 1], "event_time": "follow", "event": "flag",
    "observation_duration": "observed", "landmark_hours": 4, "evaluation_times": [10, 20],
}
PROPENSITY = {"treatment": "arm", "covariates": ["score", "adjustment"],
              "outcome": "flag", "effect": "risk_difference"}
TRAJECTORY = {"features": ["marker_early", "marker_late"], "clusters": 2}


def _record_trajectory_windows(ctx, table_path):
    definitions = [
        {"key": feature, "window": {"basis": "hours_from_icu_admission", "start_hours": start, "end_hours": start + 24}}
        for feature, start in (("marker_early", 0), ("marker_late", 24))
    ]
    receipts = ctx.workspace / "receipts"
    receipts.mkdir(exist_ok=True)
    journal = {"tables": {}, "analyses": [], "builder_definitions": [{"path": table_path, "definitions": definitions}]}
    (receipts / "analysis_calls.json").write_text(json.dumps(journal), encoding="utf-8")


def _run(methods, ctx, frame, method, model, *, table_path="tables/synthetic.parquet"):
    if method == "trajectory":
        _record_trajectory_windows(ctx, "tables/synthetic.parquet")
    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    tool = next(item for item in methods.TOOLS if item.name == f"pe_methods_{method}")
    assert tool.group == "methods" and tool.mutating
    params = tool.params.model_validate({"table_path": str(table_path), "model": model})
    return tool.run(params, ctx)


def _tables(result):
    return {row["id"]: ResultTable.model_validate(row) for row in result.data["tables"]}


@pytest.mark.parametrize(("method", "model", "measure"), [
    ("describe", DESCRIBE, None), ("km", KM, "survival_probability"),
    ("cox", COX, "HR"), ("logistic", LOGISTIC, "OR"), ("linear", LINEAR, "coefficient"),
    ("landmark", LANDMARK, "survival_probability"),
    ("iptw", PROPENSITY, "risk_difference"), ("psm", PROPENSITY, "risk_difference"),
    ("trajectory", TRAJECTORY, "mean"),
])
def test_methods_smoke(methods, ctx, frame, method, model, measure):
    result = _run(methods, ctx, frame, method, model)
    assert result.status == "ok"
    assert result.files
    for relative in result.files:
        assert Path(relative).parent == Path("figures")
        assert (ctx.workspace / relative).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    groups = _tables(result)["analysis_groups"]
    assert all(isinstance(row[1], int) and row[1] % 10 == 0 for row in groups.rows)
    estimates = [Estimate.model_validate(row) for row in result.data["estimates"]]
    if measure:
        supported = [row for row in estimates if row.supported]
        assert supported and all(row.measure == measure for row in supported)
        assert all(row.n and row.n % 10 == 0 for row in supported)
        assert all(row.events is None or row.events % 10 == 0 for row in supported)
        if method != "trajectory":
            assert all(row.ci_low <= row.estimate <= row.ci_high for row in supported)
    json.dumps(result.model_dump(), allow_nan=False)


def test_landmark_enforces_recorded_exposure_cutoff(ctx, frame, monkeypatch):
    from easyicu.pi_engine import tools_data
    from easyicu.pi_engine.receipts import dispatch_recorded
    from easyicu.table import ICUTable

    ctx = replace(ctx, source={"database": "miiv", "path": str(ctx.workspace)})
    stays = frame.index.to_list()
    endpoints = [{"key": key} for key in ("flag", "follow", "observed")]
    definition = SimpleNamespace(sub_concepts=(), depends_on=())
    monkeypatch.setattr(tools_data, "registered_definition", lambda _: definition)
    demo = SimpleNamespace(database="miiv")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))

    def load(key, **_kwargs):
        values = frame[[key]].rename_axis("stay_id").reset_index()
        if key == "arm":
            timed = pd.concat([values.assign(hour=3.0), values.assign(hour=8.0)])
            return {key: ICUTable(timed, ["stay_id"], index_column="hour")}
        return {key: values}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    for name, start, end in [("early", 0, 4), ("late", 7, 9)]:
        clip = {"end": "none"}
        window = dict(start_hours=start, end_hours=end, clip=clip)
        exposure = dict(key="arm", aggregation="first", window=window)
        build = dict(name=name, concepts=[exposure, *endpoints])
        built = dispatch_recorded("pe_data_build_table", build, ctx)
        assert (built["status"], built["guard"]) == ("ok", "passed")

    tool = "pe_methods_landmark"
    args = {"table_path": "tables//late.parquet", "model": LANDMARK}
    late = dispatch(tool, args, ctx)
    assert (late["status"], late["guard"]) == ("error", "passed")
    assert late["error_code"] == "method_risk_set_mismatch"
    assert "known by the landmark" in late["summary"]
    assert not late["data"] and not late["files"]
    assert not (ctx.workspace / "figures").exists()

    args["table_path"] = "tables/early.parquet"
    early = dispatch_recorded(tool, args, ctx)
    assert (early["status"], early["guard"]) == ("ok", "passed")
    assert early["files"]

    receipt = ctx.workspace / "receipts" / "analysis_calls.json"
    receipt.write_text("{", encoding="utf-8")
    invalid = dispatch(tool, args, ctx)
    assert (invalid["status"], invalid["guard"]) == ("error", "passed")
    assert invalid["error_code"] == "method_failed" and not invalid["files"]


def test_describe_individual_cells_are_suppressed(methods, ctx, frame):
    frame.loc[frame.index[frame["arm"].eq(1)][7:], "score"] = np.nan
    frame["category"] = np.where(frame.index % 4 < 2, "common", "alternate")
    frame.loc[frame.index[:3], "category"] = "rare"
    model = {**DESCRIBE, "variables": [
        {"column": "score"}, {"column": "category", "summary": "count_percent",
                              "levels": ["common", "alternate", "rare"]},
    ]}
    result = _run(methods, ctx, frame, "describe", model)
    table = _tables(result)["table_one"]
    rows = [dict(zip(table.columns, row)) for row in table.rows]
    sparse = next(row for row in rows if row["group"] == "group_2" and row["variable"] == "score")
    assert sparse["n"] == "<10" and sparse["mean"] is None and sparse["median"] is None
    categories = [row for row in rows if row["variable"] == "category"]
    assert all(row["percentage"] is None for row in categories)
    assert all(row["count"] == ("<10" if row["category"] == "level_3" else None) for row in categories)
    assert all(row["group"] != "Overall" for row in rows)


def test_km_hides_unsupported_horizons_and_logrank(methods, ctx, frame):
    control = frame.index[frame["arm"].eq(0)]
    frame.loc[control, "follow"] = frame.loc[control, "follow"].clip(lower=3)
    frame.loc[control[:4], ["follow", "flag"]] = [2, 1]
    frame.loc[control[-1], ["follow", "flag"]] = [35, 0]
    frame.loc[frame["arm"].eq(1), "flag"] = 0
    frame.loc[frame.index[frame["arm"].eq(1)][:3], "flag"] = 1
    model = {**KM, "evaluation_times": [2, 10, 20, 34.9]}
    result = _run(methods, ctx, frame, "km", model)
    assert result.status == "ok"
    for row in result.data["estimates"]:
        if row["label"] in {"group_1 at 2", "group_1 at 34.9"} or row["label"].startswith("group_2"):
            assert not row["supported"] and row["estimate"] is None
    groups = _tables(result)["analysis_groups"]
    assert groups.rows[1][0] == "group_2" and groups.rows[1][2] == "<10"
    assert not result.data["logrank"]["supported"]
    assert "p_value" not in result.data["logrank"]


def test_clustered_cox_uses_patient_covariance(methods, ctx, frame):
    model = {**COX, "patient_cluster": "person_key"}
    standard = _run(methods, ctx, frame, "cox", COX)
    clustered = _run(methods, ctx, frame, "cox", model)
    assert standard.status == clustered.status == "ok"
    std, robust = standard.data["estimates"][0], clustered.data["estimates"][0]
    assert std["estimate"] == pytest.approx(robust["estimate"])
    assert std["ci_low"] != pytest.approx(robust["ci_low"])
    assert clustered.data["ph_method"] == "patient_cluster_sandwich_residual_trend"
    assert "person_key" not in json.dumps(clustered.model_dump())


def test_clustered_cox_withholds_few_distinct_patients(methods, ctx, frame):
    frame["person_key"] %= 7
    result = _run(methods, ctx, frame, "cox", {**COX, "patient_cluster": "person_key"})
    assert result.status == "error" and result.summary == "The analysis has insufficient support for disclosure."
    assert not result.data and not result.files


def test_stratified_cox_fits_declared_strata(methods, ctx, frame):
    from lifelines import CoxPHFitter

    result = _run(methods, ctx, frame, "cox", {**COX, "strata": ["arm"], "patient_cluster": "person_key"})
    expected = CoxPHFitter().fit(
        frame[["follow", "flag", "score", "adjustment", "arm", "person_key"]],
        duration_col="follow", event_col="flag", strata=["arm"], cluster_col="person_key", robust=True,
    )
    assert result.status == "ok"
    assert result.data["ph_method"] == "scaled_schoenfeld_stratified"
    assert result.data["estimates"][0]["estimate"] == pytest.approx(expected.hazard_ratios_["score"])
    assert len(_tables(result)["analysis_groups"].rows) == 2


def test_small_binary_outcome_withholds_regression(methods, ctx, frame):
    frame["flag"] = 0
    frame.loc[frame.index[:7], "flag"] = 1
    result = _run(methods, ctx, frame, "logistic", LOGISTIC)
    assert result.status == "error" and result.summary == "The analysis has insufficient support for disclosure."
    assert not result.data and not result.files


def test_model_failure_has_no_estimate_or_artifact(methods, ctx, frame, monkeypatch):
    fit_estimator = methods.fit_estimator
    monkeypatch.setattr(methods, "fit_estimator", lambda **args: replace(fit_estimator(**args), converged=False))
    result = _run(methods, ctx, frame, "logistic", LOGISTIC)
    assert result.status == "error" and result.summary.startswith("The model did not converge")
    assert not result.data and not result.files


@pytest.mark.parametrize("table_path", ["tables/escape.parquet", "tables/../outside.parquet"])
def test_path_escape_refused(methods, ctx, frame, table_path):
    outside = ctx.workspace / "outside.parquet"
    frame.to_parquet(outside, index=False)
    (ctx.workspace / "tables/escape.parquet").symlink_to(outside)
    result = _run(methods, ctx, frame, "linear", LINEAR, table_path=table_path)
    assert result.status == "error" and result.summary.startswith(("The workspace Parquet", "Select a workspace"))
    assert not result.data and not result.files


def test_identifier_column_refused_as_model_term(methods, ctx, frame):
    result = _run(methods, ctx, frame, "linear", {**LINEAR, "covariates": ["person_key"]})
    assert result.status == "error" and result.summary == "Model roles must use distinct non-identifier columns."
    assert not result.data and not result.files


def test_small_matched_cohort_withholds_effect_and_balance(methods, ctx, frame, monkeypatch):
    monkeypatch.setattr(methods, "match_nearest_neighbor", lambda *args: SimpleNamespace(
        pairs=list(zip(range(1, 14, 2), range(0, 14, 2))), n_pairs=7,
    ))
    result = _run(methods, ctx, frame, "psm", {**PROPENSITY, "outcome": "response",
                                             "effect": "mean_difference"})
    assert result.status == "error" and result.summary == "The analysis has insufficient support for disclosure."
    assert not result.data and not result.files


def test_propensity_balance_withholds_sparse_binary_cells(methods, ctx, frame):
    frame["binary_feature"] = frame["arm"]
    treated = frame.index[frame["arm"].eq(1)]
    frame.loc[treated[:4], "binary_feature"] = 0
    result = _run(methods, ctx, frame, "iptw", {
        **PROPENSITY, "covariates": ["score", "adjustment", "binary_feature"],
    })
    assert result.status == "ok"
    row = next(row for row in _tables(result)["balance"].rows if row[0] == "binary_feature")
    assert row[1:] == [None, None]


def test_small_trajectory_cluster_withholds_profile(methods, ctx, frame):
    frame.loc[frame.index[7:], ["marker_early", "marker_late"]] = np.nan
    frame.loc[frame.index[7:], "marker_early"] = np.linspace(-0.4, 0.4, len(frame) - 7)
    frame.loc[frame.index[7:], "marker_late"] = np.linspace(0.4, -0.4, len(frame) - 7)
    frame.loc[frame.index[:7], ["marker_early", "marker_late"]] += 20
    result = _run(methods, ctx, frame, "trajectory", TRAJECTORY)
    assert result.status == "ok"
    groups = _tables(result)["analysis_groups"]
    hidden = next(row[0] for row in groups.rows if row[1] == "<10")
    assert all(not row["supported"] and row["estimate"] is None
               for row in result.data["estimates"] if row["label"].startswith(hidden + " "))


def test_library_failure_reports_its_class_and_a_masked_cause(methods, ctx, frame, monkeypatch):
    def fail(**args):
        raise RuntimeError("synthetic private detail 4242")

    monkeypatch.setattr(methods, "fit_estimator", fail)
    result = _run(methods, ctx, frame, "logistic", LOGISTIC)
    assert result.status == "error" and result.error_code == "method_failed"
    assert result.data == {"error_class": "RuntimeError", "cause": "RuntimeError"}
    assert "4242" not in result.model_dump_json()


@pytest.mark.parametrize(("method", "model"), [
    ("describe", DESCRIBE), ("km", KM), ("cox", COX), ("logistic", LOGISTIC), ("linear", LINEAR),
    ("landmark", LANDMARK), ("iptw", PROPENSITY), ("psm", PROPENSITY), ("trajectory", TRAJECTORY),
])
def test_method_results_reach_the_agent_through_guarded_dispatch(ctx, frame, method, model):
    from easyicu.pi_engine.registry import dispatch

    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    _record_trajectory_windows(ctx, "tables/synthetic.parquet")
    result = dispatch(f"pe_methods_{method}", {"table_path": "tables/synthetic.parquet", "model": model}, ctx)
    assert result["status"] == "ok" and result["guard"] != "blocked", result.get("error_code")
    assert result["data"]["estimates"] or result["data"]["tables"]
    for item in result["data"]["estimates"]:
        assert item["id"].startswith(item["model_id"] + "_")


def test_schema_failures_name_fixed_reasons_without_inputs(methods, ctx, frame, monkeypatch):
    from pydantic import BaseModel, Field

    class Inner(BaseModel):
        levels: list[str] = Field(min_length=1)

    def fail(**_args):
        Inner.model_validate({"levels": []})

    monkeypatch.setattr(methods, "fit_estimator", fail)
    result = _run(methods, ctx, frame, "logistic", LOGISTIC)
    assert result.data["error_class"] == "ValidationError"
    assert result.data["invalid_fields"] == ["too_short"]


@pytest.mark.parametrize(("fit", "phrase"), [
    ({"n": 1, "separation_detected": False, "converged": True}, "complete cases"),
    ({"separation_detected": True, "converged": True}, "perfectly separates"),
    ({"separation_detected": False, "converged": False}, "did not converge"),
])
def test_unusable_fits_name_what_to_change(methods, fit, phrase):
    from types import SimpleNamespace

    with pytest.raises(methods._MethodError, match=phrase):
        methods._check_fit(SimpleNamespace(**({"n": 100} | fit)), 100)


@pytest.mark.parametrize("encoding", ["bool", "zero_one"])
@pytest.mark.parametrize("declared", [[0, 1], [False, True], ["False", "True"], ["0", "1"], ["false", "true"]])
def test_binary_levels_follow_the_column_encoding(methods, ctx, frame, encoding, declared):
    frame["arm"] = frame["arm"].astype(bool) if encoding == "bool" else frame["arm"]
    frame["flag"] = frame["flag"].astype(bool) if encoding == "bool" else frame["flag"]
    model = {"group_by": "arm", "group_levels": declared,
             "variables": [{"column": "flag", "summary": "count_percent", "levels": declared}]}
    result = _run(methods, ctx, frame, "describe", model)
    assert result.status == "ok", (result.summary, result.data)
    rows = _tables(result)["table_one"].rows
    assert {row[3] for row in rows} == {"level_1", "level_2"}
    km = _run(methods, ctx, frame, "km", {**KM, "group_levels": declared})
    assert km.status == "ok", (km.summary, km.data)


def test_binary_count_percent_without_levels_uses_the_binary_domain(methods, ctx, frame):
    frame["flag"] = frame["flag"].astype(bool)
    model = {**DESCRIBE, "variables": [{"column": "flag", "summary": "count_percent"}]}
    result = _run(methods, ctx, frame, "describe", model)
    assert result.status == "ok", (result.summary, result.data)
    assert {row[3] for row in _tables(result)["table_one"].rows} == {"level_1", "level_2"}


def test_level_refusals_name_the_column_and_what_to_declare(methods, ctx, frame):
    frame["category"] = np.where(frame.index % 2, "common", "alternate")
    missing = _run(methods, ctx, frame, "describe",
                   {**DESCRIBE, "variables": [{"column": "category", "summary": "count_percent"}]})
    assert missing.error_code == "method_failed" and missing.data == {"column": "category"}
    assert "closed categories" in missing.summary
    partial = _run(methods, ctx, frame, "describe",
                   {**DESCRIBE, "variables": [{"column": "category", "summary": "count_percent",
                                               "levels": ["common"]}]})
    assert partial.data == {"column": "category"} and "outside its declared levels" in partial.summary
    wrong = _run(methods, ctx, frame, "describe", {**DESCRIBE, "group_levels": ["no", "yes"]})
    assert wrong.data == {"column": "arm", "accepted_levels": ["false", "true"]}
    for result in (missing, partial, wrong):
        assert not any(character.isdigit() for character in result.summary)


def test_repeated_role_names_the_column(methods, ctx, frame):
    result = _run(methods, ctx, frame, "iptw", {**PROPENSITY, "covariates": ["flag", "score"]})
    assert result.error_code == "method_failed" and result.data == {"repeated_columns": ["flag"]}
    identifier = _run(methods, ctx, frame, "logistic", {**LOGISTIC, "covariates": ["person_key"]})
    assert identifier.summary == "Model roles must use distinct non-identifier columns."


def test_table_one_contract_failures_carry_a_masked_cause(methods, ctx, frame, monkeypatch):
    def fail(*_args, **_kwargs):
        raise methods.TableOneContractError("Table 1 input columns are missing: stay 30001234")

    monkeypatch.setattr(methods, "build_grouped_table_one", fail)
    result = _run(methods, ctx, frame, "describe", DESCRIBE)
    assert result.summary == "Table one rejected the declaration; see cause."
    assert result.data == {"cause": "TableOneContractError"}


def test_missing_group_is_declared_not_silent(methods, ctx, frame):
    frame["arm"] = frame["arm"].astype("float").mask(frame.index % 7 == 0)
    refused = _run(methods, ctx, frame, "describe", DESCRIBE)
    assert refused.error_code == "method_failed" and refused.data == {"column": "arm"}
    assert "exclude_and_report" in refused.summary
    described = _run(methods, ctx, frame, "describe", {**DESCRIBE, "missing_group": "exclude_and_report"})
    assert described.status == "ok", (described.summary, described.data)
    excluded = _tables(described)["excluded_rows"]
    assert excluded.rows == [["missing_group", 50]]
    known = sum(row[1] for row in _tables(described)["analysis_groups"].rows)
    assert known in (310, 320)


def test_method_summaries_survive_the_guard(methods):
    # The guard replaces any summary with a digit by a generic failure; method summaries must stay digit-free.
    import re
    source = Path(methods.__file__).read_text()
    summaries = re.findall(r'_MethodError\(\s*"([^"]*)"', source)
    assert summaries and not [text for text in summaries if re.search(r"\d", text)]


@pytest.mark.parametrize(
    "groups,kind,test,expected",
    [
        (2, "dense", "welch_t_or_anova", "welch_t"),
        (3, "dense", "welch_t_or_anova", "welch_anova"),
        (2, "dense", "mann_whitney_or_kruskal", "mann_whitney_u"),
        (3, "dense", "mann_whitney_or_kruskal", "kruskal_wallis"),
        (2, "category", "chi_square_with_fisher_exact_for_sparse_2x2", "chi_square"),
        (2, "sparse", "chi_square_with_fisher_exact_for_sparse_2x2", "not_reported_small_cell"),
        (2, "constant", "welch_t_or_anova", "not_testable_no_variation"),
        (2, "constant", "mann_whitney_or_kruskal", "not_testable_no_variation"),
        (2, "empty", "welch_t_or_anova", "not_reported_small_cell"),
        (2, "singleton", "welch_t_or_anova", "not_reported_small_cell"),
        (2, "missing_one", "welch_t_or_anova", "welch_t"),
        (2, "small_group", "welch_t_or_anova", "not_reported_small_cell"),
        (2, "distinct_constants", "welch_t_or_anova", "not_testable_no_variation"),
        (2, "fisher", "chi_square_with_fisher_exact_for_sparse_2x2", "fisher_exact"),
        (2, "without_opt_in", "welch_t_or_anova", "error"),
    ],
)
def test_grouped_table_one_inference(ctx, groups, kind, test, expected, monkeypatch):
    arm = np.repeat(np.arange(groups), 40)
    rank = np.tile(np.arange(40), groups)
    data = pd.DataFrame({"arm": arm, "score": rank + arm})
    variable = {"column": "score", "test": test}
    if kind in {"category", "sparse"}:
        data["score"] = np.where(rank < (1 if kind == "sparse" else 15 + arm * 5), "low", "high")
        variable.update(summary="count_percent", levels=["low", "high"])
    if kind == "missing_one":
        data.loc[(data.arm == 1) & (rank == 39), "score"] = np.nan
    if kind == "singleton":
        data.loc[(data.arm == 1) & (rank > 0), "score"] = np.nan
    if kind == "small_group":
        data = data.iloc[:45]
    if kind == "distinct_constants":
        data["score"] = arm + 1.0
    if kind == "fisher":
        data = pd.DataFrame({"arm": [0] * 1000 + [1] * 20, "score": ["low"] * 10 + ["high"] * 990 + ["low"] * 10 + ["high"] * 10})
        variable.update(summary="count_percent", levels=["low", "high"])
    if kind == "empty":
        data.loc[data.arm == 1, "score"] = np.nan
    if kind == "constant":
        data["score"] = 1
    model = dict(DESCRIBE, group_levels=list(range(groups)), p_values_required=True, variables=[variable])
    if kind == "sparse":
        from scipy import stats
        fisher = stats.fisher_exact
        calls = []
        def tracked(*args, **kwargs):
            calls.append(True)
            return fisher(*args, **kwargs)
        monkeypatch.setattr(stats, "fisher_exact", tracked)
    path = "tables/describe.parquet"
    data.to_parquet(ctx.workspace / path, index=False)
    model["p_values_required"] = kind != "without_opt_in"
    payload = dispatch("pe_methods_describe", {"table_path": path, "model": model}, ctx)
    assert payload["status"] == ("error" if expected == "error" else "ok")
    if expected == "error":
        return
    result = SimpleNamespace(data=payload["data"])
    if kind in {"small_group", "sparse", "singleton"}:
        assert payload["guard"] == "redacted"
        assert any("<10" in row[:-2] for table in _tables(result).values() for row in table.rows)
    if kind == "sparse":
        assert calls == [True]
    table = _tables(result)["table_one"]
    assert {row[-1] for row in table.rows} == {expected}
    assert all(row[-2] is None if expected.startswith("not_") else 0 <= row[-2] <= 1 for row in table.rows)
    if kind == "missing_one":
        assert payload["guard"] == "passed"
        assert all(row[table.columns.index("missing_n")] is None for row in table.rows)
    if groups > 2:
        assert all(row[table.columns.index("smd")] is None for row in table.rows)


@pytest.mark.parametrize(
    "policy,groups,valid",
    [("fail", [0, 1], False), ("exclude_and_report", [0, 1], True),
     ("exclude_and_report", [0, 1, 2], False), ("exclude_and_report", [0, 2], False)],
)
def test_grouped_table_one_group_policy(methods, ctx, policy, groups, valid):
    data = pd.DataFrame({"arm": [0] * 20 + [1] * 20 + [None], "score": np.arange(41)})
    model = dict(DESCRIBE, group_levels=groups, missing_group=policy, p_values_required=True,
                 variables=[{"column": "score", "test": "welch_t_or_anova"}])
    result = _run(methods, ctx, data, "describe", model)
    assert (result.status == "ok") is valid


@pytest.mark.parametrize(
    "features",
    [["marker_early"], ["marker_early", "marker_early"]],
    ids=["single_feature", "duplicated_single_feature"],
)
def test_trajectory_refuses_single_feature_and_survives_guard(ctx, frame, features):
    from easyicu.pi_engine.registry import dispatch

    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    result = dispatch(
        "pe_methods_trajectory",
        {"table_path": "tables/synthetic.parquet", "model": {"features": features, "clusters": 2}},
        ctx,
    )
    assert result["status"] == "error"
    assert result["error_code"] == "method_trajectory_single_timepoint"
    assert result["guard"] == "passed"
    assert result["data"] == {"reason": "fewer_than_two_features"}
    assert not result["files"]
    assert "at least two" in result["summary"] and "substitution" in result["summary"]


def test_trajectory_refuses_single_time_window_from_builder_definitions(ctx, frame):
    from easyicu.pi_engine.registry import dispatch

    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    (ctx.workspace / "receipts").mkdir(exist_ok=True)
    (ctx.workspace / "receipts/analysis_calls.json").write_text(
        json.dumps(
            {
                "tables": {},
                "analyses": [],
                "builder_definitions": [
                    {
                        "path": "tables/synthetic.parquet",
                        "definitions": [
                            {"key": "population", "window": "stay-level"},
                            {
                                "key": "marker_early",
                                "window": {"start_hours": 0.0, "end_hours": 24.0, "basis": "hours_from_icu_admission"},
                            },
                            {
                                "key": "marker_late",
                                "window": {"start_hours": 0.0, "end_hours": 24.0, "basis": "hours_from_icu_admission"},
                            },
                            {"key": "score", "window": "stay-level"},
                            {
                                "key": "response",
                                "window": {"start_hours": 24.0, "end_hours": 48.0, "basis": "hours_from_icu_admission"},
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    for bad_features in (["marker_early", "marker_late"], ["marker_early", "score"]):
        refused = dispatch(
            "pe_methods_trajectory",
            {"table_path": "tables/synthetic.parquet", "model": {"features": bad_features, "clusters": 2}},
            ctx,
        )
        assert refused["status"] == "error"
        assert refused["error_code"] == "method_trajectory_single_timepoint"
        assert refused["guard"] == "passed"
        assert refused["data"] == {"reason": "single_time_window"}
        assert not refused["files"]

    ok = dispatch(
        "pe_methods_trajectory",
        {"table_path": "tables/synthetic.parquet", "model": {"features": ["marker_early", "response"], "clusters": 2}},
        ctx,
    )
    assert ok["status"] == "ok" and ok["guard"] == "passed"


@pytest.mark.parametrize("overlap", [0, 5], ids=["disjoint_stays", "below_min_cell"])
def test_trajectory_refuses_insufficient_longitudinal_stays(ctx, frame, overlap):
    from easyicu.pi_engine.registry import dispatch

    sparse = frame.copy()
    half = len(sparse) // 2
    sparse.loc[sparse.index[overlap:half], "marker_late"] = np.nan
    sparse.loc[sparse.index[half:], "marker_early"] = np.nan
    sparse.to_parquet(ctx.workspace / "tables/sparse.parquet", index=False)
    _record_trajectory_windows(ctx, "tables/sparse.parquet")

    result = dispatch(
        "pe_methods_trajectory",
        {"table_path": "tables/sparse.parquet", "model": {"features": ["marker_early", "marker_late"], "clusters": 2}},
        ctx,
    )
    assert result["status"] == "error"
    assert result["error_code"] == "method_trajectory_single_timepoint"
    assert result["guard"] == "passed"
    assert result["data"] == {"reason": "insufficient_longitudinal_stays"}
    assert not result["files"]
