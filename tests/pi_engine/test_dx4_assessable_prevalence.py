import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import beta

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.tools_data import ABSENCE_SEMANTICS_METADATA
from easyicu.pi_engine.tools_methods import DescribeSpec, TableParams
from easyicu.research_agent.methods.ordered_trends import wilson_interval


@pytest.fixture
def study(tmp_path):
    (tmp_path / "tables").mkdir()
    config = EngineConfig(engine="pi", disabled_tool_groups=("safeguards",))
    label, source = "synthetic", {"database": "synthetic"}
    ctx = ToolContext(label, label, tmp_path, source, config, tmp_path / "guard.jsonl")

    def run(
        method="linear",
        mode="assessable_negative",
        n_pos=25,
        n_neg=35,
        n_na=15,
        groups=None,
        **model,
    ):
        arms = [1] * n_pos + [0] * n_neg + [None] * n_na
        frame = pd.DataFrame({"expo": arms})
        frame["outcome"] = frame.index % 3 == 0
        frame["score"] = frame.index % 7
        frame["arm"] = ["A"] * (n_pos + n_neg - 1) + ["B"] + [None] * n_na
        if groups is not None:
            frame["arm"] = groups
        sem = {"expo": "positive_only_event", "expo\x00": mode}
        if mode == "untagged":
            sem.clear()
        elif mode is None:
            del sem["expo\x00"]
        table = pa.Table.from_pandas(frame, preserve_index=False)
        rel = "tables/synthetic.parquet"
        meta = dict(table.schema.metadata)
        meta[ABSENCE_SEMANTICS_METADATA] = json.dumps(sem).encode()
        pq.write_table(table.replace_schema_metadata(meta), tmp_path / rel)
        defaults = {
            "outcome": "outcome" if method == "logistic" else "score",
            "covariates": ["expo"],
        }
        if method == "describe":
            defaults = {"strategy": "prevalence", "variables": [{"column": "expo"}]}
        return dispatch_recorded(
            f"pe_methods_{method}", {"table_path": rel, "model": defaults | model}, ctx
        )

    return run, ctx


def test_assessable_logistic_discloses_and_preserves_defaults(study):
    run, ctx = study
    res = run("logistic", missing_exposure="assessable_complete_case")
    assert res["status"] == "ok"
    subset = res["data"]["assessable_subset"]
    assert subset == {
        "policy": "assessable_complete_case",
        "columns": ["expo"],
        "total_n": 80,
        "excluded_unassessable_n": 20,
        "assessable_n": 60,
        "unassessable_by_column": {"expo": 20},
    }
    assert any(t["id"] == "excluded_rows" for t in res["data"]["tables"])
    assert not any(ch.isdigit() for ch in res["summary"])
    assert read_analysis(ctx)["analyses"][-1]["assessable_subset"] == subset
    for mode, n_na in [("as_recorded", 0), ("untagged", 15)]:
        clean = run(mode=mode, n_na=n_na)
        assert clean["status"] == "ok" and "assessable_subset" not in clean["data"]
        assert (
            "missing_exposure"
            not in read_analysis(ctx)["analyses"][-1]["effective_arguments"]["model"]
        )


@pytest.mark.parametrize(
    "method,mode,policy",
    [
        ("logistic", "as_recorded", "assessable_complete_case"),
        ("logistic", None, "assessable_complete_case"),
        ("logistic", "assessable_negative", "fail"),
        ("describe", "as_recorded", "assessable_complete_case"),
    ],
)
def test_unknown_absence_refused(study, method, mode, policy):
    run, _ = study
    res = run(
        method, mode=mode, **({"missing_exposure": policy} if policy != "fail" else {})
    )
    assert res["error_code"] == "method_absence_undeclared"
    assert ("assessable_complete_case" in res["summary"]) == (
        mode == "assessable_negative"
    )
    assert not any(ch.isdigit() for ch in res["summary"])


@pytest.mark.parametrize("n_na,n_neg", [(3, 35), (6, 34)])
def test_small_drop_suppressed_and_small_subset_refused(study, n_na, n_neg):
    run, ctx = study
    policy = {"missing_exposure": "assessable_complete_case"}
    result = run(n_na=n_na, n_neg=n_neg, **policy)
    assert result["status"] == "ok" and result["guard"] == "passed"
    subset = result["data"]["assessable_subset"]
    assert subset["policy"] == policy["missing_exposure"] and subset["columns"] == [
        "expo"
    ]
    assert subset["total_n"] is None and subset["assessable_n"] == 60
    assert subset["excluded_unassessable_n"] is None
    assert subset["unassessable_by_column"] == {"expo": None}
    assert read_analysis(ctx)["analyses"][-1]["assessable_subset"] == subset
    tables = {t["id"]: t["rows"] for t in result["data"]["tables"]}
    assert tables["excluded_rows"] == [["unassessable", None]]
    assert run(n_pos=4, n_neg=4, **policy)["error_code"] == "method_small_cell"


@pytest.mark.parametrize("method", ["wilson", "jeffreys"])
def test_prevalence_intervals(study, method):
    run, ctx = study
    res = run("describe", ci_method=method, missing_exposure="assessable_complete_case")
    assert res["status"] == "ok" and res["guard"] == "passed"
    tables = {t["id"]: t["rows"] for t in res["data"]["tables"]}
    assert tables["prevalence"] == [["expo", "Overall", 60, 30, None]]
    (est,) = res["data"]["estimates"]
    assert est["measure"] == "proportion" and est["method"] == f"binomial_{method}"
    assert est["n"] == 60 and est["events"] == 30
    if method == "wilson":
        ci = wilson_interval(25, 60, alpha=0.05)
        bounds = [ci.ci_low, ci.ci_high]
    else:
        bounds = beta.ppf([0.025, 0.975], 25.5, 35.5)
    assert est["estimate"] == pytest.approx(25 / 60)
    assert (est["ci_low"], est["ci_high"]) == pytest.approx(bounds)
    assert read_analysis(ctx)["analyses"][-1]["ci_method"] == method


def test_grouped_prevalence_and_table_one(study):
    run, ctx = study
    groups = {
        "group_by": "arm",
        "group_levels": ["A", "B"],
        "missing_group": "exclude_and_report",
    }
    res = run("describe", mode="untagged", **groups)
    assert res["status"] == "ok"
    first, second = res["data"]["estimates"]
    assert first["supported"] and not second["supported"]
    assert second["unsupported_reason"] == "small_cell" and second["estimate"] is None
    tables = {t["id"]: t["rows"] for t in res["data"]["tables"]}
    assert tables["excluded_rows"] == [["missing_group", 20]]
    assert len(tables["analysis_groups"]) == len(tables["prevalence"]) == 2
    assert (
        run("describe", n_pos=3, n_neg=3, mode="untagged", **groups)["error_code"]
        == "method_small_cell"
    )
    tab = run("describe", strategy="table_one", **groups)
    assert tab["status"] == "ok"
    model = read_analysis(ctx)["analyses"][-1]["effective_arguments"]["model"]
    assert not {"strategy", "ci_method", "missing_exposure"} & model.keys()
    variable = {"column": "expo", "summary": "count_percent", "levels": [0, 1]}
    model = dict(strategy="table_one", variables=[variable], **groups)
    before = read_analysis(ctx)["analyses"]
    for option in [
        {"missing_exposure": "assessable_complete_case"},
        {"ci_method": "jeffreys"},
    ]:
        assert (
            run("describe", **model, **option)["error_code"] == "pe_invalid_arguments"
        )
    assert read_analysis(ctx)["analyses"] == before
    bad = run("describe", group_by="arm", group_levels=["A", "A"])
    assert bad["error_code"] == "pe_invalid_arguments"


def test_ungrouped_prevalence_round_trip():
    variable = {"column": "icu_stay_is_readmission"}
    model = DescribeSpec(strategy="prevalence", variables=[variable])
    params = TableParams[DescribeSpec](
        table_path="tables/synthetic.parquet", model=model
    )
    assert type(params).model_validate(params.model_dump(mode="json")) == params


@pytest.mark.parametrize(
    "groups,b_n",
    [(["B"] * 12 + ["A"] * 13 + ["B"] * 28 + ["A"] * 17, 40), (["A"] * 70, None)],
)
def test_prevalence_declared_group_order_and_empty_level(study, groups, b_n):
    run, _ = study
    options = dict(n_neg=45, n_na=0, group_by="arm", group_levels=["A", "B"])
    result = run("describe", groups=groups, **options)
    _, second = result["data"]["estimates"]
    assert second["label"] == "expo (group_2)" and second["n"] == b_n
    assert second["unsupported_reason"] == (None if b_n else "small_cell")
    assert result["guard"] == "passed"
