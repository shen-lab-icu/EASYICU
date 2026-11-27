import pytest
from test_im2_safeguards import _spec, engine, xr_engine  # noqa: F401

from easyicu.pi_engine import (
    receipts,
    registry,
    tools_data,
    tools_methods,
    tools_replication,
)
from easyicu.pi_engine.discovery_safeguards import Spec


@pytest.mark.parametrize(
    "case,reason",
    [
        ("los", "frozen_definition_mismatch"),
        ("endpoint", None),
        ("legacy", "primary_definitions_unavailable"),
        ("shared", "frozen_definition_mismatch"),
        ("secondary_los", "frozen_definition_mismatch"),
        ("secondary_agg", "frozen_aggregation_mismatch"),
        ("primary_los", "frozen_definition_mismatch"),
    ],
)
def test_frozen_replication_review_cases(xr_engine, monkeypatch, case, reason):  # noqa: F811
    (ctx, _), (primary, target) = xr_engine
    spec = _spec("idea_one") | {"discovery_db": primary}
    args = spec["method"]["arguments"]
    hr = {
        "key": "hr",
        "window": {"start_hours": 0, "end_hours": 24},
        "aggregation": "mean",
    }
    if case == "los":
        spec["outcome"], args["model"]["outcome"] = (
            {"key": "los_icu", "los_death": "survivors_only"},
            "los_icu",
        )
    if case == "primary_los":
        spec["outcome"], args["model"]["outcome"] = (
            {"key": "los_icu", "los_death": "include"},
            "los_icu",
        )
    if case in {"endpoint", "secondary_los", "secondary_agg"}:
        secondary = hr | {"aggregation": "max"}
        if case == "secondary_los":
            secondary = {"key": "los_icu", "los_death": "survivors_only"}
        spec["endpoints"] = [
            dict(
                id="prim",
                priority="primary",
                kind="effect",
                outcome=spec["outcome"],
                exposure="age",
                measure="OR",
            ),
            dict(
                id="sec",
                priority="secondary",
                kind="descriptive",
                outcome=secondary,
                measure="mean_difference",
            ),
        ]
    if case == "legacy":
        spec["exposure"], args["model"]["covariates"] = hr, ["hr"]
    if case == "shared":
        spec.update(kind="descriptive", exposure=None, covariates=[hr, {"key": "age"}])
        args.update(
            table_path="tables/shared.parquet",
            model=args["model"] | {"covariates": ["hr", "age"]},
        )
        monkeypatch.setattr(
            tools_methods,
            "_result",
            lambda title, items, tables, original=tools_methods._result: original(
                title,
                [*items, items[0].model_copy(update={"id": "extra", "label": "age"})],
                tables,
            ),
        )

    def build_result(tool, arguments, owner, dispatch=registry.dispatch):
        result = dispatch(tool, arguments, owner)
        if tool == "pe_data_build_table" and result["status"] == "ok":
            drift = (
                {}
                if owner.workspace == ctx.workspace
                else {
                    "los_icu": {"los_death": "include"},
                    "hr": {"window": hr["window"] | {"end_hours": 12}},
                }
            )
            if case == "secondary_agg" and owner.workspace != ctx.workspace:
                drift["hr"] = {"aggregation": "mean"}
            columns = [
                column | drift.get(column["key"], {})
                for column in arguments["concepts"]
            ]
            result["data"]["definitions"] = [
                tools_data.definition_record(
                    c["key"],
                    arguments["population"],
                    owner=c,
                    window=c.get("window"),
                    aggregation=c.get("aggregation"),
                )
                for c in columns
            ]
        return result

    monkeypatch.setattr(registry, "dispatch", build_result)
    frozen = registry.dispatch("pe_spec_freeze", spec, ctx)
    if case == "shared":
        other_args = args | {"model": args["model"] | {"covariates": ["age"]}}
        other = spec | {
            "idea_id": "idea_two",
            "covariates": [{"key": "age"}],
            "method": spec["method"] | {"arguments": other_args},
        }
        assert registry.dispatch("pe_spec_freeze", other, ctx)["status"] == "ok"
    build = (
        Spec.model_validate(spec).table().model_dump(mode="json", exclude_unset=True)
    )
    if case in {"secondary_los", "secondary_agg"}:
        build["concepts"].append(secondary)
        args["model"]["outcome"] = secondary["key"]
    if case == "primary_los":
        outcome = next(c for c in build["concepts"] if c["key"] == "los_icu")
        outcome["los_death"] = "survivors_only"
    assert (
        receipts.dispatch_recorded("pe_data_build_table", build, ctx)["status"] == "ok"
    )
    fit = receipts.dispatch_recorded(
        spec["method"]["tool"],
        args | {"idea_id": spec["idea_id"], "spec_hash": frozen["data"]["sha256"]},
        ctx,
    )
    if case == "legacy":
        assert (
            receipts.dispatch_recorded("pe_data_build_table", build, ctx)["status"]
            == "ok"
        )
        journal = receipts.read_analysis(ctx)
        del journal["analyses"][-1]["builder_definition_count"]
        monkeypatch.setattr(tools_replication, "read_analysis", lambda _: journal)
    result = registry.dispatch(
        "pe_replicate_across_dbs",
        {"estimate_ref": fit["data"]["estimates"][0]["id"], "databases": [target]},
        ctx,
    )["data"]
    assert (
        result["databases"][target]["status"],
        result["databases"][target]["reason"],
    ) == ("not_estimable" if reason else "replicated_estimate", reason)
    if case in {"secondary_los", "secondary_agg", "primary_los"}:
        assert result["pooled"]["databases_pooled"] == 0
