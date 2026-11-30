import pytest
from test_im2_safeguards import _freeze, _spec, engine, xr_engine  # noqa: F401
from easyicu.pi_engine import receipts, registry
from easyicu.pi_engine.builder_definitions import definition_record


@pytest.mark.parametrize("scenario", ["freeze", "aggregation", "rebuild"])
def test_replication_uses_selected_estimate_provenance(
    xr_engine, monkeypatch, scenario  # noqa: F811
):
    workspace, databases = xr_engine
    ctx, _ = workspace
    spec = _spec()
    window = {"start_hours": 0.0, "end_hours": 24.0}
    column = spec["exposure"] | {"window": window, "aggregation": "mean"}
    frozen = registry.dispatch(
        "pe_spec_freeze", spec | {"exposure": column, "discovery_db": databases[0]}, ctx
    )
    primary_units = "u_a"
    drift = {
        "freeze": {"window": window | {"end_hours": 12}},
        "aggregation": {"aggregation": "max"},
    }

    def dispatch_synthetic(tool, args, target, dispatch=registry.dispatch):
        result = dispatch(tool, args, target)
        if tool == "pe_data_build_table" and result["status"] == "ok":
            owner = args["concepts"][0] | {"units": primary_units}
            if target.workspace != ctx.workspace:
                owner |= {"units": "u_a"} | drift.get(scenario, {})
            result["data"]["definitions"] = [
                definition_record(
                    column["key"],
                    args["population"],
                    window=owner["window"],
                    aggregation=owner["aggregation"],
                    owner=owner,
                ),
                definition_record(spec["outcome"]["key"], args["population"]),
            ]
        return result

    monkeypatch.setattr(registry, "dispatch", dispatch_synthetic)
    build = dict(
        name="candidate",
        population=spec["population"],
        concepts=[column, spec["outcome"]],
    )
    assert (
        receipts.dispatch_recorded("pe_data_build_table", build, ctx)["status"] == "ok"
    )
    binding = {"idea_id": "candidate", "spec_hash": frozen["data"]["sha256"]}
    fit = receipts.dispatch_recorded(
        spec["method"]["tool"], spec["method"]["arguments"] | binding, ctx
    )
    if scenario == "freeze":
        assert _freeze(workspace, "other")["status"] == "ok"
    if scenario == "rebuild":
        primary_units = "u_b"
        assert (
            receipts.dispatch_recorded("pe_data_build_table", build, ctx)["status"]
            == "ok"
        )
    result = registry.dispatch(
        "pe_replicate_across_dbs",
        {"estimate_ref": fit["data"]["estimates"][0]["id"], "databases": databases[1:]},
        ctx,
    )
    row = result["data"]["databases"][databases[1]]
    assert (row["status"], row["reason"], row["definition_differences"]) == {
        "freeze": (
            "not_estimable",
            "frozen_definition_mismatch",
            {column["key"]: ["rule_elements_mismatch", "window_mismatch"]},
        ),
        "aggregation": (
            "not_estimable",
            "frozen_aggregation_mismatch",
            {column["key"]: ["rule_elements_mismatch"]},
        ),
        "rebuild": ("replicated_estimate", None, {}),
    }[scenario]
