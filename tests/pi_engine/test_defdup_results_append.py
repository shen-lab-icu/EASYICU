from __future__ import annotations

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.tools_results import RecordResultsParams, _read_results, _record


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(
        session_id="synthetic-session", run_id="synthetic-run", workspace=tmp_path,
        source=None, config=EngineConfig(engine="pi"), guard_log=tmp_path / "guard.jsonl",
    )


def record(ctx, **sections):
    result = _record(RecordResultsParams(question="Synthetic question", database="synthetic", **sections), ctx)
    assert result.status == "ok"
    return _read_results(ctx)


def definition(key="lact", variant=None, role="exposure"):
    return {"role": role, "key": key, "variant": variant}


def test_refined_variant_drops_only_prior_bare_definition(ctx):
    bare = definition()
    different_role = definition(role="outcome")
    different_key = definition(key="other")
    variant = definition(variant="maximum")
    record(ctx, definitions=[bare, different_role, different_key])
    result = record(ctx, definitions=[variant])
    assert [x.model_dump() for x in result.definitions] == [
        x.model_dump() for x in record_definition_models(different_role, different_key, variant)
    ]


def record_definition_models(*items):
    from easyicu.pi_engine.contracts import Definition
    return [Definition.model_validate(item) for item in items]


def test_later_bare_definition_is_kept_with_variant(ctx):
    variant = definition(variant="maximum")
    bare = definition()
    record(ctx, definitions=[variant])
    result = record(ctx, definitions=[bare])
    assert [(x.key, x.variant) for x in result.definitions] == [("lact", "maximum"), ("lact", None)]


def test_distinct_variants_are_kept(ctx):
    record(ctx, definitions=[definition(variant="maximum")])
    result = record(ctx, definitions=[definition(variant="mean")])
    assert [x.variant for x in result.definitions] == ["maximum", "mean"]


def test_other_sections_and_replace_are_unchanged(ctx):
    record(ctx, definitions=[definition()], cohort_flow=[{"step": "included", "n": 20}])
    result = record(ctx, definitions=[definition(variant="maximum")],
                    cohort_flow=[{"step": "screened", "n": 30}])
    assert [x.step for x in result.cohort_flow] == ["included", "screened"]
    result = record(ctx, mode="replace", definitions=[definition(), definition(variant="mean")])
    assert [x.variant for x in result.definitions] == [None, "mean"]
    assert [x.step for x in result.cohort_flow] == ["included", "screened"]


def test_record_reports_only_superseded_bare_definitions(ctx):
    def submit(*definitions):
        params = RecordResultsParams(
            question="Synthetic question", database="synthetic", definitions=list(definitions)
        )
        result = _record(params, ctx)
        assert result.status == "ok"
        return result.data

    assert "superseded" not in submit(definition())
    assert submit(definition(variant="adjusted"))["superseded"] == [
        'exposure:lact'
    ]
    assert "superseded" not in submit(definition(variant="adjusted"))
    assert "superseded" not in submit(definition())


def test_dispatch_reports_superseded_through_guard(ctx):
    from easyicu.pi_engine import registry

    args = {"question": "Q", "database": "synthetic"}
    first = registry.dispatch("pe_results_record", {**args, "definitions": [definition()]}, ctx)
    second = registry.dispatch(
        "pe_results_record",
        {**args, "definitions": [definition(variant="maximum")]},
        ctx,
    )
    assert first["status"] == "ok"
    assert second["status"] == "ok"
    assert second.get("guard") != "blocked"
    assert second["data"]["superseded"] == ["exposure:lact"]


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_variant_is_bare_and_supersession_is_deduplicated(ctx, blank):
    from easyicu.pi_engine import registry

    args = {"question": "Q", "database": "synthetic"}
    def submit(**extra):
        return registry.dispatch("pe_results_record", {**args, **extra}, ctx)

    submit(definitions=[definition()])
    blank_result = submit(definitions=[definition(variant=blank)])
    assert blank_result["status"] == "ok"
    assert "superseded" not in blank_result["data"]
    assert len(_read_results(ctx).definitions) == 1
    result = submit(definitions=[definition(variant="maximum")])
    assert result["data"]["superseded"] == ["exposure:lact"]

    submit(mode="replace", definitions=[definition(), definition(variant=blank)])
    result = submit(definitions=[definition(variant="maximum")])
    assert result["data"]["superseded"] == ["exposure:lact"]


@pytest.mark.parametrize("prior", [False, True])
def test_same_batch_supersession_via_dispatch(ctx, prior):
    from easyicu.pi_engine import registry

    def submit(definitions):
        return registry.dispatch(
            "pe_results_record",
            {"question": "Q", "database": "synthetic", "definitions": definitions},
            ctx,
        )

    bare = definition()
    variant = definition(variant="maximum")
    if prior:
        assert submit([bare])["status"] == "ok"
    result = submit([bare, variant])
    assert result["status"] == "ok"
    assert result["data"].get("superseded", []) == (["exposure:lact"] if prior else [])
    assert [
        x.model_dump(exclude_none=True) for x in _read_results(ctx).definitions
    ] == [variant]
