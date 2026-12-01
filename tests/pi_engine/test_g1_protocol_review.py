import pytest
from pydantic import ValidationError

from easyicu.pi_engine import discovery_safeguards as safeguards
from easyicu.pi_engine import registry
from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.contracts import ToolContext
from tests.support.pi_plan_locks import with_plan_authority

_UNSAFE = "subject_id: SYNTHETIC"
_COLUMNS = {"response", "control", "stratum", "duration", _UNSAFE}


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(safeguards, "registered_variant_ids", lambda: _COLUMNS)
    return with_plan_authority(ToolContext(
        "session",
        "run",
        tmp_path,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        tmp_path / "guard.log",
    ))


def _spec(tool, model, *, covariates=()):
    return {
        "idea_id": "example",
        "discovery_db": "miiv",
        "kind": "descriptive",
        "population": {},
        "exposure": None,
        "outcome": {"key": "response"},
        "covariates": [{"key": key} for key in covariates],
        "method": {
            "tool": f"pe_methods_{tool}",
            "arguments": {"table_path": "tables/example.parquet", "model": model},
        },
    }


def _describe():
    return _spec(
        "describe",
        {
            "group_by": "stratum",
            "group_levels": [False, True],
            "variables": [{"column": "response"}],
        },
        covariates=("stratum",),
    )


def _linear():
    return _spec(
        "linear",
        {"outcome": "response", "covariates": ["stratum"]},
        covariates=("stratum",),
    )


def _endpoint(**fields):
    return {
        "id": "main",
        "priority": "primary",
        "kind": "descriptive",
        "outcome": {"key": "response"},
        "measure": "proportion",
    } | fields


def _freeze(spec, ctx):
    return registry.dispatch("pe_spec_freeze", spec, ctx)


@pytest.mark.parametrize("covariates", [(), ("stratum",)], ids=["none", "stratum"])
def test_negative_control_replaces_the_outcome_role(ctx, covariates):
    spec = safeguards.Spec.model_validate(
        _spec(
            "linear",
            {"outcome": "response", "covariates": list(covariates)},
            covariates=covariates,
        )
        | {
            "negative_control": {
                "outcome": {"key": "control"},
                "rationale": "Alternate response",
            }
        }
    )
    calls = []

    def dispatch(name, args, _ctx, **_kwargs):
        calls.append((name, args))
        return {"status": "ok"}

    control = safeguards._negative_control(ctx, spec, dispatch)
    assert [item["key"] for item in calls[0][1]["concepts"]] == ["control", *covariates]
    assert calls[1][1]["model"] == {
        "outcome": "control",
        "covariates": list(covariates),
    }
    assert control["status"] == "not_estimable"


def test_unexposed_describe_freezes_and_observes(ctx, monkeypatch):
    spec = _describe()
    frozen = _freeze(spec, ctx)
    assert frozen["status"] == "ok"
    table = safeguards.latest_protocol(ctx).table().model_dump(mode="json")

    def dispatch(name, args, _ctx, **kwargs):
        public = {"status": "ok", "data": {}}
        if name == "pe_data_build_table":
            return public
        return kwargs["project"](public)

    monkeypatch.setattr(registry, "_dispatch", dispatch)
    registry.dispatch("pe_data_build_table", table, ctx)
    result = registry.dispatch(
        "pe_methods_describe",
        spec["method"]["arguments"]
        | {"idea_id": "example", "spec_hash": frozen["data"]["sha256"]},
        ctx,
    )
    assert result["data"]["discovery"] == {
        "status": "frozen",
        "changed_fields": [],
        "outcome_read_order": "after_freeze",
    }


def test_negative_control_remaps_describe_variables(ctx):
    spec = _describe() | {
        "negative_control": {
            "outcome": {"key": "control"},
            "rationale": "Alternate response",
        }
    }
    assert _freeze(spec, ctx)["status"] == "ok"
    protocol = safeguards.latest_protocol(ctx)
    models = []

    def dispatch(name, args, _ctx, **_kwargs):
        if name == "pe_methods_describe":
            models.append(args["model"])
        return {"status": "ok"}

    safeguards._negative_control(ctx, protocol, dispatch)
    assert [variable["column"] for variable in models[0]["variables"]] == ["control"]
    assert models[0]["group_by"] == "stratum"
    assert protocol.method.arguments["model"]["variables"][0]["column"] == "response"


@pytest.mark.parametrize(
    "column", ["stratum", "unregistered"], ids=["missing-outcome", "extra"]
)
def test_describe_checks_outcome_and_frame_columns(ctx, column):
    spec = _describe()
    model = spec["method"]["arguments"]["model"]
    model["variables"] = (
        [{"column": column}]
        if column == "stratum"
        else [*model["variables"], {"column": column}]
    )
    refused = _freeze(spec, ctx)
    assert refused["error_code"] == "invalid_discovery_spec"
    assert safeguards.latest_protocol(ctx) is None
    assert _freeze(_describe(), ctx)["status"] == "ok"


def test_unadjusted_freeze_requires_explicit_unexposed_design(ctx):
    spec = _spec(
        "competing_risks",
        {
            "event": "response",
            "duration": "duration",
            "group_by": "stratum",
            "group_levels": [False, True],
            "evaluation_times": [2],
            "difference_time": 2,
            "covariates": None,
        },
        covariates=("stratum", "duration"),
    )
    legacy = {key: value for key, value in spec.items() if key != "kind"}
    assert _freeze(legacy, ctx)["error_code"] == "pe_invalid_arguments"
    assert safeguards.latest_protocol(ctx) is None
    assert _freeze(spec, ctx)["status"] == "ok"
    assert (
        safeguards.latest_protocol(ctx).method.arguments["model"]["covariates"] is None
    )


@pytest.mark.parametrize(
    ("endpoint", "error"),
    [
        (_endpoint(outcome={"key": "unregistered"}), "invalid_discovery_spec"),
        (_endpoint(exposure="unregistered"), "invalid_discovery_spec"),
        (_endpoint(outcome={"key": _UNSAFE}), "invalid_discovery_spec"),
    ],
    ids=["outcome", "exposure", "unsafe-registered-outcome"],
)
def test_endpoint_concept_keys_are_checked(ctx, endpoint, error):
    spec = _linear() | {"endpoints": [endpoint]}
    result = _freeze(spec, ctx)
    assert result.get("error_code") == error
    assert safeguards.latest_protocol(ctx) is None
    unsafe_exposure = _linear() | {"endpoints": [_endpoint(exposure=_UNSAFE)]}
    assert _freeze(unsafe_exposure, ctx)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize(
    "patch",
    [
        {"question": "   "},
        {
            "estimand": dict.fromkeys(
                ("population_summary", "contrast", "measure", "intercurrent"), ""
            )
        },
        {"endpoints": [_endpoint(id="   ")]},
        {"endpoints": [_endpoint(), _endpoint(id="main ")]},
        {"sensitivity_variants": [{"id": "", "axis": "timing", "change": ""}]},
    ],
    ids=[
        "question",
        "estimand",
        "empty-endpoint",
        "duplicate-endpoint",
        "variant-text",
    ],
)
def test_protocol_text_is_nonempty_after_stripping(ctx, patch):
    spec = _linear() | patch
    with pytest.raises(ValidationError) as validation:
        safeguards.Spec.model_validate(spec)
    result = _freeze(spec, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "pe_invalid_arguments"
    if isinstance(patch.get("question"), str) and not patch["question"].strip():
        assert validation.value.errors()[0]["type"] == "string_too_short"
    location = validation.value.errors()[0]["loc"]
    if location:
        path = ".".join("[]" if isinstance(part, int) else str(part) for part in location)
        path = path.replace(".[]", "[]")
        assert any(field.startswith(path) for field in result["data"]["invalid_fields"])
    assert safeguards.latest_protocol(ctx) is None


def test_protocol_text_round_trips_stripped(ctx):
    spec = _linear() | {
        "question": "  Summarize the response.  ",
        "endpoints": [_endpoint(id=" main ", subgroup="  Full group  ")],
        "sensitivity_variants": [
            {"id": " alternate ", "axis": "timing", "change": " Later "}
        ],
    }
    assert _freeze(spec, ctx)["status"] == "ok"
    latest = safeguards.latest_protocol(ctx)
    assert latest.question == "Summarize the response."
    assert (latest.endpoints[0].id, latest.endpoints[0].subgroup) == (
        "main",
        "Full group",
    )
    variant = latest.sensitivity_variants[0]
    assert (variant.id, variant.change) == ("alternate", "Later")


def test_endpoint_method_must_be_registered(ctx):
    spec = _linear() | {"endpoints": [_endpoint(method_tool="pe_methods_unregistered")]}
    result = _freeze(spec, ctx)
    assert result.get("error_code") == "invalid_discovery_spec"
    assert safeguards.latest_protocol(ctx) is None
    spec["endpoints"] = [_endpoint(method_tool=" pe_methods_describe ")]
    assert _freeze(spec, ctx)["status"] == "ok"
    assert (
        safeguards.latest_protocol(ctx).endpoints[0].method_tool
        == "pe_methods_describe"
    )


def test_sensitivity_variant_ids_are_unique_after_stripping(ctx):
    variant = {"id": "alternate", "axis": "timing", "change": "Later"}
    spec = _linear() | {
        "sensitivity_variants": [variant, variant | {"id": " alternate "}]
    }
    result = _freeze(spec, ctx)
    assert result.get("error_code") == "pe_invalid_arguments"


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "negative-inf"],
)
def test_protocol_levels_must_be_finite(value):
    spec = _linear() | {"endpoints": [_endpoint(levels=[value, 0])]}
    with pytest.raises(ValidationError) as failure:
        safeguards.Spec.model_validate(spec)
    errors = failure.value.errors(
        include_input=False, include_context=False, include_url=False
    )
    assert any(error["type"] == "finite_number" for error in errors)


@pytest.mark.parametrize(
    ("field", "value", "location"),
    [
        ("endpoints", {}, "endpoints[].id"),
        ("endpoints", {"id": "   "}, "endpoints[].id"),
        ("sensitivity_variants", {"id": ""}, "sensitivity_variants[].id"),
    ],
)
def test_invalid_protocol_id_reports_location(ctx, field, value, location):
    item = _endpoint() if field == "endpoints" else {"id": "variant", "description": "Check"}
    item.pop("id")
    item.update(value)
    result = _freeze(_linear() | {field: [item]}, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "pe_invalid_arguments"
    assert any(entry.startswith(location + " (") for entry in result["data"]["invalid_fields"])


@pytest.mark.parametrize("failure", ["unknown", "unsafe"])
def test_unexposed_model_rejects_unregistered_covariates(ctx, monkeypatch, failure):
    spec = _linear() | {"kind": "descriptive", "exposure": None, "covariates": []}
    covariate = spec["outcome"]["key"] if failure == "unsafe" else "not_in_table"
    spec["method"]["arguments"]["model"]["covariates"] = [covariate]
    monkeypatch.setattr(safeguards, "_registered", lambda *_args: True)
    if failure == "unsafe":
        monkeypatch.setattr(safeguards, "_unsafe_text", lambda value: value == covariate)
    assert _freeze(spec, ctx)["status"] == "error"
    assert safeguards.latest_protocol(ctx) is None
