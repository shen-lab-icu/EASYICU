"""Exercise the extension tool through native catalog, receipt and guard paths."""

import json
from pkgutil import ModuleInfo
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, Field

from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from easyicu.pi_engine.methods_ext import registry as extensions
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import catalog

TOOL = "pe_methods_ext"
KEY = "fixture_summary"
SUMMARY = "Summarize a synthetic cohort."
HUB = ["summary", "audit"]


class Aggregate(BaseModel):
    n: int = Field(ge=0, strict=True)


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    aggregate: Aggregate
    mode: str = "summary"


@pytest.fixture
def declaration():
    def run(ctx, params):
        assert ctx.run_id == "synthetic"
        assert isinstance(params, Params)
        data = {"metrics": {"n": params.aggregate.n, "mean": 2.5}}
        if params.mode == "row_like":
            data = {"measurements": [2, 4]}
        return ToolResult(status="ok", summary="Aggregate computed.", data=data)

    return dict(key=KEY, hub_keys=HUB, params_model=Params, run=run, summary=SUMMARY)


@pytest.fixture
def modules(monkeypatch):
    entries = {}
    imported = []

    def load(qualified):
        name = qualified.rsplit(".", 1)[-1]
        imported.append(name)
        entry = entries[name]
        if isinstance(entry, Exception):
            raise entry
        return entry

    monkeypatch.setattr(
        extensions,
        "iter_modules",
        lambda _: [ModuleInfo(None, name, name == "m_package") for name in entries],
    )
    monkeypatch.setattr(extensions, "import_module", load)
    return entries, imported


@pytest.fixture
def extension(modules, declaration):
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "receipts").mkdir()
    config = EngineConfig(engine="pi")
    return ToolContext(
        "synthetic", "synthetic", tmp_path, {}, config, tmp_path / "guard"
    )


def call(ctx, method, **params):
    return dispatch_recorded(TOOL, {"method": method, "params": params}, ctx)


def test_discovery_is_sorted_and_isolates_bad_modules(modules, declaration, ctx):
    entries, imported = modules
    entries.update(
        m_z=SimpleNamespace(METHODS=[declaration | {"key": "later"}]),
        m_duplicate=SimpleNamespace(
            METHODS=[declaration | {"key": "partial"}, declaration]
        ),
        m_crash=RuntimeError("synthetic-exception-detail"),
        m_a=SimpleNamespace(METHODS=[declaration]),
        other=SimpleNamespace(METHODS=[declaration]),
        m_package=SimpleNamespace(METHODS=[]),
    )
    methods, errors = extensions.discover()
    assert imported == ["m_a", "m_crash", "m_duplicate", "m_z"]
    assert list(methods) == [KEY, "later"]
    assert methods[KEY].hub_keys == tuple(HUB)
    assert all(isinstance(error, extensions.RegistryError) for error in errors)
    result = call(ctx, "list")
    assert result["guard"] == "passed"
    assert result["data"]["errors"] == [
        {
            "error_code": "method_registry_error",
            "module": f"{extensions.__package__}.{name}",
        }
        for name in ("m_crash", "m_duplicate")
    ]
    assert call(ctx, "partial")["error_code"] == "method_unknown"
    assert call(ctx, "later", aggregate={"n": 20})["status"] == "ok"


@pytest.mark.parametrize(
    "changes",
    [
        {"key": " "},
        {"key": "list"},
        {"key": "describe:x"},
        {"hub_keys": [None]},
        {"hub_keys": "summary"},
        {"hub_keys": (" ",)},
        {"summary": ""},
        {"summary": "x" * 121},
        {"params_model": int},
        {"run": False},
    ],
)
def test_malformed_declarations_are_rejected(modules, declaration, changes):
    modules[0]["m_invalid"] = SimpleNamespace(METHODS=[declaration | changes])
    methods, errors = extensions.discover()
    assert methods == {}
    assert len(errors) == 1
    assert str(errors[0]).endswith(".m_invalid")


@pytest.mark.parametrize("entries", [None, [None], [{}], "broken"])
def test_malformed_module_payloads_are_isolated(modules, entries):
    modules[0]["m_bad"] = SimpleNamespace(METHODS=entries)
    methods, errors = extensions.discover()
    assert methods == {} and len(errors) == 1


def test_catalog_list_and_schema(ctx, extension):
    (entry,) = [entry for entry in catalog(ctx.config) if entry["name"] == TOOL]
    assert entry["parameters"]["required"] == ["method", "params"]
    assert set(entry["parameters"]["properties"]) == {"method", "params"}
    result = call(ctx, "list")
    assert result["guard"] == "passed"
    assert result["data"]["methods"] == [dict(key=KEY, summary=SUMMARY, hub_keys=HUB)]
    assert result["data"]["errors"] == []
    description = call(ctx, f"describe:{KEY}")
    assert description["guard"] == "passed"
    assert description["data"]["schema"] == Params.model_json_schema()
    assert read_analysis(ctx)["analyses"] == []


@pytest.mark.parametrize(
    ("field", "marker"),
    [
        ("summary", "Synthetic traceback marker."),
        ("hub_keys", "Synthetic traceback marker."),
        ("schema", "Synthetic traceback marker."),
        ("schema", "Synthetic date 2000-01-01."),
        ("schema", "Synthetic identifier 123456."),
    ],
)
def test_introspection_blocks_unsafe_metadata(ctx, modules, declaration, field, marker):
    if field == "schema":

        class UnsafeAggregate(Aggregate):
            n: int = Field(ge=0, strict=True, description=marker)

        class UnsafeParams(Params):
            aggregate: UnsafeAggregate

        declaration["params_model"] = UnsafeParams
        selector = f"describe:{KEY}"
    else:
        declaration[field] = [marker] if field == "hub_keys" else marker
        selector = "list"
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])

    result = call(ctx, selector)
    assert (result["error_code"], result["guard"], result["data"]) == (
        "privacy_blocked",
        "blocked",
        {},
    )
    (decision,) = map(json.loads, ctx.guard_log.read_text().splitlines())
    assert (decision["tool"], decision["status"]) == (TOOL, "blocked")
    assert read_analysis(ctx)["analyses"] == []


def test_empty_and_unknown_metadata(modules, ctx):
    assert call(ctx, "list")["data"] == {"methods": [], "errors": []}
    for method in ("synthetic_unknown", "describe:unknown", "", "describe:"):
        result = call(ctx, method)
        assert result["error_code"] == "method_unknown"
        assert result["data"] == {} and result["guard"] == "passed"


@pytest.mark.parametrize(
    "arguments",
    [
        None,
        {},
        {"method": None, "params": {}},
        {"method": KEY},
        {"method": KEY, "params": []},
        {"method": KEY, "params": {}},
        {"method": KEY, "params": {"aggregate": {"n": True}}},
        {"method": KEY, "params": {"aggregate": {"n": -1}}},
        {"method": KEY, "params": {"aggregate": {"n": 20}}, "idea_id": "extra"},
    ],
)
def test_invalid_args_are_rejected_before_execution(ctx, extension, arguments):
    result = dispatch_recorded(TOOL, arguments, ctx)
    assert result["error_code"] == "pe_invalid_arguments"
    assert read_analysis(ctx)["analyses"] == []


@pytest.mark.parametrize("dictionary", [False, True], ids=["native", "dictionary"])
def test_execution_uses_real_guard_and_receipt(ctx, modules, declaration, dictionary):
    if dictionary:
        run = declaration["run"]
        declaration["run"] = lambda ctx, params: run(ctx, params).model_dump()
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])
    result = call(ctx, KEY, aggregate={"n": 3})
    assert (result["status"], result["guard"]) == ("ok", "redacted")
    assert result["data"]["metrics"] == {"n": "<10"}
    assert call(ctx, KEY, aggregate={"n": 0})["data"]["metrics"]["n"] == "<10"
    assert call(ctx, KEY, aggregate={"n": 23})["data"]["metrics"]["n"] == 20
    blocked = call(ctx, KEY, aggregate={"n": 20}, mode="row_like")
    assert (blocked["error_code"], blocked["guard"], blocked["data"]) == (
        "privacy_blocked",
        "blocked",
        {},
    )
    calls = read_analysis(ctx)["analyses"]
    assert [row["tool"] for row in calls] == [TOOL, TOOL, TOOL]
    assert [row["arguments"]["method"] for row in calls] == [KEY, KEY, KEY]


@pytest.mark.parametrize(
    "payload", [None, {}, {"status": "ok", "summary": "", "data": []}]
)
def test_invalid_results_are_typed_and_unrecorded(ctx, modules, declaration, payload):
    declaration["run"] = lambda ctx, params: payload
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])
    result = call(ctx, KEY, aggregate={"n": 20})
    assert result["status"] == "error" and result["error_code"] == "method_failed"
    assert read_analysis(ctx)["analyses"] == []
