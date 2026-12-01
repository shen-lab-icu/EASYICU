"""X227 fix round: every extension-catalog metadata leaf passes the standard text checks (synthetic schemas)."""

from types import SimpleNamespace

import pytest
from pydantic import Field

from tests.pi_engine import test_methods_ext as base

KEY, Aggregate, Params, call = base.KEY, base.Aggregate, base.Params, base.call
ctx, declaration, modules = base.ctx, base.declaration, base.modules  # shared fixtures


def _schema_with(**field_kwargs):
    class A(Aggregate):
        n: int = Field(ge=0, strict=True, **field_kwargs)

    class P(Params):
        aggregate: A

    return P


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dict(default=1700000000), id="int-epoch-default"),
        pytest.param(dict(default=1.7e9), id="float-epoch-default"),
        pytest.param(dict(examples=[12345678]), id="int-idlike-example"),
        pytest.param(dict(examples=[1.7e18]), id="exponent-form-epoch-like"),
        pytest.param(
            dict(
                description="Synthetic",
                examples=["QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3"],
            ),
            id="base64-example",
        ),
        pytest.param(dict(description="Synthetic " + "ab12" * 8), id="hex-blob"),
        pytest.param(dict(description="Synthetic\x07marker"), id="control-char"),
        pytest.param(dict(description="Synthetic " + "word " * 420), id="over-length"),
        pytest.param(dict(description="12, 34, 56, 78"), id="numeric-fields-string"),
        pytest.param(dict(examples=["12; 34"]), id="numeric-fields-example-string"),
        pytest.param(
            dict(examples=[{"maximum": 12345678}]), id="bound-key-inside-examples"
        ),
        pytest.param(
            dict(examples=[{"minimum": 1700000000}]),
            id="epoch-bound-key-inside-examples",
        ),
        pytest.param(
            dict(json_schema_extra={"default": {"maxItems": 12345678}}),
            id="bound-key-inside-default",
        ),
        pytest.param(
            dict(json_schema_extra={"enum": [{"multipleOf": 12345678}]}),
            id="bound-key-inside-enum",
        ),
        pytest.param(
            dict(json_schema_extra={"x-sample": {"maximum": 12345678}}),
            id="bound-key-inside-custom-key",
        ),
        pytest.param(
            dict(description="xKqPzRtLmWnBvCyHdGfJsQaE"), id="random-letters-24"
        ),
        pytest.param(
            dict(
                description="xKqPzRtLmWnBvCyHdGfJsQaExKqPzRtLmWnBvCyHdGfJsQaExKqPzRtLmWnBvCy"
            ),
            id="random-letters-63",
        ),
        pytest.param(
            dict(json_schema_extra={"enum": ["xKqPzRtLmWnBvCyHdGfJsQaE"]}),
            id="random-letters-enum",
        ),
        pytest.param(
            dict(description="deadbeefcafebabefacedeadbeef"), id="letters-only-hex"
        ),
        pytest.param(
            dict(description="AbcdefAbcdefAbcdefAbcdef"), id="camelcase-hex-letters"
        ),
        pytest.param(
            dict(description="JohnMichaelSmithJohnsonDoe"),
            id="camelcase-five-word-concat",
        ),
        pytest.param(
            dict(description="Ab" + "q" * 63 + "Zed"), id="camelcase-long-word"
        ),
    ],
)
def test_describe_blocks_unsafe_metadata_leaf(ctx, modules, declaration, kwargs):
    declaration["params_model"] = _schema_with(**kwargs)
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])
    result = call(ctx, f"describe:{KEY}")
    assert result["guard"] == "blocked"


def test_list_blocks_blob_summary(ctx, modules, declaration):
    declaration["summary"] = "Synthetic " + "ab12" * 8
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])
    assert call(ctx, "list")["guard"] == "blocked"


def test_describe_keeps_clean_multiline_numeric_schema(ctx, modules, declaration):
    declaration["params_model"] = _schema_with(
        default=20,
        examples=[20, 0.5, True],
        description="Synthetic count.\nAt least 10.",
    )
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])
    result = call(ctx, f"describe:{KEY}")
    assert result["guard"] == "passed" and result["data"]


def test_describe_keeps_schema_bounds_and_enum_names(ctx, modules, declaration):
    class A(Aggregate):
        n: int = Field(ge=0, le=2**32 - 1, strict=True)
        rate: float = Field(gt=0, lt=1e6)
        model: str = Field(
            default="HistGradientBoostingRegressor", pattern="^[A-Za-z]+$"
        )

    class P(Params):
        aggregate: A

    declaration["params_model"] = P
    modules[0]["m_fixture"] = SimpleNamespace(METHODS=[declaration])
    assert call(ctx, f"describe:{KEY}")["guard"] == "passed"


def test_real_installed_catalog_describes_every_method(ctx):
    listed = call(ctx, "list")
    keys = [m["key"] for m in listed["data"]["methods"]]
    assert listed["guard"] == "passed" and len(keys) >= 30
    assert [k for k in keys if call(ctx, f"describe:{k}")["guard"] != "passed"] == []
