import pytest
from pydantic import BaseModel, ValidationError, model_validator

from easyicu.pi_engine.errors import mask, masked_cause, validation_fields


class Model(BaseModel):
    @model_validator(mode="after")
    def reject(self):
        raise ValueError("invalid synthetic configuration")


def test_empty_inputs_and_model_location():
    for value in ("", " \t\n"):
        assert mask(value) == ""
    for exc in (ValueError(), TimeoutError(), ValueError("\n...")):
        assert masked_cause(exc) == type(exc).__name__
    with pytest.raises(ValidationError) as caught:
        Model()
    assert validation_fields(caught.value) == [
        ": Value error, invalid synthetic configuration"
    ]


def test_numeric_location_and_message_limit():
    message = "x" * 175
    error = dict(
        type="assertion_error", loc=(0,), ctx={"error": AssertionError(message)}
    )
    exc = ValidationError.from_exception_data("Synthetic", [error])
    assert validation_fields(exc) == [f"#: Assertion failed, {message}"]


def test_plain_prefixes_keep_message():
    for value in ("warning: column contains nulls", "error: invalid", "note: default"):
        assert mask(value) == value
    assert mask("http://example.test/path unavailable") == "htt<path> unavailable"
    assert mask("unsupported_database: secret") == "unsupported_database"
