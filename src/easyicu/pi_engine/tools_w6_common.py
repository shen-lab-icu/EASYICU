"""Shared workspace and aggregate-output handling for the W6 method tools."""

from functools import partial
from typing import Annotated, Generic, TypeVar
from uuid import uuid4

from pyarrow import ArrowInvalid
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, StringConstraints

from .contracts import ToolResult, ToolSpec

Column = Annotated[str, StringConstraints(min_length=1, max_length=128, strip_whitespace=True)]
Covariates = Annotated[list[Column], Field(min_length=1, max_length=40)]
Level = StrictBool | StrictInt | StrictFloat | StrictStr


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


Model = TypeVar("Model", bound=Spec)


class TableParams(Spec, Generic[Model]):
    table_path: str = Field(description="Workspace-relative tables/ Parquet")
    model: Model


def require(ctx, *counts):
    if any(count < max(10, ctx.config.min_cell) for count in counts):
        raise ValueError("insufficient disclosure support")


def invalid(field, message):
    return ToolResult(status="error", error_code="pe_invalid_arguments",
                      summary="Check the declared analysis inputs.",
                      data={"invalid_fields": [f"{field}: {message}"]})


def read(params, ctx, columns, *, private=()):
    from .tools_methods import _read
    return _read(params, ctx, columns, private=tuple(dict.fromkeys(private)))

def rounded(ctx, **counts):
    from .tools_methods import _count
    projected = {key: _count(value, ctx) for key, value in counts.items()}
    return {key: value if isinstance(value, int) and value >= ctx.config.min_cell else None
            for key, value in projected.items()}


def interval(value, low, high, **metadata):
    return {"estimate": float(value), "ci_low": float(low), "ci_high": float(high), **metadata}


def coefficients(frame, method):
    return {
        f"term_{i}": interval(row.hazard_ratio, row.ci_low, row.ci_high,
                              p_value=float(row.p_value), method=method)
        for i, row in enumerate(frame.itertuples(index=False), 1)
    }


def _record(params, ctx, *, verb, run):
    from .tools_results import _json_bytes, _write_artifact
    try:
        result = run(params, ctx)
    except ArrowInvalid:
        return invalid("model", "declared columns must exist in the workspace Parquet table")
    except (KeyError, TypeError, ValueError):
        # Owner messages may contain input values. Only fixed summaries cross the guard.
        return ToolResult(status="error", error_code="method_failed",
                          summary="The method could not produce a supported analysis on the declared inputs.")
    if isinstance(result, ToolResult):
        return result
    summary, data = result
    token = uuid4().hex.translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))
    path = f"results/{verb}_{token[:16]}-{token[16:]}.json"
    _write_artifact(ctx.workspace, path, _json_bytes(data))
    return ToolResult(status="ok", summary=summary, data=data, files=[path])


def _execute_adapter(params, ctx, *, verb, run):
    from .tools_methods import _execute
    return _execute(params, ctx, run=partial(_record, verb=verb, run=run), verb=verb)


def tool(verb, description, params, run):
    return ToolSpec(f"pe_methods_{verb}", "methods", description, params,
                    partial(_execute_adapter, verb=verb, run=run), mutating=True)
