"""Native plan locks for tests with synthetic workspaces and protocols."""

from dataclasses import replace
from unittest.mock import patch

from easyicu.pi_engine import discovery_safeguards
from easyicu.pi_engine.contracts import ToolContext
from easyicu.pi_engine.registry import dispatch


def with_plan_authority(ctx: ToolContext) -> ToolContext:
    if ctx.private_dir is not None:
        return ctx
    private = ctx.workspace.with_name(f"{ctx.workspace.name}-private")
    private.mkdir(mode=0o700, exist_ok=True)
    return replace(ctx, private_dir=private)


def freeze_protocol(ctx, protocol, *, synthetic_keys=()):
    registered = discovery_safeguards.registered_variant_ids
    with patch.object(
        discovery_safeguards,
        "registered_variant_ids",
        lambda: set(registered()).union(synthetic_keys),
    ):
        result = dispatch("pe_spec_freeze", protocol, ctx)
    assert result["status"] == "ok", (result.get("error_code"), result["data"])
    assert result["guard"] == "passed"
    return result
