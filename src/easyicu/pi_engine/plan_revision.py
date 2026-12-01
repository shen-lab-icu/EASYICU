"""Bind a planner amendment to the current run's completed native work."""

import json

from pydantic import BaseModel, ConfigDict, Field

from easyicu.research_agent.authority.filesystem import AnchoredDirectory
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_bytes

from . import review_checkpoint as review
from .contracts import ToolResult
from .guard import _reject_constant, _unique_pairs, guard_output
from .receipts import _ANALYSIS_FILE, _checkpoint_json, read_analysis
from .validators import _read

_EVIDENCE = "revision_evidence.json"
_LETTERS = str.maketrans("0123456789abcdef", "ghijklmnopqrstuv")


class RevisionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_ref: str
    receipt_ref: str
    completed: list[str] = Field(min_length=1, max_length=64)
    literature_keys: list[str] = Field(max_length=64)


def refusal(reason):
    return ToolResult(
        status="error",
        error_code=f"revision_{reason}",
        summary="Revision evidence refused.",
    )


def _reference(value):
    digest = canonical_sha256(value).translate(_LETTERS)
    return "-".join(digest[i : i + 16] for i in range(0, len(digest), 16))


def _run_ref(ctx):
    return _reference([ctx.session_id, ctx.run_id, str(ctx.workspace)])


def _evidence(ctx):
    try:
        state = _checkpoint_json(ctx.private_dir, _EVIDENCE)
    except FileNotFoundError:
        return dict(run_ref=_run_ref(ctx), literature_keys=[])
    if state["run_ref"] != _run_ref(ctx):
        raise ValueError
    return state


def _snapshot(ctx, idea):
    state = review.load(ctx.private_dir)
    review.assert_run_input(ctx, state)
    raw = _read(ctx.workspace, _ANALYSIS_FILE)
    receipt = _reference([idea, state["input_seal"]["digest"], sha256_bytes(raw)])
    journal = json.loads(
        raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
    )
    return receipt, journal["analyses"]


def record(ctx, tool, args, result):
    if not ctx.private_dir or result["status"] != "ok":
        return result
    data = result["data"]
    literature = tool == "pe_literature_search"
    if not literature and data.get("discovery", {}).get("status") != "frozen":
        return result
    try:
        state = _evidence(ctx)
        if literature:
            keys = set(state["literature_keys"]) | result["data"]["citations"].keys()
            state["literature_keys"] = sorted(keys)[:64]
        else:
            idea = args["idea_id"]
            receipt, rows = _snapshot(ctx, idea)
            if not 0 < len(rows) <= 64 or rows[-1].get("idea_id") != idea:
                return result
            completed = [f"{row['tool']} {_reference(row)}" for row in rows]
            state.update(receipt_ref=receipt, completed=completed)
        with AnchoredDirectory.open(ctx.private_dir) as directory:
            directory.replace_bytes(_EVIDENCE, json.dumps(state).encode())
        if not literature:
            request = dict(agent="planner", amends=idea, revision=state)
            public, guard = guard_output({"data": request}, ctx)
            if guard == "passed":
                data["revision_request"] = public["data"]
                data["revision_action"] = (
                    "Give the planner this completed receipt and its literature keys. Include the evidence as method.arguments.revision when submitting the remaining method to pe_spec_freeze. After confirmation, give the analyst only the method arguments without revision and the new idea_id and spec_hash."
                )
    except review._INVALID:
        pass
    return result


def prepare(ctx, spec, methods):
    from .discovery_safeguards import _BINDINGS, _events, _registered_spec

    evidence = spec.revision
    if evidence.run_ref != _run_ref(ctx):
        return refusal("cross_run")
    try:
        state = _evidence(ctx)
        receipt, rows = _snapshot(ctx, spec.amends)
        if not receipt == evidence.receipt_ref == state["receipt_ref"]:
            raise ValueError
    except review._INVALID:
        return refusal("stale_receipt")
    keys, allowed = evidence.literature_keys, set(state["literature_keys"])
    if len(set(keys)) != len(keys) or set(keys) - allowed:
        return refusal("unverified_literature")
    prior, _, _ = _registered_spec(ctx, spec.amends, _events(ctx, _BINDINGS))
    editable = {"idea_id", "amends", "method", "revision", "sensitivity_variants"}
    method, path = spec.method, spec.method.arguments["table_path"]
    completed = [row["arguments"] for row in rows if row["tool"] == method.tool]
    model = methods[method.tool]
    if (
        evidence.completed != state["completed"]
        or path != prior.method.arguments["table_path"]
        or spec.model_dump(exclude=editable) != prior.model_dump(exclude=editable)
        or any(
            model.model_validate(args).model_dump(mode="json") == method.arguments
            for args in completed
        )
    ):
        return refusal("completed_step_changed")
    if ctx.review_mode == "interactive":
        if (active := review.active.get()) is None:
            return review._result(review.REQUIRED)
        approval = active[0]["memberships"].get(path)
        sealed = active[0]["input_seal"]["evidence"].get(path)
        if not approval or sealed != approval["artifact"]:
            return refusal("stale_receipt")
        card = {"amends": spec.amends, "remaining_method": method.tool}
        tool, args = "pe_spec_freeze", spec.model_dump(mode="json")
        proof = approval["membership"]
        return review.offer(ctx, "cohort", tool, args, card, card, membership=proof)


def completed(ctx, idea, digest):
    rows = read_analysis(ctx, strict=True)["analyses"]
    return any(
        row.get("idea_id") == idea
        or (row.get("idea_id") is None and row.get("spec_hash") == digest)
        for row in rows
    )
