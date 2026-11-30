"""Private authority for clinician approval of native research calls."""

import hashlib
import json
from contextvars import ContextVar
from dataclasses import replace
from math import lcm
from time import time
from uuid import uuid4

from easyicu.research_agent.authority.filesystem import AnchoredDirectory, AuthorityFilesystemError
from easyicu.research_agent.canonical_json import canonical_sha256

from .contracts import ToolResult
from .guard import _reject_constant, _unique_pairs, guard_output

REQUIRED, REFUSED = "pi_review_required", "pi_review_refused"
OUTPUTS = ["ZIP", "figures", "tables", "manuscript"]
STATE = "clinical_review.json"
active = ContextVar("clinical_review", default=None)
_ERRORS = (AuthorityFilesystemError, OSError, ValueError, KeyError, TypeError, RecursionError)


def refusal(code=REFUSED):
    return ToolResult(status="error", error_code=code, summary="Clinician review is required.")


def load(folder):
    from .tools_results import _open_artifact

    try:
        with _open_artifact(folder, STATE) as handle:
            state = json.loads(handle.read(262145), object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except FileNotFoundError:
        return dict(pending=None, cohort=None, export=None)
    if (
        not isinstance(state, dict)
        or state.keys() != {"pending", "cohort", "export"}
        or any(item is not None and (not isinstance(item, dict) or type(item.get("expires")) is not int) for item in state.values())
    ):
        raise ValueError("Invalid review state.")
    json.dumps(state, allow_nan=False)
    return state


def offer(ctx, kind, tool, args, binding, display, files=None):
    state, approved = active.get()
    call = [tool, args, canonical_sha256(binding)]
    if approved and approved["call"] == call:
        return None
    if kind == "cohort":
        config = ctx.config.model_copy(update={"round_to": lcm(10, ctx.config.round_to)})
        guarded, status = guard_output({"data": display}, replace(ctx, config=config))
        if status == "blocked":
            return refusal()
        display = guarded["data"]
    state["pending"] = dict(kind=kind, call=call, display=display, files=files or {}, context=_scope(ctx), expires=int(time()) + 86400, revision=uuid4().hex)
    return refusal(REQUIRED)


def _scope(ctx):
    return [ctx.session_id, ctx.run_id, dict(ctx.source), ctx.config.model_dump(mode="json"),
            *map(str, (ctx.workspace, ctx.private_dir, ctx.literature_packet, ctx.skills_dir))]


def transact(ctx, dispatch, tool=None, args=None, *, decision=None):
    from .tools_results import _open_artifact, _workspace_lock

    if ctx.review_mode == "off" and decision is None:
        return dispatch(tool, args, ctx)
    try:
        ctx.private_dir.mkdir(mode=0o700, exist_ok=True)
        with _workspace_lock(ctx.private_dir), AnchoredDirectory.open(ctx.private_dir) as directory:
            state = load(ctx.private_dir)
            item = state["pending"]
            if decision is None and (item or (tool == "pe_export_package" and not state["cohort"])):
                return _error(REQUIRED if item else REFUSED)
            action = decision and decision.get("action")
            if decision is not None:
                if (not item or item["context"] != _scope(ctx) or decision.get("digest") != canonical_sha256(item)
                        or (action != "cancel" and item["expires"] <= time())):
                    raise ValueError
                tool, args, _ = item["call"]
                keys = {"action", "digest"}
                if action == "edit" and decision.keys() == keys | {"changes"}:
                    edits = decision["changes"]
                    if not isinstance(edits, dict) or not edits or (item["kind"] == "cohort" and edits.keys() != {"population"}) or args | edits == args:
                        raise ValueError
                    args = args | edits
                elif action not in {"confirm", "cancel"} or decision.keys() != keys:
                    raise ValueError
            approved = item if action == "confirm" else None
            token = active.set((state, approved))
            try:
                result = {"status": "ok", "guard": "passed"} if action == "cancel" else dispatch(tool, args, ctx)
            finally:
                active.reset(token)
            if state["pending"] is item:
                if approved and result["status"] == "ok":
                    if item["kind"] == "export":
                        for path in result["files"]:
                            with _open_artifact(ctx.workspace, path) as handle:
                                item["files"][path] = hashlib.file_digest(handle, "sha256").hexdigest()
                    state[item["kind"]] = item
                if approved or action == "cancel":
                    state["pending"] = None
            else:
                state["export"] = None
                if state["pending"]["kind"] == "cohort":
                    state["cohort"] = None
                if approved:
                    result = _error(REFUSED)
            if item or state["pending"]:
                raw = json.dumps(state, allow_nan=False).encode()
                if len(raw) > 262144:
                    raise ValueError
                directory.replace_bytes(STATE, raw)
            return result
    except (*_ERRORS, AttributeError):
        return _error(REFUSED)


def _error(code):
    return dict(refusal(code).model_dump(), guard="passed" if code == REQUIRED else "blocked")


def pending(folder):
    try:
        item = load(folder)["pending"]
        return item["display"] | {"digest": canonical_sha256(item), "kind": item["kind"]} if item else None
    except _ERRORS:
        return {"error_code": REFUSED}


def permits(folder, name, digest):
    try:
        state = load(folder)
        return not state["pending"] and (state["export"] or {}).get("files", {}).get(name) == digest
    except (*_ERRORS, AttributeError):
        return False
