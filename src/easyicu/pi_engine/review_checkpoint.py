"""Private authority for clinician approval of native research calls."""

import json
from contextvars import ContextVar
from dataclasses import replace
from math import lcm
from time import time
from uuid import uuid4

from easyicu.research_agent.authority.filesystem import (
    AnchoredDirectory,
    AuthorityFilesystemError,
)
from easyicu.research_agent.canonical_json import canonical_sha256

from .contracts import EngineConfig, ToolContext, ToolResult
from .guard import guard_output

REQUIRED, REFUSED = "pi_review_required", "pi_review_refused"
OUTPUTS = ["ZIP", "figures", "tables", "manuscript"]
STATE = "clinical_review.json"
active = ContextVar("clinical_review", default=None)


def refusal(code=REFUSED):
    return ToolResult(
        status="error", error_code=code, summary="Clinician review is required."
    )


def load(folder):
    from .tools_results import _open_artifact

    try:
        with _open_artifact(folder, STATE) as handle:
            return json.loads(handle.read(262145))
    except FileNotFoundError:
        return {"pending": None, "cohort": None, "export": None}


def offer(ctx, kind, tool, args, binding, display=None):
    state, approved = active.get()
    call = [tool, args, canonical_sha256(binding)]
    if approved and approved["call"] == call:
        return None
    if display is None:
        display = state["cohort"]["display"]
    else:
        config = ctx.config.model_copy(update={"round_to": lcm(10, ctx.config.round_to)})
        guarded, status = guard_output({"data": display}, replace(ctx, config=config))
        if status == "blocked":
            return refusal()
        display = guarded["data"]
    state["pending"] = {
        "kind": kind,
        "call": call,
        "display": display,
        "context": _scope(ctx),
        "expires": int(time()) + 86400,
        "revision": uuid4().hex,
    }
    return refusal(REQUIRED)


def _scope(ctx):
    return [
        ctx.session_id,
        ctx.run_id,
        dict(ctx.source),
        ctx.config.model_dump(mode="json"),
        str(ctx.workspace),
        str(ctx.private_dir),
    ]


def transact(ctx, dispatch, tool=None, args=None, *, decision=None):
    from .tools_results import _workspace_lock

    if ctx.private_dir is None and decision is None:
        return dispatch(tool, args, ctx)
    try:
        ctx.private_dir.mkdir(mode=0o700, exist_ok=True)
        with (
            _workspace_lock(ctx.private_dir),
            AnchoredDirectory.open(ctx.private_dir) as directory,
        ):
            state = load(ctx.private_dir)
            item = state["pending"]
            approved = None
            if decision is not None:
                if (
                    not isinstance(decision, dict)
                    or not item
                    or item["context"] != _scope(ctx)
                    or item["expires"] <= time()
                    or decision.get("digest") != canonical_sha256(item)
                ):
                    raise ValueError
                tool, args, _ = item["call"]
                match decision:
                    case {"action": "confirm", "digest": _} if len(decision) == 2:
                        approved = item
                    case {
                        "action": "edit",
                        "digest": _,
                        "changes": dict() as edits,
                    } if len(decision) == 3:
                        if (
                            not edits
                            or (
                                item["kind"] == "cohort"
                                and edits.keys() != {"population"}
                            )
                            or args | edits == args
                        ):
                            raise ValueError
                        args = args | edits
                    case _:
                        raise ValueError
            elif item or (tool == "pe_export_package" and not state["cohort"]):
                return dict(
                    refusal(REQUIRED if item else REFUSED).model_dump(), guard="passed"
                )
            token = active.set((state, approved))
            try:
                result = dispatch(tool, args, ctx)
            finally:
                active.reset(token)
            if approved and state["pending"] is item and result["status"] == "ok":
                state[item["kind"]] = item
                state["pending"] = None
            if (
                state["pending"] is not item
                and (state["pending"] or {}).get("kind") == "cohort"
            ):
                state.update(cohort=None, export=None)
            if item or state["pending"]:
                raw = json.dumps(state, allow_nan=False).encode()
                if len(raw) > 262144:
                    raise ValueError
                directory.replace_bytes(STATE, raw)
            if approved and state["pending"] is not None:
                return dict(refusal().model_dump(), guard="blocked")
            return result
    except (
        AuthorityFilesystemError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        return dict(refusal().model_dump(), guard="blocked")


def card(folder):
    item = load(folder)["pending"]
    return (
        item["display"] | {"digest": canonical_sha256(item), "kind": item["kind"]}
        if item
        else None
    )


def operator(folder, decision=None):
    """Read a guarded card or resume its exact call from the host filesystem."""
    from pathlib import Path
    from .receipts import dispatch_unpaused

    try:
        folder = Path(folder).absolute()
        if decision is None:
            return card(folder)
        session, run, source, config, work, _ = load(folder)["pending"]["context"]
        work = Path(work)
        ctx = ToolContext(
            session,
            run,
            work,
            source,
            EngineConfig.model_validate(config),
            work / "guard_log.jsonl",
            private_dir=folder,
        )
        return {
            "code": transact(ctx, dispatch_unpaused, decision=decision).get(
                "error_code"
            )
        }
    except (AuthorityFilesystemError, OSError, ValueError, KeyError, TypeError):
        return {"code": REFUSED}
