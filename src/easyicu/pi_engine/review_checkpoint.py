"""Host-owned pause and resume for native PI research calls."""

import json
import math
import time
from contextvars import ContextVar
from dataclasses import replace
from uuid import uuid4

from easyicu.research_agent.authority.filesystem import (
    AnchoredDirectory,
    AuthorityFilesystemError,
)
from easyicu.research_agent.canonical_json import canonical_sha256

from .contracts import ToolResult
from .guard import guard_output

REQUIRED = "pi_review_required"
REFUSED = "pi_review_refused"
OUTPUTS = ("ZIP", "figures", "tables", "manuscript")
_STATE = "clinical_review.json"
_LIMIT = 262144
_active = ContextVar("clinical_review", default=False)


def refusal(code=REFUSED):
    return ToolResult(status="error", error_code=code, summary="Clinician review is required.")


def load(folder):
    with AnchoredDirectory.open(folder) as directory:
        if directory.is_absent(_STATE):
            return {}
        with directory.open_regular(_STATE) as handle:
            state = json.loads(handle.read(_LIMIT + 1))
    if not isinstance(state, dict) or set(state) != {"scope", "cohort", "export"}:
        raise ValueError(REFUSED)
    for item in (state["cohort"], state["export"]):
        if item is not None and (
            item["phase"] not in {"pending", "approved", "done"}
            or item["digest"] != canonical_sha256(item["proposal"])
        ):
            raise ValueError(REFUSED)
    return state


def _save(folder, state):
    raw = json.dumps(state, allow_nan=False).encode()
    if len(raw) > _LIMIT:
        raise ValueError(REFUSED)
    with AnchoredDirectory.open(folder) as directory:
        directory.replace_bytes(_STATE, raw)


def _state(ctx):
    scope = canonical_sha256([ctx.session_id, ctx.run_id, dict(ctx.source), ctx.config.model_dump(mode="json")])
    state = load(ctx.private_dir) or {"scope": scope, "cohort": None, "export": None}
    if state["scope"] != scope:
        raise ValueError(REFUSED)
    return state


def pending(state):
    return next(((kind, state[kind]) for kind in ("cohort", "export")
                 if state.get(kind) and state[kind]["phase"] != "done"), (None, None))


def offer(ctx, kind, tool, arguments, binding, display):
    if not _active.get():
        return None
    state = _state(ctx)
    if kind == "export" and (state["cohort"] or {}).get("phase") != "done":
        return refusal()
    current = state[kind]
    candidate = {"tool": tool, "arguments": arguments, "binding": canonical_sha256(binding)}
    if current and current["expires"] > time.time() and current["phase"] in {"approved", "done"}:
        if all(current["proposal"][key] == value for key, value in candidate.items()):
            return None
    config = ctx.config.model_copy(update={"round_to": math.lcm(10, ctx.config.round_to)})
    screened, status = guard_output({"data": display}, replace(ctx, config=config))
    if status == "blocked":
        return refusal()
    proposal = candidate | {"revision": uuid4().hex, "display": screened["data"]}
    state[kind] = {"proposal": proposal, "digest": canonical_sha256(proposal),
                   "phase": "pending", "expires": time.time() + 86400}
    if kind == "cohort":
        state["export"] = None
    _save(ctx.private_dir, state)
    return refusal(REQUIRED)


def _run(ctx, dispatch, tool, arguments):
    token = _active.set(True)
    try:
        return dispatch(tool, arguments, ctx)
    finally:
        _active.reset(token)


def transact(ctx, dispatch, tool=None, arguments=None, *, decision=None):
    from .tools_results import _workspace_lock

    if ctx.private_dir is None:
        return dispatch(tool, arguments, ctx) if decision is None else refusal().model_dump()
    try:
        with _workspace_lock(ctx.private_dir):
            state = _state(ctx)
            kind, item = pending(state)
            if decision is None:
                if item:
                    return dict(refusal(REQUIRED).model_dump(), guard="passed")
                return _run(ctx, dispatch, tool, arguments)
            if not item or not isinstance(decision, dict) or decision.get("digest") != item["digest"] or item["expires"] <= time.time():
                raise ValueError(REFUSED)
            proposal = item["proposal"]
            action = decision.get("action")
            args = proposal["arguments"]
            if action == "confirm" and decision.keys() == {"action", "digest"}:
                item["phase"] = "approved"
                _save(ctx.private_dir, state)
            elif action == "edit" and decision.keys() == {"action", "digest", "changes"} and item["phase"] == "pending":
                changes = decision["changes"]
                if not isinstance(changes, dict) or not changes or (kind == "cohort" and changes.keys() != {"population"}):
                    raise ValueError(REFUSED)
                args = args | changes
                if args == proposal["arguments"]:
                    raise ValueError(REFUSED)
            else:
                raise ValueError(REFUSED)
            result = _run(ctx, dispatch, proposal["tool"], args)
            state = _state(ctx)
            if result["status"] == "ok" and state[kind]["digest"] == item["digest"]:
                state[kind]["phase"] = "done"
                _save(ctx.private_dir, state)
            elif state[kind]["digest"] == item["digest"]:
                item["phase"] = "pending"
                _save(ctx.private_dir, state)
            elif action == "confirm":
                return dict(refusal().model_dump(), guard="blocked")
            return result
    except (AuthorityFilesystemError, OSError, ValueError, KeyError, TypeError, RecursionError):
        return dict(refusal().model_dump(), guard="blocked")


def cohort_display(definitions, exact):
    # Suppress every differing denominator when a small exclusion could be
    # recovered by subtracting any pair of displayed flow rows.
    counts = ("n_before", "n_excluded", "n_remaining")
    return {"definition": definitions, "flow": {
        "columns": ["step", *counts],
        "rows": [[row["step"], *(row[key] for key in counts)] for row in exact],
    }, "outputs": list(OUTPUTS)}


