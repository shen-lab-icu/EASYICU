"""Receipt-bound discovery drafts for the existing Pi register and freeze tools."""

import hashlib
import json
import os
import re
from secrets import token_hex

from easyicu.databases.profiles import get_database_profile

from .contracts import ToolResult
from .guard import guard_output
from .review_checkpoint import plan_authority_available
from .tools_results import _open_artifact, _workspace_lock, _write_artifact
from .workspace import atomic_write

PREFIX = "handoff-"
_HANDLE = re.compile(r"handoff-([g-v]{16})-([g-v]{20})-([a-c])")
_LETTERS = str.maketrans("0123456789abcdef", "ghijklmnopqrstuv")
_LIMIT = 1 << 20


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _label(value, size):
    return _hash(value)[:size].translate(_LETTERS)


def _database(name):
    profile = get_database_profile(name)
    return profile.parent_key or profile.key


def _scope(ctx):
    database = get_database_profile(ctx.source.get("database", "")).key
    path = os.path.abspath(value) if (value := ctx.source.get("path")) else ""
    coordinates = [ctx.session_id, ctx.run_id, database, path]
    return _hash(json.dumps(coordinates).encode())


def project_candidate(dry, row, database, quote_ok):
    """Map only the unique concept roles from the same triage source snapshot."""
    identity = row.literature_idea_id
    matches = [
        item
        for item in dry.executable_candidates
        if item.literature_idea_id == identity
        and item.executable_candidate_id == row.executable_candidate_id
        and item.source_snapshot_id == row.source_snapshot_id
        and item.citation_key == row.citation_key
        and item.source_quote == row.gap_evidence_quote
    ]
    entry = {"candidate": identity, "state": "blocked"}
    duplicates = sum(
        item.literature_idea_id == identity for item in dry.discovery_records
    )
    if len(matches) > 1 or duplicates > 1:
        return entry | {"state": "ambiguous"}
    if not identity.strip() or not quote_ok or row.go_no_go != "recommend":
        return entry
    if not matches or row.feasibility_tier not in {None, "executable"}:
        return entry
    selected = matches[0]
    if not selected.executable or selected.analysis_family != row.analysis_family:
        return entry
    exposure, outcome = (
        selected.resolved_predictor_concept,
        selected.resolved_outcome_concept,
    )
    concepts = selected.resolved_analysis_concepts
    covariates = []
    if concepts:
        if exposure or outcome or concepts != row.resolved_analysis_concepts:
            return entry
        outcome, *covariates = concepts
    elif not exposure or row.resolved_analysis_concepts:
        return entry
    keys = [key for key in (exposure, outcome, *covariates) if key is not None]
    distinct = len(set(keys)) == len(keys)
    if not outcome or not distinct or any(not key.strip() for key in keys):
        return entry
    draft = {
        "discovery_db": database,
        "kind": "descriptive" if concepts else "discovery",
        "exposure": {"key": exposure} if exposure else None,
        "outcome": {"key": outcome},
        "covariates": covariates,
    }
    return entry | {"state": "ready", "draft": draft}


def publish(ctx, request, evidence, candidates):
    """Publish the evidence and replace the receipt for this request only."""
    evidence_path = f"results/ideas/{request}.json"
    content = (json.dumps(evidence, indent=2) + "\n").encode()
    if not plan_authority_available(ctx):
        atomic_write(ctx.workspace / evidence_path, content.decode())
        return {}
    with _workspace_lock(ctx.workspace):
        _write_artifact(ctx.workspace, evidence_path, content)
        try:
            scope = _scope(ctx)
        except KeyError:
            return {}
        slot = _label(request.encode(), 16)
        receipt = json.dumps(
            {
                "nonce": token_hex(16),
                "scope": scope,
                "evidence": evidence_path,
                "sha256": _hash(content),
                "candidates": candidates,
            }
        ).encode()
        _write_artifact(ctx.private_dir, f"discovery_candidates/{slot}.json", receipt)
    handoffs = {}
    for letter, row in zip("abc", candidates, strict=False):
        version = _label(receipt + letter.encode(), 20)
        handoffs[row["candidate"]] = f"{PREFIX}{slot}-{version}-{letter}"
    return {"handoffs": handoffs, "next_tool": "pe_idea_register"} if handoffs else {}


def _read(root, path):
    with _open_artifact(root, path) as handle:
        payload = handle.read(_LIMIT + 1)
    if len(payload) > _LIMIT:
        raise ValueError("Oversized discovery receipt.")
    return payload


def _load(ctx, idea, *, binding=None):
    match = _HANDLE.fullmatch(idea)
    if not match or not plan_authority_available(ctx):
        return None, "stale" if match else "invalid"
    slot, version, letter = match.groups()
    try:
        raw = _read(ctx.private_dir, f"discovery_candidates/{slot}.json")
        if _label(raw + letter.encode(), 20) != version:
            return None, "stale"
        receipt = json.loads(raw)
        row = receipt["candidates"]["abc".index(letter)]
        if receipt["scope"] != _scope(ctx):
            return None, "stale"
        if receipt["sha256"] != _hash(_read(ctx.workspace, receipt["evidence"])):
            return None, "stale"
        if row["state"] != "ready":
            return None, row["state"]
        draft = row["draft"]
        draft["discovery_db"] = _database(draft["discovery_db"])
        if _database(ctx.source["database"]) != draft["discovery_db"]:
            return None, "blocked"
        if binding is not None:
            binding.update(
                idea_id=idea,
                scope=receipt["scope"],
                source=receipt["evidence"],
                source_digest=receipt["sha256"],
                claim_ceiling="descriptive" if draft["kind"] == "descriptive" else "exploratory",
                limits="No confirmatory, causal, or transportability claim.",
            )
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        return None, "stale"
    return {"idea_id": idea, **draft}, None


def _refuse(state):
    return ToolResult(
        status="error",
        error_code=f"discovery_candidate_{state}",
        summary=f"Discovery candidate is {state}.",
    )


def _acceptance(idea):
    return f"discovery_candidates/{idea}.accepted"


def accept(ctx, idea):
    draft, state = _load(ctx, idea)
    if state:
        return _refuse(state)
    result = ToolResult(
        status="ok",
        summary="Prepared a discovery protocol draft. Freeze it explicitly.",
        data={"draft": draft, "next_tool": "pe_spec_freeze"},
    )
    _, verdict = guard_output(result.model_dump(mode="json"), ctx)
    if verdict != "passed":
        return _refuse("blocked")
    _write_artifact(ctx.private_dir, _acceptance(idea), b"accepted")
    return result


def validate_freeze(ctx, spec, *, binding=None):
    draft, state = _load(ctx, spec.idea_id, binding=binding)
    if state:
        return _refuse(state)
    try:
        accepted = _read(ctx.private_dir, _acceptance(spec.idea_id)) == b"accepted"
    except (OSError, ValueError):
        accepted = False
    if not accepted:
        return _refuse("unaccepted")
    if draft["exposure"] is not None:
        del draft["covariates"]
    actual = spec.model_dump(mode="json", include=set(draft), exclude_defaults=True)
    actual.setdefault("exposure", None)
    if "covariates" in draft:
        draft["covariates"] = [{"key": key} for key in draft["covariates"]]
    if actual != draft:
        return _refuse("changed")
    exposure = draft["exposure"]
    if any(
        endpoint.outcome.model_dump(mode="json", exclude_defaults=True) != draft["outcome"]
        or endpoint.exposure != (exposure["key"] if exposure else None)
        for endpoint in spec.endpoints or ()
        if endpoint.priority == "primary"
    ):
        return _refuse("changed")
    return None
