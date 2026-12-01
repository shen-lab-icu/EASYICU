"""Private authority for clinician approval of native research calls."""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import replace
from math import lcm
from pathlib import Path, PurePosixPath
from time import time
from uuid import uuid4

from easyicu import export_publication as publication
from easyicu.concept import definition_identity as definitions
from easyicu.research_agent.authority.filesystem import (
    AnchoredDirectory,
    AuthorityFilesystemError,
)
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_bytes

from . import cohort_membership
from .contracts import ToolResult
from .guard import _reject_constant, _unique_pairs, guard_output

REQUIRED, REFUSED = "pi_review_required", "pi_review_refused"
CANCELLED = {"status": "error", "error_code": "review_cancelled"}
STATE = "clinical_review.json"
PROVIDER_CONTEXT = "review_provider_context.json"
active = ContextVar("clinical_review", default=None)
_INVALID = (
    AuthorityFilesystemError,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    RecursionError,
)


class PlanLockIntegrityError(ValueError):
    """The live frozen spec lacks matching private authority."""


def plan_authority_available(ctx):
    try:
        private, workspace = ctx.private_dir.resolve(), ctx.workspace.resolve()
        with AnchoredDirectory.open(ctx.private_dir):
            return (
                private == ctx.private_dir.absolute()
                and not private.is_relative_to(workspace)
                and not workspace.is_relative_to(private)
            )
    except _INVALID + (RuntimeError,):
        return False


def load(folder):
    from .tools_results import _open_artifact

    try:
        with _open_artifact(folder, STATE) as handle:
            raw = handle.read(262145)
    except FileNotFoundError:
        return dict(pending=None, cohort=None, export=None, memberships={})
    state = json.loads(
        raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
    )
    if (
        len(raw) > 262144
        or not isinstance(state, dict)
        or state.keys() - {"memberships"} != {"pending", "cohort", "export"}
        or not isinstance(state.setdefault("memberships", {}), dict)
    ):
        raise ValueError("Invalid review state.")
    for item in (state["pending"], state["cohort"], state["export"]):
        if item is not None and type(item["expires"]) is not int:
            raise ValueError("Invalid review expiry.")
    canonical_sha256(state)
    return state


def _source_digest(path):
    from .tools_data import _input_members
    from .tools_results import _open_artifact
    from .validators import _read

    if not path:
        return None
    root = Path(path)
    files = {}
    for name, _, _ in _input_members(root):
        with _open_artifact(root, name) as handle:
            files[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    manifests = {publication.NATIVE_MANIFEST, publication.LEGACY_MANIFEST}
    manifests.update(publication.SOURCE_PREPARATION_MANIFESTS)
    members = {key: files[key] for key in files.keys() - manifests}
    for name in files.keys() & manifests:
        if name in publication.SOURCE_PREPARATION_MANIFESTS:
            # A prepared (converted) source proves itself by its own receipt; its bytes stay in the digest.
            publication._validate_source_receipts(root)
            continue
        raw = _read(root, name)
        declaration = json.loads(raw, object_pairs_hook=_unique_pairs)
        records = publication.manifest_member_records(declaration)
        expected = {key: rec[0] if rec else None for key, rec in records.items()}
        if sidecar := declaration.get("column_metadata"):
            if files[sidecar["file"]] != sidecar["sha256"]:
                raise ValueError
            expected.setdefault(sidecar["file"], sidecar["sha256"])
        if not records or files[name] != sha256_bytes(raw) or expected != members:
            raise ValueError
    return canonical_sha256(files)


def _scope(ctx):
    config = ctx.config.model_dump_json()
    paths = (ctx.workspace, ctx.private_dir, ctx.literature_packet, ctx.skills_dir)
    scope = [ctx.session_id, ctx.run_id, dict(ctx.source), config, *map(str, paths)]
    code = definitions._code_digest(definitions._package_root())
    dictionary = definitions._packaged_dictionary_fingerprint.__wrapped__()
    return canonical_sha256([scope, _source_digest(ctx.source.get("path")), dictionary, code])


def offer(ctx, kind, tool, args, binding, display, files=None, *, membership=None):
    state, approved = active.get()
    call = [tool, args, canonical_sha256(binding)]
    if approved and kind == "cohort":
        try:
            context = _scope(ctx)
            if ctx.source.get("binding") == "evaluator_snapshot":
                from .tools_data import _profile, bind_snapshot

                entry = bind_snapshot(ctx.source["snapshot_id"], _profile(ctx).schema_database)
                if canonical_sha256(entry.model_dump()) != ctx.source["registry_entry_sha256"]:
                    return cohort_membership.refusal()
        except _INVALID:
            return cohort_membership.refusal()
    else:
        context = approved["context"] if approved else _scope(ctx)
    if kind == "cohort":
        if membership is None:
            return cohort_membership.refusal()
        prior = state["memberships"].get(membership["path"])
        previous_build = prior and tool == "pe_data_build_table" and (
            prior["frozen"] or prior["membership"]["selector"] == membership["selector"]
        )
        if any(
            expected
            and (expected.get("membership") != membership or expected["context"] != context)
            for expected in (approved, prior if previous_build else None)
        ):
            return cohort_membership.refusal()
    if approved and approved["call"] == call:
        return None
    if kind == "cohort":
        config = ctx.config.model_copy(
            update={"round_to": lcm(10, ctx.config.round_to)}
        )
        guarded, status = guard_output({"data": display}, replace(ctx, config=config))
        if status == "blocked":
            return _result(REFUSED)
        display = guarded["data"]
    item = dict(kind=kind, call=call, display=display, files=files or {})
    if membership is not None:
        item["membership"] = membership
    state["pending"] = dict(
        item, context=context, expires=int(time()) + 86400, revision=uuid4().hex
    )
    return _result(REQUIRED)


def _result(code):
    return ToolResult(
        status="error", error_code=code, summary="Clinician review is required."
    )


def _artifact_digest(workspace, path):
    from .tools_results import _open_artifact

    with _open_artifact(workspace, path) as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _extension_table_paths(ctx, args):
    from pydantic import ValidationError

    from .methods_ext import registry
    from .methods_ext._survival_table_binding import resolve_build_table

    try:
        call = registry._Params.model_validate(args)
        if call.introspection:
            return
        methods, _ = registry.discover()
        if (method := methods.get(call.method)) is None:
            return
        params = method.params_model.model_validate(
            call.params, context={"min_cell": ctx.config.min_cell}
        )
    except ValidationError:
        return  # Dispatch reports the schema error.
    for field in (
        "table_path", "training_table_path", "frozen_path", "trajectory_path", "followup_path"
    ):
        if isinstance(path := getattr(params, field, None), str):
            if field == "table_path" and path.startswith("build-"):
                path = resolve_build_table(ctx, path)
            if path:
                yield path


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _analysis_handoff(ctx, state, tool, args):
    latest_files = (state["cohort"] or {}).get("files", {})
    approvals = state["memberships"]
    if not (approvals or latest_files) or not isinstance(args, Mapping):
        return
    paths = (
        _extension_table_paths(ctx, args)
        if tool == "pe_methods_ext"
        else (args.get("table_path"),)
    )
    scope = None
    try:
        for path in {PurePosixPath(path).as_posix() for path in paths if isinstance(path, str)}:
            if path not in approvals and path not in latest_files:
                continue
            approval = approvals[path]
            membership = approval["membership"]
            if not (
                membership["path"] == path
                and _valid_digest(membership["selector"])
                and _valid_digest(membership["digest"])
                and approval["artifact"]
            ):
                break
            scope = scope or _scope(ctx)
            if (
                approval["context"] != scope
                or approval["artifact"] != _artifact_digest(ctx.workspace, path)
            ):
                break
        else:
            return
    except _INVALID:
        pass
    return dict(cohort_membership.refusal().model_dump(), guard="blocked")


def _record_membership(state, item):
    if item["kind"] != "cohort":
        return
    membership = item["membership"]
    path = membership["path"]
    prior = state["memberships"].get(path) or {}
    frozen = item["call"][0] == "pe_spec_freeze" or prior.get("frozen", False)
    artifact = item["files"].get(path)
    if artifact is None and prior.get("membership") == membership and prior["context"] == item["context"]:
        artifact = prior["artifact"]
    state["memberships"][path] = dict(
        context=item["context"], membership=membership, frozen=frozen, artifact=artifact
    )


def transact(ctx, tool=None, args=None, *, decision=None, before_dispatch=None):
    from . import finding_review
    from .discovery_safeguards import assert_plan_lock_byte_identity
    from .receipts import dispatch_unpaused as dispatch
    from .tools_results import _workspace_lock

    if ctx.review_mode == "off" or (
        tool == "pe_spec_freeze" and not plan_authority_available(ctx)
    ):
        return dispatch(tool, args, ctx)
    try:
        ctx.private_dir.mkdir(mode=0o700, exist_ok=True)
        with (
            _workspace_lock(ctx.private_dir),
            AnchoredDirectory.open(ctx.private_dir) as directory,
        ):
            state = load(ctx.private_dir)
            item = state["pending"]
            action = None
            if decision is not None:
                action = decision["action"]
                if (
                    not item
                    or decision["digest"] != canonical_sha256(item)
                ):
                    raise ValueError
                if finding_review.stop_selected(decision):
                    if item["kind"] != "finding":
                        raise ValueError
                    decision = {"action": "cancel", "digest": decision["digest"]}
                    action = "cancel"
                tool, args, _ = item["call"]
                if action != "cancel":
                    if item["expires"] <= time() or item["context"] != _scope(ctx):
                        raise ValueError
                    retry = (args["idea_id"], None) if tool == "pe_spec_freeze" else None
                    try:
                        assert_plan_lock_byte_identity(ctx, retry=retry)
                    except PlanLockIntegrityError:
                        if action != "confirm" or len(decision) != 2:
                            raise
                        return dict(
                            ToolResult(
                                status="error",
                                error_code="plan_lock_mismatch",
                                summary="Frozen plan lock failed integrity verification.",
                            ).model_dump(),
                            guard="blocked",
                        )
                if item["kind"] == "finding" and action != "cancel":
                    args = args | finding_review.amend(item, decision)
                elif action == "edit" and len(decision) == 3:
                    edits = decision["changes"]
                    if item["kind"] == "cohort" and edits.keys() != {"population"}:
                        raise ValueError
                    if args | edits == args:
                        raise ValueError
                    args = args | edits
                elif action not in {"confirm", "cancel"} or len(decision) != 2:
                    raise ValueError
            elif item or (tool == "pe_export_package" and not state["cohort"]):
                return dict(
                    _result(REQUIRED if item else REFUSED).model_dump(), guard="passed"
                )
            if isinstance(tool, str) and tool.startswith("pe_methods_") and (
                refusal := _analysis_handoff(ctx, state, tool, args)
            ):
                return refusal
            if tool == "pe_export_package" and action != "cancel":
                try:
                    files = state["cohort"]["files"]
                    if not files or files != {
                        path: _artifact_digest(ctx.workspace, path) for path in files
                    }:
                        raise ValueError
                except _INVALID:
                    state.update(pending=None, export=None)
                    directory.replace_bytes(
                        STATE, json.dumps(state, allow_nan=False).encode()
                    )
                    raise
            if action is not None and before_dispatch is not None:
                before_dispatch()
            approved = item if action == "confirm" else None
            token = active.set((state, approved))
            try:
                result = (
                    dict(status="ok")
                    if action == "cancel"
                    else dispatch(tool, args, ctx)
                )
                if state["pending"] is item and action not in {"cancel", "confirm"}:
                    result = finding_review.offer(ctx, tool, args, result, state) or result
            finally:
                active.reset(token)
            if state["pending"] is not item:
                state["export"] = None
                if state["pending"]["kind"] == "cohort":
                    # Keep legacy approvals proof-required across later reviews.
                    for path in (state["cohort"] or {}).get("files", {}):
                        if path.startswith("tables/") and path.endswith(".parquet"):
                            state["memberships"].setdefault(path, None)
                    state["cohort"] = None
                if approved:
                    result = dict(_result(REFUSED).model_dump(), guard="blocked")
            elif approved or action == "cancel" or (action == "edit" and item["kind"] == "finding"):
                if approved and result["status"] == "ok":
                    item["files"].update(
                        (path, _artifact_digest(ctx.workspace, path))
                        for path in result["files"]
                    )
                    _record_membership(state, item)
                    state[item["kind"]] = item
                state["pending"] = None
            if item or state["pending"]:
                directory.replace_bytes(
                    STATE, json.dumps(state, allow_nan=False).encode()
                )
            return result
    except _INVALID:
        return dict(_result(REFUSED).model_dump(), guard="blocked")


def save_provider_context(folder, messages, call_id):
    with suppress(*_INVALID):
        if not (isinstance(messages, list) and messages and isinstance(call_id, str) and call_id.strip()):
            return None
        body = dict(messages=messages, tool_call_id=call_id)
        digest = canonical_sha256(body)
        payload = json.dumps(dict(body, digest=digest), ensure_ascii=False).encode()
        if len(payload) <= 262144:
            with AnchoredDirectory.open(folder) as directory:
                directory.replace_bytes(PROVIDER_CONTEXT, payload)
            return digest


def load_provider_context(folder):
    from .tools_results import _open_artifact

    try:
        with _open_artifact(folder, PROVIDER_CONTEXT) as handle:
            if os.fstat(handle.fileno()).st_mode & 0o777 != 0o600:
                return None
            raw = handle.read(262145)
        if len(raw) > 262144:
            return None
        payload = json.loads(
            raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
        )
        digest = payload.pop("digest")
        fields = {"messages", "tool_call_id"}
        if payload.keys() == fields and digest == canonical_sha256(payload):
            return dict(payload, digest=digest)
    except _INVALID:
        return None


def valid_provider_context(folder, digest):
    saved = load_provider_context(folder)
    return saved is not None and saved["digest"] == digest


def pending(folder, *, after=float("-inf")):
    try:
        if (item := load(folder)["pending"]) and item["expires"] > after:
            display = item["display"]
            if item["kind"] == "cohort" and item["call"][0] == "pe_spec_freeze":
                display = dict(display, method_tool=item["call"][1]["method"]["tool"])
            return dict(
                display,
                digest=canonical_sha256(item),
                kind=item["kind"],
                tool=item["call"][0],
            )
    except _INVALID:
        return {"error_code": REFUSED}


def permits(folder, name, digest):
    try:
        state = load(folder)
        if not digest or state["pending"]:
            return False
        if export := state["export"]:
            return export["files"].get(name) == digest
        from .state_upgrade import inspect

        run = folder.parent.parent / folder.name
        return inspect(run, artifact=(name, digest)) == {"error_code": None}
    except _INVALID:
        return False
