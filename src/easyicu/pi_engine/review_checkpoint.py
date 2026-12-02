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
from .contracts import ENDPOINT_LABELS, Estimate, ToolResult
from .guard import _reject_constant, _unique_pairs, guard_output

REQUIRED, REFUSED = "pi_review_required", "pi_review_refused"
INPUT_MISMATCH = "pi_run_input_mismatch"
CANCELLED = {"status": "error", "error_code": "review_cancelled"}
STATE = "clinical_review.json"
PREPARED_APPROVAL = "clinical_review_prepared.json"
INPUT_SEAL_MARKER = "receipts/.run_input_approved"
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


class RunInputIntegrityError(PlanLockIntegrityError):
    """The approved native run inputs no longer match their seal."""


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
        or state.keys() - {"memberships", "input_seal"} != {"pending", "cohort", "export"}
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


def _scope(ctx, *, replay=False, source_digest=...):
    config = ctx.config.model_dump_json()
    paths = (ctx.workspace, ctx.private_dir, ctx.literature_packet, ctx.skills_dir)
    source = dict(ctx.source)
    if path := source.get("path"):
        source["path"] = str(Path(path).absolute())
    scope = [ctx.session_id, ctx.run_id, source, config, *map(str, paths)]
    if replay:
        scope = [source, *map(str, paths[:2])]
    code = definitions._code_digest(definitions._package_root())
    dictionary = definitions._packaged_dictionary_fingerprint.__wrapped__()
    if source_digest is ...:
        source_digest = _source_digest(ctx.source.get("path"))
    return canonical_sha256([scope, source_digest, dictionary, code])


def offer(ctx, kind, tool, args, binding, display, files=None, *, membership=None):
    state, approved, _ = active.get()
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


def _artifact_digest(workspace, path, staged=None):
    from .tools_results import _open_artifact

    if staged and path in staged:
        return sha256_bytes(bytes.fromhex(staged[path]))
    with _open_artifact(workspace, path) as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _recorded_estimate(value, minimum):
    tags = (f"<{minimum}", "suppressed")
    counts = {key: None for key in ("n", "events") if value.get(key) in tags}
    if counts:
        # The output guard strips measurements and their metadata from suppressed rows.
        keys = set("id model_id label supported unsupported_reason n events".split())
        if value.keys() - keys - set(ENDPOINT_LABELS):
            raise ValueError
        if value["supported"] or value["unsupported_reason"] != "small_cell":
            raise ValueError
        value = value | counts | {"measure": "", "method": ""}
    return Estimate.model_validate(value, strict=True, context={"min_cell": minimum})


_ADVISORY_METHODS = {
    "pe_methods_competing_risks",
    "pe_methods_missing_data",
    "pe_methods_ipw_missing",
    "pe_methods_multiple_testing",
}
_ANALYSIS_FIELDS = {"analyses", "advisory_bindings", "advisory_methods"}


def _recorded_entry(field, entry, minimum, tools, historical=False):
    from .receipts import endpoint_labels
    from .tools_results import _figure_path, _safe_files

    match field, entry:
        case "run", {"tools_called": list(calls)}:
            return all(_recorded_entry("call", call, minimum, tools) for call in calls)
        case "call", {"tool": str(tool), "ts": str(stamp), "guard_status": str(status)}:
            return (
                (tool == "unknown_tool" or tool in tools)
                and bool(stamp.strip())
                and status in {"passed", "redacted", "blocked"}
            )
        case "advisory_methods", str(tool):
            return tool in _ADVISORY_METHODS and tool in tools
        case "advisory_bindings", {"tool": str(tool), **labels}:
            return (
                tool in _ADVISORY_METHODS & tools
                and bool(labels)
                and labels == endpoint_labels(labels)
            )
        case "analyses", {"tool": str(tool)} if tool in tools:
            pass
        case _:
            return False
    figures = entry.get("files", [])
    labels = {key: entry[key] for key in ENDPOINT_LABELS if key in entry}
    if not _safe_files(figures) or labels != endpoint_labels(labels):
        return False
    for path in figures:
        _figure_path(path)
    if tool == "pe_sandbox_run_python":
        allowed = {"tool", "sandbox_script", "files", "figure_spec_hash"}
        script = entry.get("sandbox_script", None if historical else False)
        return entry.keys() <= allowed and isinstance(script, (str, type(None)))
    if historical and not {"recorded_at", "builder_definition_count"} & entry.keys():
        entry = {"effective_arguments": {}, "recorded_at": "legacy", "builder_definition_count": 0} | entry
    match entry:
        case {"tool": str(), "estimates": list(), "recorded_at": str()}:
            count = entry["builder_definition_count"]
            mappings = ("arguments", "effective_arguments")
            return (
                tool.startswith("pe_methods_")
                and entry["recorded_at"].strip()
                and type(count) is int
                and count >= 0
                and all(isinstance(entry[key], dict) for key in mappings)
                and isinstance(entry["database"], (str, type(None)))
                and isinstance(entry["table"], (dict, type(None)))
                and all(_recorded_estimate(value, minimum) for value in entry["estimates"])
            )
    return False


def _analysis_generation(ctx, prefix=None):
    from .receipts import _ANALYSIS_FILE
    from .registry import all_tools
    from .tools_results import _open_artifact

    raw = b'{"tables": {}, "analyses": []}\n'
    present = False
    with suppress(FileNotFoundError):
        with _open_artifact(ctx.workspace, _ANALYSIS_FILE) as handle:
            raw = handle.read()
            present = True
    if prefix is not None and prefix.get("present", True) and not present:
        raise ValueError
    digest = sha256_bytes(raw)
    if prefix is not None and digest == prefix["digest"]:
        return prefix
    journal = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    fields = _ANALYSIS_FIELDS & journal.keys()
    if not all(isinstance(journal[key], list) for key in fields):
        raise ValueError
    tools = {spec.name for spec in all_tools(ctx.config)}
    methods = journal.get("advisory_methods", [])
    if methods != sorted(set(methods)):
        raise ValueError
    if prefix is None:
        for key in fields:
            if not all(_recorded_entry(key, entry, ctx.config.min_cell, tools, True) for entry in journal[key]):
                raise ValueError
        limits = {key: len(journal[key]) for key in fields - {"advisory_methods"}}
        if "advisory_methods" in fields:
            limits["advisory_methods"] = list(map(canonical_sha256, journal["advisory_methods"]))
        return dict(digest=digest, limits=limits, present=present)
    if raw != (json.dumps(journal, allow_nan=False) + "\n").encode():
        raise ValueError
    for key in fields:
        entries, retained = journal[key], prefix["limits"].get(key)
        if key == "advisory_methods":
            identity = canonical_sha256 if "present" in prefix else str
            approved_entries = [method for method in entries if identity(method) in (retained or ())]
            appended = [method for method in entries if method not in approved_entries]
        else:
            offset = retained or 0
            approved_entries, appended = entries[:offset], entries[offset:]
        if not all(_recorded_entry(key, entry, ctx.config.min_cell, tools) for entry in appended):
            raise ValueError
        if retained is None:
            del journal[key]
        else:
            journal[key] = approved_entries
    approved = (json.dumps(journal, allow_nan=False) + "\n").encode()
    return dict(prefix, digest=sha256_bytes(approved))


def _receipt_evidence(ctx, evidence):
    from .discovery_safeguards import _BINDINGS, _events
    from .receipts import _ANALYSIS_FILE, _checkpoint_json

    tables = [path for path in evidence if path.startswith("tables/")]
    plans = {
        PurePosixPath(path).stem
        for path in evidence
        if path.startswith("results/specs/")
    }
    receipts = {}
    if tables:
        journal = _checkpoint_json(ctx.workspace, _ANALYSIS_FILE)
        receipts["builds"] = {path: journal["tables"][path] for path in tables}
        receipts["definitions"] = [
            row
            for row in journal.get("builder_definitions", ())
            if row["path"] in tables
        ]
    if plans:
        index = _checkpoint_json(ctx.private_dir, "plan_locks/index.json")
        receipts["plans"] = {idea: index[idea] for idea in plans}
        receipts["freezes"] = [
            row
            for row in _events(ctx, _BINDINGS)
            if row["event"] == "freeze" and row["idea_id"] in plans
        ]
    return canonical_sha256(receipts)


def _seal_run_input(ctx, state, item, analysis):
    from .validators import _read

    prior = state.get("input_seal", {})
    evidence = prior.get("evidence", {}).copy()
    private = prior.get("private_evidence", {}).copy()
    export = None
    if item["kind"] == "cohort":
        evidence.update(item["files"])
        for path in item["files"]:
            if path.startswith("results/cohort_flow_"):
                name = PurePosixPath(path).name
                private[name] = _artifact_digest(ctx.private_dir, name)
            if path.startswith("results/specs/"):
                anchor = f"plan_locks/{PurePosixPath(path).name}"
                private[anchor] = _artifact_digest(ctx.private_dir, anchor)
                binding = json.loads(_read(ctx.workspace, path)).get("_handoff_binding")
                if binding is not None:
                    source, digest = binding["source"], binding["source_digest"]
                    if _artifact_digest(ctx.workspace, source) != digest:
                        raise RunInputIntegrityError
                    evidence[source] = digest
    else:
        export = {
            "files": item["files"],
            "analysis": analysis,
            "arguments": _export_arguments_digest(item["call"][1]),
        }
    body = {
        "scope": item["context"],
        "replay_scope": _scope(ctx, replay=True),
        "generation": item["revision"],
        "recipe": canonical_sha256([prior.get("recipe"), item["call"]]),
        "cohorts": canonical_sha256(state["memberships"]),
        "evidence": evidence,
        "private_evidence": private,
        "receipts": _receipt_evidence(ctx, evidence),
        "export": export,
    }
    digest = canonical_sha256(body)
    state["input_seal"] = dict(body, digest=digest)


def _export_arguments_digest(args, legacy_delivery=None):
    from .tools_results import ExportPackageParams

    params = ExportPackageParams.model_validate(args)
    payload = params.model_dump(mode="json")
    for field in ("exposure_summaries", "outcomes"):
        for key, summary in getattr(params, field).items():
            if summary.numerator is None:
                reported = "numerator" in summary.model_fields_set
                if legacy_delivery is None:
                    payload[field][key]["numerator_reported"] = reported
                elif reported != ("numerator" in legacy_delivery[field][key]):
                    raise ValueError
    return canonical_sha256(payload)


def assert_run_input(
    ctx, state=None, *, fresh_review=False, replay_reference=None, export_args=..., staged=None
):
    """Verify the run seal and return its verified source digest."""
    try:
        try:
            marker = _artifact_digest(ctx.workspace, INPUT_SEAL_MARKER)
        except FileNotFoundError:
            if state is None and ctx.private_dir is not None:
                # Pre-seal runs in review-off mode do not consume review state.
                with suppress(*_INVALID):
                    state = load(ctx.private_dir)
            unsealed = state is None or "input_seal" not in state
            if unsealed and replay_reference is None:
                return
            raise
        if state is None:
            state = load(ctx.private_dir)
        seal = state["input_seal"].copy()
        digest = seal.pop("digest")
        if digest != canonical_sha256(seal) or marker != sha256_bytes(digest.encode()):
            raise ValueError
        if replay_reference not in (None, marker):
            raise ValueError
        replay = replay_reference is not None
        key = "replay_scope" if replay else "scope"
        source_digest = _source_digest(ctx.source.get("path"))
        if seal[key] != _scope(ctx, replay=replay, source_digest=source_digest):
            raise ValueError
        if ctx.source.get("binding") == "evaluator_snapshot":
            from .tools_data import _profile, bind_snapshot

            entry = bind_snapshot(
                ctx.source["snapshot_id"], _profile(ctx).schema_database
            )
            if (
                canonical_sha256(entry.model_dump())
                != ctx.source["registry_entry_sha256"]
            ):
                raise ValueError
        memberships = state["memberships"]
        legacy = (state["cohort"] and not state["cohort"].get("membership")) or (
            None in memberships.values()
        )
        if seal["cohorts"] != canonical_sha256(memberships) and not (
            fresh_review and legacy
        ):
            raise ValueError
        for root, files in (
            (ctx.workspace, seal["evidence"]),
            (ctx.private_dir, seal["private_evidence"]),
        ):
            if any(
                _artifact_digest(root, path) != digest for path, digest in files.items()
            ):
                raise ValueError
        if seal["receipts"] != _receipt_evidence(ctx, seal["evidence"]):
            raise ValueError
        export = seal["export"]
        exporting = export_args is not ...
        if exporting and (export or {}).get("arguments") != _export_arguments_digest(export_args):
            from .tools_results import _EXPORT_RESULTS
            from .validators import _read

            expected = export["files"][_EXPORT_RESULTS]
            raw = _read(ctx.workspace, _EXPORT_RESULTS)
            if sha256_bytes(raw) != expected or (
                _export_arguments_digest(export_args, json.loads(raw)) != export["arguments"]
            ):
                raise ValueError
        if not fresh_review and export is not None:
            live = _analysis_generation(ctx, None if exporting else export["analysis"])
            if export["analysis"] != live or any(
                _artifact_digest(ctx.workspace, path, staged) != digest
                for path, digest in export["files"].items()
            ):
                raise ValueError
        return source_digest
    except _INVALID as exc:
        raise RunInputIntegrityError(
            "Approved run inputs failed integrity verification."
        ) from exc


def replay_approval_reference(run):
    if run is not None:
        try:
            return _artifact_digest(run / "work", INPUT_SEAL_MARKER)
        except FileNotFoundError:
            if "input_seal" in load(run / "private"):
                raise RunInputIntegrityError(INPUT_MISMATCH) from None


def verify_replay_approval(script, reference, ctx, staged, binding=None, archive=None):
    from .tools_data import _profile, bind_snapshot
    from .tools_replication import bind_demo_source

    origin = Path(script).resolve().parent.parent
    if origin.name == "work":
        origin = origin.parent
    try:
        binding = ctx.source if binding is None else binding
        original = replace(ctx, workspace=origin / "work", private_dir=origin / "private")
        if binding.get("binding") == "evaluator_snapshot":
            path = bind_snapshot(binding["snapshot_id"], _profile(original).schema_database).path
        elif binding.get("format") == "parquet":
            path = bind_demo_source(binding["database"], archive_sha256=archive)["path"]
        elif staged is not None:
            path = str(origin / "data" / staged)
        else:
            path = binding["path"]
        original = replace(original, source=dict(binding, path=path))
        verified = assert_run_input(original, replay_reference=reference)
        if verified != _source_digest(ctx.source["path"]):
            raise ValueError
    except _INVALID:
        raise SystemExit(INPUT_MISMATCH) from None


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


def _publish_approval(ctx, directory, prepared, *, retry_delivery=False):
    from .readiness import READINESS_FILE, record_readiness
    from .tools_results import _workspace_lock, _write_artifact

    state, result, _ = prepared[:3]
    staged = prepared[3] if len(prepared) == 4 else {}
    if staged and staged.keys() - state["input_seal"]["export"]["files"].keys():
        raise ValueError
    _write_artifact(ctx.workspace, INPUT_SEAL_MARKER, state["input_seal"]["digest"].encode())
    assert_run_input(ctx, state, staged=staged)
    directory.replace_bytes(STATE, json.dumps(state, allow_nan=False).encode())
    if staged:
        with _workspace_lock(ctx.workspace):
            for path, payload in staged.items():
                content = bytes.fromhex(payload)
                try:
                    _write_artifact(ctx.workspace, path, content)
                except OSError:
                    if not retry_delivery:
                        raise
                    _write_artifact(ctx.workspace, path, content)
        if READINESS_FILE not in result["files"]:
            result = record_readiness("pe_export_package", ctx, lambda: result)
    directory.unlink(PREPARED_APPROVAL)
    return result


def _restore_approval_marker(ctx, state, candidate):
    from .tools_results import _write_artifact

    candidate_marker = sha256_bytes(candidate["input_seal"]["digest"].encode())
    with suppress(FileNotFoundError):
        if _artifact_digest(ctx.workspace, INPUT_SEAL_MARKER) == candidate_marker:
            if digest := state.get("input_seal", {}).get("digest"):
                _write_artifact(ctx.workspace, INPUT_SEAL_MARKER, digest.encode())
            else:
                marker = ctx.workspace / INPUT_SEAL_MARKER
                with AnchoredDirectory.open(marker.parent) as receipts:
                    receipts.unlink(marker.name)


def transact(ctx, tool=None, args=None, *, decision=None, before_dispatch=None):
    from . import finding_review
    from .discovery_safeguards import assert_plan_lock_byte_identity
    from .readiness import record_readiness
    from .receipts import _checkpoint_json, _dispatch_recorded, dispatch_unpaused
    from .tools_results import _workspace_lock

    if ctx.review_mode == "off" or (
        tool == "pe_spec_freeze" and not plan_authority_available(ctx)
    ):
        try:
            export_args = args if tool == "pe_export_package" else ...
            assert_run_input(ctx, export_args=export_args)
        except RunInputIntegrityError:
            return dict(_result(INPUT_MISMATCH).model_dump(), guard="blocked")
        return dispatch_unpaused(tool, args, ctx)
    try:
        ctx.private_dir.mkdir(mode=0o700, exist_ok=True)
        with (
            _workspace_lock(ctx.private_dir),
            AnchoredDirectory.open(ctx.private_dir) as directory,
        ):
            state = load(ctx.private_dir)
            item = state["pending"]
            prepared = None
            if not directory.is_absent(PREPARED_APPROVAL):
                prepared = _checkpoint_json(ctx.private_dir, PREPARED_APPROVAL)
                candidate, _, confirmation = prepared[:3]
                staged = prepared[3] if len(prepared) == 4 else None
                if state == candidate:
                    recover = decision is None and tool == "pe_export_package" and staged
                    if not recover and decision != confirmation:
                        raise ValueError
                    assert_run_input(ctx, state, staged=staged)
                    result = _publish_approval(ctx, directory, prepared)
                    if not recover:
                        return result
                    prepared = None
                elif not item or canonical_sha256(item) != confirmation["digest"]:
                    raise ValueError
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
                        assert_plan_lock_byte_identity(ctx, retry=retry, check_run_input=False)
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
            if prepared is not None:
                if action == "confirm":
                    if decision != confirmation:
                        raise ValueError
                    try:
                        assert_run_input(ctx, candidate, staged=staged)
                    except RunInputIntegrityError:
                        assert_run_input(ctx, state, fresh_review=True)
                    return _publish_approval(ctx, directory, prepared)
                _restore_approval_marker(ctx, state, candidate)
                directory.unlink(PREPARED_APPROVAL)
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
            if action != "cancel":
                try:
                    assert_run_input(
                        ctx, state,
                        fresh_review=tool in {"pe_data_build_table", "pe_spec_freeze", "pe_export_package"},
                    )
                except RunInputIntegrityError:
                    if tool == "pe_data_build_table" and isinstance(args, Mapping):
                        prior = state["memberships"].get(f"tables/{args.get('name')}.parquet")
                        if prior and prior["frozen"]:
                            return dict(cohort_membership.refusal().model_dump(), guard="blocked")
                    raise
            analysis = None
            if action == "confirm" and tool == "pe_export_package":
                analysis = _analysis_generation(ctx)
            if action is not None and before_dispatch is not None:
                before_dispatch()
            approved = item if action == "confirm" else None
            delivery = {}
            token = active.set((state, approved, delivery))
            try:
                if action == "cancel":
                    result = dict(status="ok")
                elif approved and tool == "pe_export_package":
                    result = _dispatch_recorded(tool, args, ctx)
                    if not delivery or result["status"] != "ok":
                        result = record_readiness(tool, ctx, lambda: result)
                else:
                    result = dispatch_unpaused(tool, args, ctx)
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
                        (path, _artifact_digest(ctx.workspace, path, delivery))
                        for path in result["files"]
                    )
                    _record_membership(state, item)
                    state[item["kind"]] = item
                    _seal_run_input(ctx, state, item, analysis)
                    prepared = [dict(state, pending=None), result, decision, delivery]
                    directory.replace_bytes(PREPARED_APPROVAL, json.dumps(prepared, allow_nan=False).encode())
                    return _publish_approval(
                        ctx, directory, prepared, retry_delivery=before_dispatch is not None
                    )
                state["pending"] = None
            if item or state["pending"]:
                directory.replace_bytes(
                    STATE, json.dumps(state, allow_nan=False).encode()
                )
            return result
    except RunInputIntegrityError:
        return dict(_result(INPUT_MISMATCH).model_dump(), guard="blocked")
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
