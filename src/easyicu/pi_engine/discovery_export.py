"""Verify export evidence against the frozen discovery handoff and its producer."""

import hashlib
import json
from os.path import lexists

from . import discovery_handoff as handoff
from .guard import _unique_pairs
from .receipts import read_analysis
from .tools_results import _IO_ERRORS, _figure_path, _open_artifact, _write_artifact

REFUSALS = frozenset(
    f"discovery_{artifact}_{reason}"
    for artifact in ("handoff", "figure")
    for reason in ("missing", "mismatch", "unregistered")
) | {"discovery_estimate_mismatch"}


def _figure_receipt(path):
    return f"discovery_figures/{handoff._hash(path.encode())}.json"


def _figure_digest(ctx, path):
    with _open_artifact(ctx.workspace, path) as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record_figures(ctx, spec, digest, method, result):
    role = (
        "cohort_evaluability"
        if method in {"pe_methods_describe", "pe_methods_trajectory"}
        else "primary_result"
    )
    for path in result.get("files", ()):
        if path.startswith("figures/"):
            path = str(_figure_path(path))
            receipt = {
                "idea_id": spec.idea_id,
                "spec_digest": digest,
                "path": path,
                "role": role,
                "sha256": _figure_digest(ctx, path),
            }
            _write_artifact(
                ctx.private_dir, _figure_receipt(path), json.dumps(receipt).encode()
            )


def _handoff_reason(ctx, spec):
    binding = spec._handoff_binding
    if not binding:
        return "discovery_handoff_unregistered"
    try:
        if (
            binding["idea_id"] != spec.idea_id
            or binding["scope"] != handoff._scope(ctx)
            or handoff._hash(handoff._read(ctx.workspace, binding["source"]))
            != binding["source_digest"]
        ):
            return "discovery_handoff_mismatch"
    except FileNotFoundError:
        return "discovery_handoff_missing"
    except (*_IO_ERRORS, ValueError, TypeError, KeyError, IndexError):
        return "discovery_handoff_mismatch"
    return None


def _verify_figures(ctx, figures, idea, digest):
    roles = {}
    for path in figures:
        try:
            actual = _figure_digest(ctx, path)
        except FileNotFoundError:
            return None, "discovery_figure_missing"
        except (*_IO_ERRORS, ValueError):
            return None, "discovery_figure_mismatch"
        try:
            raw = handoff._read(ctx.private_dir, _figure_receipt(path))
            receipt = json.loads(raw, object_pairs_hook=_unique_pairs)
            role = receipt["role"]
            if (
                receipt["idea_id"] != idea
                or receipt["path"] != path
                or receipt["spec_digest"] != digest
                or receipt["sha256"] != actual
                or role not in {"primary_result", "cohort_evaluability"}
            ):
                return None, "discovery_figure_mismatch"
        except FileNotFoundError:
            return None, "discovery_figure_unregistered"
        except (*_IO_ERRORS, ValueError, KeyError, TypeError, RecursionError):
            return None, "discovery_figure_mismatch"
        roles[path] = role
    return roles, None


def assess(ctx, document):
    from .discovery_safeguards import _BINDINGS, _events, _registered_spec

    events = _events(ctx, _BINDINGS)
    frozen = {
        row["idea_id"]: row["sha256"]
        for row in events
        if row["event"] == "freeze" and row["idea_id"].startswith(handoff.PREFIX)
    }
    if not frozen:
        return None, None
    figures = {str(_figure_path(path)) for path in document.figures}
    estimates = {row.id: row for row in document.estimates}
    ideas_by_digest = {digest: idea for idea, digest in frozen.items()}
    selected = []
    try:
        for call in read_analysis(ctx)["analyses"]:
            rows = [row for row in call.get("estimates", ()) if row["id"] in estimates]
            paths = figures.intersection(call.get("files", ()))
            if rows or paths:
                idea = call.get("idea_id")
                if idea is None:
                    idea = ideas_by_digest.get(call.get("figure_spec_hash"))
                selected.append((idea, call, rows, paths))
        discovery = frozen.keys() & {idea for idea, _, _, _ in selected}
    except (OSError, RuntimeError, AttributeError, ValueError, KeyError, TypeError):
        return None, "discovery_estimate_mismatch"
    if not discovery:
        if any(lexists(ctx.private_dir / _figure_receipt(path)) for path in figures):
            return None, "discovery_figure_unregistered"
        if estimates.keys() - {row["id"] for _, _, rows, _ in selected for row in rows}:
            return None, "discovery_estimate_mismatch"
        return {}, None

    packages, matched_estimates, matched_figures = {}, set(), set()
    missing_figure = False
    for idea, call, rows, paths in selected:
        producer = call.get("figure_spec_hash")
        if idea not in frozen or not producer == call.get("spec_hash") == frozen[idea]:
            return None, "discovery_estimate_mismatch"
        spec, digest, _ = _registered_spec(ctx, idea, events)
        if reason := _handoff_reason(ctx, spec):
            return None, reason
        if matched_figures.intersection(paths):
            return None, "discovery_figure_mismatch"
        if paths and not rows and call.get("estimates"):
            return None, "discovery_estimate_mismatch"
        for row in rows:
            ref = row["id"]
            payload = estimates[ref].model_dump(exclude_none=True, exclude={"status"})
            observed = {k: v for k, v in row.items() if v is not None and k != "status"}
            if ref in matched_estimates or payload != observed:
                return None, "discovery_estimate_mismatch"
            matched_estimates.add(ref)
        roles, reason = _verify_figures(ctx, paths, idea, digest)
        if reason:
            return None, reason
        binding = spec._handoff_binding
        claims = {key: binding[key] for key in ("claim_ceiling", "limits")}
        packages.setdefault(idea, claims | {"figures": {}})["figures"].update(roles)
        matched_figures.update(paths)
        missing_figure |= bool(rows and not paths)
    if len(matched_estimates) != len(document.estimates):
        return None, "discovery_estimate_mismatch"
    if matched_figures != figures:
        return None, "discovery_figure_unregistered"
    if missing_figure:
        return None, "discovery_figure_missing"
    return packages, None
