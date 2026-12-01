"""Verify export evidence against the frozen discovery handoff and its producer."""

import hashlib
import json
from pathlib import PurePosixPath

from . import discovery_handoff as handoff
from .guard import _unique_pairs
from .tools_results import _IO_ERRORS, _figure_path, _open_artifact, _write_artifact

REFUSALS = frozenset(
    f"discovery_{artifact}_{reason}"
    for artifact in ("handoff", "figure")
    for reason in ("missing", "mismatch", "unregistered")
)


def _figure_receipt(path):
    key = hashlib.sha256(path.encode()).hexdigest()
    return f"discovery_figures/{key}.json"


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
        source = PurePosixPath(binding["source"])
        if (
            binding["idea_id"] != spec.idea_id
            or binding["scope"] != handoff._scope(ctx)
            or source.parts[:2] != ("results", "ideas")
            or len(source.parts) != 3
            or source.suffix != ".json"
            or binding["claim_ceiling"] not in {"exploratory", "descriptive"}
            or handoff._hash(handoff._read(ctx.workspace, str(source)))
            != binding["source_digest"]
        ):
            return "discovery_handoff_mismatch"
    except FileNotFoundError:
        return "discovery_handoff_missing"
    except (*_IO_ERRORS, ValueError, TypeError, KeyError, IndexError):
        return "discovery_handoff_mismatch"
    return None


def assess(ctx, figures):
    from .discovery_safeguards import _BINDINGS, _events, _registered_spec

    events = _events(ctx, _BINDINGS)
    packages = {}
    digests = {}
    for row in events:
        idea = row.get("idea_id", "")
        if row["event"] == "freeze" and idea.startswith(handoff.PREFIX):
            spec, digest, _ = _registered_spec(ctx, idea, events)
            if reason := _handoff_reason(ctx, spec):
                return None, reason
            digests[idea] = digest
            packages[idea] = {
                "claim_ceiling": spec._handoff_binding["claim_ceiling"],
                "limits": "No confirmatory, causal, or transportability claim.",
                "figures": {},
            }
    if not packages:
        return None, None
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
            idea, role = receipt["idea_id"], receipt["role"]
            if (
                idea not in digests
                or receipt["path"] != path
                or receipt["spec_digest"] != digests[idea]
                or receipt["sha256"] != actual
                or role not in {"primary_result", "cohort_evaluability"}
            ):
                return None, "discovery_figure_mismatch"
        except FileNotFoundError:
            return None, "discovery_figure_unregistered"
        except (*_IO_ERRORS, ValueError, KeyError, TypeError, RecursionError):
            return None, "discovery_figure_mismatch"
        packages[idea]["figures"][path] = role
    if any(not package["figures"] for package in packages.values()):
        return None, "discovery_figure_missing"
    return packages, None
