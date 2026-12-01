"""Private proof of the builder's final ordered cohort."""

import hashlib
import json

from .contracts import ToolResult


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def ordered_members(members):
    if members is None:
        return None
    ordered = []
    seen = set()
    for member in members:
        if type(member) is float and member.is_integer():
            member = int(member)
        if not (type(member) is int or type(member) is str and member.strip()):
            return None
        if member in seen:
            return None
        seen.add(member)
        ordered.append(member)
    return ordered


def proof(path, selector, members):
    ordered = ordered_members(members)
    if ordered is None:
        return None
    selector = _digest(selector)
    return {
        "path": path,
        "selector": selector,
        "digest": _digest(["pi_cohort_membership_v1", path, selector, ordered]),
    }


def refusal():
    return ToolResult(
        status="error",
        error_code="pe_cohort_membership_mismatch",
        summary="The analysis cohort does not match its approved membership.",
    )
