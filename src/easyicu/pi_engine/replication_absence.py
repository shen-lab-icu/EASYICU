"""Compare recorded source semantics before fitting a cross-database replicate."""

from .receipts import _ABSENCE_TYPES

_FIELD = "absence_semantics"
_POLICIES = ("as_recorded", "assessable_negative")
_UNRECORDED = ("positive_only_event", "missing_is_unknown")


def effective(kind, policy):
    """As recorded, both labels leave an unrecorded value missing."""
    same = policy == "as_recorded" and kind in _UNRECORDED
    return ("unrecorded_missing" if same else kind), policy


def _evidence(data):
    rows = data.get("definitions") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return {}
    found = {}
    for row in rows:
        key = row.get("key") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip() or key in found:
            return {}
        kind, policy = row.get(_FIELD, ""), row.get("absence")
        reasons = row.get("null_reasons")
        valid = kind in _ABSENCE_TYPES
        if kind is None and isinstance(reasons, dict):
            valid = reasons.get(_FIELD) == "No event absence policy applies."
            policy = row.get("absence", "as_recorded")
        if key != "population" and (not valid or policy not in _POLICIES):
            return {}
        found[key] = kind, policy
    found.pop("population", None)
    top = data.get(_FIELD, {})
    if not isinstance(top, dict):
        return {}
    if any(v != found.get(k, ("",))[0] or not v for k, v in top.items()):
        return {}
    return {key: effective(*value) for key, value in found.items()}


def absence_issue(primary, target, keys):
    left, right = _evidence(primary), _evidence(target)
    if not left or left.keys() != right.keys() or set(keys) - left.keys():
        return {"reason": "evidence_unavailable"}
    tag = "absence_semantics_mismatch"
    diffs = {key: [tag] for key in left if left[key] != right[key]}
    return {"reason": tag, "definition_differences": diffs} if diffs else {}
