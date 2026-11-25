"""Load editable PI validator data from the selected skill tree."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import Any

_BUILTIN_RULES = Path(__file__).with_name("rules")
RULES = {
    "event_absence_disclosures": ("definitions", "paraphrase_set", list),
    "causal_claims": ("causal_language", "paraphrase_set", list),
    "manuscript_completeness": ("manuscript_completeness", "required_statements", list),
    "discovery_attempts": ("discovery", "paraphrase_set", list),
    "discovery_confirmation": ("discovery", "paraphrase_set", dict),
    "discovery_adjustment": ("discovery", "paraphrase_set", dict),
    "replication_claims": ("replication", "paraphrase_set", dict),
    "observed_rate_tolerance": ("plausibility", "threshold", float),
    "events_per_parameter": ("plausibility", "threshold", int),
    "balance_smd_threshold": ("validity", "threshold", float),
    "viability_minimum_cohort": ("viability", "threshold", int),
    "viability_minority_outcome": ("viability", "threshold", int),
    "viability_predictor_fraction": ("viability", "threshold", float),
    "viability_predictor_count": ("viability", "threshold", int),
    "viability_minimum_levels": ("viability", "threshold", int),
}


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate_validator_field")
    return fields


def read_rule(rule_id: str, *, skills_dir: Path | None = None) -> Any:
    validator, kind, shape = RULES[rule_id]
    root = _BUILTIN_RULES if skills_dir is None else skills_dir / "rules"
    try:
        path = root / f"{rule_id}.json"
        if root.is_symlink() or path.is_symlink():
            raise ValueError
        doc = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        data = doc.pop("data")
        if doc != {"rule_id": rule_id, "validator": f"pe_validators_{validator}", "kind": kind}:
            raise ValueError
        if shape in (int, float):
            if (type(data) not in ((int,) if shape is int else (int, float))
                    or not isfinite(data) or data < 0):
                raise ValueError
        elif type(data) is not shape or not all(
            isinstance(item, str) and item for item in (data.values() if shape is dict else data)
        ):
            raise ValueError
    except (AttributeError, KeyError, OSError, TypeError, ValueError, OverflowError):
        raise ValueError("invalid_validator_rule") from None
    return data
