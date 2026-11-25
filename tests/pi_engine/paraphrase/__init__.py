"""Paraphrase test set loader for pi_engine text-reading validators (PMP).

Each test case has the exact schema::

    {
        "id": str,
        "kind": "numeric_binding" | "overclaim" | "calibration_direction" | "method_names",
        "lang": "en" | "zh",
        "text": str,
        "results_json_fragment": dict,
        "expected": "match" | "mismatch" | "finding" | "clear",
    }

Expected-label conventions:
- ``numeric_binding`` and ``method_names`` use ``"match"`` (aligned) vs ``"mismatch"`` (misaligned).
- ``overclaim`` and ``calibration_direction`` use ``"clear"`` (valid claim) vs ``"finding"`` (violation).
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

Kind = Literal[
    "numeric_binding",
    "overclaim",
    "calibration_direction",
    "method_names",
]
Lang = Literal["en", "zh"]
Expected = Literal["match", "mismatch", "finding", "clear"]

KINDS: tuple[Kind, ...] = (
    "numeric_binding",
    "overclaim",
    "calibration_direction",
    "method_names",
)
LANGS: tuple[Lang, ...] = ("en", "zh")
EXPECTED_VALUES: tuple[Expected, ...] = ("match", "mismatch", "finding", "clear")
EXPECTED_BY_KIND: dict[Kind, tuple[Expected, Expected]] = {
    "numeric_binding": ("match", "mismatch"),
    "overclaim": ("clear", "finding"),
    "calibration_direction": ("clear", "finding"),
    "method_names": ("match", "mismatch"),
}
REQUIRED_CASE_KEYS: frozenset[str] = frozenset(
    {"id", "kind", "lang", "text", "results_json_fragment", "expected"}
)

_DATA_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=len(KINDS))
def _read_kind_file(kind: Kind) -> tuple[dict[str, Any], ...]:
    path = _DATA_DIR / f"{kind}.json"
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path.name}, got {type(payload).__name__}")
    return tuple(payload)


def load_cases(
    kind: str | None = None,
    *,
    lang: str | None = None,
) -> list[dict[str, Any]]:
    """Load paraphrase cases for ``kind`` (or all kinds when ``kind`` is None or ``'all'``).

    Args:
        kind: One of ``KINDS``, ``"all"``, or ``None`` (returns all kinds in canonical order).
        lang: Optional language filter (``"en"`` or ``"zh"``).

    Returns:
        Deep-copied list of case dicts so caller mutations do not affect cached data.
    """
    if lang is not None and lang not in LANGS:
        raise ValueError(f"Unknown language {lang!r}; expected one of {LANGS}")

    if kind is None or kind == "all":
        selected_kinds: tuple[Kind, ...] = KINDS
    elif kind in KINDS:
        selected_kinds = (kind,)  # type: ignore[assignment]
    else:
        raise ValueError(f"Unknown paraphrase kind {kind!r}; expected one of {KINDS} or 'all'")

    out: list[dict[str, Any]] = []
    for k in selected_kinds:
        for case in _read_kind_file(k):
            if lang is not None and case.get("lang") != lang:
                continue
            out.append(copy.deepcopy(case))
    return out


__all__ = [
    "EXPECTED_BY_KIND",
    "EXPECTED_VALUES",
    "KINDS",
    "LANGS",
    "REQUIRED_CASE_KEYS",
    "Expected",
    "Kind",
    "Lang",
    "load_cases",
]
