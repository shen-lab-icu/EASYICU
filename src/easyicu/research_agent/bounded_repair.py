"""Attempt accounting for repairs whose decisions belong to a separate gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

DEFAULT_REPAIR_ATTEMPTS = 3
MAX_FEEDBACK_EXCERPTS = 12
MAX_FEEDBACK_EXCERPT_CHARS = 200
_BOUNDED_LIST_KEYS = frozenset({"excerpts", "terms", "sections"})


def bound_feedback_excerpt(
    text: str, *, max_chars: int = MAX_FEEDBACK_EXCERPT_CHARS,
) -> str:
    """Normalize whitespace and bound one diagnostic excerpt."""
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]
    return normalized[: max_chars - 3].rstrip() + "..."


def bound_feedback_excerpts(
    excerpts: Sequence[str],
    *,
    max_items: int = MAX_FEEDBACK_EXCERPTS,
    max_chars: int = MAX_FEEDBACK_EXCERPT_CHARS,
) -> tuple[str, ...]:
    """Deduplicate and bound diagnostic excerpts for repair prompts and receipts."""
    bounded: list[str] = []
    seen: set[str] = set()
    for raw in excerpts:
        item = bound_feedback_excerpt(raw, max_chars=max_chars)
        if not item or item in seen:
            continue
        seen.add(item)
        bounded.append(item)
        if len(bounded) >= max_items:
            break
    return tuple(bounded)


def _bound_feedback_facts(facts: Mapping[str, Any]) -> dict[str, Any]:
    bounded: dict[str, Any] = {}
    for key, value in facts.items():
        if key in _BOUNDED_LIST_KEYS and isinstance(value, (list, tuple)):
            bounded[key] = list(bound_feedback_excerpts(value))
        elif key == "subsection" and isinstance(value, str):
            bounded[key] = bound_feedback_excerpt(value)
        else:
            bounded[key] = value
    return bounded


@dataclass(frozen=True)
class RepairFeedback:
    code: str
    path: str
    facts: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if isinstance(payload.get("facts"), Mapping):
            payload["facts"] = _bound_feedback_facts(payload["facts"])
        return payload


class BoundedRepair:
    """Keep the typed input and disposition for every attempt.

    Callers validate candidates with their own gates. A resolved receipt only
    describes the supplied findings, and never authorizes a plan or report.
    """

    def __init__(self, limit: int = DEFAULT_REPAIR_ATTEMPTS):
        if not 0 <= limit <= DEFAULT_REPAIR_ATTEMPTS:
            raise ValueError("repair budget exceeds the shared limit")
        self.receipt: dict[str, Any] = {"max_attempts": limit, "attempts": []}
        self._active: dict[str, Any] | None = None

    @property
    def available(self) -> bool:
        return len(self.receipt["attempts"]) < self.receipt["max_attempts"]

    @property
    def active(self) -> bool:
        return self._active is not None

    def begin(self, feedback: Sequence[RepairFeedback], **coordinates: Any) -> dict[str, Any]:
        if not self.available or self.active or not feedback:
            raise ValueError("a repair requires typed feedback and an available attempt")
        row = {
            **coordinates,
            "attempt": len(self.receipt["attempts"]) + 1,
            "feedback": [item.as_dict() for item in feedback],
            "status": "running",
        }
        self.receipt["attempts"].append(row)
        self._active = row
        return row

    def finish(
        self,
        status: Literal["resolved", "unresolved", "rejected", "hard_stop"],
        *,
        findings: Sequence[RepairFeedback] = (),
        regressions: Sequence[RepairFeedback] = (),
        **coordinates: Any,
    ) -> bool:
        """Return whether a candidate may replace its predecessor."""
        if self._active is None:
            raise ValueError("no repair attempt is active")
        if regressions and status != "hard_stop":
            status = "rejected"
        self._active.update(
            **coordinates, status=status,
            findings=[item.as_dict() for item in (*findings, *regressions)],
        )
        self._active = None
        return status in {"resolved", "unresolved"}
