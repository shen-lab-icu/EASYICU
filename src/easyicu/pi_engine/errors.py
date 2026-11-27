"""Value-free error feedback shared by pi tools: the agent learns what to change, never a private value."""

from __future__ import annotations

import re
from typing import get_args

from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorType

_PATH = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\"]*")
_HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{12,}\b")
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z_])")
_VALIDATION_TYPES = frozenset(get_args(ErrorType))


class ManualArgumentError(Exception):
    """Validation of caller arguments against a recorded adapter's manual schema."""

    def __init__(self, error: ValidationError, model: type[BaseModel]) -> None:
        super().__init__("Invalid manual validator arguments.")
        self.error = error
        self.model = model


def mask(text: str, limit: int = 160) -> str:
    """Paths, long hex tokens and standalone numbers masked; only plain punctuation kept."""
    if not text.strip():
        return ""
    reason = re.match(r"^([a-z][a-z0-9]*_[a-z0-9_]*):", text)
    if reason:
        text = reason.group(1)
    text = _NUMBER.sub("#", _HEX_TOKEN.sub("<id>", _PATH.sub("<path>", text)))
    remainder = re.sub(r"<path>|<id>|#", "", text)
    ascii_letters = sum(char.isascii() and char.isalpha() for char in remainder)
    if (
        not ascii_letters
        or sum(not char.isascii() for char in remainder) > ascii_letters
    ):
        return "<message not ASCII; reason unavailable>"[:limit]
    return re.sub(r"[^A-Za-z0-9_ <>#'.:,()=-]", "", text).strip()[:limit]


def masked_cause(exc: BaseException) -> str:
    """Return the innermost exception class without inspecting its text or attributes."""
    seen, inner = set(), exc
    while (
        (nxt := inner.__cause__ or inner.__context__) is not None
        and id(nxt) not in seen
        and len(seen) < 8
    ):
        seen.add(id(inner))
        inner = nxt
    return type(inner).__name__


def validation_fields(exc: BaseException) -> list[str] | None:
    """Return fixed validation reasons when a tool raises without a trusted argument schema."""
    if not isinstance(exc, ValidationError):
        return None
    return [
        kind if (kind := error["type"]) in _VALIDATION_TYPES else "validation_error"
        for error in exc.errors(
            include_input=False, include_url=False, include_context=False
        )
    ][:12]
