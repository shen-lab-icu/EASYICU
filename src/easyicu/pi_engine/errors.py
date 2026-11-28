"""Value-free error feedback shared by pi tools: the agent learns what to change, never a private value."""

from __future__ import annotations

import builtins
import re
from typing import get_args

from pydantic import ValidationError
from pydantic_core import ErrorType

_PATH = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\"]*")
_HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{12,}\b")
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z_])")
_VALIDATION_TYPES = frozenset(get_args(ErrorType))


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


def exception_label(exc: BaseException) -> str:
    from easyicu.research_agent.methods.table_one import TableOneContractError
    from easyicu.webserver.raw_source_authority import RawSourceAuthorityError

    cls = type(exc)
    # Only reviewed repository classes may supply a provider-facing label.
    for known, label in (
        (RawSourceAuthorityError, "RawSourceAuthorityError"),
        (TableOneContractError, "TableOneContractError"),
        (ValidationError, "ValidationError"),
    ):
        if cls is known:
            return label
    name = type.__getattribute__(cls, "__name__")
    return name if getattr(builtins, name, None) is cls else "Exception"


def masked_cause(exc: BaseException) -> str:
    seen, inner = set(), exc
    while (
        (nxt := inner.__cause__ or inner.__context__) is not None
        and id(nxt) not in seen
        and len(seen) < 8
    ):
        seen.add(id(inner))
        inner = nxt
    return exception_label(inner)


def validation_fields(exc: BaseException) -> list[str] | None:
    if not isinstance(exc, ValidationError):
        return None
    errors = exc.errors(include_input=False, include_url=False, include_context=False)
    return [
        kind if (kind := error["type"]) in _VALIDATION_TYPES else "validation_error"
        for error in errors[:12]
    ]
