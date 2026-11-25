"""Value-free error feedback shared by pi tools: the agent learns what to change, never a private value."""
from __future__ import annotations

import re

from pydantic import ValidationError

_PATH = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\"]*")
_HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{12,}\b")
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z_])")


def mask(text: str, limit: int = 160) -> str:
    """Paths, long hex tokens and standalone numbers masked; only plain punctuation kept."""
    text = _NUMBER.sub("#", _HEX_TOKEN.sub("<id>", _PATH.sub("<path>", text)))
    return re.sub(r"[^A-Za-z0-9_ <>#'.:,()=-]", "", text).strip()[:limit]


def masked_cause(exc: BaseException) -> str:
    """First line of the innermost cause, masked, prefixed by its class."""
    seen, inner = set(), exc
    while (nxt := inner.__cause__ or inner.__context__) is not None and id(nxt) not in seen and len(seen) < 8:
        seen.add(id(inner))
        inner = nxt
    text = mask((str(inner).splitlines() or [""])[0])
    return f"{type(inner).__name__}: {text}" if text else type(inner).__name__


def validation_fields(exc: BaseException) -> list[str] | None:
    """Field locations and masked messages of a schema validation error; never the rejected input."""
    if not isinstance(exc, ValidationError):
        return None
    return [mask(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}", 200)
            for error in exc.errors(include_input=False, include_url=False)][:12]
