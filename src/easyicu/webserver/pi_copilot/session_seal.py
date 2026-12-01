"""Host-held seals for Pi session journals.

The host seals a journal after it commits a turn (outcome and replay receipt
persisted). A seal is a keyed MAC over the committed byte prefix; the key stays
in the host's private store and never reaches the sidecar or a provider, so a
journal rewritten next to its seal cannot be re-sealed. A commit seal first
verifies the previous seal, so a modified committed prefix is never re-sealed.
Residual: restoring an older journal together with its older seal needs a write
to the host store, which is outside the threat model.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from pathlib import Path

from easyicu import state_paths
from easyicu.pi_engine.tools_results import _open_artifact, _write_artifact
from easyicu.research_agent.authority.filesystem import AnchoredDirectory
from easyicu.webserver.raw_preparation_decisions import _host_key, _publish_once

_DOMAIN = b"easyicu.pi-session-seal/1\0"
MARKER = "pre-feature-journals.json"


def _store() -> Path:
    root = state_paths.state_root() / "private-pi-session-seals"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_mode & 0o077
        or info.st_uid != os.getuid()
    ):
        raise ValueError("pi_session_seal_store_invalid")
    return root


def _name(session_id: str) -> str:
    return hashlib.sha256(session_id.encode()).hexdigest()[:40] + ".json"


def _mac(session_id: str, prefix: bytes) -> str:
    message = _DOMAIN + session_id.encode() + b"\0" + prefix
    return hmac.new(_host_key(), message, hashlib.sha256).hexdigest()


def _has_turns(path: Path) -> bool:
    # A journal with no conversation message yet gains nothing from migration.
    with path.open("rb") as handle:
        return b'"type":"message"' in handle.read()


def migrate(journals: Path) -> None:
    """At service start, record once the journals that predate seals."""
    store = _store()
    if os.path.lexists(store / MARKER):
        return
    candidates = () if any(store.glob("*.json")) else journals.glob("*.jsonl")
    names = sorted(p.name for p in candidates if p.is_file() and _has_turns(p))
    with AnchoredDirectory.open(store) as directory:
        try:
            _publish_once(directory, MARKER, json.dumps(names).encode())
        except FileExistsError:
            pass


def _marker() -> list[str]:
    try:
        with _open_artifact(_store(), MARKER) as handle:
            return json.loads(handle.read())
    except FileNotFoundError:
        return []


def _body(session_id: str) -> dict:
    with _open_artifact(_store(), _name(session_id)) as handle:
        return json.loads(handle.read(256))


def recovery_notice(session_id: str) -> dict:
    try:
        count = _body(session_id).get("discarded_bytes")
    except (AttributeError, OSError, ValueError):
        return {}
    if type(count) is not int or count <= 0:
        return {}
    return {"code": "recovered_discarded_tail", "discarded_bytes": count}


def seal_bytes(
    session_id: str, prefix: bytes, pending: int | None = None, *, discarded: int = 0
) -> None:
    body = {"size": len(prefix), "mac": _mac(session_id, prefix)}
    count = discarded or recovery_notice(session_id).get("discarded_bytes")
    if count is not None:
        body["discarded_bytes"] = count
    if pending is not None:  # Bytes a recovery is discarding, kept until resealed.
        body["pending"] = pending
    _write_artifact(_store(), _name(session_id), json.dumps(body).encode())


def seal(session_id: str, journals: Path, name: str, *, initial: bool = False) -> None:
    """Seal after a host commit; the initial seal (before any turn) covers the header only,
    or a pre-feature journal as it stood at upgrade."""
    sealed = os.path.lexists(_store() / _name(session_id))
    if initial and sealed:
        return
    with _open_artifact(journals, name) as handle:
        raw = handle.read()
    if sealed:  # Never extend a seal over a modified committed prefix.
        committed_size(session_id, journals, name, raw)
    header_only = initial and name not in _marker()
    size = raw.find(b"\n") + 1 if header_only else raw.rfind(b"\n") + 1
    if size <= 0:
        raise ValueError("pi_session_journal_unsealable")
    seal_bytes(session_id, raw[:size])


def committed_size(session_id: str, journals: Path, name: str, raw: bytes) -> int:
    """Return the authenticated committed prefix length, or raise ValueError."""
    try:
        body = _body(session_id)
    except FileNotFoundError:
        if name in _marker():
            return len(raw)
        raise ValueError("pi_session_seal_missing") from None
    size, mac = body["size"], body["mac"]
    if (
        type(size) is not int
        or not 0 < size <= len(raw)
        or raw[size - 1 : size] != b"\n"
    ):
        raise ValueError("pi_session_seal_invalid")
    if not isinstance(mac, str) or not hmac.compare_digest(
        mac, _mac(session_id, raw[:size])
    ):
        raise ValueError("pi_session_seal_invalid")
    return size


def pending(session_id: str) -> int | None:
    count = _body(session_id).get("pending")
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("pi_session_seal_invalid")
    return count


def drop(session_id: str) -> None:
    (_store() / _name(session_id)).unlink(missing_ok=True)
