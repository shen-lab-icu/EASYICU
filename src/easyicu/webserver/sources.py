"""Local export-source registry for the native EasyICU web UI.

The registry is the shared contract between Data Extraction, Patient/Cohort
Review, Cross-DB, Copilot, and Agent Projects. It records only local paths and
bounded metadata; patient rows are not persisted here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from easyicu.research_agent.research_context.export_selection import SourceIdentity
from easyicu.webserver import state_paths
from easyicu.webserver import dataio
from easyicu.webserver import settings as settings_store
from easyicu.webserver.hosted import is_hosted, path_allowed

_CONFIG_DIR = state_paths.state_root()
_CONFIG_PATH = _CONFIG_DIR / "webserver_sources.json"
_LOCK = threading.RLock()
_PATH_LEASE_COUNTS: Dict[str, int] = {}


class SourcePathLeaseError(Exception):
    """Typed failure to lease an exact registered-source selection."""

    def __init__(self, detail: Dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(str(detail.get("error") or "source_path_lease_error"))


class RegisteredExportSelectionError(Exception):
    """Typed failure to resolve one registered export for local review."""

    def __init__(self, detail: Dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(
            str(detail.get("error") or "registered_export_selection_error")
        )


@dataclass(frozen=True)
class RegisteredExportSelection:
    """Registered source and its validated export description."""

    source: Mapping[str, Any]
    description: Mapping[str, Any]


class SourcePathLease:
    """Process-local read lease for an immutable registered-source snapshot."""

    def __init__(self, sources: List[Dict[str, Any]]) -> None:
        self.sources = tuple(copy.deepcopy(sources))
        self._paths = tuple(str(source["path"]) for source in sources)
        self._release_lock = threading.Lock()
        self._released = False

    @property
    def active(self) -> bool:
        with self._release_lock:
            return not self._released

    def public_receipt(self, selection_digest: str) -> Dict[str, Any]:
        return {
            "schema_version": "crossdb-source-lease-v1",
            "source_count": len(self.sources),
            "selection_digest": str(selection_digest),
            "active": self.active,
        }

    def release(self) -> None:
        """Release once; duplicate cleanup paths are intentionally harmless."""
        with self._release_lock:
            if self._released:
                return
            with _LOCK:
                for path in self._paths:
                    count = int(_PATH_LEASE_COUNTS.get(path) or 0)
                    if count <= 1:
                        _PATH_LEASE_COUNTS.pop(path, None)
                    else:
                        _PATH_LEASE_COUNTS[path] = count - 1
            self._released = True


def _registry_locked(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        with _LOCK:
            return func(*args, **kwargs)

    return wrapped


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _read_raw() -> Dict[str, Any]:
    try:
        data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _write_raw(data: Dict[str, Any]) -> None:
    # Assign a nonce to newly admitted rows and older rows saved without one.
    for row in data.get("sources") or []:
        if isinstance(row, dict) and not _kept_nonce(row):
            row["registration_nonce"] = secrets.token_hex(16)
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _CONFIG_PATH.with_suffix(_CONFIG_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_CONFIG_PATH)


def _norm_path(raw_path: str) -> str:
    raw = str(raw_path or "").strip()
    if not raw:
        return ""
    path = Path(raw)
    try:
        path = path.expanduser().resolve()
    except OSError:
        pass
    except (RuntimeError, ValueError):
        return ""
    return str(path)


def _source_id(path: str) -> str:
    return "src_" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]


_NONCE_RE = re.compile(r"[0-9a-f]{32}")


def _kept_nonce(source: Mapping[str, Any]) -> Dict[str, str]:
    """The saved registration's own nonce: kept by every write of the same row.

    Removing a folder drops its row, so registering it again starts a new
    registration that a receipt bound to the old one does not match.
    """
    nonce = source.get("registration_nonce")
    return {"registration_nonce": nonce} if isinstance(nonce, str) and _NONCE_RE.fullmatch(nonce) else {}


def _registration_fields(source: Mapping[str, Any]) -> Dict[str, str]:
    identity = SourceIdentity.from_record({**source, "registration_id": source.get("id")})
    if identity is None:
        return {}
    fields = identity.to_dict()
    fields["id"] = fields.pop("registration_id")
    return fields


def registered_source_identity(export_path: str) -> SourceIdentity | None:
    """Snapshot only the exact selected registration, never the active source."""
    selected = _norm_path(export_path)
    matches = [row for row in load_registry()["sources"]
               if row.get("ok") and row.get("path") == selected]
    if len(matches) != 1:
        return None
    return SourceIdentity.from_record({**matches[0], "registration_id": matches[0].get("id")})


@_registry_locked
def stored_source_path_for_identity(identity: SourceIdentity) -> str | None:
    """Resolve one saved identity without discovery or opening export tables.

    The caller must verify the selected source's bound manifest separately.
    Unstored discoveries and ambiguous or malformed registrations fail closed.
    """
    row = _stored_row_for_identity(identity)
    return None if row is None else row["path"]


@_registry_locked
def stored_registration_sha256(identity: SourceIdentity) -> str | None:
    """Digest of this one saved registration, unchanged by other registry writes.

    Selecting, renaming or comparing sources and registering other folders
    leave it as it was, and so does registering the same row again. Removing
    the folder ends its registration: registering it afterwards is new.
    """
    row = _stored_row_for_identity(identity)
    if row is not None and not _kept_nonce(row):
        # A row saved before nonces existed gets its nonce now, before any
        # receipt binds it, so a later ordinary write leaves the digest alone.
        _write_raw(_read_raw())
        row = _stored_row_for_identity(identity)
    if row is None:
        return None
    record = {key: row.get(key) for key in (
        "path", "id", "database", "version", "source_id", "archive_sha256", "registration_nonce")}
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


def _stored_row_for_identity(identity: SourceIdentity) -> Dict[str, Any] | None:
    if not isinstance(identity, SourceIdentity) or SourceIdentity.from_record(identity.to_dict()) != identity:
        return None
    raw = _read_raw()
    rows = raw.get("sources")
    if not isinstance(rows, list):
        return None
    matches = [row for row in rows if isinstance(row, dict) and row.get("id") == identity.registration_id]
    if len(matches) != 1:
        return None
    row = matches[0]
    path = row.get("path")
    if not isinstance(path, str) or not path or not Path(path).is_absolute():
        return None
    normalized = _norm_path(path)
    if (normalized != path or not path_allowed(path, instance_owned=True)
            or _source_id(path) != identity.registration_id
            or path in _raw_removed_paths(raw)):
        return None
    if sum(isinstance(other, dict) and isinstance(other.get("path"), str)
           and _norm_path(other["path"]) == path for other in rows) != 1:
        return None
    record = {key: row[key] for key in ("database", "version", "source_id", "archive_sha256") if key in row}
    record["registration_id"] = row["id"]
    if SourceIdentity.from_record(record) != identity or record != identity.to_dict():
        return None
    return row


@_registry_locked
def stored_registration_metadata() -> tuple[Dict[str, Any], ...]:
    """Path-free saved metadata, without rediscovery or export inspection.

    Paths were normalized on persistence. These are historical registrations,
    not a validation that an export still exists. Legacy records without a
    saved synthetic flag retain unknown provenance until registered again.
    """
    raw = _read_raw()
    removed = {value for value in raw.get("removed_paths", []) if isinstance(value, str)}
    stored = raw.get("sources") if isinstance(raw.get("sources"), list) else []
    fields = ("id", "database", "version", "source_id", "archive_sha256", "label", "source_kind")
    return tuple(
        {key: row[key] for key in fields if key in row}
        for row in stored if isinstance(row, dict) and isinstance(row.get("path"), str)
        and row["path"] and row["path"] not in removed
        and path_allowed(row["path"], instance_owned=True)
    )


def _source_timestamp(source: Dict[str, Any]) -> float:
    generated = str(source.get("generated") or source.get("registered_at") or "")
    if generated:
        try:
            return datetime.fromisoformat(generated.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    try:
        return Path(str(source.get("path") or "")).stat().st_mtime
    except OSError:
        return 0.0


def _path_is_within(path: str, base: Path) -> bool:
    try:
        p = Path(path).expanduser().resolve()
        b = base.expanduser().resolve()
    except OSError:
        return False
    return p == b or b in p.parents


def _configured_export_base() -> Path | None:
    raw = settings_store.load_settings().get("export_dir")
    if not raw:
        return None
    return Path(str(raw)).expanduser()


def _preferred_configured_export(
    sources: Iterable[Dict[str, Any]],
    *,
    active_path: str | None,
    active_source: str | None,
) -> str | None:
    """Migrate old auto-active defaults to the newest configured export.

    New registries persist ``active_source`` for explicit user choices and
    completed extraction jobs. Older registries did not, so if their active
    path sits inside the current default export directory, prefer the newest
    valid export there instead of keeping a stale auto-discovered child.
    """
    if active_source:
        return None
    base = _configured_export_base()
    if base is None:
        return None
    if active_path and not _path_is_within(active_path, base):
        return None
    candidates = [
        source
        for source in sources
        if source.get("ok") and _path_is_within(str(source.get("path") or ""), base)
    ]
    if not candidates:
        return None
    return str(max(candidates, key=_source_timestamp).get("path") or "") or None


def _source_from_path(
    path: str, label: str | None = None, registered_at: str | None = None,
    *, planning_metadata_only: bool = False,
) -> Dict[str, Any]:
    norm = _norm_path(path)
    desc = (dataio.describe_source_tables(norm, planning_metadata_only=True)
            if planning_metadata_only else dataio.describe_export_source(norm))
    item: Dict[str, Any] = {
        "id": _source_id(norm),
        "path": norm,
        "label": label or desc.get("label") or Path(norm).name or "local",
        "ok": bool(desc.get("ok")),
        "registered_at": registered_at or _now(),
    }
    if desc.get("ok"):
        item.update(
            {
                "database": desc.get("database"),
                "version": desc.get("version"),
                "generated": desc.get("generated"),
                "modules": desc.get("modules", []),
                "summary": desc.get("summary", {}),
                "file_count": len(desc.get("files", [])),
                **({"member_integrity": desc["member_integrity"]}
                   if desc.get("member_integrity") else {}),
                **({"source_kind": "synthetic", "provenance": desc["provenance"]}
                   if desc.get("source_kind") == "synthetic" else {}),
                **{key: desc[key] for key in ("concepts", "manifest_sha256", "content_digest", "complete")
                   if planning_metadata_only and key in desc},
            }
        )
    else:
        item["error"] = desc.get("error", "invalid_export")
    return item


def _dedup_paths(paths: Iterable[str]) -> List[str]:
    if not isinstance(paths, Iterable) or isinstance(paths, (str, Mapping)):
        return []
    out: List[str] = []
    seen = set()
    for raw in paths:
        if not isinstance(raw, str):
            continue
        path = _norm_path(raw)
        if not path or path in seen:
            continue
        seen.add(path)
        out.append(path)
    return out


def _raw_removed_paths(raw: Dict[str, Any]) -> List[str]:
    return _dedup_paths(raw.get("removed_paths") or [])


def _autodiscovery_bases() -> List[Path]:
    settings = settings_store.load_settings()
    raw_bases = [settings.get("export_dir")]
    if settings.get("discover_legacy_exports") is True:
        raw_bases.extend([state_paths.user_home() / "easyicu_export", state_paths.exports_root()])
    bases: List[Path] = []
    seen = set()
    for raw in raw_bases:
        if not raw:
            continue
        base = Path(str(raw)).expanduser()
        if not path_allowed(base, instance_owned=True):
            continue
        try:
            base = base.resolve()
            if _path_is_within(str(base), state_paths.state_root() / "exports"):
                continue
        except (OSError, RuntimeError):
            continue
        key = str(base)
        if key in seen:
            continue
        seen.add(key)
        bases.append(base)
    return bases


def _autodiscovered_paths(*, planning_metadata_only: bool = False) -> List[str]:
    def describe(path: str) -> Dict[str, Any]:
        return (dataio.describe_source_tables(path, planning_metadata_only=True)
                if planning_metadata_only else dataio.describe_export_source(path))
    paths: List[str] = []
    for base in _autodiscovery_bases():
        if not base.is_dir():
            continue
        try:
            if describe(str(base)).get("ok"):
                paths.append(str(base))
        except (
            Exception
        ):  # noqa: BLE001 - arbitrary local folders must not break registry boot.
            pass
        try:
            children = sorted(base.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if not path_allowed(child, instance_owned=True):
                continue
            try:
                if _path_is_within(str(child), state_paths.state_root() / "exports"):
                    continue
                if child.is_dir() and describe(str(child)).get("ok"):
                    paths.append(str(child))
            except (
                Exception
            ):  # noqa: BLE001 - arbitrary local folders must not break registry boot.
                continue
    return _dedup_paths(paths)


@_registry_locked
def load_registry(
    *, planning_metadata_only: bool = False, registered_only: bool = False,
) -> Dict[str, Any]:
    """Validate saved registrations and optionally list unadmitted candidates."""

    raw = _read_raw()
    removed_paths = set(_raw_removed_paths(raw))
    stored = raw.get("sources") if isinstance(raw.get("sources"), list) else []
    options = {"planning_metadata_only": True} if planning_metadata_only else {}
    by_path: Dict[str, Dict[str, Any]] = {}
    for item in stored:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            continue
        if not path_allowed(item["path"], instance_owned=True):
            continue
        path = _norm_path(item["path"])
        if not path or path in removed_paths:
            continue
        source = _source_from_path(
            path,
            label=item.get("label"),
            registered_at=item.get("registered_at"),
            **options,
        )
        source.update(_registration_fields(item))
        source.update(_kept_nonce(item))
        if planning_metadata_only and source.get("ok"):
            if not source.get("generated") and item.get("generated"):
                source["generated"] = item["generated"]
            summary = item.get("summary")
            recorded_stays = summary.get("stays") if isinstance(summary, Mapping) else None
            if (source.get("summary") or {}).get("stays") is None and type(recorded_stays) is int:
                source["summary"] = {**(source.get("summary") or {}), "stays": recorded_stays}
        by_path[source["path"]] = source
    candidates = []
    if not registered_only:
        for path in _autodiscovered_paths(**options):
            if path not in by_path and path not in removed_paths:
                candidates.append(_source_from_path(path, **options))

    sources = sorted(
        by_path.values(),
        key=lambda s: (not s.get("ok"), str(s.get("label") or "").lower()),
    )
    for source in (*sources, *candidates):
        source["source_kind"] = (
            "synthetic" if source.get("source_kind") == "synthetic"
            else "public_demo" if is_demo_source(source) else "own"
        )
    valid_paths = [str(s["path"]) for s in sources if s.get("ok")]
    active_path = (
        _norm_path(raw.get("active_path") or "") if raw.get("active_path") else None
    )
    preferred_active_path = _preferred_configured_export(
        sources,
        active_path=active_path,
        active_source=raw.get("active_source"),
    )
    if preferred_active_path in valid_paths:
        active_path = preferred_active_path
    if active_path not in valid_paths:
        active_path = valid_paths[0] if valid_paths else None

    crossdb_paths = [
        p for p in _dedup_paths(raw.get("crossdb_paths") or []) if p in valid_paths
    ]
    if len(crossdb_paths) < 2 and len(valid_paths) >= 2:
        crossdb_paths = valid_paths[:2]
    elif not crossdb_paths and active_path:
        crossdb_paths = [active_path]

    active_source = raw.get("active_source") or "auto_discovered"
    result = {
        "ok": True,
        "sources": sources,
        "candidates": candidates,
        "active_path": active_path,
        "active_source": active_source if active_path else None,
        "crossdb_paths": crossdb_paths,
    }
    if not is_hosted():
        result["config_path"] = str(_CONFIG_PATH)
    return result


def _receipt_demo_release(source: Mapping[str, Any]) -> Any:
    """The allowlisted release a stored receipt names, with its pinned digest."""
    from easyicu.webserver import demo_sources

    source_id = source.get("source_id")
    if source_id not in demo_sources.allowed_source_ids():
        return None
    spec = demo_sources.get_source(source_id)
    return spec if not spec.archive_sha256 or source.get("archive_sha256") == spec.archive_sha256 else None


def official_demo_release_id(source: Mapping[str, Any]) -> Optional[str]:
    """The allowlisted official demo release a registered row is, or ``None``.

    A stored receipt names its release and pinned archive digest. Only legacy
    rows without a stored release identity fall back to the release title; a
    title match cannot override an unknown release or a mismatched digest.
    """
    from easyicu.webserver import demo_sources

    if "source_id" in source or "archive_sha256" in source:
        release = _receipt_demo_release(source)
        return release.id if release is not None else None
    label = str(source.get("label") or "").strip().casefold()
    return next((
        spec.id
        for source_id in demo_sources.allowed_source_ids()
        for spec in (demo_sources.get_source(source_id),)
        if label == f"{spec.title} v{spec.version}".casefold()
    ), None)


def is_official_demo_source(source: Mapping[str, Any]) -> bool:
    """Recognize the stored allowlisted release and its pinned archive digest."""
    return official_demo_release_id(source) is not None


def is_demo_source(source: Mapping[str, Any]) -> bool:
    """A synthetic/profiled demo or an official demo with a full loader key."""
    from easyicu.databases.profiles import get_database_profile

    if source.get("source_kind") == "synthetic" or is_official_demo_source(source):
        return True
    try:
        return not get_database_profile(str(source.get("database") or "")).is_public
    except KeyError:
        return False


def source_reader_label(source: Mapping[str, Any]) -> str:
    """Name the actual source, including legacy official demos' own release."""
    from easyicu.databases.profiles import get_database_profile

    try:
        profile = get_database_profile(str(source.get("database") or ""))
    except KeyError:
        return ""
    if source.get("source_kind") == "synthetic":
        return f"Synthetic {profile.display_name} — test data"
    if profile.is_public and is_official_demo_source(source):
        # A receipt names the release, so a renamed demo still reads as it;
        # a legacy row is recognised by its release title, which it keeps.
        release = _receipt_demo_release(source)
        return f"{release.title} v{release.version}" if release is not None else str(source.get("label") or "").strip()
    if profile.reference_release:
        return f"{profile.display_name} v{profile.reference_release}"
    return profile.display_name


def demo_catalog_reader_labels(catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Give catalog demos the same reader labels as registered exports."""
    for source in catalog["sources"]:
        source["reader_label"] = source_reader_label({
            "database": source["database"],
            "label": f"{source['title']} v{source['version']}",
        })
    return catalog


def registered_source_counts() -> Dict[str, Dict[str, int]]:
    """Count validated full exports from the conversation's source registry."""
    from easyicu.databases.profiles import get_database_profile, iter_database_profiles

    counts = {profile.key: 0 for profile in iter_database_profiles(public_only=True)}
    for row in load_registry().get("sources") or []:
        if not isinstance(row, Mapping) or not row.get("ok") or not row.get("id"):
            continue
        try:
            profile = get_database_profile(str(row.get("database") or ""))
        except KeyError:
            continue
        if profile.is_public and not is_demo_source(row):
            counts[profile.key] += 1
    return {"by_database": counts}


@_registry_locked
def stored_registration_state(path: str) -> tuple[bool, bool]:
    """Return persisted registration/active flags without rescanning exports.

    This is intentionally a metadata-only fast path for callers that have
    already validated the exact export on disk.  ``load_registry()`` rebuilds
    every source description and performs auto-discovery, which is appropriate
    for workspace management but unnecessarily expensive for a small status
    badge such as the official-demo catalog.
    """

    target = _norm_path(path)
    raw = _read_raw()
    removed_paths = set(_raw_removed_paths(raw))
    if target in removed_paths:
        return False, False
    stored = raw.get("sources") if isinstance(raw.get("sources"), list) else []
    registered = any(
        isinstance(item, dict)
        and item.get("path")
        and _norm_path(str(item.get("path"))) == target
        for item in stored
    )
    active_path = raw.get("active_path")
    active = bool(
        registered
        and active_path
        and _norm_path(str(active_path)) == target
    )
    return registered, active


def resolve_registered_export(
    requested_path: Any = None,
) -> RegisteredExportSelection:
    """Resolve an explicit or active registered export and validate it once."""

    registry = load_registry(registered_only=True)
    sources = [item for item in registry.get("sources") or [] if isinstance(item, dict)]
    requested = str(requested_path or "").strip()
    if requested:
        selected_path = _norm_path(requested)
        source = next(
            (
                item
                for item in sources
                if _norm_path(str(item.get("path") or "")) == selected_path
            ),
            None,
        )
        if source is None:
            raise RegisteredExportSelectionError(
                {
                    "error": "source_not_registered",
                    "path_hash": _registered_path_hash(selected_path),
                }
            )
    else:
        active_path = registry.get("active_path")
        if not active_path:
            raise RegisteredExportSelectionError({"error": "no_active_export"})
        selected_path = _norm_path(str(active_path))
        source = next(
            (
                item
                for item in sources
                if _norm_path(str(item.get("path") or "")) == selected_path
            ),
            None,
        )
        if source is None:
            raise RegisteredExportSelectionError(
                {
                    "error": "active_source_not_registered",
                    "path_hash": _registered_path_hash(selected_path),
                }
            )

    description = dataio.describe_export_source(str(source.get("path") or ""))
    if not description.get("ok"):
        raise RegisteredExportSelectionError(
            {"error": "invalid_export", "detail": description.get("error")}
        )
    return RegisteredExportSelection(
        source=copy.deepcopy(source),
        description=copy.deepcopy(description),
    )


def _registered_path_hash(path: str) -> str:
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]


@_registry_locked
def save_registry(
    patch: Dict[str, Any], *, _confirmed_path: str | None = None,
    _registered_identity: SourceIdentity | None = None,
) -> Dict[str, Any]:
    raw = _read_raw()
    removed_paths = set(_raw_removed_paths(raw))
    current = load_registry(registered_only=True)
    existing = {s["path"]: s for s in current["sources"]}
    requested_sources = patch.get("sources")
    for item in requested_sources if isinstance(requested_sources, list) else []:
        if isinstance(item, str):
            path, label = item, None
        elif isinstance(item, dict):
            path, label = item.get("path"), item.get("label")
        else:
            continue
        path = _norm_path(path) if isinstance(path, str) else ""
        if path:
            if path not in existing and path != _confirmed_path:
                return {"ok": False, "error": "source_not_registered"}
            source = _source_from_path(path, label=label)
            if path == _confirmed_path and not source.get("ok"):
                return {"ok": False, "error": source.get("error"), "source": source}
            # UI patches can edit labels/selections, never manufacture release receipts.
            previous = existing.get(source["path"], {})
            source.update(_registration_fields(previous))
            source.update(_kept_nonce(previous))
            if _registered_identity is not None and source["id"] == _registered_identity.registration_id:
                registered = _registration_fields({**_registered_identity.to_dict(), "id": source["id"]})
                if _registration_fields(previous) != registered:
                    # Another release claim at this path is a new registration.
                    source.pop("registration_nonce", None)
                for key in ("version", "source_id", "archive_sha256"):
                    source.pop(key, None)
                source.update(registered)
            existing[source["path"]] = source
            removed_paths.discard(source["path"])

    active_path = patch.get("active_path", current.get("active_path"))
    active_path = _norm_path(active_path) if isinstance(active_path, str) else None
    valid_paths = {path for path, source in existing.items() if source.get("ok")}
    if active_path not in valid_paths:
        active_path = None
    if patch.get("active_source"):
        active_source = str(patch.get("active_source"))
    elif "active_path" in patch and active_path:
        active_source = "manual"
    else:
        active_source = raw.get("active_source")
    crossdb_paths = patch.get("crossdb_paths", current.get("crossdb_paths") or [])
    crossdb_paths = [path for path in _dedup_paths(crossdb_paths) if path in valid_paths]

    persist_sources = [
        {
            "path": s["path"],
            "label": s.get("label"),
            "registered_at": s.get("registered_at"),
            **_registration_fields(s),
            "registration_nonce": _kept_nonce(s).get("registration_nonce") or secrets.token_hex(16),
            **({"source_kind": "synthetic"} if s.get("source_kind") == "synthetic" else {}),
        }
        for s in existing.values()
    ]
    _write_raw(
        {
            "sources": persist_sources,
            "active_path": active_path,
            "active_source": active_source,
            "crossdb_paths": crossdb_paths,
            "removed_paths": sorted(removed_paths),
            "updated_at": _now(),
        }
    )
    return load_registry()


@_registry_locked
def register_source(
    path: str, label: str | None = None, active: bool = True, crossdb: bool = True,
    *, source_identity: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Register an export; only host preparation may supply a release receipt.

    A fresh registration replaces any earlier release claim at this path.
    Browser registration/patch routes never accept ``source_identity``.
    """
    if not str(path or "").strip():
        return {"ok": False, "error": "data_root_not_configured"}
    norm = _norm_path(path)
    if not norm:
        return {"ok": False, "error": "invalid_export"}
    source = _source_from_path(norm, label=label)
    if not source.get("ok"):
        return {"ok": False, "error": source.get("error"), "source": source}
    registry = load_registry(registered_only=True)
    next_paths = list(registry.get("crossdb_paths") or [])
    if crossdb and source["path"] not in next_paths:
        next_paths.append(source["path"])
    return save_registry(
        {
            "sources": [source],
            "active_path": source["path"] if active else registry.get("active_path"),
            "active_source": (
                "registered_source" if active else registry.get("active_source")
            ),
            "crossdb_paths": next_paths,
        },
        _confirmed_path=source["path"],
        _registered_identity=SourceIdentity.from_record({
            **source, **dict(source_identity or {}),
            "database": source.get("database"), "registration_id": source["id"],
        }),
    )


@_registry_locked
def rename_source(path: str, label: str) -> Dict[str, Any]:
    """Rename a registered source in metadata only; never touches export files."""
    norm = _norm_path(path)
    clean_label = str(label or "").strip()
    if not clean_label:
        return {"ok": False, "error": "label_required", "path": norm}

    registry = load_registry(registered_only=True)
    current = next(
        (s for s in registry.get("sources", []) if s.get("path") == norm), None
    )
    if current is None:
        return {"ok": False, "error": "source_not_registered", "path": norm}

    raw = _read_raw()
    stored = raw.get("sources") if isinstance(raw.get("sources"), list) else []
    persist_sources: List[Dict[str, Any]] = []
    for item in stored:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        item_path = _norm_path(str(item.get("path")))
        if item_path == norm:
            persist_sources.append(
                {
                    "path": norm,
                    "label": clean_label,
                    "registered_at": item.get("registered_at")
                    or current.get("registered_at"),
                    **_registration_fields(current),
                    **_kept_nonce(item),
                    **({"source_kind": "synthetic"} if current.get("source_kind") == "synthetic" else {}),
                }
            )
        else:
            persist_sources.append(
                {
                    "path": item_path,
                    "label": item.get("label"),
                    "registered_at": item.get("registered_at"),
                    **_registration_fields(item),
                    **_kept_nonce(item),
                    **({"source_kind": "synthetic"} if item.get("source_kind") == "synthetic" else {}),
                }
            )
    _write_raw(
        {
            "sources": persist_sources,
            "active_path": raw.get("active_path") or registry.get("active_path"),
            "active_source": raw.get("active_source") or registry.get("active_source"),
            "crossdb_paths": raw.get("crossdb_paths")
            or registry.get("crossdb_paths")
            or [],
            "removed_paths": [p for p in _raw_removed_paths(raw) if p != norm],
            "updated_at": _now(),
        }
    )
    result = load_registry()
    result.update(
        {
            "action": "renamed_source_metadata",
            "path": norm,
            "label": clean_label,
            "disk_touched": False,
        }
    )
    return result


@_registry_locked
def acquire_path_lease(paths: Iterable[str]) -> SourcePathLease:
    """Lease the exact currently registered paths and snapshot their metadata."""
    requested = _dedup_paths(paths)
    registry = load_registry(registered_only=True)
    registered = {
        str(source.get("path")): source
        for source in registry.get("sources") or []
        if isinstance(source, dict) and source.get("ok") and source.get("path")
    }
    selected: List[Dict[str, Any]] = []
    for path in requested:
        source = registered.get(path)
        if source is None:
            raise SourcePathLeaseError(
                {
                    "error": "source_not_registered",
                    "path_hash": hashlib.sha256(path.encode("utf-8")).hexdigest()[:12],
                }
            )
        selected.append(source)
    if not selected:
        raise SourcePathLeaseError({"error": "source_path_lease_empty"})
    for path in requested:
        _PATH_LEASE_COUNTS[path] = int(_PATH_LEASE_COUNTS.get(path) or 0) + 1
    return SourcePathLease(selected)


@_registry_locked
def source_path_lease_count(path: str) -> int:
    """Return the process-local lease count for diagnostics and owner tests."""
    return int(_PATH_LEASE_COUNTS.get(_norm_path(path)) or 0)


@_registry_locked
def remove_source(path: str) -> Dict[str, Any]:
    """Unregister one source without deleting or modifying its export folder."""
    norm = _norm_path(path)
    lease_count = int(_PATH_LEASE_COUNTS.get(norm) or 0)
    if lease_count:
        return {
            "ok": False,
            "error": "source_path_leased",
            "path": norm,
            "lease_count": lease_count,
            "reason": "A running Cross-DB job is still reading this source.",
        }
    registry = load_registry(registered_only=True)
    current = next(
        (s for s in registry.get("sources", []) if s.get("path") == norm), None
    )
    if current is None:
        return {"ok": False, "error": "source_not_registered", "path": norm}

    raw = _read_raw()
    stored = raw.get("sources") if isinstance(raw.get("sources"), list) else []
    persist_sources = [
        {
            "path": _norm_path(str(item.get("path"))),
            "label": item.get("label"),
            "registered_at": item.get("registered_at"),
            **_registration_fields(item),
            **_kept_nonce(item),
        }
        for item in stored
        if isinstance(item, dict)
        and item.get("path")
        and _norm_path(str(item.get("path"))) != norm
    ]
    remaining_valid = [
        str(s["path"])
        for s in registry.get("sources", [])
        if s.get("ok") and s.get("path") != norm
    ]
    active_path = raw.get("active_path") or registry.get("active_path")
    active_path = _norm_path(active_path) if active_path else None
    if active_path == norm or active_path not in remaining_valid:
        active_path = remaining_valid[0] if remaining_valid else None
        active_source = "fallback" if active_path else None
    else:
        active_source = raw.get("active_source") or registry.get("active_source")

    raw_crossdb = raw.get("crossdb_paths") or registry.get("crossdb_paths") or []
    crossdb_paths = [
        p for p in _dedup_paths(raw_crossdb) if p != norm and p in remaining_valid
    ]
    removed_paths = set(_raw_removed_paths(raw))
    removed_paths.add(norm)
    _write_raw(
        {
            "sources": persist_sources,
            "active_path": active_path,
            "active_source": active_source,
            "crossdb_paths": crossdb_paths,
            "removed_paths": sorted(removed_paths),
            "updated_at": _now(),
        }
    )
    result = load_registry()
    result.update(
        {
            "action": "unregistered_source_only",
            "removed_path": norm,
            "disk_deleted": False,
        }
    )
    return result
