"""Private cache, secure download, and archive extraction for demo sources.

This owner is the only demo-source module allowed to resolve cache paths,
persist preparation markers, access the official archive URL, or unpack ZIP
members.  It depends only on the dependency-neutral contracts plus the source
registry needed to report readiness.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable, Iterator
from urllib.parse import urlparse
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from easyicu.webserver import hosted, state_paths, storage_locations
from easyicu.webserver import sources as source_store
from easyicu.webserver.export_producer_identity import native_export_producer_identity
from easyicu.webserver.demo_source_contracts import (
    CACHE_ENV,
    MARKER_SCHEMA,
    SOURCES,
    DemoSourceError,
    DemoSourcePaths,
    DemoSourceSpec,
    check_cancelled,
)

DEFAULT_CACHE_ROOT = state_paths.state_root() / "demo_sources"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_ZIP_ENTRIES = 5_000
CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def cache_root() -> Path:
    """Resolve the private cache root from the one supported override."""

    configured = os.getenv(CACHE_ENV)
    root = Path(configured).expanduser() if configured else (
        DEFAULT_CACHE_ROOT if hosted.is_hosted() else storage_locations.data_directory()
    )
    return root.resolve()


def current_export_dir(root: Path) -> Path:
    """Return the export folder the running extraction producer writes.

    Each producer identity gets its own folder: an older export stays exactly
    where studies bound it, and is never overwritten by a newer contract.
    """

    identity = native_export_producer_identity().removeprefix("sha256:")
    return root / "exports" / identity[:16]


def source_paths(source: DemoSourceSpec) -> DemoSourcePaths:
    """Compile all private paths for one immutable allowlist entry."""

    root = cache_root() / source.id
    if not os.getenv(CACHE_ENV) and not hosted.is_hosted() and storage_locations.data_directory_confirmed():
        # Completed and resumable older locations retain their markers and
        # coordinates. An unrecognised folder is never adopted as a cache.
        candidates = tuple(_paths_at(parent / source.id, source) for parent in (
            cache_root(), *storage_locations.previous_data_directories(), DEFAULT_CACHE_ROOT,
        ))
        for candidate in candidates:
            if export_ready(candidate, source):
                return candidate
        for candidate in candidates:
            if raw_ready(candidate, source) or archive_ready(candidate, source) or _resumable_partial_bytes(source, candidate):
                return candidate
    return _paths_at(root, source)


def _paths_at(root: Path, source: DemoSourceSpec) -> DemoSourcePaths:
    raw = root / "raw"
    export = current_export_dir(root)
    return DemoSourcePaths(
        root=root,
        archive=root / source.archive_filename,
        raw=raw,
        export=export,
        extracted_marker=raw / ".easyicu-demo-extracted.json",
        converted_marker=raw / ".easyicu-demo-converted.json",
        prepared_marker=export / ".easyicu-demo-prepared.json",
    )


def validate_prepare_destination(source: DemoSourceSpec, paths: DemoSourcePaths) -> None:
    """Fail before submitting work, without changing integrity or resume rules."""
    if export_ready(paths, source):
        return
    # The confirmation guards where a download lands. Data already on disk is
    # re-exported in place (source_paths keeps its folder), so nothing new is
    # written into an unconfirmed directory.
    on_disk = raw_ready(paths, source) or archive_ready(paths, source)
    if not os.getenv(CACHE_ENV) and not on_disk and not storage_locations.data_directory_confirmed():
        raise DemoSourceError("Confirm the data directory before downloading.",
                              code="data_directory_confirmation_required",
                              detail={"destination": str(cache_root())})
    try:
        storage_locations.validate_directory(paths.root.parent, required_bytes=(
            source.size_bytes + 2 * source.max_uncompressed_bytes
        ))
    except storage_locations.StorageLocationError as exc:
        raise DemoSourceError(exc.reason, code=exc.code, detail=exc.detail) from None


def now() -> str:
    """Return the canonical marker timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_marker(
    path: Path,
    source: DemoSourceSpec,
) -> dict[str, Any] | None:
    """Read a small, regular marker belonging to the exact release."""

    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if (
        payload.get("schema") != MARKER_SCHEMA
        or payload.get("source_id") != source.id
        or payload.get("version") != source.version
    ):
        return None
    return payload


def write_marker(
    path: Path,
    source: DemoSourceSpec,
    **payload: Any,
) -> None:
    """Atomically persist one private, release-bound readiness marker."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    document = {
        "schema": MARKER_SCHEMA,
        "source_id": source.id,
        "version": source.version,
        "updated_at": now(),
        **payload,
    }
    fd, raw_tmp = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        tmp.replace(path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def archive_ready(paths: DemoSourcePaths, source: DemoSourceSpec) -> bool:
    """Return whether the cached archive is a regular file of the fixed size."""

    try:
        return (
            not paths.archive.is_symlink()
            and paths.archive.is_file()
            and paths.archive.stat().st_size == source.size_bytes
        )
    except OSError:
        return False


def raw_ready(paths: DemoSourcePaths, source: DemoSourceSpec) -> bool:
    """Return whether secure extraction completed for this release."""

    return (
        paths.raw.is_dir()
        and not paths.raw.is_symlink()
        and read_marker(paths.extracted_marker, source) is not None
    )


def parquet_ready(paths: DemoSourcePaths, source: DemoSourceSpec) -> bool:
    """Return whether canonical table conversion completed."""

    return raw_ready(paths, source) and (
        read_marker(paths.converted_marker, source) is not None
    )


def write_export_marker(
    paths: DemoSourcePaths,
    source: DemoSourceSpec,
    *,
    archive_sha256: str,
    export: dict[str, Any],
) -> None:
    """Record a finished export together with the producer that wrote it."""

    write_marker(
        paths.prepared_marker,
        source,
        archive_sha256=archive_sha256,
        export=export,
        producer_identity=native_export_producer_identity(),
    )


def export_ready(paths: DemoSourcePaths, source: DemoSourceSpec) -> bool:
    """Return whether the running producer's export and its marker both exist.

    An export another producer wrote is not ready: its concepts, receipts, and
    row boundaries are those of the code that wrote it.
    """

    from easyicu.export_publication import unpublished_reason

    manifest = paths.export / "_manifest.json"
    if not (
        paths.export.is_dir()
        and not paths.export.is_symlink()
        and manifest.is_file()
        and not manifest.is_symlink()
        and unpublished_reason(paths.export) is None
    ):
        return False
    marker = read_marker(paths.prepared_marker, source)
    return (
        marker is not None
        and marker.get("producer_identity") == native_export_producer_identity()
    )


def verified_public_demo_replanning_export(
    export_path: str | Path,
) -> tuple[DemoSourceSpec, DemoSourcePaths] | None:
    """Identify an official historical export for choosing its original raw.

    An upgrade leaves a study bound to its previous producer's export. Its
    pinned release and producer-bound cache marker can still identify the
    source to plan from, but do not make the old export ready for reuse. The
    caller must also verify the manifest's exact raw binding and current raw
    receipts before offering that source choice.
    """
    candidate = Path(export_path).expanduser().absolute()
    for source in SOURCES:
        paths = source_paths(source)
        if candidate.parent != paths.root / "exports" or not source.archive_sha256:
            continue
        selected = replace(
            paths, export=candidate, prepared_marker=candidate / ".easyicu-demo-prepared.json",
        )
        try:
            manifest = candidate / "_manifest.json"
            if (candidate.resolve() != candidate or not candidate.is_dir()
                    or manifest.is_symlink() or not manifest.is_file()):
                return None
            marker = read_marker(selected.prepared_marker, source)
            producer = str((marker or {}).get("producer_identity") or "")
            if (marker is None or marker.get("archive_sha256") != source.archive_sha256
                    or re.fullmatch(r"sha256:[0-9a-f]{64}", producer) is None
                    or candidate.name != producer.removeprefix("sha256:")[:16]):
                return None
        except OSError:
            return None
        return source, selected
    return None


def verified_public_demo_raw(raw_path: str | Path) -> DemoSourceSpec | None:
    """Recognize a converted official cache from its release-bound receipts.

    Raw schemas cannot distinguish a demo from its parent. Only this owner's
    exact cache coordinate, pinned archive markers and current conversion
    inventory may refine that identity. This reads file metadata, not rows,
    and grants neither extraction nor analysis authority.
    """
    from easyicu.databases.profiles import get_database_profile
    from easyicu.databases.detection import detect_database_identity

    candidate = Path(raw_path).expanduser().absolute()
    for source in SOURCES:
        paths = source_paths(source)
        if candidate != paths.raw or not source.archive_sha256:
            continue
        try:
            if candidate.resolve() != candidate or not parquet_ready(paths, source):
                return None
            if not archive_ready(paths, source):
                return None
            for marker_path in (paths.extracted_marker, paths.converted_marker):
                marker = read_marker(marker_path, source)
                if marker is None or marker.get("archive_sha256") != source.archive_sha256:
                    return None
            manifest_path = candidate / "conversion_manifest.json"
            if (manifest_path.is_symlink() or not manifest_path.is_file()
                    or manifest_path.stat().st_size > 4 * 1024 * 1024):
                return None
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (not isinstance(manifest, dict)
                    or manifest.get("schema_version") != "easyicu.conversion_manifest/1"
                    or manifest.get("database") != source.database
                    or manifest.get("data_path") != str(candidate)):
                return None
            tables = manifest.get("tables")
            if not isinstance(tables, list) or not tables or len(tables) > MAX_ZIP_ENTRIES:
                return None
            outputs: set[Path] = set()
            for table in tables:
                if (not isinstance(table, dict)
                        or table.get("status") not in {"completed", "skipped"}
                        or table.get("data_quality_status") != "clean"
                        or table.get("bad_rows_skipped") != 0):
                    return None
                records = table.get("outputs")
                if not isinstance(records, list) or not records:
                    return None
                for record in [table.get("input"), *records]:
                    if not isinstance(record, dict) or record.get("exists") is not True:
                        return None
                    relative = Path(str(record.get("relative_path") or ""))
                    member = candidate / relative
                    if (relative.is_absolute() or ".." in relative.parts
                            or record.get("path") != str(member)
                            or member.resolve() != member or not member.is_file()):
                        return None
                    current = member.stat()
                    if (record.get("size_bytes") != current.st_size
                            or record.get("mtime_ns") != current.st_mtime_ns):
                        return None
                outputs.update(candidate / row["relative_path"] for row in records)
            if outputs != set(candidate.rglob("*.parquet")):
                return None
            profile = get_database_profile(source.database)
            if detect_database_identity(candidate, strict=False) not in {
                profile.key, profile.parent_key,
            }:
                return None
        except (OSError, ValueError, TypeError, KeyError):
            return None
        return source
    return None


def _verified_public_demo(export_path: str) -> DemoSourceSpec | None:
    """Identify an app-owned pinned public export using metadata, never labels."""
    if not export_path:
        return None
    candidate = Path(export_path).expanduser().absolute()
    for source in SOURCES:
        paths = source_paths(source)
        if candidate != paths.export or not source.archive_sha256:
            continue
        marker = read_marker(paths.prepared_marker, source)
        if export_ready(paths, source) and marker and marker.get("archive_sha256") == source.archive_sha256:
            return source
    return None


def egress_source_database(export_path: str, database: str) -> str:
    """Require manifest proof for a registered demo outside pinned storage.

    Pinned exports retain their archive/producer proof, scoped by
    ``public_demo_egress_scope`` at each clearance check. A release label is
    never used as an unregistered database identity to bypass clearance.
    """
    from easyicu.databases.profiles import get_database_profile
    from easyicu.research_agent.intake.export_package import (
        ExportPackageError, NATIVE_MANIFEST, inspect_export_layout,
    )
    from easyicu.research_agent.providers.client_trust import (
        PUBLIC_DEMO_MANIFEST_DATABASE_MISMATCH, PUBLIC_DEMO_MANIFEST_INVALID,
        ProviderConfigurationError, credentialed_source,
    )

    if credentialed_source(database):
        return database
    profile = get_database_profile(database)
    source = _verified_public_demo(export_path) or verified_public_demo_raw(export_path)
    if source and source.database == profile.key:
        return profile.key
    try:
        root = Path(export_path).expanduser()
        if not (root / NATIVE_MANIFEST).is_file():
            raise ExportPackageError("public demo requires a native export manifest")
        declared = inspect_export_layout(root)["database"]
    except (ValueError, OSError, RuntimeError) as exc:
        raise ProviderConfigurationError(PUBLIC_DEMO_MANIFEST_INVALID, "configured_provider") from exc
    if declared != profile.key:
        raise ProviderConfigurationError(PUBLIC_DEMO_MANIFEST_DATABASE_MISMATCH, "configured_provider")
    return profile.key


@contextmanager
def public_demo_egress_scope(export_path: str):
    """Recheck pinned-demo or generated non-patient proof in the job thread."""
    from easyicu.research_agent.providers.client_trust import public_demo_source_scope
    from easyicu.synthetic_source_provenance import synthetic_source_scope

    source = _verified_public_demo(export_path) or verified_public_demo_raw(export_path)
    with public_demo_source_scope(source.database if source else ""), synthetic_source_scope(export_path):
        yield


def superseded_exports(paths: DemoSourcePaths) -> list[Path]:
    """Earlier exports of this release that the running producer did not write.

    They stay in place for the studies bound to them; preparation only adds.
    """

    candidates = [paths.root / "export"]
    exports_root = paths.root / "exports"
    if exports_root.is_dir() and not exports_root.is_symlink():
        candidates.extend(sorted(exports_root.iterdir()))
    return [
        candidate
        for candidate in candidates
        if candidate != paths.export
        and candidate.is_dir()
        and not candidate.is_symlink()
        and (candidate / "_manifest.json").is_file()
    ]


def registry_state(paths: DemoSourcePaths) -> tuple[bool, bool]:
    """Read registration/active flags after the exact export passed validation."""

    try:
        return source_store.stored_registration_state(str(paths.export))
    except Exception:  # noqa: BLE001 - status must remain available if registry is bad.
        return False, False


def status_payload(source: DemoSourceSpec) -> dict[str, Any]:
    """Return cache readiness and a local user's visible destination."""

    paths = source_paths(source)
    partial_bytes = _resumable_partial_bytes(source, paths)
    is_archive_ready = archive_ready(paths, source)
    is_raw_ready = raw_ready(paths, source)
    is_parquet_ready = parquet_ready(paths, source)
    is_export_ready = export_ready(paths, source)
    registered, active = registry_state(paths) if is_export_ready else (False, False)
    if is_export_ready:
        state = "prepared"
    elif is_parquet_ready:
        state = "converted"
    elif is_raw_ready or is_archive_ready:
        state = "downloaded"
    else:
        state = "not_downloaded"
    marker = read_marker(paths.prepared_marker, source) if is_export_ready else None
    return {
        "state": state,
        **({} if hosted.is_hosted() else {
            "destination": str(paths.root.parent),
            "data_dir_confirmed": bool(os.getenv(CACHE_ENV)) or storage_locations.data_directory_confirmed(),
        }),
        "archive_ready": is_archive_ready,
        "raw_ready": is_raw_ready,
        "parquet_ready": is_parquet_ready,
        "export_ready": is_export_ready,
        # An earlier export exists, but the current extraction rules did not
        # write it; preparing again adds one without touching it.
        "export_update_required": (
            not is_export_ready and bool(superseded_exports(paths))
        ),
        "registered": registered,
        "active": active,
        "prepared_at": (marker or {}).get("updated_at"),
        "resume_available": partial_bytes > 0,
        "partial_bytes": partial_bytes,
    }


def _canonical_download_path(source: DemoSourceSpec) -> str:
    """Return the one PhysioNet redirect path allowed for this release."""

    landing = urlparse(source.landing_page).path.rstrip("/")
    prefix, _, version = landing.rpartition("/")
    return f"{prefix}/get-zip/{version}/"


def validate_official_response_url(
    raw_url: str,
    source: DemoSourceSpec | None = None,
) -> None:
    """Reject redirects outside the pinned HTTPS PhysioNet release."""

    parsed = urlparse(raw_url)
    try:
        port = parsed.port
    except ValueError as error:
        raise DemoSourceError("PhysioNet download used an invalid port") from error
    if (
        parsed.scheme != "https"
        or (parsed.hostname or "").lower() != "physionet.org"
        or port not in {None, 443}
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise DemoSourceError("PhysioNet download redirected to an untrusted host")
    if source is None:
        return
    allowed_paths = {
        urlparse(source.download_url).path,
        _canonical_download_path(source),
    }
    if parsed.path not in allowed_paths or parsed.query or parsed.fragment:
        raise DemoSourceError("PhysioNet download redirected outside the pinned release")


def validate_download_response_url(
    raw_url: str,
    source: DemoSourceSpec,
) -> None:
    """Allow only the exact PhysioNet release or its pinned GitHub mirror."""

    parsed = urlparse(raw_url)
    hostname = (parsed.hostname or "").lower()
    if hostname == "physionet.org":
        validate_official_response_url(raw_url, source)
        return
    try:
        port = parsed.port
    except ValueError as error:
        raise DemoSourceError("Demo mirror download used an invalid port") from error
    if (
        parsed.scheme != "https"
        or port not in {None, 443}
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise DemoSourceError("Demo mirror redirected to an untrusted host")
    if hostname == "github.com":
        mirror = urlparse(source.mirror_url or "")
        if (
            not source.mirror_url
            or parsed.path != mirror.path
            or parsed.query
            or parsed.fragment
        ):
            raise DemoSourceError("GitHub mirror redirected outside the pinned release")
        return
    if hostname == "release-assets.githubusercontent.com":
        # GitHub signs opaque release-asset URLs.  The allowlisted source size
        # and pinned SHA-256 remain the final immutable-content boundary.
        if not source.mirror_url or not parsed.path.startswith("/github-production-release-asset/"):
            raise DemoSourceError("GitHub mirror redirected outside release assets")
        return
    raise DemoSourceError("Demo download redirected to an untrusted host")


class _PinnedPhysioNetRedirectHandler(HTTPRedirectHandler):
    """Validate every official-or-mirror redirect before opening it."""

    def __init__(self, source: DemoSourceSpec) -> None:
        self._source = source
        super().__init__()

    def redirect_request(  # type: ignore[override]
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        validate_download_response_url(newurl, self._source)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def official_response(
    source: DemoSourceSpec,
    *,
    start_byte: int = 0,
    validator: str | None = None,
):
    """Open the pinned GitHub mirror, falling back to the PhysioNet release."""

    if start_byte < 0 or start_byte >= source.size_bytes:
        raise DemoSourceError("Official demo download resume offset is invalid")
    headers = {
        "User-Agent": "EasyICU/official-demo-preparer",
        "Accept-Encoding": "identity",
    }
    if start_byte:
        if not validator or validator.startswith("W/"):
            raise DemoSourceError("Official demo download has no strong resume validator")
        headers["Range"] = f"bytes={start_byte}-{source.size_bytes - 1}"
        headers["If-Range"] = validator
    opener = build_opener(_PinnedPhysioNetRedirectHandler(source))
    urls = [url for url in (source.mirror_url, source.download_url) if url]
    last_error: Exception | None = None
    for url in urls:
        request = Request(url, headers=headers)
        try:
            return opener.open(request, timeout=60)  # noqa: S310 - pinned URLs.
        except (URLError, TimeoutError, OSError) as error:
            last_error = error
    if last_error is not None:
        raise last_error
    raise DemoSourceError("Official demo release has no download transport")


def _header(response: BinaryIO, name: str) -> str | None:
    """Read and normalize one HTTP response header."""

    value = getattr(response, "headers", {}).get(name)
    return str(value).strip() if value is not None else None


def _declared_length(response: BinaryIO) -> int | None:
    """Parse Content-Length strictly when the server supplies it."""

    raw = _header(response, "Content-Length")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError) as error:
        raise DemoSourceError(
            "Official demo download has an unsafe content length"
        ) from error


def _response_status(response: BinaryIO) -> int | None:
    """Read the final HTTP status from urllib and test doubles."""

    raw = getattr(response, "status", None)
    if raw is None:
        getcode = getattr(response, "getcode", None)
        raw = getcode() if callable(getcode) else None
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _strong_etag(response: BinaryIO) -> str | None:
    """Return a strong entity tag suitable for If-Range."""

    value = _header(response, "ETag")
    if not value or value.startswith("W/"):
        return None
    return value


def _validate_download_response(
    response: BinaryIO,
    source: DemoSourceSpec,
    *,
    start_byte: int,
    validator: str | None,
) -> bool:
    """Validate a full or ranged response; return whether it may be appended."""

    encoding = (_header(response, "Content-Encoding") or "identity").lower()
    if encoding != "identity":
        raise DemoSourceError("Official demo download used unsupported content encoding")
    content_type = (_header(response, "Content-Type") or "").split(";", 1)[0].lower()
    if content_type and content_type not in {
        "application/zip",
        "application/octet-stream",
    }:
        raise DemoSourceError("Official demo response is not a ZIP download")

    status = _response_status(response)
    if start_byte and status == 200:
        return False
    if start_byte:
        if status != 206:
            raise DemoSourceError("Official demo resume response status is invalid")
        match = CONTENT_RANGE_RE.fullmatch(_header(response, "Content-Range") or "")
        if not match:
            raise DemoSourceError("Official demo resume range is invalid")
        first, last, total = (int(value) for value in match.groups())
        if (
            first != start_byte
            or last != source.size_bytes - 1
            or total != source.size_bytes
        ):
            raise DemoSourceError("Official demo resume range does not match the release")
        if not validator or _strong_etag(response) != validator:
            raise DemoSourceError("Official demo resume validator changed")
        return True
    if status not in {None, 200}:
        raise DemoSourceError("Official demo download response status is invalid")
    return False


def stream_response(
    response: BinaryIO,
    destination: Path,
    *,
    expected_size: int,
    max_size: int,
    job: Any,
    resume_from: int = 0,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[int, str]:
    """Stream a full or verified ranged response under fixed byte bounds."""

    if expected_size < 1 or expected_size > max_size:
        raise DemoSourceError("Official demo download size exceeds its release limit")
    if resume_from < 0 or resume_from >= expected_size:
        raise DemoSourceError("Official demo download resume offset is invalid")
    remaining = expected_size - resume_from
    declared = _declared_length(response)
    if declared is not None and (declared < 1 or declared > remaining):
        raise DemoSourceError("Official demo download has an unsafe content length")
    if declared is not None and declared != remaining:
        raise DemoSourceError("Official demo download size does not match the release")

    digest = hashlib.sha256()
    if resume_from:
        try:
            if (
                destination.is_symlink()
                or not destination.is_file()
                or destination.stat().st_size != resume_from
            ):
                raise DemoSourceError("Official demo partial download state is unsafe")
        except OSError as error:
            raise DemoSourceError(
                "Official demo partial download state is unavailable"
            ) from error
        with destination.open("rb") as existing:
            for chunk in iter(lambda: existing.read(DOWNLOAD_CHUNK_BYTES), b""):
                digest.update(chunk)
        mode = "ab"
    else:
        mode = "xb"

    received = resume_from
    response_received = 0
    started = clock()
    with destination.open(mode) as handle:
        if not resume_from:
            os.chmod(destination, 0o600)
        while True:
            check_cancelled(job, "download")
            chunk = response.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            received += len(chunk)
            response_received += len(chunk)
            if received > max_size:
                raise DemoSourceError("Official demo download exceeded its size limit")
            digest.update(chunk)
            handle.write(chunk)
            elapsed = max(clock() - started, 0.001)
            rate = max(1, int(response_received / elapsed))
            eta = max(0, int(round((expected_size - received) / rate)))
            job.emit(
                {
                    "type": "progress",
                    "phase": "download",
                    "stage": "streaming",
                    "bytes_received": received,
                    "bytes_total": expected_size,
                    "resume_from_bytes": resume_from,
                    "download_rate_bps": rate,
                    "eta_seconds": eta,
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    if received != expected_size or (
        declared is not None and response_received != declared
    ):
        raise DemoSourceError("Official demo download ended before the expected size")
    return received, digest.hexdigest()


def sha256_file(path: Path) -> str:
    """Hash a cached archive without loading it into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _partial_paths(
    source: DemoSourceSpec,
    paths: DemoSourcePaths,
) -> tuple[Path, Path]:
    """Return deterministic private paths for resumable bytes and their receipt."""

    return (
        paths.root / f".{source.archive_filename}.part",
        paths.root / f".{source.archive_filename}.part.json",
    )


def _resumable_partial_bytes(
    source: DemoSourceSpec,
    paths: DemoSourcePaths,
) -> int:
    """Return only a safe, validator-bound partial byte count for public status."""

    partial, receipt = _partial_paths(source, paths)
    try:
        if partial.is_symlink() or not partial.is_file():
            return 0
        size = partial.stat().st_size
    except OSError:
        return 0
    if size <= 0 or size >= source.size_bytes:
        return 0
    marker = read_marker(receipt, source) or {}
    validator = marker.get("strong_etag")
    if (
        marker.get("expected_size") != source.size_bytes
        or not isinstance(validator, str)
        or not validator
        or validator.startswith("W/")
    ):
        return 0
    return size


def _clear_partial(partial: Path, receipt: Path) -> None:
    """Remove only the two exact private partial files, rejecting directories."""

    for target in (partial, receipt):
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            raise DemoSourceError("Official demo partial download path is unsafe")


def _resume_state(
    source: DemoSourceSpec,
    partial: Path,
    receipt: Path,
) -> tuple[int, str | None]:
    """Return a verified resumable offset and strong validator."""

    if partial.is_symlink():
        raise DemoSourceError("Official demo partial download path is unsafe")
    if not partial.exists():
        if receipt.is_symlink() or receipt.is_file():
            receipt.unlink()
        elif receipt.exists():
            raise DemoSourceError("Official demo partial receipt path is unsafe")
        return 0, None
    if not partial.is_file():
        raise DemoSourceError("Official demo partial download path is unsafe")
    try:
        size = partial.stat().st_size
    except OSError as error:
        raise DemoSourceError(
            "Official demo partial download state is unavailable"
        ) from error
    if size <= 0 or size > source.size_bytes:
        _clear_partial(partial, receipt)
        return 0, None
    if size == source.size_bytes:
        return size, None

    marker = read_marker(receipt, source) or {}
    validator = marker.get("strong_etag")
    if (
        marker.get("expected_size") != source.size_bytes
        or not isinstance(validator, str)
        or not validator
        or validator.startswith("W/")
    ):
        _clear_partial(partial, receipt)
        return 0, None
    return size, validator


def _validate_zip_archive(path: Path) -> None:
    """Validate the completed archive before it may replace the cache target."""

    if not zipfile.is_zipfile(path):
        raise DemoSourceError("Official demo response is not a valid ZIP archive")
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
    if bad_member:
        raise DemoSourceError("Official demo ZIP failed its CRC integrity check")


def _finish_partial_archive(
    source: DemoSourceSpec,
    paths: DemoSourcePaths,
    partial: Path,
    receipt: Path,
    job: Any,
    *,
    resume_from: int,
) -> str:
    """Integrity-check and atomically promote a completed partial archive."""

    try:
        _validate_zip_archive(partial)
        digest = sha256_file(partial)
        if source.archive_sha256 and digest != source.archive_sha256:
            raise DemoSourceError(
                "Official demo archive SHA-256 does not match the pinned release"
            )
    except Exception:
        _clear_partial(partial, receipt)
        raise
    partial.replace(paths.archive)
    if receipt.is_symlink() or receipt.is_file():
        receipt.unlink()
    elif receipt.exists():
        raise DemoSourceError("Official demo partial receipt path is unsafe")
    job.emit(
        {
            "type": "progress",
            "phase": "download",
            "stage": "complete",
            "bytes_received": source.size_bytes,
            "bytes_total": source.size_bytes,
            "resume_from_bytes": resume_from,
            "sha256": digest,
        }
    )
    return digest


def download_archive(
    source: DemoSourceSpec,
    paths: DemoSourcePaths,
    job: Any,
) -> tuple[str, bool]:
    """Download and validate the exact official archive, or reuse it."""

    if archive_ready(paths, source):
        try:
            _validate_zip_archive(paths.archive)
            digest = sha256_file(paths.archive)
            if source.archive_sha256 and digest != source.archive_sha256:
                raise DemoSourceError(
                    "Cached demo archive SHA-256 does not match the pinned release"
                )
        except DemoSourceError:
            pass
        else:
            partial, receipt = _partial_paths(source, paths)
            _clear_partial(partial, receipt)
            job.emit(
                {
                    "type": "progress",
                    "phase": "download",
                    "stage": "reused",
                    "bytes_received": source.size_bytes,
                    "bytes_total": source.size_bytes,
                }
            )
            return digest, True

    paths.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    partial, receipt = _partial_paths(source, paths)
    offset, validator = _resume_state(source, partial, receipt)
    if offset == source.size_bytes:
        digest = _finish_partial_archive(
            source,
            paths,
            partial,
            receipt,
            job,
            resume_from=offset,
        )
        return digest, False

    job.emit(
        {
            "type": "progress",
            "phase": "download",
            "stage": "resuming" if offset else "starting",
            "bytes_received": offset,
            "bytes_total": source.size_bytes,
            "resume_from_bytes": offset,
        }
    )

    try:
        with official_response(
            source,
            start_byte=offset,
            validator=validator,
        ) as response:
            final_url = getattr(response, "geturl", lambda: source.download_url)()
            validate_download_response_url(str(final_url), source)
            try:
                may_append = _validate_download_response(
                    response,
                    source,
                    start_byte=offset,
                    validator=validator,
                )
            except DemoSourceError:
                if offset:
                    _clear_partial(partial, receipt)
                raise
            if offset and not may_append:
                _clear_partial(partial, receipt)
                offset = 0
                validator = None
                job.emit(
                    {
                        "type": "progress",
                        "phase": "download",
                        "stage": "restarting",
                        "bytes_received": 0,
                        "bytes_total": source.size_bytes,
                        "resume_from_bytes": 0,
                    }
                )
            if not may_append:
                validator = _strong_etag(response)
                if validator:
                    write_marker(
                        receipt,
                        source,
                        expected_size=source.size_bytes,
                        strong_etag=validator,
                    )
            stream_response(
                response,
                partial,
                expected_size=source.size_bytes,
                max_size=source.max_download_bytes,
                job=job,
                resume_from=offset,
            )
    except Exception:
        marker = read_marker(receipt, source) or {}
        resumable = (
            isinstance(marker.get("strong_etag"), str)
            and not str(marker.get("strong_etag")).startswith("W/")
        )
        if not resumable:
            _clear_partial(partial, receipt)
        raise

    digest = _finish_partial_archive(
        source,
        paths,
        partial,
        receipt,
        job,
        resume_from=offset,
    )
    return digest, False


def safe_zip_members(
    archive: zipfile.ZipFile,
    *,
    max_uncompressed_bytes: int,
) -> Iterator[tuple[zipfile.ZipInfo, PurePosixPath]]:
    """Yield normalized regular ZIP members under aggregate safety bounds."""

    infos = archive.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise DemoSourceError("Official demo ZIP contains too many entries")
    total = 0
    seen: set[str] = set()
    for info in infos:
        raw_name = info.filename
        if "\x00" in raw_name:
            raise DemoSourceError("ZIP member contains a null byte")
        normalized = raw_name.replace("\\", "/")
        member = PurePosixPath(normalized)
        parts = tuple(part for part in member.parts if part not in {"", "."})
        if not parts or member.is_absolute() or ".." in parts or parts[0].endswith(":"):
            raise DemoSourceError(f"Unsafe ZIP member path: {raw_name}")
        clean = PurePosixPath(*parts)
        clean_key = clean.as_posix().casefold()
        if clean_key in seen:
            raise DemoSourceError(f"Duplicate ZIP member path: {raw_name}")
        seen.add(clean_key)

        unix_mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(unix_mode)
        if stat.S_ISLNK(unix_mode):
            raise DemoSourceError(f"ZIP links are not allowed: {raw_name}")
        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise DemoSourceError(f"Unsupported ZIP member type: {raw_name}")
        if info.flag_bits & 0x1:
            raise DemoSourceError(f"Encrypted ZIP members are not allowed: {raw_name}")
        if info.file_size < 0 or info.file_size > max_uncompressed_bytes:
            raise DemoSourceError(f"ZIP member exceeds extraction limit: {raw_name}")
        total += info.file_size
        if total > max_uncompressed_bytes:
            raise DemoSourceError("Official demo ZIP exceeds its extraction limit")
        if (
            info.compress_size > 0
            and info.file_size > 0
            and info.file_size / info.compress_size > 1_000
        ):
            raise DemoSourceError(f"ZIP member compression ratio is unsafe: {raw_name}")
        yield info, clean


def safe_extract_zip(
    archive_path: str | Path,
    destination: str | Path,
    *,
    max_uncompressed_bytes: int,
) -> dict[str, int]:
    """Extract a ZIP while rejecting traversal, links, special files and bombs."""

    archive_path = Path(archive_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    base = destination.resolve()
    extracted_files = 0
    extracted_bytes = 0
    with zipfile.ZipFile(archive_path) as archive:
        members = list(
            safe_zip_members(
                archive,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
        )
        for info, member in members:
            target = (base / Path(*member.parts)).resolve()
            try:
                target.relative_to(base)
            except ValueError as exc:
                raise DemoSourceError(
                    f"Unsafe ZIP member path: {info.filename}"
                ) from exc
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True, mode=0o700)
                continue
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if target.exists() or target.is_symlink():
                raise DemoSourceError(
                    f"Duplicate ZIP extraction target: {info.filename}"
                )
            written = 0
            with archive.open(info, "r") as source, target.open("xb") as output:
                os.chmod(target, 0o600)
                while True:
                    chunk = source.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    extracted_bytes += len(chunk)
                    if (
                        written > info.file_size
                        or extracted_bytes > max_uncompressed_bytes
                    ):
                        raise DemoSourceError("ZIP expanded beyond its declared limit")
                    output.write(chunk)
            if written != info.file_size:
                raise DemoSourceError(f"ZIP member size mismatch: {info.filename}")
            extracted_files += 1
    return {"files": extracted_files, "bytes": extracted_bytes}


def replace_directory_atomically(staged: Path, destination: Path) -> None:
    """Swap a staged directory into place, restoring the old one on failure."""

    stale: Path | None = None
    if destination.exists() or destination.is_symlink():
        stale = destination.parent / f".{destination.name}.stale-{uuid.uuid4().hex}"
        destination.replace(stale)
    try:
        staged.replace(destination)
    except Exception:
        if stale is not None and stale.exists() and not destination.exists():
            stale.replace(destination)
        raise
    if stale is not None:
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
        else:
            shutil.rmtree(stale)


def extract_archive(
    source: DemoSourceSpec,
    paths: DemoSourcePaths,
    archive_sha256: str,
    job: Any,
) -> bool:
    """Securely extract an archive into the private cache, or reuse it."""

    if raw_ready(paths, source):
        job.emit({"type": "progress", "phase": "extract", "stage": "reused"})
        return True
    check_cancelled(job, "extract")
    staged = paths.root / f".raw-{uuid.uuid4().hex}.tmp"
    job.emit({"type": "progress", "phase": "extract", "stage": "starting"})
    try:
        summary = safe_extract_zip(
            paths.archive,
            staged,
            max_uncompressed_bytes=source.max_uncompressed_bytes,
        )
        write_marker(
            staged / paths.extracted_marker.name,
            source,
            archive_sha256=archive_sha256,
            extracted_files=summary["files"],
            extracted_bytes=summary["bytes"],
        )
        replace_directory_atomically(staged, paths.raw)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    job.emit(
        {
            "type": "progress",
            "phase": "extract",
            "stage": "complete",
            **summary,
        }
    )
    return False


__all__ = [
    "DEFAULT_CACHE_ROOT",
    "DOWNLOAD_CHUNK_BYTES",
    "MAX_ZIP_ENTRIES",
    "archive_ready",
    "cache_root",
    "download_archive",
    "export_ready",
    "extract_archive",
    "official_response",
    "parquet_ready",
    "raw_ready",
    "read_marker",
    "registry_state",
    "replace_directory_atomically",
    "safe_extract_zip",
    "safe_zip_members",
    "sha256_file",
    "source_paths",
    "status_payload",
    "stream_response",
    "validate_download_response_url",
    "validate_official_response_url",
    "verified_public_demo_replanning_export",
    "write_marker",
]


@contextmanager
def public_demo_replay_scope(*, export_path: Path, database: str, profile_ref: str, synthetic_source: bool = False):
    """Use the egress owner's manifest/pinned-release proof, never a label."""
    from easyicu.research_agent.providers.client_trust import (
        ACCEPTANCE_PROFILE_REF, TEST_PROFILE_REF, ReplayScope,
        _bind_public_demo_replay_scope, _reset_public_demo_replay_scope,
        _require_replay_deployment,
    )
    from easyicu.research_agent.providers.protocol import PublicDemoIdentity, ReplayError

    _require_replay_deployment()

    if profile_ref not in {ACCEPTANCE_PROFILE_REF, TEST_PROFILE_REF}:
        raise ReplayError("model_replay_profile_forbidden")
    if synthetic_source:
        from easyicu.synthetic_desktop_source import PROVENANCE_DATABASE

        if profile_ref != ACCEPTANCE_PROFILE_REF or os.environ.get("EASYICU_DEPLOYMENT") != "desktop":
            raise ReplayError("model_replay_profile_forbidden")
        source = _verified_synthetic_replay_source(export_path, database)
        identity_database = PROVENANCE_DATABASE
    else:
        source = next((item for item in SOURCES if item.database == database), None)
        identity_database = database
    if source is None:
        raise ReplayError("model_replay_source_forbidden")
    # MIMIC's public demo deliberately shares the miiv database profile. Only
    # the pinned export owner can attest this exception, never the caller.
    if database == "miiv" and _verified_public_demo(str(export_path)) != source:
        raise ReplayError("model_replay_source_forbidden")
    egress_source_database(str(export_path), database)
    scope = ReplayScope(PublicDemoIdentity(source_id=source.id, database=identity_database,
        version=source.version, archive_sha256=source.archive_sha256), profile_ref, Path(export_path).resolve(),
        database=database, scripted=synthetic_source)
    token = _bind_public_demo_replay_scope(scope)
    try:
        with public_demo_egress_scope(str(export_path)):
            yield scope
    finally:
        _reset_public_demo_replay_scope(token)


def _verified_synthetic_replay_source(export_path: Path, database: str) -> DemoSourceSpec | None:
    from easyicu.synthetic_desktop_source import source_spec

    source = source_spec()
    paths = source_paths(source)
    if (database != source.database or not os.getenv(CACHE_ENV) or export_path.absolute() != paths.export
            or paths.export.resolve() != paths.export or not export_ready(paths, source)
            or paths.archive.resolve() != paths.archive or not archive_ready(paths, source)):
        return None
    marker = read_marker(paths.prepared_marker, source)
    exported = (marker or {}).get("export")
    if (marker and marker.get("archive_sha256") == source.archive_sha256 == sha256_file(paths.archive)
            and isinstance(exported, dict)
            and exported.get("manifest_sha256") == sha256_file(paths.export / "_manifest.json")):
        return source
    return None
