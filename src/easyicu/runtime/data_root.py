"""Explicit ICU data root resolver and read-only candidate discovery (X70-X75)."""

from contextlib import suppress
import json
import os
from pathlib import Path
import platform
import re
import stat
import time

from easyicu.databases import profiles
from easyicu.databases.detection import _path_candidate, detect_database_identity
from easyicu.io.data_paths import _normalized_label, _path_looks_like_database
from easyicu.runtime.platform_compat import SecureDirectory

_MANIFESTS = ("easyicu_export_manifest.json", "_manifest.json")
_LAYOUT = {"hosp", "icu", "core"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class DataRootError(ValueError):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code


def _path(raw, allow):
    try:
        raw = os.fspath(raw) if raw is not None else ""
        if _CONTROL.search(raw):
            raise ValueError
        if not raw.strip():
            return None
        p = Path(raw.strip()).expanduser().resolve()
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        raise DataRootError("data_root_invalid", "Invalid path.") from exc
    if allow and not allow(p):
        raise DataRootError("data_root_disallowed", "Disallowed.")
    return p


def _json(path, limit):
    with SecureDirectory(path.parent) as folder:
        if stat.S_ISREG(folder.stat(path.name).st_mode):
            flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(folder.open(path.name, flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    return None
                if info.st_size <= limit:
                    return json.loads(stream.read(limit))
    return None


def _manifest(path):
    with suppress(OSError, ValueError, RecursionError):
        doc = _json(path, 65_536)
        db = doc.get("database") if isinstance(doc, dict) else None
        if isinstance(db, str) and db in profiles.DATABASE_ALIASES:
            return db
    return None


def _dir(p, origin, db, allow, exists=True):
    if exists and not p.is_dir():
        code = "env_data_path_invalid" if origin == "env" else "data_root_not_found"
        raise DataRootError(code, "Missing directory.")
    if db and p.is_dir():
        aliases = {_normalized_label(x) for x in (db, *profiles.DATABASE_ALIASES[db])}
        if _normalized_label(p.name) not in aliases and not _path_looks_like_database(
            str(p)
        ):
            for child in p.iterdir():
                if _normalized_label(child.name) in aliases:
                    p = _path(child, allow)
                    break
        for child in sorted(p.glob("[0-9]*"), reverse=True):
            if (target := _path(child, allow)).is_dir():
                p = target
                break
        actual = next(filter(None, (_manifest(p / n) for n in _MANIFESTS)), None)
        actual = actual or detect_database_identity(p, strict=False)
        if actual != db and (exists or actual != "unknown"):
            raise DataRootError(
                "data_root_database_mismatch", "Database identity differs."
            )
    return dict(path=p, origin=origin, database=db)


def resolve_data_root(
    path=None, db=None, admitted=(), cfg=None, env=None, allow=None, exists=True
):
    try:
        if db and _CONTROL.search(db):
            raise ValueError
        db = profiles.normalize_database_key(db) if db else None
        env = os.environ if env is None else env
        if p := _path(path, allow):
            return _dir(p, "explicit", db, allow, exists)
        if p := _path(env.get("EASYICU_DATA_PATH"), allow):
            return _dir(p, "env", db, allow)
    except DataRootError:
        raise
    except (KeyError, OSError, ValueError, RuntimeError, TypeError) as exc:
        raise DataRootError("data_root_invalid", "Invalid data root.") from exc
    for row in admitted:
        row = row if isinstance(row, dict) else dict(path=row)
        with suppress(ValueError, KeyError, OSError, RuntimeError):
            key = row.get("database") or db
            if key:
                key = profiles.normalize_database_key(key)
            if db in (None, key) and (p := _path(row.get("path"), allow)):
                return _dir(p, "admitted_registration", key, allow)
    with suppress(ValueError, OSError, RuntimeError):
        if p := _path(cfg, allow):
            return _dir(p, "settings", db, allow)
    return None


def require_data_root(path=None, **kw):
    if (res := resolve_data_root(path, **kw)) is not None:
        return res
    raise DataRootError("data_root_not_configured", "Choose a data folder first.")


def historical_os_data_roots(system=None, home=None, env=None):
    system = system or platform.system()
    env = os.environ if env is None else env
    home = Path(home or Path.home()).expanduser()
    if system == "Windows":
        roots = [
            (Path(env[k]) / "easyicu", f"windows_{k.lower()}")
            for k in ("LOCALAPPDATA", "APPDATA")
            if env.get(k)
        ]
        return tuple(roots or [(home / "easyicu", "windows_home")])
    if system == "Darwin":
        return ((home / "Library/Application Support/easyicu", "macos_app_support"),)
    roots = (
        [((Path(env["XDG_DATA_HOME"]) / "easyicu"), "xdg_data_home")]
        if env.get("XDG_DATA_HOME")
        else []
    )
    roots.append((home / ".local/share/easyicu", "xdg_data_home"))
    return tuple(dict.fromkeys(roots))


def _entries(folder, budget, deadline):
    if time.monotonic() >= deadline:
        return
    with suppress(OSError), SecureDirectory(folder) as secure:
        with os.scandir(folder if secure.fd is None else secure.fd) as entries:
            for _, entry in zip(budget, entries):
                if time.monotonic() >= deadline:
                    break
                if not entry.name.startswith("."):
                    yield folder / entry.name, entry.stat(follow_symlinks=False).st_mode


def _probe(folder, entries, depth, deadline):
    items = list(entries(folder))
    files = [p for p, mode in items if stat.S_ISREG(mode)]
    dirs = [p for p, mode in items if stat.S_ISDIR(mode)]
    manifest = [p for p in files if p.name.casefold() in _MANIFESTS]
    layout = [p for p in dirs if p.name.casefold() in _LAYOUT]
    for child in layout if depth < 2 else ():
        files.extend(p for p, m in entries(child) if stat.S_ISREG(m))
    names = [p.name.casefold() for p in files]
    csv = sum(n.endswith((".csv", ".csv.gz")) for n in names)
    pq = sum(n.endswith(".parquet") for n in names)
    if not csv + pq or time.monotonic() >= deadline:
        return None, dirs
    db = next(filter(None, map(_manifest, manifest)), None) or _path_candidate(folder)
    tables = {n.split(".")[0] for n in names}
    if not db and "icustays" in tables:
        db = "miiv" if layout else "mimic"
    if not db and tables & {"apachepatientresult", "vitalperiodic"}:
        db = "eicu"
    row = dict(database=db, parquet_count=pq, csv_count=csv)
    return row if db else None, dirs


def discover_data_root_candidates(database=None, roots=None, admitted=(), allow=None):
    deadline, budget, found = time.monotonic() + 2, iter(range(64)), {}

    def entries(folder):
        if not allow or allow(folder):
            yield from _entries(folder, budget, deadline)

    with suppress(KeyError):
        want = profiles.normalize_database_key(database) if database else None
        for root, origin in historical_os_data_roots() if roots is None else roots:
            queue = [(Path(root).absolute(), 0)]
            for folder, depth in queue:
                row, dirs = _probe(folder, entries, depth, deadline)
                if row and want in (None, db := row["database"]):
                    name = str(folder)
                    registered = name in admitted or folder in admitted
                    row.update(path=name, origin=origin, admitted=registered)
                    row["database_label"] = profiles.DATABASE_LABELS.get(db, db)
                    found[folder] = row
                elif not row and depth < 2:
                    queue.extend(
                        (p, depth + 1) for p in dirs if p.name.casefold() not in _LAYOUT
                    )
    rows = sorted(found.values(), key=lambda row: (not row["admitted"], row["path"]))
    return dict(ok=True, selected=None, candidates=rows)
