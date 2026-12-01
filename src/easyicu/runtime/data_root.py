"""Explicit ICU data root resolver and read-only candidate discovery (X70-X75)."""

from contextlib import suppress
from functools import partial
import json
import os
from pathlib import Path
import platform
import re
import stat
import time

import pandas as pd
from pyarrow.parquet import read_schema

from easyicu.databases import profiles
from easyicu.databases.detection import _path_candidate
from easyicu.io.data_paths import _normalized_label
from easyicu.runtime.platform_compat import SecureDirectory

_MANIFESTS = ("easyicu_export_manifest.json", "_manifest.json")
_LAYOUT = {"hosp", "icu", "core"}
_MARKERS = {
    "eicu": {"apachepatientresult", "vitalperiodic"},
    "aumc": {"numericitems"},
    "hirid": {"general_table", "observations"},
    "sic": {"cases", "data_float_h_bucket"},
}
_SCHEMA = {
    "icustays": {"stay_id": "miiv", "icustay_id": "mimic"},
    "patient": {"patientunitstayid": "eicu"},
}
_TABLE = re.compile(r"(.+)\.(csv(?:\.gz)?|parquet)$")
_EVIDENCE = {"demographics", "icustays", "patient", "patients"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class DataRootError(ValueError):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code


def _path(raw, allow):
    raw = os.fspath(raw) if raw is not None else ""
    if _CONTROL.search(raw):
        raise ValueError
    if not raw.strip():
        return None
    p = Path(raw.strip()).expanduser().resolve()
    if allow and not allow(p):
        raise DataRootError("data_root_disallowed", "Disallowed.")
    return p


def _read_metadata(path, limit=None):
    with SecureDirectory(path.parent) as folder:
        before = folder.stat(path.name)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise OSError("Unsafe file.")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(folder.open(path.name, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not os.path.samestat(before, info) or info.st_nlink != 1:
                raise OSError("Unsafe file.")
            if limit is not None:
                data = stream.read(limit + 1)
                return json.loads(data) if len(data) <= limit else None
            suffix = path.suffix.casefold()
            if suffix == ".parquet":
                return read_schema(stream).names
            compression = "gzip" if suffix == ".gz" else None
            return pd.read_csv(stream, nrows=0, compression=compression).columns


_json = _read_metadata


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
    choices = (("admitted_registration", admitted), ("settings", (dict(path=cfg),)))
    for origin, candidates in choices:
        for row in candidates:
            row = row if isinstance(row, dict) else dict(path=row)
            with suppress(ValueError, KeyError, OSError, RuntimeError, TypeError):
                key = row.get("database") or db
                key = profiles.normalize_database_key(key) if key else None
                if db in (None, key) and (p := _path(row.get("path"), allow)):
                    return _dir(p, origin, key, allow)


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
    default = home / ".local/share"
    roots = dict.fromkeys((Path(env.get("XDG_DATA_HOME") or default), default))
    return tuple((p / "easyicu", "xdg_data_home") for p in roots)


def _entries(budget, deadline, allow, strict, folder):
    files, dirs = [], []
    if time.monotonic() >= deadline or (allow and not allow(folder)):
        return files, dirs
    with SecureDirectory(folder) as secure:
        with os.scandir(folder if secure.fd is None else secure.fd) as entries:
            for _, entry in zip(budget, entries):
                if time.monotonic() >= deadline:
                    break
                p, info = folder / entry.name, entry.stat(follow_symlinks=False)
                directory = stat.S_ISDIR(info.st_mode)
                attributes = getattr(info, "st_file_attributes", 0)
                safe = not attributes & 0x400
                if (
                    safe
                    and stat.S_ISREG(info.st_mode)
                    and os.name == "nt"
                    and info.st_nlink == info.st_ino == 0
                ):
                    # Match the metadata available without a scandir inode.
                    current = secure.stat(entry.name)
                    safe = (
                        info.st_size == current.st_size
                        and info.st_mtime_ns == current.st_mtime_ns
                        and attributes == getattr(current, "st_file_attributes", 0)
                    )
                    info = current
                regular = stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                if safe and (regular or directory) and (not allow or allow(p)):
                    (files if regular else dirs).append(p)
                elif strict:
                    raise DataRootError("data_root_disallowed", "Unsafe descendant.")
    return files, dirs


def _probe(folder, files, dirs, entries):
    manifests = [p for p in files if p.name.casefold() in _MANIFESTS]
    for p in (child for child in dirs if child.name.casefold() in _LAYOUT):
        files += entries(p)[0]
    tables, actual, counts = set(), set(), dict(csv=0, parquet=0)
    for p in files:
        if not (match := _TABLE.fullmatch(p.name.casefold())):
            continue
        table, ext = match.groups()
        tables.add(table)
        counts[ext.removesuffix(".gz")] += 1
        if schema := _SCHEMA.get(table):
            with suppress(OSError, ValueError, EOFError):
                columns = map(str.casefold, _read_metadata(p))
                actual.update(schema[c] for c in columns if c in schema)
        if table == "icustays" and p.parent != folder:
            actual.add("miiv")
    actual.update(db for db, markers in _MARKERS.items() if markers & tables)
    declared = set()
    for path in manifests:
        with suppress(OSError, ValueError, RecursionError):
            doc = _json(path, 65_536)
            db = doc.get("database") if isinstance(doc, dict) else None
            if db in tuple(profiles.DATABASE_ALIASES):
                declared.add(db)
    identities = actual | declared
    if (declared and not (actual or tables & _EVIDENCE)) or len(identities) > 1:
        raise DataRootError("data_root_database_mismatch", "Conflicting evidence.")
    db = next(iter(identities), _path_candidate(folder) if tables else None)
    return dict(database=db, parquet_count=counts["parquet"], csv_count=counts["csv"])


def _dir(folder, origin, db, allow, exists=True):
    result = dict(path=folder, origin=origin, database=db)
    directory = folder.is_dir()
    if exists and not directory:
        code = "env_data_path_invalid" if origin == "env" else "data_root_not_found"
        raise DataRootError(code, "Missing directory.")
    if not (db and directory):
        return result
    budget, deadline = iter(range(256)), time.monotonic() + 2
    entries = partial(_entries, budget, deadline, allow, True)
    files, dirs = entries(folder)
    names = {p.name.casefold() for p in files + dirs}
    aliases = {_normalized_label(x) for x in (db, *profiles.DATABASE_ALIASES[db])}
    has_layout = names & _LAYOUT or any(map(_TABLE.fullmatch, names))
    if not has_layout and _normalized_label(folder.name) not in aliases:
        for child in dirs:
            if _normalized_label(child.name) in aliases:
                folder, (files, dirs) = child, entries(child)
                break
    if version := max((p for p in dirs if p.name[0].isdigit()), default=None):
        folder, (files, dirs) = version, entries(version)
    actual = _probe(folder, files, dirs, entries)["database"]
    if next(budget, None) is None or time.monotonic() >= deadline:
        raise DataRootError("data_root_invalid", "Incomplete data root scan.")
    if actual != db and (exists or actual is not None):
        raise DataRootError("data_root_database_mismatch", "Wrong database.")
    return dict(result, path=folder)


def discover_data_root_candidates(database=None, roots=None, admitted=(), allow=None):
    deadline, budget, found = time.monotonic() + 2, iter(range(64)), {}
    entries = partial(_entries, budget, deadline, allow, False)
    with suppress(KeyError):
        want = profiles.normalize_database_key(database) if database else None
        for root, origin in historical_os_data_roots() if roots is None else roots:
            queue = [(Path(root).absolute(), 0)]
            for folder, depth in queue:
                try:
                    files, dirs = entries(folder)
                    row = _probe(folder, files, dirs, entries)
                except (OSError, DataRootError):
                    continue
                if (db := row["database"]) and want in (None, db):
                    name = str(folder)
                    registered = name in admitted or folder in admitted
                    row.update(path=name, origin=origin, admitted=registered)
                    row["database_label"] = profiles.DATABASE_LABELS.get(db, db)
                    found[folder] = row
                elif not db and depth < 2:
                    queue.extend(
                        (p, depth + 1) for p in dirs if p.name.casefold() not in _LAYOUT
                    )
    rows = sorted(found.values(), key=lambda row: (not row["admitted"], row["path"]))
    return dict(ok=True, selected=None, candidates=rows)
