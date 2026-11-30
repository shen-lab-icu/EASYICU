"""Explicit ICU data root resolver and read-only candidate discovery (X70-X75)."""

from contextlib import suppress
import json
import os
from pathlib import Path
import platform

from easyicu.databases.detection import detect_database_identity
from easyicu.databases.profiles import DATABASE_LABELS, normalize_database_key
from easyicu.io.data_paths import find_database_path


class DataRootError(ValueError):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code


def _norm_db(db) -> str | None:
    s = str(db or "").strip()
    with suppress(KeyError):
        return normalize_database_key(s) if s else None
    return s.casefold()


def _dir(raw, origin: str, db, allow, exists: bool = True):
    s = str(raw or "").strip()
    if not s or any(ord(c) < 32 for c in s):
        raise DataRootError("data_root_invalid", "Invalid path.")
    p = Path(s).expanduser().resolve(strict=False)
    if allow and not allow(p):
        raise DataRootError("data_root_disallowed", "Disallowed.")
    if exists and not p.is_dir():
        err = "env_data_path_invalid" if origin == "env" else "data_root_not_found"
        raise DataRootError(err, "Missing dir.")
    if db:
        try:
            p = Path(find_database_path(str(p), db)).resolve()
        except FileNotFoundError as exc:
            raise DataRootError("data_root_database_not_found", db) from exc
        if allow and not allow(p):
            raise DataRootError("data_root_disallowed", "Disallowed.")
    return {"path": p, "origin": origin, "database": db}


def resolve_data_root(
    path=None, db=None, admitted=(), cfg=None, env=None, allow=None, exists: bool = True
):
    ndb, em = _norm_db(db), os.environ if env is None else env
    for orig, raw in (("explicit", path), ("env", em.get("EASYICU_DATA_PATH"))):
        if str(raw or "").strip():
            return _dir(raw, orig, ndb, allow, exists)
    for it in admitted:
        m = isinstance(it, dict)
        rp, edb = (it.get("path"), _norm_db(it.get("database"))) if m else (it, None)
        if ndb and edb and edb != ndb:
            continue
        with suppress(DataRootError):
            tdb = None if not ndb or edb == ndb else ndb
            r = _dir(rp, "admitted_registration", tdb, allow)
            return {"path": r["path"], "origin": r["origin"], "database": edb or ndb}
    if str(cfg or "").strip():
        with suppress(DataRootError):
            return _dir(cfg, "settings", ndb, allow)
    return None


def require_data_root(path=None, **kw):
    if (res := resolve_data_root(path, **kw)) is not None:
        return res
    raise DataRootError("data_root_not_configured", "Choose a data folder first.")


def historical_os_data_roots(system=None, home=None, env=None):
    sn, em = system or platform.system(), os.environ if env is None else env
    u = Path(home).expanduser() if home is not None else Path.home()
    if sn == "Windows":
        raw = [
            (Path(v) / "easyicu", f"windows_{k.lower()}")
            for k in ("LOCALAPPDATA", "APPDATA")
            if (v := str(em.get(k) or "").strip())
        ] or [(u / "easyicu", "windows_home")]
    else:
        mac = sn == "Darwin"
        rel = "Library/Application Support/easyicu" if mac else ".local/share/easyicu"
        raw = [(u / rel, "macos_app_support" if mac else "xdg_data_home")]
        if v := str(em.get("XDG_DATA_HOME") or "").strip():
            raw.insert(0, (Path(v).expanduser() / "easyicu", "xdg_data_home"))
    return tuple(dict.fromkeys((p.resolve(strict=False), t) for p, t in raw))


def _probe(f: Path, origin: str, adm: set[str]):
    mdb, pq, csv = None, 0, 0
    for mf in (f / "easyicu_export_manifest.json", f / "_manifest.json"):
        with suppress(OSError, ValueError, AttributeError):
            if not mf.is_symlink() and mf.is_file() and mf.stat().st_size <= 262_144:
                mdb = mdb or _norm_db(json.loads(mf.read_bytes()).get("database"))
    for d in (f, f / "hosp", f / "icu", f / "core"):
        with suppress(OSError):
            for e in () if d.is_symlink() else os.scandir(d):
                if e.is_file(follow_symlinks=False):
                    pq += e.name.lower().endswith(".parquet")
                    csv += e.name.lower().endswith((".csv.gz", ".csv"))
    if not mdb and pq + csv:
        with suppress(ValueError, OSError):
            det = detect_database_identity(f, use_environment=False, strict=False)
            mdb = None if det == "unknown" else _norm_db(det)
    if not mdb:
        return None
    return {
        "path": str(f),
        "origin": origin,
        "database": mdb,
        "database_label": DATABASE_LABELS.get(mdb, mdb),
        "parquet_count": pq,
        "csv_count": csv,
        "admitted": str(f) in adm,
    }


def discover_data_root_candidates(database=None, roots=None, admitted=(), allow=None):
    wanted, found, pf = _norm_db(database), {}, allow
    adm = {str(Path(p).expanduser().resolve(strict=False)) for p in admitted if p}
    for root, origin in historical_os_data_roots() if roots is None else roots:
        rr = Path(root).expanduser().resolve(strict=False)
        if (pf and not pf(rr)) or not rr.is_dir():
            continue
        q = [(rr, 0)]
        for f, depth in q:
            if (hit := _probe(f, origin, adm)) and wanted in (None, hit["database"]):
                found.setdefault(hit["path"], hit)
            elif not hit and depth < 2 and len(q) < 64:
                with suppress(OSError):
                    for ch in sorted(f.iterdir()):
                        if not ch.is_symlink() and ch.name[0] != "." and ch.is_dir():
                            if (cr := ch.resolve(strict=False)) and (not pf or pf(cr)):
                                q.append((cr, depth + 1))
    rows = sorted(found.values(), key=lambda c: (not c["admitted"], c["path"]))
    return {"ok": True, "selected": None, "candidates": rows}
