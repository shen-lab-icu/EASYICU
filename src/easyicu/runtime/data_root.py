"""Explicit ICU data root resolver and read-only candidate discovery (X70-X75)."""

from contextlib import suppress
import json
import os
from pathlib import Path
import platform
import stat
import time

from easyicu.databases import detection as _det, profiles as _pr
from easyicu.io import data_paths as _dp

_LAY = frozenset({"hosp", "icu", "core", "icustays", "patient", "data"})
_MAN = frozenset({"easyicu_export_manifest.json", "_manifest.json"})


class DataRootError(ValueError):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code


def _cdb(db) -> str | None:
    if isinstance(db, str) and (t := db.strip()):
        with suppress(KeyError):
            return _pr.normalize_database_key(t)
    return None


def _open_reg(p: Path):
    fl = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with suppress(OSError):
        fd = os.open(p, fl)
        if stat.S_ISREG(os.fstat(fd).st_mode):
            return os.fdopen(fd, "rb")
        os.close(fd)
    return None


def _path(v, allow=None) -> Path | None:
    if v is None:
        return None
    if not isinstance(v, (str, os.PathLike)) or not isinstance(s := os.fspath(v), str):
        raise DataRootError("data_root_invalid", "Invalid path.")
    if any(ord(c) < 32 or ord(c) == 127 for c in s):
        raise DataRootError("data_root_invalid", "Invalid path.")
    if not (s := s.strip()):
        return None
    try:
        r = Path(s).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DataRootError("data_root_invalid", "Invalid path.") from exc
    if allow and not allow(r):
        raise DataRootError("data_root_disallowed", "Disallowed.")
    return r


def _inspect(f: Path, b: list):
    pq, cn, mdb, bad, dirs, subs = 0, 0, None, False, [(f, True)], []
    for d, top in dirs:
        try:
            if not stat.S_ISDIR(os.lstat(d).st_mode):
                return None, 0, 0, []
        except OSError:
            return None, 0, 0, []
        if b[0] >= 64 or time.monotonic() >= b[1]:
            bad = True
            break
        b[0] += 1
        with suppress(OSError), os.scandir(d) as it:
            for e in it:
                if b[0] >= 64 or time.monotonic() >= b[1]:
                    bad = True
                    break
                b[0] += 1
                try:
                    m = e.stat(follow_symlinks=False).st_mode
                except OSError:
                    m = 0
                if not (stat.S_ISREG(m) or stat.S_ISDIR(m)):
                    bad = True
                    continue
                if e.name[0] == ".":
                    continue
                lo, ep = e.name.casefold(), Path(e.path)
                if stat.S_ISDIR(m):
                    if top:
                        (dirs.append((ep, False)) if lo in _LAY else subs.append(ep))
                else:
                    if top and lo in _MAN and (fh := _open_reg(ep)):
                        with fh, suppress(OSError, ValueError, TypeError):
                            raw = fh.read(65_537)
                            doc = json.loads(raw) if len(raw) <= 65_536 else None
                            c = _cdb(doc.get("database")) if isinstance(doc, dict) else None
                            if c:
                                mdb = "" if (mdb and mdb != c) else c
                    pq += lo.endswith(".parquet")
                    cn += lo.endswith((".csv", ".csv.gz"))
    if mdb:
        return (mdb if pq + cn > 0 else None), pq, cn, subs
    if mdb != "" and not bad and pq + cn > 0:
        with suppress(ValueError, OSError):
            k = _det.detect_database_identity(f, use_environment=False, strict=False)
            return (_cdb(k) if k != "unknown" else None), pq, cn, subs
    return None, pq, cn, subs


def _dir(p: Path, origin: str, db: str | None, allow, exists: bool = True):
    must = exists or origin != "explicit"
    if must and not p.is_dir():
        err = "env_data_path_invalid" if origin == "env" else "data_root_not_found"
        raise DataRootError(err, "Missing dir.")
    if db and p.is_dir():
        if allow:
            nl = _dp._normalized_label
            labs = {nl(x) for x in (db, *_pr.DATABASE_ALIASES.get(db, ()))}
            pm = nl(p.name) in labs
            with suppress(OSError), os.scandir(p) as it:
                for e in it:
                    if nl(e.name) in labs or (pm and e.name[:1].isdigit()):
                        sub = _path(Path(e.path), allow)
                        with suppress(OSError), os.scandir(sub) as sit:
                            for se in sit:
                                if se.name[:1].isdigit():
                                    _path(Path(se.path), allow)
        try:
            p = _path(Path(_dp.find_database_path(str(p), db)), allow)
        except FileNotFoundError as exc:
            if must:
                raise DataRootError("data_root_database_not_found", db) from exc
        det = _inspect(p, [0, time.monotonic() + 2.0])[0]
        if (det is not None and det != db) or (det is None and must):
            raise DataRootError("data_root_database_mismatch", f"Expected {db}.")
    return {"path": p, "origin": origin, "database": db}


def resolve_data_root(
    path=None, db=None, admitted=(), cfg=None, env=None, allow=None, exists: bool = True
):
    if db is not None and (
        not isinstance(db, str) or any(ord(c) < 32 or ord(c) == 127 for c in db)
    ):
        raise DataRootError("data_root_invalid", "Invalid database.")
    ndb = _cdb(db)
    if isinstance(db, str) and db.strip() and not ndb:
        raise DataRootError("data_root_database_not_found", db.strip())
    em = os.environ if env is None else env
    for orig, raw in (("explicit", path), ("env", em.get("EASYICU_DATA_PATH"))):
        if (p := _path(raw, allow)) is not None:
            return _dir(p, orig, ndb, allow, exists)
    if not isinstance(admitted, (str, bytes)):
        with suppress(TypeError):
            for it in admitted:
                m = isinstance(it, dict)
                rp, re_ = (it.get("path"), it.get("database")) if m else (it, None)
                edb = _cdb(re_)
                if (re_ and not edb) or (ndb and edb and edb != ndb):
                    continue
                with suppress(DataRootError):
                    if (p := _path(rp, allow)) is not None:
                        r = _dir(p, "admitted_registration", ndb, allow, True)
                        return {**r, "database": r["database"] or edb or ndb}
    with suppress(DataRootError):
        if (p := _path(cfg, allow)) is not None:
            return _dir(p, "settings", ndb, allow, True)
    return None


def require_data_root(path=None, **kw):
    if (res := resolve_data_root(path, **kw)) is not None:
        return res
    raise DataRootError("data_root_not_configured", "Choose a data folder first.")


def read_saved_registrations(cfg_path: Path):
    if not (fh := _open_reg(cfg_path)):
        return ()
    with fh, suppress(OSError, ValueError):
        raw = fh.read(262_145)
        doc = json.loads(raw) if len(raw) <= 262_144 else None
        if not isinstance(doc, dict) or not isinstance(doc.get("sources"), list):
            return ()
        rem, out = set(), []
        if isinstance(rp := doc.get("removed_paths"), list):
            for p in rp:
                with suppress(DataRootError):
                    if isinstance(p, str) and (r := _path(p)):
                        rem.add(str(r))
        for it in doc["sources"]:
            with suppress(DataRootError):
                if isinstance(it, dict) and isinstance(it.get("path"), str):
                    if (r := _path(it["path"])) and str(r) not in rem:
                        out.append({"path": str(r), "database": _cdb(it.get("database"))})
        return tuple(out)
    return ()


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
    lex = lambda p: Path(os.path.normpath(os.path.abspath(p.expanduser())))
    return tuple(dict.fromkeys((lex(p), t) for p, t in raw))


def discover_data_root_candidates(database=None, roots=None, admitted=(), allow=None):
    want = _cdb(database)
    if isinstance(database, str) and database.strip() and not want:
        return {"ok": True, "selected": None, "candidates": []}
    adm, found, b = set(), {}, [0, time.monotonic() + 2.0]
    if not isinstance(admitted, (str, bytes)):
        with suppress(TypeError):
            for p in admitted:
                with suppress(DataRootError):
                    if r := _path(p):
                        adm.add(str(r))
    base = Path(os.path.normpath(os.path.abspath(Path.home()))) if roots is None else None
    br = None
    with suppress(OSError, RuntimeError):
        br = base.resolve(strict=True) if base is not None else None
    for root, origin in historical_os_data_roots() if roots is None else roots:
        rr = Path(os.path.normpath(os.path.abspath(Path(root).expanduser())))
        try:
            if not stat.S_ISDIR(os.lstat(rr).st_mode) or (allow and not allow(rr)):
                continue
            if br and rr.is_relative_to(base) and rr.resolve(strict=True) != br / rr.relative_to(base):
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        q = [(rr, 0)]
        for f, depth in q:
            if b[0] >= 64 or time.monotonic() >= b[1]:
                break
            db, pq, cn, subs = _inspect(f, b)
            if db and want in (None, db):
                k = str(f)
                found.setdefault(
                    k,
                    {
                        "path": k, "origin": origin, "database": db,
                        "database_label": _pr.DATABASE_LABELS.get(db, db),
                        "parquet_count": pq, "csv_count": cn, "admitted": k in adm,
                    },
                )
            elif not db and depth < 2:
                q.extend((ch, depth + 1) for ch in subs if not allow or allow(ch))
    return {"ok": True, "selected": None, "candidates": sorted(found.values(), key=lambda c: (not c["admitted"], c["path"]))}
