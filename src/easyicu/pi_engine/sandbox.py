"""Offline Python computation with private mounts and bounded aggregate output."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
from contextlib import ExitStack, suppress
from contextvars import ContextVar
import selectors
import signal
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from easyicu.webserver import hosted

from .contracts import ToolContext, ToolResult, ToolSpec
from .cancel import is_cancelled, record_process
from . import guard, hospital_followup as hf
from .guard import parse_sandbox_streams, safe_file_part
from .repairs import receipts as repair_receipts
from .repairs.records import Attempt
from .repairs.registry import advisories, propose

_TIMEOUT = 60
_MEMORY_BYTES = 2 * 1024**3
_MAX_OUTPUT = 65_536
_MAX_FILE_BYTES = 32 * 1024**2
_MAX_ARTIFACTS = 128
_WRITABLE = ("code", "results", "figures")
_ACTIVE_RUN: ContextVar[tuple[Path, float] | None] = ContextVar("_ACTIVE_RUN", default=None)
_FORBIDDEN_INPUT = re.compile(r"^(?:baseline_s2432|sealed[_-]?ref|build[_-]?ref|scor(?:er|ing)[_.-])", re.I)
_FOLLOWUP = re.compile(rb"\b(?:%b)\b" % b"|".join(k.encode() for k in hf.KEYS))
_WITHHELD: ContextVar[dict] = ContextVar("_WITHHELD")


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=65_536, description="Python source to save and run.")


def _walk_error(exc: OSError) -> None:
    raise exc


def _input(path: Path, *, directory: bool = False) -> Path:
    if any(_FORBIDDEN_INPUT.search(part) for part in path.parts):
        raise ValueError("disallowed_input")
    path = path.absolute()
    if path.resolve(strict=True) != path:
        raise ValueError("input_link")
    mode = path.stat().st_mode
    if not directory and stat.S_ISREG(mode):
        return path
    if not stat.S_ISDIR(mode):
        raise ValueError("invalid_input")
    for folder, dirs, files in os.walk(path, onerror=_walk_error):
        for name in dirs + files:
            if _FORBIDDEN_INPUT.search(name):
                raise ValueError("disallowed_input")
            entry = (Path(folder) / name).lstat()
            if not stat.S_ISDIR(entry.st_mode) and not stat.S_ISREG(entry.st_mode):
                raise ValueError("unsafe_input")
    return path


def _directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("unsafe_directory")


def _table_mounts(root: Path, source) -> list[str]:
    """Stage tables/ read-only without follow-up tables whose authority fails now."""
    import pyarrow.parquet as pq

    held, argv = _WITHHELD.get({}), ["--dir", str(root)]
    for path in filter(Path.is_file, sorted(root.rglob("*"))):
        try:
            with path.open("rb") as handle:  # any name: parquet stamp or column words
                head = handle.read(1 << 16)
            meta = pq.read_schema(path).metadata or {} if head[:4] == b"PAR1" else {}
            if hf.META in meta or head[:4] != b"PAR1" and _FOLLOWUP.search(head):
                hf.reopen(meta.get(hf.META), source)
            argv += ["--ro-bind", str(path), str(path)]  # per file, never the live dir
        except Exception as exc:  # refused or unreadable: fail closed
            held[path] = str(exc) if isinstance(exc, hf.Refused) else "table_unreadable"

    note = {p.relative_to(root.parent).as_posix(): c for p, c in held.items()}
    return [*argv, "--setenv", "EASYICU_WITHHELD_TABLES", json.dumps(note)]


def _command(
    workspace: Path, tables: list[str], raw: Path | None, stage: Path, script: Path,
) -> list[str]:
    # Absolute destinations preserve the caller's workspace path inside the sandbox.
    # Only the interpreter, libraries, inputs, and fresh per-call outputs are mounted.
    argv = [
        "/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--cap-drop", "ALL",
        "--new-session", "--clearenv",
    ]
    runtime = dict.fromkeys((
        Path("/usr/bin"), Path("/usr/lib"), Path("/usr/lib64"),
        Path("/bin"), Path("/lib"), Path("/lib64"),
        Path(sys.base_prefix), Path(sys.prefix),
    ))
    for path in runtime:
        if path.is_dir():
            argv.extend(("--ro-bind", str(path), str(path)))
    argv.extend(("--dev-bind", "/dev/null", "/dev/null"))
    argv.extend(("--dev-bind", "/dev/urandom", "/dev/urandom"))
    argv.extend(tables)
    for name in _WRITABLE:
        argv.extend(("--bind", str(stage / name), str(workspace / name)))
    argv.extend(("--ro-bind", str(script), str(workspace / "code" / script.name)))
    if raw is not None:
        target = workspace / "raw_tables"
        if raw.is_file():
            target /= raw.name
        argv.extend(("--ro-bind", str(raw), str(target)))
        argv.extend(("--setenv", "EASYICU_RAW_TABLES", str(target)))
    state = str(workspace / "code" / ".state")
    env = {
        "HOME": state,
        "TMPDIR": state,
        "MPLCONFIGDIR": state,
        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "EASYICU_SANDBOX_WORKSPACE": str(workspace),
        **dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1"),
    }
    for name, value in env.items():
        argv.extend(("--setenv", name, value))
    return [
        *argv, "--remount-ro", "/", "--chdir", str(workspace), "--",
        "/usr/bin/prlimit", f"--as={_MEMORY_BYTES}:{_MEMORY_BYTES}",
        f"--cpu={_TIMEOUT}:{_TIMEOUT}", f"--fsize={_MAX_FILE_BYTES}:{_MAX_FILE_BYTES}",
        "--", sys.executable, "-I", "-B", str(workspace / "code" / script.name),
    ]


def _cmdline(pid: int) -> bytes:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return b""


def _capture(argv: list[str]) -> tuple[int, bytes, bytes]:
    # Discard both streams on timeout or overflow. The bwrap monitor owns the
    # PID namespace and tears down its descendants when killed.
    if not _cmdline(os.getpid()):
        raise OSError("sandbox_requires_proc")
    with subprocess.Popen(
        argv, env={"PATH": "/usr/bin:/bin"}, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        expected = _cmdline(process.pid)
        active_ws, deadline = _ACTIVE_RUN.get() or (None, time.monotonic() + _TIMEOUT)
        if active_ws is not None and not record_process(active_ws, process.pid, process.pid, kind="sandbox"):
            raise InterruptedError("sandbox_cancelled")
        streams = {"stdout": bytearray(), "stderr": bytearray()}
        size = 0
        try:
            with selectors.DefaultSelector() as poll:
                poll.register(process.stdout, selectors.EVENT_READ, "stdout")
                poll.register(process.stderr, selectors.EVENT_READ, "stderr")
                while poll.get_map():
                    remaining = deadline - time.monotonic()
                    ready = poll.select(remaining) if remaining > 0 else []
                    if not ready:
                        raise TimeoutError("sandbox_timeout")
                    for key, _ in ready:
                        chunk = os.read(key.fd, min(8192, _MAX_OUTPUT + 1 - size))
                        if not chunk:
                            poll.unregister(key.fd)
                            continue
                        size += len(chunk)
                        if size > _MAX_OUTPUT:
                            raise ValueError("sandbox_output_blocked")
                        streams[key.data].extend(chunk)
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
            return code, bytes(streams["stdout"]), bytes(streams["stderr"])
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("sandbox_timeout") from exc
        finally:
            if process.poll() is None and expected and _cmdline(process.pid) == expected:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    process.kill()


def _artifacts(stage: Path) -> list[tuple[str, Path]]:
    artifacts = []
    for area in _WRITABLE:
        root = stage / area
        for folder, dirs, files in os.walk(root, onerror=_walk_error):
            if area == "code" and Path(folder) == root:
                if ".state" in dirs:
                    dirs.remove(".state")
                files.remove("analysis.py")
            for name in sorted(dirs + files):
                entry = Path(folder) / name
                info = entry.lstat()
                relative = entry.relative_to(root)
                token = f"{area}/artifact-{len(artifacts) + 1}"
                if not safe_file_part(name) or len(relative.parts) > 6 or len(relative.as_posix()) > 400:
                    raise SandboxPublishBlockedError(token, "unsafe_artifact")
                if stat.S_ISDIR(info.st_mode):
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o7000:
                    raise SandboxPublishBlockedError(token, "unsafe_artifact")
                artifacts.append((area, relative))
                if len(artifacts) > _MAX_ARTIFACTS:
                    raise SandboxPublishBlockedError(token, "unsafe_artifact")
    return sorted(artifacts)


class SandboxPublishBlockedError(ValueError):
    def __init__(self, artifact: str, rule: str | None = None) -> None:
        if rule is None:
            artifact, _, rule = artifact.rpartition(": ")
        self.artifact = artifact
        self.rule = rule or "unsafe_artifact"
        super().__init__(
            f"{self.artifact}: {self.rule}" if self.artifact else self.rule
        )


_FIGURES = {".svg", ".png", ".pdf"}
_COUNT_SUFFIXES = re.compile(r"(?:_(?:n|count|events|records))+$")


def _kind(path: Path) -> str:
    """Classify by content first so a disguised suffix never skips the figure scan."""
    with path.open("rb") as handle:
        head = handle.read(4096)
    if head.startswith(b"\x89PNG"):
        return ".png"
    if head.startswith(b"%PDF-"):
        return ".pdf"
    if head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"<") and re.search(rb"<svg\b", head, re.I):
        return ".svg"
    return path.suffix.lower()


def _suffixed_time(keys) -> bool:
    """A count-suffixed key whose base is timestamp-shaped stays sensitive in every format."""
    return any(
        (base := _COUNT_SUFFIXES.sub("", key := guard._normalize(k))) != key and guard._time_key(base)
        for k in keys
    )


def _scan_published_file(path: Path, area: str, min_cell: int) -> list[str]:
    if not (type(min_cell) is int and min_cell >= 10):
        return ["unsafe_artifact"]
    kind = _kind(path)
    if kind in _FIGURES or area == "figures":
        payload = path.read_bytes()
        return guard.scan_figure_file(Path("artifact" + kind), min_cell=min_cell, payload=payload)
    if path.stat().st_size > 32 * 1024**2:
        return ["unsafe_artifact"]
    return _scan_text(path.read_text("utf-8-sig"), kind, min_cell)


def _json(pairs):
    obj = guard._unique_pairs(pairs)
    if any(map(guard._identifier, obj)):
        raise ValueError("identifier_key")
    if _suffixed_time(obj):
        raise ValueError("timestamp_blocked")
    invalid = [guard._normalize(k) for k, v in obj.items() if type(v) is not int]
    if any(map(guard._is_count, invalid)):
        raise ValueError("row_like")
    rows = filter(dict.__instancecheck__, obj.values())
    if table := guard._table(obj, 0, 1, 0):
        cols = obj["columns"]
        rows = (_json(zip(cols, r)) for r in obj["rows"] or [[0] * len(cols)])
    rows = [r for r in rows if not (guard._raw_counts(r) or guard._table(r, 0, 1, 0))]
    keys = [k for r in rows for k in r]
    if rows and (table or not guard._raw_counts(obj) or len(keys) != len(set(keys))):
        raise ValueError("row_like")
    return obj


def _scan_text(text, ext, min_cell):
    lines = text.splitlines(True)
    if ext == ".json":
        data = json.loads(
            text,
            object_pairs_hook=_json,
            parse_constant=guard._reject_constant,
        )
        if guard._project(data, min_cell, 1) != data:
            return ["small_cell"]
    elif (sep := {".csv": ",", ".tsv": "\t"}.get(ext, ext)) in set(",\t|;"):
        header, *rows = csv.reader(lines, delimiter=sep, strict=True)
        keys = list(map(guard._normalize, header))
        if r := guard.scan_text_lines(_COUNT_SUFFIXES.sub("", k) + "=" for k in keys):
            return r
        cells = [(k, v) for row in rows for k, v in zip(keys, row, strict=True)]
        counts = [v.strip() for k, v in cells if guard._is_count(k)]
        if ext == "|":
            counts = [v for v in counts if v not in {"—", f"<{min_cell}"}]
        summary = ext == "|" and keys == ["group", "value"]
        if summary and sum(row[1].strip() != "—" for row in rows) == 1 < len(rows):
            return guard.scan_text_lines(lines, min_cell=min_cell)
        if not any(map(guard._is_count, keys)) or not all(map(str.isdecimal, counts)):
            return ["row_like"]
        if min(map(int, counts), default=min_cell) < min_cell:
            return ["small_cell"]
        lines = counts + [f"{k}={v}" for k, v in cells]
    elif ext in {".txt", ".md"} and "\x00" not in text:
        if sum(map(bool, map(guard._NUMERIC_FIELDS.fullmatch, lines))) > 1:
            return ["row_like", *guard.scan_text_lines(lines, min_cell=min_cell)]
        key = r''' *["']?[\w.-]+(?:,? [\w.-]+)?["']? *'''
        pattern = rf"(?m)^((?:{key})?([,;\t|]){key}(?:\2{key})*)\n+(?:.*\2.*$\n?)+"
        text = re.sub(r"(?m)^[ :|-]+$\n|^ *\||\| *$|^ +(?=\d)|^ (?=\S)", "", text)
        aligned = re.sub(r"(?m)^.* {2,}.*$", lambda m: re.sub(" +", "\t", m[0]), text)
        for m in re.finditer(pattern, aligned):
            rows = [r for r in m[0].splitlines() if r.count(m[2]) == m[1].count(m[2])]
            if len(rows) > 1 and (hits := _scan_text("\n".join(rows), m[2], min_cell)):
                return hits + guard.publication_hits(lines, min_cell=min_cell)
        if _suffixed_time(re.findall(r"[\w.-]+(?=\W*\s*[:=])", text)):
            return ["timestamp_blocked"]
        return guard.publication_hits([line.rstrip() + "=" for line in lines], min_cell=min_cell)
    else:
        return ["unsafe_artifact"]
    return guard.scan_text_lines(lines, min_cell=min_cell)


def _publish(stage: Path, workspace: Path, run: str, files: list[tuple[str, Path]], min_cell: int) -> Iterator[str]:
    for index, (area, relative) in enumerate(files, 1):
        try:
            hits = _scan_published_file(stage / area / relative, area, min_cell)
        except ValueError as exc:
            rule = str(exc)
            hits = [rule if rule in guard._REASONS else "unsafe_artifact"]
        except (OSError, csv.Error, IndexError, RecursionError):
            hits = ["unsafe_artifact"]
        if hits:  # refusals name an opaque per-batch token, never the staged filename
            raise SandboxPublishBlockedError(f"{area}/artifact-{index}", hits[0])
    for area, relative in files:
        destination = workspace / area / run
        if area == "code":
            destination /= "generated"
        destination /= relative
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        (stage / area / relative).rename(destination)
        yield destination.relative_to(workspace).as_posix()


def _failure(code: str, files: list[str], **data) -> ToolResult:
    return ToolResult(status="error", summary="Sandbox computation failed.", error_code=code, files=files, data=data)


def _prepare_stage(stage):
    for name in _WRITABLE:
        (stage / name).mkdir()
    (stage / "code" / ".state").mkdir()
    (stage / "code" / "analysis.py").touch()


def _run(params: _Params, ctx: ToolContext) -> ToolResult:
    if not params.code.strip():
        return _failure("pe_invalid_arguments", [])
    try:
        return _compute(params, ctx)
    except OSError:
        return _failure("sandbox_unavailable", [])


def _compute(params: _Params, ctx: ToolContext) -> ToolResult:
    from .repairs import workspace as repair_workspace

    workspace = ctx.workspace.resolve()
    files: list[str] = []
    advice, candidate, applied = (), None, False
    completed = edited = False
    try:
        for name in _WRITABLE:
            _directory(workspace / name)
        tables = _input(workspace / "tables", directory=True)
        raw = None
        if ctx.config.raw_tables_mode:
            raw_path = Path(ctx.source["path"]).absolute()
            if workspace.is_relative_to(raw_path):
                raise ValueError("overlapping_input")
            if not hosted.path_allowed(raw_path, instance_owned=True):
                raise ValueError("disallowed_input")
            raw = _input(raw_path)
        run = f"sandbox-{uuid4().hex}"
        code_dir = workspace / "code" / run
        code_dir.mkdir(mode=0o700)
        script = code_dir / "analysis.py"
        script.write_text(params.code, encoding="utf-8")
        files.append(script.relative_to(workspace).as_posix())

        with tempfile.TemporaryDirectory(dir=code_dir, prefix=".stage-") as temporary, ExitStack() as sources:
            stage = Path(temporary)
            _prepare_stage(stage)
            bind_raw = raw is not None and ctx.config.engine == "pi" and not hosted.is_hosted()
            if bind_raw:
                from .tools_data import local_source_binding, local_source_view

                raw = local_source_view(ctx, sources)
            argv = _command(workspace, _table_mounts(tables, ctx.source), raw, stage, script)
            if is_cancelled(workspace):
                return _failure("sandbox_cancelled", files)
            deadline = time.monotonic() + _TIMEOUT
            ws_token = _ACTIVE_RUN.set((workspace, deadline))
            try:
                returncode, stdout, stderr = _capture(argv)
                mounted = workspace / "code" / script.name
                advice = advisories(params.code, stderr if returncode == 1 else b"", mounted)
                if returncode == 1 and not advice and time.monotonic() < deadline:
                    candidate = propose(params.code, stderr, mounted)
                if candidate:
                    if is_cancelled(workspace):
                        return _failure("sandbox_cancelled", files)
                    _artifacts(stage)
                    shutil.rmtree(stage)
                    stage.mkdir(mode=0o700)
                    _prepare_stage(stage)
                    edited = True
                    repair_workspace.write_script(code_dir, candidate[1], workspace)
                    if bind_raw:
                        local_source_binding(ctx)
                    argv = _command(workspace, _table_mounts(tables, ctx.source), raw, stage, script)
                    returncode, stdout, stderr = _capture(argv)
            except InterruptedError:
                return _failure("sandbox_cancelled", files)
            except TimeoutError:
                return _failure("sandbox_timeout", files)
            except SandboxPublishBlockedError as exc:
                return _failure("sandbox_artifact_blocked", files, artifact=exc.artifact, reason=exc.rule)
            except ValueError:
                return _failure("sandbox_output_blocked", files)
            finally:
                _ACTIVE_RUN.reset(ws_token)
            notice = {"repair_advisories": [rule.rule_id for rule in advice]} if advice else {}
            if returncode:
                return _failure("sandbox_failed", files, error_class="ScriptCrash", **notice)
            from .run_trust import record_sandbox_launch

            record_sandbox_launch(workspace, ctx.run_id, argv, raw)
            try:
                data = parse_sandbox_streams(stdout, stderr)
            except ValueError as exc:
                return _failure("sandbox_output_rejected", files, reason=str(exc))
            data.update(notice)
            try:
                artifacts = _artifacts(stage)
                all_files = files + [
                    f"{area}/{run}/{'generated/' if area == 'code' else ''}{relative.as_posix()}"
                    for area, relative in artifacts
                ]
                if not guard._safe_files(all_files):
                    dated = any(map(guard._time_val, all_files))
                    reason = "timestamp_blocked" if dated else "unsafe_artifact"
                    return _failure("sandbox_artifact_blocked", files, reason=reason)
                if candidate:
                    data["repair"] = candidate[0].rule_id
                    probe = {"status": "ok", "data": data, "files": all_files}
                    if guard.guard_output(probe, ctx)[1] == "blocked":
                        return _failure("sandbox_output_rejected", files)
                files += list(_publish(stage, workspace, run, artifacts, ctx.config.min_cell))
            except SandboxPublishBlockedError as exc:
                return _failure(
                    "sandbox_artifact_blocked",
                    files,
                    artifact=exc.artifact,
                    reason=exc.rule,
                )
            except (OSError, ValueError):
                return _failure(
                    "sandbox_artifact_blocked", files, reason="unsafe_artifact"
                )
        summary = "Sandbox computation completed."
        result = ToolResult(status="ok", summary=summary, data=data, files=files)
        completed = True
        applied = candidate is not None
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return _failure("sandbox_unavailable", files[:1])
    finally:
        cleanup_error = None
        if advice or candidate:
            attempts = [Attempt.record(rule, params.code, params.code, "ADVISORY") for rule in advice]
            if candidate:
                attempts.append(Attempt.record(
                    candidate[0], params.code, candidate[1], "APPLIED" if applied else "ROLLED_BACK",
                ))
            try:
                repair_receipts.write(code_dir, attempts, root=workspace)
            except OSError as exc:
                completed = False
                cleanup_error = exc
                directory = repair_workspace.open_directory(code_dir, workspace)
                with suppress(OSError), directory as dfd:
                    os.unlink("repair.jsonl", dir_fd=dfd)
        if files and not completed:
            cleanup_error = repair_workspace.purge(workspace, run, code_dir) or cleanup_error
            if edited:
                repair_workspace.write_script(code_dir, params.code, workspace)
        if cleanup_error is not None:
            raise cleanup_error
    return result


def _counted(params: _Params, ctx: ToolContext) -> ToolResult:
    _WITHHELD.set(held := {})  # fresh per call; _table_mounts fills it
    (result := _run(params, ctx)).data |= {"withheld_tables": len(held)} if held else {}
    return result


TOOLS = (
    ToolSpec(
        name="pe_sandbox_run_python",
        group="sandbox",
        description=(
            "Offline workspace Python. Read tables/ (+ raw_tables if enabled). Read-only script: "
            'code/analysis.py. Write results/. Model-visible stdout exactly {"aggregates": {...}}. Empty stderr. '
            "Never print rows, head(), describe-style min/max."
        ),
        params=_Params,
        run=_counted,
        mutating=True,
    ),
)
