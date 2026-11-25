"""Bwrap mount plans, leak self-test, and runtime discovery for engine=pi S2432 runs.

Adapted from C180 spike/harness/sandbox.py (P launcher isolation) to run pi 1.6.0
headlessly while isolating both the agent and compute/tool namespaces from sealed
S2432 references, host credentials, and network access.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import tempfile
import time

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
PROJECT = Path(os.environ.get("EASYICU_DEV9_ROOT", str(Path.home() / "easyicu_dev9")))
PYTHON = Path(os.environ.get("PI_ENGINE_PYTHON", str(PROJECT / "venv311/bin/python")))
DEFAULT_S2432_HARNESS = Path(
    os.environ.get(
        "S2432_HARNESS_DIR",
        str(Path.home() / "workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_art_180_s2432/harness"),
    )
)
DEFAULT_PI_NODE_MODULES = (
    PROJECT / "m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"
)

DENIED_NAMES = re.compile(
    r"sealed[_-]?ref|build[_-]?ref|ref(?:erence)?[_-]?(?:notes|addendum)"
    r"|(?:^|[_-])(?:score(?:r|ing)?|rescore)(?:[_.-]|$)"
    r"|review(?:er)?[_-]?(?:prompt|item)|blind[_-]?review",
    re.I,
)


def s2432_harness_dir() -> Path:
    """Return the read-only S2432 harness directory."""
    env_override = os.environ.get("S2432_HARNESS_DIR")
    path = Path(env_override) if env_override else DEFAULT_S2432_HARNESS
    return path.resolve()


def pi_node_modules() -> Path:
    """Locate the read-only pi 1.6.0 node_modules directory (no npm downloads)."""
    relative = "src/easyicu/webserver/pi_copilot/node_app/node_modules"
    candidates: list[Path] = []
    for env_key in ("PI_ENGINE_NODE_MODULES", "C180_PI_NODE_MODULES"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    candidates.extend([
        DEFAULT_PI_NODE_MODULES,
        REPO_ROOT / relative,
        *sorted((PROJECT / "m1").glob(f"code_*/{relative}")),
    ])
    for candidate in candidates:
        pkg = candidate / "@earendil-works/pi-coding-agent/package.json"
        if pkg.is_file():
            try:
                version = json.loads(pkg.read_text(encoding="utf-8")).get("version")
            except (OSError, ValueError):
                continue
            if version == "1.6.0":
                return candidate.resolve()
    raise RuntimeError("pi_1_6_0_missing")


def node_binary() -> Path:
    """Locate the host Node.js binary."""
    configured = os.environ.get("PI_ENGINE_NODE") or os.environ.get("C180_NODE") or shutil.which("node")
    if not configured:
        raise RuntimeError("node_missing")
    return Path(configured).resolve(strict=True)


def check_packet(path: Path) -> None:
    """Reject symlinks or sealed/reference-looking names inside a literature packet."""
    if not path.is_dir() or path.is_symlink() or any(DENIED_NAMES.search(p) for p in path.parts):
        raise ValueError("invalid literature packet")
    for folder, dirs, files in os.walk(path, followlinks=False):
        for name in (*dirs, *files):
            entry = Path(folder, name)
            if DENIED_NAMES.search(name) or entry.is_symlink() or not (entry.is_file() or entry.is_dir()):
                raise ValueError("disallowed literature packet member")


def target_paths() -> list[str]:
    """Paths that must NEVER be visible inside the agent or compute sandboxes."""
    baseline = str(PROJECT / "baseline_s2432")
    harness_root = str(s2432_harness_dir().parent)
    return [
        baseline,
        f"{baseline}/sealed_ref*",
        f"{baseline}/build_ref*",
        f"{baseline}/*addendum*",
        f"{baseline}/*ref*notes*",
        f"{baseline}/*score*",
        f"{baseline}/*review*",
        harness_root,
        str(PROJECT / "demo_sources"),
        "/case/data",
        "/case/docs",
        "/case/work",
        "/product/easyicu",
    ]


def compute_hidden_paths() -> list[str]:
    """Forbidden paths for the compute/tool sandbox (allowed to see /case/* and /product/*)."""
    return [
        p for p in target_paths() if not p.startswith(("/case/", "/product/"))
    ] + ["/bridge", "/runtime"]


def base() -> list[str]:
    """Base bwrap command with unshared namespaces, dropped caps, and read-only OS mounts."""
    command = [
        "bwrap",
        "--die-with-parent",
        "--unshare-all",
        "--cap-drop",
        "ALL",
        "--new-session",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--dir",
        "/etc",
    ]
    for name in (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/etc/fonts",
        "/etc/texmf",
        "/etc/ssl",
        "/etc/passwd",
        "/etc/group",
        "/var/lib/texmf",
        "/var/cache/fontconfig",
    ):
        if Path(name).exists():
            command.extend(("--ro-bind", name, name))
    return command


def env_args(values: dict[str, object]) -> list[str]:
    return [part for name, val in values.items() for part in ("--setenv", name, str(val))]


def python_mounts() -> list[str]:
    """Mount both the venv and its underlying resolved Python interpreter read-only."""
    interpreter = PYTHON.resolve().parent.parent
    venv = PYTHON.parent.parent
    mounts = ["--ro-bind", str(interpreter), str(interpreter)]
    if venv != interpreter:
        mounts.extend(["--ro-bind", str(venv), str(venv)])
    return mounts


def compute_command(run: Path, seed: int, argv: list[str]) -> list[str]:
    """Build the isolated bwrap command for executing pi_engine tools/dispatch."""
    return [
        *base(),
        *python_mounts(),
        "--ro-bind",
        str(REPO_ROOT / "src"),
        "/product",
        "--ro-bind",
        str(TOOLS_DIR),
        "/harness",
        "--ro-bind",
        str(run / "data"),
        "/case/data",
        "--ro-bind",
        str(run / "docs"),
        "/case/docs",
        "--ro-bind",
        str(run / "skills"),
        "/case/skills",
        "--bind",
        str(run / "work"),
        "/case/work",
        "--chdir",
        "/case/work",
        *env_args(
            {
                "HOME": "/case/work/home",
                "TMPDIR": "/case/work/tmp",
                "PATH": f"{PYTHON.parent}:/usr/bin:/bin",
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": seed,
                "PYTHONPATH": "/product:/harness:/case/skills",
                "EASYICU_HOME": "/case/work/home/.easyicu",
                "EASYICU_ENGINE": "pi",
                "EASYICU_IN_BWRAP": "1",
                "LANG": "C.UTF-8",
                "TZ": "UTC",
                "TEXMFVAR": "/case/work/home/texmf",
                "MPLCONFIGDIR": "/case/work/home/matplotlib",
                "OMP_NUM_THREADS": 4,
                "OPENBLAS_NUM_THREADS": 4,
                "MKL_NUM_THREADS": 4,
                "NUMEXPR_NUM_THREADS": 4,
            }
        ),
        "--",
        *argv,
    ]


def agent_command(
    run: Path,
    bridge: Path,
    node_bin: Path,
    pi_modules: Path,
    *,
    system_prompt_file: Path,
    tool_catalog_file: Path,
    pi_skills_dir: Path | None = None,
    model: str = "gpt-6-luna",
    effort: str = "medium",
) -> list[str]:
    """Build the isolated bwrap command for the headless pi 1.6.0 agent."""
    command = [
        *base(),
        "--bind",
        str(run / "runtime"),
        "/runtime",
        "--ro-bind",
        str(run / "PROMPT.md"),
        "/pi_engine/PROMPT.md",
        "--ro-bind",
        str(system_prompt_file),
        "/pi_engine/system_prompt.md",
        "--ro-bind",
        str(tool_catalog_file),
        "/pi_engine/tool_catalog.json",
        "--ro-bind",
        str(TOOLS_DIR / "runtime_pi.py"),
        "/pi_engine/runtime_pi.py",
        "--ro-bind",
        str(TOOLS_DIR / "pi_runner.mjs"),
        "/pi_engine/pi_runner.mjs",
        "--ro-bind",
        str(pi_modules),
        "/pi_engine/node_modules",
        "--ro-bind",
        str(node_bin),
        "/pi_engine/node",
        "--ro-bind",
        str(bridge),
        "/bridge",
    ]
    if pi_skills_dir is not None and pi_skills_dir.is_dir():
        command.extend(("--ro-bind", str(pi_skills_dir), "/pi_engine/pi_skills"))
    command.extend(
        [
            "--chdir",
            "/runtime",
            *env_args(
                {
                    "HOME": "/runtime/home",
                    "TMPDIR": "/runtime/tmp",
                    "PATH": "/usr/bin:/bin",
                    "XDG_CACHE_HOME": "/runtime/home/cache",
                    "XDG_CONFIG_HOME": "/runtime/home/config",
                    "XDG_DATA_HOME": "/runtime/home/data",
                    "LANG": "C.UTF-8",
                    "TZ": "UTC",
                    "TERM": "dumb",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "EASYICU_ENGINE": "pi",
                    "PI_ENGINE_MODEL": model,
                    "PI_ENGINE_EFFORT": effort,
                }
            ),
            "--",
            "/usr/bin/python3",
            "-B",
            "/pi_engine/runtime_pi.py",
            "/pi_engine/node",
        ]
    )
    return command


def own_cmdline(process: subprocess.Popen[bytes]) -> bytes:
    try:
        return Path(f"/proc/{process.pid}/cmdline").read_bytes()
    except OSError:
        return b""


def stop_started(process: subprocess.Popen[bytes], expected_cmdline: bytes) -> None:
    """Kill only the exact process we started (verified via /proc/<pid>/cmdline)."""
    try:
        current = Path(f"/proc/{process.pid}/cmdline").read_bytes()
    except OSError:
        return
    if current and current == expected_cmdline:
        process.kill()


def sandboxed_call(
    command: list[str],
    *,
    stdin_bytes: bytes | None = None,
    limit: int = 262_144,
    timeout: int = 180,
) -> tuple[str, bytes]:
    """Run a sandboxed subprocess with bounded stdout capture and timeout cleanup."""
    stdin_handle = None
    try:
        if stdin_bytes is not None:
            stdin_handle = tempfile.TemporaryFile()
            stdin_handle.write(stdin_bytes)
            stdin_handle.seek(0)
        with subprocess.Popen(
            command,
            stdin=stdin_handle if stdin_handle is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            expected = own_cmdline(process)
            deadline = time.monotonic() + timeout
            data = bytearray()
            try:
                assert process.stdout is not None
                with selectors.DefaultSelector() as poll:
                    poll.register(process.stdout, selectors.EVENT_READ)
                    while len(data) <= limit:
                        left = deadline - time.monotonic()
                        if left <= 0 or not poll.select(left):
                            return "computation_timeout", b""
                        chunk = os.read(
                            process.stdout.fileno(),
                            min(65_536, limit + 1 - len(data)),
                        )
                        if not chunk:
                            break
                        data.extend(chunk)
                if len(data) > limit:
                    return "oversize", b""
                process.wait(max(0.0, deadline - time.monotonic()))
                return ("computation_failed", b"") if process.returncode else ("completed", bytes(data))
            except subprocess.TimeoutExpired:
                return "computation_timeout", b""
            finally:
                if process.returncode is None:
                    stop_started(process, expected)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
    finally:
        if stdin_handle is not None:
            stdin_handle.close()


def leak_probe(bwrap_prefix: list[str], patterns: list[str]) -> bool:
    """Return True iff NONE of the forbidden glob patterns exist inside the sandbox."""
    code = (
        "import glob,sys;"
        "sys.exit(78 if any(glob.glob(pattern) for pattern in sys.argv[1:]) else 0)"
    )
    status, _ = sandboxed_call(
        [*bwrap_prefix, "--", "/usr/bin/python3", "-B", "-c", code, *patterns],
        timeout=15,
    )
    return status == "completed"


def private_root(root: Path) -> bool:
    """Reject world-readable /tmp and /dev/shm locations for S2432 runs."""
    return not any(
        root.is_relative_to(Path(prefix))
        for prefix in ("/tmp", "/dev/shm", "/var/tmp", "/run/shm")
    )
