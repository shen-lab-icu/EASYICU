#!/usr/bin/env python3
"""Cross-platform bootstrap launcher for the native EasyICU WebApp.

This script is intended for source checkouts or GitHub ZIP downloads. It
creates a local virtual environment inside the repository, installs the native
web dependencies on first run, and starts the EasyICU FastAPI service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlsplit
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = PROJECT_ROOT / ".easyicu-runtime"
PYTHON_VERSION_TAG = f"py{sys.version_info.major}{sys.version_info.minor}"
RUNTIME_DIR = RUNTIME_ROOT / PYTHON_VERSION_TAG
VENV_DIR = RUNTIME_DIR / "venv"
STAMP_FILE = RUNTIME_DIR / "install-stamp.json"
PYPROJECT_FILE = PROJECT_ROOT / "pyproject.toml"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_PYPI_INDEX = "https://pypi.org/simple"
MIN_PYTHON = (3, 10)


def _is_port_in_use(port: int) -> bool:
    """Best-effort socket probe that works even when psutil cannot inspect all processes."""
    import socket

    for host in ("127.0.0.1", "localhost"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.3)
                if sock.connect_ex((host, port)) == 0:
                    return True
        except Exception:
            continue
    return False


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _runtime_env(
    settings: dict[str, str] | None = None, *, report_ignored: bool = False
) -> dict[str, str]:
    ignored = {key for key in os.environ if key.upper().startswith(("EASYICU_", "PIP_", "UV_"))}
    if report_ignored and ignored:
        print("Ignoring inherited settings: " + ", ".join(sorted(ignored)), file=sys.stderr)
    env = {key: value for key, value in os.environ.items() if key not in ignored}
    env["EASYICU_RUNTIME_DIR"] = str(RUNTIME_DIR)
    env["PIP_CONFIG_FILE"] = os.devnull
    env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("EASYICU_VERBOSE", "0")
    env.update(settings or {})
    return env


def _settings_object(pairs: list[tuple[str, object]]) -> dict[str, str]:
    settings = {}
    for key, value in pairs:
        if (
            not re.fullmatch(r"EASYICU_[A-Z0-9_]+", key)
            or key == "EASYICU_RUNTIME_DIR"
            or key in settings
            or not isinstance(value, str)
            or "\0" in value
        ):
            raise ValueError("invalid launcher setting")
        settings[key] = value
    return settings


def _is_easyicu_cmdline(cmdline: str) -> bool:
    normalized = (cmdline or "").replace("\\", "/").lower()
    return "easyicu.webserver.app:app" in normalized or "easyicu.webserver" in normalized


def _health_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/api/catalog"


def _wait_for_health(port: int, timeout: int = 60) -> bool:
    deadline = time.time() + timeout
    url = _health_url(port)
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def _python_is_supported(version_info: tuple[int, int]) -> bool:
    return version_info >= MIN_PYTHON


def _current_install_state() -> dict[str, object]:
    return {
        "schema_version": 2,
        "pyproject_sha256": _hash_file(PYPROJECT_FILE),
        "python_major": sys.version_info.major,
        "python_minor": sys.version_info.minor,
        "install_mode": "editable",
    }


def _load_install_state() -> dict[str, object] | None:
    if not STAMP_FILE.exists():
        return None
    try:
        return json.loads(STAMP_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def ensure_virtualenv() -> None:
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if _venv_python().exists():
        return

    print("Creating EasyICU runtime environment...")
    subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], env=_runtime_env(), check=True)


def _install_runtime_with_index(python_bin: str, *, pip_index_url: str) -> None:
    env = _runtime_env()
    env["PIP_INDEX_URL"] = pip_index_url
    subprocess.run(
        [python_bin, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        env=env,
        check=True,
    )
    subprocess.run(
        [python_bin, "-m", "pip", "uninstall", "-y", "easyicu"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(
        [python_bin, "-m", "pip", "install", "--upgrade", "--no-build-isolation", "-e", ".[webapp]"],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )


def _stop_with_source_tree(port: int, env: dict[str, str]) -> int:
    stopper = (
        "import sys; "
        f"sys.path.insert(0, {str(PROJECT_ROOT / 'src')!r}); "
        "from easyicu.webserver.__main__ import main; "
        f"sys.exit(main(['stop', '--port', {str(port)!r}]))"
    )
    return subprocess.run([sys.executable, "-c", stopper], env=env, check=False).returncode


def _find_port_owners(port: int) -> list[dict[str, object]]:
    try:
        import psutil
    except ImportError:
        return []

    owners: list[dict[str, object]] = []
    try:
        inet_connections = list(psutil.net_connections(kind="inet"))
    except (psutil.AccessDenied, PermissionError):
        inet_connections = []
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                proc_connections = (
                    proc.net_connections(kind="inet")
                    if hasattr(proc, "net_connections")
                    else proc.connections(kind="inet")
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError, NotImplementedError):
                continue

            for conn in proc_connections:
                try:
                    if not conn.laddr or conn.laddr.port != port or conn.status != psutil.CONN_LISTEN:
                        continue
                except Exception:
                    continue

                cmdline_list = proc.info.get("cmdline") or []
                cmdline = " ".join(cmdline_list)
                name = str(proc.info.get("name") or "")
                owners.append({
                    "pid": proc.info["pid"],
                    "name": name,
                    "cmdline": cmdline,
                    "is_easyicu": _is_easyicu_cmdline(cmdline),
                })
    else:
        for conn in inet_connections:
            try:
                if not conn.laddr or conn.laddr.port != port or conn.status != psutil.CONN_LISTEN:
                    continue
            except Exception:
                continue

            pid = conn.pid
            if not pid:
                continue
            try:
                proc = psutil.Process(pid)
                cmdline = " ".join(proc.cmdline() or [])
                name = proc.name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

            owners.append({
                "pid": pid,
                "name": name,
                "cmdline": cmdline,
                "is_easyicu": _is_easyicu_cmdline(cmdline),
            })

    unique: list[dict[str, object]] = []
    seen: set[int] = set()
    for owner in owners:
        pid = int(owner["pid"])
        if pid in seen:
            continue
        seen.add(pid)
        unique.append(owner)
    return unique


def _wait_until_port_state(port: int, *, should_be_free: bool, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        owners = _find_port_owners(port)
        is_free = len(owners) == 0 and not _is_port_in_use(port)
        if is_free == should_be_free:
            return True
        time.sleep(0.25)
    final_free = len(_find_port_owners(port)) == 0 and not _is_port_in_use(port)
    return final_free if should_be_free else not final_free


def _open_url(url: str) -> bool:
    try:
        if webbrowser.open(url):
            return True
    except Exception:
        pass

    opener_commands: list[list[str]] = []
    if sys.platform.startswith("linux"):
        opener_commands = [["xdg-open", url], ["gio", "open", url]]
    elif sys.platform == "darwin":
        opener_commands = [["open", url]]

    for cmd in opener_commands:
        if not shutil.which(cmd[0]):
            continue
        try:
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except Exception:
            continue

    if os.name == "nt":
        try:
            os.startfile(url)  # type: ignore[attr-defined]  # noqa: S606
            return True
        except Exception:
            pass

    return False


def _print_port_conflict_warning(port: int, owners: list[dict[str, object]]) -> None:
    print(f"Port {port} is still occupied.", file=sys.stderr)
    foreign = [owner for owner in owners if not bool(owner.get("is_easyicu"))]
    if foreign:
        print("EasyICU will not kill non-EasyICU processes automatically.", file=sys.stderr)
        print("Please stop the process below or choose a different --port.", file=sys.stderr)
        for owner in foreign[:5]:
            cmdline = str(owner.get("cmdline") or "").strip()
            if len(cmdline) > 180:
                cmdline = cmdline[:177] + "..."
            print(
                f"  - PID {owner['pid']} ({owner['name']}): {cmdline or '[command unavailable]'}",
                file=sys.stderr,
            )
        return

    print("An EasyICU-related process is still holding the port after shutdown.", file=sys.stderr)
    for owner in owners[:5]:
        cmdline = str(owner.get("cmdline") or "").strip()
        if len(cmdline) > 180:
            cmdline = cmdline[:177] + "..."
        print(
            f"  - PID {owner['pid']} ({owner['name']}): {cmdline or '[command unavailable]'}",
            file=sys.stderr,
        )


def _find_next_available_port(start_port: int, *, max_attempts: int = 20) -> int | None:
    for candidate in range(start_port + 1, start_port + 1 + max_attempts):
        if not _is_port_in_use(candidate):
            return candidate
    return None


def _release_port_before_start(port: int, env: dict[str, str]) -> bool:
    runtime_exists = _venv_python().exists()
    port_busy = _wait_for_health(port, timeout=1)
    port_in_use = False

    if not port_busy:
        try:
            import socket

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                port_in_use = sock.connect_ex(("127.0.0.1", port)) == 0
        except Exception:
            port_in_use = False

    if not runtime_exists and not port_busy and not port_in_use:
        return True

    print(f"Releasing EasyICU processes on port {port} before startup...")
    if runtime_exists:
        stop_easyicu(port, env=env)
    else:
        _stop_with_source_tree(port, env)
    _wait_until_port_state(port, should_be_free=True, timeout=5.0)

    owners = _find_port_owners(port)
    if owners:
        _print_port_conflict_warning(port, owners)
        return False
    if _is_port_in_use(port):
        print(
            f"Port {port} is still in use, but macOS denied permission to inspect the owning process.",
            file=sys.stderr,
        )
        print("Please stop the process manually or choose a different --port.", file=sys.stderr)
        return False
    return True


def install_easyicu(force: bool = False, *, pip_index_url: str = DEFAULT_PYPI_INDEX) -> None:
    ensure_virtualenv()
    desired_state = _current_install_state()
    installed_state = _load_install_state()

    if not force and installed_state == desired_state and _runtime_package_is_usable():
        return

    python_bin = str(_venv_python())
    print("Installing EasyICU native web dependencies...")
    try:
        _install_runtime_with_index(python_bin, pip_index_url=pip_index_url)
    except subprocess.CalledProcessError:
        if urlsplit(pip_index_url).scheme == "file":
            raise SystemExit(
                "Installation from the local pip index failed. Check the index and its packages."
            ) from None
        if pip_index_url.rstrip("/").lower() == DEFAULT_PYPI_INDEX:
            raise
        print(
            "Configured pip mirror failed during installation. "
            f"Retrying once with official PyPI: {DEFAULT_PYPI_INDEX}"
        )
        _install_runtime_with_index(python_bin, pip_index_url=DEFAULT_PYPI_INDEX)

    STAMP_FILE.write_text(json.dumps(desired_state, indent=2), encoding="utf-8")


def _runtime_package_is_usable() -> bool:
    python_path = _venv_python()
    if not python_path.exists():
        return False

    result = subprocess.run(
        [
            str(python_path),
            "-c",
            "import easyicu; import easyicu.webserver.app; print('ok')",
        ],
        env=_runtime_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def start_easyicu(
    host: str,
    port: int,
    *,
    force_reinstall: bool = False,
    foreground: bool = False,
    open_browser: bool = True,
    env: dict[str, str] | None = None,
    pip_index_url: str = DEFAULT_PYPI_INDEX,
) -> int:
    env = env or _runtime_env()
    resolved_port = port
    if not _release_port_before_start(resolved_port, env):
        fallback_port = _find_next_available_port(resolved_port)
        if fallback_port is None:
            print(
                f"No free fallback port was found after {resolved_port}. "
                "Try stopping the conflicting app or pass --port manually.",
                file=sys.stderr,
            )
            return 1
        print(
            f"Port {resolved_port} is occupied by another application. "
            f"Falling back to port {fallback_port}."
        )
        resolved_port = fallback_port

    install_easyicu(force=force_reinstall, pip_index_url=pip_index_url)

    python_bin = str(_venv_python())
    cmd = [
        python_bin,
        "-m",
        "easyicu.webserver",
        "run",
        "--host",
        host,
        "--port",
        str(resolved_port),
    ]

    if foreground:
        print("Starting EasyICU native WebApp in the foreground...")
        return subprocess.run(cmd, env=env).returncode

    cmd.append("--background")
    print("Starting EasyICU native WebApp in the background...")
    subprocess.run(cmd, env=env, check=True)

    if not _wait_for_health(resolved_port, timeout=60):
        log_path = RUNTIME_DIR / "easyicu_webserver.log"
        print(f"EasyICU did not become ready in time. Check {log_path}.", file=sys.stderr)
        return 1

    url = f"http://{host}:{resolved_port}"
    print(f"EasyICU is ready: {url}")
    if open_browser:
        opened = _open_url(url)
        if not opened:
            print(
                "Browser auto-open was not available in this environment. "
                f"Please open the URL manually: {url}"
            )
    return 0


def stop_easyicu(port: int = DEFAULT_PORT, *, env: dict[str, str] | None = None) -> int:
    env = env or _runtime_env()
    if not _venv_python().exists():
        return _stop_with_source_tree(port, env)
    return subprocess.run(
        [str(_venv_python()), "-m", "easyicu.webserver", "stop", "--port", str(port)],
        env=env,
    ).returncode


def status_easyicu(port: int, *, env: dict[str, str] | None = None) -> int:
    if not _venv_python().exists():
        print("EasyICU runtime is not installed yet.")
        return 1
    return subprocess.run(
        [str(_venv_python()), "-m", "easyicu.webserver", "status", "--port", str(port)],
        env=env or _runtime_env(),
    ).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bootstrap and run EasyICU from a source checkout."
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=["start", "stop", "status", "install"],
        help="Action to perform.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host for the local web server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port for the local web server.")
    parser.add_argument(
        "--foreground",
        action="store_true",
        help="Keep the FastAPI process attached to the current terminal.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser automatically after startup.",
    )
    parser.add_argument(
        "--force-reinstall",
        action="store_true",
        help="Reinstall the EasyICU package into the local runtime environment.",
    )
    parser.add_argument(
        "--config", type=Path, help="Read a JSON object of EASYICU_* settings for the WebApp."
    )
    parser.add_argument(
        "--pip-index-url",
        default=DEFAULT_PYPI_INDEX,
        help="Override pip index URL used to install the runtime environment.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = None
    if args.config is not None:
        try:
            settings = json.loads(
                args.config.read_text(encoding="utf-8"), object_pairs_hook=_settings_object
            )
            if not isinstance(settings, dict):
                raise ValueError("expected an object")
        except (OSError, ValueError, RecursionError):
            parser.error(
                "--config must contain unique EASYICU_* string settings (excluding EASYICU_RUNTIME_DIR)."
            )
    pip_index_url = args.pip_index_url.strip()
    try:
        if any(ord(char) < 32 or ord(char) == 127 for char in args.pip_index_url):
            raise ValueError("control character in index URL")
        index = urlsplit(pip_index_url)
        if not (
            (index.scheme in {"http", "https"} and index.hostname)
            or (index.scheme == "file" and index.path.startswith("/"))
        ):
            raise ValueError("invalid index URL")
    except ValueError:
        parser.error("--pip-index-url must be an HTTP(S) or absolute file URL without control characters.")
    env = _runtime_env(settings, report_ignored=True)

    if not _python_is_supported((sys.version_info.major, sys.version_info.minor)):
        print(
            f"EasyICU requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer.",
            file=sys.stderr,
        )
        return 1

    if args.command == "install":
        install_easyicu(force=args.force_reinstall, pip_index_url=pip_index_url)
        print(f"EasyICU runtime is ready in {RUNTIME_DIR}")
        return 0

    if args.command == "start":
        return start_easyicu(
            args.host,
            args.port,
            force_reinstall=args.force_reinstall,
            foreground=args.foreground,
            open_browser=not args.no_browser,
            env=env,
            pip_index_url=pip_index_url,
        )

    if args.command == "stop":
        return stop_easyicu(args.port, env=env)

    if args.command == "status":
        return status_easyicu(args.port, env=env)

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
