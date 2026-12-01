"""Agent bwrap mount plan and leak self-test for engine=pi."""
from __future__ import annotations
from collections.abc import Mapping
from functools import partial
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from easyicu.pi_engine import sandbox as pi_sandbox
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver import hosted

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
PROJECT = Path(os.environ.get("EASYICU_DEV9_ROOT", str(Path.home() / "easyicu_dev9")))
DEFAULT_S2432_HARNESS = Path(os.environ.get("S2432_HARNESS_DIR", str(Path.home() / "workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_art_180_s2432/harness")))
DEFAULT_PI_NODE_MODULES = PROJECT / "m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"
DENIED_NAMES = re.compile(r"(?:baseline_s2432|sealed[_-]?ref|build[_-]?ref|addendum|ref[_-]?notes|scor(?:er|ing)|review|rubric)", re.I)


def s2432_harness_dir() -> Path:
    return Path(os.environ.get("S2432_HARNESS_DIR") or DEFAULT_S2432_HARNESS).resolve()


def import_s2432(name: str):
    h = s2432_harness_dir()
    for p in (str(h), str(h.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    module = importlib.import_module(name)
    if name == "collect":
        # The legacy collector reads artifacts by name. Pi requires a completed bridge first.
        from deliverables_bridge import collect_certified_deliverables

        return SimpleNamespace(collect_run=partial(collect_certified_deliverables, collector=module.collect_run))
    return module


def pi_node_modules() -> Path:
    rel = "src/easyicu/webserver/pi_copilot/node_app/node_modules"
    cands = [*(Path(v) for k in ("PI_ENGINE_NODE_MODULES", "C180_PI_NODE_MODULES") if (v := os.environ.get(k))), DEFAULT_PI_NODE_MODULES, REPO_ROOT / rel, *sorted((PROJECT / "m1").glob(f"code_*/{rel}"))]
    for cand in cands:
        if (pkg := cand / "@earendil-works/pi-coding-agent/package.json").is_file():
            try:
                if json.loads(pkg.read_text(encoding="utf-8")).get("version") == "1.6.0":
                    return cand.resolve()
            except (OSError, ValueError):
                continue
    raise RuntimeError("pi_1_6_0_missing")


def node_binary() -> Path:
    if not (cfg := os.environ.get("PI_ENGINE_NODE") or os.environ.get("C180_NODE") or shutil.which("node")):
        raise RuntimeError("node_missing")
    return Path(cfg).resolve(strict=True)


def check_packet(path: Path) -> None:
    if not path.is_dir() or path.is_symlink() or any(DENIED_NAMES.search(p) for p in path.parts):
        raise ValueError("invalid literature packet")
    for folder, dirs, files in os.walk(path, followlinks=False):
        if any(DENIED_NAMES.search(n) or (e := Path(folder, n)).is_symlink() or not (e.is_file() or e.is_dir()) for n in (*dirs, *files)):
            raise ValueError("disallowed literature packet member")


def target_paths() -> list[str]:
    b, pi_dir = str(PROJECT / "baseline_s2432"), str(Path.home() / ".pi")
    return [b, f"{b}/sealed_ref*", f"{b}/build_ref*", f"{b}/*addendum*", f"{b}/*ref*notes*", f"{b}/*score*", f"{b}/*review*", pi_dir, f"{pi_dir}/agent/auth.json", str(s2432_harness_dir().parent), str(PROJECT / "demo_sources"), str(PROJECT / "eval_design_s2432/EVO"), "/case/data", "/case/docs", "/case/work", "/product/easyicu"]


def compute_hidden_paths() -> list[str]:
    return [p for p in target_paths() if not p.startswith(("/case/", "/product/"))] + ["/bridge", "/runtime"]


def base() -> list[str]:
    ro = ("/usr", "/bin", "/lib", "/lib64", "/etc/fonts", "/etc/texmf", "/etc/ssl", "/etc/passwd", "/etc/group", "/var/lib/texmf", "/var/cache/fontconfig")
    return ["bwrap", "--die-with-parent", "--unshare-all", "--cap-drop", "ALL", "--new-session", "--clearenv", "--proc", "/proc", "--dev", "/dev", "--dir", "/etc", *(x for p in ro if Path(p).exists() for x in ("--ro-bind", p, p))]


def agent_command(run: Path, bridge: Path, node_bin: Path, pi_modules: Path, *, system_prompt_file: Path, tool_catalog_file: Path, pi_skills_dir: Path | None = None, model: str = "gpt-6-luna", effort: str = "medium", max_nudges: int = 8, subagents: bool = False, bound_db: str | None = None, questionnaire_enabled: bool = True) -> list[str]:
    binds = [("--bind", run / "runtime", "/runtime"), ("--ro-bind", run / "PROMPT.md", "/pi_engine/PROMPT.md"), ("--ro-bind", system_prompt_file, "/pi_engine/system_prompt.md"), ("--ro-bind", tool_catalog_file, "/pi_engine/tool_catalog.json"), ("--ro-bind", TOOLS_DIR / "runtime_pi.py", "/pi_engine/runtime_pi.py"), ("--ro-bind", TOOLS_DIR / "pi_runner.mjs", "/pi_engine/pi_runner.mjs"), ("--ro-bind", pi_modules, "/pi_engine/node_modules"), ("--ro-bind", node_bin, "/pi_engine/node"), ("--ro-bind", bridge, "/bridge")]
    if pi_skills_dir is not None and pi_skills_dir.is_dir():
        binds.append(("--ro-bind", pi_skills_dir, "/pi_engine/pi_skills"))
    if (requested := run / "requested_deliverables.json").is_file():  # X213b: host-derived keys only (stage_pi.py)
        binds.append(("--ro-bind", requested, "/pi_engine/requested_deliverables.json"))
    env = {"HOME": "/runtime/home", "TMPDIR": "/runtime/tmp", "PATH": "/usr/bin:/bin", "XDG_CACHE_HOME": "/runtime/home/cache", "XDG_CONFIG_HOME": "/runtime/home/config", "XDG_DATA_HOME": "/runtime/home/data", "LANG": "C.UTF-8", "TZ": "UTC", "TERM": "dumb", "PYTHONDONTWRITEBYTECODE": "1", "EASYICU_ENGINE": "pi", "PI_ENGINE_MODEL": model, "PI_ENGINE_EFFORT": effort, "PI_ENGINE_MAX_NUDGES": str(max_nudges), "EASYICU_RUN_RECEIPT_PATH": "/runtime/receipts/run_receipt.json", **({"EASYICU_BOUND_DATABASES": bound_db} if bound_db else {})}
    if (budget := os.environ.get("EASYICU_PI_TOKEN_BUDGET")) is not None:
        env["EASYICU_PI_TOKEN_BUDGET"] = budget
    if subagents:
        pi_src = REPO_ROOT / "src/easyicu/pi_engine"
        binds.extend([("--ro-bind", pi_src / "agents", "/pi_engine/agents"), ("--ro-bind", pi_src / "prompts", "/pi_engine/prompts")])
        extensions = pi_src / "extensions"
        if questionnaire_enabled:
            binds.append(("--ro-bind", extensions, "/pi_engine/extensions"))
        else:
            binds.extend(
                ("--ro-bind", extensions / name, f"/pi_engine/extensions/{name}")
                for name in ("guard_hook.ts", "subagent")
            )
        env.update({"PI_ENGINE_SUBAGENTS": "1", "EASYICU_PI_AGENTS_DIR": "/pi_engine/agents", "EASYICU_PI_GUARD_HOOK": "/pi_engine/extensions/guard_hook.ts", "EASYICU_PI_SUBAGENT_EXT": "/pi_engine/extensions/subagent/index.ts", "EASYICU_PI_WORKFLOW_PROMPT": "/pi_engine/prompts/research_workflow.md", "EASYICU_PI_CLI": "/pi_engine/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js", "EASYICU_PI_RUN_PIDS_FILE": "/runtime/run_pids.jsonl", "EASYICU_RUN_RECEIPT_PATH": "/runtime/receipts/run_receipt.json", "EASYICU_GUARD_LOG": "/runtime/guard_log.jsonl", "EASYICU_WORKSPACE": "/runtime", "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"})
    if questionnaire_enabled and not subagents:
        ext = REPO_ROOT / "src/easyicu/pi_engine/extensions/confirm_points.ts"
        binds.append(("--ro-bind", ext, "/pi_engine/extensions/confirm_points.ts"))
    return [*base(), *(p for f, s, d in binds for p in (f, str(s), d)), "--chdir", "/runtime", *(p for k, v in env.items() for p in ("--setenv", k, v)), "--", "/usr/bin/python3", "-B", "/pi_engine/runtime_pi.py", "/pi_engine/node"]


def stop_started(process: subprocess.Popen[bytes], expected_cmdline: bytes) -> None:
    if (cur := pi_sandbox._cmdline(process.pid)) and cur == expected_cmdline:
        process.kill()


def leak_probe(bwrap_prefix: list[str], patterns: list[str], *, python_bin: str = "/usr/bin/python3") -> bool:
    code = "import glob,sys;sys.exit(78 if any(glob.glob(p) for p in sys.argv[1:]) else 0)"
    try:
        return subprocess.run([*bwrap_prefix, "--", python_bin, "-B", "-c", code, *patterns], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def compute_leak_probe(
    run: Path, stage: dict, config: EngineConfig, source: Mapping[str, str]
) -> bool:
    """Probe the mount plan for the source also bound to the compute tool."""
    work = (run / "work").resolve()
    tables = pi_sandbox._input(work / "tables", directory=True)
    raw = None
    if config.raw_tables_mode:
        raw_path = Path(source["path"]).absolute()
        if work.is_relative_to(raw_path):
            raise ValueError("overlapping_input")
        if not hosted.path_allowed(raw_path, instance_owned=True):
            raise ValueError("disallowed_input")
        raw = pi_sandbox._input(raw_path)
    with tempfile.TemporaryDirectory(dir=str(work / "tmp"), prefix=".probe-") as tmp:
        stage_dir = Path(tmp)
        for name in ("code", "results", "figures", "code/.state"):
            (stage_dir / name).mkdir(parents=True, exist_ok=True)
        script = stage_dir / "probe.py"
        script.write_text("pass\n", encoding="utf-8")
        (stage_dir / "code" / script.name).touch()
        mounts = pi_sandbox._table_mounts(tables, source)
        cmd = pi_sandbox._command(work, mounts, raw, stage_dir, script)
        return leak_probe(cmd[: cmd.index("--")], compute_hidden_paths(), python_bin=sys.executable)


def private_root(root: Path) -> bool:
    return not any(root.is_relative_to(Path(p)) for p in ("/tmp", "/dev/shm", "/var/tmp", "/run/shm"))

def read_scope_deny() -> tuple[str, ...]:
    globs = tuple(Path(p).name for p in target_paths() if p.endswith("_ref*"))
    return (str(PROJECT / "eval_design_s2432/EVO"), *globs)
