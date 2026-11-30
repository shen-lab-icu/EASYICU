import os
from pathlib import Path

_HOOK = Path(__file__).with_name("extensions") / "guard_hook.ts"


def guard_hook_path() -> str:
    return os.environ.get("EASYICU_PI_GUARD_HOOK", str(_HOOK))


def run_guard_params(run, extra=()) -> dict[str, str]:
    src = run.source.get("path") if hasattr(run.source, "get") else None
    roots: list[str] = []
    for item in (run.private_dir, src, *extra):
        if item is not None:
            if not isinstance(item, (str, Path)) or "\x00" in (t := str(item).strip()):
                raise ValueError("pi_guard_root_invalid")
            if t and (r := str(Path(t).expanduser().resolve())) not in roots:
                roots.append(r)
    return {
        "run_id": run.run_id,
        "run_workspace": str(run.workspace.resolve()),
        "guard_log_path": str(run.guard_log.resolve()),
        "guard_data_root": os.pathsep.join(roots),
    }
