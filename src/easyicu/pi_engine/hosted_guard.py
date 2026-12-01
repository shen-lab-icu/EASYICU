import os
from pathlib import Path

def run_guard_params(run, extra=()) -> dict[str, str]:
    items = (run.private_dir, (run.source or {}).get("path"), *extra)
    roots = [str(Path(item).expanduser().resolve()) for item in items if item]
    if any(os.pathsep in root for root in roots):
        raise ValueError("pi_guard_root_invalid")
    return {
        "run_id": run.run_id,
        "run_workspace": str(run.workspace.resolve()),
        "guard_log_path": str(run.guard_log.resolve()),
        "guard_data_root": os.pathsep.join(dict.fromkeys(roots)),
    }
