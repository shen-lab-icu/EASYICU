from pathlib import Path

from .receipts import read_builder_definitions
from .tools_data import Window


def exposure_window_end(ctx, table_path, group_by):
    path = Path(table_path).as_posix()
    builds = reversed(read_builder_definitions(ctx))
    build = next((b for b in builds if b["path"] == path), None)
    rows = () if build is None else build["definitions"]
    windows = [r["window"] for r in rows if r["key"] == group_by]
    if not windows or windows == ["stay-level"]:
        return None
    (window,) = windows
    bounds = {key: window[key] for key in ("start_hours", "end_hours")}
    return Window.model_validate(bounds, strict=True).end_hours
