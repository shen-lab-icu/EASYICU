"""Host-private PI engine state under the configured Copilot workspace."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Any

from .contracts import EngineConfig, ToolContext

_RUN_DIRECTORIES = ("tables", "results", "figures", "manuscript", "code", "receipts")
_PUBLIC_DIRECTORIES = frozenset({"results", "figures", "manuscript", "receipts"})
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}\Z")


def _coordinate(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _workspace_path(base: Path, *parts: str) -> Path:
    if base.resolve() != base:
        raise ValueError("PI engine workspace contains a symbolic link.")
    path = base
    for part in parts:
        path /= part
        if path.is_symlink():
            raise ValueError("PI engine workspace contains a symbolic link.")
    return path


def run_directories(
    copilot_root: Path, project_id: str | None = None, run_id: str | None = None,
) -> Iterator[Path]:
    if run_id is not None and not _RUN_ID.fullmatch(run_id):
        return
    base = copilot_root.expanduser().resolve()
    namespace = _workspace_path(base, ".pi-engine")
    project = _coordinate(project_id) if project_id is not None else "*"
    for path in namespace.glob(f"{project}/studies/*/runs/{run_id or '*'}"):
        if _RUN_ID.fullmatch(path.name) and _workspace_path(base, *path.relative_to(base).parts).is_dir():
            yield path


def public_file(run: Path, name: str) -> Path | None:
    relative = PurePosixPath(name)
    if (
        len(relative.parts) < 2 or relative.parts[0] not in _PUBLIC_DIRECTORIES
        or ".." in relative.parts or "\\" in name
    ):
        return None
    candidate = run.joinpath(*relative.parts)
    return candidate if candidate.resolve() == candidate and candidate.is_file() else None


def atomic_write(path: Path, content: str) -> None:
    """Replace a complete settings file or receipt using a private sibling file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False,
    )
    staged = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


class EngineWorkspace:
    """<copilot>/.pi-engine/<project>/studies/<study>/runs/<run>.

    Project and study coordinates are hashes. Host settings and analysis tables
    live outside the project-file tools' browse and write surface.
    """

    def __init__(self, copilot_root: Path, project_id: str, study_id: str) -> None:
        self.root = copilot_root.expanduser().resolve()
        self.project_parts = (".pi-engine", _coordinate(project_id))
        self.study_parts = (*self.project_parts, "studies", _coordinate(study_id))

    @property
    def settings_file(self) -> Path:
        return _workspace_path(self.root, *self.study_parts, "engine_config.json")

    def session_settings(self, session_id: str) -> Path:
        return _workspace_path(
            self.root, *self.project_parts, "sessions", _coordinate(session_id), "engine_config.json",
        )

    def create_run(
        self, session_id: str, run_id: str, source: Mapping[str, Any], config: EngineConfig,
    ) -> ToolContext:
        if not _RUN_ID.fullmatch(run_id):
            raise ValueError("Invalid PI engine workspace run coordinate.")
        runs = _workspace_path(self.root, *self.study_parts, "runs")
        runs.mkdir(mode=0o700, parents=True, exist_ok=True)
        run = runs / run_id
        run.mkdir(mode=0o700)
        for directory in _RUN_DIRECTORIES:
            (run / directory).mkdir(mode=0o700)
        return ToolContext(
            session_id=session_id, run_id=run_id, workspace=run,
            source=MappingProxyType(dict(source)), config=config, guard_log=run / "guard_log.jsonl",
        )
