"""Project run trust from host-produced launch and analysis records."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from .guard import _reject_constant, _unique_pairs
from .tools_results import _IO_ERRORS, _open_artifact, _write_artifact

_MAX = 4 << 20
_LAUNCH_CHIPS = {
    "sandbox_used": "local_compute",
    "network_unshared": "network_off_during_analysis",
    "data_read_only": "read_only_data",
}
_METADATA_ERRORS = (*_IO_ERRORS, ValueError, TypeError, RecursionError)


def _launch_path() -> tuple[str, bool]:
    # The receipt coordinate records locality at launch without adding host data.
    desktop = os.environ.get("EASYICU_DEPLOYMENT") == "desktop"
    local = desktop and os.environ.get("EASYICU_HOSTED") != "1"
    suffix = ".local" if local else ""
    return f"receipts/sandbox_launch{suffix}.json", local


def _read_only_mount(
    mounts: list[tuple[str, str, str]], source: str, target: str
) -> bool:
    return ("--ro-bind", source, target) in mounts and not any(
        flag in {"--bind", "--dev-bind"} and dest == target for flag, _, dest in mounts
    )


def record_sandbox_launch(
    workspace: Path, run_id: str, argv: list[str], raw: Path | None
) -> None:
    if argv[:1] != ["/usr/bin/bwrap"] or "--" not in argv:
        return
    flags = argv[1 : argv.index("--")]
    mounts = list(zip(flags, flags[1:], flags[2:]))
    tables = workspace / "tables"
    table_mounts = [
        (flag, source, target)
        for flag, source, target in mounts
        if flag in {"--ro-bind", "--bind", "--dev-bind"}
        and Path(target).is_relative_to(tables)
    ]
    pairs = set(zip(flags, flags[1:]))
    isolated_tables = {("--dir", str(tables)), ("--remount-ro", "/")} <= pairs
    data_read_only = (
        isolated_tables or ("--ro-bind", str(tables), str(tables)) in table_mounts
    ) and all(flag == "--ro-bind" and source == target for flag, source, target in table_mounts)
    if raw is not None:
        target = workspace / "raw_tables"
        data_read_only &= any(
            _read_only_mount(mounts, str(raw), str(destination))
            for destination in (target, target / raw.name)
        )
    record = dict(
        run_id=run_id,
        sandbox_used=True,
        network_unshared="--unshare-all" in flags and "--share-net" not in flags,
        data_read_only=data_read_only,
    )
    with suppress(*_METADATA_ERRORS):
        _write_artifact(workspace, _launch_path()[0], json.dumps(record).encode())


def _read(run: Path, relative: str) -> bytes:
    with _open_artifact(run, relative) as stream:
        data = stream.read(_MAX + 1)
    if len(data) > _MAX:
        raise ValueError("Trust record exceeds its size limit.")
    return data


def _object(raw: bytes) -> dict:
    value = json.loads(
        raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
    )
    if not isinstance(value, dict):
        raise ValueError("Expected a trust record object.")
    return value


def _sandbox_chips(run: Path, run_id: str) -> dict:
    relative, local = _launch_path()
    launch = _object(_read(run, relative))
    if launch.pop("run_id", None) != run_id or launch.keys() != _LAUNCH_CHIPS.keys():
        return {}
    if (
        not all(type(value) is bool for value in launch.values())
        or not launch["sandbox_used"]
    ):
        return {}
    launch["sandbox_used"] = local or None
    return {_LAUNCH_CHIPS[key]: value for key, value in launch.items()}


def _events(run: Path, relative: str) -> list[dict]:
    return [_object(line) for line in _read(run, relative).splitlines()]


def _spec_digest(run: Path) -> str | None:
    from .discovery_safeguards import _Attempt, _BINDINGS, _LEDGER, _spec_path

    attempts = [
        _Attempt.model_validate(row)
        for row in _events(run, _LEDGER)
        if row.get("event") == "attempt"
    ]
    bound = [
        row
        for row in attempts
        if row.estimate_ref and "spec_hash" not in row.changed_fields
    ]
    pairs = {(row.idea_id, row.spec_hash) for row in bound}
    if len(pairs) != 1:
        return None
    ((idea, digest),) = pairs
    freezes = [
        row
        for row in _events(run, _BINDINGS)
        if row.get("event") == "freeze" and row.get("idea_id") == idea
    ]
    if len(freezes) != 1 or freezes[0].get("sha256") != digest:
        return None
    if datetime.fromisoformat(freezes[0].get("timestamp")) >= min(
        row.started_at for row in bound
    ):
        return None
    if hashlib.sha256(_read(run, _spec_path(idea))).hexdigest() == digest:
        return digest
    return None


def read_run_trust(run_dir: Path | None, receipt: Mapping | None = None) -> dict:
    chips = dict.fromkeys((*_LAUNCH_CHIPS.values(), "spec_sha256"))
    if (
        isinstance(run_dir, Path)
        and isinstance(receipt, Mapping)
        and receipt.get("run_id") == run_dir.name
    ):
        with suppress(*_METADATA_ERRORS):
            chips.update(_sandbox_chips(run_dir, run_dir.name))
        with suppress(*_METADATA_ERRORS):
            chips["spec_sha256"] = _spec_digest(run_dir)
    return {"chips": chips}


def attach_run_trust(run_dir: Path, receipt: Mapping) -> dict:
    return {**receipt, "trust": read_run_trust(run_dir, receipt)}
