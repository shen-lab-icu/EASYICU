"""Copy engine=pi workspace artifacts into the S2432 deliverables layout."""
from __future__ import annotations
import ast
from collections import defaultdict, deque
from contextlib import ExitStack, suppress
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any
from easyicu.pi_engine.flow_projection import flow_with_denominators
from easyicu.pi_engine.guard import (
    _reject_constant, _SANDBOX_DIRECTORY, _safe_files, _unique_pairs, safe_file_part,
)
from easyicu.runtime.platform_compat import SecureDirectory, lock_exclusive
from sandbox_pi import import_s2432

REQUIRED_S2432_SECTIONS = ("cohort_flow", "definition_keys", "exposure_summaries", "outcomes", "estimates", "intervals", "missing_reasons")
_REPLAY = "pe_tool_replay.py"
ENGINE_SECTION = "# === SECTION 1: ENGINE-GENERATED — replay of governed pe_* calls ==="
AGENT_SECTION = "# === SECTION 2: AGENT-WRITTEN sandbox scripts (parsed, exit 0, run order) ==="
_SANDBOX = "pe_sandbox_run_python"
_SCRIPT_RUNNER = '''
def _run_sandbox_script(order, filename, source):
    if __name__ != "__main__":
        return
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    workspace = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1]
    workspace = workspace.resolve()
    with TemporaryDirectory(dir=workspace) as directory:
        script = Path(directory) / Path(filename).name
        script.write_text(source, encoding="utf-8")
        env = os.environ | {"EASYICU_SANDBOX_WORKSPACE": str(workspace)}
        result = subprocess.run([sys.executable, str(script)], cwd=workspace, env=env)
        if result.returncode:
            print(f"Section 2 script failed with exit code {result.returncode}", file=sys.stderr)
            raise SystemExit(result.returncode)
'''
_LINEAGE_PREFIXES = ("pe_data_", "pe_concepts_", "pe_methods_", "pe_replicate_")
_UNVERIFIED_ACTION = "Run pe_export_package to certify deliverables before bridging."
_CERTIFIED = ("manuscript/manuscript.pdf", "manuscript/references.bib", "deliverables/result_tables.json")
_COLLECTED = (*(Path(rel).name for rel in _CERTIFIED), "analysis.py", "run.log")
_UNSAFE_PATH = "deliverable_path_unsafe"
# The host run root is outside the agent and compute mounts.
_PROVENANCE = ".deliverables-bridge.json"


def project_results_document(doc: dict[str, Any]) -> dict[str, Any]:
    if all(sec in doc for sec in REQUIRED_S2432_SECTIONS):
        return {sec: doc[sec] for sec in REQUIRED_S2432_SECTIONS}
    cohort_flow = []
    steps = (step for step in doc.get("cohort_flow", []) if isinstance(step, dict))
    for step, denominator in flow_with_denominators(steps, lambda step: step.get("n")):
        cohort_flow.append({"name": step.get("step") or step.get("name") or "stage", "n": step.get("n"), "excluded": step.get("excluded"), "denominator": denominator, **({"reason": step["reason"]} if step.get("reason") else {})})
    definition_keys: dict[str, Any] = {}
    for item in doc.get("definitions", []):
        if isinstance(item, dict):
            role = str(item.get("role", "other"))
            entry = {"key": item.get("key"), **({"variant": item["variant"]} if item.get("variant") else {}), **({"note": item["note"]} if item.get("note") else {})}
            definition_keys[role] = [*(definition_keys[role] if isinstance(definition_keys[role], list) else [definition_keys[role]]), entry] if role in definition_keys else entry
    estimates, intervals, missing_reasons, exposure_summaries, outcomes = {}, {}, {}, {}, {}
    for est in doc.get("estimates", []):
        if isinstance(est, dict):
            eid = str(est.get("id") or est.get("label") or f"estimate_{len(estimates) + 1}")
            estimates[eid] = {"label": est.get("label"), "scale": est.get("measure"), "estimator": est.get("method"), "estimate": est.get("estimate"), "n": est.get("n"), "events": est.get("events"), "p_value": est.get("p_value"), "supported": est.get("supported", True)}
            if est.get("ci_low") is not None or est.get("ci_high") is not None:
                intervals[eid] = {"level": 0.95, "lower": est.get("ci_low"), "upper": est.get("ci_high"), "method": est.get("method") or "reported"}
            if not est.get("supported", True) or est.get("unsupported_reason"):
                missing_reasons[eid] = {"code": "unsupported", "explanation": est.get("unsupported_reason") or "Marked unsupported in ResultsDocument."}
    for tbl in doc.get("tables", []):
        if isinstance(tbl, dict):
            tid = str(tbl.get("id") or f"table_{len(exposure_summaries) + len(outcomes) + 1}")
            (outcomes if "outcome" in tid.lower() else exposure_summaries)[tid] = {"title": tbl.get("title"), "columns": tbl.get("columns", []), "rows": tbl.get("rows", [])}
    return {"cohort_flow": cohort_flow, "definition_keys": definition_keys, "exposure_summaries": exposure_summaries, "outcomes": outcomes, "estimates": estimates, "intervals": intervals, "missing_reasons": missing_reasons}


def _has_file(p: Path) -> bool:
    return p.is_file() and not p.is_symlink() and p.stat().st_size > 0


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns


def _read_regular(
    path: Path | str, directory: int | None = None, *, single_link: bool = False,
) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags, dir_fd=directory), "rb") as fh:
        before = os.fstat(fh.fileno())
        if not stat.S_ISREG(before.st_mode) or (single_link and before.st_nlink != 1):
            raise ValueError("regular file required")
        payload = fh.read(before.st_size + 1)
        after = os.fstat(fh.fileno())
        if len(payload) != before.st_size or _identity(before) != _identity(after):
            raise ValueError("file changed while reading")
        return payload, after


def _read_safe(path: Path) -> tuple[bytes, int]:
    try:
        payload, info = _read_regular(path)
        return payload, info.st_nlink
    except (OSError, ValueError):
        return b"", 0


def _atomic_write_bytes(
    directory: int, name: str, data: bytes, previous: os.stat_result | None,
) -> os.stat_result:
    tmp = f".{name}.{os.urandom(6).hex()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp, flags, 0o600, dir_fd=directory)
    created = os.fstat(fd)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            temporary = _entry(directory, tmp)
            if temporary is None or not os.path.samestat(temporary, created):
                raise OSError("temporary artifact selector changed")
            if previous is None:
                os.link(tmp, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
                os.unlink(tmp, dir_fd=directory)
            else:
                current = _entry(directory, name)
                if current is None or _identity(current) != _identity(previous):
                    raise OSError("artifact selector changed")
                os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
            info, published = os.fstat(fh.fileno()), _entry(directory, name)
            if published is None or _identity(published) != _identity(info):
                raise OSError("published artifact selector changed")
            return info
    finally:
        temporary = _entry(directory, tmp)
        if temporary is not None and os.path.samestat(temporary, created):
            with suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=directory)


def _open_directory(stack: ExitStack, parent: int, name: str) -> int:
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    stack.callback(os.close, fd)
    return fd


def _assert_selected(parent: int, name: str, child: int) -> None:
    selected = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not os.path.samestat(selected, os.fstat(child)):
        raise OSError(_UNSAFE_PATH)


def _entry(directory: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _certified_digests(work: int) -> dict[str, str]:
    with ExitStack() as stack:
        receipts = _open_directory(stack, work, "receipts")
        payload, info = _read_regular("deliverables.json", receipts, single_link=True)
        _assert_selected(work, "receipts", receipts)
        selected = _entry(receipts, "deliverables.json")
        if selected is None or _identity(selected) != _identity(info):
            return {}
        files = json.loads(payload, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)["files"]
        if not isinstance(files, list):
            return {}
        digests = {entry["path"]: entry["sha256"] for entry in files}
        hex_digits = set("0123456789abcdef")
        valid = (
            len(digests) == len(files)
            and _safe_files(list(digests))
            and all(path in digests for path in _CERTIFIED)
            and all(isinstance(d, str) and len(d) == 64 and set(d) <= hex_digits for d in digests.values())
        )
        return digests if valid else {}


def _replay_calls(path: Path) -> list[dict[str, Any]]:
    if path.parent.is_symlink() or not _has_file(path):
        return []
    for statement in ast.parse(path.read_text(encoding="utf-8")).body:
        if (isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == "CALLS" and isinstance(statement.value, ast.Call)):
            return json.loads(ast.literal_eval(statement.value.args[0]))
    return []


def _lineage_label(value: Any) -> bool:
    return isinstance(value, str) and safe_file_part(value)


def _lineage_arguments(args: dict[str, Any]) -> dict[str, Any]:
    model = args.get("model")
    model = model if isinstance(model, dict) else args
    columns = [item for name in ("concepts", "model_terms", "variables")
               if isinstance(items := model.get(name), list) for item in items if isinstance(item, dict)]
    concepts, windows, transforms = [], {}, {}
    for item in [model, *columns]:
        key = next((item[field] for field in ("key", "concept", "concept_key", "exposure_concept")
                    if _lineage_label(item.get(field))), None)
        if key is None and item is not model:
            key = next((item[field] for field in ("name", "column") if _lineage_label(item.get(field))), None)
        if key is not None and key not in concepts:
            concepts.append(key)
        location = key or "call"
        if isinstance(window := item.get("window"), dict):
            bounds = {field: window.get(field) for field in ("start_hours", "end_hours")}
            if all(type(value) in (int, float) and math.isfinite(value) for value in bounds.values()):
                windows[location] = bounds
        operations = {field: item[field] for field in ("aggregation", "transform", "estimator", "summary", "coding")
                      if _lineage_label(item.get(field))}
        if operations:
            transforms[location] = operations
    for field in ("outcomes", "covariates", "features"):
        if isinstance(labels := model.get(field), list):
            concepts.extend(label for label in labels if _lineage_label(label) and label not in concepts)
    return {"concept": concepts, "window": windows, "transform": transforms}


def _lineage_bytes(run: Path, replay: Path) -> bytes | None:
    journal = run / "guard.jsonl"
    if not (_has_file(journal) or _has_file(replay)):
        return None
    calls, pending, by_order = _replay_calls(replay), defaultdict(deque), {}
    for call in calls:
        if "order" in call:
            by_order[call["order"], call["tool"]] = call["arguments"]
        else:
            pending[call["tool"]].append(call["arguments"])
    records = []
    guards = (map(json.loads, journal.read_text(encoding="utf-8").splitlines()) if _has_file(journal) else
              ({**call, "status": "ok"} for call in calls))
    for guard in guards:
        tool, status = guard.get("tool"), guard.get("status")
        if not _lineage_label(tool) or not tool.startswith(_LINEAGE_PREFIXES) or status not in ("ok", "error"):
            continue
        replay_args = by_order.get((guard.get("order"), tool), {})
        if status == "ok" and pending[tool]:
            replay_args = pending[tool].popleft()
        args = guard.get("arguments", replay_args)
        checks = guard.get("check_ids")
        records.append({"tool": tool, "api": tool,
                        **_lineage_arguments(args if isinstance(args, dict) else {}),
                        "status": status, "check_ids": checks if isinstance(checks, list) and
                        all(map(_lineage_label, checks)) else None})
    return "".join(f"{json.dumps(r, allow_nan=False)}\n" for r in records).encode()


def _sandbox_scripts(run):
    code, journal = run / "work/code", run / "guard.jsonl"
    if code.is_symlink():
        return
    records = []
    if _has_file(journal):
        for record in map(json.loads, journal.read_text(encoding="utf-8").splitlines()):
            if record.get("tool") == _SANDBOX and type(record.get("order")) is int:
                records.append(record)
    recorded = {_REPLAY}
    for record in sorted(records, key=lambda record: record["order"]):
        order = record["order"]
        error = None
        if record.get("status") != "ok":
            error = record.get("error_code")
            if not isinstance(error, str) or not safe_file_part(error):
                error = "sandbox_error"
        filename = record.get("sandbox_script")
        parts = Path(filename).parts if _safe_files([filename]) else ()
        match parts:
            case ("code", directory, "analysis.py") if directory.startswith("sandbox-"):
                name = f"{directory}/analysis.py"
            case _:
                if error:
                    yield order, _SANDBOX, error, ""
                continue
        recorded.add(name)
        if error and error != "sandbox_failed":
            yield order, name, error, ""
            continue
        path = code / name
        if path.parent.is_symlink() or not _has_file(path):
            yield order, name, error or "missing_script", ""
            continue
        try:
            source = path.read_text(encoding="utf-8")
            ast.parse(source)
        except (SyntaxError, ValueError):
            reason = f"parse_error ({error})" if error else "parse_error"
            yield order, name, reason, ""
            continue
        if error:
            yield order, name, f"nonzero_exit ({error})", ""
        else:
            yield order, name, None, source
    for path in sorted(code.rglob("*.py")):
        name = path.relative_to(code).as_posix()
        if name not in recorded and _has_file(path) and _safe_files([f"code/{name}"]):
            yield 0, name, "unrecorded", ""


def _analysis_bytes(run: Path, replay: Path) -> bytes:
    section_one = "CALLS = []"
    if not replay.parent.is_symlink() and _has_file(replay):
        section_one = replay.read_text(encoding="utf-8").rstrip()
    failures, scripts = [], []
    sandbox_paths = {}
    for order, name, reason, source in _sandbox_scripts(run):
        script_path = Path(name)
        if _SANDBOX_DIRECTORY.fullmatch(script_path.parent.name):
            name = f"sandbox-{order}/{script_path.name}"
        if reason:
            failures.append(f"# {name}: {reason}")
        else:
            # Keep each script a separate Python module, including its future imports.
            sandbox_paths[order] = "code/" + name
            lines = "\n".join(f"        {line!r}" for line in source.splitlines(keepends=True))
            scripts.append(
                f"# --- {name} ---\nif __name__ == '__main__':\n"
                f"    _run_sandbox_script({order}, {name!r}, (\n{lines}\n    ))"
            )
    if "def _finish_replay(" in section_one:
        section_one = section_one.replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    _REPLAY_COMBINED = True\n    _SANDBOX_SCRIPTS = ' + repr(sandbox_paths), 1)
    parts = [ENGINE_SECTION, section_one, AGENT_SECTION, *failures]
    if scripts:
        parts.extend(("", _SCRIPT_RUNNER.rstrip(), *scripts))
    if "def _finish_replay(" in section_one:
        refs_arg = ", replay_refs" if "replay_refs = main(*args)" in section_one else ""
        parts.append(f'if __name__ == "__main__":\n    _finish_replay(Path(args[0]){refs_arg})')
    return ("\n".join(parts) + "\n").encode()


def _write_analysis(run: Path, replay: Path, dest: Path) -> bool:
    """Write the assembled analysis for callers outside the S2432 bridge."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with SecureDirectory(dest.parent) as directory:
            _atomic_write_bytes(directory.fd, dest.name, _analysis_bytes(run, replay),
                                _entry(directory.fd, dest.name))
        return True
    except OSError:
        return False


def _load_provenance(root: int) -> dict[str, list]:
    try:
        payload, info = _read_regular(_PROVENANCE, root, single_link=True)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
            return {}
        records = json.loads(payload, object_pairs_hook=_unique_pairs)
        return records if isinstance(records, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def _is_owned(directory: int, name: str, record: Any) -> bool:
    if not isinstance(record, list) or len(record) != 5:
        return False
    try:
        selected = _entry(directory, name)
        if selected is None or not stat.S_ISREG(selected.st_mode) or list(_identity(selected)) != record[:4]:
            return False
        payload, opened = _read_regular(name, directory)
        if [*_identity(opened), hashlib.sha256(payload).hexdigest()] != record:
            return False
        selected = _entry(directory, name)
        return selected is not None and _identity(selected) == _identity(opened)
    except (OSError, ValueError):
        return False


def _remove_owned(directory: int, name: str, records: dict) -> None:
    if _is_owned(directory, name, records.get(name)):
        with suppress(OSError):
            os.unlink(name, dir_fd=directory)


def _verified_payload(directory: int, name: str, digest: str) -> tuple[bytes, os.stat_result]:
    payload, info = _read_regular(name, directory)
    if not payload or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("artifact digest mismatch")
    current = _entry(directory, name)
    if current is None or _identity(info) != _identity(current):
        raise ValueError("artifact selector changed")
    return payload, info


def _verify_deliverable(directory: int, source: int | None, name: str, digest: str, publish) -> bool:
    if source is None:
        return False
    try:
        destination = _entry(directory, name)
        if destination is not None and not stat.S_ISREG(destination.st_mode):
            return False
        selected = directory if destination is not None else source
        payload, info = _verified_payload(selected, name, digest)
        return publish(name, payload, destination) if destination is None or info.st_nlink != 1 else True
    except (OSError, ValueError):
        return False


def _withheld_all(reason: str) -> dict[str, Any]:
    return dict.fromkeys(_COLLECTED, False) | {
        "withheld": dict.fromkeys(_COLLECTED, reason), "next_action": _UNVERIFIED_ACTION,
    }


def _bridge_certified(run: int, work: int, directory: int, digests, records, stage, receipt):
    def publish(name: str, payload: bytes, previous: os.stat_result | None) -> bool:
        info = _atomic_write_bytes(directory, name, payload, previous)
        records[name] = [*_identity(info), hashlib.sha256(payload).hexdigest()]
        _atomic_write_bytes(run, _PROVENANCE, json.dumps(records).encode(), _entry(run, _PROVENANCE))
        return True

    def publish_generated(name: str, payload: bytes | None) -> bool:
        existing = _entry(directory, name)
        if existing is not None and not _is_owned(directory, name, records.get(name)):
            return False
        return payload is None or publish(name, payload, existing)

    bridged = {}
    with ExitStack() as stack:
        manuscript = None
        with suppress(OSError):
            manuscript = _open_directory(stack, work, "manuscript")
        for rel in _CERTIFIED:
            folder, name = rel.split("/")
            source = directory if folder == "deliverables" else manuscript
            bridged[name] = _verify_deliverable(directory, source, name, digests[rel], publish)
            if not bridged[name]:
                _remove_owned(directory, name, records)

    pinned_run, pinned_work = Path(f"/proc/self/fd/{run}"), Path(f"/proc/self/fd/{work}")
    replay = pinned_work / "code" / _REPLAY
    bridged["analysis.py"] = publish_generated("analysis.py", _analysis_bytes(pinned_run, replay))
    lineage = _lineage_bytes(pinned_run, replay)
    if lineage is not None or _entry(directory, "lineage.jsonl") is not None:
        bridged["lineage.jsonl"] = publish_generated("lineage.jsonl", lineage)
    withheld = {k: "deliverable_unverified" for k, ok in bridged.items() if not ok}
    lines = ["EasyICU engine=pi aggregate execution receipt", *(f"{k}={stage.get(k, 'unknown')}" for k in ("qid", "arm", "db", "source_id", "source_version", "archive_sha256", "seed")), f"model={receipt.get('model', 'unknown')}", f"registry_mode={receipt.get('registry_mode', 'unknown')}", f"tool_calls_total={sum(receipt.get('tools_called', {}).values())}", f"guard_summary={json.dumps(receipt.get('guard_summary', {}), sort_keys=True)}"]
    if withheld:
        lines.append(f"withheld={json.dumps(withheld, sort_keys=True)}")
        lines.append(f"next_action={_UNVERIFIED_ACTION}")
    bridged["run.log"] = publish_generated("run.log", ("\n".join(lines) + "\n").encode())
    if not bridged["run.log"]:
        withheld["run.log"] = "deliverable_unverified"
    if withheld:
        bridged.update(withheld=withheld, next_action=_UNVERIFIED_ACTION)
    return bridged


def bridge_deliverables(run: Path, stage: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    try:
        if ".." in run.parts:
            return _withheld_all(_UNSAFE_PATH)
        with SecureDirectory(run) as root, ExitStack() as stack:
            lock_exclusive(root.fd)
            work = _open_directory(stack, root.fd, "work")
            directory = None
            with suppress(FileNotFoundError):
                directory = _open_directory(stack, work, "deliverables")

            def assert_selected() -> None:
                root.assert_still_selected()
                _assert_selected(root.fd, "work", work)
                if directory is not None:
                    _assert_selected(work, "deliverables", directory)

            assert_selected()
            try:
                digests = _certified_digests(work)
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                digests = {}
            assert_selected()
            records = _load_provenance(root.fd)
            if not digests:
                if directory is not None:
                    for name in (*_COLLECTED, "lineage.jsonl"):
                        _remove_owned(directory, name, records)
                return _withheld_all("deliverable_unverified")
            if directory is None:
                os.mkdir("deliverables", mode=0o700, dir_fd=work)
                directory = _open_directory(stack, work, "deliverables")
            result = _bridge_certified(root.fd, work, directory, digests, records, stage, receipt)
            assert_selected()
            return result
    except OSError:
        return _withheld_all(_UNSAFE_PATH)
    except (ValueError, SyntaxError, KeyError, TypeError, AttributeError, RecursionError):
        return _withheld_all("deliverable_unverified")


def write_run_receipt(run: Path, receipt: dict[str, Any]) -> Path:
    dest = run / "work/receipts/run_receipt.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if "confirmations" not in receipt:
        carried: list[Any] = []
        for p in (dest, run / "runtime/receipts/run_receipt.json"):
            try:
                raw = json.loads(p.read_text("utf-8")) if _has_file(p) else {}
            except (OSError, ValueError):
                raw = {}
            if isinstance(raw, dict) and isinstance(raw.get("confirmations"), list):
                carried.extend(raw["confirmations"])
        if carried:
            receipt = {**receipt, "confirmations": carried}
    import_s2432("meter").write_json(dest, receipt)
    return dest


def _collection_certified(run: Path) -> bool:
    """Require both export certification and the launcher's completed bridge receipt."""
    try:
        if ".." in run.parts:
            return False
        with SecureDirectory(run) as root, ExitStack() as stack:
            work = _open_directory(stack, root.fd, "work")
            directory = _open_directory(stack, work, "deliverables")
            receipts = _open_directory(stack, work, "receipts")
            payload, _ = _read_regular("run_receipt.json", receipts, single_link=True)
            finalized = json.loads(payload, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
            if finalized.get("engine") != "pi" or "withheld" in finalized:
                return False
            digests = _certified_digests(work)
            if not digests:
                return False
            for rel in _CERTIFIED:
                _verified_payload(directory, Path(rel).name, digests[rel])
            records = _load_provenance(root.fd)
            if not all(_is_owned(directory, name, records.get(name)) for name in ("analysis.py", "run.log")):
                return False
            root.assert_still_selected()
            _assert_selected(root.fd, "work", work)
            _assert_selected(work, "deliverables", directory)
            _assert_selected(work, "receipts", receipts)
            return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return False


def collect_certified_deliverables(run: Path, *, collector):
    if _collection_certified(run):
        return collector(run)
    return None


def scan_deliverables_smalln(run: Path) -> str:
    if not _collection_certified(run):
        return "unavailable"
    smalln_scan, deliv = import_s2432("smalln_scan"), run / "work/deliverables"
    ok = not (run / "work").is_symlink() and not deliv.is_symlink() and deliv.is_dir()
    json_files = sorted(deliv.rglob("*.json")) if ok else []
    if not json_files or any(p.is_symlink() or not p.is_file() for p in json_files):
        return "unavailable"
    if any(p.is_symlink() for p in deliv.rglob("*")):
        return "unavailable"
    try:
        return "flagged" if any(smalln_scan.scan(json.loads(_read_safe(p)[0])) for p in json_files) else "clear"
    except (OSError, ValueError, RecursionError):
        return "unavailable"
