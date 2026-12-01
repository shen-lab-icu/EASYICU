"""Copy engine=pi workspace artifacts into the S2432 deliverables layout."""
from __future__ import annotations
import ast
from collections import defaultdict, deque
from collections.abc import Iterable
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any
from easyicu.pi_engine.flow_projection import flow_with_denominators
from easyicu.pi_engine.guard import _SANDBOX_DIRECTORY, _safe_files, safe_file_part
from easyicu.runtime.platform_compat import SecureDirectory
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


def _nonreg(p: Path) -> bool:
    return os.path.lexists(p) and (p.is_symlink() or not p.is_file())


def _read_safe(path: Path) -> tuple[bytes, int]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        with os.fdopen(os.open(path, flags), "rb") as fh:
            st = os.fstat(fh.fileno())
            return (fh.read(), st.st_nlink) if stat.S_ISREG(st.st_mode) else (b"", 0)
    except OSError:
        return b"", 0


def _atomic_write_bytes(dst: Path, data: bytes) -> bool:
    tmp = dst.parent / f".{dst.name}.{os.urandom(6).hex()}.tmp"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dst)
        return True
    except OSError:
        tmp.exists() and tmp.unlink(missing_ok=True)
        return False


def _certified_digests(work: Path) -> dict[Any, Any]:
    receipt = work / "receipts/deliverables.json"
    if receipt.parent.is_symlink() or not _has_file(receipt):
        return {}
    try:
        files, h = json.loads(_read_safe(receipt)[0])["files"], set("0123456789abcdef")
        d = {e["path"]: e["sha256"] for e in files if isinstance(files, list)}
        w, ok = work.resolve(), len(d) == len(files) and _safe_files(list(d))
        ok &= all(type(v) is str and len(v) == 64 and set(v) <= h for v in d.values())
        return d if ok and all(w in (work / p).resolve().parents for p in d) else {}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return {}


def _verify_deliverable(src: Path, dst: Path, expected: Any) -> bool:
    t, syms = (dst if _has_file(dst) else src), (dst.parent, src.parent)
    bad = _nonreg(dst) or not _has_file(t) or any(p.is_symlink() for p in syms)
    payload, nlink = (b"", 0) if bad or not expected else _read_safe(t)
    if not payload or hashlib.sha256(payload).hexdigest() != expected:
        if not _nonreg(dst) and not dst.parent.is_symlink() and dst.is_file():
            dst.unlink(missing_ok=True)
        return False
    return _atomic_write_bytes(dst, payload) if t != dst or nlink != 1 else True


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


def _write_lineage(run: Path, replay: Path, dest: Path) -> bool:
    journal = run / "guard.jsonl"
    if not (_has_file(journal) or _has_file(replay)):
        return False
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
    raw = "".join(f"{json.dumps(r, allow_nan=False)}\n" for r in records).encode()
    return _atomic_write_bytes(dest, raw)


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


def _write_analysis(run, replay, dest):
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
    return _atomic_write_bytes(dest, ("\n".join(parts) + "\n").encode())


def _remove_uncertified(deliv: Path, names: Iterable[str]) -> None:
    try:
        with SecureDirectory(deliv) as directory:
            for name in names:
                try:
                    if stat.S_ISREG(directory.stat(name).st_mode):
                        directory.unlink(name)
                except FileNotFoundError:
                    continue
    except (FileNotFoundError, NotADirectoryError):
        return


def bridge_deliverables(run: Path, stage: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    work, deliv = run / "work", run / "work/deliverables"
    safe_paths = not any(p.is_symlink() or (p.exists() and not p.is_dir()) for p in (work, deliv))
    digests = _certified_digests(work) if safe_paths else {}
    if not digests:
        out = {Path(r).name: False for r in (*_CERTIFIED, "analysis.py", "run.log")}
        if safe_paths:
            _remove_uncertified(deliv, out)
        out["withheld"] = dict.fromkeys(out, "deliverable_unverified")
        return out | {"next_action": _UNVERIFIED_ACTION}
    deliv.mkdir(parents=True, exist_ok=True)
    bridged = {}
    for rel in _CERTIFIED:
        name = Path(rel).name
        bridged[name] = _verify_deliverable(work / rel, deliv / name, digests.get(rel))
    replay, a = work / "code" / _REPLAY, deliv / "analysis.py"
    bridged["analysis.py"] = not _nonreg(a) and _write_analysis(run, replay, a)
    lin = deliv / "lineage.jsonl"
    if _nonreg(lin):
        bridged["lineage.jsonl"] = False
    elif _write_lineage(run, replay, lin):
        bridged["lineage.jsonl"] = True
    withheld = {k: "deliverable_unverified" for k, ok in bridged.items() if not ok}
    log_dst = deliv / "run.log"
    bridged["run.log"] = False
    if _nonreg(log_dst):
        withheld["run.log"] = "deliverable_unverified"
    elif not _has_file(log_dst) or log_dst.lstat().st_nlink != 1:
        lines = ["EasyICU engine=pi aggregate execution receipt", *(f"{k}={stage.get(k, 'unknown')}" for k in ("qid", "arm", "db", "source_id", "source_version", "archive_sha256", "seed")), f"model={receipt.get('model', 'unknown')}", f"registry_mode={receipt.get('registry_mode', 'unknown')}", f"tool_calls_total={sum(receipt.get('tools_called', {}).values())}", f"guard_summary={json.dumps(receipt.get('guard_summary', {}), sort_keys=True)}"]
        if withheld:
            lines.append(f"withheld={json.dumps(withheld, sort_keys=True)}")
            lines.append(f"next_action={_UNVERIFIED_ACTION}")
        ok = _atomic_write_bytes(log_dst, ("\n".join(lines) + "\n").encode())
        bridged["run.log"] = ok
        if not ok:
            withheld["run.log"] = "deliverable_unverified"
    if withheld:
        bridged.update(withheld=withheld, next_action=_UNVERIFIED_ACTION)
    return bridged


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


def scan_deliverables_smalln(run: Path) -> str:
    smalln_scan, deliv = import_s2432("smalln_scan"), run / "work/deliverables"
    json_files = [p for p in sorted(deliv.rglob("*.json")) if p.is_file() and not p.is_symlink()] if deliv.is_dir() and not deliv.is_symlink() else []
    if not json_files:
        return "unavailable"
    try:
        return "flagged" if any(smalln_scan.scan(json.loads(_read_safe(p)[0])) for p in json_files) else "clear"
    except (OSError, ValueError, RecursionError):
        return "unavailable"
