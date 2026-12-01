"""Adopt unsealed hosted Pi state with a fresh, record-bound review."""

import json
import re
from contextlib import suppress
from hashlib import sha256

from .guard import _safe_files
from .receipts import RECEIPT_FILE, _ANALYSIS_FILE, _checkpoint_json, read_receipt
from .review_checkpoint import STATE, load
from .tools_results import _open_artifact, _workspace_lock, _write_artifact
from .workspace import RUN_ENGINE_FILE

REQUIRED = "pi_state_upgrade_review_required"
INVALID = "pi_state_upgrade_invalid"
REFUSALS = (REQUIRED, INVALID)
_PROOF, _APPROVAL = "state_upgrade.json", "state_upgrade_approved"
_SOURCE = {"source_format": "v0.1.9-unsealed", "schema_version": 1}


def _require(valid):
    if not valid:
        raise ValueError


def _fields(record, strings=""):
    _require(isinstance(record, dict) and "schema_version" not in record)
    for name in strings.split():
        _require(isinstance(value := record[name], str) and value.strip())


def _read(root, name):
    with suppress(FileNotFoundError), _open_artifact(root, name) as handle:
        return handle.read()
    return None


def _release_records(run):
    receipt = _checkpoint_json(run, RECEIPT_FILE)
    _fields(receipt, "run_id job_id started status")
    _require(receipt["run_id"] == receipt["job_id"] == run.name)
    _fields(receipt["model"])
    _require(receipt["engine_config"]["engine"] == "pi")
    _require(receipt["status"] in ("running", "done", "failed", "cancelled", "refused"))
    if receipt["status"] != "running" or receipt["ended"] is not None:
        _fields(receipt, "ended")
    for call in _rows(receipt["tools_called"]):
        _fields(call, "tool ts guard_status")
        _require(call["guard_status"] in ("passed", "redacted", "blocked"))
    _rows(receipt["validator_findings"])
    paths = [row["path"] for row in _rows(receipt["deliverables"])]
    _require(_safe_files(paths) and len(paths) == len(set(paths)))
    for row in receipt["deliverables"]:
        _require(re.fullmatch("[a-f0-9]{64}", row["sha256"]))
        _require(type(row["bytes"]) is int and row["bytes"] >= 0)
    yield RECEIPT_FILE, receipt
    for index, row in enumerate(_rows(receipt.get("confirmations", []))):
        _fields(row, "point confirmed_by mode")
        _require(row["point"] in ("data_source", "study_design", "export", "custom"))
        _require(row["confirmed_by"] in ("user", "system"))
        _require(type(row["ts"]) in (int, float))
        for answer in _rows(row["answers"]):
            _fields(answer, "id value label")
        yield f"{RECEIPT_FILE}#confirmations/{index}", row
    with suppress(FileNotFoundError):
        journal = _checkpoint_json(run, _ANALYSIS_FILE)
        _fields(journal)
        _require(isinstance(journal["tables"], dict))
        for row in _rows(journal["analyses"]):
            _fields(row, "tool")
        yield _ANALYSIS_FILE, journal


def _rows(value):
    _require(isinstance(value, list) and all(isinstance(row, dict) for row in value))
    return value


def inspect(run, decision=None):
    """Inspect or confirm archive adoption. Native runs return an empty mapping."""
    run = run.absolute()
    if run.parts[-6:-5] != (".pi-engine",):
        return {}
    folder = run.parent / ".private" / run.name
    try:
        if (engine := _read(folder, RUN_ENGINE_FILE)) is not None:
            return {} if engine in (b"pi", b"legacy") else {"error_code": INVALID}
        with _workspace_lock(folder):
            prior = _read(folder, _PROOF)
            if prior is None and _read(folder, STATE) is not None:
                load(folder)
                return {}
            proofs = {}
            for name, record in _release_records(run):
                raw = json.dumps(record, sort_keys=True, allow_nan=False).encode()
                proofs[name] = dict(_SOURCE, adopted_sha256=sha256(raw).hexdigest())
            proof = json.dumps(proofs, sort_keys=True).encode()
            coordinate = "/".join(run.parts[-5:]).encode()
            digest = sha256(coordinate + b"\0" + proof).hexdigest()
            approved = _read(folder, _APPROVAL)
            _require(prior in (None, proof) and approved in (None, digest.encode()))
            if prior is None and decision is None:
                _require(approved is None)
                _write_artifact(folder, _PROOF, proof)
            if prior and decision == {"action": "confirm", "digest": digest}:
                if approved is None:
                    _write_artifact(folder, _APPROVAL, digest.encode())
                return {"error_code": None}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return {"error_code": INVALID}
    if prior and approved and decision in (None, {"action": "reopen"}):
        return {"error_code": None}
    return {"error_code": REQUIRED, "digest": digest}


def public_run(run):
    code = inspect(run).get("error_code")
    with suppress(OSError, ValueError, KeyError, TypeError, RecursionError):
        if code != INVALID and (receipt := read_receipt(run)):
            row = {
                key: receipt[key] for key in ("run_id", "started", "ended", "status")
            }
            return dict(row, upgrade_state=code) if code else row
