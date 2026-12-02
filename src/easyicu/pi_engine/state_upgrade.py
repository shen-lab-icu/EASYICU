"""Adopt unsealed hosted Pi state with a fresh, record-bound review."""

import json
import re
from contextlib import suppress
from hashlib import sha256

from .builder_definitions import is_definition_record
from .contracts import ENDPOINT_LABELS, EngineConfig, Estimate, ResultTable
from .guard import _count, _safe_files
from .readiness import READINESS_FILE
from .receipts import RECEIPT_FILE, _ANALYSIS_FILE, _checkpoint_json, read_receipt
from .receipts import endpoint_labels
from .registry import all_tools
from .review_checkpoint import STATE, load
from .tools_data import BuildTableParams
from .tools_results import _open_artifact, _workspace_lock, _write_artifact
from .workspace import RUN_ENGINE_FILE

REQUIRED = "pi_state_upgrade_review_required"
INVALID = "pi_state_upgrade_invalid"
REFUSALS = (REQUIRED, INVALID)
_PROOF, _APPROVAL = "state_upgrade.json", "state_upgrade_approved"
_SOURCE = {"source_format": "v0.1.9-unsealed", "schema_version": 1}
# Release tool results register these paths. Receipt files used for replay stay internal.
_DELIVERABLE = re.compile(
    r"manuscript/(?:manuscript\.(?:md|pdf)|references\.bib)|receipts/deliverables\.json"
    r"|figures/[a-z_-]+_[a-p]{12}\.png"
    r"|results/(?:result_tables\.json|figure_claim_boundaries\.json|cohort_flow_[\w-]+\.json"
    r"|[a-z_]+_[a-p]{16}-[a-p]{16}\.json|replication/[a-p]{16}\.json"
    r"|(?:ideas|specs)/[\w.-]+\.json|ideas/(?:query_log|ledger)\.jsonl)"
    r"|(?:results|figures)/sandbox-[a-f0-9]{32}/.+"
)
_ADVISORY = "pe_methods_competing_risks pe_methods_missing_data pe_methods_ipw_missing pe_methods_multiple_testing"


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
    config = EngineConfig.model_validate(receipt["engine_config"])
    _require(config.engine == "pi")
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
        _require(row["path"] == READINESS_FILE or _DELIVERABLE.fullmatch(row["path"]))
        _require(re.fullmatch("[a-f0-9]{64}", row["sha256"]))
        _require(type(row["bytes"]) is int and row["bytes"] >= 0)
    yield RECEIPT_FILE, receipt
    for index, row in enumerate(_rows(receipt.get("confirmations", []))):
        _fields(row, "point confirmed_by mode")
        _require(row["point"] in ("data_source", "study_design", "export", "custom"))
        _require(row["confirmed_by"] in ("user", "system"))
        _require(type(row["ts"]) in (int, float))
        for answer in _rows(row["answers"]):
            _fields(answer, "id value")
            _require(isinstance(answer["label"], str))
        yield f"{RECEIPT_FILE}#confirmations/{index}", row
    try:
        journal = _checkpoint_json(run, _ANALYSIS_FILE)
    except FileNotFoundError:
        return
    _fields(journal)
    _release_journal(journal, config)
    yield _ANALYSIS_FILE, journal


def _rows(value):
    _require(isinstance(value, list) and all(isinstance(row, dict) for row in value))
    return value


def _release_build(path, build):
    _require(path == f"tables/{BuildTableParams.model_validate(build).name}.parquet")


def _release_estimate(estimate, config):
    minimum = config.min_cell
    count_fields = ("n", "events")
    markers = (f"<{minimum}", "suppressed")
    suppressed = {key: None for key in count_fields if estimate.get(key) in markers}
    if suppressed:
        # The guard removes the statistics and method metadata from suppressed estimates.
        _fields(estimate, "id model_id")
        fields = "id label model_id n events supported unsupported_reason"
        _require(estimate.keys() <= {*fields.split(), *ENDPOINT_LABELS})
        _require(estimate["supported"] is False)
        _require(estimate["unsupported_reason"] == "small_cell")
        estimate = dict(estimate, measure="", method="") | suppressed
    elif estimate.get("status") == "delivered" and config.round_to > 0:
        # A disclosable count at the threshold can round below it.
        rounded = _count(minimum, minimum, config.round_to)
        if rounded < minimum:
            estimate = estimate.copy()
            for key in count_fields:
                if type(value := estimate.get(key)) is int and value == rounded:
                    estimate[key] = minimum
    Estimate.model_validate(estimate, context={"min_cell": minimum})


def _release_journal(journal, config):
    optional = "advisory_methods advisory_bindings builder_definitions concept_definitions failed_builds"
    _require(journal.keys() <= {"tables", "analyses", *optional.split()})
    _require(isinstance(tables := journal["tables"], dict))
    for path, build in tables.items():
        _release_build(path, build)
    advisory = journal.get("advisory_methods", [])
    _require(isinstance(advisory, list))
    _require(advisory == sorted(set(advisory).intersection(_ADVISORY.split())))
    for binding in _rows(journal.get("advisory_bindings", [])):
        labels = endpoint_labels(binding)
        _require(labels and binding == dict(labels, tool=binding["tool"]))
        _require(binding["tool"] in advisory)
    for build in _rows(journal.get("builder_definitions", [])):
        _require(build["path"] in tables)
        _fields(build["columns"])
        _fields(build["cohort_flow"])
        for definition in _rows(build["definitions"]):
            _require(is_definition_record({"population_rules": {}, **definition}))
    concepts = journal.get("concept_definitions", {})
    _fields(concepts)
    _require(all(isinstance(value, str) and value for value in concepts.values()))
    failure_codes = ("pe_column_unavailable", "pe_population_unavailable")
    for failure in _rows(journal.get("failed_builds", [])):
        _require(failure["error_code"] in failure_codes)
        _fields(failure["cohort"])
        _rows(failure["siblings"])
    methods = {tool.name: tool.params for tool in all_tools(config)}
    for row in _rows(journal["analyses"]):
        _fields(row, "tool")
        if "files" in row:
            _require(_safe_files(files := row["files"]) and files)
            _require(all(path.startswith("figures/") for path in files))
        if row["tool"] == "pe_sandbox_run_python":
            _require(row.keys() <= {"tool", "files", "sandbox_script"})
            if (script := row.get("sandbox_script")) is not None:
                _require(re.fullmatch(r"code/sandbox-[a-f0-9]{32}/analysis\.py", script))
            continue
        _fields(row, "recorded_at")
        _require(row["tool"].startswith("pe_methods_"))
        params = methods[row["tool"]]
        # Descriptive effective arguments can omit tests and p_values_required.
        for arguments in (row["arguments"], row["effective_arguments"]):
            params.model_validate(arguments)
        path = row["effective_arguments"]["table_path"]
        _require(path == row["arguments"]["table_path"] and path.strip())
        endpoint_labels(row)
        if row["table"] is not None:
            _release_build(path, row["table"])
        _require(isinstance(row["database"], (str, type(None))))
        count = row["builder_definition_count"]
        _require(type(count) is int and count >= 0)
        for estimate in _rows(row["estimates"]):
            _release_estimate(estimate, config)
        if row["tool"] == "pe_methods_describe":
            for table in _rows(row["tables"]):
                _require(ResultTable.model_validate(table).id == "table_one")


def inspect(run, decision=None, *, artifact=None):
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
                if name == RECEIPT_FILE:
                    deliverables = record["deliverables"]
                    files = {row["path"]: row["sha256"] for row in deliverables}
                raw = json.dumps(record, sort_keys=True, allow_nan=False).encode()
                proofs[name] = dict(_SOURCE, adopted_sha256=sha256(raw).hexdigest())
            proof = json.dumps(proofs, sort_keys=True).encode()
            coordinate = "/".join(run.parts[-5:]).encode()
            digest = sha256(coordinate + b"\0" + proof).hexdigest()
            approved = _read(folder, _APPROVAL)
            permit = json.dumps([digest, files], sort_keys=True).encode()
            if approved == permit:
                approved = digest.encode()
            _require(prior in (None, proof) and approved in (None, digest.encode()))
            if prior is None and decision is None and artifact is None:
                _require(approved is None)
                _write_artifact(folder, _PROOF, proof)
            if prior and decision == {"action": "confirm", "digest": digest}:
                if approved is None:
                    _write_artifact(folder, _APPROVAL, permit)
                return {"error_code": None}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return {"error_code": INVALID}
    if prior and approved and decision in (None, {"action": "reopen"}):
        if artifact is None or files.get(artifact[0]) == artifact[1]:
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
