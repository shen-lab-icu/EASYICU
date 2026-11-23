"""Redacted Writer outcomes and compatibility with recorded transport stops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, get_args

from ..contracts.control_signals import (
    RETRYABLE_WRITER_OUTCOMES,
    WriterEmptyOutput as WriterEmptyOutput,
)
from ..authority.evidence_store import _atomic_write_text
from ..providers.clients import safe_provider_http_status_code, transient_transport_failure
from ..providers.structured_diagnostics import (
    safe_provider_request_error_category as writer_provider_outcome,
)
from ..providers.transport_retry import RETRY_STOP_REASONS
from .host_delivery_receipt import write_pipeline_failure_receipt

WRITER_PROVIDER_TRANSPORT_UNAVAILABLE = "writer_provider_transport_unavailable"
WriterFailureCode = Literal["writer_provider_failed", "writer_empty_output", "writer_validation_failed"]
WRITER_FAILURE_CODES = frozenset(get_args(WriterFailureCode))
WRITER_REWRITE_ACTION = "Write the report again"
_PROVIDER_OUTCOMES = RETRYABLE_WRITER_OUTCOMES | {
    "authorization", "provider_budget", "provider_refusal", "provider_http",
    "structured_response", "validation", "parse", "section_validation", "output_limit",
}
_PROMPT_BUDGET_FIELDS = ("actual_bytes", "limit_bytes", "requested_output_tokens")
WRITER_REQUEST_RECEIPTS = "writer_request_receipts.json"


def _prompt_budget_diagnostic(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping) or any(
        type(value.get(key)) is not int or value[key] < 1 for key in _PROMPT_BUDGET_FIELDS
    ):
        return None
    detail = {key: value[key] for key in _PROMPT_BUDGET_FIELDS}
    first = value.get("first_actual_bytes")
    if type(first) is int and first > 0:
        detail["first_actual_bytes"] = first
    owner = value.get("owner")
    owner_limit, protected = value.get("owner_limit_bytes"), value.get("protected_bytes")
    if owner in ("evidence", "context", "literature") and (
        type(owner_limit) is int and type(protected) is int and 0 < owner_limit < protected
    ):
        detail.update(owner=owner, owner_limit_bytes=owner_limit, protected_bytes=protected)
    return {"code": "WRITER_PROMPT_BUDGET_EXCEEDED", **detail}


def persist_writer_request_receipts(run_dir: Path, evidence: Any, receipts: Sequence[dict]) -> None:
    if receipts:
        path = run_dir / WRITER_REQUEST_RECEIPTS
        _atomic_write_text(path, json.dumps(receipts, indent=2) + "\n", expected_root=run_dir)
        evidence.register_file(
            kind="log", description="Writer request size and recovery receipts.",
            source_path=path, evidence_id="writer_request_receipts", producer="pipeline",
            generation_mode="system", publish_aliases=False, on_sha_change="new_id",
        )


def typed_writer_failure(exc: BaseException, *, validation: bool = False) -> dict[str, Any]:
    """Summarize the failing section's request or structural-repair sequence."""
    outcome = getattr(exc, "writer_provider_outcome", None)
    if not isinstance(outcome, str) or outcome not in _PROVIDER_OUTCOMES:
        outcome = "section_validation" if validation else writer_provider_outcome(exc)
    code: WriterFailureCode = (
        "writer_empty_output" if outcome == "empty_output"
        else "writer_validation_failed" if validation or outcome in {"validation", "structured_response", "parse"}
        else "writer_provider_failed"
    )
    repair = getattr(exc, "repair_receipt", None)
    attempts = getattr(exc, "writer_attempt_count", None)
    if type(attempts) is not int:
        attempts = 1 + len(repair.get("attempts", ())) if isinstance(repair, Mapping) else 1
    failure = {"stage": "write", "reason_code": code, "attempt_count": attempts, "provider_outcome": outcome}
    if budget := _prompt_budget_diagnostic(getattr(exc, "writer_prompt_budget", None)):
        failure["prompt_budget"] = budget
    return failure


def write_writer_failure_receipt(run_dir: Path, failure: Mapping[str, Any], **kwargs: Any) -> str | None:
    stop = writer_stop(failure)
    if stop is None or stop.get("stage") != "write":
        return None
    return write_pipeline_failure_receipt(run_dir, {
        "schema_version": "easyicu.web-research-pipeline-failure/4",
        "status": "failed",
        "code": stop["reason_code"],
        "failure_type": "writer",
        "typed_failure": stop,
        "raw_model_output_recorded": False,
        "prompt_recorded": False,
        "patient_rows_recorded": False,
        "secrets_recorded": False,
    }, **kwargs)


def _server_status(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and 500 <= value <= 599:
        return value
    return None


def _stop(status: Any, attempts: Any, exhausted: Any, failure_code: Any = None) -> Optional[dict[str, Any]]:
    server_status = _server_status(status)
    if server_status is None:
        if status is not None or failure_code not in {"provider_timeout", "provider_connection_failure"}:
            return None
        stop: dict[str, Any] = {"reason_code": WRITER_PROVIDER_TRANSPORT_UNAVAILABLE,
                                "provider_failure_code": failure_code}
    else:
        stop = {"reason_code": WRITER_PROVIDER_TRANSPORT_UNAVAILABLE,
                "provider_http_status": server_status}
    if isinstance(attempts, int) and not isinstance(attempts, bool) and attempts >= 1:
        stop["transport_attempts"] = attempts
    if isinstance(exhausted, str) and exhausted in RETRY_STOP_REASONS:
        stop["transport_retry_exhausted"] = exhausted
    return stop


def writer_transport_stop(exc: BaseException) -> Optional[dict[str, Any]]:
    """The stop a Writer exception names, or ``None``.

    Only the exception the Writer raised is read, not its causes: a failure
    another owner wrapped is that owner's to name.
    """

    return _stop(
        safe_provider_http_status_code(exc),
        getattr(exc, "easyicu_transport_attempts", None),
        getattr(exc, "easyicu_transport_retry_exhausted", None),
        (transient_transport_failure(exc) or {}).get("reason_code"),
    )


def writer_failure_detail(exc: BaseException, **detail: Any) -> dict[str, Any]:
    """A ``writer_agent`` finding's detail: the write phase's fields, then the
    stop ``exc`` names, if any."""

    return {**detail, **(writer_transport_stop(exc) or {})}


def writer_stop(detail: Any) -> Optional[dict[str, Any]]:
    """A recorded stop, re-validated, or ``None``.

    Reads a finding's detail or a projection of it; keys other than the
    stop's own are dropped.
    """

    if not isinstance(detail, Mapping):
        return None
    reason = detail.get("reason_code")
    if detail.get("stage") == "write" and isinstance(reason, str) and reason in WRITER_FAILURE_CODES:
        attempts, outcome = detail.get("attempt_count"), detail.get("provider_outcome")
        if type(attempts) is not int or attempts < 1 or not isinstance(outcome, str) or outcome not in _PROVIDER_OUTCOMES:
            return None
        stop = {key: detail[key] for key in ("stage", "reason_code", "attempt_count", "provider_outcome")}
        if budget := _prompt_budget_diagnostic(detail.get("prompt_budget")):
            stop["prompt_budget"] = budget
        return stop
    if detail.get("reason_code") != WRITER_PROVIDER_TRANSPORT_UNAVAILABLE:
        return None
    return _stop(
        detail.get("provider_http_status"),
        detail.get("transport_attempts"),
        detail.get("transport_retry_exhausted"),
        detail.get("provider_failure_code"),
    )


def current_writer_stop(active_findings: Sequence[Any]) -> Optional[dict[str, Any]]:
    """The stop the last current Writer error names, or ``None``.

    ``active_findings`` are the findings supersession left active, in the
    order they were recorded; a later Writer failure replaces an earlier
    one as the cause, whatever it names.
    """

    for finding in reversed(active_findings):
        if (
            getattr(finding, "validator", None) == "writer_agent"
            and getattr(finding, "severity", None) == "error"
        ):
            detail = getattr(finding, "detail", None)
            if isinstance(detail, Mapping):
                return writer_stop(detail.get("writer_failure")) or writer_stop(detail)
            return None
    return None


__all__ = [
    "WRITER_PROVIDER_TRANSPORT_UNAVAILABLE",
    "current_writer_stop",
    "writer_failure_detail",
    "writer_stop",
    "writer_transport_stop",
]
