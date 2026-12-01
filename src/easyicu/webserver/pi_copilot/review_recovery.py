"""Durable phase and binding for an interactive Pi review."""

from easyicu.pi_engine import review_checkpoint as review
from easyicu.pi_engine.cancel import pids_file
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.hosted_guard import run_guard_params
from easyicu.pi_engine.receipts import RECEIPT_FILE, _checkpoint_json
from easyicu.pi_engine.workspace import run_directories
from easyicu.webserver import hosted

from .contracts import PiCopilotError, ToolExecutionContext

_STARTED = "review_resume_started"
UNCERTAIN = {
    "error_code": "pi_review_resume_uncertain",
    "required_action": "verify_prior_effects",
    "message": "Verify whether the previous operation completed before starting a new run.",
}


def in_progress(folder):
    try:
        (folder / _STARTED).lstat()
    except OSError as error:
        return not isinstance(error, FileNotFoundError)
    return True


def claim(folder, claimed):
    """Called under the checkpoint transaction lock before dispatch."""
    if in_progress(folder):
        raise ValueError("Review dispatch already started.")
    with review.AnchoredDirectory.open(folder) as directory:
        directory.replace_bytes(_STARTED, b"started")
    claimed.append(True)


def clear(folder):
    with review.AnchoredDirectory.open(folder) as directory:
        directory.unlink(_STARTED, missing_ok=True)


def resume(service, run_id, project_id, decision):
    released, busy, failure = [], None, None
    try:
        (run,) = run_directories(service.workspace_root, project_id, run_id)
        receipt = _checkpoint_json(run, RECEIPT_FILE)
        phase = receipt["status"]
        if receipt["run_id"] != run_id:
            return None
        folder = run.parent / ".private" / run.name
        sid = receipt["review_session"]
        record = service._scoped_record(sid, project_id=project_id)
        if phase in {"paused", "running", "cancelled"} and in_progress(folder):
            return dict(UNCERTAIN) if record.last_message_job_id == run_id else None
        if phase != "paused":
            return None
        if record.last_message_job_id != run_id:
            return {"error_code": "pi_review_resume_stale"}
        failure = {"error_code": "pi_review_resume_mismatch"}
        item = review.load(folder)["pending"]
        if item["expires"] <= review.time():
            return {"error_code": "pi_review_resume_expired"}
        service._provider_gate(
            external_llm_opt_in=record.external_llm_opt_in,
            provider=record.research_provider.provider,
        )
        saved = review.load_provider_context(folder) or {}
        binding = saved["messages"][0].get("review_binding")
        config = EngineConfig.model_validate(receipt["engine_config"])
        writer = service._start_engine_run(
            record,
            run_id,
            config,
            receipt["model"],
            review_mode="interactive",
            reopen=True,
        )
        validate = service._binding_stale_details
        context = ToolExecutionContext(
            session=record,
            data_handling=service._data_handling_for_session(record),
            authority_validator=lambda value: validate(value, project_id=project_id),
        )
        context.pi_engine_receipt = writer
        params = dict(session_id=sid, run_id=run_id, binding=binding)
        params.update(tool=item["call"][0], call_id=saved["tool_call_id"])
        gateway = service._conversation_gateway(record)
        with service._lock:
            if sid in service._busy_sessions:
                return {"error_code": "pi_session_busy"}
            service._busy_sessions.add(sid)
            busy = sid
        service._ensure_open(record)
        gateway.request("session.review", params, timeout=5)
        restored = writer, context, saved["digest"], lambda: True, released.append
        response = service.engine_review(
            run_id, project_id, decision, restored=restored
        )
        if not released:
            return response
        extra = hosted.data_roots() if hosted.is_hosted() else ()
        params.update(run_guard_params(writer.run, extra))
        params["run_pids_file"] = str(pids_file(run))
        params["run_receipt_path"] = str(run / RECEIPT_FILE)
        params["bound_db"] = writer.run.source.get("database", "")
        if writer.method_pin:
            params["method_pin"] = writer.method_pin
        params["result"] = released[0]
        gateway.request("session.review", params, tool_context=context)
        status = "cancelled" if decision["action"] == "cancel" else "done"
        writer.finish(status)
        record.active_message_job_id, record.last_turn_status = None, status
        service._save_record(record)
        service.replay_store.finish_turn(
            session_id=sid, project_id=project_id, job_id=run_id, status=status
        )
        clear(folder)
        return response
    except review._INVALID + (PiCopilotError,) as error:
        uncertain = getattr(error, "code", None) == UNCERTAIN["error_code"]
        if released or uncertain or (busy and in_progress(folder)):
            return dict(UNCERTAIN)
        return failure
    finally:
        if busy:
            with service._lock:
                service._busy_sessions.discard(busy)
