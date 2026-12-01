"""Durable phase and binding for an interactive Pi review."""

from easyicu.pi_engine import review_checkpoint as review
from easyicu.pi_engine.receipts import RECEIPT_FILE, _checkpoint_json
from easyicu.pi_engine.workspace import run_directories

from .contracts import PiCopilotError

_STARTED = "review_resume_started"
UNCERTAIN = {
    "error_code": "pi_review_resume_uncertain",
    "required_action": "verify_prior_effects",
    "message": "Verify whether the previous operation completed before starting a new run.",
}


def in_progress(folder):
    try:
        (folder / _STARTED).lstat()
    except FileNotFoundError:
        return False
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


def interrupted_review(service, run_id, project_id):
    """Surface a dispatch whose outcome could not be committed before restart."""
    try:
        (run,) = run_directories(service.workspace_root, project_id, run_id)
        folder = run.parent / ".private" / run.name
        if not in_progress(folder):
            return None
        receipt = _checkpoint_json(run, RECEIPT_FILE)
        if receipt["run_id"] != run_id or receipt["status"] not in {"paused", "running"}:
            return None
        record = service._scoped_record(receipt["review_session"], project_id=project_id)
        if record.last_message_job_id == run_id:
            return dict(UNCERTAIN)
    except review._INVALID + (PiCopilotError,):
        return None
