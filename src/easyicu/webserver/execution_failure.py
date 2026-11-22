"""Bound terminal pipeline errors to host progress, never exception messages."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import re
import sys

from easyicu.research_agent.providers.prompt_budget import (
    PlanningRepairPromptBudgetError,
    PromptTransportBudgetError,
)


_PHASES = {"planning": "plan", "plan": "plan", "execute": "execute", "execution": "execute",
           "step": "execute", "runner": "execute",
           "context": "context", "audit": "context", "hypothesis": "plan", "runtime": "runtime",
           "human_review": "human_review", "write": "write", "finalise": "finalise"}
_RUNNERS = {"host", "docker", "subprocess", "host_sandbox", "not_started", "unknown"}
_EXCEPTIONS = {kind: kind.__name__ for kind in (
    ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError,
    AssertionError, OSError, FileNotFoundError, PermissionError, TimeoutError,
    ImportError, ModuleNotFoundError, ZeroDivisionError, MemoryError,
)}
_EXCEPTION_CLASS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,79}$")
_MODULE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_FUNCTION_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,159}")
PIPELINE_FAILURE_OWNER = "easyicu.execution.pipeline_v1"
EXECUTION_FAILURE_CODES = frozenset({
    "research_pipeline_execution_failed", "research_pipeline_approved_run_failed",
    "research_pipeline_review_resume_failed",
})


def _is_easyicu_module(module: object) -> bool:
    return isinstance(module, str) and (module == "easyicu" or module.startswith("easyicu."))


def pipeline_exception_chain(error: BaseException) -> list[BaseException]:
    """Follow the declared lower-layer exception, bounded by depth and identity."""
    seen: set[int] = set()
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append(current)
        cause = current.__cause__
        if cause is None and isinstance(owned_cause := getattr(current, "cause", None), BaseException):
            cause = owned_cause
        if cause is None and not current.__suppress_context__:
            cause = current.__context__
        current = cause
    return chain


def safe_easyicu_exception_class(error: object) -> str | None:
    """Record a class name only when it is a top-level class defined in EasyICU."""
    if not isinstance(error, BaseException):
        return None
    cls = type(error)
    module = getattr(cls, "__module__", None)
    name = getattr(cls, "__name__", None)
    qualname = getattr(cls, "__qualname__", None)
    if not _is_easyicu_module(module) or _format_frame_location(module, 1) is None:
        return None
    if not isinstance(name, str) or not isinstance(qualname, str) or qualname != name:
        return None
    if _EXCEPTION_CLASS_RE.fullmatch(name) is None:
        return None
    defining_module = sys.modules.get(module)
    if defining_module is None or getattr(defining_module, name, None) is not cls:
        return None
    return name


def safe_qualified_exception_type(error: BaseException) -> str:
    """Name only allowlisted builtins and actual EasyICU exception classes."""
    if name := _EXCEPTIONS.get(type(error)):
        return f"builtins.{name}"
    if name := safe_easyicu_exception_class(error):
        return f"{type(error).__module__}.{name}"
    return "unclassified"


def _format_frame_location(module: object, lineno: object) -> str | None:
    if not isinstance(module, str) or len(module) > 120 or _MODULE_NAME_RE.fullmatch(module) is None:
        return None
    if type(lineno) is not int or not 0 < lineno <= 2**31 - 1:
        return None
    return f"{module}:{lineno}"


def _traceback_entries(error: BaseException):
    tb = error.__traceback__
    for _ in range(10_000):
        if tb is None:
            break
        frame = tb.tb_frame
        yield frame.f_globals.get("__name__"), tb.tb_lineno, frame
        tb = tb.tb_next


def _raised_at(error: BaseException) -> dict[str, str | None]:
    """Extract only validated ``module:lineno`` coordinates from a traceback."""
    top = easyicu = None
    for module, lineno, _ in _traceback_entries(error):
        top = _format_frame_location(module, lineno)
        if top and _is_easyicu_module(module):
            easyicu = top
    return {"top": top, "easyicu": easyicu}


def safe_traceback_frames(chain) -> list[dict[str, str | int]]:
    """Retain coordinates only for imported EasyICU source, without source text."""
    frames = deque(maxlen=16)
    for error in chain:
        for module, lineno, frame in _traceback_entries(error):
            if not (_is_easyicu_module(module) and _format_frame_location(module, lineno)):
                continue
            owner = sys.modules.get(module)
            code = frame.f_code
            if owner is None or vars(owner) is not frame.f_globals or getattr(owner, "__file__", None) != code.co_filename:
                continue
            if _FUNCTION_NAME_RE.fullmatch(code.co_name):
                frames.append({"file": Path(code.co_filename).name, "function": code.co_name, "line": lineno})
    return list(frames)


def safe_execution_step_id(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9_]{0,79}", value) else "unknown"


def _phase(value, default="unknown"):
    return _PHASES.get(value, default) if isinstance(value, str) else default


def _runner(value):
    return value if isinstance(value, str) and value in _RUNNERS else "unknown"


@dataclass(frozen=True)
class FailureLocation:
    """Only codes observed at the host operation boundary, no event prose."""

    phase: str = "unknown"
    step_id: str = "unknown"
    runner_kind: str = "unknown"

    def observe(self, event):
        if not isinstance(event, Mapping):
            return self
        phase = _phase(event.get("phase") or event.get("stage") or event.get("step"), self.phase)
        step = safe_execution_step_id(event.get("step_id"))
        if step == "unknown" and phase == self.phase:
            step = self.step_id
        if phase == "plan":
            step = "plan"
        elif event.get("status") == "complete":
            step = "unknown"
        return replace(self, phase=phase, step_id=step)


@contextmanager
def track_failure_location(*, runner_kind=None, progress_callback=None):
    """Keep the failing operation's coordinates through outer error wrappers."""
    location = FailureLocation(runner_kind=_runner(runner_kind))

    def progress(event):
        nonlocal location
        location = location.observe(event)
        if progress_callback is not None:
            progress_callback(event)

    try:
        yield progress
    except Exception as exc:
        # Review-resume wrappers expose their original exception as ``cause``.
        # Bind both so that the review owner may continue to unwrap it.
        for error in (exc, getattr(exc, "cause", None)):
            if isinstance(error, BaseException) and not isinstance(getattr(error, "easyicu_failure_location", None), FailureLocation):
                error.easyicu_failure_location = location
        raise


def call_with_failure_location(operation, *args, runner_kind=None, **kwargs):
    """Call an operation with the same bounded tracking used by direct calls."""
    with track_failure_location(runner_kind=runner_kind, progress_callback=kwargs.get("progress_callback")) as progress:
        return operation(*args, **{**kwargs, "progress_callback": progress})


def execution_failure_diagnostic(chain, *, observed_coordinates_only=False):
    """A closed fallback when no more specific typed owner diagnosed the stop.

    Missing coordinates are explicitly unknown for execution fallbacks. A
    provider timeout takes only observed coordinates, preserving its typed
    owner's classification. Classifying from exception
    prose, traceback locals, or an arbitrary diagnostic dict would turn data
    into authority and potentially disclose it.
    """
    chain = pipeline_exception_chain(chain[0])
    error = next((error for error in reversed(chain) if isinstance(getattr(error, "easyicu_failure_location", None), FailureLocation)), chain[-1])
    location = getattr(error, "easyicu_failure_location", None)
    if not isinstance(location, FailureLocation):
        location = FailureLocation()
    phase = _phase(location.phase)
    step = safe_execution_step_id(location.step_id)
    runner = _runner(location.runner_kind)
    if phase in {"context", "plan", "human_review"}:
        runner = "not_started"
    coordinates = {"step_id": step, "phase": phase, "runner_kind": runner}
    if observed_coordinates_only:
        return {key: value for key, value in coordinates.items() if value != "unknown"}
    step_raised = phase == "execute" and step != "unknown"
    raised = [item for item in reversed(chain) if item.__traceback__ is not None]
    innermost = raised[0] if raised else chain[-1]
    raised_at = _raised_at(innermost)
    if raised_at["easyicu"] is None:
        for wrapper in raised[1:]:
            if easyicu := _raised_at(wrapper)["easyicu"]:
                raised_at["easyicu"] = easyicu
                break
    return {
        "owner": PIPELINE_FAILURE_OWNER,
        "reason_code": "execution_step_raised" if step_raised else "pipeline_operation_raised",
        **coordinates,
        "exception_type": (
            PromptTransportBudgetError.__name__ if isinstance(innermost, PromptTransportBudgetError)
            else _EXCEPTIONS.get(type(error if step_raised else innermost), "UnclassifiedError")
        ),
        "exception_class": safe_easyicu_exception_class(chain[-1]) or safe_easyicu_exception_class(innermost),
        "raised_at": raised_at,
    }


def prompt_transport_budget_diagnostic(chain: list[BaseException]) -> dict:
    """Project measured sizes from the transport refusal and any repair owner."""

    error = next((item for item in chain if isinstance(item, PromptTransportBudgetError)), None)
    if error is None:
        return {}
    diagnostic = execution_failure_diagnostic(chain)
    metrics = {
        "actual_bytes": error.actual_bytes,
        "actual_tokens": error.actual_tokens,
        "limit_tokens": error.limit_tokens,
    }
    if error.message_chars is not None:
        metrics["message_chars"] = error.message_chars
    diagnostic.update(
        owner="easyicu.providers.prompt_transport_budget_v1",
        reason_code=PromptTransportBudgetError.reason_code,
        exception_type=PromptTransportBudgetError.__name__,
        exception_class=PromptTransportBudgetError.__name__,
        metrics=metrics,
    )
    if isinstance(error, PlanningRepairPromptBudgetError):
        metrics["attempt"] = error.attempt
        diagnostic.update(
            reason_code=error.reason_code, cause_code=error.cause_code,
            phase="plan", step_id="plan", runner_kind="not_started",
        )
    return diagnostic
