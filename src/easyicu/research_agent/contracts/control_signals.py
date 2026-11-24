"""Signals shared by request callers and their recovery handlers."""

from os import getenv


def scientific_stage_concurrency() -> int:
    """Return the host scheduling limit for independent scientific work."""
    return max(1, int(getenv("EASYICU_SCIENTIFIC_STAGE_CONCURRENCY", "3")))


class ProgressControlSignal(RuntimeError):
    """A control decision, never an advisory observer or schema failure."""


class WriterEmptyOutput(RuntimeError):
    """The provider returned no usable text for the requested section."""

    writer_provider_outcome = "empty_output"


RETRYABLE_WRITER_OUTCOMES = frozenset(
    {"timeout", "connection", "server_error", "rate_limit", "error", "empty_output"}
)
