"""Check time_zero and the primary exposure's window against
time_anchor:operational_definition and time_anchor:observation_window.
The check applies to exposure results and explicitly supplied anchor views.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING

from easyicu.research_agent.research_context.temporal_semantics import (
    normalise_time_anchor,
)

from .contracts import ResultsDocument
from .validators import _Finding, _finding

if TYPE_CHECKING:
    from .validators_w2 import _TimingCheckParams

_PREFIX = "time_anchor:"


def normalize_anchor(value: str) -> str:
    return normalise_time_anchor(value.replace("-", " ").replace("_", " "))


def time_anchor_findings(
    document: ResultsDocument, params: "_TimingCheckParams"
) -> Iterator[_Finding]:
    exposures = [item for item in document.definitions if item.role == "exposure"]
    if not exposures and not any(key.startswith(_PREFIX) for key in params.windows):
        return
    origin = normalize_anchor(params.time_zero)
    if not origin:
        yield _finding(
            "evidence_unavailable",
            "The declared study time origin is unavailable.",
            "Supply the declared study time origin.",
            "timing.time_zero",
        )
    primary = None
    if len(exposures) == 1:
        exposure = exposures[0]
        variant = exposure.variant or ""
        key = variant if variant in params.windows else exposure.key
        if not key.startswith(_PREFIX):
            primary = params.windows.get(key)
    operational = params.windows.get(_PREFIX + "operational_definition")
    observation = params.windows.get(_PREFIX + "observation_window")
    for view, window in (
        ("primary exposure", primary),
        ("operational definition", operational),
        ("observation window", observation),
    ):
        anchor = normalize_anchor(window.origin) if window is not None else ""
        if not anchor:
            code, message = "evidence_unavailable", f"The {view} anchor is unavailable."
        elif window.end_hours < window.start_hours:
            code, message = "invalid_time_window", f"The {view} window runs backwards."
        elif origin and anchor != origin:
            code = "time_anchor_mismatch"
            message = f"The {view} anchor differs from the declared study time origin."
        else:
            continue
        hint = "Supply an ordered window anchored to the declared study time origin."
        location = "timing.windows." + view.replace(" ", "_")
        yield _finding(code, message, hint, location)
