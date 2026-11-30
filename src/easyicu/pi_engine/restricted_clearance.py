"""Check mortality endpoint bindings using protocol and concept metadata only."""

from easyicu.outcome_availability import (
    FIXED_HORIZON_MORTALITY_ENDPOINTS,
    HOSPITAL_DEATH,
    ICU_DEATH,
    fixed_horizon_mortality_endpoint,
    stated_mortality_horizon_mentions,
    stated_mortality_setting_mentions,
)
from easyicu.research_agent.planning.analysis_types import landmark_prediction_framing

from .contracts import ToolContext, ToolResult

_STAY_SETTINGS = {"death": HOSPITAL_DEATH, ICU_DEATH: ICU_DEATH}
_MORTALITY_COLUMNS = (
    _STAY_SETTINGS.keys()
    | FIXED_HORIZON_MORTALITY_ENDPOINTS.keys()
    | {
        endpoint.followup_concept
        for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()
    }
)


def _matches_question(question: str, keys: set[str], *, multiple: bool) -> bool:
    settings = stated_mortality_setting_mentions(question)
    horizons = stated_mortality_horizon_mentions(question)
    if horizons and landmark_prediction_framing(question):
        horizons = ()  # A prediction window is relative to the landmark.
    if any(s.start < h.end and h.start < s.end for s in settings for h in horizons):
        # The fixed-horizon registry owns all-cause endpoints. It offers no
        # joint setting and horizon, and two separate endpoints cannot supply one.
        return False
    if {s.endpoint for s in settings} - {_STAY_SETTINGS.get(key) for key in keys}:
        return False
    if not horizons:
        return True
    days = [
        endpoint.horizon_days
        for key in keys
        if (endpoint := fixed_horizon_mortality_endpoint(key)) is not None
    ]
    admitted = (any(h.horizon.admits(day) for day in days) for h in horizons)
    return all(admitted) if multiple or settings else any(admitted)


def outcome_clearance(
    ctx: ToolContext, table: str, columns: set[str], outcomes: set[str]
) -> ToolResult | None:
    from .discovery_safeguards import latest_protocol

    if not outcomes and not columns.intersection(_MORTALITY_COLUMNS):
        return None
    try:
        protocol = latest_protocol(ctx, f"tables/{table}.parquet")
    except (KeyError, OSError, TypeError, ValueError):
        return ToolResult(
            status="error",
            error_code="pe_outcome_authority_unavailable",
            summary="The frozen outcome protocol could not be verified.",
        )
    if protocol is None or not protocol.question:
        return None

    declared = {
        protocol.outcome.key,
        *(ep.outcome.key for ep in protocol.endpoints or ()),
    }
    if _matches_question(
        protocol.question, declared & columns, multiple=len(declared) > 1
    ):
        return None
    return ToolResult(
        status="error",
        error_code="pe_outcome_definition_mismatch",
        summary="Use the mortality setting and follow-up horizon stated in the frozen protocol.",
    )
