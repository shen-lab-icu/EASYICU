"""Check mortality endpoint bindings using protocol and concept metadata only."""

from contextvars import ContextVar

from easyicu.outcome_availability import (
    FIXED_HORIZON_MORTALITY_ENDPOINTS,
    HOSPITAL_DEATH,
    ICU_DEATH,
    OUTCOME_CONCEPT_SUPPORTED_DATABASES as _SUPPORTED,
    stated_mortality_horizon_mentions,
    stated_mortality_setting_mentions,
)
from easyicu.research_agent.planning.analysis_types import landmark_prediction_framing

from .contracts import ToolContext, ToolResult

_STAY_SETTINGS = {"death": HOSPITAL_DEATH, ICU_DEATH: ICU_DEATH}
_MORTALITY_COLUMNS = (
    _STAY_SETTINGS.keys()
    | FIXED_HORIZON_MORTALITY_ENDPOINTS.keys()
    | {key for key in _SUPPORTED if key.endswith("_assumption_based")}
    | {
        endpoint.followup_concept
        for endpoint in FIXED_HORIZON_MORTALITY_ENDPOINTS.values()
    }
)
_replay_authority = ContextVar("replay_authority", default=None)


def _matches_question(question: str, keys: set[str], primary: str) -> bool:
    settings = stated_mortality_setting_mentions(question)
    horizons = stated_mortality_horizon_mentions(question)
    if any(s.start < h.end and h.start < s.end for s in settings for h in horizons):
        # The fixed-horizon registry owns all-cause endpoints. It offers no
        # joint setting and horizon, and two separate endpoints cannot supply one.
        return False
    if not (settings or horizons):
        return not landmark_prediction_framing(question)
    places = {s.endpoint for s in settings}
    if {s.endpoint for s in settings} - {_STAY_SETTINGS.get(key) for key in keys}:
        return False
    days = {key: ep.horizon_days for key in keys if (ep := _fixed(key))}
    accepted = {k for k in keys if _STAY_SETTINGS.get(k) in places}
    for h in horizons:
        if not (eligible := {k for k, day in days.items() if h.horizon.admits(day)}):
            return False
        accepted.update(eligible)
    return primary in accepted and keys <= accepted


def _fixed(key):
    return FIXED_HORIZON_MORTALITY_ENDPOINTS.get(key.removesuffix("_assumption_based"))


def refusal(code="pe_outcome_definition_mismatch"):
    summary = "Verify the frozen protocol's outcome and timing."
    return ToolResult(status="error", error_code=code, summary=summary)


def outcome_clearance(ctx: ToolContext, params, call=None) -> ToolResult | None:
    from .discovery_safeguards import latest_protocol

    outcomes = {column.key for column in params.outcome_columns()}
    columns = outcomes | {column.key for column in params.concepts}
    requested = columns & _MORTALITY_COLUMNS
    population = params.population
    eligibility = population.criteria or population.los_min_hours
    if not (outcomes or requested or eligibility):
        return None
    if _replay_authority.get() == (ctx.workspace, params):
        return None
    try:
        path = f"tables/{params.name}.parquet"
        protocol = latest_protocol(ctx, path, call, oldest=True)
        if protocol is None and requested and latest_protocol(ctx, oldest=True):
            return refusal("pe_outcome_authority_unavailable")
    except (KeyError, OSError, TypeError, ValueError):
        return refusal("pe_outcome_authority_unavailable")
    if protocol is None:
        return None
    if trial := protocol.target_trial:
        zero = trial.time_zero.hours_after_icu_admission
        ends = [c.window.end_hours for c in population.criteria]
        if max(population.los_min_hours or 0, 0, *ends) > zero:
            return refusal("pe_criterion_window")
    if not (outcomes or requested) or not protocol.question:
        return None

    primary = protocol.outcome.key
    declared = {primary, *(ep.outcome.key for ep in protocol.endpoints or ())}
    events = declared & columns
    duration = protocol.method.arguments["model"].get("duration")
    if duration and (endpoint := _fixed(primary)):
        if duration != endpoint.followup_concept or duration not in columns:
            return refusal()
    if requested - events - {duration} or not _matches_question(protocol.question, events, primary):
        return refusal()
    return None
