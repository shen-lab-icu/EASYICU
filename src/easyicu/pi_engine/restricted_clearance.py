"""Check mortality endpoint bindings using protocol and concept metadata only."""

import re
import unicodedata
from collections.abc import Mapping
from contextvars import ContextVar

from easyicu.outcome_availability import (
    FIXED_HORIZON_MORTALITY_ENDPOINTS,
    HOSPITAL_DEATH,
    ICU_DEATH,
    OUTCOME_CONCEPT_SUPPORTED_DATABASES as _SUPPORTED,
    stated_mean_survival_mentions,
    stated_mortality_horizon_mentions,
    stated_mortality_setting_mentions,
)
from easyicu.research_agent.planning import analysis_types as _at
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
_TERMS = set(_at.get_analysis_type("survival").trigger_terms) - {"follow-up"}
_TERMS |= {"hazards", "censored", "weibull", "accelerated failure time", "存活"}
_ROLES = set("HR RMST survival pe_methods_cox pe_methods_km pe_methods_rmst".split())
_COMMA, _DASH = re.compile(r"[,，]"), re.compile("[\u2010-\u2015\u2212]")
_FOLLOWUP = {"death", "death_time", "followup_time", "followup_stay"}  # panel
_CLAUSE = re.compile(r"[^.!?;。！？；]+")
_replay_authority = ContextVar("replay_authority", default=None)


def _matches_question(question: str, keys: set[str], primary: str) -> bool:
    settings = stated_mortality_setting_mentions(question)
    horizons = stated_mortality_horizon_mentions(question)
    if any(s.start < h.end and h.start < s.end for s in settings for h in horizons):
        # The fixed-horizon registry owns all-cause endpoints. It offers no
        # joint setting and horizon, and two separate endpoints cannot supply one.
        return False
    for c in _CLAUSE.finditer(question):
        # Landmark-relative: a prediction verb before the horizon's comma span ends.
        framed = landmark_prediction_framing(c.group())
        for h in (h for h in horizons if framed and c.start() <= h.start < c.end()):
            end = (_COMMA.search(question, h.end, c.end()) or c).end()
            if _at._PREDICTION_REQUEST.search(question[c.start() : end]):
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


def _survival(spec, duration) -> bool:
    """A time-to-event estimand by frozen method, endpoint role or question."""
    eps = spec.endpoints or ()
    roles = {spec.method.tool, *(e.kind for e in eps), *(e.measure for e in eps)}
    text = _at.mask_survival_eligibility_phrases(_DASH.sub("-", spec.question))
    found = stated_mean_survival_mentions(text) or roles & _ROLES or duration
    return bool(found or any(_at._keyword_present(text.lower(), t) for t in _TERMS))


def _fixed(key):
    return FIXED_HORIZON_MORTALITY_ENDPOINTS.get(key.removesuffix("_assumption_based"))


def refusal(code="pe_outcome_definition_mismatch"):
    summary = "Verify the frozen protocol's outcome and timing."
    return ToolResult(status="error", error_code=code, summary=summary)


def _frozen(ctx):
    from .discovery_safeguards import _BINDINGS, _events, _registered_spec

    receipts = _events(ctx, _BINDINGS)
    rows = [row for row in receipts if row["event"] == "freeze"]
    return [_registered_spec(ctx, row["idea_id"], receipts)[0] for row in rows]


def _clearance(ctx, path, outcomes, columns, population=None) -> ToolResult | None:
    from .discovery_safeguards import latest_protocol

    requested = columns & _MORTALITY_COLUMNS
    criteria = population.criteria if population else []
    stay = population.los_min_hours if population else None
    if not (outcomes or requested or criteria or stay):
        return None
    try:
        # Only the table's own first freeze, stated or alone, authorizes mortality.
        protocol = latest_protocol(ctx, path, oldest=True)
        others = (
            [] if protocol and (protocol.question or not requested) else _frozen(ctx)
        )
    except (KeyError, OSError, TypeError, ValueError):
        return refusal("pe_outcome_authority_unavailable")
    if requested and others and (protocol is None or any(s.question for s in others)):
        return refusal("pe_outcome_authority_unavailable")
    trials = [s.target_trial for s in ([protocol] if protocol else others)]
    zeros = [t.time_zero.hours_after_icu_admission for t in trials if t]
    ends = [c.window.end_hours for c in criteria]
    if zeros and max(stay or 0, 0, *ends) > min(zeros):
        return refusal("pe_criterion_window")
    if protocol is None or not protocol.question or not (outcomes or requested):
        return None

    primary = protocol.outcome.key
    declared = {primary, *(ep.outcome.key for ep in protocol.endpoints or ())}
    events = declared & columns
    duration = protocol.method.arguments["model"].get("duration")
    q = protocol.question
    pairs = {k: ep.followup_concept for k in events if (ep := _fixed(k))}
    pairs = pairs if _survival(protocol, duration) else {}
    if not set(pairs.values()) <= columns or pairs.get(primary, duration) != duration:
        return refusal()
    if requested - events - {duration, *pairs.values()} or not _matches_question(
        q, events | {primary}, primary
    ):
        return refusal()
    return None


def outcome_clearance(ctx: ToolContext, params) -> ToolResult | None:
    if _replay_authority.get() == (ctx.workspace, params):
        return None
    outcomes = {column.key for column in params.outcome_columns()}
    columns = outcomes | {column.key for column in params.concepts}
    path = f"tables/{params.name}.parquet"
    return _clearance(ctx, path, outcomes, columns, params.population)


def _strings(node) -> set[str]:
    """Every string value at any depth (keys excluded), normalised like a column."""
    if isinstance(node, str):
        return {unicodedata.normalize("NFKC", node).strip().casefold()}
    if isinstance(node, Mapping):
        node = list(node.values())
    nested = isinstance(node, list | tuple)
    return set().union(*map(_strings, node)) if nested else set()


def column_clearance(ctx: ToolContext, path: str, columns) -> ToolResult | None:
    """The one owner-level check for any tool that reads named table columns."""
    used = _strings(list(columns)) & _MORTALITY_COLUMNS
    return _clearance(ctx, path, used, used) if used else None


def method_clearance(ctx: ToolContext, args: Mapping) -> ToolResult | None:
    """Clear a method's mortality columns against each read table's freeze."""
    from .discovery_safeguards import _BINDINGS, _events, _registered_spec

    model, path = args.get("model"), args.get("table_path")
    try:
        if (idea := args.get("idea_id")) is not None:
            _registered_spec(ctx, idea, _events(ctx, _BINDINGS))
        if not isinstance(model, Mapping) or not isinstance(path, str):
            return None
        tables, other = {}, model.get("followup_path")
        for key, value in model.items():
            side = key in _FOLLOWUP and isinstance(other, str)
            tables.setdefault(other if side else path, []).append(value)
        for table, values in tables.items():
            if (denied := column_clearance(ctx, table, values)) is not None:
                return denied
    except (KeyError, OSError, RecursionError, TypeError, ValueError):
        return refusal("pe_outcome_authority_unavailable")
    return None
