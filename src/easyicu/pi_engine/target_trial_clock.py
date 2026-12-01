"""Aggregate consistency of admission-clock target-trial inputs."""

from easyicu.outcome_availability import fixed_horizon_mortality_endpoint
from easyicu.utils.death_time_semantics import DEATH_STATUS, DEATH_TIME_COMPANION


def endpoint_clock_consistency(table, entry_hours):
    if table.empty or not {DEATH_STATUS, DEATH_TIME_COMPANION} <= set(table.columns):
        return {}
    clock = table[DEATH_TIME_COMPANION]
    all_cause = table[DEATH_STATUS].eq(1).fillna(False)
    aligned = all_cause.eq(clock.notna()).all() and not clock.le(entry_hours).any()
    verdicts = {}
    for key in table.columns:
        endpoint = fixed_horizon_mortality_endpoint(key)
        if endpoint is None or endpoint.followup_concept not in table:
            continue
        status = table[key].dropna()
        by_horizon = clock.loc[status.index].le(endpoint.horizon_days * 24)
        verdicts[key] = bool(aligned and status.eq(by_horizon).all())
    return verdicts
