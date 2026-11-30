"""Grouped Kaplan–Meier at declared horizons with an omnibus log-rank test."""

import numpy as np
from lifelines.statistics import multivariate_logrank_test

from .. import tools_methods as km
from ..tools_w6_common import TableParams
from ._w_inputs import declare, read_table
from .m_h_survival_inputs import numeric


def _fit(ctx, params):
    s = params.model
    rows = read_table(ctx, params, [s.duration, s.event, s.group_by])
    time = numeric(rows[s.duration])
    event = numeric(rows[s.event], allow_boolean=True)
    if not np.isfinite(time).all() or time.lt(0).any() or not event.isin([0, 1]).all():
        raise ValueError("Require nonnegative times and binary events.")
    groups = km._group_labels(rows[s.group_by], s.group_levels)
    counts = km._group_rows(groups, ctx, event)
    if groups.isna().any() or len(counts) != len(s.group_levels):
        raise ValueError("Require complete rows in every declared group.")
    estimates = []
    times, method = s.evaluation_times, "kaplan_meier"
    for group, *_ in counts:
        m = groups.eq(group)
        cells, _ = km._km_estimates(group, times, time[m], event[m], ctx, method)
        estimates.extend(c.model_dump() for c in cells)
    result = dict(estimates=estimates, tables=[km._group_table(counts).model_dump()])
    if all(isinstance(events, int) for _, _, events in counts):
        test = multivariate_logrank_test(time, groups, event)
        result["logrank"] = dict(
            supported=True,
            statistic=float(test.test_statistic),
            p_value=float(test.p_value),
        )
    else:
        result["logrank"] = dict(supported=False, unsupported_reason="small_cell")
    return result


METHODS = [
    declare("km_logrank", TableParams[km.KMSpec], _fit, "Group KM and log-rank.")
]
