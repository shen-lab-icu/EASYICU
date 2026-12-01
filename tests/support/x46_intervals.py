"""Solve the published bounds for synthetic count equations and aliases."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def hidden_intervals(evidence, relations, targets, *, floor=10):
    bounds, columns = [], {}
    for section in ("cohort_flow", "estimates", "subgroups"):
        for i, row in enumerate(evidence[section]):
            for key in ("n", "events", "excluded"):
                displayed, name = row.get(key), f"{section}.{i}.{key}"
                if displayed is None:
                    continue
                columns[name] = len(bounds)
                if type(displayed) is int:
                    bounds.append((max(floor, displayed - 5), displayed + 4))
                else:
                    a = int(targets.get(name) == "positive")
                    b = (
                        floor - 1
                        if displayed == f"<{floor}" or targets.get(name) == "literal"
                        else 10**6
                    )
                    bounds.append((a, b))
    active = [row for row in relations if set(row) <= columns.keys()]
    a = np.zeros((len(active), len(columns)))
    for i, (parent, *children) in enumerate(active):
        a[i, columns[parent]] = 1
        for name in children:
            a[i, columns[name]] = -1
    model = (
        dict(
            bounds=Bounds(*zip(*bounds)),
            integrality=np.ones(len(columns)),
            constraints=LinearConstraint(a, 0, 0),
        )
        if columns
        else {}
    )
    result = {}
    for target in targets.keys() & columns.keys():
        j = columns[target]
        objective = np.zeros(len(columns))
        objective[j] = 1
        ends = [milp(sign * objective, **model) for sign in (1, -1)]
        assert all(end.success for end in ends), "published bounds are inconsistent"
        result[target] = tuple(round(end.x[j]) for end in ends)
    return result
