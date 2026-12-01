"""Track the cumulative grouping of released dynamic prediction cells."""

import pandas as pd


class GridHistory:
    """Common refinement of every grouping released in one output.

    A grouping is recorded only when every non-empty cell of the refinement
    keeps at least ``minimum`` distinct patients, so sums and differences of
    released group counts never isolate fewer patients than the floor.
    """

    def __init__(self):
        self.labels = []
        self.groups = None
        self.observed = None

    def record(self, groups, patients, minimum):
        observed = groups.ge(0)
        keys = [groups]
        if self.groups is not None:
            observed |= self.observed
            keys = [self.groups, groups]
        sizes = patients.where(observed).groupby(keys).nunique()
        if sizes.between(1, minimum - 1).any():
            return False
        if len(keys) > 1:
            groups = pd.factorize(pd.MultiIndex.from_arrays(keys))[0]
        self.groups, self.observed = groups, observed
        return True

    def release(self, levels, patients, minimum):
        """Record the finest admissible grouping; return its index or None."""
        for i, groups in enumerate(levels):
            if groups is not None and self.record(groups, patients, minimum):
                return i
        return None
