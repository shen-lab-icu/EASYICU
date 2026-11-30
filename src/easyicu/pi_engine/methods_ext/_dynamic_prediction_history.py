"""Track the cumulative grouping of released dynamic prediction cells."""

import pandas as pd


class GridHistory:
    def __init__(self):
        self.labels = []
        self.groups = None
        self.observed = None

    def record(self, groups, patients, minimum=None):
        observed = groups.ge(0)
        if self.groups is not None:
            observed |= self.observed
            keys = [self.groups, groups]
            if minimum is not None:
                sizes = patients.where(observed).groupby(keys).nunique()
                if sizes.between(1, minimum - 1).any():
                    return False
            groups = pd.factorize(pd.MultiIndex.from_arrays(keys))[0]
        self.groups, self.observed = groups, observed
        return True
