from hashlib import sha3_256

import numpy as np


def disclosure_masks(rows, partitions, spec, ctx, supported):
    """Reuse the mask for aliases, withholding distinct margins if the intersection is suppressed."""
    order = np.argsort(rows[spec.unit_id_column].map(repr).to_numpy())
    empty = bytes((len(rows) + 7) // 8)
    allowed, restricted = {}, False
    for name, masks in partitions.items():
        keys = [
            np.packbits(np.asarray(mask)[order], bitorder="little").tobytes()
            for mask in masks
        ]
        populated = frozenset(keys) - {empty}
        if populated not in allowed:
            sizes = {
                key: int(mask.sum())
                for key, mask in zip(keys, masks)
                if not restricted
                and key != empty
                and supported(rows.loc[mask], spec, ctx)
            }
            if sizes and len(populated) - len(sizes) == 1:
                del sizes[min(sizes, key=lambda k: (sizes[k], sha3_256(k).digest(), k))]
            allowed[populated] = sizes
        shown = allowed[populated]
        restricted |= name == "intersection" and len(shown) < len(populated)
        yield name, [key in shown for key in keys]
