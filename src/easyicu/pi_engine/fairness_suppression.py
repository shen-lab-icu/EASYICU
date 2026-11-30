import numpy as np


def disclosure_masks(rows, partitions, spec, ctx, supported):
    """Reuse the mask for aliases, withholding distinct margins if the intersection is suppressed."""
    empty = bytes((len(rows) + 7) // 8)
    allowed, restricted = {}, False
    for name, masks in partitions.items():
        keys = [np.packbits(mask).tobytes() for mask in masks]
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
                smallest = min(sizes.values())
                sizes = {key: size for key, size in sizes.items() if size > smallest}
            if len(sizes) < 2 and len(sizes) < len(populated):
                sizes.clear()
            allowed[populated] = sizes
        shown = allowed[populated]
        suppressed = len(populated) - len(shown)
        restricted |= name == "intersection" and suppressed > 0
        yield name, [key in shown for key in keys], suppressed
