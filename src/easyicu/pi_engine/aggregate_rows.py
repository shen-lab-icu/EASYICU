"""Detect ambiguous total rows in typed aggregate results before recording."""

from collections import Counter

from .contracts import ResultTable
from .guard import _is_count, _normalize

_LABEL_COLUMNS = (
    "estimate_type group_type partition_status record_role record_type result_role "
    "role row_role row_type status summary_type variable_class"
).split()
_TOTAL_LABELS = {"all", "all_groups", "grand_total", "overall", "total"}


def _is_whole_count(value: object) -> bool:
    return (type(value) is int and value >= 0) or (
        type(value) is float and value >= 0 and value.is_integer()
    )


def has_unlabelled_total(table: ResultTable) -> bool:
    if not 3 <= len(table.rows) <= 60:
        return False
    names = [_normalize(column) for column in table.columns]
    occurrences = Counter(names)
    candidates: Counter[int] = Counter()
    for index, name in enumerate(names):
        if occurrences[name] != 1 or not _is_count(name):
            continue
        values = [row[index] if index < len(row) else None for row in table.rows]
        if not all(map(_is_whole_count, values)):
            continue
        counts = [int(value) for value in values]
        if sum(value > 0 for value in counts) >= 3:
            total = sum(counts)
            candidates.update(i for i, value in enumerate(counts) if 2 * value == total)

    labels = {0} | {i for i, name in enumerate(names) if name in _LABEL_COLUMNS}
    for position, agreements in candidates.items():
        row = table.rows[position]
        if agreements >= 2 and not any(
            isinstance(row[i], str) and _normalize(row[i]) in _TOTAL_LABELS
            for i in labels
            if i < len(row)
        ):
            return True
    return False
