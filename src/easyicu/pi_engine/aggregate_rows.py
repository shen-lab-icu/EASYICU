"""Detect ambiguous total rows in typed aggregate results before recording."""

import re
from collections import Counter
from decimal import Decimal, InvalidOperation

from .contracts import ResultTable
from .guard import _DENOMINATORS, _is_count, _normalize

_LABEL_COLUMNS = (
    "estimate_type group_type partition_status record_role record_type result_role "
    "role row_role row_type status summary_type variable_class"
).split()
_TOTAL_LABELS = {"all", "all_groups", "grand_total", "overall", "total"}
_GROUP_COLUMNS = {"group", "group_label", "label"}
_ROLE_LABELS = _TOTAL_LABELS | {"exposure_level", "level"}
_COUNT_AFFIX = re.compile(r"^((number|no|count|n)_of_|total_|n_)+|(_(count|n|total))+$")
_DENOMINATOR_ALIASES = _DENOMINATORS - {"stays", "patients"}


def _is_whole_count(value: object) -> bool:
    if isinstance(value, str) and len(value) <= 64 and "_" not in value:
        try:
            number = Decimal(value)
            return 0 <= number <= 2**63 - 1 and number == number.to_integral_value()
        except InvalidOperation:
            return False
    return (type(value) is int and value >= 0) or (
        type(value) is float and value >= 0 and value.is_integer()
    )


def has_unlabelled_total(table: ResultTable) -> bool:
    if not 3 <= len(table.rows) <= 60:
        return False
    names = [_normalize(column) for column in table.columns]
    occurrences = Counter(names)
    candidates: Counter[int] = Counter()
    evidence: set[tuple[str, tuple[int, ...]]] = set()
    for index, name in enumerate(names):
        measure = _COUNT_AFFIX.sub("", name)
        if measure == "event" or measure.endswith("_event"):
            measure += "s"
        is_count = _is_count(name) or _is_count(measure) or measure == "deaths"
        if occurrences[name] != 1 or not is_count:
            continue
        values = [row[index] if index < len(row) else None for row in table.rows]
        if not all(map(_is_whole_count, values)):
            continue
        counts = tuple(
            int(Decimal(v)) if isinstance(v, str) else int(v) for v in values
        )
        if name in _DENOMINATOR_ALIASES or measure in _DENOMINATOR_ALIASES:
            measure = "n"
        key = (measure, counts)
        if key in evidence:
            continue
        evidence.add(key)
        if sum(value > 0 for value in counts) >= 3:
            total = sum(counts)
            candidates.update(i for i, value in enumerate(counts) if 2 * value == total)

    labels = {
        i: _ROLE_LABELS if name in _LABEL_COLUMNS else _TOTAL_LABELS
        for i, name in enumerate(names)
        if i == 0 or name in _LABEL_COLUMNS or name in _GROUP_COLUMNS
    }
    for position, agreements in candidates.items():
        row = table.rows[position]
        if agreements >= 2 and not any(
            isinstance(row[i], str) and _normalize(row[i]) in allowed
            for i, allowed in labels.items()
            if i < len(row)
        ):
            return True
    return False
