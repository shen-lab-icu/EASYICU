"""Classify run table names with the output guard's identifier policy."""

import re

from .guard import _ID_TOKEN, _identifier, _normalize

_ENTITY = re.compile(r"(?:^|_)(?:(?:patient|subject|(?:icu_?)?stay|hadm|person|mrn)(?:_?id)?|id)(?:_|$)")
_GLUED = re.compile(r"(?:patient|subject|stay|hadm|person|mrn|case|visit|admission|encounter|unit)_?id")
_LETTER_DIGIT = re.compile(r"(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])")


def identifier_table_name(name):
    normalized = _LETTER_DIGIT.sub("_", _normalize(name))
    return bool(
        _ID_TOKEN.search(name)
        or _GLUED.search(_normalize(name))
        or _ENTITY.search(normalized)
        or any(map(_identifier, [normalized, *normalized.split("_")]))
    )
