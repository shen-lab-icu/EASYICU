_LIMITS = "minimum maximum exclusiveMinimum exclusiveMaximum multipleOf minLength"
_BOUNDS = {*_LIMITS.split(), "maxLength", "minItems", "maxItems", "maxProperties"}


def _bound(key, value):  # numeric JSON-schema bounds are structure, not data
    return key in _BOUNDS and type(value) in (int, float)


def metadata_text(value):
    if isinstance(value, dict):
        value = [*value, *(v for k, v in value.items() if not _bound(k, v))]
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from metadata_text(item)
    else:  # every leaf (str, number, bool, None) is checked
        yield value
