_LIMITS = "minimum maximum exclusiveMinimum exclusiveMaximum multipleOf minLength"
_BOUNDS = {*_LIMITS.split(), "maxLength", "minItems", "maxItems", "maxProperties"}
_KIDS = {"properties": 2, "$defs": 2, "items": 1, "anyOf": 1}  # value kinds


def _bound(key, value):  # numeric JSON-schema bounds are structure, not data
    return key in _BOUNDS and type(value) in (int, float)


def metadata_text(value, node=2):  # 0 data, 1 JSON-schema node, 2 names -> nodes
    if isinstance(value, dict):
        yield from value
        for k, v in value.items():
            if not (node == 1 and _bound(k, v)):  # only on schema nodes
                yield from metadata_text(v, node == 1 and _KIDS.get(k, 0) or node == 2)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from metadata_text(item, node)
    else:  # every leaf (str, number, bool, None) is checked
        yield value
