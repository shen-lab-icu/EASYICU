_BOUNDS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
           "minItems", "maxItems", "minProperties", "maxProperties"}  # fmt: skip


def metadata_text(value):
    if isinstance(value, dict):  # numeric JSON-schema bounds are structure, not data
        number = (int, float)
        value = [*value, *(v for k, v in value.items() if not (k in _BOUNDS and isinstance(v, number) and not isinstance(v, bool)))]
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from metadata_text(item)
    else:  # every leaf (str, number, bool, None) is checked
        yield value
