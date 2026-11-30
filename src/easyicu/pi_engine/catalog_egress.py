def metadata_text(value):
    if isinstance(value, dict):
        value = [*value, *value.values()]
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from metadata_text(item)
    else:  # every leaf (str, number, bool, None) is checked
        yield value
