def metadata_text(value):
    if isinstance(value, dict):
        value = [*value, *value.values()]
    if isinstance(value, list):
        for item in value:
            yield from metadata_text(item)
    elif isinstance(value, str):
        yield value
