"""Resolve opaque survival table keys from the native build journal."""

from easyicu.research_agent.canonical_json import canonical_sha256

from ..receipts import read_analysis
from ..table_names import identifier_table_name
from ..tools_data import BuildTableParams


def build_table_key(build):
    alphabet = str.maketrans("0123456789abcdef", "ghijklmnopqrstuv")
    digest = canonical_sha256(build).translate(alphabet)
    return f"build-{digest[:32]}-{digest[32:]}"


def resolve_build_table(ctx, key):
    try:
        [(path, build)] = [
            (path, build)
            for path, build in read_analysis(ctx)["tables"].items()
            if build_table_key(build) == key
        ]
        name = BuildTableParams.model_validate(build).name
        if identifier_table_name(name):
            return ""
        return path if path == f"tables/{name}.parquet" else ""
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return ""
