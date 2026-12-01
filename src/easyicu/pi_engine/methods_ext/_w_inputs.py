from pathlib import PurePosixPath

from pyarrow.parquet import ParquetFile

from ..guard import _identifier, _time_val, safe_text
from ..tools_methods import _minimum, _small_cell
from ..tools_results import _open_artifact
from .m_h_survival_inputs import SurvivalMethodError, execute


def declare(key, schema, fit, summary, *, hub_key=None):
    def run(ctx, params):
        result = execute(ctx, params, schema, fit)
        return dict(result, summary=summary) if result["status"] == "ok" else result

    return dict(
        key=key,
        hub_keys=(hub_key or key,),
        params_model=schema,
        run=run,
        summary=summary,
    )


def read_table(ctx, params, columns, *, private=()):
    path = PurePosixPath(params.table_path)
    roles = [*columns, *private]
    if (
        path.parts[:1] != ("tables",)
        or path.suffix != ".parquet"
        or ".." in path.parts
        or "\\" in params.table_path
        or len(set(roles)) != len(roles)
        or any(_identifier(c) or not safe_text(c) or _time_val(c) for c in columns)
    ):
        raise ValueError("Check the table and column roles.")
    with _open_artifact(ctx.workspace, path.as_posix()) as handle:
        parquet = ParquetFile(handle)
        if any(parquet.schema_arrow.names.count(c) != 1 for c in roles):
            raise ValueError("Declare columns present in the run table.")
        return parquet.read(columns=roles).to_pandas(ignore_metadata=True)


def require_support(ctx, *counts, code="method_small_cell"):
    if min(counts) < _minimum(ctx):
        raise SurvivalMethodError(code, str(_small_cell()))
