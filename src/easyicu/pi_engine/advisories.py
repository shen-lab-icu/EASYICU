import json
import os
import stat
from pathlib import Path

import pyarrow.parquet as pq

from easyicu.runtime.platform_compat import SecureDirectory

from .guard import _identifier, _time_val
from .receipts import read_analysis
from .tools_data import ABSENCE_SEMANTICS_METADATA, BuildTableParams

_REGRESSION = {"logistic", "linear", "cox", "time_varying_cox"}
_AUXILIARY = {"describe", "missing_data", "ipw_missing", "multiple_testing"}
_TIME_AWARE = {"landmark", "time_varying_cox", "target_trial"}
_MISSING = {"pe_methods_missing_data", "pe_methods_ipw_missing"}
_EVENT = {"positive_only_event", "conditional_event_time"}


def _add(out, code, tool, message):
    out[code] = dict(code=code, severity="advisory", message=message)
    out[code]["suggested_tool"] = f"pe_{tool}"


def _design(out, build, seen, verb=None, cluster=None):
    outcomes = build.outcome_columns()
    if not outcomes and verb is None:
        return
    if build.landmark_hours is None and verb not in _TIME_AWARE:
        ends = [col.window.end_hours for col in build.concepts if col.window]
        if (end := max(ends, default=0)) > 0:
            _add(out, "landmark_missing", "data_build_table", "Landmark follow-up.")
            if not _time_val(end, "suggested_landmark_hours"):
                out["landmark_missing"]["suggested_landmark_hours"] = end
    keys = {c.key for c in outcomes if c.los_death == "include"}
    mortality = keys & {"death", "icu_death"} or any(
        k.startswith("mort_") for k in keys
    )
    if keys & {"los_icu", "los_hosp"} and mortality and verb != "competing_risks":
        if "pe_methods_competing_risks" not in seen:
            msg = "Consider competing risks for length of stay."
            _add(out, "los_competing_risk", "methods_competing_risks", msg)
    pop = build.population
    if pop.icu_stays == pop.index_stay == "all" and not cluster:
        _add(out, "unclustered_repeat_stays", "methods_cox", "Cluster by patient.")


def _footer(path, ctx):
    if path.parts[:1] != ("tables",) or ".." in path.parts:
        return
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    with SecureDirectory(ctx.workspace / path.parent) as folder:
        with os.fdopen(folder.open(path.name, flags), "rb") as handle:
            if stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return pq.read_metadata(handle)


def _null_counts(meta, masked):
    tags = json.loads((meta.metadata or {}).get(ABSENCE_SEMANTICS_METADATA, b"{}"))
    groups = range(meta.num_row_groups)
    for i in range(meta.num_columns):
        key = meta.schema.column(i).path
        if key in masked or _identifier(key) or tags.get(key) in _EVENT:
            continue
        stats = [meta.row_group(j).column(i).statistics for j in groups]
        if all(s is not None and s.has_null_count for s in stats):
            yield sum(s.null_count for s in stats)


def study_advisories(params, ctx, rows=0, counts=None, tags=None, *, verb=None):
    if verb is None and rows < ctx.config.min_cell:
        return {}
    out = {}
    try:
        journal = read_analysis(ctx)
        seen = {item["tool"] for item in journal.get("analyses", ())}
        seen.update(journal.get("advisory_methods", ()))
        build, cluster, path, nulls = params, None, None, ()
        primary = verb not in _AUXILIARY and verb not in {
            "time_varying_panel",
            "external_validation",
        }
        if verb:
            seen.add(f"pe_methods_{verb}")
            path = getattr(params, "table_path", None)
            model = getattr(params, "model", None)
            build = journal.get("tables", {}).get(path)
            build = BuildTableParams.model_validate(build) if build else None
            cluster = getattr(model, "patient_cluster", getattr(model, "cluster", None))
            if primary and "pe_methods_describe" not in seen:
                _add(out, "table_one_missing", "methods_describe", "Describe cohort.")
            if verb in _REGRESSION and model is not None and len(model.covariates) == 1:
                if not getattr(model, "strata", ()):
                    msg = "Consider adjustment for prespecified confounders."
                    _add(out, "unadjusted_regression", f"methods_{verb}", msg)
        if build and primary:
            _design(out, build, seen, verb, cluster)
        masked = (
            {
                col.key
                for col in build.outcome_columns()
                if col.los_death == "survivors_only"
            }
            if build
            else set()
        )
        if counts is not None:
            nulls = (
                rows - n
                for k, n in counts.items()
                if k not in masked and tags.get(k) not in _EVENT
            )
        elif (
            primary
            and path
            and not seen & _MISSING
            and (meta := _footer(Path(path), ctx))
        ):
            rows, nulls = meta.num_rows, _null_counts(meta, masked)
        assess = primary and not seen & _MISSING and rows >= ctx.config.min_cell
        if assess and any(n * 10 > rows for n in nulls):
            _add(out, "high_missingness", "methods_missing_data", "Assess missingness.")
    except (OSError, ValueError):
        return out
    return out
