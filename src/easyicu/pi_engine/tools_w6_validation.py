"""Expose frozen-model external validation using the existing typed-cohort intake."""

import json
from pathlib import PurePosixPath

from easyicu.research_agent.contracts.prediction_validation import ExternalValidationSpec, external_cohort_input
from easyicu.research_agent.intake import typed_cohort_source
from easyicu.research_agent.methods.prediction_validation import run_external_validation

from .tools_w6_common import Column, Spec, TableParams, invalid, read, require, rounded, tool


class External(Spec):
    validation: ExternalValidationSpec
    model_json: Column
    binding_manifest: str


def _path(relative, directory, suffix):
    path = PurePosixPath(relative)
    return path.parts[:1] == (directory,) and ".." not in path.parts and path.suffix == suffix


def _external(params, ctx):
    from .tools_results import _open_artifact
    s = params.model
    if not _path(s.binding_manifest, "receipts", ".json"):
        return invalid("model.binding_manifest", "select a typed input manifest under receipts")
    model = read(params, ctx, [s.model_json])
    if len(model) != 1 or not isinstance(model[s.model_json].iat[0], str):
        return invalid("model.model_json", "select the JSON column of a single frozen model")
    with _open_artifact(ctx.workspace, s.binding_manifest) as handle:
        manifest = json.load(handle)
    step_id, bindings = manifest.get("step_id"), manifest.get("inputs", {})
    keys = {external_cohort_input(db) for db in s.validation.validation_databases}
    if not step_id or set(bindings) != keys or any(
        not _path(bindings[key].get("relative_path", ""), "tables", ".parquet") for key in keys
    ):
        return invalid("model.binding_manifest", "bind exactly the reviewed external validation tables")

    def sources(frozen):
        return tuple(typed_cohort_source.validation_source_from_binding(
            database=db, model=frozen, input_key=external_cohort_input(db), run_dir=ctx.workspace,
            resolved_inputs=manifest, step_id=step_id,
        ) for db in s.validation.validation_databases)

    result = run_external_validation(model_bytes=model[s.model_json].iat[0].encode(), spec=s.validation, sources=sources)
    cohorts = {}
    for i, row in enumerate(result["databases"], 1):
        estimates = row["transport"]
        require(ctx, estimates["event_n"], estimates["n"] - estimates["event_n"])
        transport = {key: value for key, value in estimates.items() if key != "clipped_probability_n"}
        transport.update(rounded(ctx, n=estimates["n"], event_n=estimates["event_n"]))
        recalibration = row["recalibration"]
        cohorts[f"cohort_{i}"] = {
            "database": row["database"], "transport": transport, "changed_estimand": row["changed_estimand"],
            "recalibration": {k: v for k, v in recalibration.items() if k != "metrics"} if recalibration else None,
        }
    return "Evaluated frozen model transport in the declared validation cohorts.", {
        "cohorts": cohorts, "claim_ceiling": result["claim_ceiling"],
    }


TOOLS = (tool("external_validation", "Evaluate a frozen model with reviewed external cohort bindings.",
              TableParams[External], _external),)
