"""Export and replay native guarded analyses using the analysis-call receipts."""

import hashlib
import io
import json
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout, suppress
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from easyicu.api.concepts import registered_definition_versions
from easyicu.concept.definition_identity import resolve_definition_id
from easyicu.research_agent.canonical_json import canonical_json_bytes as encode
from easyicu.research_agent.canonical_json import canonical_sha256 as digest
from easyicu.research_agent import concept_dict_audit
from easyicu.research_agent.canonical_json import sha256_bytes, sha256_file

from . import contracts, guard, receipts
from . import tools_data as data
from . import tools_results as delivery
from .builder_definitions import render_cohort, render_definitions
from .discovery_safeguards import _db, latest_protocol
from .registry import all_tools
from .replication_artifacts import replication_artifacts

ARCHIVE = "results/reproducible_project.zip"
PROJECT_EXPORT = ContextVar("reproducible_project_export", default=False)
_BUILD = "pe_data_build_table"
_FREEZE = "pe_spec_freeze"
_RUNNER = "from easyicu.pi_engine.reproducible_project import main\nraise SystemExit(main())\n"
_CONFIG = 'path = "local-parquet-directory"\nformat = "parquet"\n'
_SCHEMA = "easyicu.reproducible_project/1"
_STACK = "easyicu numpy pandas scipy statsmodels scikit-learn pyarrow duckdb patsy pydantic lifelines matplotlib".split()
_FORBIDDEN_PATH = re.compile(r"baseline_s2432|build_ref|eval_design_s2432")
_DATA_DEPENDENT = ("absence_assessment", "criterion_combinations", "availability")
_PROTOCOL_FIELDS = {"idea_id", "spec_hash", *contracts.ENDPOINT_LABELS}
_VERSIONS = "definition_version_unavailable"
_FROZEN = "project_frozen_protocol"


class Refusal(ValueError):
    """A disclosure-safe project outcome."""


def _versions(build, database):
    columns = (*build.concepts, *build.outcome_columns())
    keys = {column.key for column in (*columns, *build.population.criteria)}
    versions = {
        f"{key}@{pin}"
        for column in columns
        for key, pin in (column.definition_versions or {}).items()
        if pin in registered_definition_versions(key, database)
    }
    aliases = data.COMPOSITE_CONCEPT_OUTPUT_SOURCES | data.CONCEPT_OUTPUT_LOAD_SOURCES
    seen = set()
    while keys:
        key = keys.pop()
        seen.add(key)
        alias = aliases.get(key, key)
        keys.add(alias)
        if definition := data.registered_definition(key):
            keys.update((*definition.sub_concepts, *definition.depends_on))
        keys -= seen
        if definition or alias == key:
            versions.add(resolve_definition_id(key))
    return sorted(versions)


def _estimate(row, minimum):
    counts = {key: None for key in ("n", "events") if type(row.get(key)) is not int}
    return contracts.Estimate.model_validate(
        row | counts, context={"min_cell": minimum}
    )


def _payload(ctx, recipe, outputs):
    estimates = []
    for i, j in recipe["estimates"]:
        row = outputs[i]["estimates"][j]
        mid = f"fit{i}"
        estimate_id = mid + "_" + row["id"].split("_", 1)[1]
        estimates.append(row | dict(model_id=mid, id=estimate_id))
    result = {
        "cohort_flow": [row.model_dump() for row in delivery._builder_flow(ctx)],
        "estimates": estimates,
        "tables": [outputs[i]["tables"][j] for i, j in recipe["tables"]],
    }
    guarded, decision = guard.guard_output({"status": "ok", "data": result}, ctx)
    if decision == "blocked":
        raise Refusal("project_privacy_blocked")
    return guarded["data"]


def _recipe(ctx, document, journal, database):
    builds = journal["builder_definitions"]
    paths = [build["path"] for build in builds]
    calls, outputs, disclosures = [], [], []
    seen = {}
    for row in journal["analyses"]:
        tool, args = row["tool"], row.get("arguments")
        if tool == "pe_sandbox_run_python":
            raise Refusal("project_sandbox_code")
        if _db(row["database"]) != database:
            raise Refusal("project_cross_database")
        if any(row.get(field) is not None for field in _PROTOCOL_FIELDS):
            raise Refusal(_FROZEN)
        cutoff = row["builder_definition_count"]
        if type(cutoff) is not int or not 0 < cutoff <= len(paths):
            raise ValueError
        path = args["table_path"]
        i = max(i for i in range(cutoff) if paths[i] == path)
        if seen.get(path, -1) > i:
            raise ValueError
        if seen.get(path) != i:
            calls.append([_BUILD, row["table"]])
            disclosures.append(builds[i])
            outputs.append({})
            seen[path] = i
        calls.append([tool, args])
        outputs.append(row)
    if any(path in seen and seen[path] < i for i, path in enumerate(paths)):
        raise ValueError
    recipe = {"calls": calls}
    for field in ("estimates", "tables"):
        records = {}
        for i, call in enumerate(outputs):
            for j, row in enumerate(call.get(field, ())):
                normalized = (
                    _estimate(row, ctx.config.min_cell).model_dump()
                    if field == "estimates"
                    else row
                )
                records.setdefault(digest(normalized), []).append((i, j))
        recipe[field] = []
        for target in getattr(document, field):
            matches = records.get(digest(target.model_dump()), [])
            if len(matches) != 1 or matches[0] in recipe[field]:
                raise Refusal("project_unattributed_numbers")
            recipe[field].extend(matches)
    return recipe, outputs, disclosures


def _preflight(recipe, config, database):
    tools = {spec.name: spec for spec in all_tools(config)}
    tables, versions = set(), []
    methods = set()
    if set(recipe) != {"calls", "estimates", "tables"}:
        raise ValueError
    for i, (tool, args) in enumerate(recipe["calls"]):
        if tool == _FREEZE or _PROTOCOL_FIELDS & args.keys():
            raise Refusal(_FROZEN)
        spec = tools[tool]
        if tool == _BUILD:
            try:
                versions.append(_versions(spec.params.model_validate(args), database))
            except (KeyError, ValueError) as exc:
                raise Refusal(_VERSIONS) from exc
            tables.add(f"tables/{args['name']}.parquet")
        else:
            if spec.group != "methods" or args["table_path"] not in tables:
                raise ValueError
            spec.params.model_validate(args)
            methods.add(i)
    if not methods:
        raise ValueError
    for field in ("estimates", "tables"):
        pairs = list(map(tuple, recipe[field]))
        if len(set(pairs)) != len(pairs):
            raise ValueError
        for i, j in pairs:
            if type(i) is not int or i not in methods or type(j) is not int or j < 0:
                raise ValueError
    return versions


def _disclose(builds, versions):
    public = [{k: row[k] for k in ("path", "definitions")} for row in builds]
    for row, pins in zip(builds, versions, strict=True):
        concept_dict_audit.verify_recorded_dict_match(row, require_recorded=True)
        for record in row["definitions"]:
            key = record["key"]
            if key != "population" and record.get("definition_id") not in pins:
                raise Refusal(_VERSIONS)
            for field in _DATA_DEPENDENT:
                record.pop(field, None)
            if isinstance(record["window"], dict):
                record["window"].pop("pre_icu_info", None)
    return render_cohort(public) + "\n\n" + render_definitions(public)


def _scan(text, minimum):
    pattern = r"""(?:^|[\s"'=(\[]|file:)(?:~?/+|[A-Za-z]:[\\/]+|\\{2,})(?=[\w.])"""
    if text.startswith('{"aggregate_digest":'):
        for key in ("aggregate_digest", "build", "definitions_digest", "recipe_digest"):
            text = re.sub(rf'("{key}":")[a-f0-9]{{64}}(")', r"\1digest\2", text)
    lines = text.splitlines()
    if guard.scan_text_lines(lines, min_cell=minimum) or any(
        guard._secret_text(line) or re.search(pattern, line) for line in lines
    ):
        raise Refusal("project_privacy_blocked")


def _runtime():
    files = sorted(Path(__file__).parent.glob("*.py"))
    pkgs = {name: version(name) for name in _STACK}
    return dict(
        build=digest(list(map(sha256_file, files))),
        python=sys.version.split()[0],
        packages=pkgs,
    )


def export_project(ctx, document, params):
    try:
        results = ctx.workspace / "results"
        with suppress(FileNotFoundError), delivery.SecureDirectory(results) as folder:
            folder.unlink(Path(ARCHIVE).name)
        if ctx.config.round_to != 10 or sys.version_info < (3, 11):
            raise ValueError
        if next(ctx.workspace.glob("code/sandbox-*/analysis.py"), None):
            raise Refusal("project_sandbox_code")
        journal = _read(ctx.workspace, receipts._ANALYSIS_FILE)
        db = _db(ctx.source["database"])
        if _db(document.database) != db or replication_artifacts(ctx.workspace):
            raise Refusal("project_cross_database")
        if (
            params != delivery.ExportPackageParams()
            or document.min_cell != ctx.config.min_cell
        ):
            raise Refusal("project_unattributed_numbers")
        if latest_protocol(ctx) is not None:
            raise Refusal(_FROZEN)
        if document.cohort_flow != delivery._builder_flow(ctx):
            raise Refusal("project_unattributed_numbers")
        projected = delivery._delivery_results(document, params, ctx)
        extras = ("definition_keys", "intervals", "landmark_hours")
        if document.figures or any(projected.get(key) for key in extras):
            raise Refusal("project_delivery_projection")
        if not document.cohort_flow or any(
            not (key.startswith("cohort_flow.") and key.endswith(".excluded"))
            or reason["code"] != "not_reported"
            for key, reason in projected["missing_reasons"].items()
        ):
            raise Refusal("project_missing_reasons")
        recipe, outputs, builds = _recipe(ctx, document, journal, db)
        versions = _preflight(recipe, ctx.config, db)
        notes = _disclose(builds, versions)
        receipt = _runtime()
        receipt.update(schema=_SCHEMA, database=db)
        receipt["recipe_digest"] = digest(recipe)
        receipt["definitions_digest"] = sha256_bytes(notes.encode())
        receipt["aggregate_digest"] = digest(_payload(ctx, recipe, outputs))
        receipt["release"] = ctx.source.get("release") or "unspecified"
        receipt["privacy"] = "r10"
        receipt["config"] = ctx.config.model_dump(mode="json")
        receipt["concept_definitions"] = versions
        readme = Path(__file__).parents[1] / "data/reproducible_project_readme.md"
        requirements = "".join(f"{n}=={v}\n" for n, v in receipt["packages"].items())
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            for path, text in {
                "README.md": readme.read_text(encoding="utf-8"),
                "receipt.json": encode(receipt).decode(),
                "definitions/used.md": notes,
                "analysis/recipe.json": encode(recipe).decode(),
                "analysis/run.py": _RUNNER,
                "requirements.txt": requirements,
                "config.example.toml": _CONFIG,
            }.items():
                _scan(text, ctx.config.min_cell)
                archive.writestr(path, text)
        delivery._write_artifact(ctx.workspace, ARCHIVE, buffer.getvalue())
    except (concept_dict_audit.ConceptDictDriftError, Refusal) as exc:
        return str(exc) if isinstance(exc, Refusal) else _VERSIONS
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return "project_calls_incomplete"
    return None


def _read(root, path):
    options = dict(object_pairs_hook=guard._unique_pairs)
    options["parse_constant"] = guard._reject_constant
    with delivery._open_artifact(root, path) as handle:
        return json.load(handle, **options) if path.endswith(".json") else handle.read()


def _local_source(root, work, receipt):
    import tomllib

    local = tomllib.loads(_read(root, "config.toml").decode())
    if local.pop("format") != "parquet" or not local["path"].strip():
        raise ValueError
    path = Path(os.path.abspath(root / local["path"]))
    overlaps = path.is_relative_to(root) or work.is_relative_to(path)
    if overlaps or _FORBIDDEN_PATH.search(path.as_posix()):
        raise ValueError
    manifest = {}
    for key, _, _ in data._input_members(path, task=True):
        with delivery._open_artifact(path, key) as handle:
            manifest[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    registry = work / "snapshots.json"
    bound = dict(snapshot_id="project", restriction="local_project", role="evolve")
    bound.update(path=str(path), manifest=manifest)
    bound.update({key: receipt[key] for key in ("database", "release")})
    delivery._write_artifact(work, registry.name, encode([bound]))
    os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"] = str(registry)
    return bound | dict(
        binding="evaluator_snapshot", registry_entry_sha256=digest(bound)
    )


def _replay(root, work):
    receipt = _read(root, "receipt.json")
    recipe = _read(root, "analysis/recipe.json")
    config = contracts.EngineConfig.model_validate(receipt["config"])
    if config.engine != "pi" or config.round_to != 10 or receipt["privacy"] != "r10":
        raise ValueError
    pins = receipt.get("concept_definitions")
    if pins != _preflight(recipe, config, receipt["database"]):
        raise Refusal(_VERSIONS)
    notes = _read(root, "definitions/used.md")
    actual = (_SCHEMA, digest(recipe), sha256_bytes(notes))
    if actual != tuple(
        receipt[k] for k in ("schema", "recipe_digest", "definitions_digest")
    ):
        raise ValueError
    if any(receipt[k] != v for k, v in _runtime().items()):
        raise Refusal("project_environment_mismatch")
    source = _local_source(root, work, receipt)
    ctx = contracts.ToolContext(
        "project", "project", work, source, config, work / "guard"
    )
    for tool, args in recipe["calls"]:
        if receipts.dispatch_recorded(tool, args, ctx)["status"] != "ok":
            raise Refusal("project_replay_failed")
    analyses = iter(receipts.read_analysis(ctx)["analyses"])
    outputs = [
        next(analyses) if tool.startswith("pe_methods_") else {}
        for tool, _ in recipe["calls"]
    ]
    aggregate = _payload(ctx, recipe, outputs)
    if digest(aggregate) != receipt["aggregate_digest"]:
        raise Refusal("aggregate_digest_mismatch")
    delivery._write_artifact(root, "aggregate.json", encode(aggregate))


def main():
    for key in list(os.environ):
        if key.startswith(("EASYICU_", "PI_ENGINE_", "RICU_")):
            os.environ.pop(key)
    root = Path.cwd().resolve()
    try:
        with TemporaryDirectory(dir=root) as folder, open(os.devnull, "w") as sink:
            with redirect_stdout(sink), redirect_stderr(sink):
                _replay(root, Path(folder))
    except Exception as exc:
        print(exc if isinstance(exc, Refusal) else "project_invalid", file=sys.stderr)
        return 1
    return 0
