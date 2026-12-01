"""Export and replay native guarded analyses using the analysis-call receipts."""

import hashlib
import io
import json
import os
import re
import sys
import tomllib
from contextlib import redirect_stderr, redirect_stdout, suppress
from importlib.metadata import distribution, version
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from packaging.version import Version

from easyicu.concept.export_metadata import (
    concept_declares_event_status,
    metadata_definition_for_concept,
)
from easyicu.databases.profiles import get_database_profile
from easyicu.official_demo_sources import SOURCES
from easyicu.research_agent.acquisition.first_icu_stay import ICU_UNIT_TYPE_LEVELS
from easyicu.webserver.export_producer_identity import native_export_producer_identity
from easyicu.research_agent.canonical_json import canonical_json_bytes as encode
from easyicu.research_agent.canonical_json import canonical_sha256 as digest
from easyicu.research_agent import concept_dict_audit
from easyicu.research_agent.canonical_json import sha256_bytes

from . import contracts, guard, receipts
from . import tools_data as data
from . import tools_results as delivery
from .builder_context import population_context_from_build
from .builder_definitions import _resolve_public_definition_id
from .discovery_safeguards import _db, latest_protocol
from .methods_ext import _survival_table_binding as survival
from .project_extension import recipe_extension_schema, replay_extension_arguments
from .registry import _schema_at, all_tools
from .replication_artifacts import replication_artifacts

ARCHIVE = "results/reproducible_project.zip"
_BUILD = "pe_data_build_table"
_EXT = "pe_methods_ext"
_RUNNER = """\
import os
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory(dir=Path.cwd()) as state:
    os.environ.clear()
    os.environ.update(dict.fromkeys(
        ("HOME", "TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR"), state
    ), LANG="C.UTF-8", TZ="UTC", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from easyicu.pi_engine.reproducible_project import main
    raise SystemExit(main(Path(state)))
"""
_CONFIG_FIELDS = {"engine", "min_cell", "round_to", "disabled_tool_groups"}
_SCHEMA = "easyicu.reproducible_project/1"
_STACK = "easyicu numpy pandas scipy statsmodels scikit-learn pyarrow duckdb patsy pydantic lifelines matplotlib fastapi".split()
_FORBIDDEN_PATH = re.compile(
    r"baseline_s2432|build[_-]?ref|eval_design_s2432|eval_registry|sealed[_-]?ref", re.I
)
_PROTOCOL_FIELDS = {"idea_id", "spec_hash", *contracts.ENDPOINT_LABELS}
_VERSIONS = "definition_version_unavailable"
_FROZEN = "project_frozen_protocol"


class Refusal(ValueError):
    """A disclosure-safe project outcome."""


def _definitions(build, database):
    aliases = data.COMPOSITE_CONCEPT_OUTPUT_SOURCES | data.CONCEPT_OUTPUT_LOAD_SOURCES
    versions, notes, levels = set(), [], {}
    heading = f"### tables/{build.name}.parquet ({build.population.index_stay})"
    for col in (*build.concepts, *build.outcome_columns(), *build.population.criteria):
        key = col.key
        public_id = _resolve_public_definition_id(key, aliases.get(key))
        if not public_id:
            raise Refusal(_VERSIONS)
        pins = dict(
            data.api.concepts.resolve_definition_versions(
                getattr(col, "definition_versions", None)
            )
        )
        for concept, pin in pins.items():
            options = data.registered_definition_versions(concept, database)
            if pin.partition("@")[2] not in options:
                raise Refusal(_VERSIONS)
        effective = pins.pop(public_id.partition("@")[0], public_id)
        versions.update((effective, *pins.values()))
        registered = data.registered_definition(key)
        meta = metadata_definition_for_concept(key, "", {key: registered})
        options = data.registered_definition_versions(key, database)
        variant = options.get(effective.partition("@")[2], {})
        if isinstance(col, data.ConceptColumn):
            labels = meta.levels if effective == public_id else variant.get("levels")
            if effective == "icu_unit_type@v1":
                labels = labels or ICU_UNIT_TYPE_LEVELS.get(database)
            if col.aggregation == "any" or concept_declares_event_status(key, meta):
                labels = ("true", "false")
            levels[key] = () if col.aggregation == "count" else labels or ()
        detail = variant.get("description") or meta.description or ""
        notes.append(f"- `{key}` (`{effective}`). {meta.units or ''} {detail}".rstrip())
        notes.extend(f"  - Effective input `{pin}`." for pin in pins.values())
    return sorted(versions), "\n".join([heading, *notes]), levels


def _population_notes(builds, start=1):
    def rounded(value):
        return (-1 if value < 0 else 1) * 10 * int((abs(value) + 5) // 10)

    aliases = data.COMPOSITE_CONCEPT_OUTPUT_SOURCES | data.CONCEPT_OUTPUT_LOAD_SOURCES
    notes = []
    for i, build in enumerate(builds, start):
        if (context := population_context_from_build(build)) is None:
            raise Refusal("project_calls_incomplete")
        pop, zero = context["population"], context["time_zero"]
        status = context["dialysis"]["status"]
        if not (
            pop["criteria"]
            or any(v is not None for v in pop["bounds"].values())
            or zero["anchor"] != "icu_admission"
            or status != "disabled"
        ):
            continue
        note = dict(time_zero_hours=rounded(zero["time_zero_hours"]), criteria=[])
        for key in ("age_min_years", "age_max_years", "los_min_hours", "los_max_hours"):
            if (value := pop["bounds"].get(key)) is not None:
                note[key] = rounded(value)
        note.update(anchor=zero["anchor"], binding_policy=zero["binding_policy"])
        note["dialysis_status"] = status
        if event := zero.get("event_concept"):
            if not _resolve_public_definition_id(event, aliases.get(event)):
                raise Refusal("project_privacy_blocked")
            note["event_concept"] = event
        for rule in pop["criteria"]:
            key = rule["key"]
            if not _resolve_public_definition_id(key, aliases.get(key)):
                raise Refusal("project_privacy_blocked")
            item = {key: rule[key] for key in ("key", "action", "missing_policy")}
            item.update({key: rounded(value) for key, value in rule["window"].items()})
            note["criteria"].append(item)
        title = f"\n\n### Population and time zero for `t{i}` (rounded bounds)"
        notes.append(title + "\n```json\n" + json.dumps(note, indent=2) + "\n```")
    if guard.scan_text_lines("".join(notes).splitlines()):
        raise Refusal("project_privacy_blocked")
    return "".join(notes)


def _estimate(row, minimum):
    row = row | {k: None for k in ("n", "events") if type(row.get(k)) is not int}
    return contracts.Estimate.model_validate(row, context={"min_cell": minimum})


def _payload(ctx, recipe, outputs):
    estimates = []
    for i, j, *status in recipe["estimates"]:
        row = outputs[i]["estimates"][j]
        mid = f"fit{i}"
        prefix = f"{row['model_id']}_" if row.get("model_id") else ""
        eid = f"{mid}_{row['id'].removeprefix(prefix)}"
        estimates.append(row | dict(model_id=mid, id=eid, status=(status or [None])[0]))
    tables = [outputs[i]["tables"][j] for i, j in recipe["tables"]]
    guarded, decision = guard.guard_output(
        {"status": "ok", "data": dict(estimates=estimates, tables=tables)}, ctx
    )
    if decision == "blocked":
        raise Refusal("project_privacy_blocked")
    safe, minimum = guarded["data"], ctx.config.min_cell
    document = contracts.ResultsDocument.model_construct(
        cohort_flow=delivery._builder_flow(ctx),
        definitions=[],
        min_cell=minimum,
        estimates=[_estimate(row, minimum) for row in safe["estimates"]],
    )
    params = delivery.ExportPackageParams()
    return delivery._delivery_results(document, params, ctx) | {
        "tables": safe["tables"]
    }


def _recipe(ctx, document, journal, database):
    if journal.get("advisory_bindings"):
        raise Refusal(_FROZEN)
    builds = journal["builder_definitions"]
    paths = [build["path"] for build in builds]
    calls, outputs, disclosures = [], {}, []
    seen, names, minimum = {}, {}, ctx.config.min_cell
    for row in journal["analyses"]:
        tool, args = row["tool"], row.get("arguments")
        if tool == "pe_sandbox_run_python":
            raise Refusal("project_sandbox_code")
        if _db(row["database"]) != database:
            raise Refusal("project_cross_database")
        if any(row.get(field) is not None for field in _PROTOCOL_FIELDS):
            raise Refusal(_FROZEN)
        effective = row["effective_arguments"]
        table = row["table"]
        if tool == _EXT:
            if args["method"] != effective["method"]:
                raise ValueError
            submitted = args["params"]
            args = effective["params"]
            if effective["method"] in survival.SURVIVAL_BUILD_KEY_METHODS:
                key = submitted["table_path"]
                path = survival.resolve_build_table(ctx, key, journal=journal)
                if not path or path in paths[row["builder_definition_count"] :]:
                    raise ValueError
                build = journal["tables"][path]
                if (table, args["table_path"]) not in ((None, key), (build, path)):
                    raise ValueError
                table = build
                args = args | {"table_path": path}
            elif table is None:
                raise Refusal("project_calls_incomplete")
        cutoff = row["builder_definition_count"]
        if type(cutoff) is not int or not 0 < cutoff <= len(paths):
            raise ValueError
        path = args["table_path"]
        i = max(i for i in range(cutoff) if paths[i] == path)
        if seen.get(path, -1) > i:
            raise ValueError
        if seen.get(path) != i:
            names[i] = f"t{len(disclosures) + 1}"
            calls.append([_BUILD, table | {"name": names[i]}])
            disclosures.append(builds[i])
            seen[path] = i
        portable = {"table_path": f"tables/{names[i]}.parquet"}
        args = effective | ({"params": args | portable} if tool == _EXT else portable)
        outputs[len(calls)] = row
        calls.append([tool, args])
    if any(path in seen and seen[path] < i for i, path in enumerate(paths)):
        raise ValueError
    recipe = {"calls": calls}
    for field in ("estimates", "tables"):
        records = {}
        for i, call in outputs.items():
            for j, row in enumerate(call.get(field, ())):
                if field == "estimates":
                    estimate = _estimate(row | {"status": None}, minimum)
                    row = estimate.model_dump(exclude={"status"})
                records.setdefault(digest(row), []).append((i, j))
        recipe[field] = []
        for target in getattr(document, field):
            matches = records.get(digest(target.model_dump(exclude={"status"})), [])
            if len(matches) != 1:
                raise Refusal("project_unattributed_numbers")
            selector = matches.pop()
            if field == "estimates" and target.declared_status is not None:
                selector += (target.declared_status,)
            recipe[field].append(selector)
    return recipe, outputs, disclosures


def _scan(value, schema, allowed, path=(), levels=None, extension=False):
    if isinstance(value, (list, dict)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            if key == "declare" and item:
                raise Refusal("project_privacy_blocked")
            nested = (*path, key)
            if extension and isinstance(value, dict) and key not in allowed:
                if next(_schema_at(schema, schema.get("$defs", {}), nested), None) is None:
                    raise Refusal("project_privacy_blocked")
            owner = {
                "group_levels": "group_by",
                "levels": "column",
                "reference_level": "column",
                "event_levels": "event_column",
                "censored_level": "event_column",
            }.get(key)
            if levels and owner:
                column = value.get(owner, value.get("name"))
                _scan(item, schema, levels.get(column, ()), nested, extension=extension)
            elif extension or key != "definition_versions":
                _scan(item, schema, allowed, nested, levels, extension)
    elif guard._time_val(value):
        raise Refusal("project_privacy_blocked")
    elif isinstance(value, str) and value not in allowed:
        for field in _schema_at(schema, schema.get("$defs", {}), path):
            if value == field.get("const") or value in field.get("enum", ()):
                return
        raise Refusal("project_privacy_blocked")


def _preflight(recipe, config, database):
    tools = {
        spec.name: spec
        for spec in all_tools(config)
        if spec.group == "methods" or spec.name == _BUILD
    }
    tables, pending, methods, versions, notes = {}, set(), set(), [], []
    if recipe.keys() - {"population_notes_digest"} != {"calls", "estimates", "tables"}:
        raise ValueError
    for i, (tool, args) in enumerate(recipe["calls"]):
        if tool == "pe_spec_freeze" or _PROTOCOL_FIELDS & args.keys():
            raise Refusal(_FROZEN)
        spec = tools[tool]
        typed = spec.params.model_validate(args)
        if args != typed.model_dump(mode="json", exclude_unset=True):
            raise ValueError
        schema = spec.params.model_json_schema()
        if tool == _EXT:
            schema = recipe_extension_schema(args, config.min_cell)
            args = args["params"]
        levels = tables.get(args.get("table_path"))
        if tool == _BUILD:
            if typed.name != f"t{len(notes) + 1}":
                raise Refusal("project_privacy_blocked")
            path = f"tables/{typed.name}.parquet"
            pins, text, tables[path] = _definitions(typed, database)
            versions.append(pins)
            notes.append(text)
            pending.add(path)
            allowed = set(tables[path]) | {col.key for col in typed.population.criteria}
            allowed.update((typed.name, "assessable_negative"))
        else:
            path = args["table_path"]
            allowed = tables[path].keys() | {path}
            pending.discard(path)
            methods.add(i)
        _scan(args, schema, allowed, levels=levels, extension=tool == _EXT)
    if pending or not methods:
        raise ValueError
    for field in ("estimates", "tables"):
        seen = set()
        for i, j, *status in recipe[field]:
            if status and (field != "estimates" or status != ["delivered"]):
                raise ValueError
            if type(i) is not int or i not in methods or type(j) is not int or j < 0:
                raise ValueError
            if (i, j) in seen:
                raise ValueError
            seen.add((i, j))
    return versions, "\n\n".join(notes)


def _release(database, value):
    reference = get_database_profile(database).reference_release
    allowed = {None, "unspecified", "synthetic", reference}
    allowed.update(s.version for s in SOURCES if _db(s.database) == database)
    if value not in allowed:
        raise Refusal("project_privacy_blocked")
    return value or "unspecified"


def _runtime():
    installed = distribution("easyicu")
    root = Path(__file__).resolve().parents[1]
    if installed.locate_file("easyicu").resolve() != root:
        project = root.parents[1]
        origin = json.loads(installed.read_text("direct_url.json") or "{}")
        if origin != dict(url=project.as_uri(), dir_info={"editable": True}):
            raise Refusal("project_environment_mismatch")
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        if metadata["project"]["version"] != installed.version:
            raise Refusal("project_environment_mismatch")
    packages = {name: str(Version(version(name))) for name in _STACK}
    build = native_export_producer_identity()
    return dict(build=build, python=sys.version.split()[0], packages=packages)


def _manifest(path):
    if _FORBIDDEN_PATH.search(path.as_posix()):
        raise ValueError
    manifest = {}
    with delivery.SecureDirectory(path):
        for key, _, _ in data._input_members(path, task=True):
            if _FORBIDDEN_PATH.search(key):
                raise ValueError
            with delivery._open_artifact(path, key) as handle:
                manifest[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    return manifest


def finish_export(ctx, arguments, result):
    from .review_checkpoint import active

    if active.get():
        return result
    try:
        results = ctx.workspace / "results"
        with suppress(FileNotFoundError), delivery.SecureDirectory(results) as folder:
            folder.unlink(Path(ARCHIVE).name)
        if result["status"] != "ok" or ctx.config.round_to != 10:
            return result
        files = [*result["files"], ARCHIVE]
        if guard.guard_output(result | {"files": files}, ctx)[1] == "blocked":
            raise Refusal("project_privacy_blocked")
        with delivery._workspace_lock(ctx.workspace):
            delivery._write_artifact(ctx.workspace, ARCHIVE, project_payload(ctx, delivery.ExportPackageParams.model_validate(arguments)))
        return result | {"files": files}
    except (Refusal, concept_dict_audit.ConceptDictDriftError) as exc:
        code = str(exc) if isinstance(exc, Refusal) else _VERSIONS
    except Exception:
        code = "project_calls_incomplete"
    return result | {"data": result["data"] | {"project_error_code": code}}


def project_payload(ctx, params, saved=None):
    document = delivery._read_results(ctx)
    if next(ctx.workspace.glob("code/sandbox-*/analysis.py"), None):
        raise Refusal("project_sandbox_code")
    journal = _read(ctx.workspace, receipts._ANALYSIS_FILE)
    db = _db(ctx.source["database"])
    if _db(document.database) != db or replication_artifacts(ctx.workspace):
        raise Refusal("project_cross_database")
    defaults = delivery.ExportPackageParams()
    if params != defaults or document.min_cell != ctx.config.min_cell:
        raise Refusal("project_unattributed_numbers")
    if latest_protocol(ctx):
        raise Refusal(_FROZEN)
    projected = delivery._delivery_results(document, params, ctx)
    if saved is None:
        saved = _read(ctx.workspace, delivery._EXPORT_RESULTS)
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
    versions, notes = _preflight(recipe, ctx.config, db)
    binding = ctx.source.get("registry_entry_sha256")
    for build in builds:
        concept_dict_audit.verify_recorded_dict_match(build, require_recorded=True)
        if build.get("source_binding") != binding:
            raise Refusal("project_cross_database")
    population_notes = _population_notes(builds)
    if document.cohort_flow != delivery._builder_flow(ctx) or projected != saved:
        raise Refusal("project_unattributed_numbers")
    if population_notes:
        recipe["population_notes_digest"] = sha256_bytes(population_notes.encode())
    notes += population_notes
    fingerprint = digest(_manifest(Path(ctx.source["path"])))
    if binding:
        entry = data.bind_snapshot(
            ctx.source["snapshot_id"],
            db,
            registry=os.environ.get("PI_ENGINE_SNAPSHOT_REGISTRY"),
            baseline_root=os.environ.get("PI_ENGINE_BASELINE_ROOT"),
        )
        if (digest(entry.model_dump()), digest(entry.manifest)) != (
            binding,
            fingerprint,
        ):
            raise Refusal("aggregate_digest_mismatch")
    receipt = dict(
        **_runtime(),
        schema=_SCHEMA,
        database=db,
        release=_release(db, ctx.source.get("release")),
        privacy="r10",
        config=ctx.config.model_dump(mode="json", include=_CONFIG_FIELDS),
        concept_definitions=versions,
        recipe_digest=digest(recipe),
        definitions_digest=sha256_bytes(notes.encode()),
        aggregate_digest=digest(_payload(ctx, recipe, outputs)),
        source_fingerprint=fingerprint,
    )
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
            "config.example.toml": 'path = "local-parquet-directory"\nformat = "parquet"\n',
        }.items():
            archive.writestr(ZipInfo(path), text)
    return buffer.getvalue()


def _read(root, path):
    options = dict(
        object_pairs_hook=guard._unique_pairs, parse_constant=guard._reject_constant
    )
    with delivery._open_artifact(root, path) as handle:
        return json.load(handle, **options) if path.endswith(".json") else handle.read()


def _local_source(root, work, receipt):
    local = tomllib.loads(_read(root, "config.toml").decode())
    if local != dict(path=local["path"], format="parquet") or not local["path"].strip():
        raise ValueError
    path = Path(os.path.abspath(root / local["path"]))
    if path.is_relative_to(root) or work.is_relative_to(path):
        raise ValueError
    manifest = _manifest(path)
    if digest(manifest) != receipt["source_fingerprint"]:
        raise Refusal("aggregate_digest_mismatch")
    registry = work / "snapshots.json"
    bound = {k: receipt[k] for k in ("database", "release")}
    bound.update(snapshot_id="project", restriction="local_project", role="evolve")
    bound.update(path=str(path), manifest=manifest)
    delivery._write_artifact(work, registry.name, encode([bound]))
    os.environ.update(
        PI_ENGINE_SNAPSHOT_REGISTRY=str(registry), PI_ENGINE_BASELINE_ROOT=str(work)
    )
    return bound | dict(
        binding="evaluator_snapshot", registry_entry_sha256=digest(bound)
    )


def _replay(root, work):
    receipt = _read(root, "receipt.json")
    recipe = _read(root, "analysis/recipe.json")
    config = contracts.EngineConfig.model_validate(receipt["config"])
    database, release = receipt["database"], receipt["release"]
    if (
        config.engine != "pi"
        or config.round_to != 10
        or receipt["privacy"] != "r10"
        or receipt["config"] != config.model_dump(mode="json", include=_CONFIG_FIELDS)
        or database != _db(database)
        or release != _release(database, release)
    ):
        raise ValueError
    versions, expected_notes = _preflight(recipe, config, database)
    if receipt.get("concept_definitions") != versions:
        raise Refusal(_VERSIONS)
    notes = _read(root, "definitions/used.md")
    suffix = notes.removeprefix(expected_notes.encode())
    if (
        suffix == notes
        or ("population_notes_digest" in recipe) != bool(suffix)
        or recipe.get("population_notes_digest")
        != (sha256_bytes(suffix) if suffix else None)
        or guard.scan_text_lines(suffix.decode().splitlines())
    ):
        raise ValueError
    expected = dict(schema=_SCHEMA, recipe_digest=digest(recipe))
    expected["definitions_digest"] = sha256_bytes(notes)
    if receipt | expected != receipt:
        raise ValueError
    if any(receipt[k] != v for k, v in _runtime().items()):
        raise Refusal("project_environment_mismatch")
    source = _local_source(root, work, receipt)
    ctx = contracts.ToolContext(
        "project", "project", work, source, config, work / "guard"
    )
    for tool, args in recipe["calls"]:
        if tool == _EXT:
            args = replay_extension_arguments(args, ctx)
        if (result := receipts.dispatch_recorded(tool, args, ctx))["status"] != "ok":
            raise Refusal("project_replay_failed")
        if tool == _BUILD:
            block = _population_notes([result["data"]], int(args["name"][1:])).encode()
            if not suffix.startswith(block):
                raise ValueError
            suffix = suffix[len(block) :]
    if suffix:
        raise ValueError
    indices = (i for i, (tool, _) in enumerate(recipe["calls"]) if tool != _BUILD)
    outputs = dict(zip(indices, receipts.read_analysis(ctx)["analyses"], strict=True))
    aggregate = _payload(ctx, recipe, outputs)
    if digest(aggregate) != receipt["aggregate_digest"]:
        raise Refusal("aggregate_digest_mismatch")
    delivery._write_artifact(root, "aggregate.json", encode(aggregate))


def main(work):
    root = Path.cwd().resolve()
    try:
        with suppress(FileNotFoundError), delivery.SecureDirectory(root) as folder:
            folder.unlink("aggregate.json")
        if sys.argv[1:]:
            raise ValueError
        with open(os.devnull, "w") as sink:
            with redirect_stdout(sink), redirect_stderr(sink):
                _replay(root, work)
    except Exception as exc:
        print(exc if isinstance(exc, Refusal) else "project_invalid", file=sys.stderr)
        return 1
    return 0
