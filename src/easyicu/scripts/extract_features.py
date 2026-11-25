"""Command-line helper to extract ICU feature tables from local datasets.

Groups clinical concepts into thematic CSV tables. Explicit minute modules
publish per-source Parquet packages.
It relies on the packaged concept dictionary and data-source registry
provided by :mod:`easyicu`.

Exit codes (consistent across extract, import, setup and download):

* ``0``: success.
* ``2``: user-input error: bad or mismatched arguments, an unknown, missing or
  unprepared data directory, a credentialed or unsupported download source,
  or an extraction the engine refuses to answer (the same code argparse uses
  for usage errors).
* ``1``: the operation itself failed (network or conversion failure).
* ``3``: ``--input-snapshot`` found changed inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Iterable, Mapping, Optional, Sequence

import pandas as pd

from easyicu import ConceptDictionary, ConceptResolver, DataSourceRegistry, ICUDataSource
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.concept.minute_resolution import (
    SUBHOUR_MODULE_INTERVALS,
    SubhourSelectionError,
    select_subhour_concepts,
    subhour_module_coverage,
)
from easyicu.resources import load_data_sources, load_dictionary
from easyicu.runtime.memory_manager import positive_memory_budget_mb, resolve_extraction_memory_budget

LOGGER = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_INPUT_CHANGED = 3

# Import optional modules (absolute easyicu.io paths; this file lives in the
# namespace package easyicu.scripts, so relative "..download" would resolve to
# a non-existent easyicu.download and silently disable these commands).
try:
    from easyicu.io.download import download_src
    HAS_DOWNLOAD = True
except ImportError:
    HAS_DOWNLOAD = False

try:
    from easyicu.io.import_data import import_src
    HAS_IMPORT = True
except ImportError:
    HAS_IMPORT = False

try:
    from easyicu.io.attach import attach_src, data, setup_src_data
    HAS_ATTACH = True
except ImportError:
    HAS_ATTACH = False


DEFAULT_GROUPS: Mapping[str, Sequence[str]] = {
    "demo": ("age", "bmi", "height", "sex", "weight"),
    "outcome": (
        "death",
        "los_icu",
        "qsofa",
        "sirs",
        "sofa",
        "sofa_cardio",
        "sofa_cns",
        "sofa_coag",
        "sofa_liver",
        "sofa_renal",
        "sofa_resp",
    ),
    "vital": ("dbp", "etco2", "hr", "map", "sbp", "temp"),
    "neu": ("avpu", "egcs", "gcs", "mgcs", "rass", "vgcs"),
    "output": ("urine", "urine24"),
    "resp": ("ett_gcs", "mech_vent", "o2sat", "sao2", "pafi", "resp", "safi", "supp_o2", "vent_ind"),
    "lab": (
        "alb",
        "alp",
        "alt",
        "ast",
        "bicar",
        "bili",
        "bili_dir",
        "bun",
        "ca",
        "ck",
        "ckmb",
        "cl",
        "crea",
        "crp",
        "glu",
        "k",
        "mg",
        "na",
        "phos",
        "tnt",
    ),
    "blood": ("be", "cai", "fio2", "hbco", "lact", "methb", "pco2", "ph", "po2", "tco2"),
    "hematology": ("bnd", "esr", "fgn", "hgb", "inr_pt", "lymph", "mch", "mchc", "mcv", "neut", "plt", "ptt", "wbc"),
    "med": (
        "abx",
        "adh_rate",
        "cort",
        "dex",
        "dobu_dur",
        "dobu_rate",
        "dobu60",
        "epi_dur",
        "epi_rate",
        "ins",
        "norepi_dur",
        "norepi_equiv",
        "norepi_rate",
        "vaso_ind",
    ),
}


def _known_input_errors() -> tuple:
    from easyicu.concept.errors import ConceptError
    from easyicu.databases.detection import DatabaseDetectionError

    return (DatabaseDetectionError, ConceptError)


KNOWN_INPUT_ERRORS = _known_input_errors()


def extract_groups(
    resolver: ConceptResolver,
    datasource: ICUDataSource,
    groups: Mapping[str, Iterable[str]],
    *,
    patient_ids=None,
) -> Dict[str, pd.DataFrame]:
    """Resolve grouped concepts for a single data source."""

    results: Dict[str, pd.DataFrame] = {}
    for group_name, concepts in groups.items():
        try:
            LOGGER.info("Loading concept group '%s': %s", group_name, ", ".join(concepts))
            frame = resolver.load_concepts(concepts, datasource, patient_ids=patient_ids)
            results[group_name] = frame
        except NotImplementedError as exc:
            if patient_ids is not None:
                raise
            LOGGER.warning("Concept group '%s' skipped (%s)", group_name, exc)
        except KNOWN_INPUT_ERRORS:
            # Reported once, as a single line, by the CLI; no traceback here.
            raise
        except Exception:
            LOGGER.exception("Failed to load group '%s'", group_name)
            raise
    return results


def export_groups(
    frames: Mapping[str, pd.DataFrame],
    destination: Path,
    prefix: str,
) -> None:
    """Persist each concept group as CSV."""

    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        out_path = destination / f"{prefix}_{name}.csv"
        frame.to_csv(out_path, index=False)
        LOGGER.info("Wrote %s (%d rows)", out_path, len(frame))


_load_csv_groups = extract_groups


def _stage_csv_group(batch_size, directory, *, group, concepts, dictionary, config, data_dir, prefix, cohort):
    from easyicu.runtime.memory_manager import _merge_buffered_batches

    source = ICUDataSource(config, base_path=data_dir)
    resolver = ConceptResolver(dictionary)
    frames = extract_groups(resolver, source, {group: concepts}) if cohort is None else {}
    if cohort is not None:
        id_column, ids = cohort
        batches = []
        for start in range(0, len(ids), batch_size):
            frame = extract_groups(
                resolver, source, {group: concepts},
                patient_ids={id_column: ids[start:start + batch_size]},
            )[group]
            frames[group] = frame
            if not frame.empty:
                batches.append(frame)
            resolver.drop_source_caches()
            source.clear_cache()
        if batches:
            frames[group] = _merge_buffered_batches(batches)
    export_groups(frames, directory, prefix)
    return bool(frames) and any(frame is not None and len(frame) for frame in frames.values())


def _export_guarded_csv_groups(resolver, datasource, groups, destination, prefix, budget, *, packaged):
    from shutil import move

    from easyicu.api import extraction, get_all_patient_ids

    receipts = {}
    any_rows = False
    all_ids = id_column = None
    with TemporaryDirectory(prefix="easyicu_csv_") as tmp:
        staging = Path(tmp)

        def collect(directory, _result):
            for member in directory.glob("*.csv"):
                move(member, staging / member.name)

        for group, concepts in groups.items():
            concepts = tuple(concepts)
            module, size, cohort_size, cohort = group, 1, 0, None
            # A measured module can cover a projection of its own concepts.
            # Custom dictionaries and unmeasured groups retain the original
            # whole-source resolver call inside the RSS guard.
            if packaged and concepts:
                candidates = [
                    name for name, registered in CONCEPT_GROUPS_INTERNAL.items()
                    if set(concepts).issubset(registered)
                ]
                if extraction._dominant_oneshot_stop_bound_mb(prefix, candidates, sys.maxsize):
                    if all_ids is None:
                        all_ids, id_column = get_all_patient_ids(datasource.base_path, database=prefix)
                        all_ids = sorted(all_ids)
                    module = max(candidates, key=lambda name: extraction._dominant_oneshot_stop_bound_mb(
                        prefix, (name,), len(all_ids),
                    ))
                    if extraction._dominant_oneshot_stop_bound_mb(prefix, (module,), len(all_ids)):
                        cohort_size = len(all_ids)
                        cohort = id_column, all_ids
                        size = extraction.plan_extraction_resources(
                            prefix, [module], cohort_size, available_memory_mb=budget.planning_available_mb,
                        ).batch_size
            operation = partial(
                _stage_csv_group, group=group, concepts=concepts, dictionary=resolver.dictionary,
                config=datasource.config, data_dir=datasource.base_path, prefix=prefix, cohort=cohort,
            )
            has_rows, receipts[group] = extraction.run_guarded_extraction(
                operation, database=prefix, module=module, cohort_size=cohort_size, batch_size=size,
                budget=budget, data_path=str(datasource.base_path), publish=collect,
            )
            if cohort is None:
                receipts[group]["final_batch_size"] = None
            any_rows |= has_rows
        if any_rows:
            destination.mkdir(parents=True, exist_ok=True)
            for member in staging.iterdir():
                move(member, destination / member.name)
            (destination / f"{prefix}_resource_receipt.json").write_text(json.dumps({
                "resource_budget": budget.to_manifest_dict(), "rss_guard": receipts,
            }, indent=2), encoding="utf-8")
    return any_rows


def resolve_datasource(
    registry: DataSourceRegistry,
    source_name: str,
    data_dir: Path,
) -> ICUDataSource:
    """Instantiate an :class:`ICUDataSource` for ``source_name``."""

    from easyicu.databases.detection import DatabaseDetectionError

    if not _has_table_files(data_dir):
        raise DatabaseDetectionError(
            "no_prepared_tables",
            f"No prepared database found in {data_dir}: run the converter "
            f"first (DataConverter(raw_dir, database='{source_name}')"
            ".convert_all())",
            data_path=data_dir,
        )
    config = registry.get(source_name)
    datasource = ICUDataSource(config, base_path=data_dir)
    return datasource


def _has_table_files(data_dir: Path) -> bool:
    """True when the directory holds any parquet/CSV table file."""
    data_dir = Path(data_dir)
    patterns = ("*.parquet", "*.csv", "*.csv.gz")
    for pattern in patterns:
        if next(data_dir.rglob(pattern), None) is not None:
            return True
    return False


INPUT_SNAPSHOT_HELP = (
    "Check that the listed input files are unchanged before and after the run "
    "(INPUT_SNAPSHOT.json and INPUT_SNAPSHOT_POST.json in --output; exit 3 if any "
    "changed). It does NOT publish a consumed set or a RUN_RECEIPT, and it does NOT "
    "prove that every file the run read was in the snapshot. The formal guarantee "
    "comes only from the governed full-workflow run with its RUN_RECEIPT."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    concepts_parser = subparsers.add_parser("concepts", help="Look up registered concept variants")
    concepts_commands = concepts_parser.add_subparsers(dest="concepts_command", required=True)
    concepts_commands.add_parser("search", help="Search registered definitions").add_argument("text")
    concepts_commands.add_parser("show", help="Show one exact registered variant").add_argument("variant_id")

    copilot_parser = subparsers.add_parser(
        "copilot",
        help="Manage the governed Pi Copilot shell runtime",
    )
    copilot_subparsers = copilot_parser.add_subparsers(
        dest="copilot_command",
        required=True,
    )
    copilot_install_parser = copilot_subparsers.add_parser(
        "install",
        help="Install the exact pinned Pi runtime from the packaged lockfile",
    )
    copilot_install_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=None,
        help="Override the private versioned runtime directory.",
    )
    
    # Extract command
    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract concept features from data sources",
    )
    extract_parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="List of data-source identifiers (e.g. mimic, eicu, hirid, aumc, miiv).",
    )
    extract_parser.add_argument(
        "--data-dirs",
        nargs="+",
        required=True,
        help="Filesystem directories matching the sources order.",
    )
    extract_parser.add_argument(
        "--output",
        type=Path,
        default=Path("feature_exports"),
        help="Destination for CSV groups or per-source Parquet packages with --modules.",
    )
    extract_parser.add_argument(
        "--modules",
        nargs="+",
        choices=tuple(dict.fromkeys([*CONCEPT_GROUPS_INTERNAL, *SUBHOUR_MODULE_INTERVALS])),
        metavar="MODULE",
        help=(
            f"Select opt-in minute-resolution modules: {', '.join(SUBHOUR_MODULE_INTERVALS)}. "
            "Also accepts registered hourly modules. Writes Parquet and a manifest per source. "
            "Include outcome for ICU stay bounds with hourly longitudinal modules. "
            "Minute exports can be larger and take longer."
        ),
    )
    extract_parser.add_argument(
        "--memory-budget-mb",
        type=positive_memory_budget_mb,
        help="Positive budget in MiB. Defaults to 75%% of detected effective memory.",
    )
    extract_parser.add_argument(
        "--groups-json",
        type=Path,
        help="JSON overriding the CSV groups or narrowing signals in selected --modules.",
    )
    extract_parser.add_argument(
        "--dictionary",
        type=Path,
        help="Optional path to a custom concept dictionary JSON.",
    )
    extract_parser.add_argument(
        "--registry",
        type=Path,
        help="Optional path to a custom data-sources JSON.",
    )
    extract_parser.add_argument(
        "--input-snapshot",
        action="store_true",
        help=INPUT_SNAPSHOT_HELP,
    )

    # Download command
    if HAS_DOWNLOAD:
        download_parser = subparsers.add_parser(
            "download",
            help="Download the public demo datasets (mimic_demo, eicu_demo); credentialed databases must be downloaded manually",
        )
        download_parser.add_argument(
            "--sources",
            nargs="+",
            required=True,
            help="Public demo sources to download (mimic_demo, eicu_demo)",
        )
        download_parser.add_argument(
            "--data-dirs",
            nargs="+",
            required=True,
            help="Directories for storing downloaded data",
        )
        download_parser.add_argument(
            "--force",
            action="store_true",
            help="Force re-download of existing files",
        )
        download_parser.add_argument(
            "--username",
            help="PhysioNet username (or set EASYICU_PHYSIONET_USER)",
        )
        download_parser.add_argument(
            "--password",
            help="PhysioNet password (or set EASYICU_PHYSIONET_PASS)",
        )

    # Import command
    if HAS_IMPORT:
        import_parser = subparsers.add_parser(
            "import",
            help="Import CSV data to efficient formats",
        )
        import_parser.add_argument(
            "--sources",
            nargs="+",
            required=True,
            help="List of data sources to import",
        )
        import_parser.add_argument(
            "--data-dirs",
            nargs="+",
            required=True,
            help="Directories containing CSV files",
        )
        import_parser.add_argument(
            "--force",
            action="store_true",
            help="Force re-import of existing data",
        )
        import_parser.add_argument(
            "--cleanup",
            action="store_true",
            help="Delete CSV files after successful import",
        )

    # Setup command
    if HAS_DOWNLOAD and HAS_IMPORT and HAS_ATTACH:
        setup_parser = subparsers.add_parser(
            "setup",
            help="Complete setup: download (public demos only), import, and attach",
        )
        setup_parser.add_argument(
            "--sources",
            nargs="+",
            required=True,
            help="List of data sources to set up",
        )
        setup_parser.add_argument(
            "--data-dirs",
            nargs="+",
            required=True,
            help="Directories for data storage",
        )
        setup_parser.add_argument(
            "--force",
            action="store_true",
            help="Force complete re-setup",
        )

    # Common arguments
    for subparser in [extract_parser] + ([download_parser] if HAS_DOWNLOAD else []) + ([import_parser] if HAS_IMPORT else []):
        subparser.add_argument(
            "--log-level",
            default="INFO",
            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
            help="Logging verbosity.",
        )
    
    return parser


def load_groups(groups_json: Path | None) -> Mapping[str, Iterable[str]]:
    if groups_json is None:
        return DEFAULT_GROUPS
    with groups_json.open("r", encoding="utf8") as handle:
        payload = json.load(handle)
    return {key: tuple(value) for key, value in payload.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, 'command') or args.command is None:
        parser.print_help()
        return EXIT_USAGE

    logging.basicConfig(level=getattr(logging, getattr(args, 'log_level', 'INFO')))

    # Handle different commands
    if args.command == "download":
        return handle_download(args)
    elif args.command == "import":
        return handle_import(args)
    elif args.command == "setup":
        return handle_setup(args)
    elif args.command == "extract":
        return handle_extract(args)
    elif args.command == "concepts":
        return handle_concepts(args)
    elif args.command == "copilot":
        # Lazy webserver import kept intentionally: this core CLI must import
        # without pulling the webserver stack; the copilot subcommand is the
        # only path that needs it.
        from easyicu.webserver.pi_copilot.install import install_runtime

        installed = install_runtime(destination=args.runtime_dir)
        LOGGER.info("Installed pinned Pi Copilot runtime at %s", installed)
        return 0
    else:
        parser.print_help()
        return EXIT_USAGE


def handle_concepts(args) -> int:
    import json

    from easyicu import concepts

    try:
        result = (concepts.search(args.text) if args.concepts_command == "search"
                  else concepts.show(args.variant_id))
    except concepts.UnregisteredDefinitionError as exc:
        print(json.dumps({"reason_code": exc.reason_code, "suggestions": exc.suggestions}), file=sys.stderr)
        return EXIT_USAGE
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def handle_download(args) -> int:
    """Handle the download command."""
    if not HAS_DOWNLOAD:
        LOGGER.error("Download functionality not available. Install requests and tqdm.")
        return EXIT_FAILURE

    if len(args.sources) != len(args.data_dirs):
        LOGGER.error("Number of --sources must match number of --data-dirs.")
        return EXIT_USAGE

    registry = load_data_sources(args.registry) if hasattr(args, 'registry') and args.registry else load_data_sources()

    from easyicu.io.download import (
        DownloadError,
        SourceNotDownloadableError,
        download_sources,
    )
    try:
        download_sources(
            args.sources,
            registry,
            args.data_dirs,
            force=args.force,
            username=getattr(args, 'username', None),
            password=getattr(args, 'password', None),
        )
    except SourceNotDownloadableError as exc:
        LOGGER.error("%s", exc)
        return EXIT_USAGE
    except KeyError as exc:
        LOGGER.error("No data-source configuration named %s", exc)
        return EXIT_USAGE
    except DownloadError as exc:
        LOGGER.error("Download failed: %s", exc)
        return EXIT_FAILURE
    return EXIT_OK


def handle_import(args) -> int:
    """Handle the import command."""
    if not HAS_IMPORT:
        LOGGER.error("Import functionality not available.")
        return EXIT_FAILURE

    if len(args.sources) != len(args.data_dirs):
        LOGGER.error("Number of --sources must match number of --data-dirs.")
        return EXIT_USAGE

    registry = load_data_sources(args.registry) if hasattr(args, 'registry') and args.registry else load_data_sources()

    from easyicu.io.import_data import TableImportError, import_sources
    try:
        import_sources(
            args.sources,
            registry,
            args.data_dirs,
            force=args.force,
            cleanup=getattr(args, 'cleanup', False),
        )
    except TableImportError as e:
        for name, err in e.failed.items():
            directory = dict(zip(args.sources, args.data_dirs)).get(name, "")
            if name in e.missing:
                LOGGER.error(
                    "%d tables missing under %s; is this the prepared directory?",
                    e.missing[name],
                    directory,
                )
            else:
                LOGGER.error("Failed to import %s: %s", name, err)
        return EXIT_USAGE if e.failed and set(e.failed) == set(e.missing) else EXIT_FAILURE
    return EXIT_OK


def handle_setup(args) -> int:
    """Handle the setup command."""
    if not (HAS_DOWNLOAD and HAS_IMPORT and HAS_ATTACH):
        LOGGER.error("Setup functionality requires all modules installed.")
        return EXIT_FAILURE

    if len(args.sources) != len(args.data_dirs):
        LOGGER.error("Number of --sources must match number of --data-dirs.")
        return EXIT_USAGE

    registry = load_data_sources()

    from easyicu.io.download import SourceNotDownloadableError
    from easyicu.io.import_data import TableImportError

    for source_name, data_dir in zip(args.sources, args.data_dirs):
        try:
            setup_src_data(source_name, registry, Path(data_dir), force=args.force)
        except SourceNotDownloadableError as e:
            LOGGER.error("%s", e)
            return EXIT_USAGE
        except KeyError as e:
            LOGGER.error("No data-source configuration named %s", e)
            return EXIT_USAGE
        except TableImportError as e:
            if e.missing:
                LOGGER.error(
                    "%d tables missing under %s; is this the prepared directory?",
                    sum(e.missing.values()),
                    data_dir,
                )
                return EXIT_USAGE
            LOGGER.error("Failed to set up %s: %s", source_name, e)
            return EXIT_FAILURE
        except Exception as e:
            LOGGER.error(f"Failed to setup {source_name}: {e}")
            return EXIT_FAILURE

    return EXIT_OK


def _plan_minute_extraction(sources, modules, groups):
    modules = list(dict.fromkeys(modules))
    groups = groups or {}
    if set(groups) - set(modules):
        raise SubhourSelectionError(
            "subhour_signal_selection_invalid",
            "With --modules, --groups-json may name only the selected minute modules.",
        )
    projections = {}
    for source in sources:
        coverage = subhour_module_coverage(source)
        projections[source] = {
            module: select_subhour_concepts(module, source, coverage[module], groups.get(module))
            for module in modules
        }
    return projections


def handle_extract(args) -> int:
    """Handle the extract command."""
    if len(args.sources) != len(args.data_dirs):
        LOGGER.error("Number of --sources must match number of --data-dirs.")
        return EXIT_USAGE

    from easyicu.api.extraction import ExtractionResourceBudgetExceeded

    modules = getattr(args, "modules", None) or []
    minute_modules = [module for module in modules if module in SUBHOUR_MODULE_INTERVALS]
    if modules and (args.dictionary or args.registry):
        LOGGER.error("--modules uses the packaged dictionary and source registry.")
        return EXIT_USAGE
    try:
        budget = resolve_extraction_memory_budget(getattr(args, "memory_budget_mb", None), source="cli_flag")
        registry = load_data_sources(args.registry) if args.registry else load_data_sources()
        groups = load_groups(args.groups_json) if hasattr(args, 'groups_json') else load_groups(None)
        if minute_modules:
            minute_projections = _plan_minute_extraction(
                args.sources, minute_modules, groups if args.groups_json else None,
            )
        elif modules and args.groups_json:
            raise ValueError("--groups-json narrows minute signals or defines ordinary CSV groups")
        elif not modules:
            dictionary = load_dictionary(args.dictionary) if args.dictionary else load_dictionary()
            resolver = ConceptResolver(dictionary)
    except SubhourSelectionError as exc:
        LOGGER.error("%s", exc)
        return EXIT_USAGE
    except (OSError, ValueError) as exc:
        LOGGER.error("Cannot read the extract configuration: %s", exc)
        return EXIT_USAGE

    snapshot = None
    if getattr(args, "input_snapshot", False):
        from ..formal_inputs import InputSnapshotError, take_snapshot, write_snapshot

        args.output.mkdir(parents=True, exist_ok=True)
        try:
            snapshot = take_snapshot(
                f"{name}:{directory}" for name, directory in zip(args.sources, args.data_dirs)
            )
            write_snapshot(args.output / "INPUT_SNAPSHOT.json", snapshot)
        except InputSnapshotError as error:
            LOGGER.error("Input snapshot refused: %s", error)
            return EXIT_INPUT_CHANGED

    # S778: a requested source that is skipped or yields no rows makes the run
    # fail (exit 2) instead of reporting success with nothing written for it.
    incomplete = []
    module_export_failed = False
    for source_name, dir_name in zip(args.sources, args.data_dirs):
        data_dir = Path(dir_name)
        if not data_dir.exists():
            LOGGER.error("Data directory %s does not exist; skipping %s", data_dir, source_name)
            incomplete.append(f"{source_name}: data directory does not exist")
            continue

        try:
            datasource = resolve_datasource(registry, source_name, data_dir)
        except KeyError:
            LOGGER.error("No data-source configuration named '%s'; skipping.", source_name)
            incomplete.append(f"{source_name}: no data-source configuration")
            continue
        except KNOWN_INPUT_ERRORS as exc:
            LOGGER.error("%s", exc)
            incomplete.append(f"{source_name}: {exc}")
            continue

        LOGGER.info("Processing %s @ %s", source_name, data_dir)
        try:
            if modules:
                from easyicu.api import extract_database

                projection = minute_projections[source_name] if minute_modules else {}
                selected = list(dict.fromkeys(["outcome", *modules] if minute_modules else modules))
                extract_database(
                    source_name, data_path=data_dir, output_dir=args.output / source_name,
                    modules=selected, subhour_concepts=projection or None,
                    resource_budget_mb=budget.budget_mb, resource_budget_provenance=budget,
                    verbose=False,
                )
                continue
            if extract_groups is _load_csv_groups:
                has_rows = _export_guarded_csv_groups(
                    resolver, datasource, groups, args.output, source_name, budget,
                    packaged=not (args.dictionary or args.registry),
                )
            else:
                # An embedded caller may supply a resolver that owns local state.
                frames = extract_groups(resolver, datasource, groups)
                has_rows = any(frame is not None and len(frame) for frame in frames.values())
                if has_rows:
                    export_groups(frames, args.output, prefix=source_name)
                    (args.output / f"{source_name}_resource_receipt.json").write_text(json.dumps({
                        "resource_budget": budget.to_manifest_dict(),
                        "rss_guard": {
                            group: {"guard_code": "in_process_unguarded", "reason": "replaced_loader"}
                            for group in groups
                        },
                    }, indent=2), encoding="utf-8")
        except (*KNOWN_INPUT_ERRORS, SubhourSelectionError) as exc:
            LOGGER.error("Extraction refused for %s in %s: %s", source_name, data_dir, exc)
            incomplete.append(f"{source_name}: {exc}")
            continue
        except ExtractionResourceBudgetExceeded as exc:
            LOGGER.error("Extraction exceeded its memory budget for %s: %s", source_name, exc)
            module_export_failed = True
            continue
        except (OSError, ValueError) as exc:
            if not modules:
                raise
            LOGGER.error("Module export failed for %s: %s", source_name, exc)
            module_export_failed = True
            continue
        if not has_rows:
            LOGGER.error("No concept rows extracted for %s; nothing written for it.", source_name)
            incomplete.append(f"{source_name}: no concept rows")
            continue

    if snapshot is not None:
        from ..formal_inputs import InputSnapshotError, verify_snapshot, write_snapshot

        try:
            write_snapshot(args.output / "INPUT_SNAPSHOT_POST.json", verify_snapshot(snapshot))
        except InputSnapshotError as error:
            LOGGER.error("Inputs changed during the run; the outputs are not valid: %s", error)
            return EXIT_INPUT_CHANGED
    if module_export_failed:
        return EXIT_FAILURE
    # Every incomplete source has already been reported by its own error line.
    if incomplete:
        return EXIT_USAGE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
