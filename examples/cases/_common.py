"""Shared loading and reporting for the public-demo examples."""

import argparse
import logging
from pathlib import Path
import warnings

from pandas.api.types import is_bool_dtype, is_numeric_dtype

from easyicu import load_concepts
from easyicu.api import get_all_patient_ids
from easyicu.concept.definition_identity import resolve_definition_id

MIN_CELL = 10
DEFINITION_VERSION = "v1"


class CaseInputError(ValueError):
    """An input problem with a message safe to show on the console."""


def data_directory(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("the demo data root must be a nonempty path")
    try:
        return Path(value).expanduser()
    except RuntimeError:
        raise argparse.ArgumentTypeError(
            "the demo path has an unknown home directory"
        ) from None


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-root",
        type=data_directory,
        required=True,
        help="Parent of the prepared miiv and (for validation) eicu_demo directories.",
    )
    return parser


def run_case(parser, analyze, argv=None):
    args = parser.parse_args(argv)
    previous_level = logging.root.manager.disable
    try:
        # Keep the console limited to the example's aggregate report.
        logging.disable(logging.CRITICAL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            analyze(args.data_root)
    except CaseInputError as exc:
        parser.exit(2, f"{exc}\n")
    except Exception as exc:
        parser.exit(
            2, f"Analysis failed ({type(exc).__name__}). Check the demo setup.\n"
        )
    finally:
        logging.disable(previous_level)


def stay_concepts(root, database, names):
    """Keep the stay universe, including stays with missing concept values."""
    path = root / database
    if not (path / "conversion_manifest.json").is_file():
        raise CaseInputError(
            f"Prepare the {database} demo directory with the converter first."
        )
    ids, id_col = get_all_patient_ids(path, database=database)
    if not ids:
        raise CaseInputError(f"The {database} demo has no ICU stays.")
    values = load_concepts(
        names,
        database=database,
        data_path=path,
        verbose=False,
        definition_versions=dict.fromkeys(names, DEFINITION_VERSION),
    )
    if not {id_col, *names}.issubset(values.columns):
        raise CaseInputError(
            f"Required concepts are unavailable in the {database} demo."
        )
    if values[id_col].duplicated().any():
        raise CaseInputError(
            f"The {database} demo did not return one row per ICU stay."
        )
    return values.set_index(id_col).reindex(ids)[names].reset_index(drop=True)


def definitions(*names):
    return ", ".join(
        resolve_definition_id(name, version=DEFINITION_VERSION) for name in names
    )


def count(n):
    """Suppress small cells and round retained counts to the nearest ten."""
    return (
        f"<{MIN_CELL}"
        if n < MIN_CELL
        else str((n + MIN_CELL // 2) // MIN_CELL * MIN_CELL)
    )


def supported_counts(*counts):
    return all(n >= MIN_CELL for n in counts)


def valid_los(frame):
    # Compare directly with infinity so positive finite durations alone pass.
    return frame["los_icu"].gt(0) & frame["los_icu"].lt(float("inf"))


def valid_age(frame, minimum):
    age = frame["age"]
    if not is_numeric_dtype(age) or is_bool_dtype(age):
        raise CaseInputError("The age concept must contain numeric years.")
    return age.ge(minimum) & age.lt(float("inf"))
