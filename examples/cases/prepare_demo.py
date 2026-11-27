"""Project the public demo columns used in these cases and convert to Parquet."""

import argparse
import logging
from pathlib import Path
from stat import S_ISREG

from pyarrow import csv

from easyicu.io.data_converter import ConversionStatus, DataConverter
from easyicu.io.identity import (
    read_identity_csv_header,
    require_unique_keys,
    resolve_identity_columns,
)

from ._common import CaseInputError, data_directory

PROJECTIONS = {
    "miiv": {
        "hosp/patients": ["subject_id", "gender", "anchor_age", "anchor_year"],
        "hosp/admissions": ["subject_id", "hadm_id"],
        "icu/icustays": ["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
    },
    "eicu_demo": {
        "patient": ["patientunitstayid", "age", "gender", "unitdischargeoffset"]
    },
}
TABLE_KEYS = {
    "hosp/patients": ["subject_id"],
    "hosp/admissions": ["subject_id", "hadm_id"],
    "icu/icustays": ["stay_id"],
    "patient": ["patientunitstayid"],
}


def _reject_symlinks(path):
    path = path.absolute()
    if any(part.is_symlink() for part in (*reversed(path.parents), path)):
        raise CaseInputError("Symbolic links are forbidden in demo paths.")


def prepare(database, source, dest):
    _reject_symlinks(dest)
    if dest.exists():
        raise CaseInputError("The projection destination must be a new directory.")
    projection = PROJECTIONS[database]
    paths = {name: source / f"{name}.csv.gz" for name in projection}
    for path in paths.values():
        _reject_symlinks(path)
        info = path.lstat()
        if not S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise CaseInputError(
                "Expected regular files from an unpacked public demo archive."
            )
    tables = {}
    for name, path in paths.items():
        columns = projection[name]
        resolve_identity_columns(read_identity_csv_header(path), columns, table=name)
        table = csv.read_csv(
            path, convert_options=csv.ConvertOptions(include_columns=columns)
        )
        if not table.num_rows:
            raise CaseInputError("A required demo table is empty.")
        keys = TABLE_KEYS[name]
        require_unique_keys(table.select(keys).to_pandas(), keys, table=name)
        tables[f"{Path(name).name}.csv"] = table
    dest.mkdir(parents=True)
    for filename, table in tables.items():
        csv.write_csv(table, dest / filename)
    converter = DataConverter(data_path=dest, database=database, verbose=False)
    results = converter.convert_all(cluster_by_patient=False)
    if set(results) != set(tables) or any(
        result["status"] != ConversionStatus.COMPLETED for result in results.values()
    ):
        raise CaseInputError(
            "Demo conversion did not complete. Use a fresh destination to retry."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", choices=PROJECTIONS)
    parser.add_argument("source", type=data_directory)
    parser.add_argument("destination", type=data_directory)
    args = parser.parse_args(argv)
    previous_level = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        prepare(args.database, args.source, args.destination)
    except CaseInputError as exc:
        parser.exit(2, f"{exc}\n")
    except Exception as exc:
        parser.exit(
            2,
            f"Demo preparation failed ({type(exc).__name__}). Check the archive and destination.\n",
        )
    finally:
        logging.disable(previous_level)
    print("Public demo projection is ready.")


if __name__ == "__main__":
    main()
