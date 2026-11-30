import argparse
import csv
from pathlib import Path


def check_worksheet(path: Path) -> int:
    column = "plain_language_definition"
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source, strict=True)
        header = next(rows, [])
        if header.count(column) != 1:
            raise ValueError(f"Expected one {column} column.")
        definition = header.index(column)
        count = 0
        for count, row in enumerate(rows, start=1):
            if len(row) != len(header):
                raise ValueError("Worksheet row does not match the header.")
            if not row[definition].strip():
                raise ValueError(f"Blank {column}.")
    if count == 0:
        raise ValueError("Worksheet has no data rows.")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check worksheet definitions.")
    parser.add_argument("worksheet", type=Path)
    try:
        count = check_worksheet(parser.parse_args().worksheet)
    except (OSError, UnicodeError, csv.Error):
        parser.exit(1, "Cannot read worksheet as UTF-8 CSV.\n")
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(f"Worksheet definitions checked: {count}")
