"""Reject blocking UI clusters absent from the accepted sweep baseline."""

import json
import os
from pathlib import Path

from tests.ui_sweep import artifacts, ledger


def load_baseline(path):
    result = {}
    rows = artifacts.decode(artifacts.artifact(path).read_text(encoding="utf-8"))
    if type(rows) is not list:
        raise ValueError("baseline must be a list")
    for screen, check, selector, count in rows:
        key = (screen, check, selector)
        selectors = selector.split(" · ")
        if (
            screen not in artifacts.SCREENS
            or check not in artifacts.BLOCKING | {artifacts.AXE}
            or selectors != sorted({ledger.normalize(s) for s in selectors})
            or type(count) is not int
            or count <= 0
            or key in result
        ):
            raise ValueError("invalid baseline cluster")
        result[key] = count
    return result


def main(argv=None):
    parser = artifacts.cli(__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args(argv)
    path = Path(os.path.abspath(args.baseline))
    try:
        _, _, rows = artifacts.load_sweep(args.sweep_dir)
        blocking = ledger.clusters(filter(ledger.blocking, rows))
        current = {key: len(group) for key, group in blocking.items()}
        if args.write_baseline:
            artifacts.artifact(path, optional=True)
            entries = [json.dumps([*key, n]) for key, n in current.items()]
            path.write_text("[\n  " + ",\n  ".join(entries) + "\n]\n", encoding="utf-8")
            return 0
        baseline = load_baseline(path)
    except artifacts.INPUT_ERRORS:
        parser.error("invalid baseline or incomplete sweep artifacts")
    introduced = current.keys() - baseline.keys()
    for screen, check, selector in sorted(introduced):
        print(f"New blocking cluster: {screen} {check} ({selector})")
    print(
        f"{len(current)} blocking clusters, {len(introduced)} new, {len(baseline.keys() - current.keys())} cleared"
    )
    return int(bool(introduced))


if __name__ == "__main__":
    raise SystemExit(main())
