"""Group sweep findings and print Markdown issue ledger rows."""

import hashlib
import json
import re
from collections import defaultdict

from tests.ui_sweep.artifacts import AXE, BLOCKING, INPUT_ERRORS, cli, load_sweep


def normalize(selector):
    selector = re.sub(r"\[([\w-]+)[^\]]*\]", r"[\1]", selector)
    selector = re.sub(r":nth-(?:last-)?(?:child|of-type)\(\d+\)", "", selector)

    # IDs containing generated numbers, hashes, or known seeded prefixes are
    # unstable in their entirety; keep the surrounding tag and classes.
    def stable_id(match):
        name = match.group()[1:]
        generated = (
            any(c.isdigit() for c in name)
            or re.fullmatch(r"[a-fA-F]{12,}", name)
            or name.startswith(("pi_synth_", "draft_"))
        )
        return "#*" if generated else match.group()

    selector = re.sub(r"#[\w-]+", stable_id, selector)
    selector = re.sub(r" *([>+~,]) *", r"\1", " ".join(selector.split()))
    return (
        selector if re.fullmatch(r"[\w.\-#*: +~>,()\[\]]+", selector) else "(omitted)"
    )


def clusters(rows):
    grouped = defaultdict(list)
    for row in rows:
        selector = " · ".join(sorted({normalize(s) for s in row["selectors"]})) or "-"
        grouped[row["screen"], row["check"], selector].append(row)
    return dict(sorted(grouped.items()))


def blocking(row):
    return row["check"] in BLOCKING or (
        row["check"] == AXE and row["severity"] == "critical"
    )


def main():
    parser = cli(__doc__)
    args = parser.parse_args()
    try:
        _, _, rows = load_sweep(args.sweep_dir)
    except INPUT_ERRORS:
        parser.error("invalid or incomplete sweep artifacts")
    for key, members in clusters(rows).items():
        screen, check, selector = key
        issue = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]
        priority = "P1" if any(map(blocking, members)) else "P2"
        evidence = ", ".join(
            f"`{p}`" for p in sorted({r["screenshot"] for r in members})
        )
        print(
            f"| UI-{issue} | {screen} {check} (`{selector}`) | {priority} | lane E | {screen} | open | {evidence} |"
        )


if __name__ == "__main__":
    main()
