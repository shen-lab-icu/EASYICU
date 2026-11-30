#!/usr/bin/env python3
"""CLI for the X46 projection-only pi run review report."""

import argparse
import json
from pathlib import Path

from easyicu.pi_engine.run_review_report import write_run_review_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write review_report.html (+ PDF).")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--no-pdf", action="store_true")
    a = p.parse_args(argv)
    r = write_run_review_report(a.run_dir, a.out, render_pdf=not a.no_pdf)
    ks = "run_id status guard_status payload_sha256 html_path pdf_path pdf_unavailable missing_inputs corrupt_inputs".split()
    print(json.dumps({k: getattr(r, k) for k in ks}, sort_keys=True))
    return 2 if r.guard_status == "blocked" or "run_dir" in r.missing_inputs else 0


if __name__ == "__main__":
    raise SystemExit(main())
