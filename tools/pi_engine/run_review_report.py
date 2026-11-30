#!/usr/bin/env python3
"""CLI for the X46 projection-only pi run review report."""

import argparse

from easyicu.pi_engine.run_review_report import write_run_review_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--no-pdf", action="store_true")
    a = p.parse_args(argv)
    r = write_run_review_report(a.run_dir, a.out, render_pdf=not a.no_pdf)
    ks = "status guard_status payload_sha256 pdf_unavailable missing_inputs corrupt_inputs".split()
    print(r.model_dump_json(include=set(ks)))
    return 0 if r.html_path and "run_dir" not in r.missing_inputs else 2


if __name__ == "__main__":
    raise SystemExit(main())
