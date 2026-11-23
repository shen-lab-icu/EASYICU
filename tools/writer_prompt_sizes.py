#!/usr/bin/env python3
"""Read Writer request size receipts or reconstruct first drafts from saved inputs offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from easyicu.research_agent.agents.reporting import WriterAgent
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.planning.cohort_contract import cohort_concept_id_scope, sealed_cohort_concept_ids
from easyicu.research_agent.reporting.manuscript_literature import render_writer_literature_digest
from easyicu.research_agent.reporting.manuscript_sections import _leading_with_analyzed_population, manuscript_section_specs
from easyicu.research_agent.reporting.writer_stop import WRITER_REQUEST_RECEIPTS
from easyicu.research_agent.research_context.typed import parse_research_context_json
from easyicu.research_agent.schema import AnalysisPlan

_MAX_ARTIFACT_BYTES = 32_000_000
_EVIDENCE = re.compile(r"\{evidence:([^{}\s]+)\}")
_COMPONENTS = {"evidence", "context", "literature", "instructions", "other"}


def _read(run: Path, name: str) -> str:
    # Read only named manuscript transport inputs and aggregate receipt metadata.
    path = run / name
    if path.resolve() != path or not path.is_file():
        return ""
    with path.open(encoding="utf-8") as stream:
        value = stream.read(_MAX_ARTIFACT_BYTES + 1)
    if len(value.encode()) > _MAX_ARTIFACT_BYTES:
        raise ValueError("Writer artifact exceeds reconstruction limit")
    return value


def _json(run: Path, name: str, default: Any):
    raw = _read(run, name)
    return json.loads(raw) if raw else default


def _evidence_menu(run: Path, digest: str, scaffold: str) -> tuple[str, ...]:
    aliases = _json(run, "evidence/evidence_aliases.json", {})
    claims = _json(run, "evidence/numeric_claims.json", {})
    if not isinstance(aliases, dict) or not isinstance(claims, (list, dict)):
        raise ValueError("Invalid saved evidence menu metadata")
    rows = claims if isinstance(claims, list) else claims.get("claims", [])
    preferred = (
        "table_one", "cohort_summary", "research_context", "outcome_incidence", "outcome_rate",
        "mortality_rate", "primary_association", "multiple_testing_report", "fairness_subgroups",
        "literature_prisma", "causal_audit_report", "causal_audit_summary", "reporting_checklist",
        "publication_figure_contract",
    )
    return tuple(dict.fromkeys((
        *(name for name in preferred if name in aliases),
        *(name for name in sorted(aliases) if re.match(r"^\d{2}[_-]", name)),
        *(_EVIDENCE.findall(digest)),
        *(_EVIDENCE.findall(scaffold)),
        *(row["evidence_id"] for row in rows if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)),
    )))


def _reconstruct(run: Path) -> list[dict]:
    """Estimate initial section requests from aggregate artifacts with today's builders."""
    context_raw = _read(run, "research_context.json")
    plan_raw = _read(run, "analysis_plan.json")
    digest = _read(run, "writer_evidence_digest.md")
    if not context_raw or not plan_raw or not digest:
        return []
    context = parse_research_context_json(context_raw)
    try:
        with cohort_concept_id_scope(sealed_cohort_concept_ids(context)):
            plan = AnalysisPlan.model_validate_json(plan_raw)
    except ValueError:
        plan = None  # Saved plans can predate the current typed schema.
    raw_literature = _read(run, "preplan_literature_bundle.json")
    literature = LiteratureBundle.model_validate_json(raw_literature) if raw_literature else None
    scaffold = _read(run, "manuscript_scaffold.md")
    manifest = _json(run, "manifest.json", {})
    if not isinstance(manifest, dict):
        raise ValueError("Invalid saved run manifest")
    language = manifest.get("run_language") or manifest.get("manuscript_language") or "en"
    writer = WriterAgent(None, language=language)
    common = {
        "context": context, "analysis_plan": plan, "evidence_digest": digest,
        "literature_digest": render_writer_literature_digest(literature, plan=plan),
        "evidence_ids": _evidence_menu(run, digest, scaffold),
        "reader_display_labels": plan.display_labels if plan else None,
    }
    call = _leading_with_analyzed_population(writer._build_section_request, common)
    receipts = []
    for spec in manuscript_section_specs(plan):
        _, first = call(section_name=spec.section_name, instruction=spec.instruction, **common)
        receipts.append(first)
        if writer._request_budget_overflow(first)[0] is not None:
            _, retry = call(
                section_name=spec.section_name, instruction=spec.instruction,
                compact_for_prompt_budget=True, **common,
            )
            retry["fallback"] = writer._request_budget_overflow(retry)[0] is not None
            receipts.append(retry)
    return receipts


def request_sizes(run: Path, *, reconstruct: bool = False) -> tuple[str, list[dict]]:
    run = run.expanduser().resolve()
    if not reconstruct and (raw := _read(run, WRITER_REQUEST_RECEIPTS)):
        rows = json.loads(raw)
        if not isinstance(rows, list) or not all(_valid_receipt(row) for row in rows):
            raise ValueError("Invalid Writer request size receipt")
        return "recorded", rows
    return "reconstructed", _reconstruct(run)


def _valid_receipt(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    sizes = row.get("section_bytes")
    return (
        isinstance(row.get("section"), str)
        and type(row.get("compacted")) is bool and type(row.get("fallback")) is bool
        and type(row.get("prompt_bytes")) is int and type(row.get("ceiling_bytes")) is int
        and row["ceiling_bytes"] > 0 and isinstance(sizes, dict) and sizes.keys() == _COMPONENTS
        and all(type(size) is int and size >= 0 for size in sizes.values())
        and sum(sizes.values()) == row["prompt_bytes"]
    )


def _status(receipts: list[dict]) -> str:
    if not receipts:
        return "unavailable"
    size = max(row["prompt_bytes"] for row in receipts)
    rounded = (size + 5) // 10 * 10
    compacted = any(row["compacted"] for row in receipts)
    fallback = any(row["fallback"] for row in receipts)
    return f"{rounded} bytes (compacted={str(compacted).lower()}, fallback={str(fallback).lower()})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="+", type=Path, help="Run directories, reported in argument order")
    parser.add_argument("--reconstruct", action="store_true", help="Ignore any saved size receipt")
    args = parser.parse_args()
    unavailable = False
    for run in args.run_dir:
        try:
            source, receipts = request_sizes(run, reconstruct=args.reconstruct)
        except (OSError, ValueError, KeyError, TypeError):
            source, receipts = "unavailable", []
        abstract = [row for row in receipts if row["section"].casefold() == "abstract"]
        unavailable |= not receipts
        print(f"{source} | Abstract {_status(abstract)} | max {_status(receipts)}")
    return int(unavailable)


if __name__ == "__main__":
    raise SystemExit(main())
