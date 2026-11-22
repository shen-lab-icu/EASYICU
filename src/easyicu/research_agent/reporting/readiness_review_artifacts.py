"""Claim-ledger extraction and author review note rendering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from easyicu.synthetic_source_provenance import mark_report
from ..authority.evidence_store import EvidenceStore
from ..gates.visual_qa_classes import is_layout_only_visual_qa_finding
from ..schema import ValidationFinding
from .completion import count_missing_evidence_markers as _count_missing_evidence_markers
from .manuscript_state import read_manuscript_state


_MARKDOWN_LINK_TARGET_RE = re.compile(
    r"\[[^\]\r\n]+\]\(\s*(?:<(?P<angle>[^>\r\n]+)>|"
    r"(?P<bare>[^\s)\r\n]+))(?:\s+(?:\"[^\"\r\n]*\"|"
    r"'[^'\r\n]*'|\([^()\r\n]*\)))?\s*\)"
)


def _current_evidence_href_owners(
    *,
    evidence: EvidenceStore,
    per_step_records: Optional[Sequence[Mapping[str, Any]]],
) -> Dict[str, set[str]]:
    """Return exact href spellings mapped to current evidence owners.

    Markdown labels are presentation text and never carry authority.  A target
    can bind only through an exact current evidence ID, published alias, or
    stored relative path.  Sets deliberately retain collisions so callers can
    fail closed rather than silently apply direct-ID or first-write priority.
    """

    records = evidence.current_verified_records(per_step_records)
    current_ids = {record.evidence_id for record in records}
    owners: Dict[str, set[str]] = {}

    def add(target: str, evidence_id: str) -> None:
        normalized = str(target or "").strip()
        if normalized:
            owners.setdefault(normalized, set()).add(evidence_id)

    for record in records:
        add(record.evidence_id, record.evidence_id)
        add(f"evidence/{record.evidence_id}", record.evidence_id)
        add(record.relative_path, record.evidence_id)
    for alias, evidence_id in evidence.aliases().items():
        if evidence_id not in current_ids:
            continue
        add(alias, evidence_id)
        if "/" not in alias and "\\" not in alias:
            add(f"evidence/{alias}", evidence_id)
    return owners


def _markdown_link_targets(text: str) -> List[str]:
    return [
        str(match.group("angle") or match.group("bare") or "").strip()
        for match in _MARKDOWN_LINK_TARGET_RE.finditer(text)
    ]


def _extract_claim_ledger_rows(
    *,
    manuscript_path: Path,
    gates: Dict[str, Any],
    evidence: EvidenceStore,
    per_step_records: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, str]]:
    if not manuscript_path.exists():
        return [
            {
                "claim_id": "claim_000",
                "claim_text": "",
                "evidence_refs": "",
                "status": "not_generated",
                "note": "No manuscript file was produced.",
            }
        ]
    text = manuscript_path.read_text(encoding="utf-8", errors="replace")
    not_generated = read_manuscript_state(text)
    if not_generated is not None:
        return [
            {
                "claim_id": "claim_000",
                "claim_text": "Formal manuscript was not generated.",
                "evidence_refs": "",
                "status": "diagnostic_only",
                "note": (
                    "Manuscript was not generated "
                    f"({not_generated.kind}: {not_generated.reason_code})."
                ),
            }
        ]
    href_owners = _current_evidence_href_owners(
        evidence=evidence,
        per_step_records=per_step_records,
    )
    rows: List[Dict[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("|"):
            continue
        link_targets = _markdown_link_targets(stripped)
        evidence_refs: List[str] = []
        unresolved_targets: List[str] = []
        for target in link_targets:
            owners = href_owners.get(target, set())
            if len(owners) == 1:
                evidence_refs.append(next(iter(owners)))
            else:
                unresolved_targets.append(target)
        missing = _count_missing_evidence_markers(stripped)
        if not link_targets and not missing:
            continue
        notes: List[str] = []
        if missing:
            notes.append("Unresolved evidence marker present.")
        if unresolved_targets:
            notes.append(
                "Unresolved or ambiguous evidence href(s): "
                + ";".join(unresolved_targets)
            )
        rows.append(
            {
                "claim_id": f"claim_{len(rows) + 1:03d}",
                "claim_text": re.sub(r"\s+", " ", stripped)[:1000],
                "evidence_refs": ";".join(evidence_refs),
                "status": (
                    "missing_evidence" if missing or unresolved_targets else "bound"
                ),
                "note": " ".join(notes),
            }
        )
    if not rows:
        rows.append(
            {
                "claim_id": "claim_000",
                "claim_text": "",
                "evidence_refs": "",
                "status": "empty",
                "note": (
                    "No evidence-bound claims were detected; manuscript_ready="
                    + str(bool(gates.get("manuscript_ready")))
                ),
            }
        )
    for leak in gates.get("blocked_outcome_leaks") or []:
        rows.append(
            {
                "claim_id": f"claim_{len(rows) + 1:03d}",
                "claim_text": re.sub(r"\s+", " ", str(leak))[:1000],
                "evidence_refs": "",
                "status": "blocked_outcome_leak",
                "note": "Outcome linkage was blocked by a run gate, so this manuscript inference is not authorized.",
            }
        )
    return rows


def _render_author_review_note(
    *,
    status: str,
    gates: Dict[str, Any],
    findings: Sequence[ValidationFinding],
    per_step_records: Sequence[Dict[str, Any]],
) -> str:
    lines = [
        "# Author review note",
        "",
        f"- Status: `{status}`",
        f"- execution_complete: `{gates['execution_complete']}`",
        f"- evidence_complete: `{gates['evidence_complete']}`",
        f"- numeric_verified: `{gates['numeric_verified']}`",
        f"- analysis_validated: `{gates['analysis_validated']}`",
        f"- manuscript_ready: `{gates['manuscript_ready']}`",
        f"- display_suite_complete: `{gates.get('display_suite_complete')}`",
        "- primary_publication_figure_contracts: "
        f"`{gates.get('display_primary_publication_figure_contract_count')}`",
        "- supporting_figure_contracts: "
        f"`{gates.get('display_supporting_figure_contract_count')}`",
        f"- publication_ready: `{gates['publication_ready']}`",
        "- administrative_metadata_verified: "
        f"`{gates.get('administrative_metadata_verified')}`",
        f"- submission_ready: `{gates.get('submission_ready')}`",
        "",
    ]
    superseded_error_keys = {
        (str(item.get("validator") or ""), str(item.get("message") or ""))
        for item in (gates.get("superseded_errors") or [])
        if isinstance(item, dict)
    }
    failed_steps = gates.get("failed_steps") or []
    missing_steps = gates.get("missing_steps") or []
    if gates.get("optional_render_failures"):
        lines.extend(["## Optional figure limitations", ""])
        lines.extend(item["message"] for item in gates["optional_render_failures"])
    if failed_steps or missing_steps:
        lines.extend(["## Blocking step issues", ""])
        for item in failed_steps:
            lines.append(f"- `{item.get('step_id')}` status `{item.get('status')}`")
        for step_id in missing_steps:
            lines.append(f"- `{step_id}` missing execution record")
    if gates.get("blocked_outcome_step_ids") or gates.get("blocked_outcome_leaks"):
        lines.extend(["", "## Blocked outcome gate", ""])
        for step_id in gates.get("blocked_outcome_step_ids") or []:
            lines.append(f"- `{step_id}` blocked outcome linkage or tabulation.")
        for leak in gates.get("blocked_outcome_leaks") or []:
            lines.append(f"- Manuscript leak: {str(leak)[:240]}")
        lines.append("")
    if gates.get("display_suite_errors"):
        lines.extend(["", "## Display suite gate", ""])
        for error in gates.get("display_suite_errors") or []:
            lines.append(f"- {error}")
        lines.append("")
    if gates.get("manuscript_text_errors"):
        lines.extend(["", "## Manuscript text gate", ""])
        for error in gates.get("manuscript_text_errors") or []:
            lines.append(f"- {error}")
        lines.append("")
    if gates.get("manuscript_draft_with_open_items") and gates.get("manuscript_open_editorial_items"):
        lines.extend(["", "## Open editorial items for researcher completion", ""])
        for item in gates.get("manuscript_open_editorial_items") or []:
            lines.append(f"- `{item.get('code')}` ({item.get('section')}): {item.get('instruction')}")
        lines.append("")
    error_findings = [
        f
        for f in findings
        if f.severity == "error"
        and not is_layout_only_visual_qa_finding(f)
        and (str(f.validator or ""), str(f.message or "")) not in superseded_error_keys
    ]
    superseded_error_findings = [
        f
        for f in findings
        if f.severity == "error"
        and (str(f.validator or ""), str(f.message or "")) in superseded_error_keys
    ]
    if error_findings:
        lines.extend(["## Blocking findings", ""])
        for finding in error_findings:
            lines.append(f"- `{finding.validator}`: {finding.message}")
        lines.append("")
    if superseded_error_findings:
        lines.extend(
            [
                "## Superseded findings",
                "",
                "These findings are retained in the manifest audit trail but do "
                "not block the current readiness gates.",
                "",
            ]
        )
        for finding in superseded_error_findings:
            lines.append(f"- `{finding.validator}`: {finding.message}")
        lines.append("")
    manuscript_text_errors = gates.get("manuscript_text_errors") or []
    if (
        not error_findings
        and not failed_steps
        and not missing_steps
        and not manuscript_text_errors
    ):
        lines.extend(
            [
                "## Review",
                "",
                "No blocking gate failures were detected. Use `manuscript_ready.md` "
                "as the formal draft if present.",
                "",
            ]
        )
    lines.extend(["## Step status", ""])
    for record in per_step_records:
        step_id = record.get("step_id", "")
        if step_id == "00_probe":
            continue
        lines.append(f"- `{step_id}`: `{record.get('status', '?')}`")
    lines.append("")
    return mark_report("\n".join(lines))
