"""Assemble the existing numeric reader, exact-plan tables and cited metadata.

This is a display projection, not a Writer, statistical executor or literature
review. Callers supply current evidence membership and source-bound inputs.
"""

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..literature import LiteratureBundle, manuscript_citable_records
from ..bibliographic_metadata import complete_missing_authors
from ..schema import AnalysisPlan, EvidenceRecord
from .manuscript_provenance import ManuscriptProvenanceError, build_manuscript_provenance
from .manuscript_tables import ManuscriptTableProjectionError, build_manuscript_tables
from .manuscript_figures import (
    ManuscriptFigureProjectionError, build_manuscript_figures, project_figure_reader_labels,
    reader_figure_text,
)
from .manuscript_finding_classes import editorial_open_item_instruction
from .manuscript_labels import (
    CJK_READER_LABEL, MISSING_CATEGORY_DEFINITION, UNREGISTERED_READER_CODE, ReaderLabelFinding,
    audit_reader_display_labels, paper_language_display_labels,
)
from .manuscript_method_facts import category_definition_facts, displayed_stratification_variables
from .manuscript_surface import strip_hash_notes


class ManuscriptRegisteredLabelLeak(ManuscriptProvenanceError):
    """Reader delivery attempted to expose a code with a registered display label."""

    def __init__(self, findings: Sequence[ReaderLabelFinding]):
        self.findings = tuple(findings)
        if any(finding.code == CJK_READER_LABEL for finding in findings):
            super().__init__("English reader displays contain unresolved CJK labels.")
        elif any(finding.code == UNREGISTERED_READER_CODE for finding in findings):
            super().__init__("Reader content exposes codes without a registered display label.")
        else:
            super().__init__("Reader content exposes codes with a registered display label.")


def project_and_audit_reader_displays(
    manuscript: str,
    *,
    plan: AnalysisPlan | None,
    context: Any,
    records: Sequence[EvidenceRecord],
    run_dir: Path,
    language: str,
):
    """Project the same exhibits for interactive readers, PDF and delivery checks."""
    tables = build_manuscript_tables(
        plan=plan, evidence_records=records, run_dir=run_dir, context=context, language=language,
    ) if plan is not None else ()
    gallery = build_manuscript_figures(evidence_records=records, run_dir=run_dir, language=language)
    gallery = project_figure_reader_labels(gallery, context=context, plan=plan, language=language)
    labels = paper_language_display_labels(
        context, plan.display_labels if plan else {}, language=language, include_unlabeled=True,
    )
    group_scopes = tuple(table.group_variable for table in tables if table.group_variable)
    primary = getattr(context, "primary_exposure", None)
    if primary:
        group_scopes = (*group_scopes, primary)
    findings = audit_reader_display_labels(
        manuscript, labels, context=context, tables=tables, group_scopes=group_scopes,
        figure_captions=(
            *(figure.caption for figure in gallery.figures),
            *(note["text"] for note in gallery.context_notes),
        ),
        figure_labels=reader_figure_text(gallery.figures, records, run_dir, labels),
        language=language,
    )
    _, gaps = category_definition_facts(
        context=context, source=None, tables=tables, display_labels=labels, language=language,
        distribution_groups=displayed_stratification_variables(plan, context, records),
    )
    return tables, gallery, (*findings, *(
        ReaderLabelFinding("Methods", key, MISSING_CATEGORY_DEFINITION) for key in gaps
    ))


def refresh_reader_bibliography(payload: Any) -> Any:
    """Project verified missing author metadata without rewriting a saved reader.

    Existing reference membership, manuscript digests, claims, numbers and
    publication permissions are unchanged. This is not literature admission.
    """
    if not isinstance(payload, Mapping) or payload.get("schema_version") != "easyicu.manuscript-provenance/1":
        return payload
    references = payload.get("references")
    if not isinstance(references, list):
        return payload
    projected = []
    for row in references:
        if not isinstance(row, Mapping):
            projected.append(row)
            continue
        reference, receipt = complete_missing_authors(row)
        if receipt is not None:
            reference["metadata_source"] = receipt
        projected.append(reference)
    return {**payload, "references": projected}


def build_manuscript_reader(
    *,
    manuscript: str,
    evidence: Any,
    plan: AnalysisPlan | None = None,
    literature: LiteratureBundle | None = None,
    evidence_records: Sequence[EvidenceRecord] | None = None,
    binding_map: Mapping | None = None,
    untraced_numerics: Sequence[str] | None = None,
    context: Any = None,
    language: str = "en",
) -> dict[str, Any]:
    """Keep source numbers unchanged and order references by first citation."""

    payload = build_manuscript_provenance(
        manuscript=manuscript, evidence=evidence, binding_map=binding_map,
    )
    from easyicu.synthetic_source_provenance import report_disclosure
    payload.update(report_disclosure(manuscript))
    # Keep the binder's negative result as well as its successful links. A
    # reconstructed legacy reader cannot certify that every number was bound.
    payload["number_binding"] = {
        "status": "recorded" if untraced_numerics is not None else "unavailable",
        "untraced": list(untraced_numerics or ()),
    }
    try:
        tables, gallery, label_findings = project_and_audit_reader_displays(
            manuscript, plan=plan, context=context,
            records=evidence.records() if evidence_records is None else evidence_records,
            run_dir=evidence.root, language=language,
        )
    except (ManuscriptTableProjectionError, ManuscriptFigureProjectionError) as exc:
        raise ManuscriptProvenanceError(str(exc)) from exc
    if any(finding.blocking for finding in label_findings):
        raise ManuscriptRegisteredLabelLeak(label_findings)
    if label_findings:
        payload["reader_label_findings"] = [
            {"code": finding.code, "surface": finding.surface, "finding_class": "editorial",
             "instruction": editorial_open_item_instruction(finding.code)}
            for finding in label_findings
        ]
    payload["tables"] = [
        {"label": f"Table {index}", "caption": table.caption, "columns": table.columns,
         "rows": table.rows, "notes": strip_hash_notes(table.notes)[0], "source_sha256": table.source_sha256}
        for index, table in enumerate(tables, 1)
    ]
    payload["figure_context"] = list(gallery.context_notes)
    references = []
    if literature is not None:
        records = manuscript_citable_records(literature)
        by_key = {record.key: record for record in records}
        if len(by_key) != len(records):
            raise ManuscriptProvenanceError("Ambiguous manuscript citation identity")
        keys = dict.fromkeys(
            key for block in re.findall(r"\[@[^\[\]\n]+\]", manuscript)
            for key in re.findall(r"@([A-Za-z0-9_.:-]+)", block)
        )
        for number, key in enumerate(keys, 1):
            if key not in by_key:
                raise ManuscriptProvenanceError(f"Manuscript citation is not citable: {key}")
            reference, metadata_source = complete_missing_authors(by_key[key].model_dump(mode="json"))
            if metadata_source is not None:
                reference["metadata_source"] = metadata_source
            references.append({"number": number, **reference})
    payload["references"] = references
    return payload
