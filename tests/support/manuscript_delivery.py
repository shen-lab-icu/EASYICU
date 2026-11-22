"""Expectations and synthetic sources for manuscript delivery tests."""

from contextlib import contextmanager
from hashlib import sha256
import json

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError
from easyicu.research_agent.contracts.product_files import EMPTY_BIBTEX
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision


def draft_outcome(items, *, serialized=False):
    codes = list(dict.fromkeys(item["code"] for item in items))
    assert codes
    return {
        "status": "draft_with_open_items",
        "reason_code": None,
        "reason_codes": codes if serialized else tuple(codes),
    }


@contextmanager
def assert_integrity_stop(run_dir, code):
    with pytest.raises(EvidenceEnforcementError, match=code) as exc:
        yield
    receipt = json.loads((run_dir / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "non_repairable"
    assert "delivered_with_open_items" not in receipt
    stop = receipt["integrity_stop"]
    assert stop["reason_codes"] == exc.value.detail["reason_codes"] == [code]
    assert stop["forward_action"] == exc.value.detail["forward_action"]
    assert stop["forward_action"]


def synthetic_context_literature(question):
    return LiteratureBundle(
        research_question=question,
        citations=[CitationRecord(
            key="synth_context", title="Reporting synthetic observational studies",
            authors=["Synthetic, A."], year="2025", venue="Journal of Synthetic Methods",
            doi="10.1000/synthetic.context",
        )],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key="synth_context", source="synthetic", disposition="include",
            evidence_role="related_context", rationale="Synthetic background for a fixture.",
        )],
    )


def record_synthetic_draft_render(run_dir, *, bibliography: str = EMPTY_BIBTEX):
    """Supply the completed renderer artifacts for tests that stop at binding."""
    bound = (run_dir / "manuscript_scaffold_bound.md").read_bytes()
    artifacts = {
        "pdf": ("manuscript_scaffold.pdf", b"%PDF-1.4\n% DRAFT WATERMARK\n%%EOF\n"),
        "source": (
            "manuscript_scaffold.tex",
            b"\\documentclass{article}\\begin{document}Synthetic Draft\\end{document}\n",
        ),
        "bibliography": ("manuscript_scaffold.bib", bibliography.encode("utf-8")),
        "audit_appendix": ("manuscript_audit_appendix.md", b"# Synthetic draft audit\n"),
    }
    for name, content in artifacts.values():
        (run_dir / name).write_bytes(content)
    (run_dir / "manuscript_pdf_receipt.json").write_text(json.dumps({
        "schema_version": "easyicu.manuscript_pdf_receipt.v1",
        "status": "rendered",
        "draft_watermark": True,
        "bound_manuscript_sha256": sha256(bound).hexdigest(),
        "security": {
            "network_allowed": False,
            "shell_escape_allowed": False,
            "untrusted_input_mode": True,
        },
        **{
            role: {"name": name, "sha256": sha256(content).hexdigest(), "bytes": len(content)}
            for role, (name, content) in artifacts.items()
        },
    }), encoding="utf-8")
