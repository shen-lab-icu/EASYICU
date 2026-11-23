from dataclasses import asdict

from easyicu.research_agent.authority.manuscript_claim_policy import expand_scientific_claim_tokens
from easyicu.research_agent.authority.scientific_claims import ScientificClaim
from easyicu.research_agent.reporting.manuscript_finding_classes import classify_finding
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality


_CODE = "MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE"


def _cross_references(writer_sentence=""):
    claim = ScientificClaim(
        step_id="estimate",
        evidence_id="aggregate_result",
        claim_id="primary_effect",
        claim_type="association",
        status="supported",
        analysis_role="primary",
        population="the complete-case records under observation at the landmark",
        estimand="odds ratio; cluster robust Wald interval; noncausal association",
        direction="positive",
        exposure="sensor reading",
        outcome="recorded event",
    )
    scaffold = (
        "## Results\n\n### Complete-case sensitivity analysis\n\n"
        f"## Discussion\n\n{claim.placeholder}\n{writer_sentence}\n"
    )
    expanded = expand_scientific_claim_tokens(
        scaffold,
        resolve_claim={claim.claim_ref: claim}.get,
        current_evidence_ids={claim.evidence_id},
    )
    audit = audit_manuscript_quality(expanded.scaffold, require_administrative_sections=False)
    return [finding for finding in audit.findings if finding.code == _CODE]


def test_registered_primary_claim_can_name_complete_case_records():
    assert _cross_references() == []


def test_writer_reference_to_missing_complete_case_results_is_blocking():
    sentence = "The complete-case results were similar to the primary findings."
    findings = _cross_references(sentence)
    assert [finding.excerpts for finding in findings] == [(sentence,)]
    (finding,) = findings
    assert (finding.section, finding.severity) == ("Discussion", "error")
    classification = classify_finding(finding.code, asdict(finding))
    assert classification.finding_class == "integrity"
    assert classification.blocking
