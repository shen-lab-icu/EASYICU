"""Fixed, guard-safe refusals for confirmed scientific integrity failures."""

from .contracts import ToolResult

_ACTIONS = {
    "cohort_flow_mismatch": "Reconcile cohort counts with the executed analysis.",
    "definition_mismatch": "Rebuild or disclose the executed definition.",
    "aggregate_disclosure": "Remove unsafe content and regenerate guarded aggregates.",
    "analysis_leakage": "Remove leaking features and rerun the analysis.",
    "outcome_before_exposure": "Align exposure availability and outcome follow-up.",
    "unit_scale_mismatch": "Reconcile the reported units and effect scale.",
    "evidence_unavailable": "Re-record the selected evidence and render again.",
}


def refusal(rule: str, stage: str) -> ToolResult:
    rule = rule if rule in _ACTIONS else "evidence_unavailable"
    return ToolResult(
        status="error",
        error_code=(
            "scientific_review_unavailable"
            if rule == "evidence_unavailable"
            else "scientific_review_blocked"
        ),
        summary="Scientific review withheld publication.",
        data={
            "rule": rule,
            "section": stage
            if stage in ("manuscript", "export", "sandbox")
            else "results",
            "action": _ACTIONS[rule],
        },
    )
