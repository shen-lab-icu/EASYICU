"""Every finding routed to plan revision declares how its repair is authorised (0.1.5).

A finding whose repair needs a new step must carry a scope the revision guard
admits, or the Planner follows the finding and is refused (Dev9 E1).  The
registry lists every revision-routed code once; a new code fails here until it
is decided.
"""

from __future__ import annotations

import re
from pathlib import Path

from easyicu.research_agent.planning import revision_authority_registry as registry
from easyicu.research_agent.planning.scientific_review import remediation_route_for_finding
from easyicu.research_agent.contracts.analysis_design import PlanScientificFinding

ROOT = Path(__file__).resolve().parents[3] / "src" / "easyicu"
REVIEW = (ROOT / "research_agent/planning/scientific_review.py").read_text(encoding="utf-8")
READINESS = (ROOT / "research_agent/planning/publication_readiness.py").read_text(encoding="utf-8")
GUARD = (ROOT / "webserver/research_plan_revision.py").read_text(encoding="utf-8")
CODE = re.compile(r'"([A-Z][A-Z0-9_]{11,})"')


def _revision_routed_codes() -> set[str]:
    codes: set[str] = set()
    for match in re.finditer(r"PlanScientificFinding\(", REVIEW):
        depth, end = 1, match.end()
        while depth and end < len(REVIEW):
            depth += {"(": 1, ")": -1}.get(REVIEW[end], 0)
            end += 1
        block = REVIEW[match.end():end]
        head = block.split("severity=", 1)[0]
        explicit = re.search(r'remediation_route="([a-z_]+)"', block)
        if "requires_user_authorization=True" in block:
            continue
        for code in CODE.findall(head):
            finding = PlanScientificFinding(
                code=code, severity="blocker", dimension="d", message="m", remediation="r",
                remediation_route=explicit.group(1) if explicit else "unclassified",
            )
            if remediation_route_for_finding(finding) == "agent_plan_revision":
                codes.add(code)
    return codes


def test_every_revision_routed_code_is_declared_exactly_once():
    declared = [registry.STRUCTURAL, registry.BLOCKER_RULE, registry.IN_PLACE, registry.ADVISORY, registry.KNOWN_GAP]
    union = set().union(*declared)

    assert sum(len(group) for group in declared) == len(union), "a code is declared twice"
    routed = _revision_routed_codes()
    assert routed - union == set(), "decide how these revision-routed codes are authorised"
    # Codes only the revision guard or the shape binder know about stay declared too.
    assert {"STATED_ADJUSTMENT_MISSING", "STATED_SUBGROUP_MISSING", "ACCEPTED_BASELINE_CONTENT_MISSING"} <= union


def test_a_structural_code_has_a_typed_scope_and_a_blocker_rule_has_a_rule():
    for code in registry.STRUCTURAL:
        assert code in READINESS or code.startswith("ROBUSTNESS_"), code
    for code in registry.BLOCKER_RULE:
        assert f'"{code}"' in GUARD, code


def test_the_known_gaps_only_shrink():
    assert registry.KNOWN_GAP == {"REQUESTED_OCCURRENCE_COVERAGE_INCOMPLETE"}
