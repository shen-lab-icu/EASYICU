"""A paid Coder repair cannot send the rejected candidate through another pass."""

from types import SimpleNamespace

import pytest

from easyicu.research_agent.execution.step_candidate_recovery import StepCandidateRecovery
from easyicu.research_agent.repairs.reasons import RepairPromptAuthority


@pytest.mark.parametrize("failure_status", ["runtime_failed", "contract_failed", "visual_failed", "critic_failed"])
def test_identical_paid_repair_keeps_the_failure_active(failure_status):
    calls = []
    rejected = []
    code = "answer = 'synthetic'"

    def repair(**kwargs):
        calls.append(kwargs["code"])
        return kwargs["code"]

    recovery = StepCandidateRecovery(SimpleNamespace(
        step_attempt_state=SimpleNamespace(coordinates=None),
        coder=SimpleNamespace(repair=repair), coder_authority=None,
        checkpoint_authority=SimpleNamespace(
            clear_failed_repair_transport=lambda *_: None,
            reject_completed_repair_candidate=lambda value, *, reason: rejected.append((value, reason)),
        ),
    ))
    with pytest.raises(RuntimeError, match="unchanged candidate"):
        recovery.repair_with_capsule(
            failure_status=failure_status, context=None, step=None, code=code,
            run_log="An active validation finding remains.", repair_authority=RepairPromptAuthority(),
            attempt=1, provider_budget=None, provider_category="synthetic_repair", logical_repair_attempt_id=1,
        )
    assert calls == [code]
    assert rejected == [(code, "repair_candidate_unchanged")]
