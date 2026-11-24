"""Resume parses only plan bytes that were verified at the moment they were read.

The sealed ``verified_run_evidence_path`` checks location and digest. Resume then
re-hashes the exact bytes it parses, so a file replaced between that check and the
read is refused instead of trusted.
"""

import pytest

from easyicu.research_agent.authority import resume_plan
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.resume_plan import load_compatible_resume_plan
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep


def _registered_plan(tmp_path):
    store = EvidenceStore(tmp_path)
    plan = AnalysisPlan(
        research_question="How was a synthetic measurement recorded?",
        steps=[AnalysisStep(step_id="describe", intent="Describe the measurement.")],
    )
    record = store.register_json(
        filename="analysis_plan.json", evidence_id="analysis_plan", kind="log",
        description="Synthetic registered plan", payload=plan.model_dump(mode="json"),
    )
    return plan, tmp_path / record.relative_path


def test_the_parsed_plan_is_the_verified_bytes(tmp_path):
    plan, candidate = _registered_plan(tmp_path)
    loaded, path = load_compatible_resume_plan(run_dir=tmp_path, resume_state={})
    assert (loaded, path) == (plan, candidate)
    assert loaded == AnalysisPlan.model_validate_json(candidate.read_bytes())


@pytest.mark.parametrize("when", ["between_check_and_read", "after_registration"])
def test_a_replaced_plan_is_refused(tmp_path, monkeypatch, when):
    plan, candidate = _registered_plan(tmp_path)
    tampered = plan.model_copy(update={"research_question": "What changed?"}).model_dump_json()
    if when == "between_check_and_read":
        sealed_check = resume_plan.verified_run_evidence_path

        def check_then_swap(run_dir, record):
            verified = sealed_check(run_dir, record)
            if verified == candidate:
                candidate.write_text(tampered)
            return verified

        monkeypatch.setattr(resume_plan, "verified_run_evidence_path", check_then_swap)
    else:
        candidate.write_text(tampered)
    assert load_compatible_resume_plan(run_dir=tmp_path, resume_state={}) == (None, None)
