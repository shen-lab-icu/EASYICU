"""Resume derives its plan-scope check and selected plan from one parsed snapshot."""

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.resume_plan import load_compatible_resume_plan
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep


@pytest.mark.parametrize("tampered", [False, True], ids=["verified", "tampered"])
def test_resume_uses_one_verified_plan_snapshot(tmp_path, monkeypatch, tampered):
    store = EvidenceStore(tmp_path)
    plan = AnalysisPlan(
        research_question="How was a synthetic measurement recorded?",
        steps=[AnalysisStep(step_id="describe", intent="Describe the measurement.")],
    )
    record = store.register_json(
        filename="analysis_plan.json", evidence_id="analysis_plan", kind="log",
        description="Synthetic registered plan", payload=plan.model_dump(mode="json"),
    )
    candidate = tmp_path / record.relative_path
    reads = []
    open_path = type(candidate).open

    def read(path, mode="r", *args, **kwargs):
        if path == candidate and mode.startswith("r"):
            reads.append(path)
        return open_path(path, mode, *args, **kwargs)

    monkeypatch.setattr(type(candidate), "open", read)
    loaded, path = load_compatible_resume_plan(run_dir=tmp_path, resume_state={})
    assert (loaded, path) == (plan, candidate)
    assert len(reads) == 1
    if tampered:
        candidate.write_text(plan.model_copy(update={"research_question": "What changed?"}).model_dump_json())
        assert load_compatible_resume_plan(run_dir=tmp_path, resume_state={}) == (None, None)
        assert len(reads) == 2
