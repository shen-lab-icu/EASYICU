from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine import validators


def test_unreadable_definitions_preserve_absence_and_failure(tmp_path, monkeypatch):
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    result = dispatch("pe_validators_definitions", {}, ctx)
    assert result["data"]["not_applicable"] == "no_manuscript"
    assert [item["code"] for item in result["data"]["findings"]] == ["results_unreadable"]
    observations = iter((True, False))
    with monkeypatch.context() as patch:
        patch.setattr(validators, "_no_manuscript", lambda *_: next(observations))
        raced = dispatch("pe_validators_definitions", {}, ctx)
    assert "not_applicable" not in raced["data"]
    assert [item["code"] for item in raced["data"]["findings"]] == ["results_unreadable"]
    (tmp_path / "manuscript").mkdir()
    (tmp_path / "manuscript/manuscript.md").write_text("Synthetic manuscript.")
    result = dispatch("pe_validators_definitions", {}, ctx)
    assert "not_applicable" not in result["data"]
    assert [item["code"] for item in result["data"]["findings"]] == ["results_unreadable"]
