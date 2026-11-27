import json

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.tools_results import TOOLS
from test_m1c_results import COMPLETE_MANUSCRIPT


def test_replay_flow_matches_export_after_rounding(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("tools/pi_engine")
    from deliverables_bridge import project_results_document

    document = ResultsDocument(
        question="Synthetic attrition",
        database="synthetic",
        cohort_flow=[
            {"step": "start", "n": 83},
            {"step": "filtered", "n": 67, "excluded": 16, "reason": "Missing exposure"},
            {"step": "eligible", "n": 31, "excluded": 36, "reason": "Missing outcome"},
            {"step": "complete", "n": 28, "excluded": 3, "reason": "Missing covariate"},
        ],
        definitions=[],
        estimates=[],
    )
    ctx = ToolContext(
        session_id="synthetic",
        run_id="synthetic",
        workspace=tmp_path,
        source={},
        config=EngineConfig(engine="pi"),
        guard_log=tmp_path / "guard_log.jsonl",
    )
    results = tmp_path / "results"
    results.mkdir()
    (results / "result_tables.json").write_text(document.model_dump_json(), encoding="utf-8")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    for name in ("manuscript.md", "manuscript.pdf", "references.bib"):
        (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic stub", encoding="utf-8")

    export = next(tool for tool in TOOLS if tool.name == "pe_export_package")
    assert export.run(export.params.model_validate({}), ctx).status == "ok"
    exported = json.loads((tmp_path / "deliverables/result_tables.json").read_text(encoding="utf-8"))
    replayed = project_results_document(document.model_dump())

    def exported_count(value):
        if value is None or value < ctx.config.min_cell:
            return None
        step = ctx.config.round_to
        return (value + step // 2) // step * step

    assert len(replayed["cohort_flow"]) == len(exported["cohort_flow"])
    for actual, expected in zip(replayed["cohort_flow"], exported["cohort_flow"], strict=True):
        assert actual["name"] == expected["step"]
        assert actual.get("reason") == expected.get("reason")
        for field in ("n", "excluded", "denominator"):
            assert exported_count(actual[field]) == expected[field]
