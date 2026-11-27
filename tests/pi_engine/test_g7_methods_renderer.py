"""Exercise the Methods and Table 1 renderers through the recorded tool path."""

import json
from types import SimpleNamespace

import pytest

from easyicu.pi_engine import discovery_safeguards, tools_results
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis, record_analysis
from support_g7_fixtures import _EXPOSURE, _HOURS, frame as frame, source as source
from test_m1c_results import COMPLETE_MANUSCRIPT

_MANUSCRIPT = "manuscript/manuscript.md"
_ANALYSIS = "receipts/analysis_calls.json"
_DELIVERED = "primary_endpoint"
_PENDING = "secondary_endpoint"
_REASON = "outcome_horizon_unavailable"
_CANARY = "synthetic_private_row_marker"
_SECTIONS = dict.fromkeys(
    ("abstract", "introduction", "methods", "results", "discussion", "limitations", "conclusion"),
    "Synthetic prose.",
) | {"title": "Synthetic study"}


def call(ctx, tool, arguments):
    result = dispatch_recorded(tool, arguments, ctx)
    assert result["status"] == "ok", result.get("error_code")
    return result["data"]


@pytest.fixture
def render(monkeypatch):
    def pdf(*, tex_path):
        artifact = tex_path.with_suffix(".pdf")
        artifact.write_bytes(b"%PDF synthetic")
        return SimpleNamespace(success=True, pdf_path=artifact)

    monkeypatch.setattr(tools_results, "render_pdf_for_run", pdf)

    def write(ctx, **extra):
        result = call(ctx, "pe_results_write_manuscript", {"sections": _SECTIONS, **extra})
        return (ctx.workspace / _MANUSCRIPT).read_text(), result

    return write


def freeze(ctx, monkeypatch, idea, *, amends=None):
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *_: True)
    call(ctx, "pe_spec_freeze", {
        "idea_id": idea,
        "discovery_db": "miiv",
        "population": {},
        "exposure": {"key": _EXPOSURE},
        "outcome": {"key": "icu_death"},
        "covariates": [],
        "method": {
            "tool": "pe_methods_cox",
            "arguments": {
                "table_path": "tables/synthetic.parquet",
                "model": {"duration": "icu_followup_hours", "event": "icu_death", "covariates": [_EXPOSURE],
                          "risk_set": "landmark", "landmark_hours": _HOURS},
            },
        },
        "kind": "confirmatory",
        "question": "Does the synthetic marker predict the outcome?",
        "estimand": {
            "population_summary": "eligible landmark stays",
            "contrast": "marker increment",
            "measure": "hazard ratio",
            "intercurrent": "administrative censoring",
        },
        "index_time": {"anchor": "landmark", "landmark_hours": _HOURS},
        "endpoints": [
            {"id": key, "priority": priority, "kind": "effect", "measure": "HR",
             "outcome": {"key": "icu_death"}, "exposure": _EXPOSURE}
            for key, priority in [(_DELIVERED, "primary"), (_PENDING, "secondary")]
        ],
        "sensitivity_variants": [
            {"id": "timing_variant", "axis": "timing", "change": "Use a narrower observation window"}
        ],
        "amends": amends,
    })


def build(ctx):
    return call(ctx, "pe_data_build_table", {
        "name": "synthetic",
        "landmark_hours": _HOURS,
        "outcomes": ["icu_death"],
        "concepts": [{
            "key": _EXPOSURE,
            "window": {"start_hours": 0, "end_hours": _HOURS},
            "aggregation": "mean",
            "declare": {"tie_break": "synthetic tie rule"},
        }],
    })


def record(ctx, estimates=()):
    call(ctx, "pe_results_record", {
        "question": "Synthetic question",
        "database": "miiv",
        "estimates": list(estimates),
    })


def section(text, title):
    return text.split(f"### {title}\n\n", 1)[1].split("\n##", 1)[0]


def test_landmark_build_to_method_to_endpoint_status(source, monkeypatch, render):
    ctx, *_ = source
    freeze(ctx, monkeypatch, "original_protocol")
    freeze(ctx, monkeypatch, "revised_protocol", amends="original_protocol")
    freeze(ctx, monkeypatch, "active_protocol", amends="revised_protocol")
    table = build(ctx)
    call(ctx, "pe_methods_cox", {
        "table_path": table["path"],
        "endpoint_id": _DELIVERED,
        "model": {
            "duration": "icu_followup_hours",
            "event": "icu_death",
            "covariates": [_EXPOSURE],
            "risk_set": "landmark",
            "landmark_hours": _HOURS,
        },
    })
    record(ctx, read_analysis(ctx)["analyses"][-1]["estimates"])

    text, result = render(ctx)
    design = section(text, "Design")
    assert "confirmatory" in design and "administrative censoring" in design
    assert f"landmark hours = {_HOURS:g}" in design
    assert f"**{_DELIVERED}** (icu_death): delivered" in design
    assert f"**{_PENDING}** (icu_death): open" in design
    assert "narrower observation window" in design
    assert "**active_protocol** amends **revised_protocol**" in design
    assert "**revised_protocol** amends **original_protocol**" in design
    assert result["endpoints"]["open"] == [_PENDING]

    cohort = section(text, "Cohort")
    assert "population rules" in cohort and "cohort flow" in cohort
    assert "landmark" in cohort and "time origin" in cohort
    definitions = section(text, "Definitions")
    slots = table["definitions"]
    rules = next(row["rule_elements"] for row in slots if row["key"] == _EXPOSURE)
    assert all(slot in definitions for slot in rules)
    assert "synthetic tie rule" in definitions
    assert "declared" in definitions
    statistics = section(text, "Statistical analysis")
    assert "pe_methods_cox" in statistics and "icu_followup_hours" in statistics
    assert "risk set = landmark" in statistics and f"landmark hours = {_HOURS:g}" in statistics
    assert "strata" in statistics
    assert "Analysis status: not_completed" in statistics


def test_table_one_uses_guarded_describe_aggregates(source, frame, render):
    ctx, *_ = source
    path = ctx.workspace / "tables" / "description.parquet"
    path.parent.mkdir()
    frame.loc[frame.index % 3 == 0, "score"] = None
    frame["unused_payload"] = _CANARY
    frame.to_parquet(path, index=False)
    described = call(ctx, "pe_methods_describe", {
        "table_path": "tables/description.parquet",
        "model": {
            "group_by": "arm",
            "group_levels": [0, 1],
            "variables": [{"column": "score", "summary": "mean_sd"}],
        },
    })
    summary = next(item for item in described["tables"] if item["id"] == "table_one")
    missing, smd = (summary["columns"].index(key) for key in ("missing_n", "smd"))
    assert any(isinstance(row[missing], int) and row[missing] for row in summary["rows"])
    assert any(isinstance(row[smd], float) for row in summary["rows"])

    journal = read_analysis(ctx)
    journal["analyses"][-1]["unregistered_row_payload"] = [_CANARY]
    (ctx.workspace / _ANALYSIS).write_text(json.dumps(journal))
    record(ctx)
    text, result = render(ctx)
    assert "| missing_n | smd |" in text
    assert all(str(row[smd]) in text for row in summary["rows"] if row[smd] is not None)
    assert "group levels = 0, 1" in section(text, "Statistical analysis")
    assert _CANARY not in text and _CANARY not in json.dumps(result)


def test_typed_choices_and_provenance_are_taken_from_records(source, render):
    ctx, *_ = source
    table = build(ctx)
    # Project a guarded synthetic prediction result through the native typed journal.
    record_analysis(ctx, "pe_methods_prediction_validation", (supplied := {
        "table_path": table["path"],
        "model": {
            "validation": {
                "unit_id_column": "synthetic_unit",
                "subject_id_column": "synthetic_subject",
                "split_column": "synthetic_split",
                "outcome_column": "icu_death",
                "probability_column": _EXPOSURE,
                "evaluation_split": "synthetic_holdout",
                "analysis_unit": "encounter",
                "thresholds": [0.5],
            },
            "optimism": {"replicates": 20, "seed": 23, "covariates": ["synthetic_predictor"], "development_split": "synthetic_training"},
        },
    }), {"status": "ok", "guard": "passed", "data": {"estimates": [{"id": "synthetic_auc"}]}})
    journal = read_analysis(ctx)
    recorded = journal["analyses"][-1]
    assert recorded["arguments"] == supplied
    assert recorded["effective_arguments"] != supplied
    journal["builder_definitions"][0]["criteria"] = [
        {"include": "synthetic eligibility", "missing_policy": "exclude"}
    ]
    (ctx.workspace / _ANALYSIS).write_text(json.dumps(journal))
    receipt = ctx.workspace / "receipts/run_receipt.json"
    receipt.write_text(json.dumps({
        "engine_identity": {"commit": "synthetic_revision", "pi_engine_tree_sha256": "synthetic_digest"}
    }))
    record(ctx)
    text, _ = render(ctx)
    stats = section(text, "Statistical analysis")
    assert "seed = 23" in stats
    assert "synthetic_holdout" in stats and "synthetic_training" in stats
    assert "synthetic_revision" in stats and "synthetic_digest" in stats
    assert "synthetic eligibility" in section(text, "Cohort")
    assert "missing policy = exclude" in section(text, "Cohort")

    receipt.unlink()
    (ctx.workspace / "engine_identity.json").write_text(json.dumps({"commit": "launch_revision"}))
    live, _ = render(ctx)
    assert "launch_revision" in section(live, "Statistical analysis")


def test_missing_records_leave_export_available(source, render):
    ctx, *_ = source
    record(ctx)
    text, data = render(ctx)
    for name in ("Design", "Cohort", "Definitions", "Statistical analysis"):
        assert f"{name} not recorded" in section(text, name)
    assert "protocol: missing" in section(text, "Design")
    assert data["protocol"] == "missing"
    (ctx.workspace / tools_results._MARKDOWN).write_text(text + "\n\n" + COMPLETE_MANUSCRIPT)
    call(ctx, "pe_export_package", {})
    assert (ctx.workspace / "deliverables/result_tables.json").is_file()


def test_completed_not_estimable_and_reasons_are_disclosed(source, monkeypatch, render):
    ctx, *_ = source
    freeze(ctx, monkeypatch, "synthetic_protocol")
    record(ctx, [
        {"id": key, "label": key, "measure": "HR", "method": "cox_ph", "endpoint_id": key,
         "status": "not_estimable", "supported": False, "not_estimable_reason": _REASON}
        for key in (_DELIVERED, _PENDING)
    ])
    text, data = render(ctx)
    assert data["analysis_status"] == "completed_not_estimable"
    assert "Analysis status: completed_not_estimable" in section(text, "Statistical analysis")
    design = section(text, "Design")
    for key in (_DELIVERED, _PENDING):
        assert f"**{key}** (icu_death): not_estimable" in design
    assert _REASON in design


def test_matching_settings_follow_the_executed_method(source, frame, render):
    ctx, *_ = source
    path = ctx.workspace / "tables" / "matching.parquet"
    path.parent.mkdir()
    frame.to_parquet(path, index=False)
    fit = call(ctx, "pe_methods_psm", {
        "table_path": "tables/matching.parquet",
        "model": {
            "treatment": "arm",
            "outcome": "response",
            "covariates": ["adjustment"],
            "effect": "mean_difference",
        },
    })
    record(ctx, fit["estimates"])
    text, _ = render(ctx)
    stats = section(text, "Statistical analysis")
    matching = fit["matching"]
    assert f"method = {matching['method']}" in stats
    assert f"caliper = {matching['caliper']}" in stats
    assert f"seed = {matching['seed']}" in stats


@pytest.mark.parametrize("item", ["question", "lineage"])
def test_frozen_design_disclosure(source, render, monkeypatch, item):
    ctx, *_ = source
    freeze(ctx, monkeypatch, "initial")
    freeze(ctx, monkeypatch, "revised", amends="initial")
    freeze(ctx, monkeypatch, "current", amends="revised")
    record(ctx)
    text, _ = render(ctx)
    design = section(text, "Design")
    if item == "question":
        assert discovery_safeguards.latest_protocol(ctx).question in design
    else:
        design = design.replace('`', "").replace("*", "")
        earlier = "revised amends initial"
        latest = "current amends revised"
        assert earlier in design and latest in design
        assert design.index(latest) < design.index(earlier)


@pytest.mark.parametrize("item", ["completeness", "checklists", "unresolved"])
def test_reporting_advisories_leave_export_available(source, render, item):
    ctx, *_ = source
    record(ctx)
    citation = "synthetic_reference"
    literature = {
        "research_question": "Is a synthetic reference complete?",
        "citations": [
            {"key": citation, "title": "Synthetic reference", "year": "2024"},
            {"key": "synthetic_count", "title": "Synthetic count reference", "year": "2024"},
        ],
    }
    citation_keys = [citation]
    if item == "unresolved":
        citation_keys.append("unlisted_reference")
    text, result = render(ctx, citation_keys=citation_keys, literature=literature)
    (ctx.workspace / tools_results._MARKDOWN).write_text(text + "\n\n" + COMPLETE_MANUSCRIPT)
    call(ctx, "pe_export_package", {})
    assert (ctx.workspace / tools_results._EXPORT_RECEIPT).is_file()
    advice = result.get("advisory", {})
    if item == "completeness":
        incomplete = advice.get("incomplete_literature_references", {})
        assert incomplete.get(citation) and incomplete.get("synthetic_count (citation)")
    elif item == "checklists":
        for name in ("RECORD", "STROBE"):
            assert any(
                finding["status"] in {"open", "partial", "researcher_to_complete"}
                for finding in advice.get(name, {}).values()
            )
    else:
        assert "unlisted_reference" in advice.get("unresolved_literature_references", [])


@pytest.mark.parametrize("key", ["N.Smith2024", "n_total", "n"])
def test_count_shaped_citations_remain_advisory(source, render, key):
    ctx, *_ = source
    record(ctx)
    literature = dict(research_question="Synthetic", citations=[dict(key=key, title="Synthetic", year="2024")])
    result = dispatch_recorded("pe_results_write_manuscript", dict(sections=_SECTIONS, literature=literature), ctx)
    assert result["status"] == "ok" and result["guard"] != "blocked"
    assert result["data"]["advisory"]["incomplete_literature_references"][f"ref {key} (citation)"]


@pytest.mark.parametrize("parents", [{}, {"current": "current"}, {"current": "prior", "prior": "current"}])
def test_amendment_history_handles_incomplete_events_and_cycles(source, monkeypatch, parents):
    ctx, *_ = source
    freeze(ctx, monkeypatch, "current")
    protocol = discovery_safeguards.latest_protocol(ctx).model_copy(update={"amends": parents.get("current")})
    ledger = [dict(event="deviation", idea_id=idea, amends=parent) for idea, parent in parents.items()]
    malformed = [dict(event="deviation", **{key: "current"}) for key in ("idea_id", "amends")]
    monkeypatch.setattr(discovery_safeguards, "_events", lambda *_: ledger or malformed)
    design = tools_results._render_design(protocol, {}, SimpleNamespace(estimates=()), ctx)
    assert all(design.count(f"**{idea}** amends **{parent}**") == 1 for idea, parent in parents.items())


def test_advisory_error_boundary(monkeypatch):
    def invalid(*args, **kwargs):
        raise ValueError
    bibliography = tools_results.LiteratureBundle(research_question="Synthetic question", citations=[])
    monkeypatch.setattr(tools_results, "verify_literature_reference_completeness", invalid)
    assert tools_results._reporting_advice("", bibliography)["literature_completeness"] == {"status": "unavailable"}
    monkeypatch.setattr(tools_results, "build_record_checklist", lambda: None)
    with pytest.raises(TypeError):
        tools_results._reporting_advice("", bibliography)


def test_checklist_receives_markdown_exhibits(source, render, monkeypatch):
    record(source[0])
    monkeypatch.setattr(tools_results, "_markdown_exhibits", lambda *_: "## Tables\nSynthetic exhibit")
    monkeypatch.setattr(tools_results, "_reporting_advice", lambda text, _: {"exhibits_checked": "## Tables" in text})
    assert render(source[0])[1]["advisory"]["exhibits_checked"]


def test_table_one_test_references(source, frame, render):
    ctx, *_ = source
    path = ctx.workspace / "tables" / "description.parquet"
    path.parent.mkdir()
    frame.to_parquet(path, index=False)
    described = call(ctx, "pe_methods_describe", {
        "table_path": "tables/description.parquet",
        "model": {"group_by": "arm", "group_levels": [0, 1], "p_values_required": True,
                  "variables": [{"column": "score", "test": "welch_t_or_anova"}]},
    })
    record(ctx)
    text, _ = render(ctx)
    assert "Welch (1947)" in text and "welch_t" in text
    assert [line for line in text.splitlines() if line.startswith("- Table 1:")] == [
        "- Table 1: Welch (1947)."
    ]
    result_path = ctx.workspace / tools_results._RESULTS
    document = json.loads(result_path.read_text())
    table = next(item for item in described["tables"] if item["id"] == "table_one")
    call(ctx, "pe_methods_describe", {
        "table_path": "tables/description.parquet",
        "model": {"group_by": "arm", "group_levels": [0, 1], "variables": [{"column": "score", "summary": "median_iqr"}]},
    })
    table.update(id="baseline", title="Table 1. Baseline characteristics")
    document["tables"] = [table]
    result_path.write_text(json.dumps(document))
    findings = call(ctx, "pe_validators_table_one", {})["findings"]
    assert not [item["message"] for item in findings if item["severity"] == "error"]
    columns = [name for name in table["columns"] if name != "missing_n"]
    rows = [[0.0001 if name == "p_value" else row[table["columns"].index(name)] for name in columns] for row in table["rows"]]
    result_path.write_text(json.dumps(dict(document, tables=[dict(table, columns=columns, rows=rows)])))
    findings = call(ctx, "pe_validators_table_one", {})["findings"]
    assert any(item["code"] == "table_one_contract" for item in findings)
    table["rows"][0][table["columns"].index("smd")] = 9.9
    result_path.write_text(json.dumps(document))
    findings = call(ctx, "pe_validators_table_one", {})["findings"]
    assert any(item["severity"] == "error" and item["code"] == "table_one_contract" for item in findings)


def test_legacy_methods_preserve_heading():
    from easyicu.pi_engine.builder_definitions import render_definitions

    path = "tables/synthetic.parquet"
    assert (
        render_definitions([{"path": path, "definitions": [{"key": "lact"}]}])
        == f"- **lact** ({path}). "
    )
