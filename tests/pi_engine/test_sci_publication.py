"""Synthetic publication review checks using the native analysis journal."""

import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import tools_data, tools_results, validators
from easyicu.pi_engine.contracts import FlowStep, ToolResult
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.sci_publication import (
    RENDER_SEAL,
    review_export,
    review_manuscript,
)
from easyicu.table import ICUTable

from test_c195_definitions import _build, synthetic  # noqa: F401

_MARKDOWN = "## Results\nThe adjusted association was imprecise.\n"
_MD, _PDF, _BIB = tools_results._MANUSCRIPT


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    tex = shutil.which("pdflatex")
    if tex is None:
        pytest.skip("local PDF renderer is unavailable")
    work = tmp_path_factory.mktemp("synthetic-render")
    source = work / "source.tex"
    source.write_text(
        r"\documentclass{article}\begin{document}Synthetic aggregate results.\end{document}",
        encoding="utf-8",
    )
    subprocess.run(
        [tex, "-no-shell-escape", "-interaction=batchmode", source.name],
        cwd=work,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        _MD: _MARKDOWN.encode(),
        _PDF: source.with_suffix(".pdf").read_bytes(),
        _BIB: b"% Empty\n",
    }


@pytest.fixture
def native(synthetic, monkeypatch):  # noqa: F811
    ctx = replace(
        synthetic,
        config=synthetic.config.model_copy(
            update={"disabled_tool_groups": ("safeguards",)}
        ),
    )

    monkeypatch.setattr(
        tools_data,
        "_profile",
        lambda _: SimpleNamespace(
            schema_database="miiv",
            concept=lambda key: SimpleNamespace(defined=True, mapped=True),
        ),
    )

    def load(key, **kwargs):
        from easyicu.concept.availability_signal import ConceptAvailabilityRecord

        stays = kwargs["patient_ids"]["stay_id"]
        kwargs["availability_sink"][key] = ConceptAvailabilityRecord(
            key, "miiv", "mapped_present"
        )
        values = [
            1 + i % 3 if key == "lact" else int(i % 5 < 2) for i in range(len(stays))
        ]
        time = 1.0 if key == "lact" else 3.0
        frame = pd.DataFrame({"stay_id": stays, "fixture_time": time, key: values})
        return {
            key: ICUTable(
                frame,
                id_columns=["stay_id"],
                index_column="fixture_time",
                value_column=key,
                time_basis=tools_data.RELATIVE_HOURS,
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)

    def run(*, overlap=False):
        outcome = {
            "key": "synthetic_signal",
            "window": {"start_hours": 0 if overlap else 2, "end_hours": 4},
            "aggregation": "max",
        }
        build = _build(ctx, key="lact", recorded=True, extra=(outcome,))
        assert build["status"] == "ok", build.get("error_code")
        result = dispatch_recorded(
            "pe_methods_logistic",
            {
                "table_path": "tables/synthetic_table.parquet",
                "model": {"outcome": "synthetic_signal", "covariates": ["lact"]},
            },
            ctx,
        )
        assert result["status"] == "ok", result.get("error_code")
        args = {
            "question": "Compare synthetic exposure groups.",
            "database": "miiv",
            "estimates": result["data"]["estimates"],
            "definitions": [
                {
                    "role": "exposure",
                    "key": "lact",
                    "note": "Executed lact@v1.",
                }
            ],
        }
        assert dispatch("pe_results_record", args, ctx)["status"] == "ok"
        return validators._read_results(ctx)

    return ctx, run


def _checked(result, ctx, rule):
    assert isinstance(result, ToolResult)
    payload, decision = guard_output(result.model_dump(), ctx)
    assert decision == "passed"
    assert payload["status"] == "error"
    assert payload["error_code"] == (
        "scientific_review_unavailable"
        if rule == "evidence_unavailable"
        else "scientific_review_blocked"
    )
    assert payload["data"]["rule"] == rule
    assert payload["data"]["action"]
    assert payload["files"] == []


def _manuscript_shim(ctx, document, artifacts):
    if error := review_manuscript(ctx, document, artifacts[_MD].decode()):
        return error
    seal = review_manuscript(ctx, document, artifacts[_MD].decode(), artifacts)
    if isinstance(seal, ToolResult):
        return seal
    for path, body in {**artifacts, RENDER_SEAL: seal}.items():
        tools_results._write_artifact(ctx.workspace, path, body)
    return None


def _export_shim(ctx, document, params=None):
    params = params or tools_results.ExportPackageParams()
    aggregate = tools_results._json_bytes(
        tools_results._delivery_results(document, params, ctx)
    )
    entries = [
        tools_results._file_entry(path, (ctx.workspace / path).read_bytes())
        for path in (_MD, _PDF, _BIB)
    ]
    seal = review_export(ctx, document, params, aggregate, entries)
    if isinstance(seal, ToolResult):
        return seal
    tools_results._write_artifact(
        ctx.workspace, tools_results._EXPORT_RECEIPT, tools_results._json_bytes(seal)
    )
    return None


@pytest.mark.parametrize(
    "rule",
    [
        "cohort_flow_mismatch",
        "definition_mismatch",
        "aggregate_disclosure",
        "outcome_before_exposure",
        "unit_scale_mismatch",
    ],
)
def test_severe_refuses_both_stages(native, artifacts, rule):
    ctx, run = native
    doc = run(overlap=rule == "outcome_before_exposure")
    if rule == "cohort_flow_mismatch":
        doc.estimates[0].n += 30
    elif rule == "definition_mismatch":
        doc.definitions[0].note = "Executed lact@v2."
    elif rule == "aggregate_disclosure":
        doc.limitations = ["subject_id: 74123"]
    elif rule == "unit_scale_mismatch":
        doc.estimates[0].measure = "HR"

    _checked(_manuscript_shim(ctx, doc, artifacts), ctx, rule)
    assert not (ctx.workspace / _MD).exists()

    for path, body in artifacts.items():
        tools_results._write_artifact(ctx.workspace, path, body)
    _checked(_export_shim(ctx, doc), ctx, rule)
    assert not (ctx.workspace / tools_results._EXPORT_RECEIPT).exists()


@pytest.mark.parametrize("warning", ["causal", "timing", "missingness"])
def test_advisory_and_rounded_flow_publish(native, artifacts, warning):
    ctx, run = native
    doc = run()
    doc.cohort_flow = [
        FlowStep(step="Screened", n=100),
        FlowStep(step="Eligible", n=80, excluded=30),
        FlowStep(step="Retained", n=80, excluded=0),
        FlowStep(step="Unknown", n=None),
    ]
    markdown = {
        "causal": "The discussion considers whether exposure caused later symptoms.",
        "timing": "The time basis for a secondary descriptive analysis was uncertain.",
        "missingness": "Multiple-testing and missing-data sensitivity checks remain open.",
    }[warning]
    md = (
        "## Results\n"
        + markdown
        + "\n\n| Post-treatment score | Overall group |\n| --- | --- |\n| Day one | 2.1 |\n"
    )
    assert _manuscript_shim(ctx, doc, {**artifacts, _MD: md.encode()}) is None
    assert _export_shim(ctx, doc) is None


@pytest.mark.parametrize(
    "bad", ["blank", "none", "corrupt", "duplicate", "partial", "wrong_order"]
)
def test_required_inputs_fail_closed(native, artifacts, bad):
    ctx, run = native
    doc = run()
    journal = ctx.workspace / "receipts/analysis_calls.json"
    if bad == "corrupt":
        journal.write_text('{"analyses":')
    elif bad == "duplicate":
        journal.write_text('{"analyses":[],"analyses":[]}')
    elif bad == "partial":
        journal.write_text('{"builder_definitions":[]}')
    elif bad == "none":
        doc = None
    if bad == "wrong_order":
        for path, body in artifacts.items():
            tools_results._write_artifact(ctx.workspace, path, body)
        _checked(_export_shim(ctx, doc), ctx, "evidence_unavailable")
    else:
        markdown = "" if bad == "blank" else _MARKDOWN
        _checked(review_manuscript(ctx, doc, markdown), ctx, "evidence_unavailable")
        assert not (ctx.workspace / _MD).exists()


def test_review_rejects_stale_render_and_unsafe_payload(native, artifacts):
    ctx, run = native
    doc = run()
    assert _manuscript_shim(ctx, doc, artifacts) is None
    doc.limitations.append("Synthetic scope has changed.")
    _checked(_export_shim(ctx, doc), ctx, "evidence_unavailable")
    assert not (ctx.workspace / tools_results._EXPORT_RECEIPT).exists()
    assert _manuscript_shim(ctx, doc, artifacts) is None

    params = tools_results.ExportPackageParams(
        outcomes={
            "event": {
                "denominator": 30,
                "numerator": 15,
                "units": "fraction",
                "statistics": {"prevalence": 50},
            },
        }
    )
    _checked(_export_shim(ctx, doc, params), ctx, "unit_scale_mismatch")
    assert _export_shim(ctx, doc) is None


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_unsafe_export_artifact_is_unavailable(native, artifacts, kind):
    import os

    ctx, run = native
    doc = run()
    assert _manuscript_shim(ctx, doc, artifacts) is None
    path = ctx.workspace / _MD
    moved = path.with_name("moved.md")
    path.rename(moved)
    if kind == "symlink":
        path.symlink_to(moved)
    elif kind == "hardlink":
        os.link(moved, path)
    else:
        os.mkfifo(path)
    params = tools_results.ExportPackageParams()
    _checked(review_export(ctx, doc, params, b"{}", []), ctx, "evidence_unavailable")


def test_registered_synthetic_build_digest(native, record_property):
    from easyicu.pi_engine.receipts import read_analysis
    from easyicu.pi_engine.tools_replication import definition_digests
    from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
    from easyicu.research_agent.concept_dict_audit import (
        compute_concept_dict_fingerprint,
    )

    ctx, run = native
    run()
    [build] = read_analysis(ctx)["builder_definitions"]
    record_property(
        "dictionary", canonical_sha256(compute_concept_dict_fingerprint().to_dict())
    )
    record_property("definitions", canonical_sha256(definition_digests(build)))
    record_property("synthetic_build", sha256_file(ctx.workspace / build["path"]))
