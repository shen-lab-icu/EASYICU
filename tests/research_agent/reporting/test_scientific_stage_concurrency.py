"""Scheduling contracts using aggregate synthetic inputs and exact replay keys."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
from threading import Event, Lock
from time import perf_counter, sleep
from types import SimpleNamespace

import pytest

from easyicu.research_agent import pipeline
from easyicu.research_agent.agents import reporting
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.orchestration.profiles import PUBLIC_DEMO_ACCEPTANCE
from easyicu.research_agent.providers.clients import ReplayLLMClient
from easyicu.research_agent.providers.protocol import (
    ModelIdentity,
    RecordedResponse,
    ReplayCassette,
    request_digest,
)
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_sections import manuscript_section_specs
from easyicu.research_agent.reporting.writer_stop import typed_writer_failure
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext
from easyicu.webserver import demo_source_storage


_SECTIONS = {
    "Title and Keywords": "# Signal review in a synthetic observation archive\n\n**Keywords:** instruments, observation, catalogues, cohorts, reporting",
    "Abstract": "## Abstract\n\n**Background:** Instrument records support reproducible studies.\n\n"
    "**Methods:** We reviewed the synthetic observation archive.\n\n"
    "**Results:** The archive contains registered observations.\n\n"
    "**Conclusions:** Independent validation remains necessary.",
    "Introduction": "## Introduction\n\nInstrument logs can characterize measurement coverage.",
    "Methods": "## Methods\n\n### Study design and cohort\nWe examined archived observations.\n\n"
    "### Variables\nWe used the recorded signal names.\n\n"
    "### Statistical analysis\nWe summarized the observation counts.\n\n"
    "### Software and reproducibility\nThe aggregate inputs were registered.",
    "Results": "## Results\n\n### Cohort characteristics\nThe archive contained the registered observations.\n\n"
    "### Primary outcome\nSignal capture was tabulated {evidence:signal_summary}.\n\n"
    "### Primary association\nThe summary characterized co-occurrence.\n\n"
    "### Sensitivity and subgroup analyses\nNo secondary subgroup comparisons were specified.",
    "Discussion": "## Discussion\n\nThe records provide a basis for instrument validation.",
    "Limitations": "## Limitations\n\nThe archive represents a single instrument setting.",
    "Conclusion": "## Conclusion\n\nThe registered summary documents the observation pattern.",
}


def _context():
    return ResearchContext.model_validate({
        "research_question": "How often was the synthetic signal registered?",
        "cohort": {"cohort_name": "signal archive", "database": "eicu_demo", "n_stays": 120},
        "target_outcome": "signal_recorded",
        "variables": [{"name": "signal_recorded", "dtype": "bool", "description": "signal recorded"}],
    })


@contextmanager
def _replay(tmp_path, monkeypatch, *, failure=False, literature_digest="", responses=None):
    monkeypatch.setattr(demo_source_storage, "egress_source_database", lambda path, database: database)
    source = {"export_path": tmp_path, "database": "eicu_demo", "profile_ref": PUBLIC_DEMO_ACCEPTANCE.ref}
    model = ModelIdentity(provider="synthetic", model="synthetic-model")
    responses = {**_SECTIONS, **(responses or {})}
    entries = {}
    real_complete = reporting.authorized_complete

    def name_of(messages):
        return re.search(r"Write ONLY the \*\*([^*]+)\*\*", messages[1].content)[1]

    def record(_, messages, **options):
        name = name_of(messages)
        key = request_digest(model, messages, **options)
        entries[key] = RecordedResponse(request_sha256=key, response=responses[name])
        return responses[name]

    inputs = {"context": _context(), "evidence_ids": ("signal_summary",), "literature_digest": literature_digest}
    monkeypatch.setenv("EASYICU_SCIENTIFIC_STAGE_CONCURRENCY", "1")
    with monkeypatch.context() as patch:
        patch.setattr(reporting, "authorized_complete", record)
        baseline = reporting.WriterAgent(object()).run(**inputs)
    with demo_source_storage.public_demo_replay_scope(**source) as scope:
        cassette = ReplayCassette.create(source=scope.source, model=model, entries=tuple(entries.values()))
        writer = reporting.WriterAgent(ReplayLLMClient(cassette))
        lock = Lock()
        active = peak = 0
        completions = []
        prompts = []
        delay = True

        def delayed(client, messages, **options):
            nonlocal active, peak
            name = name_of(messages)
            with lock:
                active += 1
                peak = max(active, peak)
                prompts.append((name, messages[1].content))
            try:
                if delay:
                    sleep(0.12 if name == "Title and Keywords" else 0.045)
                if failure and name == "Abstract":
                    raise TimeoutError("synthetic provider timeout")
                return real_complete(client, messages, **options)
            finally:
                with lock:
                    active -= 1
                    completions.append(name)

        def run(workers, *, checkpoint=None, timed=True):
            nonlocal delay
            delay = timed
            monkeypatch.setenv("EASYICU_SCIENTIFIC_STAGE_CONCURRENCY", str(workers))
            return writer.run(**inputs, checkpoint=checkpoint)

        monkeypatch.setattr(reporting, "authorized_complete", delayed)
        yield writer, run, baseline, completions, lambda: peak, prompts


def test_writer_replay_preserves_binding_and_receipt_order(tmp_path, monkeypatch):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    evidence.register_json(
        kind="statistic", description="Aggregate signal summary", payload={"count": 120},
        filename="summary.json", evidence_id="signal_summary",
    )
    with _replay(tmp_path, monkeypatch) as (writer, run, baseline, completions, _, _):
        start = perf_counter()
        sequential = run(1)
        sequential_seconds = perf_counter() - start
        sequential_receipts = writer.request_receipts.copy()
        writer.request_receipts.clear()
        completions.clear()
        start = perf_counter()
        concurrent = run(3)
        concurrent_seconds = perf_counter() - start

    names = [spec.section_name for spec in manuscript_section_specs()]
    assert concurrent == sequential == baseline
    bound = evidence.bind_manuscript(concurrent)
    assert bound == evidence.bind_manuscript(sequential)
    assert "{evidence:signal_summary}" not in bound and "summary.json" in bound
    assert [receipt["section"] for receipt in writer.request_receipts] == names
    assert writer.request_receipts == sequential_receipts
    assert completions.index("Introduction") < completions.index("Title and Keywords")
    assert sequential_seconds / concurrent_seconds > 1.3
    if timing := os.environ.get("C159_TIMING_FILE"):
        Path(timing).write_text(f"{sequential_seconds:.3f} s / {concurrent_seconds:.3f} s = "
                                f"{sequential_seconds / concurrent_seconds:.2f}x\n")


def test_writer_failure_keeps_ordered_checkpoint_and_fallback_receipt(tmp_path, monkeypatch):
    checkpoints = []
    with _replay(tmp_path, monkeypatch, failure=True) as (writer, run, _, completions, _, _):
        with pytest.raises(TimeoutError, match="synthetic provider timeout") as sequential:
            run(1, timed=False)
        sequential_receipts = writer.request_receipts.copy()
        writer.request_receipts.clear()
        completions.clear()
        with pytest.raises(TimeoutError, match="synthetic provider timeout") as error:
            run(3, checkpoint=checkpoints.append)

    assert typed_writer_failure(error.value) == typed_writer_failure(sequential.value)
    assert "Introduction" in completions
    assert writer.request_receipts[:-1] == sequential_receipts
    assert writer.request_receipts[-1]["section"] == "Introduction"
    assert writer.failed_request_receipt is writer.request_receipts[-2]
    assert writer.failed_request_receipt["section"] == "Abstract"
    checkpoint, = checkpoints
    assert "**Keywords:**" in checkpoint
    assert "## Abstract" not in checkpoint


def test_writer_fallback_marks_the_failed_request_after_parallel_dispatch(tmp_path, monkeypatch):
    context = _context()
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="association_study",
        display_labels={"signal_recorded": "signal recorded"},
        steps=[AnalysisStep(
            step_id="primary", intent="Estimate the synthetic signal association.",
            planned_analysis_role="primary", scientific_action_id="association.adjusted_regression",
            expected_outputs=["table:association_summary"],
        )],
    )
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    for name, item, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(
            kind="log", description="Registered synthetic input", payload=item.model_dump(mode="json"),
            filename=f"{name}.json", evidence_id=name, producer=producer, generation_mode="system",
        )
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary",
        "analysis_set": "complete_case", "exposure": "instrument_setting", "outcome": "signal_recorded",
        "adjustment_covariates": ["instrument_setting"],
    }
    evidence.register_json(
        kind="statistic", description="Synthetic aggregate", payload=summary,
        filename="summary.json", evidence_id="signal_summary", produced_by_step="primary",
        generation_mode="deterministic_standard",
    )
    evidence.register_step_summary_numerics(step_id="primary", evidence_id="signal_summary", summary=summary)
    assert evidence.register_step_summary_scientific_claims(
        step_id="primary", evidence_id="signal_summary", summary=summary,
    )
    records = [{
        "step_id": "primary", "status": "ok", "generation_mode": "deterministic_standard",
        "step_summary": summary, "step_summary_evidence_id": "signal_summary", "evidence_ids": ["signal_summary"],
    }]
    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: "")
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records", lambda self, rows, **_: rows,
    )
    # The cassette was keyed against the synthetic section fixture. Keep that
    # same request coordinate while exercising the real Write-phase fallback.
    monkeypatch.setattr(
        write_phase, "_render_or_resume_writer_scaffold",
        lambda *, writer, **_: writer.run(context=context, evidence_ids=("signal_summary",)),
    )
    host = SimpleNamespace(
        _enable_nature_writing_skill=True, _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
    )
    with _replay(tmp_path, monkeypatch, failure=True) as (writer, _, _, _, _, _):
        monkeypatch.setenv("EASYICU_SCIENTIFIC_STAGE_CONCURRENCY", "3")
        draft, binding = write_phase._draft_bind_and_repair_manuscript(
            host, context=context, agent_context=context, evidence=evidence, findings=[], literature=None,
            per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
            execute_result=SimpleNamespace(plan=plan), critic=None, role_resolver=lambda _: writer.llm,
            prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=tmp_path,
            run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
            emit_progress=lambda *a, **k: None,
        )
    receipts = json.loads((tmp_path / "writer_request_receipts.json").read_text())
    fallback, = [row for row in receipts if row["fallback"]]
    assert fallback["section"] == "Abstract" and receipts[-1]["section"] == "Introduction"
    assert draft.writer_failure["provider_outcome"] == "timeout"
    assert binding.manuscript_critique.reviewer == "HostWriterFallback"
    assert "draft for researcher review" in binding.bound


def test_writer_caps_inflight_provider_requests(tmp_path, monkeypatch):
    with _replay(tmp_path, monkeypatch) as (_, run, _, _, peak, _):
        run(2)
    assert peak() == 2


def test_writer_waits_for_citations_that_change_the_results_request(tmp_path, monkeypatch):
    responses = {"Methods": _SECTIONS["Methods"] + " The prior instrument is described elsewhere [@instrument]."}
    literature = "- [@instrument] | Instrument review | method:measurement | Verified reference."
    with _replay(tmp_path, monkeypatch, literature_digest=literature, responses=responses) as (_, run, baseline, _, peak, prompts):
        assert run(3) == baseline
    results_prompt = next(prompt for name, prompt in prompts if name == "Results")
    assert literature in results_prompt
    assert peak() > 1


def test_preplan_design_products_overlap_the_host_preparation(monkeypatch):
    brief_started, figure_started = Event(), Event()
    monkeypatch.setenv("EASYICU_SCIENTIFIC_STAGE_CONCURRENCY", "3")
    context = _context()

    def brief(frozen_context, *, execution_tier):
        assert frozen_context is context
        brief_started.set()
        return execution_tier

    def figure(frozen_context):
        assert frozen_context is context
        figure_started.set()
        return "figure"

    with pipeline.preplan_design_requests(
        context, brief=brief, figure_strategy=figure, execution_tier="first_result",
    ) as prepared:
        # Both products start before the caller stops preparing planner inputs.
        assert brief_started.wait(timeout=5)
        assert figure_started.wait(timeout=5)
        assert prepared["brief"]() == "first_result"
        assert prepared["figure_strategy"]() == "figure"
