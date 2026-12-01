"""Synthetic idea-generation, registration and protocol freeze contracts."""

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.io.data_converter import DataConverter
from easyicu.pi_engine import review_checkpoint, tools_ideas
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.webserver.pi_copilot import tools as web_tools
from easyicu.webserver.pi_copilot.contracts import PiSessionRecord, ToolExecutionContext
from easyicu.webserver.pi_copilot.service import PiCopilotService

from test_s732_nideas import SYN_SIGNAL

QUOTE = "Age is associated with standing height in this study."
GENERATE = "pe_ideas_generate"
REGISTER = "pe_idea_register"
FREEZE = "pe_spec_freeze"


class Search:
    def search(self, query, **options):
        return [
            {
                "key": "synthetic",
                "title": "Synthetic handoff study",
                "abstract": QUOTE,
                "year": "2025",
            }
        ]

    def search_prior_art(self, query, **options):
        return {"hit_count": 0, "search_ok": True}


@pytest.fixture
def ctx(tmp_path):
    idea = {
        "citation_key": "synthetic",
        "population": "Synthetic adults",
        "exposure_or_predictor": "age",
        "outcome": "height",
        "rationale": "Synthetic association with a prespecified window.",
        "source_quote": QUOTE,
        "time_window_hint": "first 24 hours",
    }
    source = {
        "database": "eICU-CRD",
        "llm": ScriptedMockLLMClient([json.dumps([idea])], repeat_last=True),
        "search_client": Search(),
        "available_concepts": ["age", "height"],
        "outcome_determinability": {"height": "known_0_1"},
        "feasibility_probe": lambda **kwargs: {
            "age": {
                "joint_fraction_complete": 0.9,
                "n_joint_complete": 200,
                "denominator_n": 220,
            },
        },
        "engine_commit_sha": "fixture",
    }
    return EngineWorkspace(tmp_path, "project", "study").create_run(
        "session", "handoff", source, EngineConfig(engine="pi")
    )


def generation_args(request):
    return {
        "topic": f"Synthetic handoff study. {json.dumps(SYN_SIGNAL)}",
        "seed": 4,
        "arm": "full",
        "request_id": request,
    }


def generate(ctx, request="sample"):
    args = generation_args(request) | {"databases": [" eICU-CRD "]}
    result = dispatch_recorded(GENERATE, args, ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["next_tool"] == REGISTER
    evidence = ctx.workspace / result["data"]["evidence_path"]
    handoffs = result["data"]["handoffs"]
    return next(iter(handoffs.values())), evidence


def register(ctx, idea):
    return dispatch_recorded(REGISTER, {"idea_id": idea}, ctx)


def spec(idea, **changes):
    return {
        "idea_id": idea,
        "kind": "discovery",
        "discovery_db": " eICU-CRD ",
        "population": {"adult": True},
        "exposure": {"key": "age"},
        "outcome": {"key": "height"},
        "covariates": [],
        "method": {
            "tool": "pe_methods_linear",
            "arguments": {
                "table_path": "tables/handoff.parquet",
                "model": {"outcome": "height", "covariates": ["age"]},
            },
        },
    } | changes


def assert_unfrozen(ctx):
    assert not (ctx.workspace / "results/specs").exists()
    assert not (ctx.private_dir / "plan_locks").exists()


def web_session(ctx, monkeypatch):
    source = {key: ctx.source[key] for key in ("database", "path") if key in ctx.source}
    monkeypatch.setattr(web_tools, "_bound_context", lambda _: {"data_source": source})
    web = ToolExecutionContext(
        session=PiSessionRecord(session_id=ctx.session_id), data_handling="on_device"
    )
    web.pi_engine_receipt = RunReceipt(ctx, {}, [GENERATE, REGISTER, FREEZE, "pe_methods_linear"])
    return web


@pytest.fixture
def confirmed_conversion_session(ctx, tmp_path, monkeypatch):
    def start(frame):
        source = tmp_path / "synthetic_conversion"
        source.mkdir()
        frame.to_parquet(source / "patient.parquet", index=False)
        converter = DataConverter(source, database="eicu", verbose=False)
        output = {"table": "patient", "status": "success", "shard_dir": str(source)}
        converter.write_conversion_manifest({"patient": output}, register_manifest=lambda _: None)
        study = {"id": "study", "data_source": {"database": "eICU-CRD", "path": str(source)}}
        monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(source / "snapshots.json"))
        monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "base"))
        monkeypatch.setattr(PiCopilotService, "_bound_study_context", staticmethod(lambda _: study))
        monkeypatch.setattr(web_tools, "_bound_context", lambda _: study)
        service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=SimpleNamespace())
        record = PiSessionRecord(session_id="session", project_id="project")
        service._confirm_bound_registered_source(record, study, service._session_source_reference(study))
        receipt = service._start_engine_run(record, "discovery", ctx.config, {}, review_mode="interactive")
        assert receipt.run.source.get("local_content")
        monkeypatch.setattr(tools_ideas, "build_provider_client", lambda **_: ctx.source["llm"])
        monkeypatch.setattr(tools_ideas, "PubMedLiteratureClient", Search)
        web = ToolExecutionContext(session=record, data_handling="on_device")
        web.pi_engine_receipt = receipt
        return web, source

    return start


@pytest.mark.parametrize("coverage", "packaged complete complementary empty blank partial duplicate changed".split())
def test_web_registration_requires_guarded_confirmed_joint_completeness(confirmed_conversion_session, coverage):
    rows = 0 if coverage == "empty" else 200
    frame = pd.DataFrame({
        "patientunitstayid": range(rows),
        "age": [40 + i % 30 for i in range(rows)],
        "admissionheight": [170.0] * rows,
        "admissionweight": [70.0] * rows,
    })
    if coverage == "complementary":
        frame.loc[:2, "admissionheight"] = None
    elif coverage == "blank":
        frame["age"] = " "
    elif coverage == "partial":
        frame = frame.drop(columns="admissionheight")
    elif coverage == "duplicate":
        frame = pd.concat([frame, frame], ignore_index=True)
    web, source = confirmed_conversion_session(frame)
    receipt = web.pi_engine_receipt
    if coverage != "packaged":
        source_config = receipt.run.source | {"available_concepts": ["age", "height"]}
        receipt.run = replace(receipt.run, source=source_config)
    if coverage == "changed":
        (source / "patient.parquet").write_bytes(b"truncated")
    result = web_tools.execute_tool(GENERATE, generation_args("confirmed"), web)
    assert result["status"] == "ok", result.get("error_code")
    assert result["guard"] == "passed"
    ((candidate, idea),) = result["data"]["handoffs"].items()
    assert result["data"]["idea_checks"][candidate]["quote_verified"]
    assert review_checkpoint.pending(receipt.run.private_dir) is None
    registered = web_tools.execute_tool(REGISTER, {"idea_id": idea}, web)
    if coverage in {"packaged", "complete"}:
        assert registered["status"] == "ok", registered.get("error_code")
        assert registered["guard"] == "passed"
        draft = registered["data"]["draft"]
        assert draft["discovery_db"] == "eicu"
        args = {"name": "handoff", "concepts": [draft["exposure"], draft["outcome"]]}
        build = web_tools.execute_tool("pe_data_build_table", args, web)
        assert build.get("error_code") == review_checkpoint.REQUIRED, build["data"].get("cause")
    else:
        assert registered.get("error_code") == "discovery_candidate_blocked"
        assert review_checkpoint.pending(receipt.run.private_dir) is None
    assert not (receipt.run.workspace / "tables/handoff.parquet").exists()


@pytest.mark.parametrize("source_kind", ["ready", "csv", "small", "complement", "empty", "missing", "corrupt", "link"])
def test_web_generation_uses_guarded_bound_source(ctx, monkeypatch, tmp_path, source_kind):
    source = tmp_path / ("synthetic.csv" if source_kind == "csv" else "synthetic.parquet")
    if source_kind == "corrupt":
        source.write_bytes(b"truncated")
    elif source_kind != "missing":
        rows = {"empty": 0, "small": 6}.get(source_kind, 220)
        missing = 3 if source_kind == "complement" else 0
        frame = pd.DataFrame(
            {"age": [40. + i % 31 for i in range(rows)], "height": [None] * missing + [168.] * (rows - missing)}
        )
        write = frame.to_csv if source_kind == "csv" else frame.to_parquet
        write(source, index=False)
        if source_kind == "link":
            target = source.with_suffix(".bak")
            source.rename(target)
            source.symlink_to(target)
    bound = dict(ctx.source, path=str(source))
    del bound["feasibility_probe"]
    web = web_session(replace(ctx, source=bound), monkeypatch)
    generation = generation_args(source_kind) | {"databases": ["eicu"]}
    result = web_tools.execute_tool(GENERATE, generation, web)
    assert result["status"] == "ok" and result["guard"] == "passed"
    key, idea = next(iter(result["data"]["handoffs"].items()))
    assert result["data"]["idea_checks"][key]["quote_verified"]
    registered = web_tools.execute_tool(REGISTER, {"idea_id": idea}, web)
    if source_kind in {"ready", "csv"}:
        assert registered["status"] == "ok" and registered["guard"] == "passed"
        assert registered["data"]["draft"]["discovery_db"] == "eicu"
    else:
        assert registered["error_code"] == "discovery_candidate_blocked"


@pytest.mark.parametrize("database", [" eICU-CRD ", "eicu_demo"])
def test_unspecified_databases_use_bound_source_for_discovery(ctx, database):
    requested = []
    probe = ctx.source["feasibility_probe"]

    def feasibility(**kwargs):
        requested.append(kwargs["database"])
        return probe(**kwargs)

    bound = replace(ctx, source=ctx.source | {
        "database": database, "databases": ["miiv"], "feasibility_probe": feasibility,
    })
    result = dispatch_recorded(GENERATE, generation_args("bound"), bound)
    assert result["status"] == "ok" and result["guard"] == "passed"
    idea = next(iter(result["data"]["handoffs"].values()))
    assert register(bound, idea)["status"] == "ok"
    assert requested == ["eicu"]


def test_web_handoff_methods_require_authoritative_frozen_protocol(ctx, monkeypatch):
    idea, _ = generate(ctx)
    assert register(ctx, idea)["status"] == "ok"
    web = web_session(replace(ctx, source={"database": "eicu"}), monkeypatch)
    method = spec(idea)["method"]
    args = method["arguments"]
    table = ctx.workspace / args["table_path"]
    table.parent.mkdir(exist_ok=True)
    pd.DataFrame(
        {"age": range(40, 80), "height": [160 + i % 13 for i in range(40)]}
    ).to_parquet(table, index=False)

    for label in (idea, "handoff-bad"):
        refused = web_tools.execute_tool(method["tool"], args | {"idea_id": label}, web)
        assert refused["error_code"] == "discovery_candidate_unfrozen"
        assert refused["guard"] == "passed" and not read_analysis(ctx)["analyses"]
    assert web_tools.execute_tool(method["tool"], args, web)["status"] == "ok"
    assert web_tools.execute_tool(FREEZE, spec(idea), web)["status"] == "ok"
    wrong = args | {"idea_id": idea, "spec_hash": "f" * 64}
    assert web_tools.execute_tool(method["tool"], wrong, web)["error_code"] == "discovery_candidate_unfrozen"


def test_direct_registry_cannot_publish_interactive_handoff(ctx):
    idea, _ = generate(ctx)
    live = replace(ctx, review_mode="interactive", source={"database": "eicu"})
    assert register(live, idea)["status"] == "ok"
    refused = dispatch(FREEZE, spec(idea), live)
    assert refused["error_code"] == review_checkpoint.REQUIRED
    assert review_checkpoint.pending(live.private_dir) is None
    assert_unfrozen(live)


@pytest.mark.parametrize("change", ["outcome", "exposure", "window", "matching"])
def test_every_primary_endpoint_binds_receipt_roles_and_transforms(ctx, change):
    idea, _ = generate(ctx)
    assert register(ctx, idea)["status"] == "ok"
    first = {
        "id": "first", "priority": "primary", "kind": "effect",
        "outcome": {"key": "height"}, "exposure": "age", "measure": "mean_difference",
    }
    second = first | {"id": "second"}
    if change == "outcome":
        second["outcome"] = {"key": "weight"}
    elif change == "exposure":
        second["exposure"] = "weight"
    elif change == "window":
        second["outcome"] = {"key": "height", "aggregation": "mean",
                             "window": {"start_hours": 0, "end_hours": 24}}
    args = spec(idea, endpoints=[first, second])
    if change == "matching":
        result = dispatch_recorded(FREEZE, args, ctx)
        assert result["status"] == "ok" and result["guard"] == "passed"
    else:
        live = replace(ctx, review_mode="interactive", source={"database": "eicu"})
        refused = dispatch_recorded(FREEZE, args, live)
        assert refused["error_code"] == "discovery_candidate_changed"
        assert review_checkpoint.pending(live.private_dir) is None
        assert_unfrozen(live)


def test_candidate_acceptance_creates_a_draft_before_explicit_freeze(ctx):
    idea, _ = generate(ctx)
    refused = dispatch_recorded(FREEZE, spec(idea), ctx)
    assert refused["error_code"] == "discovery_candidate_unaccepted"
    assert_unfrozen(ctx)

    accepted = register(ctx, idea)
    assert accepted["guard"] == "passed"
    assert accepted["data"] == {
        "draft": {
            "idea_id": idea,
            "discovery_db": "eicu",
            "kind": "discovery",
            "exposure": {"key": "age"},
            "outcome": {"key": "height"},
            "covariates": [],
        },
        "next_tool": FREEZE,
    }
    assert register(ctx, idea) == accepted
    assert_unfrozen(ctx)

    result = dispatch_recorded(FREEZE, spec(idea) | accepted["data"]["draft"], ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert (
        dispatch_recorded(FREEZE, spec(idea), ctx)["data"]["sha256"]
        == result["data"]["sha256"]
    )


def test_candidate_version_and_source_are_checked_at_intake_and_freeze(ctx):
    idea, evidence = generate(ctx)
    original = evidence.read_bytes()
    assert register(ctx, idea)["status"] == "ok"
    assert register(ctx, f"{idea[:-1]}b")["error_code"] == "discovery_candidate_stale"
    others, _ = generate(ctx, request="separate")
    assert register(ctx, idea)["status"] == "ok"

    new_idea, _ = generate(ctx)
    assert new_idea != idea
    assert evidence.read_bytes() == original
    assert register(ctx, others)["status"] == "ok"
    assert register(ctx, idea)["error_code"] == "discovery_candidate_stale"
    assert (
        dispatch_recorded(FREEZE, spec(idea), ctx)["error_code"]
        == "discovery_candidate_stale"
    )
    switched = replace(ctx, source=ctx.source | {"database": "miiv"})
    assert register(switched, new_idea)["error_code"] == "discovery_candidate_stale"
    moved = replace(ctx, source=ctx.source | {"path": ctx.workspace / "synthetic"})
    assert register(moved, new_idea)["error_code"] == "discovery_candidate_stale"
    assert register(ctx, new_idea)["status"] == "ok"

    evidence.write_bytes(evidence.read_bytes() + b"\n")
    assert register(ctx, new_idea)["error_code"] == "discovery_candidate_stale"
    assert (
        dispatch_recorded(FREEZE, spec(new_idea), ctx)["error_code"]
        == "discovery_candidate_stale"
    )
    assert_unfrozen(ctx)


def test_explicit_freeze_still_waits_for_interactive_review(ctx, tmp_path, monkeypatch):
    source = tmp_path / "synthetic_source"
    source.mkdir()
    pd.DataFrame(
        {
            "patientunitstayid": range(100, 144),
            "age": range(36, 80),
            "admissionheight": [170.0] * 44,
            "admissionweight": [70.0] * 44,
        }
    ).to_parquet(source / "patient.parquet", index=False)
    entry = SnapshotEntry(
        snapshot_id="handoff-synthetic",
        database="eicu",
        release="synthetic",
        restriction="synthetic",
        role="evolve",
        path=str(source),
        manifest=input_hashes(source),
    )
    snapshots = tmp_path / "snapshots.json"
    snapshots.write_text(json.dumps([entry.model_dump()]))
    snapshots.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(snapshots))
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "baseline"))
    bound = {
        "database": "eicu",
        "path": str(source),
        "format": "parquet",
        "binding": "evaluator_snapshot",
        "snapshot_id": entry.snapshot_id,
        "registry_entry_sha256": canonical_sha256(entry.model_dump()),
    }
    idea, _ = generate(replace(ctx, source=ctx.source | bound))
    live = replace(ctx, source=bound, review_mode="interactive")
    assert register(live, idea)["status"] == "ok"
    assert review_checkpoint.pending(live.private_dir) is None
    result = dispatch_recorded(FREEZE, spec(idea), live)
    assert result.get("error_code") == review_checkpoint.REQUIRED
    assert_unfrozen(live)
    approval = review_checkpoint.pending(live.private_dir)
    assert approval["tool"] == FREEZE
    result = review_checkpoint.transact(
        live, decision={"action": "confirm", "digest": approval["digest"]}
    )
    assert result["status"] == "ok"
    assert (live.workspace / f"results/specs/{idea}.json").is_file()
    assert not (live.workspace / "tables/handoff.parquet").exists()


@pytest.mark.parametrize("change", ["window", "swapped", "pin"])
def test_freeze_refuses_unbound_column_transforms(ctx, change):
    idea, _ = generate(ctx)
    assert register(ctx, idea)["status"] == "ok"
    args = spec(idea)
    if change == "swapped":
        args["exposure"], args["outcome"] = args["outcome"], args["exposure"]
        args["method"]["arguments"]["model"] = {
            "outcome": "age",
            "covariates": ["height"],
        }
    elif change == "window":
        args["exposure"].update(
            window={"start_hours": 0, "end_hours": 24}, aggregation="mean"
        )
    else:
        args["exposure"]["absence"] = "as_recorded"
    assert (
        dispatch_recorded(FREEZE, args, ctx)["error_code"]
        == "discovery_candidate_changed"
    )
    assert_unfrozen(ctx)


@pytest.mark.parametrize(
    "alter", ["hold", "duplicate", "wrong_mapping", "blank_mapping"]
)
def test_candidate_must_have_one_ready_source_mapping(ctx, monkeypatch, alter):
    run = tools_ideas.run_idea_mining_dry_run

    def altered(**kwargs):
        dry = run(**kwargs)
        if alter == "hold":
            dry.discovery_records[0].go_no_go = "hold"
        elif alter == "duplicate":
            dry.executable_candidates.append(dry.executable_candidates[0])
        elif alter == "wrong_mapping":
            dry.executable_candidates[0].source_snapshot_id = "other-source"
        else:
            dry.executable_candidates[0].resolved_outcome_concept = ""
        return dry

    monkeypatch.setattr(tools_ideas, "run_idea_mining_dry_run", altered)
    idea, _ = generate(ctx)
    reason = "ambiguous" if alter == "duplicate" else "blocked"
    assert register(ctx, idea)["error_code"] == f"discovery_candidate_{reason}"
    assert_unfrozen(ctx)


@pytest.mark.parametrize(
    "artifact", ["missing", "truncated", "hardlink", "symlink", "fifo"]
)
def test_candidate_evidence_must_be_an_intact_regular_artifact(ctx, artifact):
    idea, evidence = generate(ctx)
    original = evidence.with_suffix(".copy")
    evidence.rename(original)
    if artifact == "truncated":
        evidence.write_bytes(b"{")
    elif artifact == "hardlink":
        os.link(original, evidence)
    elif artifact == "symlink":
        evidence.symlink_to(original)
    elif artifact == "fifo":
        os.mkfifo(evidence)
    assert register(ctx, idea)["error_code"] == "discovery_candidate_stale"
    assert_unfrozen(ctx)


@pytest.mark.parametrize(
    "idea,code",
    [
        (None, "pe_invalid_arguments"),
        ("", "pe_invalid_arguments"),
        ("handoff-partial", "discovery_candidate_invalid"),
    ],
)
def test_incomplete_handoff_coordinates_are_refused(ctx, idea, code):
    assert register(ctx, idea)["error_code"] == code
    assert_unfrozen(ctx)
