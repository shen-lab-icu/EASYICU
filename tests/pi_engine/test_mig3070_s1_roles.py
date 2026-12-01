"""Shard 1 (Roles) verification tests for S3070-B PRESENT-untested rows."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from easyicu.pi_engine import ideas_signals
from easyicu.pi_engine.builder_context import population_context_from_build
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.discovery_safeguards import latest_protocol
from easyicu.pi_engine.registry import all_tools, dispatch
from tests.support.pi_plan_locks import with_plan_authority

AGENTS_DIR = Path(__file__).parents[2] / "src/easyicu/pi_engine/agents"
READM = "icu_stay_is_readmission"
WIN24 = {"start_hours": 0.0, "end_hours": 24.0}
MODEL = {"outcome": READM, "covariates": ["lact", "age", "crea"]}


def _ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path.resolve()
    ws = root / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = EngineConfig(engine="pi")
    return with_plan_authority(ToolContext("s1", "r1", ws, {"database": "miiv"}, cfg, root / "g.jsonl"))


def _ep(
    eid: str, prio: str, kind: str, out: str, exp: str, meas: str, tool: str
) -> dict:
    keys = ("id", "priority", "kind", "outcome", "exposure", "measure", "method_tool")
    return dict(zip(keys, (eid, prio, kind, {"key": out}, exp, meas, tool)))


def _freeze_args(**overrides) -> dict:
    m_args = {"table_path": "tables/cohort.parquet", "model": MODEL}
    ep0 = _ep(
        "ep_primary", "primary", "effect", READM, "lact", "OR", "pe_methods_logistic"
    )
    return {
        "idea_id": "idea-lactate-readm",
        "discovery_db": "miiv",
        "population": {"adult": True, "icu_stays": "first", "age_min": 18},
        "exposure": {"key": "lact", "window": WIN24, "aggregation": "max"},
        "outcome": {"key": READM},
        "covariates": [{"key": "age"}, {"key": "crea"}],
        "method": {"tool": "pe_methods_logistic", "arguments": m_args},
        "index_time": {"anchor": "landmark", "landmark_hours": 24.0},
        "endpoints": [ep0],
        **overrides,
    }


def _frontmatter(path: Path) -> dict:
    m = re.match(r"^---\n(.*?)\n---\n", path.read_text("utf-8"), re.DOTALL)
    assert m is not None
    return yaml.safe_load(m.group(1))


def test_s3052_001_002_planner_semantics_handoff(tmp_path: Path) -> None:
    """S3052-001 & S3052-002: planner freezes concepts/windows and hands timing to extraction/review."""
    ctx = _ctx(tmp_path)
    age_criterion = {"key": "age", "action": "include", "window": WIN24, "missing_policy": "exclude"}
    population = {"adult": True, "icu_stays": "first", "age_min": 18, "criteria": [age_criterion]}
    frozen = dispatch("pe_spec_freeze", _freeze_args(population=population), ctx)
    assert frozen["status"] == "ok" and frozen["data"]["sha256"]
    proto = latest_protocol(ctx)
    assert proto is not None and proto.index_time.landmark_hours == 24.0
    assert proto.exposure.key == "lact"

    ck = (
        "criterion_id",
        "key",
        "action",
        "window",
        "missing_policy",
        "n_before",
        "n_excluded",
        "n_remaining",
    )
    crit = dict(
        zip(ck, ("adult_age", "age", "include", WIN24, "exclude", 240, 40, 200))
    )
    tz = {
        "anchor": "icu_landmark",
        "time_zero_hours": 24.0,
        "binding_policy": "candidate",
    }
    pop = {"index_stay": "first", "bounds": {"age_min": 18.0}, "criteria": [crit]}
    pc = {
        "schema_version": 1,
        "database": "miiv",
        "population": pop,
        "time_zero": tz,
        "dialysis": {"status": "disabled", "used": []},
        "cohort_size": {"rounded_n": 200, "suppressed": False},
        "variables": {},
        "definitions": {},
    }
    pop_ctx = population_context_from_build({"population_context": pc})
    assert pop_ctx is not None and pop_ctx["time_zero"]["time_zero_hours"] == 24.0
    assert len(pop_ctx["population"]["criteria"]) == 1

    est = {
        "id": "est_or",
        "label": "Lactate readmission OR",
        "measure": "OR",
        "estimate": 1.45,
        "ci_low": 1.12,
        "ci_high": 1.88,
        "n": 200,
        "events": 40,
        "method": "logistic_regression",
        "supported": True,
    }
    rec = dispatch(
        "pe_results_record",
        {
            "question": "Does lactate associate with ICU readmission?",
            "database": "miiv",
            "cohort_flow": [{"step": "Eligible ICU stays", "n": 200}],
            "definitions": [
                {"role": "exposure", "key": "lact"},
                {"role": "outcome", "key": READM},
            ],
            "estimates": [est],
        },
        ctx,
    )
    assert rec["status"] == "ok"

    calls_path = ctx.workspace / "receipts" / "analysis_calls.json"
    calls_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_build(crit_end_hours: float) -> None:
        rules = {
            "landmark": {"hours": 24.0},
            "criteria": {
                "c1": {
                    **age_criterion,
                    "window": {"start_hours": 0.0, "end_hours": crit_end_hours},
                }
            },
        }
        build = {
            "path": "tables/cohort.parquet",
            "definitions": [
                {"key": "population", "population_rules": rules},
                {"key": "lact", "window": WIN24},
            ],
        }
        calls_path.write_text(
            json.dumps({"builder_definitions": [build], "analyses": []}), "utf-8"
        )

    window = WIN24 | {"origin": "icu_landmark"}
    timing = {
        "from_records": True,
        "time_zero": "icu_landmark",
        "windows": {
            "lact": window,
            "time_anchor:operational_definition": window,
            "time_anchor:observation_window": window,
        },
    }
    _write_build(72.0)
    bad_timing = dispatch("pe_validators_timing", timing, ctx)
    assert bad_timing["status"] == "ok"
    assert {f["code"] for f in bad_timing["data"]["findings"]} == {
        "post_time_zero_eligibility", "cohort_predicate_window_mismatch",
    }

    _write_build(24.0)
    clean_timing = dispatch("pe_validators_timing", timing, ctx)
    assert clean_timing["status"] == "ok" and clean_timing["data"]["findings"] == []


def test_s3052_005_visualization_figure_and_qa_handoff(tmp_path: Path) -> None:
    """S3052-005: figure claim boundary and visual QA handoff on generated SVG."""
    ctx = _ctx(tmp_path)
    figs = ctx.workspace / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    hdr = '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
    (figs / "clean.svg").write_text(
        f'{hdr}<text x="20" y="30" font-size="12">Lactate</text>'
        '<text x="20" y="120" font-size="12">OR 1.45</text></svg>',
        "utf-8",
    )
    (figs / "overlap.svg").write_text(
        f'{hdr}<text x="20" y="30" font-size="14">Primary Effect Estimate</text>'
        '<text x="22" y="31" font-size="14">Secondary Overlapping Label</text></svg>',
        "utf-8",
    )
    clean_qa = dispatch(
        "pe_validators_visual_qa", {"figure_path": "figures/clean.svg"}, ctx
    )
    bad_qa = dispatch(
        "pe_validators_visual_qa", {"figure_path": "figures/overlap.svg"}, ctx
    )
    assert clean_qa["status"] == "ok" and clean_qa["data"]["findings"] == []
    assert bad_qa["status"] == "ok" and len(bad_qa["data"]["findings"]) >= 1

    panel = {
        "panel_id": "A",
        "supports": "Adjusted OR",
        "cannot_prove": "Causal effect",
    }
    fig = {
        "contract_path": "figures/clean.json",
        "contract_sha256": "a" * 64,
        "figure_id": "fig1",
        "tier": "primary_publication",
        "supports": "Adjusted association of lactate with readmission",
        "cannot_prove": "Causal effect",
        "boundary_source": "selected_research_design",
        "panels": [panel],
    }
    audit = {
        "status": "complete",
        "boundary_ready": True,
        "claim_ceiling": "analysis_only",
        "figures": [fig],
        "errors": [],
    }
    boundary = dispatch("pe_validators_figure_boundaries", {"audit": audit}, ctx)
    assert boundary["status"] == "ok" and boundary["data"]["findings"] == []


def test_s3052_011_133_analyzer_to_writer_and_auditor_handoff(tmp_path: Path) -> None:
    """S3052-011 & S3052-133: recorded aggregate results feed writer and auditor numeric check."""
    ctx = _ctx(tmp_path)
    est = {
        "id": "est_or",
        "label": "Lactate readmission OR",
        "measure": "OR",
        "estimate": 1.45,
        "ci_low": 1.12,
        "ci_high": 1.88,
        "n": 200,
        "events": 40,
        "method": "logistic_regression",
        "supported": True,
    }
    rec_args = {
        "question": "Does lactate associate with ICU readmission?",
        "database": "miiv",
        "cohort_flow": [{"step": "Eligible ICU stays", "n": 200}],
        "estimates": [est],
    }
    assert dispatch("pe_results_record", rec_args, ctx)["status"] == "ok"

    sections = {
        "title": "Lactate and ICU Readmission",
        "abstract": "Among 200 ICU stays, lactate had OR 1.45 (95% CI 1.12-1.88).",
        "introduction": "Elevated lactate reflects hypoperfusion in critical care.",
        "methods": "We fitted a multivariable logistic regression model in 200 stays.",
        "results": "Adjusted OR was 1.45 (95% CI 1.12-1.88); invented OR was 9.99.",
        "discussion": "Associational findings support risk stratification.",
        "limitations": "Observational design precludes causal inference.",
    }
    written = dispatch("pe_results_write_manuscript", {"sections": sections}, ctx)
    assert (
        written["status"] == "ok"
        and (ctx.workspace / "manuscript" / "manuscript.md").exists()
    )

    aud_tools = [
        t.strip() for t in _frontmatter(AGENTS_DIR / "auditor.md")["tools"].split(",")
    ]
    assert any(t.startswith("pe_numeric_audit") for t in aud_tools)
    assert not any(t.startswith("pe_sandbox") for t in aud_tools)

    audit = dispatch("pe_numeric_audit_manuscript", {}, ctx)
    assert audit["status"] == "ok" and audit["data"]["findings"]


def test_s3052_013_idea_miner_handoff_to_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3052-013: idea miner feasibility/novelty output binds cleanly into frozen planner protocol."""
    ctx = _ctx(tmp_path)
    for fn in ("_pubmed_query_records", "_medrxiv_query", "_clinicaltrials_query"):
        monkeypatch.setattr(ideas_signals, fn, lambda *a, **kw: ([], None))
    nov_args = {
        "idea": "Early lactate clearance and ICU readmission",
        "idea_key": "idea-lactate-clearance",
        "population": "adult ICU stays",
        "exposure": "lact",
        "outcome": READM,
        "feasibility_n": 240,
        "feasibility_events": 45,
        "probe_demo": False,
    }
    nov = dispatch("pe_ideas_novelty", nov_args, ctx)
    assert nov["status"] == "ok" and nov["data"]["feasibility"]["label"]

    frozen = dispatch(
        "pe_spec_freeze", _freeze_args(idea_id="idea-lactate-clearance"), ctx
    )
    assert frozen["status"] == "ok"
    entry = json.loads(
        (ctx.workspace / "receipts" / "discovery.jsonl")
        .read_text("utf-8")
        .splitlines()[-1]
    )
    assert entry["idea_id"] == "idea-lactate-clearance"
    assert entry["sha256"] == frozen["data"]["sha256"]


def test_s3052_130_six_focused_roles_scoped_allowlists() -> None:
    """S3052-130: all six scientific roles exist with strictly scoped tool allowlists."""
    expected = {"planner", "reviewer", "analyst", "writer", "auditor", "idea_miner"}
    assert expected.issubset({p.stem for p in AGENTS_DIR.glob("*.md")})
    registered = {t.name for t in all_tools(EngineConfig(engine="pi"))}
    allow = {}
    for role in expected:
        meta = _frontmatter(AGENTS_DIR / f"{role}.md")
        assert meta["name"] == role
        pats = [tok.strip() for tok in meta["tools"].split(",") if tok.strip()]
        allow[role] = {
            n
            for n in registered
            if any(n.startswith(p[:-1]) if p.endswith("*") else n == p for p in pats)
        }
        assert allow[role], f"Role {role} matched zero registered tools"

    assert not any(n.startswith(("pe_sandbox", "pe_data")) for n in allow["writer"])
    assert not any(n.startswith("pe_sandbox") for n in allow["auditor"])
    assert not any(n.startswith("pe_results") for n in allow["idea_miner"])
    assert any(n.startswith("pe_sandbox") for n in allow["analyst"])
