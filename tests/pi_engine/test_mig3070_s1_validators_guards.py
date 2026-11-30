"""Shard 1 (Validators & Guards) verification tests for S3070-B rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.webserver.pi_copilot import provider_credentials as pc
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.webserver.pi_copilot.provider_config import PiProviderConfigStore
from easyicu.webserver.pi_copilot.provider_credentials import (
    CredentialBackend,
    ProviderCredentials,
)


def _ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path.resolve()
    ws = root / "ws"
    (ws / "code").mkdir(parents=True, exist_ok=True)
    (ws / "manuscript").mkdir(parents=True, exist_ok=True)
    return ToolContext(
        "s1-vg",
        "r1-vg",
        ws,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        root / "g.jsonl",
    )


class _MemoryBackend(CredentialBackend):
    def __init__(self) -> None:
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, account: str) -> str | None:
        return self.store.get((service, account))

    def set_password(self, service: str, account: str, password: str) -> None:
        self.store[(service, account)] = password

    def delete_password(self, service: str, account: str) -> None:
        self.store.pop((service, account), None)


def _check_coercion(tmp_path: Path, bad_src: str, good_src: str) -> None:
    ctx = _ctx(tmp_path)
    (ctx.workspace / "code" / "bad.py").write_text(bad_src, "utf-8")
    (ctx.workspace / "code" / "good.py").write_text(good_src, "utf-8")
    bad = dispatch("pe_validators_coercion", {"script_path": "code/bad.py"}, ctx)
    good = dispatch("pe_validators_coercion", {"script_path": "code/good.py"}, ctx)
    assert bad["status"] == "ok" and bad["data"]["findings"]
    assert good["status"] == "ok" and good["data"]["findings"] == []


def test_leg189_024_026_coercion_ast_provenance_support(tmp_path: Path) -> None:
    """LEG-189, LEG-024, LEG-026: coercion reaches ast_semantics, provenance, support."""
    hdr = (
        "import pandas as pd\nraw = df['lact']\n"
        "parsed = pd.to_numeric(raw, errors='coerce')\n"
        "loss = int((parsed.isna() & raw.notna()).sum())\n"
    )
    _check_coercion(
        tmp_path,
        f"{hdr}out = {{'loss': loss}}\n",
        f"{hdr}if loss > 0:\n    raise ValueError('loss')\n",
    )


def test_leg025_195_coercion_statics_numeric_reduction(tmp_path: Path) -> None:
    """LEG-025 & LEG-195: coercion reaches preflight_statics & numeric_reduction."""
    hdr = "import pandas as pd\ndf = pd.read_parquet('x.parquet')\nhigh = df['lact'] > 2.0\n"
    _check_coercion(
        tmp_path, f"{hdr}n = int(high).sum()\n", f"{hdr}n = int(high.sum())\n"
    )


def test_leg207_literature_source_integrity(tmp_path: Path) -> None:
    """LEG-207: pe_validators_literature_completeness exercises literature_source_integrity."""
    ctx = _ctx(tmp_path)
    ms = ctx.workspace / "manuscript" / "manuscript.md"
    ms.write_text("# Study\nPrior work [@singer2016; @broken_ref].\n", "utf-8")
    rev = {"recency": "method_classic", "recency_years": 5, "assessed_year": 2026}
    ok_cite = dict(
        key="singer2016",
        title="Sepsis-3 Consensus Definitions",
        authors=["Singer M"],
        year="2016",
        venue="JAMA",
        doi="10.1001/jama.2016.0287",
        pmid="26903338",
        review=rev,
    )
    bad_cite = dict(key="broken_ref", title="", authors=[], year="1800", venue="")
    ok_scr = dict(
        citation_key="singer2016",
        source="pubmed",
        disposition="include",
        evidence_role="definition",
        rationale="Core definition",
    )
    bad_scr = dict(ok_scr, citation_key="broken_ref", evidence_role="related_context")
    lit_bad = dict(
        research_question="Q",
        citations=[ok_cite, bad_cite],
        screening_decisions=[ok_scr, bad_scr],
    )
    bad = dispatch(
        "pe_validators_literature_completeness", {"literature": lit_bad}, ctx
    )
    assert bad["status"] == "ok" and bad["data"]["findings"]

    ms.write_text("# Study\nPrior work [@singer2016].\n", "utf-8")
    lit_good = dict(
        research_question="Q", citations=[ok_cite], screening_decisions=[ok_scr]
    )
    good = dispatch(
        "pe_validators_literature_completeness", {"literature": lit_good}, ctx
    )
    assert good["status"] == "ok" and good["data"]["findings"] == []


def test_leg185_figure_empty_source_rejected(tmp_path: Path) -> None:
    """LEG-185: pe_validators_figure_reconciliation rejects empty figure sources fail-closed."""
    ctx = _ctx(tmp_path)
    results_path = ctx.workspace / "results" / "result_tables.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    nonempty = {
        "id": "plot",
        "title": "Group summary",
        "columns": ["term", "estimate"],
        "rows": [["Marker", 5.0]],
    }
    empty = {**nonempty, "rows": []}
    doc = {
        "question": "Compare groups",
        "database": "miiv",
        "cohort_flow": [],
        "definitions": [],
        "estimates": [],
        "tables": [nonempty],
    }
    results_path.write_text(json.dumps(doc), "utf-8")

    bad = dispatch(
        "pe_validators_figure_reconciliation",
        {"source": empty, "upstream_table": "plot"},
        ctx,
    )
    assert bad["status"] == "ok"
    assert {f["code"] for f in bad["data"]["findings"]} == {"figure_source_mismatch"}

    clean = dispatch(
        "pe_validators_figure_reconciliation",
        {"source": nonempty, "upstream_table": "plot"},
        ctx,
    )
    assert clean["status"] == "ok" and clean["data"]["findings"] == []

    results_path.write_text(json.dumps({**doc, "tables": [empty]}), "utf-8")
    both_empty = dispatch(
        "pe_validators_figure_reconciliation",
        {"source": empty, "upstream_table": "plot"},
        ctx,
    )
    assert both_empty["status"] == "ok"
    assert {f["code"] for f in both_empty["data"]["findings"]} == {
        "figure_source_mismatch"
    }


def test_leg208_036_038_042_target_trial_population_compile(tmp_path: Path) -> None:
    """LEG-208, LEG-036, LEG-038, LEG-042: pe_validators_target_trial compiles population provenance/windows/events."""
    ctx = _ctx(tmp_path)
    binary = {
        "dtype": "int64",
        "observed_domain": {"n_unique": 2, "is_binary": True, "levels": [0, 1]},
    }
    rc = dict(
        research_question="Does early vasopressor in shock reduce 28-day mortality?",
        cohort=dict(
            cohort_name="demo_icu",
            database="miiv",
            n_stays=100,
            id_columns=["stay_id"],
            n_patients=100,
            outcome_columns=["mort_28d"],
        ),
        target_outcome="mort_28d",
        variables=[
            {"name": "stay_id", "dtype": "int64", "role": "id"},
            {"name": "age", "dtype": "float64", "role": "demographic", "unit": "years"},
            {"name": "los_icu", "dtype": "float64", "role": "outcome", "unit": "days"},
            {"name": "death", "role": "outcome", **binary},
            {"name": "mort_28d", "role": "outcome", **binary},
            {
                "name": "followup_days_28d",
                "dtype": "float64",
                "role": "outcome",
                "unit": "days",
            },
            {
                "name": "death_time",
                "dtype": "float64",
                "observation_semantics": {
                    "kind": "conditional_event_time",
                    "event_status_column": "death",
                    "representative_column": "death_time",
                    "time_origin": "icu_admission",
                    "time_unit": "h",
                },
            },
            {"name": "shock", "analysis_window": "icu_admission[0,6]h", **binary},
            {
                "name": "vaso_ind_onset_time",
                "dtype": "float64",
                "analysis_window": "icu_admission[0,30]h",
            },
            {
                "name": "other_vaso_onset_time",
                "dtype": "float64",
                "analysis_window": "icu_admission[0,30]h",
            },
        ],
    )
    clean_crit = dict(
        id="c1",
        quote="shock",
        source="question",
        role="include",
        kind="condition_present",
        concepts_all_of=["shock"],
        window={"start_hours": 0.0, "end_hours": 6.0},
    )
    trial = dict(
        treatment=dict(
            quote="early vasopressor",
            source="question",
            concepts=["vaso_ind", "other_vaso"],
            treatment_class="vasoactive",
        ),
        strategies=dict(
            quote="early vs defer",
            source="question",
            initiate_label="early",
            defer_label="defer",
        ),
        time_zero=dict(
            quote="Six hours", source="question", hours_after_icu_admission=6.0
        ),
        grace_period=dict(quote="One day", source="question", hours=24.0),
        outcome=dict(quote="28-day mortality", source="question", endpoint="mort_28d"),
        indication=dict(quote="shock", source="question", criterion_ids=["c1"]),
        confounders=[
            {
                "name": "age",
                "source": "question",
                "clinical_rationale": "Age informs risk.",
            }
        ],
    )

    bad_crit = dict(clean_crit, concepts_all_of=["missing_cond"])
    bad = dispatch(
        "pe_validators_target_trial",
        {"context": rc, "population": {"criteria": [bad_crit]}, "trial": trial},
        ctx,
    )
    assert bad["status"] == "ok"
    assert {f["code"] for f in bad["data"]["findings"]} == {
        "target_trial_binding_incomplete"
    }
    assert "analysis_plan/target_trial/population/population_inclusion_not_applied" in {
        f["location"] for f in bad["data"]["findings"]
    }

    clean = dispatch(
        "pe_validators_target_trial",
        {"context": rc, "population": {"criteria": [clean_crit]}, "trial": trial},
        ctx,
    )
    assert clean["status"] == "ok" and clean["data"]["findings"] == []


def test_leg043_provider_credentials_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LEG-043: ProviderCredentials rejects non-desktop remember and stores/resolves/deletes on desktop."""
    backend = _MemoryBackend()
    creds = ProviderCredentials(
        tmp_path / "provider.json",
        lambda p, body: p.write_text(body, encoding="utf-8"),
        backend=backend,
    )
    cfg = {
        "EASYICU_PI_PROVIDER": "deepseek",
        "EASYICU_PI_BASE_URL": "https://api.deepseek.com/v1",
        "EASYICU_PI_API": "openai-completions",
        "EASYICU_PI_API_KEY": "sk-synth-demo-0000",
    }
    monkeypatch.setattr(pc, "deployment_kind", lambda: "web")
    with pytest.raises(PiCopilotError):
        creds.save(cfg, remember=True)

    monkeypatch.setattr(pc, "deployment_kind", lambda: "desktop")
    creds.save(cfg, remember=True)
    assert creds.is_remembered(cfg) and len(creds.remembered()) == 1

    blank = {**cfg, "EASYICU_PI_API_KEY": ""}
    assert creds.resolve(blank)["EASYICU_PI_API_KEY"] == "sk-synth-demo-0000"
    creds.delete(creds.remembered()[0]["id"])
    assert creds.remembered() == [] and creds.resolve(blank)["EASYICU_PI_API_KEY"] == ""

    assert PiProviderConfigStore(
        config_path=tmp_path / "cfg.json", credential_backend=backend
    )
