"""Shard 1 (Validators & Guards) verification tests for S3070-B rows."""

from __future__ import annotations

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
    ws = tmp_path / "ws"
    (ws / "code").mkdir(parents=True, exist_ok=True)
    (ws / "manuscript").mkdir(parents=True, exist_ok=True)
    return ToolContext(
        "s1-vg",
        "r1-vg",
        ws,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        tmp_path / "g.jsonl",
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


def test_leg208_036_038_042_target_trial_population_compile(tmp_path: Path) -> None:
    """LEG-208, LEG-036, LEG-038, LEG-042: pe_validators_target_trial compiles population provenance/windows/events."""
    ctx = _ctx(tmp_path)
    cohort = dict(
        cohort_name="demo_icu",
        database="miiv",
        n_stays=200,
        inclusion_criteria=["adult ICU stays", "first ICU stay"],
        outcome_columns=["mort_28d"],
    )
    rc = dict(
        research_question="Does early lactate predict 28-day mortality?",
        cohort=cohort,
        variables=[
            dict(
                name="age",
                dtype="float",
                role="demographic",
                description="0-24h from icu_admission",
            ),
            dict(
                name="mort_28d", dtype="int", role="outcome", description="whole_stay"
            ),
            dict(name="time_to_event", dtype="float", role="time", unit="days"),
        ],
    )
    crit = dict(
        id="c1",
        quote="include patients with mort_28d within first 24h",
        source="question",
        role="include",
        kind="condition_present",
        concepts_all_of=["mort_28d"],
        window={"start_hours": 0.0, "end_hours": 24.0},
    )
    trial = dict(
        treatment=dict(
            quote="early vasopressor",
            source="question",
            concepts=["norepi"],
            treatment_class="vasopressor",
        ),
        strategies=dict(
            quote="early vs defer",
            source="question",
            initiate_label="early",
            defer_label="defer",
        ),
        time_zero=dict(
            quote="ICU admission", source="question", hours_after_icu_admission=0.0
        ),
        grace_period=dict(quote="6h", source="question", hours=6.0),
        outcome=dict(quote="28d mortality", source="question", endpoint="mort_28d"),
    )
    res = dispatch(
        "pe_validators_target_trial",
        {"context": rc, "population": {"criteria": [crit]}, "trial": trial},
        ctx,
    )
    assert res["status"] == "ok" and res["data"]["findings"]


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
