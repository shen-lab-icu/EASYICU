"""Keep the release draft's repair and definition claims scoped to their sources."""

import re
from pathlib import Path

import pytest


DRAFT = Path(__file__).resolve().parents[2] / "docs/release/RELEASE_NOTES_v0.1_DRAFT.md"


@pytest.fixture
def draft():
    return DRAFT.read_text(encoding="utf-8")


@pytest.fixture
def disclosure(draft):
    return draft.split("## Disclosure", 1)[1].split("\n## ", 1)[0]


def test_train21_upgrade_requires_a_pi_path(disclosure):
    prose = " ".join(disclosure.split())
    assert "covers only the `engine=pi` gateway and the headless pi launcher" in prose
    assert "Upgrade to a build that includes the train21 fix" in prose
    assert "select `engine=pi` in web/desktop Copilot" in prose
    assert "use that build's headless pi launcher" in prose
    assert "`le_e3ern` `6e2389d6b`" in prose


@pytest.mark.parametrize(
    ("path", "finding", "scope"),
    [
        pytest.param(
            "On-device repair (L)",
            "10 of 11 applicable error types",
            ("`engine=legacy` (default)", "`easyicu-research-agent`"),
            id="legacy",
        ),
        pytest.param(
            "Web/desktop Copilot job status (W)",
            "1 of 6 applicable error types",
            (),
            id="copilot-job-status",
        ),
        pytest.param(
            "External-policy repair (E)",
            "0 affected error types",
            ("both revisions",),
            id="external-policy",
        ),
        pytest.param(
            "The `engine=pi` gateway control (P)",
            "0 affected error types",
            ("development tip",),
            id="pi-gateway",
        ),
    ],
)
def test_disclosure_reports_synthetic_counts_by_path(disclosure, path, finding, scope):
    (bullet,) = [
        " ".join(bullet.split())
        for bullet in disclosure.split("\n- ")[1:]
        if bullet.startswith(path)
    ]
    assert f"**{finding}**" in bullet
    for term in scope:
        assert term in bullet


def test_legacy_and_copilot_fix_remains_pending(disclosure):
    prose = " ".join(disclosure.split())
    assert "In v0.1.4 (`aa660efab`) and at the current development tip" in prose
    assert "on-device repair and Copilot job-status paths could put table text" in prose
    assert "measured the same counts at both revisions" in prose
    assert "Both paths remain affected pending the fix" in prose
    assert "`fixed in TODO(source: le_legacyfix train)`" in prose
    assert "TODO(source: le_legacyerr)" not in prose


def test_audit_citation_excludes_private_paths(draft):
    assert not re.search(r"\b(?:codex_[\w.-]+|agy_[\w.-]+|s732h2|_data|_wt)/", draft)
    assert "pre-release synthetic error-path audit" in " ".join(draft.split())


@pytest.mark.parametrize(
    ("report", "terms"),
    [
        (
            "LDUOFIX3",
            (
                "Shared resolver",
                "MIMIC-IV",
                "eICU",
                "audited",
                "f2810bf11",
                "60e543fc6",
            ),
        ),
        ("LDBNDREV", ("daily urine", "`urine24`", "`urine24_est`")),
    ],
)
def test_urine_definition_report_scope(draft, report, terms):
    (row,) = [line for line in draft.splitlines() if f"DEF_DIFF_{report}.md" in line]
    for term in terms:
        assert term in row


def test_data_flow_cites_gateway_refusal_update(draft):
    section = draft.split("## Egress gateway scope", 1)[1].split("\n## ", 1)[0]
    assert "(../DATA_FLOW.md)" in section
    assert "`010f1ff43`" in section
