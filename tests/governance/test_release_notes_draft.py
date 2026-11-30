"""Keep the release draft's repair and definition claims scoped to their sources."""

import re
from pathlib import Path

import pytest


DRAFT = Path(__file__).resolve().parents[2] / "docs/release/RELEASE_NOTES_v0.1_DRAFT.md"


@pytest.fixture
def draft():
    return DRAFT.read_text(encoding="utf-8")


def test_train21_upgrade_requires_a_pi_path(draft):
    disclosure = draft.split("## Disclosure", 1)[1].split("\n## ", 1)[0]
    prose = " ".join(disclosure.split())
    assert "covers only the `engine=pi` gateway and the headless pi launcher" in prose
    assert "Upgrade to a build that includes the train21 fix" in prose
    assert "select `engine=pi` in web/desktop Copilot" in prose
    assert "use that build's headless pi launcher" in prose
    for path in ("`engine=legacy` (default)", "`easyicu-research-agent`"):
        assert f"{path} — TODO(source: le_legacyerr)" in disclosure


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
