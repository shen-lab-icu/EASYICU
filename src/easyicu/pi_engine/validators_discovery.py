"""Advisory comparisons between discovery reporting and the typed ledger summary."""

from __future__ import annotations

import re
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .contracts import ToolContext, ToolResult
from .validators import _MANUSCRIPT, _feedback, _finding, _read

_TYPED = re.compile(r"^\s*Discovery disclosure\s*:\s*(\{[^\n]*\})\s*$", re.I | re.M)
_COUNTS = (
    r"(?:attempted|tested|evaluated|records?|includes?)\s+(\d+)\s+(?:ideas?|hypothes[ie]s|attempts?|candidates?)\b",
    r"\b(\d+)\s+(?:ideas?|hypothes[ie]s|attempts?|candidates?)\s+(?:was|were)\s+(?:attempted|tested|evaluated)\b",
    r"(?:尝试了?|检验了?|台账记录)\s*(\d+)\s*(?:次尝试|个(?:想法|假设|候选))",
)
_CONFIRMATION = {
    "replication_unavailable": r"(?:confirmation|replication|external validation) (?:was )?unavailable|(?:无法|不能)(?:外部验证|复现)",
    "replication_failed": r"replication (?:execution|tool) (?:failed|errored)|复现(?:工具|运行)失败",
    "not_run": r"(?:confirmation|replication|external validation) (?:was )?not (?:run|performed|attempted)|尚未(?:复现|外部验证)",
    "not_confirmed": (
        r"\b(?:not confirmed|not replicated|failed to replicate)\b|"
        r"(?:confirmation|replication|external validation) (?:was )?(?:unsuccessful|failed|negative|did not succeed)|"
        r"未(?:获确认|通过(?:外部验证|复现))|(?:外部验证|复现)失败"
    ),
    "confirmed": (
        r"\b(?:confirmed|replicated)\b|"
        r"(?:confirmation|replication|external validation) (?:was )?(?:successful|succeeded)|"
        r"通过(?:外部验证|复现)|已(?:确认|复现)"
    ),
}
_BH = r"benjamini[\s‐‑–—-]+hochberg|(?<![a-z])bh(?![a-z])|本杰明尼[\s‐‑–—-]*霍赫贝格"
_OTHER = r"bonferroni|holm(?:[ -]bonferroni)?|no (?:multiplicity|multiple.testing) (?:adjustment|correction)|未(?:进行|做)多重检验校正"
_NEGATED = r"\b(?:not|never|without|no)\b|未(?:采用|使用|应用|做)|没有"


class Disclosure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idea_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")


class _TypedClaim(Disclosure):
    attempts: int = Field(strict=True, ge=0)
    confirmation_status: str
    adjustment: str


def _prose_claims(text):
    claims = {field: set() for field in ("attempts", "confirmation_status", "adjustment")}
    for pattern in _COUNTS:
        claims["attempts"].update(map(int, re.findall(pattern, text)))
    for sentence in re.split(r"[.!?。！？;；\n]+", text):
        # Match the more specific status first, consuming its text before
        # examining the rest of the sentence for conflicting claims.
        for status, pattern in _CONFIRMATION.items():
            if re.search(pattern, sentence):
                claims["confirmation_status"].add(status)
                sentence = re.sub(pattern, "", sentence)
        if re.search(_OTHER, sentence):
            claims["adjustment"].add("other")
        if re.search(_BH, sentence):
            claims["adjustment"].add("other" if re.search(_NEGATED, sentence) else "benjamini_hochberg")
    return claims


def disclosure_check(params: Disclosure, ctx: ToolContext, summary: dict) -> ToolResult:
    try:
        manuscript = re.sub(r"<!--.*?-->", "", normalize("NFKC", _read(ctx.workspace, _MANUSCRIPT).decode()), flags=re.S)
    except (OSError, ValueError):
        manuscript = ""
    claims = _prose_claims(_TYPED.sub("", manuscript).casefold())
    problems = []
    for block in _TYPED.findall(manuscript):
        try:
            typed = _TypedClaim.model_validate_json(block)
            if typed.idea_id != params.idea_id:
                continue
            for field in claims:
                claims[field].add(getattr(typed, field))
        except ValidationError:
            problems.append(_finding("discovery_disclosure_invalid", "The structured discovery disclosure is invalid.",
                                     "Give the idea name, attempt total, confirmation status and adjustment.", _MANUSCRIPT))
    rows = [row for row in summary["attempts_by_number"].values() if row["idea"] == params.idea_id]
    if not rows:
        problems.append(_finding("discovery_idea_missing", "The reported idea has no discovery attempt in the ledger.",
                                 "Name a reported idea with a recorded attempt.", _MANUSCRIPT))
    expected = {
        "attempts": summary["attempts"], "confirmation_status": next(
            (row["confirmation_status"] for row in rows if row["confirmation_status"] != "not_run"), "not_run"
        ), "adjustment": summary["adjustment"],
    }
    for field, values in claims.items():
        label = field.split("_", 1)[0]
        if not values:
            problems.append(_finding(f"discovery_{label}_missing", f"The manuscript omits discovery {label}.",
                                     "Disclose the ledger summary value in the manuscript.", _MANUSCRIPT))
        elif values != {expected[field]}:
            problems.append(_finding(f"discovery_{label}_mismatch", f"The reported discovery {label} disagrees with the ledger.",
                                     "Reconcile the disclosure with the ledger summary.", _MANUSCRIPT))
    return _feedback(problems)
