"""Advisory comparisons between discovery reporting and the typed ledger summary."""

from __future__ import annotations

import re
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .contracts import ToolContext, ToolResult
from .validator_rules import read_rule
from .validators import _MANUSCRIPT, _feedback, _finding, _read

_TYPED = re.compile(r"^\s*Discovery disclosure\s*:\s*(\{[^\n]*\})\s*$", re.I | re.M)


class Disclosure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idea_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")


class _TypedClaim(Disclosure):
    attempts: int = Field(strict=True, ge=0)
    confirmation_status: str
    adjustment: str


def _prose_claims(text, ctx):
    confirmation = read_rule("discovery_confirmation", skills_dir=ctx.skills_dir)
    adjustment = read_rule("discovery_adjustment", skills_dir=ctx.skills_dir)
    claims = {field: set() for field in ("attempts", "confirmation_status", "adjustment")}
    for pattern in read_rule("discovery_attempts", skills_dir=ctx.skills_dir):
        claims["attempts"].update(map(int, re.findall(pattern, text)))
    for sentence in re.split(r"[.!?。！？;；\n]+", text):
        # Match the more specific status first, consuming its text before
        # examining the rest of the sentence for conflicting claims.
        for status, pattern in confirmation.items():
            if re.search(pattern, sentence):
                claims["confirmation_status"].add(status)
                sentence = re.sub(pattern, "", sentence)
        if re.search(adjustment["other"], sentence):
            claims["adjustment"].add("other")
        if re.search(adjustment["bh"], sentence):
            claims["adjustment"].add("other" if re.search(adjustment["negated"], sentence) else "benjamini_hochberg")
    return claims


def disclosure_check(params: Disclosure, ctx: ToolContext, summary: dict) -> ToolResult:
    try:
        manuscript = re.sub(r"<!--.*?-->", "", normalize("NFKC", _read(ctx.workspace, _MANUSCRIPT).decode()), flags=re.S)
    except (OSError, ValueError):
        manuscript = ""
    claims = _prose_claims(_TYPED.sub("", manuscript).casefold(), ctx)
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
