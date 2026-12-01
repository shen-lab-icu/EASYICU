"""Stable, immutable records for individual repair decisions."""

from dataclasses import dataclass
from typing import Literal

from .ast_edits import digest


@dataclass(frozen=True, slots=True)
class Attempt:
    legacy_class: str
    rule_id: str
    before_ast_hash: str | None
    after_ast_hash: str | None
    outcome: Literal["APPLIED", "ROLLED_BACK", "ADVISORY"]

    @classmethod
    def record(cls, rule, before, after, outcome):
        return cls(
            rule.legacy_class, rule.rule_id, digest(before), digest(after), outcome
        )
