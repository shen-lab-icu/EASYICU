"""Typed aggregate artifact shared by replication, export, and manuscript review."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

_DIRECTORY = "results/replication"
_ARTIFACT_NAME = re.compile(r"[a-p]{16}\.json\Z")
_SCHEMA = "easyicu.pi_engine.replication/1"
_RATIOS = {"or", "hr", "rr", "irr", "odds_ratio", "hazard_ratio", "risk_ratio", "rate_ratio",
           "incidence_rate_ratio", "prevalence_ratio"}
_DIFFERENCES = {"coefficient", "rd", "risk_difference", "mean_difference"}
_DIFF_RE = r"^(?:definitions|units|absence_semantics|rule_elements|missing_components|window)_mismatch$"
_DEF_DIFF = Annotated[str, Field(pattern=_DIFF_RE)]
_REASON_RE = r"^(?:no_verified_source|registered_mapping_missing|concept_producer_unavailable|guard_blocked|table_build_failed|small_cell|table_receipt_mismatch|primary_definitions_unavailable|absence_semantics_mismatch|evidence_unavailable|frozen_aggregation_mismatch|frozen_definition_mismatch|method_failed|estimate_unavailable)$"
_REASON = Annotated[str, Field(pattern=_REASON_RE)]

class _Effect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(ge=10, multiple_of=10)
    estimate: FiniteFloat
    ci_low: FiniteFloat
    ci_high: FiniteFloat
    measure: str

    @model_validator(mode="after")
    def usable_interval(self) -> _Effect:
        if not self.ci_low <= self.estimate <= self.ci_high or self.ci_low == self.ci_high:
            raise ValueError("Invalid effect interval.")
        if self.measure.lower() in _RATIOS and self.ci_low <= 0:
            raise ValueError("Ratio intervals must be positive.")
        return self

    @property
    def direction(self) -> int | None:
        measure = self.measure.lower()
        if measure in _RATIOS | _DIFFERENCES:
            null = int(measure in _RATIOS)
            return (self.estimate > null) - (self.estimate < null)
        return None


class _DatabaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["replicated_estimate", "not_estimable", "concept_unavailable", "source_unavailable"]
    reason: _REASON | None = None
    n: int | None = None
    estimate: FiniteFloat | None = None
    ci_low: FiniteFloat | None = None
    ci_high: FiniteFloat | None = None
    measure: str | None = None
    concept_gaps: dict[str, Literal["absent", "missing_is_unknown"]] = Field(default_factory=dict)
    definition_differences: dict[str, list[_DEF_DIFF]] = Field(default_factory=dict)
    direction: Literal[-1, 0, 1] | None = None
    direction_agreement: bool | None = None
    ci_overlap: bool | None = None

    @model_validator(mode="after")
    def supported_effect(self) -> _DatabaseResult:
        fields = self.model_dump(include=set(_Effect.model_fields))
        diffs = {x for r in self.definition_differences.values() for x in r}
        if self.status == "replicated_estimate":
            if self.reason or "absence_semantics_mismatch" in diffs:
                raise ValueError("Incompatible estimate cannot be replicated.")
            _Effect.model_validate(fields)
        elif not self.reason or any(value is not None for value in fields.values()):
            raise ValueError("Unavailable estimates require a reason and suppressed effect fields.")
        return self


class _Pooled(BaseModel):
    model_config = ConfigDict(extra="forbid")
    databases_pooled: int
    reason: str | None = None
    method: str | None = None
    estimate: FiniteFloat | None = None
    ci_low: FiniteFloat | None = None
    ci_high: FiniteFloat | None = None
    i_squared: FiniteFloat | None = None
    tau_squared: FiniteFloat | None = None
    scale: Literal["identity", "log"] | None = None
    measure: str | None = None


class _Concordance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["concordant", "discordant", "insufficient"]
    direction_agreement: bool | None
    ci_overlap: bool | None


class ReplicationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["easyicu.pi_engine.replication/1"] = _SCHEMA
    primary_database: str
    primary_term: str
    method: str
    primary: _Effect
    databases: dict[str, _DatabaseResult]
    pooled: _Pooled
    concordance: _Concordance


def replication_artifacts(workspace: Path) -> list[Path]:
    root = workspace / _DIRECTORY
    if root.resolve() != root:
        return []
    return [path for path in sorted(root.glob("*.json"))
            if _ARTIFACT_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file()]
