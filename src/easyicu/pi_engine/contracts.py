"""Frozen pi-engine contracts (lead-owned). Units code against these; changes go through the lead."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic import PrivateAttr, ValidationInfo

ToolGroup = Literal[
    "data",          # sources, cohorts, outcomes, analysis-table export (M1a)
    "concepts",      # registered definitions and variants (M1a); off in raw_tables_mode
    "methods",       # survival, landmark, IPTW/PSM, regression, trajectory (M1b)
    "results",       # results JSON, figures, manuscript, references (M1c)
    "validators",    # definition/flow/small-cell/privacy validators (M3)
    "validators_w2", # scientific integrity feedback (W2)
    "numeric_audit", # manuscript number binding (M3)
    "literature",    # offline literature/prior-art lookup (M1c, optional)
    "export",        # final deliverable packaging (M1c)
    "sandbox",       # guarded local code execution (M5)
    "replicate",     # cross-database replication (XR)
    "ideas",         # idea mining signals (IM1) and generation (PM8)
    "safeguards",     # discovery prespecification and confirmation (IM2)
]
GuardStatus = Literal["passed", "redacted", "blocked"]
ENGINE_TOOL_PREFIX = "pe_"
PUBMED_EMAIL = re.compile(
    r"\A(?=.{0,100}\Z)(?!.*[0-9]{6})(?:[A-Za-z0-9_+%-]+(?:\.[A-Za-z0-9_+%-]+)*@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,})?\Z"
)


class EngineConfig(BaseModel):
    """Per-session engine selection and ablation toggles; recorded in every run receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    engine: Literal["pi", "legacy"] = "legacy"
    disabled_tool_groups: tuple[ToolGroup, ...] = ()
    disabled_tools: tuple[str, ...] = ()
    disabled_skills: tuple[str, ...] = ()
    # Concept tools off; raw source tables mounted read-only for the sandbox; still guarded.
    raw_tables_mode: bool = False
    subagents: bool = False
    allow_external_figure_upload: bool = Field(default=False, strict=True)
    min_cell: int = 10
    round_to: int = 10
    literature_strategy: Literal["offline_staged", "pubmed"] = "offline_staged"
    pubmed_question: str = Field(default="", max_length=500, exclude=True, repr=False)
    pubmed_email: str = Field(default="", max_length=100, exclude=True, repr=False)

    @field_validator("pubmed_email", mode="before")
    def validate_pubmed_email(cls, value: str) -> str:
        if isinstance(value, str) and PUBMED_EMAIL.fullmatch(value):
            return value
        detail = {"type": "value_error", "ctx": {"error": "invalid PubMed email"}}
        raise ValidationError.from_exception_data(cls.__name__, [detail])

    @field_validator("min_cell", mode="before")
    @classmethod
    def _validate_min_cell(cls, value: object) -> int:
        if type(value) is not int or value < 10:
            raise ValueError("privacy: min_cell must be an integer of at least 10")
        return value


@dataclass(frozen=True)
class ToolContext:
    """What a tool may touch. ``workspace`` is the per-run directory (layout in INTERFACES.md)."""

    session_id: str
    run_id: str
    workspace: Path
    source: Mapping[str, Any]  # bound data source: {"database": ..., "path": ..., "format": ...}
    config: EngineConfig
    guard_log: Path  # JSONL, one line per model-visible output
    literature_packet: Path | None = None
    skills_dir: Path | None = None
    private_dir: Path | None = None
    review_mode: Literal["off", "interactive"] = "off"
    pubmed_egress: bool = False
    proxy_env: Mapping[str, str] | None = None


class ToolResult(BaseModel):
    """Raw tool output before the guard. ``data`` must already be aggregate-shaped."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "error"]
    summary: str = Field(max_length=2000)
    data: dict[str, Any] = Field(default_factory=dict)
    files: list[str] = Field(default_factory=list)  # workspace-relative paths written
    error_code: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str  # "pe_<group>_<verb>", unique
    group: ToolGroup
    description: str  # model-facing, short, no benchmark wording
    params: type[BaseModel]
    run: Callable[[BaseModel, ToolContext], ToolResult]
    mutating: bool = False


# Results document (the deliverable contract M1c writes and M3 validates).
class FlowStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step: str
    n: int | None
    excluded: int | None = None
    reason: str | None = None


class Definition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["population", "exposure", "outcome", "covariate", "other"]
    key: str  # registered concept/score key, or "custom:<name>"
    variant: str | None = None
    note: str | None = None
    absence_coded_negative: bool | None = Field(
        default=None, strict=True, description="Whether the analysis coded absent table values as negative.",
    )


NotEstimable = Literal[
    "concept_unavailable",
    "outcome_horizon_unavailable",
    "insufficient_events",
    "model_not_identifiable",
    "design_not_supported",
    "computation_failed",
    "source_unavailable",
]
EstimateStatus = Literal["delivered", "completed_with_suppression", "not_estimable"]
ENDPOINT_LABELS = ("endpoint_id", "variant_id")
_ESTIMATE_METADATA = (*ENDPOINT_LABELS, "not_estimable_reason", "error_code")


class Estimate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    label: str
    measure: str  # e.g. HR, OR, RR, RD, mean_difference, proportion
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    n: int | None = None
    events: int | None = None
    method: str
    model_id: str | None = None
    supported: bool = True
    unsupported_reason: str | None = None
    endpoint_id: str | None = None
    variant_id: str | None = None
    declared_status: EstimateStatus | None = Field(default=None, alias="status", exclude=True)
    not_estimable_reason: NotEstimable | None = None
    error_code: str | None = None


    _min_cell: int = PrivateAttr(default=EngineConfig().min_cell)

    def completion_status(self, min_cell: int) -> EstimateStatus:
        EngineConfig._validate_min_cell(min_cell)
        if self.unsupported_reason == "small_cell" or (
            self.supported
            and any(count is not None and count < min_cell for count in (self.n, self.events))
        ):
            return "completed_with_suppression"
        return "delivered" if self.supported else "not_estimable"

    @computed_field
    @property
    def status(self) -> EstimateStatus:
        return self.completion_status(self._min_cell)

    @model_validator(mode="after")
    def _validate_status(self, info: ValidationInfo):
        self._min_cell = (info.context or {}).get("min_cell", self._min_cell)
        if type(self._min_cell) is not int or self._min_cell < 10:
            raise ValueError("privacy: min_cell must be an integer of at least 10")
        recorded = (info.context or {}).get("recorded_min_cell", self._min_cell)
        if self.declared_status not in (None, self.completion_status(recorded)):
            raise ValueError("estimate status disagrees with support or suppression")
        if self.not_estimable_reason is not None and (
            self.status != "not_estimable"
            or self.unsupported_reason in get_args(NotEstimable)
            and self.unsupported_reason != self.not_estimable_reason
        ):
            raise ValueError("estimate reason disagrees with support or the unsupported reason")
        self._min_cell = max(self._min_cell, recorded)
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = {
            key: value
            for key, value in handler(self).items()
            if value is not None or key not in _ESTIMATE_METADATA
        }
        if self.declared_status is None and not any(key in data for key in _ESTIMATE_METADATA):
            data.pop("status", None)
        return data


class ResultTable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    columns: list[str]
    rows: list[list[Any]]


class ResultsDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["easyicu.pi_engine.results/1"] = "easyicu.pi_engine.results/1"
    question: str
    database: str
    cohort_flow: list[FlowStep]
    definitions: list[Definition]
    estimates: list[Estimate]
    tables: list[ResultTable] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)  # workspace-relative
    limitations: list[str] = Field(default_factory=list)
    citation_keys: list[str] = Field(default_factory=list)
    min_cell: int = Field(default=10, ge=10, strict=True)

    @model_validator(mode="before")
    def _restore_min_cell(cls, data: Any, info: ValidationInfo) -> Any:
        if isinstance(data, dict) and info.context and "min_cell" in data:
            info.context["recorded_min_cell"] = data["min_cell"]
        return data
