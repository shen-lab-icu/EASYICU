"""Frozen pi-engine contracts (lead-owned). Units code against these; changes go through the lead."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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
    min_cell: int = 10
    round_to: int = 10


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
    n: int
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
