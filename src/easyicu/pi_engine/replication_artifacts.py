"""Typed aggregate artifact shared by replication, export, and manuscript review."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, model_validator

from .contracts import EngineConfig, FlowStep, ToolContext
from .guard import _unique_pairs, guard_output

_DIRECTORY = "results/replication"
_PROGRESS = "receipts/replication_progress.json"
DatabaseState = Literal["queued", "running", "done", "failed"]
_PROGRESS_SCHEMA = TypeAdapter(dict[str, DatabaseState])
_ARTIFACT_NAME = re.compile(r"[a-p]{16}\.json\Z")
_SCHEMA = "easyicu.pi_engine.replication/1"
_RATIOS = {"or", "hr", "rr", "irr", "odds_ratio", "hazard_ratio", "risk_ratio", "rate_ratio",
           "incidence_rate_ratio", "prevalence_ratio"}
_DIFFERENCES = {"coefficient", "rd", "risk_difference", "mean_difference"}
_DIFF_RE = r"^(?:definitions|units|absence_semantics|rule_elements|missing_components|window)_mismatch$"
_DEF_DIFF = Annotated[str, Field(pattern=_DIFF_RE)]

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
    reason: str | None = None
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
    cohort_flow: list[FlowStep] = Field(default_factory=list)

    @model_validator(mode="after")
    def supported_effect(self) -> _DatabaseResult:
        fields = self.model_dump(include=set(_Effect.model_fields))
        if self.status == "replicated_estimate":
            diffs = self.definition_differences.values()
            marked = any("absence_semantics_mismatch" in v for v in diffs)
            if marked or self.reason in {"absence_semantics_mismatch", "evidence_unavailable"}:
                raise ValueError("Refused replication cannot carry an estimate.")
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
    primary_cohort_flow: list[FlowStep] = Field(default_factory=list)


def write_replication_progress(workspace: Path, states: dict[str, DatabaseState]) -> None:
    from .tools_results import _write_artifact

    _write_artifact(workspace, _PROGRESS, _PROGRESS_SCHEMA.dump_json(states))


def read_replication_progress(workspace: Path) -> dict[str, DatabaseState]:
    from .tools_data import get_packaged_registry
    from .tools_results import _open_artifact

    try:
        with _open_artifact(workspace, _PROGRESS) as handle:
            body = handle.read(4097)
            if len(body) > 4096:
                return {}
            states = _PROGRESS_SCHEMA.validate_python(
                json.loads(body, object_pairs_hook=_unique_pairs)
            )
    except (OSError, ValueError, RecursionError):
        return {}
    registered = {entry.name for entry in get_packaged_registry()}
    return states if states.keys() <= registered else {}


def replication_run_card(run: Path, receipt: dict) -> dict:
    from .tools_data import get_packaged_registry
    from .tools_results import _IO_ERRORS, _open_artifact

    projection = {"reports": [], "incomplete": False}
    config = EngineConfig.model_validate(receipt["engine_config"])
    ctx = ToolContext("", run.name, run, {}, config, run / "guard_log.jsonl")
    registered = {entry.name for entry in get_packaged_registry()}
    limit = 4 << 20
    deliverables = receipt.get("deliverables")
    if not isinstance(deliverables, list):
        return {"reports": [], "incomplete": True}
    for item in deliverables:
        if not (
            isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and item["path"].strip()
            and isinstance(item.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
        ):
            projection["incomplete"] = True
            continue
        path = item["path"]
        directory, _, filename = path.rpartition("/")
        if directory != _DIRECTORY or not _ARTIFACT_NAME.fullmatch(filename):
            continue
        try:
            with _open_artifact(run, path) as handle:
                body = handle.read(limit + 1)
            if len(body) > limit or hashlib.sha256(body).hexdigest() != item["sha256"]:
                raise ValueError("Replication report does not match the run receipt.")
            raw = json.loads(body, object_pairs_hook=_unique_pairs)
            report = ReplicationReport.model_validate(raw, strict=True)
            flows = {report.primary_database: report.primary_cohort_flow}
            flows.update((db, row.cohort_flow) for db, row in report.databases.items())
            if len(flows) <= len(report.databases) or not flows.keys() <= registered:
                raise ValueError("Replication databases are unrecognized or repeated.")
            data = {
                db: [step.model_dump(exclude={"reason"}) for step in steps]
                for db, steps in flows.items()
            }
            public, verdict = guard_output({"status": "ok", "data": data}, ctx)
            if verdict == "blocked":
                raise ValueError("Replication flow was withheld by the privacy guard.")
            projection["reports"].append(public["data"])
        except (*_IO_ERRORS, KeyError, ValueError, RecursionError):
            projection["incomplete"] = True
    return projection


def replication_artifacts(workspace: Path) -> list[Path]:
    root = workspace / _DIRECTORY
    if root.resolve() != root:
        return []
    return [path for path in sorted(root.glob("*.json"))
            if _ARTIFACT_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file()]
