"""Prespecification, ordered dispatch receipts and append-only discovery results."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime
import json
import os
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AfterValidator, StrictBool, StrictFloat, StrictInt, model_validator
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, StringConstraints, ValidationError, WithJsonSchema
from pydantic.json_schema import SkipJsonSchema

from easyicu.databases.profiles import get_database_profile
from easyicu.pi_engine.definition_variants import stated_definitions
from easyicu.research_agent.authority.filesystem import AnchoredDirectory
from easyicu.research_agent.planning import question_requirements as questions
from easyicu.research_agent.canonical_json import canonical_json, sha256_bytes
from easyicu.research_agent.contracts.effect_scale import describe_effect_scale
from easyicu.research_agent.methods.multiple_testing import _benjamini_hochberg
from easyicu.research_agent.planning.target_trial_spec import TargetTrialSpec
from easyicu.concept_output_sources import (
    COMPOSITE_CONCEPT_OUTPUT_SOURCES,
    CONCEPT_OUTPUT_LOAD_SOURCES,
)
from easyicu.resources import registered_derived_outcome_ids, registered_variant_ids
from easyicu.runtime.platform_compat import SecureDirectory, secure_directory_tree

from .builder_aki import AKI_REFERENCE_VALUES
from .contracts import Estimate, ToolContext, ToolResult, ToolSpec
from . import discovery_adjustment as adjustment
from . import discovery_handoff as handoff
from . import plan_revision
from . import review_checkpoint as review
from .errors import mask
from .guard import guard_output, safe_file_part, _unsafe_text, _unique_pairs
from .review_checkpoint import PlanLockIntegrityError
from .tools_data import _run_build_table
from .receipts import _utc_now
from .restricted_clearance import _MORTALITY_COLUMNS, method_clearance, refusal
from .tools_data import BuildTableParams, ConceptColumn, Population, LandmarkHours, LANDMARK_HOURS_METADATA
from .tools_data import _output_names
from .tools_results import _IO_ERRORS, _open_artifact, _workspace_lock, _write_artifact
from .validators import _read
from .validators_discovery import Disclosure, disclosure_check

_BINDINGS = "receipts/discovery.jsonl"
_LEDGER = "results/ideas/ledger.jsonl"
_ADJUSTMENT = "benjamini_hochberg"
_UNAVAILABLE = "replication_unavailable"
_MINIMUM = 10
Confirmation = Literal["not_run", "confirmed", "not_confirmed", "replication_unavailable", "replication_failed"]
IdeaKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")]


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Idea(_Params):
    idea_id: IdeaKey


class Method(_Params):
    tool: str = Field(pattern=r"^pe_methods_[a-z_0-9]+$")
    arguments: dict[str, JsonValue]


class NegativeControl(_Params):
    outcome: ConceptColumn
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=12, max_length=500)]


def _protocol_text(value: str) -> str:
    if not value or _unsafe_text(value):
        raise ValueError("Unsafe protocol text")
    return value


ProtocolText = Annotated[
    str,
    StringConstraints(min_length=1, strip_whitespace=True, max_length=2000),
    AfterValidator(_protocol_text),
]
_Requirement = Annotated[questions.QuestionRequirement, WithJsonSchema({"type": "object"})]
StrictFiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]
ProtocolLevel = ProtocolText | StrictBool | StrictInt | StrictFiniteFloat


class Estimand(_Params):
    population_summary: ProtocolText
    contrast: ProtocolText
    measure: ProtocolText
    intercurrent: ProtocolText


class IndexTime(_Params):
    anchor: Literal["icu_admission", "landmark"]
    landmark_hours: LandmarkHours | None = None

    @model_validator(mode="after")
    def landmark_binding(self) -> IndexTime:
        if (self.anchor == "landmark") != (self.landmark_hours is not None):
            raise ValueError("Landmark hours are required exactly when the anchor is landmark")
        return self


class Endpoint(_Params):
    id: ProtocolText
    priority: Literal["primary", "secondary"]
    kind: Literal["effect", "prevalence", "incidence", "descriptive", "survival", "contrast"]
    outcome: ConceptColumn
    exposure: ProtocolText | None = None
    levels: tuple[ProtocolLevel, ProtocolLevel] | None = None
    measure: Literal[
        "OR",
        "RR",
        "HR",
        "RD",
        "mean_difference",
        "median_difference",
        "proportion",
        "rate",
        "RMST",
        "AUROC",
    ]
    subgroup: ProtocolText | None = None
    method_tool: ProtocolText | None = Field(
        default=None, pattern=r"^pe_methods_[a-z0-9_]+$"
    )


class SensitivityVariant(_Params):
    id: ProtocolText
    axis: Literal["timing", "missingness", "cohort", "outcome_definition", "functional_form"]
    change: ProtocolText


class Spec(Idea):
    discovery_db: str
    population: Population
    exposure: ConceptColumn | None = None
    outcome: ConceptColumn
    covariates: list[adjustment.AdjustmentColumn] = Field(max_length=40)
    method: Method
    target_trial: TargetTrialSpec | None = None
    negative_control: NegativeControl | None = None
    kind: Literal["confirmatory", "discovery", "descriptive"] | None = None
    question: ProtocolText | None = None
    requirements: list[_Requirement] | None = Field(
        None, description="Each request needs id (r1-r6), kind, verbatim quote, coverage (plan), concepts?, clauses?.",
    )
    _question_record: dict[str, JsonValue] | None = PrivateAttr(default=None)
    _handoff_binding: dict[str, str] | None = PrivateAttr(default=None)
    estimand: Estimand | None = None
    index_time: IndexTime | None = None
    endpoints: list[Endpoint] | None = None
    sensitivity_variants: list[SensitivityVariant] | None = None
    amends: IdeaKey | None = None
    # The live revision request supplies this form after analysis.
    revision: SkipJsonSchema[plan_revision.RevisionEvidence | None] = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_covariates(cls, value: object) -> object:
        if isinstance(value, dict) and isinstance(
            columns := value.get("covariates"), list
        ):
            return value | {
                "covariates": [
                    {"key": item} if isinstance(item, str) else item for item in columns
                ]
            }
        return value

    @model_validator(mode="after")
    def endpoint_bindings(self) -> Spec:
        endpoints = self.endpoints or []
        for entries in (endpoints, self.sensitivity_variants or []):
            if len({entry.id for entry in entries}) != len(entries):
                raise ValueError("Protocol identifiers must be unique within each list.")
        unexposed = endpoints and all(
            ep.kind in {"prevalence", "incidence", "descriptive"} for ep in endpoints
        )
        if self.exposure is None and self.kind != "descriptive" and not unexposed:
            raise ValueError("Exposure is required for this spec")
        return self

    def _frozen_payload(self) -> dict[str, JsonValue]:
        # Keep explicit nulls on legacy fields so existing freeze hashes stay valid.
        legacy = {"exposure", "target_trial", "negative_control"}
        items = self.model_dump(mode="json").items()
        return {name: item for name, item in items if name in legacy or item is not None}

    def table(self) -> BuildTableParams:
        relative = self.method.arguments["table_path"]
        path = PurePosixPath(relative)
        if relative != f"tables/{path.stem}.parquet":
            raise ValueError("Use a named Parquet table under tables/.")
        return BuildTableParams(
            name=path.stem,
            population=self.population,
            concepts=[
                column
                for column in (self.exposure, self.outcome, *self.covariates)
                if column is not None
            ],
        )


class _Primary(_Params):
    measure: str | None = None
    estimate: float | None = Field(default=None, allow_inf_nan=False)
    ci_low: float | None = Field(default=None, allow_inf_nan=False)
    ci_high: float | None = Field(default=None, allow_inf_nan=False)
    p_value: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    n: int | None = None
    events: int | None = None
    reason: str | None = None


class _Attempt(_Params):
    event: Literal["attempt"] = "attempt"
    idea_id: IdeaKey
    spec_hash: str | None
    status: Literal["frozen", "exploratory", "deviation"]
    changed_fields: list[str]
    outcome_read_order: Literal["before_freeze", "after_freeze", "not_observed"]
    primary: _Primary
    estimate_ref: str | None = None
    confirmation_status: Confirmation = "not_run"
    started_at: datetime
    finished_at: datetime


class _Confirmation(_Params):
    event: Literal["confirmation"] = "confirmation"
    attempt: int
    idea_id: IdeaKey
    spec_hash: str
    confirmation_status: Confirmation
    negative_control: dict[str, JsonValue]
    started_at: datetime
    finished_at: datetime


def _append(ctx: ToolContext, relative: str, entry: dict) -> None:
    path = PurePosixPath(relative)
    data = canonical_json(entry, trailing_newline=True)
    if entry["event"] in {"deviation", "freeze"}:
        if entry["event"] == "freeze" and any(
            row["event"] == "freeze" and row["idea_id"] == entry["idea_id"]
            for row in _events(ctx, relative)
        ):
            return
        previous = b""
        with suppress(FileNotFoundError):
            previous = _read(ctx.workspace, relative)
        if previous and not previous.endswith(b"\n"):
            previous += b"\n"
        _write_artifact(ctx.workspace, relative, previous + data.encode())
        return
    with secure_directory_tree(ctx.workspace, path.parts[:-1], create=True) as directory:
        fd = directory.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())


def _events(ctx: ToolContext, relative: str) -> list[dict]:
    try:
        return [json.loads(line, object_pairs_hook=_unique_pairs) for line in _read(ctx.workspace, relative).splitlines()]
    except FileNotFoundError:
        return []


def _db(database: str) -> str:
    profile = get_database_profile(database)
    return profile.parent_key or profile.key


def _spec_path(idea: str) -> str:
    if not safe_file_part(idea):
        raise ValueError("Use a disclosure-safe idea name.")
    return f"results/specs/{idea}.json"


def _spec_names(path):
    with suppress(FileNotFoundError), SecureDirectory(path) as directory:
        names = os.listdir(directory.fd if directory.fd is not None else path)
        return {name.removesuffix(".json") for name in names if name.endswith(".json")}
    return set()


def assert_plan_lock_byte_identity(ctx, idea_id=None, *, retry=None, check_run_input=True) -> dict[str, str]:
    from .registry import _RUNNING_TOOL

    if check_run_input and review.active.get() is None and not _RUNNING_TOOL.get():
        review.assert_run_input(ctx)
    try:
        index = {}
        if ctx.private_dir is not None:
            with suppress(FileNotFoundError):
                index = json.loads(_read(ctx.private_dir, "plan_locks/index.json"),
                                   object_pairs_hook=_unique_pairs)
        live = _spec_names(ctx.workspace / "results/specs")
        freezes = [row for row in _events(ctx, _BINDINGS) if row["event"] == "freeze"]
        recorded = {row["idea_id"]: row["sha256"] for row in freezes}
        if not isinstance(index, dict) or len(freezes) != len(recorded):
            raise ValueError
        anchors = _spec_names(ctx.private_dir / "plan_locks") if ctx.private_dir else set()
        if anchors and not review.plan_authority_available(ctx):
            raise ValueError
        staged = anchors - {"index", *index}
        if staged:
            if retry is None or staged != {retry[0]}:
                raise ValueError
            idea, expected = retry
            with _open_artifact(ctx.private_dir, f"plan_locks/{idea}.json") as anchor:
                digest = sha256_bytes(anchor.read())
            if idea in recorded and idea not in live:
                raise ValueError
            if expected not in (None, digest) or recorded.pop(idea, digest) != digest:
                raise ValueError
        if index != recorded or live - staged != index.keys() or index.keys() - anchors:
            raise ValueError
        for idea in live if idea_id is None else live & {idea_id}:
            filename = _spec_path(idea)
            with (_open_artifact(ctx.workspace, filename) as spec,
                  _open_artifact(ctx.private_dir, f"plan_locks/{idea}.json") as anchor):
                payload = spec.read()
                if payload != anchor.read() or sha256_bytes(payload) != (digest if idea in staged else index[idea]):
                    raise ValueError
        return index
    except review._INVALID as exc:
        raise PlanLockIntegrityError("Frozen plan lock failed byte-identity verification.") from exc


def _methods(ctx):
    from .registry import all_tools

    config = ctx.config.model_copy(update={"disabled_tools": (), "disabled_tool_groups": ()})
    return {tool.name: tool.params for tool in all_tools(config) if tool.group == "methods"}


def _error(
    code: str, summary: str, data: dict[str, JsonValue] | None = None
) -> ToolResult:
    return ToolResult(status="error", error_code=code, summary=summary, data=data or {})


def _spec_error(*fields: str) -> ToolResult:
    data = {"invalid_fields": list(fields)}
    return _error("invalid_discovery_spec", "Check the discovery spec.", data)


def _registered_keys() -> set[str]:
    return set().union(
        registered_variant_ids(),
        registered_derived_outcome_ids(),
        AKI_REFERENCE_VALUES,
        COMPOSITE_CONCEPT_OUTPUT_SOURCES,
        CONCEPT_OUTPUT_LOAD_SOURCES,
    )


def _registration_errors(spec: Spec, design: BuildTableParams) -> list[str]:
    keys = {"outcome.key": spec.outcome.key}
    if spec.exposure:
        keys["exposure.key"] = spec.exposure.key
    for i, column in enumerate(spec.covariates):
        keys[f"covariates[{i}].key"] = column.key
    errors = []
    if spec.negative_control:
        key = spec.negative_control.outcome.key
        keys["negative_control.outcome.key"] = key
        if key in {c.key for c in design.concepts}:
            errors.append("negative_control.outcome.key: duplicate analysis column")
    if protocol := spec.target_trial:
        if spec.outcome.key != protocol.outcome.endpoint:
            errors.append("outcome.key: must match target_trial.outcome.endpoint")
        for i, key in enumerate(protocol.treatment.concepts):
            keys[f"target_trial.treatment.concepts[{i}]"] = key
        keys["target_trial.outcome.endpoint"] = protocol.outcome.endpoint
    for i, endpoint in enumerate(spec.endpoints or ()):
        keys[f"endpoints[{i}].outcome.key"] = endpoint.outcome.key
        if endpoint.exposure is not None:
            keys[f"endpoints[{i}].exposure"] = endpoint.exposure
    roster = _registered_keys()
    if protocol:
        roster.add("death_time")
        roster.update(f"{key}_onset_time" for key in protocol.treatment.concepts)
    for field, key in keys.items():
        if key not in roster or _unsafe_text(key):
            errors.append(f"{field}: expected a registered concept key")
    return errors


def _registered(spec: Spec, design: BuildTableParams) -> bool:
    return not _registration_errors(spec, design)


def _endpoint(model):
    return next((model[key] for key in ("outcome", "event", "event_time", "death_hours") if isinstance(model.get(key), str)), None)


def _describe_variables(tool: str, model: dict) -> list[dict] | None:
    return model["variables"] if tool == "pe_methods_describe" else None


def _build_question_record(
    spec: Spec, payload: dict[str, JsonValue], inputs: set[str]
) -> dict:
    from easyicu.research_agent.planning.requirement_typing import shadow
    from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep

    question, requirements = spec.question, spec.requirements
    if question is None or not requirements:
        raise ValueError("Requirements need a protocol question.")
    roster = _registered_keys()
    if questions.question_requirement_problems(
        requirements, question=question, roster=roster, named=()
    ):
        raise ValueError("Invalid question requirements.")
    for item in requirements:
        notes = [item.note, item.note_full]
        if gap := item.gap:
            notes.extend([gap.concept, gap.detail, gap.detail_full])
        if any(_unsafe_text(text) for text in notes if text is not None):
            raise ValueError("Requirement descriptions must be safe protocol text.")
    method = spec.method.tool.removeprefix("pe_methods_")
    step = AnalysisStep(
        step_id="discovery", intent=method, method=method, inputs=sorted(inputs)
    )
    plan = AnalysisPlan(research_question=question, steps=[step])
    judged = questions.judge_question_requirements(
        requirements,
        plan=plan,
        question=question,
        family_template=False,
        relatives=lambda concept: {concept},
        check_gap=lambda _: ("unverified", "No verified gap in the frozen protocol."),
    )
    context_sha256 = sha256_bytes(canonical_json(payload).encode())
    coverage = questions._coverage(judged, context_sha256=context_sha256, plan=plan)
    record = questions.question_requirements_record(
        route="outline",
        plan=plan,
        requirements=requirements,
        named=(),
        judged=judged,
        unstated=(),
        coverage=coverage,
        denoted={
            concept: {concept} for item in requirements for concept in item.concepts
        },
        sealed=(),
    )
    typed = shadow.record_requirement_parts(judged, plan=plan, source_name=spec.discovery_db)
    return {"plan": plan.model_dump(mode="json"), "record": record, "typed": typed}


def _freeze(spec: Spec, ctx: ToolContext) -> ToolResult:
    if not review.plan_authority_available(ctx):
        return _error("plan_lock_authority_unavailable", "Private plan lock authority is unavailable.")

    try:
        field = "idea_id"
        relative = _spec_path(spec.idea_id)
        if spec.idea_id == "index":
            raise ValueError
        field = "discovery_db"
        spec.discovery_db = _db(spec.discovery_db)
        methods = _methods(ctx)
        for i, endpoint in enumerate(spec.endpoints or ()):
            if endpoint.method_tool and endpoint.method_tool not in methods:
                return _spec_error(f"endpoints[{i}].method_tool: unknown tool")
        method = methods.get(spec.method.tool)
        if method is None:
            return _spec_error("method.tool: expected a registered method tool")
        arguments = spec.method.arguments
        if spec.method.tool == "pe_methods_describe":
            model = arguments.get("model")
            if isinstance(model, dict) and isinstance(
                variables := model.get("variables"), list
            ):
                model["variables"] = [
                    {"column": v} if isinstance(v, str) else v for v in variables
                ]
        try:
            if "revision" in arguments:
                spec.revision = plan_revision.RevisionEvidence.model_validate(arguments.pop("revision"))
            params = method.model_validate(arguments)
        except ValidationError as exc:
            from .registry import _invalid_fields

            fields = []
            details = _invalid_fields(exc, method.model_json_schema())
            for error, detail in zip(exc.errors(include_input=False), details):
                field = "method.arguments: invalid value"
                if error["type"] == "extra_forbidden":
                    field = "method.arguments: unexpected field"
                elif not _unsafe_text(detail):
                    field = mask(f"method.arguments.{detail}")
                fields.append(field)
            return _spec_error(*fields)
        spec.method.arguments = params.model_dump(mode="json")
        field = "method.arguments.table_path"
        try:
            table = spec.table()
        except ValidationError as exc:
            error = exc.errors(include_input=False)[0]
            if error["loc"] == ("name",):
                return _spec_error(f"{field}: invalid table name")
            if error["loc"] == () and error["type"] == "value_error":
                return _spec_error("covariates: use distinct analysis columns")
            raise
        field = "method.arguments.model"
        model = spec.method.arguments["model"]
        columns = {column.key for column in table.concepts}
        bound = _endpoint(model) == spec.outcome.key
        if spec.target_trial is not None and model.get("strategy") == "clone_censor":
            bound = model["death_hours"] == "death_time"
        if (variables := _describe_variables(spec.method.tool, model)) is not None:
            described = {variable["column"] for variable in variables}
            bound = spec.outcome.key in described <= columns
        exposure_key = spec.exposure.key if spec.exposure else None
        group = model.get("group_by")
        if exposure_key is None and group in columns:
            group = None
        exposure = model.get("onset_hours", model.get("treatment", group))
        if exposure is None and exposure_key in (model.get("covariates") or ()):
            exposure = exposure_key
        model_covariates = set(model.get("covariates") or ())
        for role in ("confounder_history", "baseline", "inclusions", "exclusions"):
            model_covariates.update(model.get(role) or ())
        for role in ("censoring", "icu_exit_hours", "endpoint_observed"):
            if column := model.get(role):
                model_covariates.add(column)
        if not model_covariates <= columns or any(map(_unsafe_text, model_covariates)):
            return _spec_error("method.arguments.model: undeclared column")
        if not _registered(spec, table):
            return _spec_error(*_registration_errors(spec, table))
        if not bound or exposure != exposure_key:
            return _spec_error("method.arguments.model: bind exposure and outcome")
        if terms := adjustment.roster(spec):
            if reason := adjustment.check(spec, terms, model, _table_design(table)["columns"]):
                return _adjustment_refusal(reason)
        payload = spec._frozen_payload()
        if spec.requirements is not None:
            field = "requirements"
            inputs = {spec.outcome.key, *model_covariates}
            inputs.update((exposure_key,) if exposure_key else ())
            payload["_question_record"] = _build_question_record(
                spec, payload, inputs | described if variables is not None else inputs
            )
    except (KeyError, TypeError, ValueError) as exc:
        reason = (
            mask(str(exc))
            if field == "requirements" and not isinstance(exc, ValidationError)
            else "invalid or unsupported value"
        )
        return _spec_error(f"{field}: {reason}")
    with _workspace_lock(ctx.workspace):
        if spec.idea_id.startswith(handoff.PREFIX):
            binding = payload["_handoff_binding"] = {}
            if denied := handoff.validate_freeze(ctx, spec, binding=binding):
                return denied
            if ctx.review_mode == "interactive" and review.active.get() is None:
                return review._result(review.REQUIRED)
        content = canonical_json(payload).encode()
        digest = sha256_bytes(content)
        index = assert_plan_lock_byte_identity(ctx, retry=(spec.idea_id, digest))
        if spec.idea_id in index and index[spec.idea_id] != digest:
            return _error("spec_already_frozen", "This idea already has a different frozen spec.")
        if spec.amends and spec.amends not in index:
            return _error("amends_not_frozen", "The amendment must name a frozen spec.")
        if spec.target_trial is not None and spec.idea_id not in index:
            from .validators_w2b import review_recorded_trial
            trial_review = review_recorded_trial(ctx, spec)
            if trial_review.status != "ok" or trial_review.data["findings"]:
                return _error("pe_invalid_arguments", "Trial approval is blocked.")
        if spec.revision and (denied := plan_revision.prepare(ctx, spec, methods)):
            return denied
        if review.active.get() and not spec.revision:
            if spec.amends and plan_revision.completed(ctx, spec.amends):
                return plan_revision.refusal("stale_receipt")
            if gated := _run_build_table(table, ctx, freeze=("pe_spec_freeze", spec.model_dump(mode="json", exclude_unset=True))):
                return gated
        if spec.idea_id not in index:
            with secure_directory_tree(ctx.private_dir, ("plan_locks",), create=True) as selected, AnchoredDirectory.open(selected.path) as authority:
                # The unindexed anchor authenticates retries until the index commits.
                if authority.is_absent(anchor := f"{spec.idea_id}.json"):
                    authority.replace_bytes(anchor, content, require_absent=True)
            _write_artifact(ctx.workspace, relative, content)
            if spec.amends and not any(
                row["event"] == "deviation" and row["idea_id"] == spec.idea_id
                for row in _events(ctx, _LEDGER)
            ):
                deviation = {
                    "event": "deviation",
                    "idea_id": spec.idea_id,
                    "amends": spec.amends,
                    "spec_hash": digest,
                    "timestamp": _utc_now(),
                }
                _append(ctx, _LEDGER, deviation)
            _append(ctx, _BINDINGS, {"event": "freeze", "idea_id": spec.idea_id,
                                     "sha256": digest, "timestamp": _utc_now(),
                                     "path": _table_key(spec.method.arguments["table_path"])})
            with AnchoredDirectory.open(ctx.private_dir / "plan_locks") as authority:
                authority.replace_bytes("index.json", canonical_json(index | {spec.idea_id: digest}).encode())
    advice = stated_definitions(spec.question or "", spec.discovery_db)
    work = dict(tool=spec.method.tool, idea_id=spec.idea_id) if spec.revision else {}
    return ToolResult(
        status="ok",
        summary="Saved the immutable discovery spec.",
        data={
            "sha256": digest,
            "negative_control_status": "declared"
            if spec.negative_control
            else "not_declared",
            **({"advisories": advice} if advice else {}),
            **({"remaining_work": work} if work else {}),
        },
        files=[relative],
    )


def _registered_spec(ctx, idea, receipts):
    frozen = next((index for index, row in enumerate(receipts)
                   if row["event"] == "freeze" and row["idea_id"] == idea), None)
    if frozen is None:
        return None, None, None
    assert_plan_lock_byte_identity(ctx, idea)
    content = _read(ctx.workspace, _spec_path(idea))
    digest = sha256_bytes(content)
    if digest != receipts[frozen]["sha256"]:
        raise PlanLockIntegrityError("The frozen spec no longer matches its receipt.")
    payload = json.loads(content)
    record = payload.pop("_question_record", None)
    binding = payload.pop("_handoff_binding", None)
    spec = Spec.model_validate(payload)
    spec._question_record = record
    spec._handoff_binding = binding
    return spec, digest, frozen


def latest_protocol(ctx: ToolContext, path: str | None = None, call: dict | None = None, *, oldest=False) -> Spec | None:
    receipts = _events(ctx, _BINDINGS)
    path = PurePosixPath(path).as_posix() if path else None
    call = call or {}
    refs = {item["id"] for item in call.get("estimates", ())}
    idea, digest = call.get("idea_id"), call.get("spec_hash")
    attempts = _events(ctx, _LEDGER) if refs and not (idea or digest) else ()
    attempt = next((row for row in attempts if row.get("estimate_ref") in refs), None)
    for row in receipts if oldest else reversed(receipts):
        if path and row.get("path", _table_key(path)) != _table_key(path):
            continue
        if row["event"] != "freeze" or (idea and row["idea_id"] != idea):
            continue
        if (digest and row["sha256"] != digest) or (attempt is not None and row["sha256"] != attempt["spec_hash"]):
            continue
        if row.get("timestamp", "") <= call.get("recorded_at", row.get("timestamp", "")):
            spec = _registered_spec(ctx, row["idea_id"], receipts)[0]
            if path is None or spec.method.arguments.get("table_path") == path:
                return spec
    return None


def _database(ctx):
    try:
        return _db(str(ctx.source.get("database", "")))
    except KeyError:
        return None


def _table_design(table: BuildTableParams, registered: frozenset[str] | None = None):
    columns = [*table.concepts, *table.outcome_columns()]
    return {"population": table.population.model_dump(mode="json"),
            "columns": {name: column.model_dump(mode="json", exclude={"key", "adjustment"})
                        for column, name in zip(columns, _output_names(columns), strict=True)
            if registered is None or column.key in registered}}


def _differences(expected, observed, prefix):
    if isinstance(expected, dict) and isinstance(observed, dict):
        for key in sorted(expected.keys() | observed.keys()):
            field = f"{prefix}.{key}"
            if key not in expected or key not in observed:
                # Field names for method arguments are validated before comparison.
                yield field
            else:
                yield from _differences(expected[key], observed[key], field)
    elif expected != observed:
        yield prefix


def _outcome_read(outcome: ConceptColumn, columns: Mapping) -> bool:
    window = outcome.window
    if window is None:
        row = columns.get(outcome.key)
        return isinstance(row, Mapping) and row.get("window") is None
    expected = window.start_hours, window.end_hours
    for name in (_output_names([outcome, outcome])[0], outcome.key):
        row = columns.get(name)
        observed = row.get("window") if isinstance(row, Mapping) else None
        if isinstance(observed, Mapping):
            bounds = observed.get("start_hours"), observed.get("end_hours")
            if bool not in map(type, bounds) and bounds == expected:
                return True
    return False


def _adjustment_refusal(reason):
    return _error(f"adjustment_{reason}", "The frozen adjustment design could not be verified.")


def _adjustment_reason(ctx, spec, args, receipts):
    path = args.get("table_path")
    terms = adjustment.roster(spec) if spec else {}
    if not terms:
        for row in receipts:
            if row["event"] != "freeze" or row.get("path") != _table_key(path):
                continue
            candidate, _, _ = _registered_spec(ctx, row["idea_id"], receipts)
            if candidate.method.arguments["table_path"] == path and adjustment.roster(candidate):
                return "protocol_mismatch"
        return None
    if path != spec.method.arguments["table_path"] or _database(ctx) != spec.discovery_db:
        return "protocol_mismatch"
    build = next((row for row in reversed(receipts)
                  if row["event"] == "build" and row["path"] == _table_key(path)), {})
    if not build.get("completed") or build.get("database") != spec.discovery_db:
        return "metadata_missing"
    from pyarrow.parquet import ParquetFile

    try:
        with _open_artifact(ctx.workspace, path) as table:
            metadata = ParquetFile(table).schema_arrow.metadata or {}
        raw_hours = metadata.get(LANDMARK_HOURS_METADATA)
        origin = float(raw_hours) if raw_hours is not None else 0
    except (*_IO_ERRORS, ValueError):
        return "metadata_missing"
    if raw_hours is not None and not origin > 0:
        return "risk_set_mismatch"
    return adjustment.check(
        spec, terms, args.get("model"), (build.get("design") or {}).get("columns"), origin=origin
    )


def _classify(ctx, name, args, claimed_hash, spec, digest, frozen, receipts):
    source = _database(ctx)
    builds = [(index, row) for index, row in enumerate(receipts)
              if row["event"] == "build" and row["database"] == (spec.discovery_db if spec else source)]
    if spec is None:
        model = args.get("model")
        read = isinstance(model, dict) and any(_endpoint(model) in row["design"]["columns"] for _, row in builds)
        return "exploratory", [], "before_freeze" if read else "not_observed"
    changes = []
    table = spec.table()
    first = next((index for index, row in builds if _outcome_read(spec.outcome, row["design"]["columns"])), None)
    order = "not_observed" if first is None else ("before_freeze" if first < frozen else "after_freeze")
    if order != "after_freeze":
        changes.append("outcome_read_order")
    if claimed_hash != digest:
        changes.append("spec_hash")
    if source != spec.discovery_db:
        changes.append("discovery_db")
    if name != spec.method.tool:
        changes.append("method.tool")
    try:
        normalized = _methods(ctx)[name].model_validate(args).model_dump(mode="json")
    except (KeyError, ValidationError):
        changes.append("method.arguments")
    else:
        changes.extend(_differences(spec.method.arguments, normalized, "method.arguments"))
    selected = next((row for _, row in reversed(builds) if row["path"] == _table_key(args.get("table_path"))), None)
    if selected is None or not selected["completed"]:
        changes.append("table.receipt")
    else:
        changes.extend(_differences(_table_design(table), selected["design"], "table"))
    return ("deviation" if changes else "frozen"), changes, order


def _primary(data, exposure, ctx):
    from .tools_methods_tte import CCW, MSM

    items = data.get("estimates")
    if not isinstance(items, list):
        items = []
    terms = {CCW: "risk_difference", MSM: "treatment"}
    matches = [
        row for row in items if isinstance(row, dict) and row.get("label") == terms.get(row.get("method"), exposure)
    ]
    if len(items) == 1 and isinstance(items[0], dict) and items[0].get("method") not in terms:
        matches = items
    if len(matches) == 1 and matches[0].get("supported") is not False:
        try:
            estimate = Estimate.model_validate(matches[0] | {"id": "primary", "method": "discovery"})
            minimum = max(_MINIMUM, ctx.config.min_cell)
            if (estimate.supported and estimate.estimate is not None and isinstance(estimate.n, int)
                    and estimate.n >= minimum and (estimate.events is None or estimate.events >= minimum)):
                return _Primary.model_validate(estimate.model_dump(include=set(_Primary.model_fields))), matches[0].get("id")
        except ValidationError:
            return _Primary(reason="invalid_primary_estimate"), None
    logrank = data.get("logrank")
    if isinstance(logrank, dict) and logrank.get("supported") is True:
        return _Primary(measure="logrank", p_value=logrank.get("p_value")), None
    return _Primary(reason="no_primary_estimate"), None


def _projection(ctx, exposure, audit=None):
    def project(public):
        native = public.get("data", {})
        data = native | (audit or {})
        if public["status"] == "ok":
            primary, _ = _primary(native, exposure, ctx)
            data["primary"] = primary.model_dump(exclude_none=True)
        return public | {"data": data}

    return project


def _table_key(path):
    return sha256_bytes(path.encode()) if isinstance(path, str) else None


def _protocol_scaffold(
    table: BuildTableParams, database: str, roster: set[str]
) -> dict:
    columns = [c.key for c in table.concepts if c.key in roster]
    outcomes = [c.key for c in table.outcome_columns() if c.key in roster]
    if not (outcomes or columns):
        return {}
    outcome = outcomes[0] if outcomes else columns.pop()
    exposure = columns.pop(0) if columns else None
    path = f"tables/{table.name}.parquet"
    if exposure:
        tool = "pe_methods_linear"
        model = {"outcome": outcome, "covariates": [exposure, *columns[:39]]}
    else:
        tool = "pe_methods_describe"
        model = {
            "variables": [outcome],
            "group_by": outcome,
            "group_levels": ["false", "true"],
        }
    idea = table.name
    if len(idea) > 48:
        digest = sha256_bytes(idea.encode())[:16]
        idea = "table-" + digest.translate(str.maketrans("0123456789", "ghijklmnop"))
    return {
        "idea_id": idea,
        "discovery_db": database,
        "kind": "discovery" if exposure else "descriptive",
        "population": table.population.model_dump(mode="json", exclude_defaults=True),
        "exposure": {"key": exposure} if exposure else None,
        "outcome": {"key": outcome},
        "covariates": columns[:39],
        "method": {"tool": tool, "arguments": {"table_path": path, "model": model}},
    }


def _observe_build(args, ctx, dispatch):
    try:
        table = BuildTableParams.model_validate(args)
    except ValidationError:
        return dispatch("pe_data_build_table", args, ctx)
    registered = _registered_keys()
    design = _table_design(table, registered)
    if len(design["columns"]) != len(table.concepts) + len(table.outcomes):
        design["extra_columns"] = True
    receipt = {"event": "build", "timestamp": _utc_now(), "database": _database(ctx),
               "path": _table_key(f"tables/{table.name}.parquet"), "design": design, "completed": False}
    if any(c.key not in registered for c in table.population.criteria):
        return dispatch("pe_data_build_table", args, ctx)
    _append(ctx, _BINDINGS, receipt)
    result = dispatch("pe_data_build_table", args, ctx)
    if result["status"] == "ok":
        _append(ctx, _BINDINGS, receipt | {"completed": True})
    database = receipt["database"]
    frozen = any(row["event"] == "freeze" for row in _events(ctx, _BINDINGS))
    if database and result["status"] == "ok" and not frozen:
        scaffold = _protocol_scaffold(table, database, registered)
        if scaffold:
            advice = {"protocol_status": "missing", "protocol_scaffold": scaffold}
            checked, decision = guard_output({"status": "ok", "data": advice}, ctx)
            if decision == "passed":
                return result | {"protocol_advisory": checked["data"]}
    return result


def observe(name, args: Mapping, ctx, dispatch):
    """Serialize tracked reads with freezes and ledger the guarded primary."""
    if name in ctx.config.disabled_tools:
        return dispatch(name, args, ctx)
    with _workspace_lock(ctx.workspace):
        assert_plan_lock_byte_identity(ctx)
        if name == "pe_data_build_table":
            return _observe_build(args, ctx, dispatch)

        receipts = _events(ctx, _BINDINGS)
        args = dict(args)
        if isinstance(path := args.get("table_path"), str):
            args["table_path"] = PurePosixPath(path).as_posix()
        if (denied := method_clearance(ctx, args)) is not None:
            public, guard = guard_output(denied.model_dump(mode="json"), ctx)
            return public | {"guard": guard}
        bound = "idea_id" in args or "spec_hash" in args
        idea = args.pop("idea_id", None)
        labelled_handoff = isinstance(idea, str) and idea.startswith(handoff.PREFIX)
        claimed_hash = args.pop("spec_hash", None)
        try:
            Idea(idea_id=idea)
            _spec_path(idea)
        except (ValidationError, ValueError):
            # Bind an unlabelled call to its frozen table where unambiguous.
            freezes = [row for row in receipts if idea is None and row["event"] == "freeze"]
            candidates = [row["idea_id"] for row in freezes if row["sha256"] == claimed_hash]
            key = _table_key(args.get("table_path"))
            if not candidates:
                candidates = [row["idea_id"] for row in freezes if row.get("path", key) == key
                              and _registered_spec(ctx, row["idea_id"], receipts)[0].method.arguments["table_path"]
                              == args.get("table_path")]
            idea = candidates[0] if len(candidates) == 1 else None
        started = _utc_now()
        spec, digest, frozen = _registered_spec(ctx, idea, receipts) if idea else (None, None, None)
        binding = spec and spec._handoff_binding
        if labelled_handoff and (
            not binding or binding.get("scope") != handoff._scope(ctx)
            or claimed_hash not in (None, digest)
        ):
            denied = handoff._refuse("unfrozen")
            public, verdict = guard_output(denied.model_dump(mode="json"), ctx)
            return public | {"guard": verdict}
        if reason := _adjustment_reason(ctx, spec, args, receipts):
            denied = _adjustment_refusal(reason)
            public, guard = guard_output(denied.model_dump(mode="json"), ctx)
            return public | {"guard": guard}
        status, changed, order = _classify(ctx, name, args, claimed_hash, spec, digest, frozen, receipts)
        if spec and spec.revision and (set(changed) - {"outcome_read_order"} or plan_revision.completed(ctx, idea)):
            denied = plan_revision.refusal("remaining_work_only")
            return dict(denied.model_dump(), guard="blocked")
        if spec and spec.question and spec.outcome.key in _MORTALITY_COLUMNS:
            roles = set("outcome event event_time death_hours duration receipt table_path".split())
            roles.add(spec.outcome.key)
            if roles.intersection(field.rsplit(".", 1)[-1] for field in changed):
                public, guard = guard_output(refusal().model_dump(mode="json"), ctx)
                return public | {"guard": guard}
        audit = {"status": status, "changed_fields": changed, "outcome_read_order": order}
        model = args["model"] if isinstance(args.get("model"), Mapping) else {}
        terms = model.get("covariates")
        default = terms[0] if isinstance(terms, list) and terms else None
        exposure = model.get("onset_hours", model.get("treatment", default)) if spec is None else None
        if spec and spec.exposure:
            exposure = spec.exposure.key
        project = _projection(ctx, exposure, {"discovery": audit}) if bound else None
        result = dispatch(name, args, ctx, project=project)
        if spec and spec._handoff_binding and status == "frozen" and result["status"] == "ok":
            from .discovery_export import record_figures

            record_figures(ctx, spec, digest, name, result)
        if result["status"] == "ok":
            primary, estimate_ref = _primary(result["data"], exposure, ctx)
        else:
            primary, estimate_ref = _Primary(reason=result.get("error_code", "no_primary_estimate")), None
        attempt = _Attempt(idea_id=idea or "unlabelled-discovery", spec_hash=digest, primary=primary,
                           estimate_ref=estimate_ref, started_at=started, finished_at=_utc_now(), **audit)
        try:
            _append(ctx, _LEDGER, attempt.model_dump(mode="json"))
        except OSError:
            if bound:
                raise
        return result


def _ledger(ctx):
    attempts = {}
    for row in _events(ctx, _LEDGER):
        if row["event"] == "attempt":
            attempts[len(attempts) + 1] = _Attempt.model_validate(row)
        elif row["event"] != "deviation":
            confirmation = _Confirmation.model_validate(row)
            selected = attempts[confirmation.attempt]
            if (selected.idea_id, selected.spec_hash, selected.status) != (
                confirmation.idea_id, confirmation.spec_hash, "frozen"
            ):
                raise ValueError("Confirmation does not match its registered attempt.")
            selected.confirmation_status = confirmation.confirmation_status
    return attempts


def _summary(ctx):
    attempts = _ledger(ctx)
    tested = {index: row.primary.p_value for index, row in attempts.items() if row.primary.p_value is not None}
    q_values = dict(zip(tested, _benjamini_hochberg(list(tested.values()))))
    rows = {}
    survivors = set()
    for index, row in attempts.items():
        q_value = q_values.get(index)
        rows[f"attempt_{index}"] = {"idea": row.idea_id, "status": row.status,
                                   "confirmation_status": row.confirmation_status, "q_value": q_value}
        if q_value is not None and q_value < 0.05 and row.status == "frozen" and row.confirmation_status == "confirmed":
            survivors.add(row.idea_id)
    return {"attempts": len(attempts), "adjustment": _ADJUSTMENT, "attempts_by_number": rows,
            "confirmed_discoveries": sorted(survivors)}


def _negative_control(ctx, spec, dispatch):
    control = spec.negative_control
    if control is None:
        return {"status": "not_declared"}
    table = spec.table()
    outcome, replacement = spec.outcome.key, control.outcome.key
    table.concepts = [
        control.outcome if column.key == outcome else column for column in table.concepts
    ]
    table.name = f"nc_{spec.idea_id[:24]}_{sha256_bytes(spec.idea_id.encode())[:12]}"
    build = _observe_build(table.model_dump(mode="json"), ctx, dispatch)
    if build["status"] != "ok":
        return {"status": "not_estimable", "reason": "control_table_failed"}
    args = spec.method.arguments
    model = {key: control.outcome.key if value == spec.outcome.key else value
             for key, value in args["model"].items()}
    if (variables := _describe_variables(spec.method.tool, model)) is not None:
        model["variables"] = [
            dict(item, column=replacement) if item["column"] == outcome else item
            for item in variables
        ]
    result = dispatch(spec.method.tool, args | {"table_path": f"tables/{table.name}.parquet", "model": model},
                      ctx, project=_projection(ctx, spec.exposure.key if spec.exposure else None))
    primary = result.get("data", {}).get("primary", {})
    null = describe_effect_scale(primary.get("measure", "")).null_value
    low, high = primary.get("ci_low"), primary.get("ci_high")
    if result["status"] != "ok" or null is None or low is None or high is None or low > high:
        return {"status": "not_estimable", "reason": "control_interval_unavailable", "primary": primary}
    return {"status": "estimated", "primary": primary, "residual_confounding": not low <= null <= high}


def _confirmation_status(result):
    if result.get("error_code") in {"pe_tool_unavailable", _UNAVAILABLE}:
        return _UNAVAILABLE
    if result.get("status") == "ok" and result.get("guard") != "blocked":
        data = result.get("data", {})
        status = data.get("status")
        if status in {"confirmed", "not_confirmed", _UNAVAILABLE}:
            return status
        if "databases" in data:
            if all(row["status"] == "source_unavailable" for row in data["databases"].values()):
                return _UNAVAILABLE
            return "confirmed" if data["concordance"]["verdict"] == "concordant" else "not_confirmed"
    return "replication_failed"


def _confirm(params: Idea, ctx: ToolContext) -> ToolResult:
    from .registry import _dispatch, dispatch

    started = _utc_now()
    with _workspace_lock(ctx.workspace):
        spec, digest, _ = _registered_spec(ctx, params.idea_id, _events(ctx, _BINDINGS))
        candidate = next(((index, row) for index, row in _ledger(ctx).items()
                          if row.idea_id == params.idea_id and row.spec_hash == digest and row.status == "frozen"
                          and row.primary.reason is None), None)
        if candidate is None or _database(ctx) != spec.discovery_db:
            return _error("no_frozen_discovery", "Run an estimable discovery attempt under this frozen spec first.")
        control = _negative_control(ctx, spec, _dispatch)
    attempt, row = candidate
    roster = dispatch("pe_data_sources", {}, ctx)
    available = roster.get("data", {}).get("available_databases", [])
    targets = sorted({_db(database) for database in available} & set(available) - {spec.discovery_db})
    status = "replication_failed"
    if roster["status"] == "ok" and not targets:
        status = _UNAVAILABLE
    elif row.estimate_ref is not None:
        replication = dispatch("pe_replicate_across_dbs", {"estimate_ref": row.estimate_ref, "databases": targets}, ctx)
        status = _confirmation_status(replication)
    confirmation = _Confirmation(attempt=attempt, idea_id=params.idea_id, spec_hash=digest,
                                 confirmation_status=status, negative_control=control,
                                 started_at=started, finished_at=_utc_now())
    with _workspace_lock(ctx.workspace):
        _append(ctx, _LEDGER, confirmation.model_dump(mode="json"))
    return ToolResult(status="ok", summary="Recorded discovery confirmation and negative control status.",
                      data={"confirmation_status": confirmation.confirmation_status, "negative_control": control},
                      files=[_LEDGER])


def _register(params: Idea, ctx: ToolContext) -> ToolResult:
    _spec_path(params.idea_id)
    with _workspace_lock(ctx.workspace):
        if params.idea_id.startswith(handoff.PREFIX):
            return handoff.accept(ctx, params.idea_id)
        if not any(row["event"] == "idea" and row["idea_id"] == params.idea_id
                   for row in _events(ctx, _BINDINGS)):
            _append(ctx, _BINDINGS, {"event": "idea", "idea_id": params.idea_id, "timestamp": _utc_now()})
    return ToolResult(status="ok", summary="Registered the idea name before analysis.")


def _report(_params: _Params, ctx: ToolContext) -> ToolResult:
    with _workspace_lock(ctx.workspace):
        return ToolResult(status="ok", summary="Summarized the discovery ledger.", data=_summary(ctx))


def _validate(params: Disclosure, ctx: ToolContext) -> ToolResult:
    with _workspace_lock(ctx.workspace):
        return disclosure_check(params, ctx, _summary(ctx))


TOOLS = (
    ToolSpec("pe_idea_register", "safeguards", "Register discovery idea name before testing.", Idea, _register, True),
    ToolSpec(
        "pe_spec_freeze",
        "safeguards",
        "Freeze. Copy endpoints requested in user's question. Amend with new idea_id.",
        Spec,
        _freeze,
        True,
    ),
    ToolSpec("pe_spec_confirm", "safeguards", "Run declared negative control. Confirm frozen spec on independent DBs.", Idea, _confirm, True),
    ToolSpec("pe_ledger_summary", "safeguards", "Summarize discovery attempts/deviations.", _Params, _report),
    ToolSpec("pe_validators_discovery", "safeguards", "Check disclosure against discovery ledger.", Disclosure, _validate),
)
