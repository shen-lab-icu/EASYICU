"""Typed, dependency-neutral contracts for the Pi Copilot boundary."""

from __future__ import annotations

import threading
from types import MappingProxyType
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Literal,
    Mapping,
    Optional,
    Sequence,
)

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from easyicu.extensions.contracts import (
    EMPTY_EXTENSION_ACTIVATION,
    ExtensionActivationSnapshot,
)
from easyicu.extensions.skill_attachments import AttachedSkills, Mentions
from easyicu.webserver.personal_preferences import PersonalPreferences

if TYPE_CHECKING:
    from easyicu.extensions import ExtensionRegistry
    from easyicu.webserver.quick_answer.contracts import QuickProposal, QuickReading
    from easyicu.webserver.research_multi_contracts import MultiDatabaseRequest
    from .workspace import ProjectWorkspace

PROTOCOL_VERSION = "easyicu.pi-copilot/1"
LEGACY_SESSION_SCHEMA_VERSION = "easyicu.pi-copilot-session/1"
SESSION_SCHEMA_VERSION = "easyicu.pi-copilot-session/2"
MAX_MESSAGE_CHARS = 12_000
AgentMode = Literal["research", "workspace"]
TURN_CAPABILITIES = frozenset({"workspace_write"})


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


#: Planner failures that preserve a validated progressive prefix on disk.  A
#: *new* planning run may be seeded from that prefix instead of re-spending the
#: provider budget re-deriving steps that already passed.  Seeding is a
#: development-efficiency decision, not scientific authority: the resulting plan
#: is still compiled, reviewed, and approved from scratch.
PLANNER_CHECKPOINT_GATE_REASONS: frozenset[str] = frozenset(
    {
        "research_pipeline_planner_efficiency_budget_exhausted",
        "research_pipeline_plan_contract_exhausted",
        "research_pipeline_progressive_compile_failed",
        "research_pipeline_planner_provider_unavailable",
    }
)

#: The single failure where the *plan itself* survived, so the researcher may be
#: offered "resume this plan" rather than "generate a fresh plan": the plan was
#: sound and only the bounded development budget ran out.  Contract exhaustion
#: and compile-gate failure mean the planning state was rejected, so the
#: governed next action stays ``failed_pipeline_requires_fresh_plan`` -- even
#: though that fresh plan may still be seeded from the set above.
#:
#: Keep these two sets distinct and distinctly named.  They differ by design,
#: and a reader who assumes one set has been copied into two places will "fix"
#: the difference and break either budget-resume or checkpoint seeding.
PLAN_RESUME_OFFER_GATE_REASONS: frozenset[str] = frozenset(
    {
        "research_pipeline_planner_efficiency_budget_exhausted",
        "research_pipeline_planner_provider_unavailable",
    }
)

#: A retry button remains valid only when the preserved inner pipeline still
#: owns a failed, approved execution checkpoint.  The Web wrapper may record a
#: transient retry-bridge failure after the original execution failure; that
#: wrapper error must not erase the operator's route back to the same immutable
#: plan. A missing legacy seed remains replayable because the retry owner now
#: reconstructs only bounded historical profile variants and requires an exact
#: checkpoint digest match before execution. Path, supersession, invalid-seed,
#: and checkpoint errors remain deliberately absent.
EXECUTION_RETRY_REPLAYABLE_GATE_REASONS: frozenset[str] = frozenset(
    {
        "research_agent_pipeline_failed_closed",
        "research_pipeline_execution_failed",
        "research_pipeline_execution_retry_recovery_seed_missing",
        "research_pipeline_execution_retry_unexpected_plan_review",
    }
)

def plan_approval_allowed(source: Optional[Mapping[str, Any]]) -> bool:
    """Return the single fail-closed reading of a plan review's approval flag.

    ``plan_approval_allowed`` is compiled by the pipeline run owner. Consumers
    used to disagree about a missing value: the model-facing projection and the
    resumability check read it permissively while the submit route and the
    workflow read it as blocking. A manifest that predates the field could then
    advertise an approvable plan that the route rejected with 409, leaving the
    researcher no route forward. Approval is execution authority, so only an
    explicit ``True`` grants it.
    """

    if not isinstance(source, Mapping):
        return False
    return source.get("plan_approval_allowed") is True


class PiCopilotError(RuntimeError):
    """Stable owner-attributable failure returned by the Copilot boundary."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status_code = int(status_code)
        self.details = dict(details or {})

    @property
    def detail(self) -> Dict[str, Any]:
        return {
            "error": self.code,
            "message": self.message,
            "reason": self.message,
            "owner": "easyicu.webserver.pi_copilot",
            **({"details": self.details} if self.details else {}),
        }


class AuthorityBinding(BaseModel):
    """Immutable scientific identity attached to one UX session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    study_context_id: Optional[str] = None
    study_revision: Optional[int] = Field(default=None, ge=0)
    run_id: Optional[str] = None
    active_job_id: Optional[str] = None


class ResearchProviderBinding(BaseModel):
    """Immutable model connection selected before a Copilot session starts.

    Session schema v2 initially shares this binding with the conversational
    shell. Later conversation-model choices do not rewrite scientific authority.
    V1 sessions keep their original two-provider semantics.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.research-provider-binding/1"] = (
        "easyicu.research-provider-binding/1"
    )
    provider: Literal["openai", "codex"] = "openai"
    credential_source: Literal["pi_verified", "codex_user_auth"] = "pi_verified"
    authentication_mode: Literal["api_key", "chatgpt_account"] = "api_key"
    model: str = Field(default="configured_provider_model", min_length=1, max_length=256)
    account_session_sha256: Optional[str] = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    @model_validator(mode="after")
    def _authority_is_coherent(self) -> "ResearchProviderBinding":
        if self.provider == "codex":
            if (
                self.credential_source != "codex_user_auth"
                or self.authentication_mode != "chatgpt_account"
                or not self.account_session_sha256
            ):
                raise ValueError("codex research provider binding is incomplete")
        elif (
            self.credential_source != "pi_verified"
            or self.authentication_mode != "api_key"
            or self.account_session_sha256 is not None
        ):
            raise ValueError("API research provider binding is inconsistent")
        return self

    def public_projection(self) -> Dict[str, Any]:
        """Return browser-safe identity without the server-side account locator."""

        return {
            "schema_version": self.schema_version,
            "provider": self.provider,
            "credential_source": self.credential_source,
            "authentication_mode": self.authentication_mode,
            "model": self.model,
        }


class PiProjectBindingHandoffReceipt(BaseModel):
    """Path-free Agent/StudyContext handoff into one Pi research project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.pi-project-binding-handoff/1"] = (
        "easyicu.pi-project-binding-handoff/1"
    )
    project_id: str = Field(min_length=1, max_length=160)
    project_title: str = Field(min_length=1, max_length=160)
    study_context_id: str = Field(min_length=1, max_length=160)
    study_context_revision: int = Field(ge=0)


class PiSessionDataSourceReference(BaseModel):
    """Path-free data-source identity presented for one conversation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: Optional[str] = Field(default=None, max_length=160)
    label: Optional[str] = Field(default=None, max_length=160)
    database: Optional[str] = Field(default=None, max_length=80)
    reference_release: Optional[str] = Field(default=None, max_length=80)
    stays: Optional[int] = Field(default=None, ge=0)
    identity_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    study_revision: int = Field(ge=0)


class PiQuestionSourceChoice(BaseModel):
    """A registered-source choice with a directory name and no full path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    database: str
    source_id: str
    label: str
    reference_release: Optional[str] = None
    generated_date: Optional[str] = None
    generated_time: Optional[str] = None
    stays: Optional[int] = None
    module_count: int
    export_path_tail: Optional[str] = None
    short_id: Optional[str] = None


class PiQuestionSourceDefault(BaseModel):
    """The current source card's recommended option and exact confirm action."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    database: str
    recommended_option_id: str
    confirm_action: str
    recommendation_reason: Literal[
        "most_recent_complete_export", "complete_export_date_unavailable", "coverage_unverified",
    ]
    card_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class PiSessionDataSourceAuthorization(BaseModel):
    """Conversation-level consent; never a replacement for StudyContext."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["easyicu.pi-session-data-source-authorization/1"] = (
        "easyicu.pi-session-data-source-authorization/1"
    )
    status: Literal[
        "pending",
        "selection_in_progress",
        "confirmed",
        "not_required",
        "legacy_confirmed",
    ] = "legacy_confirmed"
    reason: Optional[
        Literal[
            "project_source_confirmation_required",
            "local_data_selection_required",
        ]
    ] = None
    confirmation_mode: Optional[
        Literal[
            "agent_default_study_required",
            "reuse_project_source",
            "select_local_source",
            "select_registered_source",
            "resolved_from_question",
            "legacy_session",
        ]
    ] = "legacy_session"
    extraction_scope: Literal[
        "study_required", "all_supported", "reuse_prepared_full"
    ] = "reuse_prepared_full"
    source: Optional[PiSessionDataSourceReference] = None
    confirmed_at: Optional[str] = None
    local_content: Optional[str] = Field(default=None, exclude_if=lambda value: value is None)
    confirmation_source: Optional[Literal["system"]] = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    question_source_choices: Optional[list[PiQuestionSourceChoice]] = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    question_source_default: Optional[PiQuestionSourceDefault] = Field(
        default=None, exclude_if=lambda value: value is None,
    )


class PiSessionResearchJob(BaseModel):
    """One research job's rail state, and when the job and that state began."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1, max_length=160)
    state: Literal["running", "needs_user", "stopped", "done"]
    started_at: str = Field(min_length=1, max_length=40)
    at: str = Field(min_length=1, max_length=40)


class PiSessionRecord(BaseModel):
    """Bounded EasyICU metadata; Pi's JSONL remains separate UX state."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[
        "easyicu.pi-copilot-session/1",
        "easyicu.pi-copilot-session/2",
    ] = SESSION_SCHEMA_VERSION
    session_id: str
    # Product/project ownership is fixed when the Pi AgentSession is created.
    # ``None`` is accepted only so metadata written before project scoping can
    # still be read and retired safely; new sessions must always set it.
    project_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=160,
        frozen=True,
    )
    pi_session_id: Optional[str] = None
    pi_session_file: Optional[str] = None
    title: str = "EasyICU Copilot"
    agent_mode: AgentMode = "research"
    language: Literal["en", "zh"] = "en"
    thinking_level: Literal["off", "minimal", "low", "medium", "high"] = "off"
    external_llm_opt_in: bool = False
    # Host-only provenance survives source/provider changes. None marks legacy
    # transcripts whose source history was not recorded.
    credentialed_data_in_history: Optional[bool] = None
    # Installed extensions are frozen when the Pi AgentSession is created.
    # Later registry edits affect only new sessions; old sessions retain this
    # path-free descriptor and load exact Skill objects by content digest.
    extension_activation: ExtensionActivationSnapshot = Field(
        default_factory=lambda: EMPTY_EXTENSION_ACTIVATION
    )
    default_attached_skills: AttachedSkills = Field(default_factory=list, frozen=True)
    draft_attached_skills: AttachedSkills = Field(default_factory=list)
    last_attached_skills: AttachedSkills = Field(default_factory=list)
    draft_mentions: Mentions = Field(default_factory=list)
    last_mentions: Mentions = Field(default_factory=list)
    preferences: PersonalPreferences = Field(default_factory=PersonalPreferences, frozen=True)
    research_provider: ResearchProviderBinding = Field(
        default_factory=ResearchProviderBinding,
        frozen=True,
    )
    # Conversation choices are mutable; scientific provider authority stays frozen.
    conversation_model: Optional[str] = Field(default=None, min_length=1, max_length=256)
    conversation_connection_sha256: Optional[str] = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    binding: AuthorityBinding = Field(default_factory=AuthorityBinding)
    # Historical sessions default to legacy_confirmed so this addition does not
    # retroactively lock existing conversations. New research sessions always
    # pass an explicit pending authorization from the service owner.
    data_source_authorization: PiSessionDataSourceAuthorization = Field(
        default_factory=PiSessionDataSourceAuthorization
    )
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
    # User-visible activity clock. Host reconciliation and other metadata
    # writes update ``updated_at`` but must not make an old conversation look
    # newly active in the project task rail.
    conversation_updated_at: Optional[str] = None
    last_message_job_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("last_message_job_id", "last_job_id"),
    )
    # Process reconciliation and retention metadata only. Browser-safe lifecycle
    # replay lives in PiConversationReplayStore, outside this bounded index.
    active_message_job_id: Optional[str] = None
    last_turn_status: Optional[
        Literal["running", "done", "failed", "cancelled", "interrupted"]
    ] = None
    last_turn_allowed_actions: list[str] = Field(default_factory=list, max_length=16)
    # The latest research job this conversation started or submitted, with
    # its rail state (``conversation_status``).  The task rail is
    # metadata-only, so the job's state is kept here.
    latest_research_job: Optional[PiSessionResearchJob] = None
    pinned_for_presentation: bool = False

    @property
    def conversation_provider(self) -> ResearchProviderBinding:
        return self.research_provider.model_copy(update={
            "model": self.conversation_model or self.research_provider.model,
        })

    @property
    def uses_unified_model_connection(self) -> bool:
        """Whether conversation and analysis originated on one connection."""

        return self.schema_version == SESSION_SCHEMA_VERSION


class PiToolResult(BaseModel):
    """Every model-visible tool result has summary and machine surfaces."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "blocked", "not_found", "error"]
    code: str
    summary: str
    owner: str
    details: Dict[str, Any] = Field(default_factory=dict)
    authority: Dict[str, Any] = Field(default_factory=dict)


class WorkspaceMutationReceipt(BaseModel):
    """Host-issued shared write/edit quota receipt for one model turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.workspace-mutation-receipt/1"] = (
        "easyicu.workspace-mutation-receipt/1"
    )
    tool: Literal["write", "edit"]
    ordinal: int = Field(ge=1)
    limit: int = Field(ge=1)


class WorkspaceMutationLimitError(RuntimeError):
    pass


class HostTurnGrant:
    """Host-held one-use actions and explicitly reusable turn capabilities."""

    def __init__(self, remaining: Optional[Dict[str, int]] = None) -> None:
        requested = {
            str(action): max(0, int(count))
            for action, count in dict(remaining or {}).items()
        }
        self._capabilities = frozenset(requested).intersection(TURN_CAPABILITIES)
        self._remaining = {
            action: count
            for action, count in requested.items()
            if action not in self._capabilities
        }
        self._provided = frozenset(requested)
        self._workspace_mutations = 0
        self._workspace_mutation_limit = 8
        self._lock = threading.Lock()

    @classmethod
    def from_actions(cls, actions: Iterable[str]) -> "HostTurnGrant":
        return cls({str(action): 1 for action in actions})

    def consume_once(
        self, action: str
    ) -> Literal["granted", "consumed", "missing", "capability"]:
        name = str(action)
        with self._lock:
            if name in self._capabilities:
                return "capability"
            if name not in self._provided:
                return "missing"
            if self._remaining.get(name, 0) <= 0:
                return "consumed"
            self._remaining[name] -= 1
            return "granted"

    def has_capability(self, action: str) -> bool:
        """Return whether a reusable capability was granted for this turn."""

        with self._lock:
            return str(action) in self._capabilities

    def reserve_workspace_mutation(
        self, tool: Literal["write", "edit"]
    ) -> WorkspaceMutationReceipt:
        """Reserve from one shared write/edit ceiling before filesystem access."""

        with self._lock:
            if "workspace_write" not in self._capabilities:
                raise WorkspaceMutationLimitError("workspace_write_not_granted")
            if self._workspace_mutations >= self._workspace_mutation_limit:
                raise WorkspaceMutationLimitError("workspace_mutation_limit_reached")
            self._workspace_mutations += 1
            return WorkspaceMutationReceipt(
                tool=tool,
                ordinal=self._workspace_mutations,
                limit=self._workspace_mutation_limit,
            )

    def was_provided(self, action: str) -> bool:
        """Return whether the user supplied this action for the turn.

        Unlike ``available_actions``, this remains true after a one-use grant
        has been consumed.  It is used only by the host to carry the user's
        explicit public-literature-search authorization into a subsequently
        submitted full pipeline; it is never exposed to the model.
        """

        with self._lock:
            return str(action) in self._provided

    @property
    def available_actions(self) -> frozenset[str]:
        with self._lock:
            one_use = frozenset(
                action for action, count in self._remaining.items() if count > 0
            )
            return one_use | self._capabilities


AuthorityValidator = Callable[[AuthorityBinding], Dict[str, Any]]


class ToolExecutionContext:
    """Host-held turn grants and authority freshness; never model supplied."""

    def __init__(
        self,
        *,
        session: PiSessionRecord,
        user_message: str = "",
        user_turns: Optional[Sequence[Mapping[str, Any]]] = None,
        previous_reply: str = "",
        idea_source: Optional[Mapping[str, Any]] = None,
        allowed_actions: Iterable[str] = (),
        grant: Optional[HostTurnGrant] = None,
        authority_validator: Optional[AuthorityValidator] = None,
        workspace_root: Optional[Path] = None,
        workspace: Optional["ProjectWorkspace"] = None,
        runtime_qa_store: Optional[Any] = None,
        extension_registry: Optional["ExtensionRegistry"] = None,
        data_handling: str = "unspecified",
        note_credentialed_history: Optional[Callable[[], None]] = None,
        quick_answer_submit: Callable[..., dict | QuickProposal | None] | None = None,
        propose_multi_database: Optional[Callable[[MultiDatabaseRequest], Dict[str, Any]]] = None,
        confirm_plan_decision: Optional[Callable[..., Dict[str, Any]]] = None,
        expected_replan_source_run_id: str = "",
        expected_exposure_decision: Optional[Mapping[str, Any]] = None,
        message_origin: str = "typed",
    ) -> None:
        self.session = session
        self.expected_replan_source_run_id = str(expected_replan_source_run_id or "")
        self.message_origin = message_origin
        # The researcher's exposure-arrangement choice the host matched on
        # this turn's card text (B29); the model cannot supply it.
        self.expected_exposure_decision = (
            dict(expected_exposure_decision) if expected_exposure_decision else None
        )
        self.quick_answer_submit = quick_answer_submit
        self.confirm_plan_decision = confirm_plan_decision
        from easyicu.research_agent.providers.client_trust import DataHandling

        self.data_handling = DataHandling(data_handling)
        self.note_credentialed_history = note_credentialed_history
        # This callback binds the service and message job, never model input.
        self.propose_multi_database = propose_multi_database
        # Host-captured text from the current user turn.  Tools may use this
        # bounded, PHI-screened value as user-intent authority; the model
        # cannot supply or rewrite it through tool arguments.
        self.user_message = str(user_message or "")
        # The question a quick reading must restate. The data-source
        # transition rebinds it to the saved question in the researcher's
        # typed words, or to nothing (quick_answers.py).
        self.quick_question = self.user_message
        # True only for that transition: its study is already a full study.
        self.quick_question_offered = False
        self.quick_reading_to_repair: tuple[QuickReading, dict[str, str]] | None = None
        self.quick_reading_repair_finished = False
        self.bind_question_wording_context(
            user_turns if user_turns is not None else (
                [{"text": self.user_message, "message_origin": "typed"}] if self.user_message else []
            ),
            previous_reply,
        )
        # Bounded metadata from the existing Idea source/PDF owner. The model
        # may read this receipt, but tools use this host-held copy instead of
        # trusting model-reconstructed provenance.
        self.idea_source = dict(idea_source or {})
        self.grant = grant or HostTurnGrant.from_actions(allowed_actions)
        self.authority_validator = authority_validator
        self.workspace_root = (
            Path(workspace_root).expanduser().absolute() if workspace_root else None
        )
        self.workspace = workspace
        self.runtime_qa_store = runtime_qa_store
        self.extension_registry = extension_registry
        self._authority_invalidated_reason: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def user_turns(self) -> tuple[Mapping[str, Any], ...]:
        return self._user_turns

    @property
    def previous_reply(self) -> str:
        return self._previous_reply

    def bind_question_wording_context(
        self, turns: Sequence[Mapping[str, Any]], previous_reply: str,
    ) -> None:
        """Capture active-branch wording from the host replay, never tool args."""
        self._user_turns = tuple(MappingProxyType(dict(turn)) for turn in turns)
        self._previous_reply = str(previous_reply or "")[:8192]

    @property
    def allowed_actions(self) -> frozenset[str]:
        return self.grant.available_actions

    def invalidate_authority(self, reason: str) -> None:
        with self._lock:
            self._authority_invalidated_reason = str(reason or "authority_mutated")

    def assert_authority_fresh(self) -> None:
        with self._lock:
            invalidated_reason = self._authority_invalidated_reason
        if invalidated_reason:
            raise PiCopilotError(
                "pi_session_authority_stale",
                "This Pi turn changed EasyICU authority and must stop until rebind.",
                status_code=409,
                details={"stale": True, "reason": invalidated_reason},
            )
        if self.authority_validator is None:
            return
        details = self.authority_validator(self.session.binding)
        if details.get("stale"):
            raise PiCopilotError(
                "pi_session_authority_stale",
                "EasyICU authority changed during this Pi turn; rebind before continuing.",
                status_code=409,
                details=details,
            )


__all__ = [
    "AgentMode",
    "AuthorityBinding",
    "HostTurnGrant",
    "LEGACY_SESSION_SCHEMA_VERSION",
    "MAX_MESSAGE_CHARS",
    "PROTOCOL_VERSION",
    "PiCopilotError",
    "PiSessionDataSourceAuthorization",
    "PiSessionDataSourceReference",
    "PiProjectBindingHandoffReceipt",
    "ResearchProviderBinding",
    "PiSessionRecord",
    "PiToolResult",
    "SESSION_SCHEMA_VERSION",
    "ToolExecutionContext",
    "utc_now",
]
