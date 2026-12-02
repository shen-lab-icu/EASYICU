"""Authoritative FastAPI-side owner for Pi Copilot sessions and turns."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from csv import Error as CsvError
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from easyicu.databases.profiles import get_database_profile
from easyicu.extensions import (
    ExtensionActivationSnapshot,
    ExtensionRegistry,
    ExtensionRegistryError,
)
from easyicu.pi_engine import (
    cancel as pi_engine_cancel,
    config as pi_engine_config,
    hosted_guard as _hg,
    registry as pi_engine_registry,
    review_checkpoint as review,
    state_upgrade as upgrade,
    tools_data,
    workspace as engine_workspace,
)
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.publication_skills import bind_publication_skills
from easyicu.pi_engine.readiness import READINESS_FILE, is_public_readiness
from easyicu.pi_engine.receipts import (
    RECEIPT_FILE,
    RunReceipt,
    project_usage,
    read_receipt,
)
from easyicu.pi_engine.sandbox import _scan_text
from easyicu.pi_engine.tools_results import _open_artifact
from easyicu.pi_engine.workspace import (
    RUN_ENGINE_FILE,
    EngineWorkspace,
    public_file,
    run_directories,
)
from easyicu.research_agent.contracts import product_files

from easyicu.webserver import state_paths
from easyicu.webserver.model_recommendation import ModelRecommendation, ModelSelection
from easyicu.webserver import (
    agent_runs,
    codex_account_sessions,
    guided_sessions,
    hosted,
    jobs,
    primary_cohort,
    provider_gate,
    run_step_trace,
    settings,
    source_identity_authority,
    sources,
    study_contexts,
    target_trial_card,
)
from easyicu.webserver.data_package_review import DataPackageReviewSnapshotStore
from easyicu.webserver.host_action_contracts import host_action_id
from easyicu.webserver.personal_preferences import PersonalPreferencesStore
from easyicu.webserver.target_trial_setup import (
    TARGET_TRIAL_COMPILE_SUBMITTED,
    TargetTrialSetupError,
)
from easyicu.webserver.research_launch_scientific import source_authority_export_path
from easyicu.webserver.copilot_data_workbench import (
    CopilotDataWorkbenchError,
    CopilotDataWorkbenchSnapshotStore,
    build_snapshot as build_data_workbench_snapshot,
)

from .plan_projection import project_plan_reader_fields
from . import cohort_eligibility, plan_decisions, plan_review_progress
from .contracts import (
    MAX_MESSAGE_CHARS,
    AuthorityBinding,
    PiCopilotError,
    PiProjectBindingHandoffReceipt,
    PiSessionDataSourceAuthorization,
    PiSessionDataSourceReference,
    PiSessionRecord,
    PiSessionResearchJob,
    ResearchProviderBinding,
    ToolExecutionContext,
    utc_now,
)
from .skill_attachments import SkillAttachmentService, bind_pi_method_pin
from .quick_answers import QuickAnswerService
from .idea_exploration import exploration_open
from .codex_gateway import CodexPiGatewayPool
from .conversation_status import (
    later_research_job,
    research_job_state,
    research_job_state_at,
    session_rail_status,
)
from .decision_records import conversation_job_ids, project_decision_records
from .gateway import DEFAULT_REQUEST_TIMEOUT_SECONDS, PiGatewayClient
from .install import PI_PACKAGE_VERSION, PI_SOURCE_COMMIT
from .followup_queue import FollowupQueue
from .reply_continuation import project_recovery_state
from .message_input import prepare_user_message
from .project_authority import (
    ProjectAuthorityStore,
    ProjectStudyContextMigrationReceipt,
)
from .provider_config import (
    PROVIDER_DEFAULT_MODELS,
    PiProviderConfigStore,
    declaration_error,
    discover_provider_models,
    is_conversation_model,
    recommend_provider_model,
)
from .resource_lifecycle import WebMemoryAdmission
from .registered_source_offer import (
    bind_offered_registered_source,
    registered_source_offer,
    validate_recommended_source_confirmation,
)
from .source_recommendation import registered_sources_named_in_question
from .projections import (
    _check_projection_privacy,
    project_archived_job_stop,
    project_job_for_replay as project_job,
    project_pi_replay_event,
    project_transcript,
    reject_sensitive_message,
)
from .replay_store import PiConversationReplayStore
from .session_storage import SessionStorageMaintenance
from .run_authority import (
    latest_bound_run_id,
    list_bound_run_history,
    provider_recovery_receipts,
    research_pipeline_project_root,
    research_pipeline_workspace,
)
from .turn_authority import (
    explicitly_confirms_easyicu_registered_source,
    infer_explicit_turn_actions,
    infer_idea_mining_followup_intent,
    infer_research_entry_intent,
)
from .host_study_extraction import (
    HOST_STUDY_EXTRACTION_INTENT,
    raw_demo_extraction_due,
    submit_host_study_extraction,
    submit_host_turn_tool,
)
from .tools import extraction_workspace_resource, require_copilot_data_clearance
from .workspace import ProjectWorkspace
from .workspace_csv_download import CSV_FILENAME, MAX_CSV_BYTES
from .workflow import (
    build_project_workflow_projection,
)

MAX_SESSIONS = 100
# Bounds the Pi/model side of one turn; its host tools are bounded separately
# (gateway.HOST_TOOL_SIDECAR_TIMEOUT_SECONDS).
# Artifact turns can spend several minutes generating and checking files. Use
# the transport's finite model-time deadline; provider/cost/token limits remain
# independently enforced by the sidecar, and abort stays available throughout.
COPILOT_MESSAGE_TIMEOUT_SECONDS = DEFAULT_REQUEST_TIMEOUT_SECONDS
MAX_RESEARCH_ARTIFACT_PREVIEW_BYTES = 2 * 1024 * 1024
ALLOWED_TURN_ACTIONS = frozenset(
    {
        "configure",
        "idea",
        "literature",
        "extract",
        "run",
        "provider_run",
        "report_revision",
        "cancel",
        "workspace_write",
        "mcp_read",
    }
)
# Privileged one-use actions can never be pre-granted by the browser alone.
# They are granted only when the backend infers the same action from the
# current user text (see turn_authority.infer_explicit_turn_actions).  The
# browser's `allowed_actions` (notably the `full` access mode, which ships
# every capability with each message) is ignored for these three.
PRIVILEGED_ONE_SHOT_TURN_ACTIONS = frozenset(
    {"provider_run", "extract", "report_revision"}
)
# Effort ("thinking") levels a researcher may choose per session. The bridge
# clamps them to the selected model; only reasoning lifecycle times reach the
# browser. Reasoning prose stays in the SDK session's review/debug record.
THINKING_LEVELS = frozenset({"off", "minimal", "low", "medium", "high"})
DEFAULT_THINKING_LEVEL = "medium"


def resolve_thinking_level(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in THINKING_LEVELS else DEFAULT_THINKING_LEVEL


# Store schema /1 predates the composer effort menu: every session was created
# at the forced "off" level, so "off" there records the absence of a choice.
# A /2 store carries an explicit level per session; "off" in it is a real
# state (a model clamp or an explicit request) and is preserved.
STORE_SCHEMA_VERSION = "easyicu.pi-copilot-store/2"
_PRE_EFFORT_MENU_STORE_SCHEMA_VERSION = "easyicu.pi-copilot-store/1"
RUN_MODEL_FILE = "run_model.json"


def _with_menu_era_thinking_level(row: Dict[str, Any]) -> Dict[str, Any]:
    """Read a pre-effort-menu session at the menu's default level.

    Conversations from before the menu otherwise surface as "unspecified" and
    have to be switched by hand; reading them at the default lets them go on
    at the level a new conversation starts at. The first write persists the
    result under the current store schema, so this runs once per store.
    """

    if str(row.get("thinking_level") or "off") == "off":
        return {**row, "thinking_level": DEFAULT_THINKING_LEVEL}
    return row


# Message provenance the host attaches when the user clicked an option whose
# text the model authored (screens-guided-pi-next-actions.js marks verbatim
# model choices). Such text is conversation input, never grant authorship.
MODEL_OPTION_MESSAGE_ORIGIN = "model_option"
HOST_ACTION_JOB_KINDS = {
    "auto_generate_plan": frozenset({"agent-run"}),
    "generate_plan": frozenset({"agent-run"}),
    "auto_revise_plan": frozenset({"agent-run"}),
    "prepare_analysis_data": frozenset({"agent-run"}),
    "review_raw_preparation": frozenset({"raw-preparation-review"}),
    "execute_plan": frozenset({"agent-run"}),
    "retry_analysis": frozenset({"agent-run"}),
}
HOST_ACTIONS_WITHOUT_JOBS = frozenset(
    {
        "review_prepared_data",
        "review_results",
        "review_result_tables",
        "review_figures",
        "review_manuscript",
        "review_scientific_review",
        # Written by the host in the approval request, never by the browser.
        target_trial_card.TARGET_TRIAL_APPROVED,
    }
)
_RETIRED_SESSION_METADATA_FIELDS = frozenset(
    {
        "canonical_task_id",
        "canonical_input_sha256",
        "canonical_job_id",
        "last_turn_events",
    }
)

_AUTO_SESSION_TITLE_SUFFIXES = (
    " · Research",
    " · 研究",
    " · Workspace",
    " · 工作区",
)


def _first_message_session_title(message: str) -> str:
    """Create a short local conversation label from the researcher's first turn."""

    text = str(message or "").strip()
    first_line = text.splitlines()[0] if text else ""
    compact = " ".join(first_line.split())
    first_sentence = re.split(r"[。！？!?]", compact, maxsplit=1)[0].strip()
    compact = first_sentence or compact
    if len(compact) <= 52:
        return compact
    return compact[:51].rstrip() + "…"


def _session_title_is_automatic(title: str) -> bool:
    value = str(title or "").strip()
    return value == "EasyICU Copilot" or value.endswith(_AUTO_SESSION_TITLE_SUFFIXES)


class PiCopilotService(SkillAttachmentService, QuickAnswerService):
    """Bind Pi UX sessions to current EasyICU scientific authority."""

    def __init__(
        self,
        *,
        store_path: Optional[Path] = None,
        gateway: Optional[PiGatewayClient] = None,
        provider_store: Optional[PiProviderConfigStore] = None,
        project_store: Optional[ProjectAuthorityStore] = None,
        extension_registry: Optional[ExtensionRegistry] = None,
        replay_store: Optional[PiConversationReplayStore] = None,
        review_snapshot_store: Optional[DataPackageReviewSnapshotStore] = None,
        data_workbench_snapshot_store: Optional[
            CopilotDataWorkbenchSnapshotStore
        ] = None,
        codex_gateway_pool: Optional[CodexPiGatewayPool] = None,
        memory_admission: Optional[WebMemoryAdmission] = None,
        storage_maintenance: Optional[SessionStorageMaintenance] = None,
    ) -> None:
        self.store_path = (
            Path(store_path)
            if store_path is not None
            else state_paths.state_root() / "pi_copilot_sessions.json"
        )
        self.gateway = gateway or PiGatewayClient()
        self.preferences = PersonalPreferencesStore(
            None
            if store_path is None
            else self.store_path.with_name("personal_preferences.json")
        )
        self.provider_store = (
            provider_store
            or getattr(self.gateway, "provider_store", None)
            or PiProviderConfigStore()
        )
        self.codex_gateway_pool = codex_gateway_pool or CodexPiGatewayPool(
            template_gateway=self.gateway,
        )
        session_root = getattr(self.gateway, "session_dir", None)
        if session_root is None:
            session_root = self.store_path.parent / "pi-agent" / "sessions"
        self.memory_admission = memory_admission or WebMemoryAdmission()
        self.storage_maintenance = storage_maintenance or SessionStorageMaintenance(
            Path(session_root)
        )
        self.project_store = project_store or ProjectAuthorityStore(
            None
            if store_path is None
            else self.store_path.with_name(f"{self.store_path.stem}.projects.json")
        )
        self.extension_registry = extension_registry or ExtensionRegistry()
        self.replay_store = replay_store or PiConversationReplayStore(
            None
            if store_path is None
            else self.store_path.with_name(f"{self.store_path.stem}.replay")
        )
        self.review_snapshot_store = (
            review_snapshot_store
            or DataPackageReviewSnapshotStore(
                None
                if store_path is None
                else self.store_path.with_name(
                    f"{self.store_path.stem}.data-package-reviews"
                )
            )
        )
        self.data_workbench_snapshot_store = (
            data_workbench_snapshot_store
            or CopilotDataWorkbenchSnapshotStore(
                None
                if store_path is None
                else self.store_path.with_name(
                    f"{self.store_path.stem}.copilot-data-workbench"
                )
            )
        )
        self._lock = threading.RLock()
        self._engine_reviews = {}
        self._active_message_jobs: Dict[str, str] = {}
        self._busy_sessions: set[str] = set()
        self.followups = FollowupQueue(self.store_path.with_suffix(".followups.json"))
        self._dispatching_followups: Dict[str, object] = {}
        self._closing = threading.Event()
        self._pending_retirements: Dict[str, PiSessionRecord] = {}
        self._opening_sessions = 0
        self._replay_child_watchers: set[tuple[str, str]] = set()
        self._project_initialization_locks: Dict[str, threading.RLock] = {}
        # Outstanding browser coordinates are deliberately process-local. A
        # restart invalidates every unconsumed option instead of accepting a
        # stale click against newly loaded scientific state.
        self._cohort_selection_secret = secrets.token_bytes(32)
        workspace_base = Path(
            getattr(
                self.gateway,
                "declared_cwd",
                self.store_path.parent / "pi_project_workspace",
            )
        )
        self.workspace_root = workspace_base.expanduser().absolute()
        self.workspace = ProjectWorkspace(self.workspace_root)
        from .workspace_runtime_qa import RuntimeQaStore

        self.runtime_qa = RuntimeQaStore()

    def _admit_new_work(
        self,
        *,
        gateway: Optional[Any] = None,
        exclude_session_id: str = "",
    ) -> Dict[str, Any]:
        status = self.memory_admission.status()
        pressure = str(status.get("pressure") or "")
        if pressure in {"soft", "emergency"}:
            kw = {"exclude_session_id": exclude_session_id, "memory_pressure": pressure}
            selected, pool = gateway or self.gateway, self.codex_gateway_pool
            if selected not in getattr(pool, "_gateways", {}).values():
                if callable(fn := getattr(selected, "maintain_sessions", None)):
                    fn(**kw)
            if callable(fn := getattr(pool, "maintain_sessions", None)):
                fn(**kw)
        return self.memory_admission.require_capacity()

    def resource_status(self) -> Dict[str, Any]:
        """Return path-free process, hot-session, and transcript diagnostics."""

        with self._lock:
            records = self._read_records()
            opening = self._opening_sessions
            busy = len(self._busy_sessions)
        referenced = [row.pi_session_file for row in records if row.pi_session_file]
        storage = self.storage_maintenance.inventory(referenced).public_projection()
        gateway_status = getattr(self.gateway, "memory_status", None)
        api_gateway = (
            gateway_status()
            if callable(gateway_status)
            else {"running": False, "diagnostics_available": False}
        )
        memory_statuses = getattr(self.codex_gateway_pool, "memory_statuses", None)
        return {
            "ok": True,
            "memory": self.memory_admission.status(),
            "sessions": {
                "retained": len(records),
                "busy": busy,
                "opening": opening,
                "pinned": sum(row.pinned_for_presentation for row in records),
            },
            "gateways": {
                "api": api_gateway,
                "codex": memory_statuses() if callable(memory_statuses) else [],
            },
            "storage": storage,
        }

    def maintain_session_storage(
        self,
        *,
        action: str,
        confirm: bool = False,
        quarantine_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Audit, quarantine, or restore private transcripts without deletion."""

        clean_action = str(action or "").strip()
        with self._lock:
            if self._opening_sessions or self._busy_sessions:
                raise PiCopilotError(
                    "pi_session_maintenance_busy",
                    "Transcript maintenance requires every Copilot turn to be idle.",
                    status_code=409,
                )
            records = self._read_records()
            referenced = [row.pi_session_file for row in records if row.pi_session_file]
            if clean_action == "audit":
                result: Dict[str, Any] = {
                    "status": "audited",
                    "inventory": self.storage_maintenance.inventory(
                        referenced
                    ).public_projection(),
                }
            elif clean_action == "quarantine":
                result = self.storage_maintenance.quarantine(
                    referenced,
                    confirm=bool(confirm),
                )
            elif clean_action == "restore":
                result = self.storage_maintenance.restore(
                    str(quarantine_id or ""),
                    confirm=bool(confirm),
                )
            else:
                raise PiCopilotError(
                    "pi_session_maintenance_action_invalid",
                    "Transcript maintenance action must be audit, quarantine, or restore.",
                    status_code=422,
                )
        return {"ok": True, **result}

    def _project_initialization_lock(self, project_id: str) -> threading.RLock:
        with self._lock:
            return self._project_initialization_locks.setdefault(
                project_id,
                threading.RLock(),
            )

    def _read_records(self) -> list[PiSessionRecord]:
        try:
            if self.store_path.stat().st_size > 2 * 1024 * 1024:
                raise PiCopilotError(
                    "pi_session_store_too_large",
                    "The Copilot metadata store exceeds its bounded contract.",
                    status_code=500,
                )
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except json.JSONDecodeError as exc:
            raise PiCopilotError(
                "pi_session_store_invalid",
                "The Copilot metadata store is invalid JSON.",
                status_code=500,
            ) from exc
        rows = raw.get("sessions") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            raise PiCopilotError(
                "pi_session_store_invalid",
                "The Copilot metadata store has an invalid shape.",
                status_code=500,
            )
        pre_effort_menu_store = (
            str(raw.get("schema_version") or _PRE_EFFORT_MENU_STORE_SCHEMA_VERSION)
            != STORE_SCHEMA_VERSION
        )
        records = []
        for row in rows[:MAX_SESSIONS]:
            if isinstance(row, Mapping) and row.get("canonical_task_id"):
                # A short-lived development-only UI specialization wrote these
                # records before being retired. They never represented ordinary
                # user conversations, so do not surface them as such.
                continue
            try:
                migrated = (
                    {
                        key: value
                        for key, value in row.items()
                        if key not in _RETIRED_SESSION_METADATA_FIELDS
                    }
                    if isinstance(row, Mapping)
                    else row
                )
                if pre_effort_menu_store and isinstance(migrated, dict):
                    migrated = _with_menu_era_thinking_level(migrated)
                records.append(PiSessionRecord.model_validate(migrated))
            except Exception as exc:
                raise PiCopilotError(
                    "pi_session_store_invalid",
                    "The Copilot metadata store contains an invalid session.",
                    status_code=500,
                ) from exc
        return records

    def _write_records(self, records: Iterable[PiSessionRecord]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = {
            "schema_version": STORE_SCHEMA_VERSION,
            "updated_at": utc_now(),
            "sessions": [
                row.model_dump(mode="json") for row in list(records)[:MAX_SESSIONS]
            ],
        }
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(self.store_path.parent),
            prefix=".pi-copilot-",
            suffix=".tmp",
            delete=False,
        )
        tmp = Path(handle.name)
        try:
            with handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.chmod(0o600)
            tmp.replace(self.store_path)
            self.replay_store.attention.publish_sessions(payload["sessions"])
            try:
                self.store_path.chmod(0o600)
            except OSError:
                pass
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def _get_record(self, session_id: str) -> PiSessionRecord:
        clean = str(session_id or "").strip()
        with self._lock:
            record = next(
                (row for row in self._read_records() if row.session_id == clean),
                None,
            )
        if record is None:
            raise PiCopilotError(
                "pi_session_not_found",
                "The requested Copilot session does not exist.",
                status_code=404,
            )
        return record

    def _save_record(
        self, record: PiSessionRecord, *, model_change: bool = False
    ) -> PiSessionRecord:
        record.updated_at = utc_now()
        with self._lock:
            rows = []
            for row in self._read_records():
                if row.session_id != record.session_id:
                    rows.append(row)
                else:
                    if record.preferences != row.preferences:
                        raise PiCopilotError(
                            "pi_session_preferences_frozen",
                            "Conversation preferences are frozen.",
                            status_code=409,
                        )
                    # ``_note_research_job`` owns this field; a record read
                    # before its last note must not erase it.
                    record.latest_research_job = row.latest_research_job
                    if not model_change:
                        record.conversation_model = row.conversation_model
                        record.conversation_connection_sha256 = (
                            row.conversation_connection_sha256
                        )
                    if row.credentialed_data_in_history:
                        record.credentialed_data_in_history = True
            rows.insert(0, record)
            overflow = max(0, len(rows) - MAX_SESSIONS)
            evicted: list[PiSessionRecord] = []
            if overflow:
                for candidate in reversed(rows):
                    if (
                        candidate.session_id in self._busy_sessions
                        or candidate.pinned_for_presentation
                    ):
                        continue
                    evicted.append(candidate)
                    if len(evicted) == overflow:
                        break
                if len(evicted) != overflow:
                    raise PiCopilotError(
                        "pi_session_retention_protected",
                        "Copilot session retention cannot evict an active or presentation-pinned conversation.",
                        status_code=409,
                    )
                evicted_ids = {row.session_id for row in evicted}
                rows = [row for row in rows if row.session_id not in evicted_ids]
            self._write_records(rows)
        for retired in evicted:
            self._retire_record(retired)
        return record

    def _note_credentialed_history(self, session_id: str) -> None:
        record = self._get_record(session_id)
        if record.credentialed_data_in_history is not True:
            record.credentialed_data_in_history = True
            self._save_record(record)

    def _conversation_gateway_for_binding(
        self,
        binding: ResearchProviderBinding,
        *,
        unified: bool,
        refresh_account: bool = False,
    ) -> PiGatewayClient:
        if unified and binding.provider == "codex":
            return self.codex_gateway_pool.gateway_for(
                binding,
                refresh_account=refresh_account,
            )
        return self.gateway

    def _conversation_gateway(
        self,
        record: PiSessionRecord,
        *,
        refresh_account: bool = False,
    ) -> PiGatewayClient:
        return self._conversation_gateway_for_binding(
            record.research_provider,
            unified=record.uses_unified_model_connection,
            refresh_account=refresh_account,
        )

    def _retire_record(self, record: PiSessionRecord) -> None:
        """Dispose an evicted Pi session and remove only its private JSONL."""

        with self._lock:
            if record.session_id in self._busy_sessions:
                self._pending_retirements[record.session_id] = record
                return
        gateway: Any = self.gateway
        try:
            gateway = self._conversation_gateway(record)
        except (OSError, PiCopilotError):
            pass
        self.replay_store.retire(record.session_id)
        self._dispose_gateway_session(
            gateway,
            session_id=record.session_id,
            session_file=record.pi_session_file,
        )

    @staticmethod
    def _dispose_gateway_session(
        gateway: Any,
        *,
        session_id: str,
        session_file: Optional[str],
    ) -> None:
        try:
            gateway.request(
                "session.dispose",
                {"session_id": session_id},
                timeout=5,
            )
        except (OSError, PiCopilotError):
            pass
        session_root = getattr(
            gateway,
            "session_dir",
            None,
        )
        if session_root is None or not session_file:
            return
        candidate = Path(session_file).resolve()
        root = Path(session_root).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return
        if candidate.suffix != ".jsonl" or not candidate.is_file():
            return
        try:
            candidate.unlink()
            from . import session_seal

            session_seal.drop(session_id)  # The seal retires with its journal.
        except (OSError, ValueError):
            pass

    def _flush_pending_retirement(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._busy_sessions:
                return
            record = self._pending_retirements.pop(session_id, None)
        if record is not None:
            self._retire_record(record)

    def _provider_gate(
        self,
        *,
        external_llm_opt_in: bool,
        provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        current_settings = settings.load_settings()
        selected_provider = str(
            provider
            or getattr(self.gateway, "environ", {}).get("EASYICU_PI_PROVIDER")
            or "easyicu-local"
        )
        try:
            return provider_gate.resolve_provider_gate(
                run_type="full",
                llm_provider=selected_provider,
                external_llm_opt_in=bool(external_llm_opt_in),
                ai_enabled=bool(
                    current_settings.get("copilot_enabled", False)
                    or current_settings.get("ai_enabled")
                ),
                language=str(current_settings.get("language") or "en"),
            )
        except provider_gate.ProviderGateError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "external_llm_opt_in_required"),
                (
                    "EasyICU Copilot uses an external model call. Enable AI in "
                    "EasyICU Settings and explicitly opt in for this session."
                ),
                status_code=403,
                details={
                    key: exc.detail.get(key)
                    for key in (
                        "blocked_by",
                        "canonical_opt_in_passed",
                        "per_run_opt_in",
                    )
                    if exc.detail.get(key) is not None
                },
            ) from exc

    def runtime_status(self) -> Dict[str, Any]:
        install = self.gateway.installation_status()
        current_settings = settings.load_settings()
        blockers = []
        for key in (
            "node_available",
            "node_version_supported",
            "entrypoint_available",
            "dependency_installed",
            "lockfile_present",
            "runtime_integrity_verified",
            "api_key_configured",
            "base_url_configured",
        ):
            if not install.get(key):
                blockers.append(key)
        if install.get("api_key_configured") and not install.get(
            "provider_connection_verified"
        ):
            blockers.append("provider_connection_unverified")
        if not (
            current_settings.get("copilot_enabled", False)
            or current_settings.get("ai_enabled")
        ):
            blockers.append("easyicu_ai_opt_in_disabled")
        runtime_blockers = {
            "node_available",
            "node_version_supported",
            "entrypoint_available",
            "dependency_installed",
            "lockfile_present",
            "runtime_integrity_verified",
            "base_url_configured",
        }
        shell_ready = not runtime_blockers.intersection(blockers) and bool(
            current_settings.get("copilot_enabled", False)
            or current_settings.get("ai_enabled")
        )
        if not blockers:
            runtime_state = "ready"
        elif runtime_blockers.intersection(blockers):
            runtime_state = "unavailable"
        else:
            runtime_state = "setup_required"
        return {
            "ok": True,
            "runtime": {
                "status": runtime_state,
                "shell_ready": shell_ready,
                "blockers": blockers,
                "pi_package_version": PI_PACKAGE_VERSION,
                "pi_source_commit": PI_SOURCE_COMMIT,
                "provider": install["provider"],
                "model": install["model"],
                "api_transport": install["api_transport"],
                "local_openai_compatible_default": (
                    install["api_transport"]
                    in {"openai-completions", "openai-responses"}
                ),
                "built_in_tools_enabled": [],
                "agent_modes": ["research", "workspace"],
                "workspace_scope": "isolated_project_artifacts",
                "credential_values_exposed": False,
                "configuration": dict(install.get("provider_configuration") or {}),
                "engine_catalog": self._engine_catalog_status(),
            },
        }

    @staticmethod
    def _engine_catalog_status() -> Dict[str, Any]:
        """Whether the research engine's tool catalog loads (a packaged-app check)."""
        try:
            tools = pi_engine_registry.all_tools(EngineConfig())
        except Exception as exc:  # reported by class only
            return {"loaded": False, "error": type(exc).__name__}
        return {
            "loaded": True,
            "tool_count": len(tools),
            "disabled_tool_modules": sorted(pi_engine_registry.DISABLED_TOOL_MODULES),
        }

    def configure_provider(
        self,
        *,
        provider: str,
        api_key: str,
        base_url: str,
        model: str | None,
        api_transport: str,
        enable_ai: bool,
        remember_key: bool | None = None,
        data_handling: str = "unspecified",
        inference_location: str = "unspecified",
    ) -> Dict[str, Any]:
        """Verify the Pi connection with explicit opt-in before chat unlocks."""

        if data_handling != "unspecified" or inference_location != "unspecified":
            raise declaration_error("settings_only")
        if not enable_ai:
            raise PiCopilotError(
                "external_llm_opt_in_required",
                "Confirm external AI use before verifying the model service.",
                status_code=403,
            )
        with self._lock:
            if self._busy_sessions:
                raise PiCopilotError(
                    "pi_provider_config_busy",
                    "Stop the active Pi response before changing model service settings.",
                    status_code=409,
                )
        apply_config = getattr(self.gateway, "apply_provider_config", None)
        if not callable(apply_config):
            raise PiCopilotError(
                "pi_provider_gateway_reconfigure_unsupported",
                "The Pi gateway cannot apply the verified configuration.",
                status_code=500,
            )
        # The explicit request is the canonical opt-in for this verification
        # call. Persist that choice before any network access.
        settings.update_settings({"copilot_enabled": True})
        config, configuration = self.provider_store.verify_and_save(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            api_transport=api_transport,
            remember_key=remember_key,
        )
        apply_config(config)
        payload = self.runtime_status()
        return {
            "ok": True,
            "runtime": payload["runtime"],
            "configuration": configuration,
            "secrets_returned": False,
        }

    def declare_provider_data_handling(self, **declaration: Any) -> Dict[str, Any]:
        """Settings-only policy change, serialized with conversation admission."""
        with self._lock:
            if self._busy_sessions:
                raise declaration_error("busy", 409)
            apply_config = getattr(self.gateway, "apply_provider_config", None)
            if not callable(apply_config) or getattr(
                self.gateway, "account_binding_sha256", ""
            ):
                raise declaration_error("gateway_unavailable", 409)
            state = self.provider_store.declare_data_handling(**declaration)
            apply_config(self.provider_store.resolved_config())
            return state

    def discover_provider_models(
        self,
        *,
        provider: str,
        api_key: str,
        base_url: str,
        api_transport: str,
        enable_ai: bool,
    ) -> Dict[str, Any]:
        """Read an unsaved connection's catalog without selecting a model."""

        if not enable_ai:
            raise PiCopilotError(
                "external_llm_opt_in_required",
                "Confirm external AI use before verifying the model service.",
                status_code=403,
            )
        # The explicit request records the same canonical opt-in as a save,
        # before any credential can leave the host.
        settings.update_settings({"copilot_enabled": True})
        stored = self.provider_store.resolved_config()
        config = self.provider_store.make_connection_config(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            # Required by make_config; never used as a model selection or probe.
            model="catalog-discovery",
            api_transport=api_transport,
        )
        models = [
            model
            for model in discover_provider_models(config)
            if is_conversation_model(model)
        ]
        selection = ModelSelection()
        if (
            stored
            and stored.conversation_connection_sha256()
            == config.conversation_connection_sha256()
        ):
            selection = ModelSelection(stored.model, stored.model_source)
        preset_model = PROVIDER_DEFAULT_MODELS.get(config.provider)
        if preset_model and selection.source != "user":
            recommendation = ModelRecommendation(
                selection, preset_model if preset_model in models else None
            )
        else:
            recommendation = recommend_provider_model(config, models, selection)
        return {
            "ok": True,
            "schema_version": "easyicu.provider-model-catalog/1",
            "catalog_status": "endpoint_reported",
            "models": models,
            "models_reported": len(models),
            **recommendation.public_fields(),
            "secrets_returned": False,
        }

    def research_provider_models(self) -> Dict[str, Any]:
        """List models and refresh the stored default while the gateway is idle."""
        with self._lock:
            apply_config = getattr(self.gateway, "apply_provider_config", None)
            ai_enabled = settings.load_settings().get("ai_enabled")
            if self._busy_sessions or not callable(apply_config) or not ai_enabled:
                models = self.provider_store.discover_models()
                current = self.provider_store.resolved_config()
                recommendation = ModelRecommendation(
                    ModelSelection(current.model, current.model_source)
                )
            else:
                models, recommendation, replacement = (
                    self.provider_store.refresh_model_catalog()
                )
                if replacement is not None:
                    apply_config(replacement)
        models = [model for model in models if is_conversation_model(model)]
        return {
            "schema_version": "easyicu.provider-model-catalog/1",
            "provider": "openai",
            "catalog_status": "endpoint_reported",
            "models_reported": len(models),
            "models": [{"id": row, "name": row} for row in models[:100]],
            **recommendation.public_fields(),
        }

    def switch_research_model(self, model: str) -> Dict[str, Any]:
        """Move the live gateway to another model on the already-stored connection.

        Reuses the busy-session guard from ``configure_provider`` so a model
        can never change underneath an answering turn, and reuses the verified
        save path so the credential still never reaches the browser.
        """

        with self._lock:
            if self._busy_sessions:
                raise PiCopilotError(
                    "pi_provider_config_busy",
                    "Stop the active Pi response before changing model service settings.",
                    status_code=409,
                )
        apply_config = getattr(self.gateway, "apply_provider_config", None)
        if not callable(apply_config):
            raise PiCopilotError(
                "pi_provider_gateway_reconfigure_unsupported",
                "The Pi gateway cannot apply the verified configuration.",
                status_code=500,
            )
        config, configuration = self.provider_store.switch_model(model)
        apply_config(config)
        payload = self.runtime_status()
        return {
            "ok": True,
            "runtime": payload["runtime"],
            "configuration": configuration,
            "secrets_returned": False,
        }

    def verified_api_research_provider_binding(self) -> ResearchProviderBinding:
        """Compile the verified Pi API config into a secret-free run binding."""

        # Binding names a connection; only the run start path can authorize use.
        status = self.provider_store.public_status()
        if not status.get("connection_verified") or not status.get(
            "inference_verified"
        ):
            raise PiCopilotError(
                "pi_provider_research_configuration_unverified",
                "Verify the provider connection first.",
            )
        return ResearchProviderBinding(
            provider="openai",
            credential_source="pi_verified",
            authentication_mode="api_key",
            model=str(status.get("model") or "configured_provider_model"),
        )

    @staticmethod
    def _binding_for_context(
        context: Optional[Mapping[str, Any]], *, run_id: Optional[str] = None
    ) -> AuthorityBinding:
        if not context:
            return AuthorityBinding(run_id=run_id)
        return AuthorityBinding(
            study_context_id=str(context.get("id") or "") or None,
            study_revision=int(context.get("revision") or 0),
            run_id=run_id,
            active_job_id=(
                str(context.get("active_job_id"))
                if context.get("active_job_id")
                else None
            ),
        )

    @staticmethod
    def _session_source_reference(
        context: Mapping[str, Any],
    ) -> Optional[PiSessionDataSourceReference]:
        source = context.get("data_source")
        if not isinstance(source, Mapping) or not any(
            str(source.get(key) or "").strip()
            for key in ("source_id", "id", "path", "path_hash", "database", "label")
        ):
            return None
        identity = {
            key: str(source.get(key) or "").strip()
            for key in (
                "source_id",
                "id",
                "path",
                "path_hash",
                "database",
                "label",
                "reference_release",
            )
        }
        if source.get("stays") is not None:
            identity["stays"] = str(source["stays"])
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        database = str(source.get("database") or "").strip()
        profile = None
        if database:
            try:
                profile = get_database_profile(database)
            except KeyError:
                profile = None
        legacy_official_demo = bool(
            profile is not None
            and profile.is_public
            and sources.is_official_demo_source(source)
        )
        # Release facts come from the registration: a bound official demo is
        # named as its release, never as the family's reference release.
        demo_release = ""
        if profile is not None and profile.is_public and not legacy_official_demo:
            registered = sources.registered_source_identity(
                str(source.get("path") or "")
            )
            row = registered.to_dict() if registered is not None else {}
            if row and sources.is_official_demo_source(row):
                demo_release = sources.source_reader_label(row)
        return PiSessionDataSourceReference(
            source_id=str(source.get("source_id") or source.get("id") or "").strip()
            or None,
            label=str(
                demo_release
                or (
                    profile.display_name
                    if profile is not None and not legacy_official_demo
                    else source.get("label") or ""
                )
            ).strip()[:160]
            or None,
            database=database[:80] or None,
            reference_release=None
            if legacy_official_demo or demo_release
            else str(
                source.get("reference_release")
                or (profile.reference_release if profile is not None else "")
            ).strip()[:80]
            or None,
            stays=source.get("stays"),
            identity_sha256=digest,
            study_revision=int(context.get("revision") or 0),
        )

    def _cohort_selection_event_id(
        self,
        record: PiSessionRecord,
        context: Mapping[str, Any],
        option: Mapping[str, Any],
        *,
        purpose: str = "event",
    ) -> str:
        payload = {
            "schema_version": cohort_eligibility.SELECTION_EVENT_SCHEMA_VERSION,
            "purpose": str(purpose),
            "session_id": record.session_id,
            "study_context_id": str(context.get("id") or ""),
            "expected_revision": int(context.get("revision") or 0),
            "user_turn_id": self._cohort_selection_user_turn_id(record, context),
            "option_id": str(option.get("id") or ""),
            "primary_cohort_contract_sha256": str(
                option.get("primary_cohort_contract_sha256") or ""
            ),
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(
            self._cohort_selection_secret,
            encoded,
            hashlib.sha256,
        ).hexdigest()

    @staticmethod
    def _cohort_selection_user_turn_id(
        record: PiSessionRecord,
        context: Mapping[str, Any],
    ) -> str:
        return str(
            record.last_message_job_id
            or (
                f"host_revision_{record.session_id}_{int(context.get('revision') or 0)}"
            )
        )

    def _idea_exploration_open(self, record: PiSessionRecord, turns: Any) -> bool:
        """Whether mined ideas in a research conversation still await a choice."""

        context_id = str(record.binding.study_context_id or "").strip()
        if record.agent_mode != "research" or not context_id:
            return False
        return exploration_open(turns)

    def _cohort_eligibility_selection_projection(
        self,
        record: PiSessionRecord,
    ) -> Dict[str, Any]:
        """Return host-issued option coordinates; never project them to Pi."""

        context_id = str(record.binding.study_context_id or "").strip()
        if record.agent_mode == "workspace" or not context_id:
            return {"present": False}
        context = study_contexts.get_context(context_id)
        if context is None:
            return {"present": False}
        proposal = cohort_eligibility.eligibility_proposal(context)
        options = []
        for option in proposal.get("options") or []:
            projected = dict(option)
            projected["expected_revision"] = int(context.get("revision") or 0)
            projected["selection_event_id"] = self._cohort_selection_event_id(
                record,
                context,
                option,
            )
            options.append(projected)
        return {
            "present": True,
            "stated": bool(proposal.get("stated")),
            "selection_state": proposal.get("selection_state"),
            "authority_status": proposal.get("authority_status"),
            "blocker_code": proposal.get("blocker_code"),
            "primary_cohort_contract": proposal.get("primary_cohort_contract"),
            "primary_cohort_contract_sha256": proposal.get(
                "primary_cohort_contract_sha256"
            ),
            "options": options,
        }

    @classmethod
    def _new_session_data_authorization(
        cls,
        context: Mapping[str, Any],
        *,
        agent_mode: str,
    ) -> PiSessionDataSourceAuthorization:
        if agent_mode == "workspace":
            return PiSessionDataSourceAuthorization(
                status="not_required",
                confirmation_mode=None,
            )
        source = cls._session_source_reference(context)
        if source is not None:
            return PiSessionDataSourceAuthorization(
                status="pending",
                reason="project_source_confirmation_required",
                confirmation_mode=None,
                extraction_scope="study_required",
                source=source,
            )
        return PiSessionDataSourceAuthorization(
            status="pending",
            reason="local_data_selection_required",
            confirmation_mode=None,
            source=None,
        )

    def _latest_run_id(
        self,
        study_context_id: Optional[str],
        *,
        project_id: Optional[str] = None,
    ) -> Optional[str]:
        project_root = research_pipeline_project_root(study_context_id)
        return latest_bound_run_id(
            study_context_id=study_context_id,
            project_root=project_root,
        )

    @staticmethod
    def _explicit_context_binding_receipt(
        study_context_id: str,
    ) -> ProjectStudyContextMigrationReceipt:
        requested_source = hashlib.sha256(
            str(study_context_id).encode("utf-8")
        ).hexdigest()
        return ProjectStudyContextMigrationReceipt(
            status="initialized",
            source_schema="easyicu.explicit-studycontext-binding/1",
            source_digest=requested_source,
            migrated_fields=["study_context_id"],
        )

    def _resolve_project_context(
        self,
        *,
        project_id: str,
        title: str,
        requested_study_context_id: Optional[str] = None,
        confirm_initialization: bool = False,
        defer_requested_binding: bool = False,
    ) -> Dict[str, Any]:
        """Resolve only the Host-owned StudyContext for one research project."""

        mapped_id = self.project_store.resolve(project_id)
        context_id = mapped_id or str(requested_study_context_id or "").strip()
        context: Optional[Dict[str, Any]] = None
        if context_id:
            try:
                context = study_contexts.get_context(context_id)
            except study_contexts.StudyContextError as exc:
                raise PiCopilotError(
                    str(exc.detail.get("error") or "study_context_invalid"),
                    "The project's StudyContext could not be loaded.",
                    status_code=409,
                    details=exc.detail,
                ) from exc
            if context is None:
                raise PiCopilotError(
                    "pi_project_study_context_missing",
                    "The research project's authoritative StudyContext no longer exists.",
                    status_code=409,
                    details={"project_id": project_id},
                )
        else:
            try:
                setup = guided_sessions.read_project_study_setup(project_id)
            except guided_sessions.GuidedProjectMigrationError as exc:
                raise PiCopilotError(
                    exc.code,
                    (
                        "Existing Guided project metadata cannot be migrated "
                        "without changing scientific input identity."
                    ),
                    status_code=409,
                    details=exc.details,
                ) from exc
            if setup is not None and not setup.missing_required:
                initial = setup.study_context_patch()
                receipt = ProjectStudyContextMigrationReceipt(
                    status="migrated",
                    source_schema=setup.schema_version,
                    source_digest=setup.source_digest,
                    migrated_fields=setup.migrated_fields,
                )
            elif not confirm_initialization:
                missing = (
                    list(setup.missing_required)
                    if setup is not None
                    else ["question", "cohort", "modules", "outcome", "time_window"]
                )
                raise PiCopilotError(
                    "pi_project_initialization_required",
                    "Confirm a new Copilot study setup before opening this project.",
                    status_code=409,
                    details={
                        "project_id": project_id,
                        "missing_required": missing,
                        "saved_metadata_found": setup is not None,
                    },
                )
            else:
                initial = {
                    "title": str(title or "EasyICU Copilot").strip()[:160]
                    or "EasyICU Copilot",
                    "current_stage": "study_setup",
                    "last_route": "guided",
                }
                source = json.dumps(
                    {
                        "schema_version": "easyicu.pi-project-initialization/1",
                        "project_id": project_id,
                        "title": initial["title"],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                receipt = ProjectStudyContextMigrationReceipt(
                    status="initialized",
                    source_schema="easyicu.pi-project-initialization/1",
                    source_digest=hashlib.sha256(source).hexdigest(),
                    migrated_fields=["title"],
                )
            try:
                context = study_contexts.upsert_context(
                    initial,
                    active=True,
                    lifecycle_write=True,
                )
            except study_contexts.StudyContextError as exc:
                raise PiCopilotError(
                    str(exc.detail.get("error") or "study_context_invalid"),
                    "EasyICU could not initialize this project's StudyContext.",
                    status_code=409,
                    details=exc.detail,
                ) from exc
        assert context is not None and context.get("id")
        if mapped_id:
            self.project_store.bind(project_id, str(context["id"]))
        elif requested_study_context_id:
            if not defer_requested_binding:
                self.project_store.bind(
                    project_id,
                    str(context["id"]),
                    migration_receipt=self._explicit_context_binding_receipt(
                        str(requested_study_context_id)
                    ),
                )
        else:
            self.project_store.bind(
                project_id,
                str(context["id"]),
                migration_receipt=receipt,
            )
        return context

    def initialize_project(
        self,
        *,
        project_id: str,
        title: str,
        confirm_initialization: bool = False,
        binding_receipt: Optional[PiProjectBindingHandoffReceipt] = None,
    ) -> Dict[str, Any]:
        """Explicitly migrate/bind Guided metadata before any session GET."""

        clean_project = str(project_id or "").strip()
        if not clean_project or len(clean_project) > 160:
            raise PiCopilotError(
                "pi_project_binding_required",
                "A research project is required for Copilot initialization.",
                status_code=409,
            )
        with self._project_initialization_lock(clean_project):
            return self._initialize_project_locked(
                project_id=clean_project,
                title=title,
                confirm_initialization=confirm_initialization,
                binding_receipt=binding_receipt,
            )

    def _initialize_project_locked(
        self,
        *,
        project_id: str,
        title: str,
        confirm_initialization: bool,
        binding_receipt: Optional[PiProjectBindingHandoffReceipt] = None,
    ) -> Dict[str, Any]:
        """Run resolve/create/bind as one per-project initialization transaction."""

        clean_project = project_id
        with self._lock:
            existing_rows = [
                row for row in self._read_records() if row.project_id == clean_project
            ]
        legacy_context_ids = {
            str(row.binding.study_context_id)
            for row in existing_rows
            if row.binding.study_context_id
        }
        if len(legacy_context_ids) > 1:
            raise PiCopilotError(
                "pi_project_study_context_mismatch",
                "Legacy Copilot sessions disagree about this project's StudyContext.",
                status_code=409,
                details={"project_id": clean_project},
            )
        requested_context_id = next(iter(legacy_context_ids), None)
        if binding_receipt is not None:
            if binding_receipt.project_id != clean_project:
                raise PiCopilotError(
                    "pi_project_handoff_mismatch",
                    "The Agent handoff belongs to another research project.",
                    status_code=409,
                )
            mapped_context_id = self.project_store.resolve(clean_project)
            if (
                mapped_context_id is not None
                and mapped_context_id != binding_receipt.study_context_id
            ):
                raise PiCopilotError(
                    "pi_project_study_context_mismatch",
                    "The project is already bound to another StudyContext.",
                    status_code=409,
                    details={
                        "project_id": clean_project,
                        "mapped_study_context_id": mapped_context_id,
                        "handoff_study_context_id": binding_receipt.study_context_id,
                    },
                )
            if (
                requested_context_id is not None
                and requested_context_id != binding_receipt.study_context_id
            ):
                raise PiCopilotError(
                    "pi_project_study_context_mismatch",
                    "Saved Copilot sessions disagree with the Agent handoff StudyContext.",
                    status_code=409,
                )
            requested_context_id = binding_receipt.study_context_id
            try:
                handed_off_context = study_contexts.get_context(requested_context_id)
            except study_contexts.StudyContextError as exc:
                raise PiCopilotError(
                    str(exc.detail.get("error") or "study_context_invalid"),
                    "The Agent handoff StudyContext could not be loaded.",
                    status_code=409,
                    details=exc.detail,
                ) from exc
            if handed_off_context is None:
                raise PiCopilotError(
                    "pi_project_study_context_missing",
                    "The Agent handoff StudyContext no longer exists.",
                    status_code=409,
                    details={"study_context_id": requested_context_id},
                )
            current_revision = int(handed_off_context.get("revision") or 0)
            if current_revision != binding_receipt.study_context_revision:
                raise PiCopilotError(
                    "pi_project_handoff_revision_conflict",
                    "The StudyContext changed after the Agent handoff was created.",
                    status_code=409,
                    details={
                        "study_context_id": binding_receipt.study_context_id,
                        "expected_revision": binding_receipt.study_context_revision,
                        "current_revision": current_revision,
                    },
                )
        context = self._resolve_project_context(
            project_id=clean_project,
            title=title,
            requested_study_context_id=requested_context_id,
            confirm_initialization=confirm_initialization,
            defer_requested_binding=binding_receipt is not None,
        )
        if binding_receipt is not None and (
            str(context.get("id") or "") != binding_receipt.study_context_id
            or int(context.get("revision") or 0)
            != binding_receipt.study_context_revision
        ):
            raise PiCopilotError(
                "pi_project_handoff_revision_conflict",
                "The StudyContext changed while the Agent handoff was being bound.",
                status_code=409,
                details={
                    "study_context_id": binding_receipt.study_context_id,
                    "expected_revision": binding_receipt.study_context_revision,
                    "current_study_context_id": str(context.get("id") or ""),
                    "current_revision": int(context.get("revision") or 0),
                },
            )
        if binding_receipt is not None:
            # The final revision check above must happen before the immutable
            # project mapping is published. Otherwise a concurrent StudyContext
            # update can reject the handoff while still leaving a new binding
            # behind.
            self.project_store.bind(
                clean_project,
                str(context["id"]),
                migration_receipt=self._explicit_context_binding_receipt(
                    binding_receipt.study_context_id
                ),
            )
        with self._lock:
            rows = self._read_records()
            migrated = 0
            for record in rows:
                if record.project_id != clean_project:
                    continue
                if record.binding.study_context_id not in (
                    None,
                    str(context["id"]),
                ):
                    raise PiCopilotError(
                        "pi_session_project_authority_mismatch",
                        "A legacy Copilot session belongs to another StudyContext.",
                        status_code=409,
                        details={"project_id": clean_project},
                    )
                record.binding = self._binding_for_context(
                    context,
                    run_id=self._latest_run_id(
                        str(context["id"]),
                        project_id=clean_project,
                    ),
                )
                record.updated_at = utc_now()
                migrated += 1
            if migrated:
                self._write_records(rows)
        binding = self.project_store.binding(clean_project)
        return {
            "ok": True,
            "status": "ready",
            "project_id": clean_project,
            "study_context_id": str(context["id"]),
            "study_context_revision": int(context.get("revision") or 0),
            "binding_receipt": (
                binding_receipt.model_dump(mode="json")
                if binding_receipt is not None
                else None
            ),
            "migrated_sessions": migrated,
            "migration_receipt": (
                binding.migration_receipt.model_dump(mode="json")
                if binding and binding.migration_receipt
                else None
            ),
        }

    def _scoped_record(self, session_id: str, *, project_id: str) -> PiSessionRecord:
        clean_project = str(project_id or "").strip()
        if not clean_project:
            raise PiCopilotError(
                "pi_project_binding_required",
                "A research project is required for this Copilot session operation.",
                status_code=409,
            )
        record = self._get_record(session_id)
        if record.project_id != clean_project:
            raise PiCopilotError(
                "pi_session_project_mismatch",
                "This Copilot conversation belongs to a different EasyICU research project.",
                status_code=409,
                details={
                    "session_id": record.session_id,
                    "requested_project_id": clean_project,
                },
            )
        if not record.binding.study_context_id:
            raise PiCopilotError(
                "pi_project_initialization_required",
                "Initialize this project's StudyContext before reading its Copilot sessions.",
                status_code=409,
                details={"project_id": clean_project},
            )
        self.project_store.assert_matches(
            clean_project,
            record.binding.study_context_id,
        )
        # Reading a session must not manufacture a source-selection decision.
        # Existing confirmations remain historical facts; pending ones require
        # the explicit source action (or an exact user-selected source).
        return record

    def _engine_config_for_session(self, record: PiSessionRecord) -> EngineConfig:
        if record.agent_mode != "research" or not record.project_id:
            return EngineConfig()
        return pi_engine_config.session_config(
            EngineWorkspace(
                self.workspace_root,
                record.project_id,
                record.binding.study_context_id or "",
            ),
            record.session_id,
        )

    def _engine_study_workspace(self, project_id: str) -> EngineWorkspace:
        self._assert_project_initialized(project_id)
        return EngineWorkspace(
            self.workspace_root,
            project_id,
            self.project_store.resolve(project_id) or "",
        )

    def get_engine_config(self, project_id: str) -> EngineConfig:
        return pi_engine_config.study_config(
            self._engine_study_workspace(project_id), os.environ
        )

    def set_engine_config(self, project_id: str, config: EngineConfig) -> None:
        pi_engine_config.save_config(
            self._engine_study_workspace(project_id).settings_file, config
        )

    def list_engine_runs(self, project_id: str) -> list[dict[str, Any]]:
        pid = self._assert_project_initialized(project_id)
        return sorted(
            [
                row
                for run in run_directories(self.workspace_root, project_id=pid)
                if (row := upgrade.public_run(run))
            ],
            key=lambda item: item["started"] if isinstance(item["started"], str) else "",
            reverse=True,
        )

    def engine_run_resource(self, run_id: str, project_id: str | None = None, *, file_name=None) -> tuple[Path, dict[str, Any]]:
        if project_id is not None:
            project_id = self._assert_project_initialized(project_id)
        runs = list(run_directories(self.workspace_root, project_id, run_id))
        if file_name is not None and len(runs) == 1:
            code = upgrade.inspect(runs[0]).get("error_code")
            public_receipt = file_name in (RECEIPT_FILE, READINESS_FILE)
            if code and (code == upgrade.INVALID or not public_receipt):
                raise PiCopilotError(code, "Run state unavailable.", status_code=404)
        with suppress(OSError, ValueError):
            receipt = read_receipt(runs[0]) if len(runs) == 1 else None
            if isinstance(receipt, dict) and receipt:
                if "model_usage" in receipt:
                    usage = receipt["model_usage"]
                    receipt["model_usage"] = project_usage(usage, receipt.get("model"))
                return runs[0], receipt
        raise PiCopilotError(
            "pi_run_not_found", "This PI engine run is unavailable.", status_code=404
        )

    def engine_run_file(self, run_id: str, name: str) -> tuple[Path, bytes]:
        try:
            run, receipt = self.engine_run_resource(run_id, file_name=name)
            digests = {
                item["sha256"] for item in receipt["deliverables"] if item["path"] == name
            }
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            raise PiCopilotError(
                "pi_run_not_found", "This PI engine run is unavailable.", status_code=404
            ) from None
        path = public_file(run, name)
        if path and (name == RECEIPT_FILE or digests):
            suffix = path.suffix.lower()
            suffixes = ".json .csv .md .txt .svg .png .pdf .tex .bib .docx .zip".split()
            unsafe_name = suffix == ".csv" and not CSV_FILENAME.fullmatch(path.name)
            if suffix not in suffixes or unsafe_name:
                raise PiCopilotError(
                    "pi_run_file_type_blocked",
                    "This PI engine file type or name is unsupported.",
                    status_code=422,
                )
            body = None
            with suppress(OSError, ValueError, CsvError):
                with _open_artifact(run, name) as handle:
                    raw = handle.read(MAX_CSV_BYTES + 1)
                if suffix == ".csv" and len(raw) <= MAX_CSV_BYTES:
                    if b"\0" in raw or _scan_text(raw.decode("utf-8-sig"), suffix, 10):
                        raw = None
                body = raw
            if body is not None and len(body) > MAX_CSV_BYTES:
                raise PiCopilotError(
                    "pi_run_file_too_large",
                    "This PI engine file exceeds the download size limit.",
                    status_code=413,
                )
            digest = hashlib.sha256(body).hexdigest() if body is not None else None
            if digest is not None and (name == RECEIPT_FILE or digest in digests):
                folder = run.parent / ".private" / run.name
                if name == READINESS_FILE:
                    if is_public_readiness(body):
                        return path, body
                elif name == RECEIPT_FILE or review.permits(folder, name, digest):
                    return path, body
                else:
                    # Only a server-written legacy record can waive export review.
                    legacy = b"legacy"
                    with suppress(OSError, ValueError):
                        with _open_artifact(folder, RUN_ENGINE_FILE) as provenance:
                            if provenance.read(len(legacy) + 1) == legacy:
                                return path, body
        raise PiCopilotError(
            "pi_run_file_not_found",
            "This PI engine file is unavailable.",
            status_code=404,
        )

    def engine_review(self, run_id, project_id, decision=None, *, restored=None):
        from easyicu.pi_engine.finding_review import stop_selected

        from . import demo_planning_authority as demo_choice
        from . import review_recovery

        if stop_selected(decision):
            decision = dict(decision, action="cancel")
        refused = {"error_code": review.REFUSED}
        if restored is None and run_id not in self._engine_reviews:
            if run_id and project_id and self.project_store.resolve(project_id):
                runs = list(run_directories(self.workspace_root, project_id, run_id))
                if len(runs) == 1 and (archive := upgrade.inspect(runs[0], decision)):
                    return archive
            return review_recovery.resume(self, run_id, project_id, decision) or refused
        with self._lock:
            if not (paused := restored or self._engine_reviews.get(run_id)):
                return refused
            writer, context, digest, live, release = paused
            folder = writer.run.private_dir
            if project_id == context.session.project_id and review_recovery.in_progress(folder):
                return dict(review_recovery.UNCERTAIN)
            card = review.pending(folder, after=review.time()) or {}
            if (
                project_id != context.session.project_id
                or not live()
                or not card.get("digest")
                or not review.valid_provider_context(folder, digest)
            ):
                return refused
            try:
                writer.read_paused()
            except ValueError as error:
                code = str(error)
                return {"error_code": code} if code in upgrade.REFUSALS else refused
            context.assert_authority_fresh()
            if decision is None or decision == {"action": "reopen"}:
                return card
            require_copilot_data_clearance(context)
            claimed = []
            choice_refusal = None

            def claim_dispatch():
                nonlocal choice_refusal
                if decision["action"] != "cancel":
                    study = self._bound_study_context(context.session) or {}
                    if choice_refusal := demo_choice.pi_choice_refusal(study):
                        raise ValueError(choice_refusal)
                review_recovery.claim(folder, claimed)

            result = review.transact(writer.run, decision=decision, before_dispatch=claim_dispatch)
            if choice_refusal:
                return {"error_code": demo_choice.PI_CHOICE_ERROR}
            remaining = review.pending(folder)
            if not remaining and claimed:
                cancelled = decision["action"] == "cancel"
                if cancelled:
                    context.invalidate_authority("review_cancelled")
                writer.finish("cancelled" if cancelled else "running")
                if not cancelled:
                    writer.record_tool(card["tool"], result)
                self._engine_reviews.pop(run_id, None)
                release(review.CANCELLED if cancelled else result)
            elif claimed and (
                result.get("error_code") != review.REQUIRED
                or remaining.get("digest") in (None, card["digest"])
            ):
                return dict(review_recovery.UNCERTAIN)
            if claimed and (restored is None or remaining):
                review_recovery.clear(folder)
            return {"error_code": result.get("error_code")}

    @staticmethod
    def _engine_session_params(config: EngineConfig) -> Dict[str, Any]:
        if config.engine != "pi":
            return {}
        ext = (
            Path(pi_engine_config.__file__).with_name("extensions")
            / "subagent"
            / "index.ts"
        )
        exts = (
            [str(ext)]
            if ext.is_file() and "subagent" not in config.disabled_tools
            else []
        )
        confirm_points = ext.parent.parent / "confirm_points.ts"
        if "questionnaire" not in config.disabled_tools and confirm_points.is_file():
            exts.append(str(confirm_points))
        exts.insert(0, str(ext.parent.parent / "guard_hook.ts"))
        return {
            "pi_engine": {
                "tools": pi_engine_registry.catalog(config),
                "skills": pi_engine_config.load_skills(config),
                "extensions": exts,
            }
        }

    def _start_engine_run(
        self,
        record: PiSessionRecord,
        run_id: str,
        config: EngineConfig,
        model: Mapping[str, str],
        *, review_mode="off", reopen=False,
    ) -> RunReceipt:
        from . import demo_planning_authority as demo_choice

        workspace = EngineWorkspace(
            self.workspace_root,
            str(record.project_id),
            record.binding.study_context_id or "",
        )
        study = self._bound_study_context(record) or {}
        bound = (
            study.get("data_source")
            if record.data_source_authorization.status
            in {"confirmed", "legacy_confirmed"}
            else None
        )
        if isinstance(bound, Mapping) and bound.get("binding") == "evaluator_snapshot":
            raise PiCopilotError(
                "evaluator_snapshot_hosted_refused",
                "This data source is unavailable in Copilot.",
                status_code=403,
            )
        if not reopen and (cause := demo_choice.pi_choice_refusal(study)):
            raise PiCopilotError(
                demo_choice.PI_CHOICE_ERROR,
                demo_choice.PI_CHOICE_MESSAGE,
                status_code=409,
                details={"cause": cause},
            )
        pin = self._pi_method_pin(record, config, study)
        source = (
            {
                "path": bound["path"],
                "database": bound["database"],
                "format": bound.get("format") or "auto",
            }
            if isinstance(bound, Mapping)
            and bound.get("path")
            and bound.get("database")
            else {}
        )
        if source and (ref := study.get("demo_planning_authority_ref")):
            source[demo_choice.PI_CHOICE_BINDING] = (study["id"], ref)
        auth = record.data_source_authorization
        if source and not hosted.is_hosted() and auth.status == "confirmed":
            if auth.confirmed_at and auth.local_content:
                source["local_content"] = auth.local_content
        run, specs = (
            workspace.create_run(record.session_id, run_id, source, config, review_mode=review_mode, reopen=reopen),
            pi_engine_registry.all_tools(config),
        )
        try:
            tools_data.local_source_binding(run, write=not reopen, optional=True)
        except tools_data._LOCAL_ERRORS:
            raise PiCopilotError("pe_local_source_refused", "Confirmed local source unavailable.", status_code=409) from None
        if not reopen:
            identity = {"provider": model.get("provider"), "id": model.get("id")}
            engine_workspace.atomic_write(run.private_dir / RUN_MODEL_FILE, json.dumps(identity))
        receipt = RunReceipt(
            run,
            model,
            {s.name for s in specs},
            {s.name for s in specs if s.group in {"validators", "numeric_audit"}},
            reopen=reopen,
        )
        try:
            bind_pi_method_pin(run, pin, reopen=reopen)
        except review._INVALID as exc:
            raise PiCopilotError("skill_attachment_stale", "The saved method pin changed.", status_code=409) from exc
        receipt.method_pin = pin
        bind_publication_skills(receipt, settings.load_settings())
        return receipt

    def create_session(
        self,
        *,
        project_id: str,
        title: str = "EasyICU Copilot",
        agent_mode: str = "research",
        language: Optional[str] = None,
        thinking_level: str = DEFAULT_THINKING_LEVEL,
        study_context_id: Optional[str] = None,
        external_llm_opt_in: bool = False,
        research_provider: Optional[ResearchProviderBinding] = None,
    ) -> Dict[str, Any]:
        clean_project_id = str(project_id or "").strip()
        if not clean_project_id:
            raise PiCopilotError(
                "pi_project_binding_required",
                "Select or create an EasyICU research project before starting a Copilot conversation.",
                status_code=409,
            )
        selected_model_connection = research_provider or ResearchProviderBinding()
        self._provider_gate(
            external_llm_opt_in=external_llm_opt_in,
            provider=selected_model_connection.provider,
        )
        resolved_mode = "workspace" if agent_mode == "workspace" else "research"
        conversation_gateway = self._conversation_gateway_for_binding(
            selected_model_connection,
            unified=True,
            refresh_account=True,
        )
        account_model_params = self._account_model_params(
            selected_model_connection, selected_model_connection.model
        )
        install = conversation_gateway.installation_status()
        if not install.get("api_key_configured"):
            raise PiCopilotError(
                "pi_api_key_missing",
                "Set EASYICU_PI_API_KEY in the WebApp process environment.",
                status_code=503,
            )
        if not install.get("provider_connection_verified"):
            raise PiCopilotError(
                "pi_provider_setup_required",
                "Verify the Pi model service before starting a conversation.",
                status_code=503,
            )
        self._admit_new_work(gateway=conversation_gateway)
        context = self._resolve_project_context(
            project_id=clean_project_id,
            title=title,
            requested_study_context_id=study_context_id,
            confirm_initialization=True,
        )
        preferences = self.preferences.read()
        resolved_language = (
            preferences.interface_language
            if language is None
            else ("zh" if language == "zh" else "en")
        )
        # The effort level is the researcher's per-session choice (default
        # medium). Raw provider reasoning still never crosses the bridge: the
        # sidecar projects only reasoning markers and lifecycle times.
        resolved_thinking = resolve_thinking_level(thinking_level)
        session_id = f"pi_{secrets.token_hex(10)}"
        engine_workspace = EngineWorkspace(
            self.workspace_root, clean_project_id, str(context["id"])
        )
        engine_config = (
            pi_engine_config.study_config(engine_workspace, os.environ)
            if resolved_mode == "research"
            else EngineConfig()
        )
        binding = self._binding_for_context(
            context,
            run_id=self._latest_run_id(
                str(context.get("id")) if context else None,
                project_id=clean_project_id,
            ),
        )
        try:
            extension_activation = self.extension_registry.snapshot()
        except ExtensionRegistryError as exc:
            raise PiCopilotError(
                exc.code,
                exc.message,
                status_code=409,
                details=exc.details,
            ) from exc
        if not bool(settings.load_settings().get("mcp_tools_enabled", False)):
            extension_activation = ExtensionActivationSnapshot.build(
                revision=extension_activation.revision,
                skills=extension_activation.skills,
                mcp_servers=(),
            )
        default_skills = self._freeze_default_skills(
            clean_project_id, extension_activation, resolved_mode
        )
        state: Dict[str, Any] = {}
        record: Optional[PiSessionRecord] = None
        session_created = False
        with self._lock:
            self._opening_sessions += 1
        try:
            state = conversation_gateway.request(
                "session.create",
                {
                    "session_id": session_id,
                    "thinking_level": resolved_thinking,
                    "agent_mode": resolved_mode,
                    "language": resolved_language,
                    "extension_snapshot": extension_activation.model_dump(mode="json"),
                    "preferences": preferences.model_dump(),
                    **account_model_params,
                    **self._engine_session_params(engine_config),
                },
                timeout=30,
            )
            session_created = True
            record = PiSessionRecord(
                session_id=session_id,
                project_id=clean_project_id,
                pi_session_id=str(state.get("pi_session_id") or "") or None,
                pi_session_file=str(state.get("session_file") or "") or None,
                title=str(title or "EasyICU Copilot").strip()[:160]
                or "EasyICU Copilot",
                agent_mode=resolved_mode,
                language=resolved_language,
                thinking_level=resolved_thinking,
                external_llm_opt_in=external_llm_opt_in,
                credentialed_data_in_history=False,
                extension_activation=extension_activation,
                default_attached_skills=default_skills,
                draft_attached_skills=list(default_skills),
                preferences=preferences,
                research_provider=selected_model_connection,
                conversation_connection_sha256=self._conversation_connection_sha256(
                    conversation_gateway
                ),
                binding=binding,
                data_source_authorization=self._new_session_data_authorization(
                    context,
                    agent_mode=resolved_mode,
                ),
            )
            if engine_config.engine == "pi":
                pi_engine_config.save_config(
                    engine_workspace.session_settings(session_id), engine_config
                )
            from .session_storage import seal_journal

            seal_journal(conversation_gateway, record, initial=True)
            self._save_record(record)
        except Exception:
            if session_created:
                self._dispose_gateway_session(
                    conversation_gateway,
                    session_id=session_id,
                    session_file=str(state.get("session_file") or "") or None,
                )
            raise
        finally:
            with self._lock:
                self._opening_sessions = max(0, self._opening_sessions - 1)
        assert record is not None
        return {
            "ok": True,
            "session": self._public_session(record, gateway_state=state),
        }

    def _conversation_connection_sha256(self, gateway: Any) -> Optional[str]:
        return self.provider_store.conversation_connection_sha256(
            getattr(gateway, "environ", {}),
        )

    @staticmethod
    def _account_model_catalog(binding: ResearchProviderBinding) -> list[str]:
        try:
            return codex_account_sessions.discovered_models_for_binding(
                str(binding.account_session_sha256)
            )
        except codex_account_sessions.CodexAccountSessionError as exc:
            raise PiCopilotError(
                exc.code, "The saved account's models are unavailable.", status_code=409
            ) from exc

    def _account_model_params(
        self,
        binding: ResearchProviderBinding,
        model: str,
        models: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        if binding.provider != "codex":
            return {}
        catalog = self._account_model_catalog(binding) if models is None else models
        if model not in catalog:
            raise PiCopilotError(
                "pi_session_model_unavailable",
                "Choose a model discovered by this account.",
                status_code=422,
            )
        return {"model": model, "account_models": catalog}

    def _conversation_model_catalog(self, record: PiSessionRecord) -> list[str]:
        if not record.uses_unified_model_connection:
            raise PiCopilotError(
                "pi_session_connection_unpinned",
                "This conversation has no saved model connection.",
                status_code=409,
            )
        if record.research_provider.provider == "codex":
            return self._account_model_catalog(record.research_provider)
        fingerprint = record.conversation_connection_sha256
        if not fingerprint:
            raise PiCopilotError(
                "pi_session_connection_unpinned",
                "This conversation has no saved model connection.",
                status_code=409,
            )
        if fingerprint != self._conversation_connection_sha256(self.gateway):
            raise PiCopilotError(
                "pi_session_connection_changed",
                "The saved model connection has changed.",
                status_code=409,
            )
        config = self.provider_store.conversation_config(
            record.conversation_provider.model,
            connection_sha256=fingerprint,
        )
        return [
            model
            for model in discover_provider_models(config)
            if is_conversation_model(model)
        ]

    def conversation_models(
        self, session_id: str, *, project_id: str
    ) -> Dict[str, Any]:
        with self._lock:
            record = self._scoped_record(session_id, project_id=project_id)
            return {
                "models": self._conversation_model_catalog(record),
                "model_connection": record.conversation_provider.public_projection(),
            }

    @codex_account_sessions._timed("model_select_ms")
    def set_conversation_model(
        self, session_id: str, *, project_id: str, model: str
    ) -> Dict[str, Any]:
        """Select future conversation turns without changing scientific authority."""
        from .tools import require_copilot_data_clearance

        with self._lock:
            record = self._scoped_record(session_id, project_id=project_id)
            if (
                session_id in self._busy_sessions
                or session_id in self._dispatching_followups
                or record.active_message_job_id
            ):
                raise PiCopilotError(
                    "pi_session_busy",
                    "Wait for the current reply to finish before changing models.",
                    status_code=409,
                )
            models = self._conversation_model_catalog(record)
            if model not in models:
                raise PiCopilotError(
                    "pi_session_model_unavailable",
                    "Choose a model discovered by this connection.",
                    status_code=422,
                )
            candidate = record.model_copy(update={"conversation_model": model})
            require_copilot_data_clearance(
                ToolExecutionContext(
                    session=candidate,
                    data_handling=self._data_handling_for_session(candidate),
                )
            )
            previous = record.conversation_provider.model
            account_backed = record.research_provider.provider == "codex"
            replacement = model if account_backed and previous not in models else None
            state = self._ensure_open(record, account_models=models, open_model=replacement)
            if state.get("streaming"):
                raise PiCopilotError(
                    "pi_session_busy",
                    "Wait for the current reply to finish before changing models.",
                    status_code=409,
                )
            if previous != model:
                acknowledged_model = state.get("model")
                if replacement is None or not isinstance(acknowledged_model, Mapping) or acknowledged_model.get("id") != model:
                    state = self._conversation_gateway(record).request(
                        "session.set_model",
                        {
                            "session_id": session_id,
                            "model": model,
                            **({"account_models": models} if account_backed else {}),
                        },
                        timeout=10,
                    )
                    acknowledged_model = state.get("model")
                if account_backed and (
                    not isinstance(acknowledged_model, Mapping) or acknowledged_model.get("id") != model
                ):
                    raise PiCopilotError(
                        "pi_session_model_unavailable",
                        "EasyICU could not load the selected account model.",
                        status_code=502,
                        details={"reason_code": "account_model_switch_failed"},
                    )
                self._save_record(candidate, model_change=True)
                action_id = f"model_{secrets.token_hex(10)}"
                self.replay_store.record_host_action(
                    session_id=session_id,
                    project_id=project_id,
                    action_id=action_id,
                    action_code="conversation_model_changed",
                    status="done",
                )
                self.replay_store.append_event(
                    session_id=session_id,
                    project_id=project_id,
                    job_id=action_id,
                    event={
                        "type": "model_changed",
                        "previous_model": previous,
                        "model": model,
                    },
                )
            return {
                "ok": True,
                "session": self._public_session(candidate, gateway_state=state),
            }

    def _ensure_open(
        self,
        record: PiSessionRecord,
        *,
        transcript_cursor: Optional[str] = None,
        transcript_limit: int = 100,
        account_models: Optional[list[str]] = None,
        open_model: Optional[str] = None,
        reservation: Optional[ExitStack] = None,
    ) -> Dict[str, Any]:
        from .session_storage import reopen_session, seal_journal

        gateway = self._conversation_gateway(record)
        pin = {}
        if reservation is not None:
            pin = {"reservation": secrets.token_hex(16)}
            stopped = threading.Event()

            def renew() -> None:
                # Cover host work before delivery. The sidecar also protects in-flight turns.
                while not stopped.wait(15):
                    with suppress(OSError, PiCopilotError):
                        gateway.request("session.renew", pin, timeout=5)

            def release() -> None:
                stopped.set()
                with suppress(OSError, PiCopilotError):
                    gateway.request("session.release", pin, timeout=5)

            reservation.callback(release)
            threading.Thread(target=renew, daemon=True).start()
        state_params: Dict[str, Any] = {
            "session_id": record.session_id,
            "transcript_limit": max(1, min(200, int(transcript_limit))),
            **pin,
        }
        if transcript_cursor is not None:
            state_params["transcript_cursor"] = str(transcript_cursor)
        try:
            state = gateway.request("session.state", state_params, timeout=5)
        except PiCopilotError as exc:
            if exc.code != "pi_session_not_open":
                raise
        else:
            seal_journal(gateway, record, initial=True)
            return state
        config = self._engine_config_for_session(record)
        model_params = {"model": record.conversation_model} if record.conversation_model else {}
        if record.uses_unified_model_connection:
            model_params.update(self._account_model_params(
                record.research_provider, open_model or record.conversation_provider.model, account_models
            ))
        create_params = {
            "session_id": record.session_id,
            "session_file": record.pi_session_file,
            **pin,
            # model_params starts from the conversation model and, on an
            # account connection, validates it against the live catalog.
            **model_params,
            "thinking_level": resolve_thinking_level(record.thinking_level),
            "agent_mode": record.agent_mode,
            "language": record.language,
            "preferences": record.preferences.model_dump(),
            "extension_snapshot": record.extension_activation.model_dump(
                mode="json"
            ),
            **self._engine_session_params(config),
        }
        if record.pi_session_file is None and record.pi_session_id is None:
            opened = gateway.request("session.create", create_params, timeout=30)
        else:
            opened = reopen_session(
                gateway, state_params, create_params, record, self.workspace_root, config, self.replay_store,
            )
        if transcript_cursor is None and int(transcript_limit) == 100:
            return opened
        return gateway.request("session.state", state_params, timeout=5)

    def _binding_stale_details(
        self,
        binding: AuthorityBinding,
        *,
        project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if project_id:
            try:
                self.project_store.assert_matches(
                    project_id,
                    binding.study_context_id,
                )
            except PiCopilotError as exc:
                return {
                    "stale": True,
                    "reason": exc.code,
                    "project_id": project_id,
                }
        if not binding.study_context_id:
            try:
                active = study_contexts.get_active_context()
            except study_contexts.StudyContextError as exc:
                return {
                    "stale": True,
                    "reason": str(exc.detail.get("error") or "study_context_invalid"),
                }
            if active and active.get("id"):
                return {
                    "stale": True,
                    "reason": "authority_binding_available",
                    "mismatches": {
                        "study_context_id": {
                            "session": None,
                            "current": active.get("id"),
                        }
                    },
                }
            return {"stale": False}
        try:
            current = study_contexts.get_context(binding.study_context_id)
        except study_contexts.StudyContextError as exc:
            return {
                "stale": True,
                "reason": str(exc.detail.get("error") or "study_context_invalid"),
            }
        if current is None:
            return {"stale": True, "reason": "study_context_not_found"}
        current_revision = int(current.get("revision") or 0)
        current_job = (
            str(current.get("active_job_id")) if current.get("active_job_id") else None
        )
        current_run = self._latest_run_id(
            binding.study_context_id,
            project_id=project_id,
        )
        mismatches = {}
        if current_revision != binding.study_revision:
            mismatches["study_revision"] = {
                "session": binding.study_revision,
                "current": current_revision,
            }
        if current_job != binding.active_job_id:
            mismatches["active_job_id"] = {
                "session": binding.active_job_id,
                "current": current_job,
            }
        if current_run != binding.run_id:
            mismatches["run_id"] = {
                "session": binding.run_id,
                "current": current_run,
            }
        return {
            "stale": bool(mismatches),
            "reason": "authority_binding_changed" if mismatches else None,
            "mismatches": mismatches,
        }

    def _stale_details(self, record: PiSessionRecord) -> Dict[str, Any]:
        return self._binding_stale_details(
            record.binding,
            project_id=record.project_id,
        )

    def rebind_session(self, session_id: str, *, project_id: str) -> Dict[str, Any]:
        record = self._scoped_record(session_id, project_id=project_id)
        try:
            context = study_contexts.get_context(
                self.project_store.assert_matches(
                    project_id,
                    record.binding.study_context_id,
                )
            )
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "study_context_invalid"),
                "The session cannot rebind because its StudyContext is invalid.",
                status_code=409,
                details=exc.detail,
            ) from exc
        if record.binding.study_context_id and context is None:
            raise PiCopilotError(
                "study_context_not_found",
                "The session cannot rebind because its StudyContext no longer exists.",
                status_code=404,
            )
        record.binding = self._binding_for_context(
            context,
            run_id=self._latest_run_id(
                str(context.get("id")) if context else None,
                project_id=record.project_id,
            ),
        )
        if record.agent_mode == "research":
            prior_authorization = record.data_source_authorization
            current_source = self._session_source_reference(context or {})
            if (
                prior_authorization.status == "confirmed"
                and prior_authorization.source is not None
                and current_source is not None
                and prior_authorization.source.identity_sha256
                == current_source.identity_sha256
            ):
                record.data_source_authorization = prior_authorization.model_copy(
                    update={"source": current_source}
                )
            elif prior_authorization.status != "selection_in_progress":
                record.data_source_authorization = self._new_session_data_authorization(
                    context or {},
                    agent_mode=record.agent_mode,
                )
        self._save_record(record)
        state = self._ensure_open(record)
        return {
            "ok": True,
            "session": self._public_session(record, gateway_state=state),
            "rebound": True,
        }

    @staticmethod
    def _validated_regenerate_study_context_snapshot(
        record: PiSessionRecord,
        regenerate_target: Mapping[str, Any],
    ) -> tuple[str, Mapping[str, Any]]:
        """Validate one replay snapshot without changing persisted state."""

        snapshot = regenerate_target.get("study_context_snapshot")
        if not isinstance(snapshot, Mapping):
            raise PiCopilotError(
                "pi_regenerate_study_context_snapshot_missing",
                (
                    "This conversation turn has no authoritative StudyContext "
                    "snapshot, so EasyICU cannot safely replace its branch."
                ),
                status_code=409,
            )
        context_id = str(record.binding.study_context_id or "").strip()
        if not context_id:
            raise PiCopilotError(
                "pi_regenerate_study_context_snapshot_missing",
                "The conversation has no bound StudyContext to restore.",
                status_code=409,
            )
        return context_id, snapshot

    def _restore_regenerate_study_context(
        self,
        record: PiSessionRecord,
        regenerate_target: Mapping[str, Any],
    ) -> PiSessionRecord:
        """Rewind EasyICU scientific state before replacing a Pi branch."""

        context_id, snapshot = self._validated_regenerate_study_context_snapshot(
            record,
            regenerate_target,
        )
        try:
            restored = study_contexts.restore_turn_configuration_snapshot(
                context_id,
                snapshot,
                expected_revision=int(record.binding.study_revision),
            )
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(
                    exc.detail.get("error")
                    or "pi_regenerate_study_context_restore_failed"
                ),
                "EasyICU could not restore the scientific state for this conversation branch.",
                status_code=409,
                details=exc.detail,
            ) from exc

        record.binding = self._binding_for_context(
            restored,
            run_id=self._latest_run_id(
                context_id,
                project_id=record.project_id,
            ),
        )
        if record.agent_mode == "research":
            prior_authorization = record.data_source_authorization
            current_source = self._session_source_reference(restored)
            if (
                prior_authorization.status == "confirmed"
                and prior_authorization.source is not None
                and current_source is not None
                and prior_authorization.source.identity_sha256
                == current_source.identity_sha256
            ):
                record.data_source_authorization = prior_authorization.model_copy(
                    update={"source": current_source}
                )
            elif prior_authorization.status != "selection_in_progress":
                record.data_source_authorization = self._new_session_data_authorization(
                    restored,
                    agent_mode=record.agent_mode,
                )
        self._save_record(record)
        return record

    def get_registered_source_offer(
        self,
        session_id: str,
        *,
        project_id: str,
        database: str,
    ) -> Dict[str, Any]:
        record = self._scoped_record(session_id, project_id=project_id)
        self.project_store.assert_matches(project_id, record.binding.study_context_id)
        return registered_source_offer(record, database)

    def authorize_data_source(
        self,
        session_id: str,
        *,
        project_id: str,
        action: str,
        database: Optional[str] = None,
        source_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
        offer_sha256: Optional[str] = None,
        confirm_recommended_default: bool = False,
    ) -> Dict[str, Any]:
        """Confirm one path-free source choice before a research conversation."""

        record = self._scoped_record(session_id, project_id=project_id)
        if record.agent_mode != "research":
            raise PiCopilotError(
                "pi_session_data_source_authorization_not_required",
                "Workspace conversations do not use the research data-source gate.",
                status_code=409,
            )
        clean_action = str(action or "").strip()
        from .demo_planning_source import (
            ACTION as demo_planning_action,
            bind_demo_planning_source,
        )

        if clean_action not in {
            "reuse_project_source",
            "use_study_required_data",
            "use_registered_source",
            "begin_local_selection",
            "begin_full_data_selection",
            "confirm_selected_source",
            "cancel_local_selection",
            demo_planning_action,
        }:
            raise PiCopilotError(
                "pi_session_data_source_action_invalid",
                "Choose a supported data-source confirmation action.",
                status_code=422,
            )
        if confirm_recommended_default and clean_action != "use_registered_source":
            raise PiCopilotError(
                "pi_source_system_default_invalid",
                "Choose the current recommended registered export.",
                status_code=422,
            )
        if (
            clean_action != demo_planning_action
            and not confirm_recommended_default
            and (expected_revision is not None or offer_sha256 is not None)
        ):
            raise PiCopilotError(
                "pi_data_source_offer_not_allowed",
                "A planning-source offer belongs only to its displayed source choice.",
                status_code=422,
            )
        if clean_action == demo_planning_action and (
            database is not None or source_id is not None
        ):
            raise PiCopilotError(
                "pi_data_source_override_not_allowed",
                "This choice uses only the official Demo source already bound to the study.",
                status_code=422,
            )
        clean_database = str(database or "").strip()
        expected_database = None
        if clean_database:
            if clean_action not in {
                "begin_local_selection",
                "begin_full_data_selection",
                "use_registered_source",
            }:
                raise PiCopilotError(
                    "pi_data_source_database_not_allowed",
                    "A database may be supplied only for local or registered source selection.",
                    status_code=422,
                )
            try:
                profile = get_database_profile(clean_database)
            except KeyError as exc:
                raise PiCopilotError(
                    "pi_database_not_supported",
                    "Choose one exact supported ICU database.",
                    status_code=422,
                ) from exc
            if not profile.is_public and clean_action != "use_registered_source":
                raise PiCopilotError(
                    "pi_database_not_supported",
                    "Local selection requires a supported full-database family.",
                    status_code=422,
                )
            expected_database = profile.key
        context_id = self.project_store.assert_matches(
            project_id,
            record.binding.study_context_id,
        )
        try:
            context = study_contexts.get_context(context_id)
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "study_context_invalid"),
                "The project data source cannot be confirmed because its StudyContext is invalid.",
                status_code=409,
                details=exc.detail,
            ) from exc
        if context is None:
            raise PiCopilotError(
                "study_context_not_found",
                "The project data source cannot be confirmed because its StudyContext is missing.",
                status_code=404,
            )

        if clean_action == "use_registered_source":
            if confirm_recommended_default:
                validate_recommended_source_confirmation(
                    record,
                    database=clean_database,
                    source_id=source_id,
                    expected_revision=expected_revision,
                    offer_sha256=offer_sha256,
                )
            context = bind_offered_registered_source(
                record,
                context,
                database=clean_database,
                source_id=source_id,
                stale=self._stale_details(record),
            )
        elif clean_action == demo_planning_action:
            context = bind_demo_planning_source(
                record,
                context,
                expected_revision=expected_revision,
                offer_sha256=offer_sha256,
                stale=self._stale_details(record),
            )

        if clean_action == "cancel_local_selection":
            # Leaving the folder panel without a source ends the selection; the
            # session returns to the gate a new session has for this study.  A
            # data job the panel started still owns the selection it confirms.
            if record.data_source_authorization.status != "selection_in_progress":
                raise PiCopilotError(
                    "pi_session_local_selection_not_started",
                    "No local folder selection is open in this conversation.",
                    status_code=409,
                )
            if str(context.get("active_job_id") or "").strip():
                raise PiCopilotError(
                    "pi_session_local_selection_job_active",
                    "A data job for this study is still running; the folder selection stays open until it finishes.",
                    status_code=409,
                )
            record.data_source_authorization = self._new_session_data_authorization(
                context,
                agent_mode=record.agent_mode,
            )
            self._save_record(record)
            return {
                "ok": True,
                "session": self._public_session(record),
                "resource": None,
            }

        if clean_action in {"begin_local_selection", "begin_full_data_selection"}:
            extraction_scope = (
                "all_supported"
                if clean_action == "begin_full_data_selection"
                else "study_required"
            )
            record.data_source_authorization = PiSessionDataSourceAuthorization(
                status="selection_in_progress",
                reason="local_data_selection_required",
                confirmation_mode="select_local_source",
                extraction_scope=extraction_scope,
            )
            self._save_record(record)
            return {
                "ok": True,
                "session": self._public_session(record),
                "resource": extraction_workspace_resource(
                    context,
                    state="setup",
                    expected_database=expected_database,
                    entry_mode="source_binding",
                    extraction_scope=extraction_scope,
                ),
            }

        source = self._session_source_reference(context)
        if source is None:
            raise PiCopilotError(
                "pi_session_data_source_unavailable",
                "Select and validate a local data folder before confirming this conversation.",
                status_code=409,
            )
        if clean_action == "use_registered_source":
            self._confirm_bound_registered_source(
                record,
                context,
                source,
                selected_source_id=source_id,
                confirm_recommended_default=confirm_recommended_default,
            )
            return {
                "ok": True,
                "session": self._public_session(record),
                "resource": None,
            }
        if clean_action == demo_planning_action:
            record.binding = self._binding_for_context(
                context, run_id=record.binding.run_id
            )
            confirmation_mode = "reuse_project_source"
            extraction_scope = "study_required"
        elif clean_action == "confirm_selected_source":
            if record.data_source_authorization.status != "selection_in_progress":
                raise PiCopilotError(
                    "pi_session_local_selection_not_started",
                    "Start the local folder workflow before confirming its selected source.",
                    status_code=409,
                )
            record.binding = self._binding_for_context(
                context,
                run_id=self._latest_run_id(
                    str(context.get("id") or ""),
                    project_id=record.project_id,
                ),
            )
            confirmation_mode = "select_local_source"
            extraction_scope = record.data_source_authorization.extraction_scope
        else:
            stale = self._stale_details(record)
            if stale.get("stale"):
                raise PiCopilotError(
                    "pi_session_authority_stale",
                    "The project data source changed before confirmation. Refresh this conversation and choose again.",
                    status_code=409,
                    details=stale,
                )
            confirmation_mode = "reuse_project_source"
            extraction_scope = (
                "study_required"
                if clean_action == "use_study_required_data"
                else "reuse_prepared_full"
            )
        record.data_source_authorization = PiSessionDataSourceAuthorization(
            status="confirmed",
            reason=None,
            confirmation_mode=confirmation_mode,
            extraction_scope=extraction_scope,
            source=source,
            confirmed_at=utc_now(),
            local_content=tools_data.local_confirmation(context.get("data_source")),
        )
        self._save_record(record)
        return {
            "ok": True,
            "session": self._public_session(record),
            "resource": (
                extraction_workspace_resource(
                    context,
                    state="setup",
                    expected_database=source.database,
                    extraction_scope="all_supported",
                )
                if extraction_scope == "all_supported"
                else None
            ),
        }

    def _confirm_bound_registered_source(
        self,
        record: PiSessionRecord,
        context: Mapping[str, Any],
        source: PiSessionDataSourceReference,
        *,
        from_question: bool = False,
        selected_source_id: Optional[str] = None,
        confirm_recommended_default: bool = False,
    ) -> None:
        record.binding = self._binding_for_context(
            context, run_id=record.binding.run_id
        )
        default = record.data_source_authorization.question_source_default
        record.data_source_authorization = PiSessionDataSourceAuthorization(
            status="confirmed",
            confirmation_mode=(
                "resolved_from_question"
                if from_question
                else "select_registered_source"
            ),
            extraction_scope="study_required",
            source=source,
            confirmed_at=utc_now(),
            confirmation_source="system" if confirm_recommended_default else None,
            local_content=(
                tools_data.local_confirmation(context.get("data_source"))
                if not from_question and not confirm_recommended_default
                else None
            ),
            question_source_default=(
                default
                if default
                and default.recommended_option_id
                == str(selected_source_id or "").strip()
                else None
            ),
        )
        self._save_record(record)

    def _resolve_question_data_source(
        self, record: PiSessionRecord, question: str
    ) -> bool:
        registry = sources.load_registry(
            planning_metadata_only=True, registered_only=True
        )
        context = self._bound_study_context(record)
        offer = registered_sources_named_in_question(registry, question, study=context)
        record.data_source_authorization = record.data_source_authorization.model_copy(
            update={
                "question_source_choices": offer.choices,
                "question_source_default": offer.default,
            },
        )
        if len(offer.choices) != 1 or offer.default is not None:
            self._save_record(record)
            return False
        if not context:
            raise PiCopilotError(
                "study_context_not_found",
                "The project study could not be loaded.",
                status_code=409,
            )
        choice = offer.choices[0]
        updated = bind_offered_registered_source(
            record,
            context,
            database=choice.database,
            source_id=choice.source_id,
            stale=self._stale_details(record),
            question=question,
            registry=registry,
        )
        source = self._session_source_reference(updated)
        if source is None:
            raise PiCopilotError(
                "pi_session_data_source_unavailable",
                "The registered source could not be projected into session authority.",
                status_code=409,
            )
        self._confirm_bound_registered_source(
            record, updated, source, from_question=True
        )
        return True

    @staticmethod
    def _bound_study_context(record: PiSessionRecord) -> Optional[Mapping[str, Any]]:
        context_id = str(record.binding.study_context_id or "").strip()
        if not context_id:
            return None
        try:
            return study_contexts.get_context(context_id)
        except study_contexts.StudyContextError:
            return None

    def _registered_source_reference(
        self,
        context: Mapping[str, Any],
    ) -> Optional[PiSessionDataSourceReference]:
        """The study's source when its path is exactly a validated registered export."""

        source = context.get("data_source")
        source = source if isinstance(source, Mapping) else {}
        expected_path = str(source.get("path") or "").strip()
        registry = sources.load_registry()
        exact_registered_source = next(
            (
                row
                for row in (registry.get("sources") or [])
                if isinstance(row, Mapping)
                and bool(row.get("ok"))
                and str(row.get("path") or "").strip() == expected_path
            ),
            None,
        )
        if exact_registered_source is None:
            return None
        return self._session_source_reference(context)

    def _registered_source_identity(self, record: PiSessionRecord) -> Optional[str]:
        context = self._bound_study_context(record)
        reference = self._registered_source_reference(context) if context else None
        return reference.identity_sha256 if reference is not None else None

    def _end_selection_superseded_in_turn(
        self,
        record: PiSessionRecord,
        *,
        source_before: Optional[str],
    ) -> None:
        """End a folder selection that the conversation's own binding replaced.

        Opening the local folder panel holds the session in
        ``selection_in_progress`` so the panel can confirm what it binds.  When
        the researcher instead chooses a registered export in the conversation
        and the turn binds the study to it, the abandoned selection would hide
        that source's confirmation for good.  The session returns to the gate a
        new session has for this study: pending and naming the source, so the
        researcher's own confirmation still decides.
        """

        if (
            record.agent_mode != "research"
            or record.data_source_authorization.status != "selection_in_progress"
        ):
            return
        context = self._bound_study_context(record)
        reference = self._registered_source_reference(context) if context else None
        if reference is None or reference.identity_sha256 == source_before:
            return
        record.data_source_authorization = self._new_session_data_authorization(
            context,
            agent_mode=record.agent_mode,
        )

    def _confirm_registered_source_selected_in_turn(
        self,
        record: PiSessionRecord,
        *,
        user_message: str,
    ) -> None:
        """Project an explicit prepared-source choice into session authority.

        The StudyContext tool owns source binding.  This service owns the
        per-conversation data-access gate, so it reconciles the two only after
        the tool has persisted an exact path that still matches a validated
        registered export.
        """

        if (
            record.agent_mode != "research"
            or record.data_source_authorization.status == "confirmed"
            or not explicitly_confirms_easyicu_registered_source(user_message)
        ):
            return
        context = self._bound_study_context(record)
        if not context:
            return
        source_reference = self._registered_source_reference(context)
        if source_reference is None:
            return
        record.binding = self._binding_for_context(
            context,
            run_id=self._latest_run_id(
                str(record.binding.study_context_id or "").strip(),
                project_id=record.project_id,
            ),
        )
        record.data_source_authorization = PiSessionDataSourceAuthorization(
            status="confirmed",
            reason=None,
            confirmation_mode="reuse_project_source",
            source=source_reference,
            confirmed_at=utc_now(),
        )

    def _bind_registered_source_from_message(
        self,
        record: PiSessionRecord,
        *,
        source: Mapping[str, Any],
    ) -> PiSessionRecord:
        """Bind an exact registry path supplied by the user, before provider use."""

        context_id = str(record.binding.study_context_id or "").strip()
        if not context_id:
            raise PiCopilotError(
                "pi_message_study_context_required",
                "Create a research project before selecting its local data source.",
                status_code=409,
            )
        try:
            current = study_contexts.get_context(context_id)
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "study_context_invalid"),
                "The bound StudyContext could not be loaded.",
                status_code=409,
                details=exc.detail,
            ) from exc
        if not current:
            raise PiCopilotError(
                "study_context_not_found",
                "The bound StudyContext no longer exists.",
                status_code=409,
            )
        if current.get("active_job_id"):
            raise PiCopilotError(
                "study_context_active_job_conflict",
                "The local data source cannot change while its EasyICU job is active.",
                status_code=409,
            )
        source_path = str(source.get("path") or "").strip()
        database = str(source.get("database") or "").strip()
        if not source_path or not database or not bool(source.get("ok")):
            raise PiCopilotError(
                "pi_message_local_source_invalid",
                "The selected registry row is not a validated EasyICU data source.",
                status_code=409,
            )
        confirmations = dict(current.get("confirmations") or {})
        confirmations["extraction_completed"] = True
        try:
            updated = study_contexts.upsert_context(
                {
                    "id": context_id,
                    "data_source": {
                        "path": source_path,
                        "label": str(source.get("label") or "local EasyICU data")[:160],
                        "database": database,
                    },
                    "confirmations": confirmations,
                },
                active=True,
                expected_revision=int(current.get("revision") or 0),
                require_revision=True,
                lifecycle_write=False,
            )
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "study_context_update_blocked"),
                "The StudyContext owner rejected the local data-source binding.",
                status_code=409,
                details=exc.detail,
            ) from exc
        record.binding = self._binding_for_context(
            updated,
            run_id=self._latest_run_id(context_id, project_id=record.project_id),
        )
        source_reference = self._session_source_reference(updated)
        if source_reference is None:
            raise PiCopilotError(
                "pi_message_local_source_reference_unavailable",
                "The selected data source could not be projected into session authority.",
                status_code=409,
            )
        record.data_source_authorization = PiSessionDataSourceAuthorization(
            status="confirmed",
            reason=None,
            confirmation_mode="select_local_source",
            extraction_scope="reuse_prepared_full",
            source=source_reference,
            confirmed_at=utc_now(),
        )
        self._save_record(record)
        return record

    def _data_handling_for_session(self, record: PiSessionRecord) -> str:
        if record.research_provider.authentication_mode == "chatgpt_account":
            return "unspecified"
        from easyicu.research_agent.providers.client_trust import DataHandling

        if record.conversation_model:
            return self.provider_store.conversation_config(
                record.conversation_model,
                connection_sha256=str(record.conversation_connection_sha256 or ""),
            ).data_handling.value
        journal = getattr(self.provider_store, "declaration_path", None)
        if journal is not None and journal.exists():
            state = self.provider_store.declaration_status()
            running = getattr(self.gateway, "environ", {})
            connection = state["connection"]
            if not connection or any(
                running.get(f"EASYICU_PI_{key.upper()}") != value
                for key, value in connection.items()
            ):
                return "unspecified"
            # Clear/lapse takes effect even if a gateway still holds the last
            # projected value. A runtime snapshot cannot renew a declaration.
            return state["value"]
        # Read the running gateway's configuration, which apply_provider_config
        # updates atomically, rather than a possibly different saved endpoint.
        return DataHandling(
            getattr(self.gateway, "environ", {}).get(
                "EASYICU_PI_DATA_HANDLING",
                "unspecified",
            )
        ).value

    def followup_messages(self, session_id: str, *, project_id: str) -> Dict[str, Any]:
        self._scoped_record(session_id, project_id=project_id)
        return {"ok": True, "queue": self.followups.snapshot(session_id)}

    def cancel_followup(
        self, session_id: str, *, project_id: str, item_id: str
    ) -> Dict[str, Any]:
        self._scoped_record(session_id, project_id=project_id)
        with self._lock:
            self.followups.cancel(session_id, item_id)
        return self.followup_messages(session_id, project_id=project_id)

    def _cancel_pending_followups(
        self, session_id: str, *, error: str = "user_cancelled"
    ) -> bool:
        try:
            self.followups.cancel(session_id, error=error)
            return True
        except PiCopilotError:
            # The queue quarantines itself on write failure. A queue disk error
            # must never prevent stopping the already running conversation.
            return False

    def _schedule_followups(self, session_id: str, completed_job: jobs.Job) -> None:
        with self._lock:
            if session_id in self._dispatching_followups:
                return
        if not any(
            row.get("status") == "queued"
            for row in self.followups.snapshot(session_id)["items"]
        ):
            return

        def after_terminal() -> None:
            # The completing message still consumes capacity inside its runner.
            # Wait for JobManager's terminal transition before submitting another.
            while completed_job.status == "running":
                if self._closing.wait(0.02):
                    return
            if self._closing.is_set():
                return
            if completed_job.status == "done":
                self._drain_followups(session_id)
            else:
                self._cancel_pending_followups(session_id, error="previous_turn_failed")

        threading.Thread(
            target=after_terminal, name="pi-followup-delivery", daemon=True
        ).start()

    def _drain_followups(self, session_id: str) -> None:
        # Reserve this session only. Opening Pi or refreshing provider credentials
        # can wait on I/O and must not hold the service-wide lock.
        with self._lock:
            if (
                self._closing.is_set()
                or session_id in self._busy_sessions
                or session_id in self._dispatching_followups
            ):
                return
            token = object()
            self._dispatching_followups[session_id] = token
        submitted_job = None
        try:
            while (item := self.followups.take(session_id)) is not None:
                try:
                    record = self._scoped_record(
                        session_id, project_id=item["project_id"]
                    )
                    if record.binding.model_dump(mode="json") != item["binding"]:
                        raise PiCopilotError(
                            "pi_followup_binding_changed",
                            "Study state changed while this message was queued.",
                            status_code=409,
                        )
                    child = record.latest_research_job
                    if child is not None and child.state == "running":
                        raise PiCopilotError(
                            "pi_followup_research_running",
                            "Wait for the research task before resending this message.",
                            status_code=409,
                        )
                    submitted = self.send_message(
                        session_id,
                        project_id=item["project_id"],
                        message=item["message"],
                        message_origin="typed",
                        _followup_delivery=token,
                        review_mode="interactive",
                    )
                    submitted_job = jobs.MANAGER.get(submitted["job_id"])
                    self.followups.update(
                        item["id"], status="submitted", job_id=submitted["job_id"]
                    )
                    return
                except Exception as exc:
                    self.followups.update(
                        item["id"],
                        status="interrupted",
                        error=str(
                            getattr(exc, "code", "") or "pi_followup_delivery_failed"
                        ),
                    )
        except PiCopilotError:
            # Storage failure quarantines the queue and remains visible there.
            return
        finally:
            with self._lock:
                if self._dispatching_followups.get(session_id) is token:
                    self._dispatching_followups.pop(session_id, None)
            if submitted_job is not None:
                self._schedule_followups(session_id, submitted_job)

    def continue_reply(
        self,
        session_id: str,
        *,
        project_id: str,
        source_error_entry_id: str,
    ) -> Dict[str, Any]:
        from .reply_continuation import continue_reply

        return continue_reply(
            self,
            session_id,
            project_id=project_id,
            source_error_entry_id=source_error_entry_id,
        )

    def retry_unstarted_reply(
        self,
        session_id: str,
        *,
        project_id: str,
        source_error_entry_id: str,
    ) -> Dict[str, Any]:
        from .reply_continuation import retry_unstarted_reply

        return retry_unstarted_reply(
            self,
            session_id,
            project_id=project_id,
            source_error_entry_id=source_error_entry_id,
        )

    def send_message(self, session_id: str, **kwargs: Any) -> Dict[str, Any]:
        with ExitStack() as reservation:
            return self._send_message(session_id, reservation, **kwargs)

    def _send_message(
        self,
        session_id: str,
        reservation: ExitStack,
        *,
        project_id: str,
        message: str,
        allowed_actions: Iterable[str] = (),
        regenerate_user_entry_id: Optional[str] = None,
        regeneration_intent: Optional[str] = None,
        message_intent: Optional[str] = None,
        idea_source: Optional[Mapping[str, Any]] = None,
        message_origin: Optional[str] = None,
        queue_if_busy: bool = False,
        attached_skills: Optional[list] = None,
        mentions: Optional[list] = None,
        _followup_delivery: Optional[object] = None,
        review_mode="off",
    ) -> Dict[str, Any]:
        with self._lock:
            if (
                session_id in self._dispatching_followups
                and self._dispatching_followups[session_id] is not _followup_delivery
            ):
                raise PiCopilotError(
                    "pi_session_busy",
                    "This session is delivering a queued message.",
                    status_code=409,
                )
        record = self._scoped_record(session_id, project_id=project_id)
        opened_engine_config = self._engine_config_for_session(record)
        engine_config = opened_engine_config
        if record.agent_mode == "research":
            engine_workspace = EngineWorkspace(
                self.workspace_root,
                project_id,
                record.binding.study_context_id or "",
            )
            engine_config = (
                pi_engine_config.load_config(engine_workspace.settings_file)
                or opened_engine_config
            )
        engine_pi = engine_config.engine == "pi"
        prepared_model = record.conversation_provider.model
        self._provider_gate(
            external_llm_opt_in=record.external_llm_opt_in,
            provider=record.research_provider.provider,
        )
        from .plan_revision_intent import (
            exposure_arrangement_decision,
            is_analyse_both_reply,
            requested_candidate_run,
        )
        from .tools import require_copilot_data_clearance

        require_copilot_data_clearance(
            ToolExecutionContext(
                session=record,
                data_handling=self._data_handling_for_session(record),
                note_credentialed_history=lambda: self._note_credentialed_history(
                    record.session_id
                ),
            )
        )
        text = str(message or "").strip()
        if not text:
            raise PiCopilotError(
                "pi_message_required",
                "An EasyICU Copilot message is required.",
            )
        if len(text) > MAX_MESSAGE_CHARS:
            raise PiCopilotError(
                "pi_message_too_long",
                "The EasyICU Copilot message exceeds its bounded contract.",
                details={"max_chars": MAX_MESSAGE_CHARS},
            )
        if not regenerate_user_entry_id and (mentions or record.draft_mentions):
            self._validate_mentions(
                record, record.draft_mentions if mentions is None else mentions
            )
        prepared_input = prepare_user_message(
            text,
            registered_sources=sources.load_registry().get("sources") or [],
        )
        provider_text = prepared_input.provider_message
        if queue_if_busy:
            if (
                message_origin != "typed"
                or allowed_actions
                or message_intent
                or idea_source
                or regenerate_user_entry_id
                or attached_skills
                or record.draft_attached_skills
                or mentions
                or record.draft_mentions
            ):
                raise PiCopilotError(
                    "pi_followup_plain_message_required",
                    "Queue only a directly typed message without action grants or attachments.",
                    status_code=400,
                )
            with self._lock:
                if record.session_id in self._busy_sessions:
                    # Admission records text only, before any source mutation or
                    # inference. A queued approval cannot acquire future scope.
                    if explicitly_confirms_easyicu_registered_source(provider_text) or (
                        not engine_pi
                        and (
                            prepared_input.registered_source is not None
                            or is_analyse_both_reply(provider_text)
                            or infer_explicit_turn_actions(provider_text)
                        )
                    ):
                        raise PiCopilotError(
                            "pi_followup_action_requires_idle",
                            "Send action or approval requests after the current reply finishes.",
                            status_code=409,
                        )
                    item = self.followups.enqueue(
                        session_id=session_id,
                        project_id=project_id,
                        message=text,
                        binding=record.binding.model_dump(mode="json"),
                    )
                    return {
                        "ok": True,
                        "status": "queued",
                        "session_id": session_id,
                        "queue_item_id": item["id"],
                        "queue": self.followups.snapshot(session_id),
                    }
        stale = self._stale_details(record)
        if stale.get("stale"):
            raise PiCopilotError(
                "pi_session_authority_stale",
                (
                    "The EasyICU study/run binding changed after this Copilot session "
                    "was saved. Rebind before sending another message."
                ),
                status_code=409,
                details=stale,
            )
        # The study's registered source as this turn found it: a turn that
        # binds another one ends an abandoned folder selection.
        source_before_turn = self._registered_source_identity(record)
        resolve_question_source = (
            not engine_pi
            and record.agent_mode == "research"
            and record.data_source_authorization.status == "pending"
            and message_origin == "typed"
            and not regenerate_user_entry_id
            and _followup_delivery is None
            and prepared_input.registered_source is None
            and message_intent in {None, "implement_scientific_question"}
            and infer_research_entry_intent(provider_text)
            in {"implement_scientific_question", "data_first_entry"}
        )
        if not engine_pi and prepared_input.registered_source is not None:
            record = self._bind_registered_source_from_message(
                record,
                source=prepared_input.registered_source,
            )
        allowed_actions = () if engine_pi else allowed_actions
        requested_actions = frozenset(
            str(item).strip() for item in allowed_actions if str(item).strip()
        )
        inferred_actions = (
            frozenset() if engine_pi else infer_explicit_turn_actions(provider_text)
        )
        if message_origin == MODEL_OPTION_MESSAGE_ORIGIN:
            # The host marked this text as a clicked option the model wrote.
            # Text inference only proves what the model composed, not what
            # the user authored, so it cannot mint a privileged one-use grant;
            # the user types the authorization or uses a host-owned control.
            inferred_actions = inferred_actions - PRIVILEGED_ONE_SHOT_TURN_ACTIONS
        # D-P1-1: privileged one-use actions require backend text inference.
        # Ordinary actions keep union compatibility; privileged actions are
        # granted only from the backend inference so a tampered `full`-mode
        # client cannot pre-authorize a full run with chit-chat text.
        requested_actions = (
            (requested_actions | inferred_actions) - PRIVILEGED_ONE_SHOT_TURN_ACTIONS
        ) | (inferred_actions & PRIVILEGED_ONE_SHOT_TURN_ACTIONS)
        unknown_actions = sorted(requested_actions - ALLOWED_TURN_ACTIONS)
        if unknown_actions:
            raise PiCopilotError(
                "pi_action_unknown",
                "The message requested an unknown host action capability.",
                details={"actions": unknown_actions},
            )
        self._admit_new_work(
            gateway=self._conversation_gateway(record),
            exclude_session_id=record.session_id,
        )
        revision_run_id = ""
        exposure_decision = None
        exposure_confirmation = message_intent == "confirm_exposure_arrangement"
        typed_exposure_reply = (
            not message_intent
            and message_origin == "typed"
            and _followup_delivery is None
            and is_analyse_both_reply(provider_text)
        )
        if (
            not engine_pi
            and record.agent_mode == "research"
            and not regenerate_user_entry_id
            and (
                (not message_intent and message_origin == "typed")
                or (exposure_confirmation and message_origin == "host_prompt")
            )
            and (
                "provider_run" in inferred_actions
                or typed_exposure_reply
                or exposure_confirmation
            )
        ):
            candidate_workflow = build_project_workflow_projection(
                study_context_id=record.binding.study_context_id,
            )
            revision_run_id = requested_candidate_run(
                provider_text,
                message_origin=message_origin,
                projection=candidate_workflow,
            )
            if revision_run_id:
                message_intent = "request_candidate_plan_revision"
                if exposure_confirmation or typed_exposure_reply:
                    # B29: the researcher's card choice is recorded once, as a
                    # typed decision the revised plan is judged on.
                    exposure_decision = exposure_arrangement_decision(
                        provider_text,
                        projection=candidate_workflow,
                        source_run_id=revision_run_id,
                        message_origin=message_origin,
                    )
        host_exposure_replan = bool(
            exposure_decision and exposure_decision["option"] == "analyse_both"
        )
        if host_exposure_replan:
            requested_actions |= {"provider_run"}
        if exposure_confirmation and not revision_run_id:
            raise PiCopilotError(
                "plan_revision_source_changed",
                "The exposure arrangement changed. Review the current candidate.",
                status_code=409,
            )
        host_study_extraction = False
        if (
            not engine_pi
            and record.agent_mode == "research"
            and not regenerate_user_entry_id
            and not message_intent
            and "extract" in inferred_actions
        ):
            # B19: on the raw-source plan card the researcher's own sent turn
            # asked for this study's extraction; the host starts it before the
            # model turn instead of leaving the step to the model's tool choice.
            host_study_extraction = raw_demo_extraction_due(
                granted_actions=inferred_actions,
                message_origin=str(message_origin or ""),
                workflow=build_project_workflow_projection(
                    study_context_id=record.binding.study_context_id,
                ),
                study=self._bound_study_context(record) or {},
            )
            if host_study_extraction:
                message_intent = HOST_STUDY_EXTRACTION_INTENT
        opened_state = self._ensure_open(record, reservation=reservation)
        if (
            not engine_pi
            and record.agent_mode == "research"
            and not regenerate_user_entry_id
            and not message_intent
        ):
            workflow = build_project_workflow_projection(
                study_context_id=record.binding.study_context_id,
            )
            if workflow.workflow.current_stage == "idea":
                message_intent = infer_idea_mining_followup_intent(provider_text)
        if (
            not engine_pi
            and record.agent_mode == "research"
            and not regenerate_user_entry_id
            and not message_intent
            and int(opened_state.get("message_count") or 0) == 0
        ):
            workflow = build_project_workflow_projection(
                study_context_id=record.binding.study_context_id,
            )
            if workflow.workflow.current_stage == "idea":
                message_intent = infer_research_entry_intent(provider_text)
        if (
            not regenerate_user_entry_id
            and int(opened_state.get("message_count") or 0) == 0
            and _session_title_is_automatic(record.title)
        ):
            record.title = _first_message_session_title(provider_text)
            self._save_record(record)
        regenerate_target: Optional[Dict[str, Any]] = None
        regenerate_pi_context = False
        if regenerate_user_entry_id:
            regenerate_target = self._conversation_gateway(
                record,
                refresh_account=True,
            ).request(
                "session.regenerate.inspect",
                {
                    "session_id": record.session_id,
                    "user_entry_id": str(regenerate_user_entry_id),
                },
                timeout=30,
            )
            # Regenerating must re-run exactly what the user said, so a drifted
            # transcript is a conflict.  An explicit user edit is the opposite
            # operation: the text is meant to change, and the branch rewinds to
            # this turn so everything after it is replaced rather than appended.
            edited_regeneration_intents = {
                "user_edited_message",
                "replace_plan_response_preserve_study",
            }
            if (
                regeneration_intent not in edited_regeneration_intents
                and str(regenerate_target.get("message") or "").strip() != provider_text
            ):
                raise PiCopilotError(
                    "pi_regenerate_message_mismatch",
                    "The regenerate request no longer matches the active transcript.",
                    status_code=409,
                )
            # The context digest is checked in addition to the snapshot and rewind.
            regenerate_pi_context = engine_pi and regenerate_target.get("pi_turn_context_sha256")
            self._validated_regenerate_study_context_snapshot(record, regenerate_target)
            unchanged_message = (
                str(regenerate_target.get("message") or "").strip() == provider_text
            )
            if unchanged_message:
                # Read the original host metadata, not the retry request's
                # claim about who wrote the text. Legacy turns have no proof.
                message_origin = str(
                    regenerate_target.get("message_origin") or "unknown"
                )
            inferred_actions = (
                frozenset() if engine_pi else infer_explicit_turn_actions(provider_text)
            )
            if message_origin != "typed":
                inferred_actions = inferred_actions - PRIVILEGED_ONE_SHOT_TURN_ACTIONS
            requested_actions = (
                requested_actions - PRIVILEGED_ONE_SHOT_TURN_ACTIONS
            ) | (inferred_actions & PRIVILEGED_ONE_SHOT_TURN_ACTIONS)
        with self._lock:
            if (
                _followup_delivery is not None
                and self._dispatching_followups.get(record.session_id)
                is not _followup_delivery
            ):
                raise PiCopilotError(
                    "pi_followup_cancelled",
                    "The queued message was cancelled before delivery.",
                    status_code=409,
                )
            if record.session_id in self._busy_sessions or (
                record.session_id in self._dispatching_followups
                and self._dispatching_followups[record.session_id]
                is not _followup_delivery
            ):
                raise PiCopilotError(
                    "pi_session_busy",
                    "This EasyICU Copilot session already has an active message.",
                    status_code=409,
                )
            if (
                self._get_record(session_id).conversation_provider.model
                != prepared_model
            ):
                raise PiCopilotError(
                    "pi_session_model_changed",
                    "The conversation model changed. Send the message again.",
                    status_code=409,
                )
            record.draft_attached_skills = self._get_record(
                session_id
            ).draft_attached_skills
            record.draft_mentions = self._get_record(session_id).draft_mentions
            turn_skills, loaded_skills, turn_mentions, mention_context = (
                self._prepare_attached_skills(
                    record,
                    attached_skills,
                    regenerate_target,
                    mentions,
                    for_pi=engine_pi,
                )
            )
            if regenerate_pi_context and (
                not isinstance(mention_context, str)
                or hashlib.sha256(mention_context.encode()).hexdigest() != regenerate_pi_context
            ):
                raise PiCopilotError("pi_turn_context_stale", "Turn context changed.")
            if engine_pi:
                study = self._bound_study_context(record)
                historical = study
                if regenerate_target:
                    historical = regenerate_target["study_context_snapshot"].get("configuration")
                    if not isinstance(historical, Mapping):
                        raise PiCopilotError("study_turn_snapshot_configuration_invalid", "The saved study configuration is unavailable.", status_code=409)
                pin = self._pi_method_pin(record, engine_config, historical, turn_skills)
                if regeneration_intent == "replace_plan_response_preserve_study" and pin != self._pi_method_pin(record, engine_config, study, turn_skills):
                    raise PiCopilotError("skill_attachment_stale", "The saved method pin changed.", status_code=409)
            self._busy_sessions.add(record.session_id)

        start_gate = threading.Event()
        start_abort: Dict[str, str] = {}
        tool_context: Optional[ToolExecutionContext] = None
        source_resolved_from_question = False

        def runner(job: jobs.Job) -> Dict[str, Any]:
            # JobManager starts its thread immediately.  Hold the accepted job
            # until the synchronous branch restore and tool-authority snapshot
            # are ready; rejected busy/capacity requests never reach either
            # mutation.
            start_gate.wait()
            if start_abort:
                raise RuntimeError(
                    str(start_abort.get("error") or "pi_message_setup_failed")
                )
            with delivery_reservation:
                return run_message(job)

        def run_message(job: jobs.Job) -> Dict[str, Any]:
            active_tool_context = tool_context
            if active_tool_context is None:
                raise RuntimeError("pi_message_tool_context_missing")
            try:
                conversation_gateway = self._conversation_gateway(
                    record,
                    refresh_account=True,
                )
            except Exception:
                # The account or model connection failed before the turn
                # began; release the session so the next message can start.
                with self._lock:
                    self._busy_sessions.discard(record.session_id)
                raise
            with self._lock:
                self._active_message_jobs[record.session_id] = job.id

            started = self._get_record(record.session_id)
            started.active_message_job_id = job.id
            started.last_message_job_id = job.id
            started.last_turn_status = "running"
            started.conversation_updated_at = utc_now()
            started.last_turn_allowed_actions = sorted(requested_actions)
            self._save_record(started)
            revision_receipt = {"submitted": False}
            engine_model_usage = None

            def emit(event: Dict[str, Any]) -> None:
                nonlocal engine_model_usage
                if event.get("type") == "model_usage":
                    engine_model_usage = event.get("model_usage")
                    return
                if job.cancel_requested:
                    return
                from .projections import project_browser_pi_event

                browser_event = project_browser_pi_event(event)
                if browser_event is None:
                    return
                job.emit({"type": "pi_event", "event": browser_event})
                projected = project_pi_replay_event(browser_event)
                if projected is None:
                    return
                if (
                    projected.get("type") == "tool_end"
                    and projected.get("tool_name") == "easyicu_request_replan"
                    and projected.get("status") == "ok"
                    and not projected.get("is_error")
                    and projected.get("code") == "easyicu_full_run_submitted"
                    and projected.get("job_id")
                ):
                    revision_receipt["submitted"] = True
                self.replay_store.append_event(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job_id=job.id,
                    event=projected,
                )
                child_job_id = str(projected.get("job_id") or "").strip()
                if (
                    projected.get("type") == "tool_end"
                    and child_job_id
                    and projected.get("code")
                    in {
                        "easyicu_extraction_submitted",
                        "easyicu_demo_source_preparation_submitted",
                        "easyicu_run_submitted",
                        "easyicu_full_run_submitted",
                        "easyicu_report_repair_submitted",
                        TARGET_TRIAL_COMPILE_SUBMITTED,
                    }
                ):
                    self._watch_child_job_for_replay(
                        session_id=record.session_id,
                        project_id=str(record.project_id),
                        job_id=child_job_id,
                    )

            terminal_assistant = None
            engine_receipt = None
            engine_turn_status = "failed"
            unregister_engine_cancel = None
            try:
                if job.cancel_requested:
                    raise RuntimeError("pi_message_cancelled_before_delivery")
                run_state = opened_state
                if engine_config != opened_engine_config:
                    session_settings = engine_workspace.session_settings(
                        record.session_id
                    )
                    pi_engine_config.save_config(session_settings, engine_config)
                    try:
                        conversation_gateway.request(
                            "session.dispose",
                            {"session_id": record.session_id},
                            timeout=5,
                        )
                    except Exception:
                        pi_engine_config.save_config(
                            session_settings, opened_engine_config
                        )
                        raise
                    run_state = self._ensure_open(record)
                if regenerate_target is not None:
                    self.replay_store.supersede_from_turn_index(
                        session_id=record.session_id,
                        project_id=str(record.project_id),
                        turn_index=int(regenerate_target.get("turn_index") or 0),
                    )
                wording_history = self.replay_store.question_wording_context(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                )
                wording_origin = message_origin or "unknown"
                if regenerate_target is not None and unchanged_message:
                    wording_origin = str(
                        regenerate_target.get("message_origin") or "unknown"
                    )
                if (
                    message_intent == "advance_after_data_source_confirmation"
                    and not source_resolved_from_question
                ):
                    wording_origin = "host_transition"
                wording_turn = {
                    "text": provider_text
                    if wording_origin != "host_transition"
                    else "",
                    "message_origin": wording_origin,
                }
                active_tool_context.bind_question_wording_context(
                    [*wording_history["user_turns"], wording_turn],
                    wording_history["previous_reply"],
                )
                if (
                    not engine_pi
                    and message_intent == "advance_after_data_source_confirmation"
                ):
                    # The transition's own text is the host's. A quick answer
                    # may restate only the researcher's saved question.
                    active_tool_context.quick_question = (
                        self._transition_quick_question(active_tool_context)
                        if regenerate_target is None
                        else ""
                    )
                    active_tool_context.quick_question_offered = True
                self.replay_store.start_turn(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job_id=job.id,
                    allowed_actions=sorted(requested_actions),
                    user_message=wording_turn["text"],
                    message_origin=wording_origin,
                    attached_skills=turn_skills,
                    mentioned_objects=turn_mentions,
                )
                job.emit(
                    {
                        "type": "pi_session",
                        "session_id": record.session_id,
                        "allowed_actions": sorted(requested_actions),
                    }
                )
                method = (
                    "session.regenerate"
                    if regenerate_target is not None
                    else "session.prompt"
                )
                params = {
                    "session_id": record.session_id,
                    "message": provider_text,
                    "message_origin": message_origin or "unknown",
                }
                if engine_pi and mention_context:
                    params["turn_context"] = mention_context
                if loaded_skills and not engine_pi:
                    params["attached_skill_context"] = loaded_skills
                if turn_mentions and not engine_pi:
                    params["mentioned_objects"] = mention_context
                if idea_source and not engine_pi:
                    params["idea_source"] = dict(idea_source)
                if message_intent and not engine_pi:
                    params[
                        "turn_intent" if regenerate_target is not None else "intent"
                    ] = str(message_intent)
                if regenerate_target is not None:
                    params["user_entry_id"] = str(regenerate_user_entry_id)
                    if regeneration_intent:
                        params["intent"] = str(regeneration_intent)
                elif (
                    not engine_pi
                    and message_intent == "advance_after_data_source_confirmation"
                    and active_tool_context.quick_question
                ):
                    params["quick_question"] = active_tool_context.quick_question
                require_copilot_data_clearance(active_tool_context)
                if job.cancel_requested:
                    raise RuntimeError("pi_message_cancelled_before_delivery")
                if engine_pi:
                    active_tool_context.assert_authority_fresh()
                    model = run_state.get("model")
                    engine_receipt = self._start_engine_run(
                        active_tool_context.session,
                        job.id,
                        engine_config,
                        model if isinstance(model, Mapping) else {},
                        review_mode=review_mode,
                    )
                    active_tool_context.pi_engine_receipt = engine_receipt
                    if review_mode == "interactive":

                        def park_review(tool, call_id, live, release):
                            folder = engine_receipt.run.private_dir
                            card = review.pending(folder, after=review.time()) or {}
                            if card.get("tool") != tool or "digest" not in card:
                                return False

                            def refuse():
                                with self._lock:
                                    if job.id not in self._engine_reviews:
                                        review.transact(engine_receipt.run, decision={"action": "cancel", "digest": card["digest"]})
                                return False

                            try:
                                state = conversation_gateway.request(
                                    "session.state", {"session_id": record.session_id}, timeout=5,
                                )
                                messages = project_transcript(state.get("transcript"))
                                _check_projection_privacy(messages)
                                with suppress(PiCopilotError):
                                    binding = conversation_gateway.request("session.review", {
                                        "session_id": record.session_id, "run_id": job.id,
                                        "tool": tool, "call_id": call_id,
                                    }, timeout=5)
                                    messages.insert(0, {"review_binding": binding})
                            except (OSError, PiCopilotError):
                                return refuse()
                            with self._lock:
                                if job.id in self._engine_reviews or job.cancel_requested:
                                    return refuse()
                                digest = review.save_provider_context(
                                    folder, messages, call_id
                                )
                                if not digest:
                                    return refuse()
                                from .session_storage import seal_journal

                                try:
                                    seal_journal(conversation_gateway, record)
                                    engine_receipt.finish("paused")
                                except (*review._INVALID, PiCopilotError):
                                    return refuse()
                                self._engine_reviews[job.id] = (
                                    engine_receipt, active_tool_context, digest,
                                    lambda: live() and not job.cancel_requested, release,
                                )
                                return True

                        active_tool_context.review_gate = park_review
                    params["run_pids_file"] = str(
                        pi_engine_cancel.pids_file(engine_receipt.run.workspace)
                    )
                    params["run_receipt_path"] = str(
                        engine_receipt.run.workspace / RECEIPT_FILE
                    )
                    params["bound_db"] = engine_receipt.run.source.get("database", "")
                    keys = {"include": [], "exclude": []}
                    for kind, verdict in product_files.delivery_requests(text).items():
                        if verdict is product_files.DeliveryRequest.REQUESTED:
                            keys["include"].append(kind)
                        elif verdict is product_files.DeliveryRequest.NOT_REQUESTED:
                            keys["exclude"].append(kind)
                    if any(keys.values()):
                        params["requested_deliverables"] = keys
                    if engine_receipt.method_pin:
                        from .projections import project_study_setup_receipt

                        setup = project_study_setup_receipt(self._bound_study_context(record))
                        source = setup.configuration["data_source"]
                        if digest := source.pop("path_digest", None):
                            source["path_hash"] = digest[:16]
                        params["method_pin"] = dict(engine_receipt.method_pin, snapshot={
                            "schema_version": "easyicu.pi-turn-study-snapshot/1",
                            "study_context_id": setup.study_context_id,
                            "source_revision": setup.revision,
                            "configuration": setup.configuration,
                        })
                    extra = hosted.data_roots() if hosted.is_hosted() else ()
                    params.update(_hg.run_guard_params(engine_receipt.run, extra))

                    def cancel_engine_turn() -> None:
                        nonlocal engine_receipt
                        active_tool_context.invalidate_authority("pi_message_cancelled")
                        with self._lock:
                            if paused := self._engine_reviews.pop(job.id, None):
                                if job.cancel_reason == "server_shutdown":
                                    with suppress(ValueError):
                                        engine_receipt.read_paused()
                                        engine_receipt = None
                                        return
                                paused[-1](review.CANCELLED)

                        def _abort() -> None:
                            try:
                                conversation_gateway.request(
                                    "session.abort",
                                    {"session_id": record.session_id},
                                    timeout=15,
                                )
                            except (OSError, PiCopilotError):
                                pass

                        pi_engine_cancel.cancel_run(
                            engine_receipt.run.workspace, on_abort=_abort
                        )

                    unregister_engine_cancel = job.register_cancel_callback(
                        cancel_engine_turn
                    )
                elif host_study_extraction:
                    params["host_receipt"] = submit_host_study_extraction(
                        active_tool_context,
                        call_id=f"host-study-extraction-{job.id}",
                        emit=emit,
                    )
                elif host_exposure_replan:
                    params["host_receipt"] = submit_host_turn_tool(
                        "easyicu_request_replan",
                        {
                            "strategy": "fresh",
                            "reason": "Apply the exposure arrangement.",
                        },
                        active_tool_context,
                        call_id=f"host-exposure-replan-{job.id}",
                        emit=emit,
                    )
                if engine_pi and job.cancel_requested:
                    raise RuntimeError("pi_message_cancelled_before_delivery")
                state = conversation_gateway.request(
                    method,
                    params,
                    timeout=COPILOT_MESSAGE_TIMEOUT_SECONDS,
                    event_sink=emit,
                    tool_context=active_tool_context,
                )
                engine_model_usage = state.get("model_usage", engine_model_usage)
                if not job.cancel_requested:
                    self._finish_quick_reading_repair(
                        active_tool_context, message_job_id=job.id
                    )
                if (
                    revision_run_id
                    and not job.cancel_requested
                    and not revision_receipt["submitted"]
                ):
                    raise RuntimeError("pi_plan_revision_not_submitted")
                refreshed = self._get_record(record.session_id)
                refreshed.pi_session_id = (
                    str(state.get("pi_session_id") or "") or refreshed.pi_session_id
                )
                refreshed.pi_session_file = (
                    str(state.get("session_file") or "") or refreshed.pi_session_file
                )
                # TA36: on the Pi engine, message text never confirms a
                # source; only the host-issued confirmation action does.
                if not engine_pi and not resolve_question_source:
                    self._confirm_registered_source_selected_in_turn(
                        refreshed, user_message=provider_text
                    )
                self._end_selection_superseded_in_turn(
                    refreshed,
                    source_before=source_before_turn,
                )
                refreshed.last_message_job_id = job.id
                refreshed.active_message_job_id = job.id
                refreshed.last_turn_status = "running"
                self._save_record(refreshed)
                transcript = state.get("transcript")
                if isinstance(transcript, list):
                    terminal_assistant = next(
                        (
                            row
                            for row in reversed(transcript)
                            if isinstance(row, dict) and row.get("role") == "assistant"
                        ),
                        None,
                    )
                    if (
                        isinstance(terminal_assistant, dict)
                        and terminal_assistant.get("stop_reason") == "error"
                    ):
                        raise RuntimeError(
                            str(
                                terminal_assistant.get("error_code")
                                or "pi_model_provider_error"
                            )
                        )
                from .session_storage import seal_journal

                # Seal before the host commit; a sealed turn without a replay
                # receipt is reconciled as interrupted, never discarded.
                seal_journal(conversation_gateway, refreshed)
                refreshed.active_message_job_id = None
                refreshed.last_turn_status = (
                    "cancelled" if job.cancel_requested else "done"
                )
                self._save_record(refreshed)
                visible_reply = (
                    project_transcript([terminal_assistant])
                    if terminal_assistant
                    else []
                )
                assistant_reply = "\n".join(
                    str(part.get("text") or "")
                    for row in visible_reply
                    for part in row.get("content", [])
                    if isinstance(part, Mapping) and part.get("type") == "text"
                )[:8192]
                try:
                    reject_sensitive_message(assistant_reply)
                except PiCopilotError:
                    assistant_reply = ""
                self.replay_store.finish_turn(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job_id=job.id,
                    status="cancelled" if job.cancel_requested else "done",
                    assistant_reply=assistant_reply,
                    assistant_entry_id=str(
                        (terminal_assistant or {}).get("entry_id") or ""
                    )
                    or None,
                )
                engine_turn_status = "done"
                return {
                    "session": self._public_session(refreshed, gateway_state=state),
                    "message_status": "aborted" if job.cancel_requested else "done",
                }
            finally:
                if unregister_engine_cancel is not None:
                    unregister_engine_cancel()
                terminal = record
                try:
                    terminal = self._get_record(record.session_id)
                    if terminal.active_message_job_id == job.id:
                        terminal.active_message_job_id = None
                        terminal.last_turn_status = (
                            "cancelled" if job.cancel_requested else "failed"
                        )
                        self._save_record(terminal)
                        self.replay_store.finish_turn(
                            session_id=record.session_id,
                            project_id=str(record.project_id),
                            job_id=job.id,
                            status=terminal.last_turn_status,
                            assistant_entry_id=str(
                                (terminal_assistant or {}).get("entry_id") or ""
                            )
                            or None,
                        )
                except PiCopilotError:
                    pass
                delivery_reservation.close()
                pending_retirement = False
                with self._lock:
                    self._engine_reviews.pop(job.id, None)
                    if self._active_message_jobs.get(record.session_id) == job.id:
                        self._active_message_jobs.pop(record.session_id, None)
                    self._busy_sessions.discard(record.session_id)
                    pending_retirement = record.session_id in self._pending_retirements
                if pending_retirement:
                    self._flush_pending_retirement(record.session_id)
                if pending_retirement or job.cancel_requested:
                    self._cancel_pending_followups(
                        record.session_id, error="turn_stopped"
                    )
                elif terminal.last_turn_status == "done":
                    self._schedule_followups(record.session_id, job)
                else:
                    self._cancel_pending_followups(
                        record.session_id, error="previous_turn_failed"
                    )
                if engine_receipt is not None:
                    pi_engine_cancel.clear_run(engine_receipt.run.workspace)
                    engine_receipt.finish(
                        "cancelled" if job.cancel_requested else engine_turn_status,
                        model_usage=engine_model_usage,
                    )

        try:
            with self._lock:
                if (
                    _followup_delivery is not None
                    and self._dispatching_followups.get(record.session_id)
                    is not _followup_delivery
                ):
                    raise PiCopilotError(
                        "pi_followup_cancelled",
                        "The queued message was cancelled before submission.",
                        status_code=409,
                    )
                job = jobs.MANAGER.submit("pi-copilot-message", runner)
                self._active_message_jobs[record.session_id] = job.id
        except jobs.JobCapacityError as exc:
            with self._lock:
                self._busy_sessions.discard(record.session_id)
            raise PiCopilotError(
                "job_capacity_reached",
                "EasyICU cannot start another Pi message job right now.",
                status_code=429,
                details={
                    "max_running": exc.max_running,
                    "running": exc.running,
                },
            ) from exc
        except Exception:
            with self._lock:
                self._busy_sessions.discard(record.session_id)
            raise
        try:
            if resolve_question_source:
                source_resolved_from_question = self._resolve_question_data_source(
                    record, provider_text
                )
                if source_resolved_from_question:
                    message_intent = "advance_after_data_source_confirmation"
            if (
                regenerate_target is not None
                and regeneration_intent != "replace_plan_response_preserve_study"
            ):
                record = self._restore_regenerate_study_context(
                    record,
                    regenerate_target,
                )
            from easyicu.webserver.research_multi_actions import (
                propose as propose_multi_database,
            )

            # Confirm an already bound export after turn validation and before
            # taking the tool-authority snapshot used by the provider turn.
            # Legacy engine only (TA36): Pi text has no source authority.
            if not engine_pi and not resolve_question_source:
                self._confirm_registered_source_selected_in_turn(
                    record, user_message=provider_text
                )
            self._end_selection_superseded_in_turn(
                record,
                source_before=source_before_turn,
            )
            tool_context = ToolExecutionContext(
                quick_answer_submit=lambda context, reading: self._submit_quick_answer(
                    context,
                    reading,
                    message_job_id=job.id,
                ),
                session=self._apply_turn_skills(
                    record, turn_skills, turn_mentions
                ).model_copy(deep=True),
                data_handling=self._data_handling_for_session(record),
                note_credentialed_history=lambda: self._note_credentialed_history(
                    record.session_id
                ),
                propose_multi_database=lambda request: propose_multi_database(
                    self, request, _message_job_id=job.id
                ),
                confirm_plan_decision=lambda **kwargs: self.confirm_plan_decision(
                    record.session_id,
                    project_id=str(record.project_id or ""),
                    expected_revision=int(record.binding.study_revision or 0),
                    run_id=str(record.binding.run_id or ""),
                    **kwargs,
                ),
                expected_replan_source_run_id=revision_run_id,
                expected_exposure_decision=exposure_decision,
                message_origin=message_origin or "unknown",
                user_message=text,
                idea_source=idea_source,
                allowed_actions=requested_actions,
                authority_validator=lambda binding: self._binding_stale_details(
                    binding,
                    project_id=record.project_id,
                ),
                workspace=self.workspace,
                runtime_qa_store=self.runtime_qa,
                extension_registry=self.extension_registry,
            )
        except Exception as exc:
            start_abort["error"] = str(
                getattr(exc, "code", "") or "pi_message_setup_failed"
            )
            with self._lock:
                self._busy_sessions.discard(record.session_id)
                if self._active_message_jobs.get(record.session_id) == job.id:
                    self._active_message_jobs.pop(record.session_id, None)
            start_gate.set()
            raise
        delivery_reservation = reservation.pop_all()
        start_gate.set()
        return {
            "ok": True,
            "job_id": job.id,
            "kind": job.kind,
            "status": job.status,
            "session_id": record.session_id,
        }

    def _note_research_job(
        self,
        session_id: str,
        job: Optional[Mapping[str, Any]] = None,
        *,
        stopped: Optional[PiSessionResearchJob] = None,
    ) -> None:
        """Keep the rail state of this conversation's latest research job.

        ``job`` is a ``project_job`` projection; ``stopped`` is a running
        note whose job this process no longer runs.  Only this field of the
        stored record changes, in place.
        """

        if job and job.get("recovered") is True and job.get("result_omitted") is True:
            record = self._get_record(session_id)
            replay = self.replay_store.snapshot(
                session_id=session_id,
                project_id=str(record.project_id),
            )
            archived = next(
                (
                    item
                    for item in replay.get("child_jobs", [])
                    if isinstance(item, Mapping)
                    and item.get("job_id") == job.get("job_id")
                    and item.get("result_omitted") is not True
                    and item.get("status") in {"done", "failed", "cancelled"}
                ),
                None,
            )
            if archived is not None:
                job = archived
            elif (
                record.latest_research_job
                and record.latest_research_job.job_id == job.get("job_id")
            ):
                if record.latest_research_job.state != "running":
                    return
                stopped = record.latest_research_job
            else:
                # A runner's terminal receipt does not prove a scientific
                # result or that a pending human review has been satisfied.
                job = {**job, "status": "failed"}
        if stopped is not None:
            noted: Optional[PiSessionResearchJob] = stopped.model_copy(
                update={"state": "stopped", "at": utc_now()}
            )
        else:
            job = job or {}
            state = research_job_state(job)
            job_id = str(job.get("job_id") or "").strip()
            started_at = research_job_state_at(job, "running")
            at = research_job_state_at(job, state)
            noted = (
                PiSessionResearchJob(
                    job_id=job_id[:160], state=state, started_at=started_at, at=at
                )
                if job_id and started_at and at
                else None
            )
        if noted is None:
            return
        with self._lock:
            rows = self._read_records()
            row = next((item for item in rows if item.session_id == session_id), None)
            if row is None:
                return
            kept = later_research_job(row.latest_research_job, noted)
            if kept == row.latest_research_job:
                return
            row.latest_research_job = kept
            row.updated_at = utc_now()
            self._write_records(rows)

    def _rail_status(self, record: PiSessionRecord) -> Optional[str]:
        def job_is_running(job_id: str) -> bool:
            job = jobs.MANAGER.get(job_id)
            return job is not None and job.status == "running"

        return session_rail_status(record, job_is_running=job_is_running)

    def _decision_records(
        self, record: PiSessionRecord, child_jobs: Sequence[Mapping[str, Any]]
    ) -> list[Dict[str, Any]]:
        """The conversation's decision records, from the owners that keep them."""

        turns = self.replay_store.host_action_turns(
            session_id=record.session_id, project_id=str(record.project_id)
        )
        receipts = provider_recovery_receipts(
            study_context_id=record.binding.study_context_id,
            job_ids=conversation_job_ids(turns, child_jobs),
        )
        return project_decision_records(
            host_action_turns=turns,
            data_source_authorization=record.data_source_authorization.model_dump(
                mode="json"
            ),
            recovery_receipts=receipts,
            study=self._decision_study(record.binding.study_context_id),
        )

    @staticmethod
    def _decision_study(study_context_id: Optional[str]) -> Mapping[str, Any]:
        # An unbound conversation, or one whose study was removed, has no
        # study-owned decision; it must still load.
        if not study_context_id:
            return {}
        try:
            return study_contexts.get_context(study_context_id) or {}
        except study_contexts.StudyContextError:
            return {}

    def _watch_child_job_for_replay(
        self,
        *,
        session_id: str,
        project_id: str,
        job_id: str,
    ) -> None:
        """Archive one bounded child-job projection even if the tab closes."""

        watcher_key = (session_id, job_id)
        with self._lock:
            if watcher_key in self._replay_child_watchers:
                return
            self._replay_child_watchers.add(watcher_key)

        def watch() -> None:
            missing_deadline = time.monotonic() + 5
            try:
                while True:
                    child = jobs.MANAGER.get(job_id)
                    if child is None:
                        if time.monotonic() >= missing_deadline:
                            return
                        time.sleep(0.1)
                        continue
                    if child.status in {"done", "failed", "cancelled"}:
                        self.replay_store.finish_host_actions_for_child_job(
                            session_id=session_id,
                            project_id=project_id,
                            child_job_id=job_id,
                            status=child.status,
                        )
                        projected = project_job(child.snapshot())
                        self.replay_store.archive_child_job(
                            session_id=session_id,
                            project_id=project_id,
                            job=projected,
                        )
                        self._note_research_job(session_id, projected)
                        return
                    time.sleep(0.2)
            except PiCopilotError:
                return
            finally:
                with self._lock:
                    self._replay_child_watchers.discard(watcher_key)

        threading.Thread(
            target=watch,
            name=f"pi-replay-{job_id[:24]}",
            daemon=True,
        ).start()

    def record_host_action(
        self,
        session_id: str,
        *,
        project_id: str,
        action_code: str,
        action_key: str,
        child_job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Bind one explicit host-UI action to the durable conversation replay.

        A job-starting action is recorded by the host in the request that
        starts its job (``webserver.host_action_jobs``).  For one, this returns
        the row the host wrote, so a cached page cannot add a second row under
        a key of its own.
        """

        action = str(action_code or "").strip()
        if action in HOST_ACTION_JOB_KINDS:
            record = self._scoped_record(session_id, project_id=project_id)
            child_id = str(child_job_id or "").strip()
            row = next(
                (
                    turn
                    for turn in reversed(
                        self.replay_store.host_action_turns(
                            session_id=record.session_id,
                            project_id=str(record.project_id),
                        )
                    )
                    if child_id and turn.get("child_job_id") == child_id
                ),
                None,
            )
            if row is None:
                raise PiCopilotError(
                    "host_action_server_recorded",
                    "EasyICU records this action when it starts its job.",
                    status_code=409,
                )
            return {"ok": True, "host_action": row}
        return self._record_host_action(
            session_id,
            project_id=project_id,
            action_code=action,
            action_key=action_key,
            child_job_id=child_job_id,
        )

    def record_job_host_action(
        self,
        session_id: str,
        *,
        project_id: str,
        action_code: str,
        action_key: str,
        child_job_id: str,
    ) -> Dict[str, Any]:
        """Record a job-starting host action for the host that started its job."""

        if str(action_code or "").strip() not in HOST_ACTION_JOB_KINDS:
            raise PiCopilotError(
                "pi_host_action_unsupported",
                "This host conversation action does not start a job.",
                status_code=400,
            )
        return self._record_host_action(
            session_id,
            project_id=project_id,
            action_code=action_code,
            action_key=action_key,
            child_job_id=child_job_id,
        )

    def host_action_session(
        self, session_id: str, *, project_id: str, study_context_id: str
    ) -> None:
        """Refuse a conversation that is not this project's, bound to the study."""

        record = self._scoped_record(session_id, project_id=project_id)
        if record.binding.study_context_id != str(study_context_id or "").strip():
            raise PiCopilotError(
                "host_action_study_mismatch",
                "This conversation is bound to a different study.",
                status_code=409,
                details={"session_id": record.session_id},
            )

    def host_action_research_provider(
        self, session_id: str, *, project_id: str, study_context_id: str
    ) -> ResearchProviderBinding:
        """The research model a host decision of this conversation runs on."""

        self.host_action_session(
            session_id, project_id=project_id, study_context_id=study_context_id
        )
        return self._scoped_record(session_id, project_id=project_id).research_provider

    @property
    def result_followup_database_owner(self):
        from easyicu.webserver.research_multi_followup import RegisteredDatabaseOwner

        return RegisteredDatabaseOwner()

    def compile_target_trial_proposal(
        self,
        session_id: str,
        *,
        project_id: str,
        study_context_id: str,
        expected_revision: int,
        proposal_sha256: str,
    ) -> Dict[str, Any]:
        record = self._scoped_record(session_id, project_id=project_id)
        self.host_action_session(
            session_id, project_id=project_id, study_context_id=study_context_id
        )
        from .tools import (
            _data_source_confirmation_block,
            require_copilot_data_clearance,
        )

        context = ToolExecutionContext(
            session=record,
            data_handling=self._data_handling_for_session(record),
            note_credentialed_history=lambda: self._note_credentialed_history(
                record.session_id
            ),
        )
        if _data_source_confirmation_block(context) is not None:
            raise PiCopilotError(
                "pi_session_data_source_confirmation_required",
                "Confirm the study data source before compiling the target trial.",
                status_code=409,
            )
        require_copilot_data_clearance(context)
        try:
            return target_trial_card.compile_target_trial_proposal(
                study_context_id,
                expected_revision=expected_revision,
                proposal_sha256=proposal_sha256,
            )
        except TargetTrialSetupError as exc:
            raise PiCopilotError(
                exc.code, str(exc), status_code=exc.status_code
            ) from exc

    def approve_target_trial(
        self,
        session_id: str,
        *,
        project_id: str,
        study_context_id: str,
        expected_revision: int,
        compile_sha256: str,
        n_lines_confirmed: int,
    ) -> Dict[str, Any]:
        """Record the researcher's click on the study's target trial card.

        The conversation must be bound to the study; the card's owner decides
        whether the click approves (``target_trial_card``).  The row the
        conversation shows is keyed by the approval's event id, so a repeated
        click adds none.
        """

        self.host_action_session(
            session_id, project_id=project_id, study_context_id=study_context_id
        )
        try:
            approved = target_trial_card.approve_target_trial(
                study_context_id,
                expected_revision=expected_revision,
                compile_sha256=compile_sha256,
                n_lines_confirmed=n_lines_confirmed,
            )
        except target_trial_card.TargetTrialApprovalError as exc:
            raise PiCopilotError(
                exc.code, str(exc), status_code=exc.status_code
            ) from exc
        event_id = str(approved["approval_event_id"])
        self._record_host_action(
            session_id,
            project_id=project_id,
            action_code=target_trial_card.TARGET_TRIAL_APPROVED,
            action_key=event_id,
        )
        study = approved["study"]
        return {
            "ok": True,
            "study_context_id": str(study.get("id") or ""),
            "study_context_revision": int(study.get("revision") or 0),
            "approval_event_id": event_id,
            "repeated": bool(approved["repeated"]),
        }

    def host_action_child_job(
        self, session_id: str, *, project_id: str, action_key: str
    ) -> Optional[Dict[str, Any]]:
        """The child job this conversation last recorded for one decision."""

        record = self._scoped_record(session_id, project_id=project_id)
        for turn in reversed(
            self.replay_store.host_action_turns(
                session_id=record.session_id,
                project_id=str(record.project_id),
            )
        ):
            child_id = str(turn.get("child_job_id") or "").strip()
            if child_id and turn.get("action_key") == action_key:
                return {
                    "child_job_id": child_id,
                    "status": str(turn.get("status") or ""),
                }
        return None

    def _record_host_action(
        self,
        session_id: str,
        *,
        project_id: str,
        action_code: str,
        action_key: str,
        child_job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        record = self._scoped_record(session_id, project_id=project_id)
        action = str(action_code or "").strip()
        key = str(action_key or "").strip()
        child_id = str(child_job_id or "").strip()
        expected_kinds = HOST_ACTION_JOB_KINDS.get(action)
        if expected_kinds is None and action not in HOST_ACTIONS_WITHOUT_JOBS:
            raise PiCopilotError(
                "pi_host_action_unsupported",
                "This host conversation action is not supported.",
                status_code=400,
            )
        if not key:
            raise PiCopilotError(
                "pi_host_action_key_required",
                "The host conversation action is missing its stable key.",
                status_code=400,
            )
        child = None
        if expected_kinds is not None:
            if not child_id:
                raise PiCopilotError(
                    "pi_host_action_child_job_required",
                    "This host conversation action requires its child job.",
                    status_code=400,
                )
            child = jobs.MANAGER.get(child_id)
            if child is None or child.kind not in expected_kinds:
                raise PiCopilotError(
                    "pi_host_action_child_job_invalid",
                    "The host conversation action does not match this child job.",
                    status_code=409,
                )
        elif child_id:
            raise PiCopilotError(
                "pi_host_action_child_job_forbidden",
                "This host conversation action must not bind a child job.",
                status_code=400,
            )
        action_id = host_action_id(record.session_id, action, key)
        child_status = str(child.status) if child is not None else "done"
        status = (
            child_status
            if child_status in {"done", "failed", "cancelled"}
            else "running"
        )
        turn = self.replay_store.record_host_action(
            session_id=record.session_id,
            project_id=str(record.project_id),
            action_id=action_id,
            action_code=action,
            action_key=key,
            child_job_id=child_id or None,
            status=status,
        )
        if child is not None:
            projected = project_job(child.snapshot())
            self._note_research_job(record.session_id, projected)
            if status == "running":
                self._watch_child_job_for_replay(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job_id=child_id,
                )
            else:
                self.replay_store.archive_child_job(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job=projected,
                )
        return {"ok": True, "host_action": turn}

    def archive_child_job(
        self,
        session_id: str,
        *,
        project_id: str,
        job_id: str,
    ) -> Dict[str, Any]:
        """Persist a safe job projection only for this conversation's child."""

        record = self._scoped_record(session_id, project_id=project_id)
        replay = self.replay_store.snapshot(
            session_id=record.session_id,
            project_id=str(record.project_id),
        )
        archived = next(
            (
                row
                for row in replay.get("child_jobs", [])
                if isinstance(row, Mapping) and row.get("job_id") == job_id
            ),
            None,
        )
        child = jobs.MANAGER.get(str(job_id or "").strip())
        if child is None:
            if archived is not None:
                return {"ok": True, "job": dict(archived), "already_archived": True}
            raise PiCopilotError(
                "pi_replay_child_job_unavailable",
                "The child job is no longer available to archive.",
                status_code=404,
            )
        projected = project_job(child.snapshot())
        if child.status in {"done", "failed", "cancelled"}:
            self.replay_store.finish_host_actions_for_child_job(
                session_id=record.session_id,
                project_id=str(record.project_id),
                child_job_id=job_id,
                status=child.status,
            )
        saved = self.replay_store.archive_child_job(
            session_id=record.session_id,
            project_id=str(record.project_id),
            job=projected,
        )
        if child.kind == "agent-run":
            self._note_research_job(record.session_id, projected)
        return {"ok": True, "job": saved, "already_archived": False}

    def set_presentation_pin(
        self,
        session_id: str,
        *,
        project_id: str,
        pinned: bool,
    ) -> Dict[str, Any]:
        """Protect or release one conversation from ordinary retention eviction."""

        record = self._scoped_record(session_id, project_id=project_id)
        record.pinned_for_presentation = bool(pinned)
        self._save_record(record)
        return {"ok": True, "session": self._public_session(record)}

    def abort_session(
        self,
        session_id: str,
        *,
        project_id: str,
        message_job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        record = self._scoped_record(session_id, project_id=project_id)
        with self._lock:
            active_job_id = self._active_message_jobs.get(record.session_id)
            requested_job_id = str(message_job_id or "").strip()
            if requested_job_id and requested_job_id != active_job_id:
                raise PiCopilotError(
                    "pi_message_job_mismatch",
                    "The abort request does not match this session's active message job.",
                    status_code=409,
                )
            target_job_id = str(active_job_id or "").strip()
            job = jobs.MANAGER.get(target_job_id) if target_job_id else None
            cancel_requested = bool(job and job.request_cancel("pi_copilot_user_abort"))
            self._dispatching_followups.pop(record.session_id, None)
            self._cancel_pending_followups(record.session_id)
        state = self._conversation_gateway(record).request(
            "session.abort",
            {"session_id": record.session_id},
            timeout=15,
        )
        return {
            "ok": True,
            "session_id": record.session_id,
            "message_job_id": target_job_id or None,
            "cancel_requested": cancel_requested,
            "pi_aborted": bool(state.get("aborted")),
        }

    def list_sessions(
        self,
        *,
        project_id: str,
        limit: int = 30,
        agent_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_project_id = str(project_id or "").strip()
        if not clean_project_id:
            raise PiCopilotError(
                "pi_project_binding_required",
                "A research project is required to list Copilot conversations.",
                status_code=409,
            )
        max_items = max(1, min(100, int(limit or 30)))
        clean_agent_mode = str(agent_mode or "").strip()
        if clean_agent_mode and clean_agent_mode not in {"research", "workspace"}:
            raise PiCopilotError(
                "pi_agent_mode_invalid",
                "Copilot conversation mode must be research or workspace.",
                status_code=422,
            )
        with self._lock:
            records = [
                row
                for row in self._read_records()
                if row.project_id == clean_project_id
                and (not clean_agent_mode or row.agent_mode == clean_agent_mode)
            ][:max_items]
        if records:
            authoritative_context_id = self.project_store.assert_matches(
                clean_project_id,
                records[0].binding.study_context_id,
            )
            for row in records[1:]:
                if row.binding.study_context_id != authoritative_context_id:
                    self.project_store.assert_matches(
                        clean_project_id,
                        row.binding.study_context_id,
                    )
        # The task rail is a read-only index.  It must not scan host-action
        # replay or reconcile process-local jobs for every saved conversation;
        # the selected task's get_session call performs that authoritative
        # check.  Keeping the list path metadata-only prevents one long
        # scientific trace from delaying every project switch.
        sessions: list[Dict[str, Any]] = []
        for row in records:
            public = {
                "session_id": row.session_id,
                "project_id": row.project_id,
                "title": row.title,
                "automatic_title": _session_title_is_automatic(row.title),
                "agent_mode": row.agent_mode,
                "language": row.language,
                "thinking_level": row.thinking_level,
                "message_count": 0,
                "binding": row.binding.model_dump(mode="json"),
                "data_source_authorization": (
                    row.data_source_authorization.model_dump(mode="json")
                ),
                "research_provider": row.research_provider.public_projection(),
                "model_connection": row.conversation_provider.public_projection()
                if row.uses_unified_model_connection
                else None,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
                "last_message_job_id": row.last_message_job_id,
                "active_message_job_id": row.active_message_job_id,
                "last_turn_status": row.last_turn_status,
                # The rail's state, from the conversation's latest job.
                "conversation_status": self._rail_status(row),
                "pinned_for_presentation": row.pinned_for_presentation,
            }
            has_history = bool(
                row.active_message_job_id
                or row.last_message_job_id
                or row.last_turn_status
            )
            public["has_history"] = has_history
            # The exact replay depth belongs to the selected task response.
            # Returning null here prevents the task index from parsing a large
            # scientific trace merely to render its left-rail label.
            public["history_turn_count"] = None if has_history else 0
            public["last_activity_at"] = str(
                row.conversation_updated_at or ("" if has_history else row.created_at)
            )
            sessions.append(public)
        return {
            "ok": True,
            "count": len(sessions),
            "sessions": sessions,
        }

    def rename_session(
        self,
        session_id: str,
        *,
        project_id: str,
        title: str,
    ) -> Dict[str, Any]:
        """Rename one project-scoped task without changing its conversation."""

        record = self._scoped_record(session_id, project_id=project_id)
        clean_title = " ".join(str(title or "").split()).strip()
        if not clean_title:
            raise PiCopilotError(
                "pi_session_title_required",
                "Enter a task name before saving it.",
                status_code=422,
            )
        record.title = clean_title[:100]
        self._save_record(record)
        return {
            "ok": True,
            "session": self._public_session(record, include_replay=False),
        }

    def set_thinking_level(
        self,
        session_id: str,
        *,
        project_id: str,
        thinking_level: str,
    ) -> Dict[str, Any]:
        """Change one conversation's effort level between turns."""

        record = self._scoped_record(session_id, project_id=project_id)
        requested = str(thinking_level or "").strip().lower()
        if requested not in THINKING_LEVELS:
            raise PiCopilotError(
                "pi_thinking_level_invalid",
                "Choose one of the offered effort levels.",
                status_code=422,
            )
        with self._lock:
            if session_id in self._busy_sessions:
                raise PiCopilotError(
                    "pi_session_busy",
                    "Wait for the current reply to finish before changing the effort level.",
                    status_code=409,
                )
        self._ensure_open(record)
        gateway = self._conversation_gateway(record)
        applied = gateway.request(
            "session.set_thinking_level",
            {"session_id": record.session_id, "thinking_level": requested},
            timeout=10,
        )
        # The bridge reports the level the model actually supports.
        record.thinking_level = resolve_thinking_level(
            applied.get("thinking_level") or requested
        )
        self._save_record(record)
        return {
            "ok": True,
            "thinking_level": record.thinking_level,
            "requested_thinking_level": requested,
            "session": self._public_session(record, include_replay=False),
        }

    def delete_session(
        self,
        session_id: str,
        *,
        project_id: str,
    ) -> Dict[str, Any]:
        """Delete a conversation and its transcript; its study results stay.

        Run records, artifacts and project results have their own owners and
        are kept.  A conversation still replying or running a study, or one
        pinned for a presentation, is not deleted.
        """

        record = self._scoped_record(session_id, project_id=project_id)
        self._require_deletable(record, active_jobs=self._active_job_ids(record))
        with self._lock:
            if session_id in self._busy_sessions:
                raise PiCopilotError(
                    "pi_session_busy",
                    "Wait for the current reply to finish before deleting this conversation.",
                    status_code=409,
                )
            rows = self._read_records()
            latest = next((row for row in rows if row.session_id == session_id), None)
            if latest is None:
                raise PiCopilotError(
                    "pi_session_not_found",
                    "The requested Copilot session does not exist.",
                    status_code=404,
                )
            self._require_deletable(latest, active_jobs=())
            self._write_records(row for row in rows if row.session_id != session_id)
        self._retire_record(record)
        return {"ok": True, "session_id": session_id, "deleted": True}

    def _active_job_ids(self, record: PiSessionRecord) -> tuple[str, ...]:
        """The reply and study jobs of a conversation that have not finished."""

        replay = self.replay_store.snapshot(
            session_id=record.session_id,
            project_id=str(record.project_id),
        )
        candidates = {str(record.active_message_job_id or "")}
        candidates.update(
            str(turn.get("child_job_id") or "")
            for turn in replay.get("turns", [])
            if isinstance(turn, Mapping)
        )
        candidates.update(
            str(row.get("job_id") or "")
            for row in replay.get("child_jobs", [])
            if isinstance(row, Mapping)
        )
        active = []
        for job_id in sorted(candidates - {""}):
            job = jobs.MANAGER.get(job_id)
            if job is not None and job.status not in {"done", "failed", "cancelled"}:
                active.append(job_id)
        return tuple(active)

    @staticmethod
    def _require_deletable(
        record: PiSessionRecord, *, active_jobs: tuple[str, ...]
    ) -> None:
        if record.pinned_for_presentation:
            raise PiCopilotError(
                "pi_session_pinned",
                "Unpin this conversation from the presentation before deleting it.",
                status_code=409,
            )
        if active_jobs:
            raise PiCopilotError(
                "pi_session_busy",
                "Wait for the current reply or study run to finish before deleting this conversation.",
                status_code=409,
            )

    def get_session(
        self,
        session_id: str,
        *,
        project_id: str,
        transcript_cursor: Optional[str] = None,
        transcript_limit: int = 100,
        replay_cursor: Optional[str] = None,
        replay_limit: int = 48,
    ) -> Dict[str, Any]:
        record = self._reconcile_replay_execution(
            self._scoped_record(session_id, project_id=project_id)
        )
        state = self._ensure_open(
            record,
            transcript_cursor=transcript_cursor,
            transcript_limit=transcript_limit,
        )
        return {
            "ok": True,
            "session": self._public_session(
                record,
                gateway_state=state,
                replay_cursor=replay_cursor,
                replay_limit=replay_limit,
            ),
        }

    def confirm_cohort_eligibility(
        self,
        session_id: str,
        *,
        project_id: str,
        option_id: str,
        expected_revision: int,
        primary_cohort_contract_sha256: str,
        selection_event_id: str,
    ) -> Dict[str, Any]:
        """Consume one host-rendered cohort option without a provider turn."""

        record = self._scoped_record(session_id, project_id=project_id)
        stale = self._stale_details(record)
        if stale.get("stale"):
            raise PiCopilotError(
                "pi_session_authority_stale",
                "The StudyContext changed before this cohort option was selected.",
                status_code=409,
                details=stale,
            )
        context_id = str(record.binding.study_context_id or "").strip()
        context = study_contexts.get_context(context_id) if context_id else None
        if context is None:
            raise PiCopilotError(
                "cohort_eligibility_study_context_required",
                "The host must allocate and bind a StudyContext before eligibility confirmation.",
                status_code=409,
            )
        if context.get("active_job_id"):
            raise PiCopilotError(
                "study_context_active_job_conflict",
                "Cohort eligibility cannot change while an EasyICU job is active.",
                status_code=409,
            )
        current_revision = int(context.get("revision") or 0)
        if expected_revision != current_revision:
            raise PiCopilotError(
                "cohort_eligibility_selection_revision_conflict",
                "The displayed cohort option is stale; reload the current contract.",
                status_code=409,
                details={
                    "expected_revision": expected_revision,
                    "current_revision": current_revision,
                },
            )
        try:
            options = cohort_eligibility.selection_options_for_study(context)
        except primary_cohort.PrimaryCohortContractError as exc:
            raise PiCopilotError(
                exc.code,
                "The current primary-cohort contract is not executable.",
                status_code=409,
                details={"field": "cohort", **dict(exc.detail)},
            ) from exc
        selected = next(
            (
                option
                for option in options
                if str(option.get("id") or "") == str(option_id or "").strip()
            ),
            None,
        )
        if selected is None:
            raise PiCopilotError(
                "cohort_eligibility_option_unknown",
                "The selected cohort option is not available for the current contract.",
                status_code=409,
            )
        canonical_digest = str(selected.get("primary_cohort_contract_sha256") or "")
        if canonical_digest != str(primary_cohort_contract_sha256 or ""):
            raise PiCopilotError(
                "cohort_eligibility_selection_scope_mismatch",
                "The selected cohort preview no longer matches current execution semantics.",
                status_code=409,
            )
        expected_event_id = self._cohort_selection_event_id(
            record,
            context,
            selected,
        )
        if not hmac.compare_digest(
            expected_event_id,
            str(selection_event_id or ""),
        ):
            raise PiCopilotError(
                "cohort_eligibility_selection_event_invalid",
                "The cohort confirmation was not issued by the current host session.",
                status_code=409,
            )
        one_use_grant_id = self._cohort_selection_event_id(
            record,
            context,
            selected,
            purpose="one_use_grant",
        )
        actor_id_sha256 = hashlib.sha256(
            f"local_interactive_user:{record.session_id}".encode("utf-8")
        ).hexdigest()
        event = cohort_eligibility.build_selection_event(
            option_id=option_id,
            study_context_id=context_id,
            expected_revision=current_revision,
            session_id=record.session_id,
            user_turn_id=self._cohort_selection_user_turn_id(record, context),
            event_id=expected_event_id,
            one_use_grant_id=one_use_grant_id,
            primary_cohort_contract_sha256=canonical_digest,
            actor_id_sha256=actor_id_sha256,
        )
        target_cohort = cohort_eligibility.selection_cohort_for_option(
            context,
            option_id,
        )
        authority = cohort_eligibility.confirmation_authority_for_option(
            option_id,
            study_context_id=context_id,
            study_context_revision=current_revision + 1,
            current_cohort=context.get("cohort") or {},
            selection_event=event,
        )
        # An option that keeps each patient's first stay is the researcher's
        # own repeated-stay handling, no longer the system's default.
        first_stay_chosen = (
            {
                "confirmations": {
                    **dict(context.get("confirmations") or {}),
                    plan_decisions.REPEATED_STAYS_SYSTEM_DEFAULT: False,
                }
            }
            if primary_cohort.first_icu_stay_only(target_cohort)
            else {}
        )
        try:
            updated = study_contexts.upsert_context(
                {
                    "id": context_id,
                    "cohort": target_cohort,
                    "cohort_eligibility_authority": authority,
                    **first_stay_chosen,
                },
                expected_revision=current_revision,
                require_revision=True,
                lifecycle_write=False,
                _server_cohort_eligibility_authority_write=True,
            )
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "cohort_eligibility_update_blocked"),
                "The StudyContext owner rejected the cohort confirmation.",
                status_code=409,
                details=exc.detail,
            ) from exc
        record.binding = self._binding_for_context(
            updated,
            run_id=record.binding.run_id,
        )
        self._save_record(record)
        return {
            "ok": True,
            "status": "confirmed",
            "code": "cohort_eligibility_confirmed",
            "study_context_id": context_id,
            "study_context_revision": int(updated.get("revision") or 0),
            "receipt_id": authority["receipt_id"],
            "selection": self._cohort_eligibility_selection_projection(record),
        }

    def confirm_primary_outcome(
        self,
        session_id: str,
        *,
        project_id: str,
        expected_revision: int,
        option_id: str = "",
        outcome_text: str = "",
    ) -> Dict[str, Any]:
        """Apply a pre-plan outcome choice without a provider turn."""
        from .study_context_update import save_primary_outcome_confirmation

        with self._lock:
            record = self._scoped_record(session_id, project_id=project_id)
            study = self._bound_study_context(record)
            if (
                study is None
                or study.get("active_job_id")
                or record.session_id in self._busy_sessions
                or study.get("revision") != expected_revision
                or record.binding.study_revision != expected_revision
            ):
                raise PiCopilotError(
                    "study_primary_outcome_confirmation_stale",
                    "Reload the current study setup before confirming the outcome.",
                    status_code=409,
                )
            try:
                updated = save_primary_outcome_confirmation(
                    study, option_id=option_id, outcome_text=outcome_text
                )
            except plan_decisions.PlanDecisionError as exc:
                raise PiCopilotError(
                    exc.code, str(exc), status_code=409, details=exc.details
                ) from exc
            except study_contexts.StudyContextError as exc:
                raise PiCopilotError(
                    str(exc.detail["error"]),
                    "Reload the study before saving the primary outcome.",
                    status_code=409,
                ) from exc
            record.binding = self._binding_for_context(
                updated, run_id=record.binding.run_id
            )
            self._save_record(record)
        return {
            "ok": True,
            "code": "study_primary_outcome_confirmed",
            "study_context_revision": updated["revision"],
        }

    def confirm_plan_decision(
        self,
        session_id: str,
        *,
        project_id: str,
        decision_code: str,
        option_id: str,
        expected_revision: int,
        run_id: str,
        card_sha256: Optional[str] = None,
        confirm_recommended_default: bool = False,
    ) -> Dict[str, Any]:
        """Persist one host-rendered scientific choice without a provider turn."""

        from .baseline_plan_decision import (
            DECISION_CODE as BASELINE_DECISION,
            confirm_baseline_choice,
        )
        from .deliverables_default import (
            DECISION_CODE as DELIVERABLES_DEFAULT,
            deliverables_default_card,
        )
        from .population_spec_review import (
            POPULATION_DECISION,
            population_missing_policy_question,
        )
        from .question_requirement_notes import (
            PENDING_CHECK_PREFIX,
            confirm_pending_plan_check,
        )
        from .survival_plan_decision import DECISION_CODE, pending_survival_decision

        clean_code = str(decision_code or "").strip()
        if clean_code == plan_decisions.TRAJECTORY_OWNER_DECISION:
            result = self.apply_agent_plan_configuration(
                session_id,
                project_id=project_id,
                expected_revision=expected_revision,
                run_id=run_id,
                confirm_recommended_default=confirm_recommended_default,
                trajectory_selection=(option_id, card_sha256),
            )
            return {
                **result,
                "status": "confirmed",
                "decision_code": clean_code,
                "option_id": option_id,
                "next_action": "replan"
                if result["next_action"] == "fresh_plan"
                else result["next_action"],
            }
        pending_check = clean_code.startswith(PENDING_CHECK_PREFIX)
        if (
            confirm_recommended_default
            and not pending_check
            and clean_code
            not in {
                POPULATION_DECISION,
                plan_decisions.ROSTER_ARRANGEMENT_DECISION,
                DELIVERABLES_DEFAULT,
            }
        ):
            raise PiCopilotError(
                "plan_decision_system_default_invalid",
                "Select the current recommended exposure arrangement.",
                status_code=409,
            )
        preplan_card_codes = {
            BASELINE_DECISION,
            DECISION_CODE,
            plan_decisions.CAPABILITY_GAP_CONFIRMATION_DECISION_CODE,
            plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION,
        }
        record = self._scoped_record(session_id, project_id=project_id)
        stale = self._stale_details(record)
        if stale.get("stale"):
            raise PiCopilotError(
                "plan_decision_source_superseded"
                if clean_code in preplan_card_codes
                else "pi_session_authority_stale",
                "The StudyContext or reviewed plan changed before this option was selected.",
                status_code=409,
                details=stale,
            )
        context_id = str(record.binding.study_context_id or "").strip()
        context = study_contexts.get_context(context_id) if context_id else None
        if context is None:
            raise PiCopilotError(
                "plan_decision_study_context_required",
                "The plan choice requires a bound StudyContext.",
                status_code=409,
            )
        if context.get("active_job_id"):
            raise PiCopilotError(
                "study_context_active_job_conflict",
                "The plan choice cannot change while an EasyICU job is active.",
                status_code=409,
            )
        current_revision = int(context.get("revision") or 0)
        if int(expected_revision) != current_revision:
            raise PiCopilotError(
                "plan_decision_source_superseded"
                if clean_code in preplan_card_codes
                else "plan_decision_revision_conflict",
                "The displayed plan choice is stale; reload the current review.",
                status_code=409,
                details={
                    "expected_revision": int(expected_revision),
                    "current_revision": current_revision,
                },
            )
        bound_run_id = str(record.binding.run_id or "").strip()
        if not bound_run_id or not hmac.compare_digest(
            bound_run_id,
            str(run_id or "").strip(),
        ):
            raise PiCopilotError(
                "plan_decision_run_mismatch",
                "The displayed plan choice does not belong to the bound review run.",
                status_code=409,
            )
        rows = list_bound_run_history(
            study_context_id=context_id,
            project_root=research_pipeline_project_root(context_id),
            limit=50,
        )
        row = next(
            (item for item in rows if str(item.get("run_id") or "") == bound_run_id),
            None,
        )
        if row is None:
            raise PiCopilotError(
                "plan_decision_run_not_found",
                "The reviewed plan is no longer available for this project.",
                status_code=409,
            )
        if clean_code == DELIVERABLES_DEFAULT:
            from easyicu.webserver.agent_pipeline_runs import pending_review

            with self._lock:
                choice = deliverables_default_card(
                    context, row, pending_review(bound_run_id) or {}
                )
                if choice is None or record.session_id in self._busy_sessions:
                    raise PiCopilotError(
                        "plan_decision_source_superseded",
                        "Reload the current deliverables recommendation.",
                        status_code=409,
                    )
                card, selection = choice
                coordinates = card["decision_context"]
                if (
                    option_id != coordinates["confirm_action"]
                    or not card_sha256
                    or not hmac.compare_digest(card_sha256, coordinates["card_sha256"])
                ):
                    raise PiCopilotError(
                        "plan_decision_card_mismatch",
                        "Select the current deliverables recommendation.",
                        status_code=409,
                    )
                try:
                    plan_review_progress.validate_choice_source(context, row)
                    updated = study_contexts.upsert_context(
                        {
                            "id": context_id,
                            "plan_deliverables": selection.model_dump(mode="json"),
                        },
                        active=False,
                        expected_revision=current_revision,
                        require_revision=True,
                        lifecycle_write=False,
                        _server_plan_deliverables_write=True,
                    )
                    plan_review_progress.record_choice(
                        before=context,
                        after=updated,
                        run=row,
                        decision_code=clean_code,
                        option_id=option_id,
                        confirmation_source="system",
                    )
                except plan_decisions.PlanDecisionError as exc:
                    raise PiCopilotError(
                        exc.code, str(exc), status_code=409, details=exc.details
                    ) from exc
                except study_contexts.StudyContextError as exc:
                    raise PiCopilotError(
                        str(exc.detail.get("error") or "plan_decision_update_blocked"),
                        "The StudyContext owner rejected the deliverables selection.",
                        status_code=409,
                        details=exc.detail,
                    ) from exc
                record.binding = self._binding_for_context(updated, run_id=bound_run_id)
                self._save_record(record)
                return {
                    "ok": True,
                    "status": "confirmed",
                    "code": "plan_decision_confirmed",
                    "decision_code": clean_code,
                    "option_id": option_id,
                    "next_action": "replan",
                    "confirmation_source": "system",
                }
        review = agent_runs.read_run_review(str(row.get("project_dir") or ""))
        payloads = review.get("artifact_payloads")
        payloads = payloads if isinstance(payloads, Mapping) else {}
        if pending_check:
            with self._lock:
                if (
                    study_contexts.get_context(context_id) != context
                    or record.session_id in self._busy_sessions
                ):
                    raise PiCopilotError(
                        "plan_decision_revision_conflict",
                        "Reload the current plan check.",
                        status_code=409,
                    )
                try:
                    return confirm_pending_plan_check(
                        context,
                        row,
                        payloads,
                        clean_code,
                        option_id,
                        card_sha256,
                        system=confirm_recommended_default,
                    )
                except plan_decisions.PlanDecisionError as exc:
                    raise PiCopilotError(
                        exc.code, str(exc), status_code=409, details=exc.details
                    ) from exc
        if clean_code == BASELINE_DECISION:
            try:
                return confirm_baseline_choice(
                    context,
                    run=row,
                    payloads=payloads,
                    option_id=option_id,
                    card_sha256=card_sha256,
                )
            except plan_decisions.PlanDecisionError as exc:
                raise PiCopilotError(
                    exc.code, str(exc), status_code=409, details=exc.details
                ) from exc
        pending_decision = pending_survival_decision(
            context, payloads, wrapper_dir=Path(row["project_dir"])
        ) or plan_decisions.pending_capability_gap_decision(context, payloads)
        roster_question = plan_decisions.pending_roster_arrangement_card(
            context, payloads
        )
        covariate_question = plan_decisions.pending_covariate_operationalization_card(
            context, payloads
        )
        population_question = None
        if clean_code == POPULATION_DECISION:
            from easyicu.webserver.agent_pipeline_runs import pending_review

            live_review = pending_review(bound_run_id) or {}
            if live_review.get("resumable_here") is True and any(
                item.get("reason_code") == POPULATION_DECISION
                for item in live_review.get("requests") or ()
            ):
                population_question = population_missing_policy_question(
                    live_review.get("reviewed_population_spec"),
                    study=context,
                )
        manifest = payloads.get("source_run_manifest.json")
        if (
            pending_decision is None
            and covariate_question is None
            and isinstance(manifest, Mapping)
            and manifest.get("status") == "plan_decision_pending"
        ):
            raise PiCopilotError(
                "plan_decision_source_superseded",
                (
                    "The capability-gap decision changed; reload its current card before choosing it."
                    if clean_code
                    == plan_decisions.CAPABILITY_GAP_CONFIRMATION_DECISION_CODE
                    else "The covariate operationalization decision changed; reload its current card before choosing it."
                    if clean_code
                    == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
                    else "The landmark decision changed; reload its current card before choosing it."
                ),
                status_code=409,
            )
        scientific_review = payloads.get("scientific_plan_review.json")
        findings = (
            scientific_review.get("findings")
            if isinstance(scientific_review, Mapping)
            else None
        )
        authorized_codes = plan_decisions.review_finding_decision_codes(
            context, payloads
        )
        if pending_decision is not None:
            authorized_codes.add(pending_decision.decision_code)
        if roster_question is not None:
            authorized_codes.add(plan_decisions.ROSTER_ARRANGEMENT_DECISION)
        if covariate_question is not None:
            authorized_codes.add(plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION)
        if population_question is not None:
            authorized_codes.add(POPULATION_DECISION)
        reviewed_plan = payloads.get("agent_plan.json")
        timing_question = (
            plan_decisions.landmark_unavailable_timing_question(
                context,
                reviewed_plan,
                [
                    str(item.get("code") or "")
                    for item in findings or []
                    if isinstance(item, Mapping)
                ],
            )
            if isinstance(reviewed_plan, Mapping)
            else None
        )
        if timing_question is not None:
            # The host hands this timing gap to the researcher (B2).
            authorized_codes.add(timing_question["code"])
        unresolved_covariate_choice = (
            clean_code == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
            and covariate_question is not None
        )
        if clean_code not in authorized_codes or (
            not unresolved_covariate_choice
            and plan_decisions.decision_is_resolved(context, clean_code)
        ):
            raise PiCopilotError(
                "plan_decision_not_required_by_review",
                "The selected decision is not an unresolved human choice in this review.",
                status_code=409,
                details={"decision_code": clean_code},
            )
        agent_plan = payloads.get("agent_plan.json")
        if pending_decision is not None or unresolved_covariate_choice:
            agent_plan = {}
        if not isinstance(agent_plan, Mapping):
            raise PiCopilotError(
                "plan_decision_plan_missing",
                "The reviewed plan payload is unavailable.",
                status_code=409,
            )
        selected_decision_card = (
            pending_decision.model_dump(mode="json")
            if pending_decision is not None
            else (
                covariate_question.get("decision_context")
                if unresolved_covariate_choice
                and isinstance(covariate_question, Mapping)
                else (
                    roster_question.get("decision_context")
                    if clean_code == plan_decisions.ROSTER_ARRANGEMENT_DECISION
                    and isinstance(roster_question, Mapping)
                    else None
                )
            )
        )
        if population_question is not None:
            selected_decision_card = population_question["decision_context"]
        try:
            plan_review_progress.validate_choice_source(context, row)
            if confirm_recommended_default:
                if clean_code == POPULATION_DECISION:
                    if (
                        not selected_decision_card
                        or option_id != selected_decision_card["confirm_action"]
                    ):
                        raise plan_decisions.PlanDecisionError(
                            "plan_decision_system_default_invalid",
                            "Select the current recommended missing-value policy.",
                        )
                else:
                    plan_decisions.system_roster_confirmation(
                        clean_code,
                        option_id,
                        selected_decision_card,
                        card_sha256,
                    )
            compiled = plan_decisions.compile_plan_decision(
                decision_code=clean_code,
                option_id=option_id,
                study=context,
                agent_plan=agent_plan,
                decision_card=selected_decision_card,
                card_sha256=card_sha256,
                wrapper_dir=Path(row["project_dir"]),
            )
            if compiled.revision_draft is not None:
                return {
                    "ok": True,
                    "status": "revision_requested",
                    "code": "plan_decision_revision_requested",
                    "next_action": compiled.next_action,
                    "revision_draft": compiled.revision_draft,
                }
            updated = study_contexts.upsert_context(
                {"id": context_id, **compiled.patch},
                expected_revision=current_revision,
                require_revision=True,
                lifecycle_write=False,
                _server_population_missing_policy_write=population_question is not None,
                _server_covariate_omissions_write=(
                    plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION == clean_code
                    and option_id == plan_decisions.COVARIATE_OMISSION_OPTION
                ),
            )
            plan_review_progress.record_choice(
                before=context,
                after=updated,
                run=row,
                decision_code=clean_code,
                option_id=option_id,
                **(
                    {"confirmation_source": "system"}
                    if confirm_recommended_default
                    else {}
                ),
            )
        except plan_decisions.PlanDecisionError as exc:
            raise PiCopilotError(
                exc.code,
                str(exc),
                status_code=409,
                details=exc.details,
            ) from exc
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(exc.detail.get("error") or "plan_decision_update_blocked"),
                "The StudyContext owner rejected the plan choice.",
                status_code=409,
                details=exc.detail,
            ) from exc
        record.binding = self._binding_for_context(updated, run_id=bound_run_id)
        self._save_record(record)
        remaining_decisions = [
            code
            for code in authorized_codes
            if code != POPULATION_DECISION
            and (
                plan_decisions.pending_covariate_operationalization_card(
                    updated, payloads
                )
                is not None
                if code == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
                else not plan_decisions.decision_is_resolved(updated, code)
            )
        ]
        next_action = "continue_review" if remaining_decisions else compiled.next_action
        return {
            "ok": True,
            "status": "confirmed",
            "code": "plan_decision_confirmed",
            "decision_code": clean_code,
            "option_id": str(option_id or "").strip(),
            **(
                {"confirmation_source": "system"} if confirm_recommended_default else {}
            ),
            "study_context_id": context_id,
            "study_context_revision": int(updated.get("revision") or 0),
            "display_label": {
                "en": compiled.display_label_en,
                "zh": compiled.display_label_zh,
            },
            "next_action": next_action,
            "remaining_decision_codes": sorted(remaining_decisions),
        }

    def accept_population_inclusion(
        self,
        session_id: str,
        *,
        project_id: str,
        expected_revision: int,
        run_id: str,
        proposal_sha256: str,
        criterion_id: str,
    ) -> Dict[str, Any]:
        """Record one explicit omission choice, leaving full-plan review pending."""
        from easyicu.webserver import agent_pipeline_runs
        from .population_acceptance import current_population_acceptance, save_criterion

        record = self._scoped_record(session_id, project_id=project_id)
        study = study_contexts.get_context(str(record.binding.study_context_id or ""))
        if (
            self._stale_details(record).get("stale")
            or study is None
            or (
                study.get("revision") != expected_revision
                or record.binding.study_revision != expected_revision
                or record.binding.run_id != run_id
                or study.get("active_job_id")
            )
        ):
            raise PiCopilotError(
                "population_acceptance_binding_conflict",
                "The study or run changed before this population choice.",
                status_code=409,
            )
        proposal = current_population_acceptance(
            study, agent_pipeline_runs.pending_review(run_id) or {}
        )
        if proposal is None or not hmac.compare_digest(
            str(proposal.get("proposal_sha256") or ""),
            proposal_sha256,
        ):
            raise PiCopilotError(
                "population_acceptance_proposal_unavailable",
                "Reload the current population review before accepting this omission.",
                status_code=409,
            )
        try:
            save_criterion(proposal, criterion_id=criterion_id, session_id=session_id)
        except ValueError as exc:
            raise PiCopilotError(
                "population_acceptance_conflict", str(exc), status_code=409
            ) from exc
        return {
            "ok": True,
            "code": "population_inclusion_accepted",
            "criterion_id": criterion_id,
            "run_id": run_id,
            "study_context_revision": expected_revision,
            "next_action": "review_complete_plan",
        }

    def apply_population_preparation(
        self,
        session_id: str,
        *,
        project_id: str,
        expected_revision: int,
        run_id: str,
        proposal_sha256: str,
    ) -> Dict[str, Any]:
        """Apply the displayed population proposal; never approve or extract."""
        from easyicu.webserver import agent_pipeline_runs
        from .population_preparation import current_population_preparation

        record = self._scoped_record(session_id, project_id=project_id)
        if self._stale_details(record).get("stale"):
            raise PiCopilotError(
                "pi_session_authority_stale",
                "Reload the current population proposal.",
                status_code=409,
            )
        context_id = str(record.binding.study_context_id or "")
        study = study_contexts.get_context(context_id) if context_id else None
        if (
            study is None
            or study.get("revision") != expected_revision
            or record.binding.study_revision != expected_revision
            or record.binding.run_id != run_id
            or study.get("active_job_id")
        ):
            raise PiCopilotError(
                "population_preparation_binding_conflict",
                "The study, run or active job changed before this population choice.",
                status_code=409,
            )
        review = agent_pipeline_runs.pending_review(run_id) or {}
        proposal = current_population_preparation(study, review)
        if (
            proposal is None
            or proposal.get("available") is not True
            or not hmac.compare_digest(
                str(proposal.get("proposal_sha256") or ""), proposal_sha256
            )
        ):
            raise PiCopilotError(
                "population_preparation_proposal_unavailable",
                "This exact reviewed population cannot be applied to the extraction settings.",
                status_code=409,
            )
        try:
            updated = study_contexts.upsert_context(
                {"id": context_id, "cohort": proposal["cohort"]},
                expected_revision=expected_revision,
                require_revision=True,
                lifecycle_write=False,
            )
            plan_review_progress.record_choice(
                before=study,
                after=updated,
                run=review,
                decision_code="population_preparation",
                option_id=proposal_sha256,
            )
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                "population_preparation_revision_conflict",
                "The study changed before saving the population.",
                status_code=409,
                details=exc.detail,
            ) from exc
        record.binding = self._binding_for_context(updated, run_id=run_id)
        self._save_record(record)
        return {
            "ok": True,
            "code": "population_preparation_applied",
            "study_context_id": context_id,
            "study_context_revision": updated["revision"],
            "source_run_id": run_id,
            "proposal_sha256": proposal_sha256,
            "next_action": "request_extraction",
        }

    def apply_agent_plan_configuration(
        self,
        session_id: str,
        *,
        project_id: str,
        expected_revision: int,
        run_id: str,
        confirm_recommended_default: bool = False,
        trajectory_selection: tuple[str, str | None] | None = None,
    ) -> Dict[str, Any]:
        """Persist executable coordinates already selected by the Agent plan."""

        record = self._scoped_record(session_id, project_id=project_id)
        stale = self._stale_details(record)
        if stale.get("stale"):
            raise PiCopilotError(
                "pi_session_authority_stale",
                "The StudyContext or reviewed plan changed before Agent configuration compilation.",
                status_code=409,
                details=stale,
            )
        context_id = str(record.binding.study_context_id or "").strip()
        context = study_contexts.get_context(context_id) if context_id else None
        if context is None:
            raise PiCopilotError(
                "agent_plan_configuration_study_context_required",
                "Agent configuration compilation requires a bound StudyContext.",
                status_code=409,
            )
        if context.get("active_job_id"):
            raise PiCopilotError(
                "study_context_active_job_conflict",
                "Agent configuration cannot change while an EasyICU job is active.",
                status_code=409,
            )
        current_revision = int(context.get("revision") or 0)
        if int(expected_revision) != current_revision:
            raise PiCopilotError(
                "agent_plan_configuration_revision_conflict",
                "The displayed Agent plan is stale; reload the current review.",
                status_code=409,
                details={
                    "expected_revision": int(expected_revision),
                    "current_revision": current_revision,
                },
            )
        bound_run_id = str(record.binding.run_id or "").strip()
        if not bound_run_id or not hmac.compare_digest(
            bound_run_id, str(run_id or "").strip()
        ):
            raise PiCopilotError(
                "agent_plan_configuration_run_mismatch",
                "The displayed Agent plan does not belong to the bound review run.",
                status_code=409,
            )
        if trajectory_selection is not None:
            authorization = record.data_source_authorization
            if authorization.status in {"pending", "selection_in_progress"}:
                action = (
                    "confirm_selected_source"
                    if authorization.status == "selection_in_progress"
                    else (
                        "reuse_project_source"
                        if authorization.reason
                        == "project_source_confirmation_required"
                        else "begin_local_selection"
                    )
                )
                raise PiCopilotError(
                    "pi_session_data_source_confirmation_required",
                    "Confirm the study data source before applying its execution settings.",
                    status_code=409,
                    details={"forward_action": action},
                )
        rows = list_bound_run_history(
            study_context_id=context_id,
            project_root=research_pipeline_project_root(context_id),
            limit=50,
        )
        row = next(
            (item for item in rows if str(item.get("run_id") or "") == bound_run_id),
            None,
        )
        if row is None:
            raise PiCopilotError(
                "agent_plan_configuration_run_not_found",
                "The reviewed Agent plan is no longer available for this project.",
                status_code=409,
            )
        review = agent_runs.read_run_review(str(row.get("project_dir") or ""))
        payloads = review.get("artifact_payloads")
        payloads = payloads if isinstance(payloads, Mapping) else {}
        if (
            trajectory_selection is None
            and plan_review_progress.planned_on_compiled_configuration(
                context,
                row,
                compiled_source_run_id=plan_review_progress.recorded_compiled_source_run_id(
                    review
                ),
            )
        ):
            raise PiCopilotError(
                "agent_plan_configuration_already_applied",
                "This plan continues the configuration EasyICU already compiled; its remaining gaps stay with its review.",
                status_code=409,
            )
        if plan_review_progress.compile_loop_stopped(context, row):
            # S1542 backstop: the workflow no longer offers this compile.
            raise PiCopilotError(
                "agent_plan_configuration_loop_stopped",
                "This plan's execution settings were already applied twice without a new plan; request changes or generate a fresh plan.",
                status_code=409,
                details=plan_review_progress.compile_lineage_state(
                    context, row, review
                ),
            )
        facts, runtime_codes = plan_decisions.runtime_configuration_review(payloads)
        agent_plan = payloads.get("agent_plan.json")
        if not isinstance(agent_plan, Mapping):
            raise PiCopilotError(
                "agent_plan_configuration_plan_missing",
                "The reviewed Agent plan payload is unavailable.",
                status_code=409,
            )
        source = context.get("data_source")
        source = source if isinstance(source, Mapping) else {}
        try:
            grouping = source_identity_authority.resolve_study_patient_grouping(
                export_path=source_authority_export_path(context),
                database=str(source.get("database") or ""),
            )
        except source_identity_authority.PatientGroupingAuthorityError:
            grouping = None
        first_stay = None
        # The reviewer hands a plan without a dependence-bearing estimator to
        # the one-stay population, which needs the same verified coordinate.
        if primary_cohort.first_icu_stay_only(context.get("cohort")) or (
            "REPEATED_STAY_METHOD_NOT_DECLARED" in runtime_codes
        ):
            try:
                first_stay = source_identity_authority.resolve_study_first_icu_stay(
                    export_path=source_authority_export_path(context),
                    database=str(source.get("database") or ""),
                )
            except source_identity_authority.PatientGroupingAuthorityError:
                first_stay = None
        try:
            plan_review_progress.validate_choice_source(context, row)
            # The reviewed run's grouping rows: a grouped exposure prepares
            # the measured column its groups are formed from.
            from easyicu.webserver import agent_pipeline_runs

            pending = agent_pipeline_runs.pending_review(bound_run_id)
            groups = (
                pending.get("exposure_group_labels")
                if isinstance(pending, Mapping)
                else None
            )
            compiled = plan_decisions.compile_agent_plan_configuration(
                study=context,
                agent_plan=agent_plan,
                runtime_finding_codes=runtime_codes,
                patient_cluster_available=grouping is not None,
                first_stay_coordinate_available=first_stay is not None,
                review_facts=facts if isinstance(facts, Mapping) else None,
                exposure_groups=groups if isinstance(groups, list) else None,
            )
            card = plan_decisions.trajectory_runtime_card(
                study=context,
                run=row,
                payloads=payloads,
                compiled=compiled,
            )
            if (
                trajectory_selection is not None
                or card is not None
                or confirm_recommended_default
            ):
                option, digest = trajectory_selection or ("", None)
                if (
                    card is None
                    or option != card["recommended_option_id"]
                    or not digest
                    or not hmac.compare_digest(digest, card["card_sha256"])
                ):
                    raise plan_decisions.PlanDecisionError(
                        "plan_decision_card_mismatch",
                        "Confirm the current fixed-window trajectory option.",
                    )
            updated = study_contexts.upsert_context(
                {"id": context_id, **compiled.patch},
                expected_revision=current_revision,
                require_revision=True,
                lifecycle_write=False,
            )
            plan_review_progress.record_choice(
                before=context,
                after=updated,
                run=row,
                decision_code=plan_review_progress.AGENT_PLAN_CONFIGURATION_CHOICE[0],
                option_id=plan_review_progress.AGENT_PLAN_CONFIGURATION_CHOICE[1],
                **(
                    {"confirmation_source": "system"}
                    if confirm_recommended_default
                    else {}
                ),
            )
        except plan_decisions.PlanDecisionError as exc:
            raise PiCopilotError(
                exc.code,
                str(exc),
                status_code=409,
                details=exc.details,
            ) from exc
        except study_contexts.StudyContextError as exc:
            raise PiCopilotError(
                str(
                    exc.detail.get("error") or "agent_plan_configuration_update_blocked"
                ),
                "The StudyContext owner rejected the Agent plan projection.",
                status_code=409,
                details=exc.detail,
            ) from exc
        record.binding = self._binding_for_context(updated, run_id=bound_run_id)
        self._save_record(record)
        from .demo_planning_source import raw_choice_needs_reconfirmation

        source_reconfirmation = (
            trajectory_selection is not None
            and raw_choice_needs_reconfirmation(updated)
        )
        return {
            "ok": True,
            "status": "compiled",
            **(
                {"confirmation_source": "system"} if confirm_recommended_default else {}
            ),
            "code": "agent_plan_configuration_compiled",
            "study_context_id": context_id,
            "study_context_revision": int(updated.get("revision") or 0),
            "source_run_id": bound_run_id,
            "runtime_finding_codes": list(compiled.runtime_finding_codes),
            "next_action": "continue_review" if source_reconfirmation else "fresh_plan",
        }

    def _assert_project_initialized(self, project_id: str) -> str:
        clean = str(project_id or "").strip()
        if not clean or not self.project_store.resolve(clean):
            raise PiCopilotError(
                "pi_project_not_initialized",
                "Initialize the EasyICU project before opening its governed resources.",
                status_code=409,
            )
        return clean

    def get_workspace_file(
        self,
        *,
        project_id: str,
        relative_file: str,
    ) -> Dict[str, Any]:
        clean = self._assert_project_initialized(project_id)
        return {
            "ok": True,
            "artifact": self.workspace.read_file(clean, relative_file),
        }

    def get_project_workflow(self, *, project_id: str) -> Dict[str, Any]:
        """Return the path-free project workflow compiled from owner receipts."""

        clean = self._assert_project_initialized(project_id)
        study_context_id = self.project_store.resolve(clean)
        projection = build_project_workflow_projection(
            study_context_id=study_context_id,
            include_starting=True,
        )
        return {
            "ok": True,
            "project_id": clean,
            **projection.model_dump(mode="json"),
            # Project memory derives connection state from persisted session records.
            "connection_state": {
                row.session_id: row.conversation_provider.public_projection()
                for row in self._read_records()
                if row.project_id == clean and row.uses_unified_model_connection
            },
        }

    def get_workspace_download(
        self,
        *,
        project_id: str,
        relative_file: str,
        expected_sha256: str,
    ) -> Dict[str, Any]:
        clean = self._assert_project_initialized(project_id)
        return {
            "ok": True,
            "artifact": self.workspace.download_file(
                clean, relative_file, expected_sha256=expected_sha256
            ),
        }

    def get_workspace_preview(
        self,
        *,
        project_id: str,
        relative_file: str,
        checked_sha256: str,
    ) -> Dict[str, Any]:
        clean = self._assert_project_initialized(project_id)
        return {
            "ok": True,
            "artifact": self.workspace.preview_file(
                clean,
                relative_file,
                checked_sha256=checked_sha256,
            ),
        }

    def begin_workspace_runtime_qa(
        self,
        *,
        project_id: str,
        relative_file: str,
        checked_sha256: str,
    ) -> Dict[str, Any]:
        from .workspace_runtime_qa import contract_from_html

        artifact = self.get_workspace_preview(
            project_id=project_id,
            relative_file=relative_file,
            checked_sha256=checked_sha256,
        )["artifact"]
        return self.runtime_qa.begin(
            project_id,
            artifact["file"],
            artifact["checked_sha256"],
            contract_from_html(artifact["text"]),
        )

    def get_workspace_runtime_qa(
        self,
        *,
        project_id: str,
        relative_file: str,
        checked_sha256: str,
    ) -> Dict[str, Any]:
        from .workspace_runtime_qa import contract_preflight_receipt

        artifact = self.get_workspace_preview(
            project_id=project_id,
            relative_file=relative_file,
            checked_sha256=checked_sha256,
        )["artifact"]
        observed = self.runtime_qa.read(
            project_id, artifact["file"], artifact["checked_sha256"]
        )
        preflight = contract_preflight_receipt(
            artifact["text"], artifact["checked_sha256"], observed=observed
        )
        if preflight is not None:
            return preflight
        return observed

    def record_workspace_runtime_qa(
        self,
        *,
        project_id: str,
        relative_file: str,
        checked_sha256: str,
        nonce: str,
        report: Any,
    ) -> Dict[str, Any]:
        artifact = self.get_workspace_preview(
            project_id=project_id,
            relative_file=relative_file,
            checked_sha256=checked_sha256,
        )["artifact"]
        result = self.runtime_qa.record(
            project_id,
            artifact["file"],
            artifact["checked_sha256"],
            nonce,
            report,
        )
        # A concurrent edit invalidates the read-back as well as future reads.
        self.get_workspace_preview(
            project_id=project_id,
            relative_file=relative_file,
            checked_sha256=checked_sha256,
        )
        return result

    def get_data_package_review(
        self,
        *,
        project_id: str,
        study_revision: int,
        review_sha256: str,
    ) -> Dict[str, Any]:
        """Open the exact immutable review, rebuilding only the current revision."""

        clean = self._assert_project_initialized(project_id)
        study_context_id = self.project_store.resolve(clean)
        study = (
            study_contexts.get_context(study_context_id) if study_context_id else None
        )
        if not study:
            raise PiCopilotError(
                "pi_data_package_study_not_found",
                "The research project has no bound StudyContext.",
                status_code=404,
            )
        expected_revision = int(study_revision)
        current_revision = int(study.get("revision") or 0)
        from easyicu.webserver.data_package_review import (
            DataPackageReviewError,
            build_registered_data_package_review,
        )

        expected_digest = str(review_sha256 or "").strip().lower()
        try:
            payload = self.review_snapshot_store.load(
                study_id=str(study_context_id),
                revision=expected_revision,
                digest=expected_digest,
            )
        except DataPackageReviewError as exc:
            if exc.code != "data_package_review_snapshot_not_found":
                raise PiCopilotError(
                    exc.code,
                    exc.message,
                    status_code=409,
                    details=exc.details,
                ) from exc
            if expected_revision != current_revision:
                raise PiCopilotError(
                    "pi_data_package_review_snapshot_missing",
                    "The historical data-package review snapshot is unavailable.",
                    status_code=404,
                    details={
                        "expected_revision": expected_revision,
                        "current_revision": current_revision,
                        "review_sha256": expected_digest,
                    },
                ) from exc
            try:
                payload = build_registered_data_package_review(study)
            except DataPackageReviewError as build_exc:
                raise PiCopilotError(
                    build_exc.code,
                    build_exc.message,
                    status_code=409,
                    details=build_exc.details,
                ) from build_exc
            actual_digest = str(payload.get("review_sha256") or "")
            if expected_digest != actual_digest:
                raise PiCopilotError(
                    "pi_data_package_review_digest_mismatch",
                    "The requested data-package review no longer matches its owner digest.",
                    status_code=409,
                )
            try:
                self.review_snapshot_store.persist(payload)
            except DataPackageReviewError as persist_exc:
                raise PiCopilotError(
                    persist_exc.code,
                    persist_exc.message,
                    status_code=409,
                    details=persist_exc.details,
                ) from persist_exc
        except (ValueError, TypeError) as exc:
            raise PiCopilotError(
                "pi_data_package_review_snapshot_coordinates_invalid",
                "The requested data-package review coordinates are invalid.",
                status_code=409,
            ) from exc
        actual_digest = str(payload.get("review_sha256") or "")
        if expected_digest != actual_digest:
            raise PiCopilotError(
                "pi_data_package_review_digest_mismatch",
                "The requested data-package review no longer matches its owner digest.",
                status_code=409,
            )
        return {
            "ok": True,
            "payload": self._browser_artifact_payload(payload),
            "privacy": dict(payload.get("privacy") or {}),
            "governance": {
                "claim_ceiling": "pre_analysis_review",
                "reportable": False,
                "human_signoff": "not_applicable",
                "analysis_results_withheld": True,
            },
        }

    def prepare_data_package_review(self, *, project_id: str) -> Dict[str, Any]:
        """Seal a current aggregate-only package review for browser preview."""

        clean = self._assert_project_initialized(project_id)
        study_context_id = self.project_store.resolve(clean)
        study = (
            study_contexts.get_context(study_context_id) if study_context_id else None
        )
        if not study:
            raise PiCopilotError(
                "pi_data_package_study_not_found",
                "The research project has no bound StudyContext.",
                status_code=404,
            )
        from easyicu.webserver.data_package_review import (
            DataPackageReviewError,
            build_plan_bound_data_package_review,
            build_registered_data_package_review,
        )

        try:
            payload = None
            run_id = self._latest_run_id(study_context_id, project_id=clean)
            if run_id:
                try:
                    row = self._research_run_row(clean, run_id)
                    wrapper = Path(str(row.get("project_dir") or "")).resolve()
                    plan_run = (wrapper / "pipeline" / run_id).resolve()
                    if plan_run.parent == (wrapper / "pipeline").resolve():
                        payload = build_plan_bound_data_package_review(
                            study,
                            cohort_file=plan_run / "cohort.parquet",
                            plan_file=plan_run / "analysis_plan.json",
                            context_file=plan_run / "research_context.json",
                        )
                except DataPackageReviewError as exc:
                    if exc.code != "plan_bound_data_preview_files_unavailable":
                        raise
                    # Before a materialized cohort exists, the registered
                    # export remains the preview. Never hide binding drift or
                    # unreadable semantic evidence behind a different source.
                    payload = None
            if payload is None:
                payload = build_registered_data_package_review(study)
            self.review_snapshot_store.persist(payload)
        except DataPackageReviewError as exc:
            raise PiCopilotError(
                exc.code,
                exc.message,
                status_code=409,
                details=exc.details,
            ) from exc
        return {
            "ok": True,
            "resource": {
                "kind": "data_package_review",
                "study_context_id": str(study_context_id),
                "study_revision": int(study.get("revision") or 0),
                "review_sha256": str(payload.get("review_sha256") or ""),
                "label": "Analysis data preview",
                "media_type": "application/json",
            },
            "governance": {
                "claim_ceiling": "pre_analysis_review",
                "reportable": False,
                "analysis_results_withheld": True,
            },
        }

    def get_data_workbench_snapshot(
        self,
        *,
        project_id: str,
        snapshot_sha256: str,
    ) -> Dict[str, Any]:
        """Open one exact project-scoped browser-only Data Workbench snapshot."""

        clean = self._assert_project_initialized(project_id)
        try:
            snapshot = self.data_workbench_snapshot_store.load(
                project_id=clean,
                digest=str(snapshot_sha256 or ""),
            )
        except CopilotDataWorkbenchError as exc:
            status_code = (
                404 if exc.code == "copilot_data_workbench_snapshot_not_found" else 409
            )
            raise PiCopilotError(
                exc.code,
                exc.message,
                status_code=status_code,
                details=exc.details,
            ) from exc
        return {
            "ok": True,
            "view": str(snapshot.get("view") or ""),
            "payload": self._browser_artifact_payload(snapshot.get("payload") or {}),
            "privacy": dict(snapshot.get("privacy") or {}),
            "governance": {
                "claim_ceiling": "descriptive_review",
                "reportable": False,
                "human_signoff": "not_applicable",
                "browser_only": True,
                "model_visible_patient_payload": False,
            },
        }

    def prepare_data_workbench_snapshot(self, *, project_id: str) -> Dict[str, Any]:
        """Seal a native Cohort Workbench view for the project's bound source.

        Cohort Review remains the scientific/data owner.  This method only
        resolves plan-named columns against export metadata and persists the
        owner's aggregate payload behind browser-only immutable coordinates.
        """

        clean = self._assert_project_initialized(project_id)
        study_context_id = self.project_store.resolve(clean)
        study = (
            study_contexts.get_context(study_context_id) if study_context_id else None
        )
        if not study:
            raise PiCopilotError(
                "pi_data_workbench_study_not_found",
                "The research project has no bound StudyContext.",
                status_code=404,
            )
        source = (
            study.get("data_source")
            if isinstance(study.get("data_source"), Mapping)
            else {}
        )
        source_path = str(source.get("path") or "").strip()
        if not source_path:
            raise PiCopilotError(
                "pi_data_workbench_source_not_bound",
                "The research project has no bound EasyICU data source.",
                status_code=409,
            )

        from easyicu.webserver import cohort_review, dataio

        requested_variables: list[str] = []
        materialized_analysis_path: Path | None = None
        run_id = self._latest_run_id(study_context_id, project_id=clean)
        if run_id:
            try:
                row = self._research_run_row(clean, run_id)
                wrapper = Path(str(row.get("project_dir") or "")).resolve()
                plan_path = (
                    wrapper / "pipeline" / run_id / "analysis_plan.json"
                ).resolve()
                if plan_path.parent.parent == (wrapper / "pipeline").resolve():
                    plan = json.loads(plan_path.read_text(encoding="utf-8"))
                    candidates = (plan.get("design_selection") or {}).get(
                        "candidates"
                    ) or []
                    selected = next(
                        (
                            candidate
                            for candidate in candidates
                            if isinstance(candidate, Mapping)
                            and candidate.get("disposition") == "selected"
                        ),
                        {},
                    )
                    requested_variables = [
                        str(value or "").strip().lower()
                        for value in (selected.get("required_variables") or [])
                        if str(value or "").strip()
                    ][:12]
                    run_cohort = (plan_path.parent / "cohort.parquet").resolve()
                    immutable_input = (
                        wrapper / "pipeline_input" / "web_research_universe.parquet"
                    ).resolve()
                    if run_cohort.parent == plan_path.parent and run_cohort.is_file():
                        materialized_analysis_path = run_cohort
                    elif (
                        immutable_input.parent == (wrapper / "pipeline_input").resolve()
                        and immutable_input.is_file()
                    ):
                        materialized_analysis_path = immutable_input
            except (
                OSError,
                ValueError,
                TypeError,
                json.JSONDecodeError,
                PiCopilotError,
            ):
                requested_variables = []
                materialized_analysis_path = None

        description = dataio.describe_export_source(source_path)
        files = [
            row for row in (description.get("files") or []) if isinstance(row, Mapping)
        ]
        suffixes = ("_maximum", "_minimum", "_median", "_mean", "_max", "_min")
        identifier_columns = {
            "stay_id",
            "subject_id",
            "hadm_id",
            "icustay_id",
            "patientunitstayid",
        }
        feature_ids: list[str] = []
        for requested in requested_variables:
            if requested in identifier_columns:
                continue
            aliases = [requested]
            aliases.extend(
                requested[: -len(suffix)]
                for suffix in suffixes
                if requested.endswith(suffix) and len(requested) > len(suffix)
            )
            match = next(
                (
                    f"{row.get('module')}:{column}"
                    for alias in aliases
                    for row in files
                    for column in (row.get("columns") or [])
                    if str(column).strip().lower() == alias
                    and str(row.get("module") or "").strip()
                ),
                "",
            )
            if match and match not in feature_ids:
                feature_ids.append(match)
            if len(feature_ids) >= 4:
                break

        try:
            # A completed or reviewable run owns the exact cohort that its
            # plan and results consumed.  Prefer that immutable input even
            # while the broader export remains online; resolving plan tokens
            # back to similarly named source columns can visualize a different
            # feature (for example raw sepsis3_sofa1 instead of the analysed
            # sep3_sofa1_max).  The registered export is only the fallback
            # before a run-scoped cohort exists.
            if materialized_analysis_path is not None:
                owner_payload = cohort_review.materialized_analysis_review(
                    materialized_analysis_path,
                    requested_variables,
                )
            elif files:
                body: Dict[str, Any] = {"source_path": source_path}
                if feature_ids:
                    body["selected_features"] = feature_ids
                owner_payload = cohort_review.cohort_review_summary(body)
            else:
                reason = str(description.get("error") or "source_not_available")
                raise cohort_review.CohortReviewError({"error": reason})
            snapshot_payload = {
                key: owner_payload.get(key)
                for key in (
                    "source",
                    "summary",
                    "groups",
                    "feature_catalog",
                    "feature_selection",
                    "selected_feature_distributions",
                    "coverage",
                    "quality",
                    "survival_analysis",
                    "blocked_features",
                    "provenance",
                )
            }
            snapshot = build_data_workbench_snapshot(
                project_id=clean,
                view=(
                    "feature_distribution"
                    if feature_ids or requested_variables
                    else "cohort_summary"
                ),
                title=(
                    "Analysis data and feature distributions"
                    if feature_ids or requested_variables
                    else "Cohort review"
                ),
                payload=snapshot_payload,
                privacy=(
                    owner_payload.get("privacy")
                    if isinstance(owner_payload.get("privacy"), Mapping)
                    else {}
                ),
            )
            self.data_workbench_snapshot_store.persist(snapshot)
        except cohort_review.CohortReviewError as exc:
            reason = str((exc.detail or {}).get("error") or "cohort_review_blocked")
            raise PiCopilotError(
                reason,
                "The Cohort Review owner could not prepare this analysis-data view.",
                status_code=409,
                details={"owner": "easyicu.webserver.cohort_review"},
            ) from exc
        except CopilotDataWorkbenchError as exc:
            raise PiCopilotError(
                exc.code,
                exc.message,
                status_code=409,
                details=exc.details,
            ) from exc
        return {
            "ok": True,
            "resource": {
                "kind": "data_workbench_snapshot",
                "view": str(snapshot.get("view") or ""),
                "snapshot_sha256": str(snapshot.get("snapshot_sha256") or ""),
                "label": "Analysis data preview",
                "media_type": "application/json",
            },
            "governance": {
                "claim_ceiling": "descriptive_review",
                "reportable": False,
                "browser_only": True,
            },
        }

    @staticmethod
    def _browser_artifact_payload(value: Any) -> Any:
        """Remove host-only paths while retaining bounded structured results.

        ``relative_path`` is the only path-shaped browser field. Future artifact
        schemas therefore fail closed instead of relying on an ever-growing
        blacklist of host path key names.
        """

        if isinstance(value, Mapping):
            projected: Dict[str, Any] = {}
            for key, child in value.items():
                normalized = str(key).strip().lower().replace("-", "_")
                if normalized in {"project_dir", "source_path", "cwd"}:
                    continue
                path_shaped = normalized in {
                    "path",
                    "directory",
                    "dir",
                    "root",
                    "file",
                } or normalized.endswith(
                    ("_path", "_directory", "_dir", "_root", "_file")
                )
                if path_shaped and normalized != "relative_path":
                    continue
                projected[str(key)] = PiCopilotService._browser_artifact_payload(child)
            return projected
        if isinstance(value, list):
            return [PiCopilotService._browser_artifact_payload(item) for item in value]
        return value

    def _research_run_row(self, project_id: str, run_id: str) -> Mapping[str, Any]:
        """Resolve one run through the project binding authority."""

        clean_project = self._assert_project_initialized(project_id)
        study_context_id = self.project_store.resolve(clean_project)
        clean_run = str(run_id or "").strip()
        rows = list_bound_run_history(
            study_context_id=study_context_id,
            project_root=research_pipeline_project_root(study_context_id),
            limit=200,
        )
        row = next(
            (
                item
                for item in rows
                if isinstance(item, Mapping) and item.get("run_id") == clean_run
            ),
            None,
        )
        if row is None:
            raise PiCopilotError(
                "pi_research_run_not_found",
                "The requested EasyICU run does not belong to this research project.",
                status_code=404,
                details={"run_id": clean_run},
            )
        return row

    def get_research_artifact(
        self,
        *,
        project_id: str,
        run_id: str,
        artifact_name: str,
        expected_sha256: str | None = None,
    ) -> Dict[str, Any]:
        """Resolve a run artefact through project authority without exposing paths."""

        clean_run = str(run_id or "").strip()
        clean_artifact = str(artifact_name or "").strip()
        row = self._research_run_row(project_id, clean_run)
        loaded = agent_runs.read_run_artifact(
            str(row.get("project_dir") or ""),
            clean_artifact,
        )
        if not loaded.get("ok"):
            code = str(loaded.get("error") or "pi_research_artifact_unavailable")
            if code == "artifact_privacy_scan_failed":
                raise PiCopilotError(
                    "pi_research_artifact_privacy_blocked",
                    "The artefact preview was withheld by the EasyICU privacy scan.",
                    status_code=409,
                    details={"artifact": clean_artifact},
                )
            raise PiCopilotError(
                code,
                "The requested EasyICU run artefact is unavailable.",
                status_code=404 if code == "artifact_not_found" else 400,
                details={"artifact": clean_artifact},
            )
        privacy_scan = loaded.get("privacy_scan") or {}
        if not privacy_scan.get("passed"):
            raise PiCopilotError(
                "pi_research_artifact_privacy_blocked",
                "The artefact preview was withheld by the EasyICU privacy scan.",
                status_code=409,
                details={"artifact": clean_artifact},
            )
        metadata = loaded.get("artifact") or {}
        clean_expected = str(expected_sha256 or "").strip().lower()
        observed_sha256 = str(metadata.get("sha256") or "").strip().lower()
        if clean_expected and (
            re.fullmatch(r"[a-f0-9]{64}", clean_expected) is None
            or observed_sha256 != clean_expected
        ):
            raise PiCopilotError(
                "pi_research_artifact_digest_mismatch",
                "The EasyICU run artefact changed after its reference was issued.",
                status_code=409,
                details={"artifact": clean_artifact},
            )
        payload = self._browser_artifact_payload(loaded.get("payload") or {})
        # Stamp the research-agent's own compiled plan semantics so the reader
        # never re-derives them from free-text method names. Projection only:
        # the persisted artefact and its plan_sha256 are untouched.
        payload = project_plan_reader_fields(clean_artifact, payload)
        encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        if len(encoded) > MAX_RESEARCH_ARTIFACT_PREVIEW_BYTES:
            raise PiCopilotError(
                "pi_research_artifact_preview_too_large",
                "The artefact exceeds the bounded browser preview contract.",
                status_code=413,
                details={
                    "artifact": clean_artifact,
                    "bytes": len(encoded),
                    "max_bytes": MAX_RESEARCH_ARTIFACT_PREVIEW_BYTES,
                },
            )
        review = agent_runs.read_run_review(str(row.get("project_dir") or ""))
        if not review.get("ok"):
            raise PiCopilotError(
                str(
                    review.get("error") or "pi_research_artifact_governance_unavailable"
                ),
                "The EasyICU run governance state is unavailable for this artefact.",
                status_code=409,
                details={"artifact": clean_artifact},
            )
        governance = agent_runs.project_artifact_governance(
            review,
            artifact=loaded.get("artifact") or {},
        )
        if not governance.get("ok"):
            raise PiCopilotError(
                str(
                    governance.get("error") or "pi_research_artifact_governance_invalid"
                ),
                "The EasyICU run governance state is invalid for this artefact.",
                status_code=409,
                details={"artifact": clean_artifact},
            )
        return {
            "ok": True,
            "run_id": clean_run,
            "artifact": {
                "name": metadata.get("name") or clean_artifact,
                "bytes": metadata.get("bytes"),
                "sha256": metadata.get("sha256"),
                "kind": metadata.get("kind") or "json",
                "media_type": "application/json",
            },
            "payload": payload,
            "privacy": {"passed": True},
            "governance": {
                key: value for key, value in governance.items() if key != "ok"
            },
        }

    def get_research_artifact_download(
        self,
        *,
        project_id: str,
        run_id: str,
        artifact_name: str,
        expected_sha256: str,
    ) -> Dict[str, Any]:
        """Export the governed browser projection, not private host JSON."""

        preview = self.get_research_artifact(
            project_id=project_id,
            run_id=run_id,
            artifact_name=artifact_name,
            expected_sha256=expected_sha256,
        )
        exported = {
            "kind": "easyicu_review_export",
            "source_artifact": preview["artifact"],
            "run_id": preview["run_id"],
            "payload": preview["payload"],
            "governance": preview["governance"],
        }
        return {
            "content": json.dumps(exported, ensure_ascii=False, indent=2).encode(
                "utf-8"
            ),
            "media_type": "application/json",
        }

    def get_research_evidence_preview(
        self,
        *,
        project_id: str,
        run_id: str,
        evidence_id: str,
        expected_sha256: str,
    ) -> Dict[str, Any]:
        """Return one digest-pinned evidence preview without exposing host paths."""

        clean_run = str(run_id or "").strip()
        clean_evidence = str(evidence_id or "").strip()
        clean_sha = str(expected_sha256 or "").strip().lower()
        row = self._research_run_row(project_id, clean_run)
        project_dir = str(row.get("project_dir") or "")
        # Keep governance at wrapper scope, but preview the digest-pinned
        # record from the concrete pipeline run that owns the registry.
        evidence_run_dir = run_step_trace.pipeline_run_dir(project_dir, clean_run)
        if clean_evidence == "preplan_literature_bundle":
            # Failed wrappers retain the concrete pipeline in one child whose
            # id differs from the wrapper id. Resolve it only through the
            # authorized wrapper, its study identity, audit and registry.
            binding = run_step_trace.failed_literature_preview_binding(
                Path(project_dir),
                wrapper_run_id=clean_run,
                study_id=str(row.get("study_id") or ""),
            )
            if binding is not None:
                evidence_run_dir = binding[0]
        loaded = agent_runs.read_run_evidence_preview(
            str(evidence_run_dir), clean_evidence, clean_sha
        )
        if not loaded.get("ok"):
            code = str(loaded.get("error") or "evidence_preview_unavailable")
            if code == "evidence_preview_privacy_scan_failed":
                raise PiCopilotError(
                    "pi_research_evidence_privacy_blocked",
                    "The evidence preview was withheld by the EasyICU privacy scan.",
                    status_code=409,
                    details={"evidence_id": clean_evidence},
                )
            raise PiCopilotError(
                code,
                str(loaded.get("message") or "The evidence preview is unavailable."),
                status_code=404 if code == "evidence_preview_not_found" else 409,
                details={"evidence_id": clean_evidence},
            )
        if clean_evidence == "preplan_literature_bundle":
            checked = loaded.get("payload") or {}
            if (
                not isinstance(checked, Mapping)
                or checked.get("kind") != "log"
                or checked.get("producer") != "hypothesis_blueprint"
                or checked.get("generation_mode") != "deterministic_skill"
                or checked.get("renderer") not in {"literature_cards", "metadata"}
            ):
                raise PiCopilotError(
                    "pi_research_evidence_literature_binding_invalid",
                    "The registered literature changed or is not a supported candidate preview.",
                    status_code=409,
                    details={"evidence_id": clean_evidence},
                )
        privacy_scan = loaded.get("privacy_scan") or {}
        if not privacy_scan.get("passed"):
            raise PiCopilotError(
                "pi_research_evidence_privacy_blocked",
                "The evidence preview was withheld by the EasyICU privacy scan.",
                status_code=409,
                details={"evidence_id": clean_evidence},
            )
        payload = self._browser_artifact_payload(loaded.get("payload") or {})
        encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        if len(encoded) > MAX_RESEARCH_ARTIFACT_PREVIEW_BYTES:
            raise PiCopilotError(
                "pi_research_evidence_preview_too_large",
                "The evidence projection exceeds the bounded browser contract.",
                status_code=413,
                details={"evidence_id": clean_evidence, "bytes": len(encoded)},
            )
        review = agent_runs.read_run_review(project_dir)
        if not review.get("ok"):
            raise PiCopilotError(
                str(
                    review.get("error") or "pi_research_evidence_governance_unavailable"
                ),
                "The run governance state is unavailable for this evidence.",
                status_code=409,
                details={"evidence_id": clean_evidence},
            )
        governance = agent_runs.project_artifact_governance(review)
        if not governance.get("ok"):
            raise PiCopilotError(
                str(
                    governance.get("error") or "pi_research_evidence_governance_invalid"
                ),
                "The run governance state is invalid for this evidence.",
                status_code=409,
                details={"evidence_id": clean_evidence},
            )
        return {
            "ok": True,
            "run_id": clean_run,
            "payload": payload,
            "privacy": {"passed": True},
            "governance": {
                key: value for key, value in governance.items() if key != "ok"
            },
        }

    def get_research_step(
        self,
        *,
        project_id: str,
        run_id: str,
        step_id: str,
    ) -> Dict[str, Any]:
        """Return one executed step of a project run, addressed by its ids."""

        clean_run = str(run_id or "").strip()
        clean_step = str(step_id or "").strip()
        row = self._research_run_row(project_id, clean_run)
        run_dir = run_step_trace.pipeline_run_dir(
            str(row.get("project_dir") or ""), clean_run
        )
        try:
            step = run_step_trace.project_step_detail(
                run_dir,
                clean_step,
                source=run_step_trace.wrapper_source(str(row.get("project_dir") or "")),
            )
        except run_step_trace.RunStepDetailError as exc:
            raise PiCopilotError(
                exc.code,
                exc.message,
                status_code=exc.status_code,
                details={"step_id": clean_step[:160]},
            ) from exc
        return {"ok": True, "run_id": clean_run, "step": step}

    def get_research_document(
        self,
        *,
        project_id: str,
        run_id: str,
        document_name: str,
        expected_sha256: str | None = None,
    ) -> Dict[str, Any]:
        """Return one fixed, receipt-bound manuscript document for preview."""

        clean_run = str(run_id or "").strip()
        clean_name = str(document_name or "").strip()
        row = self._research_run_row(project_id, clean_run)
        project_dir = str(row.get("project_dir") or "")
        loaded = agent_runs.read_run_artifact_bytes(project_dir, clean_name)
        if not loaded.get("ok"):
            code = str(loaded.get("error") or "pi_research_document_unavailable")
            raise PiCopilotError(
                code,
                "The requested EasyICU manuscript document is unavailable.",
                status_code=404 if code == "artifact_not_found" else 400,
                details={"document": clean_name},
            )
        review = agent_runs.read_run_review(project_dir)
        if not review.get("ok"):
            raise PiCopilotError(
                str(
                    review.get("error") or "pi_research_document_governance_unavailable"
                ),
                "The EasyICU run governance state is unavailable for this document.",
                status_code=409,
                details={"document": clean_name},
            )
        artifact = next(
            (
                item
                for item in (review.get("artifacts") or [])
                if isinstance(item, Mapping) and item.get("name") == clean_name
            ),
            None,
        )
        if artifact is None:
            raise PiCopilotError(
                "pi_research_document_unregistered",
                "The manuscript document is not registered in this run ledger.",
                status_code=409,
                details={"document": clean_name},
            )
        payloads = review.get("artifact_payloads")
        payloads = payloads if isinstance(payloads, Mapping) else {}
        ledger = payloads.get("evidence_ledger.json")
        ledger = ledger if isinstance(ledger, Mapping) else {}
        registered = next(
            (
                item
                for item in (ledger.get("artifacts") or [])
                if isinstance(item, Mapping) and item.get("name") == clean_name
            ),
            None,
        )
        registered_sha256 = (
            str(registered.get("sha256") or "").lower()
            if isinstance(registered, Mapping)
            else ""
        )
        current_sha256 = hashlib.sha256(loaded["content"]).hexdigest()
        if (
            not re.fullmatch(r"[a-f0-9]{64}", registered_sha256)
            or current_sha256 != registered_sha256
            or (expected_sha256 is not None and current_sha256 != expected_sha256)
        ):
            raise PiCopilotError(
                "pi_research_document_digest_mismatch",
                "The requested EasyICU document does not match its run ledger binding.",
                status_code=409,
                details={"document": clean_name},
            )
        governance = agent_runs.project_artifact_governance(
            review,
            artifact={**artifact, "sha256": current_sha256},
        )
        if not governance.get("ok"):
            raise PiCopilotError(
                str(
                    governance.get("error") or "pi_research_document_governance_invalid"
                ),
                "The EasyICU governance projection is invalid for this document.",
                status_code=409,
                details={"document": clean_name},
            )
        return {
            "content": loaded["content"],
            "media_type": loaded["media_type"],
            "claim_ceiling": governance.get("claim_ceiling") or "unsupported",
        }

    def _replay_jobs_with_literature(
        self,
        record: PiSessionRecord,
        replay: Mapping[str, Any],
    ) -> list[Dict[str, Any]]:
        """Add current, bounded facts to failed jobs without rewriting replay.

        The replay digest continues to describe the stored conversation; this
        separate display projection is rebuilt only from that project's own
        wrapper, pipeline coordinate, audit event and registered evidence.
        """
        source_jobs = replay.get("child_jobs")
        if not isinstance(source_jobs, list):
            return []
        jobs_out = [
            project_archived_job_stop(job)
            for job in source_jobs
            if isinstance(job, Mapping)
        ]
        candidates: list[tuple[Dict[str, Any], Dict[str, Any]]] = []
        for job in jobs_out:
            if job.get("kind") != "agent-run" or job.get("status") != "failed":
                continue
            progress = job.get("progress")
            if not isinstance(progress, list):
                continue
            job["progress"] = [
                dict(row) if isinstance(row, Mapping) else row for row in progress
            ]
            literature = [
                row
                for row in job["progress"]
                if isinstance(row, dict) and row.get("action") == "literature_build"
            ]
            for event in literature:
                # A previously displayed fact is not current after evidence
                # changes or disappears; recheck it on every replay.
                event.pop("literature_record_registered", None)
                event.pop("query_count", None)
                event.pop("record_count", None)
                event.pop("literature_evidence", None)
            if len(literature) == 1:
                candidates.append((job, literature[0]))
        if not candidates or not record.binding.study_context_id:
            return jobs_out
        study_id = str(record.binding.study_context_id)
        try:
            if self.project_store.resolve(str(record.project_id)) != study_id:
                return jobs_out
            root = research_pipeline_workspace().existing_project_root(study_id)
        except (PiCopilotError, OSError, ValueError):
            return jobs_out
        if root is None:
            return jobs_out
        from easyicu.webserver.run_record import RunDirectory

        # Limit work on a large archived conversation; never touch its receipts.
        for job, event in candidates[-8:]:
            job_id = str(job.get("job_id") or "")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", job_id):
                continue
            try:
                wrapper = RunDirectory.create(root, study_id, job_id).path
                facts = run_step_trace.failed_replay_literature_facts(
                    wrapper,
                    wrapper_run_id=f"run_{job_id}",
                    study_id=study_id,
                    pipeline_run_id=str(event.get("run_id") or ""),
                    event_timestamp=str(event.get("timestamp") or ""),
                )
            except (OSError, ValueError):
                continue
            event.update(facts)
        return jobs_out

    def _public_session(
        self,
        record: PiSessionRecord,
        *,
        gateway_state: Optional[Mapping[str, Any]] = None,
        include_replay: bool = True,
        replay_cursor: Optional[str] = None,
        replay_limit: int = 48,
    ) -> Dict[str, Any]:
        from .session_seal import recovery_notice

        state = gateway_state or {}
        replay = (
            self.replay_store.snapshot(
                session_id=record.session_id,
                project_id=str(record.project_id),
                cursor=replay_cursor,
                limit=replay_limit,
            )
            if include_replay
            else {"turns": [], "turn_page": {}, "child_jobs": []}
        )
        replay_turns = replay.get("turns") or []
        latest_replay_turn = (
            replay_turns[-1]
            if replay_turns and isinstance(replay_turns[-1], Mapping)
            else {}
        )
        latest_conversation_turn = next(
            (
                row
                for row in reversed(replay_turns)
                if isinstance(row, Mapping) and row.get("kind") != "host_action"
            ),
            {},
        )
        conversation_activity = str(
            record.conversation_updated_at
            or latest_replay_turn.get("started_at")
            or latest_conversation_turn.get("started_at")
            or record.created_at
        )
        has_history = bool(
            record.active_message_job_id
            or record.last_message_job_id
            or record.last_turn_status
            or latest_conversation_turn
            or replay.get("multi_database_batches")
        )
        return {
            "session_id": record.session_id,
            "project_id": record.project_id,
            "title": record.title,
            "automatic_title": _session_title_is_automatic(record.title),
            "agent_mode": record.agent_mode,
            "language": record.language,
            "preferences": record.preferences.model_dump(),
            "thinking_level": state.get("thinking_level") or record.thinking_level,
            "model": state.get("model"),
            "message_count": int(state.get("message_count") or 0),
            "has_history": has_history,
            "followup_queue": self.followups.snapshot(record.session_id),
            "history_turn_count": sum(
                1
                for row in replay_turns
                if isinstance(row, Mapping) and row.get("kind") != "host_action"
            ),
            "last_activity_at": conversation_activity,
            "streaming": bool(state.get("streaming")),
            "enabled_tools": (
                list(state.get("enabled_tools") or [])[:40]
                if isinstance(state.get("enabled_tools"), list)
                else []
            ),
            # One boundary for every user-facing reply: identifiers that only
            # mean something to the model or a developer never reach the
            # browser, and therefore never reach the next-step buttons the
            # front end parses out of this same text.
            "transcript": project_transcript(state.get("transcript")),
            "recovery_notice": recovery_notice(record.session_id) or None,
            "reply_continuation": project_recovery_state(self, record, state),
            "quick_answer_offer_retry_available": (
                record.agent_mode == "research"
                and record.last_turn_status in {"failed", "interrupted"}
                and state.get("quick_answer_offer_retry_available") is True
            ),
            "prior_failed_attempts": (
                self.replay_store.prior_failed_attempts(
                    session_id=record.session_id, project_id=str(record.project_id)
                )
                if include_replay and record.agent_mode == "workspace"
                else []
            ),
            "quick_answers": self._quick_attachments(record, replay_turns)
            if include_replay
            else [],
            # Mined ideas await the researcher's choice: no automatic plan.
            "idea_exploration_open": include_replay
            and self._idea_exploration_open(record, replay_turns),
            "transcript_page": (
                dict(state.get("transcript_page") or {})
                if isinstance(state.get("transcript_page"), Mapping)
                else {}
            ),
            "shell_usage": (
                dict(state.get("shell_usage") or {})
                if isinstance(state.get("shell_usage"), Mapping)
                else {}
            ),
            "binding": record.binding.model_dump(mode="json"),
            "data_source_authorization": record.data_source_authorization.model_dump(
                mode="json"
            ),
            # Browser-only host coordinates. Pi/model projections never
            # receive the event ids that can mint eligibility authority.
            "cohort_eligibility_selection": (
                self._cohort_eligibility_selection_projection(record)
            ),
            "research_provider": record.research_provider.public_projection(),
            "conversation_model": (
                record.conversation_provider.model
                if record.uses_unified_model_connection
                else None
            ),
            "model_connection": (
                record.conversation_provider.public_projection()
                if record.uses_unified_model_connection
                else None
            ),
            "stale": self._stale_details(record),
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "last_message_job_id": record.last_message_job_id,
            "active_message_job_id": record.active_message_job_id,
            "last_turn_status": record.last_turn_status,
            "conversation_status": self._rail_status(record),
            # What was decided, by whom and when, read from the owners that
            # recorded each decision (``decision_records``).
            "decision_records": (
                self._decision_records(record, replay.get("child_jobs") or [])
                if include_replay
                else []
            ),
            "last_turn_allowed_actions": list(record.last_turn_allowed_actions),
            "default_attached_skills": [
                ref.model_dump(mode="json", exclude_none=True)
                for ref in record.default_attached_skills
            ],
            "draft_attached_skills": [
                ref.model_dump(mode="json", exclude_none=True)
                for ref in record.draft_attached_skills
            ],
            "last_attached_skills": [
                ref.model_dump(mode="json", exclude_none=True)
                for ref in record.last_attached_skills
            ],
            "draft_mentions": [
                ref.model_dump(mode="json", exclude_none=True)
                for ref in record.draft_mentions
            ],
            "last_mentions": [
                ref.model_dump(mode="json", exclude_none=True)
                for ref in record.last_mentions
            ],
            "last_turn_events": list(latest_replay_turn.get("events") or []),
            "conversation_replay": replay,
            "archived_child_jobs": self._replay_jobs_with_literature(record, replay),
            "pinned_for_presentation": record.pinned_for_presentation,
            "session_storage": "private_local_jsonl",
            "scientific_authority": "EasyICU",
            "extension_activation": {
                "schema_version": record.extension_activation.schema_version,
                "activation_sha256": record.extension_activation.activation_sha256,
                "revision": record.extension_activation.revision,
                "skills": [
                    {
                        "name": item.name,
                        "description": item.description,
                        "digest": item.digest,
                        "stages": list(item.stages),
                    }
                    for item in record.extension_activation.skills
                ],
                "mcp_servers": [
                    {
                        "name": item.name,
                        "transport": item.transport,
                        "allowed_tools": list(item.allowed_tools),
                    }
                    for item in record.extension_activation.mcp_servers
                ],
            },
            "project_migration": (
                binding.migration_receipt.model_dump(mode="json")
                if (
                    (binding := self.project_store.binding(record.project_id))
                    and binding.migration_receipt
                )
                else None
            ),
        }

    def _reconcile_replay_execution(self, record: PiSessionRecord) -> PiSessionRecord:
        """Reconcile saved conversations with live jobs or lifecycle receipts."""

        active_job_id = str(record.active_message_job_id or "").strip()
        if active_job_id and record.last_turn_status == "running":
            job = jobs.MANAGER.get(active_job_id)
            if job is None or job.status != "running":
                record.active_message_job_id = None
                if job is not None and job.snapshot().get("interrupted") is True:
                    record.last_turn_status = "interrupted"
                elif job is not None and job.status in {"done", "failed", "cancelled"}:
                    record.last_turn_status = job.status
                else:
                    # Older or pruned jobs may have no lifecycle receipt. A
                    # saved running pointer must never look live after restart.
                    record.last_turn_status = "interrupted"
                record = self._save_record(record)
                self.replay_store.finish_turn(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job_id=active_job_id,
                    status=str(record.last_turn_status),
                )

        # Host-owned buttons launch separate child jobs and are intentionally
        # not represented by active_message_job_id. Reconcile them as well, or
        # a process restart leaves historical plan/extraction actions looking
        # live forever and blocks the next real action in the browser.
        for child_job_id in self.replay_store.running_host_action_child_job_ids(
            session_id=record.session_id,
            project_id=str(record.project_id),
        ):
            child = jobs.MANAGER.get(child_job_id)
            if child is not None and child.status == "running":
                self._watch_child_job_for_replay(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job_id=child_job_id,
                )
                continue
            terminal_status = "interrupted"
            if (
                child is not None
                and child.status in {"done", "failed", "cancelled"}
                and child.snapshot().get("interrupted") is not True
            ):
                terminal_status = child.status
            self.replay_store.finish_host_actions_for_child_job(
                session_id=record.session_id,
                project_id=str(record.project_id),
                child_job_id=child_job_id,
                status=terminal_status,
            )
            if child is not None:
                self.replay_store.archive_child_job(
                    session_id=record.session_id,
                    project_id=str(record.project_id),
                    job=project_job(child.snapshot()),
                )
        noted = record.latest_research_job
        if noted is not None and noted.state == "running":
            job = jobs.MANAGER.get(noted.job_id)
            if job is None:
                # The Web process restarted: the job ended without a record.
                self._note_research_job(record.session_id, stopped=noted)
            elif job.status != "running":
                self._note_research_job(record.session_id, project_job(job.snapshot()))
            record.latest_research_job = self._get_record(
                record.session_id
            ).latest_research_job
        self._backfill_host_action_row(record)
        return record

    def _backfill_host_action_row(self, record: PiSessionRecord) -> None:
        """Write the row a job-starting host action could not record.

        The host records it in the request that starts the job and retries
        once (``webserver.host_action_jobs``).  When both writes fail, the
        study's running job still names this conversation in its tag.
        """

        study_id = str(record.binding.study_context_id or "").strip()
        if not study_id:
            return
        try:
            study = study_contexts.get_context(study_id) or {}
        except study_contexts.StudyContextError:
            return
        job_id = str(study.get("active_job_id") or "").strip()
        job = jobs.MANAGER.get(job_id) if job_id else None
        tag = job.host_action if job is not None else None
        if (
            tag is None
            or tag.session_id != record.session_id
            or tag.project_id != str(record.project_id)
            or tag.study_context_id != study_id
        ):
            return
        if any(
            turn.get("job_id") == tag.action_id
            for turn in self.replay_store.host_action_turns(
                session_id=record.session_id,
                project_id=str(record.project_id),
            )
        ):
            return
        try:
            self.record_job_host_action(
                record.session_id,
                project_id=str(record.project_id),
                action_code=tag.action_code,
                action_key=tag.decision_key,
                child_job_id=job.id,
            )
        except PiCopilotError:
            # The next read of this conversation tries again.
            return

    def close(self) -> None:
        self._closing.set()
        self.gateway.close()
        self.codex_gateway_pool.close()


_SERVICE: Optional[PiCopilotService] = None
_SERVICE_LOCK = threading.Lock()


def get_pi_copilot_service() -> PiCopilotService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = PiCopilotService()
        return _SERVICE


def shutdown_pi_copilot_service() -> None:
    """Close the singleton without creating one during WebApp shutdown."""

    global _SERVICE
    with _SERVICE_LOCK:
        service = _SERVICE
        _SERVICE = None
    if service is not None:
        service.close()


def reset_pi_copilot_service_for_tests() -> None:
    shutdown_pi_copilot_service()


__all__ = [
    "ALLOWED_TURN_ACTIONS",
    "PRIVILEGED_ONE_SHOT_TURN_ACTIONS",
    "PiCopilotService",
    "get_pi_copilot_service",
    "shutdown_pi_copilot_service",
    "reset_pi_copilot_service_for_tests",
]
