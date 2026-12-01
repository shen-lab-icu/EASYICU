"""Typed HTTP adapters for the Pi-based Guided Copilot shell."""

from __future__ import annotations

from contextlib import suppress
from datetime import datetime
from hashlib import sha256
from html import escape as html_escape
import logging
import json
from mimetypes import guess_type
import re
from typing import Annotated, Literal, get_args
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.routing import APIRoute
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from easyicu.databases.profiles import iter_database_profiles
from easyicu.extensions.skill_attachments import AttachedSkills, Mentions
from easyicu.pi_engine.config import available_skills, validate_privacy
from easyicu.pi_engine.contracts import EngineConfig, GuardStatus
from easyicu.pi_engine.guard import _safe_files
from easyicu.pi_engine.receipts import RECEIPT_FILE, project_usage
from easyicu.pi_engine.registry import all_tools
from easyicu.pi_engine.replication_artifacts import replication_run_card
from easyicu.pi_engine.review_checkpoint import permits
from easyicu.pi_engine.run_trust import attach_run_trust
from easyicu.pi_engine.tools_results import _open_artifact
from easyicu.pi_engine.workspace import public_file
from easyicu.webserver.pi_copilot import get_pi_copilot_service
from easyicu.webserver.ideas import mining as idea_mining
from easyicu.webserver.pi_copilot.contracts import (
    PiCopilotError,
    PiProjectBindingHandoffReceipt,
    ResearchProviderBinding,
)
from easyicu.webserver.pi_copilot.provider_config import (
    DEFAULT_API_TRANSPORT,
    DEFAULT_BASE_URL,
    DEFAULT_PROVIDER,
    PiProviderConnection,
    PiProviderDeclarationState,
    declaration_error,
)
from easyicu.webserver.pi_copilot.service import RUN_MODEL_FILE
from easyicu.webserver import codex_account_sessions
from easyicu.webserver.pi_copilot import openrouter_login
from easyicu.webserver.pi_copilot.workspace_csv_download import (
    MAX_CSV_BYTES,
    csv_preview_bridge,
    is_same_origin,
    read_csv_download_form,
)
from easyicu.webserver.pi_copilot.workspace_runtime_qa import (
    RuntimeQaError,
    runtime_qa_bridge,
)
from .research_append import router as append_router
from .personal_preferences import router as preferences_router
from .pi_run_scientific_review import router as scientific_review_router
from .skill_attachments import router as skill_router
from .mentions import router as mention_router

router = APIRouter()
router.include_router(append_router)
router.include_router(skill_router)
router.include_router(mention_router)
router.include_router(preferences_router)
router.include_router(scientific_review_router)

ShortText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=160),
]
MessageText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=12_000),
]
ProviderText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=80),
]
CredentialText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=8192),
]
EndpointText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=2048),
]
ModelText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=256),
]
WorkspaceFileText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=240),
]
RunIdText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=160,
        pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,159}$",
    ),
]
ArtifactNameText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=6,
        max_length=160,
        pattern=r"^[A-Za-z0-9_.-]+\.json$",
    ),
]
EvidenceIdText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=160,
        pattern=r"^[A-Za-z0-9_.-]{1,160}$",
    ),
]
# One plan step of a run: a single path component, never a client path.
# Pattern shared with webserver/run_step_trace.py (STEP_ID_PATTERN).
StepIdText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=160,
        pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}$",
    ),
]
ResearchDocumentNameText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=20,
        max_length=64,
        pattern=(
            r"^(?:manuscript_scaffold\.(?:pdf|tex|bib)|manuscript_revision\.pdf|"
            r"manuscript_audit_appendix\.md|system_validation_report\.(?:html|pdf))$"
        ),
    ),
]
# D-P3-6: sha256 wire format shared with the frontend preview owner
# (src/easyicu/webserver/static/js/screens-guided-pi-preview.js uses
# /^[a-f0-9]{64}$/ in safeResource/previewUrl). No shared constant across
# languages — change both patterns together, logic unchanged.
Sha256Text = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=64,
        max_length=64,
        pattern=r"^[a-f0-9]{64}$",
    ),
]


class PiSessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    title: str = "EasyICU Copilot"
    agent_mode: Literal["research", "workspace"] = "research"
    language: Literal["en", "zh"] | None = None
    thinking_level: Literal["off", "minimal", "low", "medium", "high"] = "medium"
    external_llm_opt_in: StrictBool = False
    research_provider: Literal["api", "codex"] = "api"
    research_model: ModelText | None = None
    research_model_source: Literal["user", "recommended"] | None = None


class PiSessionRenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    title: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
    ]


class PiSessionModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    model: ModelText


class PiSessionThinkingLevelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    thinking_level: Literal["off", "minimal", "low", "medium", "high"]


class PiSessionDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    confirm: Literal[True]


class CodexLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flow: Literal["browser", "device_code"] = "browser"


class PiCohortEligibilitySelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    option_id: ShortText
    expected_revision: int = Field(ge=1)
    primary_cohort_contract_sha256: Sha256Text
    selection_event_id: Sha256Text


class PiPlanDecisionSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    decision_code: ShortText
    option_id: ShortText
    expected_revision: int = Field(ge=1)
    run_id: RunIdText
    card_sha256: Sha256Text | None = None
    confirm_recommended_default: StrictBool = False


class PiOutcomeConfirmationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    expected_revision: int = Field(ge=1)
    option_id: ShortText | None = None
    outcome_text: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def require_one_answer(self) -> PiOutcomeConfirmationRequest:
        if (self.option_id is None) == (self.outcome_text is None):
            raise ValueError("Supply one outcome option or one outcome definition.")
        return self


class PiAgentPlanConfigurationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    expected_revision: int = Field(ge=1)
    run_id: RunIdText


class PiAgentPlanConfigurationSelectionRequest(PiAgentPlanConfigurationRequest):
    confirm_recommended_default: StrictBool = False


class PiPopulationPreparationRequest(PiAgentPlanConfigurationRequest):
    proposal_sha256: Sha256Text


class PiPopulationAcceptanceRequest(PiPopulationPreparationRequest):
    criterion_id: str = Field(pattern=r"^c[1-9][0-9]?$", max_length=3)


class PiIdeaSourceRequest(BaseModel):
    """One bounded source seed already parsed by the existing Idea owner."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["pdf", "url", "manual"]
    title: Annotated[str, StringConstraints(strip_whitespace=True, max_length=220)] = ""
    excerpt: Annotated[
        str, StringConstraints(strip_whitespace=True, max_length=1200)
    ] = ""
    journal: Annotated[
        str, StringConstraints(strip_whitespace=True, max_length=160)
    ] = ""
    year: int | None = Field(default=None, ge=1800, le=2200)
    doi: Annotated[str, StringConstraints(strip_whitespace=True, max_length=240)] = ""
    pmid: Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)] = ""
    url: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2048)] = ""
    source_file_name: Annotated[
        str, StringConstraints(strip_whitespace=True, max_length=240)
    ] = ""
    source_file_sha256: Sha256Text | None = None


class PiMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queue_if_busy: StrictBool = False
    attached_skills: AttachedSkills | None = None
    mentions: Mentions | None = None

    project_id: ShortText
    message: MessageText
    idea_source: PiIdeaSourceRequest | None = None
    allowed_actions: list[
        Literal[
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
        ]
    ] = Field(
        default_factory=list,
        max_length=9,
    )
    turn_intent: (
        Literal[
            "confirm_formal_plan_generation",
            "confirm_fresh_plan_generation",
            "confirm_exposure_arrangement",
            "confirm_planner_checkpoint_resume",
            "advance_after_data_source_confirmation",
            "idea_discovery_entry",
            "idea_mining_entry",
            "idea_mining_candidate_selection",
            "implement_scientific_question",
            "data_first_entry",
            "clarify_research_entry",
        ]
        | None
    ) = None
    # Host-set provenance of the message text. A clicked option whose text
    # the model authored is `model_option`; it can continue the conversation
    # but never mints a privileged one-turn grant, which only typed user text
    # or host-authored controls may do.
    message_origin: Literal["typed", "model_option", "host_prompt"] | None = None


class PiContinueReplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    source_error_entry_id: ShortText


class PiRegenerateRequest(PiMessageRequest):
    user_entry_id: ShortText
    regeneration_intent: (
        Literal[
            "user_edited_message",
            "replace_plan_response_preserve_study",
        ]
        | None
    ) = None


class PiDataSourceAuthorizationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    action: Literal[
        "reuse_project_source",
        "use_study_required_data",
        "use_registered_source",
        "begin_local_selection",
        "begin_full_data_selection",
        "confirm_selected_source",
        "cancel_local_selection",
        "use_official_demo_raw_for_plan",
    ]
    database: str | None = None
    source_id: ShortText | None = None
    expected_revision: StrictInt | None = Field(default=None, ge=1)
    offer_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    confirm_recommended_default: StrictBool = False

    @model_validator(mode="after")
    def _require_exact_planning_offer(self):
        if self.confirm_recommended_default:
            if (
                self.action != "use_registered_source"
                or self.expected_revision is None
                or not self.offer_sha256
                or not self.database
                or not self.source_id
            ):
                raise ValueError("Confirm the current recommended registered export.")
        elif self.action == "use_official_demo_raw_for_plan":
            if (
                self.expected_revision is None
                or self.offer_sha256 is None
                or self.database is not None
                or self.source_id is not None
            ):
                raise ValueError(
                    "Choose the displayed official Demo planning source without overrides."
                )
        elif self.expected_revision is not None or self.offer_sha256 is not None:
            raise ValueError("This source action does not accept a planning offer.")
        return self

    @field_validator("database")
    @classmethod
    def _require_database_profile_key(cls, value: str | None) -> str | None:
        if value is not None and value not in {
            profile.key for profile in iter_database_profiles()
        }:
            raise ValueError("Choose one exact supported database profile key.")
        return value


class PiAbortRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    message_job_id: ShortText | None = None


class PiProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText


class PiHostActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    action_code: Literal[
        "auto_generate_plan",
        "generate_plan",
        "auto_revise_plan",
        "prepare_analysis_data",
        "execute_plan",
        "retry_analysis",
        "review_prepared_data",
        "review_results",
        "review_result_tables",
        "review_figures",
        "review_manuscript",
        "review_scientific_review",
    ]
    action_key: ShortText
    child_job_id: ShortText | None = None


class PiTargetTrialProposalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    study_context_id: ShortText
    expected_revision: StrictInt = Field(ge=1)
    proposal_sha256: Sha256Text


class PiTargetTrialApprovalRequest(BaseModel):
    """The researcher's click on the target trial card the page shows."""

    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    study_context_id: ShortText
    expected_revision: StrictInt = Field(ge=0)
    compile_sha256: Sha256Text
    n_lines_confirmed: StrictInt = Field(ge=1)


class PiQuickApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: ShortText
    card_sha256: Sha256Text
    accept_substitutions: StrictBool = False


class PiQuickExpandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: ShortText


class PiPresentationPinRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    pinned: StrictBool = True


class PiSessionMaintenanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["audit", "quarantine", "restore"] = "audit"
    confirm: StrictBool = False
    quarantine_id: ShortText | None = None


class PiProjectInitializeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ShortText
    title: str = "EasyICU Copilot"
    confirm_initialization: StrictBool = False
    binding_receipt: PiProjectBindingHandoffReceipt | None = None


class PiProviderConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: ProviderText = "easyicu-local"
    api_key: CredentialText = ""
    base_url: EndpointText = "http://127.0.0.1:8317/v1"
    model: ModelText | None = None
    api_transport: Literal[
        "anthropic-messages",
        "google-generative-ai",
        "openai-completions",
        "openai-responses",
    ] = "openai-completions"
    enable_ai: StrictBool = False
    remember_key: StrictBool | None = None
    data_handling: Literal[
        "on_device", "zero_retention_declared", "user_accepted_external", "unspecified"
    ] = "unspecified"
    inference_location: Literal["on_device", "unspecified"] = "unspecified"
    credential_source: Literal["typed", "openrouter_login"] = "typed"


class PiProviderModelsRequest(BaseModel):
    """Connection inputs only; the store owns credential/transport validation."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderText = DEFAULT_PROVIDER
    api_key: str = ""
    base_url: EndpointText = DEFAULT_BASE_URL
    api_transport: str = DEFAULT_API_TRANSPORT
    enable_ai: StrictBool = False
    credential_source: Literal["typed", "openrouter_login"] = "typed"


class PiOpenRouterLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enable_ai: StrictBool = False


class PiProviderDeclarationRequest(BaseModel):
    """No actor or role is accepted from the browser or a model."""

    model_config = ConfigDict(extra="forbid")
    connection: PiProviderConnection
    value: str
    notice_key: str
    notice_version: str
    channel: str = "settings_ui"


class PiProviderModelRequest(BaseModel):
    """A model change on an already-verified connection.

    Deliberately carries no credential: the browser never holds one, and the
    store reuses the private config it already verified.
    """

    model_config = ConfigDict(extra="forbid")

    model: ModelText


def _raise_http(error: PiCopilotError) -> None:
    raise HTTPException(status_code=error.status_code, detail=error.detail) from error


class _PrivateProviderModelsRoute(APIRoute):
    """Keep FastAPI validation from echoing credential-bearing input."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def private_handler(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                _raise_http(
                    PiCopilotError(
                        "pi_provider_request_invalid",
                        "Enter valid model-service connection inputs.",
                        status_code=422,
                    )
                )

        return private_handler


def _raise_codex_http(error: codex_account_sessions.CodexAccountSessionError) -> None:
    raise HTTPException(
        status_code=400,
        detail={
            "error": error.code,
            "owner": "easyicu.webserver.codex_account_sessions",
        },
    ) from error


def _workspace_preview_document(
    *,
    file_name: str,
    artifact_html: str,
    allow_downloads: bool = False,
    download_nonce: str = "",
    runtime_nonce: str = "",
    source_sha256: str = "",
    runtime_contract: dict | None = None,
    generate_csv: bool = False,
) -> str:
    """Keep Host provenance outside the sandboxed model-authored document."""

    safe_file = html_escape(file_name, quote=True)
    bridge = ""
    if download_nonce:
        child, bridge = csv_preview_bridge(
            download_nonce,
            generate_csv=generate_csv,
            allow_downloads=allow_downloads,
        )
        artifact_html = "<!doctype html>" + child + artifact_html
    if runtime_nonce:
        child, runtime_bridge = runtime_qa_bridge(
            runtime_nonce, source_sha256, runtime_contract
        )
        artifact_html = "<!doctype html>" + child + artifact_html
        bridge += runtime_bridge
    safe_srcdoc = html_escape(artifact_html, quote=True)
    sandbox = "allow-scripts allow-downloads" if allow_downloads else "allow-scripts"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>EasyICU workspace preview · {safe_file}</title>
  <style>
    *{{box-sizing:border-box}}
    html,body{{width:100%;height:100%;margin:0}}
    body{{display:grid;grid-template-rows:auto minmax(0,1fr);background:#fff;color:#202124;font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
    header{{display:flex;flex-wrap:wrap;gap:4px 10px;padding:10px 14px;border-bottom:1px solid #ead9aa;background:#fff9e9}}
    header strong{{font-weight:700}}
    header span{{color:#5f6368}}
    iframe{{width:100%;height:100%;border:0;background:#fff}}
  </style>
</head>
<body data-easyicu-workspace-preview="unvalidated">
  <header role="note" data-easyicu-workspace-provenance>
    <strong>Workspace artifact · Unvalidated / 工作区产物 · 未验证</strong>
    <span>Not scientific evidence; unsupported for clinical or manuscript claims. / 不是科学证据；不支持临床或论文结论。</span>
  </header>
  <iframe id="easyicu-workspace-preview-content" sandbox="{sandbox}" referrerpolicy="no-referrer" title="Unvalidated workspace artifact: {safe_file}" srcdoc="{safe_srcdoc}"></iframe>
  {bridge}
</body>
</html>"""


@router.get("/api/copilot/pi/status")
def get_pi_copilot_status() -> dict:
    return get_pi_copilot_service().runtime_status()


@router.get("/api/copilot/pi/literature/sources/{pmid}")
def get_pi_copilot_literature_source(pmid: ShortText) -> dict:
    """Read one researcher-selected PubMed source with bounded PMC enrichment."""

    try:
        return idea_mining.review_literature_source(pmid)
    except idea_mining.IdeaMiningWebError as exc:
        code = str(exc.detail.get("error") or "literature_source_unavailable")
        status = (
            422
            if code == "literature_source_pmid_invalid"
            else 403
            if code == "literature_source_network_blocked"
            else 404
            if code == "literature_source_not_found"
            else 502
        )
        raise HTTPException(status_code=status, detail=exc.detail) from exc


@router.get("/api/copilot/pi/resource-status")
def get_pi_copilot_resource_status() -> dict:
    try:
        return get_pi_copilot_service().resource_status()
    except PiCopilotError as exc:
        _raise_http(exc)


class PiEngineConfigInput(EngineConfig):
    available_skills: object = Field(default=None, exclude=True)


def _call_pi_engine(fn):
    try:
        return fn()
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/engine-config")
def get_pi_engine_config(project_id: ShortText) -> dict:
    return _call_pi_engine(
        lambda: {
            **get_pi_copilot_service()
            .get_engine_config(project_id)
            .model_dump(mode="json"),
            "available_skills": available_skills(),
        }
    )


@router.put("/api/copilot/pi/engine-config")
def put_pi_engine_config(project_id: ShortText, body: PiEngineConfigInput) -> dict:
    try:
        _call_pi_engine(
            lambda: get_pi_copilot_service().set_engine_config(project_id, body)
        )
    except ValueError as exc:
        raise HTTPException(422, detail="Invalid PI engine configuration.") from exc
    return {"ok": True, "config": body.model_dump(mode="json")}


@router.get("/api/copilot/pi/engine-runs")
def get_pi_engine_runs(project_id: ShortText) -> list[dict]:
    return _call_pi_engine(
        lambda: get_pi_copilot_service().list_engine_runs(project_id)
    )


# JavaScript's Number.MAX_SAFE_INTEGER is also the receipt policy limit.
_RECEIPT_MIN_CELL_MAX = 2**53 - 1
_RUN_STATUS = ("running", "paused", "done", "failed", "cancelled", "refused")
_GUARD_STATUS = get_args(GuardStatus)
_RECEIPT_PROVIDERS = (
    f"{DEFAULT_PROVIDER} openai openrouter anthropic openai-codex codex ollama "
    "deepseek qwen google gemini mock replay local custom claude"
).split()
_MODEL_ID = r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,255}"
_ADVISORY_CATALOGUE = """\
Recount eligible flow.|flow_mismatch flow_arithmetic_mismatch flow_missing flow_count_unavailable analysis_n_unavailable analysis_n_mismatch
Verify value, unit and precision.|number_unbound quantity_kind_mismatch ci_claim_mismatch metric_claim_mismatch number_role_mismatch
Verify the registered definitions and disclosures.|definition_disclosure_missing unregistered_definition unregistered_variant event_absence_disclosure_missing unknown_absence_coded_negative absence_receipt_unreadable disclosure_profile_undeclared recorded_definition_mismatch concept_dictionary_drift
Remove identifiers and publish guarded aggregates.|small_cell_statistics identifier_in_results row_values_in_results identifier_in_manuscript row_values_in_manuscript figure_privacy_issue
Provide the corresponding readable artifact.|results_unreadable manuscript_missing manuscript_unreadable analysis_receipts_unreadable analysis_script_unreadable validator_input_missing requested_deliverable_missing
Verify time zero, eligibility and measurement windows.|invalid_time_window time_anchor_mismatch invalid_timing_records definition_window_unavailable post_time_zero_exposure post_time_zero_eligibility outcome_based_eligibility prediction_risk_set_precedes_entry event_time_before_origin_reported
Check the adjustment set and rule out outcome leakage.|adjustment_inputs_unavailable composite_exposure_unverified outcome_feature_leakage outcome_concept_leakage mediator_adjustment collider_adjustment exposure_component_adjustment feature_window_unavailable outcome_window_leakage post_prediction_time_feature adjusted_balance_unavailable post_adjustment_imbalance positivity_violation
Reconcile reported statistics with their denominators and scale.|invalid_proportion negative_result_count events_exceed_n invalid_confidence_interval estimate_outside_interval nonpositive_ratio invalid_percentage observed_rate_count_mismatch invalid_p_value invalid_auroc invalid_brier_score invalid_calibration_slope low_events_per_variable table_one_contract table_one_flow_n_mismatch table_one_group_n_mismatch table_one_n_unavailable table_one_analysis_n_mismatch confidence_interval_method_mislabeled scale_coherence_mismatch
Check analysis inputs and model assumptions.|effect_measure_unspecified requested_effect_measure_missing competing_risks_disclosure_missing cox_ph_check_missing viability_inputs_unavailable cohort_too_small minority_outcome_too_small predictor_coverage_unavailable too_few_observed_predictors variation_unavailable primary_contrast_no_variation exposure_group_spec_unavailable exposure_group_rules_overlap exposure_group_gap exposure_group_unreachable
Check the source binding and prediction evaluation design.|results_source_mismatch outcome_definition_mismatch prediction_receipt_unreadable prediction_split_unavailable prediction_metric_out_of_bounds prediction_table_inconsistent prediction_subject_overlap prediction_split_unit calibration_direction_mismatch target_trial_binding_incomplete
Reconcile replication and sensitivity results with the primary analysis.|robustness_variants_undeclared robustness_primary_unavailable robustness_variant_unavailable robustness_tier_mismatch robustness_null_inclusion_mismatch robustness_variant_repeats_primary sensitivity_count_mismatch replication_disclosure_issue
Check missingness, event times and variable coding.|lossy_numeric_coercion scalar_cast_before_reduction variable_aggregation_mismatch variable_method_mismatch registered_physiologic_exact_zero event_timing_indeterminate observation_semantics_receipt_missing event_partition_incomplete event_partition_not_closed event_receipt_contradictory conditional_time_partition_incomplete conditional_time_denominator_not_closed conditional_time_eligible_count_not_closed event_absent_with_time event_time_before_origin temporal_validity_blocked nominal_group_used_as_linear_term nominal_group_read_as_ordered single_imputation_forward_backward_fill single_imputation_interpolation single_imputation_fillna_method single_imputation_aggregate_fill single_imputation_bare_estimator
Review trajectory construction and stability tables.|degenerate_cluster_partition trajectory_future_imputation trajectory_zero_imputation cluster_stability_missing cluster_stability_resamples_invalid cluster_stability_provenance_invalid cluster_stability_replay_mismatch outcome_by_cluster_schema_missing outcome_by_cluster_replay_mismatch
Review manuscript claims and reporting requirements.|observational_causal_overclaim reader_display_label_issue manuscript_section_incomplete unknown_literature_citation incomplete_literature_reference reporting_checklist_item_open reporting_checklist_item_unavailable
Check the figure against its source and review the SVG.|figure_upstream_unavailable figure_source_mismatch figure_claim_boundary_incomplete figure_svg_unreadable figure_svg_layout_issue figure_svg_value_missing
Reconcile the deliverables with the requested analysis.|question_requirements_unreadable question_requirement_unanswered typed_requirement_not_covered typed_requirement_unknown typed_requirement_capability_gap excluded_deliverable_present
"""
_FINDING_HINTS = {}
for _row in _ADVISORY_CATALOGUE.splitlines():
    _hint, _codes = _row.split("|")
    _FINDING_HINTS.update(dict.fromkeys(_codes.split(), _hint))


@router.get("/api/copilot/pi/engine-runs/{run_id}/receipt")
def get_pi_engine_receipt(run_id: ShortText, project_id: ShortText | None = None) -> dict:
    service = get_pi_copilot_service()
    resource = service.engine_run_resource
    receipt = None
    with suppress(OSError, ValueError, RecursionError):
        run, receipt = _call_pi_engine(lambda: resource(run_id, project_id))
    if not isinstance(receipt, dict):
        raise HTTPException(404, detail={"error": "pi_run_not_found"})

    def matches(value, pattern):
        return isinstance(value, str) and re.fullmatch(pattern, value)

    def timestamp(value):
        if isinstance(value, str) and value.endswith("+00:00"):
            with suppress(ValueError):
                if datetime.fromisoformat(value).isoformat() == value:
                    return value

    def records(value):
        items = value if isinstance(value, list) else ()
        return (row for row in items if isinstance(row, dict))

    public = dict(run_id=run.name, job_id=run.name, status="unknown")
    if (status := receipt.get("status")) in _RUN_STATUS:
        public["status"] = status
    if started := timestamp(receipt.get("started")):
        public["started"] = started
    public["ended"] = timestamp(receipt.get("ended"))
    folder = run.parent / ".private" / run.name
    with suppress(OSError, ValueError, RecursionError):
        with _open_artifact(folder, RUN_MODEL_FILE) as handle:
            launch = json.loads(handle.read(4096))
        if isinstance(launch, dict):
            model = {}
            if (provider := launch.get("provider")) in _RECEIPT_PROVIDERS:
                model["provider"] = provider
            if matches(launch.get("id"), _MODEL_ID):
                model["id"] = launch["id"]
            if model:
                public["model"] = model
    if "model_usage" in receipt:
        public["model_usage"] = project_usage(receipt["model_usage"], public.get("model"))
    if "database_progress" in receipt:
        public["database_progress"] = receipt["database_progress"]
    names = {spec.name for spec in all_tools(EngineConfig())} | {"unknown_tool"}
    public["tools_called"] = []
    for row in records(receipt.get("tools_called")):
        guard, name = row.get("guard_status"), row.get("tool")
        call = dict(guard_status=guard if guard in _GUARD_STATUS else "unknown")
        if isinstance(name, str) and name in names:
            call["tool"] = name
        if stamp := timestamp(row.get("ts")):
            call["ts"] = stamp
        public["tools_called"].append(call)
    files, registrations = {}, {}
    for item in records(receipt.get("deliverables")):
        path, digest = item.get("path"), item.get("sha256")
        if _safe_files([path]) and path != RECEIPT_FILE and matches(digest, r"[a-f0-9]{64}"):
            registrations.setdefault(path, set()).add(digest)
    for path, digests in registrations.items():
        with suppress(OSError, ValueError, RuntimeError, KeyError, TypeError):
            if not (file := public_file(run, path)):
                continue
            with _open_artifact(run, path) as handle:
                raw = handle.read(MAX_CSV_BYTES + 1)
            digest = sha256(raw).hexdigest()
            if len(raw) > MAX_CSV_BYTES or digest not in digests:
                continue
            entry = files[path] = dict(path=path, bytes=len(raw), available=False)
            entry["review_state"] = "unreviewed"
            served, body = service.engine_run_file(run.name, path)
            if served == file and sha256(body).hexdigest() == digest:
                entry.update(bytes=len(body), available=True)
                if permits(folder, path, digest):
                    entry["review_state"] = "approved"
    public["deliverables"] = list(files.values())
    public["unavailable_deliverables"] = len(registrations) - len(files)
    public["validator_findings"] = []
    for row in records(receipt.get("validator_findings")):
        code, severity = row.get("code"), row.get("severity")
        if severity not in ("error", "warning") or not isinstance(code, str):
            continue
        if hint := _FINDING_HINTS.get(code):
            finding = dict(code=code, severity=severity, fix_hint=hint)
            if isinstance(location := row.get("location"), str):
                if (path := location.partition("#")[0]) in files:
                    finding["location"] = path
            public["validator_findings"].append(finding)
    public["replication"] = {"reports": [], "incomplete": True}
    config = receipt.get("engine_config")
    if isinstance(config, dict) and {"min_cell", "round_to"} <= config.keys():
        with suppress(ValueError, RecursionError):
            settings = EngineConfig.model_validate_json(json.dumps(config))
            validate_privacy(settings.model_copy(update={"engine": "pi"}))
            min_cell = settings.min_cell if settings.min_cell <= _RECEIPT_MIN_CELL_MAX else 10
            public.update(engine=settings.engine, min_cell=min_cell)
            if project_id is not None and min_cell == settings.min_cell:
                card = replication_run_card(run, receipt)
                json.dumps(card, ensure_ascii=False, allow_nan=False).encode()
                public["replication"] = card
    return attach_run_trust(run, public)


@router.api_route("/api/copilot/pi/engine-runs/{run_id}/review", methods=["GET", "POST"])
def engine_review(run_id: ShortText, project_id: ShortText, request: Request, body: dict | None = None) -> dict:
    if request.method == "POST" and (not is_same_origin(request) or body is None):
        raise HTTPException(403, detail={"error": "pi_review_refused"})
    return _call_pi_engine(lambda: get_pi_copilot_service().engine_review(run_id, project_id, body))


@router.get("/api/copilot/pi/engine-runs/{run_id}/files/{relative_path:path}")
def get_pi_engine_run_file(
    run_id: ShortText, relative_path: str, request: Request
) -> Response:
    site = [s.strip().lower() for s in request.headers.getlist("sec-fetch-site")]
    if (
        request.headers.get("origin") is not None and not is_same_origin(request)
    ) or site not in ([], ["same-origin"], ["none"]):
        raise HTTPException(
            status_code=403, detail={"error": "pi_workspace_csv_origin_blocked"}
        )
    path, body = _call_pi_engine(
        lambda: get_pi_copilot_service().engine_run_file(run_id, relative_path)
    )
    return Response(
        body,
        media_type=guess_type(path.name)[0] or "text/plain",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(path.name, safe='')}",
            "Content-Security-Policy": "sandbox; default-src 'none'",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/api/copilot/pi/session-maintenance")
def post_pi_copilot_session_maintenance(
    body: PiSessionMaintenanceRequest,
) -> dict:
    try:
        return get_pi_copilot_service().maintain_session_storage(
            action=body.action,
            confirm=body.confirm,
            quarantine_id=body.quarantine_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


def _connection_api_key(body, request: Request) -> str:
    """The typed credential, or this browser's OpenRouter sign-in for OpenRouter."""

    return openrouter_login.login_store().resolve_api_key(
        request.cookies.get(openrouter_login.COOKIE_NAME, ""),
        credential_source=body.credential_source,
        provider=body.provider,
        base_url=body.base_url,
        api_key=body.api_key,
    )


def post_pi_copilot_provider_config(
    body: PiProviderConfigRequest, request: Request, response: Response
) -> dict:
    try:
        if (
            body.data_handling != "unspecified"
            or body.inference_location != "unspecified"
        ):
            raise declaration_error("settings_only")
        result = get_pi_copilot_service().configure_provider(
            provider=body.provider,
            api_key=_connection_api_key(body, request),
            base_url=body.base_url,
            model=body.model,
            api_transport=body.api_transport,
            enable_ai=body.enable_ai,
            remember_key=body.remember_key,
            data_handling=body.data_handling,
            inference_location=body.inference_location,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    if body.credential_source == openrouter_login.CREDENTIAL_SOURCE:
        # The connection store now holds the key; the sign-in has done its job.
        openrouter_login.login_store().finish(
            request.cookies.get(openrouter_login.COOKIE_NAME, "")
        )
        response.delete_cookie(
            openrouter_login.COOKIE_NAME, path=openrouter_login.COOKIE_PATH
        )
    return result


router.add_api_route(
    "/api/copilot/pi/provider-config",
    post_pi_copilot_provider_config,
    methods=["POST"],
    route_class_override=_PrivateProviderModelsRoute,
)


@router.get("/api/copilot/pi/provider-config/credentials")
def get_pi_remembered_credentials() -> dict:
    try:
        return {
            "credentials": get_pi_copilot_service().provider_store.remembered_credentials()
        }
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/provider-config/credentials/{credential_id}/delete")
def delete_pi_remembered_credential(credential_id: str) -> dict:
    try:
        service = get_pi_copilot_service()
        with service._lock:
            if service._busy_sessions:
                raise PiCopilotError(
                    "pi_provider_config_busy",
                    "Stop the active response before deleting a key.",
                    status_code=409,
                )
            service.provider_store.delete_remembered_credential(credential_id)
        return {
            "ok": True,
            "credentials": service.provider_store.remembered_credentials(),
        }
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get(
    "/api/copilot/pi/provider-config/declaration",
    response_model=PiProviderDeclarationState,
)
def get_pi_copilot_provider_declaration() -> dict:
    try:
        return get_pi_copilot_service().provider_store.declaration_status()
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post(
    "/api/copilot/pi/provider-config/declaration",
    response_model=PiProviderDeclarationState,
)
def post_pi_copilot_provider_declaration(body: PiProviderDeclarationRequest) -> dict:
    try:
        return get_pi_copilot_service().declare_provider_data_handling(
            **body.model_dump()
        )
    except PiCopilotError as exc:
        _raise_http(exc)


def post_pi_copilot_provider_models(
    body: PiProviderModelsRequest, request: Request
) -> dict:
    try:
        return get_pi_copilot_service().discover_provider_models(
            provider=body.provider,
            api_key=_connection_api_key(body, request),
            base_url=body.base_url,
            api_transport=body.api_transport,
            enable_ai=body.enable_ai,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


router.add_api_route(
    "/api/copilot/pi/provider-config/models",
    post_pi_copilot_provider_models,
    methods=["POST"],
    route_class_override=_PrivateProviderModelsRoute,
)


@router.post("/api/copilot/pi/provider-config/openrouter/login")
def post_pi_copilot_openrouter_login(
    body: PiOpenRouterLoginRequest, request: Request, response: Response
) -> dict:
    """Start OpenRouter's PKCE sign-in; the key will come back to this host only."""

    if not body.enable_ai:
        _raise_http(
            PiCopilotError(
                "external_llm_opt_in_required",
                "Confirm external AI use before verifying the model service.",
                status_code=403,
            )
        )
    callback_url = str(request.base_url).rstrip("/") + openrouter_login.CALLBACK_PATH
    token, auth_url = openrouter_login.login_store().start(callback_url)
    response.set_cookie(
        openrouter_login.COOKIE_NAME,
        token,
        max_age=openrouter_login.LOGIN_TTL_SECONDS,
        path=openrouter_login.COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return {"ok": True, "auth_url": auth_url, "secrets_returned": False}


@router.get(openrouter_login.CALLBACK_PATH)
def get_pi_copilot_openrouter_callback(request: Request) -> Response:
    """OpenRouter returns here with a code; the browser goes back to the form."""

    token = request.cookies.get(openrouter_login.COOKIE_NAME, "")
    try:
        openrouter_login.login_store().exchange_authorization_code(
            token, request.query_params.get("code", "")
        )
    except PiCopilotError as exc:
        redirect = RedirectResponse(
            f"/?openrouter_login=failed&reason={exc.code}#guided", status_code=303
        )
        redirect.delete_cookie(
            openrouter_login.COOKIE_NAME, path=openrouter_login.COOKIE_PATH
        )
        return redirect
    return RedirectResponse("/?openrouter_login=signed_in#guided", status_code=303)


@router.post("/api/copilot/pi/sessions")
def post_pi_copilot_session(body: PiSessionCreateRequest, request: Request) -> dict:
    try:
        service = get_pi_copilot_service()
        if body.research_provider == "codex":
            try:
                selected_model = codex_account_sessions.validated_model_for_request(
                    request,
                    str(body.research_model or ""),
                    **(
                        {"source": body.research_model_source}
                        if body.research_model_source
                        else {}
                    ),
                )
                research_provider = ResearchProviderBinding(
                    provider="codex",
                    credential_source="codex_user_auth",
                    authentication_mode="chatgpt_account",
                    model=selected_model,
                    account_session_sha256=(
                        codex_account_sessions.binding_for_request(request)
                    ),
                )
            except codex_account_sessions.CodexAccountSessionError as exc:
                _raise_codex_http(exc)
        else:
            research_provider = service.verified_api_research_provider_binding()
        return service.create_session(
            project_id=body.project_id,
            title=body.title,
            agent_mode=body.agent_mode,
            language=body.language,
            thinking_level=body.thinking_level,
            external_llm_opt_in=body.external_llm_opt_in,
            research_provider=research_provider,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    except ImportError as exc:
        # A packaged app missing a module the research engine needs: say what to do
        # instead of a bare 500 (the server log keeps only the class and module).
        logging.getLogger(__name__).warning(
            "research session unavailable: %s %s", type(exc).__name__, getattr(exc, "name", "")
        )
        _raise_http(
            PiCopilotError(
                "pi_engine_dependency_missing",
                "研究引擎缺少一个组件，暂时无法开始研究对话。请从 GitHub 下载最新版 EasyICU 覆盖安装；"
                "如果仍然出现，请把「帮助」页中的诊断信息发给我们。"
                " The research engine is missing a component, so a research conversation "
                "cannot start. Install the latest EasyICU from GitHub over this version; if it "
                "still happens, send us the diagnostics from Help.",
                status_code=503,
            )
        )


@router.get("/api/copilot/pi/research-provider/codex/status")
def get_pi_copilot_codex_status(request: Request) -> dict:
    return {"ok": True, "auth": codex_account_sessions.status(request)}


@router.post("/api/copilot/pi/research-provider/codex/login")
def post_pi_copilot_codex_login(
    body: CodexLoginRequest,
    request: Request,
    response: Response,
) -> dict:
    try:
        return codex_account_sessions.start_login(
            request,
            response,
            flow=body.flow,
        )
    except codex_account_sessions.CodexAccountSessionError as exc:
        _raise_codex_http(exc)


@router.post("/api/copilot/pi/research-provider/codex/cancel")
def post_pi_copilot_codex_cancel(request: Request) -> dict:
    try:
        return codex_account_sessions.cancel_login(request)
    except codex_account_sessions.CodexAccountSessionError as exc:
        _raise_codex_http(exc)


@router.post("/api/copilot/pi/research-provider/codex/logout")
def post_pi_copilot_codex_logout(request: Request) -> dict:
    try:
        return codex_account_sessions.logout(request)
    except codex_account_sessions.CodexAccountSessionError as exc:
        _raise_codex_http(exc)


@router.get("/api/copilot/pi/research-provider/codex/models")
def get_pi_copilot_codex_models(request: Request) -> dict:
    try:
        return codex_account_sessions.models(request)
    except codex_account_sessions.CodexAccountSessionError as exc:
        _raise_codex_http(exc)


@router.post("/api/copilot/pi/research-provider/codex/model")
def post_pi_copilot_codex_model(body: PiProviderModelRequest, request: Request) -> dict:
    try:
        selected = codex_account_sessions.validated_model_for_request(
            request, body.model, source="user"
        )
        return {"ok": True, "model_selection": {"model": selected, "source": "user"}}
    except codex_account_sessions.CodexAccountSessionError as exc:
        _raise_codex_http(exc)


def post_pi_copilot_codex_verify(body: PiProviderModelRequest, request: Request) -> dict:
    try:
        codex_account_sessions.verify_selected_model(request, body.model)
    except codex_account_sessions.CodexAccountSessionError as exc:
        _raise_codex_http(exc)
    return {"ok": True}


router.add_api_route(
    "/api/copilot/pi/research-provider/codex/verify",
    post_pi_copilot_codex_verify,
    methods=["POST"],
    route_class_override=_PrivateProviderModelsRoute,
)


@router.get("/api/copilot/pi/research-provider/api/models")
def get_pi_copilot_api_models() -> dict:
    try:
        return get_pi_copilot_service().research_provider_models()
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/research-provider/model")
def post_pi_copilot_api_model(body: PiProviderModelRequest) -> dict:
    try:
        return get_pi_copilot_service().switch_research_model(body.model)
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/projects/initialize")
def post_pi_copilot_project_initialize(
    body: PiProjectInitializeRequest,
) -> dict:
    try:
        return get_pi_copilot_service().initialize_project(
            project_id=body.project_id,
            title=body.title,
            confirm_initialization=body.confirm_initialization,
            binding_receipt=body.binding_receipt,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/projects/{project_id}/workflow")
def get_pi_copilot_project_workflow(project_id: ShortText) -> dict:
    try:
        return get_pi_copilot_service().get_project_workflow(
            project_id=project_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/projects/{project_id}/workspace/file")
def get_pi_copilot_workspace_file(
    project_id: ShortText,
    file: WorkspaceFileText,
) -> dict:
    try:
        return get_pi_copilot_service().get_workspace_file(
            project_id=project_id,
            relative_file=file,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/projects/{project_id}/workspace/download")
def get_pi_copilot_workspace_download(
    project_id: ShortText,
    file: WorkspaceFileText,
    expected_sha256: Sha256Text,
) -> Response:
    try:
        payload = get_pi_copilot_service().get_workspace_download(
            project_id=project_id,
            relative_file=file,
            expected_sha256=expected_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    artifact = payload["artifact"]
    filename = str(artifact["file"]).rsplit("/", 1)[-1]
    return Response(
        content=artifact["content"],
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
            "Content-Security-Policy": "sandbox; default-src 'none'",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-EasyICU-Artifact-SHA256": artifact["sha256"],
        },
    )


@router.get(
    "/api/copilot/pi/projects/{project_id}/workspace/preview",
    response_class=HTMLResponse,
)
def get_pi_copilot_workspace_preview(
    project_id: ShortText,
    file: WorkspaceFileText,
    checked_sha256: Sha256Text,
    allow_downloads: bool = False,
    download_nonce: Annotated[str, Query(pattern=r"^(?:[a-f0-9]{64})?$")] = "",
    runtime_nonce: Annotated[str, Query(pattern=r"^(?:[a-f0-9]{64})?$")] = "",
    generate_csv: bool = False,
) -> HTMLResponse:
    try:
        service = get_pi_copilot_service()
        payload = service.get_workspace_preview(
            project_id=project_id,
            relative_file=file,
            checked_sha256=checked_sha256,
        )
        runtime_request = (
            service.runtime_qa.request(
                project_id,
                payload["artifact"]["file"],
                payload["artifact"]["checked_sha256"],
                runtime_nonce,
            )
            if runtime_nonce
            else None
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    except RuntimeQaError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": exc.code, "message": str(exc), "details": exc.details},
        ) from exc
    artifact = payload["artifact"]
    return HTMLResponse(
        content=_workspace_preview_document(
            file_name=str(artifact["file"]),
            artifact_html=str(artifact["text"]),
            allow_downloads=allow_downloads,
            download_nonce=download_nonce,
            runtime_nonce=runtime_nonce,
            source_sha256=artifact["checked_sha256"],
            runtime_contract=runtime_request,
            generate_csv=generate_csv and allow_downloads,
        ),
        headers={
            "Content-Security-Policy": (
                f"sandbox allow-scripts{' allow-downloads' if allow_downloads else ''}; "
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; img-src data:; "
                "frame-src 'self'; "
                "connect-src 'none'; form-action 'none'; base-uri 'none'; "
                "frame-ancestors 'self'"
            ),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )


class PiRuntimeQaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file: WorkspaceFileText
    checked_sha256: Sha256Text


class PiRuntimeQaReportRequest(PiRuntimeQaRequest):
    nonce: Sha256Text
    report: dict


@router.post("/api/copilot/pi/projects/{project_id}/workspace/runtime-qa")
def begin_pi_copilot_workspace_runtime_qa(
    project_id: ShortText, body: PiRuntimeQaRequest
) -> dict:
    try:
        return get_pi_copilot_service().begin_workspace_runtime_qa(
            project_id=project_id,
            relative_file=body.file,
            checked_sha256=body.checked_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    except RuntimeQaError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": exc.code, "message": str(exc), "details": exc.details},
        ) from exc


@router.get("/api/copilot/pi/projects/{project_id}/workspace/runtime-qa")
def get_pi_copilot_workspace_runtime_qa(
    project_id: ShortText,
    file: WorkspaceFileText,
    checked_sha256: Sha256Text,
) -> dict:
    try:
        return get_pi_copilot_service().get_workspace_runtime_qa(
            project_id=project_id,
            relative_file=file,
            checked_sha256=checked_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/projects/{project_id}/workspace/runtime-qa/report")
async def post_pi_copilot_workspace_runtime_qa_report(
    project_id: ShortText, request: Request
) -> dict:
    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > 32_768:
            raise HTTPException(
                status_code=413, detail={"error": "runtime_qa_report_too_large"}
            )
    try:
        body = PiRuntimeQaReportRequest.model_validate(json.loads(chunks))
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422, detail={"error": "runtime_qa_report_invalid"}
        ) from exc
    try:
        return get_pi_copilot_service().record_workspace_runtime_qa(
            project_id=project_id,
            relative_file=body.file,
            checked_sha256=body.checked_sha256,
            nonce=body.nonce,
            report=body.report,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    except RuntimeQaError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": exc.code, "message": str(exc), "details": exc.details},
        ) from exc


@router.post("/api/copilot/pi/projects/{project_id}/workspace/download-csv")
async def post_pi_copilot_workspace_csv_download(
    project_id: ShortText, request: Request
) -> Response:
    fields = await read_csv_download_form(request)
    try:
        # Reuse the checked HTML boundary; submitted text cannot read a path or
        # create a workspace file, and a changed source invalidates delivery.
        payload = get_pi_copilot_service().get_workspace_preview(
            project_id=project_id,
            relative_file=fields["file"],
            checked_sha256=fields["expected_sha256"],
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    get_pi_copilot_service().runtime_qa.note_csv_ready(
        project_id,
        payload["artifact"]["file"],
        payload["artifact"]["checked_sha256"],
    )
    return Response(
        content=fields["csv"].encode("utf-8"),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(fields['filename'], safe='')}",
            "Content-Security-Policy": "sandbox; default-src 'none'",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-EasyICU-Source-SHA256": payload["artifact"]["checked_sha256"],
        },
    )


@router.get(
    "/api/copilot/pi/projects/{project_id}/runs/{run_id}/artifacts/{artifact_name}"
)
def get_pi_copilot_research_artifact(
    project_id: ShortText,
    run_id: RunIdText,
    artifact_name: ArtifactNameText,
    expected_sha256: Sha256Text | None = None,
) -> dict:
    try:
        return get_pi_copilot_service().get_research_artifact(
            project_id=project_id,
            run_id=run_id,
            artifact_name=artifact_name,
            expected_sha256=expected_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get(
    "/api/copilot/pi/projects/{project_id}/runs/{run_id}/artifacts/{artifact_name}/download"
)
def download_pi_copilot_research_artifact(
    project_id: ShortText,
    run_id: RunIdText,
    artifact_name: ArtifactNameText,
    expected_sha256: Sha256Text,
) -> Response:
    try:
        payload = get_pi_copilot_service().get_research_artifact_download(
            project_id=project_id,
            run_id=run_id,
            artifact_name=artifact_name,
            expected_sha256=expected_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    return Response(
        content=payload["content"],
        media_type=payload["media_type"],
        headers={
            "Content-Disposition": f'attachment; filename="{artifact_name[:-5]}.review.json"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )


@router.get(
    "/api/copilot/pi/projects/{project_id}/runs/{run_id}/evidence/{evidence_id}"
)
def get_pi_copilot_research_evidence_preview(
    project_id: ShortText,
    run_id: RunIdText,
    evidence_id: EvidenceIdText,
    expected_sha256: Sha256Text,
) -> dict:
    try:
        return get_pi_copilot_service().get_research_evidence_preview(
            project_id=project_id,
            run_id=run_id,
            evidence_id=evidence_id,
            expected_sha256=expected_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/projects/{project_id}/runs/{run_id}/steps/{step_id}")
def get_pi_copilot_research_step(
    project_id: ShortText,
    run_id: RunIdText,
    step_id: StepIdText,
) -> dict:
    try:
        return get_pi_copilot_service().get_research_step(
            project_id=project_id,
            run_id=run_id,
            step_id=step_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/projects/{project_id}/data-package-review")
def get_pi_copilot_data_package_review(
    project_id: ShortText,
    study_revision: Annotated[int, Query(ge=0)],
    review_sha256: Sha256Text,
) -> dict:
    try:
        return get_pi_copilot_service().get_data_package_review(
            project_id=project_id,
            study_revision=study_revision,
            review_sha256=review_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/projects/{project_id}/data-package-review/prepare")
def post_pi_copilot_data_package_review_prepare(project_id: ShortText) -> dict:
    try:
        return get_pi_copilot_service().prepare_data_package_review(
            project_id=project_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/projects/{project_id}/data-workbench-snapshot")
def get_pi_copilot_data_workbench_snapshot(
    project_id: ShortText,
    snapshot_sha256: Sha256Text,
) -> dict:
    try:
        return get_pi_copilot_service().get_data_workbench_snapshot(
            project_id=project_id,
            snapshot_sha256=snapshot_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/projects/{project_id}/data-workbench-snapshot/prepare")
def post_pi_copilot_data_workbench_snapshot_prepare(project_id: ShortText) -> dict:
    try:
        return get_pi_copilot_service().prepare_data_workbench_snapshot(
            project_id=project_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get(
    "/api/copilot/pi/projects/{project_id}/runs/{run_id}/documents/{document_name}"
)
def get_pi_copilot_research_document(
    project_id: ShortText,
    run_id: RunIdText,
    document_name: ResearchDocumentNameText,
    expected_sha256: str | None = None,
) -> Response:
    try:
        payload = get_pi_copilot_service().get_research_document(
            project_id=project_id,
            run_id=run_id,
            document_name=document_name,
            expected_sha256=expected_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)
    return Response(
        content=payload["content"],
        media_type=str(payload["media_type"]),
        headers={
            "Content-Disposition": f'inline; filename="{document_name}"',
            "Content-Security-Policy": (
                "sandbox; default-src 'none'; style-src 'unsafe-inline'; "
                "img-src data:; frame-ancestors 'self'"
            ),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "SAMEORIGIN",
            "Referrer-Policy": "no-referrer",
            "X-EasyICU-Claim-Ceiling": str(payload["claim_ceiling"]),
        },
    )


@router.get("/api/copilot/pi/sessions")
def get_pi_copilot_sessions(
    project_id: Annotated[str, Query(min_length=1, max_length=160)],
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    agent_mode: Annotated[str | None, Query(pattern="^(research|workspace)$")] = None,
) -> dict:
    try:
        return get_pi_copilot_service().list_sessions(
            project_id=project_id,
            limit=limit,
            agent_mode=agent_mode,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/sessions/{session_id}")
def get_pi_copilot_session(
    session_id: ShortText,
    project_id: Annotated[str, Query(min_length=1, max_length=160)],
    transcript_cursor: Annotated[str | None, Query(max_length=32)] = None,
    transcript_limit: Annotated[int, Query(ge=1, le=200)] = 100,
    replay_cursor: Annotated[str | None, Query(max_length=32)] = None,
    replay_limit: Annotated[int, Query(ge=1, le=100)] = 48,
) -> dict:
    try:
        return get_pi_copilot_service().get_session(
            session_id,
            project_id=project_id,
            transcript_cursor=transcript_cursor,
            transcript_limit=transcript_limit,
            replay_cursor=replay_cursor,
            replay_limit=replay_limit,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/rename")
def post_pi_copilot_session_rename(
    session_id: ShortText,
    body: PiSessionRenameRequest,
) -> dict:
    try:
        return get_pi_copilot_service().rename_session(
            session_id,
            project_id=body.project_id,
            title=body.title,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/sessions/{session_id}/models")
def get_pi_copilot_session_models(
    session_id: ShortText,
    project_id: Annotated[str, Query(min_length=1, max_length=160)],
) -> dict:
    try:
        return get_pi_copilot_service().conversation_models(
            session_id, project_id=project_id
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/model")
def post_pi_copilot_session_model(
    session_id: ShortText, body: PiSessionModelRequest
) -> dict:
    try:
        return get_pi_copilot_service().set_conversation_model(
            session_id, **body.model_dump()
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/thinking-level")
def post_pi_copilot_session_thinking_level(
    session_id: ShortText,
    body: PiSessionThinkingLevelRequest,
) -> dict:
    try:
        return get_pi_copilot_service().set_thinking_level(
            session_id,
            project_id=body.project_id,
            thinking_level=body.thinking_level,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/delete")
def post_pi_copilot_session_delete(
    session_id: ShortText,
    body: PiSessionDeleteRequest,
) -> dict:
    try:
        return get_pi_copilot_service().delete_session(
            session_id,
            project_id=body.project_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/message")
def post_pi_copilot_message(session_id: ShortText, body: PiMessageRequest) -> dict:
    try:
        return get_pi_copilot_service().send_message(
            session_id,
            project_id=body.project_id,
            message=body.message,
            allowed_actions=body.allowed_actions,
            message_intent=body.turn_intent,
            idea_source=(body.idea_source.model_dump() if body.idea_source else None),
            message_origin=body.message_origin,
            queue_if_busy=body.queue_if_busy,
            attached_skills=body.attached_skills,
            mentions=body.mentions,
            review_mode="interactive",
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/sessions/{session_id}/followups")
def get_pi_followups(session_id: ShortText, project_id: ShortText) -> dict:
    try:
        return get_pi_copilot_service().followup_messages(
            session_id, project_id=project_id
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/followups/{item_id}/cancel")
def cancel_pi_followup(
    session_id: ShortText, item_id: ShortText, body: PiProjectRequest
) -> dict:
    try:
        return get_pi_copilot_service().cancel_followup(
            session_id, project_id=body.project_id, item_id=item_id
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/cohort-eligibility-selection")
def post_pi_copilot_cohort_eligibility_selection(
    session_id: ShortText,
    body: PiCohortEligibilitySelectionRequest,
) -> dict:
    try:
        return get_pi_copilot_service().confirm_cohort_eligibility(
            session_id,
            project_id=body.project_id,
            option_id=body.option_id,
            expected_revision=body.expected_revision,
            primary_cohort_contract_sha256=(body.primary_cohort_contract_sha256),
            selection_event_id=body.selection_event_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/outcome-confirmation")
def post_pi_copilot_outcome_confirmation(
    session_id: ShortText, body: PiOutcomeConfirmationRequest
) -> dict:
    try:
        return get_pi_copilot_service().confirm_primary_outcome(
            session_id,
            project_id=body.project_id,
            expected_revision=body.expected_revision,
            option_id=body.option_id or "",
            outcome_text=body.outcome_text or "",
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/plan-decision-selection")
def post_pi_copilot_plan_decision_selection(
    session_id: ShortText,
    body: PiPlanDecisionSelectionRequest,
) -> dict:
    try:
        return get_pi_copilot_service().confirm_plan_decision(
            session_id,
            project_id=body.project_id,
            decision_code=body.decision_code,
            option_id=body.option_id,
            expected_revision=body.expected_revision,
            run_id=body.run_id,
            **(
                {"card_sha256": body.card_sha256}
                if body.card_sha256 is not None
                else {}
            ),
            **(
                {"confirm_recommended_default": True}
                if body.confirm_recommended_default
                else {}
            ),
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/agent-plan-configuration")
def post_pi_copilot_agent_plan_configuration(
    session_id: ShortText,
    body: PiAgentPlanConfigurationSelectionRequest,
) -> dict:
    try:
        return get_pi_copilot_service().apply_agent_plan_configuration(
            session_id,
            project_id=body.project_id,
            expected_revision=body.expected_revision,
            run_id=body.run_id,
            **(
                {"confirm_recommended_default": True}
                if body.confirm_recommended_default
                else {}
            ),
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/population-acceptance")
def post_pi_copilot_population_acceptance(
    session_id: ShortText,
    body: PiPopulationAcceptanceRequest,
) -> dict:
    try:
        return get_pi_copilot_service().accept_population_inclusion(
            session_id,
            project_id=body.project_id,
            expected_revision=body.expected_revision,
            run_id=body.run_id,
            proposal_sha256=body.proposal_sha256,
            criterion_id=body.criterion_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/population-preparation")
def post_pi_copilot_population_preparation(
    session_id: ShortText,
    body: PiPopulationPreparationRequest,
) -> dict:
    try:
        return get_pi_copilot_service().apply_population_preparation(
            session_id,
            project_id=body.project_id,
            expected_revision=body.expected_revision,
            run_id=body.run_id,
            proposal_sha256=body.proposal_sha256,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/continue-reply")
def post_pi_copilot_continue_reply(
    session_id: ShortText, body: PiContinueReplyRequest
) -> dict:
    try:
        return get_pi_copilot_service().continue_reply(
            session_id,
            project_id=body.project_id,
            source_error_entry_id=body.source_error_entry_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/retry-unstarted")
def post_pi_copilot_retry_unstarted(
    session_id: ShortText, body: PiContinueReplyRequest
) -> dict:
    try:
        return get_pi_copilot_service().retry_unstarted_reply(
            session_id,
            project_id=body.project_id,
            source_error_entry_id=body.source_error_entry_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/regenerate")
def post_pi_copilot_regenerate(
    session_id: ShortText,
    body: PiRegenerateRequest,
) -> dict:
    try:
        return get_pi_copilot_service().send_message(
            session_id,
            project_id=body.project_id,
            message=body.message,
            allowed_actions=body.allowed_actions,
            regenerate_user_entry_id=body.user_entry_id,
            regeneration_intent=body.regeneration_intent,
            message_intent=body.turn_intent,
            idea_source=(body.idea_source.model_dump() if body.idea_source else None),
            message_origin=body.message_origin,
            review_mode="interactive",
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.get("/api/copilot/pi/sessions/{session_id}/registered-source-offer")
def get_pi_copilot_registered_source_offer(
    session_id: ShortText,
    project_id: ShortText,
    database: ShortText,
) -> dict:
    try:
        return get_pi_copilot_service().get_registered_source_offer(
            session_id,
            project_id=project_id,
            database=database,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/data-source-authorization")
def post_pi_copilot_data_source_authorization(
    session_id: ShortText,
    body: PiDataSourceAuthorizationRequest,
) -> dict:
    try:
        return get_pi_copilot_service().authorize_data_source(
            session_id,
            project_id=body.project_id,
            action=body.action,
            database=body.database,
            source_id=body.source_id,
            **(
                {
                    "expected_revision": body.expected_revision,
                    "offer_sha256": body.offer_sha256,
                }
                if body.action == "use_official_demo_raw_for_plan"
                or body.confirm_recommended_default
                else {}
            ),
            **(
                {"confirm_recommended_default": True}
                if body.confirm_recommended_default
                else {}
            ),
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/rebind")
def post_pi_copilot_rebind(session_id: ShortText, body: PiProjectRequest) -> dict:
    try:
        return get_pi_copilot_service().rebind_session(
            session_id,
            project_id=body.project_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/presentation")
def post_pi_copilot_presentation_pin(
    session_id: ShortText,
    body: PiPresentationPinRequest,
) -> dict:
    try:
        return get_pi_copilot_service().set_presentation_pin(
            session_id,
            project_id=body.project_id,
            pinned=body.pinned,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/child-jobs/{job_id}/archive")
def post_pi_copilot_child_job_archive(
    session_id: ShortText,
    job_id: ShortText,
    body: PiProjectRequest,
) -> dict:
    try:
        return get_pi_copilot_service().archive_child_job(
            session_id,
            project_id=body.project_id,
            job_id=job_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/host-actions")
def post_pi_copilot_host_action(
    session_id: ShortText,
    body: PiHostActionRequest,
) -> dict:
    try:
        return get_pi_copilot_service().record_host_action(
            session_id,
            project_id=body.project_id,
            action_code=body.action_code,
            action_key=body.action_key,
            child_job_id=body.child_job_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/target-trial-proposal")
def post_pi_copilot_target_trial_proposal(
    session_id: ShortText, body: PiTargetTrialProposalRequest
) -> dict:
    try:
        return get_pi_copilot_service().compile_target_trial_proposal(
            session_id, **body.model_dump()
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/target-trial-approval")
def post_pi_copilot_target_trial_approval(
    session_id: ShortText,
    body: PiTargetTrialApprovalRequest,
) -> dict:
    try:
        return get_pi_copilot_service().approve_target_trial(
            session_id,
            project_id=body.project_id,
            study_context_id=body.study_context_id,
            expected_revision=body.expected_revision,
            compile_sha256=body.compile_sha256,
            n_lines_confirmed=body.n_lines_confirmed,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post(
    "/api/copilot/pi/sessions/{session_id}/quick-answers/{quick_answer_id}/approve"
)
def post_pi_quick_answer_approval(
    session_id: ShortText, quick_answer_id: ShortText, body: PiQuickApprovalRequest
) -> dict:
    try:
        return get_pi_copilot_service().approve_quick_answer(
            session_id,
            quick_answer_id=quick_answer_id,
            **body.model_dump(),
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post(
    "/api/copilot/pi/sessions/{session_id}/quick-answers/{quick_answer_id}/expand"
)
def post_pi_quick_answer_expand(
    session_id: ShortText, quick_answer_id: ShortText, body: PiQuickExpandRequest
) -> dict:
    try:
        return get_pi_copilot_service().expand_quick_answer(
            session_id,
            quick_answer_id=quick_answer_id,
            **body.model_dump(),
        )
    except PiCopilotError as exc:
        _raise_http(exc)


@router.post("/api/copilot/pi/sessions/{session_id}/abort")
def post_pi_copilot_abort(session_id: ShortText, body: PiAbortRequest) -> dict:
    try:
        return get_pi_copilot_service().abort_session(
            session_id,
            project_id=body.project_id,
            message_job_id=body.message_job_id,
        )
    except PiCopilotError as exc:
        _raise_http(exc)


__all__ = ["router"]
