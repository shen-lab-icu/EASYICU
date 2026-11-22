"""Provider credential binding and execution-runtime launch preflight."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from easyicu.research_agent.contracts.product_files import HOST_DELIVERY_KINDS, HostDeliveryKind

from easyicu.webserver import provider_adapter
from easyicu.webserver.hosted import deployment_kind
from easyicu.webserver.research_pipeline_run_errors import ResearchPipelineRunError

if TYPE_CHECKING:
    from easyicu.research_agent.orchestration.profiles import SubmissionProfile


def reviewed_article_deliverable_defaults(
    profile: SubmissionProfile, *, budget_mode: str,
) -> tuple[HostDeliveryKind, ...] | None:
    """Offer article defaults only on a Web run that reviews and writes an article."""
    if (
        budget_mode in {"full_reviewed", "deferred_reviewed"}
        and profile.execution_tier != "first_result"
        and profile.generate_manuscript is not False
    ):
        return HOST_DELIVERY_KINDS
    return None


def capability_downgrade_profile_overrides(
    study: Mapping[str, Any],
    profile: SubmissionProfile,
) -> dict[str, Any]:
    """Switch launch tier to analysis-only/first-result when capability downgrade is recorded."""
    from easyicu.webserver.study_scientific_configuration import ScientificConfiguration

    if not ScientificConfiguration.inspect(study).capability_downgraded_to_analysis_only():
        return {}
    overrides: dict[str, Any] = {}
    if profile.execution_tier is None:
        overrides["execution_tier"] = "first_result"
    if profile.generate_manuscript is None:
        overrides["generate_manuscript"] = False
    if profile.enable_latex is None:
        overrides["enable_latex"] = False
    return overrides


def _clean_text(value: Any, limit: int = 1_200) -> str:
    return re.sub(r"\\s+", " ", str(value or "")).strip()[:limit]


def _validated_pipeline_credential_source(
    credential_source: str,
    *,
    provider: Mapping[str, Any],
) -> str:
    """Bind one Web credential source to the matching provider family."""

    selected = str(credential_source or "").strip().lower()
    if selected not in {"pi_verified", "codex_user_auth"}:
        raise ResearchPipelineRunError(
            "research_pipeline_credential_source_invalid",
            "Choose one server-verified Research Agent credential source.",
        )
    provider_name = _clean_text(provider.get("provider"), 64).lower()
    account_provider = provider_adapter.is_user_account_provider(provider_name)
    if selected == "codex_user_auth" and not account_provider:
        raise ResearchPipelineRunError(
            "research_pipeline_codex_user_auth_provider_required",
            "Codex user authentication requires the reviewed Codex account provider.",
        )
    if selected == "pi_verified" and account_provider:
        raise ResearchPipelineRunError(
            "research_pipeline_codex_user_auth_required",
            "The Codex account provider requires this browser user's ChatGPT login.",
        )
    return selected


def _submission_profile_ref(
    *, budget_mode: str, live_pubmed: bool,
    runner_kind: str | None = None,
) -> str:
    """Resolve the one submission profile a budget mode selects.

    The launch-time runtime preflight and the run itself have to agree on which
    profile will be used. Compiling that mapping twice is how a preflight ends
    up guarding a profile the run never selects, so both read it from here.
    """

    from easyicu.research_agent.orchestration.profiles import (
        CURRENT_WEB_E1_PLANNER_CANARY_DEV_PROFILE_REF as CURRENT_E1_PLANNER_CANARY_DEV_PROFILE_REF,
        CURRENT_WEB_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF as CURRENT_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF,
        CURRENT_WEB_E1_REVIEWED_DEMO_DEV_PROFILE_REF as CURRENT_E1_REVIEWED_DEMO_DEV_PROFILE_REF,
        CURRENT_WEB_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF as CURRENT_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF,
        WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY,
        WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY,
    )
    from easyicu.webserver.capabilities import pubmed_connector_block_reason

    # One host gate controls both bibliographic sources: the live profile's
    # enable_pubmed flag also enables OpenAlex in build_preplan_literature_bundle.
    live_pubmed = bool(live_pubmed and pubmed_connector_block_reason(path="preplan_literature") is None)

    if runner_kind == "host":
        return (WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY if live_pubmed else WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY).ref
    if str(budget_mode or "").strip().lower() in {"full_reviewed", "deferred_reviewed"}:
        return (
            CURRENT_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF
            if live_pubmed
            else CURRENT_E1_REVIEWED_DEMO_DEV_PROFILE_REF
        )
    return (
        CURRENT_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF
        if live_pubmed
        else CURRENT_E1_PLANNER_CANARY_DEV_PROFILE_REF
    )


def recorded_submission_profile_ref(
    *, manifest: Mapping[str, Any] | None = None, requests=(),
) -> str | None:
    """Project the run's recorded profile; never infer it from today's runtime."""
    from easyicu.research_agent.authority.plan_review import PlanReviewAuthority
    from easyicu.research_agent.orchestration.profiles import get_submission_profile

    refs = set()
    if manifest:
        name, version = manifest.get("submission_profile_name"), manifest.get("submission_profile_version")
        if isinstance(name, str) and isinstance(version, str):
            refs.add(f"{name}/{version}")
    for request in requests:
        payload = request.payload if isinstance(request.payload, Mapping) else {}
        try:
            authority = PlanReviewAuthority.model_validate(payload.get("plan_review_authority"))
        except ValueError:
            return None
        if authority.execution is not None and authority.execution.submission_profile_ref:
            refs.add(authority.execution.submission_profile_ref)
    if len(refs) != 1:
        return None
    try:
        return get_submission_profile(refs.pop()).ref
    except ValueError:
        return None


def _require_profile_dictionaries(*, budget_mode: str, runner_kind: str | None = None) -> None:
    """Reject a stale development profile before provider or extraction work.

    Both literature variants are runtime-selectable. Validate their immutable
    coordinates without repairing, clearing or replacing historical hashes.
    """

    from easyicu.research_agent.concept_dict_audit import (
        ConceptDictDriftError,
        assert_dict_matches,
        compute_concept_dict_fingerprint,
    )
    from easyicu.research_agent.orchestration.profiles import get_submission_profile

    fingerprint = compute_concept_dict_fingerprint()
    for live_pubmed in (False, True):
        ref = _submission_profile_ref(budget_mode=budget_mode, live_pubmed=live_pubmed, runner_kind=runner_kind)
        profile = get_submission_profile(ref)
        try:
            assert_dict_matches(
                fingerprint,
                expected_concept_dict_sha=profile.expected_concept_dict_sha,
                expected_sofa2_dict_sha=profile.expected_sofa2_dict_sha,
                expected_sic_case_overlay_sha=profile.expected_sic_case_overlay_sha,
            )
        except ConceptDictDriftError as exc:
            raise ResearchPipelineRunError(
                "research_pipeline_profile_dictionary_mismatch",
                "The selected runtime profile does not match the installed clinical "
                "dictionaries. Install a matching reviewed development profile; "
                "historical profiles and source data must not be rewritten.",
                details={
                    "owner": "easyicu.research_agent.concept_dict_audit",
                    "reason_code": "concept_dictionary_profile_mismatch",
                    "profile_ref": ref,
                },
            ) from exc


def _require_execution_runtime(
    *, budget_mode: str, runner_image: str, project_root: str | None = None,
) -> str:
    """Refuse a launch whose execution backend is already known to be down.

    Whether the mandated container runtime can run is a static fact a bounded
    probe settles in seconds. Left unasked at launch, it is discovered only
    inside the pipeline -- after the provider is authorized, the data
    foundation is built and the cohort is materialized -- so a stopped daemon
    costs a minute and a half of real provider spend before saying so.
    """

    from easyicu.research_agent.execution import runner as runner_module
    from easyicu.research_agent.orchestration.profiles import get_submission_profile

    required: set[str] = set()
    for live_pubmed in (False, True):
        # Which of the two variants a run picks depends on a literature
        # binding resolved inside the run, so guard both.
        profile = get_submission_profile(
            _submission_profile_ref(budget_mode=budget_mode, live_pubmed=live_pubmed)
        )
        # A planner-only profile never launches generated code, and its runs
        # must stay startable on a host with no container runtime at all.
        if profile.planner_only:
            continue
        kind = str(profile.requires_runner or "").strip().lower()
        if kind:
            required.add(kind)
    for kind in sorted(required):
        availability = runner_module.probe_runner_availability(
            kind,
            image=(runner_image or runner_module.DockerRunner.DEFAULT_IMAGE),
            workdir=Path(project_root) if project_root is not None else None,
        )
        if availability.available:
            return kind
        if deployment_kind() == "desktop" and kind == "docker" and availability.reason_code in {
            "docker_executable_missing", "docker_daemon_unreachable", "docker_image_missing",
        }:
            availability = runner_module.probe_runner_availability("host")
            if availability.available:
                return "host"
        raise ResearchPipelineRunError(
            "research_pipeline_execution_runtime_unavailable",
            "The governed execution runtime is not ready, so this run would "
            "fail after the provider and cohort work it is about to spend. "
            + runner_module.runner_unavailable_remediation(availability.reason_code),
            details={
                "owner": "easyicu.research_agent.execution.runner",
                "reason_code": availability.reason_code,
                "runner_kind": availability.kind,
                "runner_image": availability.image,
            },
        )
    return "docker"  # Planner-only profile: no execution runtime is required.
