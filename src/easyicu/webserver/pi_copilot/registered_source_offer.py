"""Session-scoped registered-export offers and their explicit source choice.

The catalog owns recommendation policy; the existing StudyContext update
owner owns binding. This adapter validates every refusal before either the
StudyContext or the session authorization is changed.
"""

from __future__ import annotations

import hmac
from typing import Any, Dict, Mapping, Optional

from easyicu.databases.profiles import get_database_profile
from easyicu.webserver import sources

from . import study_context_update
from .contracts import PiCopilotError, PiSessionRecord, ToolExecutionContext
from .source_recommendation import (
    official_demo_exports,
    official_demos_for_database,
    registered_source_choice,
    registered_sources_for_database,
)


def registered_source_offer(
    record: PiSessionRecord, database: Optional[str], *, registry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Read path-free choices only while this research session awaits consent."""

    if record.agent_mode != "research":
        raise PiCopilotError(
            "pi_session_data_source_authorization_not_required",
            "Workspace conversations do not use the research data-source gate.", status_code=409,
        )
    if record.data_source_authorization.status != "pending":
        raise PiCopilotError(
            "pi_session_data_source_authorization_not_pending",
            "Refresh this conversation before choosing its registered data source.", status_code=409,
        )
    try:
        profile = get_database_profile(str(database or "").strip())
    except KeyError as exc:
        raise PiCopilotError(
            "pi_database_not_supported", "Choose one exact supported database.",
            status_code=422,
        ) from exc
    registry = sources.load_registry() if registry is None else registry
    _, recommendation = registered_sources_for_database(registry, profile.key)
    offer = {
        "database": profile.key,
        "recommended": (registered_source_choice(recommendation.source)
                        if recommendation.source is not None else None),
        "choices": [{"choice": index, **registered_source_choice(row)}
                    for index, row in enumerate(recommendation.choices, start=1)],
        "reason": recommendation.reason,
    }
    demos = official_demos_for_database(registry, profile.key)
    # A legacy demo shares this full database's key: its export is offered by
    # its own release identity, also when the full data are registered, so a
    # card naming that demo never has to fall back to the full database.
    legacy_demo = len(demos) == 1 and demos[0]["database"] == profile.key
    if legacy_demo or (recommendation.source is None and not recommendation.choices):
        if len(demos) == 1:
            demo = demos[0]
            if legacy_demo:
                _, demo_exports = official_demo_exports(registry, demo["source_id"])
            else:
                _, demo_exports = registered_sources_for_database(registry, demo["database"])
            offer["official_demo"] = {
                "id": demo["source_id"], "database": demo["database"],
                "label": f"{demo['label']} v{demo['version']}",
                **({"stays": demo["stays"]} if "stays" in demo else {}),
                "registered_offer": {
                    "state": "ready",
                    "recommended": (registered_source_choice(demo_exports.source)
                                    if demo_exports.source is not None else None),
                    "choices": [registered_source_choice(row, choice=index)
                                for index, row in enumerate(demo_exports.choices, start=1)],
                },
            }
    return offer


def bind_offered_registered_source(
    record: PiSessionRecord, study: Mapping[str, Any], *, database: Optional[str],
    source_id: Optional[str], stale: Mapping[str, Any], question: str = "",
    registry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Bind an eligible choice through the same owner as the Copilot tool."""

    authorization = record.data_source_authorization
    question_choices = authorization.question_source_choices if authorization.status == "pending" else None
    if registry is None:
        registry = (sources.load_registry(planning_metadata_only=True, registered_only=True)
                    if question_choices else sources.load_registry())
    offer = None if question_choices else registered_source_offer(record, database, registry=registry)
    if study.get("active_job_id"):
        raise PiCopilotError(
            "study_context_active_job_conflict",
            "Study setup cannot change while its authoritative EasyICU job is active.", status_code=409,
        )
    if stale.get("stale"):
        raise PiCopilotError(
            "pi_session_authority_stale",
            "The study changed before source selection. Refresh this conversation and choose again.",
            status_code=409, details=dict(stale),
        )
    selected_id = str(source_id or "").strip()
    if not selected_id:
        raise PiCopilotError("pi_source_id_required", "Choose one exact registered source id.", status_code=422)
    source = next((row for row in registry.get("sources") or []
                   if isinstance(row, Mapping) and row.get("ok") and row.get("id") == selected_id), None)
    if source is None:
        raise PiCopilotError(
            "pi_data_source_not_registered", "Choose a validated registered EasyICU export.", status_code=409,
        )
    # The request and the registered row must name the very same profile key;
    # aliases and demo parents cannot substitute for that exact identity.
    if source.get("database") != database:
        raise PiCopilotError(
            "pi_data_source_database_mismatch", "Choose an export of the exact requested database.",
            status_code=409,
        )
    if question_choices:
        eligible_ids = {row.source_id for row in question_choices if row.database == database}
    else:
        eligible = ([offer["recommended"]] if offer["recommended"] else offer["choices"])
        demo = offer.get("official_demo")
        if demo and demo["database"] == database:
            # The named demo's own export, offered by its release identity.
            demo_offer = demo["registered_offer"]
            eligible = [*eligible, *([demo_offer["recommended"]] if demo_offer["recommended"]
                                     else demo_offer["choices"])]
        eligible_ids = {row["source_id"] for row in eligible}
    if selected_id not in eligible_ids:
        raise PiCopilotError(
            "pi_data_source_not_offered", "This export is no longer offered. Refresh and choose again.",
            status_code=409,
        )

    # Capture the owner's persisted context directly. Rendering the full
    # workflow is a later read: it must not introduce a post-binding refusal.
    updated: Dict[str, Any] = {}

    def capture_context(_context: ToolExecutionContext, *, study_override: Mapping[str, Any]) -> dict:
        updated.update(study_override)
        return {}

    save_question = bool(question and not str(study.get("question") or "").strip())
    result = study_context_update.update_study_context(
        ToolExecutionContext(
            session=record, allowed_actions={"configure"}, user_message=question,
            user_turns=[{"text": question, "message_origin": "typed"}] if save_question else [],
        ),
        {"bind_source_id": selected_id, **({"question": question} if save_question else {})},
        load_context=lambda _binding: dict(study), project_workflow=capture_context,
        source_registry=registry,
    )
    if result["status"] != "ok":
        raise PiCopilotError(result["code"], result["summary"], status_code=409)
    return updated


def validate_recommended_source_confirmation(
    record: PiSessionRecord, *, database: str, source_id: Optional[str],
    expected_revision: Optional[int], offer_sha256: Optional[str],
) -> None:
    """Authorize the driver to confirm only the current, exact source default."""
    authorization = record.data_source_authorization
    default = authorization.question_source_default
    if (
        authorization.status != "pending" or default is None
        or default.recommendation_reason == "coverage_unverified"
        or database != default.database
        or source_id != default.recommended_option_id or source_id != default.confirm_action
        or expected_revision is None or expected_revision != record.binding.study_revision
        or not offer_sha256 or not hmac.compare_digest(offer_sha256, default.card_sha256)
    ):
        raise PiCopilotError(
            "pi_source_system_default_invalid", "Choose the current recommended registered export.",
            status_code=409,
        )
