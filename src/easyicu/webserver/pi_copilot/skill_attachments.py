"""Conversation attachment admission, draft editing and governed turn loading."""

from __future__ import annotations

import json

from easyicu.extensions.contracts import ExtensionRegistryError
from easyicu.extensions.skill_attachments import TurnAttachments, attachment_payload, parse_attachments, parse_mentions
from easyicu.research_agent.method_skills import METHOD_SKILLS
from easyicu.extensions.method_attachments import builtin_attachment, method_constraints
from easyicu.pi_engine.registry import all_tools
from easyicu.webserver import capabilities, study_contexts

from .contracts import PiCopilotError, PiSessionRecord
from .mentions import MentionService
from .pi_turn_context import project_pi_turn_context


def _error(code: str) -> PiCopilotError:
    return PiCopilotError(code, code, status_code=409)


def _has_attachment_capability(skill_id: str) -> bool:
    from easyicu.research_agent.planning.capability_registry import get_capability_by_id

    spec = next((item for item in METHOD_SKILLS if item.skill_id == skill_id), None)
    return spec is not None and get_capability_by_id(spec.capability_id) is not None


def validate_attachments(value: object, *, activation, registry, research: bool = True) -> list:
    """Admit the complete set against the frozen session; never omit a reference."""
    try:
        refs = parse_attachments(value)
        resolved = []
        frozen = {item.name: item for item in activation.skills}
        for ref in refs:
            if ref.source == "builtin":
                if any(item.skill_id == ref.id for item in METHOD_SKILLS) and not _has_attachment_capability(ref.id):
                    raise _error("skill_attachment_disabled")
                method_constraints([ref])
                if not research or not capabilities.capability_settings()["science_skills_enabled"]:
                    raise _error("skill_attachment_disabled")
                resolved.append(builtin_attachment(ref.id))
            else:
                skill = frozen.get(ref.id)
                if skill is None:
                    known = {row["name"] for row in registry.list_public()["skills"]}
                    raise _error("skill_attachment_disabled" if ref.id in known else "skill_attachment_unknown")
                if skill.disable_model_invocation or "conversation" not in skill.stages:
                    raise _error("skill_attachment_disabled")
                if skill.digest != ref.digest:
                    raise _error("skill_attachment_stale")
                registry.load_skill(name=ref.id, digest=ref.digest)
                resolved.append(ref.model_dump(mode="json"))
        method_constraints(resolved)
        return parse_attachments(resolved)
    except (ExtensionRegistryError, UnicodeError, OSError) as exc:
        raise _error(getattr(exc, "code", "skill_attachment_stale")) from exc


# Only methods that the native discovery spec can represent have a Pi binding.
_PI_METHODS = {
    "cohort-characterization-table-one": ("describe",),
    "adjusted-association-model": ("linear", "logistic"),
    "adjusted-exposure-outcome-study": ("linear", "logistic"),
    "survival-time-to-event": ("cox", "km", "landmark"),
    "target-trial-emulation": ("tte",),
}


def bind_pi_method_pin(run, pin, *, reopen):
    from easyicu.pi_engine.tools_results import _open_artifact, _write_artifact

    name = "method_skill_pin.json"
    expected = json.dumps(pin, sort_keys=True).encode() if pin else b""
    if not reopen:
        if pin:
            _write_artifact(run.private_dir, name, expected)
        return
    try:
        with _open_artifact(run.private_dir, name) as handle:
            saved = handle.read(len(expected) + 1)
    except FileNotFoundError:
        saved = b""
    if saved != expected:
        raise _error("skill_attachment_stale")


def load_attached_users(record, refs, registry) -> list[dict]:
    """Use _load_skill's digest-checked registry owner with an explicit user source.

    The source disambiguates installed names from shell-only built-ins such
    as web-prototype; their instructions cannot replace a user attachment.
    """
    loaded = []
    for ref in refs:
        if ref.source == "user":
            frozen = next((skill for skill in record.extension_activation.skills if skill.name == ref.id), None)
            if frozen is None or frozen.digest != ref.digest:
                raise _error("skill_attachment_stale")
            try:
                skill = registry.load_skill(name=ref.id, digest=frozen.digest)
            except (ExtensionRegistryError, UnicodeError, OSError) as exc:
                raise _error(getattr(exc, "code", "skill_attachment_stale")) from exc
            loaded.append({
                "skill": ref.id, "digest": frozen.digest, "instructions": skill["instructions"],
                "authority": "user_advisory_only",
            })
    if len(json.dumps(loaded, ensure_ascii=False).encode()) > 64_000:
        raise _error("skill_attachment_context_too_large")
    return loaded


class SkillAttachmentService(MentionService):
    """Small service adapter; persistence and session locking remain with their owners."""

    def attachable_skills(self, session_id: str, *, project_id: str) -> dict:
        record = self._scoped_record(session_id, project_id=project_id)
        enabled = record.agent_mode == "research" and capabilities.capability_settings()["science_skills_enabled"]
        items = [{
            **builtin_attachment(spec.skill_id), "title": spec.title, "title_zh": spec.title_zh,
            "category": spec.category, "layer": spec.layer, "enabled": enabled and _has_attachment_capability(spec.skill_id),
        } for spec in METHOD_SKILLS]
        items.extend({
            "source": "user", "id": skill.name, "digest": skill.digest,
            "title": skill.name, "title_zh": "", "category": "user",
            "enabled": "conversation" in skill.stages and not skill.disable_model_invocation,
        } for skill in record.extension_activation.skills)
        return {"items": items, "max_attached_skills": 8}

    def set_draft_skills(self, session_id: str, *, project_id: str, attached_skills: object) -> dict:
        with self._lock:
            record = self._scoped_record(session_id, project_id=project_id)
            if session_id in self._busy_sessions or session_id in self._dispatching_followups:
                raise _error("pi_session_busy")
            record.draft_attached_skills = validate_attachments(
                attached_skills, activation=record.extension_activation, registry=self.extension_registry,
                research=record.agent_mode == "research",
            )
            self._save_record(record)
            return {"attached_skills": attachment_payload(record.draft_attached_skills)}

    def project_default_skills(
        self, *, project_id: str, attached_skills: object = None,
        expected_attached_skills: object = None,
    ) -> dict:
        self._assert_project_initialized(project_id)
        if attached_skills is not None:
            refs = validate_attachments(
                attached_skills, activation=self.extension_registry.snapshot(), registry=self.extension_registry,
            )
            self.project_store.set_default_skills(project_id, refs, expected=expected_attached_skills)
        binding = self.project_store.binding(project_id)
        return {"attached_skills": attachment_payload(binding.default_skills)}

    def _freeze_default_skills(self, project_id: str, activation, agent_mode: str) -> list:
        binding = self.project_store.binding(project_id)
        return validate_attachments(
            binding.default_skills if binding else [], activation=activation,
            registry=self.extension_registry, research=agent_mode == "research",
        )

    def _prepare_attached_skills(self, record: PiSessionRecord, supplied: object, regenerate_target, mentions=None, *, for_pi=False) -> tuple[list, list, list, list | str | None]:
        if regenerate_target is not None:
            value = self.replay_store.attachments_for_turn(
                session_id=record.session_id, project_id=record.project_id,
                turn_index=int(regenerate_target.get("turn_index") or 0),
            )
        else:
            value = record.draft_attached_skills if supplied is None else supplied
        rows = self._prepare_turn_mentions(record, mentions, regenerate_target)
        canonical = validate_attachments(value, activation=record.extension_activation,
                                         registry=self.extension_registry, research=record.agent_mode == "research")
        turn = TurnAttachments(attached_skills=canonical, mentions=[row["reference"] for row in rows])
        merged = {(ref.source, ref.id): ref for ref in turn.attached_skills}
        for mention in turn.mentions:
            if mention.kind == "skill":
                ref = mention.attachment
                if (ref.source, ref.id) in merged and merged[ref.source, ref.id] != ref:
                    raise _error("skill_attachment_stale")
                merged[ref.source, ref.id] = ref
        refs = validate_attachments(
            list(merged.values()), activation=record.extension_activation, registry=self.extension_registry,
            research=record.agent_mode == "research",
        )
        self._preview_turn_mentions(record, rows)
        # Both engines keep the bounded admission (digest, size, pinned bytes) before any state change.
        loaded = load_attached_users(record, refs, self.extension_registry)
        mention_context = self._load_mention_context(record, rows)
        if for_pi:
            return refs, [], rows, project_pi_turn_context(refs, rows) if refs or rows else None
        return refs, loaded, rows, mention_context

    def _pi_method_pin(self, record, config, study, turn=()):
        retained = [
            ref for ref in parse_attachments((study or {}).get("attached_skills", []))
            if ref.source == "builtin"
        ]
        if any(ref.digest is None for ref in retained):
            raise _error("skill_attachment_stale")
        refs = validate_attachments(
            retained, activation=record.extension_activation, registry=self.extension_registry,
        )
        merged = {ref.id: ref for ref in [*refs, *turn] if ref.source == "builtin"}
        if not merged:
            return None
        try:
            method_constraints(list(merged.values()))
        except ExtensionRegistryError as exc:
            raise _error(exc.code) from exc
        enabled = {tool.name for tool in all_tools(config)}
        permitted = enabled.intersection(*[
            {f"pe_methods_{verb}" for verb in _PI_METHODS.get(ref.id, ())}
            for ref in merged.values()
        ])
        if not permitted or "questionnaire" in config.disabled_tools or "pe_spec_freeze" not in enabled:
            raise _error("skill_attachment_pi_incompatible")
        return {"attachments": attachment_payload(list(merged.values())), "methods": sorted(permitted)}

    def _apply_turn_skills(self, record: PiSessionRecord, refs: list, mentions=()) -> PiSessionRecord:
        # Built-in attachments are durable study setup. User instructions load
        # only for this turn; their identities remain in its receipts/provenance.
        mentions = self._validate_mentions(record, [row["reference"] for row in mentions])
        if (refs or mentions) and record.agent_mode == "research":
            current = study_contexts.get_context(record.binding.study_context_id)
            if current is None:
                raise _error("study_context_not_found")
            retained = [row for row in current.get("attached_skills", []) if row["source"] == "builtin"]
            combined = {(row["source"], row["id"]): row for row in retained}
            combined.update({(ref.source, ref.id): ref.model_dump(mode="json", exclude_none=True) for ref in refs})
            try:
                selected = attachment_payload(list(combined.values()))
                method_constraints(selected)
                patch = {"id": current["id"], "attached_skills": selected}
                if mentions:
                    patch["mentioned_objects"] = self._merge_mentioned_objects(current, mentions)
                source = self._mention_source_for_turn(mentions)
                if source:
                    patch["data_source"] = {key: source[key] for key in ("path", "database", "label") if key in source}
                    patch["confirmations"] = {**current.get("confirmations", {}), "extraction_completed": True}
                saved = study_contexts.upsert_context(
                    patch,
                    expected_revision=current["revision"], lifecycle_write=False,
                    _server_skill_attachments_write=True,
                )
            except (ExtensionRegistryError, study_contexts.StudyContextError) as exc:
                raise _error(getattr(exc, "code", None) or exc.detail["error"]) from exc
            record.binding = self._binding_for_context(saved, run_id=record.binding.run_id)
            if source:
                self._confirm_mentioned_source(record, saved)
        record.last_attached_skills = refs
        record.draft_attached_skills = []
        record.last_mentions = parse_mentions([row["reference"] for row in mentions])
        record.draft_mentions = []
        self._save_record(record)
        return record
