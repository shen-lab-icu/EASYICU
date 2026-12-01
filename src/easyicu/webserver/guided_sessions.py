"""Metadata-only guided study drafts for the native Research Copilot.

Guided drafts are not Agent runs. They persist just enough local metadata in a
real local project folder for the left rail to show that a conversation was
started, while preserving the same local-first boundary as the rest of the
native WebApp: no patient rows, no table previews, no external calls, and no
manuscript unlock state.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import stat
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field
from send2trash import send2trash as _send2trash

from easyicu.webserver import state_paths
from easyicu.webserver.hosted import (
    is_hosted,
    require_instance_path,
    unavailable,
)

_CONFIG_DIR = state_paths.state_root()
_CONFIG_PATH = _CONFIG_DIR / "webserver_guided_drafts.json"
_PROJECTS_ROOT = state_paths.projects_root()
# Folder names Windows reserves for devices, with or without an extension.
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_MAX_FOLDER_NAME = 80

_VALID_BRANCHES = {"predict", "crossdb", "quality"}
_VALID_DEPTHS = {"extract", "review", "full"}
_VALID_DATA_MODES = {"demo", "real", "unbound"}
_ROW_LEVEL_KEYS = {"tableRows", "series", "patient", "stay_id", "subject_id", "hadm_id"}
_MAX_DRAFTS = 80
_PROJECT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,159}")
_RESTORE_UNAVAILABLE = {
    "ok": False,
    "blocked": True,
    "error": "guided_project_restore_unavailable",
    "storage": "metadata_only",
}
# Free-text project notes live as one Markdown file in the project folder.
_NOTES_FILE = "project_notes.md"
_MAX_NOTES_CHARS = 20000
_MAX_SESSIONS = 80
_MAX_MESSAGES = 120
_LOCK = threading.RLock()

_VALID_GOALS = {"idea_mining", "data_extraction", "review_data", "run_agent"}
_VALID_ROUTES = {
    "extraction",
    "patient",
    "cohort",
    "crossdb",
    "agent",
    "settings",
    "dictionary",
    "tutorial",
    "guided",
}
_MAX_SLOT_DEPTH = 5
_MAX_SLOT_ITEMS = 80
_MAX_SLOT_TEXT = 700
_GOAL_META = {
    "idea_mining": {
        # The research conversation mines ideas; the old workbench is retired.
        "target_route": "guided",
        "label_en": "Find a Study Idea",
        "label_zh": "找研究想法",
        "summary_en": "Turn a paper, review topic, or hunch into an auditable idea ledger.",
        "summary_zh": "把文章、综述主题或初步想法转成可审计 idea ledger。",
    },
    "data_extraction": {
        "target_route": "extraction",
        "label_en": "Prepare Data",
        "label_zh": "准备/抽取数据",
        "summary_en": "Open the native extraction workspace and prefill the starting intent.",
        "summary_zh": "打开原生抽取工作台，并预填起始意图。",
    },
    "review_data": {
        "target_route": "patient",
        "label_en": "Review Data",
        "label_zh": "审阅已有数据",
        "summary_en": "Start from bounded patient, cohort, or Cross-DB review screens.",
        "summary_zh": "从有界患者、队列或跨库审阅页面开始。",
    },
    "run_agent": {
        "target_route": "agent",
        "label_en": "Run a Research Project",
        "label_zh": "运行研究项目",
        "summary_en": "Create or open an Agent project after the plan is confirmed.",
        "summary_zh": "计划确认后创建或打开 Agent 项目。",
    },
}


class GuidedProjectMigrationError(ValueError):
    """Attribute one fail-closed Guided migration boundary to its owner."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        field: str,
        max_length: int,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = {
            "field": field,
            "max_length": max_length,
        }


class GuidedProjectTrashError(ValueError):
    """Reject one unsafe or stale local project trash request."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class GuidedProjectStudySetup(BaseModel):
    """Typed, PHI-safe project setup exported to the StudyContext owner."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "easyicu.guided-project-study-setup/1"
    project_id: str = Field(min_length=1, max_length=160)
    project_title: str = Field(min_length=1, max_length=160)
    question: str = Field(default="", max_length=1200)
    purpose: str = Field(default="", max_length=800)
    data_source: Optional[Dict[str, str]] = None
    cohort: Dict[str, Any] = Field(default_factory=dict)
    modules: List[str] = Field(default_factory=list, max_length=64)
    outcome: str = Field(default="", max_length=500)
    time_window: Dict[str, Any] = Field(default_factory=dict)
    comparator: str = Field(default="", max_length=500)
    export_format: str = Field(default="", max_length=40)
    analysis_goal: str = Field(default="", max_length=1200)
    confirmations: Dict[str, bool] = Field(default_factory=dict)
    source_digest: str = Field(min_length=64, max_length=64)
    migrated_fields: List[str] = Field(default_factory=list, max_length=16)
    missing_required: List[str] = Field(default_factory=list, max_length=8)

    def study_context_patch(self) -> Dict[str, Any]:
        """Return only exact, non-empty values accepted by StudyContext."""

        payload: Dict[str, Any] = {
            "title": self.project_title,
            "current_stage": "study_setup",
            "last_route": "guided",
        }
        for field in (
            "question",
            "purpose",
            "data_source",
            "cohort",
            "modules",
            "outcome",
            "time_window",
            "comparator",
            "export_format",
            "analysis_goal",
            "confirmations",
        ):
            value = getattr(self, field)
            if value not in (None, "", [], {}):
                payload[field] = value
        return payload


def _now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _read_raw() -> Dict[str, Any]:
    try:
        data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_raw(data: Dict[str, Any]) -> None:
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _CONFIG_PATH.with_suffix(_CONFIG_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_CONFIG_PATH)


def _clean_text(value: Any, fallback: str = "", max_len: int = 220) -> str:
    text = " ".join(str(value or fallback or "").split())
    return text[:max_len]


def _exact_path_text(
    value: Any,
    *,
    max_len: int = 4096,
    field: str = "data_source.path",
) -> str:
    """Bound a filesystem path without changing its internal identity."""

    text = str(value if value is not None else "").strip()
    if len(text) > max_len:
        raise GuidedProjectMigrationError(
            "guided_project_path_too_long",
            "A saved Guided project path exceeds the exact-path contract.",
            field=field,
            max_length=max_len,
        )
    return text


def _choice(value: Any, allowed: set[str], fallback: str) -> str:
    text = str(value or "").strip().lower()
    return text if text in allowed else fallback


def _source_meta(raw: Any) -> Dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    path = str(raw.get("path") or "").strip()
    meta: Dict[str, Any] = {}
    if raw.get("id"):
        meta["id"] = _clean_text(raw.get("id"), max_len=80)
    if raw.get("label"):
        meta["label"] = _clean_text(raw.get("label"), max_len=100)
    if raw.get("database"):
        meta["database"] = _clean_text(raw.get("database"), max_len=40)
    if path:
        meta["path_hash"] = hashlib.sha256(path.encode("utf-8")).hexdigest()[:16]
    return meta or None


def _slot_key(raw: Any) -> str | None:
    key = str(raw or "").strip()
    if not key or key in _ROW_LEVEL_KEYS or len(key) > 48:
        return None
    if not re.match(r"^[A-Za-z0-9_.:-]+$", key):
        return None
    return key


def _bounded_slot_value(
    value: Any,
    depth: int = 0,
    field_path: tuple[str, ...] = (),
) -> Any:
    if depth > _MAX_SLOT_DEPTH:
        return None
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for raw_key, child in list(value.items())[:_MAX_SLOT_ITEMS]:
            key = _slot_key(raw_key)
            if key is None:
                continue
            bounded = _bounded_slot_value(child, depth + 1, (*field_path, key))
            if bounded is not None:
                out[key] = bounded
        return out
    if isinstance(value, list):
        rows = []
        for child in value[:_MAX_SLOT_ITEMS]:
            bounded = _bounded_slot_value(child, depth + 1, field_path)
            if bounded is not None:
                rows.append(bounded)
        return rows
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if field_path in {("active_export", "path"), ("extraction", "export_dir")}:
        return _exact_path_text(
            value,
            max_len=4096,
            field=".".join(field_path),
        )
    return _clean_text(value, max_len=_MAX_SLOT_TEXT)


def _merge_slots(current: Any, patch: Any) -> Dict[str, Any]:
    base = current if isinstance(current, dict) else {}
    bounded = _bounded_slot_value(patch if isinstance(patch, dict) else {})
    update = bounded if isinstance(bounded, dict) else {}

    def merge_dict(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(left)
        for key, value in right.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = merge_dict(merged[key], value)
            else:
                merged[key] = value
        return merged

    return merge_dict(base, update)


def _session_id(seed: str) -> str:
    return "guided_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:20]


def _sanitize_context(raw: Any) -> Dict[str, Any]:
    context = raw if isinstance(raw, dict) else {}
    route = _choice(context.get("route"), _VALID_ROUTES, "guided")
    data_mode = _choice(context.get("data_mode"), _VALID_DATA_MODES, "real" if is_hosted() else "demo")
    language = _choice(context.get("language"), {"en", "zh"}, "en")
    source = _source_meta(context.get("selected_source"))
    summary = context.get("summary") if isinstance(context.get("summary"), dict) else {}
    bounded_summary: Dict[str, Any] = {}
    for key in ("stays", "modules", "database", "label"):
        if key in summary and not isinstance(summary.get(key), (dict, list)):
            bounded_summary[key] = _clean_text(summary.get(key), max_len=80)
    return {
        "route": route,
        "data_mode": data_mode,
        "language": language,
        "selected_source": source,
        "summary": bounded_summary or None,
    }


def _load_sessions() -> List[Dict[str, Any]]:
    raw = _read_raw()
    rows = raw.get("sessions") if isinstance(raw.get("sessions"), list) else []
    return [row for row in rows if isinstance(row, dict) and row.get("id")]


def _save_sessions(sessions: List[Dict[str, Any]]) -> None:
    raw = _read_raw()
    raw["schema_version"] = 2
    raw["updated_at"] = _now()
    raw["sessions"] = sessions[:_MAX_SESSIONS]
    if not isinstance(raw.get("drafts"), list):
        raw["drafts"] = []
    _write_raw(raw)


def _find_session(session_id: str) -> Dict[str, Any] | None:
    for row in _load_sessions():
        if row.get("id") == session_id:
            return row
    return None


def _first_text(*values: Any, max_len: int = 500) -> str:
    for value in values:
        clean = _clean_text(value, max_len=max_len)
        if clean:
            return clean
    return ""


def _first_exact_path(*values: Any, max_len: int = 4096) -> str:
    for value in values:
        text = _exact_path_text(value, max_len=max_len)
        if text:
            return text
    return ""


def _first_time_window(*values: Any) -> Dict[str, Any]:
    for value in values:
        if isinstance(value, dict):
            bounded = _bounded_slot_value(value)
            if isinstance(bounded, dict) and bounded:
                return bounded
        else:
            text = _clean_text(value, max_len=500)
            if text:
                return {"preset": text, "label": text}
    return {}


def read_project_study_setup(project_id: str) -> GuidedProjectStudySetup | None:
    """Compile one existing Guided project's exact saved study coordinates.

    This is the public, dependency-neutral migration contract. It reads local
    project metadata without mutating either Guided memory or StudyContext.
    """

    clean_project = _clean_text(project_id, max_len=160)
    if not clean_project:
        return None
    with _LOCK:
        sessions = _load_sessions()
        raw = _read_raw()
    session = next(
        (
            row
            for row in sessions
            if str(row.get("draft_id") or "") == clean_project
            or str(row.get("id") or "") == clean_project
        ),
        None,
    )
    drafts = raw.get("drafts") if isinstance(raw.get("drafts"), list) else []
    draft = next(
        (
            row
            for row in drafts
            if isinstance(row, dict) and str(row.get("id") or "") == clean_project
        ),
        None,
    )
    if session is None and draft is None:
        return None

    slots = (
        session.get("slots")
        if isinstance(session, dict) and isinstance(session.get("slots"), dict)
        else {}
    )
    design = (
        slots.get("study_design") if isinstance(slots.get("study_design"), dict) else {}
    )
    params = (
        slots.get("study_params") if isinstance(slots.get("study_params"), dict) else {}
    )
    extraction = (
        slots.get("extraction") if isinstance(slots.get("extraction"), dict) else {}
    )
    export = (
        slots.get("active_export")
        if isinstance(slots.get("active_export"), dict)
        else {}
    )
    agent = slots.get("agent") if isinstance(slots.get("agent"), dict) else {}
    context = (
        session.get("context")
        if isinstance(session, dict) and isinstance(session.get("context"), dict)
        else {}
    )
    selected_source = (
        context.get("selected_source")
        if isinstance(context.get("selected_source"), dict)
        else {}
    )
    draft_row = draft if isinstance(draft, dict) else {}
    draft_source = (
        draft_row.get("source") if isinstance(draft_row.get("source"), dict) else {}
    )

    title = _first_text(
        session.get("project_title") if isinstance(session, dict) else "",
        draft_row.get("title"),
        clean_project,
        max_len=160,
    )
    question = _first_text(
        agent.get("question"),
        slots.get("question_hint"),
        draft_row.get("question"),
        max_len=1200,
    )
    outcome = _first_text(
        design.get("outcome_label"),
        design.get("outcome_custom"),
        design.get("outcome"),
        params.get("outcome"),
        slots.get("outcome_hint"),
    )
    time_window = _first_time_window(
        params.get("window"),
        design.get("window"),
        slots.get("time_window_hint"),
    )
    comparator = _first_text(
        design.get("comparator_label"),
        design.get("comparator_custom"),
        design.get("comparator"),
        params.get("exposure"),
        slots.get("comparator_hint"),
    )
    cohort_raw = extraction.get("cohort")
    if isinstance(cohort_raw, dict):
        cohort = dict(cohort_raw)
    else:
        cohort_text = _first_text(
            cohort_raw, slots.get("cohort_hint"), draft_row.get("cohort_hint")
        )
        cohort = {"preset": cohort_text, "label": cohort_text} if cohort_text else {}
    modules_raw = extraction.get("modules")
    if not isinstance(modules_raw, list):
        modules_raw = (
            export.get("modules") if isinstance(export.get("modules"), list) else []
        )
    modules = []
    for value in modules_raw[:64]:
        module = _clean_text(value, max_len=80)
        if module and module not in modules:
            modules.append(module)
    source_path = _first_exact_path(
        export.get("path"), extraction.get("export_dir"), max_len=4096
    )
    source_label = _first_text(
        export.get("label"),
        selected_source.get("label"),
        draft_source.get("label"),
        max_len=160,
    )
    source_database = _first_text(
        export.get("database"),
        selected_source.get("database"),
        draft_source.get("database"),
        max_len=64,
    )
    data_source = {
        key: value
        for key, value in {
            "path": source_path,
            "label": source_label,
            "database": source_database,
        }.items()
        if value
    } or None
    export_format = _first_text(extraction.get("format"), max_len=40)
    purpose = _first_text(
        session.get("goal") if isinstance(session, dict) else "", max_len=800
    )
    analysis_goal = _first_text(
        agent.get("analysis_goal"), agent.get("question"), max_len=1200
    )
    confirmations = {}
    if design.get("collected") is True:
        confirmations["study_design_collected"] = True
    if extraction.get("registered") is True:
        confirmations["data_source_registered"] = True

    coordinates = {
        "question": question,
        "data_source": data_source,
        "cohort": cohort,
        "modules": modules,
        "outcome": outcome,
        "time_window": time_window,
        "comparator": comparator,
        "export_format": export_format,
        "analysis_goal": analysis_goal,
        "confirmations": confirmations,
    }
    migrated_fields = [
        key for key, value in coordinates.items() if value not in (None, "", [], {})
    ]
    required = {
        "question": question,
        "cohort": cohort,
        "modules": modules,
        "outcome": outcome,
        "time_window": time_window,
    }
    missing = [key for key, value in required.items() if value in (None, "", [], {})]
    digest_payload = {
        "schema_version": "easyicu.guided-project-study-setup/1",
        "project_id": clean_project,
        "project_title": title,
        "purpose": purpose,
        **coordinates,
    }
    source_digest = hashlib.sha256(
        json.dumps(
            digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    return GuidedProjectStudySetup(
        project_id=clean_project,
        project_title=title,
        question=question,
        purpose=purpose,
        data_source=data_source,
        cohort=cohort,
        modules=modules,
        outcome=outcome,
        time_window=time_window,
        comparator=comparator,
        export_format=export_format,
        analysis_goal=analysis_goal,
        confirmations=confirmations,
        source_digest=source_digest,
        migrated_fields=migrated_fields,
        missing_required=missing,
    )


def _upsert_session(session: Dict[str, Any]) -> None:
    sessions = [row for row in _load_sessions() if row.get("id") != session.get("id")]
    sessions.insert(0, session)
    _save_sessions(sessions)


def _has_guided_project_marker(path: Path) -> bool:
    return (path / "guided_draft.json").is_file() or (
        path / "guided_copilot_session.json"
    ).is_file()


def _safe_project_dir(
    value: Any, *, allow_marked_external: bool = False
) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    require_instance_path(text)
    try:
        candidate = Path(text).expanduser().resolve()
        root = _PROJECTS_ROOT.expanduser().resolve()
    except OSError:
        return None
    if candidate == root or root in candidate.parents:
        return candidate
    if (
        allow_marked_external
        and candidate.is_dir()
        and _has_guided_project_marker(candidate)
    ):
        return candidate
    return None


def default_project_parent() -> Path:
    """Where a new local project folder goes when the user names no parent.

    ``Documents/EasyICU`` (or ``EasyICU`` in the home folder when there is no
    Documents folder): a place a clinician finds in Finder or Explorer. The
    desktop app points ``EASYICU_HOME`` at its private state folder, so there
    the OS user's home is used; elsewhere ``user_home()`` keeps test and
    instance isolation. A hosted instance keeps its own projects root.
    """

    if is_hosted():
        return _PROJECTS_ROOT
    from easyicu.webserver.storage_locations import project_directory

    return project_directory()


def _automatic_project_dir(draft_id: Any) -> Path | None:
    from easyicu.webserver.settings import load_settings

    if not isinstance(draft_id, str) or not _PROJECT_ID.fullmatch(draft_id):
        return None
    try:
        drafts = _read_raw().get("drafts", [])
        (draft,) = (row for row in drafts if isinstance(row, dict) and row.get("id") == draft_id)
        if draft.get("surface_visibility", "product") != "product":
            return None
        settings = None if is_hosted() else load_settings()
        if settings is not None and settings.get("first_run_completed") is not True:
            return None
        workspace = _PROJECTS_ROOT if settings is None else Path(settings["project_dir"])
        candidate = Path(draft["project_dir"]).expanduser()
        if not candidate.is_absolute() or not workspace.is_absolute():
            return None
        candidate = candidate.resolve(strict=True)
        resolved_workspace = workspace.resolve(strict=True)
        # Local Settings stores the canonical directory when it is confirmed.
        if settings is not None and resolved_workspace != workspace:
            return None
        if resolved_workspace not in candidate.parents or not candidate.is_dir():
            return None
        require_instance_path(candidate)
        for name in ("guided_draft.json", "guided_copilot_session.json"):
            try:
                info = (candidate / name).lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return None
        return candidate
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None


def _safe_project_parent_dir(value: Any) -> Path | None:
    text = str(value or "").strip()
    default_parent = default_project_parent()
    require_instance_path(text or default_parent)
    if not text:
        return default_parent
    try:
        candidate = Path(text).expanduser().resolve()
        roots = {
            _PROJECTS_ROOT.expanduser().resolve(),
            default_parent.expanduser().resolve(),
        }
    except OSError:
        return None
    if candidate in roots:
        return candidate
    if (
        candidate == candidate.parent
        or not candidate.exists()
        or not candidate.is_dir()
    ):
        return None
    return candidate


def _find_session_by_project_dir(project_dir: Path) -> Dict[str, Any] | None:
    resolved = str(project_dir)
    for row in _load_sessions():
        if str(row.get("project_dir") or "") == resolved:
            return row
    return None


def _session_file(project_dir: Path) -> Path:
    path = project_dir / "guided_copilot_session.json"
    require_instance_path(path)
    return path


def _read_project_session(project_dir: Path) -> Dict[str, Any] | None:
    path = _session_file(project_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) and data.get("id") else None


def _refresh_privacy(session: Dict[str, Any]) -> None:
    markers = _row_level_markers(session)
    session["privacy"] = {
        "no_patient_rows_persisted": not markers,
        "row_level_markers": markers,
        "scan": "guided_copilot_session_json_keys",
    }


def _persist_session(session: Dict[str, Any]) -> None:
    project_dir = _safe_project_dir(
        session.get("project_dir"), allow_marked_external=True
    ) or _project_dir_for_session(str(session["id"]))
    session["project_dir"] = str(project_dir)
    require_instance_path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    _refresh_privacy(session)
    _session_file(project_dir).write_text(
        json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _goal_cards() -> List[Dict[str, str]]:
    return [
        {
            "goal": goal,
            "label_en": meta["label_en"],
            "label_zh": meta["label_zh"],
            "summary_en": meta["summary_en"],
            "summary_zh": meta["summary_zh"],
            "target_route": meta["target_route"],
        }
        for goal, meta in _GOAL_META.items()
    ]


def _public_messages(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = session.get("messages") if isinstance(session.get("messages"), list) else []
    public: List[Dict[str, Any]] = []
    for row in rows[-40:]:
        if not isinstance(row, dict):
            continue
        role = _choice(row.get("role"), {"user", "assistant", "system"}, "assistant")
        item: Dict[str, Any] = {
            "role": role,
            "created_at": row.get("created_at"),
        }
        for key in ("intent", "goal", "action"):
            if row.get(key):
                item[key] = _clean_text(row.get(key), max_len=80)
        if row.get("text"):
            item["text"] = _clean_text(row.get("text"), max_len=500)
        reply = row.get("reply") if isinstance(row.get("reply"), dict) else None
        if reply:
            item["reply"] = {
                "en": _clean_text(reply.get("en"), max_len=700),
                "zh": _clean_text(reply.get("zh"), max_len=700),
            }
        public.append(item)
    return public


def _public_session(session: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": session.get("id"),
        "kind": "guided_copilot_session",
        "mode": session.get("mode"),
        "status": session.get("status"),
        "step": session.get("step"),
        "goal": session.get("goal"),
        "slots": session.get("slots") or {},
        "handoff": session.get("handoff"),
        "context": session.get("context"),
        "project_dir": session.get("project_dir"),
        "project_kind": session.get("project_kind"),
        "project_title": session.get("project_title"),
        "draft_id": session.get("draft_id"),
        "memory_scope": session.get("memory_scope"),
        "messages": _public_messages(session),
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
        "local_first": session.get("local_first"),
        "privacy": session.get("privacy"),
    }


def _project_dir_for_session(session_id: str) -> Path:
    return _PROJECTS_ROOT / f"guided-copilot-{session_id[-12:]}"


def _prefill_for(goal: str, session: Dict[str, Any]) -> Dict[str, Any]:
    context = session.get("context") if isinstance(session.get("context"), dict) else {}
    slots = session.get("slots") if isinstance(session.get("slots"), dict) else {}
    design = (
        slots.get("study_design") if isinstance(slots.get("study_design"), dict) else {}
    )
    study_params = (
        slots.get("study_params") if isinstance(slots.get("study_params"), dict) else {}
    )
    extraction = (
        slots.get("extraction") if isinstance(slots.get("extraction"), dict) else {}
    )
    return {
        "source": "guided_copilot",
        "goal": goal,
        "mode": session.get("mode") or "local",
        "data_mode": context.get("data_mode") or ("real" if is_hosted() else "demo"),
        "question_hint": slots.get("question_hint") or "",
        "cohort_hint": slots.get("cohort_hint") or "",
        "module_hint": slots.get("module_hint") or "",
        # Study-design slots collected conversationally (Copilot completeness rule):
        # outcome / observation window / comparator / export destination.
        "outcome_hint": design.get("outcome_label")
        or study_params.get("outcome")
        or slots.get("outcome_hint")
        or "",
        "time_window_hint": study_params.get("window")
        or design.get("window")
        or slots.get("time_window_hint")
        or "",
        "comparator_hint": design.get("comparator_label")
        or study_params.get("exposure")
        or slots.get("comparator_hint")
        or "",
        "export_destination_hint": extraction.get("export_dir")
        or slots.get("export_destination_hint")
        or "",
        "route_source": context.get("route") or "guided",
    }


def _handoff_for(goal: str, session: Dict[str, Any]) -> Dict[str, Any]:
    meta = _GOAL_META[goal]
    return {
        "type": "module_handoff",
        "status": "ready",
        "goal": goal,
        "target_route": meta["target_route"],
        "label_en": meta["label_en"],
        "label_zh": meta["label_zh"],
        "prefill": _prefill_for(goal, session),
        "requires_user_confirm": True,
    }


def _infer_goal(text: str) -> str | None:
    value = text.lower()
    if any(
        token in value
        for token in (
            "idea",
            "paper",
            "pdf",
            "article",
            "frontier",
            "选题",
            "想法",
            "文章",
            "论文",
            "综述",
            "前沿",
            "挖掘",
        )
    ):
        return "idea_mining"
    if any(
        token in value
        for token in (
            "review data",
            "patient review",
            "cohort review",
            "cross-db",
            "crossdb",
            "compare",
            "patient",
            "visual",
            "visualiz",
            "drill",
            "审阅",
            "查看",
            "可视",
            "患者",
            "跨库",
            "比较",
        )
    ):
        return "review_data"
    if any(
        token in value
        for token in (
            "extract",
            "export",
            "data",
            "module",
            "feature",
            "cohort",
            "抽取",
            "导出",
            "数据",
            "特征",
            "队列",
        )
    ):
        return "data_extraction"
    if any(
        token in value
        for token in (
            "agent",
            "analysis",
            "run",
            "model",
            "draft",
            "manuscript",
            "项目",
            "分析",
            "建模",
            "草稿",
            "运行",
        )
    ):
        return "run_agent"
    return None


def _reply_choose_goal() -> Dict[str, Any]:
    return {
        "reply": {
            "en": "Pick a goal card first. Local mode can route and prefill the right workspace, but it does not pretend to understand every free-form research request.",
            "zh": "请先选一个目标卡片。本地模式可以路由并预填正确工作区，但不会假装理解所有自由研究请求。",
        },
        "goal_cards": _goal_cards(),
        "chips": [
            {
                "label_en": "Find a Study Idea",
                "label_zh": "找研究想法",
                "action": "choose_goal",
                "goal": "idea_mining",
            },
            {
                "label_en": "Prepare Data",
                "label_zh": "准备数据",
                "action": "choose_goal",
                "goal": "data_extraction",
            },
            {
                "label_en": "Run a Research Project",
                "label_zh": "运行研究项目",
                "action": "choose_goal",
                "goal": "run_agent",
            },
        ],
    }


def _reply_goal_ready(goal: str, session: Dict[str, Any]) -> Dict[str, Any]:
    meta = _GOAL_META[goal]
    return {
        "reply": {
            "en": f"Good. I will hand this to {meta['label_en']} and let that module own the detailed configuration.",
            "zh": f"好的。我会把它交接到“{meta['label_zh']}”，由那个模块继续负责详细配置。",
        },
        "goal_cards": _goal_cards(),
        "handoff": _handoff_for(goal, session),
        "chips": [
            {
                "label_en": f"Open {meta['label_en']}",
                "label_zh": f"打开{meta['label_zh']}",
                "action": "handoff_to_module",
                "goal": goal,
            },
            {
                "label_en": "Choose another goal",
                "label_zh": "重选目标",
                "action": "reset_goal",
            },
        ],
    }


def create_guided_session(body: Dict[str, Any]) -> Dict[str, Any]:
    payload = body if isinstance(body, dict) else {}
    context = _sanitize_context(payload.get("context"))
    mode = _choice(payload.get("mode"), {"local", "ai"}, "local")
    now = _now()
    session_id = _session_id(
        "|".join([now, mode, context["route"], secrets.token_hex(16)])
    )
    project_dir = _project_dir_for_session(session_id)
    session = {
        "id": session_id,
        "kind": "guided_copilot_session",
        "mode": mode,
        "status": "active",
        "step": "choose_goal",
        "goal": None,
        "slots": {},
        "handoff": None,
        "context": context,
        "project_dir": str(project_dir),
        "project_kind": "guided_copilot_session_folder",
        "project_title": _clean_text(
            payload.get("title"), "Guided Copilot session", max_len=90
        ),
        "memory_scope": "guided_frontdoor_session_folder",
        "messages": [],
        "created_at": now,
        "updated_at": now,
        "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
    }
    _persist_session(session)
    with _LOCK:
        _upsert_session(session)
    return {
        "ok": True,
        "session": _public_session(session),
        "storage": "metadata_only",
        **_reply_choose_goal(),
    }


def open_guided_project(body: Dict[str, Any]) -> Dict[str, Any]:
    payload = body if isinstance(body, dict) else {}
    lookup_id = payload.get("draft_id")
    automatic = "automatic_restore" in payload
    if automatic:
        project_dir = (
            _automatic_project_dir(lookup_id) if payload["automatic_restore"] is True else None
        )
        if project_dir is None:
            return dict(_RESTORE_UNAVAILABLE)
    elif "project_dir" not in payload and isinstance(lookup_id, str) and lookup_id:
        try:
            registry = json.loads(_CONFIG_PATH.read_bytes())
        except FileNotFoundError:
            registry = {}
        except (OSError, ValueError, RecursionError):
            return {"ok": False, "error": "invalid_guided_registry"}
        rows = registry.get("drafts", []) if isinstance(registry, dict) else None
        if not isinstance(rows, list) or any(
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"].strip()
            for row in rows
        ):
            return {"ok": False, "error": "invalid_guided_registry"}
        matches = [row for row in rows if row["id"] == lookup_id]
        if not matches:
            return {"ok": False, "error": "guided_draft_not_found"}
        draft = matches[0] if len(matches) == 1 else {}
        if not draft or draft.get("surface_visibility", "product") != "product":
            return {"ok": False, "error": "invalid_guided_registry"}
        payload = {**payload, "project_dir": draft.get("project_dir")}
    if not automatic:
        project_dir = _safe_project_dir(
            payload.get("project_dir"), allow_marked_external=True
        )
    if project_dir is None:
        return {
            "ok": False,
            "blocked": True,
            "error": "invalid_guided_project_dir",
            "reason": "Guided project memory can only be opened from an EasyICU projects folder or a folder that contains Guided metadata.",
            "storage": "metadata_only",
        }
    if not project_dir.exists():
        return {
            "ok": False,
            "blocked": True,
            "error": "guided_project_folder_not_found",
            "reason": "The selected local project folder does not exist on this machine.",
            "storage": "metadata_only",
        }
    context = _sanitize_context(payload.get("context"))
    mode = _choice(payload.get("mode"), {"local", "ai"}, "local")
    title = _clean_text(payload.get("title"), "Guided project", max_len=90)
    draft_id = _clean_text(payload.get("draft_id"), max_len=80)
    draft_path = project_dir / "guided_draft.json"
    require_instance_path(draft_path)
    try:
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        if isinstance(draft, dict):
            title = _clean_text(draft.get("title"), title, max_len=90)
            draft_id = _clean_text(draft.get("id"), draft_id, max_len=80)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        draft = None
    if automatic:
        if not isinstance(draft, dict) or draft.get("id") != lookup_id:
            return dict(_RESTORE_UNAVAILABLE)
        draft_id = lookup_id

    with _LOCK:
        session = _read_project_session(project_dir) or _find_session_by_project_dir(
            project_dir
        )
        saved_draft_id = session and session.get("draft_id")
        if automatic and saved_draft_id and saved_draft_id != lookup_id:
            return dict(_RESTORE_UNAVAILABLE)
        now = _now()
        if session is None:
            session = {
                "id": _session_id("project|" + str(project_dir)),
                "kind": "guided_copilot_session",
                "mode": mode,
                "status": "active",
                "step": "choose_goal",
                "goal": None,
                "slots": {},
                "handoff": None,
                "context": context,
                "project_dir": str(project_dir),
                "project_kind": "guided_project_memory",
                "project_title": title,
                "draft_id": draft_id or None,
                "memory_scope": "project_folder",
                "messages": [],
                "created_at": now,
                "updated_at": now,
                "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
            }
        else:
            session["mode"] = _choice(session.get("mode"), {"local", "ai"}, mode)
            session["status"] = session.get("status") or "active"
            session["step"] = session.get("step") or "choose_goal"
            session["context"] = context
            session["project_dir"] = str(project_dir)
            session["project_kind"] = "guided_project_memory"
            session["project_title"] = title
            session["draft_id"] = draft_id or session.get("draft_id")
            session["memory_scope"] = "project_folder"
            session["local_first"] = {"uploads": 0, "tokens": 0, "external_calls": 0}
            session["updated_at"] = now
        _persist_session(session)
        _upsert_session(session)
    return {
        "ok": True,
        "session": _public_session(session),
        "opened": True,
        "storage": "metadata_only",
        "messages_restored": len(_public_messages(session)),
        "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
        **_reply_choose_goal(),
    }


def post_guided_message(body: Dict[str, Any]) -> Dict[str, Any]:
    payload = body if isinstance(body, dict) else {}
    session_id = str(payload.get("session_id") or "")
    text = _clean_text(payload.get("message"), max_len=500)
    context = _sanitize_context(payload.get("context"))
    with _LOCK:
        session = _find_session(session_id) if session_id else None
        if session is None:
            created = create_guided_session(
                {"mode": payload.get("mode") or "local", "context": context}
            )
            session = _find_session(created["session"]["id"])
        if session is None:
            return {"ok": False, "error": "session_create_failed"}

        now = _now()
        goal = _infer_goal(text)
        messages = (
            session.get("messages") if isinstance(session.get("messages"), list) else []
        )
        messages.append({"role": "user", "text": text, "created_at": now})
        session["context"] = context
        if goal:
            session["goal"] = goal
            session["step"] = "handoff_ready"
            session["slots"] = {
                **(
                    session.get("slots")
                    if isinstance(session.get("slots"), dict)
                    else {}
                ),
                "question_hint": text,
            }
            session["handoff"] = _handoff_for(goal, session)
            response = _reply_goal_ready(goal, session)
            messages.append(
                {
                    "role": "assistant",
                    "intent": "goal_detected",
                    "goal": goal,
                    "reply": response["reply"],
                    "created_at": now,
                }
            )
        else:
            session["step"] = "choose_goal"
            session["handoff"] = None
            response = _reply_choose_goal()
            messages.append(
                {
                    "role": "assistant",
                    "intent": "choose_goal_fallback",
                    "reply": response["reply"],
                    "created_at": now,
                }
            )
        session["messages"] = messages[-_MAX_MESSAGES:]
        session["updated_at"] = now
        _persist_session(session)
        _upsert_session(session)
    return {
        "ok": True,
        "session": _public_session(session),
        "storage": "metadata_only",
        "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
        **response,
    }


def execute_guided_action(body: Dict[str, Any]) -> Dict[str, Any]:
    payload = body if isinstance(body, dict) else {}
    action = str(payload.get("action") or "").strip()
    goal = str(payload.get("goal") or "").strip()
    session_id = str(payload.get("session_id") or "")
    with _LOCK:
        session = _find_session(session_id) if session_id else None
        if session is None and action == "update_slots":
            return {
                "ok": False,
                "blocked": True,
                "error": "guided_project_session_required",
                "reason": "Guided Copilot slot updates require an existing project-folder session.",
                "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
            }
        if session is None:
            created = create_guided_session(
                {
                    "mode": payload.get("mode") or "local",
                    "context": payload.get("context"),
                }
            )
            session = _find_session(created["session"]["id"])
        if session is None:
            return {"ok": False, "error": "session_create_failed"}
        if action == "update_slots":
            if session.get("memory_scope") != "project_folder":
                return {
                    "ok": False,
                    "blocked": True,
                    "error": "guided_project_memory_required",
                    "reason": "Required Copilot configuration is only persisted inside a local project folder.",
                    "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
                }
            now = _now()
            if payload.get("context") is not None:
                session["context"] = _sanitize_context(payload.get("context"))
            if goal in _VALID_GOALS:
                session["goal"] = goal
            step = _clean_text(payload.get("step"), max_len=60)
            if step:
                session["step"] = step
            try:
                session["slots"] = _merge_slots(
                    session.get("slots"), payload.get("slots")
                )
            except GuidedProjectMigrationError as exc:
                return {
                    "ok": False,
                    "blocked": True,
                    "error": exc.code,
                    "reason": str(exc),
                    "details": exc.details,
                    "storage": "metadata_only",
                    "persisted": False,
                    "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
                }
            session["updated_at"] = now
            _persist_session(session)
            _upsert_session(session)
            return {
                "ok": True,
                "action": action,
                "session": _public_session(session),
                "storage": "metadata_only",
                "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
            }
        if action == "reset_goal":
            messages = (
                session.get("messages")
                if isinstance(session.get("messages"), list)
                else []
            )
            now = _now()
            session["goal"] = None
            session["handoff"] = None
            session["step"] = "choose_goal"
            messages.append(
                {
                    "role": "assistant",
                    "intent": "reset_goal",
                    "reply": _reply_choose_goal()["reply"],
                    "created_at": now,
                }
            )
            session["messages"] = messages[-_MAX_MESSAGES:]
            session["updated_at"] = now
            _persist_session(session)
            _upsert_session(session)
            return {
                "ok": True,
                "session": _public_session(session),
                **_reply_choose_goal(),
            }
        if action in {"choose_goal", "handoff_to_module"}:
            if goal not in _VALID_GOALS:
                return {
                    "ok": False,
                    "blocked": True,
                    "error": "unsupported_guided_goal",
                    "reason": "Guided Copilot only routes to whitelisted native modules.",
                    "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
                }
            now = _now()
            if payload.get("context") is not None:
                session["context"] = _sanitize_context(payload.get("context"))
            session["goal"] = goal
            session["step"] = "handoff_ready"
            session["handoff"] = _handoff_for(goal, session)
            session["updated_at"] = now
            response = _reply_goal_ready(goal, session)
            messages = (
                session.get("messages")
                if isinstance(session.get("messages"), list)
                else []
            )
            messages.append(
                {
                    "role": "user",
                    "action": action,
                    "goal": goal,
                    "text": response["handoff"]["label_en"],
                    "created_at": now,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "intent": (
                        "goal_detected" if action == "choose_goal" else "module_handoff"
                    ),
                    "goal": goal,
                    "reply": response["reply"],
                    "created_at": now,
                }
            )
            session["messages"] = messages[-_MAX_MESSAGES:]
            _persist_session(session)
            _upsert_session(session)
            result: Dict[str, Any] = {
                "type": "guided_goal" if action == "choose_goal" else "navigate",
                "goal": goal,
                "handoff": response["handoff"],
            }
            if action == "handoff_to_module":
                result["target"] = response["handoff"]["target_route"]
                result["prefill"] = response["handoff"]["prefill"]
            return {
                "ok": True,
                "action": action,
                "result": result,
                "session": _public_session(session),
                "storage": "metadata_only",
                "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
                **response,
            }
    return {
        "ok": False,
        "blocked": True,
        "error": "unsupported_guided_action",
        "reason": "Guided Copilot only executes whitelisted local routing actions.",
        "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
    }


def list_guided_sessions(limit: int = 20) -> Dict[str, Any]:
    with _LOCK:
        rows = _load_sessions()
    rows.sort(
        key=lambda row: str(row.get("updated_at") or row.get("created_at") or ""),
        reverse=True,
    )
    cap = max(1, min(int(limit or 20), 100))
    return {
        "ok": True,
        "sessions": [_public_session(row) for row in rows[:cap]],
        "count": len(rows),
        "config_path": str(_CONFIG_PATH),
        "storage": "metadata_only",
    }


def _row_level_markers(value: Any, markers: List[str] | None = None) -> List[str]:
    found = markers if markers is not None else []
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in _ROW_LEVEL_KEYS:
                found.append(str(key))
            _row_level_markers(child, found)
    elif isinstance(value, list):
        for child in value:
            _row_level_markers(child, found)
    return found


def _draft_id(seed: str) -> str:
    return "draft_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def _folder_name(value: Any, fallback: str) -> str:
    """The project title as a folder name that every desktop OS accepts.

    Letters in any script and the title's own case and spacing are kept;
    path separators, characters Windows forbids, control characters, and
    leading or trailing dots and spaces are removed.
    """

    text = unicodedata.normalize("NFC", str(value or ""))
    text = "".join(
        " " if ch in '/\\:*?"<>|' or unicodedata.category(ch)[0] == "C" else ch
        for ch in text
    )
    text = re.sub(r"\s+", " ", text).strip(" .")[:_MAX_FOLDER_NAME].strip(" .")
    if not text:
        return fallback
    if text.split(".", 1)[0].strip().upper() in _WINDOWS_RESERVED_NAMES:
        text = f"{text}_"
    return text


def _project_dir_for(title: str, requested_name: Any = None, parent_dir: Any = None) -> Path | None:
    """The first free folder named after the project inside the parent."""

    parent = _safe_project_parent_dir(parent_dir)
    if parent is None:
        return None
    base = _folder_name(requested_name or title, "New study")
    registered = {
        str(row.get("project_dir") or "").casefold()
        for row in (_read_raw().get("drafts") or [])
        if isinstance(row, dict)
    }
    for index in range(1, 1000):
        name = base if index == 1 else f"{base} {index}"
        candidate = parent / name
        if not candidate.exists() and str(candidate).casefold() not in registered:
            return candidate
    return None


def _normalise_draft(
    body: Dict[str, Any], existing_id: str | None = None
) -> Dict[str, Any]:
    created = _now()
    title = _clean_text(
        body.get("title") or body.get("study_id"), "Untitled guided study", max_len=90
    )
    branch = _choice(body.get("branch"), _VALID_BRANCHES, "predict")
    depth = _choice(body.get("depth"), _VALID_DEPTHS, "full")
    data_mode = _choice(body.get("data_mode"), _VALID_DATA_MODES, "real" if is_hosted() else "demo")
    draft_id = existing_id or _draft_id("|".join([created, title, branch, depth, uuid.uuid4().hex]))
    project_dir = _project_dir_for(title, body.get("folder_slug"), body.get("parent_dir"))
    if project_dir is None:
        raise ValueError("invalid_guided_parent_dir")
    payload: Dict[str, Any] = {
        "id": draft_id,
        "kind": "guided_draft",
        "status": "metadata_only",
        "title": title,
        "branch": branch,
        "depth": depth,
        "data_mode": data_mode,
        "question": _clean_text(body.get("question"), max_len=260),
        "cohort_hint": _clean_text(body.get("cohort_hint"), max_len=120),
        "module_hint": _clean_text(body.get("module_hint"), max_len=120),
        "source": _source_meta(body.get("source")),
        "agent_run_created": False,
        "project_dir": str(project_dir),
        "project_parent_dir": str(project_dir.parent),
        "project_kind": "guided_draft_folder",
        "project_artifact": "guided_draft.json",
        "run_id": None,
        "reportable": False,
        "draft_unlocked": False,
        "local_first": {"uploads": 0, "tokens": 0, "external_calls": 0},
        "created_at": created,
        "updated_at": created,
    }
    markers = _row_level_markers(payload)
    payload["privacy"] = {
        "no_patient_rows_persisted": not markers,
        "row_level_markers": markers,
        "scan": "draft_metadata_json_keys",
    }
    return payload


def list_guided_drafts(limit: int = 20) -> Dict[str, Any]:
    # Import the project/run owners lazily so the metadata registry stays
    # dependency-neutral during module initialization.  These public contracts
    # expose only project identifiers, lifecycle state, and aggregate run
    # receipts; no patient rows or arbitrary paths are projected to the rail.
    from easyicu.webserver import agent_runs, study_contexts
    from easyicu.webserver.pi_copilot.project_authority import ProjectAuthorityStore

    raw = _read_raw()
    rows = raw.get("drafts") if isinstance(raw.get("drafts"), list) else []
    drafts = [
        row
        for row in rows
        if isinstance(row, dict)
        and row.get("id")
        and row.get("surface_visibility", "product") == "product"
    ]
    drafts.sort(
        key=lambda row: str(row.get("updated_at") or row.get("created_at") or ""),
        reverse=True,
    )
    cap = max(1, min(int(limit or 20), 100))
    visible_drafts = drafts[:cap]
    authority = ProjectAuthorityStore()
    study_ids_by_project = {
        str(row.get("id") or ""): authority.resolve(str(row.get("id") or ""))
        for row in visible_drafts
    }
    contexts_by_id = study_contexts.get_contexts(
        [study_id for study_id in study_ids_by_project.values() if study_id]
    )
    # Old project folders can carry the default ``demo`` flag even after the
    # project is bound to a real registered export through StudyContext.  The
    # rail is a projection, so derive its data-mode label from the current
    # project setup instead of repeating stale creation-time metadata.  No
    # patient rows or host paths are returned.
    projected_drafts: List[Dict[str, Any]] = []
    for row in visible_drafts:
        projected = dict(row)
        setup = read_project_study_setup(str(row.get("id") or ""))
        if setup is not None and setup.data_source:
            projected["data_mode"] = "real"
        study_id = study_ids_by_project.get(str(row.get("id") or ""))
        study = contexts_by_id.get(study_id) if study_id else None
        if study and study.get("data_source"):
            projected["data_mode"] = "real"
        history = agent_runs.list_run_history(study_id=study_id, limit=1) if study_id else {}
        runs = [item for item in (history.get("runs") or []) if isinstance(item, dict)]
        latest_run = runs[0] if runs else None
        if latest_run:
            projected["workflow_status"] = (
                "plan_review"
                if (
                    latest_run.get("pending_review_reason_codes")
                    or str(latest_run.get("run_status") or "")
                    in {"waiting_for_review", "pending_review"}
                )
                else "analysis_review"
            )
        elif study and study.get("active_job_id"):
            projected["workflow_status"] = "analysis_running"
        elif study and study.get("data_source"):
            projected["workflow_status"] = "configured"
        projected_drafts.append(projected)
    return {
        "ok": True,
        "drafts": projected_drafts,
        "count": len(drafts),
        "default_parent_dir": str(default_project_parent().expanduser().resolve()),
        "config_path": str(_CONFIG_PATH),
        "storage": "metadata_only",
    }


def _draft_project_dir(project_id: str) -> Path | None:
    """Return the existing local folder of one registered Guided draft."""

    clean_project = _clean_text(project_id, max_len=160)
    if not clean_project:
        return None
    with _LOCK:
        raw = _read_raw()
    rows = raw.get("drafts") if isinstance(raw.get("drafts"), list) else []
    draft = next(
        (
            row
            for row in rows
            if isinstance(row, dict) and str(row.get("id") or "") == clean_project
        ),
        None,
    )
    if draft is None:
        return None
    project_dir = _safe_project_dir(
        draft.get("project_dir"), allow_marked_external=True
    )
    if project_dir is None or not project_dir.is_dir():
        return None
    return project_dir


def _notes_payload(project_id: str, project_dir: Path | None) -> Dict[str, Any]:
    if project_dir is None:
        return {
            "ok": True,
            "project_id": project_id,
            "available": False,
            "present": False,
            "text": "",
            "updated_at": None,
        }
    path = project_dir / _NOTES_FILE
    require_instance_path(path)
    if not path.is_file():
        return {
            "ok": True,
            "project_id": project_id,
            "available": True,
            "present": False,
            "text": "",
            "updated_at": None,
        }
    text = path.read_text(encoding="utf-8", errors="replace")[:_MAX_NOTES_CHARS]
    updated = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    return {
        "ok": True,
        "project_id": project_id,
        "available": True,
        "present": True,
        "text": text,
        "updated_at": updated.isoformat().replace("+00:00", "Z"),
    }


def read_project_notes(project_id: str) -> Dict[str, Any]:
    """Read the researcher's notes for one project from its local folder.

    Notes are the researcher's own free text; they are project memory, not
    model input, and never leave the folder. A project without a registered
    local folder reports ``available: false`` so the client keeps its own
    browser-local fallback.
    """

    clean_project = _clean_text(project_id, max_len=160)
    return _notes_payload(clean_project, _draft_project_dir(clean_project))


def write_project_notes(project_id: str, text: Any) -> Dict[str, Any]:
    """Replace the project's notes file atomically and return the saved state."""

    clean_project = _clean_text(project_id, max_len=160)
    project_dir = _draft_project_dir(clean_project)
    if project_dir is None:
        return {
            "ok": False,
            "error": "project_notes_unavailable",
            "reason": "This project has no registered local folder; notes stay in this browser.",
            "project_id": clean_project,
        }
    if text is not None and not isinstance(text, str):
        return {
            "ok": False,
            "error": "project_notes_invalid",
            "reason": "Notes must be plain text.",
            "project_id": clean_project,
        }
    body = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if len(body) > _MAX_NOTES_CHARS:
        return {
            "ok": False,
            "error": "project_notes_too_long",
            "reason": f"Notes are limited to {_MAX_NOTES_CHARS} characters.",
            "project_id": clean_project,
        }
    path = project_dir / _NOTES_FILE
    require_instance_path(path)
    with _LOCK:
        if not body.strip() and not path.exists():
            return _notes_payload(clean_project, project_dir)
        temporary = path.with_name(f".{_NOTES_FILE}.tmp")
        require_instance_path(temporary)
        temporary.write_text(body, encoding="utf-8")
        temporary.replace(path)
    return _notes_payload(clean_project, project_dir)


def _trash_guided_project_folder(project_dir_value: Any, draft_id: str) -> None:
    require_instance_path(project_dir_value)
    if is_hosted():
        unavailable()  # The Unix user's system trash is outside the instance.
    raw_path = Path(str(project_dir_value or "")).expanduser()
    if not draft_id:
        raise GuidedProjectTrashError(
            "project_folder_trash_confirmation_required",
            "A matching draft identifier is required before moving project files to the system trash.",
        )
    if raw_path.is_symlink():
        raise GuidedProjectTrashError(
            "project_folder_symlink_not_allowed",
            "EasyICU will not move a symbolic-link project folder to the system trash.",
        )
    try:
        project_dir = raw_path.resolve(strict=True)
        projects_root = _PROJECTS_ROOT.expanduser().resolve()
        default_parent = default_project_parent().expanduser().resolve()
        home_dir = state_paths.user_home().resolve()
    except OSError as exc:
        raise GuidedProjectTrashError(
            "project_folder_not_found",
            "The registered local project folder no longer exists.",
        ) from exc
    if project_dir in {Path(project_dir.anchor), home_dir, projects_root, default_parent}:
        raise GuidedProjectTrashError(
            "project_folder_scope_not_allowed",
            "EasyICU will not move a filesystem root, home folder, or projects root to the system trash.",
        )
    if not project_dir.is_dir():
        raise GuidedProjectTrashError(
            "project_folder_not_found",
            "The registered local project folder no longer exists.",
        )
    marker_path = project_dir / "guided_draft.json"
    if marker_path.is_symlink():
        raise GuidedProjectTrashError(
            "project_folder_marker_invalid",
            "The Guided project marker must be a regular file inside the project folder.",
        )
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        raise GuidedProjectTrashError(
            "project_folder_marker_invalid",
            "The registered folder does not contain a readable Guided project marker.",
        ) from exc
    if not isinstance(marker, dict) or str(marker.get("id") or "") != draft_id:
        raise GuidedProjectTrashError(
            "project_folder_marker_mismatch",
            "The project marker does not match the selected Guided project.",
        )
    try:
        _send2trash(str(project_dir))
    except OSError as exc:
        raise GuidedProjectTrashError(
            "project_folder_trash_failed",
            "The local project folder could not be moved to the system trash.",
        ) from exc


def remove_guided_draft(body: Dict[str, Any]) -> Dict[str, Any]:
    payload = body if isinstance(body, dict) else {}
    if payload.get("delete_project_folder") is True:
        return {
            "ok": False,
            "blocked": True,
            "error": "project_folder_delete_not_supported",
            "reason": "Guided draft removal only unregisters metadata. Local project folders are never deleted by this endpoint.",
            "storage": "metadata_only",
            "disk_deleted": False,
        }
    draft_id = _clean_text(payload.get("draft_id") or payload.get("id"), max_len=80)
    project_dir = _safe_project_dir(
        payload.get("project_dir"), allow_marked_external=True
    )
    raw = _read_raw()
    rows = raw.get("drafts") if isinstance(raw.get("drafts"), list) else []
    kept: List[Dict[str, Any]] = []
    removed: Dict[str, Any] | None = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        same_id = bool(draft_id and row.get("id") == draft_id)
        same_project = bool(
            project_dir and str(row.get("project_dir") or "") == str(project_dir)
        )
        if same_id or same_project:
            removed = row
            continue
        kept.append(row)
    if removed is None:
        return {
            "ok": False,
            "blocked": True,
            "error": "guided_draft_not_found",
            "reason": "No matching metadata-only Guided draft was found in the local registry.",
            "storage": "metadata_only",
            "disk_deleted": False,
        }
    trash_project_folder = payload.get("trash_project_folder") is True
    if trash_project_folder:
        if not draft_id or payload.get("trash_confirmation") != draft_id:
            return {
                "ok": False,
                "blocked": True,
                "error": "project_folder_trash_confirmation_required",
                "reason": "Confirm the exact Guided project before moving its local folder to the system trash.",
                "storage": "metadata_only",
                "disk_deleted": False,
                "project_folder_trashed": False,
            }
        try:
            _trash_guided_project_folder(removed.get("project_dir"), draft_id)
        except GuidedProjectTrashError as exc:
            return {
                "ok": False,
                "blocked": True,
                "error": exc.code,
                "reason": str(exc),
                "storage": "metadata_only",
                "disk_deleted": False,
                "project_folder_trashed": False,
            }
    raw["schema_version"] = max(2, int(raw.get("schema_version") or 1))
    raw["updated_at"] = _now()
    raw["drafts"] = kept[:_MAX_DRAFTS]
    if not isinstance(raw.get("sessions"), list):
        raw["sessions"] = []
    _write_raw(raw)
    return {
        "ok": True,
        "removed": True,
        "draft_id": removed.get("id"),
        "project_dir": removed.get("project_dir"),
        "storage": "metadata_only",
        "disk_deleted": False,
        "project_folder_trashed": trash_project_folder,
        "recoverable_from_system_trash": trash_project_folder,
        "reason": (
            "Removed from the Guided draft list and moved the local project folder to the system trash."
            if trash_project_folder
            else "Removed from the Guided draft list only; the local project folder was left untouched."
        ),
    }


def create_guided_draft(body: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        return _create_guided_draft(body)


def _create_guided_draft(body: Dict[str, Any]) -> Dict[str, Any]:
    try:
        draft = _normalise_draft(body if isinstance(body, dict) else {})
    except ValueError as exc:
        return {
            "ok": False,
            "blocked": True,
            "error": str(exc) or "invalid_guided_parent_dir",
            "reason": "Choose an existing local folder where the new Guided project folder should be created.",
            "storage": "metadata_only",
            "persisted": False,
        }
    project_dir = Path(str(draft["project_dir"]))
    require_instance_path(project_dir / "guided_draft.json")
    try:
        # A new project never adopts a folder that appeared since it was named.
        project_dir.mkdir(parents=True, exist_ok=False)
        (project_dir / "guided_draft.json").write_text(
            json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:
        return {
            "ok": False,
            "blocked": True,
            "error": "guided_project_folder_create_failed",
            "reason": str(exc),
            "project_parent_dir": draft.get("project_parent_dir"),
            "storage": "metadata_only",
            "persisted": False,
        }
    raw = _read_raw()
    current = raw.get("drafts") if isinstance(raw.get("drafts"), list) else []
    drafts = [
        row for row in current if isinstance(row, dict) and row.get("id") != draft["id"]
    ]
    drafts.insert(0, draft)
    drafts = drafts[:_MAX_DRAFTS]
    raw["schema_version"] = max(2, int(raw.get("schema_version") or 1))
    raw["updated_at"] = _now()
    raw["drafts"] = drafts
    if not isinstance(raw.get("sessions"), list):
        raw["sessions"] = []
    _write_raw(raw)
    return {
        "ok": True,
        "draft": draft,
        "storage": "metadata_only",
        "storage_detail": "local_project_folder_indexed_by_registry",
        "persisted": True,
    }
