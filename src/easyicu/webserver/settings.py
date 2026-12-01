"""Local settings store for the native web server.

The native server has no browser-session state, so settings persist to a local
JSON file under the user's home directory. **Local-first**: nothing leaves the
machine.

Invariant: ``ai_enabled`` (the external-LLM opt-in gate) defaults to
**False**. Any code path about to make an external LLM call must check it.
Connecting a model records the same consent as ``copilot_enabled``; the two
are one opt-in (``_ONE_OPT_IN``), so the conversation and its research runs
are allowed or refused together, and turning ``ai_enabled`` off revokes both.

Invariant: **every key in ``DEFAULTS`` has a consumer outside this module.**
A setting the API accepts, coerces and persists but nothing ever reads is an
API that lies to its client — the write returns 200 and changes nothing. When
a feature is retired, its key moves to ``RETIRED_KEYS`` so a stale client is
told so, instead of getting a silent no-op. ``test_webserver_settings_contract``
holds both halves of that line.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterator, List

import easyicu
from easyicu.runtime.memory_manager import positive_memory_budget_mb, resolve_extraction_memory_budget
from easyicu.webserver import state_paths, storage_locations
from easyicu.webserver.host_security import local_access_policy
from easyicu.webserver.input_validation import parse_bool
from easyicu.webserver.hosted import is_hosted

_CONFIG_DIR = state_paths.state_root()
_CONFIG_PATH = _CONFIG_DIR / "webserver_settings.json"
_LOCK = threading.RLock()

# Known persisted keys, including the administrator-owned support contact.
# Each one has a reader outside this module — see the invariant above.
DEFAULTS: Dict[str, Any] = {
    "support_contact": "",  # administrator-owned, read-only in the browser
    "ai_enabled": False,  # external-LLM opt-in gate — OFF by default
    "copilot_enabled": False,  # recorded when a model is connected; same opt-in as ai_enabled
    "first_run_completed": False,
    "inference_location": "online",
    "discover_legacy_exports": False,
    "language": "en",  # "en" | "zh"
    "data_mode": "demo",  # "demo" | "real"
    "export_dir": None,
    "extraction_memory_budget_mb": None,
    "extraction_memory_budget_confirmed_mb": None,
    "data_dir": None,
    "project_dir": None,
    "data_dir_confirmed": False,
    "data_dir_history": [],
    "science_skills_enabled": True,
    "nature_figure_skill_enabled": True,
    "nature_writing_skill_enabled": True,
    "connector_pubmed_enabled": True,
    "connector_zotero_enabled": False,
    "mcp_tools_enabled": False,
    "tool_audit_enabled": True,
    "density": "comfortable",
    "reduce_motion": False,
    "codex_executable_path": None,
}

#: Keys this store used to accept. None of them ever had a reader: the API
#: coerced and persisted them, the Settings screen drew them as inert placards,
#: and no product code looked at the stored value. They are named here so a
#: stale client gets a 400 that says the setting is gone, rather than a 200
#: that pretends the write landed. Re-adding one is allowed — in the same
#: change that adds its consumer.
RETIRED_KEYS: Dict[str, str] = {
    "prompt_contracts_enabled": "host prompts and evidence rules are versioned by their owners",
    "remote_compute_enabled": "no remote compute adapter is installed; execution remains local",
    "evidence_gate": "evidence enforcement is decided per agent run, not globally",
    "demo_patients": "demo screens use bounded seeded fixtures with a fixed size",
    "demo_duration": "demo time windows are illustrative and not configurable",
    "working_dir": "project roots are chosen per workflow, not globally",
    "module_folder_mode": "export layout is owned by the source registry",
    "telemetry_enabled": "this build has no telemetry collector to enable",
    "cache_cohort_frames": "cache policy is owned by each job/export",
    "agent_model_mode": "the provider is chosen per run in Agent Projects",
    "token_budget": "the provider adapter enforces its own bounded output contract",
    "auto_repair": "repair policy is recorded per run, not toggled globally",
}


def _optional_path(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_memory_budget(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return positive_memory_budget_mb(value)


def _support_contact(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(char for char in value if unicodedata.category(char) != "Cc")[:200]


_CHOICES = {
    "language": {"en", "zh"},
    "data_mode": {"demo", "real"},
    "inference_location": {"online", "local"},
    "density": {"comfortable", "compact"},
}


def _choice(key: str):
    allowed = _CHOICES[key]

    def _coerce(value: Any) -> str:
        text = str(value).strip()
        if text not in allowed:
            raise ValueError(f"unsupported {key}: {text}")
        return text

    return _coerce


_COERCE = {
    "support_contact": _support_contact,
    "ai_enabled": parse_bool,
    "copilot_enabled": parse_bool,
    "first_run_completed": parse_bool,
    "inference_location": _choice("inference_location"),
    "discover_legacy_exports": parse_bool,
    "language": _choice("language"),
    "data_mode": _choice("data_mode"),
    "export_dir": _optional_path,
    "extraction_memory_budget_mb": _optional_memory_budget,
    "extraction_memory_budget_confirmed_mb": _optional_memory_budget,
    "data_dir": _optional_path,
    "project_dir": _optional_path,
    "data_dir_confirmed": parse_bool,
    "science_skills_enabled": parse_bool,
    "nature_figure_skill_enabled": parse_bool,
    "nature_writing_skill_enabled": parse_bool,
    "connector_pubmed_enabled": parse_bool,
    "connector_zotero_enabled": parse_bool,
    "mcp_tools_enabled": parse_bool,
    "tool_audit_enabled": parse_bool,
    "density": _choice("density"),
    "reduce_motion": parse_bool,
}


class SettingsValidationError(ValueError):
    """Raised when a settings patch cannot be applied as written.

    A rejected write must fail loudly. The previous store skipped bad keys and
    still answered 200, so a client could not tell a stored value from a
    dropped one — and the Settings screen cheerfully reported "saved" for a
    key the backend had thrown away.
    """

    def __init__(self, rejected: List[Dict[str, str]]) -> None:
        self.rejected = rejected
        reasons = "; ".join(f"{item['key']}: {item['reason']}" for item in rejected)
        super().__init__(reasons or "settings_patch_rejected")

    @property
    def detail(self) -> Dict[str, Any]:
        return {
            "error": "settings_patch_rejected",
            "reason": str(self),
            "rejected": self.rejected,
        }


def extraction_memory_budget(settings: Dict[str, Any]):
    budget = resolve_extraction_memory_budget(
        settings.get("extraction_memory_budget_mb"), source="user_setting",
    )
    if (
        budget.budget_mb > budget.effective_memory.effective_total_mb
        and settings.get("extraction_memory_budget_confirmed_mb") != budget.budget_mb
    ):
        raise SettingsValidationError([{
            "key": "extraction_memory_budget_mb",
            "code": "memory_budget_confirmation_required",
            "reason": "Confirm the extraction budget above the detected memory limit.",
        }])
    return budget


def _validate_patch(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce every key or raise, so a 200 always means the write landed."""
    accepted: Dict[str, Any] = {}
    rejected: List[Dict[str, str]] = []
    for key, value in patch.items():
        if key in RETIRED_KEYS:
            rejected.append(
                {
                    "key": key,
                    "code": "retired_setting",
                    "reason": f"'{key}' is no longer a setting: {RETIRED_KEYS[key]}",
                }
            )
            continue
        if key not in DEFAULTS:
            rejected.append(
                {
                    "key": key,
                    "code": "unknown_setting",
                    "reason": f"'{key}' is not a known setting",
                }
            )
            continue
        coerce = _COERCE.get(key)
        if coerce is None:
            accepted[key] = value
            continue
        try:
            accepted[key] = coerce(value)
        except (TypeError, ValueError) as exc:
            rejected.append(
                {
                    "key": key,
                    "code": "invalid_value",
                    "reason": f"'{key}' rejected: {exc}",
                }
            )
    if rejected:
        raise SettingsValidationError(rejected)
    return accepted


_LOCK_TIMEOUT_SECONDS = 5.0
_LOCK_POLL_SECONDS = 0.02


@contextlib.contextmanager
def _file_lock(config_path: Path | None = None) -> Iterator[None]:
    """Serialise read-modify-write across processes, not just threads.

    ``_LOCK`` is a ``threading.RLock``, so it orders writers inside one uvicorn
    but not between two of them. ``easyicu-webapp --background`` plus a
    foreground server is enough to have both read the same file, apply
    different patches and have the second write erase the first.

    An ``O_CREAT | O_EXCL`` sidecar is the portable primitive here: it works on
    the macfuse mounts this project runs on, where ``flock`` is unreliable. On
    timeout the lock is taken anyway rather than failing the request — a stale
    lockfile from a killed process must not make Settings permanently
    unwritable, and the loser of that race is a lost preference, not data.
    """
    config_path = config_path or _CONFIG_PATH
    lock_path = config_path.with_name(config_path.name + ".lock")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    handle = None
    while True:
        try:
            handle = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                break
            time.sleep(_LOCK_POLL_SECONDS)
        except OSError as exc:  # read-only home, exotic filesystem
            if exc.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
                break
            raise
    try:
        yield
    finally:
        if handle is not None:
            os.close(handle)
            with contextlib.suppress(OSError):
                lock_path.unlink()


def _read_raw(config_path: Path | None = None) -> Dict[str, Any]:
    try:
        text = (config_path or _CONFIG_PATH).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            payload, _end = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def _write_settings(payload: Dict[str, Any], config_path: Path | None = None) -> None:
    config_path = config_path or _CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_name(config_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    key = "codex_executable_path"
    changed = payload[key] != _read_raw(config_path).get(key)
    tmp.replace(config_path)
    if changed and (mod := sys.modules.get("easyicu.webserver.codex_account_sessions")):
        mod.shutdown_all()


def _defaults() -> Dict[str, Any]:
    defaults = dict(DEFAULTS)
    defaults.update(storage_locations.defaults())
    if is_hosted():
        defaults.update(language="zh", data_mode="real")
    return defaults


def _merged_from_disk(config_path: Path | None = None) -> Dict[str, Any]:
    """Defaults overlaid with whatever survives coercion on disk.

    The read path stays tolerant on purpose: a file written by an older build
    carries retired keys, and refusing to start over them would strand the
    user. Unreadable and retired values are dropped; the write path is where
    a bad value is reported.
    """
    merged = _defaults()
    for key, value in _read_raw(config_path).items():
        if key not in DEFAULTS:
            continue
        coerce = _COERCE.get(key)
        if coerce is not None:
            try:
                value = coerce(value)
            except (TypeError, ValueError):
                continue
        if key in storage_locations.PATH_KEYS and value is None:
            continue
        if key == "data_dir_history" and not isinstance(value, list):
            continue
        merged[key] = value
    return merged


# The external-model opt-in is one consent with two names: ``ai_enabled`` (the
# Settings switch) and ``copilot_enabled`` (recorded when the researcher
# connects a model).  From 2026-10-23 a connection granted only the
# conversation, so a research run could be refused after the researcher had
# connected the model; with no declaration step (2026-10-27) the split has no
# purpose.  Either name read as granted grants both; a write sets both.
_ONE_OPT_IN = ("ai_enabled", "copilot_enabled")


def _one_opt_in(settings: Dict[str, Any]) -> Dict[str, Any]:
    granted = any(bool(settings.get(key)) for key in _ONE_OPT_IN)
    settings.update(dict.fromkeys(_ONE_OPT_IN, granted))
    return settings


def load_settings() -> Dict[str, Any]:
    """Return defaults merged with whatever is persisted on disk."""
    with _LOCK:
        return _one_opt_in(_merged_from_disk())


def update_settings(patch: Dict[str, Any], *, config_path: Path | None = None) -> Dict[str, Any]:
    """Merge-update known keys, persist, and return the full settings.

    Raises ``SettingsValidationError`` if any key in ``patch`` is unknown,
    retired, or fails coercion. Nothing is written in that case — a partial
    apply would leave the client's view and the file disagreeing.
    """
    accepted = _validate_patch(patch)
    if {"extraction_memory_budget_mb", "extraction_memory_budget_confirmed_mb"} & accepted.keys():
        if "extraction_memory_budget_mb" not in accepted:
            raise SettingsValidationError([{
                "key": "extraction_memory_budget_confirmed_mb",
                "code": "invalid_value",
                "reason": "Send the budget and its confirmation together.",
            }])
        requested = accepted.get("extraction_memory_budget_mb")
        resolved = extraction_memory_budget(accepted)
        accepted["extraction_memory_budget_confirmed_mb"] = (
            requested if resolved.budget_mb > resolved.effective_memory.effective_total_mb else None
        )
    # The administrator can target an inactive instance without changing this
    # process's EASYICU_HOME or the browser's settings store.
    with _LOCK, _file_lock(config_path):
        current = _one_opt_in(_merged_from_disk(config_path))
        accepted = storage_locations.prepare_settings_patch(accepted, current)
        current.update(accepted)
        written = [bool(accepted[key]) for key in _ONE_OPT_IN if key in accepted]
        if written:
            # A patch naming both with different values revokes.
            current.update(dict.fromkeys(_ONE_OPT_IN, all(written)))
        _write_settings(current, config_path)
        return current


def reset_settings() -> Dict[str, Any]:
    """Reset preferences while retaining the administrator's contact."""
    with _LOCK, _file_lock():
        previous = _merged_from_disk()
        current = _defaults()
        current["support_contact"] = previous["support_contact"]
        current["first_run_completed"] = previous["first_run_completed"]
        # Resetting preferences never loses coordinates of data already prepared.
        current["data_dir_history"] = list(dict.fromkeys([
            *(value for value in previous["data_dir_history"] if isinstance(value, str)), previous["data_dir"],
        ]))
        _write_settings(current)
        return current


def _easyicu_version() -> str:
    version = getattr(easyicu, "__version__", None)
    if version:
        return str(version)
    try:
        from importlib.metadata import version as _v

        return _v("easyicu")
    except Exception:
        return "unknown"


def about() -> Dict[str, Any]:
    """Read-only environment facts for the Settings → About panel.

    ``local_access`` is read from the live host policy rather than restated in
    the UI. The Settings screen used to print "local-only: enforced" as a
    literal string, so it would have shown a green tick even with the host
    policy widened — a privacy page grading its own homework.
    """
    result = {
        "version": _easyicu_version(),
        "python": "{}.{}.{}".format(*sys.version_info[:3]),
    }
    if not is_hosted():
        from easyicu.webserver.hosted import deployment_kind

        result.update(config_path=str(_CONFIG_PATH), local_access=local_access_policy(), deployment=deployment_kind())
    return result


def settings_response(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Build the browser view without exposing the hosted export directory."""
    result = {**settings, "about": about()}
    budget = resolve_extraction_memory_budget()
    result["extraction_memory_budget_default"] = {
        **budget.to_manifest_dict(),
        "limit_mb": budget.effective_memory.effective_total_mb,
    }
    if is_hosted():
        result.pop("export_dir", None)
        result.pop("codex_executable_path", None)
        for key in storage_locations.STORAGE_KEYS:
            result.pop(key, None)
    else:
        result["setup_export_default"] = str(state_paths.state_root() / "exports")
    return result
