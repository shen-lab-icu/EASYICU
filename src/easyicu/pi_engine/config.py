"""EngineConfig persistence and skill loading for pi_engine."""
from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
import yaml
from .contracts import EngineConfig
from .workspace import EngineWorkspace, atomic_write

_SKILLS_DIR = Path(__file__).with_name("skills")

def validate_privacy(config: EngineConfig) -> None:
    if config.engine == "pi" and (config.min_cell < 10 or config.round_to != 10):
        raise ValueError("PI engine privacy requires rounding to ten and suppression below ten.")

def load_config(path: Path) -> EngineConfig | None:
    if not path.is_file():
        return None
    config = EngineConfig.model_validate_json(path.read_bytes())
    validate_privacy(config)
    return config

def save_config(path: Path, config: EngineConfig) -> None:
    validate_privacy(config)
    atomic_write(path, config.model_dump_json(indent=2) + "\n")

def study_config(workspace: EngineWorkspace, environ: Mapping[str, str]) -> EngineConfig:
    return load_config(workspace.settings_file) or EngineConfig(engine="pi" if environ.get("EASYICU_ENGINE") == "pi" else "legacy")

def session_config(workspace: EngineWorkspace, session_id: str) -> EngineConfig:
    return load_config(workspace.session_settings(session_id)) or EngineConfig()

def _installed_skills():
    for path in sorted(_SKILLS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta = yaml.safe_load(text[4:].partition("\n---\n")[0]) if text.startswith("---\n") else None
        yield (meta["name"] if isinstance(meta, dict) and isinstance(meta.get("name"), str) and meta["name"] else path.stem, path, text)

def available_skills() -> list[str]:
    return [name for name, _, _ in _installed_skills()]

def load_skills(config: EngineConfig) -> list[str]:
    disabled = set(config.disabled_skills)
    return [text for name, path, text in _installed_skills() if not {name, path.stem, path.name} & disabled]
