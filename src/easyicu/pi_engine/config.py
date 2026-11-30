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
    return load_config(workspace.settings_file) or EngineConfig(engine="legacy" if environ.get("EASYICU_ENGINE") == "legacy" else "pi")

def session_config(workspace: EngineWorkspace, session_id: str) -> EngineConfig:
    return load_config(workspace.session_settings(session_id)) or EngineConfig()

def skill_files(skills_dir: Path | None = None, *, recursive: bool = True) -> list[Path]:
    root = _SKILLS_DIR if skills_dir is None else skills_dir
    if skills_dir is not None and (not root.is_dir() or root.is_symlink()):
        raise ValueError("invalid_skills_root")
    paths = root.rglob("*.md") if recursive else root.glob("*.md")
    return [path for path in sorted(paths) if path.is_file() and not path.is_symlink()]

def _installed_skills(skills_dir: Path | None = None):
    for path in skill_files(skills_dir, recursive=skills_dir is not None):
        text = path.read_text(encoding="utf-8")
        meta = yaml.safe_load(text[4:].partition("\n---\n")[0]) if text.startswith("---\n") else None
        yield (meta["name"] if isinstance(meta, dict) and isinstance(meta.get("name"), str) and meta["name"] else path.stem, path, text)

def available_skills(*, skills_dir: Path | None = None) -> list[str]:
    return [name for name, _, _ in _installed_skills(skills_dir)]

def load_skills(config: EngineConfig, *, skills_dir: Path | None = None) -> list[str]:
    disabled = set(config.disabled_skills)
    return [text for name, path, text in _installed_skills(skills_dir) if not {name, path.stem, path.name} & disabled]
