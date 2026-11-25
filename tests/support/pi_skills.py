"""Shared test helpers for pi-engine skill contracts."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "skills"

EXPECTED_SKILLS = (
    "easyicu-data",
    "easyicu-definitions",
    "easyicu-study-design",
    "easyicu-deliverables",
    "easyicu-disclosure",
)

MAX_DESCRIPTION_LENGTH = 1024

# Size budget: per-file and total markdown lines across all skill files
MIN_LINES = 15
MAX_LINES = 60
MAX_BYTES = 8192
TOTAL_MAX_LINES = 600

# Disallowed identifier patterns (no 5+ digit numbers or explicit ID=value pairs)
LONG_INTEGER_PATTERN = re.compile(r"\b\d{5,}\b")
ID_VALUE_PATTERN = re.compile(
    r"\b(?:subject_id|hadm_id|stay_id|icustay_id|patientunitstayid|patientid|admissionid)\s*[:=]\s*['\"]?\d+",
    re.IGNORECASE,
)

# Disallowed benchmark / evaluation phrases
FORBIDDEN_BENCHMARK_PATTERNS = (
    re.compile(r"\bdev9\b", re.IGNORECASE),
    re.compile(r"\bs2432\b", re.IGNORECASE),
    re.compile(r"s2432_import_audit", re.IGNORECASE),
    re.compile(r"easyicu_datalayer", re.IGNORECASE),
    re.compile(r"sealed_ref", re.IGNORECASE),
    re.compile(r"build_ref", re.IGNORECASE),
    re.compile(r"\b51bf\b", re.IGNORECASE),
    re.compile(r"\bde1\b", re.IGNORECASE),
    re.compile(r"\be2_miiv\b", re.IGNORECASE),
    re.compile(r"\bc180\b", re.IGNORECASE),
    re.compile(r"\bpm2\b", re.IGNORECASE),
    re.compile(r"\bs273\b", re.IGNORECASE),
    re.compile(r"\bs2151\b", re.IGNORECASE),
    re.compile(r"\bs2138\b", re.IGNORECASE),
    re.compile(r"\bscorer\b", re.IGNORECASE),
    re.compile(r"\brubric\b", re.IGNORECASE),
    re.compile(r"\bbenchmark\b", re.IGNORECASE),
)


PROMPT_ONLY_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_])ho30(?![A-Za-z0-9_])", re.IGNORECASE),  # word-bounded, no path-like escape
    re.compile(r"\b(?:de|e)\d+(?:_\w+)?\b", re.IGNORECASE),  # question ids
    re.compile(r"sepsis|mimic|eicu|hirid|aumc|sicdb", re.IGNORECASE),  # item wording / expected definitions
)


def parse_pi_frontmatter(raw_content: str) -> tuple[dict, str]:
    """Mirror @earendil-works/pi-coding-agent dist/utils/frontmatter.js:4-25."""
    content = raw_content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    assert content.startswith("---\n"), "Skill must start with '---\\n' YAML frontmatter delimiter"
    end_idx = content.find("\n---", 3)
    assert end_idx != -1, "Skill frontmatter missing closing '\\n---' delimiter"
    yaml_str = content[4:end_idx]
    body = content[end_idx + 4 :].strip()
    parsed = yaml.safe_load(yaml_str)
    assert isinstance(parsed, dict), "Frontmatter must parse to a YAML mapping"
    return parsed, body


def _skill_paths() -> list[Path]:
    return sorted(p for p in SKILLS_DIR.glob("*.md") if not p.name.startswith("."))


PI_ENGINE_DIR = Path(__file__).resolve().parents[2] / "src/easyicu/pi_engine"
