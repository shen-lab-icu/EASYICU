"""Tests for EasyICU pi-coding-agent skill files (PM2).

Verifies each skill under ``src/easyicu/pi_engine/skills/`` against:
- pi-coding-agent 1.6.0 frontmatter & skill validation rules
  (``dist/utils/frontmatter.js:4-25``, ``dist/core/skills.js:9-11,61-89,208-266``)
- Real pi-coding-agent 1.6.0 ``loadSkillsFromDir`` / ``formatSkillsForPrompt`` via Node
  when the pinned node_modules package is present
- Size budget (about one screen) and bilingual English + Chinese terminology
- Alignment with ``easyicu.pi_engine.contracts.ResultsDocument``
- Absence of patient/stay identifiers and benchmark/evaluation phrases
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "skills"
CARRYOVER_PATH = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "DESIGN_CARRYOVER.md"
CARRY_COMMENT_RE = re.compile(r"<!--\s*carry:\s*([^\s>]+)\s*-->")
SUBSECTION_HOME_RE = re.compile(r"^###\s+.*`(?P<home>[^`]+)`")
PI_SKILLS_JS = (
    Path.home()
    / "easyicu_dev9"
    / "m1"
    / "code_b1a43dbee"
    / "src"
    / "easyicu"
    / "webserver"
    / "pi_copilot"
    / "node_app"
    / "node_modules"
    / "@earendil-works"
    / "pi-coding-agent"
    / "dist"
    / "core"
    / "skills.js"
)

EXPECTED_SKILLS = (
    "easyicu-data",
    "easyicu-definitions",
    "easyicu-study-design",
    "easyicu-deliverables",
    "easyicu-disclosure",
)

# Mirrors @earendil-works/pi-coding-agent 1.6.0 dist/core/skills.js:9-11,66
MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
NAME_PATTERN = re.compile(r"^[a-z0-9-]+$")

# Size budget: per-file and total markdown lines across all skill files
MIN_LINES = 15
MAX_LINES = 60
MAX_BYTES = 8192
TOTAL_MAX_LINES = 600

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")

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


def test_expected_skill_files_exist() -> None:
    found = [p.stem for p in _skill_paths()]
    assert found == sorted(EXPECTED_SKILLS)


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_skill_frontmatter_and_pi_format(skill_name: str) -> None:
    path = SKILLS_DIR / f"{skill_name}.md"
    raw = path.read_text(encoding="utf-8")
    frontmatter, body = parse_pi_frontmatter(raw)

    name = frontmatter.get("name")
    assert isinstance(name, str) and name == skill_name
    assert len(name) <= MAX_NAME_LENGTH
    assert NAME_PATTERN.fullmatch(name)
    assert not name.startswith("-") and not name.endswith("-")
    assert "--" not in name

    description = frontmatter.get("description")
    assert isinstance(description, str) and description.strip() != ""
    assert len(description) <= MAX_DESCRIPTION_LENGTH

    assert frontmatter.get("disable-model-invocation") is not True
    assert body, "Skill body must not be empty"


def test_skill_names_unique() -> None:
    names = [parse_pi_frontmatter(p.read_text(encoding="utf-8"))[0]["name"] for p in _skill_paths()]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_skill_size_budget_and_bilingual_terms(skill_name: str) -> None:
    path = SKILLS_DIR / f"{skill_name}.md"
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    assert MIN_LINES <= len(lines) <= MAX_LINES, (
        f"{path.name} has {len(lines)} lines (expected {MIN_LINES}..{MAX_LINES})"
    )
    byte_len = len(raw.encode("utf-8"))
    assert byte_len <= MAX_BYTES, f"{path.name} is {byte_len} bytes (max {MAX_BYTES})"
    assert CJK_PATTERN.search(raw), f"{path.name} should include Chinese terms users write"


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_skill_has_no_identifiers_or_benchmark_phrases(skill_name: str) -> None:
    path = SKILLS_DIR / f"{skill_name}.md"
    raw = path.read_text(encoding="utf-8")

    assert LONG_INTEGER_PATTERN.search(raw) is None, f"{path.name} contains a 5+ digit number"
    assert ID_VALUE_PATTERN.search(raw) is None, f"{path.name} contains an identifier literal"
    for pattern in FORBIDDEN_BENCHMARK_PATTERNS:
        assert pattern.search(raw) is None, (
            f"{path.name} contains forbidden benchmark phrase matching {pattern.pattern!r}"
        )


def test_skill_domain_requirements_and_contracts_alignment() -> None:
    texts = {
        name: (SKILLS_DIR / f"{name}.md").read_text(encoding="utf-8")
        for name in EXPECTED_SKILLS
    }

    # 1. easyicu-data
    data_txt = texts["easyicu-data"]
    for token in ("pe_data_", "pe_concepts_", "<ws>/tables/", "aggregates"):
        assert token in data_txt.lower() or token in data_txt

    # 2. easyicu-definitions
    def_txt = texts["easyicu-definitions"]
    for token in ("registered", "variant", "deviation", "missing_components"):
        assert token in def_txt.lower()

    # 3. easyicu-study-design
    design_txt = texts["easyicu-study-design"].lower()
    for token in (
        "time zero",
        "immortal-time",
        "prevalent-exposure",
        "landmark",
        "confounding",
        "competing risks",
        "missing data",
        "first stay",
        "all stays",
        "proportional hazards",
    ):
        assert token in design_txt, f"easyicu-study-design missing {token!r}"

    # 4. easyicu-deliverables
    deliv_txt = texts["easyicu-deliverables"]
    for field_name in ResultsDocument.model_fields:
        assert field_name in deliv_txt, f"easyicu-deliverables missing ResultsDocument field {field_name!r}"
    for token in ("contracts.py", "references.bib", "result_tables.json"):
        assert token in deliv_txt
    idx_val = deliv_txt.index("pe_validators_")
    idx_ms = deliv_txt.index("pe_results_write_manuscript")
    idx_exp = deliv_txt.index("pe_export_package")
    assert idx_val < idx_ms < idx_exp, "Finish sequence must be validators -> write_manuscript -> export_package"

    # 5. easyicu-disclosure
    disc_txt = texts["easyicu-disclosure"].lower()
    for token in (
        "cohort flow",
        "definitions",
        "units",
        "exclusions",
        "missingness",
        "uncertainty",
        "limitations",
        "unsupported",
        "unsupported_reason",
    ):
        assert token in disc_txt, f"easyicu-disclosure missing {token!r}"


@pytest.mark.skipif(
    not PI_SKILLS_JS.exists() or shutil.which("node") is None,
    reason="pi-coding-agent 1.6.0 node_modules or node binary not present",
)
def test_pi_coding_agent_1_6_0_loader_accepts_all_skills() -> None:
    node_script = (
        "const { loadSkillsFromDir, formatSkillsForPrompt } = await import(process.argv[1]);"
        "const res = loadSkillsFromDir({ dir: process.argv[2], source: 'path' });"
        "const xml = formatSkillsForPrompt(res.skills);"
        "console.log(JSON.stringify({ skills: res.skills, diagnostics: res.diagnostics, xml }));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, PI_SKILLS_JS.as_uri(), str(SKILLS_DIR)],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["diagnostics"] == [], f"Unexpected pi skill diagnostics: {payload['diagnostics']}"

    loaded_names = sorted(skill["name"] for skill in payload["skills"])
    assert loaded_names == sorted(EXPECTED_SKILLS)
    for skill in payload["skills"]:
        assert skill["description"].strip()
        assert skill["disableModelInvocation"] is False
        assert f"<name>{skill['name']}</name>" in payload["xml"]


PI_ENGINE_DIR = Path(__file__).resolve().parents[2] / "src/easyicu/pi_engine"
RUNNER = Path(__file__).resolve().parents[2] / "tools/pi_engine/pi_runner.mjs"
PROMPT_ONLY_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_])ho30(?![A-Za-z0-9_])", re.IGNORECASE),  # word-bounded, no path-like escape
    re.compile(r"\b(?:de|e)\d+(?:_\w+)?\b", re.IGNORECASE),  # question ids
    re.compile(r"sepsis|mimic|eicu|hirid|aumc|sicdb", re.IGNORECASE),  # item wording / expected definitions
)


def _nudge_text(const: str = "NUDGE") -> str:
    source = RUNNER.read_text(encoding="utf-8")
    match = re.search(rf"const {const} = (.*?);\n", source, re.S)
    assert match, f"pi_runner.mjs must define a {const} continuation message"
    return match.group(1)


@pytest.mark.parametrize("name", ["system_prompt", "nudge", "incomplete_nudge"])
def test_research_prompt_and_nudge_stay_generic(name: str) -> None:
    text = (PI_ENGINE_DIR / "system_prompt.md").read_text(encoding="utf-8") if name == "system_prompt" else (
        _nudge_text("INCOMPLETE_NUDGE" if name == "incomplete_nudge" else "NUDGE"))
    if name == "system_prompt":
        assert len(text.splitlines()) <= 80
        assert "pe_export_package" in text and "feedback, not a stop" in text
    assert LONG_INTEGER_PATTERN.search(text) is None
    for pattern in (*FORBIDDEN_BENCHMARK_PATTERNS, *PROMPT_ONLY_PATTERNS):
        assert pattern.search(text) is None, f"{name} contains benchmark wording matching {pattern.pattern!r}"


def _parse_carryover_skill_rows() -> list[str]:
    """Return every ``source file:line`` whose new home is ``skill .md`` in DESIGN_CARRYOVER.md."""
    text = CARRYOVER_PATH.read_text(encoding="utf-8")
    marker = "## Legacy pipeline design carry-over inventory (PE8)"
    assert marker in text, "PE8 inventory section heading missing from DESIGN_CARRYOVER.md"
    _, pe8_part = text.split(marker, 1)

    current_home: str | None = None
    refs: list[str] = []
    for raw_line in pe8_part.splitlines():
        line = raw_line.strip()
        if line.startswith("### "):
            m = SUBSECTION_HOME_RE.match(line)
            current_home = m.group("home") if m else None
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 5:
            continue
        if cells[0] == "source file:line" or all(set(c) <= {"-"} for c in cells):
            continue
        home = cells[2].strip("`")
        if current_home == "skill .md" or home == "skill .md":
            assert current_home == "skill .md" and home == "skill .md", (
                f"Mismatched skill .md section/home for row {cells[0]}"
            )
            refs.append(cells[0].strip("`"))
    assert refs, "Expected non-empty skill .md rows in DESIGN_CARRYOVER.md"
    return refs


def _collect_skill_carry_refs() -> list[tuple[str, str]]:
    """Return ``(skill_filename, carry_ref)`` for every ``<!-- carry: ... -->`` comment."""
    found: list[tuple[str, str]] = []
    for path in _skill_paths():
        raw = path.read_text(encoding="utf-8")
        for match in CARRY_COMMENT_RE.finditer(raw):
            found.append((path.name, match.group(1)))
    return found


def test_total_skill_lines_within_budget() -> None:
    total = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in _skill_paths())
    assert total <= TOTAL_MAX_LINES, f"Total skill lines {total} exceeds budget {TOTAL_MAX_LINES}"


def test_every_carryover_skill_row_present_in_exactly_one_skill() -> None:
    expected_refs = _parse_carryover_skill_rows()
    by_ref: dict[str, list[str]] = {}
    for skill_file, ref in _collect_skill_carry_refs():
        by_ref.setdefault(ref, []).append(skill_file)

    missing = [ref for ref in expected_refs if ref not in by_ref]
    duplicated = {ref: files for ref, files in by_ref.items() if ref in expected_refs and len(files) != 1}
    assert not missing, f"DESIGN_CARRYOVER skill .md rows missing carry comment: {missing}"
    assert not duplicated, f"DESIGN_CARRYOVER skill .md rows appear in multiple places: {duplicated}"


def test_no_carry_comment_points_to_unknown_row() -> None:
    expected_set = set(_parse_carryover_skill_rows())
    unknown = [(skill_file, ref) for skill_file, ref in _collect_skill_carry_refs() if ref not in expected_set]
    assert not unknown, f"carry: comments point to non-existent or non-skill rows: {unknown}"


def test_disabling_all_skills_stages_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "pi_engine"))
    import launch_pi

    staged_dir = tmp_path / "skills"
    shutil.copytree(SKILLS_DIR, staged_dir)

    all_enabled = launch_pi.filter_staged_skills(staged_dir, EngineConfig(engine="pi", disabled_skills=()))
    assert sorted(p.stem for p in all_enabled) == sorted(EXPECTED_SKILLS)

    one_disabled = launch_pi.filter_staged_skills(
        staged_dir,
        EngineConfig(engine="pi", disabled_skills=(EXPECTED_SKILLS[0],)),
    )
    assert sorted(p.stem for p in one_disabled) == sorted(EXPECTED_SKILLS[1:])

    none_staged = launch_pi.filter_staged_skills(
        staged_dir,
        EngineConfig(engine="pi", disabled_skills=EXPECTED_SKILLS),
    )
    assert none_staged == [], f"Expected no staged skills when all are disabled, got: {none_staged}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required")
@pytest.mark.parametrize(("text", "exported", "incomplete"), [
    ('{"status":"ok","data":{"analysis_status":"completed"}}', True, False),
    ('{"status":"ok","data":{"analysis_status":"not_completed"}}', False, True),
    ('{"status":"error","data":{}}', False, False),
])
def test_an_incomplete_export_does_not_end_the_run(text: str, exported: bool, incomplete: bool) -> None:
    source = RUNNER.read_text(encoding="utf-8")
    block = re.search(r'(    if \(e\.name === "pe_export_package".*?\n    \})\n', source, re.S)
    assert block, "pi_runner.mjs must classify the export result"
    assert "input = incomplete ? INCOMPLETE_NUDGE : NUDGE;" in source
    script = ("let exported = false; let incomplete = false; const e = {name: 'pe_export_package'};"
              f"const text = {json.dumps(text)};" + block.group(1) + "\nconsole.log(JSON.stringify({exported, incomplete}));")
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30)
    assert json.loads(out.stdout) == {"exported": exported, "incomplete": incomplete}
