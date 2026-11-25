"""Static validation for the PE8 design carry-over inventory in DESIGN_CARRYOVER.md."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CARRYOVER_PATH = REPO_ROOT / "src/easyicu/pi_engine/DESIGN_CARRYOVER.md"

VALID_NEW_HOMES = frozenset(
    {
        "skill .md",
        "agent .md",
        "tool",
        "validator",
        "extension hook",
        "drop",
    }
)
VALID_FLAGS = frozenset({"", "—", "-", "rewrite typed"})
ALLOWED_PREFIXES = (
    "src/easyicu/research_agent/",
    "src/easyicu/webserver/pi_copilot/",
)
FILE_LINE_RE = re.compile(r"^`?(?P<path>[^`:]+):(?P<line>[1-9]\d*)`?$")
SUBSECTION_HOME_RE = re.compile(r"^###\s+.*`(?P<home>[^`]+)`")


def _parse_pe8_rows() -> tuple[list[str], list[tuple[str | None, list[str]]]]:
    text = CARRYOVER_PATH.read_text(encoding="utf-8")
    marker = "## Legacy pipeline design carry-over inventory (PE8)"
    assert marker in text, "PE8 inventory section heading missing from DESIGN_CARRYOVER.md"

    lead_part, pe8_part = text.split(marker, 1)
    lead_lines = [line for line in lead_part.splitlines() if line.strip().startswith("|")]

    current_home: str | None = None
    rows: list[tuple[str | None, list[str]]] = []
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
            raise AssertionError(f"Expected 5 table columns, got {len(cells)}: {line}")
        if cells[0] == "source file:line" or all(set(c) <= {"-"} for c in cells):
            continue
        rows.append((current_home, cells))
    return lead_lines, rows


def test_lead_rows_preserved_unchanged() -> None:
    lead_lines, _ = _parse_pe8_rows()
    # Header + separator + lead's 4 original rows
    assert len(lead_lines) == 6
    joined = "\n".join(lead_lines)
    assert "Known defect" in joined
    assert "Phrase-keyed grammar overfit Dev9" in joined
    assert "Every new gate surfaced the next stop" in joined
    assert "Privacy" in joined


def test_pe8_row_count_and_unique_references() -> None:
    _, rows = _parse_pe8_rows()
    assert 80 <= len(rows) <= 200, f"Expected 80-200 rows, got {len(rows)}"

    seen: set[str] = set()
    for _section_home, cells in rows:
        ref = cells[0].strip("`")
        assert ref not in seen, f"Duplicate source file:line reference: {ref}"
        seen.add(ref)


def test_every_row_has_existing_file_and_valid_line() -> None:
    _, rows = _parse_pe8_rows()
    line_count_cache: dict[Path, int] = {}

    for _section_home, cells in rows:
        ref = cells[0]
        m = FILE_LINE_RE.match(ref)
        assert m is not None, f"Invalid file:line format: {ref}"
        rel_path = m.group("path")
        line_no = int(m.group("line"))

        assert rel_path.startswith(ALLOWED_PREFIXES), (
            f"Source path outside legacy research_agent/pi_copilot scope: {rel_path}"
        )
        full_path = REPO_ROOT / rel_path
        assert full_path.is_file(), f"Referenced file does not exist: {rel_path}"

        if full_path not in line_count_cache:
            with full_path.open("r", encoding="utf-8", errors="replace") as fh:
                line_count_cache[full_path] = sum(1 for _ in fh)
        max_line = line_count_cache[full_path]
        assert 1 <= line_no <= max_line, (
            f"Line {line_no} out of range (1..{max_line}) for {rel_path}"
        )


def test_every_row_has_valid_new_home_grouping_reason_and_flag() -> None:
    _, rows = _parse_pe8_rows()
    homes_seen: set[str] = set()
    rewrite_typed_paths: set[str] = set()

    for section_home, cells in rows:
        ref, rule, raw_home, reason, flag = cells
        home = raw_home.strip("`")

        assert rule and not rule.startswith("`"), f"Empty or malformed rule at {ref}"
        assert home in VALID_NEW_HOMES, f"Invalid new home '{home}' at {ref}"
        assert section_home == home, (
            f"Row at {ref} has new home '{home}' under section '{section_home}'"
        )
        homes_seen.add(home)

        if home == "drop":
            assert "pi plumbing replaces it" in reason, (
                f"Drop row at {ref} missing 'pi plumbing replaces it' reason"
            )
        else:
            assert reason in ("", "—", "-"), (
                f"Non-drop row at {ref} should not have a drop reason: {reason}"
            )

        assert flag in VALID_FLAGS, f"Invalid flag '{flag}' at {ref}"
        if flag == "rewrite typed":
            rewrite_typed_paths.add(ref.strip("`").rsplit(":", 1)[0])

    assert homes_seen == VALID_NEW_HOMES, (
        f"Expected all target homes covered; missing: {VALID_NEW_HOMES - homes_seen}"
    )
    # Key RC3m->RC3r fix-ledger overfit modules must be flagged `rewrite typed`.
    expected_flagged = {
        "src/easyicu/research_agent/planning/question_requirements.py",
        "src/easyicu/research_agent/contracts/product_files.py",
        "src/easyicu/research_agent/audits/manuscript_claims.py",
        "src/easyicu/research_agent/reporting/robustness_consistency.py",
        "src/easyicu/research_agent/planning/primary_result_contract.py",
    }
    missing_flags = expected_flagged - rewrite_typed_paths
    assert not missing_flags, f"Missing 'rewrite typed' flag for: {sorted(missing_flags)}"
