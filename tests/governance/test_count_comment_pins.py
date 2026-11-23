"""The count-comment exceptions must cover only their pinned occurrences."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[2] / "tools/check_unrounded_count_comments.py"
SEALED = "src/sealed.py"
COMMENT = "# 517 stays"
OTHER = "# 639 patients"


def fingerprint(comment):
    return hashlib.sha256(" ".join(comment.split()).encode()).hexdigest()


def scan(tmp_path, mode, lines, pins):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / CHECKER.name).write_text(CHECKER.read_text())
    (tools / "unrounded_count_comments_allowlist.json").write_text(json.dumps({
        SEALED: {"reason": "sealed", "strict": pins, "broad": pins},
    }))
    source = tmp_path / SEALED
    source.parent.mkdir()
    source.write_text("\n".join(lines) + "\n")
    subprocess.run(["git", "add", SEALED], cwd=tmp_path, check=True)
    return subprocess.run(
        [sys.executable, str(tools / CHECKER.name), mode], cwd=tmp_path,
        text=True, capture_output=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


@pytest.mark.parametrize("mode", ["--strict", "--broad"])
def test_new_comment_in_sealed_file_blocks(tmp_path, mode):
    result = scan(tmp_path, mode, [COMMENT, OTHER], [fingerprint(COMMENT)])
    assert result.returncode == 1
    assert "517" not in result.stdout and "639" not in result.stdout


@pytest.mark.parametrize("mode", ["--strict", "--broad"])
def test_pinned_comment_passes(tmp_path, mode):
    result = scan(tmp_path, mode, [COMMENT], [fingerprint(COMMENT)])
    assert result.returncode == 0
    assert "pinned_lines=suppressed" in result.stdout


@pytest.mark.parametrize("mode", ["--strict", "--broad"])
def test_stale_pin_is_reported_without_blocking(tmp_path, mode):
    result = scan(tmp_path, mode, [], [fingerprint(COMMENT)])
    assert result.returncode == 0
    assert "stale_pins=suppressed" in result.stdout
    assert f"stale=suppressed\t{SEALED}" in result.stdout
    assert "517" not in result.stdout


@pytest.mark.parametrize("mode", ["--strict", "--broad"])
def test_duplicate_comment_cannot_reuse_pin(tmp_path, mode):
    result = scan(tmp_path, mode, [COMMENT, COMMENT], [fingerprint(COMMENT)])
    assert result.returncode == 1


@pytest.mark.parametrize("mode", ["--strict", "--broad"])
def test_blocking_lines_distinguishes_zero_from_small_counts(tmp_path, mode):
    clean = scan(tmp_path / "clean", mode, [], [])
    assert clean.returncode == 0
    assert "blocking_lines=0\n" in clean.stdout

    blocked = scan(tmp_path / "blocked", mode, [OTHER], [])
    assert blocked.returncode == 1
    assert "blocking_lines=suppressed\n" in blocked.stdout
