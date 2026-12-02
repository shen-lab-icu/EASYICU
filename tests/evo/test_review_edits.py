import json
import os
import shlex
import shutil
import subprocess
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path

import pytest

from tools.evo import edits


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "EVO test",
            "GIT_AUTHOR_EMAIL": "evo@example.invalid",
            "GIT_COMMITTER_NAME": "EVO test",
            "GIT_COMMITTER_EMAIL": "evo@example.invalid",
        },
    ).stdout.strip()


def patch(old, new, name="skills/s1.md"):
    diff = unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        f"a/{name}",
        f"b/{name}",
    )
    return f"diff --git a/{name} b/{name}\n" + "".join(diff)


@pytest.fixture
def repo(tmp_path):
    skills, rules, root = (tmp_path / folder for folder in ("skills", "rules", "root"))
    skills.mkdir()
    rules.mkdir()
    (skills / "s1.md").write_text("Line one.\nLine two.\n")
    data = {"steps": 4, "prior": 8, "text": "old"}
    (rules / "r1.json").write_text(
        json.dumps(
            {
                "rule_id": "r1",
                "validator": "v",
                "kind": "paraphrase_set",
                "data": data,
                "sha256_of_data": sha256(
                    json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    edits.init_root(skills, rules, root)
    return root, edits.GitApplier(["skills/s1.md", "rules/r1.json"])


def replace(root, source, target, name="skills/s1.md"):
    old = (root / name).read_text()
    assert source in old
    return patch(old, old.replace(source, target, 1), name)


def test_g1_nested_allowlisted_path(repo):
    root, _ = repo
    name = "skills/sub/s1.md"
    path = root / name
    path.parent.mkdir()
    path.write_text("before\n")
    git(root, "add", "--", name)
    git(root, "commit", "-m", "nested")
    with pytest.raises(edits.EditRefused, match="path"):
        edits.GitApplier([name]).apply(root, patch("before\n", "after\n", name), "edit")


def test_g2_symlinked_git(repo, tmp_path):
    root, applier = repo
    external = root.joinpath(".git").rename(tmp_path / "git-dir")
    (root / ".git").symlink_to(external)
    with pytest.raises(edits.EditRefused, match="git"):
        applier.apply(root, replace(root, "one", "won"), "edit")


def test_g3_symlinked_root_parent(repo, tmp_path):
    root, applier = repo
    link = tmp_path / "parent-link"
    link.symlink_to(root.parent)
    with pytest.raises(edits.IntegrityError, match="path"):
        applier.verify(link / root.name, applier.manifest(root))


def test_g4_symlinked_skills_folder(repo, tmp_path):
    root, applier = repo
    signed = applier.manifest(root)
    folder = root / "skills"
    external = folder.rename(tmp_path / "external")
    folder.symlink_to(external)
    with pytest.raises(edits.IntegrityError, match="path"):
        applier.verify(root, signed)


def test_g5_revert_symlinked_root(repo, tmp_path):
    root, applier = repo
    link = tmp_path / "root-link"
    link.symlink_to(root)
    with pytest.raises(edits.EditRefused, match="path"):
        applier.revert(link, git(root, "rev-parse", "HEAD").decode())


def test_g6_init_symlinked_dest(repo, tmp_path):
    root, _ = repo
    dest = tmp_path / "dest"
    dest.mkdir()
    link = tmp_path / "dest-link"
    link.symlink_to(dest)
    with pytest.raises(edits.EditRefused, match="path"):
        edits.init_root(root / "skills", None, link)


def test_g7_nul_text_patch(repo):
    root, applier = repo
    with pytest.raises(edits.EditRefused, match="patch"):
        applier.apply(root, replace(root, "one", "o\x00ne"), "edit")


def test_g8_unknown_rule_kind(repo):
    root, applier = repo
    name = "rules/r1.json"
    path = root / name
    rule = json.loads(path.read_text())
    rule["kind"] = "custom_kind"
    del rule["sha256_of_data"]
    path.write_text(json.dumps(rule, indent=2) + "\n")
    git(root, "commit", "-m", "setup", "--", name)
    with pytest.raises(edits.EditRefused, match="kind"):
        applier.apply(root, replace(root, '"old"', '"new"', name), "edit")


def test_g9_verify_unreadable(repo, monkeypatch):
    root, applier = repo
    signed = applier.manifest(root)

    def unreadable(self):
        raise PermissionError()

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    with pytest.raises(edits.IntegrityError, match="inventory unreadable"):
        applier.verify(root, signed)


@pytest.mark.parametrize(
    "token",
    [
        "65mmHg",
        "65 mmHg",
        "24h",
        "0.5 mL/kg/h",
        "2×",
        "1e-3",
        "≥2",
        "30mL/kg",
        "500mg",
        "99mg",
        "５０",
    ],
)
def test_clinical_token_new_and_existing(repo, token):
    root, applier = repo
    with pytest.raises(edits.EditRefused, match="literal"):
        applier.apply(root, replace(root, "one", token), "edit")
    path = root / "skills/s1.md"
    path.write_text(f"Line holds {token}.\nLine two.\n")
    git(root, "commit", "-m", "setup", "--", "skills/s1.md")
    applier.apply(root, replace(root, "Line holds", "Reference"), "edit")


def test_clinical_unit_spacing_normalized(repo):
    root, applier = repo
    (root / "skills/s1.md").write_text("Existing 65 mmHg.\n")
    git(root, "commit", "-m", "setup", "--", "skills/s1.md")
    applier.apply(root, replace(root, "65 mmHg", "65mmHg"), "edit")
    with pytest.raises(edits.EditRefused, match="literal"):
        applier.apply(root, replace(root, "65mmHg", "65mg"), "edit")


@pytest.mark.parametrize("token", ["_RX12", "cohort_HO30", "Smith et al"])
def test_study_id_and_citation_refused(repo, token):
    root, applier = repo
    with pytest.raises(edits.EditRefused, match="literal"):
        applier.apply(root, replace(root, "one", token), "edit")


@pytest.mark.parametrize("change", ["duplicate", "delete_hash"])
def test_rule_json_guard(repo, change):
    root, applier = repo
    name = "rules/r1.json"
    old = (root / name).read_text()
    if change == "duplicate":
        new = old.replace('"steps": 4,', '"steps": 8,\n    "steps": 4,')
    else:
        data = json.loads(old)
        del data["sha256_of_data"]
        new = json.dumps(data, indent=2) + "\n"
    with pytest.raises(edits.EditRefused, match="kind"):
        applier.apply(root, patch(old, new, name), "edit")
    assert git(root, "status", "--porcelain") == b""


def test_dirty_index_refused(repo):
    root, applier = repo
    (root / "skills/other.md").write_text("staged\n")
    git(root, "add", "skills/other.md")
    before = git(root, "status", "--porcelain")
    with pytest.raises(edits.EditRefused):
        applier.apply(root, replace(root, "one", "won"), "edit")
    assert git(root, "status", "--porcelain") == before


def test_crlf_patch(repo):
    root, applier = repo
    p = root / "skills/s1.md"
    old, new = "Line one.\r\nLine two.\r\n", "Line won.\r\nLine two.\r\n"
    p.write_bytes(old.encode())
    git(root, "commit", "-m", "setup", "--", "skills/s1.md")
    diff = patch(old, new)
    diff = diff.replace("\r\n", "\n").replace("\n", "\r\n")
    applier.apply(root, diff, "edit")
    assert p.read_bytes() == new.encode()


def test_no_final_newline(repo):
    root, applier = repo
    name = "skills/s1.md"
    (root / name).write_text("before")
    git(root, "commit", "-m", "setup", "--", name)
    diff = (
        f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n"
        "@@ -1 +1 @@\n-before\n\\ No newline at end of file\n+after\n\\ No newline at end of file\n"
    )
    applier.apply(root, diff, "edit")
    assert (root / name).read_text() == "after"


def test_actual_index_lock_rolls_back(repo, monkeypatch):
    root, applier = repo
    lock = root / ".git/index.lock"
    real_run = edits.run
    changes = []

    def acquire_on_commit(command, **kwargs):
        if "commit" in command:
            changes.append(git(root, "hash-object", "skills/s1.md"))
            lock.touch(exist_ok=False)
        return real_run(command, **kwargs)

    before = git(root, "rev-parse", "HEAD")
    old_file = git(root, "hash-object", "skills/s1.md")
    monkeypatch.setattr(edits, "run", acquire_on_commit)
    try:
        with pytest.raises(edits.EditRefused, match="git"):
            applier.apply(root, replace(root, "one", "won"), "edit")
        assert lock.exists() and changes != [old_file] and len(changes) == 1
    finally:
        lock.unlink(missing_ok=True)
    assert git(root, "rev-parse", "HEAD") == before
    assert git(root, "status", "--porcelain") == b""


def test_io_error_is_not_reclassified(repo, monkeypatch):
    root, applier = repo

    def check(*args):
        raise PermissionError()

    monkeypatch.setattr(edits, "_check", check)
    with pytest.raises(PermissionError):
        applier.apply(root, replace(root, "one", "won"), "edit")
    assert git(root, "status", "--porcelain") == b""


def test_git_path_from_environment(repo, tmp_path, monkeypatch):
    root, applier = repo
    git_executable = shutil.which("git")
    assert git_executable is not None
    path = tmp_path / "bin"
    path.mkdir()
    shim = path / "git"
    marker = tmp_path / "git-called"
    shim.write_text(
        f"#!/bin/sh\n: > {shlex.quote(str(marker))}\n"
        f'exec {shlex.quote(git_executable)} "$@"\n'
    )
    shim.chmod(0o700)
    # Keep helper commands available to the original Git wrapper.
    monkeypatch.setenv("PATH", str(path), prepend=os.pathsep)
    applier.apply(root, replace(root, "one", "won"), "edit")
    assert marker.exists()
