import subprocess
from difflib import unified_diff

import pytest

from tools.evo import edits


def test_commit_failure_restores_worktree_and_index(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    before = "---\nname: example\n---\nOriginal text.\n"
    after = before.replace("Original", "Updated")
    (source / "example.md").write_text(before)
    (source / "other.md").write_text("Other text.\n")
    root = tmp_path / "root"
    initial_commit = edits.init_root(source, None, root)
    relative = "skills/example.md"
    applier = edits.GitApplier({relative})
    patch = "".join(
        unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{relative}",
            tofile=f"b/{relative}",
        )
    )

    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout.strip()

    (root / "skills/other.md").write_text("Staged independently.\n")
    git("add", "--", "skills/other.md")
    index = root / ".git/index"
    original_manifest = applier.manifest(root)
    original_status = git("status", "--porcelain")
    original_index = index.read_bytes()
    ref = git("symbolic-ref", "HEAD").decode()
    (root / ".git" / f"{ref}.lock").touch()
    real_run = edits.run
    commit_failed = False

    def fail_after_staging(command, **kwargs):
        nonlocal commit_failed
        if "commit" not in command:
            return real_run(command, **kwargs)
        assert (root / relative).read_text() == after
        git("add", "--", relative)
        assert (
            git("diff", "--cached", "--name-only", "--", relative) == relative.encode()
        )
        result = real_run(command, **kwargs)
        commit_failed = result.returncode != 0
        return result

    monkeypatch.setattr(edits, "run", fail_after_staging)
    with pytest.raises(edits.EditRefused):
        applier.apply(root, patch, "Apply synthetic edit")

    assert commit_failed
    assert applier.manifest(root) == original_manifest
    assert git("status", "--porcelain") == original_status
    assert index.read_bytes() == original_index
    assert git("rev-parse", "HEAD").decode() == initial_commit
