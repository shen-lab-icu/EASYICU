"""Edit gate tests using disposable repositories and synthetic units."""

import hashlib
import json
import os
import stat
import subprocess
from difflib import unified_diff

import pytest

SKILL = "skills/unit.md"
OTHER = "skills/other.md"
RULE = "rules/EVX01.json"
BEFORE = (
    "---\nname: demo-unit\ntriggers: [plain]\n---\n"
    "Use 4 steps.\nSynthetic example tokens are 10.0000 and 12.\n"
)
AFTER = BEFORE.replace("Use 4 steps.", "Follow 4 steps.")


def git(root, *args, env=None):
    return subprocess.run(
        ["git", *args], cwd=root, env=env, capture_output=True, check=True
    ).stdout


def rule(**changes):
    value = {
        "rule_id": "EVX01",
        "validator": "synthetic",
        "kind": "required_statements",
        "data": {
            "steps": 4,
            "spare": 8,
            "nested": [{"units": ["ticks"], "text": "plain"}],
        },
    }
    return {**value, **changes}


def encoded(value):
    return json.dumps(value, indent=2) + "\n"


def signature(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def setup_root(tmp_path, value=None):
    from tools.evo import edits

    skills = tmp_path / "skills-src"
    rules = tmp_path / "rules-src"
    skills.mkdir()
    rules.mkdir()
    (skills / "unit.md").write_text(BEFORE)
    (skills / "other.md").write_text("Other synthetic skill.\n")
    (skills / "unit.md").chmod(0o755)
    (rules / "EVX01.json").write_text(encoded(rule() if value is None else value))
    root = tmp_path / "root"
    initial = edits.init_root(skills, rules, root)
    return edits, root, initial


def patch(path, before, after, *, old=None, new=None):
    old = f"a/{path}" if old is None else old
    new = f"b/{path}" if new is None else new
    lines = unified_diff(before.splitlines(True), after.splitlines(True), old, new)
    return f"diff --git {old} {new}\n" + "".join(lines)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("allowlist", "allowlist"),
        ("multiple", "patch"),
        ("parent", "path"),
        ("absolute", "path"),
        ("symlink", "path"),
        ("root-link", "path"),
        ("rename", "patch"),
        ("copy", "patch"),
        ("new", "patch"),
        ("delete", "patch"),
        ("mode", "patch"),
        ("bad-context", "git"),
    ],
)
def test_refusal_leaves_root_unchanged(tmp_path, case, reason):
    edits, root, initial = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL})
    target = root
    diff = patch(SKILL, BEFORE, AFTER)
    if case == "allowlist":
        diff = patch(OTHER, "Other synthetic skill.\n", "Changed synthetic skill.\n")
    elif case == "multiple":
        diff += patch(OTHER, "Other synthetic skill.\n", "Changed synthetic skill.\n")
    elif case == "parent":
        diff = patch(SKILL, BEFORE, AFTER, old=f"../{SKILL}", new=f"../{SKILL}")
    elif case == "absolute":
        diff = patch(
            SKILL, BEFORE, AFTER, old=f"/prefix/{SKILL}", new=f"/prefix/{SKILL}"
        )
    elif case == "symlink":
        (root / SKILL).unlink()
        (root / SKILL).symlink_to("other.md")
        git(root, "add", SKILL)
        git(
            root,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Synthetic symlink",
        )
        initial = git(root, "rev-parse", "HEAD").decode().strip()
    elif case == "root-link":
        target = tmp_path / "linked-root"
        target.symlink_to(root, target_is_directory=True)
    elif case == "rename":
        diff = f"diff --git a/{SKILL} b/{OTHER}\nsimilarity index 100%\nrename from {SKILL}\nrename to {OTHER}\n"
    elif case == "copy":
        diff = f"diff --git a/{SKILL} b/{OTHER}\nsimilarity index 100%\ncopy from {SKILL}\ncopy to {OTHER}\n"
    elif case == "new":
        diff = f"diff --git a/{SKILL} b/{SKILL}\nnew file mode 100644\n--- /dev/null\n+++ b/{SKILL}\n@@ -0,0 +1 @@\n+synthetic\n"
    elif case == "delete":
        diff = f"diff --git a/{SKILL} b/{SKILL}\ndeleted file mode 100644\n--- a/{SKILL}\n+++ /dev/null\n@@ -1 +0,0 @@\n-synthetic\n"
    elif case == "mode":
        diff = f"diff --git a/{SKILL} b/{SKILL}\nold mode 100644\nnew mode 100755\n"
    else:
        diff = patch(SKILL, BEFORE.replace("Use", "Missing"), AFTER)
    original = tree_bytes(root)
    if case != "symlink":
        signed = applier.manifest(root)
    for operation in (
        applier.changed_units,
        lambda path, text: applier.apply(path, text, "Refused"),
    ):
        with pytest.raises(edits.EditRefused, match=f"^{reason}$"):
            operation(target, diff)
        assert tree_bytes(root) == original
        assert git(root, "status", "--porcelain") == b""
        assert git(root, "rev-parse", "HEAD").decode().strip() == initial
        if case != "symlink":
            assert applier.manifest(root) == signed


def tree_bytes(root):
    return {
        path.relative_to(root).as_posix(): (
            os.readlink(path) if path.is_symlink() else path.read_bytes(),
            stat.S_IMODE(path.lstat().st_mode),
        )
        for folder in root.iterdir()
        if folder.name != ".git"
        for path in ([folder] if not folder.is_dir() else folder.rglob("*"))
        if path.is_symlink() or path.is_file()
    }


def test_binary_patch(tmp_path):
    edits, root, _ = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL})
    signed = applier.manifest(root)
    (root / SKILL).write_bytes(b"\x00synthetic")
    diff = git(root, "diff", "--binary", "--", SKILL).decode()
    (root / SKILL).write_text(BEFORE)
    with pytest.raises(edits.EditRefused, match="^patch$"):
        applier.apply(root, diff, "Refused")
    assert applier.manifest(root) == signed
    assert git(root, "status", "--porcelain") == b""


def test_revert_restores_files_and_appends_history(tmp_path):
    edits, root, initial = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL})
    signed = applier.manifest(root)
    original = tree_bytes(root)
    first = applier.apply(root, patch(SKILL, BEFORE, AFTER), "First edit")
    latest = AFTER.replace("Follow", "Repeat")
    second = applier.apply(root, patch(SKILL, AFTER, latest), "Second edit")
    stray = root / "scratch" / "stray"
    stray.parent.mkdir()
    stray.write_bytes(b"synthetic")
    reverted = applier.revert(root, initial)
    assert not stray.parent.exists()
    assert applier.manifest(root) == signed
    assert tree_bytes(root) == original
    assert git(root, "rev-parse", f"{reverted}^").decode().strip() == second
    assert git(root, "rev-parse", f"{second}^").decode().strip() == first
    assert git(root, "rev-parse", f"{reverted}^{{tree}}") == git(
        root, "rev-parse", f"{initial}^{{tree}}"
    )
    (root / SKILL).write_text("Changed working copy.\n")
    (root / OTHER).unlink()
    assert applier.revert(root, initial) == reverted
    assert tree_bytes(root) == original
    assert git(root, "status", "--porcelain") == b""


@pytest.mark.parametrize(
    "literal",
    [
        "8",
        "4.5",
        "-4",
        "10.0000/evo.example",
        "https://example.invalid",
        "RX12",
        "RX3-S12",
        "et al.",
        "PMCID: PMC12",
        "PMID: 12",
        "++ https://example.invalid",
    ],
)
def test_new_literal_refused(tmp_path, literal):
    edits, root, _ = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL})
    signed = applier.manifest(root)
    diff = patch(SKILL, BEFORE, BEFORE + literal + "\n")
    with pytest.raises(edits.EditRefused, match="^literal$"):
        applier.apply(root, diff, "Refused")
    assert applier.manifest(root) == signed
    assert git(root, "status", "--porcelain") == b""


@pytest.mark.parametrize("key", ["number", "units", "concept", "boolean-for-number"])
def test_rule_literals_refused(tmp_path, key):
    edits, root, _ = setup_root(tmp_path)
    old = rule()
    new = rule()
    if key == "number":
        new["data"]["steps"] = new["data"]["spare"]
    elif key == "units":
        new["data"]["nested"][0]["units"].append("beats")
    elif key == "concept":
        new["data"]["concept"] = "synthetic"
    else:
        new["data"]["steps"] = True
    applier = edits.GitApplier({RULE})
    with pytest.raises(edits.EditRefused, match="^literal$"):
        applier.apply(root, patch(RULE, encoded(old), encoded(new)), "Refused")
    assert (root / RULE).read_text() == encoded(old)
    assert git(root, "status", "--porcelain") == b""


def test_existing_number_and_front_matter_edit_accepted(tmp_path, monkeypatch):
    edits, root, initial = setup_root(tmp_path)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Ambient identity")
    applier = edits.GitApplier({SKILL})
    new = AFTER.replace("triggers: [plain]", "triggers: [precise]\nsections: [entry]")
    result = applier.apply(root, patch(SKILL, BEFORE, new), "Accepted edit")
    assert (root / SKILL).read_text() == new
    assert git(root, "rev-parse", f"{result}^").decode().strip() == initial
    assert git(root, "log", "-1", "--format=%s") == b"Accepted edit\n"
    assert git(root, "log", "-1", "--format=%an|%cn") == b"EVO Harness|EVO Harness\n"


@pytest.mark.parametrize(
    "case",
    [
        "skill-name",
        "non-object",
        "rule-id",
        "validator",
        "kind",
        "bad-hash",
        "threshold",
        "extra-key",
    ],
)
def test_kind_checks(tmp_path, case):
    old = rule(kind="threshold") if case == "threshold" else rule()
    edits, root, _ = setup_root(tmp_path, old)
    path = SKILL if case == "skill-name" else RULE
    before = BEFORE if path == SKILL else encoded(old)
    new = rule(**old)
    if case == "skill-name":
        after = BEFORE.replace("demo-unit", "changed-name")
    elif case == "non-object":
        after = encoded([old])
    else:
        match case:
            case "rule-id":
                new["rule_id"] = "synthetic"
            case "validator":
                new["validator"] = "another"
            case "kind":
                new["kind"] = "paraphrase_set"
            case "bad-hash":
                new["sha256_of_data"] = "invalid"
            case "threshold":
                new["data"] = {**old["data"], "added": "synthetic"}
            case "extra-key":
                new["extra"] = "synthetic"
        after = encoded(new)
    applier = edits.GitApplier({path})
    with pytest.raises(edits.EditRefused, match="^kind$"):
        applier.apply(root, patch(path, before, after), "Refused")
    assert (root / path).read_text() == before
    assert git(root, "status", "--porcelain") == b""


def test_rule_with_valid_hash_accepts_canonical_reformat(tmp_path):
    old = rule()
    old["sha256_of_data"] = signature(old["data"])
    edits, root, _ = setup_root(tmp_path, old)
    after = json.dumps(old, indent=4) + "\n"
    applier = edits.GitApplier({RULE})
    applier.apply(root, patch(RULE, encoded(old), after), "Format rule")
    assert (root / RULE).read_text() == after


@pytest.mark.parametrize("case", ["byte", "extra", "removed", "symlink"])
def test_verify_fails_closed(tmp_path, case):
    edits, root, _ = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL})
    signed = applier.manifest(root)
    applier.verify(root, signed)
    if case == "byte":
        (root / SKILL).write_text(BEFORE.replace("Use", "use"))
    elif case == "extra":
        (root / "skills" / "extra.md").write_text("Synthetic\n")
    else:
        (root / SKILL).unlink()
        if case == "symlink":
            (root / "same-content.txt").write_text(BEFORE)
            (root / SKILL).symlink_to("../same-content.txt")
    with pytest.raises(edits.IntegrityError):
        applier.verify(root, signed)


def test_verify_after_resigning(tmp_path):
    edits, root, _ = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL})
    signed = applier.manifest(root)
    applier.apply(root, patch(SKILL, BEFORE, AFTER), "Apply")
    with pytest.raises(edits.IntegrityError):
        applier.verify(root, signed)
    applier.verify(root, applier.manifest(root))


def test_inventory_and_changed_units(tmp_path):
    edits, root, _ = setup_root(tmp_path)
    applier = edits.GitApplier({SKILL, OTHER, RULE})
    old = rule()
    new = rule()
    new["data"]["nested"][0]["text"] = "precise"
    (root / "ignored.txt").write_text("Synthetic\n")
    inventory = {row["path"]: row for row in edits.inventory(root)}
    assert set(inventory) == {SKILL, RULE, OTHER}
    for path, unit_id, kind in [
        (SKILL, "demo-unit", "skill"),
        (RULE, "EVX01", "validator"),
        (OTHER, "other", "skill"),
    ]:
        assert inventory[path] == {
            "path": path,
            "unit_id": unit_id,
            "kind": kind,
            "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest(),
        }
    assert applier.changed_units(root, patch(SKILL, BEFORE, AFTER)) == {"demo-unit"}
    assert applier.changed_units(root, patch(RULE, encoded(old), encoded(new))) == {
        "EVX01"
    }
    assert git(root, "status", "--porcelain") == b"?? ignored.txt\n"


def test_init_root_regular_copies_and_refuses_nonempty(tmp_path):
    edits, root, _ = setup_root(tmp_path)
    source = tmp_path / "skills-src"
    (source / "link.md").symlink_to("unit.md")
    (source / "directory.md").mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    result = edits.init_root(source, None, empty)
    assert git(empty, "rev-parse", "HEAD").decode().strip() == result
    assert stat.S_IMODE((empty / SKILL).stat().st_mode) == 0o644
    assert not (empty / "skills" / "link.md").exists()
    assert not (empty / "skills" / "directory.md").exists()
    with pytest.raises(edits.EditRefused):
        edits.init_root(source, None, root)
