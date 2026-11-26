import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from easyicu.concept.definition_identity import resolve_definition_id
from tools.reseal_concept_dict import DIGEST_LOCK, render_concept_digests

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "concept_definition_digest"
DEFINITION = "definition_id"
TRANSITION = re.compile(
    r"[-*] +`?([\w.-]+@[\w.-]+)`? +-> +`?([\w.-]+@[\w.-]+)`? *(?::|—) *"
    r"[^\s;][^;]*; +(?:ruling +)?S\d+; +(?:user approved|user approval: +\S.*)",
    re.IGNORECASE,
)


def _parse_definition_changes(text):
    text = re.split(r"(?mi)^## (?!.*\bunreleased\b)", text, maxsplit=1)[0]
    changes = re.findall(r"(?ms)^### Definition changes *\n(.*?)(?=^#{1,3} |\Z)", text)
    return {match.groups() for section in changes for line in section.splitlines()
            if (match := TRANSITION.fullmatch(line.strip()))}



def check_digest_drift(locked, current, *, resolver, changelog_text):
    errors = [f"{key}: missing key" for key in sorted(locked.keys() ^ current.keys())]
    documented = _parse_definition_changes(changelog_text)
    for key in sorted(locked.keys() & current.keys()):
        old, new = locked[key], current[key]
        old_id, new_id = old[DEFINITION], new[DEFINITION]
        if old[DIGEST] == new[DIGEST]:
            continue
        if old_id == new_id:
            errors.append(f"{key}: digest changed without a version bump")
        try:
            selected = resolver(key, version=old_id.split("@", 1)[1])
        except (KeyError, ValueError):
            selected = None
        if selected != old_id:
            errors.append(f"{key}: old definition is not selectable")
        if (old_id, new_id) not in documented:
            errors.append(f"{key}: missing complete Definition changes entry")
    return errors


def _trusted_lock(candidate):
    base = os.getenv("CONCEPT_DIGEST_BASE")
    if not base:
        assert os.getenv("GITHUB_ACTIONS") != "true", "CI requires a trusted digest base"
        return candidate
    git = ["git", "-C", str(ROOT)]
    read = subprocess.check_output
    # Bootstrap when the trusted commit exists and its tree has no lock.
    if read([*git, "ls-tree", base, "--", DIGEST_LOCK]):
        return json.loads(read([*git, "show", f"{base}:{DIGEST_LOCK}"]))
    return candidate


def test_concept_digests_lock_matches_live_definitions():
    candidate = (ROOT / DIGEST_LOCK).read_bytes()
    locked = json.loads(candidate)
    assert list(locked) == sorted(locked)
    for key, entry in locked.items():
        assert set(entry) - {"classification"} == {DEFINITION, DIGEST}
        assert re.fullmatch(re.escape(key) + r"@[\w.-]+", entry[DEFINITION])
        assert re.fullmatch(r"[0-9a-f]{12}", entry[DIGEST])
    rendered = render_concept_digests(ROOT).encode()
    notes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    errors = check_digest_drift(
        _trusted_lock(locked), json.loads(rendered), resolver=resolve_definition_id, changelog_text=notes
    )
    assert not errors, errors
    assert candidate == rendered, "candidate concept digest LOCK differs from the renderer"


@pytest.mark.parametrize("version,selectable,omit,error", [
    ("v1", True, "", "version bump"),
    ("v2", False, "", "not selectable"),
    ("v2", True, "### Definition changes", "Definition changes"),
    ("v2", True, "->", "Definition changes"),
    ("v2", True, "units", "Definition changes"),
    ("v2", True, "S1", "Definition changes"),
    ("v2", True, "user approved", "Definition changes"),
    ("v2", True, "", ""),
])
def test_definition_change_requires_all_conditions(version, selectable, omit, error):
    def resolver(key, *, version):
        if not selectable:
            raise ValueError
        return f"{key}@{version}"

    old = {"k": {DEFINITION: "k@v1", DIGEST: "aaa"}}
    new = {"k": {DEFINITION: f"k@{version}", DIGEST: "bbb"}}
    entry = f"### Definition changes\n- k@v1 -> k@{version}: units; S1; user approved"
    errors = check_digest_drift(old, new, resolver=resolver, changelog_text=entry.replace(omit, ""))
    assert [error in item for item in errors] == ([True] if error else [])


def test_added_and_removed_lock_keys_fail():
    errors = check_digest_drift({"a": {}}, {"b": {}}, resolver=None, changelog_text="")
    assert errors == ["a: missing key", "b: missing key"]



def test_regenerated_lock_cannot_replace_trusted_base(tmp_path, monkeypatch):
    lock = tmp_path / DIGEST_LOCK
    lock.parent.mkdir(parents=True)
    (tmp_path / "CHANGELOG.md").touch()
    old = {"k": {DEFINITION: "k@v1", DIGEST: "a" * 12}}
    new = {"k": {DEFINITION: "k@v1", DIGEST: "b" * 12}}
    lock.write_text(json.dumps(new))
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    monkeypatch.setitem(globals(), "_trusted_lock", lambda candidate: old)
    monkeypatch.setitem(globals(), "render_concept_digests", lambda root: lock.read_text())
    with pytest.raises(AssertionError, match="digest changed without a version bump"):
        test_concept_digests_lock_matches_live_definitions()


@pytest.mark.parametrize("field", ["definition_version", "definition_id"])
def test_digest_equal_metadata_passes(field, monkeypatch):
    from easyicu.concept import definition_identity as identity

    payload = {"unit": "test"}
    monkeypatch.setattr(identity, "_definition_entries", lambda: {"k": payload})
    digest = identity.concept_definition_digest("k")
    old = {"k": {DIGEST: digest, DEFINITION: "k@v1"}}
    payload[field] = "v2"
    assert identity.concept_definition_digest("k") == digest
    current = {"k": {DIGEST: digest, DEFINITION: identity.resolve_definition_id("k")}}
    assert not check_digest_drift(old, current, resolver=None, changelog_text="")
