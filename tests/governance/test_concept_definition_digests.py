import json
import re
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
    changes = re.finditer(r"(?ms)^### Definition changes[ \t]*\n(.*?)(?=^#{1,3}[ \t]|\Z)", text)
    return {match.groups() for section in changes for line in section[1].splitlines()
            if (match := TRANSITION.fullmatch(line.strip()))}



def check_digest_drift(locked, current, *, resolver, changelog_text):
    missing = sorted(locked.keys() ^ current.keys())
    errors = [f"{key}: missing key" for key in missing]
    documented = _parse_definition_changes(changelog_text)
    for key in sorted(locked.keys() & current.keys()):
        old, new = locked[key], current[key]
        old_id, new_id = old[DEFINITION], new[DEFINITION]
        if old[DIGEST] == new[DIGEST]:
            if old_id != new_id:
                errors.append(f"{key}: definition ID differs from the LOCK")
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


def test_concept_digests_lock_matches_live_definitions():
    locked = json.loads((ROOT / DIGEST_LOCK).read_bytes())
    assert list(locked) == sorted(locked)
    for key, entry in locked.items():
        assert set(entry) == {DEFINITION, DIGEST}
        assert re.fullmatch(re.escape(key) + r"@[\w.-]+", entry[DEFINITION])
        assert re.fullmatch(r"[0-9a-f]{12}", entry[DIGEST])
    current = json.loads(render_concept_digests(ROOT))
    notes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert not check_digest_drift(
        locked, current, resolver=resolve_definition_id, changelog_text=notes
    )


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
