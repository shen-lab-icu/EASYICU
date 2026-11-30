import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from easyicu.concept.definition_identity import (
    _callback_code_digest,
    resolve_definition_id,
)
from tools.reseal_concept_dict import DIGEST_LOCK, render_concept_digests

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "concept_definition_digest"
DEFINITION = "definition_id"
TRANSITION = re.compile(r"^- `([\w.]+@[\w.-]+)\s*→\s*([\w.]*@[\w.-]+)`:")
REPRODUCIBLE = re.compile(
    r"Results computed with `?([\w.]*@[\w.-]+)`? are reproducible with EasyICU 0\.1\.5\b"
)
# S3025 approves the aspirin selector correction in place.
S3025_NSAID_DIGESTS = ("nsaid@v2", "567c6763987f", "553e34d11487")
S3031_VASO_IND_DIGESTS = ("vaso_ind@v2", "780a8f18ffb2", "98665f44630e")
# S3020 and S3029 approve these exact registration-only corrections in place.
APPROVED_METADATA_DIGESTS = {
    ("driving_pres@v1", "8ceb3c9406d8", "1b9f29bebbed"),
    ("driving_pres_controlled@v2", "7ee70813506b", "91feaf5a60f0"),
    ("fluid_balance_cumulative@v2", "daa47093da55", "2eb0f07f94b6"),
    ("uo_12h@v1", "7c8d0bd8e5b8", "d4f7370b7acc"),
    ("uo_24h@v1", "2c23f770c309", "11d57aec4999"),
    ("uo_6h@v1", "a23d28c53cc7", "ab203e2064d1"),
    ("urine24@v1", "0c32bd34bdf9", "f267975901f2"),
    ("urine24_est@v1", "5c45bf1e6d8f", "af5a17c878f9"),
}


def _parse_definition_changes(text):
    text = re.split(r"(?mi)^## (?!.*\bunreleased\b)", text, maxsplit=1)[0]
    changes = re.findall(
        r"(?ms)^### Definition changes(?: / implementation fixes)? *\n(.*?)(?=^#{1,3} |\Z)",
        text,
    )
    entries = set()
    for section in changes:
        for line in section.splitlines():
            if transition := TRANSITION.match(line.strip()):
                old_id, new_id = transition.groups()
                key, old_version = old_id.split("@", 1)
                new_id = key + new_id if new_id.startswith("@") else new_id
                reproducible = REPRODUCIBLE.search(line)
                matches = reproducible is not None and reproducible[1] in (
                    old_id,
                    f"@{old_version}",
                )
                entries.add((old_id, new_id, matches))
    return entries


def check_digest_drift(locked, current, *, resolver, changelog_text):
    documented = _parse_definition_changes(changelog_text)
    # These pre-existing Python inheritors first entered the dictionary LOCK at v2.
    first_locked = {"circ_event", "circ_failure"} & (current.keys() - locked.keys())
    locked = locked | {
        key: {DEFINITION: f"{key}@v1", DIGEST: None} for key in first_locked
    }
    errors = [f"{key}: missing key" for key in sorted(locked.keys() ^ current.keys())]
    for key in sorted(locked.keys() & current.keys()):
        old, new = locked[key], current[key]
        if old[DIGEST] == new[DIGEST]:
            continue
        old_id, new_id = old[DEFINITION], new[DEFINITION]
        if old_id == new_id:
            transition = (old_id, old[DIGEST], new[DIGEST])
            if (
                transition in (S3025_NSAID_DIGESTS, S3031_VASO_IND_DIGESTS)
                or transition in APPROVED_METADATA_DIGESTS
            ):
                continue
            errors.append(f"{key}: digest changed without a version bump")
            continue
        if resolver(key) != new_id:
            errors.append(f"{key}: current definition {new_id} is not selectable")
        try:
            resolver(key, version=old_id.split("@", 1)[1])
        except ValueError:
            pass
        else:
            errors.append(f"{key}: old definition {old_id} is still selectable")
        # Multiple families can document the same transition.
        entries = {
            entry
            for entry in documented
            if entry[0] == old_id or entry[1] == new_id or entry[:2] == (new_id, old_id)
        }
        if entries != {(old_id, new_id, True)}:
            errors.append(
                f"{key}: CHANGELOG must document {old_id} → {new_id} and reproducibility"
            )
    return errors


def test_s3025_allows_only_the_approved_nsaid_digest_transition():
    definition, old, new = S3025_NSAID_DIGESTS
    locked = {"nsaid": {DEFINITION: definition, DIGEST: old}}
    fixed = {"nsaid": {DEFINITION: definition, DIGEST: new}}
    mutant = {"nsaid": {DEFINITION: definition, DIGEST: "f" * 12}}
    assert not check_digest_drift(locked, fixed, resolver=None, changelog_text="")
    assert check_digest_drift(locked, mutant, resolver=None, changelog_text="") == [
        "nsaid: digest changed without a version bump"
    ]


def test_s3031_allows_only_the_approved_vaso_ind_digest_transition():
    definition, old, new = S3031_VASO_IND_DIGESTS
    locked = {"vaso_ind": {DEFINITION: definition, DIGEST: old}}
    fixed = {"vaso_ind": {DEFINITION: definition, DIGEST: new}}
    mutant = {"vaso_ind": {DEFINITION: definition, DIGEST: "ffffffffffff"}}
    assert not check_digest_drift(locked, fixed, resolver=None, changelog_text="")
    assert check_digest_drift(locked, mutant, resolver=None, changelog_text="")
    assert check_digest_drift(fixed, locked, resolver=None, changelog_text="")


@pytest.mark.parametrize(
    ("definition", "before", "after"), sorted(APPROVED_METADATA_DIGESTS)
)
def test_allows_only_approved_metadata_digest_transitions(definition, before, after):
    key = definition.split("@", 1)[0]
    locked = {key: {DEFINITION: definition, DIGEST: before}}
    fixed = {key: {DEFINITION: definition, DIGEST: after}}
    mutant = {key: {DEFINITION: definition, DIGEST: "f" * 12}}

    assert not check_digest_drift(locked, fixed, resolver=None, changelog_text="")
    assert check_digest_drift(locked, mutant, resolver=None, changelog_text="") == [
        f"{key}: digest changed without a version bump"
    ]


def _trusted_lock(candidate):
    base = os.getenv("CONCEPT_DIGEST_BASE")
    if not base:
        assert os.getenv("GITHUB_ACTIONS") != "true", (
            "CI requires a trusted digest base"
        )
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
        _trusted_lock(locked),
        json.loads(rendered),
        resolver=resolve_definition_id,
        changelog_text=notes,
    )
    assert not errors, errors
    assert candidate == rendered, (
        "candidate concept digest LOCK differs from the renderer"
    )


def test_callback_digest_normalizes_empty_type_params(tmp_path):
    source = tmp_path / "callback.py"
    source.write_text(
        'def callback():\n    async def nested():\n        return "type_params=[]"\n'
        "    return nested\n",
        encoding="utf-8",
    )
    callback = runpy.run_path(str(source))["callback"]
    # Exact Python 3.11 digest, including the unchanged string literal.
    assert _callback_code_digest(callback) == (
        "3286c416ef1cef665bc63aae3637217bc51fd904f7351a264da750b079082a4b"
    )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Python 3.12 generic syntax")
def test_callback_digest_distinguishes_nonempty_type_params(tmp_path):
    digests = set()
    for parameter in ("T", "U"):
        source = tmp_path / f"callback_{parameter}.py"
        source.write_text(
            f"def callback[{parameter}]():\n    return None\n", encoding="utf-8"
        )
        callback = runpy.run_path(str(source))["callback"]
        digests.add(_callback_code_digest(callback))
    assert len(digests) == 2


@pytest.mark.parametrize(
    ("latest", "old_selectable", "prior", "reproducibility", "error"),
    [
        ("v1", False, "v1", True, "version bump"),
        ("v2", True, "v1", True, "still selectable"),
        ("v2", False, "wrong", True, "CHANGELOG"),
        ("v2", False, "v1", False, "CHANGELOG"),
        ("v2", False, "v1", True, ""),
    ],
)
def test_definition_change_requires_all_conditions(
    latest, old_selectable, prior, reproducibility, error
):
    def resolver(key, *, version=None):
        if version is not None and not old_selectable:
            raise ValueError
        return f"{key}@{version or latest}"

    old = {"k": {DEFINITION: "k@v1", DIGEST: "aaa"}}
    new = {"k": {DEFINITION: f"k@{latest}", DIGEST: "bbb"}}
    entry = f"### Definition changes\n- `k@{prior} → @{latest}`: correct units."
    if reproducibility:
        entry += f" Results computed with @{prior} are reproducible with EasyICU 0.1.5."
    errors = check_digest_drift(old, new, resolver=resolver, changelog_text=entry)
    assert any(error in item for item in errors) if error else not errors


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
    monkeypatch.setitem(
        globals(), "render_concept_digests", lambda root: lock.read_text()
    )
    with pytest.raises(AssertionError, match="digest changed without a version bump"):
        test_concept_digests_lock_matches_live_definitions()


@pytest.mark.parametrize("field", ["definition_version", "definition_id"])
def test_digest_equal_metadata_passes(field, monkeypatch):
    from easyicu.concept import definition_identity as identity

    payload = {"unit": "test"}
    monkeypatch.setattr(identity, "_definition_entries", lambda: {"k": payload})
    digest = identity.concept_definition_digest("k")
    old = {"k": {DIGEST: digest, DEFINITION: "k@v1"}}
    payload[field] = "2025"
    assert identity.concept_definition_digest("k") == digest
    current = {"k": {DIGEST: digest, DEFINITION: identity.resolve_definition_id("k")}}
    assert not check_digest_drift(old, current, resolver=None, changelog_text="")


@pytest.mark.parametrize(
    "prior,current",
    [("2016", "2016-v2"), ("v1", "2016-v2"), ("2016-v2", "2016"), ("2016", "bogus")],
)
def test_duplicate_release_entries_match_locked_transition(prior, current):
    entry = (
        "### Definition changes\n- `sep3@2016 → @2016-v2`: corrected. "
        "Results computed with `sep3@2016` are reproducible with EasyICU 0.1.5."
        f"\n- `sep3@{prior} → @{current}`: corrected. "
        f"Results computed with `sep3@{prior}` are reproducible with EasyICU 0.1.5."
    )
    old = {"sep3": {DEFINITION: "sep3@2016", DIGEST: "aaa"}}
    new = {"sep3": {DEFINITION: "sep3@2016-v2", DIGEST: "bbb"}}
    errors = check_digest_drift(
        old, new, resolver=resolve_definition_id, changelog_text=entry
    )
    assert bool(errors) == ((prior, current) != ("2016", "2016-v2")), errors
