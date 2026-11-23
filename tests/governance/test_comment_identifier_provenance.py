"""Check identifier provenance and numeric comment classification."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_checker():
    spec = importlib.util.spec_from_file_location(
        "comment_identifier_checker", ROOT / "tools" / "check_comment_identifiers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_provenance_and_dictionary_take_precedence():
    checker = load_checker()
    public = "12" * 4
    synthetic = "34" * 4
    dictionary = "56" * 4
    comment = "# " + " ".join((public, synthetic, dictionary))
    actual = checker.classify_integers(
        comment, {public: "public_demo", synthetic: "synthetic"}, {dictionary}
    )
    assert [kind for _, kind in actual] == ["public_demo", "synthetic", "dictionary"]


def test_dates_and_file_quantities_are_not_unclassified():
    checker = load_checker()
    number = "12" * 4
    comment = "# " + "20240101" + " size " + number + " bytes"
    assert [kind for _, kind in checker.classify_integers(comment, {}, set())] == ["quantity"]


def test_unlisted_identifier_is_unclassified():
    checker = load_checker()
    number = "12" * 4
    assert checker.classify_integers("# identifier " + number, {}, set()) == [(number, "unclassified")]


def test_unlisted_comment_exceeds_ceiling(tmp_path, monkeypatch):
    import hashlib
    import json

    checker = load_checker()
    pinned = "12" * 4
    unpinned = "34" * 4
    source = tmp_path / "sample.py"
    provenance = tmp_path / "allow.json"
    provenance.write_text('{"entries": []}')
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "provenance_sha256": hashlib.sha256(provenance.read_bytes()).hexdigest(),
        "unclassified_sha256": [
            hashlib.sha256(b"EasyICU comment identifier provenance v1:" + pinned.encode()).hexdigest()
        ],
    }))
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker, "PROVENANCE", provenance)
    monkeypatch.setattr(checker, "CONFIG", config)
    monkeypatch.setattr(checker, "dictionary_ids", lambda: set())
    monkeypatch.setattr(checker.subprocess, "check_output", lambda *args, **kwargs: b"sample.py\0")
    source.write_text("# identifier " + pinned + "\n")
    assert checker.main() == 0
    source.write_text("")
    assert checker.main() == 0
    source.write_text("# identifier " + unpinned + "\n")
    assert checker.main() == 1


def test_allowlist_removal_is_rejected(tmp_path, monkeypatch):
    import json

    checker = load_checker()
    provenance = tmp_path / "allow.json"
    provenance.write_text('{"entries": []}')
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"provenance_sha256": "invalid", "unclassified_sha256": []}))
    monkeypatch.setattr(checker, "PROVENANCE", provenance)
    monkeypatch.setattr(checker, "CONFIG", config)
    monkeypatch.setattr(checker, "dictionary_ids", lambda: set())
    monkeypatch.setattr(checker.subprocess, "check_output", lambda *args, **kwargs: b"\0")
    assert checker.main() == 1


def test_repository_identifier_check():
    assert load_checker().main() == 0
