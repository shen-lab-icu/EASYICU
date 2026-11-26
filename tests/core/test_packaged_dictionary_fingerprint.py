import pytest

from easyicu.concept import definition_identity as identity


@pytest.mark.parametrize(
    ("filename", "changes"),
    [
        ("aki-profile-registry.json", True),
        ("community-concept-sources.json", True),
        ("concept-dict.json", True),
        ("data-sources.json", True),
        ("derived-outcome-dict.json", True),
        ("sic-case-duration-overlay.v1.json", True),
        ("sofa2-dict.json", True),
        ("vent_mode_map.json", True),
        ("release_notes.json", False),
        ("research_know_how/example.json", False),
    ],
)
def test_fingerprint_tracks_resolution_inputs(monkeypatch, tmp_path, filename, changes):
    monkeypatch.setattr(identity.resources, "files", lambda package: tmp_path)
    resource = tmp_path / filename
    resource.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = identity._packaged_dictionary_fingerprint

    try:
        resource.write_text("{}", encoding="utf-8")
        fingerprint.cache_clear()
        before = fingerprint()
        resource.write_text('{"changed": true}', encoding="utf-8")
        fingerprint.cache_clear()
        assert (fingerprint() != before) is changes
    finally:
        fingerprint.cache_clear()
