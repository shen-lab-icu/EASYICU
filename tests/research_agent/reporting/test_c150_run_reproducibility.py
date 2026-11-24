"""The Software section uses the run's immutable host identity."""

import json

import pandas as pd
import pytest

from easyicu import code_identity
from easyicu.research_agent import pipeline as pipeline_module
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.authority.provenance import publish_run_data_provenance
from easyicu.research_agent.providers.mocks import MockLLMClient
from easyicu.research_agent.reporting.manuscript_method_facts import (
    method_fact_binding, place_manuscript_method_facts, registered_study_facts,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from easyicu.research_agent.schema import ResearchContext


_SCAFFOLD = "# Synthetic study\n\n## Methods\n\n### Software and reproducibility\n\n## Results\n"
_VERSION = "0.8.7"
_COMMIT = "abcdef" * 6 + "abcd"
_IMAGE = "sha256:" + "abc9" * 16
_SHORT_IMAGE = _IMAGE.partition(":")[2][:12]
_RELEASE = "2.4"
_IMPLEMENTATION = "d" * 64


def _run(tmp_path, monkeypatch, *, release):
    class MetadataReached(RuntimeError):
        pass

    monkeypatch.setattr(code_identity, "resolve_code_identity", lambda _: {
        "source": "build_stamp", "version": _VERSION, "commit": _COMMIT, "dirty": False,
    })

    def preflight(self, **_):
        self._validated_runtime_bundle = {
            "schema": "easyicu.docker_runtime_preflight/3",
            "provenance": {"runtime": "docker", "image_id": _IMAGE},
        }
        return ()

    register = pipeline_module.register_run_metadata
    captured = {}

    def stop_after_metadata(**kwargs):
        register(**kwargs)
        captured.update(kwargs)
        raise MetadataReached

    monkeypatch.setattr(pipeline_module.ResearchAgentPipeline, "_preflight_execution_runtime", preflight)
    monkeypatch.setattr(pipeline_module, "register_run_metadata", stop_after_metadata)
    pipeline = pipeline_module.ResearchAgentPipeline(
        workdir=tmp_path, llm=MockLLMClient(), runner_kind="subprocess", enable_literature=False,
        evidence_enforcement_mode="strict",
    )
    identity = {"database": "miiv", "registration_id": "synthetic-registry"}
    if release is not None:
        identity["version"] = release
    with pytest.raises(MetadataReached):
        pipeline.run(
            question="Describe the assay distribution.",
            cohort=pd.DataFrame({"stay_id": [1, 2], "assay": [1.0, 2.0]}),
            database="miiv",
            user_preferences={"data_constraints": json.dumps({"source_identity": identity})},
        )
    return captured["evidence"]


def _register(store, key, payload, *, inputs=()):
    return store.register_text(
        kind="log", producer="pipeline", generation_mode="system", evidence_id=key,
        description="Synthetic metadata", filename=f"{key}.json", inputs=inputs, text=json.dumps(payload),
    )


def _read(store, key):
    record = store.get(key)
    assert record is not None, f"The host did not register {key}"
    return json.loads((store.root / record.relative_path).read_bytes())


def _project(store):
    facts, _ = registered_study_facts(store, [])
    text, _ = place_manuscript_method_facts(_SCAFFOLD, facts)
    return text, facts


def test_new_run_registers_and_binds_software_and_release(tmp_path, monkeypatch):
    store = _run(tmp_path, monkeypatch, release=_RELEASE)
    payload = _read(store, "run_reproducibility")
    assert payload["database_release"] == _RELEASE
    assert payload["easyicu_version"] == _VERSION
    assert payload["source_commit"] == _COMMIT
    assert payload["runner_image"] == _IMAGE
    assert payload["data_provenance_sha256"] == store.get("data_provenance").sha256

    text, facts = _project(store)
    expected = {
        "database_release": f"The registered database was MIMIC-IV, release {_RELEASE}",
        "easyicu_version": f"The EasyICU version was {_VERSION}",
        "source_commit": f"The EasyICU source commit was {_COMMIT[:12]} (abbreviated)",
        "runner_image": f"The validated analysis runner image ID at run initialization was {_SHORT_IMAGE} (abbreviated)",
    }
    for field, sentence in expected.items():
        assert f"{sentence} {{evidence:run_reproducibility}}." in text
        assert any(fact.source_field == field and fact.text == sentence for fact in facts)
    bound = store.bind_manuscript(text, per_step_records=[])
    options = method_fact_binding(store, [])
    manuscript, claims, _ = bind_numeric_values(bound, evidence=store, per_step_records=[], **options)
    assert any(claim.source_field == "database_release" for claim in claims.values())
    reader = render_reader_manuscript(manuscript)
    assert all(sentence in reader for sentence in expected.values())
    for original, altered in ((_SHORT_IMAGE, "f" * 12), (f"release {_RELEASE}", "release 19.7")):
        with pytest.raises(EvidenceEnforcementError, match="Software identity"):
            bind_numeric_values(bound.replace(original, altered), evidence=store, per_step_records=[], **options)


def test_missing_release_uses_source_reason_and_no_inferred_value(tmp_path, monkeypatch):
    store = _run(tmp_path, monkeypatch, release=None)
    text, _ = _project(store)
    assert "MIMIC-IV (release not recorded by the source)" in text
    assert _read(store, "run_reproducibility")["database_release"] == {
        "reason_code": "database_release_not_recorded_by_source",
    }


def _v2(store, context):
    return _register(store, "data_provenance", {
        "schema_version": "easyicu.run-data-provenance/2", "run_id": store.root.name,
        "status": "not_recorded", "research_context_sha256": context.sha256,
        "materialization_sha256": "a" * 64, "cohort_file_sha256": "b" * 64,
        "materialization": {
            "source_mode": "export", "cohort_window_hours": [0.0, 24.0],
            "output_columns": ["assay"], "producer_implementation_sha256": _IMPLEMENTATION,
        },
    }, inputs=["research_context"])


def test_legacy_v2_text_is_preserved_and_version_supersedes_the_digest(tmp_path, monkeypatch):
    current = _run(tmp_path / "current", monkeypatch, release=None)
    archive = EvidenceStore(tmp_path / "archive", enforcement_mode="strict")
    context = _register(archive, "research_context", _read(current, "research_context"))
    data = _v2(archive, context)
    before, _ = _project(archive)
    assert "(release unrecorded)" in before
    assert f"{_IMPLEMENTATION} {{evidence:data_provenance}}." in before

    identity = _read(current, "run_reproducibility")
    identity.update(research_context_sha256=context.sha256, data_provenance_sha256=data.sha256)
    _register(archive, "run_reproducibility", identity, inputs=["research_context"])
    after, _ = _project(archive)
    assert f"The EasyICU version was {_VERSION}" in after
    assert _IMPLEMENTATION not in after
    assert _read(archive, "data_provenance")["materialization"]["producer_implementation_sha256"] == _IMPLEMENTATION
    (tmp_path / "software-before.md").write_text(before)
    (tmp_path / "software-after.md").write_text(after)


def test_wrong_provenance_binding_cannot_release_host_facts(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    context = _register(store, "research_context", ResearchContext.model_validate({
        "research_question": "Describe the assay distribution.",
        "cohort": {"cohort_name": "Synthetic", "database": "synthetic", "n_stays": 20,
                   "provenance": {"source_identity": {
                       "database": "synthetic", "registration_id": "synthetic-registry", "version": _RELEASE,
                   }}},
        "variables": [],
    }).model_dump(mode="json"))
    _v2(store, context)
    _register(store, "run_reproducibility", {
        "schema_version": "easyicu.run-reproducibility/1", "research_context_sha256": context.sha256,
        "data_provenance_sha256": "f" * 64, "database_release": _RELEASE,
        "easyicu_version": _VERSION, "source_commit": _COMMIT, "source_tree_modified": False,
        "runner_image": _IMAGE,
    }, inputs=["research_context"])
    text, _ = _project(store)
    assert all(value not in text for value in (_VERSION, _RELEASE, _COMMIT[:12], _SHORT_IMAGE))


def test_retry_preserves_the_original_host_identity(tmp_path, monkeypatch):
    store = _run(tmp_path, monkeypatch, release=_RELEASE)
    identity = _read(store, "run_reproducibility")
    monkeypatch.setattr(code_identity, "resolve_code_identity", lambda _: pytest.fail("Recaptured host code identity"))
    published = publish_run_data_provenance(run_dir=store.root, evidence=store)
    assert published.sha256 == store.get("data_provenance").sha256
    assert _read(store, "run_reproducibility") == identity
