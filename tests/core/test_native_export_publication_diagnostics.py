"""Native publication refusal diagnostics, using synthetic module results."""

import hashlib
import json
from pathlib import Path

import pytest

from easyicu.api import extraction as api
from easyicu.export_publication import begin_native_export


def _publish(output, modules, results):
    return api._publish_native_export_v2(
        database="miiv", data_path="unused", output_dir=str(output),
        modules=modules, max_patients=None, result={"modules": results},
    )


def test_typed_first_errors_and_cause_reach_the_refusal_receipt(tmp_path):
    class SyntheticFailure(RuntimeError):
        reason_code = "synthetic_loader_failed"

    lower_error = SyntheticFailure("synthetic loader stopped")
    results = {
        "zeta_module": {
            "errors": [lower_error, "later error"],
        },
        "alpha_module": {
            "errors": [
                {"reason_code": "synthetic_input_missing", "message": "synthetic input unavailable"},
                {"reason_code": "synthetic_secondary", "message": "later error"},
            ],
        },
    }
    (tmp_path / "stream_module.manifest.json").write_text(json.dumps({
        "errors": ["synthetic batch stopped"],
        "stream_failure": {"failure_class": "worker_killed_unknown"},
    }), encoding="utf-8")
    results.update(api.module_results_from_producer_manifests(tmp_path, ["stream_module"]))

    before = api._output_entries(str(tmp_path))
    begin_native_export(tmp_path)
    with pytest.raises(ValueError) as refused:
        _publish(tmp_path, list(results), results)

    message = str(refused.value)
    assert "'alpha_module': {'reason_code': 'synthetic_input_missing', 'first_error': 'synthetic input unavailable'}" in message
    assert "'stream_module': {'reason_code': 'worker_killed_unknown', 'first_error': 'synthetic batch stopped'}" in message
    assert "'zeta_module': {'reason_code': 'synthetic_loader_failed', 'first_error': 'synthetic loader stopped'}" in message
    assert message.index("alpha_module") < message.index("stream_module") < message.index("zeta_module")
    assert "synthetic_secondary" not in message and "later error" not in message
    assert refused.value.__cause__ is lower_error

    quarantine = api._quarantine_unpublished_outputs(str(tmp_path), before, refused.value)
    receipt = json.loads((Path(quarantine) / "_publication_failed.json").read_text(encoding="utf-8"))
    assert receipt["error"] == message
    assert not (tmp_path / "_manifest.json").exists()


def test_missing_results_name_every_missing_module_in_sorted_order(tmp_path):
    with pytest.raises(ValueError) as refused:
        _publish(tmp_path, ["zeta_module", "complete_module", "alpha_module"], {
            "complete_module": {"errors": []},
        })

    assert "missing_results=['alpha_module', 'zeta_module']" in str(refused.value)
    assert "complete_module" not in str(refused.value)
    assert not (tmp_path / "_manifest.json").exists()


def test_long_first_error_is_truncated_at_a_stable_boundary(tmp_path):
    prefix = "synthetic failure " + "x" * 219
    messages = []
    for suffix in ("a" * 4000, "b" * 4000):
        with pytest.raises(ValueError) as refused:
            _publish(tmp_path, ["sample_module"], {
                "sample_module": {"reason_code": "synthetic_error", "errors": [prefix + suffix]},
            })
        messages.append(str(refused.value))

    assert f"'first_error': '{prefix}...'" in messages[0]
    assert messages[0] == messages[1]


def test_success_after_refusal_seals_the_same_module_as_a_fresh_publish(tmp_path, monkeypatch):
    module = "sample_module"
    monkeypatch.setattr(api, "EXTRACT_MODULES", {module: []})
    retry = tmp_path / "retry"
    fresh = tmp_path / "fresh"
    retry.mkdir()
    fresh.mkdir()

    with pytest.raises(ValueError, match="every requested module to finish") as refused:
        _publish(retry, [module], {module: {"errors": ["synthetic failure"]}})
    assert not (retry / "_manifest.json").exists()

    completed = {module: {"errors": []}}
    retry_seal = _publish(retry, [module], completed)
    fresh_seal = _publish(fresh, [module], completed)
    retry_bytes = Path(retry_seal["manifest"]).read_bytes()
    retry_manifest = json.loads(retry_bytes)
    fresh_manifest = json.loads(Path(fresh_seal["manifest"]).read_bytes())
    assert retry_manifest["files"] == fresh_manifest["files"]
    assert [entry["module"] for entry in retry_manifest["files"]] == [module]
    assert retry_seal["manifest_sha256"] == hashlib.sha256(retry_bytes).hexdigest()
    assert retry_seal["column_metadata_sha256"] == fresh_seal["column_metadata_sha256"]
    assert "'reason_code': 'module_extraction_failed'" in str(refused.value)
