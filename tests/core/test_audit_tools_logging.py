"""Audit tools preserve their caller's logging configuration."""

from importlib.util import module_from_spec, spec_from_file_location
import logging
from pathlib import Path
import sys

import pytest

import easyicu
from tools import public_api_concept_sweep


@pytest.fixture
def caller_logging_level():
    previous = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        yield logging.INFO
    finally:
        logging.disable(previous)


def test_crossdb_import_preserves_caller_logging(monkeypatch, caller_logging_level):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("EASYICU_FORCE_INPROCESS_BATCH", "0")
    monkeypatch.setenv("EASYICU_DISABLE_AUTO_CHUNK", "0")
    path = Path(__file__).resolve().parents[2] / "scripts" / "r4_crossdb_sofa2_extract.py"
    spec = spec_from_file_location("crossdb_audit", path)
    module = module_from_spec(spec)

    spec.loader.exec_module(module)

    assert logging.root.manager.disable == caller_logging_level


def test_concept_sweep_main_preserves_caller_logging(tmp_path, monkeypatch, caller_logging_level):
    monkeypatch.setattr(public_api_concept_sweep, "_target", lambda *_: "synthetic_target")
    monkeypatch.setattr(easyicu, "load_concepts", lambda *args, **kwargs: ())

    assert public_api_concept_sweep.main([
        "--database", "synthetic_source", "--data-path", str(tmp_path),
        "--out", str(tmp_path / "report.json"), "--concepts", "synthetic_concept",
    ]) == 0
    assert logging.root.manager.disable == caller_logging_level
