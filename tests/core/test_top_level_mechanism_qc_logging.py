"""Logging contract for callers of the mechanism QC tool."""

import logging
import sys

import pandas as pd

from tools import build_top_level_mechanism_qc as tool


def test_skip_smoke_preserves_caller_logger_level(tmp_path, monkeypatch, caplog):
    logger = logging.getLogger("easyicu")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    monkeypatch.setattr(sys, "argv", [tool.__file__, "--skip-smoke", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(tool, "load_concept_dictionary", dict)
    monkeypatch.setattr(tool, "check_readiness", pd.DataFrame)
    monkeypatch.setattr(
        tool,
        "build_support_matrix",
        lambda _: pd.DataFrame({"dictionary_supported": [True]}),
    )

    assert tool.main() == 0
    assert logger.level == logging.DEBUG
