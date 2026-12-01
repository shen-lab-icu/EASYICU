"""X228: method readers that take a raw table_path refuse identifier-shaped table names before opening (synthetic)."""

from types import SimpleNamespace

import pytest

from easyicu.pi_engine.methods_ext import m_d_dynamic_prediction as md
from easyicu.pi_engine.methods_ext import m_p_longitudinal as mp
from easyicu.pi_engine.methods_ext import m_x156r_sensitivity as mx

NAME = "tables/mycaseid123.parquet"


@pytest.fixture
def no_open(monkeypatch):
    def opened(*_args, **_kwargs):
        raise RuntimeError("table opened")

    monkeypatch.setattr(md, "_open_artifact", opened)
    for module in (mp, mx):
        monkeypatch.setattr(module, "SecureDirectory", opened)


def test_dynamic_prediction_refuses_before_open(tmp_path, no_open):
    with pytest.raises(ValueError, match="non-identifying name"):
        md._read(SimpleNamespace(workspace=tmp_path), {"builder_definitions": []}, NAME, ["y"])


def test_longitudinal_refuses_before_open(tmp_path, no_open):
    params = SimpleNamespace(table_path=NAME, identity_column="group", time_column="t", outcome_column="y", covariates=[])
    with pytest.raises(ValueError):
        mp._read_panel(SimpleNamespace(workspace=tmp_path), params)


def test_sensitivity_refuses_before_open(tmp_path, no_open):
    with pytest.raises(mx.pi._MethodError):
        mx._rows(SimpleNamespace(workspace=tmp_path), SimpleNamespace(table_path=NAME), ["y"])
