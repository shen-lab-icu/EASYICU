from unittest.mock import Mock
import pytest
from tools.evo import run_round, stub_round


def test_cli_requires_a_limit(tmp_path):
    flags = "manifest work pack skills-root oracle-dir score-cmd classify-cmd propose-cmd decide-cmd"
    args = [f"--{flag}={tmp_path / flag}" for flag in flags.split()]
    pytest.raises(ValueError, run_round.main, args)
    assert not any(tmp_path.iterdir())


def test_last_query(tmp_path, monkeypatch, capsys):
    spy = Mock(wraps=stub_round.BudgetedOracle(lambda *_: (0, (0, 0)), 1, tmp_path))
    monkeypatch.setattr(stub_round, "BudgetedOracle", Mock(return_value=spy))
    monkeypatch.setattr(stub_round, "run_engine", lambda *args, **_: args[3])
    stub_round._synthetic(tmp_path, "probes")
    assert (spy.query.call_count, capsys.readouterr().out) == (1, "stop=budget\n")
