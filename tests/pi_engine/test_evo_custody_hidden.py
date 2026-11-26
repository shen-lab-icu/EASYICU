import shutil
from pathlib import Path

import pytest
import sandbox_pi

EVO = str(Path(sandbox_pi.PROJECT) / "eval_design_s2432/EVO")


def test_evo_custody_is_a_hidden_target_for_agent_and_compute():
    # S2860/S2865: every engine launch must self-test that EVO/ (custody, src, oracle) is not visible.
    assert EVO in sandbox_pi.target_paths()
    assert EVO in sandbox_pi.compute_hidden_paths()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_agent_namespace_does_not_expose_evo(tmp_path):
    visible = tmp_path / "eval_design_s2432/EVO"
    visible.mkdir(parents=True)
    exposing = [*sandbox_pi.base(), "--ro-bind", str(tmp_path), str(tmp_path)]
    assert sandbox_pi.leak_probe(exposing, [str(visible)]) is False
    assert sandbox_pi.leak_probe(sandbox_pi.base(), [EVO]) is True
