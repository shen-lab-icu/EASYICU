import io
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.evo import propose_pi, run_round, runner

EV = dict(item_id="SYN1", check_id="c1", cause="gap", pointers=["easyicu-data.md"])
BASE = "/home/zhuhb/easyicu_dev9"
EVO_SYN = f"{BASE}/eval_design_s2432/EVO/custody"
MODES = [
    ("empty", "empty_evidence"),
    ("disallowed_path", "disallowed_path"),
    ("oversize", "diff_too_large"),
    ("model_error", "model_error"),
    ("review_reject", "review_rejected"),
]


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


@pytest.fixture(scope="module")
def base_skills(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("base") / "skills"
    m = [sys.executable, "-m", "easyicu.pi_engine.evo", "init-skills"]
    subprocess.run([*m, "--skills-dir", str(d)], check=True)
    return d


def _run_stub(skills: Path, ev, *extra: str):
    a = [sys.executable, "-m", "tools.evo.propose_pi", "--skills-root", str(skills)]
    cmd = shlex.join([*a, *extra, "--stub"])
    return run_round.command(cmd, "evidence", rows=runner.Candidate)(ev)


def test_round_trip_and_apply(base_skills: Path, tmp_path: Path) -> None:
    skills = Path(shutil.copytree(base_skills, tmp_path / "skills"))
    pack, snap = tmp_path / "pack", tmp_path / "evo-miiv31-r2019-evolve"
    (pack / "SYN1/engine").mkdir(parents=True)
    (pack / "SYN1/engine/prompt.md").write_text("Synthetic prompt.\n")
    snap.mkdir()
    rows = _run_stub(skills, EV, "--pack", str(pack), "--snapshot", str(snap))
    assert len(rows) == 1 and isinstance(rows[0], runner.Candidate)
    c = rows[0]
    assert c.diff.startswith("diff --git ") and c.failure_ids == [["SYN1", "c1"]]
    assert c.rationale and c.proposer_model and c.review_receipt
    copy = shutil.copytree(skills, tmp_path / "copy")
    cmd = ["git", "-C", str(copy), "apply", "--check"]
    assert subprocess.run(cmd, input=c.diff.encode()).returncode == 0


def test_skills_root_readonly(base_skills: Path, tmp_path: Path) -> None:
    skills = Path(shutil.copytree(base_skills, tmp_path / "skills"))
    qs = (("rev-parse", "HEAD"), ("show-ref",), ("status", "--porcelain"))
    before = tuple(_git(skills, *q) for q in qs)
    assert len(_run_stub(skills, [EV])) == 1
    assert tuple(_git(skills, *q) for q in qs) == before and before[2] == ""


@pytest.mark.parametrize(("mode", "reason"), MODES)
def test_refuse_cases(base_skills, tmp_path, monkeypatch, capsys, mode, reason):
    skills = Path(shutil.copytree(base_skills, tmp_path / "skills"))
    if mode == "disallowed_path":
        (skills / "notes.py").write_text("x = 1\n")
        _git(skills, "add", "notes.py")
        _git(skills, "-c", "user.name=T", "-c", "user.email=t@e", "commit", "-m", "a")
    ln = (skills / "easyicu-data.md").read_text().splitlines()[-1]
    specs = {
        "disallowed_path": ("notes.py", "x = 1", "x = 2"),
        "oversize": ("easyicu-data.md", ln, ln + "\n" + "a" * 4200),
        "review_reject": ("easyicu-data.md", ln, f"{ln}\nOk."),
    }
    n = [0]

    def fake(system: str, user: str, cwd: Path) -> tuple[str, str]:
        assert cwd.is_dir() and cwd.resolve() != skills.resolve()
        n[0] += 1
        if mode == "model_error":
            raise RuntimeError("boom")
        if n[0] == 1:
            p, o, nw = specs[mode]
            return json.dumps(dict(path=p, old=o, new=nw, rationale="r")), "m"
        v = "reject" if mode == "review_reject" else "accept"
        return json.dumps({"verdict": v, "reason": "ok"}), "m"

    monkeypatch.setattr(propose_pi, "_call_model", fake)
    ev = [] if mode == "empty" else [EV]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"evidence": ev})))
    flag = "--stub" if not ev else "--max=1"
    rc = propose_pi.main(["--skills-root", str(skills), flag])
    out = capsys.readouterr()
    assert rc == 0 and json.loads(out.out) == []
    assert out.err.strip() == f"refused: {reason}"


DENY_MODES = ["pack", "snapshot", "symlink", "sealed", "sealed_bare", "reg"]


def test_configured_registry_scope_denied(tmp_path, monkeypatch, capsys):
    registry = tmp_path / "configured [registry]" / "snapshots.json"
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    args = [
        "--skills-root", str(tmp_path / "skills"), "--snapshot", str(registry.parent)
    ]
    assert propose_pi.main(args) == 0
    output = capsys.readouterr()
    assert output.out.strip() == "[]"
    assert output.err.strip() == "read_scope_denied"


def _deny_run(base_skills, tmp_path, monkeypatch, capsys, *extra):
    skills = Path(shutil.copytree(base_skills, tmp_path / "skills"))
    calls = []
    monkeypatch.setattr(propose_pi, "_call_model", lambda *a: calls.append(a))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"evidence": [EV]})))
    rc = propose_pi.main(["--skills-root", str(skills), *extra, "--max=1"])
    out = capsys.readouterr()
    assert rc == 0 and json.loads(out.out) == []
    assert out.err.strip() == "read_scope_denied" and not calls


@pytest.mark.parametrize("mode", DENY_MODES)
def test_read_scope_denied(base_skills, tmp_path, monkeypatch, capsys, mode):
    pack = tmp_path / "pack"
    if mode == "symlink":
        pack.mkdir()
        os.symlink(EVO_SYN, pack / "escape")
    args = {
        "pack": ["--pack", EVO_SYN],
        "snapshot": ["--snapshot", EVO_SYN],
        "symlink": ["--pack", str(pack)],
        "sealed": ["--pack", f"{BASE}/baseline_s2432/sealed_ref_x"],
        "sealed_bare": ["--pack", str(tmp_path / "sealed_ref_bare")],
        "reg": ["--snapshot", f"{BASE}/eval_registry/x"],
    }[mode]
    _deny_run(base_skills, tmp_path, monkeypatch, capsys, *args)


@pytest.mark.parametrize("kind", ["repro", "in_root", "snapshot"])
def test_nested_dir_symlink_denied(base_skills, tmp_path, monkeypatch, capsys, kind):
    skills = Path(shutil.copytree(base_skills, tmp_path / "skills"))
    pack, snap = tmp_path / "pack", tmp_path / "snap"
    if kind == "repro":
        sec, mid = tmp_path / "build_ref_secret", tmp_path / "allowed_mid"
        [d.mkdir() for d in (sec, mid, pack)]
        secret, extra = sec / "prompt.md", ["--pack", str(pack)]
        os.symlink(sec, mid / "engine")
        os.symlink(mid, pack / "SYN1")
    elif kind == "in_root":
        secret, extra = pack / "real/engine/prompt.md", ["--pack", str(pack)]
        secret.parent.mkdir(parents=True)
        os.symlink(pack / "real", pack / "SYN1")
    else:
        tgt = tmp_path / "allowed_snap_target"
        [d.mkdir() for d in (tgt, snap)]
        secret, extra = tgt / "note.md", ["--snapshot", str(snap)]
        os.symlink(tgt, snap / "link")
    secret.write_text("SYNTHETIC_SECRET_MARKER_42\n")
    orig, reads, calls = Path.read_text, [], []

    def spy(self: Path, *a, **kw) -> str:
        t = orig(self, *a, **kw)
        if self.resolve() == secret.resolve():
            reads.append(len(t))
        return t

    monkeypatch.setattr(Path, "read_text", spy)
    monkeypatch.setattr(propose_pi, "_call_model", lambda *a: calls.append(a))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"evidence": [EV]})))
    rc = propose_pi.main(["--skills-root", str(skills), *extra, "--max=1"])
    out = capsys.readouterr()
    assert rc == 0 and json.loads(out.out) == []
    assert out.err.strip() == "read_scope_denied" and not reads and not calls


def test_p_sys_exact_verbatim_old() -> None:
    low = propose_pi.P_SYS.lower()
    assert "exact" in low and "verbatim" in low and "substring" in low


def test_hardlink_pack_denied(base_skills, tmp_path, monkeypatch, capsys) -> None:
    src, pack = tmp_path / "build_ref_syn/secret.md", tmp_path / "pack_hl"
    [d.mkdir(parents=True) for d in (src.parent, pack / "SYN1/engine")]
    src.write_text("SYNTHETIC_HARDLINK_SECRET_99\n")
    os.link(src, pack / "SYN1/engine/prompt.md")
    _deny_run(base_skills, tmp_path, monkeypatch, capsys, "--pack", str(pack))


@pytest.mark.parametrize("kind", ["new1a", "new1b", "new1d", "new2d"])
def test_root_link_or_dotdot_denied(base_skills, tmp_path, monkeypatch, capsys, kind):
    pk, sn = tmp_path / "pack_ok", tmp_path / "snap_ok"
    (pk / "SYN1/engine").mkdir(parents=True)
    (pk / "SYN1/engine/prompt.md").write_text("Synthetic.\n")
    [d.mkdir() for d in (sn, tmp_path / "sealed_ref_bare")]
    for k, t in (("p", pk), ("sealed_ref_s", pk), ("s", sn)):
        os.symlink(t, tmp_path / k)
    flag, rel = {
        "new1a": ("--pack", "p"),
        "new1b": ("--pack", "sealed_ref_s"),
        "new1d": ("--snapshot", "s"),
        "new2d": ("--pack", "sealed_ref_bare/../pack_ok"),
    }[kind]
    _deny_run(base_skills, tmp_path, monkeypatch, capsys, flag, f"{tmp_path}/{rel}")


@pytest.mark.parametrize(
    "stderr", ["missing", "empty", "review", "symlink", "fifo", "hardlink"]
)
def test_failure_evidence_excludes_stderr(
    base_skills, tmp_path, monkeypatch, capsys, stderr
):
    from easyicu.pi_engine import evo

    path = tmp_path / "codex.stderr.log"
    diagnostic = "ValueError: failed on SaffronDiagnosticError row=42.781943"
    if stderr == "review":
        path.write_text(diagnostic)
    elif stderr == "empty":
        path.touch()
    elif stderr in {"symlink", "hardlink"}:
        target = tmp_path / "synthetic_diagnostic"
        target.write_text(diagnostic)
        (path.symlink_to if stderr == "symlink" else lambda p: os.link(p, path))(target)
    elif stderr == "fifo":
        os.mkfifo(path)

    original = Path.open

    def refuse_stderr(self, *args, **kwargs):
        if self == path and stderr != "review":
            raise AssertionError("Failure evidence tried to open stderr")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse_stderr)
    (tmp_path / "meter.json").write_text('{"launch_error":')
    (tmp_path / "events.jsonl").write_text('\nnull\n{"type":"start"}\n{"type":')
    cause = evo._failure_cause(tmp_path, 1, None)
    evidence = dict(EV, cause=cause)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"evidence": evidence})))
    calls = []
    original_line = (base_skills / "easyicu-data.md").read_text().splitlines()[-1]

    def model(_system, user, _cwd):
        calls.append(json.loads(user)["evidence"])
        if len(calls) == 1:
            return json.dumps(
                dict(
                    path="easyicu-data.md",
                    old=original_line,
                    new=original_line + "\nOk.",
                    rationale="r",
                )
            ), "synthetic"
        return '{"verdict":"accept","reason":"ok"}', "synthetic"

    monkeypatch.setattr(propose_pi, "_call_model", model)
    assert propose_pi.main(["--skills-root", str(base_skills), "--max=1"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    assert calls == [[evidence], [evidence]]
    assert cause == {
        "error_class": "Refused",
        "reason": "engine_run_failed",
        "exit_code": 1,
        "last_phase": "start",
    }
