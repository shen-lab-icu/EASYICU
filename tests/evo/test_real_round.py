import json
import runpy
import shlex
import sys
from hashlib import sha256

import pytest

from easyicu.pi_engine.evo import Refused, read_task
from tools.evo import locks, runner, stub_round
from tools.evo.edits import init_root

ITEMS = ("EVX01", "EVX02")
STUDY = dict(snapshot_id="fake", database="miiv", check_ids=["check"])
SPEC = dict(seed=0, studies={"study": STUDY})
INVALID = dict(seed=0, studies={"study": dict(STUDY, data_root=None)})


def pack_at(tmp, fault=""):
    pack = tmp / "pack"
    paths = ["EVX01", "EVX01/p1", "EVX01/p2", "EVX02"]
    pairs = [[path, "check"] for path in paths]
    if fault == "duplicate":
        pairs[1] = pairs[0]
    if fault == "paper":
        pairs[3][0] = "EVX01/p3"
    if fault == "original":
        pairs[0][1] = "other"
    for path in {*paths, pairs[3][0]}:
        engine = pack / path / "engine"
        engine.mkdir(parents=True)
        task = INVALID if fault == "data_root" else SPEC
        (engine / "task.json").write_text(json.dumps(task))
        (engine / "prompt.md").write_text("Synthetic.")
    (pack / "EVX01/probes.json").write_text(json.dumps({"check": pairs}))
    return pack


@pytest.mark.parametrize("fault", "duplicate paper original link data_root".split())
def test_pack(tmp_path, fault):
    from tools.evo.run_round import build_packs

    pack = pack_at(tmp_path, fault)
    tasks = {item: tmp_path / "tasks" / item for item in ITEMS}
    if fault == "link":
        prompt = pack / "EVX01/engine/prompt.md"
        prompt.unlink()
        prompt.symlink_to(pack / "EVX02/engine/prompt.md")
    if fault == "data_root":
        with pytest.raises(Refused, match="invalid_task"):
            read_task(pack / "EVX01/engine", stub=False)
    with pytest.raises(RuntimeError):
        build_packs(pack, tasks)


@pytest.mark.parametrize("fault", "denied work pack link unknown good 0 1 cap".split())
def test_cli(tmp_path, monkeypatch, fault):
    from tools.evo import run_round

    pack, work, root = pack_at(tmp_path), tmp_path / "work", tmp_path / "root"
    oracle = {"work": work, "pack": pack}.get(fault, tmp_path) / "oracle"
    oracle.mkdir(mode=0o700, parents=True)
    if fault == "link":
        (tmp_path / "link").symlink_to(oracle, target_is_directory=True)
        oracle = tmp_path / "link"
    denied = ["EVX01" if fault == "denied" else "EVX03"]
    manifest = tmp_path / "evolve_manifest.json"
    data = dict(evolve=ITEMS, thresholdout_budget=1, denied_to_EVO=denied)
    data["thresholdout_budget"] += int(fault == "cap")
    raw = json.dumps(data).encode()
    manifest.write_bytes(raw)
    manifest.with_suffix(".sha256").write_text(sha256(raw).hexdigest())
    fake = tmp_path / "fake commands.py"
    fake.write_text(r"""import json, sys
p = json.load(sys.stdin)
diff = "diff --git a/skills/test.md b/skills/test.md\n--- a/skills/test.md\n+++ b/skills/test.md\n@@ -1 +1 @@\n-old\n+fixed\n"
edit = dict(diff=diff, failure_ids=[["EVX01", "check"]], rationale="fake", proposer_model="fake")
hooks = {
    "score": lambda: {"check": open(p["out_dir"] + "/test.md").read() == "fixed\n"},
    "classify": lambda: dict(cause="window", signoff_id=p["item_id"] + p["check_id"] + p["out_dir"]),
    "propose": lambda: [dict(edit, review_receipt=""), dict(edit, review_receipt=p["evidence"]["cause"])],
    "decide": lambda: [float(p["incumbent"] != p["candidate"]), [-1, 2]],
}
json.dump(hooks[sys.argv[1]](), sys.stdout)
""")
    paths = dict(manifest=manifest, work=work, pack=pack)
    paths.update({"skills-root": root, "oracle-dir": oracle})
    args = [word for name, path in paths.items() for word in (f"--{name}", str(path))]
    for hook in ("score", "classify", "propose", "decide"):
        args.extend((f"--{hook}-cmd", shlex.join([sys.executable, str(fake), hook])))
    args.extend(["--max-rounds", "1" if fault == "cap" else "4"])
    if fault == "unknown":
        assert set(run_round.parser()._option_string_actions) == set(args[::2])
        args.append("--unknown")
    stop_reasons = {"0": "budget", "1": "isolation"}
    if fault not in {"good", "cap"} and fault not in stop_reasons:
        error = ValueError if fault == "unknown" else locks.IntegrityError
        match = {"denied": "manifest denied", "unknown": None}.get(fault, "custody")
        with pytest.raises(error, match=match):
            run_round.main(args)
        return

    def engine(item, skills, task, out):
        keys = read_task(task / "engine", stub=False).studies
        assert item in ITEMS and keys
        out.mkdir(parents=True, exist_ok=True)
        (out / "pre.lock").write_text(json.dumps({"studies": dict.fromkeys(keys, row)}))
        (out / "test.md").write_bytes((skills / "skills" / "test.md").read_bytes())
        return out

    row = dict(snapshot_id="synthetic", role="evolve")
    row.update(registry_entry_sha256="a" * 64, manifest_sha256="b" * 64)
    monkeypatch.setattr(stub_round, "run_engine", engine)
    source = tmp_path / "source"
    source.mkdir()
    (source / "test.md").write_text("old\n")
    init_root(source, None, root)
    fields = "sent_system_sha256 sent_system_bytes pre_lock_sha256 post_lock_sha256"
    receipt = dict.fromkeys(fields.split(), "fake")
    monkeypatch.setattr(locks, "run_audit", lambda _: receipt)
    if fault in stop_reasons:
        monkeypatch.setattr(sys, "argv", [run_round.__file__, *args])
        result = runner.RoundResult("synthetic", stop_reasons[fault])
        monkeypatch.setattr(runner, "run_rounds", lambda *args, **kwargs: result)
        with pytest.raises(SystemExit) as caught:
            runpy.run_path(run_round.__file__, run_name="__main__")
        assert caught.value.code == int(fault)
        return
    run_round.main(args)
    ledger = work / "ledger/ledger.jsonl"
    runner.verify_ledger(ledger)
    entries = list(map(json.loads, ledger.read_text().splitlines()))
    assert [row["kind"] for row in entries].count("baseline") == 1
    rows = {row["kind"]: row for row in entries}
    kinds = "run_started run baseline failure_selected candidate reject probe bundle oracle_query promote stop"
    assert set(rows) == set(kinds.split())
    assert receipt.items() <= rows["run"].items()
    for studies in (entry["studies"] for entry in entries if entry["kind"] == "run"):
        assert studies and all(value == row for value in studies.values())
    assert rows["oracle_query"]["receipt"]["budget_left"] == int(fault == "cap")
    assert rows["stop"]["reason"] == ("max_rounds" if fault == "cap" else "budget")
