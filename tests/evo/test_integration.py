import functools
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from tools.evo import edits
from tools.evo.oracle import BudgetedOracle
from tools.evo.runner import Ledger, run_rounds, verify_ledger


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "tools.evo.stub_round", *map(str, args)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=420,
    )


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_manifest_dry_run_verifies_checksum(tmp_path):
    manifest = tmp_path / "evolve_manifest.json"
    sidecar = tmp_path / "evolve_manifest.sha256"
    manifest.write_text(
        json.dumps({"evolve": ["EVX01", "EVX02"], "thresholdout_budget": 3})
    )
    sidecar.write_text(
        f"{sha256(manifest.read_bytes()).hexdigest()}  {manifest.name}\n"
    )

    result = cli("--manifest", manifest, "--dry-run")
    assert result.returncode == 0
    assert result.stdout.split() == ["evolve_count=2", "budget=3"]
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    result = cli("--manifest", manifest, "--dry-run")
    assert result.returncode != 0
    assert not result.stdout


@pytest.mark.parametrize("rounds, reason", [(1, "max_rounds"), (3, "budget")])
def test_stub_round_receipts_and_budget(tmp_path, rounds, reason, monkeypatch, capsys):
    if rounds == 1:
        from tools.evo import stub_round

        monkeypatch.setattr(
            stub_round, "run_rounds", functools.partial(run_rounds, max_rounds=1)
        )
        stub_round._synthetic(tmp_path, "probes")
        assert capsys.readouterr().out.strip() == f"stop={reason}"
    else:
        result = cli("--stub", "--synthetic", "--work", tmp_path)
        assert result.returncode == 0
        assert result.stdout.strip() == f"stop={reason}"
    ledger_dir = tmp_path / "ledger"
    log = ledger_dir / "ledger.jsonl"
    verify_ledger(log)
    rows = read_rows(log)
    assert rows[-1]["kind"] == "stop"
    assert rows[-1]["reason"] == reason
    runs = list((tmp_path / "runs").glob("*/events.jsonl"))
    assert runs
    for events in runs:
        assert (events.parent / "pre.lock").is_file()
        assert (events.parent / "post.lock").is_file()
        assert (events.parent / "runs/0/work/receipts/run_receipt.json").is_file()
        assert (events.parent / "runs/0/meter.json").is_file()
        post = json.loads(events.with_name("post.lock").read_bytes())["sha256"]
        assert not any(path.split("/")[0] == "runs" for path in post)

    for number in range(1, rounds + 1):
        kinds = [row["kind"] for row in rows if row["round"] == number]
        kinds = [kind for kind in kinds if kind != "run_started"]
        assert kinds[:2] == ["baseline", "failure_selected"]
        assert kinds.count("probe") >= 2
        assert (
            kinds.count("bundle")
            == kinds.count("oracle_query")
            == kinds.count("promote")
            == 1
        )
    assert all(
        row.get("seed_honoured") is False
        for row in rows
        if row["kind"] in {"baseline", "probe"}
    )

    queries = read_rows(tmp_path / "oracle_private" / "queries.jsonl")
    receipts = [row["receipt"] for row in rows if row["kind"] == "oracle_query"]
    assert len(queries) == len(receipts) == rounds
    receipt_keys = {"receipt_id", "accept", "query_index", "budget_left"}
    for index, (query, receipt) in enumerate(zip(queries, receipts, strict=True), 1):
        assert set(receipt) == receipt_keys
        assert query["budget"] == 3
        assert receipt["query_index"] == query["query_index"] == index
        assert receipt["budget_left"] == query["budget"] - index
        assert all(receipt[key] == query[key] for key in ("receipt_id", "accept"))
    for path in ledger_dir.rglob("*"):
        if path.is_file():
            for line in path.read_text().splitlines():
                if line.startswith("{"):
                    json.loads(line, object_hook=check_public_keys)


def check_public_keys(obj):
    assert all(not key.lower().startswith(("delta", "ci")) for key in obj)
    return obj


def catalog_case(tmp_path, catalog, max_catalog_bytes, run, score):
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "alpha.md").write_text("alpha\n")
    root = tmp_path / "root"
    edits.init_root(skills, None, root)
    # Capture the signature before applying the runner's catalog size policy.
    allow = [entry["path"] for entry in edits.inventory(root)]
    signing_applier = edits.GitApplier(allow, catalog=(catalog, catalog.stat().st_size))
    signed_manifest = signing_applier.manifest(root)
    applier = edits.GitApplier(allow, catalog=(catalog, max_catalog_bytes))
    private = tmp_path / "oracle_private"
    oracle = BudgetedOracle(lambda *_: pytest.fail("unexpected query"), 3, private)
    log = tmp_path / "ledger.jsonl"
    result = run_rounds(
        root,
        {item: tmp_path / item for item in ("EVX01", "EVX02")},
        run=run,
        score=score,
        classify=lambda *_: "unresolvable",
        probes=lambda *_: pytest.fail("unexpected probe"),
        propose=lambda *_: pytest.fail("unexpected proposal"),
        applier=applier,
        oracle=oracle,
        work_dir=tmp_path / "rounds",
        ledger=Ledger(log),
        signed_manifest=signed_manifest,
        stub=True,
    )
    verify_ledger(log)
    return result, private


@pytest.mark.parametrize("timing", ["between", "during"])
def test_catalog_change_stops_before_next_run(tmp_path, timing):
    catalog = tmp_path / "tool_catalog.json"
    catalog.write_bytes(b"[]")
    runs = []
    scores = []

    def run(item, _root, _task, out):
        runs.append(item)
        if timing == "during":
            catalog.write_bytes(b"{}")
        return out

    def score(out):
        scores.append(out)
        catalog.write_bytes(b"{}")
        return {}

    result, private = catalog_case(
        tmp_path, catalog, catalog.stat().st_size, run, score
    )
    assert len(runs) == 1
    assert len(scores) == (1 if timing == "between" else 0)
    assert result.stop_reason == "integrity"
    assert not (private / "queries.jsonl").exists()


def test_catalog_size_limit_is_enforced(tmp_path):
    catalog = tmp_path / "tool_catalog.json"
    catalog.write_bytes(b"[]")

    def unexpected(*_):
        pytest.fail("oversized catalog reached the evaluator")

    result, private = catalog_case(
        tmp_path, catalog, catalog.stat().st_size - 1, unexpected, unexpected
    )
    assert result.stop_reason == "integrity"
    assert not (private / "queries.jsonl").exists()
