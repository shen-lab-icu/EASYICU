import os
from pathlib import Path

import pytest

from tests.ui_sweep import gate, ledger, report, seed, sweep

BASELINE = Path(__file__).with_name("baseline.json")


@pytest.fixture
def capture(tmp_path):
    shot = "shots/dictionary/loaded/en_1280x800.png"
    image = tmp_path / shot
    image.parent.mkdir(parents=True)
    image.write_bytes(bytes.fromhex("89504e470d0a1a0a0000000d494844520000050000000320"))
    row = dict(
        screen="dictionary",
        state="loaded",
        lang="en",
        viewport="1280x800",
        screenshot=shot,
        check="text_overlap",
        severity="error",
        selectors=["#row-10", "div > .label:nth-child(2)"],
    )
    args = ["--sweep-dir", str(tmp_path), "--baseline", str(tmp_path / "baseline.json")]
    meta = dict(
        langs=["en"], viewports=["1280x800"], total_pages=1, total_screenshots=1
    )

    def save(*rows):
        sweep._write_outputs(tmp_path, list(rows), meta)

    return row, args, save


def test_clusters_and_gate(capture):
    row, args, save = capture
    same = dict(row, selectors=["div>.label:nth-child(7)", "#row-50"])
    axe = dict(
        row,
        check="axe_violation",
        severity="serious",
        selectors=["label[title='Long label']"],
    )
    assert list(ledger.clusters([row, same]).values()) == [[row, same]]
    save(row, same, axe)
    assert gate.main([*args, "--write-baseline"]) == 0
    assert list(gate.load_baseline(Path(args[-1])).values()) == [2]
    save(same)
    assert gate.main(args) == 0
    save(dict(row, selectors=[".new-overlap"]))
    assert gate.main(args) == 1
    save(dict(axe, severity="critical"))
    assert gate.main(args) == 1
    save()
    assert gate.main(args) == 0


@pytest.mark.parametrize(
    ("old_id", "new_id"),
    [
        ("pi_synth_93231878cb40", "pi_synth_abcd9876fedc"),
        ("draft_93231878cb40", "draft_abcd9876fedc"),
        ("a3f09b13c4d5", "b4e18c24d5f6"),
        ("abcdefabcdef", "fedcbafedcba"),
        (
            "550e8400-e29b-41d4-a716-446655440000",
            "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        ),
        ("12345", "67890"),
        ("node_0xz9", "node_0xq7"),
        ("pi_synth_alpha", "pi_synth_beta"),
    ],
)
def test_reseeded_ids_keep_ledger_and_gate(
    capture, monkeypatch, capsys, old_id, new_id
):
    row, args, save = capture
    old = dict(row, selectors=[f"div#{old_id}.component", f"[id='{old_id}']"])
    new = dict(row, selectors=[f"div#{new_id}.component", f"[id='{new_id}']"])
    assert list(ledger.clusters([old])) == list(ledger.clusters([new]))
    save(old)
    assert gate.main([*args, "--write-baseline"]) == 0
    monkeypatch.setattr("sys.argv", ["ui-export", *args[:2]])
    ledger.main()
    old_issue = capsys.readouterr().out.split(" | ")[0]
    save(new)
    ledger.main()
    assert capsys.readouterr().out.split(" | ")[0] == old_issue
    assert gate.main(args) == 0
    save(dict(row, selectors=[f"div#{new_id}.different-component"]))
    assert gate.main(args) == 1


def test_stable_named_ids_remain_distinct():
    assert ledger.normalize("div#settings.panel") == "div#settings.panel"
    assert ledger.normalize("div#settings.panel") != ledger.normalize(
        "div#tutorial.panel"
    )


def test_designed_ids_with_digits_stay_distinct():
    # rvlduisweep2/rvlduifix2: sofa2 and news2 are designed ids, not generated.
    assert ledger.normalize("section#sofa2.panel") == "section#sofa2.panel"
    assert ledger.normalize("section#sofa2.panel") != ledger.normalize(
        "section#news2.panel"
    )
    for generated in (
        "li#pi_synth_07.row",
        "li#draft_93231878cb40.row",
        "li#row-1a2b3c4d5e6f.row",
        "li#x-123e4567-e89b-12d3-a456-426614174000.row",
        "li#item20261130.row",
    ):
        assert ledger.normalize(generated) == "li#*.row", generated


@pytest.mark.parametrize(
    "payload",
    ["", "null", "[", '[["dictionary","text_overlap",".a",true]]'],
)
def test_invalid_baseline(capture, payload):
    _, args, save = capture
    save()
    Path(args[-1]).write_text(payload)
    with pytest.raises(SystemExit, match="2"):
        gate.main(args)


def test_exports_and_incomplete_sweep(capture, tmp_path, monkeypatch, capsys):
    row, args, save = capture
    row.update(boxes=[dict(x=-8, y=8, w=20, h=16)], text="synthetic snippet")
    save(row)
    monkeypatch.setattr("sys.argv", ["ui-export", *args[:2]])
    ledger.main()
    assert " | P1 | lane E | dictionary | open | " in capsys.readouterr().out
    report.main()
    html = (tmp_path / "report.html").read_text()
    assert 'loading="lazy"' in html and "left:0.00000%" in html
    assert row["text"] not in html
    (tmp_path / "findings.jsonl").write_text("{")
    with pytest.raises(SystemExit, match="2"):
        gate.main([*args, "--write-baseline"])
    assert not Path(args[-1]).exists()


@pytest.mark.requires_web_server
def test_live_sweep_gate(tmp_path):
    base = seed.validate_loopback_url(os.environ["EASYICU_WEB_AUDIT_BASE"])
    _, settings = seed.http_json(f"{base}/api/settings")
    sweep.run_sweep(
        base_url=base,
        out_dir=tmp_path,
        screens=("dictionary",),
        states=("long_text",),
        langs=(settings["language"],),
        viewports=("1280x800",),
        axe_path=os.environ.get("EASYICU_WEB_AUDIT_AXE"),
    )
    args = ["--sweep-dir", str(tmp_path), "--baseline", str(BASELINE.resolve())]
    assert gate.main(args) == 0
