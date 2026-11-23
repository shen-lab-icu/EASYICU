import json


FIRST = "a" * 64
SECOND = "b" * 64
BASE = "1111111"
NEXT = "2222222"
LATER = "3333333"
LAST = "4444444"
EDITORIAL = "MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE"
INTEGRITY = "MANUSCRIPT_UNVERIFIED_EVIDENCE"


def _replay(tmp_path, commit, unit, records):
    path = tmp_path / f"{commit}.json"
    path.write_text(json.dumps({
        "schema_version": "easyicu.manuscript_gate_replay/1",
        "runs": [
            {"run_id": record, "blocking_reasons": [
                {"code": code, "class": "editorial", "module": f"owner_{index}"}
                for index, code in enumerate(codes)
            ]}
            for record, codes in records.items()
        ],
    }), encoding="utf-8")
    return ["--replay", commit, unit, str(path)]


def _run(*replays):
    from tools.replay_gate_code_diff import main

    return main([argument for replay in replays for argument in replay])


def test_code_moving_between_records_appears_and_disappears(tmp_path, capsys):
    before = _replay(tmp_path, BASE, "-", {FIRST: [EDITORIAL, EDITORIAL], SECOND: []})
    after = _replay(tmp_path, NEXT, "C78", {FIRST: [], SECOND: [EDITORIAL, EDITORIAL]})

    _run(before, after)

    assert capsys.readouterr().out.splitlines()[2:] == [
        f"| {EDITORIAL} | editorial | appeared | 1 | {NEXT} | C78 |",
        f"| {EDITORIAL} | editorial | disappeared | 1 | {NEXT} | C78 |",
    ]


def test_each_record_direction_is_attributed_to_its_first_change(tmp_path, capsys):
    before = _replay(tmp_path, BASE, "-", {FIRST: [], SECOND: []})
    first_change = _replay(tmp_path, NEXT, "C78", {FIRST: [EDITORIAL], SECOND: []})
    reversal = _replay(tmp_path, LATER, "C79", {FIRST: [], SECOND: []})
    both_present = _replay(tmp_path, LAST, "C80+C81", {FIRST: [EDITORIAL], SECOND: [EDITORIAL]})

    _run(before, first_change, reversal, both_present)

    appeared = [line for line in capsys.readouterr().out.splitlines() if "| appeared |" in line]
    assert appeared == [
        f"| {EDITORIAL} | editorial | appeared | 1 | {NEXT} | C78 |",
        f"| {EDITORIAL} | editorial | appeared | 1 | {LAST} | C80+C81 |",
    ]


def test_integrity_appearance_exits_one_and_lists_opaque_id(tmp_path, capsys):
    before = _replay(tmp_path, BASE, "-", {FIRST: [], SECOND: []})
    after = _replay(tmp_path, NEXT, "C78", {FIRST: [INTEGRITY], SECOND: []})

    assert _run(before, after) == 1
    output = capsys.readouterr().out
    assert f"| {INTEGRITY} | integrity | appeared | 1 | {NEXT} | C78 |" in output
    assert f"- {NEXT} (C78), appeared integrity {INTEGRITY}: {FIRST}" in output
    assert SECOND not in output


def test_editorial_only_change_exits_zero(tmp_path):
    before = _replay(tmp_path, BASE, "-", {FIRST: [INTEGRITY]})
    after = _replay(tmp_path, NEXT, "C78", {FIRST: [INTEGRITY, EDITORIAL]})

    assert _run(before, after) == 0


def test_unattributed_disappearance_lists_opaque_id(tmp_path, capsys):
    before = _replay(tmp_path, BASE, "-", {FIRST: [INTEGRITY]})
    after = _replay(tmp_path, NEXT, "-", {FIRST: []})

    assert _run(before, after) == 0
    assert f"- {NEXT} (unmapped), disappeared unmapped {INTEGRITY}: {FIRST}" in capsys.readouterr().out


def test_mismatched_corpora_fail_closed(tmp_path, capsys):
    before = _replay(tmp_path, BASE, "-", {FIRST: []})
    after = _replay(tmp_path, NEXT, "C78", {FIRST: [], SECOND: []})

    assert _run(before, after) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == "Replay inputs must contain the same corpus records.\n"


def test_nonopaque_record_id_is_rejected_without_echo(tmp_path, capsys):
    before = _replay(tmp_path, BASE, "-", {"private/path": []})
    after = _replay(tmp_path, NEXT, "C78", {"private/path": [INTEGRITY]})

    assert _run(before, after) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == "Invalid replay record ID.\n"
