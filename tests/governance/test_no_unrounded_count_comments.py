"""Release checks for unrounded counts in source comments."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "check_unrounded_count_comments.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("count_comment_checker", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("# 1,234 stays", True),
        ("# n = 517", True),
        ("# 共 351 例", True),
        ("# 0.857 AUROC", False),
        ("# 1,230 stays", False),
        ("# version 2.1.103", False),
        ("# year 2019 patients", False),
        ("# see line 412", False),
    ],
    ids=["grouped", "sample", "chinese", "decimal", "rounded", "version", "year", "line"],
)
def test_matcher(comment, expected):
    assert load_checker().matches(comment, broad=True) is expected


def test_modes_and_exclusions():
    checker = load_checker()
    assert checker.matches("# 517 stays", broad=False)
    assert not checker.matches("# 517 unrelated to stays", broad=False)
    assert checker.matches("# 517 unrelated to stays", broad=True)
    assert not checker.matches("# https://example.test/517 patients", broad=True)
    assert not checker.matches("# port 517 patients", broad=True)
    assert not checker.matches("# patients 0.517", broad=True)


def test_comment_extractors_ignore_strings():
    checker = load_checker()
    source = '"""517 stays"""\nvalue = "517 stays"\n# 517 stays\n'
    assert len([x for _, x in checker.python_comments(source) if checker.matches(x, True)]) == 2
    source = 'const x = "// 517 stays"; // 517 stays\n/* 517 stays */\n'
    assert len([x for _, x in checker.slash_comments(source) if checker.matches(x, True)]) == 2
    source = 'x="# 517 stays" # 517 stays\n'
    assert len([x for _, x in checker.hash_comments(source) if checker.matches(x, True)]) == 1


def test_allowlist_matches_directory_boundaries():
    checker = load_checker()
    allowlist = {"baselines/": "third-party"}
    assert checker.is_allowlisted("baselines/example.py", allowlist)
    assert not checker.is_allowlisted("baselines_extra/example.py", allowlist)
