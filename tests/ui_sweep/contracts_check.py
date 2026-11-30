"""Contract and negative tests for tests/ui_sweep (not auto-collected by pytest)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.ui_sweep import checks, seed, sweep

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_JS = REPO_ROOT / "src" / "easyicu" / "webserver" / "static" / "js"


def test_screen_specs_and_desktop_viewport() -> None:
    pat = r"\bS\.([A-Za-z0-9_]+)\s*=\s*\{"
    reg = {
        m
        for p in sorted(STATIC_JS.glob("screens-*.js"))
        for m in re.findall(pat, p.read_text(encoding="utf-8", errors="ignore"))
    }
    assert reg <= {s[0].split("/")[0] for s in sweep.SCREEN_SPECS}
    win = json.loads((REPO_ROOT / "desktop/src-tauri/tauri.conf.json").read_text())[
        "app"
    ]["windows"][0]
    exp = f"{win['width']}x{win['height']}"
    assert sweep.desktop_default_viewport() == exp and exp in sweep.default_viewports()


def test_fail_closed_guards(tmp_path: Path) -> None:
    for fn, bads in (
        (seed.validate_private_dir, (None, "", "/tmp/x", "/dev/shm/x", "~/.easyicu/x")),
        (
            seed.validate_loopback_url,
            (None, "", "https://a.com", "http://0.0.0.0:80", "http://127.0.0.1:80@x"),
        ),
        (sweep.parse_viewport, (None, "", "1280", "0x800", "99999x800", "axb")),
    ):
        for b in bads:
            with pytest.raises(ValueError):
                fn(b)
    assert all(len(t) >= 80 for t in seed.LONG_PROJECT_TITLES)
    assert checks.verify_axe_bundle(None) is None
    with pytest.raises(ValueError, match="not found"):
        checks.verify_axe_bundle(tmp_path / "missing.js")
    fake = tmp_path / "fake.js"
    fake.write_text("0;")
    with pytest.raises(ValueError, match="sha256"):
        checks.verify_axe_bundle(fake)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt")
    assert sweep.desktop_default_viewport(bad_json) == "1440x940"
    link = tmp_path / "sym_probe"
    link.symlink_to(tmp_path / "nonexistent_target")
    with pytest.raises(ValueError, match="symlink"):
        seed.validate_private_dir(link)
    assert sweep._is_injected_console("status of 500", "", {"/api/catalog"})
    assert not sweep._is_injected_console("TypeError", "http://127.0.0.1/app.js", set())


def test_findings_and_positive_controls() -> None:
    ctx = {"screen": "guided", "state": "loaded", "lang": "en", "viewport": "1440x940"}
    assert checks.findings_from_fit_audit(None, ctx) == []
    it = {"el": ".h", "text": "X" * 90, "box": {"x": 1, "y": 2, "w": 3, "h": 4}}
    rows = checks.findings_from_fit_audit({"clippedText": [it]}, ctx)
    assert len(rows) == 1 and len(rows[0]["text"]) == 40
    a = {"screen": "guided", "check": "chrome_scrollbar", "selectors": ["div.gd-rail"]}
    b = {"screen": "dictionary", "check": "text_overlap", "selectors": ["span.dc-cat"]}
    b["text"] = "zhejiang_eicu / 实验室-生化"
    c = {"screen": "guided", "check": "empty_page", "selectors": ["div.gd-conv"]}
    ctrl = sweep.evaluate_positive_controls([a, b, c])
    assert all(ctrl[k]["reproduced"] for k in ("a", "b", "c"))
