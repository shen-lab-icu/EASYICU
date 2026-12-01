"""Playwright web UI sweep crawler (CLI: python -m tests.ui_sweep.sweep)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tools import web_ui_audit_routes as audit_routes

from tests.ui_sweep.checks import run_page_checks, verify_axe_bundle
from tests.ui_sweep import seed as _seed

REPO_ROOT = Path(__file__).resolve().parents[2]
TAURI_CONF = REPO_ROOT / "desktop" / "src-tauri" / "tauri.conf.json"
DEFAULT_LANGS = ("zh", "en")

_R = audit_routes.ROUTES_WITHOUT_SESSION
_A = ("empty", "loaded", "long_text", "error", "loading")
_S = ("empty", "loaded", "error", "loading")
_N = ("loaded", "long_text", "error", "loading")
_T = ("loaded", "error", "loading")
SCREEN_SPECS = (
    (audit_routes.SESSION_ROUTE, "/#guided", (*_A, "home", "first_run"), "**/api/guided/drafts/list*"),
    ("dictionary", _R["dictionary"], _A, "**/api/catalog*"),
    ("dictionary/studies", _R["dictionary/studies"], _S, "**/api/data-map*"),
    ("dictionary/tables", _R["dictionary/tables"], _S, "**/api/catalog/source-map/*"),
    ("extraction", _R["extraction"], _N, "**/api/catalog*"),
    ("patient", _R["patient"], _S, "**/api/workspaces/registry*"),
    ("cohort", _R["cohort"], _S, "**/api/workspaces/registry*"),
    ("crossdb", _R["crossdb"], _A, "**/api/workspaces/registry*"),
    ("skills", _R["skills"], _S, "**/api/capabilities*"),
    ("settings", _R["settings"], _N, "**/api/settings*"),
    ("tutorial", _R["tutorial"], _T, "**/api/help/whats-new*"),
)
_EMPTY_REG = frozenset({"dictionary/studies", "patient", "cohort", "crossdb"})


def desktop_default_viewport(conf_path: Path = TAURI_CONF) -> str:
    try:
        win = json.loads(conf_path.read_text(encoding="utf-8"))["app"]["windows"][0]
        w, h = int(win["width"]), int(win["height"])
        return f"{w}x{h}" if w > 0 and h > 0 else "1440x940"
    except Exception:
        return "1440x940"


def default_viewports() -> tuple[str, ...]:
    vps = ("1280x800", "1440x900", desktop_default_viewport(), "1024x700")
    return tuple(dict.fromkeys(vps))


def parse_viewport(spec: str | None) -> tuple[int, int]:
    parts = (spec or "").strip().lower().split("x")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"invalid viewport spec: {spec!r}")
    w, h = int(parts[0]), int(parts[1])
    if not (320 <= w <= 4096 and 320 <= h <= 4096):
        raise ValueError(f"viewport out of bounds: {spec!r}")
    return w, h


def _jroute(page: Any, glob: str, payload: Any, status: int = 200) -> None:
    b = json.dumps(payload)
    page.route(
        glob,
        lambda r: r.fulfill(status=status, content_type="application/json", body=b),
    )


def _click(page: Any, sel: str, ms: int = 250, do_settle: bool = False) -> bool:
    loc = page.locator(sel).first
    if not (loc.count() and loc.is_visible()):
        return False
    for force in (False, True):
        try:
            loc.click(force=force, timeout=2500)
            break
        except Exception:
            if force:
                return False
    if do_settle:
        audit_routes.settle(page)
    page.wait_for_timeout(ms)
    return True


def _ready_stubs(url: str) -> dict[str, Any]:
    _, pi = _seed.http_json(f"{url}/api/copilot/pi/status")
    if isinstance(pi, dict) and isinstance(pi.get("runtime"), dict):
        rt = pi["runtime"]
        rt.update(status="ready", shell_ready=True, blockers=[], provider="codex")
        rt.update(api_key_configured=True, provider_connection_verified=True)
        rt["model"] = "gpt-5.4"
    _, cx = _seed.http_json(f"{url}/api/copilot/pi/research-provider/codex/status")
    if isinstance(cx, dict) and isinstance(cx.get("auth"), dict):
        au = cx["auth"]
        au.update(session_present=True, authentication_verified=True)
        au.update(account_session_present=True, account_session_status="authenticated")
        au["account_label"] = "sweep@example.test"
    s_ok = {"ok": True, "session": {"session_id": "pi_synth_00", "messages": []}}
    m_ok = {"ok": True, "models": [{"id": "gpt-5.4"}]}
    return {
        "**/api/copilot/pi/status*": pi,
        "**/api/copilot/pi/research-provider/codex/status*": cx,
        "**/api/copilot/pi/research-provider/codex/models*": m_ok,
        "**/api/copilot/pi/sessions/pi_synth_*": s_ok,
    }


def _prepare(
    page: Any,
    spec: tuple[Any, ...],
    state: str,
    cfg: tuple[Any, ...],
    held: list[Any],
    inj: set[str],
) -> None:
    url, _, stubs, _ = cfg
    sid, path, _, glob = spec
    if sid == "guided" and state in ("home", "first_run"):
        page.route("**/*", lambda r: r.fallback() if r.request.url.startswith(url + "/") else r.abort())
        _jroute(page, "**/api/workspaces/registry*", {"sources": []})
        _jroute(page, "**/api/copilot/pi/research-provider/codex/status*", {"auth": {}})
        runtime = {"status": "setup_required"}
        if state == "home":
            runtime = {"status": "ready", "shell_ready": True, "configuration": {
                "credential_present": True, "connection_verified": True, "provider": "deepseek",
                "api_transport": "openai-completions", "model": "synthetic-model",
            }}
        _jroute(page, "**/api/copilot/pi/status*", {"runtime": runtime})
        page.goto(f"{url}{path}", wait_until="domcontentloaded")
        marker = "[data-gpi-first-question]" if state == "home" else "[data-gpi-home-provider]"
        page.locator(f".gpi-entry-compose {marker}").wait_for()
        page.locator("[data-guided-startup-shield]").wait_for(state="hidden")
        return
    if state == "error":
        inj.add(glob.replace("**", "").rstrip("*"))
        _jroute(page, glob, {"detail": "synthetic_sweep_500"}, 500)
    elif state == "loading":
        page.route(glob, lambda r: held.append(r))
    elif state == "empty" and sid in _EMPTY_REG:
        eb = (
            {"studies": []}
            if sid == "dictionary/studies"
            else {"ok": True, "sources": []}
        )
        _jroute(page, glob, eb)
    if sid == "guided" and state in ("loaded", "long_text"):
        for g, payload in stubs.items():
            _jroute(page, g, payload)
    page.goto(f"{url}{path}", wait_until="domcontentloaded")
    if state == "loading":
        page.wait_for_timeout(300)
        return
    audit_routes.settle(page)
    page.wait_for_timeout(150)
    if sid == "guided":
        c1 = _click(page, "[data-gpi-connect-continue]:visible", 200, True)
        if not c1:
            _click(page, "[data-gpi-connect-later]:visible", 200, True)
        if state in ("loaded", "long_text"):
            if _click(page, ".gd-project-picker summary:visible", 150):
                _click(page, "[data-localdraft]:visible", 700, True)
    elif sid == "dictionary" and state == "long_text":
        sel = "input[type='search']:visible, input[placeholder]:visible"
        if page.locator(sel).count():
            page.locator(sel).first.fill("crea")
            page.wait_for_timeout(200)
    elif sid in ("dictionary", "dictionary/tables", "skills") and state == "empty":
        sel = "[data-dtb-filter]:visible, [data-sk-search]:visible, input[type='search']:visible, input[placeholder]:visible"
        if page.locator(sel).count():
            page.locator(sel).first.fill("zzz_nonexistent_item_999")
            page.wait_for_timeout(150)
    elif sid == "settings" and state == "long_text":
        page.evaluate(
            "() => { const m = document.querySelector('.euh-settings-main'); if (m) m.scrollTop = 200; }"
        )
        page.wait_for_timeout(100)


def evaluate_positive_controls(findings: list[dict[str, Any]]) -> dict[str, Any]:
    hits: dict[str, list[int]] = {"a": [], "b": [], "c": []}
    a_c = ("chrome_scrollbar", "truncated_title", "horizontal_overflow")
    a_s = ("gpi-conversations-heading", "gpi-conversations-main", "gd-rail")
    for i, r in enumerate(findings):
        scr, chk = str(r.get("screen") or ""), str(r.get("check") or "")
        sels, txt = " ".join(r.get("selectors") or []), str(r.get("text") or "")
        if scr == "guided" and chk in a_c and any(t in sels for t in a_s):
            hits["a"].append(i)
        if scr == "dictionary" and chk == "text_overlap" and "zhejiang_eicu" in txt:
            if "实验室-生化" in txt or "dc-cat" in sels:
                hits["b"].append(i)
        if scr == "guided" and chk == "empty_page":
            hits["c"].append(i)
    mk = lambda v: {"reproduced": bool(v), "count": len(v), "sample_rows": v[:5]}  # noqa: E731
    return {k: mk(v) for k, v in hits.items()}


def _is_injected_console(text: str, loc: str, inj: set[str]) -> bool:
    hit = any(p in loc for p in inj)
    return bool(inj) and (hit or "status of 500" in text or "live fetch failed" in text)


def _visit(br: Any, cfg: tuple[Any, ...], job: tuple[Any, ...]) -> list[dict[str, Any]]:
    url, out, _, axe = cfg
    sp, st, lang, vp, wh = job
    vpd = {"width": wh[0], "height": wh[1]}
    ctx = br.new_context(viewport=vpd, bypass_csp=True)
    ctx.add_init_script(f"localStorage.setItem('easyicu_lang',{json.dumps(lang)});")
    page = ctx.new_page()
    ce, ne, held, inj = [], [], [], set()

    def _on_c(m: Any) -> None:
        loc = str((m.location or {}).get("url") or "")
        if m.type == "error" and not _is_injected_console(m.text, loc, inj):
            ce.append(m.text)

    def _resp(r: Any) -> None:
        if r.status >= 400 and not any(p in r.url for p in inj):
            ne.append(
                {"status": r.status, "url": r.url, "path": r.url.replace(url, "")}
            )

    page.on("console", _on_c)
    page.on("pageerror", lambda e: ce.append(str(e)))
    page.on("response", _resp)
    shot = f"shots/{sp[0].replace('/', '__')}/{st}/{lang}_{vp}.png"
    (out / shot).parent.mkdir(parents=True, exist_ok=True)
    try:
        _prepare(page, sp, st, cfg, held, inj)
        page.screenshot(path=str(out / shot), full_page=True)
        fc = dict(screen=sp[0], state=st, lang=lang, viewport=vp, screenshot=shot)
        return run_page_checks(
            page, ctx=fc, axe_path=axe, console_errors=ce, network_errors=ne
        )
    finally:
        for rt in held:
            try:
                rt.abort("aborted")
            except Exception:
                pass
        page.unroute_all(behavior="ignoreErrors")
        ctx.close()


def _write_outputs(
    out: Path, rows: list[dict[str, Any]], meta: dict[str, Any]
) -> dict[str, Any]:
    jlines = [json.dumps(r, ensure_ascii=False) for r in rows]
    (out / "findings.jsonl").write_text("\n".join(jlines) + ("\n" if jlines else ""))
    by_c = dict(sorted(Counter(r["check"] for r in rows).items()))
    by_cs: dict[str, dict[str, int]] = defaultdict(dict)
    for (c, s), n in sorted(Counter((r["check"], r["screen"]) for r in rows).items()):
        by_cs[c][s] = n
    meta.update(total_findings=len(rows), by_check=by_c, by_check_x_screen=dict(by_cs))
    meta["positive_controls"] = evaluate_positive_controls(rows)
    (out / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def run_sweep(**kwargs: Any) -> dict[str, Any]:
    t0 = time.monotonic()
    url = _seed.validate_loopback_url(kwargs.get("base_url"))
    out = _seed.validate_private_dir(kwargs.get("out_dir"), label="out_dir")
    out.mkdir(parents=True, exist_ok=True)
    axe = verify_axe_bundle(kwargs.get("axe_path"))
    vps = tuple(kwargs.get("viewports") or default_viewports())
    if len(set(vps)) != len(vps):
        raise ValueError("duplicate viewports provided")
    parsed_vps = [(vp, parse_viewport(vp)) for vp in vps]
    langs = tuple(
        str(lg).strip().lower() for lg in (kwargs.get("langs") or DEFAULT_LANGS)
    )
    if not langs or any(lg not in ("zh", "en") for lg in langs):
        raise ValueError(f"unsupported languages: {langs!r}")
    hd = kwargs.get("home_dir")
    seed_info = _seed.seed_workspace(url, hd) if hd is not None else {}
    sc, st_f = kwargs.get("screens"), kwargs.get("states")
    specs = [s for s in SCREEN_SPECS if not sc or s[0] in sc]
    if not specs:
        raise ValueError("no matching screens selected")
    cfg = (url, out, _ready_stubs(url), axe)
    from playwright.sync_api import sync_playwright

    rows: list[dict[str, Any]] = []
    pages = 0
    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        try:
            for lang in langs:
                _seed.http_json(f"{url}/api/settings", "POST", {"language": lang})
                for vp, wh in parsed_vps:
                    for sp in specs:
                        for st in (s for s in sp[2] if not st_f or s in st_f):
                            rows.extend(_visit(br, cfg, (sp, st, lang, vp, wh)))
                            pages += 1
        finally:
            br.close()
    meta: dict[str, Any] = {"total_pages": pages, "total_screenshots": pages}
    meta.update(runtime_seconds=round(time.monotonic() - t0, 2), viewports=list(vps))
    meta.update(langs=list(langs), seed=seed_info)
    return _write_outputs(out, rows, meta)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EasyICU web UI sweep crawler.")
    for f in ("--base-url", "--out-dir"):
        ap.add_argument(f, required=True)
    for f in ("--home-dir", "--axe", "--screens", "--states", "--viewports"):
        ap.add_argument(f, default=None)
    ap.add_argument("--langs", default="zh,en")
    a = ap.parse_args(argv)
    csv = lambda v: tuple(s.strip() for s in v.split(",") if s.strip()) if v else None  # noqa: E731
    kw = {"base_url": a.base_url, "out_dir": a.out_dir, "home_dir": a.home_dir}
    kw.update(axe_path=a.axe, screens=csv(a.screens), states=csv(a.states))
    kw.update(viewports=csv(a.viewports), langs=csv(a.langs) or DEFAULT_LANGS)
    print(json.dumps(run_sweep(**kw), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
