"""Automated DOM, audit_web_fit, console/network, and axe-core checks."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from tools import audit_web_fit

AXE_EXPECTED_SHA256 = "29348999450cdf2849a8e70b7912fc2da85a849da39c0d0d5394f51d4a9ed95c"
AXE_KEEP_IMPACTS = frozenset({"serious", "critical"})
MAX_UI_TEXT_LEN = 40

SWEEP_DOM_JS = r"""(opts) => {
  const vw = innerWidth, vh = innerHeight, doc = document.documentElement, maxOv = (opts && opts.maxOverlaps) || 35, isLoad = Boolean(opts && opts.isLoading);
  const clean = (s) => String(s || '').replace(/\s+/g, ' ').trim(), short = (s) => clean(s).slice(0, 40);
  const boxOf = (r) => ({ x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height) });
  const selOf = (el) => !el || !el.tagName ? '' : el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (typeof el.className === 'string' ? el.className.trim().split(/\s+/).filter(Boolean).slice(0, 2).map((c) => '.' + c).join('') : '');
  const isSr = (el) => { for (let c = el; c && c.nodeType === 1; c = c.parentElement) if (c.hidden || (typeof c.className === 'string' && /\b(sr-only|shell-sr-only)\b/.test(c.className))) return true; const d = el.closest('details:not([open])'); return Boolean(d && !el.closest('summary')); };
  const visRect = (el) => {
    const st = getComputedStyle(el), r = el.getBoundingClientRect();
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0 || r.width <= 0.5 || r.height <= 0.5 || (r.width <= 1 && r.height <= 1 && (st.overflow === 'hidden' || st.clip !== 'auto'))) return null;
    let l = r.left, t = r.top, ri = r.right, b = r.bottom;
    for (let p = el.parentElement; p && p !== doc; p = p.parentElement) {
      const pst = getComputedStyle(p); if (pst.display === 'none' || pst.visibility === 'hidden' || parseFloat(pst.opacity) === 0) return null;
      if (/(hidden|clip|scroll|auto)/.test(pst.overflow + ' ' + pst.overflowX + ' ' + pst.overflowY)) { const pr = p.getBoundingClientRect(); l = Math.max(l, pr.left); t = Math.max(t, pr.top); ri = Math.min(ri, pr.right); b = Math.min(b, pr.bottom); if (ri <= l + 0.5 || b <= t + 0.5) return null; }
    }
    return { left: l, top: t, right: ri, bottom: b, width: ri - l, height: b - t };
  };
  const layerOf = (el) => el.closest('[role="dialog"], .modal, [data-gpi-connect-backdrop], [data-guided-startup-shield]'), leaves = [];
  for (const el of document.querySelectorAll('*')) {
    if (el.closest('svg, select, option, script, style, noscript') || isSr(el) || !Array.from(el.childNodes).some((n) => n.nodeType === 3 && n.textContent && n.textContent.trim())) continue;
    const vr = visRect(el); if (vr) leaves.push({ el, vr, layer: layerOf(el), text: short(el.textContent) });
  }
  const overlaps = [], seen = new Set();
  for (let i = 0; i < leaves.length && overlaps.length < maxOv; i++) for (let j = i + 1; j < leaves.length && overlaps.length < maxOv; j++) {
    const a = leaves[i], b = leaves[j]; if (a.layer !== b.layer || a.el.contains(b.el) || b.el.contains(a.el)) continue;
    const ix = Math.min(a.vr.right, b.vr.right) - Math.max(a.vr.left, b.vr.left), iy = Math.min(a.vr.bottom, b.vr.bottom) - Math.max(a.vr.top, b.vr.top);
    if (ix > 0 && iy > 0 && ix * iy >= 4) { const sig = `${selOf(a.el)}|${selOf(b.el)}|${a.text.slice(0, 18)}|${b.text.slice(0, 18)}`; if (!seen.has(sig)) { seen.add(sig); overlaps.push({ selectors: [selOf(a.el), selOf(b.el)], boxes: [boxOf(a.vr), boxOf(b.vr)], text: short(`${a.text} / ${b.text}`) }); } }
  }
  const hOverflows = [], truncatedTitles = [], chromeScrollbars = [], outsideViewport = [];
  if (doc.scrollWidth > doc.clientWidth + 1) hOverflows.push({ selectors: ['html'], boxes: [{ x: 0, y: 0, w: doc.scrollWidth, h: doc.clientHeight }], text: short(`scrollW=${doc.scrollWidth}>${doc.clientWidth}`) });
  const okS = '.dst-scroll, .dtb-scroll, pre, code, .table-wrap, .code-block', chrS = '.gd-rail, .gpi-global-nav, .gpi-conversations-main, .gpi-conversations, .gpi-conversations-heading, .eudata-rail, .euh-rail, header, .gpi-head';
  for (const el of document.querySelectorAll('section, div, aside, nav, header, main, ul, table')) {
    if (hOverflows.length >= 25 || isSr(el)) continue; const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if (r.width <= 1 || r.height <= 1 || st.display === 'none' || st.visibility === 'hidden' || el.scrollWidth <= el.clientWidth + 1 || ((st.overflowX === 'hidden' || st.overflowX === 'clip') && st.textOverflow === 'ellipsis')) continue;
    if (!(el.closest(chrS) || el.matches(chrS)) && /(auto|scroll)/.test(st.overflowX) && el.matches(okS)) continue;
    hOverflows.push({ selectors: [selOf(el)], boxes: [boxOf(r)], text: short(el.innerText || `${el.scrollWidth}>${el.clientWidth}`) });
  }
  for (const el of document.querySelectorAll('h1, h2, h3, h4, .gpi-conversations-heading, .gpi-conversations-heading strong, .gd-rail-heading, .gd-project-heading, .gpi-head-title, .euh-title')) {
    if (truncatedTitles.length >= 20 || isSr(el)) continue; const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if (r.width > 1 && r.height > 1 && st.display !== 'none' && st.visibility !== 'hidden' && el.scrollWidth > el.clientWidth + 1) truncatedTitles.push({ selectors: [selOf(el)], boxes: [boxOf(r)], text: short(el.innerText || el.textContent) });
  }
  for (const el of document.querySelectorAll(chrS)) {
    if (isSr(el)) continue; const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if (r.width <= 1 || r.height <= 1 || st.display === 'none' || st.visibility === 'hidden') continue;
    const hasV = el.matches('.gd-rail, .gpi-global-nav, .gpi-conversations-heading, header, .gpi-head') && el.scrollHeight > el.clientHeight + 1 && /(auto|scroll)/.test(st.overflowY);
    if (el.scrollWidth > el.clientWidth + 1 || hasV) chromeScrollbars.push({ selectors: [selOf(el)], boxes: [boxOf(r)], text: short(el.innerText || `${el.scrollWidth}x${el.scrollHeight}`) });
  }
  const maxX = Math.max(vw, doc.scrollWidth);
  for (const el of document.querySelectorAll('button, a, input, select, textarea, h1, h2, h3')) {
    if (outsideViewport.length >= 20 || isSr(el)) continue; const vr = visRect(el);
    if (vr && (vr.right < 0 || vr.bottom < 0 || vr.left >= maxX)) outsideViewport.push({ selectors: [selOf(el)], boxes: [boxOf(vr)], text: short(el.innerText || el.getAttribute('aria-label') || el.tagName) });
  }
  let emptyPage = null;
  if (!isLoad) {
    const m = document.querySelector('.gd-conv, .eudata-main, .eusk-main, .euh-settings-main, .euh-help-main, main, #app'), txt = m ? clean(m.innerText) : clean(document.body.innerText);
    const ctrls = m ? Array.from(m.querySelectorAll('button, input, textarea, select, a')).filter((e) => Boolean(visRect(e))).length : 0;
    if (txt.length < 10 && ctrls === 0) emptyPage = { selectors: [m ? selOf(m) : 'body'], boxes: [boxOf(m ? m.getBoundingClientRect() : { left: 0, top: 0, width: vw, height: vh })], text: short(txt || '(empty main region)') };
  }
  return { overlaps, hOverflows, truncatedTitles, chromeScrollbars, outsideViewport, emptyPage };
}"""

_FIT_MAP = (
    ("clippedText", "clipped_text"),
    ("textUnderControl", "text_overlap"),
    ("covered", "clipped_text"),
    ("floatingOutside", "outside_viewport"),
)
_DOM_MAP = (
    ("overlaps", "text_overlap", "error"),
    ("hOverflows", "horizontal_overflow", "error"),
    ("truncatedTitles", "truncated_title", "warning"),
    ("chromeScrollbars", "chrome_scrollbar", "error"),
    ("outsideViewport", "outside_viewport", "error"),
)


def short_ui_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:MAX_UI_TEXT_LEN]


def verify_axe_bundle(axe_path: Path | str | None) -> Path | None:
    if axe_path is None or not str(axe_path).strip():
        return None
    path = Path(str(axe_path).strip())
    if not path.is_file():
        raise ValueError(f"axe bundle not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != AXE_EXPECTED_SHA256:
        raise ValueError(f"axe sha256 mismatch: {digest}")
    return path


def make_finding(
    ctx: dict[str, str],
    check: str,
    sels: list[str],
    boxes: list[Any],
    text: str,
    sev: str = "error",
) -> dict[str, Any]:
    cs = [str(s)[:80] for s in sels if str(s).strip()][:5]
    row: dict[str, Any] = dict(ctx, check=check, severity=sev, selectors=cs)
    row.update(boxes=boxes[:5], text=short_ui_text(text))
    return row


def findings_from_fit_audit(fit: Any, ctx: dict[str, str]) -> list[dict[str, Any]]:
    if not isinstance(fit, dict):
        return []
    rows: list[dict[str, Any]] = []
    for key, chk in _FIT_MAP:
        for it in (fit.get(key) or [])[:25]:
            if isinstance(it, dict):
                b = it.get("box") or it.get("rect")
                s = str(it.get("el") or it.get("control") or key)
                t = str(it.get("text") or it.get("label") or key)
                rows.append(
                    make_finding(ctx, chk, [s], [b] if isinstance(b, dict) else [], t)
                )
    return rows


def run_page_checks(
    page: Any,
    *,
    ctx: dict[str, str],
    axe_path: Path | None = None,
    console_errors: list[str] | None = None,
    network_errors: list[Any] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    add = lambda c, s, b, t, sv="error": out.append(make_finding(ctx, c, s, b, t, sv))  # noqa: E731
    try:
        fit = page.evaluate(audit_web_fit.JS, audit_web_fit.MIN_HIT)
        out.extend(findings_from_fit_audit(fit, ctx))
    except Exception as exc:
        add("console_error", ["audit_web_fit"], [], f"fit_eval:{type(exc).__name__}")
    dom_opts = {"maxOverlaps": 35, "isLoading": ctx.get("state") == "loading"}
    dom = page.evaluate(SWEEP_DOM_JS, dom_opts)
    if isinstance(dom, dict):
        for fld, chk, sev in _DOM_MAP:
            for it in (dom.get(fld) or [])[:35]:
                if isinstance(it, dict):
                    s, b = list(it.get("selectors") or []), list(it.get("boxes") or [])
                    add(chk, s, b, str(it.get("text") or ""), sev)
        ep = dom.get("emptyPage")
        if isinstance(ep, dict):
            s, b = list(ep.get("selectors") or []), list(ep.get("boxes") or [])
            add("empty_page", s, b, str(ep.get("text") or "empty"))
    for msg in (console_errors or [])[:20]:
        add("console_error", ["console"], [], str(msg))
    for err in (network_errors or [])[:20]:
        u, st = str(err.get("url") or "")[:80], err.get("status")
        add("network_error", [u], [], f"HTTP {st} {err.get('path') or ''}")
    if axe_path is not None:
        try:
            page.add_script_tag(path=str(axe_path))
            js = "async () => await window.axe.run(document,{resultTypes:['violations']})"
            for v in (page.evaluate(js) or {}).get("violations") or []:
                imp = str(v.get("impact") or "").lower()
                if imp in AXE_KEEP_IMPACTS:
                    ns = [n for n in (v.get("nodes") or [])[:3] if isinstance(n, dict)]
                    sels = [str((n.get("target") or [""])[0]) for n in ns]
                    vid = str(v.get("id") or "axe")
                    txt = f"{vid}: {v.get('help') or ''}"
                    add("axe_violation", sels or [vid], [], txt, imp)
        except Exception as exc:
            add("axe_violation", ["axe-core"], [], f"axe_err:{type(exc).__name__}")
    return out
