"""Run with Playwright Python against RAIL_BASE, a fresh loopback EasyICU server."""

import json
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAURI = json.loads((ROOT / "desktop/src-tauri/tauri.conf.json").read_text())["app"]["windows"][0]
VIEWPORTS = ((1280, 800), (TAURI["width"], TAURI["height"]), (TAURI["minWidth"], TAURI["minHeight"]))
RAIL_BASE = os.environ.get("RAIL_BASE")

GEOMETRY = """button => {
    const list = button.closest('.gpi-conversations-main');
    const rail = list.closest('.gd-rail');
    const bounds = [rail, list, button.closest('.gpi-conversations-heading')];
    const contains = (outer, inner) => {
        const a = outer.getBoundingClientRect(), b = inner.getBoundingClientRect();
        return b.width > 0 && b.left >= a.left && b.top >= a.top
            && b.right <= a.left + outer.clientWidth && b.bottom <= a.top + outer.clientHeight;
    };
    const label = button.querySelector('span');
    return {
        buttonFits: bounds.every(e => contains(e, button)),
        labelFits: contains(button, label),
        widths: [rail, list.closest('#gdConversationRail'), list].map(e => [e.scrollWidth, e.clientWidth]),
    };
}"""


@unittest.skipUnless(RAIL_BASE, "Set RAIL_BASE to a fresh loopback EasyICU web server")
class RailLayoutTest(unittest.TestCase):
    def test_conversations_fit_the_project_rail(self):
        from playwright.sync_api import expect, sync_playwright

        screenshots = os.environ.get("RAIL_SCREENSHOTS")
        artifacts = Path(screenshots) if screenshots else None
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            for lang in ("en", "zh"):
                for width, height in VIEWPORTS:
                    with self.subTest(lang=lang, width=width, height=height):
                        with browser.new_context(viewport={"width": width, "height": height}) as context:
                            page = context.new_page()
                            self.assertTrue(page.request.post(f"{RAIL_BASE}/api/settings", data={"language": lang}).ok)
                            draft = page.request.post(f"{RAIL_BASE}/api/guided/drafts", data={
                                "title": f"Rail layout {lang} {width}",
                                "parent_dir": os.environ["EASYICU_HOME"], "data_mode": "demo",
                            }).json()
                            self.assertTrue(draft.get("ok"), "Synthetic project creation failed")
                            project = draft["draft"]["id"]
                            page.add_init_script(f"""localStorage.setItem('easyicu_lang', {json.dumps(lang)});
                                localStorage.setItem('easyicu.copilot.connectionDeferred', '1');""")
                            page.goto(f"{RAIL_BASE}/?pi_project={project}#guided")
                            name = {"en": "New conversation in this project", "zh": "在当前项目新建对话"}[lang]
                            button = page.get_by_role("button", name=name, exact=True)
                            expect(button).to_be_visible()
                            expect(button).to_be_enabled()
                            page.evaluate("document.fonts.ready")
                            size = f"{lang}-{width}x{height}"
                            if artifacts and width != TAURI["minWidth"]:
                                page.locator(".gd-rail").screenshot(path=artifacts / f"{size}.png")
                            geometry = button.evaluate(GEOMETRY)
                            print(f"{size} {geometry}", flush=True)
                            self.assertTrue(geometry["buttonFits"], "New conversation button is clipped")
                            for scroll, client in geometry["widths"]:
                                self.assertLessEqual(scroll, client, "Horizontal overflow in the project rail")
                            if width == TAURI["minWidth"]:
                                expect(button).to_have_attribute("title", name)
                            else:
                                self.assertTrue(geometry["labelFits"], "New conversation label is clipped")
                            self.check_long_title(page, project, lang, button)
            browser.close()

    def check_long_title(self, page, project, lang, button):
        # Use the live rail renderer for saved-conversation metadata without a model.
        page.evaluate("""([projectId, title]) => {
            const {create} = window.EasyICU.guidedPi.require('studyWorkspace');
            const workspace = create({tr: window.t, esc: window.EU_HTML.esc, iconHtml: window.icon});
            workspace.syncNavigation({projectId, visible: true, openAll() {},
                sessions: [{session_id: 'synthetic-layout', title, agent_mode: 'research', has_history: true}],
                title: row => row.title});
        }""", [project, ("LongConversationTitle" if lang == "en" else "合成对话长标题") * 7])
        title = page.locator(".gpi-conversation-copy strong")
        self.assertTrue(title.evaluate("""el => {
            const title = el.getBoundingClientRect();
            const row = el.closest('.gpi-conversation-row').getBoundingClientRect();
            return title.width > 0 && title.left >= row.left && title.right <= row.right
                && el.scrollHeight > el.clientHeight && getComputedStyle(el).webkitLineClamp === '2';
        }"""))
        for scroll, client in button.evaluate(GEOMETRY)["widths"]:
            self.assertLessEqual(scroll, client, "Long title overflowed the project rail")


if __name__ == "__main__":
    unittest.main()
