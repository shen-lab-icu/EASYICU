"""快速上手 on a hosted instance describes the hospital server, not a local install.

The local page describes computing on the reader's machine and setting up
their own model. Neither applies to a clinician on the hospital server, so the hosted page names
where the data is, which databases the administrator prepared, that the
conversation uses the administrator's model, and whom to ask. A hosted
instance also drops the expert single-key shortcuts and the demo data
switches; a local build keeps the shortcuts. The first
paint, before /api/capabilities answers, is already the hosted page, in the
language the administrator set for the instance.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from easyicu.webserver import settings
from easyicu.webserver.app import app
from tests.support.node import run_node

STATIC = Path(__file__).resolve().parents[2] / "src" / "easyicu" / "webserver" / "static"

_SCRIPT = r"""
const hosted = process.argv[3] === 'hosted';
const owners = {};
global.window = {
  EU_LANG: 'zh',
  EU_HTML: { esc: value => String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;') },
  EU_CAPABILITIES: {
    deployment: { hosted },
    registered_sources: { by_database: { miiv: 1, eicu: 2, aumc: 0, hirid: 0, mimic: 0, sic: 0 } },
  },
  EU_SETTINGS: { support_contact: '信息科 <王老师> 8123' },
  EasyICU: { guidedPi: {
    declare: (name, owner) => { owners[name] = owner; },
    optional: name => owners[name] || null,
  } },
};
global.t = (en, zh) => zh;
global.icon = () => '';
// index.html loads the database-name owner ahead of every screen.
require(process.argv[1].replace(/[^/]+$/, 'database-names.js'));
require(process.argv[1]);
require(process.argv[2]);
const page = window.SCREENS.tutorial;
process.stdout.write(JSON.stringify({ action: page.actionHtml(), rail: typeof page.rail, body: page.render(), aside: page.contextAside(), disclosure: window.SCREENS.llmEgressDisclosure }));
"""


def _page(deployment: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    result = run_node(
        node,
        _SCRIPT,
        str(STATIC / "js" / "screens-guided-pi-hosted.js"),
        str(STATIC / "js" / "screens-help.js"),
        deployment,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)


@pytest.mark.requires_node
def test_the_hosted_page_names_the_server_the_prepared_data_and_the_administrator() -> None:
    page = _page("hosted")
    body = page["body"]

    assert "运行在医院服务器上" in body
    assert "研究数据保存在医院服务器上" in body
    assert "这台服务器上已准备好：MIMIC-IV、eICU-CRD。" in body
    assert "患者的逐行记录不会发给模型" in body
    assert "隐藏了极小计数的汇总统计" in body
    assert "PhysioNet 数据使用协议要求模型运行在本服务器上，或其服务不保留数据" in body
    # No declaration step exists (owner decision 2026-10-27), so none is promised.
    assert "声明" not in body
    assert page["disclosure"] == {
        "noticeKey": "physionet_llm_data_handling_declaration",
        "sent": [
            "user_messages", "analysis_plans_and_code", "schema_and_concept_metadata",
            "aggregate_statistics_with_small_cell_suppression", "structured_diagnostics",
            "project_artifacts_after_privacy_projection",
        ],
    }
    assert "不能替代对个体患者的临床判断" in body
    # Patient-level rows stay on the server (user decision 2026-10-22).
    assert "患者级数据（包括你抽取的数据）只保存在医院服务器上，不能下载" in body
    assert "复制问题编号发给管理员（信息科 &lt;王老师&gt; 8123）" in body
    # The local install's promises are not made on the server.
    for local_claim in ("local-first", "你的机器", "本机", "本地导出", "开始演示"):
        assert local_claim not in body
    assert 'data-nav="guided"' in page["action"]
    assert "data-help-startdemo" not in page["action"]
    # The page sits in the module shell; the old sidebar rail is gone.
    assert page["rail"] == "undefined"
    # In the module shell the Help aside names the administrator.
    assert page["aside"] == '<div class="euh-context-contact"><span>管理员</span><strong>信息科 &lt;王老师&gt; 8123</strong></div>'


@pytest.mark.requires_node
def test_the_local_page_keeps_desktop_guidance_and_entry_points() -> None:
    page = _page("local")
    body = page["body"]

    assert "抽取、审阅和分析在本机运行" in body
    # Conversation first: the replay, the model, the public demo, own data.
    assert "data-help-workflow-demo" in body
    sign_in = body.index("先用 ChatGPT / Codex 账户登录")
    api_key = body.index("选择「API 连接」并粘贴密钥。默认选中 DeepSeek")
    demo = body.index("点击「下载官方演示数据」，再选 MIMIC-IV demo 或 eICU demo")
    assert sign_in < api_key < demo
    assert 'data-help-question="在 eICU demo 中，不同 ICU 类型的患者，ICU 住院时长有什么差别？"' in body
    # The data use agreement's expectation is stated; no declaration is asked
    # (owner decision 2026-10-27).
    assert "PhysioNet 数据使用协议要求模型运行在本机，或其服务不保留数据" in body
    assert "模型是否在本机运行" not in body and "声明" not in body
    # All six databases are offered; the data dictionary shows what each records,
    # and acceptance on real data is tracked internally, not claimed either way.
    assert "各库记录了哪些变量、具备哪些研究类型的数据条件，见数据字典" in body
    assert "验收" not in body and "数据地图" not in body
    # The hosted page's server and administrator claims are not made here.
    for hosted_claim in ("医院服务器", "管理员"):
        assert hosted_claim not in body
    assert 'data-nav="guided"' in page["action"]
    assert "data-help-startdemo" not in page["action"]
    assert page["rail"] == "undefined"
    assert page["aside"] == ""
    # The replay request is one-shot: Help sets it, the conversation consumes it on mount.
    guided = (STATIC / "js" / "screens-guided-pi.js").read_text(encoding="utf-8")
    help_js = (STATIC / "js" / "screens-help.js").read_text(encoding="utf-8")
    assert "window.sessionStorage.setItem('easyicu.help.workflowDemo', '1')" in help_js
    assert "window.sessionStorage.removeItem('easyicu.help.workflowDemo');" in guided
    assert "if (helpDemo) { openDemo(); return; }" in guided


def test_a_hosted_instance_drops_single_key_shortcuts_and_the_states_catalogue() -> None:
    app = (STATIC / "js" / "app.js").read_text(encoding="utf-8")

    # The design-state catalogue is retired everywhere; its link lands in the conversation.
    assert "const RETIRED_ROUTES = new Set(['entry', 'ideas', 'states']);" in app
    assert not (STATIC / "js" / "screens-states.js").exists()
    assert "if (typing || e.metaKey || e.ctrlKey || e.altKey || hostedInstance()) return;" in app
    assert "tgt.tagName === 'SELECT'" in app


def test_a_hosted_instance_offers_no_demo_data_switch() -> None:
    js = STATIC / "js"
    app = (js / "app.js").read_text(encoding="utf-8")
    i18n = (js / "i18n.js").read_text(encoding="utf-8")

    assert "document.documentElement.toggleAttribute('data-eu-hosted', hostedInstance());" in app
    # No page renders a Demo/Real switch, hosted or local: every source takes
    # the one source-backed path and a public demo is a labelled source.
    rendering = [
        path.name for path in sorted(js.glob("*.js"))
        if "data-datamode=" in path.read_text(encoding="utf-8")
    ]
    assert rendering == []
    assert "data-ex-sample" not in (js / "screens-extraction.js").read_text(encoding="utf-8")
    # No code path switches any instance to synthetic data.
    assert "window.EU_DATA = 'real';" in i18n
    assert "if (m !== 'real' || !context || context.display_mode !== 'demo') return;" in i18n


_PICKER = r"""
global.window = {
  t: (en, zh) => zh, icon: () => '', EU_HTML: { esc: value => String(value) },
  EU_CAPABILITIES: { deployment: { hosted: process.argv[2] === 'hosted' } },
};
require(process.argv[1]);
const picker = window.EU_EXTRACTION_FOLDER_PICKER;
const roots = [{ name: 'exports', path: '/srv/easyicu/exports' }];
process.stdout.write(JSON.stringify([
  picker.displayPath('/srv/easyicu/exports', roots),
  picker.displayPath('/srv/easyicu/exports/eicu_v2/exports', roots),
  picker.displayPath('/srv/easyicu/exports-other', roots),
]));
"""


@pytest.mark.requires_node
@pytest.mark.parametrize(
    ("deployment", "expected"),
    [
        ("hosted", ["数据目录 › exports", "数据目录 › exports › eicu_v2 › exports", ""]),
        ("local", ["", "", ""]),
    ],
)
def test_the_hosted_folder_picker_names_folders_from_the_data_root(deployment: str, expected: list) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    result = run_node(
        node, _PICKER, str(STATIC / "js" / "screens-extraction-folder-picker.js"), deployment, check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    # The server path never shows in a hosted picker; a sibling folder that
    # merely shares the root's prefix is not inside it.
    assert json.loads(result.stdout) == expected


def test_hosted_review_names_the_prepared_data_without_paths_or_registration() -> None:
    viz = (STATIC / "js" / "screens-viz.js").read_text(encoding="utf-8")
    patient = (STATIC / "js" / "screens-viz-patient.js").read_text(encoding="utf-8")
    block = viz.split("function sourceRegistryBlock(mode) {", 1)[1].split("\n  function ", 1)[0]

    assert "const hosted = hostedServer();" in block
    assert "t('Prepared data', '已准备的数据')" in block
    assert "'检查管理员准备的各份数据之间的概念覆盖和聚合分布。'" in viz
    # No server path, no rename/remove and no add-by-path on a hosted row.
    assert "const pathLine = hosted || kind.kind !== 'own' ? '' : `<span class=\"src-path mono\">${esc(s.path)}</span>`;" in block
    assert "${hosted ? '' : `<span class=\"src-actions\">" in block
    assert "${hosted ? '' : `<div class=\"path-field editable src-add\">" in block
    assert "path_hash=" not in patient
    assert "${hostedServer() ? '' : patientSourceReadyCard()}" in patient
    assert "t('Load this data', '加载这份数据')" in patient
    assert "Load local export" not in patient
    cohort = (STATIC / "js" / "screens-viz-cohort.js").read_text(encoding="utf-8")
    # Hosted: one source list and its button; no eyebrow, card title or subline around them.
    assert "t('Local export', '本地导出')}</div>" not in cohort
    assert "${t('Load this data', '加载这份数据')}</button>" in cohort
    assert "Load local export" not in cohort
    # A full database's first summary takes minutes; the wait says so.
    assert "<div class=\"note-line mt-8\" data-cohort-first-load>${t('The first load of a full database can take two to three minutes; opening it again is quick.', '第一次打开一份完整数据可能需要 2–3 分钟；之后再打开会很快。')}</div>" in cohort
    cohort_view = (STATIC / "js" / "screens-viz-cohort-view.js").read_text(encoding="utf-8")
    assert "if (hosted && Object.prototype.hasOwnProperty.call(HOSTED_TEXT, raw)) return t(...HOSTED_TEXT[raw]);" in cohort_view
    assert "'Local export': ['Prepared data', '已准备的数据']," in cohort_view
    crossdb = (STATIC / "js" / "screens-viz-crossdb-setup.js").read_text(encoding="utf-8")
    assert "hostedServer() ? h.t('Read raw databases on the server and compare a sample.'" in crossdb
    projects = (STATIC / "js" / "screens-guided-projects.js").read_text(encoding="utf-8")
    # The project list carries no summary subline; Help says where the data is
    # kept. A hosted project's row does not call the administrator's prepared
    # data "local".
    assert "gd-project-summary" not in projects
    help_js = (STATIC / "js" / "screens-help.js").read_text(encoding="utf-8")
    assert "[t('Where is the data?', '数据在哪里？'), t('The research data is kept on the hospital server" in help_js
    assert "? (hostedOwner() ? '' : t('Local data', '本地数据'))" in projects


def test_the_hosted_settings_sidebar_lists_only_the_sections_the_page_has() -> None:
    shell = (STATIC / "js" / "desktop-module-shell.js").read_text(encoding="utf-8")

    assert "const HOSTED_SETTINGS = new Set(['set-language', 'set-account', 'set-about']);" in shell
    assert "].filter(([id]) => (hostedInstance() ? HOSTED_SETTINGS.has(id) : id !== 'set-account')).map(" in shell


_MARK = '<meta name="easyicu-deployment" content="hosted" />'


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "settings.json")


@pytest.mark.parametrize("path", ["/", "/index.html"])
@pytest.mark.parametrize("flag", ["1", "0", ""])
def test_a_hosted_index_marks_itself_for_the_first_render(monkeypatch, isolated_settings, path: str, flag: str) -> None:
    monkeypatch.setenv("EASYICU_HOSTED", flag)
    response = TestClient(app).get(path)

    assert response.status_code == 200
    assert response.text.count(_MARK) == (1 if flag == "1" else 0)
    # A hosted instance starts in Chinese (its default); a local build's page is unchanged.
    assert response.text.count('<html lang="zh-CN">' if flag == "1" else '<html lang="en">') == 1
    assert '<script src="js/api.js?v=' in response.text
    assert response.headers["cache-control"] == "no-store"
    assert "script-src 'self'" in response.headers["content-security-policy"]


_SEED = r"""
global.window = { EU_LANG: 'zh' };
global.document = {
  readyState: 'loading',
  addEventListener: () => {},
  querySelector: selector => (
    selector === 'meta[name="easyicu-deployment"]' && process.argv[2] !== 'none'
      ? { getAttribute: name => (name === 'content' ? process.argv[2] : null) }
      : null
  ),
};
require(process.argv[1]);
process.stdout.write(JSON.stringify(window.EU_CAPABILITIES || null));
"""


@pytest.mark.requires_node
@pytest.mark.parametrize(
    ("mark", "expected"),
    [("hosted", {"deployment": {"hosted": True}}), ("local", None), ("none", None)],
)
def test_the_first_render_knows_a_hosted_instance_from_its_mark(mark: str, expected) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    result = run_node(node, _SEED, str(STATIC / "js" / "api.js"), mark, check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == expected


@pytest.mark.requires_node
@pytest.mark.parametrize(("mark", "expected"), [("hosted", "real"), ("local", "demo"), ("none", "demo")])
def test_a_hosted_first_render_is_on_prepared_data_not_the_remembered_demo(mark: str, expected: str) -> None:
    # Pilot 10-22: /api/catalog took 96 s on an Excel extraction, and a
    # hosted Patient Review opened meanwhile offered demo and synthetic data.
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    seed = _SEED.replace("{ EU_LANG: 'zh' }", "{ EU_LANG: 'zh', EU_DATA: 'demo' }").replace(
        "JSON.stringify(window.EU_CAPABILITIES || null)", "JSON.stringify(window.EU_DATA)"
    )
    result = run_node(node, seed, str(STATIC / "js" / "api.js"), mark, check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == expected


def test_a_hosted_index_speaks_the_language_its_administrator_set(monkeypatch, isolated_settings) -> None:
    monkeypatch.setenv("EASYICU_HOSTED", "1")
    settings.update_settings({"language": "en"})

    assert '<html lang="en">' in TestClient(app).get("/").text


_LANG = r"""
global.localStorage = { getItem: () => (process.argv[3] === '-' ? null : process.argv[3]), setItem: () => {} };
global.window = {};
global.document = {
  documentElement: {
    getAttribute: name => (name === 'lang' ? process.argv[2] : null),
    setAttribute: (name, value) => { if (name === 'lang') applied.push(value); },
  },
  addEventListener: () => {},
};
const applied = [];
require(process.argv[1]);
const first = window.EU_LANG;
window.applySettingsState({ language: 'zh' });
window.applySettingsState({ language: 'en' });
process.stdout.write(JSON.stringify({ first, applied }));
"""


@pytest.mark.requires_node
@pytest.mark.parametrize(
    ("page_lang", "stored", "expected"),
    [("zh-CN", "-", "zh"), ("en", "-", "en"), ("zh-CN", "en", "en"), ("en", "zh", "zh"), ("zhx", "-", "en")],
)
def test_the_first_render_starts_in_the_page_language_unless_the_browser_chose(page_lang, stored, expected) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    result = run_node(node, _LANG, str(STATIC / "js" / "i18n.js"), page_lang, stored, check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    # Chinese pages declare zh-CN, so Windows picks Simplified Chinese glyphs.
    assert json.loads(result.stdout) == {"first": expected, "applied": ["zh-CN", "en"]}
