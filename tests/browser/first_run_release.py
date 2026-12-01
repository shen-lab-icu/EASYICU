"""Exercise the shipped first-run UI against local web and desktop-token servers."""

import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

TEST_KEY = "synthetic-model-credential"
MIMIC = "mimic_iv_demo_v2_2"
EICU = "eicu_demo_v2_0_1"


def check_connection_regressions(page, context, base, state, runtime):
    project, task = "synthetic-home-project", "synthetic-home-task"
    copilot = base + "/api/copilot/pi/"
    codex = copilot + "research-provider/codex/"
    held_status, probes, message_posts = [], [], []
    hold_status, refuse_probe = False, True
    session = {"session_id": task, "title": "Synthetic task", "language": "en",
               "project_id": project, "agent_mode": "research", "transcript": []}
    draft = {"id": project, "title": "Synthetic project"}

    def status(route):
        if hold_status:
            held_status.append(route)
        else:
            route.fulfill(json={"runtime": runtime()})

    def verify(route):
        probes.append(True)
        route.fulfill(status=400 if refuse_probe else 200, json={"ok": not refuse_probe and state["account"]})

    def login(route):
        state["account"] = True
        route.fulfill(json={"auth": {"authentication_verified": True}})

    def reply(url, payload):
        context.route(url, lambda route: route.fulfill(json=payload))

    context.route(copilot + "status", status)
    context.route(codex + "verify", verify)
    context.route(codex + "login", login)
    message_url = copilot + "sessions/" + task + "/message"
    context.route(message_url, lambda route: route.fulfill(status=409))
    page.on("request", lambda req: message_posts.append(True) if req.url == message_url else None)
    reply(codex + "models", {"models": [{"id": "synthetic-codex"}]})
    reply(base + "/api/guided/drafts/list**", {"drafts": [draft]})
    reply(base + "/api/guided/project/open", {"ok": True, "session": {"draft_id": project, "project_title": draft["title"]}})
    reply(copilot + "projects/initialize", {"status": "ready"})
    reply(copilot + "projects/" + project + "/workflow", {"workflow": {}})
    reply(copilot + "sessions?**", {"sessions": [session]})
    reply(copilot + "sessions/" + task + "?**", {"session": session})
    provider = page.locator("[data-gpi-home-provider]")
    verify_button = provider.locator("[data-first-run=model]")
    composer = page.locator("[data-gpi-first-question], [data-gpi-input]:not([disabled])")
    target = base + f"/?pi_project={project}&pi_session={task}#guided"
    assert page.request.post(base + "/api/settings", data={"inference_location": "online", "first_run_completed": True}).ok
    state.update(api=False, account=False)
    page.goto(base + "/?fixture=verification#guided")
    page.locator("[data-gpi-codex-login]").click()
    verify_button.click()
    expect(provider.locator(".gpi-error")).to_be_visible()
    page.reload()
    expect(provider).to_be_visible(timeout=5000)
    expect(composer).to_have_count(0)
    assert len(probes) == 1 and not message_posts
    state["account"] = False
    page.goto(target)
    page.evaluate("window.inlineFixture = true")
    page.locator("[data-gpi-research-provider=api]").click()
    page.locator("[name=api_key]").fill(TEST_KEY)
    page.locator("[data-gpi-provider-form] [type=submit]").click()
    with page.expect_request(copilot + "sessions/" + task + "?**", timeout=5000):
        verify_button.click()
    expect(page.locator("[data-gpi-input]")).to_be_enabled(timeout=5000)
    assert page.evaluate("window.inlineFixture") and page.url == target and not message_posts

    page.locator("[data-gpi-home-settings]").click()
    expect(page.locator("[data-settings-model-status]")).to_contain_text("deepseek-chat")
    hold_status = True
    with page.expect_request(copilot + "status"):
        page.locator(".euh-rail [data-nav=guided]").click()
    assert page.evaluate("EasyICU.guidedPi.require('shell').requireModel()") is False
    expect(composer).to_have_count(0)
    hold_status = False
    while held_status:
        held_status.pop().fulfill(json={"runtime": runtime()})

    state.update(api=False, account=True)
    refuse_probe = False
    page.reload()
    verify_button.click()
    expect(page.locator("[data-gpi-input]")).to_be_enabled()
    page.locator("[data-gpi-home-settings]").click()
    page.locator("[data-settings-model-logout]").click()
    expect(page.locator("[data-settings-model-logout]")).to_be_hidden()
    hold_status = True
    with page.expect_request(copilot + "status"):
        page.locator(".euh-rail [data-nav=guided]").click()
    expect(composer).to_have_count(0)
    hold_status = False
    while held_status:
        held_status.pop().fulfill(json={"runtime": runtime()})
    expect(provider).to_be_visible()
    assert not state["account"] and not message_posts
    print("PASS refused Codex reload, inline task restoration, pending status and Settings sign-out")


def exercise(browser, base, language, out, token=""):
    context = browser.new_context(viewport={"width": 1280, "height": 920})
    context.add_init_script(f"if (!localStorage.getItem('easyicu_lang')) localStorage.setItem('easyicu_lang', '{language}')")
    context.add_init_script("""window.projectBeforeConnect = false;
      new MutationObserver(() => {
        if (document.querySelector('[data-gpi-first-question], .gpi-panel:not(.gpi-restoring)')) {
          window.projectBeforeConnect = true;
        }
      }).observe(document, {childList:true, subtree:true});""")
    context.route("**/*", lambda r: r.fallback() if r.request.url.startswith(base + "/") else r.abort())
    page = context.new_page()
    page.set_default_timeout(15000)
    failures = []
    page.on("pageerror", lambda error: failures.append(error.stack or str(error)))
    page.on("console", lambda message: failures.append("credential in console") if TEST_KEY in message.text else None)
    checked_responses = []

    def inspect_response(request):
        if "/api/copilot/pi/provider-config" in request.url:
            body = request.response().text()
            checked_responses.append(TEST_KEY not in body)

    context.on("requestfinished", inspect_response)
    state = {"api": False, "account": False, "registered": [], "polls": 0, "jobs": [], "calls": []}

    def runtime():
        ready = state["api"] or state["account"]
        return {"status": "ready" if state["api"] else "setup_required", "shell_ready": ready,
                "configuration": {"credential_present": True, "connection_verified": True, "provider": "deepseek",
                                  "model": "deepseek-chat", "api_transport": "openai-completions",
                                  "base_url": "https://api.deepseek.com/v1"} if state["api"] else {}}

    def auth():
        return {"authentication_verified": state["account"], "model_selection": {"model": "synthetic-codex"}}

    def route(endpoint, callback):
        context.route(base + "/api/" + endpoint, callback)

    route("copilot/pi/status", lambda r: r.fulfill(json={"runtime": runtime()}))
    route("copilot/pi/research-provider/codex/status", lambda r: r.fulfill(json={"auth": auth()}))
    route("copilot/pi/research-provider/codex/login",
          lambda r: r.fulfill(status=400, json={"detail": {"error": "codex_auth_login_failed"}}))

    def logout(r):
        state["account"] = False
        state["calls"].append("logout")
        r.fulfill(json={"auth": auth()})

    route("copilot/pi/research-provider/codex/logout", logout)

    def configure(r):
        sent = r.request.post_data_json
        assert sent["api_key"] == TEST_KEY
        assert (sent["provider"], sent["base_url"], sent["model"]) == (
            "deepseek", "https://api.deepseek.com/v1", "deepseek-chat")
        if not state.get("refused_key"):
            state["refused_key"] = True
            r.fulfill(status=400, json={"detail": {"error": "pi_provider_auth_failed"}})
            return
        state["api"] = True
        r.fulfill(json={"runtime": runtime()})

    route("copilot/pi/provider-config", configure)
    route("workspaces/registry", lambda r: r.fulfill(json={"sources": [
        {"ok": True, "path": f"/synthetic/{source}", "label": label,
         "database": "miiv_demo" if source == MIMIC else "eicu_demo"}
        for source, label in ((MIMIC, "MIMIC-IV demo"), (EICU, "eICU demo")) if source in state["registered"]
    ]}))
    route("demo-sources", lambda r: r.fulfill(json={"sources": [
        {"id": source, "status": {"data_dir_confirmed": True}} for source in (MIMIC, EICU)]}))

    def submit(r):
        if len(state["jobs"]) < 2:
            assert not state["api"] and not state["account"]
        state["jobs"].append(r.request.post_data_json["source_id"])
        state["polls"] = 0
        r.fulfill(json={"job_id": "synthetic-demo-job"})

    def poll(r):
        state["polls"] += 1
        if state.get("demo_phase") == "failed":
            r.fulfill(json={"status": "failed"})
        elif state["polls"] == 1 or state.get("demo_phase"):
            r.fulfill(json={"status": "running", "events": [{"phase": state.get("demo_phase", "download")}]})
        else:
            state["registered"].append(state["jobs"][-1])
            r.fulfill(json={"status": "done", "result": {"registered_source": {"ok": True}}})

    route("jobs/demo-source-prepare", submit)
    route("jobs/synthetic-demo-job", poll)
    page.on("dialog", lambda dialog: dialog.dismiss())
    if token:
        page.goto(base + "/?desktop_token=" + token)
        page.wait_for_url(base + "/")
    page.goto(base + "/#settings")
    folder_requests = []
    page.on("request", lambda request: folder_requests.append(True) if "/api/fs/list" in request.url else None)

    def browse_once(key):
        before = len(folder_requests)
        page.locator(f'[data-setup-browse="{key}"]').click()
        expect(page.locator("[data-pk-cur]")).not_to_be_empty()
        page.locator("[data-pk-close]").click()
        assert len(folder_requests) - before == 1, f"{key} browse must fire one request"

    change_export = page.locator('[data-storage-change="export_dir"]')
    for _ in range(3):
        change_export.click()
        page.locator("[data-storage-cancel]").click()
    change_export.click()
    browse_once("export_dir")
    assert page.request.post(base + "/api/settings", data={"first_run_completed": True}).ok
    page.evaluate("localStorage.setItem('easyicu.copilot.connectionDeferred', '1')")
    page.goto(base + "/#guided")
    first = page.locator("[data-gpi-first-question]")

    provider = page.locator("[data-gpi-home-provider]")
    data = page.locator(".gpi-home-data")
    empty = page.locator(".gpi-home-empty")

    def shots(stage):
        for width, height in ((1440, 900), (1280, 800), (1024, 700)):
            page.set_viewport_size({"width": width, "height": height})
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            assert not data.is_visible() or data.locator("[data-gpi-home-data]:visible").count() == 1
            assert page.evaluate('''() => [...document.querySelectorAll(
              ".gpi-entry-home, .gpi-compose-card, .gpi-home-data, .gpi-starter-card, [data-gpi-home-provider]"
            )].filter(el => el.offsetWidth).every(el => el.scrollWidth <= el.clientWidth + 1)''')
            page.screenshot(path=str(out / f"{stage}-{language}-{width}x{height}.png"))

    def button(action):
        return page.locator(f'[data-first-run="{action}"]')

    expect(provider).to_be_visible()
    expect(first).to_have_count(0)
    expect(page.get_by_role("button", name="Skip setup" if language == "en" else "跳过设置")).to_have_count(0)
    expect(page.locator("[data-gpi-connect-later], [data-first-run=skip-model]")).to_have_count(0)
    expect(page.locator(".gpi-entry-compose > [data-gpi-home-provider]")).to_be_visible()
    expect(button("model")).to_have_count(0)
    assert not page.evaluate("window.projectBeforeConnect")
    assert "desktop_token" not in page.url
    shots("a-provider")
    page.set_viewport_size({"width": 1440, "height": 900})
    slot = provider.bounding_box()
    page.locator("[data-gpi-codex-login]").click()
    expect(provider.locator(".gpi-error")).to_be_visible()
    expect(empty).to_be_visible()
    expect(page.locator(".gpi-entry-home .gpi-home-empty")).to_have_count(0)
    visible = page.locator("[data-gpi-starter-example]:visible")
    expect(visible).to_have_count(3)
    expect(visible.nth(0)).to_contain_text("MIMIC-IV demo")
    expect(visible.nth(1)).to_contain_text("eICU demo")
    expect(visible.nth(2).locator(".gpi-starter-data")).to_contain_text(
        "需要自己的数据库" if language == "zh" else "Needs your own database")
    page.locator(".gd-rail-collapse").click()
    visible.nth(2).click()
    expect(data.locator('[data-gpi-home-tab="folder"]')).to_be_focused()
    visible.nth(0).click()
    expect(data.locator('[data-gpi-home-tab="demo"]')).to_be_focused()
    expect(visible.nth(0).locator(".gpi-starter-data")).to_be_visible()
    expect(visible.nth(0).locator(".gpi-starter-badge")).to_have_text("技能" if language == "zh" else "Skill")
    expect(page.locator("[data-gpi-starter-browse]")).to_be_visible()
    assert not state["jobs"]
    if language == "en":
        state["demo_phase"] = "download"
        demo = data.locator("[data-official-demo-widget]")
        demo.locator("summary").click()
        demo.locator(f'[data-official-demo="{MIMIC}"]').click()
        expect(demo.get_by_role("status")).to_contain_text("Downloading")
        toggle = page.locator(".gpi-global-nav [data-lang-toggle]")
        toggle.click()
        expect(demo.get_by_role("status")).to_contain_text("正在下载")
        state["demo_phase"] = "register"
        expect(demo.get_by_role("status")).to_contain_text("正在登记")
        state["demo_phase"] = "failed"
        expect(demo.get_by_role("status")).to_contain_text("数据设置未完成")
        expect(demo.locator("[data-official-demo]:enabled")).to_have_count(2)
        toggle.click()
        expect(demo.locator("summary")).to_have_text("Download demo data")
        del state["demo_phase"]
        state["jobs"].clear()
    data.locator("[data-official-demo-widget] summary").click()
    data.locator(f'[data-official-demo="{MIMIC}"]').click()
    expect(data.locator("[data-official-demo-widget] [role=status]")).to_contain_text(
        "正在下载" if language == "zh" else "Downloading")
    expect(data.locator("[data-official-demo-widget] [role=status]")).to_contain_text(
        "已验证并登记" if language == "zh" else "validated and registered")
    expect(empty).to_be_hidden()
    expect(visible.nth(0).locator(".gpi-starter-data")).to_be_hidden()
    expect(visible.nth(1).locator(".gpi-starter-data")).to_be_visible()
    expect(visible.nth(2).locator(".gpi-starter-data")).to_be_visible()
    shots("d-data")
    page.goto(base + "/#extraction")
    widget = page.locator("[data-official-demo-widget]")
    registered = page.locator("[data-ex-registered]")
    expect(registered.filter(has_text="MIMIC-IV demo")).to_be_visible()
    eicu_row = registered.filter(has_text="eICU demo")
    expect(eicu_row).to_have_count(0)
    navigations = []
    page.once("framenavigated", lambda frame: navigations.append(frame.url))
    widget.locator("summary").click()
    widget.locator(f'[data-official-demo="{EICU}"]').click()
    expect(widget.get_by_role("status")).to_contain_text("已验证并登记" if language == "zh" else "validated and registered")
    expect(eicu_row).to_be_visible()
    assert not navigations
    assert state["jobs"] == [MIMIC, EICU]
    page.goto(base + "/#guided")
    page.reload()
    expect(provider).to_be_visible()
    expect(first).to_have_count(0)
    prompt = visible.nth(0).get_attribute("data-gpi-starter-compose")
    page.goto(base + "/#settings")
    state["registered"].clear()
    page.locator("[data-setup-reset]").click()
    expect(provider).to_be_visible(timeout=15000)
    page.locator('[data-gpi-research-provider="api"]').click()
    form = page.locator("[data-gpi-provider-form]")
    expect(form.locator("[data-gpi-provider-preset]")).to_have_value("deepseek")
    expect(form.locator("[name=base_url]")).to_have_value("https://api.deepseek.com/v1")
    expect(form.locator("[name=model]")).to_have_value("deepseek-chat")
    assert form.locator("optgroup:last-child option").evaluate_all("(options) => options.map(o => o.value)") == [
        "ollama", "lmstudio", "cliproxyapi"]
    key = form.locator("[name=api_key]")
    expect(key).to_have_attribute("type", "password")
    key.fill(TEST_KEY)
    form.locator('[type="submit"]').click()
    expect(provider.locator(".gpi-error")).to_be_visible()
    expect(key).to_have_value("")
    expect(form.locator("[name=model]")).to_have_value("deepseek-chat")
    key.fill(TEST_KEY)
    form.locator('[type="submit"]').click()
    expect(key).to_have_value("")
    with page.expect_response(lambda r: r.url.endswith("/api/settings") and r.request.method == "POST") as saved:
        button("model").click()
    assert saved.value.status == 200
    assert saved.value.request.post_data_json == {"first_run_completed": True}
    demo_cache = saved.value.json()["data_dir"]
    expect(empty).to_be_visible()
    shots("b-connected")
    page.set_viewport_size({"width": 1440, "height": 900})
    composer = page.locator(".gpi-entry-compose .gpi-compose-card").bounding_box()
    assert all(abs(slot[axis] - composer[axis]) <= 1 for axis in ("x", "y", "width"))
    assert page.evaluate("""() => {
      const get = selector => getComputedStyle(document.querySelector(selector));
      const line = 'rgb(219, 215, 206)';
      return ['.gpi-capability-head strong', '.gpi-home-apps strong', '.gpi-starter-category',
              '.gd-project-picker summary small', '.gpi-home-data .gpi-conversations-heading strong']
        .every(sel => get(sel).fontFamily.includes('ui-monospace') && get(sel).textTransform === 'uppercase'
          && get(sel).color === 'rgb(98, 89, 80)' && [10, 11].includes(parseInt(get(sel).fontSize)))
        && ['.gd-project-picker summary span', '.gpi-entry-title h2']
          .every(sel => get(sel).fontFamily.includes('Georgia') && get(sel).fontWeight === '500')
        && ['.gpi-starter-card', '.gpi-home-apps button', '.gpi-global-nav', '.gd-rail-top', '.gpi-home-data']
          .every(sel => [get(sel).borderTopColor, get(sel).borderBottomColor, get(sel).borderRightColor].includes(line))
        && get('.gpi-compose-card').borderTopColor === 'rgb(42, 38, 34)'
        && get('[data-project-from-question]').backgroundColor === 'rgb(163, 219, 214)';
    }""")
    assert page.evaluate("""() => {
      const measure = sel => document.querySelector(sel).getBoundingClientRect().width;
      const area = document.querySelector('.gpi-home-layout');
      const cards = [...document.querySelectorAll('.gpi-starter-card:not([hidden])')];
      return measure('.gpi-global-nav') === 64 && measure('.gd-rail') === 384
        && measure('.gpi-entry-home') === 768 && area.scrollHeight <= area.clientHeight + 1
        && cards.length === 3 && new Set(cards.map(card => card.offsetTop)).size === 1
        && getComputedStyle(cards[0].querySelector('small')).webkitLineClamp === '2';
    }""")
    expect(page.locator(".gpi-home-privacy")).to_contain_text(
        "在本机运行" if language == "zh" else "run on your machine")
    first.fill(prompt)
    page.locator("[data-gpi-starter-shuffle]").click()
    expect(visible).to_have_count(3)
    expect(visible.nth(0)).not_to_have_attribute("data-gpi-starter-compose", prompt)
    search = page.locator("[data-gpi-home-search]")
    search.fill("eICU demo")
    expect(visible).to_have_count(1)
    search.fill("")
    expect(first).to_have_value(prompt)
    first.press("Control+k")
    expect(page.locator("[data-gpi-search-input]")).to_be_focused()
    page.locator("[data-gpi-search-close]").click()
    tab = data.locator('[data-gpi-home-tab="folder"]')
    tab.click()
    toggle = page.locator(".gpi-global-nav [data-lang-toggle]")
    toggle.click()
    expect(tab).to_have_text("我的数据库文件夹" if language == "en" else "My database folder")
    toggle.click()
    expect(tab).to_have_text("我的数据库文件夹" if language == "zh" else "My database folder")
    source = data.locator("[data-setup-source]")
    browse_once("source")
    source.fill(" ")
    button("folder").click()
    expect(data.get_by_role("alert")).to_be_visible()
    source.fill("/synthetic/unknown-database")
    button("folder").click()
    expect(data.get_by_role("alert")).to_be_visible()
    with page.expect_response(lambda response: response.url.endswith("/api/data/setup-candidates")) as detected:
        button("detect").click()
    assert detected.value.status == 200
    candidate = data.locator("[data-setup-candidate]")
    expect(candidate).to_have_count(1)
    expect(candidate).to_contain_text("MIMIC-IV")
    raw_path = str(Path(candidate.get_attribute("data-setup-candidate")).resolve())
    candidate.click()
    expect(source).to_have_value(raw_path)
    expect(button("extract")).to_be_visible()
    button("extract").click()
    page.wait_for_url("**/#extraction")
    page.goto(base + "/#guided")
    expect(source).to_have_value(raw_path)

    def field(name):
        return page.locator(f'[data-setup-key="{name}"]')

    for key in ("project_dir", "export_dir"):
        refused = page.request.post(base + "/api/settings", data={key: raw_path})
        assert refused.status == 400
        assert "storage_path_not_writable" in refused.text()
    expect(first).to_be_visible()
    assert page.evaluate("window.EU_SETTINGS.first_run_completed") is True
    page.reload()
    expect(first).to_be_visible()
    expect(visible).to_have_count(3)
    expect(page.locator("[data-gpi-home-provider]")).to_have_count(0)
    page.goto(base + "/#settings")
    page.locator('[data-settings-jump="set-model"]').click()
    expect(page.locator("#set-model")).to_be_visible()
    expect(page.locator("[data-settings-model-status]")).to_contain_text("deepseek-chat")
    expect(page.locator("[data-settings-model-key]")).to_contain_text("••••••••")
    expect(field("language")).to_have_value(language)
    expect(field("inference_location")).to_have_value("online")
    with page.expect_response(lambda r: r.url.endswith("/api/settings") and r.request.method == "POST") as discover:
        field("discover_legacy_exports").check()
    assert discover.value.json()["discover_legacy_exports"] is True
    synthetic_root = Path(page.evaluate("window.EU_SETTINGS.project_dir")).resolve().parent
    project, export = (str(synthetic_root / name) for name in ("Synthetic workspace", "Synthetic export"))
    for name, value in (("project_dir", project), ("export_dir", export)):
        page.locator(f'[data-storage-change="{name}"]').click()
        browse_once(name)
        field(name).fill(value)
        with page.expect_response(lambda r: r.url.endswith("/api/settings") and r.request.method == "POST") as update:
            page.locator(f'[data-storage-form="{name}"] button[type=submit]').click()
        assert update.value.json()[name] == value
        expect(page.locator(f'[data-storage-form="{name}"]')).to_have_count(0)
    page.locator('[data-storage-change="data_dir"]').click()
    expect(field("data_dir")).to_have_value(demo_cache)
    page.locator("[data-storage-cancel]").click()
    page.locator('[data-storage-change="project_dir"]').click()
    edited = project + " edited"
    field("project_dir").fill(edited)
    page.locator('[data-storage-form="project_dir"] button[type=submit]').click()
    expect(field("project_dir")).to_have_count(0)
    expect(page.locator("[data-settings-notice]")).to_be_visible()
    with page.expect_response(lambda response: response.url.endswith("/api/settings") and response.request.method == "POST") as saved:
        field("inference_location").select_option("local")
    assert saved.value.json()["inference_location"] == "local"
    page.reload()
    expect(field("inference_location")).to_have_value("local")
    page.locator('[data-storage-change="project_dir"]').click()
    expect(field("project_dir")).to_have_value(edited)
    state.update(api=False, account=True)
    page.reload()
    expect(page.locator("[data-settings-model-status]")).to_contain_text("synthetic-codex")
    page.locator("[data-settings-model-logout]").click()
    expect(page.locator("[data-settings-model-logout]")).to_be_hidden()
    state.update(account=True, api=True)
    page.reload()
    page.locator("[data-settings-model-relogin]").click()
    expect(page.locator("[data-gpi-codex-login]")).to_be_visible()
    assert state["calls"] == ["logout", "logout"]
    page.goto(base + "/#tutorial")
    setup = page.locator(".guide-step").first.inner_text()
    word_order = ("ChatGPT", "API", "DeepSeek")
    assert [setup.index(word) for word in word_order] == sorted(setup.index(word) for word in word_order)
    expect(page.locator(".guide-step").nth(1)).to_contain_text("下载官方演示数据" if language == "zh" else "Download official demo data")
    assert not failures, failures
    assert checked_responses and all(checked_responses)
    if language == "en":
        check_connection_regressions(page, context, base, state, runtime)
    context.close()
    print(f"PASS {language} {'desktop-token' if token else 'web'} home, data-tab language toggle, cards, "
          "inaccessible child skipped, read-only source Save and writable destination checks, "
          "one request per folder click after rerenders and route changes, demo registration, defaults, "
          "settings edits, reset, help, key masking")


if __name__ == "__main__":
    web, desktop, token, screenshots = sys.argv[1:]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--disable-dev-shm-usage"], timeout=45000)
        exercise(browser, web, "en", Path(screenshots))
        exercise(browser, desktop, "zh", Path(screenshots), token)
        browser.close()
