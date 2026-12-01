"""Exercise synthetic Guided restores through the shipped browser entry point."""

import asyncio
import json
import time
from threading import Thread

import pytest
import uvicorn
from fastapi.testclient import TestClient

from easyicu.webserver import guided_sessions
from easyicu.webserver.app import app

KEY = "easyicu_guided_active_project:v1"
TIMEOUT = "[data-guided-startup-failed=guided_startup_timeout]"
FAILED = "[data-guided-startup-failed=guided_startup_request_failed]"
NOTICE = "[data-gpi-restore-notice]"
PICKER = "#gdResearchProjectRail .gd-project-picker"
COMPOSER = "[data-gpi-input]"
OPEN_FAILURES = {"malformed-open", "missing-folder", "open-503", "open-timeout"}
HOSTED_FIRST_OPEN_FAILURES = {"hosted-refusal-shows-picker": 403, "hosted-failure-shows-retry": 503}
ROWS = [{"id": "saved", "title": "Synthetic study", "project_dir": "/synthetic/saved"},
        {"id": "other", "title": "Other study", "project_dir": "/synthetic/other", "updated_at": "2026-12-01"}]


def test_exact_registry_authority_and_server_timing(tmp_path, monkeypatch, caplog):
    registry = tmp_path / "registry.json"
    monkeypatch.setattr(guided_sessions, "_CONFIG_PATH", registry)
    caplog.set_level("INFO")
    client = TestClient(app, raise_server_exceptions=False, headers={"X-EasyICU-Restore": "1"})
    def lookup(project):
        return client.post("/api/guided/project/open", json={"draft_id": project})

    assert lookup("absent").json()["detail"]["error"] == "guided_draft_not_found"
    registry.write_text(json.dumps({"drafts": [{"id": "registered"}]}))
    assert lookup("registered").json()["error"] == "invalid_guided_project_dir"
    assert lookup("registered-other").status_code == 404
    registry.write_text('{"drafts":[')
    assert lookup("registered").status_code == 400
    timings = [r.getMessage().split() for r in caplog.records if r.getMessage().startswith("guided_restore")]
    assert [line[:3] for line in timings] == [["guided_restore", "http", code] for code in ("404", "200", "404", "400")]
    assert all(len(line) == 4 and line[3].isdigit() for line in timings)


@pytest.mark.parametrize(("contents", "status"), [
    (b"{}", 404),
    (b'{"schema_version":2,"sessions":[]}', 404),
    (b'{"drafts":[', 400),
    (b'{"drafts":null}', 400),
    (b'{"drafts":"bad"}', 400),
    (b'{"drafts":{}}', 400),
    (b'{"drafts":[{}]}', 400),
    (b'{"drafts":[null]}', 400),
    (b'{"drafts":[{"id":"p1"},{"id":" "}]}', 400),
    (b'{"drafts":[{"id":"p1"},{"id":"p1"}]}', 400),
    (b'{"drafts":[{"id":"p1","surface_visibility":"internal"}]}', 400),
    (b"null", 400),
    (b"\xff", 400),
])
def test_registry_shape_returns_typed_status_and_timing(contents, status, tmp_path, monkeypatch, caplog):
    registry = tmp_path / "registry.json"
    registry.write_bytes(contents)
    monkeypatch.setattr(guided_sessions, "_CONFIG_PATH", registry)
    caplog.set_level("INFO")
    client = TestClient(app, raise_server_exceptions=False, headers={"X-EasyICU-Restore": "1"})
    response = client.post("/api/guided/project/open", json={"draft_id": "p1"})
    assert response.status_code == status
    error = "guided_draft_not_found" if status == 404 else "invalid_guided_registry"
    assert response.json() == {"detail": {"ok": False, "error": error}}
    timings = [r.getMessage().split() for r in caplog.records if r.getMessage().startswith("guided_restore")]
    assert len(timings) == 1
    assert timings[0][:3] == ["guided_restore", "http", str(status)]
    assert len(timings[0]) == 4 and timings[0][3].isdigit()
    assert registry.read_bytes() == contents


@pytest.fixture(scope="module")
def restore_server():
    server = uvicorn.Server(uvicorn.Config(app, port=0, lifespan="off", access_log=False))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_workflow_demo_loads_without_forbidden_resources(restore_server):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-dev-shm-usage"])
        try:
            page = browser.new_page()
            forbidden = []
            assets = {}

            def record(response):
                path = response.url.partition("?")[0].removeprefix(restore_server)
                if response.status == 403:
                    forbidden.append(path)
                if path.startswith("/assets/demo/"):
                    assets[path] = response.status

            responses = {
                "/api/catalog": {"totalConcepts": 0},
                "/api/workspaces/registry": {"sources": []},
                "/api/copilot/pi/status": {"runtime": {"configuration": {}}},
            }
            page.on("response", record)
            for path in responses:
                page.route(
                    f"**{path}",
                    lambda route: route.fulfill(json=responses[route.request.url.removeprefix(restore_server)]),
                )
            page.goto(restore_server + "/#help")
            page.locator("[data-help-workflow-demo]").click()
            page.locator(".gpi-walk-chapter").filter(has_text="1 / ").wait_for()
            page.locator('[data-gpi-walk="skip"]').click()
            page.locator(".gpi-walk-figure img").evaluate("image => image.decode()")
            page.wait_for_load_state("networkidle")
            assert len(forbidden) == 0
            assert assets["/assets/demo/sofa2-run-trace.json"] == 200
            assert assets["/assets/demo/sofa2-phenotype-mortality-rerendered.png"] == 200
        finally:
            browser.close()


@pytest.mark.parametrize(("scenario", "lang"), [
    ("missing", "en"), ("missing", "zh"), ("detail", "en"), ("list", "zh"),
    ("sessions-only", "en"),
    ("slow", "en"), ("capped", "en"), ("stale", "en"), ("invalid-url", "en"),
    ("malformed-open", "en"), ("missing-folder", "en"), ("switch", "en"),
    ("open-503", "en"), ("open-503", "zh"), ("open-timeout", "en"), ("open-timeout", "zh"),
    ("artifact", "en"), ("evidence", "en"), ("registry", "en"),
    ("hosted", "en"), ("retry-budget", "en"),
    ("hosted-refusal-shows-picker", "en"), ("hosted-failure-shows-retry", "en"),
    ("hosted-rerender-waits-for-remembered-open", "en"),
    ("late-settings-translate-retry", "en"), ("late-settings-translate-retry", "zh"),
    ("locale-switch-translates-retry", "en"), ("locale-switch-translates-retry", "zh"),
])
def test_guided_restore_browser(restore_server, scenario, lang, tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    if scenario == "sessions-only":
        registry = tmp_path / "registry.json"
        registry.write_text('{"schema_version":2,"sessions":[]}')
        monkeypatch.setattr(guided_sessions, "_CONFIG_PATH", registry)
    asyncio.run(_browser(playwright, restore_server, scenario, lang))


async def _browser(playwright, url, scenario, lang):
    async with playwright.async_playwright() as pw:
        browser = await pw.chromium.launch(args=["--disable-dev-shm-usage"])
        page = await browser.new_page()
        missing = scenario in {"missing", "sessions-only"}
        first_open_status = HOSTED_FIRST_OPEN_FAILURES.get(scenario)
        first_hosted_project = scenario == "hosted" or first_open_status is not None
        hosted_rerender = scenario == "hosted-rerender-waits-for-remembered-open"
        translates_retry = scenario in {"late-settings-translate-retry", "locale-switch-translates-retry"}
        late_settings = scenario == "late-settings-translate-retry"
        next_language = "zh" if lang == "en" else "en"
        remembered = "" if first_hosted_project else "ghost" if missing else "saved"
        await page.add_init_script(f"""
            if ({json.dumps(not late_settings)}) localStorage.setItem('easyicu_lang', {lang!r});
            if (!sessionStorage.seeded && {remembered!r}) localStorage.setItem({KEY!r}, {remembered!r});
            sessionStorage.seeded = '1';
        """)
        project_lists = session_lists = 0
        retry = False
        hang = asyncio.Event()
        remembered_open, finish_remembered_open = asyncio.Event(), asyncio.Event()
        release_settings = asyncio.Event()
        console = []
        page.on("console", lambda msg: console.append(msg.text) if msg.text.startswith("[guided-startup]") else None)
        session = {"session_id": "conversation", "agent_mode": "research", "language": lang, "transcript": []}
        runtime = {"status": "ready", "shell_ready": True, "configuration": {
            "credential_present": True, "connection_verified": True, "api_transport": "openai-completions",
        }}

        async def respond(route):
            nonlocal project_lists, session_lists
            path = route.request.url.split("?", 1)[0].removeprefix(url)
            method = route.request.method
            if late_settings and path == "/api/settings":
                await release_settings.wait()
                return await route.fulfill(json={"first_run_completed": True, "language": next_language})
            if path == "/api/guided/drafts/list":
                project_lists += 1
                if scenario in {"slow", "capped"}:
                    await asyncio.sleep(6.5 if scenario == "slow" else 0)
                    rows = [dict(ROWS[1], id=f"p-{i}") for i in range(100)]
                    return await route.fulfill(json={"drafts": [ROWS[0], *rows[1:]] if scenario == "slow" else rows, "count": 101})
                rows = [] if first_hosted_project else ROWS
                return await route.fulfill(json={"drafts": rows})
            if path == "/api/guided/project/open":
                project = route.request.post_data_json["draft_id"]
                if hosted_rerender and project == remembered:
                    remembered_open.set()
                    await finish_remembered_open.wait()
                    return await route.fulfill(status=503, json={"detail": "transient"})
                if first_open_status:
                    return await route.fulfill(status=first_open_status, json={"detail": {"error": "guided_project_restore_unavailable"} if first_open_status == 403 else "transient"})
                if translates_retry and project == remembered:
                    return await route.fulfill(status=503, json={"detail": "transient"})
                if missing and project == "ghost":
                    return await route.continue_()
                if project == "saved" and scenario in OPEN_FAILURES:
                    if scenario == "open-timeout":
                        hang.set()
                        return
                    if scenario == "open-503":
                        return await route.fulfill(status=503, json={"detail": "transient"})
                    if scenario == "missing-folder":
                        return await route.fulfill(json={"ok": False, "blocked": True, "error": "guided_project_folder_not_found"})
                    return await route.fulfill(json={"ok": True})
                return await route.fulfill(json={"ok": True, "session": {
                    "draft_id": project, "project_title": "Synthetic study", "project_dir": "/synthetic/project",
                }})
            if path == "/api/copilot/pi/projects/initialize":
                if scenario == "switch" and route.request.post_data_json["project_id"] == "saved":
                    return await route.fulfill(status=503, json={"detail": "Synthetic title to exclude"})
                if scenario == "retry-budget" and retry:
                    await asyncio.sleep(4)
                return await route.fulfill(json={"status": "ready"})
            if path == "/api/copilot/pi/sessions":
                if method == "POST":
                    return await route.fulfill(json={"ok": True, "session": session})
                session_lists += 1
                if scenario == "retry-budget" and not retry:
                    return await route.fulfill(status=503, json={"detail": "Synthetic title to exclude"})
                if scenario == "retry-budget":
                    await asyncio.sleep(4)
                if scenario != "list" or retry:
                    rows = [] if scenario in OPEN_FAILURES | {"switch"} or (scenario == "stale" and session_lists > 1) else [session]
                    return await route.fulfill(json={"sessions": rows})
            elif path.startswith("/api/copilot/pi/sessions/"):
                if scenario == "stale":
                    return await route.fulfill(status=404, json={"detail": {"error": "pi_session_not_found"}})
                if (retry or scenario != "detail") and scenario != "retry-budget":
                    return await route.fulfill(json={"session": session})
            elif (scenario, path) == ("registry", "/api/workspaces/registry") or (first_hosted_project and path == "/api/guided/drafts"):
                if retry or first_open_status:
                    return await route.fulfill(json={"sources": []} if scenario == "registry" else {"ok": True, "draft": ROWS[0]})
            elif not (scenario in {"artifact", "evidence"} and ("/artifacts/" if scenario == "artifact" else "/evidence/") in path):
                body = {
                    "/api/capabilities": {"deployment": {"hosted": first_hosted_project or hosted_rerender or translates_retry}},
                    "/api/settings": {"first_run_completed": True, "language": lang},
                    "/api/workspaces/registry": {"sources": []},
                    "/api/copilot/pi/status": {"runtime": runtime},
                }.get(path)
                return await route.fulfill(json=body or {})
            hang.set()

        await page.route("**/api/**", respond)
        if late_settings and lang == "zh":
            async def serve_chinese_startup(route):
                response = await route.fetch()
                await route.fulfill(response=response, body=(await response.text()).replace('<html lang="en">', '<html lang="zh-CN">', 1))
            await page.route(url + "/", serve_chinese_startup)
        query = "?pi_project=invalid%20project" if scenario == "invalid-url" else ""
        if scenario in {"artifact", "evidence"}:
            digest = "a" * 64
            query = f"?pi_project=saved&pi_session=conversation&pi_view={scenario}&pi_view_run=run&pi_view_artifact=article_report.json&pi_view_sha={digest}&pi_view_evidence=item&pi_view_evidence_sha={digest}"
        await page.goto(url + "/" + query + "#guided")
        if first_open_status or hosted_rerender or translates_retry:
            if hosted_rerender:
                await asyncio.wait_for(remembered_open.wait(), timeout=7)
                await page.evaluate("window.__euRender()")
                await page.evaluate("EasyICU.guidedPi.require('shell').mount(document.querySelector('#gdPiShell'))")
                finish_remembered_open.set()
            if first_open_status == 403:
                await page.locator(NOTICE).wait_for()
                assert await page.locator(PICKER).evaluate("picker => picker.open")
            else:
                await page.locator(FAILED).get_by_text("Retry" if lang == "en" else "重试", exact=True).wait_for()
                if translates_retry:
                    if late_settings:
                        release_settings.set()
                    else:
                        await page.evaluate("lang => setLang(lang)", next_language)
                    await page.locator(FAILED).get_by_text("重试" if lang == "en" else "Retry", exact=True).wait_for(timeout=2500)
            assert await page.locator(PICKER).get_attribute("data-project-id") == ""
            assert await page.evaluate(f"localStorage.getItem({KEY!r})") == (remembered or None)
        elif missing or scenario in {"invalid-url", "slow", "capped", "stale"}:
            await page.locator(NOTICE if missing or scenario == "invalid-url" else "[data-gpi-create]" if scenario == "stale" else COMPOSER).wait_for(timeout=9500)
            await page.locator("[data-guided-startup-shield]").wait_for(state="detached")
            assert await page.evaluate(f"localStorage.getItem({KEY!r})") == (None if missing else "saved")
            if scenario == "missing":
                assert await page.locator(PICKER).evaluate("picker => picker.open")
                await page.evaluate("lang => setLang(lang)", "zh" if lang == "en" else "en")
                translated = "无法在已确认的工作区中恢复此项目" if lang == "en" else "could not be restored from the confirmed workspace"
                await page.locator(NOTICE).get_by_text(translated).wait_for()
                assert await page.locator(PICKER).evaluate("picker => picker.open")
                await page.reload()
                assert await page.locator(NOTICE).count() == 0
            if scenario == "sessions-only":
                assert await page.locator("#gdResearchProjectRail .gd-project-picker").evaluate("picker => picker.open")
                await page.locator("[data-localdraft][data-project-id=other]").click()
                await page.locator(NOTICE).wait_for(state="detached", timeout=5000)
                assert await page.evaluate(f"localStorage.getItem({KEY!r})") == "other"
            if scenario == "stale":
                assert session_lists == 2
                await page.locator("[data-gpi-create]").click()
                assert await page.locator(COMPOSER).is_enabled()
        else:
            failed = scenario in OPEN_FAILURES - {"open-timeout"} | {"switch", "retry-budget"}
            if not failed:
                await asyncio.wait_for(hang.wait(), timeout=7)
            panel = page.locator(FAILED if failed else TIMEOUT)
            await panel.wait_for(timeout=11_000)
            assert await panel.get_by_text("选择/新建项目" if lang == "zh" else "Choose or create a project").is_visible()
            assert await page.evaluate(f"localStorage.getItem({KEY!r})") == (remembered or None)
            assert console and all("Synthetic title" not in line for line in console)
            if scenario in OPEN_FAILURES | {"switch"}:
                assert await panel.get_by_text("重试" if lang == "zh" else "Retry").is_visible()
                await panel.get_by_text("选择/新建项目" if lang == "zh" else "Choose or create a project").click()
                if scenario in OPEN_FAILURES:
                    assert await page.locator("[data-localdraft]").count() == len(ROWS)
                await page.locator("[data-localdraft][data-project-id=other]").click()
                await page.wait_for_function("key => localStorage.getItem(key) === 'other'", arg=KEY, timeout=5000)
                assert await page.locator("[data-gpi-create]").is_enabled()
                assert await page.locator(".gpi-error").count() == 0
            if scenario in {"detail", "list", "registry", "hosted", "retry-budget"}:
                before = project_lists, session_lists
                retry = True
                await panel.get_by_text("重试" if lang == "zh" else "Retry").click()
                await page.locator(TIMEOUT if scenario == "retry-budget" else COMPOSER).wait_for(timeout=16_000)
                assert project_lists == before[0] + 1
                assert session_lists == before[1] + 1
                if scenario != "retry-budget":
                    assert await page.locator(COMPOSER).is_enabled()
