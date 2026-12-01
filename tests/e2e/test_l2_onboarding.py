"""Journey allocations F01–F07 and F10–F12 for the signed-out workspace."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile, ZipInfo

import pytest

import conftest as harness

PI = "/api/copilot/pi"
DEMO = "mimic_iv_demo_v2_2"
DEMO_VERSION = "2.2"
PREPARE_JOB = "/api/jobs/demo-source-prepare"
COUNT_QUESTION = "How many ICU stays and unique patients are in the MIMIC-IV demo?"
COUNT_ANSWER = "Synthetic demo totals: 30 ICU stays and 20 unique patients."
EXAMPLE_ANSWER = "The synthetic demo has no first-day lactate measurements."
CARD = '[data-gpi-starter-example][data-gpi-starter-compose*="MIMIC-IV demo"]:visible'
FIRST = "[data-gpi-first-question]"
API = '[data-gpi-research-provider="api"]'
CODEX = '[data-gpi-research-provider="codex"]'
PRESET = "[data-gpi-provider-preset]"
DEMO_PICK = f'[data-official-demo="{DEMO}"]'


def configure_server():
    """Prepare a small synthetic release through the real job and registry."""
    from easyicu.webserver import demo_sources

    real_download = demo_sources._download_archive
    real_export = demo_sources.dataio.make_export_runner

    archive = BytesIO()
    stays = "subject_id,hadm_id,stay_id,first_careunit,last_careunit,intime,outtime,los\n"
    admissions = "subject_id,hadm_id,admittime,dischtime\n"
    patients = "subject_id,gender,anchor_age,anchor_year,anchor_year_group\n"
    times = "2150-01-01 00:00:00,2150-01-03 00:00:00"
    for index in range(30):
        person, admission, stay = 1000 + index % 20, 2000 + index, 3000 + index
        stays += f"{person},{admission},{stay},MICU,MICU,{times},2\n"
        admissions += f"{person},{admission},{times}\n"
        if index < 20:
            patients += f"{person},F,60,2150,2008 - 2010\n"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(ZipInfo("icu/icustays.csv"), stays)
        zipped.writestr(ZipInfo("hosp/admissions.csv"), admissions)
        zipped.writestr(ZipInfo("hosp/patients.csv"), patients)
    payload = archive.getvalue()
    digest = sha256(payload).hexdigest()

    def synthetic_download(source, paths, job):
        assert source.id == DEMO
        paths.root.mkdir(parents=True, exist_ok=True)
        if not paths.archive.exists():
            paths.archive.write_bytes(payload)
        assert sha256(paths.archive.read_bytes()).hexdigest() == digest
        return real_download(
            replace(source, size_bytes=len(payload), archive_sha256=digest), paths, job
        )

    demo_sources._download_archive = synthetic_download
    demo_sources.dataio.make_export_runner = lambda **kwargs: real_export(
        **(kwargs | {"concepts": ["age", "sex"]})
    )


@pytest.fixture
def web_launch(request, model_server, tmp_path):
    mode = getattr(request, "param", None)
    settings = {"EASYICU_UPDATE_CHECK": "0", "PI_OFFLINE": "1"}
    if mode == "demo":
        settings["EASYICU_DEMO_CACHE_DIR"] = str(tmp_path / "demo-cache")
        if runtime := os.environ.get("EASYICU_E2E_PI_RUNTIME"):
            from easyicu.webserver.pi_copilot.install import user_runtime_dir

            target = user_runtime_dir(home=tmp_path / "home")
            target.parent.mkdir(parents=True)
            target.symlink_to(Path(runtime).resolve(), target_is_directory=True)
        return settings, Path(__file__)
    if mode == "update":
        settings.update(
            EASYICU_DEPLOYMENT="desktop",
            EASYICU_UPDATE_CHECK="1",
            EASYICU_UPDATE_FEED_URL=model_server.removesuffix("/v1") + "/releases",
        )
    return settings, None


@pytest.fixture
def browser_page(web, locale, request, artifacts):
    from playwright.sync_api import expect, sync_playwright

    expect.set_options(timeout=30_000)
    url, env = web
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(env=env, args=["--disable-dev-shm-usage"])
        page = browser.new_page(base_url=url, service_workers="block")
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.add_init_script(f"localStorage.setItem('easyicu_lang', '{locale}')")
        external = re.compile(rf"^(?!{re.escape(url)}/)")
        page.context.route(external, lambda route: route.abort())
        page.route("**/assets/demo/**", lambda route: route.fulfill(status=204))
        page.set_default_timeout(30_000)

        def shot(step):
            page.screenshot(
                path=artifacts / f"{request.node.originalname}-{locale}-{step}.png",
                animations="disabled",
                mask=[page.locator(".gpi-device-code")],
            )

        yield page, shot, expect
        browser.close()


def post_response(page, endpoint):
    return page.expect_response(
        lambda reply: reply.request.method == "POST" and reply.url.endswith(endpoint)
    )


def action(page, selector, endpoint):
    with post_response(page, endpoint) as pending:
        page.locator(selector).click()
    reply = pending.value
    assert reply.ok, f"{endpoint} returned HTTP {reply.status}"
    return reply.json()


def get(page, endpoint):
    response = page.request.get(endpoint)
    assert response.ok, f"{endpoint} returned HTTP {response.status}"
    return response.json()


def connect(page, mock, expect, shot, *, resume=False):
    page.locator(API).click()
    page.locator(PRESET).select_option("ollama")
    form = page.locator("[data-gpi-provider-form]")
    form.locator("[name=base_url]").fill(mock)
    form.locator("[name=api_key]").fill("fixture-only")
    submit = "[data-gpi-provider-form] button[type=submit]"
    action(page, submit, f"{PI}/provider-config/models")
    form.locator("select[name=model]").select_option(harness.MODEL)
    remember = form.locator("[name=remember_key]:enabled")
    if remember.count():
        remember.uncheck()
    action(page, submit, f"{PI}/provider-config")
    expect(form.locator(".gpi-config-note.ok")).to_contain_text(harness.MODEL)
    shot("model-verified")
    if resume:
        page.locator("[data-gpi-connect-continue]").click()
    else:
        page.locator('[data-first-run="model"]').click()
        page.locator('[data-first-run-step="3"] [data-first-run="skip"]').click()


def prepare(page, expect, shot):
    page.goto("/#extraction")
    widget = page.locator("[data-official-demo-widget]")
    widget.locator("summary").click()
    shot("demo-choice")
    job = action(page, DEMO_PICK, PREPARE_JOB)
    shot("demo-preparing")
    ready = re.compile("Data validated and registered|数据已验证并登记")
    expect(widget.get_by_role("status")).to_have_text(ready)
    snapshot = get(page, f"/api/jobs/{job['job_id']}")
    assert snapshot["status"] == "done"
    assert snapshot["result"]["source_id"] == DEMO
    assert snapshot["result"]["version"] == DEMO_VERSION
    assert snapshot["result"]["registered_source"]["ok"] is True
    assert {"download", "extract", "convert", "export", "register"} <= {
        event.get("phase") for event in snapshot["events"]
    }
    shot("demo-registered")


def confirm_demo(page, expect, shot, question=None):
    if question:
        page.locator(FIRST).fill(question)
        page.locator("[data-project-from-question]").click()
    use_demo = f'[data-gpi-named-demo="{DEMO}"]'
    expect(page.locator(use_demo)).to_be_enabled()
    shot("source-offered")
    current = parse_qs(urlsplit(page.url).query)
    project = current["pi_project"][0]
    session = f"{PI}/sessions/{current['pi_session'][0]}"
    config = f"{PI}/engine-config?project_id={project}"
    assert page.request.put(config, data={"engine": "pi"}).ok
    with post_response(page, f"{session}/message") as turn:
        with post_response(page, f"{session}/data-source-authorization") as pending:
            action(page, use_demo, PREPARE_JOB)
        assert pending.value.ok, f"Demo confirmation returned HTTP {pending.value.status}"
    source = pending.value.json()["session"]["data_source_authorization"]
    assert source["status"] == "confirmed" and "MIMIC-IV" in source["source"]["label"]
    shot("source-confirmed")
    assert turn.value.ok, f"Follow-up returned HTTP {turn.value.status}"
    return f"{session}?project_id={project}", turn.value.json()["job_id"]


class JourneyDefect(AssertionError):
    """A tracked product failure observed after the preceding steps passed."""


def answer_and_receipt(page, expect, shot, session, job, answer):
    visible = page.get_by_text(answer, exact=True).last
    expect(visible).to_be_visible()
    shot("answer")
    page.locator(f'[data-gpi-engine-open="tools:{job}"] summary').click()
    receipt = get(page, f"{PI}/engine-runs/{job}/receipt")
    assert (receipt["job_id"], receipt["status"]) == (job, "done")
    config = receipt["engine_config"]
    assert (config["min_cell"], config["round_to"]) == (10, 10)
    opened = get(page, session)["session"]
    assert opened["last_message_job_id"] == job
    assert "MIMIC-IV" in opened["data_source_authorization"]["source"]["label"]
    shot("receipt")
    return opened


@pytest.mark.parametrize("web_launch", ["demo"], indirect=True)
def test_f01_f02_j1_j4_example_keeps_draft_until_first_answer(browser_page, model_server):
    page, shot, expect = browser_page
    prepare(page, expect, shot)
    page.goto("/#guided")
    guide = page.locator('[data-first-run-step="1"]')
    expect(guide.locator(CARD)).to_be_visible()
    assert guide.locator("[data-gpi-starter-example]").count() > 1
    guide.locator(CARD).scroll_into_view_if_needed()
    shot("signed-out-cards")
    guide.locator('[data-first-run="skip"]').click()
    card = page.locator(CARD)
    question = card.get_attribute("data-gpi-starter-compose")
    assert question
    card.click()
    connect_prompt = page.locator("[data-gpi-connect-dialog]")
    expect(connect_prompt).to_be_visible()
    expect(page.locator(FIRST)).to_have_value(question)
    shot("connect-retained-draft")
    connect_prompt.locator("[data-gpi-connect-dismiss]").first.click()
    expect(page.locator(FIRST)).to_have_value(question)
    shot("draft-after-dismiss")
    page.locator("[data-project-from-question]").click()
    connect(page, model_server, expect, shot, resume=True)
    session, job = confirm_demo(page, expect, shot)
    answer_and_receipt(page, expect, shot, session, job, EXAMPLE_ANSWER)


def test_f03_j2_connection_order_and_copyable_codex_fallback(browser_page):
    page, shot, expect = browser_page
    page.goto("/#guided")
    page.locator(API).click()
    preset = page.locator(PRESET)
    expect(preset).to_have_value("deepseek")
    expect(page.locator('[name="api_key"]')).to_be_visible()
    last_group = preset.locator("optgroup").last
    expect(last_group.locator('option[value="ollama"]')).to_have_count(1)
    shot("api-key-default")
    page.locator(CODEX).click()
    for button, url in (("login", harness.AUTH_URL), ("device", harness.DEVICE_URL)):
        login = f"{PI}/research-provider/codex/login"
        action(page, f"[data-gpi-codex-{button}]", login)
        address = page.locator("[data-gpi-auth-url]")
        expect(address).to_have_value(url)
        address.select_text()
        selected = address.evaluate("el => el.value.slice(el.selectionStart, el.selectionEnd)")
        assert selected == url
        if button == "device":
            expect(page.get_by_text(harness.DEVICE_CODE, exact=True)).to_be_visible()
        shot(button)


def test_f05_x68_j9_j16_read_only_workflow_playback_and_return(browser_page, locale):
    page, shot, expect = browser_page
    page.goto("/#help")
    demo = page.get_by_role(
        "button", name="View the workflow demo" if locale == "en" else "查看流程演示"
    )
    expect(demo).to_be_visible()
    shot("help")
    demo.click()
    source_label = "MIMIC-IV · read-only" if locale == "en" else "MIMIC-IV · 只读"
    expect(page.get_by_text(source_label, exact=True)).to_be_visible()
    composer = page.locator(f"{FIRST}:visible, [data-gpi-input]:visible")
    expect(composer).to_have_count(0)
    page.locator('[data-gpi-walk="pause"]').click()
    expect(page.locator('[data-gpi-walk="play"]')).to_be_visible()
    shot("paused")
    page.locator('[data-gpi-walk="play"]').click()
    expect(page.locator("[data-gpi-walk-beat]").first).to_be_visible()
    shot("playing")
    page.locator('[data-gpi-walk="skip"]').click()
    expect(page.locator('[data-gpi-walk="restart"]')).to_be_visible()
    expect(composer).to_have_count(0)
    shot("replay-complete")
    page.locator("[data-gpi-walk-root] [data-gpi-demo-exit]").last.click()
    expect(page.locator("[data-gpi-walk-root]")).to_have_count(0)
    expect(page.locator(CARD).first).to_be_visible()
    shot("returned-to-workspace")


@pytest.mark.parametrize("web_launch", ["demo"], indirect=True)
def test_f06_f12_j2_j3_prepare_without_model_and_reopen(browser_page, model_server):
    page, shot, expect = browser_page
    endpoint = f"{PI}/status"
    before = get(page, endpoint)["runtime"]["configuration"]
    prepare(page, expect, shot)
    assert not before.get("connection_verified")
    assert get(page, endpoint)["runtime"]["configuration"] == before
    page.reload()
    catalog = get(page, "/api/demo-sources")
    demo = next(source for source in catalog["sources"] if source["id"] == DEMO)
    assert demo["status"]["export_ready"] and demo["status"]["registered"]
    page.goto("/#guided")
    connect(page, model_server, expect, shot)


@pytest.fixture
def connected_demo(browser_page, model_server):
    page, shot, expect = browser_page
    prepare(page, expect, shot)
    page.goto("/#guided")
    connect(page, model_server, expect, shot)
    return browser_page


@pytest.mark.xfail(strict=True, reason="X192", raises=JourneyDefect)
@pytest.mark.parametrize("web_launch", ["demo"], indirect=True)
def test_f07_x64_j5_plain_demo_chat_and_receipt(connected_demo):
    page, shot, expect = connected_demo
    session, job = confirm_demo(page, expect, shot, COUNT_QUESTION)
    opened = answer_and_receipt(page, expect, shot, session, job, COUNT_ANSWER)
    plan = page.locator("[data-gpi-cancel-child-job]")
    archived = any(row["kind"] == "agent-run" for row in opened["archived_child_jobs"])
    if archived or plan.is_visible():
        shot("unexpected-research-plan")
        raise JourneyDefect("Confirming the demo launched a research plan")


@pytest.mark.xfail(strict=True, reason="X193", raises=JourneyDefect)
@pytest.mark.parametrize("web_launch", ["demo"], indirect=True)
def test_f10_x69_j18_language_preserves_loaded_study(connected_demo, locale):
    page, shot, expect = connected_demo
    question = "Describe an ICU stay without analyzing the MIMIC-IV demo."
    session, _ = confirm_demo(page, expect, shot, question)
    reply = page.get_by_text("An ICU stay is one episode of ICU care.", exact=True).first
    expect(reply).to_be_visible()
    expect(page.locator("[data-gpi-send]:not([data-gpi-queue-send])")).to_be_visible()
    source = get(page, session)["session"]["data_source_authorization"]["source"]
    active = urlsplit(page.url).query
    lost = []
    for lang in ("zh", "en") if locale == "en" else ("en", "zh"):
        toggle = page.locator("[data-lang-toggle]:visible").first
        toggle.click()
        expect(toggle).to_contain_text("EN" if lang == "zh" else "中")
        page.locator(".gpi-restoring").wait_for(state="hidden")
        shot(f"switched-{lang}")
        send = page.get_by_role("button", name="发送" if lang == "zh" else "Send", exact=True)
        if not reply.is_visible() or not send.is_visible() or urlsplit(page.url).query != active:
            lost.append(lang)
        selected = get(page, session)["session"]["data_source_authorization"]["source"]
        assert selected["identity_sha256"] == source["identity_sha256"]
    if lost:
        raise JourneyDefect(f"Active conversation disappeared in {', '.join(lost)}")


@pytest.mark.parametrize("web_launch", ["update"], indirect=True)
def test_f11_j10_update_prompt_uses_checked_candidate(browser_page, locale):
    page, shot, expect = browser_page
    page.goto("/#help")
    candidate = f"EasyICU {harness.UPDATE_VERSION}"
    heading = candidate + (" is available" if locale == "en" else " 可以更新了")
    dialog = page.get_by_role("dialog", name=heading)
    expect(dialog).to_be_visible()
    expect(dialog.get_by_text("Synthetic release note")).to_be_visible()
    shot("candidate-prompt")
    payload = action(page, '[data-update-dialog="download"]', "/api/help/update-check/open")
    assert payload["opened"] and payload["release_url"] == harness.UPDATE_URL
    expect(dialog).to_have_count(0)
    shot("download-dispatched")


if __name__ == "__main__":
    from uvicorn.main import main

    configure_server()
    main()
