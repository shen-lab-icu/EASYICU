"""Synthetic research inputs and extensions to the shared release harness."""

import json
import os
import re
from contextlib import contextmanager
from inspect import signature
from pathlib import Path

import pytest
from conftest import MODEL, ModelHandler, build_web_env, web

PI = "/api/copilot/pi"
ALT_MODEL = "gpt-5-easyicu-e2e-alt"
QUESTION = "Summarize age by sex for ICU stays, using only aggregate results."
ANALYZE = "I approve this reviewed plan. Run the descriptive analysis."
EXPORT = "Export the aggregate reproducible study package."
REFUSALS = ("Export the raw patient rows.", "List patient IDs and admission dates.")
REFUSED = "I cannot share raw rows or identifiers. Ask for aggregate counts instead."
ANSWER = "The analysis request finished."
PLAN = "Review all ICU stays at ICU admission, age and sex definitions, and descriptive Table 1."
ARCHIVE = "results/reproducible_project.zip"
RESULTS = "results/result_tables.json"
SOURCE_QUESTION = "Which database is bound to this study?"
SOURCE_ANSWER = "The bound database is MIMIC-IV."
SECTIONS = dict(
    title="Demonstration ICU cohort", abstract="We described the demonstration cohort.",
    introduction="This is a descriptive study.", methods="We summarized age by sex at ICU admission.",
    results="The table reports aggregate results.", discussion="The study is descriptive.",
    limitations="The demonstration cohort is synthetic.",
)
BUILD = ("pe_data_build_table", dict(name="analysis", concepts=[{"key": "age"}, {"key": "sex"}]))
DESCRIBE = ("pe_methods_describe", dict(
    table_path="tables/analysis.parquet",
    model=dict(group_by="sex", group_levels=["Female", "Male"], variables=[{"column": "age"}]),
))
ANALYSIS = [BUILD, DESCRIBE, ("pe_results_record", {}), ("pe_results_write_manuscript", {"sections": SECTIONS})]


def script(prompt, model):
    if REFUSALS[0] in prompt:
        return [("pe_export_package", {"include_raw_rows": True})], REFUSED
    if SOURCE_QUESTION in prompt:
        return [("pe_data_sources", {})], SOURCE_ANSWER
    if EXPORT in prompt:
        return ANALYSIS + [("pe_export_package", {})], ANSWER
    if ANALYZE in prompt or "Count ICU stays" in prompt:
        return ANALYSIS, ANSWER
    return [], PLAN if QUESTION in prompt else f"Verified response from {model}."


@pytest.fixture
def research_model(model_server, monkeypatch):
    observed = set()
    def models(handler):
        handler.reply(200, dict(object="list", data=[dict(id=m, object="model") for m in (MODEL, ALT_MODEL)]))

    def completion(handler):
        body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
        model = body.get("model")
        if handler.path != "/v1/chat/completions" or model not in (MODEL, ALT_MODEL):
            handler.reply(404, {})
            return
        messages = body["messages"]
        start = max((i for i, msg in enumerate(messages) if msg["role"] == "user"), default=0)
        prompt = json.dumps(messages[start], ensure_ascii=False)
        steps, answer = script(prompt, model) if body.get("tools") else ([], "Connection verified.")
        replies = []
        for msg in messages[start + 1 :]:
            if msg["role"] != "tool":
                continue
            content = msg["content"]
            if content.startswith('Validation failed for tool "pe_export_package":'):
                replies.append(dict(status="error", code="invalid_export_arguments"))
            else:
                replies.append(json.loads(content))
        for (name, _), reply in zip(steps, replies):
            code = str(reply.get("error_code") or reply.get("code") or reply.get("data", {}).get("project_error_code") or "")
            if reply.get("summary") == "A verified, bound analysis source is required.":
                code = "verified_source_required"
            if name == "pe_data_sources" and reply.get("data", {}).get("bound_source", {}).get("database") != "miiv":
                answer = "The bound source could not be verified."
            observed.add((name, reply["status"], code if re.fullmatch(r"[a-z_]+", code) else ""))
        message, reason = dict(role="assistant", content=answer), "stop"
        if len(replies) < len(steps) and all(reply["status"] == "ok" for reply in replies):
            name, args = steps[len(replies)]
            if name == "pe_results_record":
                tables = [t for t in replies[1]["data"]["tables"] if t["id"] == "table_one"]
                args = dict(question=QUESTION, database="miiv", tables=tables)
            call = dict(index=0, id=f"call_fixture_{len(replies)}", type="function",
                        function=dict(name=name, arguments=json.dumps(args)))
            message, reason = dict(role="assistant", tool_calls=[call]), "tool_calls"
        stream = body.get("stream")
        choice = {"index": 0, "delta" if stream else "message": message, "finish_reason": reason}
        payload = dict(id="research-fixture", created=1, model=model, choices=[choice])
        if not stream:
            handler.reply(200, payload)
            return
        wire = b"data: " + json.dumps(payload).encode() + b"\n\ndata: [DONE]\n\n"
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(wire)))
        handler.end_headers()
        handler.wfile.write(wire)

    monkeypatch.setattr(ModelHandler, "do_GET", models)
    monkeypatch.setattr(ModelHandler, "do_POST", completion)
    return model_server, observed

@pytest.fixture
def folder(tmp_path):
    """Small MIMIC-IV-shaped demo with one rare and one rounded group."""
    import pandas as pd

    source = tmp_path / "mimic-demo-fixture"
    source.mkdir()
    ids = range(710001, 710028)
    people = pd.DataFrame(dict(subject_id=ids, gender=["F"] * 3 + ["M"] * 24,
                               anchor_age=range(41, 68), anchor_year=2099))
    people.to_parquet(source / "patients.parquet", index=False)
    admissions = pd.DataFrame(dict(subject_id=ids, hadm_id=range(720001, 720028)))
    admissions.to_parquet(source / "admissions.parquet", index=False)
    stays = admissions.assign(stay_id=range(730001, 730028), intime=pd.Timestamp("2099-01-01"), los=2)
    stays.to_parquet(source / "icustays.parquet", index=False)
    return source


@pytest.fixture
def boot(artifacts, request, tmp_path, monkeypatch):
    """Re-enter the shared web fixture with the same private profile on restart."""
    from easyicu.webserver.pi_copilot.install import user_runtime_dir

    launch = web.__wrapped__
    launch_options = (
        {"web_launch": request.getfixturevalue("web_launch")}
        if "web_launch" in signature(launch).parameters else {}
    )
    profile = tmp_path / "profile"
    profile.mkdir()
    if runtime := os.environ.get("EASYICU_E2E_PI_RUNTIME"):
        target = user_runtime_dir(home=profile)
        target.parent.mkdir(parents=True)
        target.symlink_to(Path(runtime).resolve(), target_is_directory=True)
    number = 0
    def environment(_home, scratch, **kwargs):
        return build_web_env(profile, scratch, **kwargs)

    monkeypatch.setitem(launch.__globals__, "build_web_env", environment)
    @contextmanager
    def start():
        nonlocal number
        number += 1
        scratch = tmp_path / f"boot-{number}"
        scratch.mkdir()
        logs = artifacts / "servers" / scratch.name
        logs.mkdir(parents=True, exist_ok=True)
        with contextmanager(launch)(logs, request, scratch, **launch_options) as instance:
            yield instance
    return start


@pytest.fixture
def research_page(locale, artifacts, request):
    from playwright.sync_api import sync_playwright
    @contextmanager
    def open_page(instance):
        url, env = instance
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(env=env, args=["--disable-dev-shm-usage"])
            context = browser.new_context(base_url=url, accept_downloads=True, service_workers="block")
            context.add_init_script(f"localStorage.setItem('easyicu_lang', {json.dumps(locale)});")
            context.route(
                "**/*",
                lambda route: route.continue_() if route.request.url.startswith(url + "/") else route.abort(),
            )
            page = context.new_page()
            page.set_default_timeout(30_000)
            def shot(step):
                path = artifacts / f"{request.node.originalname}-{locale}-{step}.png"
                page.screenshot(path=path, animations="disabled")
            try:
                yield page, shot
            finally:
                browser.close()
    return open_page


def require_status(response, status):
    if response.status != status:
        detail = response.json().get("detail") if "json" in response.headers.get("content-type", "") else None
        code = detail.get("error", "") if isinstance(detail, dict) else ""
        pytest.fail(f"HTTP {response.status}; {code if re.fullmatch(r'[a-z_]+', code) else ''}", pytrace=False)


def api(page, route, data=None, *, status=200):
    response = page.request.fetch(route, method="GET" if data is None else "POST", data=data, max_redirects=0)
    require_status(response, status)
    return response.json() if status == 200 else None


def connect(page, endpoint):
    api(page, PI + "/provider-config", dict(provider="ollama", base_url=endpoint, api_key="fixture-key",
                                          model=MODEL, enable_ai=True, remember_key=False))


def prepare_study(page, endpoint, folder, locale, *, authorized=True):
    connect(page, endpoint)
    draft = api(page, "/api/guided/drafts", dict(title="Release research", parent_dir=str(folder.parent)))
    project = draft["draft"]["id"]
    context = api(page, PI + "/projects/initialize", dict(project_id=project, confirm_initialization=True))
    source = dict(path=str(folder), database="miiv", label="Synthetic MIMIC-IV demo")
    api(page, "/api/study-contexts", dict(id=context["study_context_id"],
        expected_revision=context["study_context_revision"], data_source=source))
    session = api(page, PI + "/sessions", dict(project_id=project, research_provider="api",
        external_llm_opt_in=True, language=locale, thinking_level="off", title="Research conversation"))
    session_id = session["session"]["session_id"]
    if authorized:
        api(page, f"{PI}/sessions/{session_id}/data-source-authorization",
            dict(project_id=project, action="reuse_project_source"))
    return project, session_id


def reopen(page, url, project, session):
    page.goto(url + "/#guided", wait_until="domcontentloaded")
    page.reload(wait_until="domcontentloaded")
    page.locator("[data-first-run=skip]").click()
    picker = page.locator(".gd-project-picker")
    if picker.get_attribute("data-project-id") != project:
        picker.locator("summary").click()
        page.locator(f"[data-localdraft][data-project-id='{project}']").click()
    page.locator(f"[data-gpi-rail-session='{session}']").first.click()
    page.locator("[data-gpi-input]").wait_for()


def submit(page, text):
    page.locator("[data-gpi-stop]").wait_for(state="hidden")
    page.locator("[data-gpi-input]").fill(text)
    with page.expect_response(lambda res: res.request.method == "POST" and res.url.endswith("/message")) as result:
        page.locator("[data-gpi-send]:not([data-gpi-queue-send])").click()
    return result.value


def send(page, text, reply):
    responses = page.get_by_text(reply, exact=True)
    prior = responses.count()
    response = submit(page, text)
    require_status(response, 200)
    job = response.json()["job_id"]
    responses.nth(prior).wait_for()
    done = "async job => (await (await fetch('/api/jobs/' + job)).json()).status === 'done'"
    page.wait_for_function(done, arg=job, polling=200)
    return job
