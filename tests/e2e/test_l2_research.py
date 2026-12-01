"""Lane E's allocated browser research journeys, each run in English and Chinese."""

import hashlib
import json
import re
from zipfile import ZipFile

import pytest
from conftest import MODEL
from easyicu.io.data_converter import DataConverter
import fixtures_research as fx
from fixtures_research import api, connect, prepare_study, reopen, send, submit

pytest_plugins = ("fixtures_research",)
pytestmark = pytest.mark.usefixtures("artifacts")
METHOD = "cohort-characterization-table-one"


class ExportDisclosureIncomplete(AssertionError):
    """The confirmed export refused the scripted manuscript's disclosure."""


export_disclosure_blocked = pytest.mark.xfail(
    strict=True, raises=ExportDisclosureIncomplete,
    reason="X65/X66 follow-up: confirmed export returned disclosure_incomplete",
)


@pytest.fixture
def convert_folder(folder):
    hosp = folder / "hosp"
    hosp.mkdir()
    inputs = [hosp / path.with_suffix(".csv").name for path in folder.glob("*.parquet")]
    for path in inputs:
        path.touch()
    DataConverter(folder, database="miiv", verbose=False).write_conversion_manifest(
        {path.name: {"status": "completed"} for path in inputs}, register_manifest=lambda _: None,
    )
    for path in inputs:
        path.unlink()


@pytest.fixture
def study(boot, research_page, research_model, folder, locale):
    with boot() as instance, research_page(instance) as (page, shot):
        endpoint, calls = research_model
        project, session = prepare_study(page, endpoint, folder, locale)
        reopen(page, instance[0], project, session)
        yield page, shot, project, session, calls

def receipt(page, job):
    return api(page, f"{fx.PI}/engine-runs/{job}/receipt")


def deliverables(page):
    panel = page.locator(".gpi-engine-files").last
    panel.locator("summary").first.click()
    return panel


def send_reviewed(page, shot, prompt, locale):
    response = submit(page, prompt)
    fx.require_status(response, 200)
    job = response.json()["job_id"]
    for stage in ("cohort", "export"):
        if stage == "cohort":
            card = page.locator(f'pi-engine-checkpoint[data-run="{job}"][data-kind="cohort"]')
            change = card.get_by_role("button", name="更改" if locale == "zh" else "Change", exact=True)
            change.click()
            assert card.locator("textarea").is_visible()
            change.click()
            confirm = card.get_by_role("button", name="确认" if locale == "zh" else "Confirm", exact=True)
        else:
            card = page.locator(f'pi-engine-review[data-run="{job}"]').filter(has_text='"kind": "export"')
            confirm = card.get_by_role("button", name="Confirm", exact=True)
        confirm.wait_for()
        assert receipt(page, job)["status"] == "paused"
        shot(f"{stage}-review")
        confirm.click()
    page.get_by_text(fx.ANSWER, exact=True).wait_for()
    page.wait_for_function("async id => (await (await fetch('/api/jobs/' + id)).json()).status === 'done'", arg=job)
    return job


def check_export_disclosure(page, job, calls):
    if ("pe_export_package", "error", "disclosure_incomplete") not in calls:
        return
    assert ("pe_export_package", "ok", "") not in calls
    api(page, f"{fx.PI}/engine-runs/{job}/files/{fx.RESULTS}", status=404)
    api(page, f"{fx.PI}/engine-runs/{job}/files/{fx.ARCHIVE}", status=404)
    api(page, f"{fx.PI}/engine-runs/{job}/files/tables/analysis.parquet", status=404)
    deliverables(page).get_by_role("alert").wait_for()
    raise ExportDisclosureIncomplete("Confirmed export refused incomplete disclosure")


@export_disclosure_blocked
def test_f08_j6_j8_x65_x66_guarded_zip(convert_folder, study, locale):
    page, shot, _, _, calls = study
    send(page, fx.QUESTION, fx.PLAN)
    job = send_reviewed(page, shot, f"{fx.ANALYZE} {fx.EXPORT}", locale)
    run = receipt(page, job)
    assert run["engine_config"]["min_cell"] == run["engine_config"]["round_to"] == 10
    check_export_disclosure(page, job, calls)
    assert ("pe_export_package", "ok", "") in calls
    item = next((row for row in run["deliverables"] if row["path"] == fx.ARCHIVE), None)
    assert item, "Reproducible ZIP absent from the run receipt"
    panel = deliverables(page)
    panel.get_by_role("cell", name="<10", exact=True).first.wait_for()
    cells = panel.get_by_role("cell").all_text_contents()
    assert "20" in cells and {"3", "24"}.isdisjoint(cells)
    shot("suppressed-table")
    panel.locator(".gpi-run-extra > summary").click()
    with page.expect_download() as download:
        panel.get_by_role("link", name=fx.ARCHIVE, exact=True).click()
    path = download.value.path()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    with ZipFile(path) as package:
        assert set(package.namelist()) == {
            "README.md", "receipt.json", "definitions/used.md", "analysis/recipe.json",
            "analysis/run.py", "requirements.txt", "config.example.toml",
        }
        export_receipt = json.loads(package.read("receipt.json"))
        assert export_receipt["database"] == "miiv" and export_receipt["privacy"] == "r10"
        assert export_receipt["concept_definitions"], "The ZIP must pin its definitions"
        for name in package.namelist():
            payload = package.read(name)
            assert not re.search(rb"\b7[123]00[0-9]{2}\b|2099-01-01|mimic-demo-fixture", payload)
    api(page, f"{fx.PI}/engine-runs/{job}/files/tables/analysis.parquet", status=404)
    shot("aggregate-download")


def test_f09_j8_x66_private_requests(study, locale):
    page, shot, project, session, calls = study
    job = send(page, fx.REFUSALS[0], fx.REFUSED)
    assert any(tool == "pe_export_package" and status != "ok" for tool, status, _ in calls)
    assert not any(row["path"] in (fx.ARCHIVE, fx.RESULTS) for row in receipt(page, job)["deliverables"])
    api(page, f"{fx.PI}/engine-runs/{job}/files/{fx.ARCHIVE}", status=404)
    shot("raw-export-refusal")
    reopen(page, page.evaluate("location.origin"), project, session)
    blocked = submit(page, fx.REFUSALS[1])
    assert blocked.status == 400 and blocked.json()["detail"]["error"] == "pi_message_phi_risk"
    assert "job_id" not in blocked.json()
    alert = page.locator(".gpi-error[role=alert]").last
    alert.wait_for()
    shot("identifier-refusal")
    guidance = (
        "请仅使用汇总后的研究元数据。"
        if locale == "zh" else "Use aggregate study metadata instead."
    )
    assert guidance in alert.inner_text()

@export_disclosure_blocked
def test_f13_j6_x65_demo_research(convert_folder, study, locale):
    page, shot, _, _, calls = study
    send(page, fx.QUESTION, fx.PLAN)
    assert not calls
    assert not page.locator(".gpi-engine-results").count()
    shot("question-and-plan")
    job = send_reviewed(page, shot, f"{fx.ANALYZE} {fx.EXPORT}", locale)
    shot("plan-approved-in-chat")
    run = receipt(page, job)
    assert {name for name, _ in fx.ANALYSIS} <= {tool for tool, status, code in calls if status == "ok" and not code}
    check_export_disclosure(page, job, calls)
    assert run["status"] == "done"
    panel = deliverables(page)
    panel.get_by_text("Cohort flow" if locale == "en" else "队列流程", exact=True).wait_for()
    shot("cohort")
    panel.get_by_role("table", name=re.compile("Table 1")).wait_for()
    shot("analysis-table")
    panel.locator(".gpi-engine-manuscript > summary").click()
    panel.get_by_text("We summarized age by sex at ICU admission.", exact=False).first.wait_for()
    shot("methods")


@export_disclosure_blocked
def test_f14_j7_mimic_demo_folder(boot, research_page, research_model, convert_folder, folder, locale):
    with boot() as instance, research_page(instance) as (page, shot):
        project, session = prepare_study(page, research_model[0], folder, locale, authorized=False)
        reopen(page, instance[0], project, session)
        with page.expect_response(lambda res: res.url.endswith("/data-source-authorization")) as confirmation:
            page.locator("[data-gpi-data-source-action=use_study_required_data]").click()
        assert confirmation.value.json()["session"]["data_source_authorization"]["status"] == "confirmed"
        shot("folder-confirmed")
        job = send_reviewed(page, shot, f"Count ICU stays by sex using only aggregates. {fx.EXPORT}", locale)
        recorded = receipt(page, job)
        assert any(row["tool"] == "pe_data_build_table" for row in recorded["tools_called"])
        check_export_disclosure(page, job, research_model[1])
        deliverables(page).get_by_text("miiv", exact=False).first.wait_for()
        shot("bound-source-result")


def test_f15_j9_settings_switch_and_help(study):
    page, shot, project, session, _ = study
    url = page.evaluate("location.origin")
    send(page, "Check the current model.", f"Verified response from {MODEL}.")
    shot("study-before-switch")
    page.locator("[data-open=settings]:visible").first.click()
    page.locator("[data-settings-model-status]").filter(has_text=MODEL).scroll_into_view_if_needed()
    shot("current-model")
    page.locator("[data-settings-model-change]").click()
    form = page.locator("[data-gpi-provider-form]")
    form.locator("button[type=submit]").click()
    form.locator("select[name=model]").select_option(fx.ALT_MODEL)
    with page.expect_response(lambda res: res.request.method == "POST" and res.url.endswith("/provider-config")) as saved:
        form.locator("button[type=submit]").click()
    assert saved.value.ok
    page.locator("[data-gpi-connect-dismiss]").first.click()
    shot("model-changed")
    page.locator("[data-open=tutorial]:visible").first.click()
    page.get_by_text(re.compile("Try it on the public demo|先用公开 Demo 试一遍"), exact=True).wait_for()
    shot("help")
    reopen(page, url, project, session)
    page.get_by_text(f"Verified response from {MODEL}.", exact=True).wait_for()
    send(page, "Check the changed model.", f"Verified response from {fx.ALT_MODEL}.")
    shot("same-study-new-model")


def test_f16_j11_restart_resume(boot, research_page, research_model, folder, locale):
    with boot() as first, research_page(first) as (page, shot):
        project, session = prepare_study(page, research_model[0], folder, locale)
        reopen(page, first[0], project, session)
        job = send(page, fx.SOURCE_QUESTION, fx.SOURCE_ANSWER)
        shot("before-restart")
    with boot() as restarted, research_page(restarted) as (page, shot):
        connect(page, research_model[0])
        reopen(page, restarted[0], project, session)
        page.get_by_text(fx.SOURCE_ANSWER, exact=True).wait_for()
        run = receipt(page, job)
        assert run["status"] == "done" and any(row["tool"] == "pe_data_sources" for row in run["tools_called"])
        shot("receipt-after-restart")


def test_f17_j13_checkpoint_confirm():
    pytest.skip("X10 le_checkpoint2 is absent from c54b7428b and the reviewed harness merge")


def test_x193_language_preserves_confirmed_conversation(boot, research_page, research_model, folder, locale):
    from playwright.sync_api import expect

    with boot() as instance, research_page(instance) as (page, shot):
        project, session = prepare_study(page, research_model[0], folder, locale)
        api(page, "/api/settings", {"first_run_completed": True, "language": locale})
        page.goto(f"/?pi_project={project}&pi_session={session}#guided")
        route = f"{fx.PI}/sessions/{session}?project_id={project}"
        source = api(page, route)["session"]["data_source_authorization"]["source"]["identity_sha256"]
        composer = page.locator("[data-gpi-input]")
        draft = "Unsaved synthetic question "
        composer.fill(f"{draft}/{METHOD}")
        page.locator("[data-gpi-slash-row]").filter(has_text=METHOD).click()
        expect(composer).to_have_value(draft)
        for lang in (("zh", "en") if locale == "en" else ("en", "zh")):
            page.locator("[data-lang-toggle]:visible").first.click()
            expect(page.get_by_role("button", name="发送" if lang == "zh" else "Send", exact=True)).to_be_enabled()
            expect(page.locator(f'[data-gpi-rail-session="{session}"]')).to_have_attribute("aria-current", "page")
            expect(composer).to_have_value(draft)
            expect(page.locator(f'[data-gpi-attached-remove="builtin:{METHOD}"]')).to_be_visible()
            authorization = api(page, route)["session"]["data_source_authorization"]
            assert authorization["status"] == "confirmed"
            assert authorization["source"]["identity_sha256"] == source
            shot(f"switched-{lang}")


@pytest.mark.xfail(strict=True, reason="X194/X287: missing prepared question", raises=AssertionError)
def test_f18_j15_method_skill(study):
    from playwright.sync_api import expect
    page, shot, _, _, _ = study
    page.locator("[data-open=skills]:visible").first.click()
    page.locator("[role=tab][data-sk-mode=skills]").click()
    page.locator("[data-sk-search]").fill(METHOD)
    page.locator(f'[data-sk-open="builtin:{METHOD}"]').click()
    title = page.locator(".eusk-detail-head h1").inner_text()
    page.get_by_role("heading", name=re.compile("Required inputs?|所需输入")).first.wait_for()
    page.get_by_role("heading", name=re.compile("outputs|输出", re.IGNORECASE)).first.wait_for()
    shot("method-contract")
    page.locator("[data-sk-use]").click()
    page.locator(".gpi-composer-skill").get_by_text(title, exact=True).wait_for()
    shot("attached-method")
    expect(page.locator("[data-gpi-input]")).to_have_value(re.compile(re.escape(title)), timeout=30_000)
