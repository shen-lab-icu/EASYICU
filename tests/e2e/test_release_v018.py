"""Bilingual headless release v0.1.8 checks, with one pytest test per assertion."""

import os
import subprocess
from pathlib import Path

from conftest import AUTH_URL, DEVICE_CODE, DEVICE_URL, MODEL


def browser_check(assertion, web, locale, artifacts, model_url=""):
    url, env = web
    driver = Path(os.environ["EASYICU_E2E_PLAYWRIGHT_DRIVER"]).resolve()
    script = Path(__file__).with_suffix(".cjs")
    command = [str(driver / "node"), str(script), str(driver / "package")]
    command += [assertion, locale, url, str(artifacts), model_url]
    command += [MODEL, AUTH_URL, DEVICE_URL, DEVICE_CODE]
    subprocess.run(command, check=True, env=env, timeout=90)


def test_a1_example_cards_before_login(web, locale, artifacts):
    browser_check("A1", web, locale, artifacts)


def test_a2_example_fills_composer_and_opens_connect(web, locale, artifacts):
    browser_check("A2", web, locale, artifacts)


def test_a3_chatgpt_url_and_device_code(web, locale, artifacts, model_server):
    browser_check("A3", web, locale, artifacts, model_server)


def test_a4_missing_codex(web, locale, artifacts):
    browser_check("A4", web, locale, artifacts)


def test_a5_help_settings_data_and_workflow_demo(web, locale, artifacts):
    browser_check("A5", web, locale, artifacts)
