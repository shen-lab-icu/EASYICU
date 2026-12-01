"""The desktop new-version check: which release counts, and quiet failure."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import socket
from threading import Event
from types import SimpleNamespace
import urllib.error

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import pytest

import easyicu
from easyicu.webserver import update_check
from easyicu.webserver.routes import trust_help

PAGE = "https://github.com/shen-lab-icu/EASYICU/releases/tag/"
NOW = datetime(2026, 10, 28, tzinfo=timezone.utc)


def release(tag, *, draft=False, prerelease=True, url=None):
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease, "html_url": url or PAGE + tag}


@pytest.fixture(autouse=True)
def desktop(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    monkeypatch.setenv("EASYICU_DEPLOYMENT", "desktop")
    for name in ("EASYICU_HOSTED", update_check.FEED_ENV, update_check.SWITCH_ENV):
        monkeypatch.delenv(name, raising=False)
    update_check.reset_cache()
    yield
    update_check.reset_cache()


def feed(rows, calls=None):
    def fetch(url):
        if calls is not None:
            calls.append(url)
        return rows
    return fetch


def test_a_published_pre_release_is_an_update_and_other_tags_are_not():
    rows = [
        release("official-demo-data-v1", prerelease=False),  # GitHub's "Latest", not an app version
        release("v0.3.0", draft=True),  # never listed anonymously, but never trusted either
        release("v0.2.0"),
        release("v0.1.5"),
        release("v9.9.9", url="https://example.org/v9.9.9"),
        release("v0.2"),
    ]
    status = update_check.update_status(current="0.1.0", fetch=feed(rows))
    assert status["status"] == "update_available"
    assert status["latest_version"] == "0.2.0"
    assert status["release_url"] == PAGE + "v0.2.0"
    assert status["prerelease"] is True


@pytest.mark.parametrize(("current", "expected"), [("0.9.0", "update_available"), ("0.10.0", "current"), ("0.11.0", "current")])
def test_versions_compare_numerically(current, expected):
    status = update_check.update_status(current=current, fetch=feed([release("v0.2.0"), release("v0.10.0")]))
    assert (status["status"], status["latest_version"]) == (expected, "0.10.0")


@pytest.mark.parametrize("failure", [
    urllib.error.URLError("offline"), socket.timeout("timed out"), TimeoutError(), ConnectionResetError(),
    urllib.error.HTTPError(update_check.DEFAULT_FEED, 403, "rate limited", {}, None),
    json.JSONDecodeError("bad", "x", 0), ValueError("feed_too_large"),
])
def test_an_offline_or_failed_fetch_is_quiet(failure):
    def fetch(url):
        raise failure
    status = update_check.update_status(current="0.1.0", fetch=fetch)
    assert status == {"schema_version": update_check.SCHEMA, "status": "unavailable", "current_version": "0.1.0"}


@pytest.mark.parametrize("reply", [None, {}, {"message": "Not Found"}, [None, "v0.2.0", {"tag_name": "v0.2.0"}]])
def test_a_malformed_reply_is_unavailable(reply):
    assert update_check.update_status(current="0.1.0", fetch=feed(reply))["status"] == "unavailable"


def test_an_unparseable_current_version_never_claims_an_update():
    assert update_check.update_status(current="0+unknown", fetch=feed([release("v0.2.0")]))["status"] == "unavailable"


def test_one_answered_request_per_process_and_a_failure_is_asked_again():
    calls = []

    def offline(url):
        calls.append(url)
        raise urllib.error.URLError("offline")
    assert update_check.update_status(current="0.1.0", fetch=offline)["status"] == "unavailable"
    for _ in range(3):
        status = update_check.update_status(current="0.1.0", fetch=feed([release("v0.2.0")], calls))
        assert status["status"] == "update_available"
    assert calls == [update_check.DEFAULT_FEED] * 2


@pytest.mark.parametrize("environment", [{"EASYICU_DEPLOYMENT": "server"}, {"EASYICU_HOSTED": "1"}])
def test_only_the_desktop_app_asks(monkeypatch, environment):
    if environment.get("EASYICU_DEPLOYMENT"):
        monkeypatch.setenv("EASYICU_DEPLOYMENT", environment["EASYICU_DEPLOYMENT"])
    if environment.get("EASYICU_HOSTED"):
        monkeypatch.setenv("EASYICU_HOSTED", "1")
    calls = []
    assert update_check.update_status(current="0.1.0", fetch=feed([], calls))["status"] == "not_desktop"
    assert calls == []
    with pytest.raises(PermissionError):
        update_check.snooze("0.2.0")


@pytest.mark.parametrize(("value", "allowed"), [
    ("https://mirror.hospital.example/easyicu/releases.json", True),
    ("http://127.0.0.1:9000/releases.json", True),
    ("http://localhost:9000/releases.json", True),
    ("http://mirror.hospital.example/releases.json", False),
    ("file:///etc/passwd", False),
    ("ftp://127.0.0.1/releases.json", False),
])
def test_a_feed_override_is_https_or_loopback(monkeypatch, value, allowed):
    monkeypatch.setenv(update_check.FEED_ENV, value)
    assert (update_check.feed_url() == value) is allowed
    calls = []
    status = update_check.update_status(current="0.1.0", fetch=feed([release("v0.2.0")], calls))
    assert status["status"] == ("update_available" if allowed else "disabled")
    assert calls == ([value] if allowed else [])


def test_the_switch_turns_the_check_off(monkeypatch):
    monkeypatch.setenv(update_check.SWITCH_ENV, "0")
    calls = []
    assert update_check.update_status(current="0.1.0", fetch=feed([release("v0.2.0")], calls))["status"] == "disabled"
    assert calls == []


def test_remind_later_lasts_a_day_for_that_version_only():
    # S3075 (user): the launch dialog's "Remind me later" asks again the next day, not a week later.
    fetch = feed([release("v0.2.0")])
    update_check.snooze("0.2.0", now=NOW)
    assert update_check.update_status(current="0.1.0", fetch=fetch, now=NOW + timedelta(hours=20))["status"] == "snoozed"
    assert update_check.update_status(current="0.1.0", fetch=fetch, now=NOW + timedelta(days=2))["status"] == "update_available"
    update_check.reset_cache()
    newer = feed([release("v0.2.0"), release("v0.3.0")])
    assert update_check.update_status(current="0.1.0", fetch=newer, now=NOW + timedelta(days=1))["status"] == "update_available"
    with pytest.raises(ValueError):
        update_check.snooze("../0.2.0")


def test_a_damaged_snooze_record_is_ignored(tmp_path):
    (tmp_path / ".easyicu").mkdir()
    (tmp_path / ".easyicu" / "desktop_update_check.json").write_text("{not json")
    assert update_check.update_status(current="0.1.0", fetch=feed([release("v0.2.0")]))["status"] == "update_available"


def test_download_opens_only_the_checked_release_page(monkeypatch):
    opened = []
    with pytest.raises(PermissionError):
        update_check.open_release_page(opener=opened.append)
    monkeypatch.setattr(easyicu, "__version__", "0.1.0")
    offer = update_check.update_status(current="0.1.0", fetch=feed([release("v0.2.0")]))
    assert update_check.open_release_page(offer["offer_token"], opener=lambda url: opened.append(url) or True)["opened"] is True
    assert opened == [PAGE + "v0.2.0"]

    def broken(url):
        raise OSError("no browser")
    assert update_check.open_release_page(offer["offer_token"], opener=broken) == {
        "schema_version": update_check.SCHEMA, "opened": False, "release_url": PAGE + "v0.2.0"}


def test_routes_answer_quietly_and_refuse_bad_input(monkeypatch):
    def offline(url):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr(update_check, "fetch_releases", offline)
    response = trust_help.get_update_check()
    assert json.loads(response.body)["status"] == "unavailable"
    assert response.headers["cache-control"] == "no-store"
    with pytest.raises(HTTPException) as caught:
        trust_help.snooze_update({"version": "latest"})
    assert caught.value.status_code == 400
    with pytest.raises(HTTPException) as caught:
        trust_help.open_update_page()
    assert caught.value.status_code == 409
    assert json.loads(trust_help.snooze_update({"version": "0.2.0"}).body)["status"] == "snoozed"


def test_the_clinician_preview_chain_is_offered_in_order():
    """0.1.4 is offered the 0.1.6 pre-release, and 0.1.6 is offered a later 0.1.7; suffixed tags never count."""
    shipped = [
        release("official-demo-data-v1", prerelease=False),
        release("v0.1.5", draft=True),
        release("v0.1.6"),
        release("v0.1.4"),
        release("v0.1.0-preview.1"),
    ]
    status = update_check.update_status(current="0.1.4", fetch=feed(shipped))
    assert (status["status"], status["latest_version"], status["prerelease"]) == ("update_available", "0.1.6", True)
    assert status["release_url"] == PAGE + "v0.1.6"
    update_check.reset_cache()
    assert update_check.update_status(current="0.1.6", fetch=feed(shipped))["status"] == "current"
    update_check.reset_cache()
    assert update_check.update_status(current="0.1.6", fetch=feed(shipped + [release("v0.1.7-rc.1")]))["status"] == "current"
    update_check.reset_cache()
    later = update_check.update_status(current="0.1.6", fetch=feed([release("v0.1.7", prerelease=False)] + shipped))
    assert (later["status"], later["latest_version"]) == ("update_available", "0.1.7")


def test_the_fetch_verifies_tls_with_certifi_and_uses_the_system_proxies(monkeypatch):
    """A frozen app has no system CA path: verify with certifi, through ProxyHandler, 10 s."""
    import certifi
    import ssl
    import urllib.request

    seen = {}
    real_context = ssl.create_default_context

    def context(*args, **kwargs):
        seen["cafile"] = kwargs.get("cafile")
        return real_context(*args, **kwargs)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, limit):
            return json.dumps([release("v0.2.0")]).encode()

    class Opener:
        def open(self, request, timeout):
            seen["timeout"] = timeout
            seen["url"] = request.full_url
            return Response()

    def build_opener(*handlers):
        seen["handlers"] = [type(handler).__name__ for handler in handlers]
        return Opener()

    monkeypatch.setattr(ssl, "create_default_context", context)
    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    status = update_check.update_status(current="0.1.0")
    assert status["status"] == "update_available"
    assert seen["cafile"] == certifi.where()
    assert "ProxyHandler" in seen["handlers"] and "HTTPSHandler" in seen["handlers"]
    assert seen["timeout"] == 10.0 and seen["url"] == update_check.DEFAULT_FEED


def test_a_failed_check_is_logged_by_class_only_and_retried_once_in_the_background(monkeypatch, caplog):
    timers = []

    class Timer:
        def __init__(self, seconds, function):
            self.seconds, self.function, self.daemon = seconds, function, False
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr(update_check.threading, "Timer", Timer)
    answers = [urllib.error.URLError("proxy.example.internal refused"), [release("v0.2.0")]]

    def flaky(url):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with caplog.at_level("WARNING", logger=update_check.__name__):
        assert update_check.update_status(current="0.1.0", fetch=flaky)["status"] == "unavailable"
        update_check.update_status(current="0.1.0", fetch=feed([]))  # a second failure-free call path
    assert "update check failed: URLError" in caplog.text
    assert "proxy.example.internal" not in caplog.text
    assert len(timers) == 1 and timers[0].seconds == 60.0 and timers[0].daemon is True


def test_the_background_retry_answers_the_next_page_load(monkeypatch):
    timers = []

    class Timer:
        def __init__(self, seconds, function):
            self.function, self.daemon = function, False
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr(update_check.threading, "Timer", Timer)
    answers = [TimeoutError(), [release("v0.2.0")]]

    def flaky(url):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert update_check.update_status(current="0.1.0", fetch=flaky)["status"] == "unavailable"
    timers[0].function()
    offline = feed(None)
    assert update_check.update_status(current="0.1.0", fetch=offline)["status"] == "update_available"


def test_the_dialog_summary_comes_from_the_release_body():
    body = (
        "**Clinician preview — not a final release.**\n"
        "- Not this one either: it comes before the What's new heading.\n\n"
        "**What's new in 0.2.0 / 本版更新**\n"
        "- **Sign in works.** Opens your [browser](https://example.org).\n"
        "- Codex is `included`.\n"
        "- Third.\n- Fourth.\n\n"
        "**Install**\n- Not this one.\n"
    )
    row = dict(release("v0.2.0"), body=body)
    status = update_check.update_status(current="0.1.0", fetch=feed([row]))
    assert status["summary"] == ["Sign in works. Opens your browser.", "Codex is included.", "Third."]
    plain = dict(release("v0.3.0"), body="Intro line\n- one\n- " + "x" * 200)
    update_check.reset_cache()
    summary = update_check.update_status(current="0.1.0", fetch=feed([plain]))["summary"]
    assert summary[0] == "one" and len(summary[1]) == update_check.SUMMARY_CHARS and summary[1].endswith("…")
    update_check.reset_cache()
    assert update_check.update_status(current="0.1.0", fetch=feed([release("v0.2.0")]))["summary"] == []


def test_refresh_query_bypasses_the_launch_cache(monkeypatch):
    calls = []
    releases = iter(("v0.2.0", "v0.3.0"))

    def fetch(url):
        calls.append(url)
        return [release(next(releases))]

    monkeypatch.setattr(update_check, "fetch_releases", fetch)
    app = FastAPI()
    app.include_router(trust_help.router)
    client = TestClient(app)
    path = "/api/help/update-check"

    first = client.get(path).json()
    assert first["latest_version"] == "0.2.0"
    assert client.get(path).json() == first
    refreshed = client.get(path, params={"refresh": "1"}).json()
    assert refreshed["latest_version"] == "0.3.0"
    assert refreshed["refreshed"] is True
    assert client.get(path).json()["latest_version"] == "0.3.0"
    assert len(calls) == 2


def test_manual_refresh_is_throttled_for_thirty_seconds(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(update_check, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    calls = []
    kwargs = {"current": "0.1.9", "fetch": feed([release("v0.2.0")], calls), "refresh": True}
    first = update_check.update_status(**kwargs)
    assert first["refreshed"] is True

    clock[0] += 29.9
    assert update_check.update_status(**kwargs) == dict(first, refreshed=False)
    assert len(calls) == 1

    clock[0] = 30.0
    assert update_check.update_status(**kwargs)["refreshed"] is True
    assert len(calls) == 2


def test_manual_check_shows_a_snoozed_update_and_keeps_the_record():
    version = "0.2.0"
    update_check.snooze(version, now=NOW)
    record = update_check._snooze_path()
    before = record.read_bytes()
    kwargs = {"current": "0.1.9", "fetch": feed([release("v" + version)]), "now": NOW}

    assert update_check.update_status(**kwargs)["status"] == "snoozed"
    for _ in range(2):
        assert update_check.update_status(**kwargs, refresh=True)["status"] == "update_available"
    assert update_check.update_status(**kwargs)["status"] == "snoozed"
    assert record.read_bytes() == before


@pytest.fixture
def update_route(monkeypatch):
    monkeypatch.setattr(easyicu, "__version__", "0.1.9")
    app = FastAPI()
    app.include_router(trust_help.router)
    return TestClient(app)


@pytest.mark.parametrize(("setting", "tag", "status"), [
    (None, "v0.1.9", "current"), (None, "v0.2.0", "update_available"),
    (None, None, "unavailable"), ("hosted", "v0.2.0", "not_desktop"),
    ("0", "v0.2.0", "disabled"), (" 0", None, "disabled"), ("False", None, "disabled"),
    ("OFF", None, "disabled"), ("no", None, "disabled"),
])
def test_manual_check_returns_the_typed_result(update_route, monkeypatch, setting, tag, status):
    mirror = "https://updates.example/releases.json"
    monkeypatch.setenv(update_check.FEED_ENV, mirror)
    if setting:
        monkeypatch.setenv("EASYICU_HOSTED" if setting == "hosted" else update_check.SWITCH_ENV,
                           "1" if setting == "hosted" else setting)
    calls = []
    monkeypatch.setattr(update_check, "fetch_releases", feed([release(tag)] if tag else None, calls))
    answer = update_route.get("/api/help/update-check?refresh=1")
    assert answer.status_code == 200 and answer.headers["cache-control"] == "no-store"
    assert (answer.json()["status"], answer.json()["current_version"]) == (status, "0.1.9")
    assert calls == ([mirror] if setting is None else [])


@pytest.mark.parametrize(("url", "body"), [
    ("https://releases.example/v0.2.0", ""), (update_check.REPOSITORY_RELEASES + "../outside", ""),
    (update_check.REPOSITORY_RELEASES + "%2e%2e/outside", ""),
    (update_check.REPOSITORY_RELEASES + "%252e%252e/outside", ""),
    (update_check.REPOSITORY_RELEASES + "..\\outside", ""), (update_check.REPOSITORY_RELEASES + ".. ", ""),
    (PAGE + "v0.2.0?note=\ud800", ""), (PAGE + "v0.2.0", "- \ud800"),
])
def test_only_serializable_trusted_releases_can_be_offered_or_opened(update_route, monkeypatch, url, body):
    monkeypatch.setenv(update_check.FEED_ENV, "https://updates.example/releases.json")
    monkeypatch.setattr(update_check, "fetch_releases", feed([dict(release("v0.2.0", url=url), body=body)]))
    path = "/api/help/update-check"
    assert update_route.get(path + "?refresh=1").json()["status"] == "unavailable"
    assert update_route.post(path + "/open").status_code == 409


@pytest.mark.parametrize("same_mirror", [True, False])
def test_a_waiting_check_observes_opt_out_before_cache_or_fetch(monkeypatch, same_mirror):
    calls = []
    fetch = feed([release("v0.2.0")], calls)
    update_check.update_status(fetch=fetch)
    if not same_mirror:
        monkeypatch.setenv(update_check.FEED_ENV, "https://updates.example/releases.json")
    queued = Event()
    effective_feed = update_check.feed_url

    def read_feed():
        url = effective_feed()
        queued.set()
        return url

    monkeypatch.setattr(update_check, "feed_url", read_feed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with update_check._lock:
            answer = pool.submit(update_check.update_status, fetch=fetch)
            assert queued.wait(5)
            monkeypatch.setenv(update_check.SWITCH_ENV, "0")
        assert answer.result(timeout=5)["status"] == "disabled"
    assert calls == [update_check.DEFAULT_FEED]


def test_manual_failure_on_a_new_mirror_replaces_the_previous_offer(update_route, monkeypatch):
    calls = []
    trusted_url = PAGE + "%E6%96%B0?note=%25#summary"
    def fetch(url):
        calls.append(url)
        if url != update_check.DEFAULT_FEED:
            raise json.JSONDecodeError("partial response", "[", 1)
        return [release("v0.2.0", url=trusted_url)]

    monkeypatch.setattr(update_check, "fetch_releases", fetch)
    path = "/api/help/update-check"
    offer = update_route.get(path + "?refresh=1").json()
    assert offer["release_url"] == trusted_url
    assert update_check.open_release_page(offer["offer_token"], opener=lambda url: url == trusted_url)["opened"]
    mirror = "https://updates.example/releases.json"
    monkeypatch.setenv(update_check.FEED_ENV, mirror)
    assert update_route.post(path + "/open").status_code == 409
    for _ in range(2):
        assert update_route.get(path + "?refresh=1").json()["status"] == "unavailable"
    assert calls == [update_check.DEFAULT_FEED, mirror]


@pytest.mark.parametrize("field", ["encoding", "body", "html_url"])
def test_invalid_unicode_leaves_no_cached_answer(update_route, monkeypatch, field):
    values = {"encoding": {"name": "\ud800"}, "body": {"body": "Intro \ud800\n- New"},
              "html_url": {"html_url": PAGE + "v0.3.0?note=\ud800"}}
    older = [release("v0.2.0")]
    invalid = json.dumps(older + [dict(release("v0.3.0"), **values[field])]).encode()
    bad_reply = invalid.replace(b"\\ud800", b"\xed\xa0\x80") if field == "encoding" else invalid
    replies = iter((bad_reply, json.dumps(older).encode()))
    monkeypatch.setattr(update_check, "_opener", lambda: SimpleNamespace(open=lambda *args, **kwargs: BytesIO(next(replies))))
    assert update_route.get("/api/help/update-check").json()["status"] == "unavailable"
    assert update_route.get("/api/help/update-check").json()["latest_version"] == "0.2.0"


@pytest.mark.parametrize("install", ["", "?install=1"])
def test_actions_require_the_active_offer(update_route, monkeypatch, install):
    path = "/api/help/update-check"
    opened = []
    monkeypatch.setattr(update_check, "fetch_releases", feed([release("v0.2.0")]))
    monkeypatch.setattr(update_check.webbrowser, "open", lambda url: opened.append(url) or True)
    action = path + "/open" + install
    token = {"offer_token": update_route.get(path).json()["offer_token"]}
    answer = update_route.post(action, json=token)
    assert answer.status_code == 200
    assert not install or answer.json() == {"version": "0.2.0"}
    for invalid in (None, "", "different-offer", {"version": "0.2.0"}):
        assert update_route.post(action, json={"offer_token": invalid}).json() == {"detail": "offer_changed"}
    for setting, value in ((update_check.SWITCH_ENV, "off"), (update_check.FEED_ENV, "https://mirror.example/feed"),
                           ("EASYICU_HOSTED", "1"), ("version", "0.1.8")):
        with monkeypatch.context() as changed:
            if setting == "version":
                changed.setattr(easyicu, "__version__", value)
            else:
                changed.setenv(setting, value)
            assert update_route.post(action, json=token).status_code == 409
    update_route.get(path + "?refresh=1")
    assert update_route.post(action, json=token).status_code == 409
    assert opened == ([] if install else [PAGE + "v0.2.0"])


@pytest.mark.parametrize("remaining_tag", ["v0.1.9", None], ids=["current-release", "empty-feed"])
def test_download_waits_for_refresh_that_withdraws_the_offer(update_route, monkeypatch, remaining_tag):
    path = "/api/help/update-check"
    refresh_started, finish_refresh = Event(), Event()
    opened = []
    monkeypatch.setattr(update_check, "fetch_releases", feed([release("v0.2.0")]))
    monkeypatch.setattr(update_check.webbrowser, "open", opened.append)
    token = {"offer_token": update_route.get(path).json()["offer_token"]}

    def withdraw_offer(url):
        refresh_started.set()
        assert finish_refresh.wait(5)
        return [release(remaining_tag)] if remaining_tag else []

    monkeypatch.setattr(update_check, "fetch_releases", withdraw_offer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        refresh = pool.submit(update_route.get, path + "?refresh=1")
        try:
            assert refresh_started.wait(5)
            download = pool.submit(update_route.post, path + "/open", json=token)
            with pytest.raises(TimeoutError):
                download.result(timeout=0.5)
        finally:
            finish_refresh.set()
        assert refresh.result(timeout=5).json()["status"] == ("current" if remaining_tag else "unavailable")
        response = download.result(timeout=5)
    assert (response.status_code, response.json()["detail"], opened) == (409, "offer_changed", [])


@pytest.mark.parametrize("failure", [TimeoutError, ConnectionResetError, UnicodeError])
def test_refresh_failure_keeps_the_checked_startup_download(update_route, monkeypatch, failure):
    path = "/api/help/update-check"
    opened = []
    monkeypatch.setattr(update_check.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(update_check, "fetch_releases", feed([release("v0.2.0")]))
    offer = update_route.get(path).json()

    def fail_refresh(url):
        raise failure()

    monkeypatch.setattr(update_check, "fetch_releases", fail_refresh)
    refresh = update_route.get(path + "?refresh=1").json()
    assert refresh["status"] == "unavailable"
    assert refresh.get("retained_offer_token") == offer["offer_token"]
    assert update_route.get(path).json() == offer
    response = update_route.post(path + "/open", json={"offer_token": offer["offer_token"]})
    assert response.status_code == 200
    assert opened == [offer["release_url"]]


@pytest.mark.parametrize("refresh_reply", [None, b"", b"null", b"\xff", b'[{"body":"\\ud800"}]'],
                         ids=["truncated", "blank", "wrong-shape", "invalid-utf8", "invalid-unicode-field"])
def test_malformed_refresh_keeps_the_checked_startup_offer(update_route, monkeypatch, refresh_reply):
    path = "/api/help/update-check"
    opened = []
    release_list = json.dumps([release("v0.2.0")]).encode()
    replies = iter((release_list, release_list[:-2] if refresh_reply is None else refresh_reply))
    monkeypatch.setattr(update_check, "_opener", lambda: SimpleNamespace(open=lambda *args, **kwargs: BytesIO(next(replies))))
    monkeypatch.setattr(update_check.webbrowser, "open", lambda url: opened.append(url) or True)
    offer = update_route.get(path).json()
    assert offer["status"] == "update_available"
    refresh = update_route.get(path + "?refresh=1").json()
    startup = update_route.get(path).json()
    download = update_route.post(path + "/open", json={"offer_token": offer["offer_token"]})
    assert (refresh["status"], startup["status"], download.status_code, opened) == (
        "unavailable", "update_available", 200, [PAGE + "v0.2.0"],
    )
    assert refresh["retained_offer_token"] == offer["offer_token"]
    assert startup == offer
