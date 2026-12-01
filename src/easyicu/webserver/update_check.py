"""Whether a newer packaged EasyICU has been published; the desktop app only.

The source is GitHub's public releases list, not ``releases/latest``: v0.x
releases are pre-releases, which ``latest`` skips, and the repository's
"Latest" release is a demo-data bundle, not an app version. Drafts are not
listed to anonymous readers, so a version appears once the maintainer
publishes it. The request is one anonymous GET of public JSON: no cookies,
tokens, project, data or machine identifiers. It is not a model call, so the
provider gate does not apply. Any failure (offline, proxy, rate limit,
malformed reply) is ``unavailable``, which only a manual check displays.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import ipaddress
import json
import logging
import os
import re
import secrets
import ssl
import threading
import time
from typing import Any, Callable
from urllib.parse import unquote, urlsplit
import urllib.request
import webbrowser

import easyicu
from easyicu import state_paths
from easyicu.webserver.hosted import deployment_kind

SCHEMA = "easyicu.update-check/1"
REPOSITORY_RELEASES = "https://github.com/shen-lab-icu/EASYICU/releases/"
DEFAULT_FEED = "https://api.github.com/repos/shen-lab-icu/EASYICU/releases?per_page=30"
FEED_ENV = "EASYICU_UPDATE_FEED_URL"  # an IT mirror, or a local QA feed
SWITCH_ENV = "EASYICU_UPDATE_CHECK"  # "0" turns the check off
TIMEOUT_SECONDS = 10.0  # behind a proxy the GitHub API can take a few seconds
RETRY_SECONDS = 60.0
REFRESH_SECONDS = 30.0
MAX_BYTES = 2_000_000
SNOOZE = timedelta(days=1)
SUMMARY_LINES = 3
SUMMARY_CHARS = 160
_TAG = re.compile(r"v((?:0|[1-9][0-9]{0,5})(?:\.(?:0|[1-9][0-9]{0,5})){2})")

_lock = threading.Lock()
_cached: tuple[tuple[str, str], dict[str, Any]] | None = None
_retry: threading.Timer | None = None
_last_refresh: tuple[tuple[str, str] | None, float] = (None, 0.0)
_log = logging.getLogger(__name__)


def parse_version(value: Any) -> tuple[int, int, int] | None:
    text = str(value or "")
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,5})(?:\.(?:0|[1-9][0-9]{0,5})){2}", text):
        return None
    return tuple(map(int, text.split(".")))  # type: ignore[return-value]


def _is_release_link(link: str) -> bool:
    # The exact prefix pins the HTTPS origin and the start of the path.
    if not link.startswith(REPOSITORY_RELEASES) or link != link.strip() or re.search(r"[\x00-\x1f\x7f]", link):
        return False
    try:
        link.encode("utf-8")
        path = unquote(urlsplit(link).path, errors="strict")
    except ValueError:
        return False
    return not re.search(r"[%\\\x00-\x1f\x7f]", path) and ".." not in path.split("/")


def newest_release(releases: Any) -> dict[str, Any] | None:
    """The highest published ``vX.Y.Z`` app release; other tags are not app versions."""
    if not isinstance(releases, list):
        return None
    best = None
    for row in releases:
        if isinstance(row, dict):
            str(row.get("html_url") or "").encode("utf-8")
            str(row.get("body") or "").encode("utf-8")
        if not isinstance(row, dict) or row.get("draft") is not False:
            continue
        match = _TAG.fullmatch(str(row.get("tag_name") or ""))
        link = str(row.get("html_url") or "")
        if not match or not _is_release_link(link):
            continue
        version = parse_version(match.group(1))
        if best is None or version > best[0]:
            summary = release_summary(row.get("body"))
            best = (version, {"version": match.group(1), "release_url": link,
                              "prerelease": row.get("prerelease") is True,
                              "summary": summary})
    return best[1] if best else None


def release_summary(body: Any) -> list[str]:
    """Up to three plain-text lines from the release's "What's new" list (or
    its first list items), Markdown emphasis and links removed."""
    lines = [line.strip() for line in str(body or "").splitlines()]
    start = next((i + 1 for i, line in enumerate(lines)
                  if re.match(r"^(#+\s*|\*\*)what.s new", line, re.I)), 0)
    out: list[str] = []
    for line in lines[start:]:
        if start and out and not line.startswith(("-", "*")):
            break
        if not line.startswith(("- ", "* ")):
            continue
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line[2:])
        text = re.sub(r"[*_`]", "", text).strip()
        if text:
            out.append(text if len(text) <= SUMMARY_CHARS else text[: SUMMARY_CHARS - 1].rstrip() + "…")
        if len(out) == SUMMARY_LINES:
            break
    return out


def compare(current: str, latest: dict[str, Any] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {"schema_version": SCHEMA, "status": "unavailable", "current_version": current}
    mine = parse_version(current)
    if mine is None or not latest:
        return payload
    payload.update(latest_version=latest["version"], release_url=latest["release_url"],
                   prerelease=latest["prerelease"], summary=list(latest.get("summary") or []))
    payload["status"] = "update_available" if parse_version(latest["version"]) > mine else "current"
    return payload


def feed_url() -> str | None:
    """HTTPS, or HTTP only to a loopback host; anything else turns the check off."""
    if os.environ.get(SWITCH_ENV, "").strip().lower() in {"0", "false", "off", "no"}:
        return None
    raw = str(os.environ.get(FEED_ENV) or "").strip()
    if not raw:
        return DEFAULT_FEED
    try:
        parts = urlsplit(raw)
        if parts.scheme == "https" and parts.hostname:
            return raw
        loopback = parts.hostname is not None and (
            parts.hostname == "localhost" or ipaddress.ip_address(parts.hostname).is_loopback)
    except ValueError:
        return None
    return raw if parts.scheme == "http" and loopback else None


def _tls_context() -> ssl.SSLContext:
    """Verify against certifi's CA bundle: a frozen app has no system CA path
    (with the default context every check failed silently)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # certifi absent or unreadable: fall back to the platform store
        return ssl.create_default_context()


def _opener() -> urllib.request.OpenerDirector:
    # ProxyHandler() reads the environment and, on macOS, the system proxy settings.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler(), urllib.request.HTTPSHandler(context=_tls_context()))


def fetch_releases(url: str) -> Any:
    request = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "EasyICU-Desktop"})
    with _opener().open(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed or vetted URL
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("feed_too_large")
    return json.loads(body.decode("utf-8"))


def _snooze_path():
    return state_paths.state_root() / "desktop_update_check.json"


def _snoozed(version: str, now: datetime) -> bool:
    try:
        record = json.loads(_snooze_path().read_text(encoding="utf-8"))
        until = datetime.fromisoformat(record["until"])
        return record.get("version") == version and until.tzinfo is not None and now < until
    except (OSError, ValueError, KeyError, TypeError):
        return False


def update_status(*, current: str | None = None, fetch: Callable[[str], Any] | None = None,
                  now: datetime | None = None, refresh: bool = False) -> dict[str, Any]:
    """One answered check per backend process; a failed one is asked again on the
    next page load. Snoozing is read on every call."""
    global _cached, _last_refresh
    if current is None:
        from easyicu import __version__ as current
    if deployment_kind() != "desktop":
        return {"schema_version": SCHEMA, "status": "not_desktop", "current_version": current}
    disabled = dict(compare(current, None), status="disabled")
    if feed_url() is None:
        return disabled
    with _lock:
        url = feed_url()
        if url is None:
            return disabled
        key = (current, url)
        refreshed = False
        if refresh:
            checked_at = time.monotonic()
            last_key, last_at = _last_refresh
            refreshed = last_key != key or checked_at - last_at >= REFRESH_SECONDS
            if refreshed:
                _last_refresh = key, checked_at
        cached = _cached[1] if _cached and _cached[0] == key else None
        if refreshed or (not refresh and cached is None):
            try:
                releases = (fetch or fetch_releases)(url)
                if not isinstance(releases, list):
                    raise ValueError("feed_not_a_release_list")
                cached = compare(current, newest_release(releases))
            except Exception as exc:  # offline, proxy, TLS, HTTP or JSON failure: quiet in the UI
                _log.warning("update check failed: %s", type(exc).__name__)
                _schedule_retry(current, url, fetch)
                # A failed same-feed check leaves the previous offer active.
                if cached is not None:
                    cached = dict(compare(current, None), retained_offer_token=cached.get("offer_token"))
                else:
                    cached = _cached = None
            else:
                if cached["status"] == "update_available":
                    cached["offer_token"] = secrets.token_urlsafe()
                _cached = key, cached
        payload = dict(cached) if cached is not None else compare(current, None)
    if refresh:
        payload["refreshed"] = refreshed
    elif payload["status"] == "update_available" and _snoozed(payload["latest_version"], now or datetime.now(timezone.utc)):
        payload["status"] = "snoozed"
    return payload


def _schedule_retry(current: str, url: str, fetch: Callable[[str], Any] | None) -> None:
    """One background retry after a failed check (the caller holds ``_lock``), so
    a page that asked during a network blip gets an answer on its next load."""
    global _retry
    if _retry is not None:
        return

    def again() -> None:
        if _retry is timer and feed_url() == url:
            update_status(current=current, fetch=fetch)

    timer = _retry = threading.Timer(RETRY_SECONDS, again)
    _retry.daemon = True
    _retry.start()


def snooze(version: str, *, now: datetime | None = None) -> dict[str, Any]:
    if parse_version(version) is None:
        raise ValueError("version_invalid")
    if deployment_kind() != "desktop":
        raise PermissionError("not_desktop")
    until = (now or datetime.now(timezone.utc)) + SNOOZE
    path = _snooze_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"version": version, "until": until.isoformat()}), encoding="utf-8")
    temporary.replace(path)
    return {"schema_version": SCHEMA, "status": "snoozed", "latest_version": version, "until": until.isoformat()}


def open_release_page(
    token: str | None = None, *, opener: Callable[[str], bool] | None = webbrowser.open
) -> dict[str, Any]:
    """Use the active offer for Download or return its pinned updater version."""
    if not _lock.acquire(timeout=TIMEOUT_SECONDS):
        raise PermissionError("offer_changed")
    try:
        key, cached = _cached or (None, {})
        active = key == (easyicu.__version__, feed_url()) and deployment_kind() == "desktop"
        if not active or not token or token != cached.get("offer_token"):
            raise PermissionError("offer_changed")
    finally:
        _lock.release()
    if opener is None:
        return {"version": cached["latest_version"]}
    url = cached["release_url"]
    try:
        opened = bool(opener(url))
    except Exception:
        opened = False
    return {"schema_version": SCHEMA, "opened": opened, "release_url": url}


def reset_cache() -> None:
    global _cached, _retry, _last_refresh
    with _lock:
        _cached = None
        _last_refresh = (None, 0.0)
        if _retry is not None:
            _retry.cancel()
        _retry = None
