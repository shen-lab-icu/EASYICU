"""A missing optional third-party dependency disables only its engine tools (v0.1.8 P0).

The v0.1.8 desktop backend shipped without lifelines; importing the W6 method tools
raised ModuleNotFoundError, which broke the whole engine catalog and every research
session (HTTP 500). Now that module's tools are skipped and logged, while a missing
EasyICU module still fails loudly, and the session route answers with an actionable
bilingual 503 instead of a bare 500.
"""

from __future__ import annotations

import importlib

from fastapi import HTTPException
import pytest

from easyicu.pi_engine import registry
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver.routes import pi_copilot as route


def _importer(missing: str, victim: str):
    real = importlib.import_module

    def fake(name, *args, **kwargs):
        if name == f"{registry.__package__}.{victim}":
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return real(name, *args, **kwargs)

    return fake


def test_a_missing_third_party_dependency_disables_only_that_tool_module(monkeypatch, caplog):
    complete = {spec.name for spec in registry.all_tools(EngineConfig())}
    monkeypatch.setattr(registry, "import_module", _importer("lifelines", "tools_methods_w6"))
    with caplog.at_level("WARNING", logger=registry.__name__):
        degraded = {spec.name for spec in registry.all_tools(EngineConfig())}
    assert degraded and degraded < complete, "other tools stay available"
    w6 = {spec.name for spec in importlib.import_module(f"{registry.__package__}.tools_methods_w6").TOOLS}
    assert w6 and not (w6 & degraded)
    assert "pi engine tools tools_methods_w6 disabled: missing dependency lifelines" in caplog.text


@pytest.mark.parametrize("missing", ["easyicu.research_agent.methods.gone", ""])
def test_a_missing_easyicu_module_still_fails_the_catalog(monkeypatch, missing):
    monkeypatch.setattr(registry, "import_module", _importer(missing, "tools_methods_w6"))
    with pytest.raises(ModuleNotFoundError):
        registry.all_tools(EngineConfig())


class _Service:
    def verified_api_research_provider_binding(self):
        return None

    def create_session(self, **kwargs):
        raise ModuleNotFoundError("No module named 'lifelines'", name="lifelines")


def test_a_research_session_that_cannot_load_the_engine_says_what_to_do(monkeypatch):
    monkeypatch.setattr(route, "get_pi_copilot_service", lambda: _Service())
    body = route.PiSessionCreateRequest(project_id="p1", agent_mode="research")
    with pytest.raises(HTTPException) as caught:
        route.post_pi_copilot_session(body, request=None)
    assert caught.value.status_code == 503
    detail = caught.value.detail
    assert detail["error"] == "pi_engine_dependency_missing"
    assert "请从 GitHub 下载最新版 EasyICU 覆盖安装" in detail["reason"]
    assert "Install the latest EasyICU from GitHub over this version" in detail["reason"]
