"""Workflow script order, route ownership and metadata-only UI contracts."""

from pathlib import Path
import re


STATIC = Path(__file__).resolve().parents[2] / "src/easyicu/webserver/static"


def test_workflow_dependencies_and_changed_cache_tokens_are_explicit():
    html = (STATIC / "index.html").read_text()
    before = ["html-escape.js", "screens-agent-reader-vocab.js", "screens-skills-workflows.js", "screens-skills-implementation.js", "screens-skills.js"]
    assert [html.index(f"js/{file}?") for file in before] == sorted(html.index(f"js/{file}?") for file in before)
    assert html.index("screens-guided-pi-skill-attach.js?") < html.index("screens-guided-pi-study-workspace.js?")
    assert html.index("screens-guided-pi-starters.js?") < html.index("screens-guided-pi.js?")
    assert 'js/screens-skills-workflows.js?v=20261029-flow1"' in html
    assert 'js/screens-skills-custom-workflow.js?v=20261029-flow1"' in html
    # Shared dependencies keep explicit cache versions; their owners may bump
    # them independently of the Skill Hub assets verified exactly below.
    for file in ["desktop-module-shell.js", "screens-agent-reader-vocab.js",
                 "screens-guided-pi-study-workspace.js", "screens-guided-pi-starters.js",
                 "screens-guided-pi-session-view.js", "screens-guided-pi.js",
                 "screens-guided-pi-skill-attach.js"]:
        assert re.search(rf'js/{re.escape(file)}\?v=[^"\s]+"', html)
    assert 'js/screens-skills-implementation.js?v=20261029-followup1"' in html
    assert 'js/screens-skills.js?v=20261030-video1"' in html
    assert 'css/skills-implementation.css?v=20261029-fn5"' in html
    assert html.index('css/skills-hub.css?') < html.index('css/skills-implementation.css?')
    assert 'css/skills-workflows.css?v=20261029-flow1"' in html


def test_workflow_navigation_uses_the_skills_route_and_existing_attachment_intent():
    shell = (STATIC / "js/desktop-module-shell.js").read_text()
    # Workflows open as a tab inside Skills; there is no separate route or rail item.
    assert 'data-sk-mode="workflows"' in shell
    assert 'data-nav="workflows"' not in shell
    assert 'data-nav="skills" data-sk-mode="workflows"' not in shell
    owner = (STATIC / "js/screens-skills-workflows.js").read_text()
    assert '/api/capabilities/research-workflows' in owner
    assert 'easyicu.skillHub.method' in owner
    assert "location.hash = '#guided'" in owner
    assert not re.search(r"(?:execute|launch|runPi|startRun)\s*\(", owner)
    hub = (STATIC / "js/screens-skills.js").read_text()
    assert "workflows().start(skill, workflows().find(skill.name))" in hub
    assert "overviewMarkdown(main.content)" in hub


def test_the_request_survives_until_the_composer_consumes_it():
    study = (STATIC / "js/screens-guided-pi-study-workspace.js").read_text()
    claim = study.split("function takeHubAttachment", 1)[1].split("function takeHubQuestion", 1)[0]
    assert study.count("removeItem('easyicu.skillHub.question')") == claim.count("removeItem('easyicu.skillHub.question')") == 1
    assert "source: 'builtin', id: String(methodIntent.id)" in study
    composer = (STATIC / "js/screens-guided-pi.js").read_text()
    navigation = (STATIC / "js/screens-guided-pi-session-navigation.js").read_text()
    assert "await attachOwner.ensure(expectedProjectId, session, hubAttachment.source, hubAttachment.id)" in navigation
    assert "state.draft = suggestion" in composer
    attach = (STATIC / "js/screens-guided-pi-skill-attach.js").read_text()
    assert "attached_skills: rows" in attach


def test_graph_scroll_stays_inside_its_owner_without_a_library():
    css = (STATIC / "css/skills-workflows.css").read_text()
    assert ".eusk-workflow-graph{max-width:100%;overflow-x:auto" in css
    assert "minmax(0,1fr)" in css and "@media(max-width:700px)" in css
    assert ".eusk-workflow-database:focus .eusk-workflow-reason{display:block}" in css
    owner = (STATIC / "js/screens-skills-workflows.js").read_text()
    assert '<svg width=' in owner and 'viewBox=' in owner
    assert 'tabindex="0"' in owner
    assert not re.search(r"https?://|d3\.|mermaid|ReactFlow", owner)
