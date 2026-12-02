"""Frontend ownership and wiring regressions for Guided Pi Copilot."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.support.node import run_node
from tests.webserver.copilot.pi_copilot_static_fixtures import (
    NODE_APP as NODE_APP,
    STATIC as STATIC,
    _ESCAPE_OWNER as _ESCAPE_OWNER,
    _load_guided_pi_module_harness as _load_guided_pi_module_harness,
    _read as _read,
)


def test_node_prompt_obeys_owner_order_before_internal_resolution() -> None:
    prompt = (NODE_APP / "src" / "main.mjs").read_text(encoding="utf-8")

    assert "Workflow-order authority rule" in prompt
    assert "missing_setup_fields is ordered by the EasyICU owner" in prompt
    assert "Never offer a generic continue/继续对话 action" in prompt



def test_pi_shell_assets_are_explicitly_wired_before_guided_owner() -> None:
    index = _read("index.html")
    assert "css/guided-pi.css?v=20261028-wait1-cfg1" in index
    assert "css/guided-pi-clinical-card.css?v=20261119-int1" in index
    # The connection dialog sheet reads the provider tokens the base sheet defines.
    assert index.index("css/guided-pi.css?v=") < index.index("css/guided-pi-connect.css?v=20261130-s3056") < index.index("css/guided-pi-header.css?v=")
    # The header's narrow-width layout is its own owner, loaded right after the base sheet.
    assert index.index("css/guided-pi.css?v=") < index.index("css/guided-pi-header.css?v=20261029-freshfix6") < index.index("css/guided-pi-composer-menus.css?v=")
    assert _read("css/guided-pi-header.css").startswith("/* Owner: Guided Copilot conversation header")
    assert "css/guided-pi-idea-source.css?v=20260922-connectors1" in index
    assert "css/guided-pi-demo.css?v=20261111-s872" in index
    assert "css/guided-pi-preview.css?v=20261029-freshfix6" in index
    assert "css/guided-pi-technical-report.css?v=20260830-technical-report1" in index
    assert "css/guided-pi-analysis-report.css?v=20260916-study-workspace3" in index
    assert "css/guided-pi-article-report.css?v=20260830-e2-report1" in index
    assert "css/guided-pi-workbench-preview.css?v=20260829-data-readiness1" in index
    assert "css/guided-pi-source-view.css?v=20261022-winfont1" in index
    assert "css/guided-pi-literature.css?v=20261026-funnel1" in index
    assert "js/screens-guided-pi-modules.js?v=20260902-module-contract1" in index
    assert "css/guided-pi-research-draft.css?v=20261029-followup1" in index
    assert "js/screens-guided-pi-research-draft.js?v=20261030-draft-repair1" in index
    assert index.index("js/screens-guided-pi-modules.js?") < index.index("js/screens-guided-pi-research-draft.js?") < index.index("js/screens-guided-pi-aside.js?") < index.index("js/screens-guided-pi.js?")

    assert "js/screens-guided-pi-literature.js?v=20261026-funnel1" in index
    assert "js/screens-guided-pi-markdown.js?v=20261029-opt1" in index
    assert "js/screens-guided-pi-next-actions.js?v=20261119-m24f" in index
    assert "js/screens-guided-pi-message-actions.js?v=20261119-m23b" in index
    assert "js/screens-guided-pi-regeneration.js?v=20261029-freshfix6" in index
    assert "js/screens-guided-pi-starters.js?v=20261130-s3059c" in index
    assert "js/screens-guided-pi-idea-source.js?v=20261030-video2" in index
    assert "js/screens-guided-pi-header.js?v=20261102-ui1" in index
    assert "js/screens-guided-pi-model-menu.js?v=20261102-ui1" in index
    assert "css/workspace-canvas.css?v=20261022-winfont1" in index
    assert "css/guided-pi-workspace.css?v=20261103-picker1" in index
    assert "css/guided-pi-empty-tasks.css?v=20260921-empty-tasks1" in index
    assert index.index("css/guided-pi-skin.css?") < index.index("css/guided-pi-task-list.css?v=20261029-journey4")
    assert index.index("js/screens-guided-pi-task-table.js?v=20261028-ux1") < index.index("js/screens-guided-pi.js?")
    assert "js/screens-guided-pi-demo.js?v=20261026-fig2" in index
    assert "js/screens-guided-pi-demo-trace.js?v=20261026-demo3" in index
    assert "js/screens-guided-pi-demo-walkthrough.js?v=20261026-demo3" in index
    assert "css/guided-pi-demo-walkthrough.css?v=20261026-demo3" in index
    assert "js/screens-guided-pi-workbench-preview.js?v=20260829-data-readiness1" in index
    assert (
        "js/screens-guided-pi-evidence-preview.js?v=20261103-variables1" in index
    )
    assert (
        "js/screens-guided-pi-technical-report.js?v=20261022-plain3"
        in index
    )
    assert "js/screens-guided-pi-analysis-report.js?v=20261022-prose1" in index
    assert "js/screens-guided-pi-article-report.js?v=20260830-e2-report1" in index
    assert "js/screens-guided-pi-source-view.js?v=20261021-turn-layout1" in index
    assert "js/screens-guided-pi-preview.js?v=20261030-video3" in index
    assert "js/screens-guided-pi-replay.js?v=20261009-target-trial1" in index
    assert "js/screens-guided-pi-resources.js?v=20261029-uxcomplete2" in index
    assert "js/screens-guided-pi-run-outcome.js?v=20261119-int1" in index
    assert "js/screens-guided-pi-result-append.js?v=20261102-plain1" in index
    assert index.index("js/screens-guided-pi-result-append.js") < index.index("js/screens-guided-pi-run-outcome.js")
    assert "js/screens-guided-pi-activity.js?v=20261030-progress3" in index
    assert (
        "js/screens-guided-pi-provider.js?v=20261130-s3059c"
        in index
    )
    assert "js/screens-guided-pi-provider-control.js?v=20261130-s3059c" in index
    assert "js/screens-guided-pi-connect.js?v=20261130-firstrun3c" in index
    assert index.index("js/screens-guided-pi-provider-control.js") < index.index(
        "js/screens-guided-pi-connect.js"
    ) < index.index("js/screens-guided-pi-first-run.js?v=20261130-firstrun3c") < index.index("js/screens-guided-pi.js")
    assert "js/screens-guided-pi-study-workspace.js?v=20261102-ui1" in index
    assert "js/screens-guided-pi-events.js?v=20261130-s3059c" in index
    assert "js/screens-guided-pi-project.js?v=20261201-8d56ff92393a" in index
    assert "js/screens-guided-pi-data-consent.js?v=20261102-demo2" in index
    assert "js/screens-guided-pi-data-binding.js?v=20261029-journey3" in index
    assert "js/screens-guided-pi-session-navigation.js?v=20261119-firstq2" in index
    assert "js/screens-guided-pi-session-view.js?v=20261130-s3059c" in index
    assert index.index("js/screens-guided-pi-session-view.js") < index.index(
        "js/screens-guided-pi.js"
    )
    assert "css/guided-pi-target-trial.css?v=20261009-target-trial1" in index
    assert "js/screens-guided-pi-target-trial-copy.js?v=20261026-six-copy1" in index
    assert "js/screens-guided-pi-target-trial.js?v=20261022-scope1" in index
    # The card owner reads its wording, and the confirmation owner the card.
    assert (
        index.index("js/screens-guided-pi-target-trial-copy.js")
        < index.index("js/screens-guided-pi-target-trial.js")
        < index.index("js/screens-guided-pi-confirmation.js")
    )
    assert "js/screens-guided-pi-confirmation-data.js?v=20261119-b11" in index
    assert "js/screens-guided-pi-confirmation.js?v=20261119-b11" in index
    assert index.index("js/screens-guided-pi-confirmation-data.js") < index.index("js/screens-guided-pi-confirmation.js")
    # The plan-approval card renders the database capability review through this owner.
    assert "js/screens-guided-pi-source-adjustments.js?v=20261026-quick2" in index
    assert "js/screens-dict-studies.js?v=20261027-dmap1" in index
    assert "js/screens-guided-pi-skill-attach.js?v=20261030-video2" in index
    assert "js/screens-guided-pi-slash-menu.js?v=20261028-slash1" in index
    assert "css/guided-pi-composer-menus.css?v=20261102-ui1" in index
    # "@" mentions: databases, variables and project files resolved by the host (mt1).
    assert "js/screens-guided-pi-mentions.js?v=20261027-chip1" in index
    assert index.index("js/screens-guided-pi-mentions.js") < index.index("js/screens-guided-pi-study-workspace.js")
    assert "js/screens-guided-pi-search.js?v=20261029-opt1" in index
    assert "css/guided-pi-search.css?v=20261029-journey1" in index
    assert "js/screens-guided-pi-usage.js?v=20261026-trust1" in index
    assert "js/screens-guided-pi-attention.js?v=20261026-projects1" in index
    assert "css/guided-pi-attention.css?v=20261026-attention1" in index
    assert "js/screens-guided-pi-review-items.js?v=20261026-review1" in index
    assert index.index("js/screens-guided-pi-review-items.js") < index.index("js/screens-guided-pi-run-outcome.js")
    assert "css/guided-pi-source-adjustments.css?v=20261026-six1" in index
    assert "js/screens-guided-pi-plan-actions.js?v=20261119-b6a" in index
    assert "js/screens-guided-pi-quick-answers.js?v=20261119-m6" in index
    assert "js/screens-guided-pi-childjob.js?v=20261026-recovered1" in index
    assert "js/screens-guided-pi-error-text.js?v=20261119-b9c" in index
    assert "js/screens-guided-pi.js?v=20261130-s3079" in index
    assert "js/screens-guided.js?v=20261201-699f6189c9a1" in index
    assert (
        "js/screens-guided-project-continuity.js?v=20261201-d9573a81b000"
        in index
    )
    assert "js/api.js?v=20261201-d54bf2d3ebaf" in index
    assert index.index("css/guided.css") < index.index("css/guided-pi.css")
    assert index.index("js/screens-guided-pi-literature.js") < index.index(
        "js/screens-guided-pi-markdown.js"
    )
    assert index.index("js/screens-guided-pi-modules.js") < index.index(
        "js/screens-guided-pi-literature.js"
    )
    assert index.index("js/screens-guided-pi-markdown.js") < index.index(
        "js/screens-guided-pi-next-actions.js"
    )
    assert index.index("js/screens-guided-pi-next-actions.js") < index.index(
        "js/screens-guided-pi-message-actions.js"
    )
    assert index.index("js/screens-guided-pi-message-actions.js") < index.index(
        "js/screens-guided-pi-regeneration.js"
    )
    assert index.index("js/screens-guided-pi-message-actions.js") < index.index(
        "js/screens-guided-pi-starters.js"
    )
    assert index.index("js/screens-guided-pi-starters.js") < index.index(
        "js/screens-guided-pi-header.js"
    )
    assert index.index("js/screens-guided-pi-header.js") < index.index(
        "js/screens-guided-pi-demo.js"
    )
    assert index.index("js/screens-guided-pi-demo.js") < index.index(
        "js/screens-guided-pi-workbench-preview.js"
    )
    assert index.index("js/screens-guided-pi-workbench-preview.js") < index.index(
        "js/screens-guided-pi-evidence-preview.js"
    )
    assert index.index("js/screens-guided-pi-evidence-preview.js") < index.index(
        "js/screens-guided-pi-source-view.js"
    )
    assert index.index("js/screens-guided-pi-source-view.js") < index.index(
        "js/screens-guided-pi-preview.js"
    )
    assert index.index("js/screens-guided-pi-preview.js") < index.index(
        "js/screens-guided-pi-activity.js"
    )
    assert index.index("js/screens-guided-pi-activity.js") < index.index(
        "js/screens-guided-pi-provider.js"
    )
    assert index.index("js/screens-guided-pi-provider.js") < index.index(
        "js/screens-guided-pi-project.js"
    )
    assert index.index("js/screens-guided-pi-project.js") < index.index(
        "js/screens-guided-pi-data-consent.js"
    )
    assert index.index("js/screens-guided-pi-data-consent.js") < index.index(
        "js/screens-guided-pi.js"
    )
    assert index.index("js/screens-guided-pi.js") < index.index("js/screens-guided.js")


def test_connection_page_keeps_primary_actions_neutral() -> None:
    css = _read("css/guided-pi.css")
    provider_css = css.split("/* Owner: screens-guided-pi-provider.js", 1)[1].split(
        "/* Owner: per-session data-source consent gate.", 1
    )[0]

    assert "--provider-accent:#20211f" in provider_css
    assert "background:var(--provider-ink);color:#fff" in provider_css
    assert ".gpi-provider-setup .gpi-link{color:#55564f" in provider_css
    assert ".gpi-provider-setup .gpi-account-row>.gpi-dot.waiting{background:#9b988f}" in provider_css
    for rejected_color in ("#e6ed58", "#f4f6bd", "#c4cb37", "#dce447", "#858b20"):
        assert rejected_color not in provider_css


@pytest.mark.requires_node
def test_figure_gallery_exposes_digest_pinned_view_source_action() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    renderer = _read("js/screens-agent-render.js")
    icons = _read("js/icons.js")
    script = f"""
      global.window = {{
        EU_LANG: 'zh',
        EU_HTML: {{
          esc: value => String(value ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'),
          escAttr: value => String(value ?? '').replace(/&/g, '&amp;').replace(/"/g, '&quot;'),
        }},
        t: (en, zh) => zh,
      }};
      eval({icons!r});
      eval({renderer!r});
      const html = window.AGENT_RENDER.figureGallery({{
        figures: [{{
          label: '队列流程图',
          relative_path: 'steps/cohort/outputs/cohort.png',
          data_url: 'data:image/png;base64,AAAA',
          source_code: {{
            evidence_id: 'code_analysis_1', sha256: 'a'.repeat(64),
            produced_by_step: 'cohort', producer: 'runner',
            generation_mode: 'deterministic_standard', display_name: 'analysis.py', language: 'python',
          }},
        }}],
      }});
      process.stdout.write(JSON.stringify({{
        hasAction: html.includes('data-gpi-source-code') && html.includes('查看源代码'),
        pinned: html.includes('code_analysis_1') && html.includes('a'.repeat(64)),
        context: html.includes('data-source-step="cohort"')
          && html.includes('data-source-title="图表生成代码"')
          && html.includes('队列流程图'),
      }}));
    """
    result = run_node(node, script, check=True)
    assert json.loads(result.stdout) == {"hasAction": True, "pinned": True, "context": True}


@pytest.mark.requires_node
def test_source_view_preserves_conversation_layout_and_loads_registered_code(
    tmp_path: Path,
) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    script = r"""
      let moduleOwner = null, html = '', sourceOpen = false, previewClosed = 0, apiArgs = null;
      const preview = {close: () => { previewClosed += 1; }};
      const host = {
        hidden: true,
        closest: () => ({classList: {toggle: (name, value) => { if (name === 'gpi-source-open') sourceOpen = value; }}}),
        addEventListener: () => {},
        replaceChildren: () => { html = ''; },
        set innerHTML(value) { html = value; },
        get innerHTML() { return html; },
      };
      global.window = {
        EU_LANG: 'zh',
        EU_HTML: {esc: value => String(value ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')},
        icon: () => '', setTimeout,
        EU_API: {loadPiCopilotResearchEvidence: async (...args) => {
          apiArgs = args;
          return {payload: {renderer: 'code', previewable: true, language: 'python', display_name: 'analysis.py', producer: 'runner', generation_mode: 'deterministic_standard', text: 'value = 42\nprint(value)\n'}};
        }},
      };
      global.window.EasyICU.guidedPi.declare('preview', preview);
      global.navigator = {};
      const sourceText = require('fs').readFileSync('src/easyicu/webserver/static/js/screens-guided-pi-source-view.js', 'utf8');
      require('vm').runInThisContext(sourceText, {filename: 'screens-guided-pi-source-view.js'});
      moduleOwner = global.window.EasyICU.guidedPi.require('sourceView');
      moduleOwner.mount(host);
      const button = {dataset: {
        sourceEvidenceId: 'code_analysis_1', sourceSha256: 'b'.repeat(64),
        sourceTitle: '图表生成代码', sourceOutput: '队列图', sourceStep: 'cohort_figure',
        sourceProducer: 'runner', sourceGeneration: 'deterministic_standard',
        sourceDisplayName: 'analysis.py', sourceLanguage: 'python',
      }};
      (async () => {
        const opened = await moduleOwner.open(button, 'project_1', 'run_1');
        const result = {
          opened, sourceOpen, previewClosed,
          apiArgs,
          hasInput: html.includes('输入') && html.includes('cohort_figure'),
          hasCode: html.includes('value = <span class="tok-number">42</span>') && html.includes('<i>2</i>'),
          hasOutput: html.includes('输出') && html.includes('队列图'),
          hasClose: html.includes('data-gpi-source-close'),
        };
        moduleOwner.close();
        result.closed = !sourceOpen && host.hidden && html === '';
        process.stdout.write(JSON.stringify(result));
      })().catch(error => { console.error(error); process.exit(1); });
    """
    script_path = tmp_path / "source-view.test.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        cwd=STATIC.parents[3],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload == {
        "opened": True,
        "sourceOpen": True,
        # The reader stays open beside the workbench tab (figure ↔ code).
        "previewClosed": 0,
        "apiArgs": ["project_1", "run_1", "code_analysis_1", "b" * 64],
        "hasInput": True,
        "hasCode": True,
        "hasOutput": True,
        "hasClose": True,
        "closed": True,
    }


def test_source_view_is_mounted_between_conversation_and_results_shelf() -> None:
    guided = _read("js/screens-guided.js")
    preview = _read("js/screens-guided-pi-preview.js")
    css = _read("css/guided-pi-source-view.css")
    assert 'id="gdSourceAside"' in guided
    assert "sourceView.mount(root.querySelector('#gdSourceAside'))" in guided
    assert "event.target.closest('[data-gpi-source-code]')" in preview
    assert "sourceView.open(sourceButton, state.projectId, state.resource.run_id)" in preview
    assert ".gd-main.gpi-source-open>#gdContextAside>#gdSourceAside" in css
    assert ".gd-main.gpi-source-open>#gdContextAside>#gdStudyAside" in css
    assert ".gd-main.gpi-source-open>.gd-conv" in css


def test_execution_rows_open_the_public_operation_workbench() -> None:
    activity = _read("js/screens-guided-pi-activity.js")
    events = _read("js/screens-guided-pi-events.js")
    source = _read("js/screens-guided-pi-source-view.js")
    css = _read("css/guided-pi-source-view.css")
    assert 'data-gpi-operation="${esc(operation)}"' in activity
    assert "event.target.closest('[data-gpi-operation]')" in events
    assert "sourceView.openOperation(operation, projectId(), runId, openResource)" in events
    assert "function openOperation(button, projectId, runId, openResource)" in source
    assert "data-gpi-operation-resource" in source
    assert ".gpi-operation-results" in css
    assert "data-gpi-trace-expand" in activity
    assert "data-gpi-trace-expand" in events
    assert "gpi-operation-title-icon" in source
    assert "No files are available in this step view. Check the run record for other files." in source


def test_follow_up_questions_support_current_task_new_task_and_dismiss() -> None:
    outcome = _read("js/screens-guided-pi-run-outcome.js")
    events = _read("js/screens-guided-pi-events.js")
    css = _read("css/workspace-canvas.css")
    assert "data-gpi-followup=\"${index}\"" in outcome
    assert "data-gpi-followup-new=\"${index}\"" in outcome
    assert "data-gpi-followup-dismiss=\"${index}\"" in outcome
    assert "function dismissFollowUp(index, latestRun, workflow)" in outcome
    assert "function prepareNewTaskFollowUp(prompt)" in events
    assert "RUN_OUTCOME.dismissFollowUp" in events
    assert ".gpi-followup-actions" in css
    assert ".gpi-followup-row:focus-within .gpi-followup-actions" in css


def test_guided_pi_module_contract_rejects_ambiguous_or_missing_owners() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    completed = subprocess.run(
        [
            node,
            str(STATIC.parents[3] / "tests" / "js" / "guided_pi_modules.test.js"),
            str(STATIC / "js" / "screens-guided-pi-modules.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout) == {"ok": True, "fail_closed_cases": 5}

    guided_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((STATIC / "js").glob("screens-guided-pi*.js"))
    )
    assert re.search(r"window\.EU_GUIDED_PI(?:_|\b)", guided_sources) is None


def test_guided_pi_project_switch_clears_project_scoped_extraction_receipts() -> None:
    owner = _read("js/screens-guided-pi.js")
    bind_project = owner.split("function bindProject(project)", 1)[1].split(
        "function isActive()", 1
    )[0]

    assert "state.workflowReceipts = [];" in bind_project
    assert "state.sessionSelectionRevision += 1;" in bind_project
    assert "state.draft = '';" in bind_project
    assert "state.currentTurnResources = [];" in bind_project
    assert "state.childJobId = '';" in bind_project
    assert "state.regenerating = false;" in bind_project
    assert "state.regeneration = null;" in bind_project


def test_settled_turn_adopts_persisted_entry_ids_for_the_optimistic_row() -> None:
    """A sent message keeps no server entry id until the timeline is rebuilt.

    Regression: an ordinary turn settles with preserveTimeline=true so its live
    activity rows survive, which left the optimistically appended user row with
    an empty entryId and silently disabled explicit retry/edit actions until the
    user reloaded by hand.
    """

    owner = _read("js/screens-guided-pi.js")

    # The settle path must backfill instead of rebuilding the preserved timeline.
    assert "await refreshSession(!replacedBranch);" in owner
    assert "if (!replacedBranch) adoptPersistedEntryIds();" in owner

    backfill = owner.split("function adoptPersistedEntryIds()", 1)[1].split(
        "async function loadProjectSessions", 1
    )[0]
    # Only rows missing an id are touched, and only on an exact text match that
    # never moves backwards, so a replay can never target a different turn.
    assert "if (row.role !== 'user' || String(row.entryId || '').trim()) return;" in backfill
    assert "if (String(persisted[index].text || '').trim() !== text) continue;" in backfill
    assert "cursor = index + 1;" in backfill

def test_refresh_hides_intermediate_provider_project_and_activation_panels() -> None:
    shell = _read("js/screens-guided-pi.js")
    guided = _read("js/screens-guided.js")
    startup = _read("js/screens-guided-startup.js")
    startup_css = _read("css/guided-startup.css")
    index = _read("index.html")

    assert (
        "const restoring = !state.session && (state.loading || state.projectLoading || "
        "state.projectDiscoveryLoading)"
    ) in shell
    assert "restoring\n      ? restoringPanel()" in shell
    assert "正在读取当前项目的对话" in shell
    assert "main.classList.toggle('gpi-workspace', state.shell !== 'legacy')" in shell
    assert ".gd-main:has(#gdPiShell:not([hidden]) .gpi-panel)" not in _read("css/guided-pi-workspace.css")
    assert "STUDY_WORKSPACE.history(messages" not in shell
    assert "state.projectLoading = !!next" in shell
    assert "state.projectLoading = false" in shell
    assert "function setProjectDiscoveryLoading(active)" in shell
    assert "guidedDraftsRequest = window.EU_API.loadGuidedDrafts" in guided and "return guidedDraftsRequest;" in guided
    assert "await restoreGuidedProject" in guided
    assert "automatic_restore: true, draft_id: id" in guided
    assert "const draftsReady = loadGuidedDrafts()" in guided
    assert "Promise.allSettled([Promise.resolve(draftsReady), piReady]).then(() => openHostedLandingProject(piOwner)).finally" in guided
    assert guided.index("piOwner.mount(root.querySelector('#gdPiShell'))") < guided.index(
        "const draftsReady = loadGuidedDrafts()"
    )
    assert "piOwner.setProjectDiscoveryLoading(true)" in guided
    assert "piOwner.setProjectDiscoveryLoading(false)" in guided
    assert "正在恢复当前研究" in guided
    assert "return bindProjectToPi(result, row);" in guided
    assert "state.startupPromise = capabilitiesReady.then(() => loadStatus())" in shell
    assert "return state.startupPromise || Promise.resolve();" in shell
    assert "window.EU_GUIDED_STARTUP" in startup
    assert "data-guided-startup-shield" in startup
    assert ".gd-main:has(> .gd-startup-shield)" in startup_css
    assert ".gd-startup-shield" in startup_css
    assert "css/guided-startup.css?v=20261201-e786232743f5" in index
    assert "js/screens-guided-startup.js?v=20261201-9299a8995a8c" in index
    assert index.index("js/screens-guided-startup.js") < index.index("js/screens-guided.js")
    assert "gd-startup" not in _read("css/guided-projects.css")


@pytest.mark.parametrize("action", ["retry", "choose"])
def test_guided_failure_survives_remount_until_recovery_action(action: str) -> None:
    run_node(shutil.which("node") or "node", r"""
      const assert = require('node:assert/strict');
      const events = {}, recovery = [];
      global.document = { addEventListener: (name, handle) => { events[name] = handle; }, querySelectorAll: () => [] };
      global.window = { location: { reload: () => recovery.push('retry') },
        EU_GUIDED_PROJECTS: { showProjects: () => recovery.push('choose') } };
      require(process.argv[1] + '/html-escape.js');
      require(process.argv[1] + '/screens-guided-startup.js');
      const startup = window.EU_GUIDED_STARTUP, t = en => en, action = process.argv[2];
      startup.begin();
      startup.fail('guided_startup_request_failed', new Error());
      assert.match(startup.markup(t), /data-guided-startup-failed="guided_startup_request_failed"/);
      events.click({ target: { closest: () => ({ dataset: { guidedStartupAction: action } }) } });
      assert.deepEqual(recovery, [action]);
      assert.equal(startup.markup(t), '');
    """, str(STATIC / "js"), action, check=True)


def test_new_research_conversation_keeps_chat_open_until_data_is_needed() -> None:
    owner = _read("js/screens-guided-pi-data-consent.js")
    shell = _read("js/screens-guided-pi.js")
    data_binding_owner = _read("js/screens-guided-pi-data-binding.js")
    header = _read("js/screens-guided-pi-header.js")
    api = _read("js/api.js")

    assert "selection_in_progress" in owner
    assert "Return to data selection" in owner
    assert "Data selection is open" in owner
    assert "No data selected" not in owner
    assert "Keep chatting; choose data" not in owner
    assert "Paths stay in the EasyICU interface" in owner
    assert "data-gpi-data-source-action" in owner
    assert "data-gpi-data-demo" not in owner
    assert "data-gpi-data-planning" not in owner
    assert '<section class="gpi-data-consent"' in owner
    pending_picker = owner.split('function render(session, ctx)', 1)[1].split('function renderSourceOptions', 1)[0]
    assert 'data-gpi-next-choice=' in pending_picker
    assert '<details class="gpi-data-consent-later">' in pending_picker
    assert '${renderSourceOptions(session, ctx)}' in pending_picker
    assert "authorizePiCopilotDataSource" in data_binding_owner
    assert "confirm_selected_source" in data_binding_owner
    assert "data-source-authorization" in api
    assert "window.EU_API.authorizePiCopilotDataSource" in api

    session_panel = shell[
        shell.index("function sessionPanel()") : shell.index("function demoPanel()")
    ]
    send_text = shell[
        shell.index("async function sendText(") : shell.index(
            "async function sendMessage()"
        )
    ]
    assert '<div class="gpi-compose">' in session_panel
    # A running child job, or a plan start the host has not answered yet.
    assert '<div class="gpi-compose-card${activeChild || starting ? \' is-running\' : \'\'}">' in session_panel
    assert "dataConsentRequired ? '' : `<div class=\"gpi-compose\">" not in session_panel
    assert "DATA_CONSENT.requiresConfirmation" not in send_text
    assert "Reviewer demo" not in header
    assert "演示：从提问到结果" in shell
    assert "Full demo" not in header


def test_formal_plan_buttons_append_one_concise_governed_action() -> None:
    owner = _read("js/screens-guided-pi-plan-actions.js")
    shell = _read("js/screens-guided-pi.js")
    resources = _read("js/screens-guided-pi-resources.js")

    assert "async function startFormalPlanGeneration(reasonCode, options = {})" in owner
    assert "text: request.text" in owner
    assert "api.startAgentRun" in owner
    assert "? 'resume_checkpoint'" in owner
    assert ": 'fresh'" in owner
    approval = owner.split("async function submitReview", 1)[1].split(
        "async function retryFailedExecution", 1
    )[0]
    assert "api.submitAgentRunReview" in approval
    assert "host.sendText(" not in approval
    assert "MODULES.require('planActions').create({" in shell
    assert "async function submitCurrentPlanReview" not in shell
    assert "'auto_generate_plan', 'auto_revise_plan', 'generate_plan'" in shell
    assert "'auto_generate_plan', 'auto_revise_plan', 'generate_plan'" in resources
    decision = owner.split("async function confirmDecision", 1)[1].split(
        "function governedNextChoiceGrants", 1
    )[0]
    assert "'plan_configuration_superseded'" in decision
    assert "{automatic: true}" in decision


def test_confirmed_plan_choice_revises_in_place_without_a_fake_user_message() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{EasyICU: {{guidedPi: {{optional: () => null}}}}}};
      eval({owner!r});
      const calls = [];
      let busy = false;
      const host = {{
        tr: (en, zh) => zh,
        errorText: error => String(error && error.message || error),
        regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => ({{
          session_id: 's1',
          binding: {{run_id: 'run_old', study_context_id: 'study1', study_revision: 7}},
          research_provider: {{provider: 'openai', credential_source: 'pi_verified'}},
        }}),
        workflow: () => ({{
          next_action_code: 'plan_configuration_superseded',
          host_decisions: {{plan_transition: {{
            family: 'plan_transition', next_action_code: 'plan_configuration_superseded',
            scientific_configuration_sha256: 'a'.repeat(64), source_run_id: 'run_old',
          }}}},
        }}),
        busy: () => busy,
        sessionIsStale: () => false,
        api: () => ({{
          confirmPiCopilotPlanDecision: async () => ({{next_action: 'replan'}}),
          loadStudyContext: async id => ({{context: {{
            id, question: 'E2 question', data_source: {{path: '/prepared/miiv'}},
          }}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'plan-new'}};}},
        }}),
        projectId: () => 'p1', turnGrants: () => [],
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}},
        setBusy: value => {{busy = value;}}, setError: () => {{}},
        setDraft: value => calls.push(['draft', value]),
        appendMessage: value => calls.push(['message', value.text]),
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      actions.confirmDecision({{
        decision_code: 'ADJUSTMENT_SET_NOT_USER_CONFIRMED',
        option_id: 'accept_proposed_adjustment',
      }}).then(() => process.stdout.write(JSON.stringify(calls)));
    """
    completed = run_node(node, script, check=True)
    calls = json.loads(completed.stdout)
    assert not any(call[0] == "message" for call in calls)
    assert ["draft", ""] in calls
    # The host records the action from the decision the submission carries.
    plan_call = next(call for call in calls if call[0] == "plan")
    assert plan_call[1]["host_action"] == {
        "session_id": "s1",
        "project_id": "p1",
        "action_code": "auto_revise_plan",
        "decision": {
            "family": "plan_transition",
            "next_action_code": "plan_configuration_superseded",
            "scientific_configuration_sha256": "a" * 64,
            "source_run_id": "run_old",
        },
    }
    assert not any(call[0] == "host-action" for call in calls)


def test_a_card_bound_plan_choice_sends_its_digest_and_others_send_none() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{EasyICU: {{guidedPi: {{optional: () => null}}}}}};
      eval({owner!r});
      const bodies = [];
      const host = {{
        tr: (en, zh) => zh, errorText: String, regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => ({{session_id: 's1', binding: {{run_id: 'run_old', study_revision: 3}}}}),
        workflow: () => ({{}}), busy: () => false, sessionIsStale: () => false,
        api: () => ({{confirmPiCopilotPlanDecision: async (_id, body) => {{ bodies.push(body); return {{}}; }}}}),
        projectId: () => 'p1', turnGrants: () => [], render: () => {{}},
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}},
        setBusy: () => {{}}, setError: () => {{}}, setDraft: () => {{}},
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      (async () => {{
        await actions.confirmDecision({{decision_code: 'SURVIVAL_LANDMARK_OWNER_NOT_SEALED',
          option_id: 'fixed_landmark_survival', card_sha256: 'c'.repeat(64)}});
        await actions.confirmDecision({{decision_code: 'ADJUSTMENT_SET_NOT_USER_CONFIRMED',
          option_id: 'accept_proposed_adjustment', card_sha256: ''}});
        process.stdout.write(JSON.stringify(bodies));
      }})();
    """
    bodies = json.loads(run_node(node, script, check=True).stdout)
    assert bodies[0]["card_sha256"] == "c" * 64
    assert "card_sha256" not in bodies[1]


def test_governed_plan_action_owner_executes_generation_review_and_retry() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      let busy = false;
      const digest = 'a'.repeat(64);
      const decisions = {{
        plan_transition: {{family: 'plan_transition', next_action_code: 'plan_configuration_superseded',
          scientific_configuration_sha256: digest, source_run_id: 'r1'}},
        plan_review: {{family: 'plan_review', run_id: 'r1',
          scientific_configuration_sha256: digest, review_authority_sha256: 'b'.repeat(64)}},
        execution_retry: {{family: 'execution_retry', source_run_id: 'r1', gate_reason: '',
          scientific_configuration_sha256: digest}},
      }};
      let workflow = {{next_action_code: 'plan_configuration_superseded', host_decisions: decisions}};
      const host = {{
        tr: (en, zh) => zh,
        errorText: error => String(error && error.message || error),
        regeneration: {{isPlanActionText: value => /研究计划/.test(String(value || ''))}},
        nextActions: {{governedPlanGrants: () => ['provider_run']}},
        replay: {{retryFailedExecution: async options => {{
          calls.push(['retry', options.hostAction]);
          return {{job_id: 'retry-job'}};
        }}}},
        session: () => ({{
          session_id: 's1',
          binding: {{run_id: 'r1', study_context_id: 'study1'}},
          research_provider: {{provider: 'openai', credential_source: 'pi_verified'}},
        }}),
        workflow: () => workflow,
        busy: () => busy,
        sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async id => ({{context: {{
            id, question: 'E1 question', data_source: {{path: '/prepared/miiv'}},
          }}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'plan-job'}};}},
          submitAgentRunReview: async body => {{calls.push(['review', body]); return {{job_id: 'review-job'}};}},
        }}),
        projectId: () => 'p1',
        turnGrants: () => ['configure'],
        sendText: async (...args) => calls.push(['send', ...args]),
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}},
        setBusy: value => {{busy = value;}}, setError: () => {{}},
        appendMessage: value => calls.push(['message', value.text]),
        truncateMessagesAt: id => calls.push(['truncate', id]),
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      (async () => {{
        await actions.startFormalPlanGeneration('provider_ready_to_generate_plan');
        workflow = {{
          next_action_code: 'plan_scientific_changes_required',
          host_decisions: decisions,
          plan_review_summary: {{
            authorization_questions: [],
            automatic_revision_blockers: ['POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED'],
            remediation_buckets: {{agent_plan_revision: ['FIGURE_ROLE_COVERAGE_INCOMPLETE']}},
          }},
        }};
        const beforeBlockedRevision = calls.length;
        if (await actions.continueSystemOwnedPlanProgression()) {{
          throw new Error('An unresolved non-Planner blocker started a revision');
        }}
        if (calls.length !== beforeBlockedRevision) {{
          throw new Error('Blocked progression mutated workflow state');
        }}
        workflow.plan_review_summary.automatic_revision_blockers = [];
        await actions.continueSystemOwnedPlanProgression();
        await actions.continueSystemOwnedPlanProgression();
        await actions.confirmWorkflow({{
          code: 'planner_checkpoint_resume_available',
          message: 'long internal checkpoint prompt',
          grants: ['provider_run'],
        }});
        await actions.startFormalPlanGeneration(
          'failed_pipeline_requires_fresh_plan', {{automatic: true}},
        );
        await actions.confirmWorkflow({{
          code: 'plan_execution_upgrade_required',
          message: 'long internal data preparation prompt',
          grants: ['provider_run'],
        }});
        await actions.submitReview('approved');
        await actions.retryFailedExecution();
        const authority = actions.regenerationAuthority('重新生成研究计划', 'user_edited_message');
        process.stdout.write(JSON.stringify({{calls, authority}}));
      }})().catch(error => {{console.error(error); process.exit(1);}});
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload["authority"] == {
        "grants": ["configure", "provider_run"],
        "intent": "confirm_fresh_plan_generation",
    }
    assert payload["calls"][0] == ["message", "生成候选研究计划"]
    assert payload["calls"][1][0] == "plan"
    assert payload["calls"][1][1]["planner_start_mode"] == "fresh"
    assert payload["calls"][1][1]["literature_search_authorized"] is True
    revision_calls = [
        call
        for call in payload["calls"]
        if call[0] == "plan" and call[1]["planner_start_mode"] == "auto"
    ]
    assert len(revision_calls) == 2
    bound_revision_calls = [
        call for call in revision_calls if call[1]["plan_revision_source_run_id"]
    ]
    assert len(bound_revision_calls) == 2
    assert all(
        call[1]["plan_revision_source_run_id"] == "r1"
        for call in bound_revision_calls
    )
    assert all(
        call[1]["literature_search_authorized"] is True
        for call in revision_calls
    )
    # Each submission carries the decision it answers and its action; the
    # host records it, so the browser writes no row of its own.
    host_actions = [
        call[1]["host_action"]["action_code"]
        for call in payload["calls"]
        if call[0] == "plan" and "host_action" in call[1]
    ]
    assert "auto_revise_plan" in host_actions
    assert not any(call[0] == "host-action" for call in payload["calls"])
    assert ["message", "重新生成研究计划"] not in payload["calls"]
    resume_message = [
        call for call in payload["calls"]
        if call[:2] == ["message", "继续生成候选研究计划"]
    ]
    assert len(resume_message) == 1
    resume_calls = [
        call for call in payload["calls"]
        if call[0] == "plan" and call[1]["planner_start_mode"] == "resume_checkpoint"
    ]
    assert len(resume_calls) == 1
    assert not any(call[:2] == ["send", "long internal checkpoint prompt"] for call in payload["calls"])
    failed_plan_calls = [
        call
        for call in revision_calls
        if not call[1]["plan_revision_source_run_id"]
    ]
    assert len(failed_plan_calls) == 0
    assert not any(
        call[:2] == ["send", "long internal failure prompt"]
        for call in payload["calls"]
    )
    prepare_calls = [
        call for call in payload["calls"]
        if call[0] == "plan"
        and call[1].get("host_action", {}).get("action_code") == "prepare_analysis_data"
    ]
    assert len(prepare_calls) == 1
    fresh_plan_calls = [
        call for call in payload["calls"]
        if call[0] == "plan" and call[1]["planner_start_mode"] == "fresh"
    ]
    assert len(fresh_plan_calls) == 2
    # Retrying a failed planning run is a fresh plan: no reviewed source was
    # created to bind. A repair of a reviewed run uses auto mode instead.
    assert all(not call[1]["plan_revision_source_run_id"] for call in fresh_plan_calls)
    assert not any(
        call[:2] == ["send", "long internal data preparation prompt"]
        for call in payload["calls"]
    )
    assert "generate_plan" in host_actions
    review_call = next(call for call in payload["calls"] if call[0] == "review")
    assert review_call[1]["host_action"]["action_code"] == "execute_plan"
    assert review_call[1]["host_action"]["decision"]["family"] == "plan_review"
    retry_call = next(call for call in payload["calls"] if call[0] == "retry")
    assert retry_call[1]["action_code"] == "retry_analysis"
    assert retry_call[1]["decision"]["source_run_id"] == "r1"
    assert ["child", "plan-job", "easyicu_full_run_submitted"] in payload["calls"]
    assert ["child", "review-job", "easyicu_review_submitted"] in payload["calls"]
    assert ["child", "retry-job", "easyicu_full_run_resume_submitted"] in payload["calls"]


def test_candidate_plan_upgrade_waits_for_review_then_uses_explicit_confirmation() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      let studyRevision = 4;
      const host = {{
        tr: (en, zh) => zh, errorText: error => String(error), regeneration: {{}},
        nextActions: {{}}, replay: {{}}, projectId: () => 'p1', turnGrants: () => [],
        session: () => ({{
          session_id: 'session-1',
          binding: {{
            run_id: 'candidate-run', study_context_id: 'study1',
            study_revision: studyRevision,
          }},
          research_provider: {{provider: 'openai'}},
        }}),
        workflow: () => ({{
          next_action_code: 'plan_execution_upgrade_required',
          host_decisions: {{plan_transition: {{
            family: 'plan_transition', next_action_code: 'plan_execution_upgrade_required',
            scientific_configuration_sha256: 'a'.repeat(64), source_run_id: 'candidate-run',
          }}}},
        }}),
        busy: () => false, sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{question: 'q', data_source: {{path: '/prepared'}}}}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'upgrade-job'}};}},
        }}),
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        refreshSession: async (...args) => {{calls.push(['refresh', ...args]);}},
        loadWorkflow: async () => {{}}, setBusy: () => {{}},
        setError: () => {{}}, appendMessage: value => calls.push(['message', value.text]),
        truncateMessagesAt: () => {{}},
      }};
      (async () => {{
        const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
        const first = await actions.continueSystemOwnedPlanProgression();
        studyRevision = 5;
        const second = await actions.continueSystemOwnedPlanProgression();
        const directAutomatic = await actions.startFormalPlanGeneration(
          'plan_execution_upgrade_required', {{automatic: true}},
        );
        const beforeConfirmation = calls.slice();
        await actions.confirmWorkflow({{
          code: 'plan_execution_upgrade_required', message: 'internal', grants: ['provider_run'],
        }});
        process.stdout.write(JSON.stringify({{first, second, directAutomatic, beforeConfirmation, calls}}));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload["first"] is False
    assert payload["second"] is False
    assert payload["directAutomatic"] is False
    assert payload["beforeConfirmation"] == []
    plan_calls = [call for call in payload["calls"] if call[0] == "plan"]
    assert len(plan_calls) == 1
    assert plan_calls[0][1]["planner_start_mode"] == "auto"
    assert plan_calls[0][1]["plan_revision_source_run_id"] == "candidate-run"
    # The confirmation leaves the host's record line, read back with the
    # session, not a quotation this page cannot keep across a reload.
    assert [call for call in payload["calls"] if call[0] == "message"] == []
    child_at = payload["calls"].index(
        ["child", "upgrade-job", "easyicu_full_run_upgrade_submitted"]
    )
    assert ["refresh", True] in payload["calls"][child_at:]
    assert plan_calls[0][1]["host_action"]["action_code"] == "prepare_analysis_data"
    assert plan_calls[0][1]["host_action"]["decision"]["next_action_code"] == (
        "plan_execution_upgrade_required"
    )
    assert not any(call[0] == "host-action" for call in payload["calls"])
    assert [
        "child", "upgrade-job", "easyicu_full_run_upgrade_submitted"
    ] in payload["calls"]


def test_failed_candidate_upgrade_is_not_replayed_automatically_after_reload() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      const session = {{
        session_id: 'session-1',
        binding: {{
          run_id: 'candidate-run', study_context_id: 'study1', study_revision: 8,
        }},
        archived_child_jobs: [{{
          job_id: 'failed-upgrade', kind: 'agent-run', status: 'failed',
          error_code: 'research_pipeline_execution_failed', created_at_epoch: 10,
        }}],
        research_provider: {{provider: 'openai'}},
      }};
      let actionCode = 'provider_ready_to_generate_plan';
      const host = {{
        tr: (en, zh) => zh, errorText: error => String(error), regeneration: {{}},
        nextActions: {{}}, replay: {{}}, projectId: () => 'p1', turnGrants: () => [],
        session: () => session,
        workflow: () => ({{next_action_code: 'plan_execution_upgrade_required'}}),
        busy: () => false, sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{question: 'q', data_source: {{path: '/prepared'}}}}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'explicit-retry'}};}},
        }}),
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}}, setBusy: () => {{}},
        setError: () => {{}}, appendMessage: value => calls.push(['message', value.text]),
        truncateMessagesAt: () => {{}},
      }};
      (async () => {{
        const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
        const automatic = await actions.continueSystemOwnedPlanProgression();
        await actions.confirmWorkflow({{
          code: 'plan_execution_upgrade_required', message: 'internal', grants: ['provider_run'],
        }});
        process.stdout.write(JSON.stringify({{automatic, calls}}));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload["automatic"] is False
    plan_calls = [call for call in payload["calls"] if call[0] == "plan"]
    assert len(plan_calls) == 1
    assert plan_calls[0][1]["plan_revision_source_run_id"] == "candidate-run"
    assert [
        "child",
        "explicit-retry",
        "easyicu_full_run_upgrade_submitted",
    ] in payload["calls"]


def test_stale_scientific_policy_regenerates_without_fake_user_turn() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      const host = {{
        tr: (en, zh) => zh, errorText: error => String(error), regeneration: {{}},
        nextActions: {{}}, replay: {{}}, projectId: () => 'p1', turnGrants: () => [],
        session: () => ({{
          session_id: 'session-1',
          binding: {{run_id: 'stale-run', study_context_id: 'study1'}},
          research_provider: {{provider: 'openai'}},
        }}),
        workflow: () => ({{
          next_action_code: 'scientific_plan_review_policy_stale',
          host_decisions: {{plan_transition: {{
            family: 'plan_transition', next_action_code: 'scientific_plan_review_policy_stale',
            scientific_configuration_sha256: 'a'.repeat(64), source_run_id: 'stale-run',
          }}}},
        }}),
        busy: () => false, sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{question: 'q', data_source: {{path: '/prepared'}}}}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'fresh-job'}};}},
        }}),
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}}, setBusy: () => {{}},
        setError: () => {{}}, appendMessage: value => calls.push(['message', value.text]),
        truncateMessagesAt: () => {{}},
      }};
      (async () => {{
        const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
        const first = await actions.continueSystemOwnedPlanProgression();
        const second = await actions.continueSystemOwnedPlanProgression();
        process.stdout.write(JSON.stringify({{first, second, calls}}));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload["first"] is True
    assert payload["second"] is False
    plan_calls = [call for call in payload["calls"] if call[0] == "plan"]
    assert len(plan_calls) == 1
    assert plan_calls[0][1]["planner_start_mode"] == "auto"
    assert plan_calls[0][1]["plan_revision_source_run_id"] == ""
    assert not any(call[0] == "message" for call in payload["calls"])
    assert plan_calls[0][1]["host_action"]["action_code"] == "auto_revise_plan"
    assert not any(call[0] == "host-action" for call in payload["calls"])


def test_bare_continue_advances_system_owned_plan_revision_without_chat() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      let draft = '请继续';
      const host = {{
        tr: (en, zh) => zh, errorText: error => String(error), regeneration: {{}},
        nextActions: {{}}, replay: {{}}, projectId: () => 'p1', turnGrants: () => [],
        session: () => ({{
          binding: {{run_id: 'reviewed-run', study_context_id: 'study1'}},
          research_provider: {{provider: 'openai'}},
        }}),
        workflow: () => ({{
          next_action_code: 'plan_scientific_changes_required',
          plan_review_summary: {{
            authorization_questions: [],
            remediation_buckets: {{agent_plan_revision: ['TIMING_ALREADY_RESOLVED']}},
          }},
        }}),
        busy: () => false, sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{question: 'q', data_source: {{path: '/prepared'}}}}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'repair-job'}};}},
        }}),
        render: () => calls.push(['render']),
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}},
        setBusy: value => calls.push(['busy', value]), setError: () => {{}},
        setDraft: value => {{draft = value;}},
        appendMessage: value => calls.push(['message', value.text]),
        truncateMessagesAt: () => {{}},
      }};
      (async () => {{
        const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
        const detailed = await actions.continueUserRequestedSystemProgression('请继续，并把结局改成28天死亡');
        const bare = await actions.continueUserRequestedSystemProgression('请继续');
        process.stdout.write(JSON.stringify({{detailed, bare, draft, calls}}));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload["detailed"] is False
    assert payload["bare"] is True
    assert payload["draft"] == ""
    assert ["message", "请继续"] in payload["calls"]
    plan_calls = [call for call in payload["calls"] if call[0] == "plan"]
    assert len(plan_calls) == 1
    assert plan_calls[0][1]["planner_start_mode"] == "auto"
    assert plan_calls[0][1]["plan_revision_source_run_id"] == "reviewed-run"
    assert ["child", "repair-job", "easyicu_full_run_submitted"] in payload["calls"]


def test_manual_scientific_plan_repair_does_not_trigger_a_duplicate_automatic_run() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      let workflow = {{next_action_code: 'plan_scientific_changes_required', plan_review_summary: {{
        authorization_questions: [], automatic_revision_blockers: [],
        remediation_buckets: {{agent_plan_revision: ['SYNTHETIC_PLAN_REPAIR']}},
      }}}};
      const host = {{
        tr: (en, zh) => zh, errorText: error => String(error), regeneration: {{}},
        nextActions: {{}}, replay: {{}}, projectId: () => 'p1', turnGrants: () => [],
        session: () => ({{binding: {{run_id: 'reviewed-run', study_context_id: 'study1'}}, research_provider: {{provider: 'openai'}}}}),
        workflow: () => workflow, busy: () => false, sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{question: 'q', data_source: {{path: '/prepared'}}}}}}),
          startAgentRun: async body => {{calls.push(body); return {{job_id: 'plan-job'}};}},
        }}),
        render: () => {{}}, recordHostAction: async () => {{}}, watchChildJob: () => {{}},
        refreshSession: async () => {{}}, loadWorkflow: async () => {{}}, setBusy: () => {{}},
        setError: () => {{}}, appendMessage: () => {{}}, truncateMessagesAt: () => {{}},
      }};
      (async () => {{
        const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
        await actions.startFormalPlanGeneration('plan_scientific_changes_required');
        await actions.continueSystemOwnedPlanProgression();
        process.stdout.write(JSON.stringify(calls));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = run_node(node, script, check=True)
    calls = json.loads(completed.stdout)
    assert len(calls) == 1
    assert calls[0]["planner_start_mode"] == "auto"


def test_scientific_review_without_planner_owned_repair_does_not_rerun() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const host = {{
        tr: (en, zh) => zh, regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => ({{binding: {{run_id: 'run1', study_context_id: 'study1'}}}}),
        workflow: () => ({{
          next_action_code: 'plan_scientific_changes_required',
          plan_review_summary: {{
            authorization_questions: [],
            remediation_buckets: {{study_authority_change: ['POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED']}},
          }},
        }}),
        busy: () => false, sessionIsStale: () => false, api: () => ({{
          startAgentRun: async () => {{ throw new Error('must not start'); }},
        }}),
        render: () => {{}}, setBusy: () => {{}}, setError: () => {{}},
      }};
      (async () => {{
        const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
        process.stdout.write(String(await actions.continueSystemOwnedPlanProgression()));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = run_node(node, script, check=True)
    assert completed.stdout == "false"


def test_new_research_session_starters_minimize_interaction_cost() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-starters.js")
    shell = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    workspace = _read("js/screens-guided-pi-study-workspace.js")
    index = _read("index.html")
    script = f"""
      global.window = {{ EU_HTML: {{ esc: value => String(value) }} }};
      eval({owner!r});
      const tr = (en, zh) => zh;
      const html = window.EU_GUIDED_PI_STARTERS.render({{ tr, disabled: false }});
      function eventFor(value, intent, method) {{
        const node = {{ dataset: {{}}, closest: selector => selector.includes('starter-compose') ? node : null }};
        node.dataset.gpiStarterCompose = value;
        node.dataset.gpiStarterIntent = intent;
        node.dataset.gpiStarterMethod = method;
        return {{ target: node }};
      }}
      const compose = window.EU_GUIDED_PI_STARTERS.actionFromEvent(eventFor('我想研究：', 'implement_scientific_question', 'survival-time-to-event'), tr);
      const clinical = window.EU_GUIDED_PI_STARTERS.actionFromDiscoveryChoice('从临床困惑开始', tr);
      const article = window.EU_GUIDED_PI_STARTERS.actionFromDiscoveryChoice('从已有文章或 PDF 开始', tr);
      const data = window.EU_GUIDED_PI_STARTERS.actionFromDiscoveryChoice('从现有 ICU 数据开始', tr);
      window.EU_CAPABILITIES = {{ capabilities: {{ method_skills: {{ items: Array.from({{ length: 6 }}, (_, index) => ({{
        id: `workflow-${{index + 1}}`, title: `Workflow ${{index + 1}}`, title_zh: `工作流${{index + 1}}`,
        category: 'Category', category_zh: '类别', description: 'Description', description_zh: '说明',
        prompt: `Prompt ${{index + 1}}`, prompt_zh: `问题${{index + 1}}`, capability_id: `capability_${{index + 1}}`,
        action_ids: [], claim_ceiling: 'analysis_only', enabled: true,
      }})) }} }} }};
      const catalogHtml = window.EU_GUIDED_PI_STARTERS.render({{ tr, disabled: false }});
      console.log(JSON.stringify({{ html, compose, clinical, article, data, catalogHtml }}));
    """
    completed = run_node(node, script, check=True)
    assert "开始一项 ICU 研究" in completed.stdout
    assert "写下你的临床问题，选择数据，再核对分析计划。" in completed.stdout
    assert "试试这些问题" in completed.stdout
    assert "乳酸与院内死亡" in completed.stdout and "AmsterdamUMCdb · 表型与亚型" in completed.stdout
    assert "浏览全部技能与方法" in completed.stdout
    # Example questions support the deployed database/question search.
    assert "data-gpi-starter-search" in completed.stdout
    assert "data-gpi-starter-shuffle" not in completed.stdout
    assert "工作流1" not in completed.stdout
    assert '"kind":"compose"' in completed.stdout
    assert '"intent":"implement_scientific_question"' in completed.stdout
    assert '"id":"survival-time-to-event"' in completed.stdout
    assert '"capabilityId":"survival_time_to_event_v1"' in completed.stdout
    assert "请用 Idea Mining 从这个临床困惑中发掘研究方向：" in completed.stdout
    assert "请从我附加的文章或 PDF 中发掘研究方向：" in completed.stdout
    assert "prepareEntryCompose(starterAction);" in events
    assert "STUDY_WORKSPACE.selectMethodTemplate" in events
    assert "function selectMethodTemplate" in workspace
    assert "capabilityId: String(descriptor.capabilityId" in workspace
    assert "STARTERS.filter(state.host, event.target.value)" in events
    assert "STARTERS.shuffle(" not in events
    assert "STARTERS.actionFromDiscoveryChoice(message, tr)" in events
    assert "prepareEntryCompose(discoveryAction);" in events
    assert "sendText(discoveryAction.text, [], discoveryAction.intent, true, 'host_prompt');" in events
    assert "sendText(starterAction.text, []);" not in shell
    assert "IDEA_SOURCE.suggestsIdeaMining" in shell
    assert "composer: `<div class=\"gpi-compose gpi-entry-compose\">" in shell
    assert "emptyResearch ? ''" in shell
    assert index.index("screens-guided-pi-starters.js") < index.index("screens-guided-pi.js")


def test_copilot_idea_source_reuses_existing_pdf_and_url_adapters() -> None:
    source = _read("js/screens-guided-pi-idea-source.js")
    shell = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    index = _read("index.html")

    assert "api().ingestIdeaPdf" in source
    assert "api().resolveIdeaSource" in source
    assert "Full PDF bytes are never" in source
    assert "data-gpi-idea-pdf-input" in source
    assert "gpi-idea-source-menu" in source
    assert "data-gpi-idea-url-focus" in source
    assert "IDEA_SOURCE.status" in shell
    assert "IDEA_SOURCE.controls" in shell
    assert "你想研究什么 ICU 科学问题？" in shell
    assert "prepareForMessage" in source
    assert "idea_source: ideaSource" in shell
    assert "IDEA_SOURCE.suggestsIdeaMining" in shell
    assert "IDEA_SOURCE.handleClick" in events
    assert "IDEA_SOURCE.handleChange" in events
    assert index.index("screens-guided-pi-idea-source.js") < index.index(
        "screens-guided-pi.js"
    )


def test_research_entry_routing_has_typed_starter_and_ambiguous_fallback() -> None:
    prompt = (NODE_APP / "src" / "main.mjs").read_text(encoding="utf-8")
    finalizer = (NODE_APP / "src" / "post-tool-finalization.mjs").read_text(
        encoding="utf-8"
    )
    service = (STATIC.parent / "pi_copilot" / "service.py").read_text(
        encoding="utf-8"
    )
    routes = (STATIC.parent / "routes" / "pi_copilot.py").read_text(
        encoding="utf-8"
    )

    for intent in (
        "idea_discovery_entry",
        "idea_mining_entry",
        "idea_mining_candidate_selection",
        "implement_scientific_question",
        "data_first_entry",
        "clarify_research_entry",
    ):
        assert intent in prompt
        assert intent in routes
    assert "provider_text = prepared_input.provider_message" in service
    assert "infer_research_entry_intent(provider_text)" in service
    assert "infer_idea_mining_followup_intent(provider_text)" in service
    assert "workflow.workflow.current_stage == \"idea\"" in service
    assert "this first sentence is only a topic fragment" in prompt
    assert "does not state a relationship, comparison, effect, or prediction" in prompt
    assert "Do not call any tool" in prompt
    assert "End with this exact clickable block" in prompt
    assert "do not yet have a research direction" in prompt
    assert "do not invent candidate ideas" in prompt
    assert "[EASYICU_ZERO_DIRECTION_ENTRY_V1]" in prompt
    assert "从临床困惑开始" in finalizer
    assert "从已有文章或 PDF 开始" in finalizer
    assert "totalTokens: 0" in finalizer


def test_guided_header_and_progress_keep_secondary_controls_available() -> None:
    header = _read("js/screens-guided-pi-header.js")
    shell = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    aside_owner = _read("js/screens-guided-pi-aside.js")

    assert "guidedPi.declare('header', { render, renderModelControl });" in header
    assert "gpi-head-new" in header and "data-gpi-new" in header
    assert '<summary class="gpi-model-binding"' in header
    # The chip is a menu now, but the full connection page must stay reachable
    # as one row inside it rather than being the only thing it can do.
    assert 'data-gpi-config' in header
    # The host scopes model selection to the saved conversation connection.
    assert "选择对话模型" in header
    assert "在当前连接上切换模型" not in header
    assert "gpi-head-overflow-menu" in header
    for selector in (
        "data-gpi-study-setup",
        "data-gpi-config",
    ):
        assert selector in header
    for selector in ("data-gpi-presentation-pin", "data-gpi-demo"):
        assert selector not in header
    assert "演示：从提问到结果" in shell
    assert "HEADER.render(headerOptions)" in shell
    assert "HEADER.renderModelControl(headerOptions)" in shell
    assert "function dismissHeaderOverflow(event)" in events
    assert "function dismissHeaderOverflow(event)" not in shell
    assert 'data-gpi-input rows="2"' in shell
    assert "gpi-log-start" in shell
    assert "gd-pipeline-next" in aside_owner
    assert "gd-pipeline-checklist" in aside_owner


def test_new_conversation_control_clears_the_selected_session() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-events.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const handlers = {{}};
      const calls = [];
      const state = {{
        host: {{
          addEventListener: (name, handler) => {{ handlers[name] = handler; }},
          querySelector: () => null,
        }},
        sessionSelectionRevision: 3,
        session: {{session_id: 'session-old'}},
        messages: [{{role: 'user', content: 'old'}}],
        editingMessageId: 'message-old',
      }};
      const inert = {{
        handleClick: () => false,
        handleSubmit: () => false,
        actionFromEvent: () => null,
      }};
      const events = window.EU_GUIDED_PI_EVENTS.create({{
        state,
        MESSAGE_ACTIONS: inert,
        STARTERS: inert,
        COHORT_ELIGIBILITY: inert,
        DATA_CONSENT: inert,
        STUDY_WORKSPACE: {{
          removeReference: () => {{}},
          removeSkill: () => {{}},
          removeMethod: () => {{}},
        }},
        projectId: () => 'project-1',
        createSession: () => calls.push('create'),
        startEntry: () => calls.push('entry'),
        render: () => calls.push('render'),
        rememberSession: id => calls.push('remember:' + id),
      }});
      events.wire();
      const target = {{
        closest: selector => selector === '[data-gpi-new]' ? target : null,
      }};
      handlers.click({{target}});
      console.log(JSON.stringify({{
        revision: state.sessionSelectionRevision,
        session: state.session,
        messages: state.messages,
        editingMessageId: state.editingMessageId,
        calls,
      }}));
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)

    assert payload == {
        "revision": 4,
        "session": None,
        "messages": [],
        "editingMessageId": "",
        # 新会话 goes through startEntry, which reuses an empty draft before creating.
        "calls": ["remember:", "render", "entry"],
    }


def test_pending_data_source_offers_explicit_binding_before_planning() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-data-consent.js")
    script = f"""
      global.window = {{ EU_HTML: {{ esc: value => String(value || '') }} }};
      eval({owner!r});
      const ctx = {{
        tr: (en) => en,
        esc: (value) => String(value),
        icon: () => '',
      }};
      const pending = window.EU_GUIDED_PI_DATA_CONSENT.render({{
        data_source_authorization: {{status: 'pending', reason: 'local_data_selection_required'}},
      }}, ctx);
      const selecting = window.EU_GUIDED_PI_DATA_CONSENT.render({{
        data_source_authorization: {{status: 'selection_in_progress', reason: 'local_data_selection_required'}},
      }}, ctx);
      const reusable = window.EU_GUIDED_PI_DATA_CONSENT.render({{
        data_source_authorization: {{
          status: 'pending', reason: 'project_source_confirmation_required',
          source: {{label: 'MIMIC-IV', reference_release: '3.1'}},
        }},
      }}, ctx);
      if (!pending.includes('data-gpi-data-source-action="begin_local_selection"')) throw new Error('missing source must offer selection');
      if (!selecting.includes('<section class="gpi-data-consent"')) throw new Error('active selection must stay visible');
      if (!reusable.includes('data-gpi-data-source-action="use_study_required_data"')) throw new Error('existing source needs confirmation');
      if (!reusable.includes('data-gpi-data-source-action="begin_local_selection"')) throw new Error('another source must remain selectable');
      if (!reusable.includes('MIMIC-IV v3.1')) throw new Error('bound source identity must be path free and visible');
      console.log('ok');
    """
    completed = run_node(node, script, check=True)
    assert completed.stdout.strip() == "ok"


def test_confirmed_data_scope_replays_its_original_choices_on_the_source_turn() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-data-consent.js")
    shell = _read("js/screens-guided-pi.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const ctx = {{
        tr: (en) => en,
        esc: value => String(value),
        icon: () => '',
      }};
      const session = {{data_source_authorization: {{
        status: 'confirmed',
        confirmation_mode: 'reuse_project_source',
        extraction_scope: 'study_required',
        source: {{label: 'MIMIC-IV', reference_release: '3.1'}},
      }}}};
      const history = window.EU_GUIDED_PI_DATA_CONSENT.renderPast(session, ctx);
      console.log(JSON.stringify({{
        matches: window.EU_GUIDED_PI_DATA_CONSENT.matchesSourceSelection(
          session, 'MIMIC-IV v3.1'
        ),
        rejectsLaterMessage: window.EU_GUIDED_PI_DATA_CONSENT.matchesSourceSelection(
          session, '查看科学审阅'
        ),
        history,
      }}));
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)

    assert payload["matches"] is True
    assert payload["rejectsLaterMessage"] is False
    assert "Historical data-preparation choice" in payload["history"]
    assert "Data source confirmed" in payload["history"]
    assert "MIMIC-IV v3.1" in payload["history"]
    assert "Only study-required data was selected" in payload["history"]
    assert "Options provided at the time" not in payload["history"]
    assert "data-gpi-data-source-action" not in payload["history"]
    assert "historicalDataConsent" in shell
    assert "DATA_CONSENT.renderPast" in shell


def test_agent_default_data_scope_is_shown_as_system_policy_not_user_choice() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-data-consent.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const history = window.EU_GUIDED_PI_DATA_CONSENT.renderPast({{
        data_source_authorization: {{
          status: 'confirmed',
          confirmation_mode: 'agent_default_study_required',
          extraction_scope: 'study_required',
          source: {{label: 'MIMIC-IV', reference_release: '3.1'}},
        }},
      }}, {{tr: en => en, esc: String, icon: () => ''}});
      process.stdout.write(history);
    """
    rendered = run_node(node, script, check=True).stdout

    assert "prepare only the data required by the reviewed plan" in rendered
    assert "automatic system policy" in rendered
    assert "Options provided at the time" not in rendered
    assert "data-gpi-data-source-action" not in rendered


def test_initial_candidate_plan_starts_automatically_once_per_session() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      let busy = false;
      let sessionId = 'session-1';
      const host = {{
        tr: en => en,
        errorText: error => String(error && error.message || error),
        regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => ({{
          session_id: sessionId,
          binding: {{study_context_id: 'study-1', study_revision: 4}},
          research_provider: {{provider: 'openai', credential_source: 'verified'}},
        }}),
        workflow: () => ({{
          next_action_code: 'provider_ready_to_generate_plan',
          host_decisions: {{plan_transition: {{
            family: 'plan_transition', next_action_code: 'provider_ready_to_generate_plan',
            scientific_configuration_sha256: 'a'.repeat(64), source_run_id: '',
          }}}},
        }}),
        busy: () => busy,
        sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{
            id: 'study-1', question: 'Natural question',
            data_source: {{path: '/prepared/miiv'}},
          }}}}),
          startAgentRun: async body => {{calls.push(['plan', sessionId, body]); return {{job_id: 'job-' + sessionId}};}},
        }}),
        projectId: () => 'project-1', turnGrants: () => [],
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', sessionId, ...args]),
        watchChildJob: (...args) => calls.push(['child', sessionId, ...args]),
        setBusy: value => {{busy = value;}}, setError: () => {{}},
        appendMessage: value => calls.push(['message', value.text]),
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      (async () => {{
        const first = await actions.continueSystemOwnedPlanProgression();
        const duplicate = await actions.continueSystemOwnedPlanProgression();
        sessionId = 'session-2';
        const nextSession = await actions.continueSystemOwnedPlanProgression();
        process.stdout.write(JSON.stringify({{first, duplicate, nextSession, calls}}));
      }})().catch(error => {{console.error(error); process.exit(1);}});
    """
    payload = json.loads(run_node(node, script, check=True).stdout)

    assert payload["first"] is True
    assert payload["duplicate"] is False
    assert payload["nextSession"] is True
    assert len([row for row in payload["calls"] if row[0] == "plan"]) == 2
    assert not [row for row in payload["calls"] if row[0] == "message"]
    assert [
        (row[1], row[2]["host_action"]["session_id"], row[2]["host_action"]["action_code"])
        for row in payload["calls"]
        if row[0] == "plan"
    ] == [
        ("session-1", "session-1", "auto_generate_plan"),
        ("session-2", "session-2", "auto_generate_plan"),
    ]
    assert not [row for row in payload["calls"] if row[0] == "host-action"]


def test_initial_candidate_plan_waits_for_data_source_confirmation() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      const host = {{
        tr: en => en,
        errorText: error => String(error && error.message || error),
        regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => ({{
          session_id: 'session-pending-source',
          binding: {{study_context_id: 'study-1', study_revision: 4}},
          research_provider: {{provider: 'openai', credential_source: 'verified'}},
        }}),
        workflow: () => ({{next_action_code: 'provider_ready_to_generate_plan'}}),
        busy: () => false,
        sessionIsStale: () => false,
        researchSourceReady: () => false,
        api: () => ({{
          loadStudyContext: async () => {{calls.push(['load']); return {{context: {{}}}};}},
          startAgentRun: async () => {{calls.push(['plan']); return {{job_id: 'job-1'}};}},
        }}),
        projectId: () => 'project-1', turnGrants: () => [],
        render: () => {{}}, recordHostAction: async () => {{}}, watchChildJob: () => {{}},
        setBusy: () => {{}}, setError: () => {{}}, appendMessage: () => {{}},
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      actions.continueSystemOwnedPlanProgression().then(result => {{
        process.stdout.write(JSON.stringify({{result, calls}}));
      }});
    """
    payload = json.loads(
        run_node(node, script, check=True).stdout
    )

    assert payload == {"result": False, "calls": []}


def test_failed_initial_candidate_plan_is_not_replayed_on_project_reopen() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const calls = [];
      const session = {{
        session_id: 'session-1',
        binding: {{study_context_id: 'study-1', study_revision: 4}},
        archived_child_jobs: [{{
          job_id: 'cancelled-plan', kind: 'agent-run', status: 'cancelled',
          created_at_epoch: 10,
        }}],
        research_provider: {{provider: 'openai', credential_source: 'verified'}},
      }};
      let actionCode = 'provider_ready_to_generate_plan';
      const host = {{
        tr: en => en,
        errorText: error => String(error && error.message || error),
        regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => session,
        workflow: () => ({{
          next_action_code: actionCode,
          plan_review_summary: {{
            authorization_questions: [],
            remediation_buckets: {{agent_plan_revision: ['repair']}},
          }},
        }}),
        busy: () => false,
        sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{
            id: 'study-1', question: 'Natural question',
            data_source: {{path: '/prepared/miiv'}},
          }}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'retry-job'}};}},
        }}),
        projectId: () => 'project-1', turnGrants: () => [],
        render: () => {{}},
        recordHostAction: async (...args) => calls.push(['host-action', ...args]),
        watchChildJob: (...args) => calls.push(['child', ...args]),
        setBusy: () => {{}}, setError: () => {{}},
        appendMessage: value => calls.push(['message', value.text]),
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      (async () => {{
        const automatic = [];
        for (const code of [
          'provider_ready_to_generate_plan',
          'plan_execution_upgrade_required',
          'scientific_plan_review_policy_stale',
          'plan_configuration_superseded',
          'plan_scientific_changes_required',
        ]) {{
          actionCode = code;
          automatic.push([code, await actions.continueSystemOwnedPlanProgression()]);
        }}
        actionCode = 'provider_ready_to_generate_plan';
        await actions.confirmWorkflow({{
          code: 'provider_ready_to_generate_plan',
          message: 'internal', grants: ['provider_run'],
        }});
        process.stdout.write(JSON.stringify({{automatic, calls}}));
      }})().catch(error => {{console.error(error); process.exit(1);}});
    """
    payload = json.loads(
        run_node(node, script, check=True).stdout
    )

    assert payload["automatic"] == [
        ["provider_ready_to_generate_plan", False],
        ["plan_execution_upgrade_required", False],
        ["scientific_plan_review_policy_stale", False],
        ["plan_configuration_superseded", False],
        ["plan_scientific_changes_required", False],
    ]
    plan_calls = [row for row in payload["calls"] if row[0] == "plan"]
    assert len(plan_calls) == 1
    assert plan_calls[0][1]["planner_start_mode"] == "fresh"
    assert ["child", "retry-job", "easyicu_full_run_submitted"] in payload["calls"]


def test_passive_session_open_never_starts_or_compiles_a_plan() -> None:
    """Loading saved state is not user authority for a fresh Provider call."""

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    actions_source = _read("js/screens-guided-pi-plan-actions.js")
    script = f"""
      global.window = {{}};
      eval({actions_source!r});
      const calls = [];
      let actionCode = 'provider_ready_to_generate_plan';
      const host = {{
        tr: (en, zh) => zh,
        errorText: error => String(error && error.message || error),
        regeneration: {{}}, nextActions: {{}}, replay: {{}},
        session: () => ({{
          session_id: 'session-passive-open',
          binding: {{study_context_id: 'study-passive-open', study_revision: 3}},
          archived_child_jobs: [],
          research_provider: {{provider: 'openai', credential_source: 'pi_verified'}},
        }}),
        workflow: () => ({{next_action_code: actionCode}}),
        busy: () => false, sessionIsStale: () => false,
        api: () => ({{
          loadStudyContext: async () => ({{context: {{
            id: 'study-passive-open', question: 'Natural question',
            data_source: {{path: '/prepared/source'}},
          }}}}),
          startAgentRun: async body => {{calls.push(['plan', body]); return {{job_id: 'job-1'}};}},
          applyPiCopilotAgentPlanConfiguration: async () => {{calls.push(['compile']); return {{next_action: 'fresh_plan'}};}},
        }}),
        projectId: () => 'project-passive-open', turnGrants: () => [],
        render: () => {{}}, setBusy: () => {{}}, setError: () => {{}},
        appendMessage: () => {{}}, refreshSession: async () => {{}},
        loadWorkflow: async () => {{}}, recordHostAction: async () => {{}},
        watchChildJob: () => {{}},
      }};
      const actions = window.EU_GUIDED_PI_PLAN_ACTIONS.create(host);
      (async () => {{
        const providerOpen = await actions.continueSystemOwnedPlanProgression({{passive: true}});
        actionCode = 'agent_plan_configuration_required';
        const compileOpen = await actions.continueSystemOwnedPlanProgression({{passive: true}});
        process.stdout.write(JSON.stringify({{providerOpen, compileOpen, calls}}));
      }})();
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == {
        "providerOpen": False,
        "compileOpen": False,
        "calls": [],
    }


def test_project_open_and_rebind_mark_plan_progression_as_passive() -> None:
    guided = _read("js/screens-guided-pi.js")

    assert guided.count(
        "PLAN_ACTIONS.continueSystemOwnedPlanProgression({passive: true})"
    ) == 2


def test_local_source_picker_activates_the_sessions_bound_study_context() -> None:
    owner = _read("js/screens-guided-pi.js")
    data_binding_owner = _read("js/screens-guided-pi-data-binding.js")
    starters = _read("js/screens-guided-pi-starters.js")
    authorization = data_binding_owner.split(
        "async function authorizeDataSource(action, options)", 1
    )[1].split("function notifyExtractionHandoff", 1)[0]

    assert "payload.resource && payload.resource.study_context_id" in authorization
    assert "host.session().binding.study_context_id" in authorization
    assert "await store.hydrate({ force: true })" in authorization
    assert "await store.activate(contextId)" in authorization
    assert authorization.index("await store.hydrate({ force: true })") < authorization.index(
        "await store.activate(contextId)"
    )
    assert authorization.index("await store.activate(contextId)") < authorization.index(
        "guidedPi.optional('preview')"
    )
    assert "emptyResearchHtml" in owner
    # A starter only fills the composer: its wording keeps analysis behind review.
    assert "审阅通过前不运行分析" in starters
    assert "Selecting a card never sends or grants data access" in starters


def test_data_binding_owner_executes_local_picker_and_preserves_its_host_contract() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-data-binding.js")
    script = f"""
      global.window = {{
        EU_STUDY_CONTEXT: {{
          hydrate: async () => calls.push('hydrate'),
          active: () => null,
          activate: async id => calls.push('activate:' + id),
        }},
        EU_GUIDED_PI_PREVIEW: {{open: resource => calls.push('open:' + resource.kind)}},
      }};
      global.requestAnimationFrame = callback => callback();
      eval({owner!r});
      const calls = [];
      let session = {{session_id: 'session-1', binding: {{study_context_id: 'context-1'}}}};
      let error = '';
      let receipts = [];
      const api = {{
        authorizePiCopilotDataSource: async (_sessionId, request) => {{
          calls.push('authorize:' + request.action + ':' + request.database);
          return {{
            session: {{...session, data_source_authorization: {{status: 'selection_in_progress'}}}},
            resource: {{kind: 'native_workspace', study_context_id: 'context-1'}},
          }};
        }},
      }};
      const binding = window.EU_GUIDED_PI_DATA_BINDING.create({{
        api: () => api,
        render: () => calls.push('render'),
        projectId: () => 'project-1',
        loadWorkflow: async () => calls.push('workflow'),
        dataConsent: {{selectionInProgress: () => false}},
        errorText: value => 'mapped:' + String(value && value.message || value),
        rememberSession: id => calls.push('remember:' + id),
        continueAfterDataSourceConfirmation: async () => true,
        root: () => null,
        busy: () => false,
        session: () => session,
        setSession: value => {{ session = value; }},
        setError: value => {{ error = value; }},
        workflowReceipts: () => receipts,
        setWorkflowReceipts: value => {{ receipts = value; }},
      }});
      await binding.authorizeDataSource('begin_full_data_selection', {{database: 'miiv'}});
      binding.notifyExtractionHandoff({{id: 'receipt-1', database: 'miiv'}});
      api.authorizePiCopilotDataSource = async () => {{ throw new Error('picker failed'); }};
      await binding.authorizeDataSource('begin_local_selection', {{database: 'miiv'}});
      console.log(JSON.stringify({{calls, error, receipts, status: session.data_source_authorization.status}}));
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert "authorize:begin_full_data_selection:miiv" in payload["calls"]
    assert "remember:session-1" in payload["calls"]
    assert "hydrate" in payload["calls"]
    assert "activate:context-1" in payload["calls"]
    assert "open:native_workspace" in payload["calls"]
    assert payload["status"] == "selection_in_progress"
    assert payload["error"] == "mapped:picker failed"
    assert payload["receipts"][0]["id"] == "receipt-1"


def test_new_conversation_binds_only_a_source_before_model_guided_setup() -> None:
    extraction = _read("js/screens-extraction.js")
    embedded = _read("js/screens-extraction-embedded.js")
    preview = _read("js/screens-guided-pi-preview.js")
    shell = _read("js/screens-guided-pi.js")
    data_binding_owner = _read("js/screens-guided-pi-data-binding.js")
    guided = _read("js/screens-guided.js")

    source_binding = embedded.split("function projectSourceBinding(root)", 1)[1].split(
        "function paint()", 1
    )[0]
    source_persist = extraction.split("function bindSourceToCopilot()", 1)[1].split(
        "function syncExtractionToCopilot()", 1
    )[0]

    assert "entry_mode" in preview and "source_binding" in preview
    assert "entry_mode === 'source_binding'" in embedded
    assert "beginSourceBinding" in extraction
    assert "No research settings have been chosen yet" in source_binding
    assert "Confirm data source and continue" in source_binding
    assert "research question" in source_binding
    assert "Current extraction setup" not in source_binding
    assert "Start extraction" not in source_binding
    assert "Save setup to Copilot" not in source_binding
    assert "data_source: snapshot.data_source" in source_persist
    assert "cohort" not in source_persist
    assert "modules" not in source_persist
    assert "export_format" not in source_persist
    assert "store.refreshActiveFromServer()" in source_persist
    assert source_persist.index("store.refreshActiveFromServer()") < source_persist.index(
        "store.update("
    )
    assert "confirmDataSourceBinding" in shell
    assert "action: 'confirm_selected_source'" in data_binding_owner
    assert "MODULES.optional('preview')" in shell
    assert "easyicu:guided-projects-refresh" in data_binding_owner
    assert "easyicu:guided-projects-refresh" in guided
    assert "loadGuidedDrafts(true)" in guided


def test_source_binding_shell_refresh_preserves_the_validated_folder() -> None:
    embedded = _read("js/screens-extraction-embedded.js")
    extraction = _read("js/screens-extraction.js")

    mount = embedded.split("mount(nextHost, nextOptions)", 1)[1].split(
        "unmount(nextHost)", 1
    )[0]
    use_data = extraction.split(
        "const useDataBtn = root.querySelector('[data-ex-usedata]')", 1
    )[1].split("const startConvBtn", 1)[0]

    assert "sourceBindingCoordinate" in embedded
    assert "coordinate !== sourceBindingCoordinate" in mount
    assert mount.index("coordinate !== sourceBindingCoordinate") < mount.index(
        "owner.beginSourceBinding()"
    )
    assert "Promise.resolve(registered).then" in use_data
    assert use_data.index("rememberExportPath(exPath)") < use_data.index(
        "exReal = 'ready'"
    )


def test_extraction_result_refreshes_study_context_before_cas_handoff() -> None:
    embedded = _read("js/screens-extraction-embedded.js")
    study_context = _read("js/study-context.js")
    sync = embedded.split("function syncToCopilot(event)", 1)[1].split(
        "function refreshJob(event)", 1
    )[0]

    assert "function refreshActiveFromServer()" in study_context
    assert "api.loadStudyContext(contextId)" in study_context
    assert "text(saved.id) !== contextId" in study_context
    assert "setDirty(contextId, false)" in study_context
    assert "refreshActiveFromServer," in study_context
    assert "store.refreshActiveFromServer()" in sync
    assert sync.index("store.refreshActiveFromServer()") < sync.index(
        "owner.syncToCopilot()"
    )


def test_new_session_selection_cannot_be_overwritten_by_a_stale_restore() -> None:
    owner = _read("js/screens-guided-pi.js")
    navigation = _read("js/screens-guided-pi-session-navigation.js")
    events = _read("js/screens-guided-pi-events.js")
    create = navigation.split("async function createSession()", 1)[1].split(
        "async function openSession", 1
    )[0]
    open_session = owner.split("async function openSession", 1)[1].split(
        "function assistantRow", 1
    )[0]
    restore = navigation.split("async function loadProjectSessions(", 1)[1].split(
        "async function loadWorkflow", 1
    )[0]

    assert "const selectionRevision = ++state.sessionSelectionRevision" in create
    assert "selectionRevision !== state.sessionSelectionRevision" in create
    assert "expectedSelectionRevision !== state.sessionSelectionRevision" in open_session
    assert "const selectionRevision = state.sessionSelectionRevision" in restore
    assert "await openSession(preferred, selectionRevision, refreshWorkflow)" in restore
    assert "state.sessionSelectionRevision += 1" in events
    refresh = owner.split("async function refreshSession", 1)[1].split(
        "function adoptPersistedEntryIds", 1
    )[0]
    assert "state.sessions = [state.session].concat(" in refresh


def test_digest_pinned_preview_restores_only_after_session_loading() -> None:
    owner = _read("js/screens-guided-pi.js")

    assert (
        "if (!restoring && state.session && preview && preview.restoreFromLocation)"
        in owner
    )
    assert "preview.restoreFromLocation(projectId(), previewWorkflowContext());" in owner
    assert "preview.close({ preserveLocation: preservePreviewLocation });" in owner
    assert "preview.clearProject({ preserveLocation: preservePreviewLocation });" in owner
    preview = _read("js/screens-guided-pi-preview.js")
    assert "if (!preserveLocation && typeof syncLocation === 'function')" in preview
    assert "function clearProject(options) { close(options);" in preview


def test_extraction_handoff_preserves_the_registered_source_identity() -> None:
    owner = _read("js/screens-extraction.js")
    snapshot = owner.split("window.EU_EXTRACTION_CONTEXT =", 1)[1].split(
        "/* Minimal closure adapter", 1
    )[0]

    assert "const sourcePath = resultPath || (exReal === 'ready' ? exPath : '') || '';" in snapshot
    assert "const matchingActive = active && active.path === sourcePath ? active : null;" in snapshot
    assert "source_id: String(matchingActive && matchingActive.id || '')" in snapshot
    assert "const sourceLabel = (matchingActive && matchingActive.label)" in snapshot


def test_conversational_data_workbench_assets_are_route_owned() -> None:
    index = _read("index.html")
    preview = _read("js/screens-guided-pi-data-preview.js")
    resources = _read("js/screens-guided-pi-resources.js")
    css = _read("css/guided-pi-data-preview.css")

    assert index.index("css/guided-pi-data-preview.css") < index.index(
        "js/screens-viz-embedded.js"
    )
    assert index.index("js/screens-viz-context.js") < index.index("js/screens-viz.js")
    assert index.index("js/screens-viz.js") < index.index("js/screens-viz-embedded.js")
    assert index.index("js/screens-viz-embedded.js") < index.index(
        "js/screens-guided-pi-data-preview.js"
    )
    assert index.index("js/screens-guided-pi-data-preview.js") < index.index(
        "js/screens-guided-pi-preview.js"
    )
    assert index.index("js/screens-guided-pi-resources.js") < index.index(
        "js/screens-guided-pi.js"
    )
    assert "guidedPi.declare('dataPreview'" in preview
    assert "window.EU_VIZ_EMBEDDED_WORKBENCH" in _read("js/screens-viz-embedded.js")
    assert "data_workbench_snapshot" in resources
    assert ".gpi-viz-embed" in css
    for path in sorted((STATIC / "css").glob("*.css")):
        if path.name != "guided-pi-data-preview.css":
            assert ".gpi-viz-embed" not in path.read_text(encoding="utf-8")
    for marker in (".patient-", ".cohort-", ".crossdb-", ".extract-"):
        assert marker not in css


def test_user_facing_copilot_copy_hides_the_pi_runtime_brand() -> None:
    label_owner = STATIC / "js" / "product-labels.js"
    scripts = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((STATIC / "js").glob("*.js"))
        if path != label_owner
    )
    product_copy = re.sub(r"/\*.*?\*/", "", scripts, flags=re.S)

    assert not re.search(r"\bPi\b|PI AGENTSESSION|PI COPILOT", product_copy)
    assert "'Pi Copilot'" in label_owner.read_text(encoding="utf-8")
    assert "EasyICU Copilot" in product_copy
    assert "EasyICU 研究助手" in product_copy


def test_data_source_copy_uses_easyicu_availability_and_hides_registry_labels() -> None:
    prompt_owner = (NODE_APP / "src" / "main.mjs").read_text(encoding="utf-8")
    activity_owner = _read("js/screens-guided-pi-activity.js")

    assert "recommended_source is a recommendation only" in prompt_owner
    assert "an already available EasyICU data export" in prompt_owner
    assert "aggregate.stays and module_count" in prompt_owner
    assert "choose and register another local data directory" in prompt_owner
    assert "Never describe the already available export as a file the user still needs to locate or download" in prompt_owner
    assert "Use each returned display_label exactly" in prompt_owner
    assert "present every returned row as its own clickable choice" in prompt_owner
    assert "sole exception to the ordinary 2-to-4 next-step choice limit" in prompt_owner
    assert "When reference_release is null" in prompt_owner
    assert "MIMIC-IV v3.1" in prompt_owner
    assert "MIMIC-III v1.4" in prompt_owner
    assert "never expose registry terminology or internal run labels" in prompt_owner
    assert "Offer the official demo choice only" in prompt_owner
    assert "Official-demo listing fast path" in prompt_owner
    assert "exactly once without a database filter" in prompt_owner
    assert "never offer a local or full-database workflow" in prompt_owner
    assert "call easyicu_prepare_demo_source directly" in prompt_owner
    assert "never pass an official demo catalog id to bind_source_id" in prompt_owner
    assert "then ask one source-mode question" not in prompt_owner
    assert "Confirmed conversation source rule:" in prompt_owner
    assert "Prepared registered-export reuse rule:" in prompt_owner
    assert "A database name repeated inside the research question is not a source-change request" in prompt_owner
    assert "List supported and registered data sources" not in prompt_owner
    assert "Check EasyICU data availability" in prompt_owner
    assert "检查 EasyICU 数据源目录" in activity_owner
    assert "检查 EasyICU 可用数据" not in activity_owner
    assert "已检查 EasyICU 数据源目录" in activity_owner
    assert "已确认 EasyICU 可用数据" not in activity_owner
    assert "列出已登记数据源" not in activity_owner
    assert "已列出已登记数据源" not in activity_owner


def test_model_guidance_keeps_locked_clinical_implementation_off_the_user() -> None:
    prompt_owner = (NODE_APP / "src" / "main.mjs").read_text(encoding="utf-8")
    phenotype_rule = prompt_owner.split("Clinical phenotype rule:", 1)[1].split(
        '",', 1
    )[0]

    assert "one owner-locked canonical clinical definition" in phenotype_rule
    assert "do not ask the user to choose its internal windows" in phenotype_rule
    assert "genuinely unresolved, clinically non-equivalent variant" in phenotype_rule
    assert "hide internal identifiers" in phenotype_rule
    assert "User decision burden rule:" in prompt_owner
    assert "EasyICU owns implementation details" in prompt_owner
    assert "Question phrasing rule:" in prompt_owner
    assert "Ordinary outcome semantics rule:" in prompt_owner
    assert "Semantic consistency rule:" in prompt_owner
    assert "ICU mortality means death during that ICU stay" in prompt_owner
    assert "arbitrary 24-hour, 48-hour, or 72-hour mortality variants" in prompt_owner
    assert "Next-step choice quality rule:" in prompt_owner
    assert "instead of adding a duplicate recommendation option" in prompt_owner
    assert "without Markdown markers" in prompt_owner
    assert "Simple-decision fast path:" in prompt_owner
    assert "A repeated selection of the already-bound source is not a new setup decision" in prompt_owner
    assert "return to the same formal-plan generation confirmation" in prompt_owner
    assert "do not produce a candidate brief or individual setup question" in prompt_owner
    assert "Final-slot convergence rule:" in prompt_owner
    assert "Do not call easyicu_start_extraction while workflow" in prompt_owner
    assert "must not be expanded into an execution-readiness search" in prompt_owner
    assert "Save an explicit human decision first" in prompt_owner
    assert "is not by itself authorization to start catalog resolution" in prompt_owner
    assert "never open with a list of internal missing fields" in prompt_owner
    assert "Persistence wording rule:" in prompt_owner
    assert "unless a successful EasyICU mutation receipt occurred" in prompt_owner
    assert "say only that the user selected or stated the value" in prompt_owner
    assert "Plan-intent rule:" in prompt_owner
    assert "do not generate a Research Brief, shadow plan" in prompt_owner
    assert "the host will show exactly two user actions" in prompt_owner
    assert "propose the unresolved scientific design" in prompt_owner
    assert "Plan-display authority rule:" in prompt_owner
    assert "The digest-bound agent_plan.json" in prompt_owner
    assert "is a candidate until exact prepared-package binding is present" in prompt_owner
    assert "Never claim literature support when no literature receipt exists" in prompt_owner
    assert "Save it only after the user directly confirms that outcome" in prompt_owner
    assert "Analysis-unit approval rule:" in prompt_owner
    assert "belong together in the formal plan review" in prompt_owner


def test_activation_initializes_first_use_projects_and_surfaces_failures() -> None:
    owner = _read("js/screens-guided-pi.js")
    navigation = _read("js/screens-guided-pi-session-navigation.js")
    project_owner = _read("js/screens-guided-pi-project.js")
    panel = owner.split("function activatePanel()", 1)[1].split(
        "function projectRequiredPanel()", 1
    )[0]
    create = navigation.split("async function createSession()", 1)[1].split(
        "async function openSession", 1
    )[0]
    load_status = owner.split("async function loadStatus()", 1)[1].split(
        "function stopCodexPoll", 1
    )[0]

    assert 'class="gpi-error" role="alert"' in panel
    assert (
        "state.projectInitialization && state.projectInitialization.required" in create
    )
    assert "confirm_initialization: true" in create
    assert create.index("confirm_initialization: true") < create.index(
        "createPiCopilotSession"
    )
    assert (
        "if (expectedProjectId !== projectId() || selectionRevision !== state.sessionSelectionRevision) return;"
        in create
    )
    assert "try { await prepareProject(); }" in load_status
    assert "catch (error) { state.error = errorText(error); }" in load_status
    assert "pi_project_study_context_missing" in project_owner
    assert "MODULES.require('errorText')" in owner
    error_text_owner = _read("js/screens-guided-pi-error-text.js")
    assert "当前项目保存的研究配置已不存在" in error_text_owner
    assert "关联的研究配置已经失效" in panel
    assert "EasyICU 不会静默创建或绑定另一份配置" in panel
    assert "data-project-new" in panel
    assert "data-newstudy" not in panel
    assert "data-refreshdrafts" in panel
    assert "state.projectIssue === 'pi_project_study_context_missing'" in panel
    assert "state.projectIssue = error.code" in project_owner
    assert "confirm_initialization: false" in project_owner
    assert "confirm_initialization: false" not in owner
    assert "const workflowReady = loadWorkflow().then(render)" in project_owner
    assert "await loadProjectSessions(false)" in project_owner
    assert "await workflowReady" in project_owner
    assert "if (refreshWorkflow !== false || !state.workflow) await loadWorkflow()" in owner
    assert "await PLAN_ACTIONS.continueSystemOwnedPlanProgression()" in owner
    assert "state.projectPrepareId === expectedProjectId" in owner
    assert "state.projectPreparePromise = Promise.resolve(pending)" in owner
    render = owner.split("function render(preserveScroll)", 1)[1].split(
        "async function loadStatus()", 1
    )[0]
    panel_selection = render.split("const markup = wizard || ((restoring", 1)[1]
    assert panel_selection.index(
        "state.projectIssue === 'pi_project_study_context_missing'"
    ) < (panel_selection.index("CONNECT.pageRequired() ? setupPanel()"))


def test_get_requests_preserve_typed_backend_error_codes() -> None:
    api_owner = _read("js/api.js")
    get_json = api_owner.split("async function getJSON(path)", 1)[1].split(
        "async function postJSON(path, body)", 1
    )[0]

    assert "payload && payload.detail" in get_json
    assert "throw apiError(path, res, d)" in get_json


def test_transient_codex_catalog_failure_preserves_last_verified_models() -> None:
    pi_owner = _read("js/screens-guided-pi-provider-control.js")
    load_models = pi_owner.split("async function loadCodexModels", 1)[1].split(
        "async function loadCodexResearchStatus", 1
    )[0]
    error_branch = load_models.split("} catch (error) {", 1)[1]

    assert "state.codexModels = []" not in error_branch
    assert "if (renderAfter) state.error = errorText(error)" in error_branch
    assert "state.codexLogin = null; state.codexModels = []" in pi_owner


def test_guided_project_refresh_continuity_has_a_small_dedicated_owner() -> None:
    index = _read("index.html")
    continuity = _read("js/screens-guided-project-continuity.js")
    guided = _read("js/screens-guided.js")

    assert index.index("js/screens-guided-project-continuity.js") < index.index(
        "js/screens-guided.js"
    )
    assert "easyicu_guided_active_project:v1" in continuity
    assert "window.EU_GUIDED_PROJECT_CONTINUITY" in continuity
    assert "project_dir" not in continuity
    assert "localStorage.setItem(STORAGE_KEY, id)" in continuity
    assert "EU_GUIDED_PROJECT_CONTINUITY.remember" in guided
    assert "continuity?.remembered()" in guided and "await restoreGuidedProject(projectId)" in guided
    assert "result.session.draft_id !== id" in guided
    assert "[403, 404].includes(failure?.status)" in guided


@pytest.mark.parametrize("case", [
    "ordinary_restore", "foreign_url_shows_project_list", "refused_local_remembered",
    "refused_hosted_remembered", "refused_hosted_landing", "refused_url_notice",
    "hosted_remembered_workspace_refused", "hosted_open_failure_preserves_selection",
    "off_page_project_uses_workspace_authorization", "transient_open_keeps_pointer", "unregistered_url_opens_picker",
    "hosted_first_open_refusal_leaves_project_unbound", "hosted_first_open_retry_leaves_project_unbound",
    "hosted_rerender_waits_for_remembered_open",
])
def test_guided_project_browser_restore_stays_in_confirmed_workspace(case: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the project continuity contract")
    result = run_node(node, r"""
      const assert = require('node:assert/strict');
      const fs = require('node:fs');
      const vm = require('node:vm');
      const key = 'easyicu_guided_active_project:v1';
      const railKey = 'easyicu.guided.projectRailCollapsed.v1';
      const noop = () => {};
      const owner = { init: noop, restoreSlot: noop, handleClick: noop };
      async function startup(query, pointer, checked, opened, hosted = false, refresh = false, options = {}) {
        const drafts = [{ id: 'foreign' }, { id: 'inside', project_dir: '/synthetic/workspace/nested/project' }];
        if (options.firstProject) drafts.length = 0;
        if (options.offPage) drafts.pop();
        if (hosted && (query || options.newer)) drafts[1].updated_at = '2026-11-30';
        const storage = new Map(pointer ? [[key, pointer]] : []);
        if (options.collapsed) storage.set(railKey, '1');
        const requests = [], binds = [], failures = [];
        const listeners = new Map();
        let picker, markup, notice, select;
        let collapsed = !!options.collapsed;
        const main = { classList: { contains: () => collapsed, remove: () => { collapsed = false; } } };
        const rail = {
          querySelector: selector => selector === '.gd-project-picker' ? picker : null,
          get innerHTML() { return markup; },
          set innerHTML(html) {
            markup = html;
            const match = html.match(/<details[^>]*data-project-id="([^"]*)"([^>]*)>/);
            picker = { open: /\bopen\b/.test(match[2]), dataset: { projectId: match[1] } };
          },
        };
        const controls = { insertAdjacentHTML: (_, html) => { notice = { html, remove: () => { notice = null; } }; } };
        let finish, releaseFailedOpen;
        const ready = new Promise(resolve => { finish = resolve; });
        const pendingOpen = new Promise(resolve => { releaseFailedOpen = resolve; });
        const location = { href: 'https://example.invalid/?ui=idea' + query + '#guided' };
        const context = vm.createContext({
          URL, location, t: (en, zh) => options.zh ? zh : en, icon: noop,
          history: { replaceState: (_, __, url) => { location.href = new URL(url, location.href).href; } },
          localStorage: { getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k) },
          EU_HTML: { esc: String }, EU_GUIDED_CONTRACTS: { fmtRunTime: () => '' }, EU_GUIDED_IDEA: owner, EU_GUIDED_REVIEW: owner,
          EU_GUIDED_EXTRACT: owner, EU_GUIDED_PIPELINE: owner,
          EU_GUIDED_STARTUP: { finish, isActive: () => true, fail: code => failures.push(code) },
          EU_AGENT_STUDY_CONTEXT: { createRunChannel: () => ({}) },
          document: {
            readyState: 'loading',
            addEventListener: (key, fn) => listeners.set(key, fn),
            getElementById: id => ({ gdSessions: rail, gdRestoreRefused: notice })[id] || null,
            querySelector: selector => ({ '.gd-main': main, '#gdSessions .gd-project-picker': picker, '#gdResearchProjectRail .gd-rail-top': controls })[selector] || null,
            querySelectorAll: () => [],
          },
          setTimeout: noop, EU_CAPABILITIES: { deployment: { hosted } },
          fetch: async (path, init) => {
            if (path === '/api/guided/drafts/list') return { ok: true, json: async () => ({ drafts }) };
            if (path === '/api/guided/drafts' && options.firstProject) return {
              ok: true, json: async () => ({ ok: true, draft: { id: 'foreign', project_dir: '/synthetic/workspace/first' } }),
            };
            assert.equal(path, '/api/guided/project/open');
            const body = JSON.parse(init.body);
            requests.push(body);
            if (options.networkError) throw new TypeError('Network unavailable');
            if (options.openStatus && body.draft_id !== 'inside') {
              if (options.chooseDuringOpen || options.rerenderDuringOpen) await pendingOpen;
              return { ok: false, status: options.openStatus, json: async () => ({ detail: 'Unavailable project' }) };
            }
            const session = { draft_id: 'inside', project_dir: '/synthetic/workspace/nested/project' };
            return { ok: true, json: async () => body.draft_id === 'inside' || options.differentDraft && body.automatic_restore
              ? { ok: true, session } : { ok: false, blocked: true, error: 'guided_project_restore_unavailable' } };
          },
        });
        context.window = context;
        vm.runInContext(fs.readFileSync(process.argv[1] + '/api.js', 'utf8'), context);
        const load = name => vm.runInContext(fs.readFileSync(process.argv[1] + '/screens-guided' + name + '.js', 'utf8'), context);
        for (const name of ['-pi-modules', '-pi-project', '-project-continuity', '-pi-hosted', '-projects', '']) load(name);
        const modules = context.EasyICU.guidedPi, project = modules.require('project');
        modules.declare('shell', { mount: noop, isActive: () => true, bindProject: ({ id }) => {
          binds.push(id);
          project.syncLocation(id, project.requestedSessionId(id));
        } });
        const renderGuided = () => context.SCREENS.guided.afterRender({ querySelector: selector => ({
          addEventListener: (event, fn) => { if (selector === '.gd-shell' && event === 'click') select = fn; },
        }) });
        renderGuided();
        assert.deepEqual(binds, []);
        const chooseInside = () => {
          const row = { dataset: { localdraft: '1' } };
          select({ target: { closest: selector => selector === '[data-localdraft]' ? row : null } });
        };
        if (options.rerenderDuringOpen) {
          await new Promise(resolve => setImmediate(resolve));
          renderGuided();
          await new Promise(resolve => setImmediate(resolve));
          assert.deepEqual(requests.map(body => body.draft_id), ['foreign']);
          releaseFailedOpen();
        }
        if (options.chooseDuringOpen) {
          await new Promise(resolve => setImmediate(resolve));
          assert.deepEqual(requests.map(body => body.draft_id), ['foreign']);
          chooseInside();
          releaseFailedOpen();
          await ready;
          assert.deepEqual(requests.map(body => body.draft_id), ['foreign', 'inside']);
          assert.deepEqual([...new Set(binds)], ['inside']);
          assert.equal(notice, undefined);
          assert.equal(storage.get(railKey), '1');
          return;
        }
        await ready;
        if (refresh) {
          listeners.get('easyicu:guided-projects-refresh')();
          await new Promise(resolve => setImmediate(resolve));
        }
        const params = new URL(location.href).searchParams;
        assert.equal(params.get('pi_project'), opened || null);
        assert.equal(params.get('pi_session'), query === '&pi_project=inside&pi_session=last' ? 'last' : null);
        assert.deepEqual(requests.map(body => body.draft_id), checked);
        assert.ok(requests.every(body => body.automatic_restore === true && !('project_dir' in body)));
        assert.deepEqual([...new Set(binds)], opened ? [opened] : []);
        assert.deepEqual(failures, options.transient ? ['guided_startup_request_failed'] : []);
        if (options.collapsed) assert.equal(storage.get(railKey), '0');
        const remembered = [...storage].filter(([name]) => name !== railKey);
        assert.deepEqual(remembered, opened ? [[key, opened]] : pointer && (pointer === 'inside' || options.transient) ? [[key, pointer]] : []);
        if (process.argv[2] === 'foreign_url_shows_project_list' || options.collapsed) {
          assert.match(rail.innerHTML, /data-project-id="inside"/);
          assert.equal(picker.open, true);
          assert.equal(collapsed, false);
        }
        if (options.notice) {
          assert.match(notice?.html || '', options.zh ? /无法在已确认的工作区中恢复此项目/ : /could not be restored from the confirmed workspace/);
          chooseInside();
          assert.equal(notice, null);
          await new Promise(resolve => setImmediate(resolve));
          assert.equal(requests.at(-1).automatic_restore, undefined);
          assert.equal(binds.at(-1), 'inside');
        }
      }
      (async () => {
        if (process.argv[2] === 'foreign_url_shows_project_list') {
          await startup('&pi_project=foreign&pi_session=last', 'inside', ['foreign'], null, false, true);
          await startup('&pi_project=foreign&pi_session=last', null, ['foreign'], null, true);
          await startup('&pi_project=foreign%2Fpath', 'inside', [], null);
          return;
        }
        switch (process.argv[2]) {
          case 'refused_local_remembered':
            return startup('', 'foreign', ['foreign'], null, false, true, { collapsed: true, notice: true, zh: true });
          case 'refused_hosted_remembered':
            return startup('', 'foreign', ['foreign'], null, true, true, { collapsed: true, newer: true, notice: true });
          case 'hosted_remembered_workspace_refused':
            for (const zh of [false, true]) await startup('', 'foreign', ['foreign'], null, true, true,
              { collapsed: true, newer: true, notice: true, openStatus: 403, zh });
            return;
          case 'hosted_open_failure_preserves_selection':
            return startup('', 'foreign', [], null, true, false,
              { collapsed: true, newer: true, openStatus: 500, chooseDuringOpen: true });
          case 'hosted_first_open_refusal_leaves_project_unbound':
            return startup('', null, ['foreign'], null, true, false, { firstProject: true, openStatus: 403 });
          case 'hosted_first_open_retry_leaves_project_unbound':
            return startup('', null, ['foreign'], null, true, false, { firstProject: true, openStatus: 503, transient: true });
          case 'hosted_rerender_waits_for_remembered_open':
            return startup('', 'foreign', ['foreign'], null, true, false,
              { newer: true, openStatus: 503, transient: true, rerenderDuringOpen: true });
          case 'refused_hosted_landing':
            return startup('', null, ['foreign'], null, true, true, { collapsed: true, notice: true });
          case 'refused_url_notice':
            for (const zh of [false, true]) await startup('&pi_project=foreign&pi_session=last', 'inside', ['foreign'], null, false, true, { notice: true, differentDraft: true, zh });
            return;
          case 'off_page_project_uses_workspace_authorization':
            return startup('', 'inside', ['inside'], 'inside', false, false, { offPage: true });
          case 'transient_open_keeps_pointer':
            for (const failure of [{ openStatus: 503 }, { networkError: true }])
              await startup('', 'foreign', ['foreign'], null, true, false, { ...failure, transient: true, newer: true });
            return;
          case 'unregistered_url_opens_picker':
            for (const zh of [false, true]) await startup('&pi_project=unregistered&pi_session=last', null, ['unregistered'], null, false, true, { openStatus: 404, notice: true, zh });
            return;
        }
        await startup('&pi_project=foreign&pi_session=last', 'foreign', ['foreign'], null);
        await startup('&pi_project=inside&pi_session=last', null, ['inside'], 'inside');
        await startup('&pi_project=', 'inside', ['inside'], 'inside');
        await startup('&pi_project=inside&pi_project=foreign', null, [], null);
        await startup('', 'foreign', ['foreign'], null);
        await startup('', null, ['foreign'], null, true);
      })().then(() => console.log('startup cases completed')).catch(error => { console.error(error); process.exitCode = 1; });
    """, str(STATIC / "js"), case, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "startup cases completed"


def test_pi_owner_mounts_without_moving_scientific_workflow_logic() -> None:
    guided = _read("js/screens-guided.js")
    projects_owner = _read("js/screens-guided-projects.js")
    pi_owner = _read("js/screens-guided-pi.js")
    aside_owner = _read("js/screens-guided-pi-aside.js")
    childjob_owner = _read("js/screens-guided-pi-childjob.js")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    activity_owner = _read("js/screens-guided-pi-activity.js")
    provider_owner = _read("js/screens-guided-pi-provider.js")
    provider_control = _read("js/screens-guided-pi-provider-control.js")
    events_owner = _read("js/screens-guided-pi-events.js")
    header_owner = _read("js/screens-guided-pi-header.js")
    resource_owner = _read("js/screens-guided-pi-resources.js")
    api = _read("js/api.js")
    assert 'id="gdPiShell"' in guided
    assert 'id="gdLegacyShell"' in guided
    assert "piOwner.mount" in guided
    assert "guidedPi.declare('shell', {" in pi_owner
    for public_method in (
        "mount",
        "unmount",
        "setShell",
        "bindProject",
        "isActive",
        "rebind",
        "notifyExtractionHandoff",
        "confirmDataSourceBinding",
    ):
        assert public_method in pi_owner
    assert "new EventSource('/api/jobs/'" in pi_owner
    assert "syncProjectWorkflowAside" in pi_owner
    assert "completed_required_stages" in pi_owner
    assert "operator_plan_approval_required" in aside_owner
    assert "plan_execution_upgrade_required" in aside_owner
    confirmation_owner = _read("js/screens-guided-pi-confirmation.js")
    assert (
        "I approve this exact evidence-bound plan without changing the study configuration"
        in confirmation_owner
    )
    assert "本轮不新增可选的科学设定" in confirmation_owner
    assert "preserve every open scientific finding as a limitation" in confirmation_owner
    assert "reviewResources" in confirmation_owner
    assert "快速审阅" in confirmation_owner
    assert "研究计划" in confirmation_owner
    assert "文献依据" in confirmation_owner
    confirmation_data_owner = _read("js/screens-guided-pi-confirmation-data.js")
    assert "已复用现有数据源，计划变量可用" in confirmation_data_owner
    assert "批准后才会生成最终分析队列、完成预处理并运行分析" in confirmation_owner
    assert "先预览分析数据" in confirmation_owner
    assert "批准并开始分析" in confirmation_owner
    assert "失败关闭运行的只读产物" in confirmation_owner
    assert "预览上一版候选计划" in confirmation_owner
    assert "查看上一版文献快照" in confirmation_owner
    assert "预览未验证结果表" in confirmation_owner
    assert "预览未验证图件" in confirmation_owner
    assert "预览证据绑定文章" in confirmation_owner
    assert "manuscript_provenance.json" in confirmation_owner
    run_outcome_owner = _read("js/screens-guided-pi-run-outcome.js")
    assert "manuscript_scaffold.pdf" in run_outcome_owner
    assert "查看 LaTeX 论文" in run_outcome_owner
    assert "失败尝试保留在运行记录中" in confirmation_owner
    assert "gpi-confirmation-resources" in confirmation_owner
    assert "数据准备检查" in confirmation_owner
    assert "重新生成新计划" in confirmation_owner
    plan_actions_owner = _read("js/screens-guided-pi-plan-actions.js")
    assert "submitAgentRunReview" in plan_actions_owner
    assert "easyicu_review_submitted" in plan_actions_owner
    assert "submitAgentRunReview" in api
    assert "'/api/jobs/agent-run-review'" in api
    assert "stage.status === 'review_required'" in aside_owner
    assert "data-gpi-project-workflow-aside" in aside_owner
    error_text_owner = _read("js/screens-guided-pi-error-text.js")
    assert "MODULES.require('errorText')" in pi_owner
    assert "pi_model_provider_unavailable" in error_text_owner
    assert "pi_shell_token_budget_exhausted" in error_text_owner
    assert "Research Agent 规划任务已提交" in childjob_owner
    assert "EasyICU 完整科研分析已提交" not in pi_owner
    assert "同一研究项目中新建后续对话" in error_text_owner
    assert "external_llm_opt_in: true" in plan_actions_owner
    assert pi_owner.count("project_id: projectId()") >= 4
    assert "loadPiCopilotSessions(100, expectedProjectId)" in pi_owner
    assert "easyicu_pi_copilot_session:' + encodeURIComponent(projectId())" in pi_owner
    assert "project_dir" not in pi_owner
    assert "guidedPi.optional('shell')" in guided
    assert "if (usePiSession) return bindProjectToPi(result, row);" in guided
    assert "restoreGuidedProjectThread(result, row, kind);" in guided
    assert (
        "if (piProjectShellActive()) bindProjectToPi(result, selectedGuidedDraft);"
        in guided
    )
    assert "Conversation memory" not in guided
    assert "对话记忆" not in guided
    assert "Study setup, runs, evidence, and conversation history stay here." not in projects_owner
    assert "function renderShellRail(ctx)" in projects_owner
    assert 'class="gd-rail"' in projects_owner
    assert 'class="gd-rail"' not in guided
    assert "guidedProjectRenderer('renderShellRail')" in guided
    assert "data-gpi-provider-form" in provider_owner
    assert '<form class="gpi-provider-section"' not in pi_owner
    assert "guidedPi.declare('provider'" in provider_owner
    assert "CLIProxyAPI / Local proxy" in provider_owner
    assert "provider: 'easyicu-local', base_url: 'http://127.0.0.1:8317/v1'" in provider_owner
    # Models are never preset: the service lists them after connecting.
    assert "gpt-5.6-luna" not in provider_owner
    assert "gpt5.6 luna" not in provider_owner
    assert "anthropic-messages" in provider_owner
    assert "google-generative-ai" in provider_owner
    assert "data-ag-" not in provider_owner
    assert "static_preview_no_backend" in pi_owner
    assert "http://127.0.0.1:8765/#guided" in _read("js/screens-guided-pi-error-text.js")
    assert "data-gpi-provider-rediscover" in provider_owner
    assert "discoverPiCopilotProviderModels" in provider_control
    assert 'type="password"' in provider_owner
    assert 'name="enable_ai"' not in provider_owner
    assert set(re.findall(r'type="checkbox" name="([^"]+)"', provider_owner)) == {"remember_key"}
    assert "验证并保存" in provider_owner
    assert "保存后，对话内容和你选择的文件可能发送至该服务" in provider_owner
    assert "savePiCopilotProviderConfig" in provider_control
    assert "savePiCopilotProviderConfig" not in pi_owner
    assert "enable_ai: true" in provider_control
    assert "data.get('enable_ai')" not in provider_control
    assert "provider_connection_unverified" in pi_owner
    assert "localStorage.setItem('easyicu_pi_api" not in pi_owner
    assert "keyInput.value = ''" in provider_control
    # Modes, grants and wording belong to the access owner; the shell asks it.
    access_owner = _read("js/screens-guided-pi-access.js")
    assert "const ACCESS = MODULES.require('access');" in pi_owner
    assert "ACCESS_MODE_GRANTS" not in pi_owner
    assert "data-gpi-access-mode" in events_owner
    assert "Ask me first" in access_owner
    assert "Confirm routine actions automatically" in access_owner
    assert "Allow additional actions" not in access_owner + pi_owner
    assert "'cancel'" not in access_owner.split("const MODES")[0]
    index = _read("index.html")
    assert index.index("js/screens-guided-pi-access.js") < index.index("js/screens-guided-pi.js?")
    assert "data-gpi-grant" not in pi_owner
    assert "data-gpi-resource-file" in resource_owner
    assert "data-gpi-resource-run" in resource_owner
    assert "data-gpi-resource-artifact" in resource_owner
    assert "RESOURCE_OWNER.fromButton(resource)" in events_owner
    assert "RESOURCE_OWNER.fromButton(resource)" not in pi_owner
    assert 'data-gpi-mode-switch="workspace"' in header_owner
    assert "const HEADER = MODULES.require('header');" in pi_owner
    assert "agentMode: 'research'" in pi_owner
    assert "pendingAuthorityRebind" in pi_owner
    assert "event.host_rebind_after_turn === true" in _read("js/screens-guided-pi-live-stream.js")
    assert "easyicu_run_submitted" in pi_owner
    assert "easyicu_full_run_submitted" in pi_owner
    assert "easyicu_extraction_submitted" in pi_owner
    assert "event.job_id" in _read("js/screens-guided-pi-live-stream.js")
    assert "watchChildJob" in pi_owner
    assert "childSource" in pi_owner
    assert "handleChildJobEvent" in pi_owner
    assert "if (host.session() && sessionIsStale()) await rebind();" in childjob_owner
    assert "const archiveChildJob = host.archiveChildJob;" in childjob_owner
    assert "archiveChildJob: (...args) => archiveChildJob(...args)," in pi_owner
    assert "wrapupTimedOut" in pi_owner
    assert "operator_plan_approval_required" in pi_owner
    assert "planner_checkpoint_resume_available" in pi_owner
    assert "wrapupRecovered" in transcript_owner
    assert "workflowActionCode" in transcript_owner
    assert "function reconcileDurableWrapupActivity()" in pi_owner
    assert "latest.status = 'complete'" in pi_owner
    assert "function reconcileSettledSession()" in pi_owner
    assert "state.session.streaming !== false" in pi_owner
    assert pi_owner.count("reconcileSettledSession();") == 2
    assert "const VISIBLE_KINDS = new Set([" in activity_owner
    visible_kinds = activity_owner.split("const VISIBLE_KINDS = new Set([", 1)[1].split("]);", 1)[0]
    for kind in ("'tool'", "'pipeline'", "'retry'"):
        assert kind in visible_kinds
    for internal_kind in ("'submitted'", "'agent'", "'assistant'", "'compaction'"):
        assert internal_kind not in visible_kinds
    assert "Live progress connection stopped" in childjob_owner
    assert "tool arguments, credentials, and patient rows are never displayed" in activity_owner
    assert "loadPiCopilotProjectWorkflow" in pi_owner
    assert "gpi-workflow" in pi_owner
    assert "Research workflow" in pi_owner
    assert "function isVisibleOperation(step)" in activity_owner
    assert "gpi-activity-live" in activity_owner
    assert "completedToolLabel" in activity_owner
    assert "initializePiCopilotProject" in pi_owner
    assert "history-activity-" in transcript_owner
    assert "closeHistoryActivity" in transcript_owner
    assert "row.role === 'activity'" in pi_owner
    assert "gpi-avatar" not in pi_owner
    assert "tool arguments, credentials, and patient rows are never displayed" in activity_owner
    assert "assistantTextHtml" in pi_owner
    assert (
        "row.role === 'assistant' ? assistantTextHtml(visibleText, row.resources, { liftDraft: Boolean(liftDraft), streaming: streamingDraft }) : esc(visibleText)"
        in pi_owner
    )
    live_stream_owner = _read("js/screens-guided-pi-live-stream.js")
    assert "event.type === 'run_start'" in live_stream_owner
    assert "event.type === 'tool_progress'" in live_stream_owner
    assert "event.type === 'run_end'" in live_stream_owner
    assert "const handlePiEvent = LIVE_STREAM.handlePiEvent;" in pi_owner
    assert "conversation text and files you choose may be sent" in provider_owner
    assert "gpi-connection-notice" in provider_owner
    assert "patient rows, credentials, or files outside the project" in pi_owner
    assert "data-gpi-confirm-action" in confirmation_owner
    assert "data-gpi-confirm-preview-data" in confirmation_owner
    assert "data-gpi-confirm-reject" in confirmation_owner
    assert "data-gpi-confirm-action" in events_owner
    assert "data-gpi-confirm-preview-data" in events_owner
    assert "data-gpi-confirm-reject" in events_owner
    assert "本次只提交“拒绝”审核决定" in confirmation_owner
    assert "data-gpi-demo" in pi_owner
    assert "data-gpi-demo-exit" in pi_owner
    assert "演示：从提问到结果" in pi_owner
    assert "开始研究对话" in pi_owner
    assert "研究进度会自动保存" in pi_owner
    assert "开始前，先创建空白研究配置" not in pi_owner
    assert "gpi-mode-intro" not in pi_owner
    assert "data-gpi-mode-choice" not in pi_owner
    assert "gpi-secondary-actions" in pi_owner
    assert "我同意——启用 EasyICU 研究助手" not in pi_owner
    assert "align-self:flex-start" in _read("css/guided-pi.css")
    assert "state.demoMode ? demoPanel()" in pi_owner
    assert "extraction_ready" in confirmation_owner
    assert "plan_ready" in aside_owner
    assert "grants: ['run']" in confirmation_owner
    assert "运行预检" in confirmation_owner
    # A clinician reads the preflight card: no "local" and no internal agent names.
    assert "运行本地预检" not in confirmation_owner
    assert "授权 Research Agent Planner" not in confirmation_owner
    assert "provider_ready_to_generate_plan" in pi_owner
    assert "生成候选计划" in confirmation_owner
    assert "计划会先决定需要哪些数据，不读取患者行" in confirmation_owner
    assert "按计划准备或复用数据" in confirmation_owner
    assert "审核可执行计划并开始分析" in confirmation_owner
    assert "我想先补充研究要求" in confirmation_owner
    assert "grants: ['provider_run', 'literature']" in confirmation_owner
    assert "plan_configuration_superseded" in aside_owner
    assert "重新生成计划" in confirmation_owner
    assert "sendText(message, governedNextChoiceGrants(null, message), undefined, true, 'typed')" in events_owner
    assert "operator_plan_approval_required" in aside_owner
    assert "hydrateProjectedJob" in pi_owner
    # A host line that takes a row's place is not counted as a step.
    assert "rowCount} steps" in activity_owner
    for method in (
        "loadPiCopilotStatus",
        "savePiCopilotProviderConfig",
        "createPiCopilotSession",
        "initializePiCopilotProject",
        "loadPiCopilotProjectWorkflow",
        "loadPiCopilotSessions",
        "loadPiCopilotSession",
        "sendPiCopilotMessage",
        "regeneratePiCopilotMessage",
        "rebindPiCopilotSession",
        "pinPiCopilotPresentation",
        "archivePiCopilotChildJob",
        "abortPiCopilotSession",
        "loadPiCopilotWorkspaceFile",
        "piCopilotWorkspacePreviewUrl",
        "loadPiCopilotResearchArtifact",
        "loadPiCopilotDataPackageReview",
        "preparePiCopilotDataPackageReview",
    ):
        assert method in api
    assert "fetch(" not in pi_owner


def test_existing_project_study_setup_stays_in_bound_pi_conversation() -> None:
    owner = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    aside_owner = _read("js/screens-guided-pi-aside.js")

    assert "data-gpi-study-setup" in events
    assert "function studySetupReviewPrompt(workflow)" in owner
    assert "function openStudySetupInConversation()" in owner
    assert "setShell('pi')" in owner
    assert "workflow && workflow.study_setup_receipt" in owner
    assert "workflow && workflow.missing_setup_fields" in owner
    assert "Preserve study_context_id and revision" in owner
    assert "const prompt = studySetupReviewPrompt(state.workflow)" in owner
    assert "sendText(prompt, ['configure'], undefined, true, 'host_prompt')" in owner
    assert "event.target.closest('[data-gpi-study-setup]')" in events
    assert "openStudySetupInConversation();" in events
    assert "state.projectLoading = !!next" in owner
    assert ".finally(() =>" in owner
    assert "legacy 0/8 aside" in owner
    assert "data-gpi-project-workflow-loading" in aside_owner
    assert "Loading project progress…" in aside_owner
    assert "if (!workflow)" in aside_owner
    # Before the first conversation initializes the project there is no
    # progress to read; the panel says so rather than loading forever.
    assert "data-gpi-project-workflow-not-started" in aside_owner
    assert (
        "projectNotStarted: () => Boolean(state.projectInitialization"
        " && state.projectInitialization.required)," in owner
    )
    session_panel = owner[
        owner.index("function sessionPanel()") : owner.index("function demoPanel()")
    ]
    assert "data-gpi-legacy" not in session_panel


def test_scientific_review_hides_system_owned_method_questions() -> None:
    owner = _read("js/screens-guided-pi.js")
    confirmation = _read("js/screens-guided-pi-confirmation.js")
    confirmation_data = _read("js/screens-guided-pi-confirmation-data.js")
    owner_css = _read("css/guided-pi.css")
    preview_css = _read("css/guided-pi-preview.css")
    shell_css = _read("css/app.css") + _read("css/screens.css")

    # One genuine whole-plan review stays available, while implementation
    # findings are filtered even for legacy artifacts that labelled them as
    # user questions.
    assert "Answer this question" in confirmation
    assert "localizedAuthorizationQuestion" in confirmation
    assert "ADJUSTMENT_SET_NOT_USER_CONFIRMED" in confirmation
    assert "审阅并确认候选研究计划" in confirmation
    assert "确认这份候选计划（推荐）" in confirmation
    assert "提出计划修改" in confirmation
    assert "确认计划建议的调整变量" not in confirmation
    assert "采用建议变量（推荐）" not in confirmation
    assert "选择其他调整变量" not in confirmation
    assert "const systemOwnedPlanFindingCodes = new Set([" in confirmation
    for code in (
        "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
        "REPEATED_STAY_IDENTITY_UNAVAILABLE",
        "REPEATED_STAY_METHOD_NOT_DECLARED",
        "ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED",
        "REQUIRED_SENSITIVITY_IS_PROTOCOL_ONLY",
    ):
        assert code in confirmation
    assert ".filter(item => !systemOwnedPlanFindingCodes.has" in confirmation
    assert "review.authorization_questions" in confirmation
    assert "item.evidence" in confirmation
    assert "item.remediation" in confirmation
    assert "gpi-plan-design-disclosure" in confirmation_data
    assert "查看精确模型与变量设置" in confirmation_data
    assert ".gpi-decision-option" in owner_css
    assert ".gpi-plan-conversation-summary" in owner_css
    assert ".gpi-plan-design-disclosure" in owner_css
    assert ".gpi-decision-option" not in preview_css
    assert ".gpi-plan-conversation-summary" not in preview_css
    assert ".gpi-plan-design-disclosure" not in preview_css
    assert ".gpi-decision-option" not in shell_css
    assert ".gpi-plan-conversation-summary" not in shell_css
    assert ".gpi-plan-design-disclosure" not in shell_css
    # The read-only confirmation owner supplies the complete-plan draft or
    # exact required decision. Only the shell can send the resulting turn.
    assert "localizedAuthorizationQuestion(questions[0])" in confirmation
    assert "state.draft = CONFIRMATION.planChangeDraft();" in owner
    assert "请一次只问我一个尚未解决的科学设定问题" not in owner


def test_whole_plan_review_renders_its_actual_confirmation_choice() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    confirmation_owner = STATIC / "js" / "screens-guided-pi-confirmation.js"
    script = r"""
global.window = { EU_LANG: 'zh' };
require(require('node:path').join(require('node:path').dirname(process.argv[1]), 'screens-guided-pi-confirmation-data.js'));
require(process.argv[1]);
const owner = window.EU_GUIDED_PI_CONFIRMATION.create({
  tr: (en, zh) => zh || en,
  esc: value => String(value),
  iconHtml: () => '',
  resourceButton: () => '',
  sessionIsStale: () => false,
  busy: () => false,
  session: () => ({ binding: { run_id: 'run-1' } }),
  workflow: () => ({
    next_action_code: 'plan_scientific_changes_required',
    plan_review_summary: { authorization_questions: [{
      code: 'ADJUSTMENT_SET_NOT_USER_CONFIRMED',
      proposed_covariates: ['age', 'sex'],
    }]},
  }),
});
const html = owner.workflowConfirmationHtml();
process.stdout.write(JSON.stringify({
  choices: (html.match(/data-gpi-plan-decision-option="accept_proposed_adjustment"/g) || []).length,
  confirm: html.includes('确认这份候选计划（推荐）'),
  edit: html.includes('data-gpi-confirm-edit'),
  execute: html.includes('data-gpi-confirm-action'),
}));
"""
    result = run_node(node, script, str(confirmation_owner.resolve()), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "choices": 1, "confirm": True, "edit": True, "execute": False,
    }


def test_post_baseline_timing_review_hides_method_choices() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    confirmation_owner = STATIC / "js" / "screens-guided-pi-confirmation.js"
    script = r"""
global.window = { EU_LANG: 'zh' };
require(require('node:path').join(require('node:path').dirname(process.argv[1]), 'screens-guided-pi-confirmation-data.js'));
require(process.argv[1]);
const owner = window.EU_GUIDED_PI_CONFIRMATION.create({
  tr: (en, zh) => zh || en,
  esc: value => String(value),
  iconHtml: () => '',
  resourceButton: () => '',
  sessionIsStale: () => false,
  busy: () => false,
  session: () => ({ binding: { run_id: 'run-1' } }),
  workflow: () => ({
    next_action_code: 'plan_scientific_changes_required',
    plan_review_summary: { authorization_questions: [{
      code: 'POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED',
      evidence: 'lact_max is measured during ICU hours 0-24',
      remediation: 'Choose a temporal design.',
      decision_context: { timing_profile: 'fixed_24h_lactate' },
    }]},
  }),
});
const html = owner.workflowConfirmationHtml();
process.stdout.write(JSON.stringify({
  choiceCount: (html.match(/data-gpi-plan-decision-option=/g) || []).length,
  evidence: html.includes('早期死亡患者无法贡献完整的 24 小时最大值'),
  landmark: html.includes('采用 24 小时 landmark（推荐）'),
  descriptive: html.includes('当前版本仅保留描述性分析'),
  timeVarying: html.includes('重新提取并采用时变乳酸模型'),
  noAnswerButton: !html.includes('回答这个问题'),
  noSyntheticPrompt: !html.includes('修订研究版本并重新生成研究计划'),
}));
"""
    result = run_node(node, script, str(confirmation_owner.resolve()), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "choiceCount": 0,
        "evidence": False,
        "landmark": False,
        "descriptive": False,
        "timeVarying": False,
        "noAnswerButton": True,
        "noSyntheticPrompt": True,
    }


def test_non_lactate_timing_review_hides_method_choices() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    confirmation_owner = STATIC / "js" / "screens-guided-pi-confirmation.js"
    script = r"""
global.window = { EU_LANG: 'zh' };
require(require('node:path').join(require('node:path').dirname(process.argv[1]), 'screens-guided-pi-confirmation-data.js'));
require(process.argv[1]);
const owner = window.EU_GUIDED_PI_CONFIRMATION.create({
  tr: (en, zh) => zh || en,
  esc: value => String(value),
  iconHtml: () => '',
  resourceButton: () => '',
  sessionIsStale: () => false,
  busy: () => false,
  session: () => ({ binding: { run_id: 'run-1' } }),
  workflow: () => ({
    next_action_code: 'plan_scientific_changes_required',
    plan_review_summary: { authorization_questions: [{
      code: 'POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED',
      evidence: 'Exposure is classified after ICU time zero.',
      remediation: 'Choose a temporal design.',
      decision_context: {
        timing_profile: 'unspecified_post_baseline',
        exposure_label_zh: 'Sepsis-3 状态',
        time_zero: '预先规定的 Sepsis-3 判定地标',
      },
    }]},
  }),
});
const html = owner.workflowConfirmationHtml();
process.stdout.write(JSON.stringify({
  choiceCount: (html.match(/data-gpi-plan-decision-option=/g) || []).length,
  sepsis: html.includes('Sepsis-3 状态'),
  descriptive: html.includes('当前版本仅保留描述性分析（推荐）'),
  timeVarying: html.includes('重新提取并采用时变分析'),
  noLactate: !html.includes('乳酸'),
  no24h: !html.includes('24 小时'),
  noAnswerButton: !html.includes('回答这个问题'),
}));
"""
    result = run_node(node, script, str(confirmation_owner.resolve()), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "choiceCount": 0,
        "sepsis": False,
        "descriptive": False,
        "timeVarying": False,
        "noLactate": True,
        "no24h": True,
        "noAnswerButton": True,
    }


def test_fixed_window_aki_review_hides_method_choices() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    confirmation_owner = STATIC / "js" / "screens-guided-pi-confirmation.js"
    script = r"""
global.window = { EU_LANG: 'zh' };
require(require('node:path').join(require('node:path').dirname(process.argv[1]), 'screens-guided-pi-confirmation-data.js'));
require(process.argv[1]);
const owner = window.EU_GUIDED_PI_CONFIRMATION.create({
  tr: (en, zh) => zh || en,
  esc: value => String(value),
  iconHtml: () => '',
  resourceButton: () => '',
  sessionIsStale: () => false,
  busy: () => false,
  session: () => ({ binding: { run_id: 'run-1' } }),
  workflow: () => ({
    next_action_code: 'plan_scientific_changes_required',
    plan_review_summary: { authorization_questions: [{
      code: 'POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED',
      decision_context: {
        timing_profile: 'fixed_24h_landmark',
        exposure_label_zh: 'KDIGO AKI 分级',
        time_zero: '入 ICU 后24小时作为预先指定的 landmark',
      },
    }]},
  }),
});
const html = owner.workflowConfirmationHtml();
process.stdout.write(JSON.stringify({
  choiceCount: (html.match(/data-gpi-plan-decision-option=/g) || []).length,
  aki: html.includes('KDIGO AKI 分级'),
  landmark: html.includes('采用 24 小时 landmark（推荐）'),
  descriptive: html.includes('当前版本仅保留描述性分析'),
  timeVarying: html.includes('重新提取并采用时变模型'),
  noLactate: !html.includes('乳酸'),
  noAnswerButton: !html.includes('回答这个问题'),
}));
"""
    result = run_node(node, script, str(confirmation_owner.resolve()), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "choiceCount": 0,
        "aki": False,
        "landmark": False,
        "descriptive": False,
        "timeVarying": False,
        "noLactate": True,
        "noAnswerButton": True,
    }


def test_pi_composer_enter_sends_without_breaking_shift_enter_or_ime() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    owner = STATIC / "js" / "composer-keyboard.js"
    script = r"""
global.window = global;
require(process.argv[1]);
const shouldSend = global.EU_COMPOSER_KEYBOARD.enterShouldSend;
const cases = {
  enter: shouldSend({key: 'Enter', shiftKey: false, isComposing: false, keyCode: 13}),
  shiftEnter: shouldSend({key: 'Enter', shiftKey: true, isComposing: false, keyCode: 13}),
  composing: shouldSend({key: 'Enter', shiftKey: false, isComposing: true, keyCode: 13}),
  legacyIme: shouldSend({key: 'Enter', shiftKey: false, isComposing: false, keyCode: 229}),
  otherKey: shouldSend({key: 'a', shiftKey: false, isComposing: false, keyCode: 65}),
};
process.stdout.write(JSON.stringify(cases));
"""
    result = run_node(node, script, str(owner), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "enter": True,
        "shiftEnter": False,
        "composing": False,
        "legacyIme": False,
        "otherKey": False,
    }
    index = _read("index.html")
    pi_owner = _read("js/screens-guided-pi.js")
    events_owner = _read("js/screens-guided-pi-events.js")
    resource_owner = _read("js/screens-guided-pi-resources.js")
    fallback_owner = _read("js/screens-guided.js")
    assert index.index("js/composer-keyboard.js") < index.index("js/screens-guided-pi.js")
    assert "EU_COMPOSER_KEYBOARD.enterShouldSend(event)" in events_owner
    assert "EU_COMPOSER_KEYBOARD.enterShouldSend(event)" not in pi_owner
    assert "EU_COMPOSER_KEYBOARD.enterShouldSend(e)" in fallback_owner


def test_assistant_markdown_renders_headings_and_lists_as_blocks() -> None:
    """Older turns leaked literal "###" and "- " to the screen.

    Only the newest reply is converted into host next-step buttons; every
    earlier turn kept its raw markers because the renderer handled inline
    formatting only.
    """

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner = Path(__file__).resolve().parents[3] / (
        "src/easyicu/webserver/static/js/screens-guided-pi-markdown.js"
    )
    script = r"""
global.window = { EU_HTML: { esc: (value) => String(value)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;').replace(/'/g, '&#39;') } };
require(process.argv[1]);
const render = window.EU_GUIDED_PI_MARKDOWN.render;
process.stdout.write(JSON.stringify({
  blocks: render(process.argv[2]),
  idea: render('我理解的想法\n这是候选想法。\n\n已经明确：\n人群和暴露已明确。'),
  markdownIdea: render('### EasyICU 目前能做\n尚未读取患者数据。'),
  inlineIdea: render('我理解的想法：研究液体平衡和撤机。\nEasyICU目前能做：继续澄清撤机结局。'),
  boldInlineIdea: render('**还需要文献回答：** 既往研究如何定义撤机。'),
  divergentIdea: render('我听到的现象：液体平衡可能与撤机有关。\n可以探索的方向：\n- 撤机失败\n- 通气持续时间\n当前证据边界：尚未检索文献。\n先选哪条路：你更关心哪一种？'),
	  scientificValue: render('检索地图：5 个候选。\n-直接观察性候选：2 个\n###还不能证明\n尚未检查真实数据。'),
	  currentIdea: render('我理解的起点\n一句话现象。\n值得继续验证的创新方向\n1. **方向一**\n- 证据一\n2. **方向二**\n- 证据二\n3. **方向三**'),
	  link: render('see [x](https://e.org/a) now'),
  unsafeLink: render('[x](javascript:alert(1))'),
  html: render('<img src=x onerror=alert(1)>'),
}));
"""
    result = run_node(
        node, script, str(owner), "已提交。\n\n### 下一步\n- A\n- B", check=False
    )

    assert result.returncode == 0, result.stderr or result.stdout
    rendered = json.loads(result.stdout)
    assert rendered["blocks"] == (
        "<p>已提交。</p>"
        '<p class="gpi-md-heading">下一步</p>'
        '<ul class="gpi-md-list"><li>A</li><li>B</li></ul>'
    )
    assert "###" not in rendered["blocks"]
    assert rendered["idea"] == (
        '<h3 class="gpi-md-heading gpi-idea-heading">我理解的想法</h3>'
        "<p>这是候选想法。</p>"
        '<h3 class="gpi-md-heading gpi-idea-heading">已经明确</h3>'
        "<p>人群和暴露已明确。</p>"
    )
    assert rendered["markdownIdea"].startswith(
        '<h3 class="gpi-md-heading gpi-idea-heading">EasyICU 目前能做</h3>'
    )
    assert rendered["inlineIdea"] == (
        '<h3 class="gpi-md-heading gpi-idea-heading">我理解的想法</h3>'
        '<p>研究液体平衡和撤机。</p>'
        '<h3 class="gpi-md-heading gpi-idea-heading">EasyICU 目前能做</h3>'
        '<p>继续澄清撤机结局。</p>'
    )
    assert rendered["boldInlineIdea"] == (
        '<h3 class="gpi-md-heading gpi-idea-heading">还需要文献回答</h3>'
        '<p>既往研究如何定义撤机。</p>'
    )
    assert rendered["divergentIdea"] == (
        '<h3 class="gpi-md-heading gpi-idea-heading">我听到的现象</h3>'
        '<p>液体平衡可能与撤机有关。</p>'
        '<h3 class="gpi-md-heading gpi-idea-heading">可以探索的方向</h3>'
        '<ul class="gpi-md-list"><li>撤机失败</li><li>通气持续时间</li></ul>'
        '<h3 class="gpi-md-heading gpi-idea-heading">当前证据边界</h3>'
        '<p>尚未检索文献。</p>'
        '<h3 class="gpi-md-heading gpi-idea-heading">先选哪条路</h3>'
        '<p>你更关心哪一种？</p>'
    )
    assert rendered["scientificValue"] == (
        '<h3 class="gpi-md-heading gpi-idea-heading">检索地图</h3>'
        '<p>5 个候选。</p>'
        '<ul class="gpi-md-list"><li>直接观察性候选：2 个</li></ul>'
        '<h3 class="gpi-md-heading gpi-idea-heading">还不能证明</h3>'
        '<p>尚未检查真实数据。</p>'
    )
    assert rendered["currentIdea"] == (
        '<h3 class="gpi-md-heading gpi-idea-heading">我理解的起点</h3>'
        '<p>一句话现象。</p>'
        '<h3 class="gpi-md-heading gpi-idea-heading">值得继续验证的创新方向</h3>'
        '<ol class="gpi-md-list"><li><strong>方向一</strong></li></ol>'
        '<ul class="gpi-md-list"><li>证据一</li></ul>'
        '<ol class="gpi-md-list" start="2"><li><strong>方向二</strong></li></ol>'
        '<ul class="gpi-md-list"><li>证据二</li></ul>'
        '<ol class="gpi-md-list" start="3"><li><strong>方向三</strong></li></ol>'
    )
    assert '<a href="https://e.org/a"' in rendered["link"]
    # The renderer still refuses everything it refused before: a rejected URL
    # stays inert escaped text rather than becoming an anchor, and raw HTML is
    # never turned into DOM.
    assert "<a " not in rendered["unsafeLink"]
    assert "&lt;img" in rendered["html"] and "<img" not in rendered["html"]


def test_assistant_replies_drop_pre_wrap_but_user_turns_keep_it() -> None:
    """Block-rendered replies bring their own spacing; escaped user text does not."""

    css = _read("css/guided-pi.css")

    assert ".gpi-text{white-space:pre-wrap" in css
    assert ".gpi-message.assistant .gpi-text{white-space:normal}" in css
    assert ".gpi-text .gpi-md-heading{" in css
    assert ".gpi-text .gpi-idea-heading{" in css
    assert ".gpi-text .gpi-idea-heading::before{" in css
    assert ".gpi-text .gpi-md-list{" in css


def test_finished_activity_blocks_and_failures_collapse() -> None:
    """Historical failures must not unfold every diagnostic row on refresh."""

    owner = _read("js/screens-guided-pi-activity.js")

    terminal = owner[owner.index("const title = failed"):owner.index("function focusLatest(")]
    assert " open>" not in terminal
    # focusLatest must no longer re-open the newest finished turn either.
    focus = owner[owner.index("function focusLatest("):]
    focus = focus[: focus.index("\n    }")]
    assert "row.expanded = false" in focus
    assert "expanded = true" not in focus


def test_running_child_job_is_visually_busy_and_locks_new_messages() -> None:
    """A background plan job must not look like a finished transcript entry."""

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    activity_path = STATIC / "js" / "screens-guided-pi-activity.js"
    script = r"""
global.window = { EU_LANG: 'zh' };
require(process.argv[1]);
const activity = window.EU_GUIDED_PI_ACTIVITY.create({
  tr: (en, zh) => zh || en,
  esc: value => String(value),
  iconHtml: () => '',
  resourceName: () => '',
  resourceKey: () => '',
  resourceButton: () => '',
});
process.stdout.write(activity.render({
  role: 'activity', status: 'running', startedAt: Date.now() - 1500,
  runningTitle: '正在生成正式研究计划', steps: [],
}));
"""
    completed = run_node(node, script, str(activity_path), check=True)
    assert 'aria-busy="true"' in completed.stdout
    assert "正在进行" in completed.stdout
    assert "正在生成正式研究计划" in completed.stdout
    assert "任务仍在进行" in completed.stdout
    assert "gpi-running-spinner" in completed.stdout

    shell = _read("js/screens-guided-pi.js")
    childjob = _read("js/screens-guided-pi-childjob.js")
    css = _read("css/guided-pi.css")
    assert "const activeChild = timeline.slice().reverse().find" in shell
    assert "const interactionLocked = state.busy || Boolean(activeChild)" in shell
    assert "busy: interactionLocked" in shell
    assert "gpi-compose-card${activeChild || starting ? ' is-running' : ''}" in shell
    assert "任务完成或需要你确认后，才可继续发送消息" in shell
    assert "state.busy || state.childJobId || sessionIsStale()" in shell
    assert "runningTitle: runningJobTitle(code)" in childjob
    assert "正在生成研究计划" in childjob
    assert 'data-gpi-cancel-child-job="${esc(activeChild.childJobId)}"' in shell
    assert "停止生成" in shell
    assert "CHILDJOB.cancelChildJob(jobId)" in shell
    assert "api().cancelJob(requestedId, 'user_requested_from_copilot')" in childjob
    assert ".gpi-activity-running{" in css
    assert ".gpi-compose-card.is-running" in css
    assert ".gpi-compose-running>[data-gpi-cancel-child-job]" in css
    assert "@keyframes gpi-running-spin" in css


def test_running_child_job_stop_calls_real_cancel_api_once() -> None:
    """The visible control must cancel the server job, not fake a local state."""

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner_path = STATIC / "js" / "screens-guided-pi-childjob.js"
    script = r"""
global.window = {};
require(process.argv[1]);
const messages = [];
const calls = [];
let childJobId = 'job-running';
const host = {
  tr: (en, zh) => zh || en,
  activity: { pipelineEventLabel: event => event.step || event.type },
  upsertActivityStep: (activity, step) => activity.steps.push(step),
  render: () => calls.push('render'),
  api: () => ({
    cancelJob: async (jobId, reason) => {
      calls.push('cancel:' + jobId + ':' + reason);
      return { status: 'running', cancel_request_accepted: true };
    },
  }),
  loadWorkflow: async () => {}, sessionIsStale: () => false,
  rebind: async () => {}, refreshSession: async () => {}, archiveChildJob: async () => {},
  messages: () => messages, session: () => ({ session_id: 'pi-1' }),
  childJobId: () => childJobId, setChildJobId: value => { childJobId = value; },
  childSource: () => null, setChildSource: () => {},
};
const owner = window.EU_GUIDED_PI_CHILDJOB.create(host);
Promise.all([
  owner.cancelChildJob('job-running'),
  owner.cancelChildJob('job-running'),
]).then(results => process.stdout.write(JSON.stringify({
  results,
  calls,
  cancelRequested: messages[0] && messages[0].cancelRequested,
})));
"""
    result = run_node(node, script, str(owner_path), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["results"] == [True, False]
    assert payload["cancelRequested"] is True
    assert payload["calls"].count(
        "cancel:job-running:user_requested_from_copilot"
    ) == 1


def test_pending_review_activity_does_not_unfold_its_build_log() -> None:
    """The review card carries the decision; the log is 22 lines of noise."""

    owner = _read("js/screens-guided-pi-replay.js")

    presentation = owner[owner.index("function childJobPresentation("):]
    presentation = presentation[: presentation.index("terminalLabel")]
    assert "expanded: false," in presentation
    assert "expanded: reviewPending," not in presentation
    # The pending state is still announced, just in the collapsed summary.
    assert "Analysis plan ready for review" in owner


def test_new_reviewable_plan_keeps_each_job_trace() -> None:
    """The main conversation shows the authoritative plan, not every retry."""

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    replay_owner = STATIC / "js" / "screens-guided-pi-replay.js"
    child_owner = STATIC / "js" / "screens-guided-pi-childjob.js"
    script = r"""
global.window = {};
require(process.argv[1]);
require(process.argv[2]);
const messages = [];
const host = {
  tr: (en, zh) => zh || en,
  activity: { pipelineEventLabel: event => event.step || event.type },
  upsertActivityStep: (activity, step) => {
    const index = activity.steps.findIndex(row => row.id === step.id);
    if (index >= 0) activity.steps[index] = step; else activity.steps.push(step);
  },
  render: () => {}, api: {}, loadWorkflow: async () => {},
  sessionIsStale: () => false, rebind: async () => {},
  refreshSession: async () => {}, archiveChildJob: async () => {},
  messages: () => messages, session: () => ({ session_id: 'pi-1' }),
  childJobId: () => '', setChildJobId: () => {},
  childSource: () => null, setChildSource: () => {},
};
const child = window.EU_GUIDED_PI_CHILDJOB.create(host);
const job = (job_id, created_at_epoch, extra = {}) => ({
  present: true, job_id, kind: 'agent-run', status: 'failed',
  created_at_epoch, artifact_refs: [], progress: [], ...extra,
});
child.hydrateProjectedJob(job('failed-old', 1));
child.hydrateProjectedJob(job('review-old', 2, {
  status: 'done', human_review_pending: true,
  gate_reason_code: 'human_plan_review_required', artifact_refs: [{artifact: 'agent_plan.json'}],
}));
child.hydrateProjectedJob(job('failed-current', 3));
const beforeReplacement = messages.map(row => row.childJobId);
child.hydrateProjectedJob(job('analysis-history', 3.5, {
  status: 'done', artifact_refs: [{artifact: 'result_tables.json'}],
}));
child.hydrateProjectedJob(job('review-current', 4, {
  status: 'done', human_review_pending: true,
  gate_reason_code: 'human_plan_review_required', artifact_refs: [{artifact: 'agent_plan.json'}],
}));
process.stdout.write(JSON.stringify({
  beforeReplacement,
  afterReplacement: messages.map(row => row.childJobId),
}));
"""
    result = run_node(node, script, str(replay_owner), str(child_owner), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "beforeReplacement": ["failed-old", "review-old", "failed-current"],
        "afterReplacement": ["failed-old", "review-old", "failed-current", "analysis-history", "review-current"],
    }


def test_workflow_confirmation_owner_is_split_out_and_read_only() -> None:
    """screens-guided-pi.js was 620 lines past its ratchet.

    The confirmation catalogue is the first seam taken out of it: it decides
    which confirmation a workflow state requires and how that card renders,
    and it does so without mutating host state or sending anything.
    """

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner_path = Path(__file__).resolve().parents[3] / (
        "src/easyicu/webserver/static/js/screens-guided-pi-confirmation.js"
    )
    script = r"""
global.window = {};
require(require('node:path').join(require('node:path').dirname(process.argv[1]), 'screens-guided-pi-confirmation-data.js'));
require(process.argv[1]);
const host = {
  tr: (en, zh) => zh || en, esc: (v) => String(v), iconHtml: () => '',
  resourceButton: () => '<button/>', sessionIsStale: () => false,
  workflow: () => ({ next_action_code: 'provider_ready_to_generate_plan' }),
  session: () => ({ binding: { run_id: 'r1' } }), busy: () => false,
};
const made = window.EU_GUIDED_PI_CONFIRMATION.create(host);
const ready = made.workflowConfirmation();
const busy = window.EU_GUIDED_PI_CONFIRMATION.create(
  Object.assign({}, host, { busy: () => true })).workflowConfirmationHtml();
const unknown = window.EU_GUIDED_PI_CONFIRMATION.create(
  Object.assign({}, host, { workflow: () => ({ next_action_code: 'other' }) })
).workflowConfirmation();
process.stdout.write(JSON.stringify({
  code: ready.code,
  grants: ready.grants,
  message: ready.message,
  rendersCard: made.workflowConfirmationHtml().indexOf('gpi-confirmation') >= 0,
  silentWhileBusy: busy === '',
  nullForUnknownState: unknown === null,
  exposesLocalizer: typeof made.localizedAuthorizationQuestion === 'function',
}));
"""
    result = run_node(node, script, str(owner_path), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "code": "provider_ready_to_generate_plan",
        "grants": ["provider_run", "literature"],
        "message": "开始生成候选研究计划。",
        "rendersCard": True,
        "silentWhileBusy": True,
        "nullForUnknownState": True,
        "exposesLocalizer": True,
    }

    shell = _read("js/screens-guided-pi.js")
    owner = _read("js/screens-guided-pi-confirmation.js")
    # The shell keeps the mount and the send; the owner keeps the catalogue.
    assert "MODULES.require('confirmation').create({" in shell
    assert "function workflowConfirmation()" not in shell
    assert "function workflowConfirmation()" in owner
    assert "请基于已确认的研究问题和 EasyICU 数据库能力目录" not in owner
    plan_actions = _read("js/screens-guided-pi-plan-actions.js")
    assert "confirm_formal_plan_generation" in plan_actions
    # Read-only by contract: no host mutation, no transport, no grant spend.
    for forbidden in ("state.", "sendText", "api()", "render()"):
        assert forbidden not in owner, f"{forbidden} does not belong in this owner"
    index = _read("index.html")
    assert index.index("screens-guided-pi-confirmation.js") < index.index(
        "js/screens-guided-pi.js?"
    )


def test_failed_plan_review_links_to_last_reviewable_run_not_failed_binding() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner_path = Path(__file__).resolve().parents[3] / (
        "src/easyicu/webserver/static/js/screens-guided-pi-confirmation.js"
    )
    script = r"""
global.window = {};
require(require('node:path').join(require('node:path').dirname(process.argv[1]), 'screens-guided-pi-confirmation-data.js'));
require(process.argv[1]);
const host = {
  tr: (en, zh) => zh || en, esc: (v) => String(v), iconHtml: () => '',
  resourceButton: () => '<button/>', sessionIsStale: () => false,
  workflow: () => ({ next_action_code: 'failed_pipeline_requires_fresh_plan' }),
  session: () => ({
    binding: { run_id: 'run_failed' },
    archived_child_jobs: [
      {kind: 'agent-run', status: 'done', run_id: 'run_reviewable', artifact_refs: [
        {artifact: 'agent_plan.json', run_id: 'run_reviewable'},
        {artifact: 'literature_evidence.json', run_id: 'run_reviewable'},
      ]},
      {kind: 'agent-run', status: 'failed', error_code: 'research_pipeline_plan_contract_exhausted'},
    ],
  }),
  busy: () => false,
};
const confirmation = window.EU_GUIDED_PI_CONFIRMATION.create(host).workflowConfirmation();
process.stdout.write(JSON.stringify({
  title: confirmation.title,
  grants: confirmation.grants,
  runIds: confirmation.reviewResources.map(row => row.run_id),
  artifacts: confirmation.reviewResources.map(row => row.artifact),
}));
"""
    result = run_node(node, script, str(owner_path), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["title"] == "计划生成未完成"
    assert payload["grants"] == ["provider_run", "literature"]
    assert payload["runIds"] == ["run_reviewable"] * 9
    assert payload["artifacts"][:3] == [
        "full_analysis_report.json",
        "article_report.json",
        "technical_report.json",
    ]
    assert payload["artifacts"][3:5] == ["agent_plan.json", "literature_evidence.json"]


def test_legacy_shell_does_not_overwrite_the_copilot_authority_panel() -> None:
    """Two workflow models shared one panel, and the wrong one kept winning.

    The Copilot owner writes the bound 7-stage workflow into #gdAsideBody; the
    legacy Guided shell re-rendered its own 8-step STUDY model into the same
    node from twelve call sites. A panel headed "项目权威状态" therefore read
    "0/8 · next: data source" while the bound workflow was 3/7 with extraction
    already complete.
    """

    guided = _read("js/screens-guided.js")
    pi_owner = _read("js/screens-guided-pi.js")
    aside_owner = _read("js/screens-guided-pi-aside.js")

    aside_writer = guided[guided.index("function renderAside()"):]
    aside_writer = aside_writer[: aside_writer.index("\n  }")]
    assert "if (!host || piProjectShellActive()) return;" in aside_writer
    # The Copilot owner remains the writer while its shell is mounted.
    assert "function syncProjectWorkflowAside()" in aside_owner
    assert "document.getElementById('gdAsideBody')" in aside_owner
    assert "host.shell() !== 'pi'" in aside_owner


def test_pipeline_progress_is_composed_not_echoed() -> None:
    """The runner writes English prose; the UI must not print it verbatim.

    A live run showed 20 rows, every one English inside a Chinese UI and most
    carrying an internal step id ("Step 10/13 started: assemble_visual_displays.").
    The same event already carries the structured fields that line was built
    from, so compose it in the UI language instead.
    """

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner = Path(__file__).resolve().parents[3] / (
        "src/easyicu/webserver/static/js/screens-guided-pi-activity.js"
    )
    script = r"""
global.window = {};
require(process.argv[1]);
const mk = (tr) => window.EU_GUIDED_PI_ACTIVITY.create({
  tr, esc: (v) => String(v), iconHtml: () => '',
  resourceName: () => '', resourceKey: () => '', resourceButton: () => '',
});
const zh = mk((en, z) => z || en);
const en = mk((e) => e);
const noisy = { type: 'progress', step: 'assemble_visual_displays', current: 10,
  total: 13, label: 'Step 10/13 started: assemble_visual_displays.' };
process.stdout.write(JSON.stringify({
  zh: zh.pipelineEventLabel(noisy),
  en: en.pipelineEventLabel(noisy),
  numberedPrefixStripped: zh.pipelineEventLabel(
    { type: 'progress', step: '13_data_quality_figure', current: 13, total: 13 }),
  planningRetryTwo: zh.pipelineEventLabel(
    { type: 'progress', step: 'planning', current: 2, total: 3,
      label: 'Plan draft 2/3 did not satisfy the scientific contract; retrying.' }),
  planningRetryOne: zh.pipelineEventLabel(
    { type: 'progress', step: 'planning', current: 1, total: 3,
      message: 'Generating plan draft 1/3.' }),
  progressiveStepRetry: zh.pipelineEventLabel(
    { type: 'progress', step: 'planning', current: 2, total: 3,
      planning_unit: 'step', retry_phase: 'rejected' }),
  progressiveStructure: zh.pipelineEventLabel(
    { type: 'progress', step: 'planning', current: 1, total: 4,
      planning_unit: 'structure', retry_phase: 'started' }),
  countOnly: zh.pipelineEventLabel({ type: 'progress', current: 4, total: 9 }),
  started: zh.pipelineEventLabel({ type: 'start' }),
  fallback: zh.pipelineEventLabel({ type: 'progress' }),
}));
"""
    result = run_node(node, script, str(owner), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    rendered = json.loads(result.stdout)
    assert rendered["zh"] == "研究任务正在推进"
    assert rendered["en"] == "Research task is progressing"
    # The runner's own sentence never reaches the screen.
    assert "started:" not in rendered["zh"]
    assert "_" not in rendered["zh"]
    assert rendered["numberedPrefixStripped"] == "研究任务正在推进"
    assert rendered["planningRetryTwo"] == (
        "候选计划 2/3 未通过科学合同；EasyICU 正在自动修订"
    )
    assert rendered["planningRetryOne"] == "正在生成候选计划 1/3"
    assert rendered["progressiveStepRetry"] == (
        "当前可执行步骤 2/3 未通过校验；EasyICU 正在自动修正"
    )
    assert rendered["progressiveStructure"] == "正在校验研究结构 1/4"
    assert rendered["countOnly"] == "研究任务正在推进"
    assert rendered["started"] == "EasyICU 科研流程已启动"
    assert rendered["fallback"] == "研究任务正在推进"

    shell = _read("js/screens-guided-pi.js")
    childjob_owner = _read("js/screens-guided-pi-childjob.js")
    assert "ACTIVITY.pipelineEventLabel(event)" in childjob_owner
    assert "ACTIVITY.notePipelineEvent(activity, event)" in childjob_owner
    assert "if (event.label) return String(event.label);" not in shell
    # Ordinary stages update in place; rejected plan attempts remain as
    # separate, bounded lifecycle facts so researchers can see real retries.
    assert "`pipeline-${step}`" in _read("js/screens-guided-pi-activity.js")
    assert "pipeline-plan-retry-" in _read("js/screens-guided-pi-activity.js")
    assert "String(event.seq == null ? step : event.seq)" not in shell


def test_pipeline_activity_groups_internal_events_into_researcher_stages() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner = STATIC / "js" / "screens-guided-pi-activity.js"
    script = r"""
global.window = { EU_LANG: 'zh' };
require(process.argv[1]);
const activity = window.EU_GUIDED_PI_ACTIVITY.create({
  tr: (en, zh) => zh || en,
  esc: value => String(value == null ? '' : value),
  iconHtml: () => '', resourceName: () => '', resourceKey: () => '',
  resourceButton: (resource, label) => '<button>' + (label || resource.label || 'artifact-ref') + '</button>',
});
const steps = [
  ['submitted', 'EasyICU 预检任务已提交'],
  ['provider', 'Research Agent provider authorized'],
  ['data_foundation', 'Selecting concepts from database metadata; no patient data will be read'],
  ['research_pipeline', 'Research Agent planning started'],
  ['run', 'Starting research-agent run.'],
  ['cohort', 'Cohort materialised to parquet.'],
  ['runtime', 'Execution runtime preflight skipped.'],
  ['context', 'Research context built.'],
  ['audit', 'Initial cohort audit passed.'],
  ['hypothesis', 'Building pre-plan literature and hypothesis blueprint.'],
  ['planning', 'Plan draft 2/3 passed contract validation.'],
  ['plan', 'Analysis plan ready with 9 step(s).'],
  ['terminal', '计划合同已通过；分析已暂停，等待人工审阅'],
].map(([step, label]) => ({kind: 'pipeline', step, label, status: 'complete'}));
steps[steps.length - 1].resources = [{label: 'Scientific Readiness'}];
const html = activity.render({status: 'complete', startedAt: 1000, endedAt: 2000, steps});
process.stdout.write(JSON.stringify({
  html,
  rows: (html.match(/<li class=/g) || []).length,
}));
"""
    result = run_node(node, script, str(owner), check=True)
    rendered = json.loads(result.stdout)
    html = rendered["html"]
    assert rendered["rows"] == 4
    assert "4 个步骤" in html
    assert "研究计划生成环境已准备" in html
    assert "已核对研究问题、数据范围与研究上下文" in html
    assert "已整理计划所需的研究依据与假设" in html
    assert "候选研究计划已生成并完成结构校验" in html
    for internal in (
        "EasyICU 预检任务已提交", "provider authorized", "Selecting concepts",
        "research_pipeline", "Cohort materialised", "计划合同已通过；分析已暂停，等待人工审阅",
        "Scientific Readiness", "artifact-ref",
    ):
        assert internal not in html


def test_child_job_terminal_event_archives_and_refreshes_without_reload() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner_path = STATIC / "js" / "screens-guided-pi-childjob.js"
    replay_path = STATIC / "js" / "screens-guided-pi-replay.js"
    script = r"""
global.window = {};
require(process.argv[1]);
require(process.argv[2]);
const messages = [];
const calls = [];
let childJobId = 'job-1';
let childSource = { close: () => calls.push('close') };
const host = {
  tr: (en, zh) => zh || en,
  activity: { pipelineEventLabel: event => event.label || event.step || event.type },
  upsertActivityStep: (activity, step) => activity.steps.push(step),
  render: () => calls.push('render'),
  api: {},
  loadWorkflow: async () => { calls.push('workflow'); },
  sessionIsStale: () => false,
  rebind: async () => { calls.push('rebind'); },
  refreshSession: async () => { calls.push('session'); },
  archiveChildJob: async jobId => { calls.push('archive:' + jobId); },
  messages: () => messages,
  session: () => ({ session_id: 'pi-1' }),
  childJobId: () => childJobId,
  setChildJobId: value => { childJobId = value; },
  childSource: () => childSource,
  setChildSource: value => { childSource = value; },
};
const owner = window.EU_GUIDED_PI_CHILDJOB.create(host);
owner.handleChildJobEvent('job-1', 'easyicu_full_run_submitted', {
  type: 'end', status: 'done', error: null,
  result: { run_id: 'run-1', human_review_pending: true, gate: { status: 'blocked' } },
});
setTimeout(() => process.stdout.write(JSON.stringify({
  calls,
  status: messages[0] && messages[0].status,
  terminal: messages[0] && messages[0].steps.some(step => step.id === 'pipeline-terminal'),
})), 20);
"""
    result = run_node(node, script, str(replay_path), str(owner_path), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "complete"
    assert payload["terminal"] is True
    assert "archive:job-1" in payload["calls"]
    assert "session" in payload["calls"]
    assert "workflow" in payload["calls"]
    assert "render" in payload["calls"]


def test_failed_child_job_does_not_auto_continue_the_same_transition() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner_path = STATIC / "js" / "screens-guided-pi-childjob.js"
    replay_path = STATIC / "js" / "screens-guided-pi-replay.js"
    script = r"""
global.window = {};
require(process.argv[1]);
require(process.argv[2]);
const messages = [];
const calls = [];
let childJobId = 'job-failed';
let childSource = { close: () => calls.push('close') };
const host = {
  tr: (en, zh) => zh || en,
  activity: { pipelineEventLabel: event => event.label || event.step || event.type },
  upsertActivityStep: (activity, step) => activity.steps.push(step),
  render: () => calls.push('render'), api: {},
  loadWorkflow: async () => { calls.push('workflow'); },
  sessionIsStale: () => false, rebind: async () => {},
  refreshSession: async () => { calls.push('session'); },
  archiveChildJob: async jobId => { calls.push('archive:' + jobId); },
  continueSystemOwnedPlanProgression: async () => { calls.push('continued'); return true; },
  messages: () => messages, session: () => ({ session_id: 'pi-1' }),
  childJobId: () => childJobId, setChildJobId: value => { childJobId = value; },
  childSource: () => childSource, setChildSource: value => { childSource = value; },
};
window.EU_GUIDED_PI_CHILDJOB.create(host).handleChildJobEvent(
  'job-failed', 'easyicu_full_run_submitted', {
    type: 'end', status: 'failed', error: 'research_pipeline_execution_failed: failed',
    result: null,
  },
);
setTimeout(() => process.stdout.write(JSON.stringify(calls)), 20);
"""
    result = run_node(node, script, str(replay_path), str(owner_path), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    calls = json.loads(result.stdout)
    assert "archive:job-failed" in calls
    assert "session" in calls
    assert "workflow" in calls
    assert "continued" not in calls


def test_blocked_plan_job_is_not_presented_as_completed() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    replay_owner = STATIC / "js" / "screens-guided-pi-replay.js"
    child_owner = STATIC / "js" / "screens-guided-pi-childjob.js"
    script = r"""
global.window = {};
require(process.argv[1]);
require(process.argv[2]);
const messages = [];
let childJobId = 'job-blocked';
let childSource = { close: () => {} };
const host = {
  tr: (en, zh) => zh || en,
  activity: { pipelineEventLabel: event => event.step || event.type },
  upsertActivityStep: (activity, step) => {
    const index = activity.steps.findIndex(row => row.id === step.id);
    if (index >= 0) activity.steps[index] = step; else activity.steps.push(step);
  },
  render: () => {}, api: {}, loadWorkflow: async () => {},
  sessionIsStale: () => false, rebind: async () => {},
  refreshSession: async () => {}, archiveChildJob: async () => {},
  messages: () => messages, session: () => ({ session_id: 'pi-1' }),
  childJobId: () => childJobId, setChildJobId: value => { childJobId = value; },
  childSource: () => childSource, setChildSource: value => { childSource = value; },
};
window.EU_GUIDED_PI_CHILDJOB.create(host).handleChildJobEvent(
  'job-blocked', 'easyicu_full_run_submitted', {
    type: 'end', status: 'done',
    result: {
      run_id: 'run-blocked', human_review_pending: false,
      gate: { status: 'blocked', reason: 'data_foundation_blocked', reportable: false },
    },
  });
const terminal = messages[0].steps.find(step => step.id === 'pipeline-terminal');
process.stdout.write(JSON.stringify({
  status: messages[0].status,
  title: messages[0].displayTitle,
  label: terminal.label,
  terminalStatus: terminal.status,
}));
"""
    result = run_node(node, script, str(replay_owner), str(child_owner), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "status": "blocked",
        "title": "研究计划未生成",
        "label": "研究计划未生成：数据准备未通过",
        "terminalStatus": "error",
    }


def test_planner_checkpoint_is_presented_once_as_resumable_not_failed() -> None:
    """A bounded Planner turn is a saved checkpoint, not a scientific failure."""

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    replay_owner = STATIC / "js" / "screens-guided-pi-replay.js"
    child_owner = STATIC / "js" / "screens-guided-pi-childjob.js"
    script = r"""
global.window = {};
require(process.argv[1]);
require(process.argv[2]);
const messages = [];
const host = {
  tr: (en, zh) => zh || en,
  activity: { pipelineEventLabel: event => event.step || event.type },
  upsertActivityStep: (activity, step) => {
    const index = activity.steps.findIndex(row => row.id === step.id);
    if (index >= 0) activity.steps[index] = step; else activity.steps.push(step);
  },
  render: () => {}, api: {}, loadWorkflow: async () => {},
  sessionIsStale: () => false, rebind: async () => {},
  refreshSession: async () => {}, archiveChildJob: async () => {},
  messages: () => messages, session: () => ({ session_id: 'pi-1' }),
  childJobId: () => '', setChildJobId: () => {},
  childSource: () => null, setChildSource: () => {},
};
const child = window.EU_GUIDED_PI_CHILDJOB.create(host);
child.hydrateProjectedJob({
  present: true, job_id: 'job-checkpoint', kind: 'agent', status: 'failed',
  error_code: 'research_pipeline_planner_efficiency_budget_exhausted',
  progress: [{ type: 'progress', step: 'planning', label: 'planning' }],
});
child.hydrateProjectedJob({
  present: true, job_id: 'job-checkpoint', kind: 'agent', status: 'failed',
  error_code: 'research_pipeline_planner_efficiency_budget_exhausted',
  progress: [{ type: 'progress', step: 'planning', label: 'planning' }],
});
const terminals = messages[0].steps.filter(step => step.step === 'terminal');
process.stdout.write(JSON.stringify({
  status: messages[0].status,
  expanded: messages[0].expanded,
  title: messages[0].displayTitle,
  label: terminals[0].label,
  terminalCount: terminals.length,
}));
"""
    result = run_node(node, script, str(replay_owner), str(child_owner), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "status": "blocked",
        "expanded": False,
        "title": "规划器已保存验证检查点",
        "label": "已保存验证检查点；可继续完成研究计划",
        "terminalCount": 1,
    }


def test_planner_compile_failure_is_not_presented_as_a_continue_checkpoint() -> None:
    """A compiler failure is a failure, never a normal user pause."""

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    replay_owner = STATIC / "js" / "screens-guided-pi-replay.js"
    script = r"""
global.window = {};
require(process.argv[1]);
const presentation = window.EU_GUIDED_PI_REPLAY.childJobPresentation({
  status: 'failed',
  error_code: 'research_pipeline_progressive_compile_failed',
}, (en, zh) => zh || en);
process.stdout.write(JSON.stringify(presentation));
"""
    result = run_node(node, script, str(replay_owner), check=False)

    assert result.returncode == 0, result.stderr or result.stdout
    presentation = json.loads(result.stdout)
    assert presentation["blocked"] is False
    assert presentation["title"] == ""
    assert presentation["terminalLabel"] == ""


def test_completed_analysis_activity_discloses_its_missing_optional_figure() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    script = r"""
global.window = {};
require(process.argv[1]);
const presentation = window.EU_GUIDED_PI_REPLAY.childJobPresentation({
  status: 'done', analysis_results_available: true, analysis_validated: true,
  limitations: [{step_id: 'presentation', message: '可选图表未完成，不能用于支持结论。'}],
}, (en, zh) => zh || en);
process.stdout.write(JSON.stringify(presentation));
"""
    result = run_node(node, script, str(STATIC / "js" / "screens-guided-pi-replay.js"), check=True)
    presentation = json.loads(result.stdout)
    assert presentation["blocked"] is False
    assert "可选图表未完成" in presentation["terminalLabel"]
    assert "已生成并验证结果、图表和文章草稿" not in presentation["terminalLabel"]


def test_next_step_card_offers_no_generic_continue_button() -> None:
    """"继续对话" only moved the cursor into the composer beneath it.

    The shared prompt already forbids offering a generic continue action; this
    makes the UI stop rendering one when the model supplied no choices.
    """

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner = _read("js/screens-guided-pi-next-actions.js")
    script = f"""
      global.window = {{ EU_LANG: 'zh' }};
      eval({_ESCAPE_OWNER!r});
      eval({owner!r});
      const N = window.EU_GUIDED_PI_NEXT_ACTIONS;
      const opts = {{ language: 'zh', workflowActionCode: 'analysis_ready',
        dataSourceAuthorization: {{ status: 'confirmed', source: {{ label: 'X' }} }} }};
      const render = (raw) => N.render(N.project(raw), opts) || '';
      const noChoice = render(process.argv[1]);
      const asking = render(process.argv[2]);
      const choices = render(process.argv[3]);
      console.log(JSON.stringify({{
        noChoiceHasContinue: noChoice.indexOf('继续对话') >= 0,
        noChoiceHasEmptyActions: noChoice.indexOf('gpi-next-actions') >= 0,
        noChoiceKeepsNote: noChoice.indexOf('gpi-next-step') >= 0,
        askingKeepsAnswerButton: asking.indexOf('回答这个问题') >= 0,
        choicesStillRender: choices.indexOf('使用 ICU 死亡作为结局') >= 0,
      }}));
    """
    completed = run_node(
        node,
        script,
        "EasyICU 将继续执行规划。\n**下一步：**\n继续等待计划完成。",
        "要用哪个结局？",
        "好的。\n**下一步：**\n- 使用 ICU 死亡作为结局\n- 使用住院死亡",
        check=True,
    )

    assert json.loads(completed.stdout) == {
        "noChoiceHasContinue": False,
        # No affordance at all rather than an empty control row.
        "noChoiceHasEmptyActions": False,
        # The note itself still renders; it says what happens next.
        "noChoiceKeepsNote": True,
        # A direct question keeps its button: that label does carry meaning.
        "askingKeepsAnswerButton": True,
        "choicesStillRender": True,
    }
    assert "'继续对话'" not in owner


def test_every_assistant_turn_projects_its_next_step_block() -> None:
    """One screen carried seven "下一步" headings and one live card.

    Only the newest turn was projected, so older turns rendered their own block
    as raw markdown: four bullet lists that read as offers but could not be
    clicked, plus three that were really progress narration wearing the label
    of a next step.
    """

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    owner = _read("js/screens-guided-pi-next-actions.js")
    script = f"""
      global.window = {{ EU_LANG: 'zh' }};
      eval({_ESCAPE_OWNER!r});
      eval({owner!r});
      const N = window.EU_GUIDED_PI_NEXT_ACTIONS;
      const offer = N.project(process.argv[1]);
      const narration = N.project(process.argv[2]);
      console.log(JSON.stringify({{
        offerBody: N.bodyText(offer),
        offerPast: N.renderPast(offer, 'zh'),
        narrationBody: N.bodyText(narration),
        narrationLiveBody: N.bodyText(narration, {{ live: true }}),
        narrationLiveNote: N.render(narration, {{ language: 'zh' }}).includes('EasyICU 将继续执行规划'),
        narrationPast: N.renderPast(narration, 'zh'),
      }}));
    """
    completed = run_node(
        node,
        script,
        "好的。\n**下一步：**\n- 使用 ICU 死亡\n- 使用住院死亡",
        "已提交。\n**下一步：**\nEasyICU 将继续执行规划，并在审核闸门处暂停。",
        check=True,
    )
    out = json.loads(completed.stdout)

    # An earlier turn's offer becomes history, not a dead lookalike of the card.
    assert out["offerBody"] == "好的。"
    assert "当时提供的选项" in out["offerPast"]
    assert "is-past" in out["offerPast"]
    assert "<button" not in out["offerPast"]
    # Narration is not a next step at all: fold it back into ordinary prose.
    assert out["narrationBody"] == (
        "已提交。\n\nEasyICU 将继续执行规划，并在审核闸门处暂停。"
    )
    assert out["narrationPast"] == ""
    # On the newest turn the block renders its own note, so the body does not
    # repeat it (it used to print the same sentence twice).
    assert out["narrationLiveBody"] == "已提交。"
    assert out["narrationLiveNote"] is True

    shell = _read("js/screens-guided-pi.js")
    projection = shell[shell.index("const nextStep = row.role === 'assistant'"):]
    projection = projection[: projection.index("const messageActions")]
    assert "const interactive = Boolean(options && options.interactive);" in projection
    assert "nextOwner.renderPast(nextStep, window.EU_LANG)" in projection
    assert "nextOwner.bodyText(nextStep, { live: interactive && !options?.hostContinuation })" in projection
    assert "!options?.hostContinuation && typeof nextOwner.render === 'function'" in projection


def test_type_scale_lifts_the_small_end_of_the_copilot_ui() -> None:
    """The action card was the smallest text on screen at 11.5px.

    CJK glyphs need more size than Latin for the same legibility, and this is a
    card the reader has to act on. These lock the floor rather than every size.
    """

    pi_css = _read("css/guided-pi.css")
    study_css = _read("css/guided.css")
    projects_css = _read("css/guided-projects.css")

    assert ".gpi-next-step>p{margin:3px 0 0;color:var(--ink-3);font-size:var(--type-label)" in pi_css
    assert "font-size:11.5px" not in pi_css.split(".gpi-next-step")[1][:400]
    # The progress panel and conversation remain readable without tiny
    # governance copy leaking into ordinary product language.
    assert ".gd-aside-head .at{ font-size: 18px" in study_css
    aside_owner = _read("js/screens-guided-pi-aside.js")
    assert "Project authority" not in aside_owner
    assert "项目权威状态" not in aside_owner
    assert ".gd-sess .ss-time" in projects_css and "font:500 var(--type-meta)" in projects_css
    assert ".gpi-activity-kicker" in pi_css and "font:650 12.5px" in pi_css
    assert ".gpi-activity-elapsed" in pi_css and "font:500 13px" in pi_css
    # The transcript itself.
    assert ".gpi-text{white-space:pre-wrap;overflow-wrap:anywhere;font-size:16.5px" in pi_css


def test_guided_typography_uses_the_shared_readability_scale() -> None:
    tokens = _read("css/tokens.css")
    projects = _read("css/guided-projects.css")
    pi = _read("css/guided-pi.css")
    preview = _read("css/guided-pi-preview.css")
    literature = _read("css/guided-pi-literature.css")

    for token in (
        "--type-caption: 12.5px",
        "--type-meta: 13px",
        "--type-label: 14px",
        "--type-reading: 16px",
        "--leading-reading: 1.6",
    ):
        assert token in tokens
    assert ".gd-sess .ss-m" in projects and "font-size:var(--type-label)" in projects
    assert ".gd-rail-foot .btn.gd-data-workspace{font-size:13.5px}" in projects
    assert ".gpi-resource-list .gpi-resource-link{font-size:var(--type-label)}" in pi
    assert ".gpi-preview-provenance" in preview and "font-size:13.5px" in preview
    assert ".gpi-lit-card p" in literature and "font-size:var(--type-label)" in literature
    assert ".gpi-lit-card h4" in literature and "font-size:var(--type-reading)" in literature


def test_conversation_header_does_not_print_the_same_name_twice() -> None:
    owner = _read("js/screens-guided-pi-header.js")

    assert "return project || 'EasyICU';" in owner
    assert 'class="gpi-head-separator"' in owner
    assert "EASYICU COPILOT · ${esc(options.projectTitle)}" not in owner
    # The header squeezes the title to ellipsis on a 1280 laptop; keep the
    # full name reachable rather than unrecoverable.
    assert '<span class="gpi-title" title="${esc(options.sessionTitle)}">' in owner


def test_workflow_strip_leaves_the_stage_count_to_the_status_panel() -> None:
    """Three renderings of 3/7 on one screen; the pips already show position."""

    owner = _read("js/screens-guided-pi.js")
    aside_owner = _read("js/screens-guided-pi-aside.js")

    strip = owner[owner.index('<div class="gpi-workflow-meta">'):]
    strip = strip[: strip.index("</div>")]
    assert 'class="shell-sr-only"' in strip
    # The authoritative panel still states it in words.
    assert "stages complete" in aside_owner


def test_agent_handoff_receipt_is_forwarded_to_project_initialization() -> None:
    owner = _read("js/screens-guided-pi.js")
    project_owner = _read("js/screens-guided-pi-project.js")
    guided = _read("js/screens-guided.js")

    assert "binding_receipt: bindingReceipt || undefined" in project_owner
    assert "binding_receipt: project.binding_receipt || null" in owner
    assert (
        "study_context_id: guidedBinding.binding_receipt && guidedBinding.binding_receipt.study_context_id"
        in guided
    )
    assert (
        "study_context_revision: guidedBinding.binding_receipt && guidedBinding.binding_receipt.study_context_revision"
        in guided
    )


def test_agent_handoff_project_remains_visible_without_a_guided_folder() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    result = subprocess.run(
        [
            node,
            str(
                Path(__file__).resolve().parents[2]
                / "js"
                / "guided_project_handoff.test.js"
            ),
            str(STATIC / "js" / "product-labels.js"),
            str(STATIC / "js" / "screens-guided-projects.js"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout == (
        '{"bound":true,"unbound":true,"empty":true,"allProjects":true,"multiSelect":true,"collapsibleRail":true,"hostedRemovalKeepsFiles":true}'
    )
    guided = _read("js/screens-guided.js")
    project_owner = _read("js/screens-guided-projects.js")
    project_css = _read("css/guided-projects.css")
    pi_css = _read("css/guided-pi.css")
    preview_css = _read("css/guided-pi-preview.css")
    assert "loadGuidedDrafts({ limit: 100 })" in guided
    assert "rows.slice(0, 8)" not in project_owner
    assert "overflow-y:auto" in project_css
    assert "scrollbar-width:thin" in project_css
    assert "data-project-manage" in project_owner
    assert "data-select-all-projects" in project_owner
    assert "data-remove-selected-projects" in project_owner
    assert "selectedProjects(localDraftRows(), activeId)" in guided
    assert "trash_confirmation: trashProjectFolder ? row.id : null" in guided
    assert "data-project-rail-toggle" in project_owner
    assert "setProjectRailCollapsed" in project_owner
    assert "gd-project-rail-collapsed" in guided
    assert ".gd-rail-restore" in project_css
    assert ".gd-rail-collapse" in project_css
    assert ".gpi-" not in project_css
    assert ".gpi-setup-focus>.gd-rail" in pi_css
    assert ".gpi-setup-focus>.gd-rail-restore" in pi_css
    assert ".gpi-preview-open.gd-project-rail-collapsed" in preview_css


def test_guided_shell_supports_independent_left_and_right_panel_collapse() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    result = subprocess.run(
        [
            node,
            str(Path(__file__).resolve().parents[2] / "js" / "guided_side_panels.test.js"),
            str(STATIC / "js" / "screens-guided-panels.js"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout == '{"bilateralCollapse":true,"previewCanExpand":true}'
    index = _read("index.html")
    guided = _read("js/screens-guided.js")
    preview = _read("js/screens-guided-pi-preview.js")
    panel_css = _read("css/guided-panels.css")
    assert "screens-guided-panels.js?v=20260829-bilateral-collapse1" in index
    assert "guided-panels.css?v=20260918-audit3" in index
    assert "data-context-aside-toggle" in guided
    assert "guidedContextAsideClass()" in guided
    assert "gd-context-aside-collapsed" in _read("js/screens-guided-panels.js")
    assert "setContextAsideCollapsed(false, main)" in preview
    assert ".gd-project-rail-collapsed.gd-context-aside-collapsed" in panel_css
    assert ".gd-main.gd-context-aside-collapsed>.gd-aside{display:none}" in panel_css
    assert ".gd-aside-restore" in panel_css
    assert ".gd-aside-restore svg{transform:rotate(180deg)}" in panel_css
    assert ".gd-aside-collapse svg{transform:none}" in panel_css
    assert ".gpi-" not in panel_css
    assert ".gd-aside.gpi-preview-open>.gd-aside-collapse{display:none}" in _read("css/guided-pi-preview.css")
    assert ".gpi-" not in _read("css/guided-projects.css")
    project_css = _read("css/guided-projects.css")
    assert ".gd-rail-restore svg{transform:none}" in project_css
    assert ".gd-rail-collapse svg{transform:rotate(180deg)}" in project_css


def test_pi_css_is_route_owned_and_does_not_pollute_catch_all_files() -> None:
    owner = _read("css/guided-pi.css")
    preview_owner = _read("css/guided-pi-preview.css")
    literature_owner = _read("css/guided-pi-literature.css")
    demo_owner = _read("css/guided-pi-demo.css")
    assert ".gpi-panel" in owner
    assert ".gpi-activity" in owner
    assert ".gpi-activity-live" in owner
    assert ".gpi-activity-kicker" in owner
    assert ".gpi-activity-step-copy>span" in owner
    assert ".gpi-access-menu" in owner
    assert ".gpi-confirmation" in owner
    assert ".gpi-confirmation-resources>summary" in owner
    assert ".gpi-confirmation-resources>div" in owner
    assert ".gpi-grants" not in owner
    assert ".gpi-workflow ol{display:flex" in owner
    assert "pi-gui's MIT-licensed timeline-item/timeline.css" in owner
    assert ".gpi-research-start{max-width:900px" in owner
    assert ".gpi-starter-actions strong{font-size:15.5px" in owner
    assert ".gpi-message{max-width:860px" in owner
    assert (
        ".gpi-activity,.gpi-activity-live,.gpi-activity-running{max-width:860px"
        in owner
    )
    assert ".gpi-preview-aside" in preview_owner
    assert ".gpi-preview-frame" in preview_owner
    assert ".gpi-preview-code" in preview_owner
    assert ".gpi-preview-provenance" in preview_owner
    assert ".gpi-preview-recent" in preview_owner
    assert ".gpi-resource-list" in owner
    assert ".gpi-lit-card" in literature_owner
    assert ".gpi-lit-step" in literature_owner
    assert ".gpi-lit-history" in literature_owner
    assert ".gpi-lit-coverage" in literature_owner
    assert ".gpi-lit-reporting" in literature_owner
    assert ".gpi-demo-note" in demo_owner
    assert ".gpi-demo-footer" in demo_owner
    assert ".gpi-demo-artifact" not in demo_owner
    assert ".gpi-demo-reviewer" not in demo_owner
    assert "research-artifact preview" in preview_owner
    assert ".gpi-tool" not in owner
    assert "gpi-avatar" not in owner
    assert ".gd-conv.pi-active" in owner
    assert ".gd-main.threecol.gpi-setup-focus" in owner
    assert ".gd-main.threecol.gpi-setup-focus>.gd-rail" in owner
    assert ".gd-main.threecol.gpi-setup-focus>.gd-aside-restore{display:none}" in owner
    assert "!important" not in owner
    assert ":has(" not in owner
    for foreign in (".patient-", ".cohort-", ".crossdb-", ".settings-", ".idea-"):
        assert foreign not in owner
        assert foreign not in preview_owner
        assert foreign not in literature_owner
        assert foreign not in demo_owner
    for relative in (
        "css/app.css",
        "css/redesign.css",
        "css/guided.css",
        "css/tweaks.css",
    ):
        assert ".gpi-" not in _read(relative)


def test_guided_shell_readability_changes_stay_with_their_css_owners() -> None:
    pi_css = _read("css/guided-pi.css")
    starters = _read("js/screens-guided-pi-starters.js")
    projects_css = _read("css/guided-projects.css")
    study_css = _read("css/guided.css")
    catch_all = _read("css/redesign.css") + _read("css/tweaks.css")

    assert ".gpi-research-start h2" in pi_css and "font-size:28px" in pi_css
    assert ".gpi-compose-card" in pi_css and "width:min(900px,100%)" in pi_css
    assert ".gpi-compose textarea" in pi_css and "width:100%" in pi_css
    assert ".gpi-starter-actions button.primary" in pi_css
    assert "gpi-starter-browse" in starters
    assert ".gpi-starter-actions b{" not in pi_css
    assert ".gpi-head-overflow-menu" in pi_css
    assert ".gd-main.threecol.gpi-empty-session-focus>.gd-aside{display:none}" not in pi_css
    assert ".gpi-panel.gpi-empty-session .gpi-workflow{display:none}" in pi_css
    assert ".gpi-panel.gpi-empty-session .gpi-compose" not in pi_css
    assert ".gpi-panel.gpi-empty-session .gpi-log-start{flex:0" not in pi_css
    assert ".gd-sess .ss-t" in projects_css and "font-size:15.5px" in projects_css
    assert "grid-template-columns:var(--gd-project-rail-width,292px) minmax(0,1fr) var(--gd-context-aside-width,292px)" in projects_css
    assert ".gd-aside-head .at{ font-size: 18px" in study_css
    assert ".study-item .si-t{ font-size: 15px" in study_css
    assert ".gd-pipeline-disclosure" in study_css
    for selector in (".gpi-research-start", ".gd-sess .ss-t", ".study-item .si-t"):
        assert selector not in catch_all


def test_model_connection_setup_owns_the_temporary_focus_layout() -> None:
    owner = _read("js/screens-guided-pi.js")
    provider = _read("js/screens-guided-pi-provider.js")
    projects_css = _read("css/guided-projects.css")

    assert "main.classList.toggle('gpi-setup-focus', setupFocused)" in owner
    assert "CONNECT.pageRequired() || state.projectIssue" in owner
    assert "CONNECT.pageRequired() ? setupPanel()" in owner
    assert "Enter research workspace" in provider
    assert "进入研究工作区" in provider
    assert "data-gpi-connection-page" in provider
    assert "Choose a connection" in provider
    assert "Advanced settings" in provider
    assert "Open EasyICU from the local service to configure this connection" in provider
    assert "Fixed per conversation" not in provider
    assert "Local-first research workspace" not in provider
    # Runtime readiness codes are not listed on the connection page.
    assert "gpi-blocker" not in provider
    assert "previousConnectionTop === null ? 0 : previousConnectionTop" in owner
    assert "gpi-setup-focus" not in projects_css


def test_empty_research_session_prioritizes_the_conversation_entry() -> None:
    owner = _read("js/screens-guided-pi.js")
    projects_css = _read("css/guided-projects.css")
    workspace_css = "\n".join((
        _read("css/guided-pi-workspace.css"),
        _read("css/guided-pi-desktop.css"),
    ))

    view = _read("js/screens-guided-pi-session-view.js")
    assert "const emptyResearch = !workspace && !lightweight && !messages && !outcome" in view
    assert "gpi-empty-session'" in view
    assert "main.classList.toggle('gpi-empty-session-focus', emptySessionFocused)" in owner
    assert "state.messages.length === 0 && state.workflowReceipts.length === 0" in owner
    assert "api().loadCapabilities()" in owner
    assert "materialsInteractive: !emptySessionFocused" in owner
    assert "!RUN_OUTCOME.resultsAvailable(state.latestRun, state.workflow)" not in owner.split(
        "const emptySessionFocused =", 1
    )[1].split("const main =", 1)[0]
    navigation = _read("js/screens-guided-pi-session-navigation.js")
    start_entry = navigation.split("async function startEntry(options = {})", 1)[1].split(
        "async function stopMessage()", 1
    )[0]
    assert "if (preview && preview.close) preview.close();" in start_entry
    open_session = owner.split("async function openSession(", 1)[1].split(
        "async function switchMode(", 1
    )[0]
    assert "if (!sameSession && preview && preview.close) preview.close({ preserveLocation: preservePreviewLocation });" in open_session
    assert "gpi-workspace.gpi-empty-session-focus" in workspace_css
    assert "gpi-empty-session-focus:not(.gpi-preview-open):not(.gpi-source-open)>.gd-aside{display:none}" in workspace_css
    assert "max-width:1060px" in workspace_css
    assert "gpi-empty-session-focus" not in projects_css


def test_scientific_plan_review_has_a_readable_multidimensional_preview() -> None:
    renderer = _read("js/screens-agent-render.js")
    review_css = _read("css/agent-scientific-review.css")
    agent_css = _read("css/agent.css")
    index = _read("index.html")

    assert "scientific_plan_review.json" in renderer
    assert "function scientificPlanReviewView(payload)" in renderer
    assert "if (n === 'scientific_plan_review.json') return scientificPlanReviewView(p);" in renderer
    assert "Do this now" in renderer
    assert "No action needed now" in renderer
    assert "Methods references" in renderer
    assert "Raw scores, finding codes, and digest-bound details remain available in the JSON audit view." in renderer
    assert "Top-journal plan scorecard" not in renderer
    assert "literature_design_bindings" in renderer
    assert ".ag-science-review-hero" in review_css
    assert ".ag-science-current-question" in review_css
    assert ".ag-science-review-details" in review_css
    assert ".ag-science-lanes" in review_css
    assert ".ag-science-review" not in agent_css
    assert "css/agent-scientific-review.css?v=20260828-science-review3" in index
    assert "css/agent-plan.css?v=20261026-run-files1" in index
    confirmation_owner = _read("js/screens-guided-pi-confirmation.js")
    assert "plan_review_summary" in confirmation_owner
    assert "gpi-confirmation-review-status" in confirmation_owner
    assert "authorization_questions" in confirmation_owner
    assert "remediation_buckets" in confirmation_owner
    assert "const planConversation = planPreview && (" in confirmation_owner
    assert (
        "|| confirmation.code === 'plan_scientific_changes_required'"
        in confirmation_owner
    )
    assert "Generate revised candidate plan" in confirmation_owner
    assert "View the plan and references" in confirmation_owner
    assert "gpi-confirmation-scorecard" not in confirmation_owner
    assert "Scientific review ${review.score" not in confirmation_owner


def test_scientific_plan_review_defaults_to_actions_not_scores() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")
    payload = {
        "score": 68,
        "approval_allowed": False,
        "findings": [
            # A legacy endpoint finding without a route stays a Planner proposal.
            {"code": "OUTCOME_DEFINITION_UNRESOLVED", "requires_user_authorization": True},
            {
                "code": "ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED",
                "remediation_route": "study_authority_change",
                "requires_user_authorization": True,
            },
            {
                "code": "FIGURE_ROLE_COVERAGE_INCOMPLETE",
                "remediation_route": "agent_plan_revision",
            },
            {
                "code": "NOVELTY_NOT_ESTABLISHED",
                "remediation_route": "external_evidence",
            },
        ],
        "facts": {
            "literature_design_bindings": {
                "steps": [
                    {
                        "citations": [
                            {
                                "citation_key": "strobe",
                                "title": "STROBE statement",
                                "year": "2007",
                                "application": "Report the observational design clearly.",
                            }
                        ]
                    }
                ]
            }
        },
    }
    script = f"""
global.window = {{
  EU_HTML: {{
    esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'),
    escAttr: value => String(value ?? ''),
  }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView(
  'scientific_plan_review.json',
  {json.dumps(payload)},
));
"""
    result = run_node(node, script, check=True)
    html = result.stdout

    assert "EasyICU 需要修订这份候选计划" in html
    assert "现在只做这一步" not in html
    assert "在左侧对话中点击「回答第 1 项」" not in html
    assert "现在不需你处理" in html
    assert "可选查看" in html
    assert "Planner 将补全主要结局定义" in html
    assert "Planner 将提出敏感性分析" in html
    assert "补齐数据质量与分布图" in html
    assert "核对研究创新性" in html
    assert "原始评分、问题代码和摘要绑定细节仍保留在 JSON 审计视图中" in html
    assert "68 / 100" not in html
    assert "OUTCOME_DEFINITION_UNRESOLVED" not in html
    assert html.count("<details class=\"ag-science-review-details\"") == 2


def test_candidate_agent_plan_defaults_to_researcher_reading_order() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")
    payload = {
        "analysis_type": "data_quality_audit",
        "research_question": "ICU 患者的乳酸水平与院内死亡是否相关？",
        "display_labels": {"lact": "乳酸", "death": "院内死亡", "age": "年龄"},
        "endpoint": None,
        "robustness_specs": [],
        "rationale": "当前候选版需要补齐可执行结局与敏感性分析。",
        "design_selection": {
            "candidates": [
                {
                    "disposition": "selected",
                    "analysis_type": "data_quality_audit",
                    "decision_reason": "先核对数据可用性。",
                    "estimand": "描述测量覆盖。",
                    "time_zero": "ICU 入科。",
                    "observation_window": "待计划明确。",
                    "primary_method": "描述性审计。",
                    "supports": "支持数据可行性判断。",
                    "cannot_prove": "不能回答乳酸与死亡的关联。",
                    "required_variables": ["stay_id", "lact", "death", "age"],
                    "literature_citation_keys": ["strobe_2007"],
                }
            ]
        },
        "steps": [
            {
                "step_id": "cohort_accounting",
                "intent": "明确分析分母。",
                "expected_outputs": ["table:cohort_flow"],
            },
            {
                "step_id": "04_publication_figure_fallback",
                "method": "visualization",
                "intent": "Render a publication-ready overview " + ("x" * 300),
                "expected_outputs": ["figure:overview"],
            },
            {
                "step_id": "cohort_flow_figure",
                "method": "visualization",
                "intent": "Render the exact cohort-accounting table using its registered contract.",
                "expected_outputs": ["figure:cohort_flow"],
            },
        ],
    }
    script = f"""
global.window = {{
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
    html = run_node(node, script, check=True).stdout

    for text in (
        "研究计划",
        "设计选择",
        "这套设计能回答",
        "这套设计不能证明",
        "计划涉及的变量",
        "分析路径",
        "EasyICU 需要修订",
        "主要结局尚缺可执行定义",
        "敏感性分析方案尚未形成",
        "乳酸",
        "院内死亡",
        "队列流程",
        "研究概览图",
        "根据已登记的队列流程表绘制纳入与排除流程图",
        "已绑定 1 篇计划依据",
    ):
        assert text in html
    assert "data_quality_audit" not in html
    assert "cohort_accounting" not in html
    assert "04_publication_figure_fallback" not in html
    assert "Render a publication-ready overview" not in html
    assert "Render the exact cohort-accounting table" not in html
    assert "可读产物摘要" not in html
    assert "工作流步骤" not in html
    assert "strobe 2007" not in html


def test_plan_step_notes_never_assert_another_study_subject() -> None:
    """A step note must describe the method, not the study. Keying canned
    prose off step_id made every plan that reused a step id claim the same
    exposure and outcome, so a ventilation study rendered as a lactate study.
    The plan's own wording is authoritative; when it is not in the reader's
    language the note falls back to a variable-free method description and
    the original wording is kept verbatim next to it."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")

    payload = {
        "analysis_type": "association_study",
        "research_question": "机械通气时长与 ICU 转出去向的关系",
        "design_selection": {"candidates": [{"disposition": "selected"}]},
        "steps": [
            {"step_id": "measurement_audit", "method": "missing_data", "intent": "Audit ventilation-duration coverage.", "expected_outputs": ["table:m"]},
            {"step_id": "primary_adjusted_association", "method": "logistic", "intent": "Estimate the association.", "expected_outputs": ["table:p"]},
            {"step_id": "robustness_replay", "method": "robustness_sensitivity", "intent": "Replay.", "expected_outputs": ["table:r"]},
            {"step_id": "cohort_accounting", "method": "cohort_definition_and_attrition", "intent": "", "expected_outputs": ["table:cohort_flow"]},
        ],
    }
    script = f"""
global.window = {{
  EU_LANG: 'zh',
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
    html = run_node(node, script, check=True).stdout

    # no variable, outcome, score, or database from any other study appears
    for foreign in ("乳酸", "院内死亡", "lactate", "SOFA", "sepsis", "MIMIC", "eICU"):
        assert foreign not in html, foreign
    # method-family notes stand in, and they name no variable
    assert "检查本计划所需变量的测量覆盖与缺失情况" in html
    assert "按预先设定的调整变量估计校正后关联" in html
    assert "按预先规定的敏感性设定复核主要结论是否稳健" in html
    # a step with no stated intent still gets a true method description
    assert "统计纳入与排除的记录数，确定最终分析分母" in html
    # the plan's own wording is preserved, not discarded
    assert "计划原文" in html
    for stated in ("Audit ventilation-duration coverage.", "Estimate the association.", "Replay."):
        assert stated in html


def test_plan_reader_prefers_the_owner_compiled_phase() -> None:
    """The run phase is study semantics, so the reader reads the value the
    planning layer compiled (`planned_phase`, stamped by the Copilot artifact
    projection) instead of rebuilding it from method names. The local
    heuristic survives only for payloads that carry no compiled phase -- demo
    fixtures, hand-built previews, an artifact served by an older host."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")

    def stages(steps: list[dict]) -> dict[str, list[str]]:
        payload = {
            "research_question": "Q",
            "design_selection": {"candidates": [{"disposition": "selected"}]},
            "steps": steps,
        }
        script = f"""
global.window = {{
  EU_LANG: 'zh',
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
        html = run_node(node, script, check=True).stdout
        found: dict[str, list[str]] = {}
        for block in html.split('<li class="ag-plan-flow-stage is-')[1:]:
            found[block[: block.index('"')]] = re.findall(r"<b>(\d+)</b>", block)
        return found

    # every compiled phase maps to a stage
    compiled = stages([
        {"step_id": "a", "method": "x", "planned_phase": "cohort"},
        {"step_id": "b", "method": "x", "planned_phase": "data_check"},
        {"step_id": "c", "method": "x", "planned_phase": "analysis"},
        {"step_id": "d", "method": "x", "planned_phase": "robustness"},
        {"step_id": "e", "method": "x", "planned_phase": "reporting"},
        {"step_id": "f", "method": "x", "planned_phase": "support"},
    ])
    assert compiled == {
        "population": ["1"],
        "quality": ["2"],
        "primary": ["3"],
        "robustness": ["4"],
        "figure": ["5"],
        "support": ["6"],
    }

    # the compiled phase wins over both the method text and the role, because
    # the layer that compiled it saw more than either
    overridden = stages([
        {
            "step_id": "g",
            "method": "table_one_baseline_audit",
            "planned_analysis_role": "auxiliary",
            "planned_phase": "analysis",
        }
    ])
    assert overridden == {"primary": ["1"]}

    # no compiled phase: the local fallback still refuses to promote an
    # auxiliary step into a result
    legacy = stages([
        {
            "step_id": "h",
            "method": "descriptive_counts_of_exposure_outcome",
            "planned_analysis_role": "auxiliary",
        }
    ])
    assert legacy == {"support": ["1"]}

    # an unknown phase value is ignored rather than trusted blindly
    unknown = stages([
        {"step_id": "i", "method": "cohort_definition_and_attrition", "planned_phase": "nonsense"}
    ])
    assert unknown == {"population": ["1"]}


def test_plan_stage_placement_never_contradicts_the_planner_role() -> None:
    """Root-cause guard. Every contradiction found in this reader came from the
    same habit: the Web layer re-deriving study semantics from free text that
    the Planner had already compiled into a typed field. `planned_analysis_role`
    is Planner-owned and the pipeline gates on it (schema.py
    PlannedAnalysisRole), so the reader may never place a step somewhere the
    role denies. The role answers "which step carries the claim", not "which
    phase is this" - cohort building, data checks, and figures are all
    `auxiliary` - so the method heuristic resolves only that remaining
    question, and can never promote an auxiliary step into a result."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")

    def stages(steps: list[dict]) -> dict[str, list[str]]:
        payload = {
            "research_question": "Q",
            "design_selection": {"candidates": [{"disposition": "selected"}]},
            "steps": steps,
        }
        script = f"""
global.window = {{
  EU_LANG: 'zh',
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
        html = run_node(node, script, check=True).stdout
        found: dict[str, list[str]] = {}
        for block in html.split('<li class="ag-plan-flow-stage is-')[1:]:
            key = block[: block.index('"')]
            found[key] = re.findall(r"<b>(\d+)</b>", block)
        return found

    # the method text looks like a result, but the plan calls it auxiliary:
    # it must not be shown as the study's main analysis
    demoted = stages([
        {"step_id": "x", "method": "descriptive_counts_of_exposure_outcome", "planned_analysis_role": "auxiliary", "expected_outputs": ["table:a"]},
        {"step_id": "y", "method": "adjusted_association_model", "planned_analysis_role": "primary", "expected_outputs": ["table:b"]},
    ])
    assert demoted["support"] == ["1"]
    assert demoted["primary"] == ["2"]

    # the method text looks like a data check, but the plan calls it primary
    promoted = stages([
        {"step_id": "q", "method": "table_one_primary_result", "planned_analysis_role": "primary", "expected_outputs": ["table:c"]},
    ])
    assert promoted["primary"] == ["1"]
    assert "quality" not in promoted

    # a sensitivity step whose wording never says "sensitivity" still lands
    # in the robustness stage
    sensitivity = stages([
        {"step_id": "z", "method": "alternative_exposure_coding", "planned_analysis_role": "sensitivity", "expected_outputs": ["table:d"]},
    ])
    assert sensitivity["robustness"] == ["1"]

    # secondary results are results, not checks
    secondary = stages([
        {"step_id": "s", "method": "absolute_risk_context", "planned_analysis_role": "secondary", "expected_outputs": ["table:e"]},
    ])
    assert secondary["primary"] == ["1"]

    # plans that state no role (older runs, fixtures) still fold by method
    legacy = stages([
        {"step_id": "c", "method": "cohort_definition_and_attrition", "expected_outputs": ["table:cohort_flow"]},
        {"step_id": "p", "method": "descriptive_counts", "expected_outputs": ["table:e"]},
    ])
    assert legacy["population"] == ["1"]
    assert legacy["primary"] == ["2"]


def test_plan_stage_folding_holds_across_study_designs() -> None:
    """Stage assignment is method-driven, so designs the flow map was not
    built against still fold correctly: a survival study reaches the main
    analysis, and a descriptive study's counts step is its result, not a
    data check."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")

    def render(steps: list[dict]) -> str:
        payload = {
            "research_question": "Q",
            "design_selection": {"candidates": [{"disposition": "selected"}]},
            "steps": steps,
        }
        script = f"""
global.window = {{
  EU_LANG: 'zh',
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
        return run_node(node, script, check=True).stdout

    survival = render([
        {"step_id": "primary_survival", "method": "cox_proportional_hazards", "expected_outputs": ["table:hazard_ratios"]},
        {"step_id": "ph_sensitivity", "method": "proportional_hazards_sensitivity", "expected_outputs": ["table:ph"]},
        {"step_id": "km_figure", "method": "visualization", "expected_outputs": ["figure:km_plot"]},
    ])
    assert "时间结局分析" in survival
    assert "is-primary" in survival and "is-robustness" in survival and "is-figure" in survival

    prediction = render([
        {"step_id": "model_development", "method": "prediction_discrimination_calibration", "expected_outputs": ["table:auroc"]},
    ])
    assert "预测模型" in prediction
    assert "is-primary" in prediction

    # a counts-only study's distribution step is the result, not a data check
    descriptive = render([
        {"step_id": "prevalence", "method": "descriptive_counts", "expected_outputs": ["table:prevalence"]},
    ])
    assert "ag-plan-flow-stage is-primary" in descriptive
    assert "ag-plan-flow-stage is-quality" not in descriptive
    assert "描述性分布" in descriptive

    # ...but an audit that happens to be described as descriptive stays a check
    audit = render([
        {"step_id": "descriptive_quality_summary", "method": "measurement_audit", "expected_outputs": ["table:q"]},
    ])
    assert "ag-plan-flow-stage is-quality" in audit

    # an unmapped output key still tells the reader what kind of thing it is
    assert "图件 · km plot" in survival
    assert "结果表 · auroc" in prediction


def test_candidate_agent_plan_leads_with_a_stage_flow_map() -> None:
    """A generated plan is a flat list of typed steps (often 8-12). The reader
    must see the shape of the run before any prose, so the analysis-path
    section leads with a stage flow map and folds the per-step wording into a
    collapsed detail list. Stage assignment is method-driven and case-neutral."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")
    plan_css = _read("css/agent-plan.css")

    payload = {
        "analysis_type": "association_study",
        "research_question": "研究问题",
        "endpoint": {"name": "death", "kind": "binary"},
        "robustness_specs": [{"id": "complete_case"}],
        "design_selection": {"candidates": [{"disposition": "selected"}]},
        "steps": [
            {
                "step_id": "cohort_accounting",
                "method": "cohort_definition_and_attrition",
                "expected_outputs": ["artifact:analysis_cohort", "table:cohort_flow"],
            },
            {"step_id": "baseline_context", "method": "table_one", "expected_outputs": ["table:baseline_table"]},
            {
                "step_id": "measurement_quality",
                "method": "missing_data",
                "expected_outputs": ["table:measurement_process_audit", "table:measurement_missingness"],
            },
            {
                "step_id": "primary_landmark_association",
                "method": "signed_landmark_restricted_cubic_spline",
                "expected_outputs": [
                    "table:landmark_rcs_curve",
                    "table:landmark_rcs_contrasts",
                    "table:landmark_linear_sensitivity",
                    "table:landmark_adjusted_absolute_risk",
                    "table:landmark_population_flow",
                    "log:landmark_scientific_runtime_receipt",
                ],
            },
            {
                "step_id": "sensitivity_planner_proposed_exposure_rcs",
                "method": "restricted_cubic_spline_sensitivity",
                "expected_outputs": ["table:sensitivity_planner_proposed_exposure_rcs"],
            },
            {"step_id": "absolute_risk_context", "method": "absolute_risk_context", "expected_outputs": ["table:absolute_risk_context"]},
            {"step_id": "robustness_suite", "method": "robustness_sensitivity", "expected_outputs": ["table:robustness_summary"]},
            {"step_id": "robustness_suite_figure", "method": "visualization", "expected_outputs": ["figure:robustness_plot"]},
            {"step_id": "09_cohort_accounting_figure", "method": "visualization", "expected_outputs": ["figure:cohort_flow"]},
            {"step_id": "10_data_quality_figure", "method": "visualization", "expected_outputs": ["figure:data_quality"]},
        ],
    }
    script = f"""
global.window = {{
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
    html = run_node(node, script, check=True).stdout

    # the flow map replaces the flat list as the default reading surface
    assert '<ol class="ag-plan-flow">' in html
    assert "共 10 个步骤 · 5 个阶段" in html
    for stage in (
        "ag-plan-flow-stage is-population",
        "ag-plan-flow-stage is-quality",
        "ag-plan-flow-stage is-primary",
        "ag-plan-flow-stage is-robustness",
        "ag-plan-flow-stage is-figure",
    ):
        assert stage in html
    assert html.count('class="ag-plan-flow-stage') == 5
    # figure steps are stage 5 even though their ids mention the earlier stages
    assert html.index("is-robustness") < html.index("is-figure")
    # every step keeps a localized short title, none leaks an internal step id
    for title in (
        "队列与分母账本",
        "基线特征表",
        "测量覆盖与缺失审计",
        "主关联分析（landmark 起点）",
        # Without a bound variable the reader must not infer an exposure
        # from the historical internal step id.
        "敏感性分析 · 函数形式",
        "绝对风险背景",
        "稳健性复核",
        "稳健性分析图",
        "队列流程图",
        "数据质量图",
    ):
        assert title in html
    for internal in ("step_id", "robustness_suite_figure", "signed_landmark", "10_data_quality_figure"):
        assert internal not in html
    # per-step prose is preserved but folded away
    assert '<details class="ag-plan-step-detail">' in html
    assert "逐步说明 · 共 10 步" in html
    # long output rosters are capped instead of printed as one chain
    assert '<span class="is-more">+2</span>' in html
    # the whole plan is summarized before any prose
    assert '<div class="ag-plan-glance">' in html
    assert "个计划步骤" in html and "个阶段" in html
    # the default reader shows the plan shape before optional long-form detail
    assert html.index('分析流程') < html.index('计划涉及的变量')
    # the flow styles have one explicit owner
    for selector in (".ag-plan-flow", ".ag-plan-flow-stage", ".ag-plan-glance", ".ag-plan-step-detail"):
        assert selector in plan_css


def test_candidate_agent_plan_folds_long_recommendations_after_the_core_flow() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")
    plan_css = _read("css/agent-plan.css")
    payload = {
        "analysis_type": "association_study",
        "research_question": "Q",
        "endpoint": {"name": "outcome"},
        "robustness_specs": [{"id": "complete_case"}],
        "design_selection": {
            "candidates": [{
                "disposition": "selected",
                "reviewable_plan": [f"long recommendation {index}" for index in range(6)],
            }]
        },
        "steps": [{"step_id": "primary", "method": "adjusted_association_model"}],
    }
    script = f"""
global.window = {{
  EU_LANG: 'zh',
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
    html = run_node(node, script, check=True).stdout

    assert '<details class="ag-plan-recommendations">' in html
    assert "已记录的研究设定 · 6 项" in html
    assert html.index("分析流程") < html.index("已记录的研究设定 · 6 项")
    assert ".ag-plan-recommendations" in plan_css


def test_long_readable_artifacts_lead_with_a_section_index() -> None:
    """A readable artifact with many sections cannot be understood without
    scrolling it end to end, so the generic view leads with a section index."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")
    agent_css = _read("css/agent.css")
    plan_css = _read("css/agent-plan.css")

    payload = {
        "schema_version": "easyicu.web-pipeline-result-tables/1",
        "table_count": 3,
        "tables": [
            {"label": f"Result table {index}", "headers": ["a"], "rows": [["1"]]}
            for index in range(1, 4)
        ],
    }
    script = f"""
global.window = {{
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('result_tables.json', {json.dumps(payload)}));
"""
    html = run_node(node, script, check=True).stdout

    assert '<nav class="ag-artifact-contents"' in html
    assert "本产物共 4 个区块" in html
    assert html.index("ag-artifact-contents") < html.index("Result table 1")
    assert ".ag-artifact-contents" in agent_css
    assert ".ag-artifact-contents" not in plan_css


def test_candidate_plan_glosses_provider_prose_without_replacing_it() -> None:
    """Design-level fields carry the plan's own answers. The retired copy was
    keyed on the field NAME, so it asserted an ICU-stay time zero and a
    logistic primary method for every association plan - false for the
    landmark design this very payload describes. A gloss is now allowed only
    where it is derivable from `analysis_type` or from an unambiguous method
    token in the plan's own wording, and the wording is always kept beside
    it."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the executable renderer contract")
    renderer = _read("js/screens-agent-render.js")
    payload = {
        "analysis_type": "association_study",
        "research_question": "乳酸与院内死亡是否相关？",
        "endpoint": {"name": "death", "kind": "binary"},
        "robustness_specs": [{"id": "complete_case"}],
        "design_selection": {
            "candidates": [
                {
                    "disposition": "selected",
                    "analysis_type": "association_study",
                    "decision_reason": "Selected because it directly addresses the association question.",
                    "estimand": "The adjusted association between lactate and death.",
                    # a landmark start: the retired canned copy claimed an
                    # ICU-stay time zero for every association plan
                    "time_zero": "A prespecified 24-hour ICU landmark for each stay.",
                    "observation_window": "From the landmark through in-hospital discharge or death.",
                    "primary_method": "Covariate-adjusted logistic association model.",
                    "supports": "The strength and uncertainty of the association.",
                    "cannot_prove": "It cannot prove causality.",
                    "reviewable_plan": [
                        "纳入符合条件的 ICU 住院，以每次 ICU stay 为分析单位。",
                        "推荐先采用 ICU 入科后 24 小时内首次乳酸作为主要暴露，并把峰值乳酸作为敏感性分析。",
                        "主要结局定义为本次住院期间发生院内死亡。",
                        "采用多变量 Logistic 回归，调整预先指定的基线混杂因素。",
                        "先报告乳酸和协变量缺失率，再按预设规则进行完整病例与插补分析。",
                        "分析前检查样本量、死亡事件数、乳酸覆盖率和缺失情况。",
                    ],
                    "required_variables": [
                        "lact",
                        "death",
                        "age",
                        "sex",
                        "adm",
                        "hr",
                        "map",
                        "ph",
                        "crea",
                        "bili",
                    ],
                }
            ]
        },
        "steps": [
            {
                "step_id": "measurement_audit",
                "intent": "Audit measurement completeness.",
                "expected_outputs": ["table:measurement_audit"],
            },
            {
                "step_id": "primary_adjusted_model",
                "intent": "Estimate the adjusted association.",
                "expected_outputs": ["table:adjusted_association_estimates"],
            },
        ],
    }
    script = f"""
global.window = {{
  EU_LANG: 'zh',
  EU_HTML: {{ esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'), escAttr: value => String(value ?? '') }},
  t: (en, zh) => zh,
  icon: () => '',
}};
eval({json.dumps(renderer)});
process.stdout.write(window.AGENT_RENDER.artifactStructuredView('agent_plan.json', {json.dumps(payload)}));
"""
    html = run_node(node, script, check=True).stdout

    for text in (
        # rationale, time zero, and observation window have no derivable gloss,
        # so the plan's own wording stands alone rather than being invented
        "Selected because it directly addresses the association question.",
        "A prespecified 24-hour ICU landmark",
        # the method gloss summarizes the plan's own wording, and says so
        "计划写明的方法：多变量 Logistic 回归",
        "计划原文",
        "乳酸",
        "院内死亡",
        "入院类型",
        "心率",
        "平均动脉压",
        "血液酸碱度（pH）",
        "肌酐",
        "胆红素",
        # the step note describes the METHOD and names no variable; the
        # plan's own English wording is preserved verbatim beside it
        "检查本计划所需变量的测量覆盖与缺失情况",
        "计划原文",
        "Audit measurement completeness.",
        "变量可用性与缺失情况",
        "报告效应大小与不确定性",
        "校正后关联估计",
        "已记录的研究设定",
        "以下为本计划记录的研究设定",
        "暴露定义、时间窗与汇总方式",
        "推荐先采用 ICU 入科后 24 小时内首次乳酸作为主要暴露",
        "敏感性分析与数据可行性检查",
        "批准与执行状态请查看相应记录",
    ):
        assert text in html
    assert "Planner 尚未给出完整、可审阅的推荐方案" not in html
    # nothing asserts a time zero, observation window, or model family that
    # the plan did not itself state
    for invented in (
        "以每次 ICU 住院记录及该次住院中已记录的主要暴露测量作为研究起点",
        "从研究起点观察至本次住院结局被记录",
        "使用预先明确变量编码的多变量 Logistic 回归",
        "并同时报告校正后关联、绝对风险和稳健性分析",
    ):
        assert invented not in html
    for raw in ("lact</span>", "death</span>", "measurement audit", "strobe 2007"):
        assert raw not in html


def test_pi_chat_uses_a_scrolling_transcript_and_bottom_composer() -> None:
    owner = _read("css/guided-pi.css")
    assert ".gpi-panel{height:100%;min-height:0;display:flex" in owner
    assert "flex-direction:column;overflow:hidden" in owner
    assert ".gpi-log{flex:1 1 auto;min-height:0;overflow:auto" in owner
    assert ".gpi-compose{flex:0 0 auto" in owner
    assert ".gpi-compose-card{" in owner
    assert "border-radius:20px" in owner
    assert "grid-template-rows:auto auto minmax(0,1fr) auto auto" not in owner
    assert (
        ".gpi-text{white-space:pre-wrap;overflow-wrap:anywhere;font-size:16.5px" in owner
    )
    assert "font-size:16.5px;line-height:1.55" in owner


def test_pi_gui_adaptation_is_attributed_and_packaged() -> None:
    notice = _read("THIRD_PARTY_NOTICES.md")
    pyproject = (STATIC.parents[3] / "pyproject.toml").read_text(encoding="utf-8")
    assert "pi-gui" in notice
    assert "Copyright (c) 2026 Matthew Lam" in notice
    assert "eb9a7380705dffad36db3efa771ee825aafbef6f" in notice
    assert '"static/THIRD_PARTY_NOTICES.md"' in pyproject


def test_pi_css_has_balanced_comments_and_braces() -> None:
    for relative in (
        "css/guided-panels.css",
        "css/guided-pi.css",
        "css/guided-pi-preview.css",
        "css/guided-pi-workbench-preview.css",
        "css/guided-pi-literature.css",
        "css/guided-pi-source-adjustments.css",
        "css/guided-pi-demo.css",
        "css/guided-pi-demo-walkthrough.css",
    ):
        owner = _read(relative)
        assert owner.count("/*") == owner.count("*/")
        without_comments = re.sub(r"/\*.*?\*/", "", owner, flags=re.S)
        assert without_comments.count("{") == without_comments.count("}")


def test_pi_frontend_javascript_parses() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    for relative in (
        "js/screens-guided-panels.js",
        "js/screens-guided-pi-activity.js",
        "js/screens-guided-pi-provider.js",
        "js/screens-guided-pi.js",
        "js/screens-guided-pi-evidence-preview.js",
        "js/screens-guided-pi-preview.js",
        "js/screens-guided-pi-workbench-preview.js",
        "js/screens-guided-pi-literature.js",
        "js/screens-guided-pi-source-adjustments.js",
        "js/screens-guided-pi-skill-attach.js",
        "js/screens-guided-pi-mentions.js",
        "js/screens-guided-pi-search.js",
        "js/screens-guided-pi-usage.js",
        "js/screens-guided-pi-attention.js",
        "js/screens-guided-pi-review-items.js",
        "js/screens-guided-pi-markdown.js",
        "js/screens-guided-pi-next-actions.js",
        "js/screens-guided-pi-message-actions.js",
        "js/screens-guided-pi-demo.js",
        "js/screens-guided-pi-demo-trace.js",
        "js/screens-guided-pi-demo-walkthrough.js",
        "js/screens-guided-pi-replay.js",
    ):
        subprocess.run(
            [node, "--check", str(STATIC / relative)],
            check=True,
            capture_output=True,
            text=True,
        )


def test_pi_activity_owner_renders_safe_expanded_lifecycle_details() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-activity.js")
    script = f"""
      global.window = {{EU_LANG: 'en'}};
      eval({source!r});
      const activity = window.EU_GUIDED_PI_ACTIVITY.create({{
        tr: (en, _zh) => en,
        esc: value => String(value == null ? '' : value),
        iconHtml: () => '',
        resourceName: resource => resource && resource.name || '',
        resourceKey: resource => resource && resource.name || '',
        resourceButton: (resource, label) => '<button>' + (label || resource.name) + '</button>',
      }});
      const html = activity.render({{
        status: 'complete', expanded: true, startedAt: 1000, endedAt: 3500,
        steps: [
          {{kind: 'submitted', status: 'complete', startedAt: 900, endedAt: 950}},
          {{kind: 'agent', status: 'complete', startedAt: 950, endedAt: 1000}},
          {{kind: 'assistant', phase: 1, status: 'complete', publicChars: 8, startedAt: 1000, endedAt: 1500}},
          {{
            kind: 'tool', toolName: 'easyicu_read_project_file', status: 'complete',
            startedAt: 1500, endedAt: 2500, resource: {{name: 'plan.json'}},
            text: 'Loaded the governed project file.',
            arguments: 'secret-token', reasoning: 'secret-thought',
          }},
          {{kind: 'retry', status: 'complete', label: 'Plan contract retry', startedAt: 2500, endedAt: 2500}},
        ],
      }});
      const live = {{status: 'running', startedAt: Date.now() - 1200, steps: [
        {{kind: 'assistant', phase: 2, status: 'running', startedAt: Date.now() - 1200}},
      ]}};
      activity.appendPublicDelta(live, 'Visible public answer chunk');
      const failedHtml = activity.render({{
        status: 'error', expanded: false, startedAt: 1000, endedAt: 2000,
        steps: [{{kind: 'tool', toolName: 'easyicu_inspect_context', status: 'error'}}],
      }});
      const currentFailedHtml = activity.render({{
        status: 'error', expanded: true, startedAt: 1000, endedAt: 2000,
        steps: [{{kind: 'tool', toolName: 'easyicu_inspect_context', status: 'error'}}],
      }});
      const liveHtml = activity.render(live);
      const timelineHtml = activity.renderTimeline([
        {{role: 'user'}},
        {{role: 'activity', status: 'complete'}},
        {{role: 'assistant'}},
      ], row => '[' + row.role + ']');
      const turns = {{status: 'complete', startedAt: 1000, endedAt: 3000, steps: []}};
      activity.startTurn(turns, 1000); activity.finishTurn(turns, 1800);
      activity.startTurn(turns, 1900); activity.finishTurn(turns, 3000);
      const turnHtml = activity.render(turns);
      window.EU_LANG = 'zh';
      const zhActivity = window.EU_GUIDED_PI_ACTIVITY.create({{
        tr: (_en, zh) => zh,
        esc: value => String(value == null ? '' : value),
        iconHtml: () => '',
        resourceName: resource => resource && resource.name || '',
        resourceKey: resource => resource && resource.name || '',
        resourceButton: (resource, label) => '<button>' + (label || resource.name) + '</button>',
      }});
      const zhHtml = zhActivity.render({{
        status: 'complete', expanded: true, startedAt: 1000, endedAt: 2000,
        steps: [
          {{kind: 'tool', toolName: 'easyicu_inspect_context', status: 'complete', text: 'Loaded StudyContext revision 5.'}},
          {{kind: 'tool', toolName: 'easyicu_inspect_workflow', status: 'complete', text: '已读取科研流程。'}},
        ],
      }});
      process.stdout.write(JSON.stringify({{
        traces: html.includes('Show traces'),
        finishedTurnCollapses: !html.includes(' open>'),
        historicalFailureCollapses: !failedHtml.includes(' open>'),
        currentFailureCollapses: !currentFailedHtml.includes(' open>'),
        internalLifecycleHidden: !html.includes('Message submitted to EasyICU Copilot')
          && !html.includes('Copilot workflow started')
          && !html.includes('Public response phase 1 finished'),
        readTool: html.includes('Read project file · plan.json'),
        retryLabel: html.includes('Plan contract retry') && !html.includes('undefined'),
        stepDuration: !html.includes('0.5 s') && html.includes('1.0 s') && html.includes('<0.1 s'),
        totalDuration: html.includes('total 2.5 s'),
        runningLifecycleHidden: !liveHtml.includes('Streaming public response phase 2')
          && !liveHtml.includes('Visible public answer chunk')
          && liveHtml.includes('data-gpi-live-elapsed'),
        traceBeforeFinalAnswer: timelineHtml === '[user]<div class="gpi-turn-trace">[activity]</div>[assistant]',
        noZeroMs: !html.includes('0 ms') && !liveHtml.includes('0 ms'),
        hiddenOverlappingTurns: !turnHtml.includes('Model turn 1 finished') && !turnHtml.includes('Model turn 2 finished'),
        hostReceiptVisibleInEnglish: html.includes('Read project file') && !html.includes('Loaded the governed project file.'),
        mismatchedReceiptHiddenInChinese: !zhHtml.includes('Loaded StudyContext revision 5.')
          && zhHtml.includes('已读取科研流程'),
        privacyNotice: html.includes('tool arguments, credentials, and patient rows are never displayed'),
        leaked: html.includes('secret-token') || html.includes('secret-thought'),
      }}));
    """
    result = run_node(node, script, check=True)
    payload = json.loads(result.stdout)
    assert payload == {
        "traces": True,
        # A finished turn collapses; its summary already names the tools and
        # the duration. Failed details remain available by clicking the summary.
        "finishedTurnCollapses": True,
        "historicalFailureCollapses": True,
        "currentFailureCollapses": True,
        "internalLifecycleHidden": True,
        "readTool": True,
        "retryLabel": True,
        "stepDuration": True,
        "totalDuration": True,
        "runningLifecycleHidden": True,
        "traceBeforeFinalAnswer": True,
        "noZeroMs": True,
        "hiddenOverlappingTurns": True,
        "hostReceiptVisibleInEnglish": True,
        "mismatchedReceiptHiddenInChinese": True,
        "privacyNotice": True,
        "leaked": False,
    }


def test_pi_project_reopens_latest_session_and_replays_safe_lifecycle() -> None:
    owner = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    childjob_owner = _read("js/screens-guided-pi-childjob.js")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    activity_owner = _read("js/screens-guided-pi-activity.js")
    replay = _read("js/screens-guided-pi-replay.js")
    assert "state.session.active_message_job_id" in owner
    assert "watchJob(activeMessageJob)" in owner
    assert "preferredSessionId(state.sessions, remembered, '', uiLanguage())" in owner
    assert "preferredSessionId(state.sessions, '', next, uiLanguage())" in owner
    assert "loadPiCopilotSessions(100, projectId(), next)" in owner
    assert "replayOwner.preferredSessionId(matching, '', next, uiLanguage())" in owner
    assert "await openSession(existingSessionId)" in owner
    assert "session.last_turn_events" in replay
    assert "next_cursor" in replay
    assert "saved-activity-" in transcript_owner
    assert "const jobStarted = Date.parse(String(turn.started_at || ''))" in transcript_owner
    assert "const jobEnded = Date.parse(String(turn.ended_at || ''))" in transcript_owner
    assert "Math.max(jobEnded, lastEvent)" in transcript_owner
    assert "state.session.archived_child_jobs" in owner
    assert "archiveChildJob(jobId)" in owner
    assert "childJobPresentation" in replay
    assert "Analysis plan ready for review" in replay
    assert "activity.displayTitle" in childjob_owner
    assert "row.durationKnown === false" in activity_owner
    assert "data-gpi-presentation-pin" in events
    assert "pinPiCopilotPresentation" in owner
    assert "tool arguments, credentials, and patient rows are never displayed" in activity_owner


def test_child_job_handoff_reply_is_not_a_second_completed_message() -> None:
    """A governed background job has one visible lifecycle, not two."""

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({_ESCAPE_OWNER!r});
      eval({transcript_owner!r});
      const upsert = (activity, step) => {{
        const at = activity.steps.findIndex(row => row.id === step.id);
        if (at >= 0) activity.steps[at] = {{ ...activity.steps[at], ...step }};
        else activity.steps.push(step);
      }};
      const activity = {{
        focusLatest: rows => rows,
        startTurn: () => {{}}, finishTurn: () => {{}},
      }};
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        activity, upsertActivityStep: upsert,
        timeMs: value => Date.parse(value || '2026-08-28T09:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'analysis_running',
      }});
      const submittedTranscript = [
        {{ role: 'user', timestamp: '2026-08-28T09:00:00Z',
          content: [{{ type: 'text', text: '开始生成正式研究计划。' }}] }},
        {{ role: 'assistant', timestamp: '2026-08-28T09:00:00Z',
          content: [{{ type: 'tool_call', tool_call_id: 'call-plan', tool_name: 'easyicu_run' }}] }},
        {{ role: 'tool', timestamp: '2026-08-28T09:00:01Z',
          content: [{{ type: 'tool_result', tool_call_id: 'call-plan', tool_name: 'easyicu_run',
            code: 'easyicu_full_run_submitted', job_id: 'child-plan-1' }}] }},
        {{ role: 'assistant', timestamp: '2026-08-28T09:00:01Z',
          content: [{{ type: 'text', text: '已提交正式研究计划生成任务。\\n\\n**下一步：**继续等待计划完成。' }}] }},
      ];
      const submitted = owner.transcriptMessages({{
        transcript: submittedTranscript,
        replayTurns: [{{ status: 'done', events: [] }}, {{ status: 'done', events: [
          {{ type: 'tool_end', at: '2026-08-28T09:00:01Z',
             code: 'easyicu_full_run_submitted', job_id: 'child-plan-1' }},
        ] }}],
      }});
      const ordinary = owner.transcriptMessages({{
        transcript: [
          {{ role: 'user', timestamp: '2026-08-28T09:00:00Z',
            content: [{{ type: 'text', text: '请解释当前计划。' }}] }},
          {{ role: 'assistant', timestamp: '2026-08-28T09:00:01Z',
            content: [{{ type: 'text', text: '这是普通回答。' }}] }},
        ],
        replayTurns: [{{ status: 'done', events: [
          {{ type: 'tool_end', at: '2026-08-28T09:00:01Z',
             code: 'easyicu_plan_projected' }},
        ] }}],
      }});
      process.stdout.write(JSON.stringify({{
        submittedAssistant: submitted.filter(row => row.role === 'assistant').length,
        ordinaryAssistant: ordinary.filter(row => row.role === 'assistant').length,
      }}));
    """
    completed = run_node(node, script, check=True)

    assert json.loads(completed.stdout) == {
        "submittedAssistant": 0,
        "ordinaryAssistant": 1,
    }
    shell = _read("js/screens-guided-pi.js")
    assert "row.childJobHandoff = Boolean(state.childJobId)" in shell
    assert "if (row.childJobHandoff) return ''" in shell


def test_host_plan_action_reopens_as_system_receipt_with_bound_activity() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const upsert = (activity, step) => activity.steps.push(step);
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: upsert,
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'operator_plan_approval_required',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [{{
          job_id: 'host-plan-1', kind: 'host_action', action_code: 'generate_plan',
          child_job_id: 'child-plan-1', status: 'done',
          started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:03:00Z', events: [],
        }}],
        archived_child_jobs: [{{
          job_id: 'child-plan-1', status: 'done', run_id: 'run-plan-1', human_review_pending: true,
          artifact_refs: [
            {{kind: 'research_artifact', run_id: 'run-plan-1', artifact: 'agent_plan.json', sha256: 'plan-sha'}},
            {{kind: 'research_artifact', run_id: 'run-plan-1', artifact: 'scientific_plan_review.json', sha256: 'review-sha'}},
            {{kind: 'research_artifact', run_id: 'run-plan-1', artifact: 'literature_evidence.json', sha256: 'literature-sha'}},
          ],
        }}],
      }});
      process.stdout.write(JSON.stringify(rows.map(row => ({{
        role: row.role, text: row.text || '', childJobId: row.childJobId || '', status: row.status || '',
        artifacts: (row.resources || []).map(resource => resource.artifact),
      }}))));
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == [
        {"role": "activity", "text": "", "childJobId": "child-plan-1", "status": "complete", "artifacts": []},
        {
            "role": "assistant",
            "text": "计划已生成。可在下方打开完整计划、科学审阅和文献依据；分析尚未开始。",
            "childJobId": "",
            "status": "",
            "artifacts": [
                "agent_plan.json",
                "scientific_plan_review.json",
                "literature_evidence.json",
            ],
        },
    ]


def test_automatic_plan_action_reopens_as_system_activity_without_fake_user_turn() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: (activity, step) => activity.steps.push(step),
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'operator_plan_approval_required',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [{{
          job_id: 'host-auto-plan-1', kind: 'host_action', action_code: 'auto_generate_plan',
          child_job_id: 'child-plan-1', status: 'done',
          started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:03:00Z', events: [],
        }}],
        archived_child_jobs: [{{
          job_id: 'child-plan-1', status: 'done', run_id: 'run-plan-1',
          artifact_refs: [{{artifact: 'agent_plan.json', run_id: 'run-plan-1'}}],
        }}],
      }});
      process.stdout.write(JSON.stringify(rows.map(row => ({{
        role: row.role, text: row.text || '', childJobId: row.childJobId || '',
        hostActionCode: row.hostActionCode || '',
      }}))));
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == [
        {
            "role": "activity",
            "text": "",
            "childJobId": "child-plan-1",
            "hostActionCode": "",
        },
        {
            "role": "assistant",
            "text": (
                "EasyICU 已自动生成计划。可在下方打开完整计划、科学审阅和"
                "文献依据；分析尚未开始。"
            ),
            "childJobId": "",
            "hostActionCode": "auto_generate_plan",
        },
    ]


def test_blocked_plan_job_is_not_presented_as_a_generated_plan() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: (activity, step) => activity.steps.push(step),
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'failed_pipeline_requires_fresh_plan',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [{{
          job_id: 'host-plan-blocked', kind: 'host_action', action_code: 'generate_plan',
          child_job_id: 'child-plan-blocked', status: 'done',
          started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:01:00Z', events: [],
        }}],
        archived_child_jobs: [{{
          job_id: 'child-plan-blocked', status: 'done', gate_status: 'blocked',
          artifact_refs: [{{artifact: 'quality_gate.json'}}],
        }}],
      }});
      process.stdout.write(JSON.stringify(rows.map(row => ({{
        role: row.role, text: row.text || '', status: row.status || '',
      }}))));
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == [
        {"role": "activity", "text": "", "status": "error"},
        {
            "role": "assistant",
            "text": "研究计划未生成完成，请查看执行明细后重试。",
            "status": "",
        },
    ]


def test_a_plan_job_paused_on_a_design_choice_is_not_called_unfinished() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: (activity, step) => activity.steps.push(step),
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'failed_pipeline_requires_fresh_plan',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [{{
          job_id: 'host-plan-blocked', kind: 'host_action', action_code: 'generate_plan',
          child_job_id: 'child-plan-blocked', status: 'done',
          started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:01:00Z', events: [],
        }}],
        archived_child_jobs: [{{
          job_id: 'child-plan-blocked', status: 'done', gate_status: 'blocked',
          artifact_refs: [], plan_decision_pending: true,
        }}],
      }});
      process.stdout.write(JSON.stringify(rows.map(row => ({{
        role: row.role, text: row.text || '', status: row.status || '',
      }}))));
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == [
        {"role": "activity", "text": "", "status": "complete"},
        {
            "role": "assistant",
            "text": "规划停在一项需要你决定的设计选择上；你选择后，会按你的选择重新生成计划。",
            "status": "",
        },
    ]


def test_only_latest_successful_plan_action_is_projected_as_current_conversation() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: (activity, step) => activity.steps.push(step),
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'operator_plan_approval_required',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [
          {{ job_id: 'host-failed', kind: 'host_action', action_code: 'generate_plan',
             child_job_id: 'child-failed', status: 'failed',
             started_at: '2026-09-01T09:56:00Z', ended_at: '2026-09-01T09:59:00Z' }},
          {{ job_id: 'host-old', kind: 'host_action', action_code: 'generate_plan',
             child_job_id: 'child-old', status: 'done',
             started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:03:00Z' }},
          {{ job_id: 'review-old', kind: 'host_action', action_code: 'review_scientific_review',
             action_key: 'run_old:scientific_readiness.json', status: 'done',
             started_at: '2026-09-01T10:03:30Z', ended_at: '2026-09-01T10:03:30Z' }},
          {{ job_id: 'host-new', kind: 'host_action', action_code: 'generate_plan',
             child_job_id: 'child-new', status: 'done',
             started_at: '2026-09-01T10:04:00Z', ended_at: '2026-09-01T10:07:00Z' }},
        ],
        archived_child_jobs: [
          {{ job_id: 'child-failed', status: 'failed', run_id: 'run-failed',
             artifact_refs: [] }},
          {{ job_id: 'child-old', status: 'done', run_id: 'run_old', artifact_refs: [
             {{ artifact: 'agent_plan.json', run_id: 'run_old' }} ] }},
          {{ job_id: 'child-new', status: 'done', run_id: 'run_new', artifact_refs: [
             {{ artifact: 'agent_plan.json', run_id: 'run_new' }} ] }},
        ],
      }});
      process.stdout.write(JSON.stringify(rows.map(row => ({{
        role: row.role, id: row.id, childJobId: row.childJobId || '',
        runIds: (row.resources || []).map(resource => resource.run_id),
      }}))));
    """
    completed = run_node(node, script, check=True)
    rows = json.loads(completed.stdout)
    assert [row["role"] for row in rows] == ["activity", "assistant"]
    assert rows[0]["childJobId"] == "child-new"
    assert all("old" not in row["id"] for row in rows)


def test_only_latest_failed_plan_attempt_is_projected_before_first_success() -> None:
    """A broken first run is audit history, not a second visible question."""

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: (activity, step) => activity.steps.push(step),
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'failed_pipeline_requires_fresh_plan',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [
          {{job_id: 'plan-old', kind: 'host_action', action_code: 'generate_plan',
            child_job_id: 'child-old', status: 'failed',
            started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:01:00Z'}},
          {{job_id: 'plan-current', kind: 'host_action', action_code: 'generate_plan',
            child_job_id: 'child-current', status: 'failed',
            started_at: '2026-09-01T10:02:00Z', ended_at: '2026-09-01T10:03:00Z'}},
        ],
        archived_child_jobs: [
          {{job_id: 'child-old', kind: 'agent-run', status: 'failed', artifact_refs: []}},
          {{job_id: 'child-current', kind: 'agent-run', status: 'failed', artifact_refs: []}},
        ],
      }});
      process.stdout.write(JSON.stringify(rows.map(row => ({{
        role: row.role, id: row.id, childJobId: row.childJobId || '',
      }}))));
    """
    completed = run_node(node, script, check=True)
    rows = json.loads(completed.stdout)
    assert [row["role"] for row in rows] == ["activity", "assistant"]
    assert rows[0]["childJobId"] == "child-current"
    assert all("old" not in row["id"] for row in rows)


def test_repeated_workflow_attempts_are_coalesced_in_main_conversation() -> None:
    """Receipts retain retries; chat shows one current attempt per stage."""

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: (activity, step) => activity.steps.push(step),
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'failed_pipeline_execution_retry_available',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [
          {{job_id: 'prepare-old', kind: 'host_action', action_code: 'prepare_analysis_data',
            child_job_id: 'prepare-child-old', status: 'failed',
            started_at: '2026-09-01T10:00:00Z', ended_at: '2026-09-01T10:01:00Z'}},
          {{job_id: 'review-old', kind: 'host_action', action_code: 'review_prepared_data',
            status: 'done', started_at: '2026-09-01T10:01:30Z'}},
          {{job_id: 'prepare-current', kind: 'host_action', action_code: 'prepare_analysis_data',
            child_job_id: 'prepare-child-current', status: 'failed',
            started_at: '2026-09-01T10:02:00Z', ended_at: '2026-09-01T10:03:00Z'}},
          {{job_id: 'review-current', kind: 'host_action', action_code: 'review_prepared_data',
            status: 'done', started_at: '2026-09-01T10:03:30Z'}},
          {{job_id: 'execute-old', kind: 'host_action', action_code: 'execute_plan',
            child_job_id: 'execute-child-old', status: 'failed',
            started_at: '2026-09-01T10:04:00Z', ended_at: '2026-09-01T10:05:00Z'}},
          {{job_id: 'retry-current', kind: 'host_action', action_code: 'retry_analysis',
            child_job_id: 'retry-child-current', status: 'failed',
            started_at: '2026-09-01T10:06:00Z', ended_at: '2026-09-01T10:07:00Z'}},
        ],
        archived_child_jobs: [
          {{job_id: 'prepare-child-old', kind: 'agent-run', status: 'failed', artifact_refs: []}},
          {{job_id: 'prepare-child-current', kind: 'agent-run', status: 'failed', artifact_refs: []}},
          {{job_id: 'execute-child-old', kind: 'agent-run', status: 'failed', artifact_refs: []}},
          {{job_id: 'retry-child-current', kind: 'agent-run', status: 'failed', artifact_refs: []}},
        ],
      }});
      process.stdout.write(JSON.stringify({{
        childJobs: rows.filter(row => row.role === 'activity').map(row => row.childJobId),
        users: rows.filter(row => row.role === 'user').map(row => row.text),
        ids: rows.map(row => row.id),
      }}));
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload["childJobs"] == ["prepare-child-current", "retry-child-current"]
    assert payload["users"] == []  # Host receipts do not prove authored speech.
    assert all("old" not in row_id for row_id in payload["ids"])


def test_passive_review_receipts_do_not_generate_conversation_messages() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: session => session.replayTurns || [] }},
      }};
      eval({transcript_owner!r});
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        tr: (en, zh) => zh,
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: () => {{}},
        timeMs: value => Date.parse(value || '2026-09-01T10:00:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        modelErrorText: code => code,
        workflowActionCode: () => 'human_interpretation_required',
      }});
      const rows = owner.transcriptMessages({{
        transcript: [],
        replayTurns: [
          {{job_id: 'legacy-1', kind: 'host_action', action_code: 'review_results', action_key: 'run_results_1:all', status: 'done', started_at: '2026-09-01T10:00:00Z'}},
          {{job_id: 'legacy-2', kind: 'host_action', action_code: 'review_results', status: 'done', started_at: '2026-09-01T10:01:00Z'}},
          {{job_id: 'tables', kind: 'host_action', action_code: 'review_result_tables', action_key: 'run_results_1:result_tables.json', status: 'done', started_at: '2026-09-01T10:02:00Z'}},
          {{job_id: 'figures', kind: 'host_action', action_code: 'review_figures', action_key: 'run_results_1:figure_gallery.json', status: 'done', started_at: '2026-09-01T10:03:00Z'}},
          {{job_id: 'article', kind: 'host_action', action_code: 'review_manuscript', action_key: 'run_results_1:manuscript_provenance.json', status: 'done', started_at: '2026-09-01T10:04:00Z'}},
          {{job_id: 'science', kind: 'host_action', action_code: 'review_scientific_review', action_key: 'run_results_1:scientific_readiness.json', status: 'done', started_at: '2026-09-01T10:05:00Z'}},
        ],
        archived_child_jobs: [{{
          job_id: 'analysis-job', run_id: 'run_results_1', status: 'done',
          analysis_results_available: true, analysis_validated: true, numeric_verified: true,
          artifact_refs: [
            'result_tables.json', 'figure_gallery.json', 'manuscript_provenance.json',
            'evidence_ledger.json', 'scientific_readiness.json',
          ].map(artifact => ({{kind: 'research_artifact', run_id: 'run_results_1', artifact, sha256: artifact + '-sha'}})),
        }}],
      }});
      process.stdout.write(JSON.stringify({{
        users: rows.filter(row => row.role === 'user').map(row => row.text),
        evidence: rows.filter(row => row.role === 'assistant').map(row => ({{
          action: row.hostActionCode,
          artifacts: (row.resources || []).map(resource => resource.artifact),
        }})),
      }}));
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == {
        "users": [],
        "evidence": [],
    }


def test_provider_failure_after_successful_tool_preserves_the_tool_receipt() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    script = f"""
      global.window = {{
        EU_GUIDED_PI_REPLAY: {{ lifecycleTurns: () => [] }},
      }};
      eval({transcript_owner!r});
      const upsert = (activity, step) => {{
        const at = activity.steps.findIndex(row => row.id === step.id);
        if (at >= 0) activity.steps[at] = {{ ...activity.steps[at], ...step }};
        else activity.steps.push(step);
      }};
      const owner = window.EU_GUIDED_PI_TRANSCRIPT.create({{
        activity: {{ focusLatest: rows => rows, startTurn: () => {{}}, finishTurn: () => {{}} }},
        upsertActivityStep: upsert,
        timeMs: value => Date.parse(value || '2026-09-01T02:04:00Z'),
        resourceKey: resource => JSON.stringify(resource || null),
        activityHasCompletedAction: activity => Boolean(activity && activity.steps.some(
          step => step.kind === 'tool' && step.status === 'complete'
            && !/^easyicu_(inspect|list)_/.test(String(step.toolName || '')),
        )),
        modelErrorText: (_code, completedAction) => completedAction
          ? 'tool-completed-final-explanation-failed'
          : 'no-tool-completed',
        workflowActionCode: () => '',
      }});
      const projected = owner.transcriptMessages({{ transcript: [
        {{ role: 'user', timestamp: '2026-09-01T02:04:00Z',
          content: [{{type: 'text', text: '继续 Idea Mining'}}] }},
        {{ role: 'assistant', timestamp: '2026-09-01T02:04:01Z',
          content: [{{type: 'tool_call', tool_call_id: 'idea-1', tool_name: 'easyicu_mine_ideas'}}] }},
        {{ role: 'tool', timestamp: '2026-09-01T02:04:02Z', content: [{{
          type: 'tool_result', tool_call_id: 'idea-1', tool_name: 'easyicu_mine_ideas',
          is_error: false, code: 'easyicu_idea_mined', owner: 'easyicu.webserver.ideas.mining',
        }}] }},
        {{ role: 'assistant', timestamp: '2026-09-01T02:04:03Z', content: [],
          error_code: 'pi_model_provider_unavailable' }},
      ] }});
      const assistant = projected.find(row => row.role === 'assistant');
      console.log(assistant.text);
    """
    completed = run_node(node, script, check=True)

    assert completed.stdout.strip() == "tool-completed-final-explanation-failed"
    shell = _read("js/screens-guided-pi.js")
    assert "MODULES.require('errorText')" in shell
    assert "本轮已有工具结果" in _read("js/screens-guided-pi-error-text.js")
    assert "activityHasCompletedAction(activeActivity(true))" in shell
    # The latest reply keeps its choices unless a reply or a still-running
    # turn follows it; a finished host receipt recorded later does not.
    assert (
        "timeline.slice().reverse().find(row => row.role === 'assistant'\n"
        "        || (row.role === 'activity' && row.status === 'running'));"
        in shell
    )


def test_pi_project_restore_does_not_let_an_empty_session_hide_history() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-replay.js")
    script = f"""
      global.window = {{}};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      const choose = window.EU_GUIDED_PI_REPLAY.preferredSessionId;
      const sessions = [
        {{ session_id: 'empty-new', agent_mode: 'workspace', language: 'en', message_count: 0, last_message_job_id: null }},
        {{ session_id: 'workspace-history', agent_mode: 'workspace', language: 'en', message_count: 0, history_turn_count: 2, last_message_job_id: 'job-1', data_source_authorization: {{ status: 'confirmed' }} }},
        {{ session_id: 'research-shallow-pending', agent_mode: 'research', language: 'en', message_count: 4, history_turn_count: 1, last_message_job_id: 'job-new', data_source_authorization: {{ status: 'pending' }} }},
        {{ session_id: 'research-history', agent_mode: 'research', language: 'en', message_count: 0, history_turn_count: 5, last_message_job_id: 'job-2', data_source_authorization: {{ status: 'confirmed' }} }},
        {{ session_id: 'research-history-zh', agent_mode: 'research', language: 'zh', message_count: 4, last_message_job_id: 'job-3' }},
      ];
      console.log(choose(sessions, 'empty-new'));
      console.log(choose(sessions, 'workspace-history'));
      console.log(choose(sessions, ''));
      console.log(choose([sessions[0]], 'empty-new'));
      console.log(choose(sessions, '', 'workspace'));
      console.log(choose(sessions, '', 'research'));
      console.log(choose(sessions, 'empty-new', 'workspace'));
      console.log(choose(sessions, 'research-shallow-pending', 'research', 'en'));
      console.log(choose(sessions, 'research-history-zh', 'research', 'en'));
      console.log(choose(sessions, '', 'research', 'zh'));
    """
    completed = run_node(node, script, check=True)

    assert completed.stdout.splitlines() == [
        "research-history",
        "workspace-history",
        "research-history",
        "empty-new",
        "workspace-history",
        "research-history",
        "workspace-history",
        "research-history",
        "research-history",
        "research-history-zh",
    ]


def test_pi_project_and_session_are_addressable_in_the_browser_url() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    project_owner = _read("js/screens-guided-pi-project.js")
    shell = _read("js/screens-guided-pi.js")
    guided = _read("js/screens-guided.js")
    script = f"""
      global.window = {{
        location: {{ href: 'http://127.0.0.1:8765/?ui=idea#guided' }},
        history: {{ replaceState(_a, _b, value) {{
          window.location.href = new URL(value, window.location.href).href;
        }} }},
      }};
      eval({project_owner!r});
      const owner = window.EasyICU.guidedPi.require('project');
      owner.syncLocation('project-a', 'session-a');
      console.log(owner.requestedProjectId());
      console.log(owner.requestedSessionId('project-a'));
      console.log(owner.requestedSessionId('project-b'));
      console.log(window.location.href);
    """
    completed = run_node(node, script, check=True)

    rows = completed.stdout.splitlines()
    assert rows[:3] == ["project-a", "session-a", ""]
    assert "pi_project=project-a" in rows[3]
    assert "pi_session=session-a" in rows[3]
    assert "requestedSessionId(expectedProjectId)" in shell and "require('project')" in guided
    assert "requestedProjectId()" in guided and "EU_GUIDED_PI_PROJECT" not in guided


def test_pi_conversation_language_is_bound_to_the_active_ui_locale() -> None:
    owner = _read("js/screens-guided-pi.js")
    replay = _read("js/screens-guided-pi-replay.js")
    assert "function sessionMatchesUiLanguage" in owner
    assert "state.sessions.filter(sessionMatchesUiLanguage)" in owner
    assert "easyicu_pi_copilot_session:' + encodeURIComponent(projectId()) + ':' + uiLanguage()" in owner
    assert "window.addEventListener('easyicu:languagechange', handleLanguageChange)" in owner
    assert "if (!sessionMatchesUiLanguage(payload && payload.session))" in owner
    assert "if (!sessionMatchesUiLanguage(state.session))" in owner
    assert "requestedLanguage" in replay
    assert "(!language || sessionLanguage === language)" in replay


def test_data_package_opens_in_a_route_owned_read_only_workbench() -> None:
    preview = _read("js/screens-guided-pi-preview.js")
    workbench = _read("js/screens-guided-pi-workbench-preview.js")
    css = _read("css/guided-pi-workbench-preview.css")
    assert 'data-gpi-preview-mode="workbench"' in preview
    assert "guidedPi.declare('workbenchPreview'" in workbench
    assert "data-gpi-wb-query" in workbench
    assert "data-gpi-wb-status" in workbench
    assert "typed proposal" in workbench
    assert "effect estimates" in workbench
    assert "数据源已准备" in workbench
    assert "非空覆盖不等于临床定义已验证" in workbench
    assert "计划变量" in workbench
    assert "批准后才会执行" in workbench
    assert "计划直接输入的非空覆盖" in workbench
    assert "全部分析记录均有值" in workbench
    assert "有空白记录，需按变量定义判断是否缺失。" in workbench
    assert ".gpi-wb" in css
    assert ".gpi-wb-pending" in css
    assert ".gpi-wb-coverage-chart" in css
    assert ".patient-" not in css
    assert ".cohort-" not in css
    assert ".crossdb-" not in css


def test_complete_research_demo_is_natural_truthful_and_clickable() -> None:
    """The walkthrough reads as one ordinary research conversation.

    A clinical question, the plan to confirm, the answer in the registered
    run's own numbers (rounded for display) with its figure, and the next
    questions; the governance record is one folded block, not a defensive
    exchange about whether the demo failed.
    """

    demo = _read("js/screens-guided-pi-demo.js")
    pi_owner = _read("js/screens-guided-pi.js")
    session_view = _read("js/screens-guided-pi-session-view.js")
    aside_owner = _read("js/screens-guided-pi-aside.js")
    resource_owner = _read("js/screens-guided-pi-resources.js")
    preview = _read("js/screens-guided-pi-preview.js")
    assert "入 ICU 后 24 小时内出现实验性 SOFA-2 脓毒症表型的比例有多高" in demo
    assert "我拟定了一份 6 步的描述性分析计划，开始分析前请你确认" in demo
    # The plan is approved with the review control, never by a chat message.
    assert "已确认方案：「确认方案并准备数据」" in demo
    assert "在对话里打字不会批准计划" in demo
    assert "批准这份计划，开始分析。" not in demo
    assert "if (row.role === 'demo_action')" in session_view
    assert "33,997 个（35.99%）在入 ICU 后 24 小时内出现实验性 SOFA-2 脓毒症表型" in demo
    assert "有表型组 13.18%（4,480/33,997），无表型组 8.25%（4,986/60,461）" in demo
    assert "这是未调整的描述性比较，不能说明因果" in demo
    assert "第 6/6 步：数据质量图" in demo
    assert "在调整年龄和性别后，这个表型与院内死亡的关联还成立吗？" in demo
    assert "没有做新颖性检索和独立科学审阅，所以没有生成临床论文" in demo
    # Nothing in the walkthrough argues about whether the demo failed.
    assert "这是否意味着 Demo 失败" not in demo
    assert "临床稿件是另一项交付物" not in demo
    # Registered values keep their provenance; the display rounds them.
    assert "33,997 / 94,458 (35.99%)" in demo
    assert "4,986 / 60,461 (8.25%)" in demo
    assert "4,480 / 33,997 (13.18%)" in demo
    assert "35.991658" not in demo
    assert "run_20260815T061842_5049c6" in demo
    assert "bounded_reviewer_projection_from_registered_run" in demo
    assert "reportable: false" in demo
    assert "publication_authorized: false" in demo
    assert "kind: 'demo_artifact'" in demo
    assert "title: item ? item.title : name" in demo
    assert "resource.kind === 'demo_artifact'" in resource_owner
    assert "resource.title || label(resource)" in resource_owner
    assert "value.kind === 'demo_artifact'" in preview
    assert "Reviewer demonstration complete · Engineering evidence" in preview
    assert "Demo file · Read-only" in preview
    assert "safe.kind !== 'demo_artifact'" in preview
    # The demo's own verdict records stay; the hand-written stand-ins for the
    # run's files are gone in favour of the run's own published files.
    for fixture in ("descriptive_results.json", "authority_verdict.json"):
        assert fixture in demo
    for retired in ("reviewer_protocol.json", "applicability_audit.json", "execution_receipt.json"):
        assert retired not in demo
    for standard_artifact in (
        "run_context.json",
        "cohort_summary.json",
        "quality_gate.json",
        "agent_plan.json",
        "literature_evidence.json",
        "scientific_plan_review.json",
        "scientific_readiness.json",
        "manuscript_draft.json",
        "figure_gallery.json",
        "result_tables.json",
        "source_run_manifest.json",
        "evidence_ledger.json",
    ):
        assert standard_artifact in demo
    assert "打开审稿人报告" in demo
    # The plan, its six steps and their citations are the run's own files.
    assert "RUN_FILES_URL = 'assets/demo/run-files/'" in demo
    assert "step_id: '" not in demo
    # The walkthrough is an ordinary research workflow whose manuscript stage
    # stays open, and it opens on the run's figures.
    assert "kind: 'research_workflow_demo'" in demo
    assert "required_stage_count: 8" in demo
    assert "completed_required_stages: 7" in demo
    assert "['manuscript', 'blocked', 'manuscript_withheld_by_design']" in demo
    assert "primaryDocument: () => artifactResource('figure_gallery.json'" in demo
    assert "assets/demo/sofa2-phenotype-mortality.png" in demo
    assert "followUps, resultHtml, figureCaption, originalFigureLink, studyReportLink, FIGURE_URL, governanceHtml, shelfResources" in demo
    # The record says what the run recorded: one plan draft passed, and the
    # answer's numbers come from the result tables (no manuscript numeric check ran).
    assert "计划草案第 1 版通过合同检查：共 6 个步骤" in demo
    assert "第 2 版" not in demo
    assert "every number checked" not in demo
    assert "回答里的数字都取自结果表" in demo
    # The measurement audit is the run's own result table, not a demo stand-in.
    assert "10.02% 是死亡事件比例" not in demo
    assert "preview.open(primary" in pi_owner
    assert "demo.resultHtml({ tr, esc, button })" in session_view
    assert "walkthrough.panelHtml({ messageHtml, workflowHtml, iconHtml, button" in session_view
    assert "一个研究问题的完整流程" in session_view
    assert "gpi-demo-reviewer" not in pi_owner
    assert "reviewer_dossier_complete" in aside_owner
    assert "manuscript_withheld_by_design" in aside_owner
    assert "Workflow demo" in aside_owner
    assert "demo.shelfResources()" in aside_owner
    assert "operator_plan_approved" in aside_owner
    assert "validated_analysis_complete" in aside_owner
    assert "validated_analysis_ready" in aside_owner
    assert "approved_plan_setup_receipt" in aside_owner
    assert "interpretation_complete" in aside_owner
    assert "evidence_bound_interpretation_ready" in aside_owner
    assert "manuscript_draft_ready_for_review" in aside_owner
    assert "human_review_required" in aside_owner


def test_reviewer_demo_keeps_the_manuscript_open_without_upgrading_authority() -> (
    None
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-demo.js")
    script = f"""
      global.window = {{ EU_LANG: 'en' }};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      const demo = window.EU_GUIDED_PI_DEMO;
      const workflow = demo.workflow();
      const verdict = demo.artifact('authority_verdict.json');
      const results = demo.artifact('descriptive_results.json');
      console.log(JSON.stringify({{
        completed: workflow.completed_required_stages,
        required: workflow.required_stage_count,
        statuses: workflow.stages.map(stage => stage.status),
        verdict: verdict.status,
        reportable: verdict.reportable,
        publicationAuthorized: verdict.publication_authorized,
        result: results.metrics[2].value,
        primary: demo.primaryDocument().artifact,
      }}));
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    assert payload == {
        "completed": 7,
        "required": 8,
        "statuses": ["complete"] * 7 + ["blocked"],
        "verdict": "reviewer_demo_complete",
        "reportable": False,
        "publicationAuthorized": False,
        "result": "4,986 / 60,461 (8.25%)",
        "primary": "figure_gallery.json",
    }


def test_reviewer_demo_lifecycle_exposes_only_resolvable_standard_artifacts() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-demo.js")
    script = f"""
      global.window = {{ EU_LANG: 'en' }};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      const demo = window.EU_GUIDED_PI_DEMO;
      const messages = demo.messages();
      const activities = messages.filter(message => message.role === 'activity');
      const resources = [];
      messages.forEach(message => {{
        (message.resources || []).forEach(resource => resources.push(resource));
        (message.steps || []).forEach(step => {{
          if (step.resource) resources.push(step.resource);
          (step.resources || []).forEach(resource => resources.push(resource));
        }});
      }});
      const standard = [
        'run_context.json', 'cohort_summary.json', 'quality_gate.json',
        'agent_plan.json', 'literature_evidence.json',
        'scientific_plan_review.json', 'scientific_readiness.json',
        'manuscript_draft.json', 'figure_gallery.json', 'result_tables.json',
        'source_run_manifest.json', 'evidence_ledger.json',
      ];
      const artifacts = resources
        .filter(resource => resource.kind === 'demo_artifact')
        .map(resource => resource.artifact);
      console.log(JSON.stringify({{
        activityCount: activities.length,
        stepCount: activities.reduce((count, activity) => count + activity.steps.length, 0),
        namedRows: activities.every(activity => activity.steps.every(step => step.kind === 'pipeline' && step.step === 'plan_step' && step.label)),
        assistantReplies: messages.filter(message => message.role === 'assistant').length,
        userMessages: messages.filter(message => message.role === 'user').length,
        hostControls: messages.filter(message => message.role === 'demo_action').length,
        missingStandard: standard.filter(name => !artifacts.includes(name)),
        unresolved: artifacts.filter(name => !demo.hasArtifact(name)),
        runFiles: standard.every(name => demo.artifact(name).run_file === true),
      }}));
    """
    completed = run_node(node, script, check=True)
    payload = json.loads(completed.stdout)
    # Every trace row is a named step that stays its own row; every standard
    # record is reachable from the conversation.
    assert payload == {
        "activityCount": 4,
        "stepCount": 15,
        "namedRows": True,
        "assistantReplies": 2,
        "userMessages": 1,
        "hostControls": 1,
        "missingStandard": [],
        "unresolved": [],
        "runFiles": True,
    }


def test_reviewer_demo_run_files_are_the_source_runs_own_files() -> None:
    # The demo opens its source run's own files through the same views as any
    # run; tools/build_demo_run_files.py publishes them with their digests.
    folder = STATIC / "assets" / "demo" / "run-files"
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    files = {name: json.loads((folder / name).read_text(encoding="utf-8")) for name in index}
    for name, row in index.items():
        published = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        assert published == row["published_sha256"], name
        assert "credential_fingerprint" not in (folder / name).read_text(encoding="utf-8")
    assert len(files["agent_plan.json"]["steps"]) == 6
    assert len(files["quality_gate.json"]["gate"]["checks"]) == 7
    assert len(files["figure_gallery.json"]["figures"]) == 3
    names = " ".join(str(table.get("name", "")) for table in files["result_tables.json"]["tables"])
    assert "exposure_outcome_distribution" in names and "missingness" in names
    assert files["cohort_summary.json"]["cohort"]["target_outcome"] == "death"
    assert "17938396" in [row.get("pmid") for row in files["literature_evidence.json"]["citations"]]
    ledger = {row["name"]: row["sha256"] for row in files["evidence_ledger.json"]["artifacts"]}
    for name, row in index.items():
        if row["ledger_verified"]:
            assert ledger[name] == row["source_sha256"], name


def test_guided_copilot_does_not_expose_benchmark_specific_navigation() -> None:
    guided_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((STATIC / "js").glob("screens-guided*.js"))
    )

    assert "Canonical9" not in guided_sources
    assert "打开 Canonical9 九题独立对话" not in guided_sources


def test_pi_messages_project_governed_tool_artifacts_beside_the_answer() -> None:
    owner = _read("js/screens-guided-pi.js")
    transcript_owner = _read("js/screens-guided-pi-transcript.js")
    # Ranking and de-duplicating one message's artifacts is resource-identity
    # work: it uses the same key that de-duplicates them, so it lives with the
    # resource owner rather than inline in the screen shell.
    resource_owner = _read("js/screens-guided-pi-resources.js")
    css = _read("css/guided-pi.css")

    assert "turnResources" in transcript_owner
    assert "currentTurnResources" in owner
    assert "gpi-message-resources" in resource_owner
    assert "renderForMessage" in resource_owner
    assert "resource.conversation_label" in resource_owner
    assert "hostActionResources" in transcript_owner
    assert "hostJobProgressSteps" in transcript_owner
    assert "visual_qa" in transcript_owner
    assert "figure regeneration" in transcript_owner
    assert "RESOURCE_OWNER.renderForMessage(messageView, 8)" in owner
    assert "data-gpi-run-outcome-data" in resource_owner
    assert "打开数据可视化" in resource_owner
    assert "result_tables.json" in resource_owner
    assert "figure_gallery.json" in resource_owner
    assert "result_tables.json" not in owner
    assert ".gpi-message-resources" in css


def test_workspace_resource_button_preserves_checked_preview_digest() -> None:
    owner = _read("js/screens-guided-pi-resources.js")

    assert (
        "resource.snapshot_sha256 || resource.review_sha256 || resource.checked_sha256 || resource.sha256"
        in owner
    )
    assert "checked_sha256: element.dataset.gpiResourceCheckedDigest" in owner
    assert "checked_sha256: element.dataset.gpiResourceDigest" not in owner
    assert "element.dataset.gpiResourceKind === 'webpage' ? element.dataset.gpiResourceDigest" not in owner
    assert 'data-gpi-resource-entry-mode="${esc(resource.entry_mode || \'\')}"' in owner
    assert "entry_mode: element.dataset.gpiResourceEntryMode" in owner


def test_complete_research_demo_reuses_the_unchanged_agent_figure() -> None:
    figure = STATIC / "assets" / "demo" / "e1-publication-figure.png"
    assert figure.is_file()
    assert figure.stat().st_size == 93_214
    assert hashlib.sha256(figure.read_bytes()).hexdigest() == (
        "34a46b54558a6f08cc02434a6958558ecb8077abd59db78713ef8f9dd4172e4b"
    )


def test_reviewer_demo_reuses_the_web_renderer_and_hydrates_registered_figures() -> (
    None
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-demo.js")
    preview = _read("js/screens-guided-pi-preview.js")
    assert "demo.renderArtifact" not in preview
    assert "renderer.artifactStructuredView(state.resource.artifact" in preview
    assert "guidedPi.require('literature')" in preview
    assert "Demo file · Read-only" in preview
    script = f"""
      global.window = {{ EU_LANG: 'en' }};
      const requested = [];
      global.fetch = async url => {{
        requested.push(url);
        return {{ ok: true, json: async () => ({{
          schema_version: 'easyicu.web-pipeline-figure-gallery/1',
          figures: [{{ data_url: 'data:image/png;base64,AAAA' }}, {{ data_url: 'data:image/png;base64,BBBB' }}],
        }}) }};
      }};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      window.EU_GUIDED_PI_DEMO.previewArtifact('figure_gallery.json').then(item => {{
        console.log(JSON.stringify({{
          count: item.figures.length,
          images: item.figures.map(figure => figure.data_url),
          schema: item.schema_version,
          requested,
        }}));
      }});
    """
    completed = run_node(node, script, check=True)
    assert json.loads(completed.stdout) == {
        "count": 2,
        "images": ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
        "schema": "easyicu.web-pipeline-figure-gallery/1",
        "requested": ["assets/demo/run-files/figure_gallery.json?v=20261026-run-files1"],
    }


def test_research_artifact_renderer_rejects_attribute_xss_and_non_png_data_urls() -> (
    None
):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    subprocess.run(
        [
            node,
            str(
                Path(__file__).resolve().parents[2] / "js" / "agent_render_security.test.js"
            ),
            str(STATIC / "js" / "screens-agent-render.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_evidence_bound_manuscript_reader_stays_in_its_preview_owner() -> None:
    renderer = _read("js/screens-agent-report-reader.js")
    preview = _read("js/screens-guided-pi-preview.js")
    evidence_preview = _read("js/screens-guided-pi-evidence-preview.js")
    styles = _read("css/guided-pi-preview.css")

    assert "manuscriptProvenanceView" in renderer
    assert "manuscript_provenance.json" in _read("js/screens-agent-render.js")
    assert "data-gpi-claim" in renderer
    assert "data-gpi-evidence-open" in renderer
    assert "Open result evidence preview" in renderer
    assert "source_json_pointer" in renderer
    assert "related_artifacts" in renderer
    assert "data-gpi-claim-panel" in preview
    assert "data-gpi-claim-close" in preview
    assert "data-gpi-evidence-audit" in preview
    assert "showClaimLineage" in preview
    assert "loadPiCopilotResearchEvidence" in preview
    assert "data-gpi-evidence-tab" in preview
    assert "patient_level_rows_withheld" in evidence_preview
    assert "Code is displayed, never executed" not in evidence_preview  # C33: no repeated boundary footer
    assert "Registered source record" in evidence_preview
    assert "Registry digest verified" in evidence_preview
    assert "Reproduction path" in evidence_preview
    assert "Full file audit" in evidence_preview
    assert "Code that generated this record" in evidence_preview
    assert "Continue to upstream run provenance" in evidence_preview
    assert "data-gpi-evidence-open" in evidence_preview
    assert "field-to-line span" in evidence_preview
    assert ".gpi-bound-number" in styles
    assert ".gpi-claim-drawer" in styles
    assert ".gpi-manuscript-layout.has-claim-drawer" in styles
    assert ".gpi-evidence-code" in styles
    assert ".gpi-evidence-record" in styles
    assert ".gpi-evidence-path" in styles
    assert ".gpi-evidence-audit-details" in styles
    assert ".gpi-evidence-lineage-link" in styles
    assert ".gpi-evidence-authority" in styles
    for unrelated in ("css/app.css", "css/tweaks.css"):
        assert ".gpi-bound-number" not in _read(unrelated)


def test_evidence_preview_renderer_escapes_code_json_and_table_content() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    subprocess.run(
        [
            node,
            str(
                STATIC.parents[3] / "tests" / "js" / "evidence_preview_security.test.js"
            ),
            str(STATIC / "js" / "screens-guided-pi-modules.js"),
            str(STATIC / "js" / "screens-guided-pi-evidence-preview.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_technical_report_has_a_dedicated_safe_preview_owner() -> None:
    report = _read("js/screens-guided-pi-technical-report.js")
    preview = _read("js/screens-guided-pi-preview.js")
    resources = _read("js/screens-guided-pi-resources.js")
    run_outcome = _read("js/screens-guided-pi-run-outcome.js")
    confirmation = _read("js/screens-guided-pi-confirmation.js")
    styles = _read("css/guided-pi-technical-report.css")

    assert "easyicu.web-technical-report/1" in report
    assert "no estimate is recalculated here" in report
    assert "data-gpi-evidence-open" in report
    assert "data-gpi-report-artifact" in report
    assert "research_report" in preview
    assert "guidedPi.require('technicalReport')" in preview
    assert "research_report" in resources
    assert "View technical analysis report" in run_outcome
    assert "Preview technical analysis report" in confirmation
    assert ".gpi-tech-report" in styles
    assert ".gpi-tech-effect" in styles
    for unrelated in ("css/app.css", "css/tweaks.css", "css/guided-pi-preview.css"):
        assert ".gpi-tech-report" not in _read(unrelated)

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    subprocess.run(
        [
            node,
            str(STATIC.parents[3] / "tests" / "js" / "technical_report_security.test.js"),
            str(STATIC / "js" / "screens-guided-pi-modules.js"),
            str(STATIC / "js" / "screens-guided-pi-technical-report.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_e2_full_and_article_reports_have_dedicated_safe_owners() -> None:
    analysis = _read("js/screens-guided-pi-analysis-report.js")
    article = _read("js/screens-guided-pi-article-report.js")
    preview = _read("js/screens-guided-pi-preview.js")
    confirmation = _read("js/screens-guided-pi-confirmation.js")
    renderer = _read("js/screens-agent-render.js")
    analysis_css = _read("css/guided-pi-analysis-report.css")
    article_css = _read("css/guided-pi-article-report.css")

    assert "easyicu.web-full-analysis-report/1" in analysis
    assert "Result interpretation" in analysis
    assert "data-gpi-evidence-open" in analysis
    assert "guidedPi.declare('articleReport'" in article
    assert "full_analysis_report.json" in preview
    assert "article_report.json" in preview
    assert "Preview complete analysis report" in confirmation
    assert "Preview article report with figures" in confirmation
    assert "gpi-article-figure-insert" in _read("js/screens-agent-report-reader.js")
    assert ".gpi-analysis-report" in analysis_css
    assert ".gpi-article-figure-insert" in article_css
    for unrelated in ("css/app.css", "css/tweaks.css", "css/guided-pi-preview.css"):
        assert ".gpi-analysis-report" not in _read(unrelated)
        assert ".gpi-article-figure-insert" not in _read(unrelated)

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    subprocess.run(
        [
            node,
            str(STATIC.parents[3] / "tests" / "js" / "e2_reports_security.test.js"),
            str(STATIC / "js" / "screens-guided-pi-modules.js"),
            str(STATIC / "js" / "screens-guided-pi-analysis-report.js"),
            str(STATIC / "js" / "screens-guided-pi-article-report.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_system_validation_document_has_a_distinct_guided_preview_owner() -> None:
    preview = _read("js/screens-guided-pi-preview.js")
    guided = _read("js/screens-guided-pi.js")
    renderer = _read("js/screens-agent-render.js")

    assert "system_validation_document" in preview
    assert "system_validation_report\\.(html|pdf)" in preview
    assert "Reviewer demonstration complete · Engineering evidence" in preview
    # The preferred-artifact order that puts this report first moved to the
    # resource owner with the rest of message-resource ranking.
    assert "system_validation_report.html" in _read(
        "js/screens-guided-pi-resources.js"
    )
    assert "system_validation_report.json" in renderer
    assert "kind: 'demo_document'" in preview
    assert "/assets/demo/${state.resource.artifact}" in preview
    assert "system-validation-report.html" in _read("js/screens-guided-pi-demo.js")
    report_html = (
        STATIC / "assets" / "demo" / "system-validation-report.html"
    ).read_text(encoding="utf-8")
    report_pdf = (
        STATIC / "assets" / "demo" / "system-validation-report.pdf"
    ).read_bytes()
    assert "NOT A CLINICAL MANUSCRIPT" in report_html
    assert "REVIEWER DEMONSTRATION COMPLETE" in report_html
    assert "WITHHELD AS DESIGNED" in report_html
    assert report_html.count("data:image/png;base64") == 3
    assert "/Users/" not in report_html
    assert "/Volumes/" not in report_html
    assert report_pdf.startswith(b"%PDF-")
    assert b"/Marked true" in report_pdf
    assert b"/StructTreeRoot" in report_pdf
    for unrelated in (
        "js/app.js",
        "js/tweaks.js",
        "js/screens-guided-pi-replay.js",
    ):
        assert "system_validation_document" not in _read(unrelated)


def test_literature_renderer_escapes_metadata_and_rejects_unsafe_links() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-literature.js")
    script = f"""
      global.window = {{ EU_LANG: 'en' }};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      const html = window.EU_GUIDED_PI_LITERATURE.renderArtifact({{
        search: {{ search_conducted: true }},
        citations: [{{ key: 'safe_key', title: '<img src=x onerror=alert(1)>',
          source_url: 'javascript:alert(1)', relevance: '<script>alert(2)</script>' }},
          {{ key: 'linked_key', title: 'Linked design paper',
             source_url: 'https://pubmed.ncbi.nlm.nih.gov/12345/' }}],
        plan_step_count: 1,
        mapped_step_count: 1,
        step_citation_map: [{{ step_id: 'primary', intent: 'Primary analysis',
          citation_keys: ['linked_key'] }}],
      }});
      console.log(html);
    """
    completed = run_node(node, script, check=True)
    assert "<img" not in completed.stdout
    assert "<script>" not in completed.stdout
    assert 'href="javascript:' not in completed.stdout
    assert "&lt;img" in completed.stdout
    assert 'href="https://pubmed.ncbi.nlm.nih.gov/12345/"' in completed.stdout
    assert 'rel="noopener noreferrer"' in completed.stdout


def test_literature_reader_labels_old_evidence_when_plan_revision_failed() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-literature.js")
    script = f"""
      global.window = {{ EU_LANG: 'zh' }};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      const html = window.EU_GUIDED_PI_LITERATURE.renderArtifact({{
        run_id: 'run_old',
        direct_comparator_count: 0,
        search: {{ search_conducted: true, prisma: {{identified: 8, screened: 8}} }},
        citations: [],
        step_citation_map: [],
      }}, {{
        runId: 'run_old',
        currentRunId: 'run_old',
        nextActionCode: 'failed_pipeline_requires_fresh_plan',
        failedJob: {{
          kind: 'agent-run', status: 'failed',
          progress: [{{step: 'planning', current: 4, total: 4}}],
        }},
      }});
      console.log(html);
    """
    completed = run_node(node, script, check=True)
    html = completed.stdout
    assert "上一版计划快照 · 修订版未生成成功" in html
    assert "4 版草案" not in html
    assert "只是历史记录，不是当前结论" in html
    assert "research_pipeline_plan_contract_exhausted" not in html


def test_literature_reader_translates_plan_bindings_for_chinese_readers() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = _read("js/screens-guided-pi-literature.js")
    script = f"""
      global.window = {{ EU_LANG: 'zh' }};
      eval({_ESCAPE_OWNER!r});
      eval({source!r});
      const html = window.EU_GUIDED_PI_LITERATURE.renderArtifact({{
        direct_comparator_count: 1,
        direct_comparator_keys: ['lactate_icu'],
        search: {{ search_conducted: true, prisma: {{identified: 2, screened: 2}} }},
        citations: [{{ key: 'lactate_icu', title: 'ICU lactate and mortality', year: '2023',
          screening: {{population_match: true, exposure_match: true, outcome_match: true,
            design_excerpt_available: true, publication_type_eligible: true}} }}],
        step_citation_map: [{{ intent: 'nonlinear lactate functional form', citation_bindings: [{{
          key: 'durrleman_splines_1989', title: 'Flexible regression models with cubic splines',
          application: 'Use restricted cubic splines for nonlinear exposure modeling',
          design_elements: ['modeling'],
        }}] }}],
      }});
      console.log(html);
    """
    completed = run_node(node, script, check=True)
    html = completed.stdout
    assert "检验乳酸与死亡是否为非线性关系" not in html
    assert "统计方法依据" in html
    assert "用于计划（待核对）：" in html
    assert "nonlinear lactate functional form" not in html
    assert "Use restricted cubic splines" in html


def test_assistant_message_renderer_makes_https_citations_clickable_and_safe() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    literature = _read("js/screens-guided-pi-literature.js")
    markdown = _read("js/screens-guided-pi-markdown.js")
    script = f"""
      global.window = {{ EU_LANG: 'en' }};
      eval({_ESCAPE_OWNER!r});
      eval({literature!r});
      eval({markdown!r});
      console.log(window.EU_GUIDED_PI_MARKDOWN.render(
        '[PMID: 26903338](https://pubmed.ncbi.nlm.nih.gov/26903338/)\\n' +
        '[unsafe](javascript:alert(1)) **strong** *journal* <script>alert(2)</script>'
      ));
    """
    completed = run_node(node, script, check=True)
    assert 'href="https://pubmed.ncbi.nlm.nih.gov/26903338/"' in completed.stdout
    assert 'target="_blank"' in completed.stdout
    assert 'rel="noopener noreferrer"' in completed.stdout
    assert 'href="javascript:' not in completed.stdout
    assert "<script>" not in completed.stdout
    assert "&lt;script&gt;" in completed.stdout
    assert "<strong>strong</strong>" in completed.stdout
    assert "<em>journal</em>" in completed.stdout


def test_literature_preview_hides_execution_steps_and_explains_scientific_use() -> None:
    literature_owner = _read("js/screens-guided-pi-literature.js")

    assert "文献按用途分组" in literature_owner
    assert "变量、特征与协变量依据" in literature_owner
    assert "统计方法依据" in literature_owner
    assert "研究问题直接相关" in literature_owner
    assert "当前研究人群、研究因素和结局" in literature_owner
    assert "乳酸和死亡结局" not in literature_owner
    assert "把乳酸作为研究因素" not in literature_owner
    assert "用于计划" in literature_owner
    assert "为什么显示" not in literature_owner
    assert "目前 0 篇通过筛选" not in literature_owner
    assert "辅助执行或呈现步骤" not in literature_owner
    assert "planned_analysis_role" not in literature_owner.split(
        "function planMap(payload)", 1
    )[1].split("function articleGroup", 1)[0]


def test_literature_preview_renders_unsearched_bundle_without_zero_result_claim() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-literature.js")
    script = f"""
      global.window = {{ EU_LANG: 'zh' }};
      eval({_ESCAPE_OWNER!r});
      eval({owner!r});
      const html = window.EU_GUIDED_PI_LITERATURE.renderArtifact({{
        research_question: '乳酸与院内死亡',
        search: {{ search_conducted: false }},
        citations: [],
        direct_comparator_keys: [],
      }});
      console.log(html);
    """
    completed = run_node(node, script, check=True)

    assert "尚未执行针对这个问题的文献检索" in completed.stdout
    assert "目前还没有文献绑定到这份计划" in completed.stdout
    assert "本次检索暂无文章通过筛选" not in completed.stdout


def test_literature_preview_receives_current_workflow_status_from_guided_owner() -> None:
    guided = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    preview = _read("js/screens-guided-pi-preview.js")
    confirmation = _read("js/screens-guided-pi-confirmation.js")

    assert "function previewWorkflowContext()" in guided
    assert "preview.setWorkflowContext(previewWorkflowContext())" in guided
    assert "openResource(RESOURCE_OWNER.fromButton(resource))" in events
    assert "descriptor, projectId(), previewWorkflowContext()" in events
    assert "state.workflow.active_job = (payload && payload.active_job) || { present: false }" in guided
    assert "setWorkflowContext" in preview
    assert "literature.renderArtifact(state.payload || {}, {" in preview
    assert "runId: state.resource.run_id" in preview
    assert "计划生成未完成" in confirmation
    assert "分析尚未开始" in confirmation


def test_guided_analysis_outcome_stays_visible_after_refresh() -> None:
    guided = _read("js/screens-guided-pi.js")
    events = _read("js/screens-guided-pi-events.js")
    plan_actions = _read("js/screens-guided-pi-plan-actions.js")
    childjob = _read("js/screens-guided-pi-childjob.js")
    replay = _read("js/screens-guided-pi-replay.js")
    owner = _read("js/screens-guided-pi-run-outcome.js")
    index = _read("index.html")

    assert "state.latestRun = payload && payload.latest_run" in guided
    assert "RUN_OUTCOME.render(state.latestRun, state.workflow)" in guided
    assert "analysis_results_available" in replay
    assert "分析已完成；完整质量审阅尚未通过" in replay
    # The card leads with the run's answer; its status says what review remains.
    assert "tr('Analysis complete', '分析已完成')" in owner
    assert "结果待审阅 · 论文尚未完成审阅" in owner
    assert "ANSWER.render(latestRun)" in owner
    assert "result_tables.json" in owner
    assert "figure_gallery.json" in owner
    assert "latestRun.figure_count === 0" in owner
    assert "本次分析未登记图件；请先查看结果表" in owner
    assert "manuscript_provenance.json" in owner
    assert "review_result_tables" in events
    assert "review_figures" in events
    assert "review_manuscript" in events
    assert "review_scientific_review" in events
    assert "data-gpi-run-outcome-data" in owner
    assert "完整产物与审计" not in owner
    assert "EasyICU 数据可视化" in owner
    assert "resource.snapshot_sha256" in owner
    assert "data-gpi-run-outcome-retry" in owner
    assert "analysis_validation_retry_available" in owner
    assert "恢复稿件与证据校验" in owner
    assert "easyicu_full_run_report_resume_submitted" in plan_actions
    assert "正在恢复稿件与证据校验" in childjob
    assert "preparePiCopilotDataWorkbenchSnapshot" in owner
    assert "RUN_OUTCOME.openData(previewAnalysisData)" in events
    assert "['report_only', 'restore'].includes(reason)" in events
    assert "previewApprovedPlanDataPackage, confirmWorkflowAction,\n      retryFailedExecution," in events
    assert "previewApprovedPlanDataPackage, confirmWorkflowAction,\n    retryFailedExecution," in guided
    assert "screens-guided-pi-run-outcome.js" in index
    assert "guided-pi-run-outcome.css" in index


def test_guided_analysis_reports_fallback_to_registered_result_tables() -> None:
    summary = _read("js/screens-guided-pi-result-summary.js")
    analysis = _read("js/screens-guided-pi-analysis-report.js")
    technical = _read("js/screens-guided-pi-technical-report.js")
    index = _read("index.html")

    assert "figureCount > 0" in analysis
    assert "figureCount > 0" in technical

    assert "guidedPi.declare('resultSummary'" in summary
    assert "overall_outcome.risk_pct" in summary
    assert "all_requested_inputs" not in summary
    assert "complete.*(case|model)" in summary
    assert "result_tables.json" in analysis
    assert "registeredSummary.claims" in analysis
    assert "result_tables.json" in technical
    assert "registeredSummary.claims" in technical
    assert "screens-guided-pi-result-summary.js" in index


def test_result_summary_uses_primary_population_flow_not_joint_missingness() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    summary = _read("js/screens-guided-pi-result-summary.js")
    payload = {
        "tables": [
            {
                "name": "analytic_denominators.csv",
                "headers": ["analysis_set", "n_complete"],
                "rows": [["all_requested_inputs", "31"]],
            },
            {
                "name": "audit_summary.csv",
                "headers": ["stage", "n"],
                "rows": [
                    ["universe_or_cohort", "94458"],
                    ["concepts_audited", "4"],
                    ["structural_no_source_concepts", "0"],
                ],
            },
            {
                "name": "landmark_population_flow.csv",
                "headers": ["stage", "n", "excluded_from_previous", "population_rule"],
                "rows": [
                    ["source_cohort", "100", "0", "source"],
                    ["alive_at_landmark", "80", "20", "alive"],
                    ["complete_case_model_population", "60", "20", "complete"],
                ],
            },
        ]
    }
    script = f"""
      global.window = {{}};
      eval({summary!r});
      const result = window.EU_GUIDED_PI_RESULT_SUMMARY.summarize({json.dumps(payload)});
      process.stdout.write(JSON.stringify(result.claims));
    """
    completed = run_node(node, script, check=True)
    claims = {
        row["source_field"]: row["canonical_value"]
        for row in json.loads(completed.stdout)
    }
    assert claims["cohort.n_stays"] == 100
    assert claims["n_total"] == 80
    assert claims["n_complete_case"] == 60


def test_result_summary_uses_cohort_ledger_when_audit_summary_has_generic_stage_n() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    summary = _read("js/screens-guided-pi-result-summary.js")
    payload = {
        "tables": [
            {
                "name": "cohort_audit_summary.csv",
                "headers": ["stage", "n"],
                "rows": [
                    ["universe_or_cohort", "94458"],
                    ["concepts_audited", "4"],
                    ["structural_no_source_concepts", "0"],
                ],
            },
            {
                "name": "cohort_analysis_flow.csv",
                "headers": ["n_before", "n_excluded", "n_remaining"],
                "rows": [["94458", "0", "94458"]],
            },
            {
                "name": "exposure_outcome_distribution.csv",
                "headers": [
                    "row_role", "n_rows", "exposure_denominator", "exposure_pct",
                    "outcome_events", "outcome_denominator", "outcome_rate_pct",
                ],
                "rows": [["overall", "94458", "94458", "100", "9466", "94458", "10.021385"]],
            },
        ]
    }
    script = f"""
      global.window = {{}};
      eval({summary!r});
      const result = window.EU_GUIDED_PI_RESULT_SUMMARY.summarize({json.dumps(payload)});
      process.stdout.write(JSON.stringify(result.claims));
    """
    completed = run_node(node, script, check=True)
    claims = {
        row["source_field"]: row["canonical_value"]
        for row in json.loads(completed.stdout)
    }
    assert claims["cohort.n_stays"] == 94458
    assert claims["n_total"] == 94458
    assert "n_complete_case" not in claims
    assert claims["overall_outcome.event_n"] == 9466
    assert claims["overall_outcome.risk_pct"] == 10.021385


def test_latest_idea_exploration_turn_hides_project_results_but_keeps_current_decisions() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    transcript = _read("js/screens-guided-pi-transcript.js")
    guided = _read("js/screens-guided-pi.js")
    script = f"""
      global.window = {{}};
      eval({transcript!r});
      const detect = window.EU_GUIDED_PI_TRANSCRIPT.latestTurnCompletedIdeaExploration;
      const activity = (toolName, status = 'complete') => ({{
        role: 'activity',
        steps: [{{kind: 'tool', toolName, status}}],
      }});
      console.log(JSON.stringify({{
        mined: detect([{{role: 'user'}}, activity('easyicu_mine_ideas')]),
        literature: detect([{{role: 'user'}}, activity('easyicu_search_literature')]),
        failed: detect([{{role: 'user'}}, activity('easyicu_mine_ideas', 'error')]),
        olderIdea: detect([
          {{role: 'user'}}, activity('easyicu_mine_ideas'),
          {{role: 'user'}}, activity('easyicu_read_research_workflow'),
        ]),
      }}));
    """
    completed = run_node(node, script, check=True)

    assert json.loads(completed.stdout) == {
        "mined": True,
        "literature": True,
        "failed": False,
        "olderIdea": False,
    }
    session_panel = guided[
        guided.index("function sessionPanel()") : guided.index("function demoPanel()")
    ]
    assert "showProjectResults ? RUN_OUTCOME.render" in session_panel
    assert "const showProjectResults = !workspace && !lightweight && !freshTask && !ideaExplorationTurn" in session_panel
    assert "const continuation = showHostDecision && !dataConsentRequired ? continuationCardsHtml()" in session_panel
    log = session_panel.split("data-gpi-log>", 1)[1].split("data-gpi-dismiss-error", 1)[0]
    assert "${dataConsentHtml}" in log and "${continuation}" in log
    assert "const dataConsentRequired = showHostDecision && requiresConsent" in session_panel
    assert "return { transcriptMessages, latestTurnCompletedIdeaExploration," in transcript
    index = _read("index.html")
    assert "screens-guided-pi-transcript.js?v=20261030-preparation1" in index
    assert "screens-guided-pi.js?v=20261130-s3079" in index


def test_idea_mining_receipt_is_presented_in_the_conversation_without_a_card() -> None:
    prompt = (NODE_APP / "src" / "main.mjs").read_text(encoding="utf-8")
    guided = _read("js/screens-guided-pi.js")
    transcript = _read("js/screens-guided-pi-transcript.js")
    index = _read("index.html")

    assert "Idea Mining conversational discovery rule:" in prompt
    assert "Present everything in the ordinary assistant reply" in prompt
    assert "immediately attempt easyicu_search_literature" in prompt
    assert "never a separate candidate card or questionnaire" in prompt
    assert "Idea Mining candidate synthesis rule:" in prompt
    assert "我理解的起点, 值得继续验证的创新方向, 证据与数据边界, 建议先做什么" in prompt
    assert "the possible innovation point" in prompt
    assert "the closest retrieved literature signal" in prompt
    assert "owner-projected Chinese construct answerability label" in prompt
    assert "Never replace an available construct_answerability verdict" in prompt
    assert "last medication record is not a stop decision" in prompt
    assert "candidate innovations, never confirmed novelty" in prompt
    assert "begin with one evidence verdict" in prompt
    assert "If two directions keep the same population, exposure, and outcome" in prompt
    assert "direct retrieval candidate includes an abstract excerpt" in prompt
    assert "Preserve every reported contrast, timing stratum, and subgroup exactly" in prompt
    assert "Never merge weekday night with weekend" in prompt
    assert "the current candidate is not yet bound to a project data export" in prompt
    assert "ask at most one plain-language preference" in prompt
    assert "Never recreate PICO, candidate ledger, source parsing" in prompt
    assert "Idea Plan preview rule:" in prompt
    assert "do not create a parallel plan, duplicate ledger" in prompt
    assert "IDEA_PREVIEW" not in guided
    assert "ideaMining:" not in transcript
    assert "screens-guided-pi-idea-preview.js" not in index
    assert "guided-pi-idea-preview.css" not in index


def test_idea_plan_uses_the_existing_right_side_preview_owner() -> None:
    plan_owner = _read("js/screens-guided-idea-plan.js")
    preview = _read("js/screens-guided-pi-preview.js")
    resources = _read("js/screens-guided-pi-resources.js")
    projection = (NODE_APP / "src" / "event-projection.mjs").read_text(
        encoding="utf-8"
    )

    assert "renderArtifact" in plan_owner
    assert "Idea Mining 方案预览" in plan_owner
    assert "Researcher-confirmed constraints" in plan_owner
    assert "confirmed_plan_fields" in plan_owner
    assert "临床构念与数据可回答性" in plan_owner
    assert "为什么现在可执行" in plan_owner
    assert "source_feasibility_summary" in plan_owner
    assert "value.kind === 'idea_plan'" in preview
    assert "api.loadIdeaRun" in preview
    assert "EU_GUIDED_IDEA_PLAN.renderArtifact" in preview
    assert "idea_plan" in resources
    assert "'idea_plan.json'" in resources
    assert "Idea Mining 方案预览" in resources
    assert 'value.kind === "idea_plan"' in projection


def test_idea_resources_separate_topic_search_from_folded_method_references() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-pi-resources.js")
    script = f"""
      global.window = {{EU_LANG: 'zh'}};
      eval({owner!r});
      const resources = window.EU_GUIDED_PI_RESOURCES.create({{
        esc: value => String(value ?? '')
          .replaceAll('&', '&amp;').replaceAll('<', '&lt;')
          .replaceAll('>', '&gt;').replaceAll('"', '&quot;')
      }});
      const html = resources.renderForMessage({{
        resources: [
          {{kind: 'idea_plan', run_id: 'idea-1', artifact: 'idea_plan.json', label: 'raw plan'}},
          {{kind: 'literature_source', authority_class: 'literature_retrieval_candidate', pmid: '101',
            title: 'First topic paper', label: 'First topic paper',
            url: 'https://pubmed.ncbi.nlm.nih.gov/101/'}},
          {{kind: 'literature_source', authority_class: 'literature_retrieval_candidate', pmid: '102',
            title: 'Second topic paper', label: 'Second topic paper',
            url: 'https://pubmed.ncbi.nlm.nih.gov/102/'}},
          {{kind: 'literature_source', authority_class: 'literature_retrieval_candidate', pmid: '103',
            title: 'Third topic paper', label: 'Third topic paper',
            url: 'https://pubmed.ncbi.nlm.nih.gov/103/'}},
          {{kind: 'literature_source', authority_class: 'literature_method', pmid: '12345',
            title: 'Generic method reference', label: 'Generic method reference',
            url: 'https://pubmed.ncbi.nlm.nih.gov/12345/'}},
        ]
      }}, 8);
      const restored = resources.fromButton({{dataset: {{gpiResourceAuthority: 'literature_method'}}}});
      console.log(JSON.stringify({{html, authorityClass: restored.authority_class}}));
    """
    completed = run_node(node, script, module=True, check=True)
    payload = json.loads(completed.stdout)
    html = payload["html"]
    assert payload["authorityClass"] == "literature_method"
    assert "研究方案" in html
    assert "Idea Mining 方案预览" in html
    assert "本题文献检索" in html
    assert '<ol class="gpi-resource-list gpi-literature-resource-list">' in html
    assert html.count('<li><button class="gpi-resource-link"') == 3
    assert html.index("First topic paper") < html.index("Second topic paper") < html.index("Third topic paper")
    assert "方法学参考（1）" in html
    assert "通用设计参考，不是本题检索结果" in html
    assert '<details class="gpi-method-literature">' in html
    assert 'data-gpi-resource-authority="literature_method"' in html


def test_idea_plan_readable_preview_localizes_owner_codes_and_steps() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    owner = _read("js/screens-guided-idea-plan.js")
    payload = {
        "plan": {
            "research_question": "研究液体平衡与成功撤机的关系",
            "plan_status": "draft_plan_requires_user_review",
            "prior_art_review": {"status": "searched_no_hits", "result_count": 0},
            "pre_experiment_summary": {"status": "blocked"},
            "source_feasibility_summary": {
                "status": "needs_review",
                "source": {"label": "MIMIC-IV clinical export"},
                "design_answerability": {"joint_observed_entities": 812},
                "construct_answerability": [
                    {
                        "label_zh": "拔管事件",
                        "resolution_kind": "event_reconstructable",
                        "verdict": "needs_review",
                        "semantic_warning": "呼吸机记录中断不等于拔管。",
                        "user_facing": {
                            "label": "可以构造，但需要确认定义",
                            "explanation": "基础信号存在，但尚未生成事件物化回执。",
                        },
                    }
                ],
            },
            "variables": [
                {
                    "label": "Cumulative Fluid Balance",
                    "role": "exposure",
                    "concept_id": "fluid_balance_cumulative",
                }
            ],
            "analysis_plan": [
                {
                    "title": "Freeze the clinical question and estimand",
                    "action": "Confirm population, exposure, outcome, and follow-up.",
                    "output": "One locked PICOT-style question.",
                    "guardrail": "Idea Mining has not completed analysis.",
                },
                {
                    "title": "Create an Agent Projects seed only after confirmation",
                    "action": "Send the literature interpretation through the governed handoff.",
                    "output": "Metadata-only project seed.",
                    "guardrail": "Human sign-off remains required.",
                },
            ],
            "required_user_confirmations": [
                "cohort denominator and inclusion/exclusion criteria"
            ],
            "execution_gate": {
                "blockers": ["prepare or register a usable EasyICU export"]
            },
        }
    }
    script = f"""
      global.window = {{}};
      eval({owner!r});
      const html = window.EU_GUIDED_IDEA_PLAN.renderArtifact(
        {json.dumps(payload, ensure_ascii=False)},
        {{tr: (_en, zh) => zh, esc: value => String(value ?? ''), icon: () => ''}},
      );
      process.stdout.write(html);
    """
    completed = run_node(node, script, check=True)
    html = completed.stdout
    assert "草案等待研究者审阅" in html
    assert "检索完成，未保留候选文献" in html
    assert "需要构念审阅" in html
    assert "临床构念与数据可回答性" in html
    assert "拔管事件" in html
    assert "可以构造，但需要确认定义" in html
    assert "为什么现在还不可执行" in html
    assert "呼吸机记录中断不等于拔管" in html
    assert "锁定临床问题和估计目标" in html
    assert "确认后再创建研究项目种子" in html
    assert "队列分母和纳入排除标准" in html
    assert "准备或登记可用的 EasyICU 数据导出" in html
    assert "累积液体平衡" in html
    assert "fluid_balance_cumulative" not in html
    assert "Cumulative Fluid Balance" not in html
    assert "draft_plan_requires_user_review" not in html
    assert "searched_no_hits" not in html


def test_workspace_preview_hard_codes_unvalidated_authority_and_iframe_sandbox() -> (
    None
):
    preview = _read("js/screens-guided-pi-preview.js")
    assert "authority_class: 'workspace_artifact'" in preview
    assert "scientific_evidence: false" in preview
    assert "validation_status: 'unvalidated'" in preview
    assert "claim_ceiling: 'unsupported'" in preview
    assert "checked_sha256: checkedSha256" in preview
    assert "state.resource.checked_sha256" in preview
    assert "Workspace artifact · Unvalidated" in preview
    assert "scientific evidence" in preview
    assert 'sandbox="allow-scripts"' in preview
    assert 'referrerpolicy="no-referrer"' in preview
    # D-P1-4: document and web iframes must both carry the sandbox (web branch
    # already had it; document branch was missing it).
    assert preview.count('sandbox="allow-scripts') >= 2
    assert "gpi-preview-document-frame" in preview
    document_iframes = re.findall(
        r"<iframe[^>]*gpi-preview-document-frame[^>]*>", preview
    )
    assert document_iframes, "document preview iframe must exist"
    assert all(
        'sandbox="allow-scripts"' in row for row in document_iframes
    ), "document preview iframe must carry sandbox"
    web_iframes = [
        row
        for row in re.findall(r"<iframe[^>]*>", preview)
        if "gpi-preview-document-frame" not in row
        and "gpi-preview-frame" in row
    ]
    assert web_iframes, "web preview iframe must exist"
    assert all(
        'sandbox="allow-scripts"' in row and "allow-downloads" not in row for row in web_iframes
    ), "web preview iframe must carry sandbox"
    assert "EasyICU run artifact · Analysis-only" in preview
    assert "EasyICU run artifact · Reportable" not in preview
    assert "Human sign-off required" in preview
    assert "state.governance" in preview


def test_codex_login_validates_auth_url_before_navigation() -> None:
    # D-P1-3: only the validated URL may reach the popup or fallback link.
    control = _read("js/screens-guided-pi-provider-control.js")
    validator, login = control.split("async function startCodexLogin(", 1)
    login = login.split("async function cancelCodexLogin(", 1)[0]
    assert "optional('literature')" in validator and "registry.safeUrl(value)" in validator
    for check in ("https:", "parsed.username", "parsed.password", "parsed.port", "auth.openai.com"):
        assert check in validator
    assert "window.open(url, '_blank', 'noopener,noreferrer')" in validator
    validated = login.index("const safeUrl = authUrl && safeAuthUrl(authUrl);")
    rejected = login.index(
        "if (authUrl && !safeUrl) state.error = errorText({ code: 'codex_auth_url_invalid' });"
    )
    opened = login.index("if (safeUrl && !payload.browser_opened) openPopup(safeUrl);")
    assert validated < login.index("auth_url: safeUrl || ''") < rejected < opened
    assert re.findall(r"\bopenPopup\s*\([^)]*\)", login) == ["openPopup(safeUrl)"]
    assert "window.open(" not in login
    assert "popup.location.href = authUrl" not in control
    assert "window.open(authUrl" not in control
    provider = _read("js/screens-guided-pi-provider.js")
    fallback = '${login.auth_url ? `<a class="gpi-auth-fallback"'
    link = 'href="${esc(login.auth_url)}" target="_blank" rel="noopener noreferrer"'
    assert f"{fallback} {link}>" in provider


def test_error_text_option_escapes_value_and_label() -> None:
    # D-P1-5: shared option() must escape untrusted value/label via the
    # html-escape owner; `selected` is only a === gate emitting a literal.
    owner = _read("js/screens-guided-pi-error-text.js")
    assert "window.EU_HTML" in owner
    assert "esc(value)" in owner
    assert "esc(label)" in owner
    assert "value === selected" in owner
    assert "' selected'" in owner or '" selected"' in owner or "selected" in owner
    # Ban raw interpolation of untrusted option fields.
    assert '<option value="${value}"' not in owner
    assert ">${label}</option>" not in owner
