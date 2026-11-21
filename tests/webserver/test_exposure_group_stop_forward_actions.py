"""Legitimate exposure-grouping stops expose typed coordinates and forward actions.

Verifies end-to-end (compiler stop -> pipeline failure receipt -> stop_next_actions
-> workflow snapshot -> Guided Pi stop & confirmation cards in EN/ZH) that a real
exposure-grouping stop never ends in a dead end, using synthetic concepts only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from easyicu.research_agent.orchestration.exposure_grouping_phase import (
    _stop as grouping_stop,
)
from easyicu.research_agent.planning.exposure_group_compile import (
    compile_exposure_groupings,
)
from easyicu.research_agent.planning.exposure_group_spec import (
    read_stated_exposure_groupings,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanCompileError,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import agent_pipeline_runs, stop_next_actions, study_contexts
from easyicu.webserver.pi_copilot.projections import project_run_row
from easyicu.webserver.pi_copilot.workflow import (
    build_research_workflow_snapshot,
    project_run_history,
)
from easyicu.webserver.routes import agent as agent_routes
from tests.support.node import run_node

STATIC_JS = Path(agent_routes.__file__).resolve().parents[1] / "static" / "js"


def _synthetic_study() -> dict[str, Any]:
    return {
        "id": "synthetic_grouping_study",
        "revision": 1,
        "question": "Compare event_flag across synthetic_marker groups.",
        "primary_exposure": "synthetic_marker",
        "target_outcome": "event_flag",
        "data_source": {
            "database": "miiv",
            "path": "/prepared/synthetic_grouping",
        },
        "cohort": {"exclude_readmissions": False},
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
    }


def _synthetic_context(*extra: ConceptDescriptor) -> ResearchContext:
    return ResearchContext(
        research_question="Compare event_flag across synthetic_marker groups.",
        cohort=CohortDescriptor(
            cohort_name="synthetic_grouping",
            database="miiv",
            n_stays=100,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
        ),
        variables=[
            ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
            ConceptDescriptor(
                name="event_flag",
                role=VariableRole.OUTCOME,
                dtype="int64",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            *extra,
        ],
        target_outcome="event_flag",
        user_preferences=UserPreferences(
            data_constraints=json.dumps(
                {
                    "materialization_window": {
                        "role": "outer_observation_window",
                        "anchor": "ICU admission",
                        "hours": 24.0,
                    }
                }
            )
        ),
    )


def _record_stop(tmp_path: Path, stop: ProgressivePlanCompileError) -> dict[str, Any]:
    study = _synthetic_study()
    code = agent_pipeline_runs._pipeline_failure_code(stop)
    assert code == "research_pipeline_progressive_compile_failed"
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=tmp_path,
        study=study,
        provider={},
        exc=stop,
        code=code,
        execution_retry_id=None,
    )
    return json.loads((tmp_path / "quality_gate.json").read_text(encoding="utf-8"))[
        "gate"
    ]


def test_exposure_group_not_applied_projects_cause_concept_and_forward_actions(
    tmp_path: Path,
) -> None:
    """A genuine unit-mismatch grouping stop preserves cause/concept and 3 forward actions."""
    context = _synthetic_context(
        ConceptDescriptor(
            name="synthetic_marker_max",
            role=VariableRole.LAB,
            dtype="float64",
            unit="mmol/L",
            source_concept="synthetic_marker",
            unit_normalization="window_numeric_max",
            analysis_window="icu_admission[0,24]h",
            valid_range=[0.0, 30.0],
        )
    )
    stated = read_stated_exposure_groupings(
        {
            "groupings": [
                {
                    "id": "x1",
                    "concept": "synthetic_marker",
                    "window": {"start_hours": 0, "end_hours": 24},
                    "scale": "ordinal",
                    "groups": [
                        {
                            "id": "g1",
                            "label": "low",
                            "rule": {
                                "summary": "max",
                                "op": "<",
                                "value": 18.0,
                                "unit": "mg/dL",
                            },
                        },
                        {"id": "g2", "label": "high", "rule": "otherwise"},
                    ],
                    "unmeasured": {"handling": "exclude"},
                    "quote": "synthetic_marker below 18 mg/dL",
                    "source": "question",
                }
            ]
        }
    )
    compiled = compile_exposure_groupings(stated, context)
    blocking = [item for item in compiled.groupings if not item.applied]
    stop = grouping_stop(blocking, planner_stated=True)

    assert stop.reason_code == "exposure_group_not_applied"
    assert stop.easyicu_safe_diagnostic["cause_code"] == "exposure_group_unit_mismatch"
    assert stop.easyicu_safe_diagnostic["concepts"] == ["synthetic_marker"]

    gate = _record_stop(tmp_path, stop)
    assert gate["reason"] == "research_pipeline_progressive_compile_failed"
    assert gate["detail"] == {
        "reason_code": "exposure_group_not_applied",
        "cause_code": "exposure_group_unit_mismatch",
        "missing_concepts": ["synthetic_marker"],
    }

    actions = gate["next_actions"]
    assert [(a["kind"], a["params"].get("element"), a["params"].get("change_question")) for a in actions] == [
        ("edit_plan", None, None),
        ("edit_plan", "exposure_grouping", True),
        ("edit_plan", "ungrouped_exposure", True),
    ]
    assert actions[1]["params"]["concept"] == "synthetic_marker"
    assert actions[2]["params"]["concept"] == "synthetic_marker"

    study = _synthetic_study()
    raw_run = {
        "run_id": "synthetic_run_not_applied",
        "run_type": "full",
        "run_status": "failed",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": gate["status"],
        "gate_reason": gate["reason"],
        "gate_detail": gate["detail"],
        "next_actions": gate["next_actions"],
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(
            study
        ),
        "artifact_names": ["source_run_manifest.json"],
    }
    projected_run = project_run_row(raw_run)
    assert [
        (a["kind"], a["params"].get("element"), a["params"].get("change_question"))
        for a in projected_run["next_actions"]
    ] == [
        ("edit_plan", None, None),
        ("edit_plan", "exposure_grouping", True),
        ("edit_plan", "ungrouped_exposure", True),
    ]
    history = project_run_history(
        [raw_run], authoritative_run_id="synthetic_run_not_applied"
    )
    assert history[0]["gate_detail_code"] == "exposure_group_not_applied"
    assert history[0]["gate_detail_cause_code"] == "exposure_group_unit_mismatch"
    assert history[0]["gate_missing_concepts"] == ["synthetic_marker"]
    assert len(history[0]["next_actions"]) == 3

    snapshot = build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=raw_run,
    )
    assert snapshot.next_action_code == "failed_pipeline_requires_fresh_plan"
    assert [
        (a.kind, getattr(a.params, "element", None), getattr(a.params, "change_question", None))
        for a in snapshot.next_actions
    ] == [
        ("edit_plan", None, None),
        ("edit_plan", "exposure_grouping", True),
        ("edit_plan", "ungrouped_exposure", True),
    ]


def test_exposure_group_level_empty_and_requires_extraction_project_forward_actions(
    tmp_path: Path,
) -> None:
    """Empty-group and missing-extraction grouping stops expose tailored forward choices."""
    empty_stop = ProgressivePlanCompileError(
        "exposure_group_level_empty",
        "A stated exposure group holds no ICU stay on this data.",
        path="exposure_groupings",
        concepts=("synthetic_marker",),
    )
    empty_gate = _record_stop(tmp_path / "empty", empty_stop)
    assert [
        (a["kind"], a["params"].get("element"), a["params"].get("change_question"))
        for a in empty_gate["next_actions"]
    ] == [
        ("edit_plan", "exposure_grouping", True),
        ("edit_plan", "ungrouped_exposure", True),
    ]

    extract_stop = ProgressivePlanCompileError(
        "exposure_group_requires_extraction",
        "The study's exposure grouping cannot be applied to this input.",
        path="exposure_groupings",
        cause_code="exposure_group_concept_not_in_export",
        concepts=("synthetic_marker",),
    )
    extract_gate = _record_stop(tmp_path / "extract", extract_stop)
    assert [
        (a["kind"], a["params"].get("element"), a["params"].get("change_question"))
        for a in extract_gate["next_actions"]
    ] == [
        ("reexport_data", None, None),
        ("edit_plan", "exposure_grouping", True),
        ("edit_plan", "ungrouped_exposure", True),
    ]


def test_exposure_group_stop_cards_render_and_dispatch_bilingually() -> None:
    """Guided Pi run-stop and confirmation cards render and dispatch every forward button."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")

    cases = []
    for reason_code, cause_code, expected_routes in (
        (
            "exposure_group_not_applied",
            "exposure_group_unit_mismatch",
            ["confirm", "draft", "draft"],
        ),
        (
            "exposure_group_level_empty",
            None,
            ["draft", "draft"],
        ),
        (
            "exposure_group_requires_extraction",
            "exposure_group_concept_not_in_export",
            ["data", "draft", "draft"],
        ),
    ):
        detail: dict[str, Any] = {
            "reason_code": reason_code,
            "missing_concepts": ["synthetic_marker"],
        }
        if cause_code is not None:
            detail["cause_code"] = cause_code
        actions = stop_next_actions.project_stop_next_actions(
            {
                "status": "blocked",
                "reason": "research_pipeline_progressive_compile_failed",
                "detail": detail,
            }
        )
        cases.append(
            {
                "reason_code": reason_code,
                "detail": detail,
                "actions": actions,
                "expected_routes": expected_routes,
            }
        )

    script = r"""
const assert = require('node:assert/strict');
const path = require('node:path');
const jsDir = process.argv[1];
const cases = JSON.parse(process.argv[2]);

for (const lang of ['en', 'zh']) {
  for (const key of Object.keys(require.cache)) delete require.cache[key];
  global.window = { EU_LANG: lang, requestAnimationFrame: () => {} };
  for (const file of [
    'html-escape.js',
    'product-labels.js',
    'screens-guided-pi-modules.js',
    'screens-guided-pi-confirmation-data.js',
    'screens-guided-pi-confirmation.js',
    'screens-guided-pi-run-stop.js',
    'screens-guided-pi-events.js',
    'screens-guided-pi-error-text.js',
  ]) {
    require(path.join(jsDir, file));
  }
  const modules = window.EasyICU.guidedPi;
  const tr = (en, zh) => (lang === 'zh' ? zh : en);
  const { runFailureText } = modules.require('errorText').create({
    tr, staticPreview: () => false,
  });

  for (const item of cases) {
    const run = {
      run_ref: 'r1',
      run_id: 'synthetic_run',
      run_status: 'failed',
      gate_status: 'blocked',
      gate_reason_code: 'research_pipeline_progressive_compile_failed',
      gate_detail: item.detail,
      gate_detail_code: item.detail.reason_code,
      gate_detail_cause_code: item.detail.cause_code,
      gate_missing_concepts: item.detail.missing_concepts,
      next_actions: item.actions,
      authoritative: true,
    };
    const workflow = {
      next_action_code: 'failed_pipeline_requires_fresh_plan',
      next_actions: item.actions,
      runs: [run],
    };
    const state = {
      session: {},
      busy: false,
      workflow,
      latestRun: run,
      draft: '',
      host: {
        listeners: {},
        addEventListener(name, cb) { this.listeners[name] = cb; },
        querySelector() { return null; },
      },
    };
    const calls = [];
    const drafts = [];
    modules.require('events').create({
      state, tr,
      RUN_FILES: { handleClick: () => false },
      RESOURCE_OWNER: { fromButton: () => null },
      confirmWorkflowAction: () => calls.push('confirm'),
      editWorkflow: () => calls.push('edit'),
      authorizeDataSource: action => calls.push(action),
      render: () => drafts.push(state.draft),
      COHORT_ELIGIBILITY: { actionFromEvent: () => null },
    }).wire();

    const runStop = modules.require('runStop').create({
      tr, runFailureText,
      workflow: () => workflow,
      latestRun: () => run,
      canAct: () => true,
      canPreview: () => false,
    });
    const confirmation = modules.require('confirmation').create({
      tr, esc: window.EU_HTML.esc, iconHtml: () => '', resourceButton: () => '',
      workflow: () => workflow, session: () => state.session, busy: () => false,
      sessionIsStale: () => false, runFailureText,
    });

    const stopHtml = runStop.render({ savedRuns: [run] });
    const cardHtml = confirmation.workflowConfirmationHtml();
    assert.ok(stopHtml.includes('data-gpi-run-stop='), `${item.reason_code}/${lang}: stop block rendered`);
    assert.ok(cardHtml.includes('data-gpi-review-recovery'), `${item.reason_code}/${lang}: confirmation card has forward recovery`);

    const routes = item.actions.map(action => modules.require('runStop').actionRoute(action, workflow));
    assert.deepEqual(routes, item.expected_routes, `${item.reason_code}/${lang}: exact routes`);

    for (const [idx, action] of item.actions.entries()) {
      assert.ok(stopHtml.includes(`data-gpi-stop-action="${action.action_id}"`), `${item.reason_code}/${lang}: action ${action.action_id} rendered`);
      calls.length = drafts.length = 0;
      const button = {
        dataset: {
          gpiStopAction: action.action_id,
          gpiStopRun: run.run_id,
          gpiStopWorkflow: workflow.next_action_code,
        },
      };
      state.host.listeners.click({
        target: { closest: sel => (sel === '[data-gpi-stop-action]' ? button : null) },
        preventDefault() {},
      });
      const route = routes[idx];
      if (route === 'draft') {
        assert.equal(drafts.length, 1, `${item.reason_code}/${lang}: draft opened`);
        assert.ok(drafts[0].includes('synthetic_marker'), `${item.reason_code}/${lang}: draft names concept`);
        assert.deepEqual(calls, []);
      } else if (route === 'data') {
        assert.deepEqual(calls, ['begin_local_selection']);
      } else if (route === 'confirm') {
        assert.deepEqual(calls, ['confirm']);
      }
    }

    if (item.reason_code === 'exposure_group_not_applied') {
      assert.ok(cardHtml.includes('data-gpi-confirm-action'), `${item.reason_code}/${lang}: confirmation card offers regenerate`);
    } else {
      assert.ok(!cardHtml.includes('data-gpi-confirm-action'), `${item.reason_code}/${lang}: no blind restart`);
      const reviewButtons = [...cardHtml.matchAll(/data-gpi-stop-review data-gpi-stop-action="([^"]+)"/g)];
      assert.equal(reviewButtons.length, 2, `${item.reason_code}/${lang}: confirmation card renders both grouping choices`);
    }
  }
}
"""
    result = run_node(
        node,
        script,
        str(STATIC_JS),
        json.dumps(cases),
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
