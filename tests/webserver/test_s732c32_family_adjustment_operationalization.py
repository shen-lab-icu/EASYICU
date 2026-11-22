"""Unresolved model-authored adjustments and researcher-stated adjustments."""

from types import SimpleNamespace

import pytest
import pyarrow as pa
import pyarrow.parquet as pq

from easyicu.concept.metadata_projection import ConceptColumnRole
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.icu_rules import AggregationRule
from easyicu.research_agent.orchestration.scientific_plan_review_gate import prepare_scientific_plan_review_gate
from easyicu.research_agent.planning.adjustment_authority import COVARIATE_OPERATIONALIZATION_LIMITATION
from easyicu.research_agent.reporting.plan_review_limitations import writer_plan_review_limitations
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext
from easyicu.webserver import scientific_runtime_projection as projection
from easyicu.webserver.agent_pipeline_runs import _research_user_preferences
from easyicu.webserver.pi_copilot.plan_decisions import (
    compile_plan_decision,
    covariate_operationalization_stop_decision,
)
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
    resolve_operational_covariates,
)


@pytest.fixture
def universe(tmp_path):
    path = tmp_path / "synthetic.parquet"
    schema = pa.schema([(name, pa.float64()) for name in (
        "syn_retained", "syn_index_first", "syn_index_max",
    )])
    pq.write_table(pa.Table.from_batches([], schema=schema), path)
    return path


def _study(named=False):
    study = {
        "question": "Compare syn_outcome by syn_exposure.",
        "covariates": ["syn_retained", "syn_index"],
        "covariate_authority": "agent_plan",
        "covariate_selection": "exact",
        "execution_concepts": {"covariates": ["syn_retained", "syn_index"]},
        "covariate_operationalizations": {"syn_index": "syn_index"},
    }
    if named:
        study["question"] = "Compare syn_outcome by syn_exposure, adjusting for the screening index."
        study["stated_adjustments"] = [{
            "variable": "screening index", "words": "adjusting for the screening index",
            "concept": "syn_index", "source_status": "unbound",
        }]
    return study


def _resolve(universe, study):
    return resolve_operational_covariates(
        universe, declared_covariates=study["covariates"],
        operationalizations=study["covariate_operationalizations"], study=study,
    )


def test_unresolved_agent_adjustment_is_omitted_and_reaches_review(universe, tmp_path):
    study = _study()
    bound = _resolve(universe, study)
    assert bound.resolved_columns == ("syn_retained",)
    effective = bound.study_with_optional_omissions(study)
    assert effective["covariates"] == effective["execution_concepts"]["covariates"] == ["syn_retained"]
    assert study["covariates"] == ["syn_retained", "syn_index"]
    context = ResearchContext(
        research_question=study["question"],
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": 0, "id_columns": [],
                "outcome_columns": ["syn_outcome"]},
        variables=[{"name": "syn_retained", "role": "demographic", "dtype": "float64"}],
        user_preferences=_research_user_preferences(effective),
    )
    plan = AnalysisPlan(
        research_question=study["question"], analysis_type="descriptive_epidemiology",
        steps=[{"step_id": "describe", "intent": "Describe the synthetic sample.",
                "method": "descriptive", "expected_outputs": ["table:description"]}],
    )
    evidence = EvidenceStore(tmp_path)
    review = prepare_scientific_plan_review_gate(
        context=context, plan=plan, literature=None, figure_strategy=None, run_dir=tmp_path,
        evidence=evidence, model_retention=None,
    ).review
    finding, = [item for item in review.findings if item.code == COVARIATE_OPERATIONALIZATION_LIMITATION]
    assert "syn_index (ambiguous)" in finding.message
    assert not finding.requires_user_authorization
    limitations, failure = writer_plan_review_limitations(evidence)
    assert failure is None
    limitation, = [item for item in limitations if item.code == finding.code]
    assert "residual confounding" in limitation.text
    assert bound.study_with_optional_omissions(
        study, sealed_preferences=context.user_preferences.model_dump(mode="json"),
    ) == effective
    with pytest.raises(WebScientificRuntimeProjectionError, match="differs from the approved run"):
        bound.study_with_optional_omissions(study, sealed_preferences=_research_user_preferences(study))


def test_a_named_adjustment_keeps_typed_forward_actions(universe, monkeypatch):
    study = _study(named=True)
    field = SimpleNamespace(
        metadata=SimpleNamespace(source_concept="syn_index", aggregation="first",
                                 role=ConceptColumnRole.NUMERIC_AGGREGATE),
        representation_transform="window_numeric_first",
        derivation_window=SimpleNamespace(origin="icu_admission", start_hours=0, end_hours=0),
    )
    monkeypatch.setattr(projection, "_verified_sidecar_bindings_by_column",
                        lambda path: {"syn_index_first": field})
    monkeypatch.setattr(projection, "classify_variable",
                        lambda name, dtype: SimpleNamespace(aggregation_default=AggregationRule.FIRST_VALUE))
    with pytest.raises(WebScientificRuntimeProjectionError) as caught:
        _resolve(universe, study)
    assert caught.value.code == "web_covariate_operationalization_required"
    card = covariate_operationalization_stop_decision(study, code=caught.value.code, exc=caught.value)
    assert [option["column"] for option in card["options"] if option["action"] == "bind_column"] == [
        "syn_index_first", "syn_index_max",
    ]
    assert {option["action"] for option in card["options"]} == {"bind_column", "drop_covariate", "revise_study"}
    assert card["default_option_id"] == "bind_column__syn_index__syn_index_first"
    choice = compile_plan_decision(
        study=study, agent_plan={}, decision_code=card["decision_code"],
        option_id=card["default_option_id"], decision_card=card, card_sha256=card["card_sha256"],
    )
    assert choice.patch["covariate_operationalizations"] == {"syn_index": "syn_index_first"}
