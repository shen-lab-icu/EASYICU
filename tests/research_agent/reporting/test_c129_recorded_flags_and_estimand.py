from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.execution.runners import bound_variable_display
from easyicu.research_agent.reporting import manuscript_method_facts, write_phase
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    maybe_deliver_editorial_draft,
)
from easyicu.research_agent.reporting.manuscript_figures import (
    ManuscriptFigure, ManuscriptFigures, project_figure_reader_labels,
)
from easyicu.research_agent.reporting.manuscript_labels import paper_display_text_projector
from easyicu.research_agent.review import causal_audit
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext


VARIABLE = "syndrome_x_flag"
LABEL = "Syndrome X"
POLICY = "Missing components left the flag null, and the baseline component score came from admission."
OPEN_ITEM = "derived_flag_missing_component_handling_unregistered"
METHODS = "## Methods\n\n### Variables\n\nStatus was recorded.\n"
CORRECT = "Clustering accounts for within-patient dependence in the uncertainty estimate and does not address confounding."
SPECULATION = "Care intensity may explain why recorded outcomes differed."


@dataclass(frozen=True)
class _DraftBinding:
    bound: str
    bound_path: Path
    editorial_feedback: tuple


def _source(root, *, derived=True, policy=None):
    root.mkdir(exist_ok=True)
    context = ResearchContext.model_validate({
        "research_question": "Describe the recorded study variables.",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 20},
        "primary_exposure": VARIABLE,
        "variables": [{
            "name": VARIABLE, "dtype": "bool", "description": LABEL,
            "derived_from_concepts": ["component_a", "component_b"] if derived else [],
            "missingness_semantics": policy,
        }],
    })
    store = EvidenceStore(root, enforcement_mode=EvidenceEnforcementMode.STRICT)
    path = root / "input.json"
    path.write_text(context.model_dump_json(), encoding="utf-8")
    store.register_file(kind="log", source_path=path, description="Registered variable definitions",
                        evidence_id="research_context", producer="pipeline", generation_mode="system")
    return store, context


def _method_projection(scaffold, evidence):
    project = getattr(manuscript_method_facts, "project_registered_estimand_methods", None)
    return project(scaffold, evidence=evidence) if project else (scaffold, ())


def _repair(text, *, family="descriptive_epidemiology"):
    plan = AnalysisPlan(research_question="Describe study variables.", analysis_type=family, steps=[])
    repair = getattr(causal_audit, "repair_estimator_interpretation", None)
    return repair(text, analysis_family=plan.analysis_type) if repair else (text, ())


def test_registered_flag_uses_bound_policy_and_recorded_labels(tmp_path):
    evidence, context = _source(tmp_path, policy=POLICY)
    scaffold, feedback = _method_projection(METHODS, evidence)
    evidence.enforce_evidence_bound_scaffold(scaffold, per_step_records=[])
    bound = evidence.bind_manuscript(scaffold, per_step_records=[])
    assert POLICY.rstrip(".") in bound and "[research_context](evidence/" in bound
    assert not feedback
    labels = {VARIABLE: LABEL}
    text = (f"## Abstract\n\n**Methods:** We used {LABEL}.\n\n{METHODS}We used {VARIABLE}.\n"
            f"\n## Introduction\n\n{LABEL} is a clinical condition.\n")
    projected = paper_display_text_projector(context, labels, language="en", registered_codes=True)(text)
    assert projected.count("recorded Syndrome X flag") == 2
    assert f"{LABEL} is a clinical condition." in projected
    assert paper_display_text_projector(context, labels, language="en", registered_codes=True)(projected) == projected
    gallery = ManuscriptFigures((ManuscriptFigure(
        evidence_id="synthetic_figure", relative_path="synthetic.svg",
        caption=f"Completeness of {LABEL}.", placement="supplementary", figure_sha256="",
        contract_evidence_id=None, contract_sha256=None, panel_roles=(),
    ),), (), ())
    plan = AnalysisPlan(research_question="Describe the flag.", steps=[], display_labels=labels)
    caption = project_figure_reader_labels(gallery, context=context, plan=plan, language="en").figures[0].caption
    assert caption == "Completeness of recorded Syndrome X flag status."
    bound_context = tmp_path / "input.json"
    resolved = {"context": {"relative_path": bound_context.name, "sha256": sha256(bound_context.read_bytes()).hexdigest()}}
    figure_labels = getattr(bound_variable_display, "load_bound_missingness_display_labels", lambda **_: labels)(
        run_dir=tmp_path, resolved_inputs=resolved, display_labels=labels,
    )
    assert figure_labels[VARIABLE] == "Recorded Syndrome X flag status"


def test_absent_or_partial_flag_policy_is_an_open_item_in_a_deliverable_draft(tmp_path):
    evidence, _ = _source(tmp_path, policy="Missing components were tabulated and the baseline score was set to zero.")
    original = METHODS + "\nSource notes {evidence:research_context}.\n"
    scaffold, feedback = _method_projection(original, evidence)
    assert [item.code for item in feedback] == [OPEN_ITEM]
    assert scaffold == original
    bound = evidence.bind_manuscript(scaffold, per_step_records=[])
    path = tmp_path / "manuscript_scaffold_bound.md"
    path.write_text(bound, encoding="utf-8")
    receipt = {}
    delivered, final = maybe_deliver_editorial_draft(
        current=SimpleNamespace(), binding=_DraftBinding(bound, path, feedback), prior_feedback=(), last_rejection=(),
        findings=[], start=0, run_dir=tmp_path, evidence=evidence, receipt=receipt,
    )
    assert delivered and receipt["delivered_with_open_items"]["manuscript_outcome"] == "draft_with_open_items"
    assert OPEN_ITEM in final.bound and path.read_text(encoding="utf-8") == final.bound


def test_non_derived_variable_keeps_its_label_and_prose(tmp_path):
    derived, _ = _source(tmp_path / "derived", policy=POLICY)
    observed, context = _source(tmp_path / "observed", derived=False, policy=POLICY)
    assert _method_projection(METHODS, observed) == (METHODS, ())
    project = paper_display_text_projector(context, {VARIABLE: LABEL}, language="en", registered_codes=True)
    assert project(f"We observed {LABEL}.") == f"We observed {LABEL}."
    assert POLICY.rstrip(".") in _method_projection(METHODS, derived)[0]


def test_descriptive_repair_preserves_the_observed_clause_and_neighbouring_prose():
    source = "## Discussion\n\nRecorded outcomes differed, which may explain why care intensity varied. Follow-up was available.\n"
    findings = []
    repair = getattr(write_phase, "_repair_bound_reader_prose", None)
    plan = AnalysisPlan(research_question="Describe outcomes.", analysis_type="descriptive_epidemiology", steps=[])
    repaired = repair(source, reader_display_labels={}, manuscript_language="en", findings=findings, plan=plan) if repair else source
    assert [item["code"] for finding in findings for item in finding.detail["interpretation_repairs"]] == [
        "untested_mechanism_explanation",
    ]
    assert repaired == "## Discussion\n\nRecorded outcomes differed. Follow-up was available.\n"


def test_registered_causal_design_does_not_trigger_the_mechanism_rule():
    source = f"## Discussion\n\n{SPECULATION}\n"
    assert _repair(source, family="causal_inference") == (source, ())
    assert _repair(source, family="association_study")[1]


def test_clustered_variance_repairs_confounding_claim_and_binds_uncertainty(tmp_path):
    original = "## Limitations\n\nClustering mitigates confounding. Residual confounding remains possible.\n"
    cleaned, feedback = _repair(original)
    assert [item.code for item in feedback] == ["clustering_confounds_estimator_interpretation"]
    assert cleaned == "## Limitations\n\nResidual confounding remains possible.\n"
    assert _repair("## Limitations\n\nConfounding was mitigated by patient clustering.\n")[1]
    plan = AnalysisPlan.model_validate({
        "research_question": "Compare group outcomes.",
        "steps": [{"step_id": "compare", "intent": "Compare outcomes", "planned_analysis_role": "primary",
                   "expected_outputs": ["table:summary"], "runtime_dependence_contract": {
                       "owner_ref": "scientific_runtime_contract:" + "a" * 64,
                       "dependence": {"group_source": "person_key", "group_derivation": "identity"},
                   }}],
    })
    evidence = EvidenceStore(tmp_path)
    path = tmp_path / "plan.json"
    path.write_text(plan.model_dump_json(), encoding="utf-8")
    evidence.register_file(kind="log", source_path=path, description="Registered analysis plan",
                           evidence_id="analysis_plan", producer="pipeline", generation_mode="system")
    scaffold, _ = _method_projection(METHODS + "\n" + cleaned, evidence)
    bound = evidence.bind_manuscript(scaffold, per_step_records=[])
    assert CORRECT.rstrip(".") in bound and "[analysis_plan](evidence/" in bound


def test_accurate_clustering_prose_is_untouched():
    correct = f"## Limitations\n\n{CORRECT}\n"
    assert _repair(correct) == (correct, ())
    explicit_denial = "Patient clustering did not reduce confounding.\n"
    assert _repair(correct + explicit_denial) == (correct + explicit_denial, ())
    parallel = "We used clustering for uncertainty and adjusted for confounding with regression.\n"
    assert _repair(correct + parallel) == (correct + parallel, ())
    assert _repair(correct + "Clustering was used to reduce confounding.\n")[0] == correct
