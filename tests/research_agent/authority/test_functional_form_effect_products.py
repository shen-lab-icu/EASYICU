"""Synthetic end-to-end contracts; no real study or external model is executed."""

from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.research_agent.authority.current_case_scientific_runtime import build_current_case_scientific_runtime_authority
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.scientific_claims import derive_scientific_claim_drafts
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.functional_form import FunctionalFormSpec
from easyicu.research_agent.execution.runners.functional_form_effect_products import consume_functional_form_effects
from easyicu.research_agent.execution.runners.landmark_spline_executor import run_landmark_spline_association
from easyicu.research_agent.execution.runners.selection import select_standard_executor
from easyicu.research_agent.execution.runners.typed_input_binding import load_typed_input
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.robustness.panel import write_locked_robustness_specs
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ConceptDescriptor, ResearchContext


def _runtime(*, clustered):
    body = {
        "schema_version": "easyicu.landmark_spline_runtime_authority/4" if clustered else "easyicu.landmark_spline_runtime_authority/2",
        "authority_kind": "landmark_spline_association",
        "protocol_content_sha256": canonical_sha256({"protocol": "synthetic functional-form refit"}),
        "plan_method": "signed_landmark_restricted_cubic_spline",
        "plan_intent": "Estimate the synthetic landmark association.",
        "plan_outputs": ["table:primary_contrasts", "table:primary_curve", "table:primary_linear_sensitivity",
                         "table:adjusted_absolute_risk", "table:population_flow", "log:primary_receipt"],
        "exposure_column": "synthetic_marker",
        "outcome_column": "event_flag",
        "outcome_time_column": "event_hours",
        "observation_duration_column": "observation_days",
        "observation_duration_unit": "days",
        "landmark_hours": 24,
        "required_adjustment_columns": ["baseline_measure", "baseline_group", "baseline_score"],
        "categorical_adjustment_columns": ["baseline_group"],
        "alternative_exposure_columns": [],
        "adjusted_absolute_risk_product": "table:adjusted_absolute_risk",
        "population_flow_product": "table:population_flow",
        "variable_opportunity_sensitivity_product": None,
        "spline_knot_quantiles": [0.1, 0.5, 0.9],
        "spline_reference": "median_in_primary_population",
        "curve_quantile_range": [0.1, 0.9],
        "curve_points": 41,
        "linear_sensitivity_per_unit": 1.0,
        "interpretation": "descriptive_prognostic_association_not_causal",
        "dependence": {
            "schema_version": "easyicu.planned_dependence/1", "variance_estimator": "cluster_robust",
            "cluster_unit": "patient", "group_source": "cluster_key", "group_derivation": "identity", "delimiter": None,
        } if clustered else None,
    }
    return build_current_case_scientific_runtime_authority(body)


def _draft(targets):
    primary = AnalysisStep(
        step_id="primary", planned_analysis_role="primary", intent="Fit the primary model.",
        method="adjusted_association_models", inputs=["dataset:analysis_cohort"],
        expected_outputs=["table:adjusted_association_estimates"],
    )
    checks = [AnalysisStep(
        step_id=f"form_{target}", planned_analysis_role="sensitivity", intent="Refit the specified model term.",
        method="restricted_cubic_spline_sensitivity", inputs=["table:adjusted_association_estimates"],
        expected_outputs=[f"table:form_{target}"], sensitivity_spec_ids=[f"shape_{target}"],
        functional_form_spec=FunctionalFormSpec(target_column=target, knot_quantiles=(0.1, 0.5, 0.9)),
    ) for target in targets]
    return AnalysisPlan(research_question="Estimate a synthetic association.", steps=[primary, *checks])


def _synthetic_frame():
    rng = np.random.default_rng(73051)
    n = 600
    measure = rng.uniform(22., 88., n)
    exposure = rng.lognormal(0., .55, n)
    logit = -2.8 + .25 * exposure + .004 * (measure - 52.) ** 2
    events = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    frame = pd.DataFrame({
        "synthetic_marker": exposure, "baseline_measure": measure, "baseline_group": rng.choice(["A", "B"], n),
        "event_flag": events, "event_hours": np.where(events, 72., np.nan), "observation_days": 5.,
        "other_clock_days": 5., "cluster_key": np.repeat(np.arange(n // 2), 2),
        "baseline_score": rng.integers(0, 6, n).astype(float),
    })
    frame.loc[0, ["event_flag", "event_hours"]] = [1, 12.]
    frame.loc[1, ["observation_days", "other_clock_days"]] = .5
    frame.loc[2, "baseline_measure"] = np.nan
    # The reviewed clock includes this row even though the other clock would exclude it.
    frame.loc[3, "other_clock_days"] = .25
    return frame


def _register_input(store, root, key, path, step_id):
    data = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    record = store.register_file(
        kind="table", description=f"Synthetic fixture {key}", source_path=path,
        evidence_id="fixture_" + key.partition(":")[2], produced_by_step=step_id,
        generation_mode="deterministic_standard",
    )
    return {
        "relative_path": record.relative_path, "sha256": record.sha256,
        "declared_kind": key.partition(":")[0], "evidence_kind": "table",
        "product": key.partition(":")[2], "evidence_id": record.evidence_id,
        "product_contract": {"columns": list(data.columns), "row_count": len(data)},
        "consumption_contract": {"input_key": key, "mode": "all_rows", "artifact_sha256": record.sha256},
    }


def _robust_step():
    products = {
        "primary_or": "primary_effect", "complete_case_n": "complete_case_n",
        "robustness_summary": "robustness_summary", "missingness_strategy_notes": "missingness_strategy_notes",
        "robustness_matrix": "robustness_matrix",
    }
    return AnalysisStep.model_validate({
        "step_id": "robustness", "planned_analysis_role": "sensitivity",
        "intent": "Compare the actual effects of every planned adjustment-form refit.",
        "method": "robustness_sensitivity", "inputs": [],
        "sensitivity_spec_ids": ["complete_cases"],
        "expected_outputs": ["statistic:primary_or", "statistic:complete_case_n",
                             "table:robustness_summary", "log:missingness_strategy_notes", "table:robustness_matrix"],
        "robustness_replay_spec": {"products": [{"product_id": k, "output": v} for k, v in products.items()]},
    })


def _execute_scaffold(step, plan, authority, projection, root, manifest):
    selected = select_standard_executor(
        step, plan=plan, current_case_scientific_runtime_authority=authority,
        scientific_runtime_projection_sha256=projection.runtime_projection_sha256,
    )
    assert selected is not None
    manifest_path = root / f"{step.step_id}_inputs.json"
    manifest_path.write_text(json.dumps(manifest))
    out = root / step.step_id
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EASYICU_RUN_DIR", str(root))
        patch.setenv("EASYICU_RESOLVED_INPUTS_JSON", str(manifest_path))
        patch.setenv("STEP_OUT_DIR", str(out))
        exec(compile(selected.code, "<native fixture scaffold>", "exec"), {})
    return json.loads((out / "step_summary.json").read_text())


def _prepare(root, *, clustered=False, targets=("baseline_measure",)):
    authority = _runtime(clustered=clustered)
    projection = SimpleNamespace(runtime_projection_sha256=canonical_sha256({"runtime": authority.execution_contract_sha256}))
    draft = _draft(targets)
    spec = RobustnessSpec(
        spec_id="complete_cases", axis="missing", description="Document the actual primary complete-case set.",
        missing_override={"strategy": "complete_case", "variables": list(authority.model_complete_case_columns)},
    )
    plan = authority.bind_plan(draft.model_copy(update={
        "steps": [*draft.steps, _robust_step()], "robustness_specs": [spec],
    }))
    authority.validate_plan(plan)
    frame = _synthetic_frame()
    frame.to_parquet(root / "cohort.parquet", index=False)
    before = hashlib.sha256((root / "cohort.parquet").read_bytes()).hexdigest()
    run_landmark_spline_association(
        frame=frame, authority=authority, runtime_projection_sha256=projection.runtime_projection_sha256,
        out_dir=root / "primary",
    )
    store = EvidenceStore(root, enforcement_mode="strict")
    write_locked_robustness_specs(run_dir=root, plan=plan, evidence=store, prompt_pack_version=None, llm_signature="offline-fixture")
    context = ResearchContext(
        research_question=plan.research_question,
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": len(frame)},
        primary_exposure=authority.exposure_column,
        target_outcome=authority.outcome_column,
        variables=[
            ConceptDescriptor(
                name=column, dtype=str(frame.dtypes[column]), description=column.replace("_", " "),
                unit="units" if column == authority.exposure_column else None,
            )
            for column in authority.required_columns
        ],
    )
    shared = {}
    for key, payload in (("context", context.model_dump(mode="json")), ("plan", plan.model_dump(mode="json"))):
        path = root / f"{key}.json"
        path.write_text(json.dumps(payload))
        shared[key] = {"relative_path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    inputs = {"dataset:analysis_cohort": _register_input(store, root, "dataset:analysis_cohort", root / "cohort.parquet", "cohort")}
    for key in (authority.downstream_parent_product, authority.linear_sensitivity_product):
        inputs[key] = _register_input(store, root, key, root / "primary" / f"{key.partition(':')[2]}.csv", plan.steps[0].step_id)
    records, child_outputs = [], {}
    for step in plan.steps[1:]:
        manifest = {"step_id": step.step_id, **shared, "inputs": {key: inputs[key] for key in step.inputs if ":" in key}}
        summary = _execute_scaffold(step, plan, authority, projection, root, manifest)
        if step.functional_form_spec is not None:
            child_outputs[step.step_id] = summary
            for key, filename in summary["output_files"].items():
                inputs[key] = _register_input(store, root, key, root / step.step_id / filename, step.step_id)
        record = store.register_json(
            kind="statistic", description=f"Synthetic native summary {step.step_id}", payload=summary,
            filename=f"{step.step_id}_summary.json", evidence_id=f"summary_{step.step_id}",
            produced_by_step=step.step_id, generation_mode="deterministic_standard",
        )
        store.register_step_summary_numerics(step_id=step.step_id, evidence_id=record.evidence_id, summary=summary)
        records.append({"step_id": step.step_id, "status": "ok", "generation_mode": "deterministic_standard",
                        "step_summary": summary, "step_summary_evidence_id": record.evidence_id, "evidence_ids": [record.evidence_id]})
    assert hashlib.sha256((root / "cohort.parquet").read_bytes()).hexdigest() == before
    return SimpleNamespace(root=root, authority=authority, projection=projection, plan=plan,
                           frame=frame, inputs=inputs, children=child_outputs, summary=summary,
                           store=store, records=records)


def test_binding_orders_covariate_effect_producer_before_robustness_consumer():
    authority = _runtime(clustered=False)
    draft = authority.bind_plan(_draft(("baseline_measure",)))
    form_step = draft.steps[1]
    robustness = _robust_step()
    spec = RobustnessSpec(
        spec_id="complete_cases",
        axis="missing",
        description="Document the actual primary complete-case set.",
        missing_override={
            "strategy": "complete_case",
            "variables": list(authority.model_complete_case_columns),
        },
    )

    bound = authority.bind_plan(
        draft.model_copy(
            update={
                "steps": [draft.steps[0], robustness, form_step],
                "robustness_specs": [spec],
            }
        )
    )

    step_ids = [step.step_id for step in bound.steps]
    assert step_ids.index(form_step.step_id) < step_ids.index(robustness.step_id)
    rebound_robustness = next(step for step in bound.steps if step.step_id == robustness.step_id)
    assert set(form_step.expected_outputs[1:]) <= set(rebound_robustness.inputs)
    authority.validate_plan(bound)


@pytest.fixture(scope="module")
def effects(tmp_path_factory):
    return _prepare(tmp_path_factory.mktemp("functional-effects"), targets=("baseline_measure", "baseline_score"), clustered=True)


def _consume_arguments(fixture, child_index=1):
    step = fixture.plan.steps[child_index]
    authority = fixture.authority
    def read(key):
        return pd.read_csv(fixture.root / fixture.inputs[key]["relative_path"])
    primary = {}
    for key in (authority.downstream_parent_product, authority.linear_sensitivity_product):
        primary[key] = load_typed_input(
            input_key=key, run_dir=fixture.root,
            resolved_inputs={"step_id": "check", "inputs": fixture.inputs}, step_id="check",
            require_consumption_contract=True,
        )
    return dict(
        step=step, authority=authority, runtime_projection_sha256=fixture.projection.runtime_projection_sha256,
        curve=read(step.expected_outputs[1]), points=read(step.expected_outputs[2]),
        contrasts=read(authority.downstream_parent_product), linear_sensitivity=read(authority.linear_sensitivity_product),
        primary_input_bindings=primary,
    )


def test_full_plan_to_native_effects_robustness_claims_and_strict_numbers(effects):
    from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
    from easyicu.research_agent.reporting.writer_evidence import _render_writer_evidence_digest_v2

    summary = effects.summary
    assert summary["complete_case_n"] == 597
    assert summary["n_converged_variants"] == 3  # linear exposure + two refits, not four point rows
    matrix = pd.DataFrame(summary["robustness_rows"])
    assert matrix.loc[matrix.axis == "missing", "independent_variant"].tolist() == [False]
    primary_coordinates = set(matrix.loc[matrix.axis == "primary", "contrast_id"])
    for child_index, target in enumerate(("baseline_measure", "baseline_score"), start=1):
        rows = matrix[matrix.spec_id == f"shape_{target}"]
        assert len(rows) == 2 and set(rows.contrast_id) == primary_coordinates
        contract = consume_functional_form_effects(**_consume_arguments(effects, child_index))
        assert contract.n == 597 and contract.cluster_count == 299
        assert contract.observation_duration_column == "observation_days"
        child = effects.children[f"form_{target}"]
        assert "parameter_values" not in json.dumps(child)
        contract_json = _consume_arguments(effects, child_index)["curve"].functional_form_effects_json.iloc[0]
        assert child["functional_form_effect_products"]["contract_sha256"] == hashlib.sha256(contract_json.encode()).hexdigest()
        assert len(child["output_files"]) == 3
        assert contract.primary_exposure_nonlinearity_p_value == pytest.approx(
            _consume_arguments(effects)["linear_sensitivity"].iloc[0].nonlinearity_p_value,
        )
    claims = derive_scientific_claim_drafts(summary)
    assert len(claims) == 7
    assert [c.analysis_role for c in claims] == ["primary", "primary", "sensitivity", "sensitivity", "sensitivity", "sensitivity", "sensitivity"]
    assert all("shape_" not in claim.estimand for claim in claims[3:])
    for target in ("baseline_measure", "baseline_score"):
        reader_target = target.replace("_", " ")
        assert any(
            f"prespecified sensitivity: {reader_target} modeled with its reviewed restricted cubic spline"
            in claim.estimand for claim in claims[3:]
        )
    scaffold = "## Results\n\n" + "\n\n".join(claim.placeholder for claim in effects.store.scientific_claims())
    bound = effects.store.bind_manuscript(scaffold, per_step_records=effects.records)
    _, bindings, untraced = bind_numeric_values(bound, evidence=effects.store, per_step_records=effects.records)
    assert not untraced
    for claim in claims[3:]:
        for value in (claim.point_estimate, claim.interval_lower, claim.interval_upper):
            assert any(float(item.canonical) == pytest.approx(value) for item in bindings.values())
    digest = _render_writer_evidence_digest_v2(effects.records, run_dir=effects.root, evidence=effects.store)
    for forbidden in ("covariance_matrix", "parameter_values", "contrast_vector", "functional_form_effects_json"):
        assert forbidden not in digest
        assert all(forbidden not in claim.source_field for claim in effects.store.numeric_claims())
    assert "shape_baseline_measure" not in digest and "shape_baseline_score" not in digest
    assert "prespecified sensitivity: baseline measure modeled" in digest
    assert "prespecified sensitivity: baseline score modeled" in digest
    assert len(digest.encode()) < 64 * 1024
    (effects.root / "writer-digest.txt").write_text(digest)
    (effects.root / "projection-receipt.json").write_text(json.dumps({
        "synthetic_only": True, "provider_calls": 0,
        "continuous_adjustment_targets": ["baseline_measure", "baseline_score"],
        "n": summary["complete_case_n"], "clusters": contract.cluster_count,
        "independent_variants": summary["n_converged_variants"],
        "native_scientific_claims": len(claims),
        "functional_form_sensitivity_claims": len(claims[3:]),
        "strict_untraced": len(untraced), "strict_bound_unique_values": len(bindings),
        "writer_digest_bytes": len(digest.encode()),
        "parameter_covariance_numeric_leaves": 0,
        "raw_contract_json_in_writer": False,
    }, indent=2) + "\n")


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("target", ["baseline_measure", "baseline_score"])
def test_full_curve_matches_independent_truncated_power_basis(tmp_path, clustered, target):
    import statsmodels.api as sm

    fixture = _prepare(tmp_path, clustered=clustered, targets=(target,))
    arguments = _consume_arguments(fixture)
    contract = consume_functional_form_effects(**arguments)
    source = fixture.frame
    rows = source.loc[((source.event_flag == 0) | (source.event_hours > 24)) & (source.observation_days >= 1)].dropna(
        subset=["synthetic_marker", "event_flag", "baseline_measure", "baseline_group", "baseline_score"],
    )
    assert 3 in rows.index and rows.loc[3, "other_clock_days"] < 1
    def nonlinear(values, knots):
        lo, mid, hi = knots
        return (np.maximum(values - lo, 0)**3 - np.maximum(values - mid, 0)**3 * (hi-lo)/(hi-mid)
                + np.maximum(values-hi, 0)**3 * (mid-lo)/(hi-mid)) / (hi-lo)**2
    exposure_knots = np.quantile(rows.synthetic_marker, [.1, .5, .9])
    design = pd.DataFrame({
        "const": 1., "exposure": rows.synthetic_marker, "exposure_nonlinear": nonlinear(rows.synthetic_marker, exposure_knots),
        "measure": rows.baseline_measure, "group_B": (rows.baseline_group == "B").astype(float), "score": rows.baseline_score,
        "target_nonlinear": nonlinear(rows[target], np.quantile(rows[target], [.1, .5, .9])),
    })
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": rows.cluster_key}} if clustered else {}
    fit = sm.GLM(rows.event_flag, design, family=sm.families.Binomial()).fit(maxiter=200, **kwargs)
    curve = arguments["curve"]
    grid = curve.exposure_value.to_numpy()
    vectors = np.zeros((len(grid), design.shape[1]))
    vectors[:, 1] = grid - contract.reference
    vectors[:, 2] = nonlinear(grid, exposure_knots) - nonlinear(contract.reference, exposure_knots)
    eta = vectors @ np.asarray(fit.params)
    se = np.sqrt(np.einsum("ij,jk,ik->i", vectors, np.asarray(fit.cov_params()), vectors))
    expected = np.exp(np.column_stack([eta, eta - 1.96*se, eta + 1.96*se]))
    np.testing.assert_allclose(curve[["adjusted_odds_ratio", "ci_low", "ci_high"]], expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("analysis_role", "analysis_only"), ("analysis_role", "primary"),
    ("independent_refit", False), ("step_id", "foreign"), ("spec_id", "foreign"),
    ("exposure", "foreign"), ("outcome_time_column", "foreign"),
    ("observation_duration_column", "other_clock_days"), ("landmark_hours", 12.),
    ("runtime_projection_sha256", "d"*64), ("execution_contract_sha256", "d"*64),
    ("protocol_content_sha256", "d"*64), ("n", 598), ("events", 599),
    ("cluster_count", 298), ("reference", 42.), ("primary_exposure_nonlinearity_p_value", .999),
])
def test_wrong_scientific_identity_never_becomes_robustness(effects, field, value):
    arguments = _consume_arguments(effects)
    for key in ("curve", "points"):
        contract = json.loads(arguments[key].functional_form_effects_json.iloc[0])
        contract[field] = value
        arguments[key]["functional_form_effects_json"] = json.dumps(contract)
    with pytest.raises(ValueError):
        consume_functional_form_effects(**arguments)


@pytest.mark.parametrize("mutation", ["fit_only", "missing_point", "partial_curve", "ci", "coordinate", "vector", "different_parent", "mixed_receipt"])
def test_incomplete_or_forged_effect_products_fail_closed(effects, mutation):
    arguments = _consume_arguments(effects)
    if mutation == "fit_only":
        arguments["curve"] = pd.DataFrame([{"spline_aic": 123., "nonlinearity_p_value": .01}])
    elif mutation == "missing_point":
        arguments["points"] = arguments["points"].iloc[:1]
    elif mutation == "partial_curve":
        arguments["curve"] = arguments["curve"].iloc[:-1]
    elif mutation == "ci":
        arguments["curve"].loc[4, "ci_high"] *= 1.02
    elif mutation == "coordinate":
        arguments["curve"].loc[4, "exposure_value"] += .01
    elif mutation == "vector":
        values = json.loads(arguments["curve"].loc[4, "contrast_vector"])
        values[0] = .1
        arguments["curve"].loc[4, "contrast_vector"] = json.dumps(values)
    else:
        for key in (("curve", "points") if mutation == "different_parent" else ("curve",)):
            contract = json.loads(arguments[key].functional_form_effects_json.iloc[0])
            contract["input_bindings"][1]["sha256"] = "d"*64
            arguments[key]["functional_form_effects_json"] = json.dumps(contract)
    with pytest.raises(ValueError):
        consume_functional_form_effects(**arguments)


@pytest.mark.parametrize("mutation", ["old_single_output", "missing_curve_edge", "producer_after_consumer"])
def test_incomplete_approved_plan_requires_revision(effects, mutation):
    plan = effects.plan.model_copy(deep=True)
    if mutation == "old_single_output":
        plan.steps[1].expected_outputs = plan.steps[1].expected_outputs[:1]
    elif mutation == "missing_curve_edge":
        plan.steps[-1].inputs.remove(plan.steps[1].expected_outputs[1])
    else:
        plan.steps = [plan.steps[0], plan.steps[-1], *plan.steps[1:-1]]
    with pytest.raises(ValueError):
        effects.authority.validate_plan(plan)


def test_alternate_claims_cannot_lose_their_curve_or_become_primary(effects):
    summary = copy.deepcopy(effects.summary)
    summary["functional_form_effect_sources"][0]["curve_evidence_id"] = "unconsumed"
    with pytest.raises(ValueError, match="both consumed"):
        derive_scientific_claim_drafts(summary)
    summary = copy.deepcopy(effects.summary)
    summary["reportable_model_contrasts"]["contrasts"][3]["kind"] = "spline_point"
    with pytest.raises(ValueError):
        derive_scientific_claim_drafts(summary)


@pytest.mark.parametrize("mutation", ["wrong_parent_effect", "missing_lineage", "nonconverged"])
def test_invalid_refit_never_writes_success_products(effects, tmp_path, monkeypatch, mutation):
    from easyicu.research_agent.execution.runners.landmark_spline_functional_form_executor import run_landmark_spline_functional_form
    from easyicu.research_agent.execution.runners import landmark_spline_fit

    arguments = _consume_arguments(effects)
    receipts = effects.children["form_baseline_measure"]["input_bindings"]
    if mutation == "wrong_parent_effect":
        arguments["contrasts"].loc[0, "adjusted_odds_ratio"] *= 1.01
    elif mutation == "missing_lineage":
        receipts = receipts[:2]
    else:
        original = landmark_spline_fit.fit_binomial_model
        def failed_fit(**kwargs):
            fit, clusters = original(**kwargs)
            fit.converged = False
            return fit, clusters
        monkeypatch.setattr(landmark_spline_fit, "fit_binomial_model", failed_fit)
    with pytest.raises(ValueError):
        run_landmark_spline_functional_form(
            step=arguments["step"], authority=effects.authority,
            runtime_projection_sha256=effects.projection.runtime_projection_sha256,
            linear_sensitivity=arguments["linear_sensitivity"],
            linear_evidence_id=effects.inputs[effects.authority.linear_sensitivity_product]["evidence_id"],
            cohort_frame=effects.frame, primary_contrasts=arguments["contrasts"], input_bindings=receipts,
            out_dir=tmp_path / "failed",
        )
    assert not (tmp_path / "failed").exists()
