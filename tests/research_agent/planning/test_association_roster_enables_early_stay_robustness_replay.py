"""End-to-end association roster -> menu -> fill -> compile -> deterministic replay.

On a synthetic export that provides ``los_icu`` (days), an association-style
roster carries ``los_icu`` as a host-owned, non-analysis column.  The host
robustness menu offers ``host_exclude_stays_under_24h``,
``fill_foundation_variants`` locks it, the progressive compiler and typed
binding validator accept it, plan-stage scientific review clears the empty-menu
blocker, and the deterministic robustness replay builds the restricted cohort
and produces a variant estimate with smaller ``n`` that differs from the
primary.  On an identical export without ``los_icu``, the empty-menu stop is
unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from easyicu.concept.metadata_projection import ConceptColumnRole
from easyicu.concept.metadata_sidecar import (
    EXPORT_PHYSICAL_SCOPE,
    ColumnMetadataFileBinding,
    ColumnMetadataSidecar,
    TimeCoordinate,
    write_content_addressed_sidecar,
)
from easyicu.research_agent.acquisition.foundation import acquire_universe_for_question
from easyicu.research_agent.agents.progressive_variant_fill import (
    fill_foundation_variants,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.cohort.schema import (
    validate_plan_typed_bindings_against_context,
)
from easyicu.research_agent.execution.runners.deterministic_robustness import (
    _find_structured_primary_model_source,
    _replay_primary_model_for_cohort,
)
from easyicu.research_agent.intake import export_package as intake
from easyicu.research_agent.planning.progressive_compiler import (
    compile_progressive_plan,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
    ProgressivePlanSkeleton,
)
from easyicu.research_agent.planning.robustness_variant_menu import (
    EARLY_STAY_SPEC_ID,
    build_variant_menu,
)
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.research_context.builder import build_research_context
from easyicu.webserver import research_launch_scientific
from tests.support.published_export import record_member_digests
from tests.support.typed_export import metadata_binding

_PRIMARY_MODEL_SCRIPT = """\
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

cohort_path = Path(os.environ["COHORT_PARQUET"])
out_dir = Path(os.environ["STEP_OUT_DIR"])
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(cohort_path)
work = df[["hr_max", "age", "sex", "death"]].dropna().copy()
work["sex_m"] = (work["sex"].astype(str) == "M").astype(float)
X = sm.add_constant(work[["hr_max", "age", "sex_m"]].astype(float), has_constant="add")
y = work["death"].astype(int)
fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
beta = float(fit.params["hr_max"])
se = float(fit.bse["hr_max"])
or_val = float(np.exp(beta))
ci_low = float(np.exp(beta - 1.96 * se))
ci_high = float(np.exp(beta + 1.96 * se))

coef_df = pd.DataFrame(
    [
        {
            "model_id": "primary",
            "term": "hr_max",
            "term_role": "exposure",
            "source_variable": "hr_max",
            "odds_ratio": or_val,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "std_error": se,
        },
        {
            "model_id": "primary",
            "term": "age",
            "term_role": "covariate",
            "source_variable": "age",
            "odds_ratio": float(np.exp(fit.params["age"])),
            "ci_low": float(np.exp(fit.params["age"] - 1.96 * fit.bse["age"])),
            "ci_high": float(np.exp(fit.params["age"] + 1.96 * fit.bse["age"])),
            "std_error": float(fit.bse["age"]),
        },
    ]
)
coef_path = out_dir / "adjusted_association_coefficients.csv"
coef_df.to_csv(coef_path, index=False)

summary = {
    "status": "ok",
    "primary_exposure": "hr_max",
    "primary_model_id": "primary",
    "primary_model_n": int(len(work)),
    "primary_or": or_val,
    "primary_ci_low": ci_low,
    "primary_ci_high": ci_high,
    "coefficient_table": "adjusted_association_coefficients.csv",
    "diagnostic_companions": {"coefficients": "adjusted_association_coefficients.csv"},
    "analysis_definition": {
        "exposure": "hr_max",
        "outcome": "death",
        "covariates": ["age", "sex"],
    },
    "model_contracts": [
        {
            "model_id": "primary",
            "analysis_role": "primary",
            "exposure_role": "primary",
            "exposure_source": "hr_max",
            "exposure_expression": "hr_max",
            "analysis_set": "source_aware",
            "n": int(len(work)),
            "event_n": int(y.sum()),
            "fit_status": "fitted",
            "converged": bool(fit.converged),
            "fit_method": "statsmodels_glm_binomial",
        }
    ],
}
(out_dir / "step_summary.json").write_text(json.dumps(summary), encoding="utf-8")
"""


def _write_synthetic_export(root: Path, *, with_los: bool, n_stays: int = 180) -> Path:
    root.mkdir(parents=True)
    rng = np.random.default_rng(202611)
    stay_ids = np.arange(1, n_stays + 1, dtype=np.int64)
    ages = np.round(rng.uniform(30.0, 82.0, size=n_stays), 1)
    sexes = np.where(rng.random(n_stays) < 0.52, "M", "F")
    hr_values = np.round(rng.normal(92.0, 18.0, size=n_stays), 1)
    # 45 short stays (<= 1.0 day) with higher baseline mortality, about 140 longer stays (> 1.0 day).
    n_short = 45
    los_days = np.concatenate(
        [
            np.round(rng.uniform(0.15, 0.90, size=n_short), 3),
            np.round(rng.uniform(1.30, 12.0, size=n_stays - n_short), 3),
        ]
    )
    short_flag = np.arange(n_stays) < n_short
    logits = (
        -2.2
        + np.where(short_flag, 0.055, 0.015) * (hr_values - 90.0)
        + 0.02 * (ages - 60.0)
        + np.where(short_flag, 1.1, 0.0)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    deaths = (rng.random(n_stays) < probs).astype(bool)

    demo_df = pd.DataFrame({"stay_id": stay_ids, "age": ages, "sex": sexes})
    vitals_df = pd.DataFrame(
        {
            "stay_id": stay_ids,
            "charttime": np.full(n_stays, 3.0, dtype=np.float64),
            "hr": hr_values,
        }
    )
    outcome_data: dict[str, Any] = {"stay_id": stay_ids, "death": deaths}
    if with_los:
        outcome_data["los_icu"] = los_days
    outcome_df = pd.DataFrame(outcome_data)

    demo_df.to_parquet(root / "demographics.parquet", index=False)
    vitals_df.to_parquet(root / "vitals.parquet", index=False)
    outcome_df.to_parquet(root / "outcome.parquet", index=False)

    demo_binding = ColumnMetadataFileBinding(
        relative_path="demographics.parquet",
        module="demographics",
        identity_column="stay_id",
        time_coordinates=(),
        columns={
            "age": metadata_binding("age", "age", ConceptColumnRole.VALUE),
            "sex": metadata_binding("sex", "sex", ConceptColumnRole.VALUE),
        },
    )
    vitals_binding = ColumnMetadataFileBinding(
        relative_path="vitals.parquet",
        module="vitals",
        identity_column="stay_id",
        time_coordinates=(TimeCoordinate(column="charttime", origin="icu_admission", unit="h"),),
        columns={
            "hr": metadata_binding("hr", "hr", ConceptColumnRole.VALUE),
        },
    )
    outcome_cols: dict[str, Any] = {
        "death": metadata_binding("death", "death", ConceptColumnRole.EVENT_STATUS),
    }
    if with_los:
        outcome_cols["los_icu"] = metadata_binding("los_icu", "los_icu", ConceptColumnRole.VALUE)
    outcome_binding = ColumnMetadataFileBinding(
        relative_path="outcome.parquet",
        module="outcome",
        identity_column="stay_id",
        time_coordinates=(),
        columns=outcome_cols,
    )
    sidecar = ColumnMetadataSidecar(
        source_database="miiv",
        source_database_class_prefixes=(),
        scope=EXPORT_PHYSICAL_SCOPE,
        files=(demo_binding, vitals_binding, outcome_binding),
    )
    sidecar_ref = write_content_addressed_sidecar(root, sidecar)
    outcome_ids = ["death", *(["los_icu"] if with_los else [])]
    (root / intake.NATIVE_MANIFEST).write_text(
        json.dumps(
            {
                "schema_version": intake.NATIVE_MANIFEST_SCHEMA_V2,
                "time_window_authority": {
                    "required": True,
                    "source": "outcome.los_icu",
                    "bounded_stays": n_stays,
                },
                "database": "miiv",
                "format": "parquet",
                "concept_selection": {
                    "mode": "explicit",
                    "modules": {
                        "demographics": ["age", "sex"],
                        "vitals": ["hr"],
                        "outcome": outcome_ids,
                    },
                },
                "files": [
                    {
                        "file": "demographics.parquet",
                        "module": "demographics",
                        "concepts": 2,
                        "concept_ids": ["age", "sex"],
                        "rows": len(demo_df),
                        "column_metadata_columns": list(demo_binding.columns),
                    },
                    {
                        "file": "vitals.parquet",
                        "module": "vitals",
                        "concepts": 1,
                        "concept_ids": ["hr"],
                        "rows": len(vitals_df),
                        "column_metadata_columns": list(vitals_binding.columns),
                    },
                    {
                        "file": "outcome.parquet",
                        "module": "outcome",
                        "concepts": len(outcome_ids),
                        "concept_ids": outcome_ids,
                        "rows": len(outcome_df),
                        "column_metadata_columns": list(outcome_binding.columns),
                    },
                ],
                "feature_definitions": {"included": False},
                "column_metadata": sidecar_ref.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    record_member_digests(root)
    return root


def _skeleton_payload(question: str) -> dict[str, Any]:
    model_vars = ["hr_max", "death", "age", "sex"]
    return {
        "schema_version": "easyicu.progressive_plan_skeleton/1",
        "analysis_type": "association_study",
        "cohort": {
            "name": "primary_all_stays",
            "selection_mode": "all_input_rows",
            "inclusion": [],
            "exclusion": [],
        },
        "design_selection": {
            "execution_tier": "article",
            "candidates": [
                {
                    "design_id": "adjusted_assoc_primary",
                    "analysis_type": "association_study",
                    "estimand": "Adjusted odds ratio for death per 1 bpm increase in hr_max.",
                    "time_zero": "ICU admission",
                    "observation_window": "First 24 h exposure; in-hospital mortality",
                    "primary_method": "Multivariable logistic regression",
                    "required_variables": model_vars,
                    "assumptions": ["Correctly specified linear association."],
                    "literature_citation_keys": ["strobe_2007", "record_2015"],
                    "novelty_positioning": "Synthetic verification fixture.",
                    "figure_role": "Adjusted odds ratio and sensitivity comparison.",
                    "supports": "Adjusted observational association.",
                    "cannot_prove": "Causal treatment effect.",
                    "reviewable_plan": [
                        "Include all eligible ICU stays in the prepared synthetic export.",
                        "Summarise first-24h maximum heart rate as the primary exposure.",
                        "Use in-hospital mortality as the binary outcome.",
                        "Adjust for baseline age and sex in a logistic regression model.",
                        "Audit missingness and run complete-case verification.",
                        "Run host-defined early-stay cohort sensitivity replay.",
                    ],
                    "disposition": "selected",
                    "decision_reason": "Prespecified adjusted association model.",
                },
                {
                    "design_id": "unadjusted_assoc",
                    "analysis_type": "association_study",
                    "estimand": "Unadjusted hr_max contrast.",
                    "time_zero": "ICU admission",
                    "observation_window": "First 24 h exposure",
                    "primary_method": "Unadjusted comparison",
                    "required_variables": ["hr_max", "death"],
                    "assumptions": ["No confounding."],
                    "novelty_positioning": "Comparator.",
                    "figure_role": "Crude contrast.",
                    "supports": "Crude difference.",
                    "cannot_prove": "Adjusted association.",
                    "disposition": "rejected",
                    "decision_reason": "Omits prespecified baseline covariates.",
                },
            ],
        },
        "display_labels": [
            {"key": "hr_max", "value": "First-24h maximum heart rate (bpm)"},
            {"key": "death", "value": "In-hospital mortality"},
            {"key": "age", "value": "Age (years)"},
            {"key": "sex", "value": "Sex"},
        ],
        "robustness_intents": [
            {
                "spec_id": "complete_case",
                "axis": "missing",
                "description": "Refit the primary model on complete cases.",
                "missing_strategy": "complete_case",
                "complete_case_variables": model_vars,
            }
        ],
        "steps": [
            {
                "step_id": "01_cohort",
                "planned_analysis_role": "auxiliary",
                "module_id": "cohort_definition",
                "objective": "Materialise the primary cohort and record flow counts.",
                "depends_on": [],
                "raw_inputs": ["stay_id", *model_vars],
                "product_inputs": [],
                "outputs": [
                    {"product_id": "artifact:analysis_cohort", "semantic_role": "analysis_cohort"},
                    {"product_id": "table:cohort_flow", "semantic_role": "cohort_flow"},
                ],
                "literature_bindings": [],
            },
            {
                "step_id": "02_table_one",
                "planned_analysis_role": "auxiliary",
                "module_id": "table_one",
                "objective": "Describe baseline characteristics stratified by mortality.",
                "depends_on": ["01_cohort"],
                "raw_inputs": ["death", "hr_max", "age", "sex"],
                "product_inputs": [
                    {"producer_step_id": "01_cohort", "product_id": "artifact:analysis_cohort"}
                ],
                "outputs": [{"product_id": "table:table_one", "semantic_role": "table_one"}],
                "table_one_group_by": "death",
                "table_one_mode": "descriptive_smd_only",
                "table_one_variables": [
                    {"name": "hr_max", "summary": "both"},
                    {"name": "age", "summary": "both"},
                    {"name": "sex", "summary": "count_percent"},
                ],
                "literature_bindings": [],
            },
            {
                "step_id": "03_primary",
                "planned_analysis_role": "primary",
                "module_id": "adjusted_association",
                "objective": "Estimate the prespecified adjusted association.",
                "depends_on": ["01_cohort"],
                "raw_inputs": model_vars,
                "product_inputs": [
                    {"producer_step_id": "01_cohort", "product_id": "artifact:analysis_cohort"}
                ],
                "outputs": [
                    {
                        "product_id": "table:adjusted_association_estimates",
                        "semantic_role": "adjusted_association_estimates",
                    },
                    {
                        "product_id": "table:adjusted_association_coefficients",
                        "semantic_role": "adjusted_association_model",
                    },
                ],
                "scientific_action_id": "association.adjusted_association",
                "primary_exposure": "hr_max",
                "outcome": "death",
                "outcome_type": "binary",
                "model_terms": [
                    {
                        "name": "hr_max",
                        "role": "exposure",
                        "coding": "continuous",
                    },
                    {
                        "name": "age",
                        "role": "covariate",
                        "coding": "continuous",
                        "clinical_rationale": "Baseline demographic confounder.",
                    },
                    {
                        "name": "sex",
                        "role": "covariate",
                        "coding": "binary",
                        "reference_level_index": 0,
                        "clinical_rationale": "Baseline demographic confounder.",
                    },
                ],
                "literature_bindings": [
                    {
                        "citation_key": "strobe_2007",
                        "design_elements": ["reporting", "estimand"],
                        "application": "Follow STROBE observational reporting guidance.",
                    },
                    {
                        "citation_key": "record_2015",
                        "design_elements": ["reporting"],
                        "application": "Follow RECORD routinely collected data guidance.",
                    },
                ],
            },
            {
                "step_id": "04_robustness",
                "planned_analysis_role": "sensitivity",
                "module_id": "robustness_replay",
                "objective": "Replay locked robustness specifications against primary model.",
                "depends_on": ["01_cohort", "03_primary"],
                "raw_inputs": model_vars,
                "product_inputs": [
                    {"producer_step_id": "01_cohort", "product_id": "artifact:analysis_cohort"},
                    {
                        "producer_step_id": "03_primary",
                        "product_id": "table:adjusted_association_estimates",
                    },
                ],
                "outputs": [
                    {"product_id": "table:robustness_matrix", "semantic_role": "robustness_matrix"},
                    {
                        "product_id": "table:robustness_summary",
                        "semantic_role": "robustness_summary",
                    },
                ],
                "literature_bindings": [],
            },
        ],
        "rationale": f"Synthetic end-to-end association plan for: {question}",
    }


def _outline_and_foundation(
    source: dict[str, Any],
) -> tuple[ProgressivePlanOutline, ProgressiveFoundationMaterialization]:
    outline = ProgressivePlanOutline.model_validate(
        {
            "schema_version": "easyicu.progressive_plan_outline/1",
            "analysis_type": source["analysis_type"],
            "cohort_objective": "Include all stays in the prepared synthetic export.",
            "design_selection": source["design_selection"],
            "steps": [
                {
                    "step_id": step["step_id"],
                    "planned_analysis_role": step["planned_analysis_role"],
                    "module_id": step["module_id"],
                    "objective": step["objective"],
                    "depends_on": list(step["depends_on"]),
                    "variable_names": list(step["raw_inputs"]),
                    "literature_citation_keys": [
                        b["citation_key"] for b in step["literature_bindings"]
                    ],
                    "scientific_action_id": step.get("scientific_action_id"),
                }
                for step in source["steps"]
            ],
            "rationale": source["rationale"],
        }
    )
    foundation = ProgressiveFoundationMaterialization.model_validate(
        {
            "schema_version": "easyicu.progressive_plan_foundation/1",
            "outline_sha256": canonical_sha256(outline.model_dump(mode="json")),
            "foundation": {
                "cohort": source["cohort"],
                "display_labels": source["display_labels"],
                "robustness_intents": source["robustness_intents"],
                "know_how_decisions": [],
            },
        }
    )
    return outline, foundation


def _register_primary_model_authority(
    run_dir: Path, *, cohort_parquet: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    step_id = "03_primary"
    step_dir = run_dir / "steps" / step_id
    outputs_dir = step_dir / "outputs"
    evidence_dir = run_dir / "evidence"
    outputs_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)

    script_path = step_dir / "analysis.py"
    script_path.write_text(_PRIMARY_MODEL_SCRIPT, encoding="utf-8")

    env = os.environ.copy()
    env["COHORT_PARQUET"] = str(cohort_parquet)
    env["STEP_OUT_DIR"] = str(outputs_dir)
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(step_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"primary script failed: {proc.stderr}"

    coef_path = outputs_dir / "adjusted_association_coefficients.csv"
    summary_path = outputs_dir / "step_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    script_sha = hashlib.sha256(script_path.read_bytes()).hexdigest()
    coef_sha = hashlib.sha256(coef_path.read_bytes()).hexdigest()
    summary_sha = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    code_copy = evidence_dir / "code_primary__analysis.py"
    coef_copy = evidence_dir / "table_coefficients__adjusted_association_coefficients.csv"
    summary_copy = evidence_dir / "stat_primary__step_summary.json"
    code_copy.write_bytes(script_path.read_bytes())
    coef_copy.write_bytes(coef_path.read_bytes())
    summary_copy.write_bytes(summary_path.read_bytes())

    evidence = [
        {
            "evidence_id": "code_primary",
            "kind": "code",
            "relative_path": str(code_copy.relative_to(run_dir)),
            "sha256": script_sha,
            "produced_by_step": step_id,
        },
        {
            "evidence_id": "table_coefficients",
            "kind": "table",
            "relative_path": str(coef_copy.relative_to(run_dir)),
            "sha256": coef_sha,
            "produced_by_step": step_id,
            "script_evidence_id": "code_primary",
        },
        {
            "evidence_id": "stat_primary",
            "kind": "statistic",
            "relative_path": str(summary_copy.relative_to(run_dir)),
            "sha256": summary_sha,
            "produced_by_step": step_id,
            "script_evidence_id": "code_primary",
        },
    ]
    record = {
        "step_id": step_id,
        "status": "ok",
        "planned_analysis_role": "primary",
        "analysis_request": {
            "step": {"step_id": step_id, "planned_analysis_role": "primary"}
        },
        "executed_code_sha256": script_sha,
        "evidence_ids": ["code_primary", "table_coefficients", "stat_primary"],
        "step_summary_evidence_id": "stat_primary",
        "step_summary": summary,
    }
    return record, evidence, summary


def test_association_roster_los_icu_enables_menu_fill_compile_and_deterministic_replay(
    tmp_path: Path,
) -> None:
    question = "Is first-24h maximum heart rate associated with in-hospital mortality?"
    study = {
        "id": "synthetic-e2e-assoc",
        "question": question,
        "modules": ["demographics", "vitals", "outcome"],
        "cohort": {},
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "covariate_selection": "exact",
        "covariates": ["age", "sex"],
        "covariate_rationales": {
            "age": "Baseline demographic confounder.",
            "sex": "Baseline demographic confounder.",
        },
        "covariate_temporal_roles": {"age": "baseline_static", "sex": "baseline_static"},
    }

    def _build_context_from_export(export_dir: Path, out_dir: Path):
        profile = research_launch_scientific._data_foundation_profile(
            export_path=str(export_dir),
            study=study,
            target="death",
            primary_exposure="hr",
            covariates=("age", "sex"),
        )
        acquisition = acquire_universe_for_question(
            export_dir=export_dir,
            question=question,
            llm=ScriptedMockLLMClient([]),
            output_dir=out_dir,
            stem="web_research_universe",
            target_outcome="death",
            primary_exposure_concept="hr",
            outcome_concepts=profile["outcome_concepts"],
            required_feature_concepts=profile["required_feature_concepts"],
            static_concepts=profile["static_concepts"],
            allowed_modules=profile["allowed_modules"],
            concept_selection_authority="host_exact",
            cohort_window=(0.0, 24.0),
            database="miiv",
            require_outcome=profile["require_outcome"],
            emit_trajectory=False,
        )
        assert not acquisition.blocked and acquisition.universe_path is not None
        context = build_research_context(
            research_question=question,
            cohort=acquisition.universe_path,
            cohort_name="synthetic_e2e_cohort",
            database="miiv",
            target_outcome="death",
            outcome_columns=("death",),
            primary_exposure="hr_max",
            user_preferences={
                "inferred_analysis_family": "association_study",
                "covariate_selection": "exact",
                "covariates": ["age", "sex"],
                "covariate_rationales": study["covariate_rationales"],
                "covariate_temporal_roles": study["covariate_temporal_roles"],
                "data_constraints": json.dumps(
                    {
                        "analysis_design": study["analysis_design"],
                        "materialization_window": {"anchor": "icu_admission", "hours": 24.0},
                    }
                ),
            },
        )
        return profile, acquisition, context

    # --- Case 1: export provides los_icu -> full chain succeeds and replays smaller cohort ---
    export_with = _write_synthetic_export(tmp_path / "export_with", with_los=True)
    profile_with, acq_with, ctx_with = _build_context_from_export(
        export_with, tmp_path / "materialized_with"
    )
    assert "los_icu" in profile_with["static_concepts"]
    assert ctx_with.variable("los_icu") is not None
    assert ctx_with.variable("los_icu").unit == "days"

    model_vars = ["hr_max", "death", "age", "sex"]
    menu_with = {
        entry.spec_id: entry
        for entry in build_variant_menu(ctx_with, model_variables=model_vars)
    }
    assert menu_with[EARLY_STAY_SPEC_ID].available is True
    (pred,) = menu_with[EARLY_STAY_SPEC_ID].intent.cohort_exclusion
    assert (pred.concept_id, pred.op, pred.value.number_value) == ("los_icu", "<=", 1.0)

    source_payload = _skeleton_payload(question)
    outline, foundation = _outline_and_foundation(source_payload)
    filled = fill_foundation_variants(foundation, context=ctx_with, outline=outline)
    assert [i.spec_id for i in filled.foundation.robustness_intents] == [
        "complete_case",
        EARLY_STAY_SPEC_ID,
    ]

    skeleton_with = ProgressivePlanSkeleton.model_validate(
        {
            **source_payload,
            "robustness_intents": [
                item.model_dump(mode="json")
                for item in filled.foundation.robustness_intents
            ],
        }
    )
    plan_with, _ = compile_progressive_plan(
        skeleton=skeleton_with,
        context=ctx_with,
        allowed_literature_citation_keys=["strobe_2007", "record_2015"],
    )
    validate_plan_typed_bindings_against_context(plan=plan_with, context=ctx_with)

    review_with = build_plan_scientific_review(context=ctx_with, plan=plan_with)
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" not in {
        f.code for f in review_with.findings
    }

    # Primary model & Table 1 never include los_icu as an analysis variable.
    table_one_step = next(s for s in plan_with.steps if s.step_id == "02_table_one")
    assert "los_icu" not in [v.name for v in table_one_step.table_one_spec.variables]
    primary_step = next(s for s in plan_with.steps if s.step_id == "03_primary")
    assert "los_icu" not in [t.name for t in primary_step.model_requirements[0].model_terms]

    # Deterministic robustness replay builds the restricted cohort and refits primary model.
    early_spec = next(
        spec for spec in plan_with.robustness_specs if spec.spec_id == EARLY_STAY_SPEC_ID
    )
    run_dir = tmp_path / "run_with"
    record, evidence, primary_summary = _register_primary_model_authority(
        run_dir, cohort_parquet=acq_with.universe_path
    )
    primary_source = _find_structured_primary_model_source(
        records=[record], run_dir=run_dir, evidence_records=evidence
    )
    assert primary_source is not None

    cohort_df = pd.read_parquet(acq_with.universe_path)
    replay_out = run_dir / "steps" / "04_robustness" / "outputs"
    replay = _replay_primary_model_for_cohort(
        spec=early_spec,
        source=primary_source,
        data=cohort_df,
        context=ctx_with,
        out_dir=replay_out,
    )
    assert replay["error"] is None, replay
    row = replay["row"]
    assert row.converged is True
    assert row.n == int((cohort_df["los_icu"] > 1.0).sum())
    assert row.n < primary_summary["primary_model_n"]
    assert row.point_estimate != primary_summary["primary_or"]

    # --- Case 2: export without los_icu -> unchanged roster and typed empty-menu stop ---
    export_without = _write_synthetic_export(tmp_path / "export_without", with_los=False)
    profile_without, _acq_without, ctx_without = _build_context_from_export(
        export_without, tmp_path / "materialized_without"
    )
    assert "los_icu" not in profile_without["static_concepts"]
    assert ctx_without.variable("los_icu") is None

    menu_without = build_variant_menu(ctx_without, model_variables=model_vars)
    assert all(not entry.available for entry in menu_without)

    filled_without = fill_foundation_variants(foundation, context=ctx_without, outline=outline)
    assert filled_without == foundation

    skeleton_without = ProgressivePlanSkeleton.model_validate(
        {
            **source_payload,
            "robustness_intents": [
                item.model_dump(mode="json")
                for item in filled_without.foundation.robustness_intents
            ],
        }
    )
    plan_without, _ = compile_progressive_plan(
        skeleton=skeleton_without,
        context=ctx_without,
        allowed_literature_citation_keys=["strobe_2007", "record_2015"],
    )
    review_without = build_plan_scientific_review(context=ctx_without, plan=plan_without)
    assert review_without.approval_allowed is False
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" in {
        f.code for f in review_without.findings
    }
