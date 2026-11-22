"""Failing-first tests for the host missing-data robustness variant menu (U35).

When the primary association analysis already equals complete case (e.g., exposure
missing for ~40% of rows while covariates are observed, or an explicitly declared
complete-case primary), the host menu must never offer ``host_complete_case`` as
its own sensitivity.  Instead it locks the host-owned stabilized inverse-probability
of selection weighting (IPW) variant with all parameters declared in the spec, or
records typed bilingual unavailability when the data cannot support IPW.
"""

from __future__ import annotations

from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveRobustnessIntent,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_variant_menu import (
    COMPLETE_CASE_SPEC_ID,
    IPW_COMPLETE_CASE_SPEC_ID,
    build_variant_menu,
    intent_is_independent,
    select_host_robustness_specs,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    ResearchContext,
    VariableRole,
)

MODEL_VARS = ["exposure_val", "outcome_flag", "baseline_num", "baseline_cat"]


def _synthetic_context(
    *,
    n_stays: int = 600,
    exposure_missing: int = 0,
    cov_num_missing: int = 0,
    cov_cat_missing: int = 0,
    include_covariates: bool = True,
) -> ResearchContext:
    def _profile(n_miss: int) -> MissingnessProfile:
        return MissingnessProfile(
            fraction_missing=n_miss / max(n_stays, 1),
            n_missing=n_miss,
            n_total=n_stays,
        )

    variables = [
        ConceptDescriptor(
            name="stay_id",
            role=VariableRole.ID,
            dtype="int64",
        ),
        ConceptDescriptor(
            name="exposure_val",
            role=VariableRole.LAB,
            dtype="float64",
            missingness=_profile(exposure_missing),
        ),
        ConceptDescriptor(
            name="outcome_flag",
            role=VariableRole.OUTCOME,
            dtype="int64",
            missingness=_profile(0),
        ),
    ]
    if include_covariates:
        variables.extend(
            [
                ConceptDescriptor(
                    name="baseline_num",
                    role=VariableRole.DEMOGRAPHIC,
                    dtype="float64",
                    missingness=_profile(cov_num_missing),
                ),
                ConceptDescriptor(
                    name="baseline_cat",
                    role=VariableRole.DEMOGRAPHIC,
                    dtype="object",
                    missingness=_profile(cov_cat_missing),
                ),
            ]
        )
    return ResearchContext(
        research_question=(
            "Estimate the adjusted association between exposure_val and outcome_flag."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_primary",
            database="synthetic",
            n_stays=n_stays,
            id_columns=["stay_id"],
            outcome_columns=["outcome_flag"],
        ),
        variables=variables,
        primary_exposure="exposure_val",
        target_outcome="outcome_flag",
    )


def test_primary_equal_to_complete_case_never_offers_complete_case_and_locks_ipw() -> None:
    # 40% MAR exposure missingness, covariates fully observed -> primary is already CC.
    ctx = _synthetic_context(n_stays=600, exposure_missing=240)

    menu = {
        entry.spec_id: entry
        for entry in build_variant_menu(ctx, model_variables=MODEL_VARS)
    }

    cc_entry = menu[COMPLETE_CASE_SPEC_ID]
    assert cc_entry.available is False
    assert cc_entry.intent is None
    assert cc_entry.spec is None
    assert "repeat the primary" in cc_entry.unavailable_en.lower()
    assert cc_entry.unavailable_zh

    # A planner complete-case intent on exposure-only missingness cannot vary primary.
    planner_cc = ProgressiveRobustnessIntent(
        spec_id="complete_case_primary_covariates",
        axis="missing",
        description="Refit the declared model on complete observations.",
        missing_strategy="complete_case",
        complete_case_variables=list(MODEL_VARS),
    )
    assert intent_is_independent(planner_cc, ctx, model_variables=MODEL_VARS) is False

    ipw_entry = menu[IPW_COMPLETE_CASE_SPEC_ID]
    assert ipw_entry.available is True
    assert ipw_entry.kind == "ipw_complete_case"
    assert ipw_entry.spec is not None
    override = ipw_entry.spec.missing_override
    assert isinstance(override, dict)
    assert override["strategy"] == "inverse_probability_weighting"
    assert override["variables"] == list(MODEL_VARS)
    assert override["selection_covariates"] == ["baseline_num", "baseline_cat"]
    assert override["stabilized"] is True
    assert override["truncate_quantiles"] == [0.01, 0.99]
    assert override["min_incomplete_rows"] == 10
    assert isinstance(override["seed"], int)

    # Selecting host specs beside a restating complete-case spec locks IPW and never adds CC.
    restating_cc = RobustnessSpec(
        spec_id="complete_case_primary_covariates",
        axis="missing",
        description="Complete-case restatement of the primary analysis.",
        missing_override={"strategy": "complete_case", "variables": list(MODEL_VARS)},
    )
    filled = select_host_robustness_specs(
        ctx,
        model_variables=MODEL_VARS,
        existing_specs=[restating_cc],
        primary_is_complete_case=True,
    )
    assert filled.has_independent_variant is True
    assert IPW_COMPLETE_CASE_SPEC_ID in filled.added
    assert COMPLETE_CASE_SPEC_ID not in filled.added
    assert any(spec.spec_id == IPW_COMPLETE_CASE_SPEC_ID for spec in filled.specs)

    # Idempotent: calling again adds nothing more.
    again = select_host_robustness_specs(
        ctx,
        model_variables=MODEL_VARS,
        existing_specs=filled.specs,
        primary_is_complete_case=True,
    )
    assert again.added == ()
    assert again.specs == filled.specs


def test_explicit_complete_case_primary_with_covariate_missingness_uses_observed_selection_covariates() -> None:
    ctx = _synthetic_context(
        n_stays=600,
        exposure_missing=0,
        cov_num_missing=120,
        cov_cat_missing=0,
    )

    # When primary is explicitly complete-case: never offer complete_case; IPW uses
    # only the observed pre-exposure covariate (baseline_cat).
    menu_cc = {
        entry.spec_id: entry
        for entry in build_variant_menu(
            ctx, model_variables=MODEL_VARS, primary_is_complete_case=True
        )
    }
    assert menu_cc[COMPLETE_CASE_SPEC_ID].available is False
    ipw_entry = menu_cc[IPW_COMPLETE_CASE_SPEC_ID]
    assert ipw_entry.available is True
    assert ipw_entry.spec is not None
    assert ipw_entry.spec.missing_override["selection_covariates"] == ["baseline_cat"]

    # When primary retains unmeasured covariate rows (primary_is_complete_case=False),
    # complete-case refit genuinely differs and remains available.
    menu_source_aware = {
        entry.spec_id: entry
        for entry in build_variant_menu(
            ctx, model_variables=MODEL_VARS, primary_is_complete_case=False
        )
    }
    assert menu_source_aware[COMPLETE_CASE_SPEC_ID].available is True


def test_ipw_menu_entry_records_typed_unavailability_when_data_cannot_support_it() -> None:
    # 1. Zero missing values.
    no_missing = _synthetic_context(n_stays=600, exposure_missing=0)
    entry_none = {
        e.spec_id: e for e in build_variant_menu(no_missing, model_variables=MODEL_VARS)
    }[IPW_COMPLETE_CASE_SPEC_ID]
    assert entry_none.available is False
    assert entry_none.spec is None
    assert entry_none.unavailable_en and entry_none.unavailable_zh

    # 2. Too few incomplete rows (4 < 10).
    too_few = _synthetic_context(n_stays=600, exposure_missing=4)
    entry_few = {
        e.spec_id: e for e in build_variant_menu(too_few, model_variables=MODEL_VARS)
    }[IPW_COMPLETE_CASE_SPEC_ID]
    assert entry_few.available is False
    assert "4" in entry_few.unavailable_en
    assert entry_few.unavailable_zh

    # 3. Exposure missing 40% but no pre-exposure covariates declared.
    no_covs = _synthetic_context(
        n_stays=600, exposure_missing=240, include_covariates=False
    )
    entry_no_covs = {
        e.spec_id: e
        for e in build_variant_menu(
            no_covs, model_variables=["exposure_val", "outcome_flag"]
        )
    }[IPW_COMPLETE_CASE_SPEC_ID]
    assert entry_no_covs.available is False
    assert "covariate" in entry_no_covs.unavailable_en.lower()
    assert entry_no_covs.unavailable_zh

    # 4. Every covariate has missing values while exposure/outcome are complete ->
    #    no fully observed pre-exposure covariate can predict selection.
    all_covs_missing = _synthetic_context(
        n_stays=600,
        exposure_missing=0,
        cov_num_missing=100,
        cov_cat_missing=80,
    )
    entry_all_covs = {
        e.spec_id: e
        for e in build_variant_menu(
            all_covs_missing,
            model_variables=MODEL_VARS,
            primary_is_complete_case=True,
        )
    }[IPW_COMPLETE_CASE_SPEC_ID]
    assert entry_all_covs.available is False
    assert entry_all_covs.unavailable_en and entry_all_covs.unavailable_zh
