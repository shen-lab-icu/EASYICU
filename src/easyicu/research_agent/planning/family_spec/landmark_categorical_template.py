"""Host template for the fixed-landmark association families.

Given a sealed :class:`FamilySpecRequest` and a validated
:class:`FamilyPlanSpec`, project the complete Progressive v2 skeleton — outline
(with the design selection), foundation, and every step materialization — from
typed facts.  The projection is deterministic and case-neutral: the only
question-specific text it carries is copied from the spec (reader labels,
covariate rationales, comparator applications) or from the StudyContext.  The
ordinary Progressive validators and compiler judge the result; this module
never relaxes them.

Two exposure kinds share the layout. A **categorical** exposure (closed
levels) gets treatment contrasts, an ordered trend when its levels are ordered
(at least three), and alternate-definition replays. A **continuous** exposure
gets a continuous primary term that the signed landmark spline runtime later
binds to its restricted-cubic-spline estimator, the exposure's companion
aggregates in the measurement audit, and a baseline table grouped by outcome.
Everything else — cohort, audit, absolute risk, robustness replay, covariate
functional forms, figure, report — is identical.

Step layout (mirrors the family's reference workflow):

0. ``study_population`` / ``exposure_occurrence`` -- only when the question
   asks how often a categorical exposure occurs: the host republishes the
   study cohort and the exposure's level distribution is reported on it,
   before the landmark restriction
1. ``cohort_definition``      landmark analysis cohort + cohort flow
2. ``table_one``              baseline by exposure level, SMD only
3. ``measurement_audit``      source / completeness / missingness / process / denominators
4. ``adjusted_association``   primary model, declared contrast vs reference
5. ``absolute_risk_context``  absolute risk by level in the primary population
6. ``robustness_replay``      the prespecified complete-case refit
7. ``<covariate>_functional_form`` one RCS-vs-linear check per continuous covariate
8. ``ordinal_trend``          ordered trend: the primary refitted per level increment,
   a crude Cochran-Armitage test, and a secondary continuous outcome if any
9. ``visualization`` / ``report``
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Callable, Literal

from ...canonical_json import canonical_sha256
from ...contracts.exposure_group_rules import EXPOSURE_GROUP_LABELS_KEY
from ...contracts.model_retention import MISSING_CATEGORY_SHARE_THRESHOLD
from ...contracts.model_terms import AdjustmentProposal
from ...schema import ResearchContext
from ..cohort_contract import ConceptPredicate, cohort_concept_id_scope
from ..cohort_predicate_domain import (
    cohort_emptied_exposure_levels,
    exposure_level_conflict_feedback,
    population_grouping_resolution,
)
from ..progressive_compiler import _stated_population_spec, planner_cohort_definition, progressive_cohort_concept_ids
from ..population_compile import compile_population
from ..design_selection import ResearchDesignCandidate, ResearchDesignSelection
from ..method_literature import METHOD_CARDS
from ..sensitivity_authority import PrespecifiedAnalysisOmission
from ..progressive_contract import (
    ProgressiveCohortIntent,
    ProgressiveCohortPredicate,
    ProgressiveDisplayLabel,
    ProgressiveFoundationMaterialization,
    ProgressiveLiteratureBinding,
    ProgressiveModelTermIntent,
    ProgressiveOutlineStep,
    ProgressiveOutputIntent,
    ProgressivePlanFoundation,
    ProgressivePlanCompileError,
    ProgressivePopulationCriterion,
    ProgressivePlanOutline,
    ProgressivePredicateValue,
    ProgressiveProductRef,
    ProgressiveRobustnessIntent,
    ProgressiveSkeletonStep,
    ProgressiveStepMaterialization,
    ProgressiveTableOneVariable,
    STUDY_COHORT_SCOPE,
)
from .contract import (
    LANDMARK_CATEGORICAL_FAMILY_ID,
    FamilyPlanSpec,
    FamilySpecError,
    FamilySpecRequest,
    SpecCovariateDecision,
    SpecPopulation,
    accepted_baseline_additions,
    design_field_max_length,
    family_effect_measures,
    landmark_design_roster,
    landmark_ordinal_trend_present,
    prediction_risk_set_predicates,
    table_one_group_column,
)
from .plan_language import adjusted_roster_sentence, listing, plan_language, sentence

FUNCTIONAL_FORM_METHOD = "restricted_cubic_spline_sensitivity"
FUNCTIONAL_FORM_KNOT_QUANTILES = (0.1, 0.5, 0.9)
ORDINAL_TREND_METHOD = "prespecified_ordinal_trend"
ORDINAL_TREND_ACTION = "association.ordinal_trend"
PRIMARY_ACTION = "association.adjusted_association"
_MEASUREMENT_AUDIT_OUTPUTS = (
    ("table:measurement_audit_source", "measurement_source"),
    ("table:measurement_audit_completeness", "component_completeness"),
    ("table:measurement_audit_missingness", "measurement_missingness"),
    ("table:measurement_audit_process", "measurement_process"),
    ("table:measurement_audit_denominators", "analytic_denominators"),
)
# Design elements each module may bind from a curated method card.  This is the
# same authority the host materializer uses for low-entropy steps.
_MODULE_DESIGN_ELEMENTS: dict[str, tuple[str, ...]] = {
    "adjusted_association": (
        "adjustment",
        "dependence",
        "estimand",
        "exposure",
        "missing_data",
        "outcome",
        "reporting",
        "robustness",
        "time_zero",
    ),
    "absolute_risk_context": ("estimand", "outcome", "reporting"),
    "robustness_replay": ("robustness", "missing_data", "time_zero", "exposure", "estimand"),
    "functional_form": ("adjustment", "robustness", "estimand"),
    "ordinal_trend": ("estimand", "exposure", "outcome", "reporting", "time_zero"),
    "exposure_outcome_distribution": ("dependence", "exposure", "outcome", "reporting"),
}


@dataclass(frozen=True)
class FamilySkeletonDraft:
    """Outline, foundation, and step materializations projected by a template."""

    outline: ProgressivePlanOutline
    foundation: ProgressiveFoundationMaterialization
    materializations: tuple[ProgressiveStepMaterialization, ...]
    #: The Planner's reviewed roster for a primary owner whose step carries
    #: no model requirement (a proposed survival suite); the host keeps it
    #: plan-wide.
    adjustment_proposal: AdjustmentProposal | None = None
    analysis_omissions: tuple[PrespecifiedAnalysisOmission, ...] = ()
    cohort_flow_product_unavailable_reason: Literal[
        "signed_source_decision", "longitudinal_owned_products",
    ] | None = None

    def __post_init__(self) -> None:
        """Give every cohort family a separate, count-only rendering step."""
        if self.cohort_flow_product_unavailable_reason is not None or any(
            output.product_id == "figure:cohort_flow"
            for item in self.materializations for output in item.step.outputs
        ):
            return
        owners = [step for step in self.outline.steps
                  if step.module_id == "cohort_definition" and step.population_scope != STUDY_COHORT_SCOPE]
        if not owners:
            return
        if len(owners) != 1:
            raise ValueError("a cohort-flow figure requires exactly one analysis cohort owner")
        cohort = owners[0]
        step_id = "family_cohort_flow_figure"
        if any(step.step_id == step_id for step in self.outline.steps):
            raise ValueError("cohort-flow figure step id is already in use")
        objective = (
            "Render the recorded cohort accounting counts as a participant flow figure; "
            "do not recalculate eligibility or exclusions."
        )
        outline_step = ProgressiveOutlineStep(
            step_id=step_id, planned_analysis_role="auxiliary", module_id="visualization",
            objective=objective, depends_on=[cohort.step_id], variable_names=cohort.variable_names,
        )
        step = ProgressiveSkeletonStep(
            step_id=step_id, planned_analysis_role="auxiliary", module_id="visualization",
            objective=objective, depends_on=[cohort.step_id], raw_inputs=[],
            product_inputs=[ProgressiveProductRef(producer_step_id=cohort.step_id, product_id="table:cohort_flow")],
            outputs=[ProgressiveOutputIntent(product_id="figure:cohort_flow", semantic_role="figure")],
        )
        materialization = ProgressiveStepMaterialization(
            outline_step_sha256=canonical_sha256(outline_step.model_dump(mode="json")),
            foundation=None, step=step,
        )
        outline_steps = list(self.outline.steps)
        outline_steps.append(outline_step)
        outline = self.outline.model_copy(update={"steps": outline_steps})
        materials = list(self.materializations)
        materials.append(materialization)
        object.__setattr__(self, "outline", outline)
        object.__setattr__(self, "foundation", self.foundation.model_copy(update={
            "outline_sha256": canonical_sha256(outline.model_dump(mode="json")),
        }))
        object.__setattr__(self, "materializations", tuple(materials))


def _label(spec: FamilyPlanSpec, key: str) -> str:
    return spec.labels.get(key) or key


#: Method-card layers that govern a time-to-event estimator.  Only a template
#: that fits one (the sealed survival suite) binds them: attaching the
#: proportional-hazards diagnostics or a restricted-mean contrast to a
#: logistic, descriptive or prediction plan cites a method the plan never
#: applies, however well the card's generic design elements match.
_TIME_TO_EVENT_LAYER_PREFIX = "survival_"


def _applicable_method_cards(citation_key: str, *, time_to_event: bool) -> list:
    return [
        card
        for card in METHOD_CARDS
        if card.source_key == citation_key
        and (time_to_event or not card.layer.startswith(_TIME_TO_EVENT_LAYER_PREFIX))
    ]


def _method_card_elements(citation_key: str, *, time_to_event: bool = False) -> set[str]:
    return {
        element
        for card in _applicable_method_cards(citation_key, time_to_event=time_to_event)
        for element in card.design_elements
    }


def _method_card_ids(
    citation_key: str, elements: set[str], *, time_to_event: bool = False
) -> str:
    return ", ".join(
        card.id
        for card in _applicable_method_cards(citation_key, time_to_event=time_to_event)
        if elements & set(card.design_elements)
    )


def _step_bindings(
    outline_step: ProgressiveOutlineStep,
    *,
    module: str,
    coordinate: str,
    comparator_applications: dict[str, str],
) -> list[ProgressiveLiteratureBinding]:
    """Bind exactly the outline step's sealed citation keys.

    Curated method cards bind the design elements the module may use; a
    screened comparator binds the Planner-authored application.  A key that
    fits neither is left unbound so the ordinary compiler reports it instead
    of the template inventing an application.
    """

    desired = set(_MODULE_DESIGN_ELEMENTS[module])
    bindings: list[ProgressiveLiteratureBinding] = []
    for key in outline_step.literature_citation_keys:
        if key in comparator_applications:
            bindings.append(
                ProgressiveLiteratureBinding(
                    citation_key=key,
                    design_elements=["population", "exposure", "time_zero", "outcome", "estimand"],
                    application=comparator_applications[key],
                    divergence=None,
                )
            )
            continue
        elements = sorted(desired & _method_card_elements(key))
        if not elements:
            continue
        bindings.append(
            ProgressiveLiteratureBinding(
                citation_key=key,
                design_elements=elements,
                application=(
                    f"Apply the host-curated method card(s) {_method_card_ids(key, desired)} "
                    f"to the {coordinate}; the family template binds only the curated "
                    "design elements and retains the run's analysis-only claim ceiling."
                ),
                divergence=None,
            )
        )
    return bindings


def keeps_unmeasured_covariate_rows(request: FamilySpecRequest) -> bool:
    """Whether this family keeps a frequently unmeasured covariate's rows.

    Only the categorical-exposure estimator fits an explicit unmeasured
    state; the spline family fits complete rows and refuses the policy.
    """

    return request.family_id == LANDMARK_CATEGORICAL_FAMILY_ID


def _unmeasured_category(request: FamilySpecRequest, name: str) -> bool:
    if not keeps_unmeasured_covariate_rows(request):
        return False
    candidate = request.candidate(name)
    share = candidate.missing_share if candidate is not None else None
    return share is not None and share >= MISSING_CATEGORY_SHARE_THRESHOLD


def _covariate_terms(
    request: FamilySpecRequest,
    spec: FamilyPlanSpec,
) -> list[ProgressiveModelTermIntent]:
    """Project the adjustment roster into typed model-term intents.

    Under an exact user roster the user's rationales travel with the terms; the
    spec cannot add or remove a covariate.  Under Planner selection the spec's
    decisions are used exactly as validated against the sealed candidates.
    Either way, a covariate measured missing in at least
    ``MISSING_CATEGORY_SHARE_THRESHOLD`` of rows keeps its unmeasured rows as
    their own state where the family's estimator supports it, instead of
    silently shrinking the fitted cohort.
    """

    decisions: list[SpecCovariateDecision]
    if request.adjustment_selection == "exact":
        from .contract import resolved_confounder_menu_roster

        effective_roster = resolved_confounder_menu_roster(request, spec)
        by_name = {item.name: item for item in spec.adjustment_set}
        decisions = []
        for name in effective_roster:
            candidate = request.candidate(name)
            chosen = by_name.get(name)
            coding = (
                chosen.coding
                if chosen is not None
                else (candidate.allowed_codings[0] if candidate else "continuous")
            )
            reference = (
                chosen.reference_level_index
                if chosen is not None
                else (0 if coding in {"binary", "categorical"} else None)
            )
            rationale = request.exact_rationales.get(name) or (
                chosen.clinical_rationale if chosen is not None else ""
            )
            if len(rationale) < 16:
                rationale = (
                    f"User-reviewed exact adjustment covariate {name} with a "
                    "declared pre-time-zero role."
                )
            decisions.append(
                SpecCovariateDecision(
                    name=name,
                    coding=coding,
                    reference_level_index=reference,
                    clinical_rationale=rationale[:500],
                )
            )
    else:
        decisions = list(spec.adjustment_set)
    return [
        ProgressiveModelTermIntent(
            name=item.name,
            role="covariate",
            coding=item.coding,
            reference_level_index=item.reference_level_index,
            clinical_rationale=item.clinical_rationale,
            missing_handling=(
                "unmeasured_category" if _unmeasured_category(request, item.name) else None
            ),
        )
        for item in decisions
    ]


def _continuous_covariates(terms: list[ProgressiveModelTermIntent]) -> list[str]:
    return [term.name for term in terms if term.coding == "continuous"]


def _table_one_summary(coding: str) -> str:
    return "count_percent" if coding in {"binary", "categorical"} else "both"


def _estimand(head: str, labels: list[str], tail: str) -> str:
    """Name the adjustment roster while the estimand holds it; the plan lists it in full."""

    return adjusted_roster_sentence(
        head,
        labels,
        tail,
        bound=design_field_max_length("estimand"),
        unadjusted="unadjusted (no covariate was authorized)",
    )


def _design_selection(
    request: FamilySpecRequest,
    spec: FamilyPlanSpec,
    *,
    covariates: list[str],
    spline_covariates: list[str],
    required_variables: list[str],
    method_keys: list[str],
    ordered_trend: bool,
) -> ResearchDesignSelection:
    """The selected and rejected designs, worded from the steps the plan runs.

    ``ordered_trend`` says whether the plan carries its ``ordinal_trend`` step;
    no sentence claims a trend, gradient or per-level estimate without it.
    """

    language = plan_language(request.research_question)
    exposure = _label(spec, request.primary_exposure)
    outcome = _label(spec, request.outcome)
    continuous_exposure = request.exposure_kind == "continuous"
    # Declared only where the family reports it (``family_effect_measures``).
    risk_ratio = spec.effect_measure == "risk_ratio"
    reference = request.exposure_levels[request.reference_level_index] if not continuous_exposure else ""
    contrast = request.exposure_levels[request.primary_contrast_level_index] if not continuous_exposure else ""
    hours = f"{request.landmark_hours:g}"
    adjustment_text = (
        "adjusted for " + ", ".join(_label(spec, name) for name in covariates)
        if covariates
        else "unadjusted (no covariate was authorized)"
    )
    cluster_text = (
        "with patient-level cluster-robust inference for repeated ICU stays"
        if request.cluster_unit == "patient"
        else "treating each analysis row as independent"
    )
    cluster_text_zh = (
        "对重复 ICU 入住按患者做聚类稳健推断"
        if request.cluster_unit == "patient"
        else "各分析行视为相互独立"
    )
    secondary_text = (
        f"; {_label(spec, request.secondary_continuous_outcome)} is described by level as a secondary outcome"
        if request.secondary_continuous_outcome
        else ""
    )
    secondary_text_zh = (
        f"；{_label(spec, request.secondary_continuous_outcome)} 按暴露水平描述，作为次要结局"
        if request.secondary_continuous_outcome
        else ""
    )
    duration_label = _label(spec, request.observation_duration_column)
    duration_unit = str(request.observation_duration_unit or "").strip()
    # A reader label usually carries its own unit ("... duration (hours)");
    # repeating it reads "(hours) (hours)".
    duration_text = (
        f"{duration_label} ({duration_unit})"
        if duration_unit and duration_unit.casefold() not in duration_label.casefold()
        else duration_label
    )
    adjustment_text_zh = (
        "调整 " + listing([_label(spec, name) for name in covariates], language)
        if covariates
        else "不调整（未授权任何协变量）"
    )
    unmeasured = [
        _label(spec, name) for name in covariates if _unmeasured_category(request, name)
    ]
    missing_text = (
        "Unknown exposure rows are described but not modelled; rows where "
        f"{', '.join(unmeasured)} was not measured stay in the primary model as an explicit "
        "unmeasured state (a median fill with an indicator for a numeric covariate, an extra "
        "level for a categorical one); rows missing another covariate are excluded and "
        "reported; a complete-case refit is prespecified."
        if unmeasured
        else "Unknown exposure rows are described but not modelled; covariate-missing rows are "
        "excluded from the primary model and reported, so the primary model is itself the "
        "complete-case analysis."
    )
    missing_text_zh = (
        f"暴露未知的行只做描述、不进入模型；{listing(unmeasured, language)} 未测量的行作为单独的"
        "未测量状态保留在主模型中（数值变量以中位数填补并加指示变量，分类变量增设一个水平），"
        "缺少其他协变量的行排除并报告；预先设定完整病例重拟合。"
        if unmeasured
        else "暴露未知的行只做描述、不进入模型；协变量缺失的行从主模型中排除并报告，因此主模型"
        "本身就是完整病例分析。"
    )
    measure_words = "risk ratio" if risk_ratio else "odds ratio"
    measure_words_zh = "风险比" if risk_ratio else "比值比"
    secondary_label = (
        _label(spec, request.secondary_continuous_outcome)
        if request.secondary_continuous_outcome
        else ""
    )
    trend_text = (
        f" The model is also refitted with {exposure} as one ordinal-linear term (one unit per "
        f"level, the same adjustment and estimator) for the adjusted {measure_words} per level "
        "increment with its 95% CI and trend p-value, beside a crude Cochran–Armitage trend test"
        + (f" and a Jonckheere–Terpstra test of {secondary_label}" if secondary_label else "")
        + "."
        if ordered_trend
        else ""
    )
    trend_text_zh = (
        f"另将 {exposure} 作为有序线性项（每级一个单位，调整集与估计方法不变）重拟合模型，报告每升高一级的"
        f"校正{measure_words_zh}及其 95% CI 和趋势 P 值，并辅以未校正的 Cochran–Armitage 趋势检验"
        + (f"；{secondary_label} 用 Jonckheere–Terpstra 检验" if secondary_label else "")
        + "。"
        if ordered_trend
        else ""
    )
    trend_method_text = ", an adjusted per-level ordered trend refit" if ordered_trend else ""
    # Only the covariates that really get a functional-form step: a spline
    # promised for a binary or categorical covariate would be a check the
    # plan never runs (and could not run).
    sensitivity_bits = [
        *(f"alternate exposure definition {_label(spec, item.execution_variables[0])}" for item in request.alternate_exposures),
        *(["first-ICU-stay restriction"] if request.first_stay else []),
        *(["complete-case reanalysis"] if unmeasured else []),
        *(f"restricted cubic spline for {_label(spec, name)}" for name in spline_covariates),
    ]
    sensitivity_bits_zh = [
        *(f"替代暴露定义 {_label(spec, item.execution_variables[0])}" for item in request.alternate_exposures),
        *(["仅限首次 ICU 入住"] if request.first_stay else []),
        *(["完整病例重分析"] if unmeasured else []),
        *(f"{_label(spec, name)} 的限制性立方样条" for name in spline_covariates),
    ]
    comparator_keys = [
        key for key in request.comparison_literature_keys if key in request.allowed_literature_citation_keys
    ]
    occurrence = request.study_population_occurrence is not None
    occurrence_text = (
        f"; how often each level occurs is reported among all stays of the study cohort, "
        f"before the landmark, with {outcome} by level as description only"
        if occurrence
        else ""
    )
    occurrence_text_zh = (
        f"；各水平在研究队列全部入住中的发生比例（landmark 之前）单独报告，{outcome} 按水平仅作描述"
        if occurrence
        else ""
    )
    exposure_clause = (
        f"{exposure} (continuous, modelled as a restricted cubic spline with a per-unit linear sensitivity) measured"
        if continuous_exposure
        else f"{exposure} (levels {', '.join(request.exposure_levels)}; reference {reference}, primary contrast {contrast}) classified"
    )
    selected = ResearchDesignCandidate(
        design_id="landmark_adjusted_association",
        analysis_type="association_study",
        estimand=_estimand(
            f"Observational association between {exposure_clause} from information available "
            f"before a {hours} h landmark and {outcome} after the landmark, among analysis rows alive and "
            "under observation at the landmark, ",
            [_label(spec, name) for name in covariates],
            f", {cluster_text}.",
        ),
        time_zero=(
            f"{hours} h after ICU admission (fixed landmark); the exposure uses only information "
            f"available in the 0–{hours} h window."
        ),
        observation_window=(
            f"From the {hours} h landmark until the end of {duration_text}; rows with "
            f"{_label(spec, request.event_time_column)} at or "
            f"before the landmark or negative event times are counted in the cohort flow, not analysed"
            f"{secondary_text}."
        ),
        primary_method=(
            "Prespecified continuous-exposure logistic association model after the landmark with a "
            "restricted cubic spline for the exposure, a per-unit linear sensitivity, adjusted absolute "
            "risks along the exposure range, and prespecified sensitivity refits."
            if continuous_exposure
            else "Prespecified categorical-exposure modified Poisson model (log link, robust standard "
            "errors) for the adjusted risk ratio after the landmark, with absolute risks by level"
            f"{trend_method_text}, and prespecified sensitivity refits."
            if risk_ratio
            else "Prespecified categorical-exposure logistic association model after the landmark, "
            f"with absolute risks by level{trend_method_text}, and prespecified sensitivity refits."
        ),
        required_variables=required_variables,
        assumptions=[
            "The exposure level is fixed at the landmark and uses no later information.",
            "Repeated ICU stays within a patient are handled by the declared dependence contract.",
            "Estimates are observational associations under the analysis-only claim ceiling.",
        ],
        literature_citation_keys=[*method_keys, *comparator_keys][:8],
        literature_design_decisions=list(spec.literature_design_decisions),
        novelty_positioning=(
            "No novelty is claimed before completion; the study is compared with each screened "
            "direct comparator on population, exposure, time zero, estimand, analysis path, and "
            "clinical contribution."
        ),
        figure_role=(
            "The adjusted exposure–risk curve and absolute risk along the exposure range as the reader "
            "entry point, followed by the linear sensitivity, robustness grid, and measurement audit."
            if continuous_exposure
            # The figure reads the primary, absolute-risk, robustness and audit
            # products only; the ordered trend is a table, never a panel.
            else "Exposure ascertainment and absolute risk by level as the reader entry point, followed by "
            "the adjusted association, robustness grid, and measurement audit."
        ),
        supports=(
            f"A prespecified adjusted observational association between {exposure} and {outcome} after "
            f"the {hours} h landmark, with its functional form and adjusted absolute risks along the range."
            if continuous_exposure
            else "A prespecified adjusted observational association"
            + (" and ordered gradient" if ordered_trend else "")
            + f" between {exposure} and {outcome} after the {hours} h landmark, with level-specific "
            "absolute risks"
            + (
                f", and how often each {exposure} level occurs in the study cohort."
                if occurrence
                else "."
            )
        ),
        cannot_prove=(
            "No causal effect, no transportability beyond the source population, no recoding of an "
            "unevaluable exposure as the reference level, and no re-derivation of phenotypes from raw data."
        ),
        reviewable_plan=(
            [
                (
                    "研究队列中"
                    + ("满足类型化纳入界限、" if typed_bound_applies(request) else "")
                    + f"且在 {hours} h landmark 时仍在观察中的分析行；"
                    f"每行为一次 ICU 入住，{cluster_text_zh}。"
                    + stated_population_sentence(spec.population, language)
                ),
                (
                    f"{exposure} 取 0–{hours} h 窗口内的测量值；无测量的行作为单独的未测量状态在审计中"
                    "描述，不做数值插补。"
                    if continuous_exposure
                    else f"{exposure} 按 0–{hours} h 窗口分级，水平为 "
                    f"{listing(request.exposure_levels, language)}；无法评估的行保留为单独的未知状态，"
                    f"不重编码为参照水平{occurrence_text_zh}。"
                ),
                (
                    f"{outcome}，自 landmark 起至 {_label(spec, request.observation_duration_column)} "
                    f"结束{secondary_text_zh}。"
                ),
                (
                    f"logistic 模型，{exposure} 以限制性立方样条表示（节点位于第 10/50/90 百分位，以中位数"
                    f"为参照），另做每单位线性敏感性分析；{adjustment_text_zh}。"
                    if continuous_exposure
                    else f"修正 Poisson 模型（log 连接，稳健标准误）估计校正风险比（RR），采用处理对比"
                    f"（{contrast} vs {reference}），{adjustment_text_zh}。{trend_text_zh}"
                    if risk_ratio
                    else f"logistic 模型，采用处理对比（{contrast} vs {reference}），{adjustment_text_zh}。"
                    f"{trend_text_zh}"
                ),
                missing_text_zh,
                (
                    "；".join(dict.fromkeys(sensitivity_bits_zh))
                    + "；每次重拟合都复用主分析内核，解读前先审计分母。"
                ),
            ]
            if language == "zh"
            else [
                (
                    "Analysis rows of the study cohort"
                    + (" that meet the typed eligibility bound" if typed_bound_applies(request) else "")
                    + f" that survive under observation to the {hours} h landmark; each analysis row "
                    f"is one ICU stay, {cluster_text}."
                    + stated_population_sentence(spec.population, language)
                ),
                sentence(
                    f"{exposure} measured in the 0–{hours} h window; rows without a measurement stay a "
                    "separate unmeasured state described in the audit and are never imputed as a value."
                    if continuous_exposure
                    else f"{exposure} classified from the 0–{hours} h window with levels "
                    f"{', '.join(request.exposure_levels)}; unevaluable rows stay a separate unknown state "
                    f"and are never recoded to the reference level{occurrence_text}."
                ),
                sentence(
                    f"{outcome} from the landmark to the end of "
                    f"{_label(spec, request.observation_duration_column)}{secondary_text}."
                ),
                (
                    f"Logistic model with {exposure} as a restricted cubic spline (10/50/90 knots, median "
                    f"reference) and a per-unit linear sensitivity, {adjustment_text}."
                    if continuous_exposure
                    else f"Modified Poisson model (log link, robust standard errors) for the adjusted "
                    f"risk ratio with treatment contrasts ({contrast} vs {reference}), {adjustment_text}."
                    f"{trend_text}"
                    if risk_ratio
                    else f"Logistic model with treatment contrasts ({contrast} vs {reference}), "
                    f"{adjustment_text}.{trend_text}"
                ),
                missing_text,
                sentence(
                    "; ".join(dict.fromkeys(sensitivity_bits))
                    + "; every refit reuses the primary kernel and denominators are audited before "
                    "interpretation."
                ),
            ]
        ),
        disposition="selected",
        decision_reason=(
            "The landmark aligns exposure ascertainment with the start of follow-up so the measurement "
            "window is not counted as exposed time; it answers the prespecified adjusted dose–response and "
            "lets dependence, missingness, and functional-form sensitivity be planned together."
            if continuous_exposure
            else "The landmark aligns exposure ascertainment with the start of follow-up so the classification "
            "window is not counted as exposed time; it answers the prespecified level contrast and lets "
            "dependence, missingness, functional form, and exposure-definition sensitivity be planned together."
        ),
    )
    rejected = ResearchDesignCandidate(
        design_id="whole_stay_exposure_association",
        analysis_type="association_study",
        estimand=(
            f"Observational association between the final whole-stay {exposure} "
            f"{'summary' if continuous_exposure else 'classification'} and {outcome} counted from ICU admission."
        ),
        time_zero="ICU admission, before the exposure is fully ascertained.",
        observation_window="From ICU admission to the end of the hospital observation period.",
        primary_method="Adjusted association model with the exposure classified over the whole stay.",
        required_variables=[
            request.identity_column,
            request.primary_exposure,
            request.outcome,
            request.event_time_column,
            request.observation_duration_column,
        ],
        assumptions=[
            "The final exposure classification would have to be knowable without bias at admission.",
        ],
        literature_citation_keys=[
            key for key in ("suissa_immortal_time_2008", "strobe_2007", "record_2015")
            if key in request.allowed_literature_citation_keys
        ],
        literature_design_decisions=[],
        novelty_positioning=(
            "Recorded as the alternative time-zero path for audit; no superiority or novelty is claimed."
        ),
        figure_role="Not the primary display; retained as an audit comparison of an unselected design.",
        supports=(
            f"A crude description of the whole-stay {exposure} "
            f"{'summary' if continuous_exposure else 'classification'} against {outcome}."
        ),
        cannot_prove=(
            "It cannot estimate the association fairly before the exposure is determined and is exposed to "
            "immortal-time and time-alignment bias; it does not replace the landmark design."
        ),
        reviewable_plan=None,
        disposition="rejected",
        decision_reason=(
            "Rejected because the exposure forms during the ascertainment window after ICU admission; "
            "starting follow-up at admission mixes the classification window with follow-up and creates "
            "immortal-time risk."
        ),
    )
    return ResearchDesignSelection(candidates=[selected, rejected])


def _predicate(concept_id: str, op: str, value: float, *, end_hours: float) -> ProgressiveCohortPredicate:
    return ProgressiveCohortPredicate(
        concept_id=concept_id,
        anchor="icu_admission",
        start_offset_hours=0.0,
        end_offset_hours=end_hours,
        aggregation="first",
        op=op,
        value=ProgressivePredicateValue(mode="number", number_value=float(value)),
    )


def typed_bound_predicates(
    request: FamilySpecRequest, *, end_hours: float
) -> list[ProgressiveCohortPredicate]:
    """The request's typed age bounds, minimum ICU stay and prediction time as cohort predicates."""

    risk_set = request.prediction_time_hours
    if request.caller_binds_all_input_rows and risk_set is not None:
        # The caller bound every input row: the age and stay bounds describe
        # that population, and only the prediction's risk set filters it.
        return prediction_risk_set_predicates(
            prediction_time_hours=risk_set,
            icu_stay_unit=request.icu_stay_unit,
            death_time=request.prediction_death_time,
        )
    predicates: list[ProgressiveCohortPredicate] = []
    if request.age_min is not None:
        predicates.append(_predicate("age", ">=", request.age_min, end_hours=end_hours))
    if request.age_max is not None:
        predicates.append(_predicate("age", "<=", request.age_max, end_hours=end_hours))
    # ``los_icu`` is the stay's ICU length of stay, in the unit the roster
    # records it in: days, the dictionary's unit, or hours.
    hours_per_unit = 1.0 if request.icu_stay_unit == "hours" else 24.0
    if request.minimum_icu_hours is not None and (
        risk_set is None or request.minimum_icu_hours > risk_set
    ):
        # A stay reaches the typed duration exactly when it is still in the
        # ICU at that hour; the request builder refuses a duration beyond time
        # zero, so no later information decides eligibility.
        predicates.append(
            _predicate(
                "los_icu", ">=", request.minimum_icu_hours / hours_per_unit, end_hours=end_hours
            )
        )
    if risk_set is not None:
        # A static prediction model's stays are those still in the ICU after
        # its prediction time, which is its time zero, and, where the source
        # records the death's time to the hour, without a death recorded
        # before it.  A minimum stay up to that time is implied and adds no
        # predicate of its own.
        predicates.extend(
            prediction_risk_set_predicates(
                prediction_time_hours=risk_set,
                icu_stay_unit=request.icu_stay_unit,
                death_time=request.prediction_death_time,
            )
        )
    return predicates


def typed_bound_applies(request: FamilySpecRequest) -> bool:
    """Whether the plan's cohort applies the request's typed age, stay or prediction-time bounds."""

    return request.cohort_selection_mode == "predicate_filtered" and any(
        value is not None for value in request.typed_cohort_bounds
    )


def population_restricts(population: SpecPopulation | None) -> bool:
    """Whether the population a study states applies a predicate to the cohort."""

    return population is not None and bool(
        population.inclusion or population.exclusion
        or (population.population_spec is not None and population.population_spec.criteria)
    )


def stated_population_sentence(population: SpecPopulation | None, language: str) -> str:
    """The plan's words for the population its study states, appended to its cohort item.

    The criteria a predicate applies are named as applied; a criterion that no
    available concept expresses is named as stated and not applied.
    """

    if population is None:
        return ""
    if population.population_spec is not None:
        words = "; ".join(dict.fromkeys(item.quote for item in population.population_spec.criteria))
        return (
            f"研究提出的类型化人群条件：{words}。是否已施加及是否需要提取，以人群编译审核为准。"
            if language == "zh" else
            f" The study's typed population criteria: {words}. Population compilation and review "
            "determine which are applied and which require extraction."
        )
    applied = [item.criterion for item in population.criteria if item.concept_ids]
    unapplied = [item.criterion for item in population.criteria if not item.concept_ids]
    if language == "zh":
        return (
            ("计划施加研究陈述的人群：" + "；".join(applied) + "。" if applied else "")
            + (
                "研究陈述、但没有可用概念表达而未施加的条件：" + "；".join(unapplied) + "。"
                if unapplied
                else ""
            )
        )
    return (
        (" The plan applies the population the study states: " + "; ".join(applied) + "."
         if applied else "")
        + (
            " Stated but not applied, as no available concept expresses it: "
            + "; ".join(unapplied)
            + "."
            if unapplied
            else ""
        )
    )


def _cohort_intent(
    request: FamilySpecRequest, population: SpecPopulation | None = None
) -> ProgressiveCohortIntent:
    """The plan's cohort: the host's typed bounds, then the population its study states.

    The stated population's predicates follow the typed bounds, and its
    criteria travel with the intent, where ``validate_progressive_foundation``
    checks that each one with concepts is applied.  Any predicate makes the
    cohort predicate-filtered; a request offers a population only when the
    caller has not bound every input row.
    """

    stated_inclusion = list(population.inclusion) if population is not None else []
    stated_exclusion = list(population.exclusion) if population is not None else []
    criteria = list(population.criteria) if population is not None else []
    typed_population = population.population_spec if population is not None else None
    if typed_population is not None:
        return ProgressiveCohortIntent(
            name=request.cohort_name,
            selection_mode="all_input_rows",
            inclusion=[], exclusion=[], population_criteria=[],
            population_spec=typed_population.model_dump(mode="json"),
        )
    if request.cohort_selection_mode == "all_input_rows" and not (
        stated_inclusion or stated_exclusion
    ):
        return ProgressiveCohortIntent(
            name=request.cohort_name,
            selection_mode="all_input_rows",
            inclusion=[],
            exclusion=[],
            population_criteria=criteria,
        )
    end_hours = request.cohort_time_zero_hours
    if end_hours is None:
        raise FamilySpecError(
            "family_spec_cohort_window_unavailable",
            "a predicate-filtered cohort needs a typed landmark or observation window",
            path="cohort",
        )
    typed = (
        typed_bound_predicates(request, end_hours=end_hours)
        if request.cohort_selection_mode == "predicate_filtered"
        else []
    )
    # A stated predicate the typed bounds already apply is not applied twice.
    inclusion = [*typed, *(item for item in stated_inclusion if item not in typed)]
    if not (inclusion or stated_exclusion):
        raise FamilySpecError(
            "family_spec_cohort_predicate_unavailable",
            "predicate-filtered cohort intent needs a typed age bound, a minimum ICU stay "
            "or a stated population predicate",
            path="cohort",
        )
    return ProgressiveCohortIntent(
        name=request.cohort_name,
        selection_mode="predicate_filtered",
        inclusion=inclusion,
        exclusion=stated_exclusion,
        population_criteria=criteria,
    )


def reconcile_population_grouping(
    draft: FamilySkeletonDraft, *, context: ResearchContext, spec: FamilyPlanSpec,
) -> FamilySkeletonDraft:
    """Keep every requested grouping level before executable plan compilation.

    This changes only predicates proved contradictory by the shared typed
    rule owner. It never edits the context, spec, or declared grouping. The
    resulting foundation and population note share a new outline digest.
    """

    intent = draft.foundation.foundation.cohort
    if not context.cohort.provenance.get(EXPOSURE_GROUP_LABELS_KEY):
        return draft
    resolution = population_grouping_resolution(context)
    typed_spec = _stated_population_spec(intent, context=context)
    compiled = compile_population(typed_spec, context) if typed_spec is not None else None
    with cohort_concept_id_scope(progressive_cohort_concept_ids(
        context, [variable.name for variable in context.variables],
    )):
        cohort = compiled.cohort_definition() if compiled is not None else planner_cohort_definition(intent)
    conflicts = cohort_emptied_exposure_levels(context, cohort)
    if not conflicts and not resolution.note:
        return draft
    requested = [
        set(reading.concepts) for reading in spec.question_requirements
        if reading.kind in {"estimand", "subgroup"} and reading.coverage == "plan"
    ]
    # A reading that requests both the concept and its grouping, or a question
    # that asks what share of the whole population a level is, keeps the level.
    share_decided = [item for item in conflicts if resolution.absorbs(item)]
    unresolved = [item for item in conflicts if item not in share_decided and not any(
        {item.grouping, item.predicate.concept_id} <= concepts for concepts in requested
    )]
    if unresolved:
        raise ProgressivePlanCompileError(
            "declared_exposure_level_empty",
            exposure_level_conflict_feedback(context, unresolved), path="cohort",
        )
    removed = {(item.side, item.index) for item in conflicts}
    changed_concepts = {item.predicate.concept_id for item in conflicts}
    kept = {
        side: [predicate for index, predicate in enumerate(getattr(intent, side))
               if (side, index) not in removed]
        for side in ("inclusion", "exclusion")
    }
    # A criterion can conjoin several concepts. Its unambiguous numeric
    # predicates survive, but its original wording must not claim to apply
    # after any of its predicates was removed.
    criteria = [item for item in intent.population_criteria
                if not changed_concepts.intersection(item.concept_ids)]
    for side, predicates in kept.items():
        for predicate in predicates:
            if predicate.concept_id in changed_concepts:
                criteria.append(ProgressivePopulationCriterion(
                    criterion=f"{side}: {predicate.concept_id} {predicate.op} "
                              f"{predicate.value.materialize()}",
                    concept_ids=[predicate.concept_id],
                ))
    population_spec = intent.population_spec
    if compiled is not None:
        # A typed criterion can contain multiple bounds. Remove only predicates
        # proved contradictory and preserve the other fields, IDs and quotes.
        population_spec = typed_spec.model_dump(mode="json")
        rows = []
        for row, item in zip(population_spec["criteria"], compiled.criteria):
            item_conflicts = cohort_emptied_exposure_levels(
                context, type(cohort)(name="criterion", **{item.side: item.predicates})
            ) if item.side else ()
            removed_predicates = [c.predicate for c in item_conflicts]
            if removed_predicates:
                if row["kind"] in {"age_years", "icu_stay_hours"}:
                    low, high = ("min_years", "max_years") if row["kind"] == "age_years" else ("min_hours", "max_hours")
                    for predicate in removed_predicates:
                        row[low if predicate.op == ">=" else high] = None
                    if row.get(low) is None and row.get(high) is None:
                        continue
                elif row["kind"] == "condition_present":
                    removed_concepts = {predicate.concept_id for predicate in removed_predicates}
                    row["concepts_all_of"] = [concept for concept in row["concepts_all_of"]
                                              if concept not in removed_concepts]
                    if not row["concepts_all_of"]:
                        continue
                else:
                    continue
            rows.append(row)
        population_spec = {"criteria": rows}
    revised = intent.model_copy(update={
        "population_spec": population_spec,
        **kept, "population_criteria": criteria,
        "selection_mode": "predicate_filtered" if any(kept.values()) else "all_input_rows",
    })
    # State the effective population from its predicates, replacing the old
    # template sentence that claimed every typed setup bound was applied.
    restrictions = [f"{side}: {_predicate_text(predicate)}"
                    for side in kept for index, predicate in enumerate(getattr(cohort, side))
                    if (side, index) not in removed]
    stated = [item.criterion for item in intent.population_criteria
              if changed_concepts.intersection(item.concept_ids)]
    note = (
        "Population: input stays satisfying " + "; ".join(restrictions) + ". "
        if restrictions else "Population: all input stays. "
    )
    note += resolution.note + (" " if resolution.note else "")
    if conflicts:
        note += "Host-decided: removed population restriction(s) to preserve the typed grouping estimand: "
        note += "; ".join(
            f"{item.side}: {_predicate_text(item.predicate)} would empty "
            f"{item.grouping} level {item.level}"
            for item in conflicts
        ) + "."
    if share_decided:
        note += (" The question asks what share of the whole population a level is, so the "
                 "denominator keeps every declared level.")
    if stated:
        note += " Superseded population wording: " + "; ".join(stated) + "."
    unapplied = [item.criterion for item in criteria if not item.concept_ids]
    if unapplied:
        note += " Stated but not applied: " + "; ".join(unapplied) + "."
    selection = draft.outline.design_selection
    selected = selection.selected
    selected = selected.model_copy(update={
        "reviewable_plan": [note, *(selected.reviewable_plan or [])[1:]],
    })
    outline = draft.outline.model_copy(update={
        "design_selection": selection.model_copy(update={
            "candidates": [selected if item.disposition == "selected" else item
                           for item in selection.candidates],
        }),
    })
    foundation = draft.foundation.model_copy(update={
        "outline_sha256": canonical_sha256(outline.model_dump(mode="json")),
        "foundation": draft.foundation.foundation.model_copy(update={"cohort": revised}),
    })
    return replace(draft, outline=outline, foundation=foundation)


def _predicate_text(predicate: ConceptPredicate) -> str:
    window = predicate.time_window
    return (f"{predicate.concept_id} {predicate.op} {json.dumps(predicate.value)} "
            f"({predicate.aggregation}, {window.anchor} "
            f"[{window.start_offset_hours:g}, {window.end_offset_hours:g}) h)")


def _outline_step(
    *,
    step_id: str,
    role: str,
    module_id: str,
    objective: str,
    depends_on: list[str],
    variable_names: list[str],
    citations: list[str],
    action: str | None = None,
    population_scope: str | None = None,
    population_scope_change_reason: str | None = None,
) -> ProgressiveOutlineStep:
    kwargs = dict(
        step_id=step_id,
        planned_analysis_role=role,
        module_id=module_id,
        objective=objective,
        depends_on=depends_on,
        variable_names=list(dict.fromkeys(variable_names)),
        literature_citation_keys=list(dict.fromkeys(citations))[:12],
        scientific_action_id=action,
    )
    if population_scope is not None:
        kwargs["population_scope"] = population_scope
    if population_scope_change_reason is not None:
        kwargs["population_scope_change_reason"] = population_scope_change_reason
    return ProgressiveOutlineStep(**kwargs)


def _materialization(
    outline_step: ProgressiveOutlineStep,
    step: ProgressiveSkeletonStep,
) -> ProgressiveStepMaterialization:
    return ProgressiveStepMaterialization(
        outline_step_sha256=canonical_sha256(outline_step.model_dump(mode="json")),
        foundation=None,
        step=step,
    )


def _ref(producer: str, product: str) -> ProgressiveProductRef:
    return ProgressiveProductRef(producer_step_id=producer, product_id=product)


def association_default_checks(draft, request, spec, *, bind_outline=None):
    """Project supported association checks before review, without changing the primary.

    The refit owner supports categorical exposures without interactions. Its
    covariate-form check and an explicitly bound first-stay flag require no new
    source data. Other proposed axes get a typed omission, never a fabricated
    definition or a silently reduced adjustment set.
    """
    from .contract import BASELINE_ASSOCIATION_FAMILY_ID

    if request.family_id not in {BASELINE_ASSOCIATION_FAMILY_ID, LANDMARK_CATEGORICAL_FAMILY_ID}:
        return draft
    baseline = request.family_id == BASELINE_ASSOCIATION_FAMILY_ID
    primary = next(item.step for item in draft.materializations if item.step.step_id == "adjusted_association")
    additions = []
    omissions = []

    def omit(analysis, reason, spec_id=None):
        omissions.append(PrespecifiedAnalysisOmission(analysis=analysis, reason_code=reason, spec_id=spec_id))

    omit("alternative_adjustment", "strategy_not_supported")
    omit("alternate_definition", "typed_alternative_unavailable")
    if not request.alternate_exposures:
        omit("alternate_exposure", "typed_alternative_unavailable")
    else:
        # The shared template's replay binds only a complete-case intent.
        # Merely listing an alternative spec on it does not execute that axis.
        for alternative in request.alternate_exposures:
            omit("alternate_exposure", "strategy_not_supported", alternative.spec_id)
    supported = request.exposure_kind == "categorical" and not (baseline and request.subgroup_columns)
    continuous = [term.name for term in primary.model_terms if term.role == "covariate" and term.coding == "continuous"]
    if not continuous:
        omit("restricted_cubic_spline", "no_continuous_adjustment")
    if baseline:
        for name in continuous:
            if not supported:
                omit("restricted_cubic_spline", "primary_model_not_supported", request.functional_form_spec_ids.get(name))
                continue
            if request.execution_tier == "first_result" and name not in request.functional_form_spec_ids:
                omit("restricted_cubic_spline", "article_check_deferred")
                continue
            additions.append(ProgressiveSkeletonStep(
                step_id=f"{name}_functional_form", module_id="custom_analysis", planned_analysis_role="sensitivity",
                objective=f"Refit the primary model with {_label(spec, name)} as a restricted cubic spline instead of linear; retain the primary specification regardless of the result.",
                depends_on=["adjusted_association"], raw_inputs=[name],
                product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates")],
                custom_method=FUNCTIONAL_FORM_METHOD,
                outputs=[ProgressiveOutputIntent(product_id=f"table:{name}_functional_form_sensitivity", semantic_role="scientific_sensitivity")],
                sensitivity_spec_ids=[request.functional_form_spec_ids.get(name, f"{name}_restricted_cubic_spline")],
                functional_form_spec=dict(target_column=name, comparison="restricted_cubic_spline_vs_linear",
                                          knot_quantiles=list(FUNCTIONAL_FORM_KNOT_QUANTILES)),
            ))
    restriction = request.first_stay
    if restriction is None:
        omit("first_stay", "typed_restriction_unavailable")
    elif not supported or set(restriction.execution_variables) & set(primary.raw_inputs):
        omit("first_stay", "primary_model_not_supported", restriction.spec_id)
    else:
        additions.append(ProgressiveSkeletonStep(
            step_id="prespecified_first_stay", module_id="custom_analysis", planned_analysis_role="sensitivity",
            objective="Refit the same primary contrast and adjustment on first stay rows selected by the typed indicator; keep the primary population and estimate unchanged.",
            depends_on=["adjusted_association"], raw_inputs=list(restriction.execution_variables),
            product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates")],
            custom_method="first_stay_association", sensitivity_spec_ids=[restriction.spec_id],
            outputs=[ProgressiveOutputIntent(product_id="table:prespecified_first_stay", semantic_role="scientific_sensitivity")],
        ))
    if request.subgroup_columns and any(term.missing_handling == "unmeasured_category" for term in primary.model_terms):
        omit("effect_modification", "primary_model_not_supported")
    elif request.subgroup_columns:
        additions.append(ProgressiveSkeletonStep(
            step_id="prespecified_effect_modification", module_id="custom_analysis", planned_analysis_role="secondary",
            objective=("Report the prespecified modifier stratum contrasts and joint interaction tests from the signed primary model."
                       if baseline else "Estimate prespecified exposure-by-modifier interactions on the primary landmark cohort, retaining its contrast, adjustment and dependence; report stratum contrasts and joint tests without replacing the primary estimate."),
            depends_on=["adjusted_association"],
            raw_inputs=list(dict.fromkeys([request.primary_exposure, request.outcome, *[term.name for term in primary.model_terms], *request.subgroup_columns])),
            product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates"), _ref("cohort_definition", "artifact:analysis_cohort")],
            scientific_action_id="association.effect_modification", custom_method="prespecified_effect_modification",
            outputs=[ProgressiveOutputIntent(product_id="table:prespecified_effect_modification", semantic_role="custom")],
        ))
    outlines = list(draft.outline.steps)
    steps = [item.step for item in draft.materializations]
    position = next((i for i, step in enumerate(steps) if step.module_id in {"visualization", "report"}), len(steps))
    steps[position:position] = additions
    outlines[position:position] = [
        _outline_step(step_id=step.step_id, role=step.planned_analysis_role, module_id=step.module_id,
                      objective=step.objective, depends_on=step.depends_on, variable_names=step.raw_inputs,
                      citations=next(item for item in draft.outline.steps if item.step_id == "adjusted_association").literature_citation_keys,
                      action=step.scientific_action_id)
        for step in additions
    ]
    checks = [step for step in steps if step.functional_form_spec is not None or step in additions]
    for i, step in enumerate(steps):
        if step.module_id not in {"visualization", "report"}:
            continue
        dependencies = list(dict.fromkeys([*step.depends_on, *(check.step_id for check in checks)]))
        refs = list(step.product_inputs)
        present = {(ref.producer_step_id, ref.product_id) for ref in refs}
        if step.module_id == "report":
            refs += [_ref(check.step_id, output.product_id) for check in checks for output in check.outputs
                     if (check.step_id, output.product_id) not in present]
        steps[i] = step.model_copy(update={"depends_on": dependencies, "product_inputs": refs})
        outlines[i] = outlines[i].model_copy(update={"depends_on": dependencies})
    outline = draft.outline.model_copy(update={"steps": outlines})
    if bind_outline is not None:
        outline = bind_outline(outline)
    bound = {step.step_id: step for step in outline.steps}
    extra_columns = [name for step in additions for name in step.raw_inputs]
    for i, step in enumerate(steps):
        if step.step_id == "cohort_definition":
            steps[i] = step.model_copy(update={"raw_inputs": list(dict.fromkeys([*step.raw_inputs, *extra_columns]))})
        elif step in additions:
            module = "functional_form" if step.functional_form_spec else "robustness_replay" if step.planned_analysis_role == "sensitivity" else "adjusted_association"
            steps[i] = step.model_copy(update={"literature_bindings": _step_bindings(
                bound[step.step_id], module=module, coordinate=step.objective,
                comparator_applications=spec.applications,
            )})
    return replace(draft, outline=outline, analysis_omissions=tuple(omissions),
                   foundation=draft.foundation.model_copy(update={"outline_sha256": canonical_sha256(outline.model_dump(mode="json"))}),
                   materializations=tuple(_materialization(bound[step.step_id], step) for step in steps))


def association_analysis_omissions(draft, context, request):
    """Retain an explicit decision for supplied specs the template cannot bind."""
    from .contract import BASELINE_ASSOCIATION_FAMILY_ID

    omissions = list(draft.analysis_omissions)
    if request.family_id not in {BASELINE_ASSOCIATION_FAMILY_ID, LANDMARK_CATEGORICAL_FAMILY_ID}:
        return omissions
    specs = context.user_preferences.sensitivity_specs if context.user_preferences else ()
    requested = {spec.strategy for spec in specs}
    omissions = [item for item in omissions if item.spec_id or item.analysis not in requested]
    covered = {spec_id for item in draft.materializations for spec_id in item.step.sensitivity_spec_ids}
    covered.update(item.spec_id for item in omissions if item.spec_id)
    covered.add(request.landmark_spec_id)
    for spec in specs:
        if spec.spec_id in covered:
            continue
        absent = not spec.execution_variables or not set(spec.execution_variables) <= set(request.variable_roster)
        reason = "strategy_not_supported"
        if absent and spec.strategy in {"alternate_exposure", "alternate_definition"}:
            reason = "typed_alternative_unavailable"
        elif absent and spec.strategy == "first_stay":
            reason = "typed_restriction_unavailable"
        omissions.append(PrespecifiedAnalysisOmission(analysis=spec.strategy, spec_id=spec.spec_id, reason_code=reason))
    return omissions


def build_landmark_categorical_skeleton(
    request: FamilySpecRequest,
    spec: FamilyPlanSpec,
    *,
    bind_outline: Callable[[ProgressivePlanOutline], ProgressivePlanOutline] | None = None,
    source_absolute_risk_scope: str | None = None,
) -> FamilySkeletonDraft:
    """Project outline, foundation, and step materializations from typed facts.

    ``bind_outline`` lets the caller apply the host's ordinary outline binders
    (runtime action edges, required method sources, direct comparator) before
    the step materializations seal each outline step's digest.

    ``source_absolute_risk_scope`` is the absolute-risk population a revision's
    source plan bound.  This design reads absolute risk in its primary model's
    population; where the source read another, the template declares the
    change for complete-plan review rather than drifting from it unexplained.
    """

    if spec.request_sha256 != request.request_sha256:
        raise FamilySpecError(
            "family_spec_request_digest_mismatch",
            "the spec does not bind this request",
            path="request_sha256",
        )
    risk_scope_change_reason = (
        None
        if source_absolute_risk_scope in (None, "primary_model")
        else "This landmark design reports absolute risk in its primary model's "
        "population (stays alive and observed at the landmark, with the model's "
        f"complete cases), not in the source plan's {source_absolute_risk_scope} population."
    )
    exposure = request.primary_exposure
    outcome = request.outcome
    identity = request.identity_column
    continuous_exposure = request.exposure_kind == "continuous"
    terms = _covariate_terms(request, spec)
    covariates = [term.name for term in terms]
    continuous = _continuous_covariates(terms)
    # A complete-case refit varies the primary only by dropping the rows it
    # keeps as unmeasured; without any, the refit restates the primary.
    kept_unmeasured = [name for name in covariates if _unmeasured_category(request, name)]
    alternates = [item.execution_variables[0] for item in request.alternate_exposures]
    companions = list(request.exposure_companion_columns)
    first_stay = request.first_stay.execution_variables[0] if request.first_stay else None
    secondary = request.secondary_continuous_outcome
    landmark_columns = [request.event_time_column, request.observation_duration_column]
    method_keys = [
        key
        for key in request.allowed_literature_citation_keys
        if _method_card_elements(key)
    ]
    primary_keys = list(
        dict.fromkeys(
            [
                *(k for k in method_keys if _method_card_elements(k) & set(_MODULE_DESIGN_ELEMENTS["adjusted_association"])),
                *request.direct_comparator_literature_keys,
            ]
        )
    )[:12]
    absolute_keys = [k for k in method_keys if _method_card_elements(k) & set(_MODULE_DESIGN_ELEMENTS["absolute_risk_context"])][:12]
    robustness_keys = [k for k in method_keys if _method_card_elements(k) & set(_MODULE_DESIGN_ELEMENTS["robustness_replay"])][:12]
    functional_keys = [k for k in method_keys if _method_card_elements(k) & set(_MODULE_DESIGN_ELEMENTS["functional_form"])][:12]
    ordinal_keys = list(
        dict.fromkeys(
            [
                *(k for k in method_keys if _method_card_elements(k) & set(_MODULE_DESIGN_ELEMENTS["ordinal_trend"])),
                *request.direct_comparator_literature_keys,
            ]
        )
    )[:12]
    occurrence = request.study_population_occurrence
    occurrence_keys = [
        k
        for k in method_keys
        if _method_card_elements(k) & set(_MODULE_DESIGN_ELEMENTS["exposure_outcome_distribution"])
    ][:12]

    cohort_variables = [
        identity,
        exposure,
        outcome,
        *landmark_columns,
        *covariates,
        *([secondary] if secondary else []),
        *([first_stay] if first_stay else []),
        *request.measurement_audit_columns,
    ]
    # A continuous exposure has no levels to group by: the baseline table is
    # grouped by the binary outcome and describes the exposure as a variable.
    table_one_group = table_one_group_column(request)
    table_one_variables = (
        [exposure, *covariates, outcome] if continuous_exposure else [exposure, *covariates]
    )
    # An accepted baseline roster keeps its other rows beside the model roster.
    retained_baseline = accepted_baseline_additions(request, table_one_variables)
    table_one_variables += [row.columns[0] for row in retained_baseline]
    # As in the minimal baseline family, an unadjusted categorical model can
    # describe the requested outcome without inventing adjustment variables.
    outcome_only_table = not continuous_exposure and not terms and not retained_baseline
    if outcome_only_table:
        table_one_variables.append(outcome)
    audit_variables = [
        exposure,
        *alternates,
        *companions,
        *request.measurement_audit_columns,
        *([first_stay] if first_stay else []),
    ]
    from .contract import confounder_menu_exclusions

    menu_exclusions = confounder_menu_exclusions(request, spec)
    excluded_menu_names = [item.name for item in menu_exclusions]
    primary_variables = [identity, exposure, outcome, *landmark_columns, *covariates]
    outline_primary_variables = list(dict.fromkeys([*primary_variables, *excluded_menu_names]))
    absolute_variables = [exposure, outcome, *([secondary] if secondary else []), *landmark_columns]
    robustness_variables = [exposure, *alternates, *([first_stay] if first_stay else []), outcome, *covariates, identity]
    visualization_variables = [exposure, outcome, *([secondary] if secondary else []), *covariates, *request.measurement_audit_columns]
    report_variables = [identity, exposure, outcome, *([secondary] if secondary else []), *covariates]

    required_variables = landmark_design_roster(request, list(dict.fromkeys([*covariates, *excluded_menu_names])))
    design_limit = design_field_max_length("required_variables")
    if len(required_variables) > design_limit:
        # The spec contract refuses this roster before a template is built;
        # an exact roster reaching here must fail, never lose variables.
        raise FamilySpecError(
            "family_spec_roster_exceeds_design",
            f"the design names at most {design_limit} variables; this roster needs "
            f"{len(required_variables)}",
            path="adjustment_set",
        )
    ordinal_present = landmark_ordinal_trend_present(request)
    design = _design_selection(
        request,
        spec,
        covariates=covariates,
        spline_covariates=continuous,
        required_variables=required_variables,
        method_keys=[k for k in method_keys if k in set(primary_keys)][:6],
        ordered_trend=ordinal_present,
    )
    hours = f"{request.landmark_hours:g}"
    exposure_label = _label(spec, exposure)
    outcome_label = _label(spec, outcome)

    applications = spec.applications
    reference = request.exposure_levels[request.reference_level_index] if not continuous_exposure else ""
    contrast = request.exposure_levels[request.primary_contrast_level_index] if not continuous_exposure else ""
    risk_ratio = spec.effect_measure == "risk_ratio"
    if risk_ratio and "risk_ratio" not in family_effect_measures(request):
        # The spec contract refuses this first; a template must never fit an
        # odds ratio under a risk-ratio declaration.
        raise FamilySpecError(
            "family_spec_effect_measure_unsupported",
            f"the {request.family_id} primary cannot report a risk ratio",
            path="effect_measure",
        )
    functional_step_ids = [f"{name}_functional_form" for name in continuous]
    trend_variables = [exposure, outcome, *([secondary] if secondary else [])]

    # Pass 1: the outline (scientific intent only).  Objectives are shared with
    # the materializations below so the compiler sees one statement per step.
    objectives = {
        "cohort_definition": (
            f"Build the {hours} h landmark analysis cohort with the typed eligibility bound and record "
            "every selection stage (source rows, non-negative event time, alive and observed at the "
            "landmark, exposure evaluable) with counts."
        ),
        "table_one": (
            f"Describe baseline characteristics of the analysis cohort overall and by {outcome_label} "
            "with standardized differences only; repeated units carry no independent tests."
            if continuous_exposure
            else f"Describe baseline characteristics of the analysis cohort overall and by {exposure_label} "
            "level with standardized differences only; repeated units carry no independent tests."
        ),
        "measurement_audit": (
            f"Audit the source, component completeness, missingness, measurement process, and analytic "
            f"denominators of {exposure_label} and its companion measurement fields before any model is read."
            if continuous_exposure
            else f"Audit the source, component completeness, missingness, measurement process, and analytic "
            f"denominators of {exposure_label} and its alternate definitions before any model is read."
        ),
        "adjusted_association": (
            f"Estimate the prespecified adjusted association between {exposure_label} and {outcome_label} "
            f"after the {hours} h landmark with the exposure as a restricted cubic spline, a per-unit "
            "linear sensitivity, and the declared dependence contract."
            if continuous_exposure
            else f"Estimate the prespecified adjusted association between {exposure_label} and {outcome_label} "
            f"after the {hours} h landmark with treatment contrasts (primary contrast {contrast} vs "
            f"{reference}) and the declared dependence contract."
            + (
                " Report the adjusted risk ratio from a modified Poisson model with robust standard errors."
                if risk_ratio
                else ""
            )
        ),
        "absolute_risk_context": (
            f"Report the absolute {outcome_label} risk across the {exposure_label} range in the primary "
            "model's comparable landmark population as context for the relative estimates."
            if continuous_exposure
            else f"Report the absolute {outcome_label} risk by {exposure_label} level in the primary model's "
            "comparable landmark population as context for the relative estimates."
        ),
        "robustness_replay": (
            "Refit the primary association on complete cases, dropping the rows the primary model "
            f"keeps as unmeasured for {', '.join(_label(spec, name) for name in kept_unmeasured)}, "
            "and report comparability of estimand, denominators, and direction with the primary "
            "analysis."
            if kept_unmeasured
            else "Refit the primary association on rows complete for the exposure, every adjustment "
            "covariate, and the outcome. The primary model already fits exactly these rows, so the "
            "refit restates the primary analysis: it is documented, not counted as a sensitivity "
            "analysis."
        ),
        "ordinal_trend": (
            f"Estimate the ordered trend of {outcome_label} across {exposure_label} levels: refit the "
            "primary model with the exposure as one ordinal-linear term (same adjustment and estimator) "
            f"for the adjusted {'risk' if risk_ratio else 'odds'} ratio per level increment with its 95% "
            "CI and Wald p-value, beside per-level risks with Wilson intervals and a crude "
            "Cochran–Armitage test"
            + (
                f"; describe {_label(spec, secondary)} by level (median, IQR) with a "
                "Jonckheere–Terpstra test"
                if secondary
                else ""
            )
            + "."
        ),
        "visualization": (
            "Assemble the complementary main and supplementary displays: the adjusted exposure–risk curve "
            "and absolute risk, the linear sensitivity, the robustness summary, and the measurement audit."
            if continuous_exposure
            else "Assemble the complementary main and supplementary displays: exposure ascertainment and absolute "
            "risk, the primary adjusted association, the robustness summary, and the measurement audit."
        ),
        "report": (
            "Produce the zero-patient-row plan report for human review: sources, selection stages, "
            "denominators, missingness, sensitivity coverage, limitations, and the analysis-only "
            "interpretation boundary."
        ),
    }
    if occurrence is not None:
        objectives["study_population"] = (
            "Publish the study cohort selected by the typed eligibility bound, before the "
            f"{hours} h landmark, as the population in which the exposure occurrence is reported."
        )
        objectives["exposure_occurrence"] = (
            f"Report how often each {exposure_label} level occurs among all stays of the study "
            f"cohort, and {outcome_label} by level as description only, with denominators and "
            "confidence intervals; rows whose level could not be classified are counted, never "
            "assigned a level."
        )
    for name in continuous:
        objectives[f"{name}_functional_form"] = (
            f"Refit the primary model with {_label(spec, name)} as a restricted cubic spline instead of a "
            "linear term and compare the primary contrast with the linear form; the primary specification "
            "is retained regardless of the result."
        )

    # The study-population pair runs first, so the landmark cohort stays the
    # latest cohort count every later step is reconciled against.
    study_population_outline: list[ProgressiveOutlineStep] = (
        [
            _outline_step(
                step_id="study_population", role="auxiliary", module_id="cohort_definition",
                objective=objectives["study_population"], depends_on=[],
                variable_names=[identity], citations=[],
                population_scope=STUDY_COHORT_SCOPE,
            ),
            _outline_step(
                step_id="exposure_occurrence", role="secondary",
                module_id="exposure_outcome_distribution",
                objective=objectives["exposure_occurrence"], depends_on=["study_population"],
                variable_names=[exposure, outcome], citations=occurrence_keys,
                population_scope=STUDY_COHORT_SCOPE,
            ),
        ]
        if occurrence is not None
        else []
    )
    outline_steps: list[ProgressiveOutlineStep] = [
        *study_population_outline,
        _outline_step(
            step_id="cohort_definition", role="auxiliary", module_id="cohort_definition",
            objective=objectives["cohort_definition"], depends_on=[],
            variable_names=cohort_variables, citations=[],
        ),
        _outline_step(
            step_id="table_one", role="auxiliary", module_id="table_one",
            objective=objectives["table_one"], depends_on=["cohort_definition"],
            variable_names=table_one_variables, citations=[],
        ),
        _outline_step(
            step_id="measurement_audit", role="auxiliary", module_id="measurement_audit",
            objective=objectives["measurement_audit"], depends_on=["cohort_definition"],
            variable_names=audit_variables, citations=[],
        ),
        _outline_step(
            step_id="adjusted_association", role="primary", module_id="adjusted_association",
            objective=objectives["adjusted_association"],
            depends_on=["cohort_definition", "measurement_audit"],
            variable_names=outline_primary_variables, citations=primary_keys, action=PRIMARY_ACTION,
        ),
        _outline_step(
            step_id="absolute_risk_context", role="secondary", module_id="absolute_risk_context",
            objective=objectives["absolute_risk_context"], depends_on=["adjusted_association"],
            variable_names=absolute_variables, citations=absolute_keys,
            population_scope="primary_model",
            population_scope_change_reason=risk_scope_change_reason,
        ),
        _outline_step(
            step_id="robustness_replay", role="sensitivity", module_id="robustness_replay",
            objective=objectives["robustness_replay"], depends_on=["adjusted_association"],
            variable_names=robustness_variables, citations=robustness_keys,
        ),
        *(
            _outline_step(
                step_id=f"{name}_functional_form", role="sensitivity", module_id="custom_analysis",
                objective=objectives[f"{name}_functional_form"], depends_on=["adjusted_association"],
                variable_names=[name], citations=functional_keys,
            )
            for name in continuous
        ),
        *(
            [
                _outline_step(
                    step_id="ordinal_trend", role="secondary", module_id="custom_analysis",
                    objective=objectives["ordinal_trend"], depends_on=["adjusted_association"],
                    variable_names=trend_variables, citations=ordinal_keys,
                    action=ORDINAL_TREND_ACTION,
                )
            ]
            if ordinal_present
            else []
        ),
    ]
    visualization_deps = [
        "measurement_audit", "adjusted_association", "absolute_risk_context", "robustness_replay",
    ]
    outline_steps.append(
        _outline_step(
            step_id="visualization", role="auxiliary", module_id="visualization",
            objective=objectives["visualization"], depends_on=visualization_deps,
            variable_names=visualization_variables, citations=[],
        )
    )
    outline_steps.append(
        _outline_step(
            step_id="report", role="auxiliary", module_id="report",
            objective=objectives["report"], depends_on=[step.step_id for step in outline_steps],
            variable_names=report_variables, citations=[],
        )
    )
    outline = ProgressivePlanOutline(
        analysis_type="association_study",
        cohort_objective=(
            f"Estimate the adjusted observational dose–response between {exposure_label} "
            f"(0–{hours} h) and {outcome_label} after the {hours} h landmark in the study cohort, "
            "keeping unmeasured exposure, repeated stays, missingness, and measurement limits visible for review."
            if continuous_exposure
            else "Estimate the observational association"
            + (" and ordered gradient" if ordinal_present else "")
            + f" between {exposure_label} "
            f"(0–{hours} h) and {outcome_label} after the {hours} h landmark in the study cohort, "
            "keeping unknown exposure, repeated stays, missingness, and measurement limits visible for review."
        ),
        design_selection=design,
        steps=outline_steps,
        rationale=(
            f"Family template {request.family_id}: the host projected every executable "
            "coordinate from typed StudyContext facts, including the bound adjustment roster; "
            "the Planner supplied reader labels and comparator applications. "
        ),
    )
    if bind_outline is not None:
        outline = bind_outline(outline)
    bound = {step.step_id: step for step in outline.steps}

    # Pass 2: executable detail for each sealed outline step.
    def bindings(step_id: str, module: str, coordinate: str) -> list[ProgressiveLiteratureBinding]:
        return _step_bindings(
            bound[step_id], module=module, coordinate=coordinate,
            comparator_applications=applications,
        )

    replay_ids = [
        *(item.spec_id for item in request.alternate_exposures),
        *([request.first_stay.spec_id] if request.first_stay else []),
        request.complete_case_spec_id or "complete_case_primary_covariates",
        request.landmark_spec_id,
    ]
    study_population_steps: list[ProgressiveSkeletonStep] = (
        [
            ProgressiveSkeletonStep(
                step_id="study_population", planned_analysis_role="auxiliary",
                module_id="cohort_definition", objective=objectives["study_population"],
                depends_on=[], raw_inputs=[], population_scope=STUDY_COHORT_SCOPE,
                outputs=[
                    ProgressiveOutputIntent(
                        product_id=occurrence.product_id, semantic_role="analysis_cohort"
                    )
                ],
                literature_bindings=[],
            ),
            ProgressiveSkeletonStep(
                step_id="exposure_occurrence", planned_analysis_role="secondary",
                module_id="exposure_outcome_distribution",
                objective=objectives["exposure_occurrence"], depends_on=["study_population"],
                raw_inputs=[exposure, outcome],
                product_inputs=[_ref("study_population", occurrence.product_id)],
                primary_exposure=exposure, outcome=outcome, outcome_type="binary",
                event_level_index=request.event_level_index,
                reference_exposure_level_index=request.reference_level_index,
                comparison_exposure_level_index=request.primary_contrast_level_index,
                denominator_policy=occurrence.denominator_policy,
                missing_exposure_policy=occurrence.missing_exposure_policy,
                missing_outcome_policy=occurrence.missing_outcome_policy,
                confidence_level=0.95,
                population_scope=STUDY_COHORT_SCOPE,
                literature_bindings=bindings(
                    "exposure_occurrence", "exposure_outcome_distribution",
                    "study-population exposure occurrence",
                ),
            ),
        ]
        if occurrence is not None
        else []
    )
    steps: list[ProgressiveSkeletonStep] = [
        *study_population_steps,
        ProgressiveSkeletonStep(
            step_id="cohort_definition", planned_analysis_role="auxiliary", module_id="cohort_definition",
            objective=objectives["cohort_definition"], depends_on=[],
            raw_inputs=list(dict.fromkeys(cohort_variables)), literature_bindings=[],
        ),
        ProgressiveSkeletonStep(
            step_id="table_one", planned_analysis_role="auxiliary", module_id="table_one",
            objective=objectives["table_one"], depends_on=["cohort_definition"],
            raw_inputs=list(dict.fromkeys(table_one_variables)),
            table_one_group_by=table_one_group, table_one_mode="descriptive_smd_only",
            table_one_variables=[
                *([ProgressiveTableOneVariable(name=outcome, summary="count_percent")] if outcome_only_table else []),
                *(
                    [ProgressiveTableOneVariable(name=exposure, summary="median_iqr")]
                    if continuous_exposure
                    else []
                ),
                *(
                    ProgressiveTableOneVariable(name=term.name, summary=_table_one_summary(term.coding))
                    for term in terms
                ),
                *(
                    ProgressiveTableOneVariable(name=row.columns[0], summary=row.summary)
                    for row in retained_baseline
                ),
            ],
            literature_bindings=[],
        ),
        ProgressiveSkeletonStep(
            step_id="measurement_audit", planned_analysis_role="auxiliary", module_id="measurement_audit",
            objective=objectives["measurement_audit"], depends_on=["cohort_definition"],
            raw_inputs=list(dict.fromkeys(audit_variables)),
            product_inputs=[_ref("cohort_definition", "artifact:analysis_cohort")],
            outputs=[
                ProgressiveOutputIntent(product_id=product, semantic_role=role)
                for product, role in _MEASUREMENT_AUDIT_OUTPUTS
            ],
            literature_bindings=[],
        ),
        ProgressiveSkeletonStep(
            step_id="adjusted_association", planned_analysis_role="primary", module_id="adjusted_association",
            objective=objectives["adjusted_association"],
            depends_on=["cohort_definition", "measurement_audit"],
            raw_inputs=list(dict.fromkeys(primary_variables)),
            product_inputs=[
                _ref("cohort_definition", "artifact:analysis_cohort"),
                _ref("measurement_audit", "table:measurement_audit_denominators"),
            ],
            scientific_action_id=PRIMARY_ACTION,
            primary_exposure=exposure, outcome=outcome, outcome_type="binary",
            model_terms=[
                ProgressiveModelTermIntent(
                    name=exposure, role="exposure",
                    coding=(
                        "continuous"
                        if continuous_exposure
                        else "categorical" if len(request.exposure_levels) > 2 else "binary"
                    ),
                    reference_level_index=None if continuous_exposure else request.reference_level_index,
                ),
                *terms,
            ],
            event_level_index=request.event_level_index,
            reference_exposure_level_index=None if continuous_exposure else request.reference_level_index,
            comparison_exposure_level_index=(
                None if continuous_exposure else request.primary_contrast_level_index
            ),
            primary_contrast_level_index=(
                None if continuous_exposure else request.primary_contrast_level_index
            ),
            confidence_level=0.95,
            effect_measure="risk_ratio" if risk_ratio else None,
            # The signed spline runtime owns the landmark obligation through the
            # primary fit itself; declaring the spec here keeps plan shaping from
            # projecting a duplicate analysis-only landmark step.
            sensitivity_spec_ids=[request.landmark_spec_id] if continuous_exposure else [],
            literature_bindings=bindings(
                "adjusted_association", "adjusted_association", "primary adjusted association"
            ),
        ),
        ProgressiveSkeletonStep(
            step_id="absolute_risk_context", planned_analysis_role="secondary",
            module_id="absolute_risk_context", objective=objectives["absolute_risk_context"],
            depends_on=["adjusted_association"],
            raw_inputs=list(dict.fromkeys([exposure, outcome, *([secondary] if secondary else [])])),
            product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates")],
            primary_exposure=exposure, outcome=outcome, population_scope="primary_model",
            population_scope_change_reason=risk_scope_change_reason,
            literature_bindings=bindings(
                "absolute_risk_context", "absolute_risk_context", "absolute-risk context"
            ),
        ),
        ProgressiveSkeletonStep(
            step_id="robustness_replay", planned_analysis_role="sensitivity", module_id="robustness_replay",
            objective=objectives["robustness_replay"], depends_on=["adjusted_association"],
            raw_inputs=list(dict.fromkeys(robustness_variables)),
            product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates")],
            sensitivity_spec_ids=list(dict.fromkeys(replay_ids)),
            literature_bindings=bindings(
                "robustness_replay", "robustness_replay", "prespecified robustness replay"
            ),
        ),
    ]
    for name in continuous:
        step_id = f"{name}_functional_form"
        steps.append(
            ProgressiveSkeletonStep(
                step_id=step_id, planned_analysis_role="sensitivity", module_id="custom_analysis",
                objective=objectives[step_id], depends_on=["adjusted_association"],
                raw_inputs=[name],
                product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates")],
                outputs=[
                    ProgressiveOutputIntent(
                        product_id=f"table:{name}_functional_form_sensitivity",
                        semantic_role="scientific_sensitivity",
                    )
                ],
                custom_method=FUNCTIONAL_FORM_METHOD,
                sensitivity_spec_ids=[
                    request.functional_form_spec_ids.get(name, f"{name}_restricted_cubic_spline")
                ],
                functional_form_spec={
                    "target_column": name,
                    "comparison": "restricted_cubic_spline_vs_linear",
                    "knot_quantiles": list(FUNCTIONAL_FORM_KNOT_QUANTILES),
                },
                literature_bindings=bindings(
                    step_id, "functional_form", f"{name} functional-form sensitivity"
                ),
            )
        )
    if ordinal_present:
        steps.append(
            ProgressiveSkeletonStep(
                step_id="ordinal_trend", planned_analysis_role="secondary", module_id="custom_analysis",
                objective=objectives["ordinal_trend"], depends_on=["adjusted_association"],
                raw_inputs=trend_variables,
                product_inputs=[_ref("adjusted_association", "table:adjusted_association_estimates")],
                outputs=[ProgressiveOutputIntent(product_id="table:ordinal_trend", semantic_role="custom")],
                scientific_action_id=ORDINAL_TREND_ACTION, custom_method=ORDINAL_TREND_METHOD,
                literature_bindings=bindings("ordinal_trend", "ordinal_trend", "typed ordered trend"),
            )
        )
    steps.append(
        ProgressiveSkeletonStep(
            step_id="visualization", planned_analysis_role="auxiliary", module_id="visualization",
            objective=objectives["visualization"], depends_on=visualization_deps, raw_inputs=[],
            product_inputs=[
                _ref("absolute_risk_context", "table:absolute_risk_context"),
                _ref("adjusted_association", "table:adjusted_association_estimates"),
                _ref("robustness_replay", "table:robustness_matrix"),
                _ref("robustness_replay", "table:robustness_summary"),
            ],
            outputs=[ProgressiveOutputIntent(product_id="figure:visualization", semantic_role="figure")],
            literature_bindings=[],
        )
    )
    steps.append(
        ProgressiveSkeletonStep(
            step_id="report", planned_analysis_role="auxiliary", module_id="report",
            objective=objectives["report"], depends_on=bound["report"].depends_on, raw_inputs=[],
            product_inputs=[
                _ref("cohort_definition", "artifact:analysis_cohort"),
                _ref("cohort_definition", "table:cohort_flow"),
                _ref("table_one", "table:table_one"),
                *(_ref("measurement_audit", product) for product, _role in _MEASUREMENT_AUDIT_OUTPUTS),
                _ref("adjusted_association", "table:adjusted_association_estimates"),
                _ref("absolute_risk_context", "table:absolute_risk_context"),
                _ref("robustness_replay", "table:robustness_matrix"),
                _ref("robustness_replay", "table:robustness_summary"),
                *(
                    _ref(step_id, f"table:{step_id}_sensitivity")
                    for step_id in functional_step_ids
                ),
                *([_ref("ordinal_trend", "table:ordinal_trend")] if ordinal_present else []),
                *(
                    [_ref("exposure_occurrence", "table:exposure_outcome_distribution")]
                    if occurrence is not None
                    else []
                ),
                _ref("visualization", "figure:visualization"),
            ],
            outputs=[ProgressiveOutputIntent(product_id="report:report", semantic_role="report")],
            literature_bindings=[],
        )
    )
    if [step.step_id for step in steps] != [step.step_id for step in outline.steps]:
        raise FamilySpecError(
            "family_spec_template_step_mismatch",
            "template outline and materialization rosters diverged",
            path="steps",
        )

    outline_sha256 = canonical_sha256(outline.model_dump(mode="json"))
    foundation = ProgressiveFoundationMaterialization(
        outline_sha256=outline_sha256,
        foundation=ProgressivePlanFoundation(
            cohort=_cohort_intent(request, spec.population),
            display_labels=[
                ProgressiveDisplayLabel(key=key, value=value)
                for key, value in spec.labels.items()
                # Level labels are sealed only for the study-population distribution.
                if key in {*request.variable_roster, *request.level_label_keys}
            ],
            robustness_intents=[
                ProgressiveRobustnessIntent(
                    spec_id=request.complete_case_spec_id or "complete_case_primary_covariates",
                    axis="missing",
                    description=(
                        "Re-estimate the primary association on rows with the exposure, every adjustment "
                        "covariate, and the outcome all available, and compare with the primary analysis; "
                        "event times are not used to define completeness."
                        if kept_unmeasured
                        else "Re-estimate the primary association on rows with the exposure, every "
                        "adjustment covariate, and the outcome all available; the primary model already "
                        "fits exactly these rows, so this documents the primary analysis rather than "
                        "varying it. Event times are not used to define completeness."
                    ),
                    missing_strategy="complete_case",
                    complete_case_variables=list(dict.fromkeys([exposure, *covariates, outcome])),
                )
            ],
            know_how_decisions=[],
            confounder_menu_exclusions=menu_exclusions,
        ),
    )
    materializations = tuple(
        _materialization(bound[step.step_id], step) for step in steps
    )
    from .contract import first_result_subset
    return first_result_subset(association_default_checks(FamilySkeletonDraft(
        outline=outline, foundation=foundation, materializations=materializations
    ), request, spec, bind_outline=bind_outline), request)


#: The one projection entry point for both landmark association families; the
#: categorical name stays as the original public alias.
build_landmark_association_skeleton = build_landmark_categorical_skeleton


__all__ = [
    "FUNCTIONAL_FORM_KNOT_QUANTILES",
    "FUNCTIONAL_FORM_METHOD",
    "FamilySkeletonDraft",
    "ORDINAL_TREND_ACTION",
    "ORDINAL_TREND_METHOD",
    "PRIMARY_ACTION",
    "build_landmark_association_skeleton",
    "build_landmark_categorical_skeleton",
    "keeps_unmeasured_covariate_rows",
    "population_restricts",
    "stated_population_sentence",
    "typed_bound_applies",
]
