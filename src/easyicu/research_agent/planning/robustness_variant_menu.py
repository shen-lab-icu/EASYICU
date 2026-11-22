"""The host's menu of independent robustness variants (0.1.5 P0).

At the paper tier an association study must show at least one *independent*
sensitivity variant: a re-estimate that differs from the primary analysis.
Left to the Planner, the only compilable robustness intent was a complete-case
refit, which on data without missing values reproduces the primary exactly and
counts as a restatement.  This module owns the closed list of variants the host
itself can state and replay, the aggregate facts that decide whether each one
is available, and the plain-language reason when it is not.

It reads metadata only (variable names, units, missingness profiles); it never
inspects rows, ranks variants by their results, or fits anything.  Execution
stays with the robustness replay owner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from ..research_context.minimum_stay import minimum_icu_stay_hours
from ..research_context.stay_events import ICU_LENGTH_OF_STAY_CONCEPT
from ..schema import ResearchContext
from .family_spec.contract import prediction_risk_set_predicates
from .progressive_contract import ProgressivePlanFoundation, ProgressiveRobustnessIntent
from .robustness_contract import RobustnessSpec

#: The most variants the host will add to a plan (supervisor ruling S1870).
MAX_HOST_VARIANTS = 4
#: Stays shorter than this many hours leave the early-stay variant.
EARLY_STAY_HOURS = 24.0
EARLY_STAY_SPEC_ID = "host_exclude_stays_under_24h"
COMPLETE_CASE_SPEC_ID = "host_complete_case"
IPW_COMPLETE_CASE_SPEC_ID = "host_ipw_complete_case"
IPW_MISSING_STRATEGY = "inverse_probability_weighting"
DEFAULT_IPW_TRUNCATE_QUANTILES: tuple[float, float] = (0.01, 0.99)
DEFAULT_IPW_MIN_INCOMPLETE_ROWS = 10
DEFAULT_IPW_MIN_COMPLETE_ROWS = 20
DEFAULT_IPW_SEED = 20260101

VariantKind = Literal["early_stay_exclusion", "complete_case", "ipw_complete_case"]


@dataclass(frozen=True)
class VariantMenuEntry:
    kind: VariantKind
    spec_id: str
    label_en: str
    label_zh: str
    #: A ready intent when the variant is available via ProgressiveRobustnessIntent, else ``None``.
    intent: Optional[ProgressiveRobustnessIntent] = None
    #: What is missing, in the reader's words, when it is not available.
    unavailable_en: str = ""
    unavailable_zh: str = ""
    #: A ready lockable RobustnessSpec when available, else ``None``.
    spec: Optional[RobustnessSpec] = None

    @property
    def available(self) -> bool:
        return self.intent is not None or self.spec is not None


def _stay_unit(context: ResearchContext) -> Optional[str]:
    variable = next(
        (item for item in context.variables if item.name == ICU_LENGTH_OF_STAY_CONCEPT),
        None,
    )
    if variable is None:
        return None
    unit = str(variable.unit or "").strip().casefold()
    if unit in {"", "d", "day", "days"}:
        return "days"
    if unit in {"h", "hr", "hrs", "hour", "hours"}:
        return "hours"
    return None


def _primary_already_excludes_early_stays(context: ResearchContext) -> bool:
    """Whether the study's own minimum-stay or landmark rule already excludes <24h ICU stays."""

    min_hours = minimum_icu_stay_hours(context)
    if min_hours is not None and min_hours >= EARLY_STAY_HOURS:
        return True
    prefs = getattr(context, "user_preferences", None)
    for spec in getattr(prefs, "sensitivity_specs", ()) or ():
        if (
            getattr(spec, "axis", None) == "timing"
            and getattr(spec, "strategy", None) == "landmark"
            and getattr(spec, "observation_duration_variable", None)
            == ICU_LENGTH_OF_STAY_CONCEPT
        ):
            landmark_h = getattr(spec, "landmark_hours", None)
            if landmark_h is not None and float(landmark_h) >= EARLY_STAY_HOURS:
                return True
    return False


def _early_stay_entry(context: ResearchContext) -> VariantMenuEntry:
    label_en = "Exclude stays shorter than 24 hours (includes deaths within 24 hours)"
    label_zh = "排除 ICU 住院不足 24 小时的病例（含 24 小时内死亡）"
    unit = _stay_unit(context)
    if unit is None:
        return VariantMenuEntry(
            "early_stay_exclusion", EARLY_STAY_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "the ICU length of stay (los_icu) is not available in days or hours, "
                "so very short stays and early deaths cannot be excluded"
            ),
            unavailable_zh="数据里没有以天或小时记录的 ICU 住院时长（los_icu），无法排除过短住院和早期死亡",
        )
    if _primary_already_excludes_early_stays(context):
        return VariantMenuEntry(
            "early_stay_exclusion", EARLY_STAY_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "the primary cohort or landmark eligibility already enforces an ICU "
                "stay of at least 24 hours, so excluding stays under 24 hours would "
                "duplicate the primary population"
            ),
            unavailable_zh="主队列或 24 小时界标条件已要求 ICU 住院不少于 24 小时，排除不足 24 小时住院会与主分析重复",
        )
    # The same stays-still-in-the-ICU predicate a static prediction uses for
    # its risk set; here it only defines a restricted copy of the cohort.
    predicates = prediction_risk_set_predicates(
        prediction_time_hours=EARLY_STAY_HOURS, icu_stay_unit=unit
    )
    n_stays = context.cohort.n_stays
    if n_stays < 100:
        return VariantMenuEntry(
            "early_stay_exclusion", EARLY_STAY_SPEC_ID, label_en, label_zh,
            unavailable_en=f"the cohort has {n_stays} stays; a restricted cohort needs at least 100",
            unavailable_zh=f"队列只有 {n_stays} 例，受限队列分析至少需要 100 例",
        )
    return VariantMenuEntry(
        "early_stay_exclusion", EARLY_STAY_SPEC_ID, label_en, label_zh,
        intent=ProgressiveRobustnessIntent(
            spec_id=EARLY_STAY_SPEC_ID,
            axis="cohort",
            description=(
                "Refit the declared model after excluding stays shorter than "
                "24 hours, which also removes deaths within 24 hours."
            ),
            cohort_exclusion=[
                predicate.model_copy(update={"op": "<="}) for predicate in predicates
            ],
        ),
    )


def model_variables_with_missing_values(
    context: ResearchContext, names: Sequence[str]
) -> list[str]:
    """Model variables that have at least one missing value (metadata only)."""

    found: list[str] = []
    for name in names:
        descriptor = context.variable(name)
        profile = getattr(descriptor, "missingness", None)
        if profile is not None and int(profile.n_missing) > 0:
            found.append(name)
    return found


def _variable_n_missing(context: ResearchContext, name: str) -> int:
    descriptor = context.variable(name)
    profile = getattr(descriptor, "missingness", None)
    if profile is None:
        return 0
    return int(profile.n_missing or 0)


def _variable_n_total(context: ResearchContext, name: str) -> int:
    descriptor = context.variable(name)
    profile = getattr(descriptor, "missingness", None)
    if profile is not None and getattr(profile, "n_total", None) is not None:
        return int(profile.n_total)
    return int(getattr(getattr(context, "cohort", None), "n_stays", 0) or 0)


def _pre_exposure_covariate_names(
    context: ResearchContext, model_variables: Sequence[str]
) -> list[str]:
    """Declared model covariates excluding exposure, outcome, IDs, and time axes."""

    exposure = str(getattr(context, "primary_exposure", "") or "").strip()
    outcome = str(getattr(context, "target_outcome", "") or "").strip()
    id_columns = set(getattr(getattr(context, "cohort", None), "id_columns", ()) or ())
    covariates: list[str] = []
    for raw in model_variables:
        name = str(raw or "").strip()
        if not name or name in {exposure, outcome} or name in id_columns or name in covariates:
            continue
        descriptor = context.variable(name)
        if descriptor is not None:
            role_val = str(getattr(getattr(descriptor, "role", None), "value", "") or "").strip().lower()
            if role_val in {"id", "index", "time", "outcome"}:
                continue
            obs_sem = getattr(descriptor, "observation_semantics", None)
            if obs_sem is not None and getattr(obs_sem, "kind", None) == "conditional_event_time":
                continue
        covariates.append(name)
    return covariates


def _primary_already_equals_complete_case(
    context: ResearchContext,
    model_variables: Sequence[str],
    *,
    primary_is_complete_case: Optional[bool] = None,
) -> bool:
    """Whether the primary association model already equals complete case on these variables.

    When explicitly specified by the caller, honour ``primary_is_complete_case``.
    Otherwise infer conservatively from metadata only: no association primary
    can retain unmeasured exposure or outcome rows, so if the only variables
    with missing values are the declared primary exposure and/or target outcome
    (no covariate has missing values), complete-case is guaranteed to duplicate
    the primary analysis.
    """

    if primary_is_complete_case is not None:
        return bool(primary_is_complete_case)
    with_missing = model_variables_with_missing_values(context, model_variables)
    if not with_missing:
        return True
    exposure = str(getattr(context, "primary_exposure", "") or "").strip()
    outcome = str(getattr(context, "target_outcome", "") or "").strip()
    non_covariates = {name for name in (exposure, outcome) if name}
    if non_covariates and all(name in non_covariates for name in with_missing):
        return True
    return False


def _complete_case_entry(
    context: ResearchContext,
    model_variables: Sequence[str],
    *,
    primary_is_complete_case: Optional[bool] = None,
) -> VariantMenuEntry:
    label_en = "Refit on complete cases only"
    label_zh = "只用完整记录重新拟合"
    with_missing = model_variables_with_missing_values(context, model_variables)
    if not with_missing:
        return VariantMenuEntry(
            "complete_case", COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "none of the model variables has a missing value, so a complete-case "
                "refit would repeat the primary analysis"
            ),
            unavailable_zh="模型变量都没有缺失值，完整记录重新拟合会与主分析完全相同",
        )
    if _primary_already_equals_complete_case(
        context,
        model_variables,
        primary_is_complete_case=primary_is_complete_case,
    ):
        return VariantMenuEntry(
            "complete_case", COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "the primary analysis already equals complete case on these model "
                "variables, so a complete-case refit would repeat the primary analysis"
            ),
            unavailable_zh="主分析已等同于这些模型变量的完整记录分析，完整记录重新拟合会与主分析完全相同",
        )
    vars_list = list(model_variables)
    description = "Refit the declared model on complete observations."
    return VariantMenuEntry(
        "complete_case", COMPLETE_CASE_SPEC_ID, label_en, label_zh,
        intent=ProgressiveRobustnessIntent(
            spec_id=COMPLETE_CASE_SPEC_ID,
            axis="missing",
            description=description,
            missing_strategy="complete_case",
            complete_case_variables=vars_list,
        ),
        spec=RobustnessSpec(
            spec_id=COMPLETE_CASE_SPEC_ID,
            axis="missing",
            description=description,
            missing_override={
                "strategy": "complete_case",
                "variables": vars_list,
                "audit_flags": None,
            },
        ),
    )


def _ipw_missing_entry(
    context: ResearchContext,
    model_variables: Sequence[str],
) -> VariantMenuEntry:
    label_en = "Inverse-probability weighted complete-case refit"
    label_zh = "完整记录逆概率加权重新拟合"
    with_missing = model_variables_with_missing_values(context, model_variables)
    if not with_missing:
        return VariantMenuEntry(
            "ipw_complete_case", IPW_COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "none of the model variables has a missing value, so inverse-probability "
                "weighting for missingness would repeat the primary analysis"
            ),
            unavailable_zh="模型变量都没有缺失值，缺失逆概率加权会与主分析完全相同",
        )
    max_missing = max(_variable_n_missing(context, name) for name in with_missing)
    if max_missing < DEFAULT_IPW_MIN_INCOMPLETE_ROWS:
        return VariantMenuEntry(
            "ipw_complete_case", IPW_COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                f"at most {max_missing} incomplete rows are available; inverse-probability "
                f"selection weighting requires at least {DEFAULT_IPW_MIN_INCOMPLETE_ROWS} incomplete rows"
            ),
            unavailable_zh=(
                f"缺失记录最多只有 {max_missing} 例，逆概率加权选择模型至少需要 "
                f"{DEFAULT_IPW_MIN_INCOMPLETE_ROWS} 例缺失记录"
            ),
        )
    n_stays = int(getattr(getattr(context, "cohort", None), "n_stays", 0) or 0)
    if n_stays > 0 and (n_stays - max_missing) < DEFAULT_IPW_MIN_COMPLETE_ROWS:
        return VariantMenuEntry(
            "ipw_complete_case", IPW_COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                f"fewer than {DEFAULT_IPW_MIN_COMPLETE_ROWS} complete rows remain for "
                "inverse-probability weighted refitting"
            ),
            unavailable_zh=(
                f"剩余完整记录不足 {DEFAULT_IPW_MIN_COMPLETE_ROWS} 例，无法拟合逆概率加权模型"
            ),
        )
    covariates = _pre_exposure_covariate_names(context, model_variables)
    if not covariates:
        return VariantMenuEntry(
            "ipw_complete_case", IPW_COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "no declared pre-exposure covariates are available to fit the "
                "inverse-probability selection model"
            ),
            unavailable_zh="没有已声明的暴露前协变量可用于拟合逆概率缺失选择模型",
        )
    exposure = str(getattr(context, "primary_exposure", "") or "").strip()
    outcome = str(getattr(context, "target_outcome", "") or "").strip()
    non_cov_missing = any(name in {exposure, outcome} for name in with_missing)
    if non_cov_missing:
        selection_covariates = [
            name
            for name in covariates
            if _variable_n_total(context, name) <= 0
            or _variable_n_missing(context, name) < _variable_n_total(context, name)
        ]
    else:
        # When exposure and outcome are fully observed and only covariates are
        # missing, only fully observed pre-exposure covariates can predict
        # complete-case membership across both complete and incomplete rows.
        selection_covariates = [
            name for name in covariates if _variable_n_missing(context, name) == 0
        ]
    if not selection_covariates:
        return VariantMenuEntry(
            "ipw_complete_case", IPW_COMPLETE_CASE_SPEC_ID, label_en, label_zh,
            unavailable_en=(
                "no observed pre-exposure covariate is available across incomplete "
                "rows to fit the inverse-probability selection model"
            ),
            unavailable_zh="缺失记录上缺少完整观测的暴露前协变量，无法拟合逆概率缺失选择模型",
        )
    description = (
        "Refit the declared primary model with stabilized inverse-probability-of-"
        "selection weights (logistic selection model on declared pre-exposure "
        "covariates, truncated at the 1st and 99th percentiles)."
    )
    spec = RobustnessSpec(
        spec_id=IPW_COMPLETE_CASE_SPEC_ID,
        axis="missing",
        description=description,
        missing_override={
            "strategy": IPW_MISSING_STRATEGY,
            "variables": list(model_variables),
            "selection_covariates": list(selection_covariates),
            "stabilized": True,
            "truncate_quantiles": list(DEFAULT_IPW_TRUNCATE_QUANTILES),
            "min_incomplete_rows": DEFAULT_IPW_MIN_INCOMPLETE_ROWS,
            "seed": DEFAULT_IPW_SEED,
        },
    )
    return VariantMenuEntry(
        "ipw_complete_case",
        IPW_COMPLETE_CASE_SPEC_ID,
        label_en,
        label_zh,
        intent=None,
        spec=spec,
    )


def build_variant_menu(
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    primary_is_complete_case: Optional[bool] = None,
) -> list[VariantMenuEntry]:
    """The host's variants in its fixed fill order (never by result)."""

    return [
        _early_stay_entry(context),
        _complete_case_entry(
            context,
            model_variables,
            primary_is_complete_case=primary_is_complete_case,
        ),
        _ipw_missing_entry(context, model_variables),
    ]


def intent_is_independent(
    intent: ProgressiveRobustnessIntent,
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    primary_is_complete_case: Optional[bool] = None,
) -> bool:
    """Whether an intent can differ from the primary analysis.

    A restricted cohort always can.  A complete-case refit can only when some
    variable it holds complete actually has missing values AND the primary
    analysis does not already equal complete case on those variables.
    """

    if intent.cohort_exclusion:
        return True
    if intent.missing_strategy == "complete_case":
        names = list(intent.complete_case_variables) or list(model_variables)
        if not model_variables_with_missing_values(context, names):
            return False
        return not _primary_already_equals_complete_case(
            context,
            names,
            primary_is_complete_case=primary_is_complete_case,
        )
    return False


@dataclass(frozen=True)
class VariantFill:
    foundation: ProgressivePlanFoundation
    added: tuple[str, ...]
    #: Reasons for the entries that could not be offered; names what is missing.
    unavailable: tuple[VariantMenuEntry, ...]
    has_independent_variant: bool


@dataclass(frozen=True)
class HostSpecFill:
    """Result of selecting lockable host RobustnessSpecs from the menu."""

    specs: tuple[RobustnessSpec, ...]
    added: tuple[str, ...]
    unavailable: tuple[VariantMenuEntry, ...]
    has_independent_variant: bool


def _spec_is_independent_for_menu(
    spec: RobustnessSpec,
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    primary_is_complete_case: Optional[bool] = None,
) -> bool:
    if spec.cohort_override is not None:
        return True
    if spec.outcome_override:
        return True
    override = spec.missing_override or {}
    strategy = str(override.get("strategy") or "").strip().lower()
    if strategy == "complete_case":
        raw_vars = override.get("variables")
        names = (
            [str(v) for v in raw_vars if str(v or "").strip()]
            if isinstance(raw_vars, (list, tuple)) and raw_vars
            else list(model_variables)
        )
        if not model_variables_with_missing_values(context, names):
            return False
        return not _primary_already_equals_complete_case(
            context,
            names,
            primary_is_complete_case=primary_is_complete_case,
        )
    if strategy == IPW_MISSING_STRATEGY:
        return bool(model_variables_with_missing_values(context, model_variables))
    return False


def select_host_robustness_specs(
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    existing_specs: Sequence[RobustnessSpec] = (),
    primary_is_complete_case: Optional[bool] = None,
    limit: int = MAX_HOST_VARIANTS,
) -> HostSpecFill:
    """Select lockable host RobustnessSpecs without duplicating a complete-case primary.

    Existing specs are preserved as written, but a complete-case spec that
    duplicates the primary does not cover the ``missing`` axis; the host menu
    adds the lockable IPW missing-data spec (when supported) and never offers
    ``host_complete_case`` when the primary already equals complete case.
    """

    existing = list(existing_specs)
    covered_axes = {
        spec.axis
        for spec in existing
        if _spec_is_independent_for_menu(
            spec,
            context,
            model_variables=model_variables,
            primary_is_complete_case=primary_is_complete_case,
        )
    }
    menu = build_variant_menu(
        context,
        model_variables=model_variables,
        primary_is_complete_case=primary_is_complete_case,
    )
    present = {spec.spec_id for spec in existing}
    added: list[RobustnessSpec] = []
    for entry in menu:
        if len(existing) + len(added) >= limit:
            break
        if not entry.available or entry.spec is None:
            continue
        if entry.spec_id in present:
            continue
        if entry.spec.axis in covered_axes:
            continue
        added.append(entry.spec)
        covered_axes.add(entry.spec.axis)
    unavailable = tuple(item for item in menu if not item.available)
    if not added:
        return HostSpecFill(
            specs=tuple(existing),
            added=(),
            unavailable=unavailable,
            has_independent_variant=bool(covered_axes),
        )
    return HostSpecFill(
        specs=tuple([*existing, *added]),
        added=tuple(spec.spec_id for spec in added),
        unavailable=unavailable,
        has_independent_variant=bool(covered_axes),
    )


def fill_independent_variants(
    foundation: ProgressivePlanFoundation,
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    limit: int = MAX_HOST_VARIANTS,
    primary_is_complete_case: Optional[bool] = None,
) -> VariantFill:
    """Make sure the foundation locks at least one independent variant.

    Planner intents are kept as written.  When none of them can differ from the
    primary, the host adds menu entries in fixed order up to ``limit`` in total.
    Idempotent: entries already present by id are not added again.
    """

    existing = list(foundation.robustness_intents)
    independent = any(
        intent_is_independent(
            item,
            context,
            model_variables=model_variables,
            primary_is_complete_case=primary_is_complete_case,
        )
        for item in existing
    )
    menu = build_variant_menu(
        context,
        model_variables=model_variables,
        primary_is_complete_case=primary_is_complete_case,
    )
    if independent:
        return VariantFill(foundation, (), (), True)
    present = {item.spec_id for item in existing}
    added: list[ProgressiveRobustnessIntent] = []
    for entry in menu:
        if len(existing) + len(added) >= limit:
            break
        if entry.available and entry.intent is not None and entry.spec_id not in present:
            added.append(entry.intent)
    if not added:
        return VariantFill(
            foundation, (), tuple(item for item in menu if not item.available), False
        )
    filled = foundation.model_copy(
        update={"robustness_intents": [*existing, *added]}
    )
    return VariantFill(
        filled,
        tuple(item.spec_id for item in added),
        tuple(item for item in menu if not item.available),
        True,
    )


__all__ = [
    "COMPLETE_CASE_SPEC_ID",
    "DEFAULT_IPW_MIN_COMPLETE_ROWS",
    "DEFAULT_IPW_MIN_INCOMPLETE_ROWS",
    "DEFAULT_IPW_SEED",
    "DEFAULT_IPW_TRUNCATE_QUANTILES",
    "EARLY_STAY_SPEC_ID",
    "HostSpecFill",
    "IPW_COMPLETE_CASE_SPEC_ID",
    "IPW_MISSING_STRATEGY",
    "MAX_HOST_VARIANTS",
    "VariantFill",
    "VariantMenuEntry",
    "build_variant_menu",
    "fill_independent_variants",
    "intent_is_independent",
    "model_variables_with_missing_values",
    "select_host_robustness_specs",
]
