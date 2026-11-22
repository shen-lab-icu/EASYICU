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

#: The most variants the host will add to a plan (supervisor ruling S1870).
MAX_HOST_VARIANTS = 4
#: Stays shorter than this many hours leave the early-stay variant.
EARLY_STAY_HOURS = 24.0
EARLY_STAY_SPEC_ID = "host_exclude_stays_under_24h"
COMPLETE_CASE_SPEC_ID = "host_complete_case"

VariantKind = Literal["early_stay_exclusion", "complete_case"]


@dataclass(frozen=True)
class VariantMenuEntry:
    kind: VariantKind
    spec_id: str
    label_en: str
    label_zh: str
    #: A ready intent when the variant is available, else ``None``.
    intent: Optional[ProgressiveRobustnessIntent] = None
    #: What is missing, in the reader's words, when it is not available.
    unavailable_en: str = ""
    unavailable_zh: str = ""

    @property
    def available(self) -> bool:
        return self.intent is not None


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


def _complete_case_entry(
    context: ResearchContext, model_variables: Sequence[str]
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
    return VariantMenuEntry(
        "complete_case", COMPLETE_CASE_SPEC_ID, label_en, label_zh,
        intent=ProgressiveRobustnessIntent(
            spec_id=COMPLETE_CASE_SPEC_ID,
            axis="missing",
            description="Refit the declared model on complete observations.",
            missing_strategy="complete_case",
            complete_case_variables=list(model_variables),
        ),
    )


def build_variant_menu(
    context: ResearchContext, *, model_variables: Sequence[str]
) -> list[VariantMenuEntry]:
    """The host's variants in its fixed fill order (never by result)."""

    return [_early_stay_entry(context), _complete_case_entry(context, model_variables)]


def intent_is_independent(
    intent: ProgressiveRobustnessIntent,
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
) -> bool:
    """Whether an intent can differ from the primary analysis.

    A restricted cohort always can.  A complete-case refit can only when some
    variable it holds complete actually has missing values.
    """

    if intent.cohort_exclusion:
        return True
    if intent.missing_strategy == "complete_case":
        names = list(intent.complete_case_variables) or list(model_variables)
        return bool(model_variables_with_missing_values(context, names))
    return False


@dataclass(frozen=True)
class VariantFill:
    foundation: ProgressivePlanFoundation
    added: tuple[str, ...]
    #: Reasons for the entries that could not be offered; names what is missing.
    unavailable: tuple[VariantMenuEntry, ...]
    has_independent_variant: bool


def fill_independent_variants(
    foundation: ProgressivePlanFoundation,
    context: ResearchContext,
    *,
    model_variables: Sequence[str],
    limit: int = MAX_HOST_VARIANTS,
) -> VariantFill:
    """Make sure the foundation locks at least one independent variant.

    Planner intents are kept as written.  When none of them can differ from the
    primary, the host adds menu entries in fixed order up to ``limit`` in total.
    Idempotent: entries already present by id are not added again.
    """

    existing = list(foundation.robustness_intents)
    independent = any(
        intent_is_independent(item, context, model_variables=model_variables)
        for item in existing
    )
    menu = build_variant_menu(context, model_variables=model_variables)
    if independent:
        return VariantFill(foundation, (), (), True)
    present = {item.spec_id for item in existing}
    added: list[ProgressiveRobustnessIntent] = []
    for entry in menu:
        if len(existing) + len(added) >= limit:
            break
        if entry.available and entry.spec_id not in present:
            added.append(entry.intent)  # type: ignore[arg-type]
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
    "EARLY_STAY_SPEC_ID",
    "MAX_HOST_VARIANTS",
    "VariantFill",
    "VariantMenuEntry",
    "build_variant_menu",
    "fill_independent_variants",
    "intent_is_independent",
    "model_variables_with_missing_values",
]
