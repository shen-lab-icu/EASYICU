"""Host-owned candidate-confounder menu for association study designs.

Owner
-----
Builds a reproducible, case-neutral candidate-confounder menu over the concept
dictionary metadata and materialized ``ResearchContext`` for association
studies without an explicit user/study adjustment roster.

Rules (zero hardcoded benchmark variable names):
- Only variables materialized in ``context.variables`` (and ``variable_roster``
  when provided) may enter the menu; columns are never invented.
- Candidates must be measured at or before exposure time zero (no post-exposure
  variables, no mediators/interventions, no exposure or outcome components, no
  predicted outcome probabilities, no stated subgroup modifiers, no constant or
  unusable-missingness columns).
- Three standard baseline confounder categories are evaluated from dictionary
  and typed descriptor metadata: ``demographic``, ``baseline_severity``, and
  ``comorbidity``.
- An over-adjustment bound (``DEFAULT_MAX_MENU_COVARIATES = 6``) caps default
  menu size with balanced category representation; unavailable clinical
  categories (``baseline_severity``, ``comorbidity``) are surfaced for
  automatic non-blocking Class-B Limitations sentences.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal, Mapping, Optional, Sequence

from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES

from ..research_context.materialization_window import (
    column_materialized_window,
    column_window_from_label,
)
from ..schema import VariableRole
from .benchmark_comparator import COMPARATOR_READINGS, HIGHER_IS_WORSE

ASSOCIATION_CONFOUNDER_MENU_RULE = "association_confounder_menu/1"
#: Default upper bound on host-offered menu confounders to guard against over-adjustment.
DEFAULT_MAX_MENU_COVARIATES = 6
#: Maximum candidates from a single category when filling remaining menu slots.
DEFAULT_MAX_PER_CATEGORY = 3
#: Missingness share at or above which a candidate confounder is disqualified as unusable.
CONFOUNDER_UNUSABLE_MISSING_SHARE = 0.50

ConfounderCategory = Literal["demographic", "baseline_severity", "comorbidity"]
REQUIRED_CLINICAL_CONFOUNDER_CATEGORIES: tuple[ConfounderCategory, ...] = (
    "baseline_severity",
    "comorbidity",
)

ConfounderExclusionReason = Literal[
    "collinear_with_included_confounder",
    "clinical_mediator_or_post_exposure_risk",
    "excessive_missingness_or_measurement_bias",
    "irrelevant_to_exposure_outcome_pathway",
    "redundant_severity_or_comorbidity_measure",
]
CONFOUNDER_EXCLUSION_REASONS: tuple[ConfounderExclusionReason, ...] = (
    "collinear_with_included_confounder",
    "clinical_mediator_or_post_exposure_risk",
    "excessive_missingness_or_measurement_bias",
    "irrelevant_to_exposure_outcome_pathway",
    "redundant_severity_or_comorbidity_measure",
)

CONFOUNDER_MENU_EXCLUSIONS_PREFIX = "Confounder menu typed exclusions:"

_COMPANION_SUFFIXES = (
    "_n",
    "_measured",
    "_first_time",
    "_last_time",
    "_onset_time",
    "_time_h",
    "_source",
    "_specimen_status",
)
_STATIC_TEMPORAL_RESOLUTIONS = frozenset(
    {"pre_admission", "preadmission", "admission", "baseline"}
)
_INELIGIBLE_ROLES = frozenset({"id", "time", "index", "meta", "outcome"})
_EXCLUSION_TOKEN_RE = re.compile(r"([a-zA-Z0-9_.-]+)=([a-z0-9_]+)")


@dataclass(frozen=True)
class ConfounderMenuCandidate:
    """One host-qualified candidate confounder offered to the Planner."""

    name: str
    concept: str
    category: ConfounderCategory
    temporal_role: Literal["baseline_static", "at_or_before_time_zero"]
    timing_basis: str
    missing_share: Optional[float]
    default_rationale: str


@dataclass(frozen=True)
class ConfounderMenuDisqualification:
    """One materialized variable considered and disqualified by host rules."""

    name: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class AssociationConfounderMenu:
    """Reproducible host-owned candidate-confounder menu for one association study."""

    rule: str
    time_zero_hours: float
    max_covariates: int
    candidates: tuple[ConfounderMenuCandidate, ...]
    unavailable_categories: tuple[ConfounderCategory, ...]
    disqualified: tuple[ConfounderMenuDisqualification, ...]
    overflow_candidates: tuple[ConfounderMenuCandidate, ...] = ()

    @property
    def candidate_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.candidates)

    @property
    def has_clinical_confounders(self) -> bool:
        return any(item.category != "demographic" for item in self.candidates)


def load_confounder_dictionary() -> Mapping[str, Any]:
    """Load the sealed EasyICU concept dictionary (read-only)."""

    from easyicu.resources import load_dictionary

    return load_dictionary(include_sofa2=True)


def format_menu_exclusions_clause(
    exclusions: Sequence[Any],
) -> str:
    """Format validated typed Planner menu exclusions for plan rationale."""

    tokens: list[str] = []
    for item in exclusions:
        name = str(getattr(item, "name", None) or (item.get("name") if isinstance(item, Mapping) else "") or "").strip()
        code = str(
            getattr(item, "exclusion_reason_code", None)
            or (item.get("exclusion_reason_code") if isinstance(item, Mapping) else "")
            or ""
        ).strip()
        if name and code in CONFOUNDER_EXCLUSION_REASONS:
            tokens.append(f"{name}={code}")
    if not tokens:
        return ""
    return f"{CONFOUNDER_MENU_EXCLUSIONS_PREFIX} " + ", ".join(tokens) + "."


def parse_recorded_menu_exclusions(rationale: Optional[str]) -> dict[str, str]:
    """Parse validated host-recorded menu exclusions from a compiled plan rationale."""

    text = str(rationale or "")
    index = text.find(CONFOUNDER_MENU_EXCLUSIONS_PREFIX)
    if index < 0:
        return {}
    tail = text[index + len(CONFOUNDER_MENU_EXCLUSIONS_PREFIX) :].strip()
    segment = tail.split(".", 1)[0]
    parsed: dict[str, str] = {}
    for name, code in _EXCLUSION_TOKEN_RE.findall(segment):
        if code in CONFOUNDER_EXCLUSION_REASONS:
            parsed[name] = code
    return parsed


def _variable_role(variable: Any) -> str:
    role = getattr(variable, "role", None)
    return str(getattr(role, "value", role) or "").strip().casefold()


def _variable_concept(variable: Any) -> str:
    source = str(getattr(variable, "source_concept", None) or "").strip()
    return source or str(getattr(variable, "name", "") or "").strip()


def _is_companion_column(variable: Any) -> bool:
    name = str(getattr(variable, "name", "") or "").strip().casefold()
    if getattr(variable, "observation_semantics", None) is not None:
        return True
    if any(name.endswith(suffix) for suffix in _COMPANION_SUFFIXES):
        return True
    unit_norm = str(getattr(variable, "unit_normalization", "") or "").strip().casefold()
    if unit_norm and any(token in unit_norm for token in ("companion", "exposure_group")):
        return True
    return False


def _is_predicted_probability(definition: Any) -> bool:
    if definition is None:
        return False
    units = [str(unit).strip().casefold() for unit in (getattr(definition, "units", None) or ())]
    minimum = getattr(definition, "minimum", None)
    maximum = getattr(definition, "maximum", None)
    return units == ["fraction"] and minimum == 0.0 and maximum == 1.0


def _dictionary_dependency_closure(
    seed_concepts: Sequence[str],
    dictionary: Mapping[str, Any],
) -> set[str]:
    closure: set[str] = set()
    stack = [str(item or "").strip() for item in seed_concepts if str(item or "").strip()]
    while stack:
        current = stack.pop()
        if current in closure:
            continue
        closure.add(current)
        entry = dictionary.get(current)
        if entry is None:
            continue
        for dep in getattr(entry, "depends_on", None) or ():
            dep_name = str(dep or "").strip()
            if dep_name and dep_name not in closure:
                stack.append(dep_name)
        for sub in getattr(entry, "sub_concepts", None) or ():
            sub_name = str(sub or "").strip()
            if sub_name and sub_name not in closure:
                stack.append(sub_name)
    return closure


def _variable_lineage_concepts(variable: Any) -> set[str]:
    names: set[str] = set()
    for raw in (
        getattr(variable, "name", None),
        getattr(variable, "source_concept", None),
        *(getattr(variable, "derived_from_concepts", None) or ()),
    ):
        text = str(raw or "").strip()
        if text:
            names.add(text)
    return names


def _classify_category(
    variable: Any,
    *,
    concept: str,
    definition: Any,
) -> Optional[ConfounderCategory]:
    role = _variable_role(variable)
    category = str(getattr(definition, "category", None) or "").strip().casefold() if definition is not None else ""
    family = str(getattr(definition, "family", None) or "").strip().casefold() if definition is not None else ""
    target = str(getattr(definition, "target", None) or "").strip().casefold() if definition is not None else ""
    opt_in = bool(getattr(definition, "requires_explicit_opt_in", False)) if definition is not None else False

    # 1. Standard demographics declared by the dictionary at admission/stay level.
    if (
        role == "demographic"
        and definition is not None
        and category == "demographics"
        and target == "id_tbl"
        and not opt_in
    ):
        return "demographic"

    # 2. Pre-admission comorbidity indices (source loader registry or dictionary metadata).
    if COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(concept) == "comorbidity_loader":
        return "comorbidity"
    if definition is not None and (
        category in {"comorbidity", "comorbidities"}
        or family in {"comorbidity", "comorbidities"}
    ):
        return "comorbidity"
    clinical_def = getattr(variable, "clinical_definition", None)
    if clinical_def is not None and "comorbid" in str(getattr(clinical_def, "contract_id", "") or "").casefold():
        return "comorbidity"

    # 3. Pre-exposure baseline / admission severity scores.
    if definition is not None and category == "severity" and not opt_in:
        return "baseline_severity"
    if role == "composite_score":
        return "baseline_severity"
    if (
        definition is not None
        and role in {"ordinal_score", "other"}
        and category != "demographics"
        and COMPARATOR_READINGS.get(concept, {}).get("risk_direction") == HIGHER_IS_WORSE
    ):
        return "baseline_severity"

    return None


def _qualify_timing(
    context: Any,
    variable: Any,
    *,
    concept: str,
    category: ConfounderCategory,
    definition: Any,
    landmark_hours: Optional[float],
    time_zero_hours: float,
    outer_window_end: Optional[float],
) -> tuple[Optional[Literal["baseline_static", "at_or_before_time_zero"]], str, Optional[str]]:
    """Return ``(temporal_role, timing_basis, disqualification_reason)``."""

    own_window = str(getattr(variable, "analysis_window", None) or "").strip()
    if own_window:
        parsed = column_window_from_label(own_window)
        if (
            parsed is None
            or parsed.anchor != "icu_admission"
            or parsed.end_hours is None
            or parsed.end_hours > time_zero_hours
        ):
            return (
                None,
                "",
                "post_exposure_or_after_time_zero",
            )
        return ("at_or_before_time_zero", f"column_window:{own_window}", None)

    native = column_materialized_window(context, variable.name)
    if native is not None and native.source == "concept":
        parsed = column_window_from_label(native.label)
        if (
            parsed is None
            or parsed.anchor != "icu_admission"
            or parsed.end_hours is None
            or parsed.end_hours > time_zero_hours
        ):
            return (None, "", "post_exposure_or_after_time_zero")
        return ("at_or_before_time_zero", f"concept_window:{native.label}", None)

    reading_window = COMPARATOR_READINGS.get(concept, {}).get("analysis_window")
    if reading_window:
        parsed = column_window_from_label(reading_window)
        if (
            parsed is None
            or parsed.anchor != "icu_admission"
            or parsed.end_hours is None
            or parsed.end_hours > time_zero_hours
        ):
            return (None, "", "post_exposure_or_after_time_zero")
        return ("at_or_before_time_zero", f"dictionary_window:{reading_window}", None)

    temporal_res = str(getattr(variable, "temporal_resolution", None) or "").strip().casefold()
    target = str(getattr(definition, "target", None) or "").strip().casefold() if definition is not None else ""
    lookback = getattr(definition, "pre_admission_lookback_hours", None) if definition is not None else None

    if category == "demographic":
        return ("baseline_static", "dictionary_demographic_at_admission", None)

    if category == "comorbidity":
        if (
            COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(concept) == "comorbidity_loader"
            or target == "id_tbl"
            or lookback is not None
            or temporal_res in _STATIC_TEMPORAL_RESOLUTIONS
        ):
            return ("baseline_static", "pre_admission_comorbidity_baseline", None)
        return (None, "", "timing_unproven")

    # baseline_severity without an explicit/native window:
    if landmark_hours is not None:
        if outer_window_end is not None and outer_window_end <= landmark_hours:
            return (
                "at_or_before_time_zero",
                f"outer_window_at_or_before_landmark:{outer_window_end:g}h",
                None,
            )
        if (
            definition is not None
            and str(getattr(definition, "category", "") or "").strip().casefold() == "severity"
            and target == "id_tbl"
            and temporal_res in _STATIC_TEMPORAL_RESOLUTIONS
        ):
            return ("baseline_static", "admission_severity_baseline", None)
        return (None, "", "timing_unproven")

    # Baseline association (time_zero = 0.0h) without an explicit/native window:
    if outer_window_end is not None and outer_window_end > time_zero_hours and temporal_res not in _STATIC_TEMPORAL_RESOLUTIONS:
        return (None, "", "post_exposure_or_after_time_zero")
    if (
        definition is not None
        and str(getattr(definition, "category", "") or "").strip().casefold() == "severity"
        and target == "id_tbl"
        and (temporal_res in _STATIC_TEMPORAL_RESOLUTIONS or not temporal_res)
    ):
        return ("baseline_static", "admission_severity_baseline", None)
    return (None, "", "timing_unproven")


def _missing_share(variable: Any) -> Optional[float]:
    profile = getattr(variable, "missingness", None)
    if profile is None:
        return None
    n_total = getattr(profile, "n_total", 0) or 0
    if int(n_total) <= 0:
        return None
    frac = getattr(profile, "fraction_missing", None)
    if frac is None:
        return None
    return round(float(frac), 4)


def _default_rationale(
    *,
    category: ConfounderCategory,
    temporal_role: str,
    timing_basis: str,
    rule: str,
) -> str:
    category_label = {
        "demographic": "standard baseline demographic confounder",
        "baseline_severity": "pre-exposure baseline illness severity confounder",
        "comorbidity": "pre-exposure baseline comorbidity confounder",
    }[category]
    return (
        f"{rule}: {category_label} ({temporal_role}; {timing_basis}) from the "
        "host dictionary menu. No adjustment was stated. Excludes exposure/outcome "
        "components, post-exposure variables, and modifiers."
    )


def build_association_confounder_menu(
    context: Any,
    *,
    variable_roster: Sequence[str] | None = None,
    dictionary: Mapping[str, Any] | None = None,
    max_covariates: int = DEFAULT_MAX_MENU_COVARIATES,
) -> AssociationConfounderMenu:
    """Build the host-owned candidate-confounder menu for an association study."""

    from . import adjustment_authority as _adjustment_authority
    from .adjustment_authority import (
        exposure_adjustment_columns,
        host_outer_feature_window_end_hours,
        primary_landmark_hours,
        stated_subgroup_columns,
    )
    from .question_requirements import concept_relatives

    concept_dict = dictionary if dictionary is not None else load_confounder_dictionary()
    landmark = primary_landmark_hours(context)
    time_zero = float(landmark) if landmark is not None else 0.0
    outer_end = host_outer_feature_window_end_hours(context)
    database = str(getattr(getattr(context, "cohort", None), "database", "") or "")
    provenance = getattr(getattr(context, "cohort", None), "provenance", None) or {}
    unobserved_concepts = {
        str(value).strip()
        for value in (provenance.get("concepts_without_values") or ())
        if str(value).strip()
    }

    relatives = concept_relatives(context)
    primary_exposure = str(getattr(context, "primary_exposure", "") or "").strip()
    target_outcome = str(getattr(context, "target_outcome", "") or "").strip()
    outcome_columns = tuple(
        dict.fromkeys(
            name
            for name in (
                target_outcome,
                *(getattr(getattr(context, "cohort", None), "outcome_columns", ()) or ()),
            )
            if str(name or "").strip()
        )
    )

    exposure_seeds: set[str] = set(exposure_adjustment_columns(context))
    if primary_exposure:
        exposure_seeds.add(primary_exposure)
        exposure_seeds.update(relatives(primary_exposure))
        exp_var = context.variable(primary_exposure)
        if exp_var is not None:
            exposure_seeds.update(_variable_lineage_concepts(exp_var))
    exposure_closure = _dictionary_dependency_closure(sorted(exposure_seeds), concept_dict)

    outcome_seeds: set[str] = set()
    for out_name in outcome_columns:
        outcome_seeds.add(out_name)
        outcome_seeds.update(relatives(out_name))
        out_var = context.variable(out_name)
        if out_var is not None:
            outcome_seeds.update(_variable_lineage_concepts(out_var))
    outcome_closure = _dictionary_dependency_closure(sorted(outcome_seeds), concept_dict)

    subgroup_cols = set(stated_subgroup_columns(context))
    allowed_roster = (
        {str(name).strip() for name in variable_roster if str(name).strip()}
        if variable_roster is not None
        else None
    )

    disqualified: list[ConfounderMenuDisqualification] = []
    raw_qualified: list[tuple[ConfounderMenuCandidate, bool]] = []

    for variable in getattr(context, "variables", ()) or ():
        name = str(getattr(variable, "name", "") or "").strip()
        if not name:
            continue
        if allowed_roster is not None and name not in allowed_roster:
            continue
        role = _variable_role(variable)
        concept = _variable_concept(variable)
        definition = concept_dict.get(concept)
        lineage = _variable_lineage_concepts(variable)

        if role in _INELIGIBLE_ROLES:
            if name in outcome_closure or (lineage & outcome_closure):
                disqualified.append(
                    ConfounderMenuDisqualification(
                        name=name,
                        reason_code="outcome_or_outcome_component",
                        detail="Outcome or outcome-lineage variable.",
                    )
                )
            continue
        if name in exposure_closure or (lineage & exposure_closure):
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="exposure_or_exposure_component",
                    detail="Primary exposure or exposure-defining component.",
                )
            )
            continue
        if name in outcome_closure or (lineage & outcome_closure):
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="outcome_or_outcome_component",
                    detail="Outcome or variable defining the outcome.",
                )
            )
            continue
        if name in subgroup_cols:
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="stated_subgroup_modifier",
                    detail="Declared effect modifier / subgroup stratifier.",
                )
            )
            continue
        if role == "intervention":
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="mediator_or_intervention",
                    detail="Clinical intervention / potential mediator on exposure-outcome path.",
                )
            )
            continue
        if _is_companion_column(variable) or (
            role == "demographic" and bool(getattr(variable, "derived_from_concepts", None))
        ):
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="derived_or_companion_column",
                    detail="Derived grouping or measurement-process companion column.",
                )
            )
            continue
        if _adjustment_authority.variable_source_unavailability(variable, database):
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="source_unavailable",
                    detail="Structurally unavailable in the bound database.",
                )
            )
            continue
        if _is_predicted_probability(definition):
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="predicted_outcome_probability",
                    detail="Predicted outcome probability rather than a baseline confounder.",
                )
            )
            continue

        category = _classify_category(variable, concept=concept, definition=definition)
        if category is None:
            continue

        observed_domain = getattr(variable, "observed_domain", None)
        if isinstance(observed_domain, Mapping) and observed_domain.get("is_constant") is True:
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="constant_variable",
                    detail="Observed domain is constant in the bound export.",
                )
            )
            continue
        share = _missing_share(variable)
        if name in unobserved_concepts or concept in unobserved_concepts or (
            share is not None and share >= CONFOUNDER_UNUSABLE_MISSING_SHARE
        ):
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code="unusable_missingness",
                    detail=(
                        f"Missingness share {share:.2f} meets or exceeds "
                        f"{CONFOUNDER_UNUSABLE_MISSING_SHARE:.2f} usability threshold."
                        if share is not None
                        else "Variable has no observed values in the bound export."
                    ),
                )
            )
            continue

        temporal_role, timing_basis, timing_disq = _qualify_timing(
            context,
            variable,
            concept=concept,
            category=category,
            definition=definition,
            landmark_hours=landmark,
            time_zero_hours=time_zero,
            outer_window_end=outer_end,
        )
        if timing_disq is not None or temporal_role is None:
            disqualified.append(
                ConfounderMenuDisqualification(
                    name=name,
                    reason_code=timing_disq or "timing_unproven",
                    detail="Measurement window extends past time zero or lacks typed pre-exposure proof.",
                )
            )
            continue

        is_dedicated_severity = (
            category == "baseline_severity"
            and definition is not None
            and str(getattr(definition, "category", "") or "").strip().casefold() == "severity"
        )
        raw_qualified.append(
            (
                ConfounderMenuCandidate(
                    name=name,
                    concept=concept,
                    category=category,
                    temporal_role=temporal_role,
                    timing_basis=timing_basis,
                    missing_share=share,
                    default_rationale="",
                ),
                is_dedicated_severity,
            )
        )

    # Deduplicate per concept family: prefer exact bare concept name; refuse ambiguous aliases.
    by_concept: dict[str, list[tuple[ConfounderMenuCandidate, bool]]] = {}
    for entry in raw_qualified:
        by_concept.setdefault(entry[0].concept, []).append(entry)

    deduped: dict[ConfounderCategory, list[tuple[tuple[Any, ...], ConfounderMenuCandidate]]] = {
        "demographic": [],
        "baseline_severity": [],
        "comorbidity": [],
    }
    for concept, items in by_concept.items():
        if len(items) == 1:
            chosen_candidate, dedicated = items[0]
        else:
            exact_matches = [item for item in items if item[0].name == concept]
            if len(exact_matches) == 1:
                chosen_candidate, dedicated = exact_matches[0]
            else:
                for cand, _ in items:
                    disqualified.append(
                        ConfounderMenuDisqualification(
                            name=cand.name,
                            reason_code="ambiguous_concept_alias",
                            detail=f"Multiple materialized columns map to concept {concept!r} with no bare native column.",
                        )
                    )
                continue
        if chosen_candidate.category == "demographic":
            sort_key: tuple[Any, ...] = (
                0 if concept == "age" else 1 if concept == "sex" else 2,
                concept,
                chosen_candidate.name,
            )
        elif chosen_candidate.category == "baseline_severity":
            sort_key = (0 if dedicated else 1, concept, chosen_candidate.name)
        else:
            sort_key = (concept, chosen_candidate.name)
        deduped[chosen_candidate.category].append((sort_key, chosen_candidate))

    ordered_by_cat: dict[ConfounderCategory, list[ConfounderMenuCandidate]] = {
        cat: [item for _, item in sorted(entries, key=lambda pair: pair[0])]
        for cat, entries in deduped.items()
    }

    # Balanced selection within max_covariates to guard against over-adjustment
    # while ensuring baseline severity and comorbidity are never crowded out.
    bound = max(0, int(max_covariates))
    selected_by_cat: dict[ConfounderCategory, list[ConfounderMenuCandidate]] = {
        "demographic": [],
        "baseline_severity": [],
        "comorbidity": [],
    }
    remaining = bound
    # Pass 1: up to 2 per category in priority order (demographic -> baseline_severity -> comorbidity).
    for cat in ("demographic", "baseline_severity", "comorbidity"):
        take = min(2, remaining, len(ordered_by_cat[cat]))
        if take > 0:
            selected_by_cat[cat].extend(ordered_by_cat[cat][:take])
            remaining -= take
    # Pass 2: fill any remaining budget across categories up to DEFAULT_MAX_PER_CATEGORY per category.
    if remaining > 0:
        for cat in ("baseline_severity", "comorbidity", "demographic"):
            already = len(selected_by_cat[cat])
            pool = ordered_by_cat[cat][already:]
            cap_left = max(0, DEFAULT_MAX_PER_CATEGORY - already)
            take = min(remaining, cap_left, len(pool))
            if take > 0:
                selected_by_cat[cat].extend(pool[:take])
                remaining -= take

    chosen_raw = [
        *selected_by_cat["demographic"],
        *selected_by_cat["baseline_severity"],
        *selected_by_cat["comorbidity"],
    ]
    chosen_names = {item.name for item in chosen_raw}
    overflow = tuple(
        item
        for cat in ("demographic", "baseline_severity", "comorbidity")
        for item in ordered_by_cat[cat]
        if item.name not in chosen_names
    )
    for item in overflow:
        disqualified.append(
            ConfounderMenuDisqualification(
                name=item.name,
                reason_code="overadjustment_bound_exceeded",
                detail=f"Excluded by default over-adjustment bound (max {bound} menu covariates).",
            )
        )

    has_clinical = any(item.category != "demographic" for item in chosen_raw)
    from .adjustment_authority import FAMILY_MINIMAL_ADJUSTMENT_RULE

    effective_rule = (
        ASSOCIATION_CONFOUNDER_MENU_RULE
        if has_clinical
        else FAMILY_MINIMAL_ADJUSTMENT_RULE
    )
    final_candidates = tuple(
        ConfounderMenuCandidate(
            name=item.name,
            concept=item.concept,
            category=item.category,
            temporal_role=item.temporal_role,
            timing_basis=item.timing_basis,
            missing_share=item.missing_share,
            default_rationale=_default_rationale(
                category=item.category,
                temporal_role=item.temporal_role,
                timing_basis=item.timing_basis,
                rule=effective_rule,
            ),
        )
        for item in chosen_raw
    )
    present_categories = {item.category for item in final_candidates}
    unavailable_categories = tuple(
        cat
        for cat in REQUIRED_CLINICAL_CONFOUNDER_CATEGORIES
        if cat not in present_categories
    )

    return AssociationConfounderMenu(
        rule=effective_rule,
        time_zero_hours=time_zero,
        max_covariates=bound,
        candidates=final_candidates,
        unavailable_categories=unavailable_categories,
        disqualified=tuple(disqualified),
        overflow_candidates=overflow,
    )


def classify_planned_covariate_categories(
    context: Any,
    covariates: Sequence[str],
    *,
    dictionary: Mapping[str, Any] | None = None,
) -> dict[str, ConfounderCategory]:
    """Classify each planned covariate column into a standard menu category when applicable."""

    concept_dict = dictionary if dictionary is not None else load_confounder_dictionary()
    result: dict[str, ConfounderCategory] = {}
    for name in covariates:
        variable = context.variable(name)
        if variable is None:
            continue
        concept = _variable_concept(variable)
        category = _classify_category(
            variable,
            concept=concept,
            definition=concept_dict.get(concept),
        )
        if category is not None:
            result[name] = category
    return result


__all__ = [
    "ASSOCIATION_CONFOUNDER_MENU_RULE",
    "CONFOUNDER_EXCLUSION_REASONS",
    "CONFOUNDER_MENU_EXCLUSIONS_PREFIX",
    "CONFOUNDER_UNUSABLE_MISSING_SHARE",
    "AssociationConfounderMenu",
    "ConfounderCategory",
    "ConfounderExclusionReason",
    "ConfounderMenuCandidate",
    "ConfounderMenuDisqualification",
    "DEFAULT_MAX_MENU_COVARIATES",
    "DEFAULT_MAX_PER_CATEGORY",
    "REQUIRED_CLINICAL_CONFOUNDER_CATEGORIES",
    "build_association_confounder_menu",
    "classify_planned_covariate_categories",
    "format_menu_exclusions_clause",
    "load_confounder_dictionary",
    "parse_recorded_menu_exclusions",
]
