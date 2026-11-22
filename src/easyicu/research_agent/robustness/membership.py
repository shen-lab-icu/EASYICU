"""Deterministic replay of plan-locked cohort membership predicates.

This is a leaf statistical kernel: it recomputes membership counts for the
locked robustness cohort variants from the pre-filter universe, without
choosing an estimand, exposure, outcome, or cohort. It lives in
``robustness/`` (not ``execution/``) because both the read-only contract gate
and the auxiliary robustness runner consume it — a gate must never depend on
the execution layer.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from ..cohort.schema import CohortDefinition, build_cohort
from .estimators import _data_with_predicate_aliases
from .panel import PRIMARY_SPEC_ID, RobustnessSpec

__all__ = [
    "pure_restriction_cohort_override",
    "replay_locked_memberships",
]


def _predicate_key(predicate: Any) -> str:
    return json.dumps(
        predicate.to_dict(),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def pure_restriction_cohort_override(
    spec_cohort: Optional[CohortDefinition],
    primary_cohort: Optional[CohortDefinition],
) -> Optional[CohortDefinition]:
    """Return incremental restriction predicates if ``spec_cohort`` only tightens ``primary_cohort``.

    Returns ``None`` whenever ``primary_cohort`` is unknown or ``spec_cohort``
    relaxes/removes any primary inclusion or exclusion predicate (in which case
    membership must be recomputed from the pre-filter universe).
    """

    if spec_cohort is None or primary_cohort is None:
        return None
    primary_inclusions = list(getattr(primary_cohort, "inclusion", None) or [])
    primary_exclusions = list(getattr(primary_cohort, "exclusion", None) or [])
    spec_inclusions = list(getattr(spec_cohort, "inclusion", None) or [])
    spec_exclusions = list(getattr(spec_cohort, "exclusion", None) or [])

    primary_inc_keys = {_predicate_key(item) for item in primary_inclusions}
    primary_exc_keys = {_predicate_key(item) for item in primary_exclusions}
    spec_inc_keys = {_predicate_key(item) for item in spec_inclusions}
    spec_exc_keys = {_predicate_key(item) for item in spec_exclusions}

    if not primary_inc_keys.issubset(spec_inc_keys):
        return None
    if not primary_exc_keys.issubset(spec_exc_keys):
        return None

    extra_inclusions = [
        item for item in spec_inclusions if _predicate_key(item) not in primary_inc_keys
    ]
    extra_exclusions = [
        item for item in spec_exclusions if _predicate_key(item) not in primary_exc_keys
    ]
    if not extra_inclusions and not extra_exclusions:
        return None
    return CohortDefinition(
        name=spec_cohort.name,
        inclusion=extra_inclusions,
        exclusion=extra_exclusions,
        derived_from_named=spec_cohort.derived_from_named,
        locked_at=spec_cohort.locked_at,
    )


def _apply_pure_restriction(
    *,
    restriction: CohortDefinition,
    cohort: Any,
    universe: Any,
    exposure: str,
    context: Any,
) -> Any:
    """Apply an incremental pure restriction onto the bound primary cohort.

    Preserves step-level eligibility filters (e.g., landmark survival or
    development sampling) already applied to ``cohort``. Falls back to filtering
    ``universe`` intersected with ``cohort``'s stay IDs only if ``cohort`` does
    not carry a predicate column present in ``universe``.
    """

    try:
        data_for_filter = _data_with_predicate_aliases(
            data=cohort,
            cohort_definition=restriction,
            exposure=exposure,
            context=context,
        )
        return build_cohort(restriction, data=data_for_filter)
    except Exception:
        id_col = _identifier_column(cohort)
        if (
            universe is not None
            and id_col is not None
            and _identifier_column(universe) == id_col
        ):
            primary_ids = set(cohort[id_col].dropna())
            scoped_universe = universe[universe[id_col].isin(primary_ids)]
            data_for_filter = _data_with_predicate_aliases(
                data=scoped_universe,
                cohort_definition=restriction,
                exposure=exposure,
                context=context,
            )
            return build_cohort(restriction, data=data_for_filter)
        raise


def _identifier_column(data: Any) -> Optional[str]:
    columns = set(str(column) for column in getattr(data, "columns", []))
    return next(
        (
            column
            for column in ("stay_id", "icustay_id", "icu_stay_id")
            if column in columns
        ),
        None,
    )


def _membership_audit(
    *,
    specs: Sequence[RobustnessSpec],
    cohort: Any,
    universe: Any,
    context: Any = None,
    exposure: str = "",
    primary_cohort: Optional[CohortDefinition] = None,
) -> List[Dict[str, Any]]:
    if cohort is None:
        return []
    primary_n = int(len(cohort))
    universe_n = int(len(universe)) if universe is not None else primary_n
    rows: List[Dict[str, Any]] = [
        {
            "spec_id": PRIMARY_SPEC_ID,
            "axis": "primary",
            "membership_source": "analysis_cohort",
            "universe_n": universe_n,
            "primary_membership_n": primary_n,
            "variant_membership_n": primary_n,
            "overlap_n": primary_n,
            "inflow_n": 0,
            "outflow_n": 0,
            "membership_delta_n": 0,
            "membership_executable": True,
            "notes": "Primary membership from COHORT_PARQUET.",
        }
    ]
    id_col = _identifier_column(cohort)
    primary_ids = set(cohort[id_col].dropna()) if id_col else None
    for spec in specs:
        if spec.axis != "cohort":
            rows.append(
                {
                    "spec_id": spec.spec_id,
                    "axis": spec.axis,
                    "membership_source": "analysis_cohort",
                    "universe_n": universe_n,
                    "primary_membership_n": primary_n,
                    "variant_membership_n": primary_n,
                    "overlap_n": primary_n,
                    "inflow_n": 0,
                    "outflow_n": 0,
                    "membership_delta_n": 0,
                    "membership_executable": True,
                    "notes": "This axis retains the primary cohort membership.",
                }
            )
            continue
        if universe is None:
            rows.append(
                {
                    "spec_id": spec.spec_id,
                    "axis": spec.axis,
                    "membership_source": "unavailable",
                    "universe_n": None,
                    "primary_membership_n": primary_n,
                    "variant_membership_n": None,
                    "overlap_n": None,
                    "inflow_n": None,
                    "outflow_n": None,
                    "membership_delta_n": None,
                    "membership_executable": False,
                    "notes": (
                        "Cohort membership variant was not executed because the "
                        "pre-filter universe was unavailable."
                    ),
                }
            )
            continue
        try:
            if spec.cohort_override is None:
                raise ValueError("cohort_override is missing")
            restriction = pure_restriction_cohort_override(
                spec.cohort_override, primary_cohort
            )
            if restriction is not None:
                variant = _apply_pure_restriction(
                    restriction=restriction,
                    cohort=cohort,
                    universe=universe,
                    exposure=exposure,
                    context=context,
                )
            else:
                data_for_filter = _data_with_predicate_aliases(
                    data=universe,
                    cohort_definition=spec.cohort_override,
                    exposure=exposure,
                    context=context,
                )
                variant = build_cohort(spec.cohort_override, data=data_for_filter)
            variant_n = int(len(variant))
            variant_id_col = _identifier_column(variant)
            if primary_ids is not None and variant_id_col == id_col:
                variant_ids = set(variant[id_col].dropna())
                inflow_n = len(variant_ids - primary_ids)
                outflow_n = len(primary_ids - variant_ids)
                overlap_n = primary_n - outflow_n
            else:
                inflow_n = None
                outflow_n = None
                overlap_n = None
            rows.append(
                {
                    "spec_id": spec.spec_id,
                    "axis": spec.axis,
                    "membership_source": "universe",
                    "universe_n": universe_n,
                    "primary_membership_n": primary_n,
                    "variant_membership_n": variant_n,
                    "overlap_n": overlap_n,
                    "inflow_n": inflow_n,
                    "outflow_n": outflow_n,
                    "membership_delta_n": variant_n - primary_n,
                    "membership_executable": True,
                    "notes": (
                        "Membership recomputed by applying the locked pure restriction "
                        "to the bound primary analysis cohort."
                        if restriction is not None
                        else "Membership recomputed from the locked cohort override."
                    ),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "spec_id": spec.spec_id,
                    "axis": spec.axis,
                    "membership_source": "universe",
                    "universe_n": universe_n,
                    "primary_membership_n": primary_n,
                    "variant_membership_n": None,
                    "overlap_n": None,
                    "inflow_n": None,
                    "outflow_n": None,
                    "membership_delta_n": None,
                    "membership_executable": False,
                    "notes": f"Locked cohort override was not executable: {exc}",
                }
            )
    return rows


def replay_locked_memberships(
    *,
    specs: Sequence[RobustnessSpec],
    cohort: Any,
    universe: Any,
    context: Any = None,
    exposure: str = "",
    primary_cohort: Optional[CohortDefinition] = None,
) -> List[Dict[str, Any]]:
    """Replay plan-locked membership predicates without choosing an estimand."""

    return _membership_audit(
        specs=specs,
        cohort=cohort,
        universe=universe,
        context=context,
        exposure=exposure,
        primary_cohort=primary_cohort,
    )
