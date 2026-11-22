"""Audit executable robustness variants and summarize the locked grid."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ...robustness.ipw_missing import IPW_MISSING_STRATEGY
from ...robustness.membership import _identifier_column
from ...robustness.panel import RobustnessSpec


_SUPPORTED_MISSING_STRATEGIES = {
    "complete_case",
    "mean_imputation",
    "median_imputation",
}
_STRUCTURED_MISSING_STRATEGIES = {
    "complete_case",
    "source_aware_categories_no_imputation",
    IPW_MISSING_STRATEGY,
}

def _outcome_executability_audit(
    *,
    specs: Sequence[RobustnessSpec],
    data: Any,
    primary_outcome: str,
    exact_primary_replay_available: bool = False,
) -> List[Dict[str, Any]]:
    outcome_specs = [spec for spec in specs if spec.axis == "outcome"]
    if not outcome_specs:
        return []
    columns = [str(column) for column in getattr(data, "columns", [])]
    lower_columns = {column.lower(): column for column in columns}
    id_col = _identifier_column(data)
    scalar_shape = bool(
        data is not None
        and id_col
        and data[id_col].notna().all()
        and not data[id_col].duplicated().any()
    )
    data_shape = "one_row_per_stay" if scalar_shape else "event_level_or_unknown"
    targets = [_outcome_target(spec, primary_outcome) for spec in outcome_specs]
    target_counts = {target: targets.count(target) for target in set(targets)}
    rows: List[Dict[str, Any]] = []
    for spec, requested_target in zip(outcome_specs, targets):
        target_column = lower_columns.get(requested_target.lower())
        override = spec.outcome_override or {}
        aggregation = str(override.get("aggregation") or "").strip().lower()
        explicit_time_candidates = [
            str(override.get("event_time_column") or "").strip(),
            str(override.get("time_column") or "").strip(),
            f"{requested_target}_time",
        ]
        time_column = next(
            (
                lower_columns[candidate.lower()]
                for candidate in explicit_time_candidates
                if candidate and candidate.lower() in lower_columns
            ),
            None,
        )
        timing_available = time_column is not None
        scalar_compatible = aggregation in {"", "first", "identity", "value"}
        data_executable = bool(
            target_column and (scalar_compatible or timing_available)
        )
        same_scalar_label = bool(
            scalar_shape
            and target_column
            and (
                requested_target.lower() == primary_outcome.lower()
                or target_counts.get(requested_target, 0) > 1
            )
        )
        independent = bool(data_executable and not same_scalar_label)
        executable = bool(
            data_executable and not (exact_primary_replay_available and independent)
        )
        if target_column is None:
            note = "Declared outcome column is absent; the variant was not executed."
        elif same_scalar_label:
            note = (
                "The declared variants resolve to the same one-value-per-stay scalar "
                "outcome. They are not independently executable, and no duplicate "
                "estimate is presented as robustness evidence."
            )
        elif not data_executable:
            note = (
                "The requested aggregation requires explicit event timing, but no "
                "declared or '<outcome>_time' column is available."
            )
        elif exact_primary_replay_available:
            note = (
                "The registered primary-model script fixes its outcome. The "
                "auxiliary runner will not substitute a different endpoint, so "
                "this locked variant is not executable by exact replay."
            )
        else:
            note = "Outcome variant is independently executable from explicit columns."
        rows.append(
            {
                "spec_id": spec.spec_id,
                "target_column": target_column or requested_target,
                "aggregation": aggregation or None,
                "data_shape": data_shape,
                "event_timing_column": time_column,
                "event_timing_available": timing_available,
                "outcome_executable": executable,
                "independent_variant": independent,
                "same_scalar_label": same_scalar_label,
                "notes": note,
            }
        )
    return rows


def _missing_strategy_audit(
    specs: Sequence[RobustnessSpec],
    *,
    structured_source_aware_available: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        if spec.axis != "missing":
            continue
        strategy = str((spec.missing_override or {}).get("strategy") or "").strip()
        normalized = strategy.lower()
        if structured_source_aware_available:
            executable = normalized in _STRUCTURED_MISSING_STRATEGIES
        else:
            executable = normalized in _SUPPORTED_MISSING_STRATEGIES
        rows.append(
            {
                "spec_id": spec.spec_id,
                "strategy": strategy or None,
                "strategy_executable": executable,
                "notes": (
                    "Strategy is supported by deterministic host inverse-probability-of-"
                    "selection weighting of the declared primary model."
                    if executable
                    and structured_source_aware_available
                    and normalized == IPW_MISSING_STRATEGY
                    else (
                        "Strategy is supported by exact registered primary-model replay."
                        if executable and structured_source_aware_available
                        else (
                            "Strategy is supported by the deterministic estimator adapter."
                            if executable
                            else (
                                "Strategy is not emitted by the registered primary-model "
                                "script; exact replay refuses to invent an imputation fit."
                                if structured_source_aware_available
                                else "Strategy is not supported by the deterministic estimator adapter."
                            )
                        )
                    )
                ),
            }
        )
    return rows


def _executable_specs(
    *,
    specs: Sequence[RobustnessSpec],
    membership_rows: Sequence[Dict[str, Any]],
    outcome_rows: Sequence[Dict[str, Any]],
    missing_rows: Sequence[Dict[str, Any]],
) -> List[RobustnessSpec]:
    membership = {row["spec_id"]: row for row in membership_rows}
    outcome = {row["spec_id"]: row for row in outcome_rows}
    missing = {row["spec_id"]: row for row in missing_rows}
    selected: List[RobustnessSpec] = []
    for spec in specs:
        if spec.axis == "cohort" and not membership.get(spec.spec_id, {}).get(
            "membership_executable"
        ):
            continue
        if spec.axis == "missing" and not missing.get(spec.spec_id, {}).get(
            "strategy_executable"
        ):
            continue
        if spec.axis == "outcome":
            audit = outcome.get(spec.spec_id, {})
            if not audit.get("outcome_executable") or not audit.get(
                "independent_variant"
            ):
                continue
        selected.append(spec)
    return selected


def _unexecutable_locked_spec_ids(
    *,
    specs: Sequence[RobustnessSpec],
    membership_rows: Sequence[Dict[str, Any]],
    outcome_rows: Sequence[Dict[str, Any]],
    missing_rows: Sequence[Dict[str, Any]],
) -> List[str]:
    """Locked variants that cannot run, excluding true scalar duplicates."""

    membership = {row["spec_id"]: row for row in membership_rows}
    outcome = {row["spec_id"]: row for row in outcome_rows}
    missing = {row["spec_id"]: row for row in missing_rows}
    blocked: List[str] = []
    for spec in specs:
        if spec.axis == "cohort":
            if (
                membership.get(spec.spec_id, {}).get("membership_executable")
                is not True
            ):
                blocked.append(spec.spec_id)
        elif spec.axis == "missing":
            if missing.get(spec.spec_id, {}).get("strategy_executable") is not True:
                blocked.append(spec.spec_id)
        elif spec.axis == "outcome":
            audit = outcome.get(spec.spec_id, {})
            # Repeating the same one-value-per-stay label is explicitly
            # disclosed as non-independent, not misrepresented as a failed fit.
            if audit.get("same_scalar_label") is True:
                continue
            if audit.get("outcome_executable") is not True:
                blocked.append(spec.spec_id)
    return blocked


def _outcome_target(spec: RobustnessSpec, primary_outcome: str) -> str:
    override = spec.outcome_override or {}
    return str(
        override.get("column")
        or override.get("concept_id")
        or override.get("target")
        or primary_outcome
    ).strip()


def _robustness_summary(matrix: Any):
    import pandas as pd  # type: ignore

    if matrix.empty:
        return pd.DataFrame(
            columns=[
                "axis",
                "total_specs",
                "converged_specs",
                "non_independent_specs",
                "range_low",
                "range_high",
            ]
        )
    rows: List[Dict[str, Any]] = []
    for axis, group in matrix.groupby("axis", dropna=False, sort=False):
        converged = group[group["converged"].astype(bool)]
        independent = group["independent_variant"]
        # A restatement of the primary is fitted but varies nothing; the
        # range spans only the rows that are evidence.
        varied = converged[~(converged["independent_variant"] == False)]  # noqa: E712
        rows.append(
            {
                "axis": axis,
                "total_specs": int(len(group)),
                "converged_specs": int(len(converged)),
                "non_independent_specs": int(
                    (independent == False).sum()  # noqa: E712
                ),
                "range_low": (
                    float(varied["ci_low"].min()) if not varied.empty else None
                ),
                "range_high": (
                    float(varied["ci_high"].max()) if not varied.empty else None
                ),
            }
        )
    return pd.DataFrame(rows)


def _complete_case_n(
    matrix_rows: Sequence[Dict[str, Any]],
    specs: Sequence[RobustnessSpec],
) -> Optional[int]:
    complete_ids = _complete_case_spec_ids(specs)
    for row in matrix_rows:
        if row["spec_id"] in complete_ids and row["converged"]:
            return int(row["modeled_analytic_n"])
    return None


def _complete_case_spec_ids(specs: Sequence[RobustnessSpec]) -> set:
    return {
        spec.spec_id
        for spec in specs
        if spec.axis == "missing"
        and str((spec.missing_override or {}).get("strategy") or "") == "complete_case"
    }


def _complete_case_not_estimated_reason(
    matrix_rows: Sequence[Dict[str, Any]],
    specs: Sequence[RobustnessSpec],
) -> str:
    """Say why there is no complete-case N, so ``null`` stops being ambiguous.

    ``_complete_case_n`` returns ``None`` for two different, both legitimate,
    reasons, and a bare ``"value": null`` cannot tell them apart -- nor tell
    either of them apart from a bug. Naming the reason is what makes the null a
    declaration rather than a missing number.
    """

    complete_ids = _complete_case_spec_ids(specs)
    if not complete_ids:
        return (
            "the locked robustness grid declares no complete_case missing-data "
            "specification, so no complete-case N exists to report"
        )
    return (
        "the locked complete_case specification(s) "
        f"{sorted(complete_ids)} did not converge, so no complete-case N was "
        "estimated"
    )
