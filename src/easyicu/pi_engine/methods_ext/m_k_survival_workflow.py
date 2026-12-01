"""Compose a survival receipt from a single declared complete-case horizon cohort."""

import warnings
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning
from lifelines.statistics import logrank_test, proportional_hazard_test
from pydantic import Field, model_validator

from ..guard import _CifGrid
from ..tools_methods import _RiskSetSpec, _check_binary_terms, _group_labels, _minimum
from ..tools_w6_common import Column, Level, Spec, TableParams
from ..tools_w6_common import coefficients, interval, require
from .m_h_survival_inputs import (
    Reconciliation,
    SurvivalMethodError,
    disclose_counts,
    execute,
    numeric,
    read_survival_table,
    reconcile,
)

Horizon = Annotated[float, Field(strict=True, gt=0, lt=100_000)]
Levels = tuple[Level, Level]


class Subgroup(Spec):
    column: Column
    levels: Levels


class SurvivalWorkflow(Reconciliation, _RiskSetSpec):
    duration: Column
    exposure: Column
    covariates: list[Column] = Field(default_factory=list, max_length=39)
    event_of_interest: Level
    competing_level: Level | None = None
    exposure_levels: Levels | None = None
    subgroup: Subgroup | None = None
    horizon: Horizon
    time_unit: Literal["hours", "days"]
    time_origin: Column
    evaluation_times: list[Horizon] = Field(default_factory=list, max_length=24)
    ph_alpha: float = Field(default=0.05, strict=True, gt=0, lt=1)

    @model_validator(mode="after")
    def workflow_contract(self):
        expected = [self.censored_level, self.event_of_interest]
        if self.competing_level is not None:
            expected.append(self.competing_level)
        if len(set(expected)) != len(expected) or set(expected) != set(
            self.event_levels
        ):
            raise ValueError(
                "Specify exactly the censored, target and any competing level."
            )
        grid = _CifGrid(self.time_unit)
        times = self.evaluation_times
        if (
            (self.competing_level is not None) != bool(times)
            or times != sorted(set(times))
            or any(time > self.horizon or not grid.on_lattice(time) for time in times)
            or (times and self.exposure_levels is None)
        ):
            raise ValueError(
                "Competing analyses require ordered lattice times and declared exposure groups."
            )
        for levels in (
            self.exposure_levels,
            self.subgroup.levels if self.subgroup else None,
        ):
            if levels is not None and (
                levels[0] == levels[1]
                or any(
                    isinstance(level, float)
                    and not np.isfinite(level)
                    or isinstance(level, str)
                    and not level.strip()
                    for level in levels
                )
            ):
                raise ValueError("Declare two distinct group levels.")
        return self


class SurvivalWorkflowParams(TableParams[SurvivalWorkflow]):
    table_path: str = Field(description="Build journal key (build_table_key).")


GROUPS = ("group_1", "group_2")


def _fit(rows, spec, terms):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return CoxPHFitter().fit(
            rows[[spec.duration, spec.event_column, *terms]],
            duration_col=spec.duration,
            event_col=spec.event_column,
        )


def _effect(fit, term):
    row = fit.summary.loc[term]
    values = [
        float(row[key])
        for key in ("exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p")
    ]
    if not np.isfinite(values).all() or not 0 < values[1] <= values[0] <= values[2]:
        raise ValueError("Invalid hazard ratio interval.")
    return interval(*values[:3], p_value=values[3])


def _ph(fit, rows, spec, terms):
    ph = proportional_hazard_test(
        fit, rows[[spec.duration, spec.event_column, *terms]], time_transform="km"
    ).summary.loc[terms, ["test_statistic", "p"]]
    if not np.isfinite(ph.to_numpy()).all():
        raise ValueError("Nonfinite PH diagnostic.")
    floor = ph.loc[ph["p"].idxmin()]
    glob = min(1.0, len(terms) * float(floor.p))
    return {
        "method": "scaled_schoenfeld_km",
        "global_method": "bonferroni",
        "alpha": spec.ph_alpha,
        "status": "violation"
        if min(glob, float(ph.loc[spec.exposure, "p"])) < spec.ph_alpha
        else "not_rejected",
        "global": {"statistic": float(floor.test_statistic), "p_value": glob},
        "terms": {
            f"term_{index}": {
                "term": term,
                "statistic": float(stat),
                "p_value": float(p),
            }
            for index, (term, stat, p) in enumerate(ph.itertuples(), 1)
        },
    }


def _cells_supported(ctx, event, groups, codes):
    cells = pd.crosstab(groups, event).reindex(
        index=GROUPS, columns=codes, fill_value=0
    )
    return bool((cells.to_numpy() >= _minimum(ctx)).all())


def _grouped_cif(duration, coded, times):
    """Evaluate the right-continuous Aalen–Johansen CIF for event code one."""
    counts = pd.crosstab(duration, coded).reindex(columns=[0, 1, 2], fill_value=0)
    counts = counts.sort_index()
    removed = counts.sum(axis=1)
    at_risk = removed.iloc[::-1].cumsum().iloc[::-1]
    all_events = counts[1] + counts[2]
    survival_before = (1 - all_events / at_risk).cumprod().shift(fill_value=1.0)
    incidence = (survival_before * counts[1] / at_risk).cumsum()
    return incidence.reindex(times, method="ffill", fill_value=0.0)


def _comparisons(ctx, rows, spec, groups, coded, terms):
    duration = rows[spec.duration]
    codes = [0, 1, 2] if spec.competing_level is not None else [0, 1]
    if not _cells_supported(ctx, coded, groups, codes):
        return {"status": "withheld"}
    first = groups.eq("group_1")
    if spec.competing_level is None:
        test = logrank_test(
            duration[first], duration[~first], coded[first], coded[~first]
        )
        return {
            "logrank": {
                "statistic": float(test.test_statistic),
                "p_value": float(test.p_value),
            }
        }

    from ..tools_methods_w6 import competing_risks, gray_test

    grid = _CifGrid(spec.time_unit)
    times = grid.supported_times(
        spec.evaluation_times, duration, coded, groups, ctx, require
    )
    gray = gray_test(duration, coded, groups)
    columns = {"duration_col": spec.duration, "event_col": spec.event_column}
    try:
        fine_gray = competing_risks.fit_fine_gray(
            rows.assign(**{spec.event_column: coded}), covariates=terms, **columns
        )
    except competing_risks.FineGrayError:
        fine_gray = None
    cif = {}
    for label, mask in zip(GROUPS, (first, ~first), strict=True):
        if times:
            estimates = _grouped_cif(duration[mask], coded[mask], times)
            cif[label] = _CifGrid(
                spec.time_unit,
                {
                    f"point_{i}": {"time": time, "estimate": value}
                    for i, (time, value) in enumerate(
                        zip(times, estimates, strict=True), 1
                    )
                },
            )
    return {
        "cif": cif or "withheld",
        "gray": {
            "statistic": gray.statistic,
            "df": gray.df,
            "p_value": gray.p_value,
            "method": gray.method,
        },
        "fine_gray": {
            "estimand": "subdistribution_hazard_ratio",
            "censoring_weights": "pooled",
            "terms": coefficients(fine_gray.estimates, "Fine Gray"),
        }
        if fine_gray is not None
        else {"status": "unavailable"},
    }


def _subgroups(ctx, rows, spec, terms, groups, exposure_groups):
    event = rows[spec.event_column]
    subsets = {label: rows.loc[groups.eq(label)] for label in GROUPS}
    for subset in subsets.values():
        counts = subset[spec.event_column].value_counts()
        if len(counts) != 2 or counts.min() < _minimum(ctx):
            return {"status": "withheld"}
        if exposure_groups is not None and not _cells_supported(
            ctx, event.loc[subset.index], exposure_groups.loc[subset.index], [0, 1]
        ):
            return {"status": "withheld"}
        _check_binary_terms(subset, terms, ctx)

    effects = {
        label: _effect(_fit(subset, spec, terms), spec.exposure)
        for label, subset in subsets.items()
    }
    # Use private temporary columns independent of any caller-supplied names.
    modifier = "_" * (1 + max(map(len, rows.columns)))
    interaction = modifier + "_"
    indicator = groups.eq("group_2").astype(float)
    pooled = rows.assign(
        **{modifier: indicator, interaction: rows[spec.exposure] * indicator}
    )
    return {
        "hazard_ratios": effects,
        "interaction": {
            "method": "pooled_cox_wald",
            **_effect(_fit(pooled, spec, [*terms, modifier, interaction]), interaction),
        },
    }


def _workflow(ctx, params):
    spec = params.model
    terms = [spec.exposure, *spec.covariates]
    selected = [spec.event_column, spec.duration, *terms]
    if spec.subgroup:
        selected.append(spec.subgroup.column)
    if spec.time_column != spec.duration:
        selected.append(spec.time_column)
    path, frame, semantics, origin = read_survival_table(
        ctx, params, selected, risk_set=spec
    )
    audit = reconcile(frame, spec, ctx, path, withhold_counts=True)
    if any(
        semantics.get(column) == "positive_only_event" and frame[column].isna().any()
        for column in selected
        if column != spec.time_column or column == spec.duration
    ):
        raise ValueError("Unknown positive-only inputs remain.")

    duration = numeric(frame[spec.duration])
    if not np.isfinite(duration).all() or duration.le(0).any():
        raise SurvivalMethodError(
            "invalid_followup", "Declare finite positive follow up for every row."
        )
    observed = frame[spec.event_column].ne(spec.censored_level)
    if (
        spec.time_column != spec.duration
        and not duration[observed]
        .eq(numeric(frame.loc[observed, spec.time_column]))
        .all()
    ):
        audit["status"] = "unreconciled"
        raise SurvivalMethodError(
            "event_time_unreconciled",
            "Observed event times must match follow up on the declared clock.",
            {"time_to_event_reconciliation": audit},
        )
    # Validate the closed domains before complete-case or horizon filtering.
    exposure_groups = (
        _group_labels(frame[spec.exposure], spec.exposure_levels)
        if spec.exposure_levels
        else None
    )
    subgroups = (
        _group_labels(frame[spec.subgroup.column], spec.subgroup.levels)
        if spec.subgroup
        else None
    )
    rows = pd.DataFrame({spec.duration: duration.clip(upper=spec.horizon)})
    coded = frame[spec.event_column].eq(spec.event_of_interest).astype(int)
    if spec.competing_level is not None:
        coded = coded + 2 * frame[spec.event_column].eq(spec.competing_level).astype(
            int
        )
    coded = coded.mask(duration.gt(spec.horizon), 0)
    rows[spec.event_column] = coded.eq(1).astype(int)
    for term in terms:
        raw = frame[term]
        converted = (
            exposure_groups.map({"group_1": 0, "group_2": 1})
            if term == spec.exposure and exposure_groups is not None
            else numeric(raw, allow_boolean=True)
        )
        if (raw.notna() & ~np.isfinite(converted)).any():
            raise ValueError("Nonfinite or undeclared model value.")
        rows[term] = converted
    if subgroups is not None:
        rows = rows.loc[subgroups.notna()]
    rows = rows.dropna()
    coded = coded.loc[rows.index]
    counts = {
        "n": len(rows),
        "event_n": int(coded.eq(1).sum()),
        "censored_n": int(coded.eq(0).sum()),
    }
    if spec.competing_level is not None:
        counts["competing_n"] = int(coded.eq(2).sum())
    if min(counts.values()) < _minimum(ctx):
        raise SurvivalMethodError(
            "small_cell", "The survival cohort has insufficient disclosure support."
        )
    _check_binary_terms(rows, terms, ctx)
    fit = _fit(rows, spec, terms)
    products = {}
    if exposure_groups is not None:
        exposure_groups = exposure_groups.loc[rows.index]
        products["group_comparison"] = _comparisons(
            ctx, rows, spec, exposure_groups, coded, terms
        )
        products["group_comparison"]["levels"] = dict(
            zip(GROUPS, spec.exposure_levels, strict=True)
        )
    if subgroups is not None:
        products["subgroups"] = _subgroups(
            ctx, rows, spec, terms, subgroups.loc[rows.index], exposure_groups
        )
        products["subgroups"].update(
            column=spec.subgroup.column,
            levels=dict(zip(GROUPS, spec.subgroup.levels, strict=True)),
        )
    return {
        "survival_receipt": {
            "table_path": path,
            "claim_ceiling": "analysis_only",
            "time_origin": spec.time_origin,
            "time_unit": spec.time_unit,
            "horizon": spec.horizon,
            "followup_column": spec.duration,
            "landmark_hours": origin,
            "cohort_policy": "complete_case_administrative_censoring",
            "exposure": spec.exposure,
            "covariates": spec.covariates,
            "event_of_interest": spec.event_of_interest,
            "competing_level": spec.competing_level,
            "estimand": "cause_specific_hazard_ratio"
            if spec.competing_level is not None
            else "hazard_ratio",
            **disclose_counts(ctx, **counts),
        },
        "time_to_event_reconciliation": audit,
        "effect": _effect(fit, spec.exposure),
        "ph_diagnostics": _ph(fit, rows, spec, terms),
        **products,
    }


def run(ctx, params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return execute(ctx, params, SurvivalWorkflowParams, _workflow)


METHODS = [
    dict(
        key="survival_workflow",
        hub_keys=(
            "survival-time-to-event",
            "ph_check",
            "competing_risks_cif",
            "subgroup_hr",
        ),
        params_model=SurvivalWorkflowParams,
        run=run,
        summary="Fit a bound survival cohort with Cox HRs, PH diagnostics, subgroup inference and competing-risk comparisons.",
    )
]
