"""Workspace adapters for missing data, longitudinal panels and ordered groups."""

from types import SimpleNamespace
from typing import Literal

import pandas as pd
from pydantic import Field, model_validator

from easyicu.research_agent.acquisition.time_varying_exposure import build_early_running_max_exposure_panel
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement, resolve_patient_groups
from easyicu.research_agent.contracts.model_terms import MissingDataPlan, ModelTermSpec
from easyicu.research_agent.execution.model_matrix import _pool_association
from easyicu.research_agent.methods.fairness import run_subgroup_analysis
from easyicu.research_agent.methods.missing_data import multiple_impute, tipping_point_analysis
from easyicu.research_agent.methods.ordered_trends import cochran_armitage_trend, jonckheere_terpstra_trend, wilson_interval
from easyicu.research_agent.methods.time_varying_exposure_cox import fit_cluster_robust_time_varying_cox
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.robustness.estimators import fit_estimator
from easyicu.research_agent.robustness.ipw_missing import fit_ipw_complete_case_sensitivity

from . import hospital_followup as _hf
from .tools_methods_w6 import Probability
from .tools_w6_common import Column, Covariates, Level, Spec, TableParams, coefficients, interval, read, require, rounded, tool


class Imputation(Spec):
    outcome: Column
    covariates: Covariates = Field(description="Numeric covariates with the focal coefficient first")
    imputation: MissingDataPlan
    tipping_predictor: Column | None = None

    @model_validator(mode="after")
    def imputation_roles(self):
        if self.imputation.strategy != "multiple_imputation":
            raise ValueError("imputation.strategy must be multiple_imputation")
        if self.tipping_predictor and self.tipping_predictor not in self.covariates:
            raise ValueError("tipping_predictor must be a declared numeric covariate")
        return self


def _impute(params, ctx):
    from .tools_methods import _binary, _check_binary_terms, _complete
    s = params.model
    columns = [s.outcome, *s.covariates, *s.imputation.auxiliaries]
    rows = read(params, ctx, columns)
    events = _binary(rows[s.outcome])
    require(ctx, events, len(rows) - events)
    for column in columns[1:]:
        missing = int(rows[column].isna().sum())
        if missing:
            require(ctx, missing, len(rows) - missing)
    focal = s.covariates[0]
    results = multiple_impute(rows, plan=s.imputation, outcome=s.outcome)
    fits = []
    for chain in results.datasets:
        fitted = _complete(chain, [s.outcome, *s.covariates])
        _check_binary_terms(fitted, s.covariates, ctx)
        fits.append(fit_estimator(cohort=None, X=fitted[s.covariates], y=fitted[s.outcome],
                                  kind="logistic", term=focal))
    fit, pooled = _pool_association(fits, focal_term=focal, kind="logistic")
    data = {
        **rounded(ctx, n=fit.n, events=events),
        "effect": interval(fit.point_estimate, fit.ci_low, fit.ci_high, measure="odds_ratio"),
        "rubin": pooled[focal],
    }
    if s.tipping_predictor:
        predictor = pd.to_numeric(rows[s.tipping_predictor])
        tip = tipping_point_analysis(predictor_column=s.tipping_predictor, predictor_values=predictor,
                                     outcome=rows[s.outcome], missing_mask=predictor.isna())
        if tip.baseline_or is None or any(value is None for value in tip.or_by_imputed_value):
            raise ValueError("tipping point model failed")
        data["tipping"] = {
            "baseline_or": tip.baseline_or, "tipping_point": tip.tipping_point,
            **{f"grid_{i}": {"imputed_value": float(value), "estimate": estimate}
               for i, (value, estimate) in enumerate(zip(tip.grid, tip.or_by_imputed_value, strict=True), 1)},
        }
    return "Computed chained imputation and Rubin pooled logistic inference.", data


class IPW(Spec):
    outcome: Column
    exposure: Column
    estimator: Literal["logistic", "linear", "glm_poisson"]
    model_terms: list[ModelTermSpec] = Field(min_length=2, max_length=40)
    dependence: PlannedDependenceRequirement | None = None
    truncate_quantiles: tuple[Probability, Probability] = (0.01, 0.99)

    @model_validator(mode="after")
    def primary_roles(self):
        if [term.name for term in self.model_terms if term.role == "exposure"] != [self.exposure]:
            raise ValueError("model_terms must identify exactly one matching exposure")
        if self.truncate_quantiles[0] >= self.truncate_quantiles[1]:
            raise ValueError("truncate_quantiles must be increasing")
        return self


def _ipw(params, ctx):
    from .tools_methods import _binary
    s = params.model
    columns = [s.outcome, *(term.name for term in s.model_terms)]
    private = [s.dependence.group_source] if s.dependence else []
    rows = read(params, ctx, columns, private=private)
    complete = rows.dropna()
    require(ctx, len(complete), len(rows) - len(complete))
    if s.dependence:
        groups = resolve_patient_groups(complete[private[0]].tolist(), requirement=s.dependence)
        require(ctx, len(set(groups.groups)))
    if s.estimator != "linear":
        events = _binary(complete[s.outcome])
        require(ctx, events, len(complete) - events)
    for term in s.model_terms:
        sizes = complete[term.name].value_counts()
        if term.coding != "continuous" or len(sizes) == 2:
            require(ctx, *sizes)
    source = {"primary_contract": {
        "outcome": s.outcome, "exposure_source": s.exposure, "method_family": s.estimator,
        "model_terms": s.model_terms, "dependence": s.dependence.model_dump() if s.dependence else None,
    }}
    spec = RobustnessSpec("declared_ipw", "missingness", "IPW complete cases",
                          missing_override={"truncate_quantiles": s.truncate_quantiles})
    result = fit_ipw_complete_case_sensitivity(spec=spec, source=source, primary_data=rows)
    fit = result["row"]
    measure = next(term["effect_scale"] for term in result["coefficient_rows"] if term["term_role"] == "exposure")
    return "Computed the weighted complete case sensitivity analysis.", {
        **rounded(ctx, n=fit.n, incomplete_n=len(rows) - len(complete)),
        "effect": interval(fit.point_estimate, fit.ci_low, fit.ci_high, measure=measure),
        "effective_sample_size": result["diagnostics"]["effective_sample_size"],
        "variance_estimator": result["contract"]["variance_estimator"],
    }


class Panel(Spec):
    followup_path: str
    exposure_concept: Column
    stay: Column
    time: Column
    concept: Column
    value: Column
    state: Column
    followup_stay: Column
    death: Column
    death_time: Column
    followup_time: Column


def _panel(params, ctx):
    s = params.model
    trajectory = read(params, ctx, [s.time, s.concept, s.value, s.state], private=(s.stay,))
    source = SimpleNamespace(table_path=s.followup_path, time_varying=True)
    followup = read(source, ctx, [s.death, s.death_time, s.followup_time], private=(s.followup_stay,))
    if set(trajectory[s.stay]) != set(followup[s.followup_stay]):
        raise _hf.Refused("hospital_followup_cohort_mismatch")
    result = build_early_running_max_exposure_panel(
        trajectory.set_axis(["charttime", "concept", "value_num", "evidence_state", "stay_id"], axis=1),
        followup.set_axis(["hospital_death", "death_time_hours", "hospital_followup_time_hours", "stay_id"], axis=1),
        exposure_concept=s.exposure_concept,
    )
    counts = result.receipt["counts"]
    require(ctx, counts["panel_stays"])
    return "Built the exposure panel and summarized interval coverage.", {
        **rounded(ctx, **{f"{key}_n": value for key, value in counts.items()}),
        "zero_time_epsilon_hours": result.receipt["zero_time_event_convention"]["computational_stop_epsilon_hours"],
        "exposure_window_hours": result.receipt["early_exposure_window"]["end_hours"],
    }


class TimeVaryingCox(Spec):
    stay: Column
    cluster: Column
    start: Column
    stop: Column
    event: Column
    covariates: Covariates

    @model_validator(mode="after")
    def separate_identities(self):
        if self.stay == self.cluster:
            raise ValueError("stay and patient cluster columns must be distinct")
        return self


def _time_varying_cox(params, ctx):
    from .tools_methods import _binary
    s = params.model
    rows = read(params, ctx, [s.start, s.stop, s.event, *s.covariates], private=(s.stay, s.cluster))
    events = _binary(pd.to_numeric(rows[s.event]))
    require(ctx, events, rows[s.stay].nunique() - events, rows[s.cluster].nunique())
    for covariate in s.covariates:
        unique = rows[[s.stay, covariate]].drop_duplicates()[covariate].value_counts()
        if len(unique) == 2:
            require(ctx, *unique)
            hit = rows[pd.to_numeric(rows[s.event]).eq(1)][[s.stay, covariate]].drop_duplicates()
            require(ctx, *hit[covariate].value_counts().reindex(unique.index, fill_value=0))
    fit = fit_cluster_robust_time_varying_cox(
        rows, id_col=s.stay, group_col=s.cluster, start_col=s.start, stop_col=s.stop,
        event_col=s.event, covariates=s.covariates,
    )
    return "Fit a patient clustered counting process Cox model.", {
        **rounded(ctx, n=fit.receipt["stay_count"], events=events, cluster_n=fit.receipt["cluster_count"]),
        "coefficients": coefficients(fit.estimates, "counting process Cox"),
        "variance_estimator": fit.receipt["variance_estimator"],
    }


class Subgroup(Spec):
    column: Column
    levels: list[Level] = Field(min_length=2, max_length=8)


class Fairness(Spec):
    predictor: Column
    outcome: Column
    subgroups: list[Subgroup] = Field(min_length=1, max_length=6)
    multiplicity_family: str = Field(pattern=r"^[A-Za-z][A-Za-z_-]{0,22}$")
    minimum_axis_n: int = Field(default=50, ge=10)
    minimum_stratum_n: int = Field(default=30, ge=10)


def _fairness(params, ctx):
    from .tools_methods import _binary, _check_binary_terms, _complete, _group_labels
    s = params.model
    numeric = [s.predictor, s.outcome]
    axes = [item.column for item in s.subgroups]
    rows = _complete(read(params, ctx, [*numeric, *axes]), numeric)
    _binary(rows[s.outcome])
    for subgroup in s.subgroups:
        labels = _group_labels(rows[subgroup.column], subgroup.levels)
        for i in range(1, len(subgroup.levels) + 1):
            cell = rows.loc[labels.eq(f"group_{i}")]
            events = _binary(cell[s.outcome])
            require(ctx, events, len(cell) - events)
            _check_binary_terms(cell, [s.predictor], ctx)
        rows[subgroup.column] = labels
    fit = run_subgroup_analysis(
        cohort_df=rows, predictor=s.predictor, outcome=s.outcome, subgroup_columns=axes,
        minimum_axis_n=s.minimum_axis_n, minimum_stratum_n=s.minimum_stratum_n,
        multiplicity_family_id=s.multiplicity_family,
    )
    data = {}
    for i, axis in enumerate(axes, 1):
        levels = [row for row in fit.estimates if row.subgroup_column == axis]
        if axis not in fit.interaction_pvalues or not levels or any(row.odds_ratio is None for row in levels):
            raise ValueError("subgroup model did not estimate the declared comparisons")
        data[f"axis_{i}"] = {
            "interaction_p_value": fit.interaction_pvalues[axis],
            "levels": {
                f"level_{row.subgroup_value.rsplit('_', 1)[-1]}": interval(
                    row.odds_ratio, row.ci_lower, row.ci_upper, p_value=row.p_value, **rounded(ctx, n=row.n),
                ) for row in levels
            },
        }
    return "Computed subgroup associations and interaction tests.", {"axes": data, "family": fit.multiplicity_family_id}


class Trends(Spec):
    group_by: Column
    group_levels: list[Level] = Field(min_length=2, max_length=12)
    binary_outcome: Column
    continuous_outcome: Column
    alternative: Literal["two-sided", "greater", "less"] = "two-sided"
    alpha: Probability = 0.05


def _trends(params, ctx):
    from .tools_methods import _binary, _complete, _group_labels
    s = params.model
    outcomes = [s.binary_outcome, s.continuous_outcome]
    rows = _complete(read(params, ctx, [s.group_by, *outcomes]), outcomes).dropna(subset=[s.group_by])
    groups = _group_labels(rows[s.group_by], s.group_levels)
    order = [f"group_{i}" for i in range(1, len(s.group_levels) + 1)]
    events, totals, intervals = [], [], {}
    for label in order:
        y = rows.loc[groups.eq(label), s.binary_outcome]
        count = _binary(y)
        require(ctx, count, len(y) - count)
        fit = wilson_interval(count, len(y), alpha=s.alpha)
        intervals[label] = interval(fit.estimate, fit.ci_low, fit.ci_high, **rounded(ctx, n=len(y), events=count))
        events.append(count)
        totals.append(len(y))
    trend = cochran_armitage_trend(events, totals, group_order=order, alternative=s.alternative)
    ordered = jonckheere_terpstra_trend(rows[s.continuous_outcome], groups, group_order=order, alternative=s.alternative)
    return "Computed Wilson intervals and ordered trend tests.", {
        "wilson": intervals, "alpha": s.alpha, "alternative": s.alternative, "score_scheme": trend.score_scheme,
        "binary": {"statistic": trend.statistic, "p_value": trend.p_value, "effect_size": trend.effect_size},
        "continuous": {"statistic": ordered.statistic, "p_value": ordered.p_value, "effect_size": ordered.effect_size},
    }


TOOLS = (
    tool("missing_data", "Chained multiple imputation, Rubin pooling, optional tipping point.",
         TableParams[Imputation], _impute),
    tool("ipw_missing", "Inverse-probability-weighted refit of declared complete cases.",
         TableParams[IPW], _ipw),
    tool("time_varying_panel", "Early running maximum start-stop panel with coverage aggregates.",
         TableParams[Panel], _panel),
    tool("time_varying_cox", "Clustered Cox on a declared start-stop panel.",
         TableParams[TimeVaryingCox], _time_varying_cox),
    tool("fairness", "Subgroup odds ratios and interaction tests. Shared hypothesis family.",
         TableParams[Fairness], _fairness),
    tool("ordered_trends", "Wilson intervals, Cochran-Armitage and Jonckheere-Terpstra tests.",
         TableParams[Trends], _trends),
)
