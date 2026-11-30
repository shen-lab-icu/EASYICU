"""Bind the shared Cox and prediction estimators to PI preparation inputs."""

import math
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field, FiniteFloat

from easyicu.research_agent.contracts.model_terms import (
    DataPreparationPlan,
    MissingDataPlan,
)
from easyicu.research_agent.execution.runners.prediction_model_executor import (
    _fit_probabilities,
)
from easyicu.research_agent.execution.runners.survival_primary_executor import (
    _fit_declared_cox,
    impute_survival_source,
)
from easyicu.research_agent.methods.auc_interval import auc_interval
from easyicu.research_agent.methods.missing_data import rubin_pool

from ..tools_methods import _RiskSetSpec, _binary, _check_binary_terms
from ..tools_w6_common import Column, Covariates, Spec, interval, require


class Policy(Spec):
    outcome: Column
    covariates: Covariates
    policy: MissingDataPlan

    def columns(self):
        return [self.outcome, *self.covariates, *self.policy.auxiliaries]


class Cox(Policy, _RiskSetSpec):
    route: Literal["cox"]
    duration: Column
    horizon: FiniteFloat = Field(gt=0)

    def columns(self):
        return [*super().columns(), self.duration]


class Prediction(Policy):
    route: Literal["static_prediction"]
    split_seed: int = Field(default=1729, ge=0, lt=2**32, strict=True)


class Missing(Spec):
    table_path: str
    model: Annotated[Cox | Prediction, Field(discriminator="route")]


def _support(ctx, frame, outcome):
    events = _binary(frame[outcome])
    require(ctx, events, len(frame) - events)


def _predictor_support(ctx, frame):
    for _, values in frame.items():
        observed = values.dropna()
        require(ctx, len(observed))
        if len(observed) < len(values):
            require(ctx, len(values) - len(observed))
        if values.dtype.kind not in "iuf" or observed.nunique() <= 2:
            require(ctx, *observed.value_counts().tolist())


def _cox(ctx, spec, rows, plan):
    duration, outcome, focal = spec.duration, spec.outcome, spec.covariates[0]
    columns = [outcome, duration, *spec.covariates]
    rows[columns] = rows[columns].apply(pd.to_numeric).astype(float)
    if np.isinf(rows[columns]).any().any() or not rows[duration].gt(0).all():
        raise ValueError
    event = rows[outcome].eq(1) & rows[duration].le(spec.horizon)
    imputed = impute_survival_source(
        rows,
        plan=plan,
        time_column=duration,
        event_column=outcome,
        horizon=spec.horizon,
        exposure=focal,
        event_value=1,
    )

    def fit(frame):
        data = frame[columns].dropna().copy()
        data[outcome] = event.loc[data.index].astype(int)
        data[duration] = data[duration].clip(upper=spec.horizon)
        _support(ctx, data, outcome)
        _check_binary_terms(data, spec.covariates, ctx)
        return _fit_declared_cox(
            data, duration_column=duration, event_column=outcome, exposure=focal
        )

    fits = [fit(frame) for frame in imputed.datasets]
    pooled = rubin_pool(
        [item.coefficient for item in fits],
        [item.standard_error**2 for item in fits],
        complete_df=int(event.sum()) - len(spec.covariates),
    )
    complete = fit(rows)
    return {
        "multiple_imputation": interval(
            math.exp(pooled.estimate),
            math.exp(pooled.ci_low),
            math.exp(pooled.ci_high),
            rubin=pooled.to_json(),
        ),
        "complete_case": interval(
            complete.hazard_ratio, complete.ci_low, complete.ci_high
        ),
    }


def _prediction(ctx, spec, rows, plan, partition):
    train, _ = partition(rows, spec.split_seed, ctx)
    development = np.isin(np.arange(len(rows)), train)
    outcome, groups = rows[spec.outcome], rows["patient_key"]
    options = dict(frame=rows, outcome=outcome, features=tuple(spec.covariates))
    observed = rows[spec.covariates].notna().all(axis=1)
    train_cc, score_cc = development & observed, ~development & observed
    for mask in (development, ~development, train_cc, score_cc):
        checked = rows.loc[mask]
        _support(ctx, checked, spec.outcome)
        require(ctx, *checked.groupby(spec.outcome)["patient_key"].nunique())
    for mask in (development, ~development):
        _predictor_support(ctx, rows.loc[mask, spec.columns()[1:]])
    cc = _fit_probabilities(**options, development=train_cc, prediction_rows=score_cc)
    diagnostics = {}
    mi = _fit_probabilities(
        **options,
        development=development,
        prediction_rows=~development,
        data_preparation=plan,
        imputation_diagnostics=diagnostics,
        imputation_groups=groups,
    )
    complete = auc_interval(outcome[score_cc], cc, groups[score_cc])
    combined = auc_interval(outcome[~development], mi, groups[~development])
    return {
        "fit_scope": "training_partition_only",
        "complete_case": interval(complete.auc, complete.ci_low, complete.ci_high),
        "multiple_imputation": interval(
            combined.auc,
            combined.ci_low,
            combined.ci_high,
            pooled_auroc=diagnostics["pooled_auroc"],
            rubin_logit_auroc=diagnostics["pooled_auroc_logit"],
        ),
    }


def imputation(ctx, spec, rows, partition):
    _support(ctx, rows, spec.outcome)
    _predictor_support(ctx, rows[[*spec.covariates, *spec.policy.auxiliaries]])
    plan = DataPreparationPlan(
        missing_data=spec.policy.model_copy(update={"strategy": "multiple_imputation"})
    )
    if isinstance(spec, Cox):
        data = _cox(ctx, spec, rows, plan)
    else:
        data = _prediction(ctx, spec, rows, plan, partition)
    return data | {"primary_policy": spec.policy.strategy, "chains": spec.policy.m}
