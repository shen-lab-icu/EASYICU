from typing import Literal

from pydantic import BaseModel, Field, computed_field

from easyicu.research_agent.contracts import time_varying_exposure as tve
from easyicu.research_agent.methods.msm import fit_longitudinal_msm

from . import receipts
from .contracts import Estimate, ResultTable


class LongitudinalMSMSpec(BaseModel, extra="forbid"):
    identity: tve.Column = Field(serialization_alias="identity_column")
    period: tve.Column = Field(serialization_alias="period_column")
    treatment: tve.Column = Field(serialization_alias="treatment_column")
    outcome: tve.Column = Field(serialization_alias="outcome_column")
    confounder_history: tuple[tve.Column, ...] = Field(min_length=1, max_length=24)
    baseline: tuple[tve.Column, ...] = Field((), serialization_alias="baseline_columns")
    treatment_lags: tuple[tve.Lag, ...] = (1,)
    confounder_lags: tuple[tve.Lag, ...] = (0,)
    intervals: int = Field(ge=2, le=24, strict=True)
    interval_hours: float = Field(gt=0, allow_inf_nan=False)
    censoring_policy: Literal["complete_followup", "stabilized_ipcw"] = (
        "complete_followup"
    )
    censoring: tve.Column | None = Field(None, serialization_alias="censoring_column")
    ps_bounds: tuple[float, float] = (0.01, 0.99)
    truncation_quantiles: tuple[float, float] | None = None
    seed: int = Field(0, ge=0, strict=True, serialization_alias="random_seed")
    assumptions_confirmed: Literal[True]

    @computed_field
    @property
    def methods(self) -> dict[str, str]:
        return {
            "definition": "msm_discrete_time_or@1",
            "estimand": "Discrete-time event odds ratios for current and lagged treatment, conditional on period and baseline stabilizers",
            "weights": "Cumulative stabilized IPTW, with stabilized IPCW and within-period truncation when specified",
            "time_zero": "Period zero starts at the first joint eligibility and strategy assignment",
            "assumptions": "Consistency, positivity, sequential exchangeability and correct model specification",
            "reference": "Robins JM, Hernán MA, Brumback B. Epidemiology 2000",
        }


def msm(params, ctx):
    from .tools_methods import _RiskSetSpec, _minimum, _read, _result, _small_cell

    model = params.model
    kernel = model.model_dump(
        by_alias=True, exclude={"methods", "assumptions_confirmed"}
    )
    for assumption in ("exchangeability", "correct_specification", "consistency"):
        kernel[f"require_{assumption}"] = model.assumptions_confirmed
    kernel["database"] = ctx.source.get("database") or "unspecified"
    spec = tve.GMethodSpec(estimator="longitudinal_msm", n_bootstrap=None, **kernel)
    reader = getattr(receipts, "read_population_context", None)
    population = reader(ctx, params.table_path) if reader else None
    hours = getattr(getattr(population, "landmark", None), "time_zero_hours", None)
    origin = _RiskSetSpec(landmark_hours=hours or None)
    if population and not hours:
        origin = _RiskSetSpec(risk_set="admission")
    columns = [name for name in spec.required_columns if name != model.identity]
    frame = _read(params, ctx, columns, private=(model.identity,), risk_set=origin)
    fit = fit_longitudinal_msm(frame, spec)
    n = fit.receipt["cluster_count"]
    events = int(frame[model.outcome].astype(float).sum())
    if min(n - events, events, fit.diagnostics["n"].min()) < _minimum(ctx):
        raise _small_cell()

    terms = ["treatment", *(f"treatment_lag_{lag}" for lag in spec.treatment_lags)]
    effects = fit.estimates.set_index("term").rename(columns={"odds_ratio": "estimate"})
    effects = effects.loc[terms, ["estimate", "ci_low", "ci_high"]]
    common = dict(n=n, events=events, measure="OR", method="longitudinal MSM")
    estimates = [
        Estimate(id=term, label=term, **effects.loc[term], **common) for term in terms
    ]
    columns = ["period", "n", "weight_mean", "weight_ess"]
    rows = fit.diagnostics[columns].to_numpy(dtype=object).tolist()
    exhibit = dict(id="msm_intervals", title="MSM interval weight diagnostics")
    table = ResultTable(columns=columns, rows=rows, **exhibit)
    details = {
        **model.methods,
        "evidence_ceiling": "analysis_only",
        "landmark_hours": hours,
        "censoring_policy": spec.censoring_policy,
        "truncation_quantiles": str(spec.truncation_quantiles or "none"),
    }
    return _result("Fitted longitudinal MSM.", estimates, [table], **details)
