"""Expose the target-trial eligibility, time-zero and fixed regime owners."""

from pydantic import Field

from easyicu.research_agent.methods.target_trial import check_time_zero, evaluate_dynamic_regime, reconcile_eligibility

from .tools_methods_w6 import Probability
from .tools_w6_common import Column, Covariates, Spec, TableParams, interval, read, require, rounded, tool


class Regime(Spec):
    outcome: Column
    recommended: Column
    covariates: Covariates
    ci_level: Probability = 0.95


class Trial(Spec):
    inclusions: list[Column] = Field(default_factory=list, max_length=20)
    exclusions: list[Column] = Field(default_factory=list, max_length=20)
    time_zero: Column
    event_time: Column
    treatment: Column
    known_at_zero: Column
    treatment_time: Column | None = None
    grace_period_days: float = Field(default=0, ge=0, allow_inf_nan=False)
    regime: Regime | None = None


def _trial(params, ctx):
    from .tools_methods import _binary, _check_binary_terms
    s = params.model
    columns = [*s.inclusions, *s.exclusions, s.time_zero, s.event_time, s.treatment, s.known_at_zero]
    if s.treatment_time:
        columns.append(s.treatment_time)
    if s.regime:
        columns.extend([s.regime.outcome, s.regime.recommended, *s.regime.covariates])
    rows = read(params, ctx, columns)
    eligibility = reconcile_eligibility(
        rows, inclusions={column: rows[column] for column in s.inclusions},
        exclusions={column: rows[column] for column in s.exclusions},
    )
    selected = rows.iloc[list(eligibility.analysis_positions)]
    require(ctx, len(selected))
    time_zero = check_time_zero(
        selected, time_zero_col=s.time_zero, event_time_col=s.event_time, group_col=s.treatment,
        group_known_at_time_zero=selected[s.known_at_zero], treatment_time_col=s.treatment_time,
        grace_period_days=s.grace_period_days,
    )
    data = {
        **rounded(ctx, n=time_zero.n), "grace_period_days": time_zero.grace_period_days,
        "eligibility": {f"step_{i}": {"kind": step.kind, **rounded(ctx, removed_n=step.n_removed)}
                        for i, step in enumerate(eligibility.steps, 1)},
        "claim_ceiling": time_zero.evidence_ceiling,
    }
    if s.regime:
        o = s.regime
        observed, recommended = selected[s.treatment], selected[o.recommended]
        treated = _binary(observed)
        adhered = int(observed.eq(recommended).sum())
        require(ctx, treated, len(observed) - treated, adhered, len(observed) - adhered)
        _check_binary_terms(selected, [o.outcome, *o.covariates], ctx)
        effect = evaluate_dynamic_regime(selected[o.covariates], observed, selected[o.outcome], recommended,
                                         ci_level=o.ci_level)
        data["regime"] = interval(effect.value, effect.ci_low, effect.ci_high, se=effect.se, ess=effect.ess,
                                  **rounded(ctx, adherent_n=effect.n_adherent))
    return "Reconciled trial eligibility and audited time zero.", data


TOOLS = (tool("target_trial", "Audit target trial eligibility and time zero with an optional fixed regime.",
              TableParams[Trial], _trial),)
