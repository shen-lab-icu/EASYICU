"""Workspace adapters for survival, multiplicity, prediction and point causal methods."""

from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field, model_validator

from easyicu.research_agent.contracts.prediction_validation import BootstrapSpec, PredictionValidationSpec
from easyicu.research_agent.execution.runners.prediction_model_executor import _bootstrap_pipeline_validation
from easyicu.research_agent.methods import competing_risks, decision_curve, delong_auc, doubly_robust, gformula, rmst
from easyicu.research_agent.methods.gray_test import gray_test
from easyicu.research_agent.methods.multiple_testing import build_multiple_testing_report
from easyicu.research_agent.methods.prediction_validation import evaluate_binary_predictions

from . import methods_fairness as _fair
from .contracts import ToolResult
from .guard import _CifGrid
from .tools_w6_common import (
    Column,
    Covariates,
    Level,
    Spec,
    TableParams,
    coefficients,
    interval,
    invalid,
    read,
    require,
    rounded,
    tool,
)


PositiveTime = Annotated[float, Field(gt=0, allow_inf_nan=False)]
CifTime = Annotated[PositiveTime, Field(strict=True)]
Probability = Annotated[float, Field(gt=0, lt=1)]
Replicates = Annotated[int, Field(ge=10, le=2000, strict=True)]
Seed = Annotated[int, Field(ge=0, le=4294967295, strict=True)]


class Survival(Spec):
    duration: Column
    event: Column
    group_by: Column
    group_levels: tuple[Level, Level]


class Competing(Survival):
    event_of_interest: Literal[1, 2] = 1
    evaluation_times: list[CifTime] = Field(min_length=1, max_length=24)
    difference_time: CifTime
    bootstrap_replicates: Replicates = 1000
    covariates: Covariates | None = None
    seed: Seed = 0

    @model_validator(mode="after")
    def ordered(self):
        if sorted(set(self.evaluation_times)) != self.evaluation_times:
            raise ValueError("evaluation_times must be strictly increasing")
        return self


class RestrictedMean(Survival):
    tau: PositiveTime


def _survival(params, ctx, covariates=()):
    from .tools_methods import _complete, _group_labels
    s = params.model
    numeric = [s.duration, s.event, *covariates]
    rows = _complete(read(params, ctx, [*numeric, s.group_by]), numeric)
    rows = rows.dropna(subset=[s.group_by])
    groups = _group_labels(rows[s.group_by], s.group_levels)
    return rows, rows[s.duration], rows[s.event], groups


def _competing(params, ctx):
    from .tools_methods import _check_binary_terms
    s = params.model
    column = s.duration.lower()
    days = column in {"los_icu", "los_hosp"} or column.endswith("_days")
    curve = _CifGrid("days" if days else "hours")
    grid = sorted({*s.evaluation_times, s.difference_time})
    if not all(map(curve.on_lattice, grid)):
        return invalid("model", "CIF times must lie on the integer lattice")
    rows, duration, event, groups = _survival(params, ctx, s.covariates or ())
    if not event.isin([0, 1, 2]).all():
        raise ValueError("competing risk event codes")
    _check_binary_terms(rows, s.covariates or (), ctx)
    times = curve.supported_times(grid, duration, event, groups, ctx, require)
    for group in ("group_1", "group_2"):
        mask = groups.eq(group)
        d, e = duration[mask], event[mask]
        cif = competing_risks.estimate_cif(d, e, s.event_of_interest, s.evaluation_times, s.seed)
        if not times or cif.times != tuple(s.evaluation_times):
            return ToolResult(status="ok", summary="", data={"cif": "withheld"})
        curve[group] = {
            f"time_{i}": {"time": time, "estimate": round(value, 8)}
            for i, (time, value) in enumerate(zip(cif.times, cif.cif, strict=True), 1)
            if time in times
        }
    comparison = competing_risks.cif_difference(
        duration, event, groups, s.event_of_interest, s.difference_time,
        n_bootstrap=s.bootstrap_replicates, random_state=s.seed,
    )
    test = gray_test(duration, event, groups, event_of_interest=s.event_of_interest)
    data = {
        **rounded(ctx, n=len(rows)), "cif": curve,
        "difference": interval(comparison.diff, comparison.ci_low, comparison.ci_high, time=comparison.time),
        "gray": {"statistic": test.statistic, "df": test.df, "p_value": test.p_value},
        "claim_ceiling": "analysis_only",
    }
    if s.difference_time not in times:
        del data["difference"]
    if s.covariates:
        recoded = event.map({0: 0, s.event_of_interest: 1, 3 - s.event_of_interest: 2})
        fitted = competing_risks.fit_fine_gray(
            rows.assign(**{s.event: recoded}), duration_col=s.duration, event_col=s.event, covariates=s.covariates,
        )
        data["fine_gray"] = coefficients(fitted.estimates, "Fine Gray")
    return "Computed cumulative incidence and between group competing risk comparisons.", data


def _rmst(params, ctx):
    from .tools_methods import _binary
    s = params.model
    rows, duration, event, groups = _survival(params, ctx)
    _binary(event)
    estimates = {}
    for group in ("group_1", "group_2"):
        mask = groups.eq(group)
        d, e = duration[mask], event[mask]
        require(ctx, int(d.ge(s.tau).sum()), int((d.le(s.tau) & e.eq(1)).sum()))
        fit = rmst.rmst(d, e, s.tau)
        estimates[group] = interval(fit.rmst, fit.ci_low, fit.ci_high, **rounded(ctx, n=len(d)))
    diff = rmst.rmst_difference(duration, event, groups, s.tau)
    return "Computed restricted mean survival and its between group difference.", {
        **rounded(ctx, n=len(rows)), "tau": s.tau, "groups": estimates,
        "difference": interval(diff["diff"], *diff["ci"], p_value=diff["p_value"]),
    }


class Hypothesis(Spec):
    p_value: Annotated[float, Field(ge=0, le=1)]
    family: Column
    role: Literal["hypothesis", "diagnostic", "quality_control", "covariate"] = "hypothesis"


class Multiplicity(Spec):
    tests: list[Hypothesis] = Field(min_length=1, max_length=250, description="Precomputed aggregate hypothesis tests")
    alpha: Probability = 0.05


def _multiplicity(params, ctx):
    rows = [{
        "p_value": item.p_value, "multiplicity_family_id": item.family,
        "hypothesis_id": f"hypothesis_{i}", "analysis_role": item.role,
        "term_role": "covariate" if item.role == "covariate" else "exposure",
    } for i, item in enumerate(params.tests, 1)]
    with TemporaryDirectory(prefix="pi-multiplicity-", dir=ctx.workspace) as directory:
        root = Path(directory)
        evidence = root / "evidence"
        evidence.mkdir()
        path = evidence / "tests.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        evidence_record = SimpleNamespace(
            evidence_id="hypotheses", kind="table", relative_path=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
        )
        report = build_multiple_testing_report(evidence_records=[evidence_record], run_dir=root, alpha=params.alpha)
    if not report.records:
        raise ValueError("no hypothesis family")
    family_numbers = {value: f"family_{i}" for i, value in enumerate(report.family_ids, 1)}
    return "Adjusted declared hypothesis probabilities within each family.", {
        "alpha": report.alpha, "hypotheses": {
            f"hypothesis_{item.row_index + 1}": {
                "family": family_numbers[item.family_id], "p_value": item.p_value, "bh": bh, "bonferroni": bon,
            }
            for item, bh, bon in zip(report.records, report.bh_adjusted, report.bonferroni_adjusted, strict=True)
        },
    }


class Delong(Spec):
    outcome: Column
    score: Column
    paired_score: Column | None = None
    alpha: Probability = 0.05


class DecisionCurve(Spec):
    outcome: Column
    probability: Column
    thresholds: list[Probability] = Field(min_length=1, max_length=40)


def _score_rows(params, ctx, *columns):
    from .tools_methods import _binary, _check_binary_terms, _complete
    rows = _complete(read(params, ctx, list(columns)), list(columns))
    events = _binary(rows[columns[0]])
    require(ctx, events, len(rows) - events)
    _check_binary_terms(rows, columns[1:], ctx)
    return rows


def _delong(params, ctx):
    s = params.model
    scores = [s.score, s.paired_score] if s.paired_score else [s.score]
    rows = _score_rows(params, ctx, s.outcome, *scores)
    y, score = rows[s.outcome], rows[s.score]
    result = delong_auc.delong_auc_ci(y, score, alpha=s.alpha)
    data = {**rounded(ctx, n=len(rows)), "alpha": s.alpha,
            "score": interval(result.auc, result.ci_low, result.ci_high, se=result.se)}
    if s.paired_score:
        other = rows[s.paired_score]
        second = delong_auc.delong_auc_ci(y, other, alpha=s.alpha)
        a, b, z, p = delong_auc.delong_test(y, score, other)
        data["other_score"] = interval(second.auc, second.ci_low, second.ci_high, se=second.se)
        data["paired"] = {"estimate": a - b, "z_statistic": z if math.isfinite(z) else None, "p_value": p}
    return "Computed DeLong discrimination estimates.", data


def _decision_curve(params, ctx):
    s = params.model
    rows = _score_rows(params, ctx, s.outcome, s.probability)
    y, proba = rows[s.outcome], rows[s.probability]
    if not proba.between(0, 1).all():
        raise ValueError("probability outside bounds")
    for threshold in s.thresholds:
        require(ctx, *(int(count) for count in pd.crosstab(y, proba.ge(threshold))
                       .reindex(index=[0, 1], columns=[False, True], fill_value=0).to_numpy().flat))
    curve = decision_curve.net_benefit_curve(y, proba, s.thresholds)
    return "Computed net benefit for the model and treatment defaults.", {
        **rounded(ctx, n=len(rows)),
        "thresholds": {f"threshold_{i}": row for i, row in enumerate(curve.to_dict("records"), 1)},
    }


class Optimism(BootstrapSpec):
    covariates: Covariates
    development_split: Column = Field(description="Prespecified development split")


class Prediction(Spec):
    validation: Annotated[PredictionValidationSpec, _fair.VALIDATION]
    optimism: Optimism | None = None
    subgroups: Annotated[tuple[_fair.Axis, ...] | None, _fair.SUBGROUPS] = None
    recalibration: Literal["intercept_only", "logistic"] | None = None

    @model_validator(mode="after")
    def distinct_splits(self):
        if self.optimism:
            s = self.validation
            if self.optimism.development_split == s.evaluation_split:
                raise ValueError("optimism requires a development split distinct from the evaluation split")
            roles = {s.outcome_column, s.probability_column, s.split_column, s.unit_id_column, s.subject_id_column}
            if roles.intersection(self.optimism.covariates) or len(set(self.optimism.covariates)) != len(self.optimism.covariates):
                raise ValueError("optimism covariates must be distinct from all evaluation columns")
        if self.subgroups is not None:
            _fair.check_prediction(self.subgroups, self.validation)
        return self


def _prediction(params, ctx):
    from .tools_methods import _binary, _minimum
    options = params.model
    s = options.validation
    covariates = options.optimism.covariates if options.optimism else []
    if options.subgroups:
        covariates = [*covariates, *(a.column for a in options.subgroups)]
    rows = read(params, ctx, list(dict.fromkeys([s.outcome_column, s.probability_column, s.split_column, *covariates])),
                private=(s.unit_id_column, s.subject_id_column))
    result = evaluate_binary_predictions(rows, s)
    summary = result.summary
    require(ctx, summary.event_n, summary.non_event_n, summary.evaluation_subject_n)
    bins = {}
    for cell in result.calibration_bins:
        support = min(cell.event_n, cell.n - cell.event_n) >= _minimum(ctx)
        bins[f"bin_{cell.bin_index}"] = {
            **rounded(ctx, n=cell.n), "supported": support,
            "mean_predicted_probability": cell.mean_predicted_probability if support else None,
            "observed_event_rate": cell.observed_event_rate if support else None,
        }
    operating = {}
    for i, m in enumerate(result.threshold_metrics, 1):
        counts = {key: getattr(m, key) for key in (
            "true_positive_n", "false_positive_n", "true_negative_n", "false_negative_n",
        )}
        support = min(counts.values()) >= _minimum(ctx)
        operating[f"threshold_{i}"] = {"threshold": m.threshold, "supported": support}
        if support:
            operating[f"threshold_{i}"].update(
                rounded(ctx, **counts), sensitivity=m.sensitivity, specificity=m.specificity,
                positive_predictive_value=m.positive_predictive_value, negative_predictive_value=m.negative_predictive_value,
            )
    data = {
        **rounded(ctx, n=summary.evaluation_n, events=summary.event_n, subject_n=summary.evaluation_subject_n),
        "performance": {key: getattr(summary, key) for key in (
            "auroc", "brier_score", "calibration_status", "calibration_intercept", "calibration_slope",
            "event_rate", "mean_predicted_probability",
        )},
        "bins": bins, "operating_points": operating,
    }
    if options.optimism:
        o = options.optimism
        dev = rows.loc[rows[s.split_column].eq(o.development_split)].reset_index(drop=True)
        outcomes, groups = dev[s.outcome_column], dev[s.subject_id_column]
        require(ctx, _binary(outcomes), int(outcomes.eq(0).sum()), groups.nunique())
        diagnostic = _bootstrap_pipeline_validation(dev, outcomes, groups, tuple(o.covariates), o)
        data["optimism"] = {
            "metrics": diagnostic["metrics"], **rounded(ctx, successful_n=diagnostic["successful_replicates"],
                                                        failed_n=diagnostic["failed_replicates"]),
        }
    if options.subgroups or options.recalibration:
        _fair.extend_prediction(data, rows, options, ctx)
    return "Evaluated discrimination and calibration in the declared split.", data


class Treatment(Spec):
    covariates: Covariates
    treatment: Column
    outcome: Column
    outcome_model: Literal["logistic", "linear"] = "logistic"
    ps_trim: tuple[Probability, Probability] = (0.025, 0.975)
    ci_level: Probability = 0.95
    seed: Seed = 0

    @model_validator(mode="after")
    def ordered_trim(self):
        if self.ps_trim[0] >= self.ps_trim[1]:
            raise ValueError("ps_trim bounds must be increasing")
        return self


class GFormula(Treatment):
    bootstrap_replicates: Replicates = 1000
    require_exchangeability: Literal[True]
    require_correct_specification: Literal[True]


def _treatment(params, ctx, *, continuous=False):
    from .tools_methods import _binary, _check_binary_terms, _complete
    s = params.model
    columns = [s.treatment, s.outcome, *s.covariates]
    rows = _complete(read(params, ctx, columns), columns)
    _binary(rows[s.treatment])
    _check_binary_terms(rows, s.covariates, ctx)
    for value in (0, 1):
        outcome = rows.loc[rows[s.treatment].eq(value), s.outcome]
        require(ctx, len(outcome))
        if not continuous:
            events = _binary(outcome)
            require(ctx, events, len(outcome) - events)
    return rows[s.covariates], rows[s.treatment], rows[s.outcome]


def _aiptw(params, ctx):
    s = params.model
    x, a, y = _treatment(params, ctx)
    diagnostics = doubly_robust.positivity_diagnostics(x, a, ps_trim=s.ps_trim, random_state=s.seed)
    positivity = {
        "ps_mean": diagnostics["ps_mean"], "ps_trim_low": s.ps_trim[0], "ps_trim_high": s.ps_trim[1],
        **rounded(ctx, n=diagnostics["n"], trimmed_n=diagnostics["n_trimmed"],
                  hard_violation_n=diagnostics["n_hard_violations"]),
    }
    try:
        result = doubly_robust.aiptw_ate(x, a, y, ps_trim=s.ps_trim, random_state=s.seed,
                                       outcome_model=s.outcome_model, ci_level=s.ci_level)
    except doubly_robust.DoublyRobustError as exc:
        return ToolResult(status="error", summary="The doubly robust estimator refused the declared analysis.",
                          error_code="method_failed", data={"reason": exc.code, "positivity": positivity})
    return "Computed an augmented inverse probability weighted treatment contrast.", {
        "effect": interval(result.ate, result.ci_low, result.ci_high, se=result.se, level=result.ci_level),
        "positivity": positivity, "claim_ceiling": result.evidence_ceiling,
    }


def _gformula(params, ctx):
    s = params.model
    x, a, y = _treatment(params, ctx, continuous=s.outcome_model == "linear")
    result = gformula.gformula_ate(
        x, a, y, ps_trim=s.ps_trim, random_state=s.seed, outcome_model=s.outcome_model, ci_level=s.ci_level,
        n_bootstrap=s.bootstrap_replicates, require_exchangeability=s.require_exchangeability,
        require_correct_specification=s.require_correct_specification,
    )
    return "Computed a standardized treatment contrast and bootstrap interval.", {
        **rounded(ctx, n=result.n, bootstrap_success_n=result.n_successful),
        "effect": interval(result.ate, result.ci_low, result.ci_high, se=result.se, level=result.ci_level),
        "standardized_treated": result.mu1_mean, "standardized_control": result.mu0_mean,
        "claim_ceiling": result.evidence_ceiling,
    }


TOOLS = (
    tool("competing_risks", "Compute CIF curves, Gray's test and optional Fine-Gray.", TableParams[Competing], _competing),
    tool("rmst", "Compute grouped restricted mean survival at tau and its difference.", TableParams[RestrictedMean], _rmst),
    tool("multiple_testing", "Apply BH and Bonferroni to declared aggregate hypothesis families.", Multiplicity, _multiplicity),
    tool("delong_auc", "Compute a DeLong AUROC interval and optional paired test.", TableParams[Delong], _delong),
    tool("decision_curve", "Compute clinical net benefit at declared thresholds.", TableParams[DecisionCurve], _decision_curve),
    tool("prediction_validation", "Binary risk validation, development bootstrap optimism, subgroups and internal recalibration.",
         TableParams[Prediction], _prediction),
    tool("doubly_robust", "Estimate AIPTW with positivity diagnostics.", TableParams[Treatment], _aiptw),
    tool("gformula", "Standardize a point treatment contrast using the parametric g-formula.", TableParams[GFormula], _gformula),
)
