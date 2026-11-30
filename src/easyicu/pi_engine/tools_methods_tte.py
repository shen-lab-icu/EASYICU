from functools import partial
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StrictInt, model_validator
from scipy.special import ndtr
from typing_extensions import TypeAliasType

from easyicu.research_agent.contracts import time_varying_exposure as tve
from easyicu.research_agent.contracts.target_trial_design import TARGET_TRIAL_STOP_THRESHOLDS as STOPS
from easyicu.research_agent.execution.runners.target_trial_executor import _estimates_outside_intervals
from easyicu.research_agent.methods import clone_censor_weight as ccw
from easyicu.research_agent.methods import clone_censor_weight_diagnostics as diagnostics
from easyicu.research_agent.methods.msm import fit_longitudinal_msm
from easyicu.research_agent.planning.cohort_eligibility import cohort_predicates_after_time_zero

from . import tools_w6_common as shared
from .contracts import Estimate, ResultTable, ToolResult
from .receipts import read_analysis
from .tools_data import BuildTableParams, LandmarkHours, _output_names

Column = TypeAliasType("Col", shared.Column)
Hours = Annotated[StrictInt, Field(gt=0)]
Bounds = tuple[FiniteFloat, FiniteFloat]
Lag = Annotated[tve.Lag, Field(ge=1)]
CCW = "tte_ccw_initiate_vs_defer@1"
MSM = "msm_discrete_time_or@1"
CCW_REFS = "Hernán 2018 BMJ k182 and Hernán & Robins 2016 AJE kwv254"
MSM_REF = "Robins JM, Hernán MA, Brumback B, Epidemiology 2000"


class TrialSpec(shared.Spec):
    risk_set: Literal["admission", "landmark"] | None = None
    landmark_hours: LandmarkHours | None = None
    seed: StrictInt = Field(0, ge=0, serialization_alias="random_seed")


class CloneCensorSpec(TrialSpec):
    strategy: Literal["clone_censor"]
    stay_id: Column
    group_id: Column | None = None
    onset_hours: Column
    death_hours: Column
    icu_exit_hours: Column
    endpoint_observed: Column
    covariates: list[Column] = Field(min_length=1, max_length=40)
    inclusions: list[Column] = Field(default_factory=list, max_length=20)
    exclusions: list[Column] = Field(default_factory=list, max_length=20)
    time_zero_hours: StrictInt | None = Field(None, ge=0)
    grace_period_hours: Hours
    horizon_hours: Hours
    onset_window_hours: Bounds
    bootstrap_resamples: StrictInt = Field(0, ge=0, le=1000)

    @model_validator(mode="after")
    def _window(self):
        low, high = self.onset_window_hours
        zero = self.time_zero_hours
        if zero is None:
            zero = self.landmark_hours or ccw.MIN_TIME_ZERO_HOURS
        if not low <= 0 < high or int(zero) != zero:
            raise ValueError("Provide a valid admission-clock onset window and trial timing.")
        ccw.TrialTiming(int(zero), self.grace_period_hours, self.horizon_hours)
        return self


class MSMSpec(TrialSpec):
    strategy: Literal["msm"]
    identity: Column = Field(serialization_alias="identity_column")
    period: Column = Field(serialization_alias="period_column")
    treatment: Column = Field(serialization_alias="treatment_column")
    outcome: Column = Field(serialization_alias="outcome_column")
    confounder_history: tuple[Column, ...] = Field(min_length=1, max_length=24)
    baseline: tuple[Column, ...] = Field((), max_length=24, serialization_alias="baseline_columns")
    treatment_lags: tuple[Lag, ...] = Field((1,), max_length=24)
    confounder_lags: tuple[tve.Lag, ...] = Field((0,), min_length=1, max_length=24)
    intervals: StrictInt = Field(ge=2, le=24)
    interval_hours: FiniteFloat = Field(gt=0)
    censoring_policy: Literal["complete_followup", "stabilized_ipcw"] = "complete_followup"
    censoring: Column | None = Field(None, serialization_alias="censoring_column")
    ps_bounds: Bounds = (0.01, 0.99)
    truncation_quantiles: Bounds | None = None
    assumptions_confirmed: Literal[True]

    @model_validator(mode="after")
    def _validate_kernel(self):
        self.kernel("unspecified")
        return self

    def kernel(self, database):
        options = {"strategy", "risk_set", "landmark_hours", "assumptions_confirmed"}
        args = self.model_dump(by_alias=True, exclude=options)
        args.update(estimator="longitudinal_msm", database=database, n_bootstrap=None)
        args.update(require_exchangeability=True, require_correct_specification=True, require_consistency=True)
        return tve.GMethodSpec(**args)


class TTEParams(shared.Spec):
    table_path: str
    model: Annotated[CloneCensorSpec | MSMSpec, Field(discriminator="strategy")]

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        # The public schema lists all strategy fields. The discriminator validates each branch.
        schema = handler(core_schema)
        model = schema["properties"]["model"]
        fields = {}
        for branch in model["oneOf"]:
            for key, field in handler.resolve_ref_schema(branch)["properties"].items():
                fields[key] = field = dict(field.get("anyOf", [field])[0])
                field.pop("default", None)
                if "prefixItems" in field:
                    field["items"] = field.pop("prefixItems")[0]
        fields["strategy"] = {"enum": ["clone_censor", "msm"], "type": "string"}
        model.clear()
        model.update(type="object", properties=fields, required=["strategy"], additionalProperties=False)
        return schema


def _table(key, title, columns, rows):
    return ResultTable(id=key, title=title, columns=columns.split(), rows=rows)


def _late_eligibility(ctx, params, zero):
    from .discovery_safeguards import _BINDINGS, _events, _table_key

    path = PurePosixPath(params.table_path).as_posix()
    # The build receipt names each column as the table does, window aliases included.
    builds = [row["design"]["columns"] for row in _events(ctx, _BINDINGS)
              if row["event"] == "build" and row["completed"] and row["path"] == _table_key(path)]
    if not builds and (record := read_analysis(ctx)["tables"].get(path)):
        concepts = BuildTableParams.model_validate(record).concepts
        builds = [{n: c.model_dump(mode="json") for c, n in zip(concepts, _output_names(concepts))}]
    if not builds:
        return ()
    variables = []
    for name, col in builds[-1].items():
        if window := col.get("window"):
            label = "icu_admission[{start_hours},{end_hours}]h".format_map(window)
            flag = SimpleNamespace(name=name, role="other", analysis_window=label)
            variables.append(flag)
    spec = params.model
    window = dict(anchor="icu_admission", end_offset_hours=zero)
    return cohort_predicates_after_time_zero(
        SimpleNamespace(variables=variables),
        inclusion=[dict(concept_id=k, time_window=window) for k in spec.inclusions],
        exclusion=[dict(concept_id=k, time_window=window) for k in spec.exclusions],
        time_zero_hours=zero,
    )


def _clone_censor_weight(params, ctx):
    from . import tools_methods as m

    spec = params.model
    names = ("onset_hours", "death_hours", "icu_exit_hours", "endpoint_observed")
    roles = {name: getattr(spec, name) for name in names}
    cols = [*roles.values(), *spec.covariates, *spec.inclusions, *spec.exclusions]
    group = spec.group_id or spec.stay_id
    keys = tuple(dict.fromkeys((spec.stay_id, group)))
    frame, hours = m._read(params, ctx, cols, private=keys, risk_set=spec, return_origin=True)
    zero = hours if hours is not None else spec.time_zero_hours
    if zero is None or int(zero) != zero or spec.time_zero_hours not in (None, zero):
        raise m._RiskSetMismatch("Set time_zero_hours for admission or match the recorded landmark hour.")
    if hours and set(roles.values()) & m._LANDMARK_RELATIVE_CLOCKS:
        raise m._RiskSetMismatch("Clone-censor timing columns must use the admission clock.")
    try:
        timing = ccw.TrialTiming(int(zero), spec.grace_period_hours, spec.horizon_hours)
    except ccw.CloneCensorWeightError:
        raise m._RiskSetMismatch("The recorded origin is incompatible with the declared trial timing.") from None
    try:
        late = _late_eligibility(ctx, params, zero)
    except (KeyError, OSError, TypeError, ValueError):
        late = True
    if late:
        raise m._RiskSetMismatch("Eligibility windows must end by trial time zero.")
    inc, exc = frame[spec.inclusions], frame[spec.exclusions]
    flow = ccw.reconcile_eligibility(frame, inclusions=dict(inc.items()), exclusions=dict(exc.items()))
    rows = frame.take(flow.analysis_positions)
    m._check_binary_terms(rows, spec.covariates, ctx)
    inputs = {name: rows[column] for name, column in roles.items()}
    flag = inputs["endpoint_observed"]
    m._binary(flag)
    inputs.update(endpoint_observed=flag.astype(bool), group_ids=rows[group])
    inputs.update(covariates=rows[spec.covariates], covariate_names=spec.covariates)
    inputs["onset_window_hours"] = spec.onset_window_hours
    stays = ccw.trial_stays(stay_ids=rows[spec.stay_id], **inputs)
    try:
        fit = ccw.estimate_clone_censor_weight(stays, timing)
    except ccw.CloneCensorWeightError as exc:
        if (exc.code, exc.cause) != ("ccw_weight_model_not_estimable", "separation"):
            raise
        methods = "Clone-censor weighting stopped for censoring model separation."
        return ToolResult(
            status="error",
            error_code="not_estimable",
            summary=methods,
            data={"reason": "separation", "tte_methods": methods},
        )
    weights = diagnostics.weight_summaries(fit)
    n = fit.eligible.n
    minimum = max(STOPS["min_events_per_arm"], m._minimum(ctx))
    for arm in fit.arms.values():
        survivors = int(arm.uncensored_at_grace_end.sum()) - arm.n_events
        if min(survivors, arm.n_events, arm.n_followed_past_grace) < minimum:
            raise m._small_cell()
    if n < STOPS["min_eligible_stays"] or any(w.ess < minimum for w in weights):
        raise m._small_cell()
    if (
        fit.initiation_model.events_per_parameter < STOPS["min_initiation_events_per_parameter"]
        or diagnostics.positivity_summary(fit).share_outside > STOPS["max_positivity_outside_share"]
        or any(w.ess_share < STOPS["min_ess_share_of_adherers"] for w in weights)
        or diagnostics.grace_icu_exit_share(fit) > STOPS["max_grace_icu_exit_share"]
    ):
        raise m._MethodError("Clone-censor diagnostics exceed the target-trial stop thresholds.")
    ci = ccw.EffectIntervals({}, None, None)
    if spec.bootstrap_resamples:
        boot = ccw.bootstrap_clone_censor_weight(fit, resamples=spec.bootstrap_resamples, seed=spec.seed)
        if boot.failure_share > STOPS["max_bootstrap_failure_share"] or _estimates_outside_intervals(fit, boot):
            raise m._MethodError("The clone-censor bootstrap is unstable.")
        ci = boot.intervals
    count = partial(m._count, ctx=ctx)
    timing_events = int((fit.eligible.death_hours <= timing.horizon_hours).sum())
    effects = [(f"risk_{k}", "proportion", a.risk, ci.risk.get(k), a.n_events) for k, a in fit.arms.items()]
    effects += [("risk_difference", "RD", fit.risk_difference, ci.risk_difference, timing_events)]
    effects += [("risk_ratio", "RR", fit.risk_ratio, ci.risk_ratio, timing_events)]
    estimates = []
    for key, measure, point, interval, events in effects:
        low, high = interval or (None, None)
        stats = dict(estimate=point, ci_low=low, ci_high=high, n=count(n), events=count(events))
        estimates.append(Estimate(id=key, label=key, measure=measure, method=CCW, **stats))
    steps = (*flow.steps, *fit.eligibility.steps)
    flow_rows = [[s.name, count(s.n_removed), count(s.n_before), count(s.n_remaining)] for s in steps]
    weight_rows = []
    for w in weights:
        arm = fit.arms[w.arm]
        truncated = (*arm.truncation_bounds, arm.risk_truncated) if w.truncated else (None, None, None)
        weight_rows.append([w.arm, w.truncated, count(w.n), w.mean, w.ess, *truncated])
    tables = [_table("ccw", "Ordered eligibility", "step excluded n_before n_remaining", flow_rows)]
    cols = "arm truncated n mean ess lower_cutoff upper_cutoff risk_truncated"
    tables.append(_table("ccw_weights", "Clone-censor weights", cols, weight_rows))
    text = f"{CCW}: initiate versus defer ({CCW_REFS}). Time zero hours: {zero:g}."
    text += " Stabilized, untruncated IPC weights with 1st/99th percentile truncation for sensitivity."
    if fit.icu_exit_model_form == ccw.ICU_EXIT_MODEL_FORMS[2]:
        text += " The sparse ICU-exit model used hour terms only."
    data = dict(time_zero_hours=zero, references=[CCW_REFS], evidence_ceiling=fit.evidence_ceiling)
    return m._result("Clone-censor weighting completed.", estimates, tables, tte_methods=text, **data)


def _msm(params, ctx):
    from . import tools_methods as m

    model = params.model
    spec = model.kernel(ctx.source.get("database") or "unspecified")
    cols = [column for column in spec.required_columns if column != model.identity]
    keys = (model.identity,)
    frame, hours = m._read(params, ctx, cols, private=keys, risk_set=model, return_origin=True)
    n = frame[model.identity].nunique()
    events = int(frame[model.outcome].astype(float).sum())
    cells = frame.groupby(model.period)[model.treatment].agg(["sum", "size"])
    support = [n - events, events]
    support.extend((cells["sum"].min(), (cells["size"] - cells["sum"]).min()))
    if model.censoring:
        eligible = frame.loc[frame[model.outcome].eq(0)]
        censored = eligible.groupby(model.period)[model.censoring].agg(["sum", "size"])
        active = censored.loc[censored["sum"] > 0, "sum"]
        support.extend((active.min(), (censored["size"] - censored["sum"]).min()))
    if any(cell < m._minimum(ctx) for cell in support):
        raise m._small_cell()
    terms = [*model.baseline, *model.confounder_history]
    for _, panel in frame.groupby(model.period):
        m._check_binary_terms(panel, terms, ctx)
    try:
        fit = fit_longitudinal_msm(frame, spec)
    except tve.GMethodError as exc:
        raise m._MethodError(
            "The declared method could not run on the workspace table; see data.",
            error_class=m.exception_label(exc),
            cause=exc.code,
        ) from exc
    if fit.diagnostics["weight_ess"].min() < m._minimum(ctx):
        raise m._small_cell()
    count = partial(m._count, ctx=ctx)
    terms = ["treatment", *(f"treatment_lag_{lag}" for lag in model.treatment_lags)]
    effects = fit.estimates.set_index("term").rename(columns={"odds_ratio": "estimate"})
    effects["p_value"] = 2 * ndtr(-(effects["coefficient"] / effects["standard_error"]).abs())
    stats = dict(n=count(n), events=count(events), measure="OR", method=MSM)
    estimates = [Estimate(id=term, label=term, **stats, **effects.loc[term, ['estimate', 'ci_low', 'ci_high', "p_value"]].to_dict()) for term in terms]
    columns = "period n weight_mean weight_min weight_max weight_ess raw_weight_ess censor_model"
    truncation = model.truncation_quantiles
    if truncation:
        columns += " trunc_low trunc_high"
    rows = []
    for row in fit.diagnostics.to_dict("records"):
        row["n"] = count(row["n"])
        rows.append([row[column] for column in columns.split()])
    table = _table("msm_intervals", "MSM interval weight diagnostics", columns, rows)
    text = f"{MSM}: Discrete-time event odds ratios ({MSM_REF}). Time zero hours: {hours or 0:g}."
    text += f" The model used stabilized IPTW, {model.censoring_policy}, within-period truncation {truncation or 'none'}."
    data = dict(landmark_hours=hours, censoring_policy=model.censoring_policy)
    if truncation:
        data["truncation_counts"] = {
            f"interval_{row.period}": {"truncated_n": count(row.truncated_n)}
            for row in fit.diagnostics.itertuples()
        }
    return m._result("Longitudinal MSM completed.", estimates, [table], tte_methods=text, evidence_ceiling="analysis_only",
                     truncation_quantiles=str(truncation or "none"), **data)


def run_tte(params, ctx):
    run = _clone_censor_weight if params.model.strategy == "clone_censor" else _msm
    return run(params, ctx)
