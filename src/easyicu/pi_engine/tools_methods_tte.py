import pyarrow.parquet as pq
from pydantic import Field, computed_field

from easyicu.research_agent.contracts import target_trial_design as design
from easyicu.research_agent.methods import clone_censor_weight as ccw

from . import receipts, tools_w6_common as shared
from .contracts import Estimate, ResultTable as Table
from .tools_data import LANDMARK_HOURS_METADATA as LANDMARK, _public_count
from .tools_results import _open_artifact

DEFINITION = "tte_ccw_initiate_vs_defer@1"
METHOD = "Initiate by grace vs defer through grace. Stabilized untruncated IPC weights."
REFERENCES = "Hernán 2018 BMJ k182 and Hernán and Robins 2016 AJE kwv254."
ROLES = ("onset_hours", "death_hours", "icu_exit_hours", "endpoint_observed")


class CloneCensorWeightSpec(shared.Spec):
    stay_id: shared.Column
    group_id: shared.Column | None = None
    onset_hours: shared.Column
    death_hours: shared.Column
    icu_exit_hours: shared.Column
    endpoint_observed: shared.Column
    covariates: shared.Covariates
    inclusions: list[shared.Column] = Field(default_factory=list, max_length=20)
    exclusions: list[shared.Column] = Field(default_factory=list, max_length=20)
    time_zero_hours: int | None = None
    grace_period_hours: int
    horizon_hours: int
    bootstrap_resamples: int = Field(0, ge=0, le=1000)
    seed: int = Field(0, ge=0)

    @computed_field
    def analysis_definition(self) -> str:
        return f"{DEFINITION}. {METHOD} {REFERENCES}"


def _clone_censor_weight(params, ctx):
    from . import tools_methods as methods

    spec = params.model
    reader = getattr(receipts, "read_population_context", lambda *_: None)
    bound = getattr(reader(ctx, params.table_path), "landmark", None)
    with _open_artifact(ctx.workspace, params.table_path) as handle:
        raw = (pq.read_schema(handle).metadata or {}).get(LANDMARK)
    landmark = float(raw) if raw is not None else None
    times = {spec.time_zero_hours, getattr(bound, "hours", None), landmark} - {None}
    if len(times) != 1 or not float(next(iter(times))).is_integer():
        raise methods._RiskSetMismatch("time_zero_hours must match the landmark.")
    zero = int(times.pop())
    risk = methods._RiskSetSpec(landmark_hours=landmark)
    roles = {role: getattr(spec, role) for role in ROLES}
    cols = [*roles.values(), *spec.inclusions, *spec.exclusions, *spec.covariates]
    keys = list(dict.fromkeys(filter(None, (spec.stay_id, spec.group_id))))
    frame = methods._read(params, ctx, cols, private=keys, risk_set=risk)
    include = dict(frame[spec.inclusions].items())
    exclude = dict(frame[spec.exclusions].items())
    flow = ccw.reconcile_eligibility(frame, inclusions=include, exclusions=exclude)
    rows = frame.take(flow.analysis_positions)
    inputs = {role: rows[col] for role, col in roles.items()}
    inputs["group_ids"] = rows.get(spec.group_id)
    inputs["onset_window_hours"] = (0, spec.horizon_hours)
    inputs.update(covariates=rows[spec.covariates], covariate_names=spec.covariates)
    timing = ccw.TrialTiming(zero, spec.grace_period_hours, spec.horizon_hours)
    stays = ccw.trial_stays(stay_ids=rows[spec.stay_id], **inputs)
    fit = ccw.estimate_clone_censor_weight(stays, timing)
    minimum = design.TARGET_TRIAL_STOP_THRESHOLDS["min_eligible_stays"]
    events = min(a.n_events for a in fit.arms.values())
    if fit.eligible.n < minimum or not methods._supported(fit.eligible.n, ctx, events):
        raise methods._small_cell()
    ci = ccw.EffectIntervals({}, None, None)
    if spec.bootstrap_resamples:
        boot = ccw.bootstrap_clone_censor_weight
        ci = boot(fit, resamples=spec.bootstrap_resamples, seed=spec.seed).intervals
    effects = {f"risk_{key}": (a.risk, ci.risk.get(key)) for key, a in fit.arms.items()}
    for key in ("risk_difference", "risk_ratio"):
        effects[key] = getattr(fit, key), getattr(ci, key)
    estimates = []
    for label, (point, interval) in effects.items():
        low, high = interval or (None, None)
        stats = dict(estimate=point, ci_low=low, ci_high=high, method=DEFINITION)
        estimates.append(Estimate(id=label, label=label, measure=label, **stats))
    steps = (*flow.steps, *fit.eligibility.steps)
    rows = [[s.name, _public_count(s.n_removed, ctx)] for s in steps]
    table = Table(id="ccw", title="Trial flow", columns=["step", "excluded"], rows=rows)
    info = dict(references=REFERENCES, evidence_ceiling=fit.evidence_ceiling)
    return methods._result(METHOD, estimates, [table], time_zero_hours=zero, **info)


def ccw_tool(tool):
    params = shared.TableParams[CloneCensorWeightSpec]
    return tool("clone_censor_weight", METHOD, params, _clone_censor_weight)
