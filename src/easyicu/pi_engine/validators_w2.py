"""Advisory scientific checks for PI aggregate results and declared analysis facts."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator
from functools import partial
from math import inf, isclose, isfinite
from typing import Any, Literal

from pydantic import BaseModel, Field, FiniteFloat, PositiveInt

from easyicu.research_agent import icu_rules
from easyicu.research_agent.concept_availability import normalize_database_name
from easyicu.research_agent.audits.manuscript_claims import (
    registered_prediction_metric_id,
)
from easyicu.research_agent.contracts.effect_scale import describe_effect_scale
from easyicu.research_agent.contracts.exposure_group_rules import (
    ExposureGroupPartitionError,
    GroupInterval,
    partition_intervals,
)
from easyicu.research_agent.contracts.manuscript_sentence_context import (
    SENTENCE_CITATIONS_RE,
    manuscript_regions,
    prose_sentences,
)
from easyicu.research_agent.contracts.table_one import _NOT_TESTABLE, _TESTS
from easyicu.research_agent.methods.table_one import (
    standardized_difference_from_moments,
)
from easyicu.research_agent.review.causal_audit import _disclaimed
from easyicu.research_agent.reporting.robustness_consistency import (
    Tier,
    classify_variant,
)
from easyicu.research_agent.robustness.panel import RobustnessPanelRow

from . import validators_epi_rigor as _epi
from .contracts import (
    Estimate,
    ResultsDocument,
    ResultTable,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from .receipts import read_analysis
from .receipts import read_receipt
from .validator_rules import read_rule
from .validators import (
    _RESULTS,
    _Finding,
    _NoParams,
    _feedback,
    _finding,
    _manuscript_sources,
    _manuscript_unavailable,
    _read_results,
    _results_unreadable,
    _text,
)
from .validators_time_anchor import normalize_anchor, time_anchor_findings


class _Window(_NoParams):
    origin: str = Field(description="Time anchor, using the declared study time-zero label.")
    start_hours: FiniteFloat
    end_hours: FiniteFloat = Field(
        description="Measurement end and first availability (h from origin)."
    )


class _Eligibility(_NoParams):
    key: str | None = None
    available_at_hours: FiniteFloat = Field(
        description="Earliest criterion can be decided, relative to study time zero."
    )


class _Covariate(_NoParams):
    key: str
    role: Literal["baseline", "mediator", "collider", "outcome", "other"]
    window: _Window | None = None


class _TimingParams(_NoParams):
    time_zero: str = Field(
        min_length=1,
        description="Anchor of follow-up or prediction, including any landmark.",
    )
    windows: dict[str, _Window] = Field(
        default_factory=dict,
        description="Windows keyed by result definition. Outcome start is ascertainment start.",
    )
    eligibility: list[_Eligibility] = Field(default_factory=list)
    covariates: list[_Covariate] | None = Field(
        default=None, description="Terms used in the fit. Use [] for an unadjusted fit."
    )
    exposure_components: list[str] = Field(
        default_factory=list,
        description="Constituent keys, including nested components.",
    )
    exposure_assignment: Literal[
        "fixed_at_time_zero", "time_varying", "cloned_grace_period"
    ] = "fixed_at_time_zero"
    prediction: Literal["static", "other"] = "other"
    earliest_followup_end_hours: FiniteFloat | None = Field(
        default=None,
        description="Aggregate earliest observation end in retained stays, from time zero.",
    )


class _TimingCheckParams(_TimingParams):
    time_zero: str = Field(default="", description="Time zero. Omit to check receipts.")
    from_records: bool = False


class _ModelParams(_NoParams):
    primary_estimate_id: str | None = Field(
        default=None, description="Primary result ID (default: first result)"
    )


class _PlausibilityParams(_NoParams):
    parameter_count: int | None = Field(
        default=None, gt=0, description="Fitted parameters excluding intercepts."
    )
    model_parameter_counts: dict[str, PositiveInt] = Field(
        default_factory=dict, description="Parameter counts by model ID."
    )


class _TableOneParams(_ModelParams):
    table_flow_step: str | None = Field(
        default=None,
        description="Recorded cohort flow step explicitly described by a subgroup or landmark Table 1.",
    )


class _CausalParams(_NoParams):
    study_design: Literal["observational", "descriptive", "randomized", "other"] = (
        Field(description="Design of the analysis discussed in the manuscript.")
    )


_Measure = Literal["OR", "RR", "HR", "RD"]


class _EffectParams(_NoParams):
    requested_measures: list[_Measure] = Field(
        default_factory=list,
        min_length=1,
        description="Effect measures explicitly requested by the user.",
    )
    estimate_ids: list[str] = Field(
        default_factory=list,
        description="Results answering the request. Omit to check the first supported fit.",
    )


class _ViabilityParams(_ModelParams):
    predictor_coverage: dict[str, FiniteFloat] | None = Field(
        default=None,
        description="Nonmissing fractions for distinct candidate predictors.",
    )
    exposure_levels: int | None = Field(
        default=None, ge=0, description="Observed distinct nonmissing exposure levels."
    )
    outcome_levels: int | None = Field(
        default=None, ge=0, description="Observed distinct nonmissing outcome levels."
    )


class _SourceParams(_NoParams):
    expected_outcome_key: str | None = Field(
        default=None, description="Exact requested primary outcome key or variant."
    )


class _PredictionSplit(_NoParams):
    unit: Literal["patient", "stay", "row", "other"]
    patient_overlap: bool | None = Field(
        default=None,
        description="Aggregate indication of patients shared across splits.",
    )


class _ValidityParams(_NoParams):
    prediction_split: _PredictionSplit | None = Field(
        default=None, description="Split facts for a prediction study."
    )


class _Threshold(_NoParams):
    operator: Literal["<", "<=", ">", ">="]
    cutoff: FiniteFloat


class _GroupingParams(_NoParams):
    exposure_key: str = Field(
        description="Key of the exposure definition with this threshold grouping."
    )
    thresholds: list[_Threshold] = Field(min_length=1, max_length=6)
    otherwise: bool = False
    domain_min: FiniteFloat | None = None
    domain_max: FiniteFloat | None = None


class _VariantClaim(_NoParams):
    estimate_id: str
    tier: Tier
    ci_includes_null: bool


class _RobustnessParams(_ModelParams):
    variants: list[_VariantClaim] = Field(
        default_factory=list,
        description="Declared comparisons for independent variants of the primary estimand.",
    )


def _issue(
    code: str,
    message: str,
    fix: str,
    pointer: str,
    *,
    severity: Literal["error", "warning"] = "warning",
) -> _Finding:
    return _finding(code, message, fix, f"{_RESULTS}#{pointer}", severity=severity)


def _normalized(value: str) -> str:
    return " ".join(re.split(r"[\s_\-]+", _text(value).strip().casefold()))


def _definition_keys(document: ResultsDocument, role: str) -> set[str]:
    return {
        key
        for item in document.definitions
        if item.role == role
        for key in (item.key, item.variant)
        if key
    }


def _valid_window(window: _Window, time_zero: str) -> bool:
    return window.end_hours >= window.start_hours and normalize_anchor(
        window.origin
    ) == normalize_anchor(time_zero)


def _window_issues(window: _Window, time_zero: str, pointer: str) -> Iterator[_Finding]:
    if window.end_hours < window.start_hours:
        yield _issue(
            "invalid_time_window",
            "A declared measurement window runs backwards.",
            "Supply the start and end in chronological order.",
            pointer,
        )
    if normalize_anchor(window.origin) != normalize_anchor(time_zero):
        yield _issue(
            "time_anchor_mismatch",
            "A measurement window uses a different anchor from study time zero.",
            "Translate the measurement window to the declared study time zero.",
            pointer,
        )


def _timing_records(ctx: ToolContext):
    from .discovery_safeguards import latest_protocol

    journal = read_analysis(ctx)
    calls = journal.get("analyses", ())
    args = [c.get("effective_arguments") or c.get("arguments", {}) for c in calls]
    pairs = list(zip(calls, args))
    with_table = ((c, a) for c, a in reversed(pairs) if a.get("table_path"))
    call, active = next(with_table, ({}, {}))
    path = active.get("table_path")
    protocol = latest_protocol(ctx, path=path, call=call)
    path = protocol.method.arguments["table_path"] if protocol else path
    count = call.get("builder_definition_count")
    builds = (journal.get("builder_definitions") or ())[:count]
    build = next((b for b in reversed(builds) if path in (None, b.get("path"))), {})
    if not build:
        lifecycle = (read_receipt(ctx.workspace) or {}).get("tools_called", ())
        recorded_at = call.get("recorded_at") or "\uffff"
        for row in reversed(lifecycle):
            if not isinstance(row, dict) or row.get("tool") != "pe_data_build_table":
                continue
            if "definitions" not in row or path not in (None, row.get("path")):
                continue
            if (row.get("ts") or "") <= recorded_at:
                build = row
                break
    rows = [build, *build.get("definitions", ())]
    rules = next(filter(None, (d.get("population_rules") for d in rows)), {})
    hours = (rules.get("landmark") or {}).get("hours")
    return protocol, build, rules, pairs, hours


def _recorded_timing(doc: ResultsDocument, params: _TimingParams, ctx: ToolContext):
    protocol, build, rules, args, hours = _timing_records(ctx)
    index = protocol.index_time if protocol else None
    loc = "receipts/analysis_calls.json"
    issue = partial(_finding, fix_hint="Align T0.", location=loc, severity="warning")
    if not (rules or build.get("definitions")):
        yield issue(
            "definition_window_unavailable", "Record the analysis table definitions."
        )
        return
    risk_set = "landmark" if hours is not None else "admission"
    if index and index.landmark_hours != hours:
        yield issue("time_anchor_mismatch", "Protocol and build time origins differ.")
    path = build.get("path")
    models = {c.get("tool"): a for c, a in args if a.get("table_path") == path}
    for tool, arguments in models.items():
        model = arguments.get("model") or {}
        if tool == "pe_methods_landmark":
            model = {"risk_set": "admission"}
        elif tool not in ("pe_methods_cox", "pe_methods_logistic"):
            continue
        anchor, landmark = model.get("risk_set"), model.get("landmark_hours")
        if anchor not in (None, risk_set) or landmark not in (None, hours):
            yield issue("time_anchor_mismatch", "Method and build time origins differ.")
            break
    from .validators_cohort_window import cohort_window_issues

    yield from cohort_window_issues(build, rules, protocol)
    cutoff = hours or 0
    criteria = (rules.get("criteria") or {}).values()
    ends = [(c.get("window") or {}).get("end_hours", 0) for c in criteria]
    los_min = rules.get("los_min_hours") or 0
    if rules.get("los_max_hours") is not None or max(los_min, *ends, 0) > cutoff:
        yield issue("post_time_zero_eligibility", "Eligibility extends past entry.")
    outcomes = _definition_keys(doc, "outcome")
    if any(c.get("key") in outcomes for c in criteria):
        yield issue("outcome_based_eligibility", "Eligibility uses the outcome.")
    exposures = _definition_keys(doc, "exposure")
    predictors = exposures | _definition_keys(doc, "covariate")
    for row in build.get("definitions", ()):
        window, key = row.get("window"), row.get("key")
        if not isinstance(window, dict) or window.get("end_hours", 0) <= cutoff:
            continue
        if key in exposures and params.exposure_assignment == "fixed_at_time_zero":
            yield issue("post_time_zero_exposure", "Exposure extends past entry.")
        if key in predictors and params.prediction == "static":
            yield issue("post_prediction_time_feature", "Predictor extends past entry.")


def _timing(
    document: ResultsDocument, params: _TimingCheckParams, ctx: ToolContext
) -> Iterator[_Finding]:
    yield from time_anchor_findings(document, params)
    if params.from_records or not params.time_zero:
        try:
            yield from _recorded_timing(document, params, ctx)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            yield _issue("invalid_timing_records", "Invalid receipts.", "Verify.", "")
        return
    outcome_keys = _definition_keys(document, "outcome")
    if not _definition_keys(document, "exposure") and not outcome_keys:
        yield _issue(
            "definition_window_unavailable",
            "No exposure or outcome definitions supply a measurement window.",
            "Record the time-anchored definitions used by the analysis.",
            "/definitions",
        )
    for index, definition in enumerate(document.definitions):
        if definition.role not in {"exposure", "outcome"}:
            continue
        pointer = f"/definitions/{index}"
        window = params.windows.get(definition.variant or "") or params.windows.get(
            definition.key
        )
        if window is None:
            yield _issue(
                "definition_window_unavailable",
                "The definition has no declared measurement window.",
                "Provide the window used by this definition, relative to study time zero.",
                pointer,
            )
            continue
        yield from _window_issues(window, params.time_zero, pointer)
        if (
            definition.role == "exposure"
            and _valid_window(window, params.time_zero)
            and params.exposure_assignment == "fixed_at_time_zero"
            and window.end_hours > 0
        ):
            yield _issue(
                "post_time_zero_exposure",
                "Fixed exposure assignment uses information after time zero.",
                "Align follow-up to exposure availability or use a design that models changing exposure.",
                pointer,
            )
    for rule in params.eligibility:
        if rule.available_at_hours > 0:
            yield _issue(
                "post_time_zero_eligibility",
                "A cohort criterion depends on information after time zero.",
                "Use eligibility knowable at entry or re-define entry with an explicit landmark.",
                "/cohort_flow",
            )
        if rule.key in outcome_keys:
            yield _issue(
                "outcome_based_eligibility",
                "Cohort membership conditions on the study outcome.",
                "Define entry eligibility independently of the subsequent outcome.",
                "/cohort_flow",
            )
    if (
        params.prediction == "static"
        and params.earliest_followup_end_hours is not None
        and params.earliest_followup_end_hours < 0
    ):
        yield _issue(
            "prediction_risk_set_precedes_entry",
            "The static prediction cohort includes follow-up ending before entry.",
            "Build the risk set from stays still under observation at prediction time.",
            "/cohort_flow",
        )


def _adjustment(
    document: ResultsDocument, params: _TimingParams, _ctx: ToolContext
) -> Iterator[_Finding]:
    outcome_keys = _definition_keys(document, "outcome")
    outcome_starts = [
        window.start_hours
        for key, window in params.windows.items()
        if key in outcome_keys and _valid_window(window, params.time_zero)
    ]
    outcome_start = min(outcome_starts, default=None)
    definitions = {
        key: f"/definitions/{index}"
        for index, item in enumerate(document.definitions)
        for key in (item.key, item.variant)
        if key
    }
    covariates = params.covariates
    if covariates is None and _definition_keys(document, "covariate"):
        yield _issue(
            "adjustment_inputs_unavailable",
            "The fitted terms and their timing were not supplied.",
            "Supply the terms, their scientific roles and measurement windows.",
            "/definitions",
        )
    covs, parts = [t.key for t in covariates or ()], set()
    variants = [
        (d.key, d.variant)
        for d in document.definitions
        if d.role == "covariate" and d.key in covs and d.variant
    ]
    candidates = [*covs, *(variant for _, variant in variants)]
    for i, item in enumerate(document.definitions):
        if item.role != "exposure":
            continue
        exps = [k for k in dict.fromkeys((item.key, item.variant)) if k]
        hits = {c for k in exps for c in icu_rules.detect_overadjustment(k, candidates)}
        if hits:
            parts.update(hits.intersection(covs))
            parts.update(key for key, variant in variants if variant in hits)
        elif not params.exposure_components and any(
            icu_rules.overadjustment_caution(k, covs) for k in exps
        ):
            yield _issue(
                "composite_exposure_unverified",
                "Composite exposure constituents could not be verified.",
                "Record the exposure constituents and compare them with the adjustment terms.",
                f"/definitions/{i}",
            )
    for term in covariates or ():
        pointer = definitions.get(term.key, "/definitions")
        if term.key in outcome_keys:
            yield _issue(
                "outcome_feature_leakage",
                "The feature is the registered study outcome.",
                "Remove the outcome from predictors and adjustment terms.",
                pointer,
            )
        elif term.role == "outcome":
            yield _issue(
                "outcome_concept_leakage",
                "An outcome concept is used as a feature.",
                "Use only features available without observing an outcome.",
                pointer,
            )
        if term.role == "mediator":
            yield _issue(
                "mediator_adjustment",
                "Adjustment includes a mediator.",
                "Revisit the estimand and reserve adjustment for a justified set of covariates.",
                pointer,
            )
        if term.role == "collider":
            yield _issue(
                "collider_adjustment",
                "Adjustment includes a collider.",
                "Remove the collider from the adjustment set.",
                pointer,
            )
        if term.key in params.exposure_components or term.key in parts:
            yield _issue(
                "exposure_component_adjustment",
                "Adjustment includes part of the exposure definition.",
                "Remove exposure constituents from the adjustment set or redefine the estimand.",
                pointer,
            )
        window = term.window
        if window is None or outcome_start is None:
            yield _issue(
                "feature_window_unavailable",
                "Feature or outcome timing is unavailable for a leakage check.",
                "Supply the feature measurement window and the outcome ascertainment start.",
                pointer,
            )
        if window is None:
            continue
        yield from _window_issues(window, params.time_zero, pointer)
        if not _valid_window(window, params.time_zero):
            continue
        if outcome_start is not None and (
            window.end_hours > outcome_start or window.start_hours >= outcome_start
        ):
            yield _issue(
                "outcome_window_leakage",
                "A feature draws on information at or after outcome ascertainment starts.",
                "Use a feature window that ends before ascertainment begins.",
                pointer,
            )
        if params.prediction == "static" and window.end_hours > 0:
            yield _issue(
                "post_prediction_time_feature",
                "A static predictor is unavailable at prediction time.",
                "End predictor measurements at or before the declared prediction time.",
                pointer,
            )
    yield from _epi.post_treatment_findings(document, params, _valid_window)


_MEASURES = {
    "or": "OR",
    "odds ratio": "OR",
    "adjusted odds ratio": "OR",
    "aor": "OR",
    "rr": "RR",
    "risk ratio": "RR",
    "relative risk": "RR",
    "adjusted risk ratio": "RR",
    "arr": "RR",
    "hr": "HR",
    "hazard ratio": "HR",
    "adjusted hazard ratio": "HR",
    "ahr": "HR",
    "rd": "RD",
    "risk difference": "RD",
    "absolute risk difference": "RD",
}
_PROPORTIONS = {
    "proportion",
    "risk",
    "probability",
    "survival probability",
    "event rate",
    "prevalence",
}
_PERCENTAGES = {"percent", "percentage", "%"}
_OBSERVED_RATES = {
    "observed prevalence",
    "observed proportion",
    "crude prevalence",
    "crude proportion",
}


def _measure(estimate: Estimate | str) -> str:
    name = _normalized(estimate.measure if isinstance(estimate, Estimate) else estimate)
    return _MEASURES.get(name, name)


def _reported(document: ResultsDocument) -> Iterator[tuple[int, Estimate]]:
    return (
        (index, item) for index, item in enumerate(document.estimates) if item.supported
    )


def _primary(
    document: ResultsDocument, estimate_id: str | None
) -> tuple[int, Estimate] | None:
    return next(
        (
            (index, estimate)
            for index, estimate in _reported(document)
            if estimate_id is None or estimate.id == estimate_id
        ),
        None,
    )


def _count_range(count: int, increment: int) -> tuple[int, int]:
    if count % increment:
        return count, count
    return max(0, count - increment // 2), count + increment - 1 - increment // 2


def _observed_rate_disagrees(
    item: Estimate, measure: str, increment: int, tolerance: float
) -> bool:
    if (
        _normalized(item.method) not in _OBSERVED_RATES
        or item.estimate is None
        or item.events is None
        or item.n is None
        or not 0 <= item.events <= item.n
        or item.n == 0
        or measure not in _PROPORTIONS | _PERCENTAGES
    ):
        return False
    rate = item.estimate / 100 if measure in _PERCENTAGES else item.estimate
    events_low, events_high = _count_range(item.events, increment)
    n_low, n_high = _count_range(item.n, increment)
    return (
        not events_low / n_high - tolerance
        <= rate
        <= min(1, events_high / max(n_low, 1)) + tolerance
    )


_PCT_S = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%\s*$")


def _rate_scale(name: str) -> str | None:
    k = _normalized(name)
    ex = r"\b(?:attributable|excess|fractional|at risk|relative risk)\b"
    if k in _MEASURES or re.search(ex, k):
        return None
    if "%" in name or set(k.split()) & {"pct", "percent", "percentage"}:
        return "percent"
    f = {"fraction", "prevalence", "probability", "risk", "proportion"}
    return "fraction" if k in _PROPORTIONS or k.rsplit(" ", 1)[-1] in f else None


def _x100(a: float, b: float) -> bool:
    lo, hi = (a, b) if a <= b else (b, a)
    return lo > 0 and isfinite(hi) and abs(hi - 100 * lo) <= max(1e-6, 0.05 * hi)


def _scale_coherence(doc: ResultsDocument) -> Iterator[_Finding]:
    c_sc, fix = "scale_coherence_mismatch", "Align [0, 1] and [0, 100] scales."
    s_re = r"(?:pct|percent\w*|proportion|fraction|prevalence|prob\w*|risk|rate|\s|%)+$"
    rates: list[tuple[float, set[str]]] = []
    for ti, t in enumerate(doc.tables):
        cols = [(_rate_scale(c), re.sub(s_re, "", _normalized(c))) for c in t.columns]
        bad_f = bad_s = False
        for r in [r for r in t.rows if len(r) == len(t.columns)]:
            rk = {_normalized(v) for v in r if isinstance(v, str) and "%" not in v}
            rr: list[tuple[float, str]] = []
            for v, (sc, st) in zip(r, cols):
                if sc == "fraction" and type(v) in (int, float):
                    bad_f |= not (0 <= v <= 1)
                    rr += [(float(v), st)] if 0 <= v <= 1 else []
                elif sc == "percent" and type(v) in (int, float) and isfinite(v):
                    rr.append((v / 100, st))
                elif isinstance(v, str) and (m := _PCT_S.match(v)):
                    rr.append((float(m[1]) / 100, st))
            rates += [(n, (rk or {_normalized(t.id)}) | {s}) for n, s in rr]
            for i, (a, sa) in enumerate(rr):
                for b, sb in rr[i + 1 :]:
                    bad_s |= sa == sb and _x100(a, b)
        if bad_f:
            yield _issue("invalid_proportion", "Bad fraction.", fix, f"/tables/{ti}")
        if bad_s:
            yield _issue(c_sc, "Sibling rates 100x apart.", fix, f"/tables/{ti}")
    seen: list[tuple[float, str, set[str]]] = []
    for i, e in _reported(doc):
        if (sc := _rate_scale(e.measure)) and e.estimate is not None:
            n = e.estimate / 100 if sc == "percent" else e.estimate
            el = _normalized(e.label)
            ks = {_normalized(k) for k in (e.label, e.id, e.endpoint_id) if k}
            ms = [tn for tn, rk in rates if ks & rk]
            ms += [v for v, rl, rk in seen if ks & rk and (el == rl or not (el and rl))]
            if any(_x100(n, t) for t in ms) and all(abs(n - t) > 0.05 * n for t in ms):
                yield _issue(c_sc, "Rate 100x mismatch.", fix, f"/estimates/{i}")
            seen.append((n, el, ks))


def _plausibility(
    document: ResultsDocument, params: _PlausibilityParams, ctx: ToolContext
) -> Iterator[_Finding]:
    yield from _scale_coherence(document)
    tolerance = read_rule("observed_rate_tolerance", skills_dir=ctx.skills_dir)
    events_per_parameter = read_rule("events_per_parameter", skills_dir=ctx.skills_dir)
    native_model_terms: dict[str, set[str]] = defaultdict(set)
    for _, item in _reported(document):
        if item.model_id and (
            _is_cox(item) or _normalized(item.method) in {"logistic", "logit"}
        ):
            native_model_terms[item.model_id].add(item.label)
    epv_reviewed: set[str] = set()
    for index, item in _reported(document):
        pointer = f"/estimates/{index}"
        point, low, high = item.estimate, item.ci_low, item.ci_high
        values = [value for value in (point, low, high) if value is not None]
        measure = _measure(item)
        if any(count is not None and count < 0 for count in (item.n, item.events)):
            yield _issue(
                "negative_result_count",
                "A result has a negative count.",
                "Recompute the model denominator and events from the analytic cohort.",
                pointer,
            )
        if item.events is not None and item.n is not None and item.events > item.n:
            yield _issue(
                "events_exceed_n",
                "A result has more events than observations.",
                "Reconcile the number of affected observations with the model denominator.",
                pointer,
            )
        if low is not None and high is not None:
            if low >= high:
                yield _issue(
                    "invalid_confidence_interval",
                    "The confidence interval is reversed or has zero width.",
                    "Recompute the interval and check the reporting precision.",
                    pointer,
                )
            elif point is not None and not low <= point <= high:
                yield _issue(
                    "estimate_outside_interval",
                    "The point estimate falls outside its confidence interval.",
                    "Use a point estimate and interval from the same fit and scale.",
                    pointer,
                )
        if measure in {"OR", "HR", "RR"} and any(value <= 0 for value in values):
            yield _issue(
                "nonpositive_ratio",
                "A ratio estimate or bound is non-positive.",
                "Check exponentiation and report the ratio and interval on the stated scale.",
                pointer,
            )
        if measure in _PROPORTIONS and any(not 0 <= value <= 1 for value in values):
            yield _issue(
                "invalid_proportion",
                "A proportion or bound is outside the fraction scale.",
                "Use fractions or explicitly report a percentage scale.",
                pointer,
            )
        if measure in _PERCENTAGES and any(not 0 <= value <= 100 for value in values):
            yield _issue(
                "invalid_percentage",
                "A percentage or bound is outside the percentage scale.",
                "Recompute the percentage from its numerator and denominator.",
                pointer,
            )
        if _observed_rate_disagrees(item, measure, ctx.config.round_to, tolerance):
            yield _issue(
                "observed_rate_count_mismatch",
                "The observed rate conflicts with its aggregate counts.",
                "Reconcile the rate, its declared units and the cohort counts.",
                pointer,
            )
        if item.p_value is not None and not 0 <= item.p_value <= 1:
            yield _issue(
                "invalid_p_value",
                "A p-value falls outside its probability range.",
                "Record a valid p-value from the fitted model.",
                f"{pointer}/p_value",
            )
        parameters = (
            params.model_parameter_counts.get(item.model_id or "")
            or params.parameter_count
            or len(native_model_terms.get(item.model_id or "", ()))
        )
        if (
            parameters > 0
            and item.events is not None
            and 0 <= item.events < events_per_parameter * parameters
            and (item.n is None or item.events <= item.n)
            and (item.model_id is None or item.model_id not in epv_reviewed)
        ):
            yield _issue(
                "low_events_per_variable",
                "Event support per fitted parameter is low.",
                "Review model complexity, precision and the need for penalization.",
                pointer,
            )
            if item.model_id is not None:
                epv_reviewed.add(item.model_id)
    yield from _statistical_plausibility(document)


_DOMAINS = (
    ({"auroc", "auc", "c statistic"}, "invalid_auroc", 0.5, 1.0, 0.0, 1.0),
    ({"brier", "brier score"}, "invalid_brier_score", 0.0, 0.5, 0.0, 1.0),
    ({"calibration slope"}, "invalid_calibration_slope", 0.5, 2.0, -1e300, 1e300),
)


def _gcell(v: Any, allow_int: bool) -> str:
    if isinstance(v, str):
        return _normalized(v)
    ok = type(v) is int or (type(v) is float and isfinite(v) and v.is_integer())
    return str(int(v)) if allow_int and ok else ""


def _statistical_plausibility(doc: ResultsDocument) -> Iterator[_Finding]:
    for i, e in _reported(doc):
        m, pt = _measure(e), e.estimate
        vs = [v for v in (e.ci_low, e.ci_high) if v is not None]
        for ks, c, lo, hi, vl, vh in _DOMAINS:
            ok = pt is not None and lo <= pt <= hi and all(vl <= v <= vh for v in vs)
            if m in ks and not ok:
                yield _issue(c, f"{m} out of range.", "Check scale.", f"/estimates/{i}")
    sz_c = {"n", "count", "size", "pct", "percent", "percentage", "proportion"}
    cc, num = {"n", "count", "size"}, (int, float)
    part = re.compile(r"\b(?:cluster|phenotype|trajectory)")
    cpre = re.compile(r"\b(?:cluster|phenotype)")
    tcol = re.compile(r"\b(time(point)?|hour|day|week|month|window|visit|period)s?\b")
    scol = re.compile(r"\b(?:mean|sd|median|iqr|se|ci|rate)\b")
    for ti, t in enumerate(doc.tables):
        cols = [_normalized(c) for c in t.columns]
        cs = [j for j, c in enumerate(cols) if c in sz_c]
        rs = [r for r in t.rows if len(r) == len(cols)]
        if not cs or "variable" in cols:
            continue
        ok_n = [(sum(type(r[j]) in num for r in rs), cols[j] in cc, -j) for j in cs]
        sz = -max(ok_n)[2]
        gs = [j for j, c in enumerate(cols) if c not in sz_c]
        lbl = " ".join(r[j] for r in rs for j in gs if isinstance(r[j], str))
        blob = _normalized(f"{t.id} {t.title} {' '.join(cols)} {lbl}")
        if not part.search(blob):
            continue
        sv = {j: {s for r in rs if (s := _gcell(r[j], False))} for j in gs}
        nc = {j for j in gs if not cpre.search(cols[j].rsplit(" ", 1)[-1])}
        tc = {j for j in nc if tcol.search(cols[j])}
        ts = tc | {j for j in nc if scol.search(cols[j])}
        pc = {j for j in gs if any(part.search(s) for s in (cols[j], *sv[j]))} - ts
        cv = {j: {s for r in rs if (s := _gcell(r[j], j in pc))} for j in gs}
        vgs = [j for j in gs if len(cv[j]) > 1 and cv[j] - _OVERALL]
        ov_c = any(cv[j] and not (cv[j] - _OVERALL) for j in gs)
        p_ov = any(cv[j] for j in pc) and not any(cv[j] - _OVERALL for j in pc)
        t_ov = not pc and ov_c and bool(tc & set(vgs)) and set(vgs) <= ts
        if rs and len(rs) == len(t.rows) and (p_ov or t_ov):
            continue
        kept = []
        for r in rs:
            ls = {s for j in (vgs or gs) if (s := _gcell(r[j], j in pc))}
            if not (ls & _OVERALL if (vgs or not pc) else ls and ls <= _OVERALL):
                kept.append(r)
        vs = [r[sz] for r in kept]
        if not vs and len(rs) == len(t.rows):
            continue
        ns = [float(v) for v in vs if type(v) in num and 0 <= v < inf]
        ns += [float(m[1]) for v in vs if isinstance(v, str) and (m := _PCT_S.match(v))]
        cp = {j for j in pc if any(cpre.search(s) for s in (cols[j], *sv[j]))}
        pl = [len({s for r in kept if (s := _gcell(r[j], True))}) for j in (cp or pc)]
        bad = len(ns) != len(vs) or len(rs) != len(t.rows) or sum(ns) <= 0
        if bad or (pl and max(pl) < 2) or len(ns) < 2 or min(ns) / sum(ns) < 0.01:
            msg = "Degenerate cluster partition (<2 groups or <1% cluster)."
            fix = "Disclose cluster size imbalance rather than claiming separated subphenotypes."
            yield _issue("degenerate_cluster_partition", msg, fix, f"/tables/{ti}")


def _column_rows(table: ResultTable, *columns: str) -> Iterator[list[Any]]:
    names = [_normalized(name) for name in table.columns]
    if not all(name in names for name in columns):
        return
    positions = [names.index(name) for name in columns]
    for row in table.rows:
        if len(row) == len(names):
            yield [row[index] for index in positions]


def _group_counts(table: ResultTable) -> dict[str, int | None]:
    counts = {}
    for group, value in _column_rows(table, "group", "n"):
        if isinstance(group, str):
            key = _normalized(group)
            count = value if type(value) is int and value >= 0 else None
            counts[key] = count if counts.get(key, count) == count else None
    return counts


_OVERALL = {"all", "total", "overall", "全部", "总体", "合计"}


def _table_counts(
    table: ResultTable, tables: list[ResultTable]
) -> dict[str, int | None]:
    columns = {_normalized(name) for name in table.columns}
    if "variable" not in columns:
        return _group_counts(table)
    # Native grouped Table 1 has nonmissing n per variable. Its denominator
    # companion is identifiable by matching groups and the describe schema.
    groups = {
        _normalized(group)
        for (group,) in _column_rows(table, "group")
        if isinstance(group, str)
    }
    for candidate in tables:
        if candidate.id == "analysis_groups" and candidate.columns == ["group", "n"]:
            counts = _group_counts(candidate)
            if groups and groups == counts.keys() - _OVERALL:
                return counts
    return {}


def _totals_agree(total: int, group_counts: list[int], increment: int) -> bool:
    delta = abs(total - sum(group_counts))
    if not delta or any(value % increment for value in [total, *group_counts]):
        return delta == 0
    # Independently rounded aggregate counts can differ after summing.
    return delta <= (len(group_counts) + 1) * (increment / 2)


def _table_one_projection_issues(table, counts, ctx):
    if "variable" not in table.columns:
        return
    statuses = _NOT_TESTABLE | _TESTS["none_descriptive_smd_only"]
    statuses.add("not_reported_small_cell")
    tests = set().union(*_TESTS.values()) - statuses
    grouped, inference = defaultdict(list), {}
    pct_columns = [c for c in table.columns if _normalized(c) == "missing pct"]
    for cells in table.rows:
        row = dict(zip(table.columns, cells))
        grouped[row.get("variable"), _normalized(row.get("group", ""))].append(row)
        p, name = row.get("p_value"), row.get("test_name")
        if inference.setdefault(row.get("variable"), (p, name)) != (p, name):
            yield "Table 1 inference must be consistent per variable."
        if p is not None and not (type(p) in (int, float) and 0 <= p <= 1):
            yield "Invalid Table 1 p-value."
        if ("test_name" in table.columns or p is not None) and str(name) not in (
            statuses if p is None else tests
        ):
            yield "Invalid Table 1 test name."
    for (_, group), rows in grouped.items():
        n, missing = rows[0].get("n"), rows[0].get("missing_n")
        if type(missing) is float and missing.is_integer():
            missing = int(missing)
        if any((row.get("n"), row.get("missing_n")) != (n, missing) for row in rows):
            yield "Table 1 group denominators are inconsistent."
        denominator = counts.get(group)
        if denominator is None and type(n) is int and type(missing) is int:
            denominator = n + missing
        numerator = missing if type(missing) is int else n
        step = ctx.config.round_to
        known = [x for x in (denominator, n, missing) if type(x) is int]
        half = step / 2 if step > 1 and not any(x % step for x in known) else 0
        pcts = []
        for pct in (row.get(column) for row in rows for column in pct_columns):
            if pct is None:
                continue
            if type(pct) not in (int, float) or not 0 <= pct <= 100:
                yield "Invalid Table 1 missing percentage."
                continue
            pcts.append(pct)
            if denominator is not None and type(numerator) is int:
                rate = (pct if type(missing) is int else 100 - pct) / 100
                slack = half * (1 + rate) + 1e-10 * denominator
                if denominator <= 0 or abs(rate * denominator - numerator) > slack:
                    yield "Table 1 missing percentage disagrees with the group denominator."
                min_cell = ctx.config.min_cell
                missing_low = pct / 100 * (denominator - half)
                if missing == f"<{min_cell}" and missing_low > min_cell - 1 + 1e-8:
                    yield "Table 1 missing percentage disagrees with suppression."
        if pcts and max(pcts) - min(pcts) > 1e-8:
            yield "Table 1 missing percentages are inconsistent."
        missing = 0 if missing is None and "missing_n" in table.columns else missing
        rows.sort(key=lambda row: str(row.get("category", "")))
        for total, parts in (
            (counts.get(group), [n, missing]),
            (n, [row.get("count") for row in rows]),
        ):
            if any(type(x) is int and x < 0 for x in parts):
                yield "Table 1 counts must be non-negative."
            if all(type(x) is int for x in (total, *parts)) and not _totals_agree(
                total, parts, ctx.config.round_to
            ):
                yield "Table 1 denominators do not reconcile."
    groups = dict.fromkeys(g for _, g in grouped if g not in _OVERALL)
    multi = {"welch_anova", "kruskal_wallis"}
    allowed = {2: tests - multi, 3: multi | {"chi_square"}}.get(min(len(groups), 3), ())
    if any(p is not None and name not in allowed for p, name in inference.values()):
        yield "Table 1 test name does not match the group count."
    if len(groups) * len(inference) != sum(g in groups for _, g in grouped):
        yield "Table 1 variables must contain all groups."
    for (value,) in _column_rows(table, "smd"):
        if value is not None and not (
            len(groups) == 2 and type(value) in (int, float) and -inf < value < inf
        ):
            yield "Table 1 SMD must be finite and requires two groups."
    recorded = []
    for call in read_analysis(ctx).get("analyses", []):
        if call.get("tool") == "pe_methods_describe":
            recorded.extend(t for t in call.get("tables", []) if t["id"] == "table_one")
    if recorded:
        signature = table.columns, table.rows
        if signature not in [(t["columns"], t["rows"]) for t in recorded]:
            yield "Table 1 does not match a guarded describe result."
    elif len(groups) == 2:
        pairs = [zip(*(grouped.get((v, g), ()) for g in groups)) for v in inference]
        for rows in (pair for variable_pairs in pairs for pair in variable_pairs):
            (m1, s1), (m2, s2) = [(r.get("mean"), r.get("sd")) for r in rows]
            if all(type(r.get("percentage")) in (int, float) for r in rows):
                m1, m2 = (r["percentage"] / 100 for r in rows)
                s1, s2 = (m1 * (1 - m1)) ** 0.5, (m2 * (1 - m2)) ** 0.5
            level_1, level_2 = (row.get("category") for row in rows)
            if None in (m1, s1, m2, s2) or level_1 != level_2:
                continue
            try:
                smd = standardized_difference_from_moments(
                    m1, s1 * s1, m2, s2 * s2
                ).value
                for row in rows:
                    value = row.get("smd")
                    if value is not None and (smd is None or not isclose(value, smd)):
                        yield "Table 1 SMD disagrees with the reported moments."
            except (TypeError, ValueError, OverflowError):
                yield "Table 1 SMD moments are invalid."


def _table_one(
    document: ResultsDocument, params: _TableOneParams, ctx: ToolContext
) -> Iterator[_Finding]:
    flow = document.cohort_flow
    final_n = flow[-1].n if flow else None
    primary = _primary(document, params.primary_estimate_id)
    analysis_n = primary[1].n if primary is not None else None
    if analysis_n is not None and final_n is not None and analysis_n != final_n:
        yield _issue(
            "table_one_flow_n_mismatch",
            "The primary analysis denominator disagrees with the final flow count.",
            "Record the analysis exclusions in flow or select the correct primary estimate.",
            "/cohort_flow",
        )
    for index, table in enumerate(document.tables):
        if _normalized(table.id) not in {"table 1", "table one"} and not re.search(
            r"\btable\s+(?:1\b|one\b)|表\s*1(?!\d)", table.title, flags=re.I
        ):
            continue
        pointer = f"/tables/{index}"
        counts = _table_counts(table, document.tables)
        code = "table_one_contract"
        for issue in sorted(set(_table_one_projection_issues(table, counts, ctx))):
            yield _issue(code, issue, "Rebuild Table 1.", pointer, severity="error")
        overall = {
            count
            for group, count in counts.items()
            if group in _OVERALL and count is not None
        }
        group_counts = [
            count for group, count in counts.items() if group not in _OVERALL
        ]
        complete = [count for count in group_counts if count is not None]
        if len(overall) > 1:
            yield _issue(
                "table_one_group_n_mismatch",
                "Table 1 reports conflicting overall denominators.",
                "Record a single overall cohort denominator.",
                pointer,
                severity="error",
            )
            continue
        table_n = next(iter(overall), None)
        expected_n = analysis_n if analysis_n is not None else final_n
        if params.table_flow_step is not None:
            step_counts = {
                step.n for step in flow if step.step == params.table_flow_step
            }
            expected_n = next(iter(step_counts)) if len(step_counts) == 1 else None
        groups_usable = bool(complete) and len(complete) == len(group_counts)
        if expected_n is None or (table_n is None and not groups_usable):
            yield _issue(
                "table_one_n_unavailable",
                "The Table 1 denominator could not be reconciled.",
                "Record its overall count or complete group totals and the matching analysis or flow step.",
                pointer,
            )
            continue
        increment = ctx.config.round_to
        if (
            table_n is not None
            and groups_usable
            and not _totals_agree(table_n, complete, increment)
        ):
            yield _issue(
                "table_one_group_n_mismatch",
                "Table 1 groups do not reconcile with its overall denominator.",
                "Reconcile the disjoint group totals with the Table 1 population.",
                pointer,
                severity="error",
            )
        if (table_n is not None and table_n != expected_n) or (
            table_n is None and not _totals_agree(expected_n, complete, increment)
        ):
            yield _issue(
                "table_one_analysis_n_mismatch",
                "Table 1 disagrees with its analysis or declared flow denominator.",
                "Use the matching cohort or bind Table 1 to its explicitly described flow step.",
                pointer,
            )


_CLAUSE_BREAK = re.compile(
    r"[,;，；。！？]|\b(?:but|however|whereas|yet)\b|但是|然而|却"
)
_EN_QUALIFIER = re.compile(
    r"\b(?:(?:can|could|may|might|would)\s+|(?:does|did|do|is|was|were|are)\s+not\s+|"
    r"(?:cannot|could not|no evidence (?:that|of))\s+)(?:\w+\s+){0,3}$",
    re.I,
)
_ZH_QUALIFIER = re.compile(
    r"(?:无法|不能|未能|不足以|没有证据|并非|而非|是否|可能)[^，；。]{0,12}$"
)
_CAUSAL_LIMIT = re.compile(
    r"\s+(?:inference|interpretation|conclusions?)\s+(?:is|are|was|were)\s+limited\b",
    re.I,
)
_DESCRIPTIVE_PREFIX = re.compile(r"\b(?:a|an|the|of|with)\s+(?:\w+ly\s+)?$", re.I)


def _asserted(prose: str, match: re.Match[str]) -> bool:
    if _disclaimed(prose, match):
        return False
    clause = _CLAUSE_BREAK.split(prose[: match.start()])[-1].strip()
    prefix = f"{clause} "
    if match[0].casefold() == "causal" and _CAUSAL_LIMIT.match(prose, match.end()):
        return False
    if match[0].casefold() in {
        "reduced",
        "increased",
        "decreased",
        "improved",
    } and _DESCRIPTIVE_PREFIX.search(prefix):
        return False
    return not (_EN_QUALIFIER.search(prefix) or _ZH_QUALIFIER.search(clause))


def _causal_language(
    _document: ResultsDocument, params: _CausalParams, ctx: ToolContext
) -> Iterator[_Finding]:
    yield from _epi.causal_identification_findings(_document, ctx)
    if params.study_design not in {"observational", "descriptive"}:
        return
    causal_language = re.compile(
        "|".join(read_rule("causal_claims", skills_dir=ctx.skills_dir)), re.I
    )
    for path, content in _manuscript_sources(ctx):
        if content is None:
            yield _manuscript_unavailable(path)
            continue
        newlines = [match.start() for match in re.finditer("\n", content)]
        for region in manuscript_regions(content):
            if region.heading and _normalized(region.heading) in {
                "references",
                "bibliography",
                "参考文献",
            }:
                break
            if region.kind != "prose":
                continue
            block = content[region.start : region.end]
            for sentence in prose_sentences(block):
                prose = _text(
                    SENTENCE_CITATIONS_RE.sub(" ", block[sentence.start : sentence.end])
                )
                if any(
                    _asserted(prose, match) for match in causal_language.finditer(prose)
                ):
                    line = bisect_right(newlines, region.start + sentence.start) + 1
                    yield _finding(
                        "observational_causal_overclaim",
                        "A claim implies causation or independence beyond the study design.",
                        "Describe the observed association and qualify any mechanistic interpretation.",
                        f"{path}#line={line}",
                        severity="warning",
                    )


def _effect_measure(
    document: ResultsDocument, params: _EffectParams, _ctx: ToolContext
) -> Iterator[_Finding]:
    if not params.requested_measures:
        from .discovery_safeguards import _spec_path, latest_protocol

        try:
            protocol = latest_protocol(_ctx)
        except FileNotFoundError:
            protocol = None
        if protocol is None or not protocol.endpoints:
            yield _issue(
                "effect_measure_unspecified",
                "No effect measure was requested or frozen.",
                "Supply requested measures or freeze the endpoints.",
                "/estimates",
            )
            return
        reported = {
            (item.endpoint_id, _measure(item))
            for _, item in _reported(document)
            if item.estimate is not None
            and (not params.estimate_ids or item.id in params.estimate_ids)
        }
        for index, endpoint in enumerate(protocol.endpoints):
            if (endpoint.id, _measure(endpoint.measure)) not in reported:
                yield _finding(
                    "requested_effect_measure_missing",
                    f"Frozen endpoint measure not reported: {endpoint.measure}.",
                    "Report the requested measure for this endpoint.",
                    f"{_spec_path(protocol.idea_id)}#/endpoints/{index}",
                    severity="warning",
                )
        return
    selected = set(params.estimate_ids)
    if not selected and (primary := _primary(document, None)) is not None:
        estimate = primary[1]
        selected.add(estimate.id)
        if estimate.model_id is not None:
            selected.update(
                item.id
                for _, item in _reported(document)
                if item.model_id == estimate.model_id
            )
    reported = {
        _measure(item)
        for _, item in _reported(document)
        if item.estimate is not None and item.id in selected
    }
    for measure in dict.fromkeys(params.requested_measures):
        if measure not in reported:
            yield _issue(
                "requested_effect_measure_missing",
                f"A requested {measure} estimate is unavailable.",
                "Report the requested effect measure or explain why it could not be estimated.",
                "/estimates",
            )


def _is_cox(item: Estimate) -> bool:
    method = _normalized(item.method)
    return bool(re.search(r"\bcox\b|coxph|比例风险回归", method))


_PH_NAMES = {
    "ph test",
    "schoenfeld",
    "ph diagnostics",
    "proportional hazards diagnostics",
}


def _ph_terms(table: ResultTable) -> Iterator[tuple[str | None, str]]:
    if not any(_normalized(value) in _PH_NAMES for value in (table.id, table.title)):
        return
    columns = {_normalized(name) for name in table.columns}
    term = "term" if "term" in columns else "covariate"
    p = "p value" if "p value" in columns else "p"
    bound = "model id" in columns
    for row in _column_rows(table, term, p, *(("model id",) if bound else ())):
        label, p_value, *model = row
        if (
            isinstance(label, str)
            and label.strip()
            and type(p_value) in (int, float)
            and 0 <= p_value <= 1
            and (not bound or isinstance(model[0], str) and model[0].strip())
        ):
            yield model[0] if model else None, _normalized(label)


_COMP = re.compile(r"competing risk|fine gray|subdist|cause specific|\bcif\b|竞争风险")
_SURV = re.compile(r"\b(?:cox|coxph|kaplan|km|survival|landmark)\b|比例风险|生存")
_FATAL = re.compile(r"\b(?:mortality|death|dead|died|vital status|all cause)\b|死亡")
_NF = re.compile(r"\b(?:los|stay|discharge|aki|rrt|dialysis|delirium|sepsis)\b|出院")


def _ot(s: str) -> set[str]:
    return set(_FATAL.findall(s) + _NF.findall(s))


def _competing_risks(doc: ResultsDocument, ctx: ToolContext) -> Iterator[_Finding]:
    od = [d for d in doc.definitions if d.role == "outcome"]
    ods = [(d.key, _normalized(f"{d.key} {d.variant or ''}")) for d in od]
    outs = [(k, t) for k, t in ods if _ot(t)]
    all_nf = all(_NF.search(t) and not _FATAL.search(t) for _, t in ods)
    q = _normalized(doc.question)
    qm = None if _FATAL.search(q) else _NF.search(q)
    single = outs or ([(qm[0], q)] if qm else [])
    for i, e in _reported(doc):
        m = _normalized(f"{e.method} {e.measure}")
        if not ((_is_cox(e) or _SURV.search(m)) and not _COMP.search(m)):
            continue
        ep, ms = _normalized(e.endpoint_id or ""), _normalized(e.measure)
        el = _normalized(f"{e.label} {e.id}")
        if _ot(ep):
            ts = [(e.endpoint_id or "", ep)]
        elif _ot(ms):
            ts = [(e.measure, ms)]
        else:
            ts = [(k, t) for k, t in outs if _ot(el) & _ot(t)]
            ts = ts or (single if len(od) <= 1 or all_nf else [])
        if any(_FATAL.search(t) for _, t in ts):
            continue
        if nf := next((k for k, t in ts if _NF.search(t)), None):
            bs = [*doc.limitations, *(d.note or "" for d in od)]
            bs += [f"{x.method} {x.measure}" for _, x in _reported(doc)]
            bs += [f"{t.id} {t.title}" for t in doc.tables]
            bs += [c for _, c in _manuscript_sources(ctx) if c]
            if not any(_COMP.search(_normalized(t)) for t in bs):
                c = "competing_risks_disclosure_missing"
                msg = f"Survival analysis for '{nf}' lacks competing-risks disclosure."
                fix = f"Fit a competing-risk model (Fine-Gray / cause-specific) for {nf} or state why death is not competing."
                yield _issue(c, msg, fix, f"/estimates/{i}/method")
            return


def _cox_ph(
    document: ResultsDocument, _params: _NoParams, _ctx: ToolContext
) -> Iterator[_Finding]:
    yield from _competing_risks(document, _ctx)
    fits: dict[str | None, list[tuple[int, Estimate]]] = defaultdict(list)
    for index, item in _reported(document):
        if _is_cox(item):
            fits[item.model_id].append((index, item))
    if not fits:
        return
    diagnostics: dict[str | None, set[str]] = defaultdict(set)
    for table in document.tables:
        for model, label in _ph_terms(table):
            diagnostics[model].add(label)
    for model, estimates in fits.items():
        terms = diagnostics[model]
        if len(fits) == 1:
            terms = terms | diagnostics[None]
        if "global" not in terms and not all(
            _normalized(item.label) in terms for _, item in estimates
        ):
            yield _issue(
                "cox_ph_check_missing",
                "A Cox model has no usable proportional hazards diagnostic.",
                "Record its global or complete term-level Schoenfeld tests and bind them to this model.",
                f"/estimates/{estimates[0][0]}/method",
            )


def _viability(
    document: ResultsDocument, params: _ViabilityParams, ctx: ToolContext
) -> Iterator[_Finding]:
    primary = _primary(document, params.primary_estimate_id)
    if primary is None:
        yield _issue(
            "viability_inputs_unavailable",
            "Primary outcome support has not been recorded.",
            "Record the planned model's cohort size and outcome event count.",
            "/estimates",
        )
    else:
        index, estimate = primary
        pointer = f"/estimates/{index}"
        n, events = estimate.n, estimate.events
        if n is None or events is None or not 0 <= events <= n:
            yield _issue(
                "viability_inputs_unavailable",
                "The analysis denominator or event support is unavailable.",
                "Record valid aggregate counts for both outcome classes.",
                pointer,
            )
        else:
            if n < read_rule("viability_minimum_cohort", skills_dir=ctx.skills_dir):
                yield _issue(
                    "cohort_too_small",
                    "The analysis cohort is below the viability threshold.",
                    "Review feasibility and justify model complexity for the available cohort.",
                    pointer,
                )
            if min(events, n - events) < read_rule(
                "viability_minority_outcome", skills_dir=ctx.skills_dir
            ):
                yield _issue(
                    "minority_outcome_too_small",
                    "The minority outcome class has limited support.",
                    "Review feasibility and use a method appropriate for sparse outcomes.",
                    pointer,
                )
    coverage = params.predictor_coverage
    if coverage is None or any(
        not 0 <= fraction <= 1 for fraction in coverage.values()
    ):
        yield _issue(
            "predictor_coverage_unavailable",
            "Valid aggregate predictor coverage is unavailable.",
            "Supply the nonmissing fraction of each candidate predictor.",
            "/definitions",
        )
    else:
        minimum_fraction = read_rule(
            "viability_predictor_fraction", skills_dir=ctx.skills_dir
        )
        minimum_predictors = read_rule(
            "viability_predictor_count", skills_dir=ctx.skills_dir
        )
        if (
            sum(fraction >= minimum_fraction for fraction in coverage.values())
            < minimum_predictors
        ):
            yield _issue(
                "too_few_observed_predictors",
                "Few candidate predictors have adequate observed coverage.",
                "Review candidate predictors and missingness before fitting the proposed model.",
                "/definitions",
            )
    if params.exposure_levels is None or params.outcome_levels is None:
        yield _issue(
            "variation_unavailable",
            "Observed exposure or outcome variation has not been recorded.",
            "Supply distinct nonmissing level counts for the primary contrast.",
            "/definitions",
        )
    minimum_levels = read_rule("viability_minimum_levels", skills_dir=ctx.skills_dir)
    if any(
        count is not None and count < minimum_levels
        for count in (params.exposure_levels, params.outcome_levels)
    ):
        yield _issue(
            "primary_contrast_no_variation",
            "The exposure or outcome has insufficient observed variation.",
            "Check the definitions and observed levels before interpreting the primary contrast.",
            "/definitions",
        )


def _source(
    document: ResultsDocument, params: _SourceParams, ctx: ToolContext
) -> Iterator[_Finding]:
    from .tools_data import bound_source_info

    expected = ctx.source.get("database")
    bound, label = bound_source_info(ctx.source)

    def normalize(name: str) -> str:
        return normalize_database_name(name.replace(" ", "-"))

    accepted = {normalize(str(expected)), normalize(bound), normalize(label or bound)}
    if ctx.source.get("binding") == "evaluator_snapshot":
        accepted = {name for name in accepted if not re.search(r"(?<![a-z0-9])demo(?:(?![a-z])|(?=v[0-9]))", name)}
    if isinstance(expected, str) and normalize(document.database) not in accepted:
        yield _issue(
            "results_source_mismatch",
            "Results name a different database from the session's bound source.",
            "Verify the run's data source and use its database name in the results.",
            "/database",
        )
    if params.expected_outcome_key is not None:
        outcome = next(
            (
                item.variant or item.key
                for item in document.definitions
                if item.role == "outcome"
            ),
            None,
        )
        if outcome != params.expected_outcome_key:
            yield _issue(
                "outcome_definition_mismatch",
                "The primary outcome does not match the requested definition.",
                "Use the requested definition or disclose and justify the alternative outcome.",
                "/definitions",
            )


def _weighting_family(value: str) -> str | None:
    text = _normalized(value)
    if re.search(r"\b(psm|matching|matched)\b", text):
        return "psm"
    if re.search(
        r"\b(iptw|ipw|propensity|aipw|aiptw|doubly robust|ps weight|weighting)\b",
        text,
    ):
        return "iptw"
    return None


def _adjusted_balance(
    document: ResultsDocument, ctx: ToolContext
) -> Iterator[_Finding]:
    threshold = read_rule("balance_smd_threshold", skills_dir=ctx.skills_dir)
    matches: dict[str, dict[str | None, int]] = defaultdict(dict)
    for index, item in _reported(document):
        if family := _weighting_family(item.method):
            matches[family].setdefault(item.model_id, index)
    for family, fits in matches.items():
        for model, index in fits.items():
            values = []
            for table in document.tables:
                if "smd after" not in {
                    _normalized(name) for name in table.columns
                } and re.search(
                    r"\b(unadjusted|unweighted|before|crude|raw|pre)\b",
                    _normalized(table.id + " " + table.title),
                ):
                    continue
                if (
                    _normalized(table.id) != "balance"
                    and _weighting_family(table.title) != family
                ):
                    continue
                table_family = _weighting_family(table.title)
                if table_family is not None and table_family != family:
                    continue
                columns = {_normalized(name) for name in table.columns}
                smd = next(
                    (
                        name
                        for name in (
                            "smd after",
                            "abs smd",
                            "smd",
                            "std mean diff",
                            "smd abs",
                        )
                        if name in columns
                    ),
                    "smd after",
                )
                if "model id" in columns:
                    values.extend(
                        value
                        for key, value in _column_rows(table, "model id", smd)
                        if key == model
                    )
                elif len(fits) == 1 and (len(matches) == 1 or table_family == family):
                    values.extend(value for (value,) in _column_rows(table, smd))
            usable = [
                abs(value)
                for value in values
                if type(value) is int or type(value) is float and isfinite(value)
            ]
            pointer = f"/estimates/{index}"
            if not usable or len(usable) < len(values):
                yield _issue(
                    "adjusted_balance_unavailable",
                    "Complete post-adjustment balance evidence is unavailable.",
                    "Record readable post-adjustment standardized differences for the model.",
                    pointer,
                )
            if any(value > threshold for value in usable):
                yield _issue(
                    "post_adjustment_imbalance",
                    "A post-adjustment standardized difference exceeds the balance threshold.",
                    "Review the propensity model and report residual covariate imbalance.",
                    pointer,
                )


def _prediction_validation(
    document: ResultsDocument, params: _ValidityParams, ctx: ToolContext
) -> Iterator[_Finding]:
    metrics = []
    bounded = {
        "auroc",
        "brier_score",
        "average_precision",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "event_rate",
    }
    for index, item in _reported(document):
        name = _normalized(item.measure).replace(" ", "_")
        registered = registered_prediction_metric_id(name)
        metric = registered.value if registered else name
        if (registered or name in bounded) and name != "event_rate":
            metrics.append((index, item, metric))
    calls = []
    if metrics and params.prediction_split is None:
        try:
            calls = read_analysis(ctx)["analyses"]
            if not isinstance(calls, list) or not all(
                isinstance(call, dict)
                and (call.get("tool") is None or isinstance(call.get("tool"), str))
                for call in calls
            ):
                raise ValueError("Malformed analysis receipt")
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            yield _issue(
                "prediction_receipt_unreadable",
                "The prediction analysis receipt is unreadable.",
                "Restore a valid analysis receipt.",
                "/estimates",
                severity="error",
            )
            calls = []
    if (
        metrics
        and params.prediction_split is None
        and not any(
            call.get("tool")
            in {"pe_methods_prediction_validation", "pe_methods_external_validation"}
            for call in calls
        )
    ):
        yield _issue(
            "prediction_split_unavailable",
            "Prediction validation has no documented split.",
            "Record the split or a native prediction validation call.",
            "/estimates",
            severity="error",
        )
    for index, item, metric in metrics:
        if (
            metric in bounded
            and any(
                value is not None
                and (
                    not isfinite(value)
                    or not 0
                    <= value
                    <= (
                        2
                        if metric == "brier_score"
                        and "binary" not in _normalized(item.method)
                        else 1
                    )
                )
                for value in (item.estimate, item.ci_low, item.ci_high)
            )
            or item.events is not None
            and item.n is not None
            and (
                item.events <= 0
                or item.events > item.n
                or (item.events == item.n and "binary" in _normalized(item.method))
            )
        ):
            yield _issue(
                "prediction_metric_out_of_bounds",
                "Prediction metrics or class support are invalid.",
                "Reconcile prediction metrics and observed class support.",
                f"/estimates/{index}",
                severity="error",
            )
    for table in document.tables:
        if not re.search(
            r"calibration|threshold", _normalized(table.id + " " + table.title)
        ):
            continue
        columns = [_normalized(name) for name in table.columns]
        for row in table.rows:
            malformed = len(row) != len(columns)
            values = dict(zip(columns, row))
            for short, full in zip(
                ("tp", "fp", "tn", "fn", "min prob", "max prob"),
                (
                    "true positive n",
                    "false positive n",
                    "true negative n",
                    "false negative n",
                    "minimum predicted probability",
                    "maximum predicted probability",
                ),
            ):
                if full in values:
                    values[short] = values[full]

            def numbers(*names: str) -> bool:
                return all(
                    type(values.get(name)) in (int, float) and isfinite(values[name])
                    for name in names
                )

            if (
                malformed
                or any(
                    type(values.get(name)) in (int, float) and values[name] < 0
                    for name in ("tp", "fp", "tn", "fn", "event n", "n")
                )
                or numbers("event n", "n")
                and values["event n"] > values["n"]
                or numbers("min prob", "max prob")
                and values["min prob"] > values["max prob"]
                or numbers("tp", "fp", "tn", "fn", "n")
                and (
                    sum(
                        _count_range(values[name], ctx.config.round_to)[0]
                        for name in ("tp", "fp", "tn", "fn")
                    )
                    > _count_range(values["n"], ctx.config.round_to)[1]
                    or sum(
                        _count_range(values[name], ctx.config.round_to)[1]
                        for name in ("tp", "fp", "tn", "fn")
                    )
                    < _count_range(values["n"], ctx.config.round_to)[0]
                )
            ):
                yield _issue(
                    "prediction_table_inconsistent",
                    "A prediction validation table is internally inconsistent.",
                    "Reconcile the calibration bins or threshold counts.",
                    "/tables",
                    severity="error",
                )
                break


def _validity(
    document: ResultsDocument, params: _ValidityParams, ctx: ToolContext
) -> Iterator[_Finding]:
    yield from _adjusted_balance(document, ctx)
    yield from _prediction_validation(document, params, ctx)
    count_range = partial(_count_range, increment=ctx.config.round_to)
    yield from _epi.complete_case_missingness_findings(document, ctx, count_range)
    for table in document.tables:
        if not re.search(
            r"\b(positivity|overlap)\b", _normalized(table.id + " " + table.title)
        ):
            continue
        for column in table.columns:
            if not re.search(
                r"positivity|overlap|decision|verdict|status", _normalized(column)
            ):
                continue
            neg = r"\bno\s+(?:positivity\s+)?(?:violat\w*|fail\w*)"
            if any(
                isinstance(v, str)
                and re.search(
                    r"violat|fail|no.overlap|poor", re.sub(neg, "", v, flags=re.I), re.I
                )
                for (v,) in _column_rows(table, _normalized(column))
            ):
                yield _issue(
                    "positivity_violation",
                    "A recorded overlap diagnostic reports a violation.",
                    "Review positivity and disclose the diagnostic limitation.",
                    "/tables",
                )
                break
    split = params.prediction_split
    if split is None:
        return
    if split.patient_overlap:
        yield _issue(
            "prediction_subject_overlap",
            "Prediction splits share patients.",
            "Repeat evaluation using disjoint patient groups.",
            "/estimates",
            severity="error",
        )
    if (
        split.unit == "row"
        or split.unit != "patient"
        and split.patient_overlap is not False
    ):
        yield _issue(
            "prediction_split_unit",
            "The split does not establish separation by patient.",
            "Split by patient or provide verification of zero patient overlap.",
            "/estimates",
            severity="error" if split.unit == "row" else "warning",
        )


def _intersects(interval: GroupInterval, minimum: float, maximum: float) -> bool:
    starts_before_end = interval.lower < maximum or (
        interval.lower == maximum and interval.lower_inclusive
    )
    ends_after_start = interval.upper > minimum or (
        interval.upper == minimum and interval.upper_inclusive
    )
    return starts_before_end and ends_after_start


def _exposure_groups(
    document: ResultsDocument, params: _GroupingParams, _ctx: ToolContext
) -> Iterator[_Finding]:
    pointer = "/definitions"
    minimum = params.domain_min if params.domain_min is not None else -inf
    maximum = params.domain_max if params.domain_max is not None else inf
    if minimum > maximum or params.exposure_key not in _definition_keys(
        document, "exposure"
    ):
        yield _issue(
            "exposure_group_spec_unavailable",
            "The threshold rules have no valid exposure or clinical domain.",
            "Bind the thresholds to the recorded exposure and its valid domain.",
            pointer,
        )
        return
    rules = [
        {
            "id": str(i),
            "rule": {"op": item.operator, "value": item.cutoff, "summary": "value"},
        }
        for i, item in enumerate(params.thresholds)
    ]
    try:
        intervals, gaps = partition_intervals(rules)
    except ExposureGroupPartitionError:
        yield _issue(
            "exposure_group_rules_overlap",
            "Threshold rules overlap.",
            "Use mutually exclusive thresholds and specify boundary inclusion.",
            pointer,
        )
        return
    has_gap = any(_intersects(gap, minimum, maximum) for gap in gaps)
    if has_gap and not params.otherwise:
        yield _issue(
            "exposure_group_gap",
            "The group rules leave part of the declared domain unassigned.",
            "Cover the clinical domain or declare a residual group.",
            pointer,
        )
    if any(
        not _intersects(interval, minimum, maximum) for interval in intervals.values()
    ) or (params.otherwise and not has_gap):
        yield _issue(
            "exposure_group_unreachable",
            "A group cannot occur in the declared domain.",
            "Revise the thresholds or remove unreachable groups.",
            pointer,
        )


def _robustness_row(item: Estimate, axis: str) -> RobustnessPanelRow | None:
    if (
        item.estimate is None
        or item.ci_low is None
        or item.ci_high is None
        or not item.ci_low <= item.estimate <= item.ci_high
        or item.ci_low == item.ci_high
    ):
        return None
    return RobustnessPanelRow(
        spec_id=item.id,
        axis=axis,
        n=item.n or 0,
        point_estimate=item.estimate,
        ci_low=item.ci_low,
        ci_high=item.ci_high,
        se=None,
        evidence_id="",
        converged=item.supported,
        effect_scale=_measure(item).replace(" ", "_"),
    )


def _robustness(
    document: ResultsDocument, params: _RobustnessParams, ctx: ToolContext
) -> Iterator[_Finding]:
    from .discovery_safeguards import latest_protocol

    protocol = latest_protocol(ctx)
    claimed = {claim.estimate_id for claim in params.variants}
    primary = _primary(document, params.primary_estimate_id)
    endpoint = primary[1].endpoint_id if primary else None
    variants = [
        item
        for _, item in _reported(document)
        if item.variant_id is not None
        and (not endpoint or not item.endpoint_id or item.endpoint_id == endpoint)
    ]
    claimed_variants = {item.variant_id for item in variants if item.id in claimed}
    declared = (
        {item.id for item in (protocol.sensitivity_variants or [])}
        if protocol
        else set()
    )
    if any(item.id not in claimed for item in variants) or declared - claimed_variants:
        yield _issue(
            "robustness_variants_undeclared",
            "Sensitivity results or protocol variants lack comparisons.",
            "Declare comparisons for the recorded sensitivity variants.",
            "/estimates",
        )
    if not params.variants:
        return
    reference = _robustness_row(primary[1], "primary") if primary else None
    null = (
        describe_effect_scale(reference.effect_scale).null_value if reference else None
    )
    if reference is None or null is None:
        yield _issue(
            "robustness_primary_unavailable",
            "The primary estimate, interval or effect scale is unavailable.",
            "Record a valid primary result before comparing sensitivity variants.",
            "/estimates",
        )
        return
    estimates = {item.id: (index, item) for index, item in _reported(document)}
    seen: set[str] = set()
    for claim in params.variants:
        selected = estimates.get(claim.estimate_id)
        candidate = _robustness_row(selected[1], "variant") if selected else None
        pointer = f"/estimates/{selected[0]}" if selected else "/estimates"
        duplicate = claim.estimate_id in seen
        seen.add(claim.estimate_id)
        if (
            candidate is None
            or candidate.spec_id == reference.spec_id
            or candidate.effect_scale != reference.effect_scale
            or duplicate
            or (
                primary[1].endpoint_id
                and selected[1].endpoint_id
                and primary[1].endpoint_id != selected[1].endpoint_id
            )
        ):
            yield _issue(
                "robustness_variant_unavailable",
                "A distinct sensitivity result on the primary scale is unavailable.",
                "Bind the sensitivity comparison to an estimable variant of the same contrast and scale.",
                pointer,
            )
            continue
        if classify_variant(reference, candidate, null_value=null) != claim.tier:
            yield _issue(
                "robustness_tier_mismatch",
                "The declared consistency tier disagrees with the estimates.",
                "Reclassify the variant using its direction and the primary confidence interval.",
                pointer,
                severity="error",
            )
        if (candidate.ci_low <= null <= candidate.ci_high) != claim.ci_includes_null:
            yield _issue(
                "robustness_null_inclusion_mismatch",
                "The sensitivity interval's declared null inclusion is incorrect.",
                "Verify whether the variant confidence interval includes the effect scale's null.",
                pointer,
                severity="error",
            )


def _run(
    audit: Callable[..., Iterator[_Finding]], params: BaseModel, ctx: ToolContext
) -> ToolResult:
    try:
        document = _read_results(ctx)
        if audit is _effect_measure:
            return _feedback(audit(document, params, ctx))
    except (OSError, ValueError, RecursionError):
        return _feedback([_results_unreadable()])
    return _feedback(audit(document, params, ctx))


TOOLS = (
    ToolSpec(
        "pe_validators_timing",
        "validators",
        "Review time-zero alignment and eligibility timing.",
        _TimingCheckParams,
        partial(_run, _timing),
    ),
    ToolSpec(
        "pe_validators_adjustment",
        "validators",
        "Review outcome leakage and inappropriate adjustment.",
        _TimingParams,
        partial(_run, _adjustment),
    ),
    ToolSpec(
        "pe_validators_plausibility",
        "validators",
        "Review estimate, interval and event-count plausibility.",
        _PlausibilityParams,
        partial(_run, _plausibility),
    ),
    ToolSpec(
        "pe_validators_table_one",
        "validators",
        "Reconcile Table 1 with analysis and flow denominators.",
        _TableOneParams,
        partial(_run, _table_one),
    ),
    ToolSpec(
        "pe_validators_causal_language",
        "validators",
        "Review manuscript claims against the declared design.",
        _CausalParams,
        partial(_run, _causal_language),
    ),
    ToolSpec(
        "pe_validators_effect_measure",
        "validators",
        "Compare explicitly requested and reported effect measures.",
        _EffectParams,
        partial(_run, _effect_measure),
    ),
    ToolSpec(
        "pe_validators_cox_ph",
        "validators",
        "Check for proportional hazards diagnostics on Cox fits.",
        _NoParams,
        partial(_run, _cox_ph),
    ),
    ToolSpec(
        "pe_validators_viability",
        "validators",
        "Review cohort viability and observed contrast variation.",
        _ViabilityParams,
        partial(_run, _viability),
    ),
    ToolSpec(
        "pe_validators_source",
        "validators",
        "Compare the results database with the bound data source.",
        _SourceParams,
        partial(_run, _source),
    ),
    ToolSpec(
        "pe_validators_validity",
        "validators",
        "Review propensity balance and patient-level prediction splits.",
        _ValidityParams,
        partial(_run, _validity),
    ),
    ToolSpec(
        "pe_validators_exposure_groups",
        "validators",
        "Review the declared exposure grouping for overlap and gaps.",
        _GroupingParams,
        partial(_run, _exposure_groups),
    ),
    ToolSpec(
        "pe_validators_robustness",
        "validators",
        "Verify declared sensitivity tiers and interval null inclusion.",
        _RobustnessParams,
        partial(_run, _robustness),
    ),
)
