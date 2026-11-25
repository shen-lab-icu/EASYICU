"""Exact source-metadata statements, distinct from scientific result claims.

The pipeline's immutable typed research context supplies the recorded
definitions and windows.  A deterministic owner's sealed step summary supplies
the design it executed (``executed_method_design``): its time grid and
eligibility minimum, its model and selection rule.  These facts quote a
recorded or executed design; they do not validate a clinical definition,
infer a result. Grouping facts carry their typed thresholds and window hours
for numeric source binding; free-text metadata carries no typed values. Methods
holds the variable definitions and study eligibility rules. Assumptions used
by an executed target trial emulation open the Limitations.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from ..contracts.descriptive_execution import exposure_outcome_distribution_result_receipt_valid
from ..contracts.executed_method_design import (
    EXECUTED_METHOD_DESIGN_KEY,
    EXPOSURE_INCREMENT_SPREAD_WORDS,
    WHOLE_RISK_SET_REASON_WORDS,
    FixedWindowRepresentationDesign,
    DataPreparationDesign,
    LandmarkContinuousSurvivalDesign,
    LandmarkSurvivalDesign,
    LatentClassModelDesign,
    TARGET_TRIAL_EXIT_MODEL_WORDS,
    TargetTrialDesign,
    exposure_step_text,
    validate_executed_method_design,
)
from ..contracts.exposure_group_rules import (
    EXPOSURE_GROUP_LABELS_KEY,
    ExposureGroupRuleError,
    grouping_reader_labels,
    grouping_rule_texts,
    grouping_rule_values,
    read_grouping_rules,
    read_level_labels,
    reads_as_markup,
)
from ..methods.time_varying_cox import DEFAULT_TIME_VARYING_VARIANCE
from ..research_context.typed import (
    RESEARCH_CONTEXT_V2_SCHEMA_VERSION,
    RESEARCH_CONTEXT_V3_SCHEMA_VERSION,
    parse_research_context,
)
from ..schema import EvidenceRecord, RESEARCH_CONTEXT_SCHEMA_VERSION
from .landmark_manuscript_methods import executed_landmark_methods, landmark_methods, read_landmark_spline_receipt
from .numeric_claim_identity import NumericClaim
from .runtime_artifacts import verified_run_evidence_path
from .target_trial_claim_terms import TARGET_TRIAL_ASSUMPTION_PHRASE, ordinal

# Every typed context version; a context prepared from a materialized extract
# is /3.  Anything else is a legacy untyped artifact and gains no authority.
_TYPED_CONTEXT_VERSIONS = frozenset({
    RESEARCH_CONTEXT_SCHEMA_VERSION,
    RESEARCH_CONTEXT_V2_SCHEMA_VERSION,
    RESEARCH_CONTEXT_V3_SCHEMA_VERSION,
})


class MethodFactAuthorityError(ValueError):
    """Recorded method metadata could not be reproduced from its exact source."""


def is_method_fact_candidate(text: str) -> bool:
    """Reserve the source-fact form so a citation cannot forge validation status."""

    return bool(
        re.search(
            r"\bRecorded [^:\n]{1,100} for the "
            r"(?:selected exposure|primary outcome|grouped exposure)\s*:",
            text,
            re.I,
        )
        or re.search(
            r"\bExecuted (?:time design|class model|survival design|target trial design|"
            r"data preparation|landmark eligibility|binary outcome counting)\s*:",
            text,
            re.I,
        )
        or re.search(r"\bRecorded (?:event coding|baseline availability) for .+?\s*:", text, re.I)
        or re.search(r"\bTarget trial emulation assumptions\s*:", text, re.I)
        or re.search(r"^At the landmark, [\d.]+ hours after ICU admission, eligibility required\b", text, re.I)
        or re.search(r"^The registered (?:sensitivity landmark|analysis window)\b", text, re.I)
    )


@dataclass(frozen=True)
class ManuscriptMethodFact:
    source_field: str
    text: str
    source_sha256: str
    evidence_id: str = "research_context"
    #: The windows an executed time design ran on, each (start, end) in hours
    #: from its time origin; reader prose may state a window only as one of them.
    executed_hour_spans: tuple[tuple[float, float], ...] = ()
    #: The manuscript section the fact is placed in.
    section: Literal["cohort", "variables", "limitations", "abstract", "statistics", "software"] = "variables"
    #: Numeric values reproduced from typed source fields, never parsed from text.
    #: The binder may use them only on this exact fact line in its section.
    typed_values: tuple[float, ...] = ()
    #: The validated owner receipt behind an executed design sentence.
    executed_design: DataPreparationDesign | FixedWindowRepresentationDesign | LandmarkContinuousSurvivalDesign | LandmarkSurvivalDesign | LatentClassModelDesign | TargetTrialDesign | None = None
    required: bool = True
    numeric_claims: tuple[NumericClaim, ...] = ()
    archived_availability: bool = False
    #: Exact quotation of a registered textual definition, rather than a typed number.
    verbatim: bool = False

    @property
    def scaffold(self) -> str:
        return f"{self.text} {{evidence:{self.evidence_id}}}."


LANDMARK_COHORT_RECEIPT = "easyicu.landmark_categorical_cohort_runtime_receipt/1"
LANDMARK_COHORT_STAGES = (
    "source_cohort",
    "nonnegative_event_time",
    "alive_at_landmark",
    "observed_at_landmark",
)


@dataclass(frozen=True)
class RegisteredLandmarkCohortFlow:
    table: EvidenceRecord
    hours: float
    rows: tuple[dict[str, str], ...]


def _registered_csv(root: Path, record: EvidenceRecord):
    path = verified_run_evidence_path(root, record)
    if path is None:
        raise MethodFactAuthorityError("a registered Methods table has drifted")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != record.sha256:
        raise MethodFactAuthorityError("a registered Methods table changed while being read")
    return tuple(csv.DictReader(io.StringIO(payload.decode("utf-8"), newline="")))


def read_registered_landmark_cohort_flow(
    root: Path,
    records: Sequence[EvidenceRecord],
    summary_record: EvidenceRecord,
    summary: Mapping[str, Any],
) -> RegisteredLandmarkCohortFlow | None:
    """Read the ledger the signed cohort owner also supplies to its figure."""

    if summary.get("deterministic_standard_analysis") != "signed_landmark_analysis_cohort":
        return None
    receipt = summary.get("landmark_runtime_receipt")
    if (
        summary.get("status") != "ok"
        or summary_record.generation_mode != "deterministic_standard"
        or not isinstance(receipt, Mapping)
        or receipt.get("schema_version") != LANDMARK_COHORT_RECEIPT
        or receipt.get("require_alive_at_landmark") is not True
        or receipt.get("exclude_negative_event_times") is not True
    ):
        raise MethodFactAuthorityError("registered landmark eligibility receipt is invalid")
    output = (summary.get("output_files") or {}).get("table:cohort_flow")
    tables = [
        record for record in records
        if output and record.kind == "table"
        and record.produced_by_step == summary_record.produced_by_step
        and Path(record.relative_path).name == f"{record.evidence_id}__{output}"
    ]
    if len(tables) != 1:
        raise MethodFactAuthorityError("registered landmark eligibility requires one cohort flow table")
    table = tables[0]
    rows = _registered_csv(root, table)
    if tuple(row.get("predicate_kind") for row in rows) != LANDMARK_COHORT_STAGES:
        raise MethodFactAuthorityError("registered landmark eligibility stages are invalid")
    try:
        hours = float(receipt["landmark_hours"])
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError
        remaining = summary["n_source"]
        if type(remaining) is not int or remaining <= 0:
            raise ValueError
        for index, row in enumerate(rows):
            before = int(row["n_before"])
            excluded = int(row["n_excluded"])
            if (
                int(row["step_order"]) != index or before != remaining
                or not 0 <= excluded <= before or (index == 0 and excluded)
                or float(row["landmark_hours"]) != hours
            ):
                raise ValueError
            remaining = int(row["n_remaining"])
            if remaining != before - excluded:
                raise ValueError
        eligible = summary["n_eligible"]
        if type(eligible) is not int or not remaining or remaining != eligible:
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise MethodFactAuthorityError("registered landmark cohort counts do not reconcile") from exc
    return RegisteredLandmarkCohortFlow(table, hours, rows)


def baseline_availability_rows(root: Path, records: Sequence[EvidenceRecord]):
    """Yield reconciled availability cells from current deterministic Table 1 records."""
    for record in records:
        if (
            record.kind != "table" or not record.produced_by_step
            or record.generation_mode != "deterministic_standard"
            or not Path(record.relative_path).name.endswith("__table_one.csv")
        ):
            continue
        by_variable: dict[str, tuple[int, tuple[int, int, int]]] = {}
        for index, row in enumerate(_registered_csv(root, record)):
            if row.get("group") != "Overall" or not row.get("variable"):
                continue
            if not {"denominator_n", "nonmissing_n", "missing_n"} <= row.keys():
                continue
            try:
                counts = tuple(int(row[key]) for key in ("denominator_n", "nonmissing_n", "missing_n"))
            except (TypeError, ValueError) as exc:
                raise MethodFactAuthorityError("registered baseline availability counts are invalid") from exc
            _, prior = by_variable.setdefault(row["variable"], (index, counts))
            if prior != counts:
                raise MethodFactAuthorityError("registered baseline availability counts disagree")
        for variable, (index, (total, observed, missing)) in by_variable.items():
            if min(observed, missing) < 0 or observed + missing != total:
                raise MethodFactAuthorityError("registered baseline availability counts do not reconcile")
            if missing:
                yield record, index, variable, total, observed


def baseline_availability_text(label: str, total: int, observed: int) -> str:
    return (f"Recorded baseline availability for {label}: "
            f"{observed:,} of {total:,} records had a non-missing value")


def _archived_baseline_availability(root: Path, records: Sequence[EvidenceRecord]):
    # Reproduce the old exact source line to recognize saved scaffolds.
    # New Methods prose is projected by the Table 1 claim owner.
    for record, _, variable, total, observed in baseline_availability_rows(root, records):
        yield ManuscriptMethodFact(
            source_field=f"table_one.Overall.{variable}.nonmissing_n",
            text=baseline_availability_text(_quoted_source(variable.replace("_", " ")), total, observed),
            source_sha256=record.sha256, evidence_id=record.evidence_id,
            typed_values=(observed, total), required=False, archived_availability=True,
        )


def _quoted_source(value: str) -> str:
    text = " ".join(value.split()).strip()
    if not text or any(char in text for char in "{}`\\\n"):
        raise MethodFactAuthorityError("method source text contains unsupported markup")
    # Quote the source value rather than letting its text introduce Markdown
    # structure or pretend to be a fresh scientific assertion.
    text = re.sub(r"([\[\]*_])", r"\\\1", html.escape(text, quote=False))
    return "“" + text.replace("“", "‘").replace("”", "’") + "”"


def _window_text(value: str) -> str:
    match = re.fullmatch(
        r"([a-z][a-z_]+)\[(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\]h", value
    )
    if match is None:
        return value
    anchor, start, end = match.groups()
    anchor = anchor.replace("_", " ").replace("icu", "ICU")
    return f"{start} to {end} hours relative to {anchor}"


def _reader_anchor(anchor: str) -> str:
    return " ".join("ICU" if word == "icu" else word for word in anchor.split("_"))


def _executed_hour_spans(design: object) -> tuple[tuple[float, float], ...]:
    """The windows a design ran on: its whole grid and each grid window, or the
    landmark, the prevalent-exposure and the exposure windows.  A class model
    runs on no time window."""

    if isinstance(design, DataPreparationDesign):
        return tuple((window.start_hours, window.end_hours) for window in design.preparation.windows)
    if isinstance(design, FixedWindowRepresentationDesign):
        start, width = design.window_start_hours, design.window_width_hours
        cells = tuple(
            (float(start + index * width), float(start + (index + 1) * width))
            for index in range(design.n_windows)
        )
        return tuple(dict.fromkeys((
            (float(design.window_start_hours), float(design.window_end_hours)), *cells,
        )))
    if isinstance(design, LandmarkSurvivalDesign):
        cutoff = float(design.prevalent_exposure_cutoff_hours)
        window_end = float(design.exposure_window_end_hours)
        return tuple(dict.fromkeys((
            (0.0, float(design.landmark_hours)),
            (0.0, window_end),
            *(((0.0, cutoff),) if cutoff > 0 else ()),
            (cutoff, window_end),
            *(
                span
                for hour in design.prevalence_sensitivity_cutoffs_hours or ()
                for span in ((0.0, float(hour)), (float(hour), window_end))
            ),
        )))
    if isinstance(design, TargetTrialDesign):
        time_zero = float(design.time_zero_hours)
        grace_end = time_zero + float(design.grace_period_hours)
        return tuple(dict.fromkeys(((0.0, time_zero), (time_zero, grace_end), (0.0, grace_end))))
    if isinstance(design, LandmarkContinuousSurvivalDesign):
        return tuple(dict.fromkeys((
            (0.0, float(design.landmark_hours)),
            (
                float(design.exposure_window_start_hours),
                float(design.exposure_window_end_hours),
            ),
        )))
    return ()


def _design_text(design: object) -> str:
    """One closed sentence per executed design kind."""

    if isinstance(design, DataPreparationDesign):
        return design.reader_text(_quoted_source)
    if isinstance(design, FixedWindowRepresentationDesign):
        relation = "after" if design.window_start_hours >= 0 else "relative to"
        if design.window_evidence is None:
            eligibility = (
                f"with at least {design.minimum_observed_windows} observed windows"
            )
        elif design.window_evidence == "any_recorded_coordinate_value":
            eligibility = (
                "when at least one model coordinate was recorded in at least "
                f"{design.minimum_observed_windows} windows"
            )
        else:
            eligibility = (
                "when at least one SOFA-2 score was available in at least "
                f"{design.minimum_observed_windows} windows"
            )
        return (
            "Executed time design: each coordinate was summarized by its maximum in "
            f"{design.n_windows} consecutive {design.window_width_hours}-hour windows "
            f"from {design.window_start_hours} to {design.window_end_hours} hours "
            f"{relation} {_reader_anchor(design.anchor)}, and a record entered the "
            f"model {eligibility}"
        )
    if isinstance(design, LandmarkSurvivalDesign):
        return _survival_design_text(design)
    if isinstance(design, TargetTrialDesign):
        return _target_trial_design_text(design)
    if isinstance(design, LandmarkContinuousSurvivalDesign):
        return _continuous_survival_design_text(design)
    assert isinstance(design, LatentClassModelDesign)
    counts = design.candidate_class_counts
    if counts == list(range(counts[0], counts[-1] + 1)):
        grid = f"{counts[0]} to {counts[-1]}"
    else:
        grid = ", ".join(str(count) for count in counts[:-1]) + f" and {counts[-1]}"
    # A proportion, not a percentage: "5.00%" would bind to the class count 5
    # as readily as to the fraction 0.05 in the same summary.
    places = max(2, 1 - math.floor(math.log10(design.minimum_class_fraction)))
    proportion = f"{design.minimum_class_fraction:.{places}f}"
    if design.model_family == "latent_class_mixed_mode":
        model = (
            "a mixed-mode latent class model with categorical indicators "
            "(class-specific level probabilities) for the declared ordinal "
            "coordinates and Gaussian indicators for the pooled z-scores of any "
            f"continuous coordinate, fitted for {grid} classes"
        )
    else:
        model = (
            "a diagonal Gaussian latent class mixture fitted to pooled "
            f"coordinate-wise z-scores for {grid} classes"
        )
    return (
        f"Executed class model: {model}, with the class count chosen by the minimum "
        "Bayesian information criterion and a prespecified minimum class proportion "
        f"of {proportion} of records"
    )


def _days(values: Sequence[float]) -> str:
    text = [f"{value:g}" for value in values]
    return text[0] if len(text) == 1 else ", ".join(text[:-1]) + f" and {text[-1]}"


def _survival_design_text(design: LandmarkSurvivalDesign) -> str:
    """The landmark risk set, the model and the alternatives the suite ran."""

    # The onset column is the exposure source's first record of the exposure as
    # present (a suite signed before that: its first record of any value), not
    # a verified clinical onset: say so rather than "exposure began".  The PH
    # decision is the suite's typed rule (ProportionalHazardsTestOutcome): the
    # exposure term's test or the Bonferroni global test below alpha.
    present = design.exposure_onset_representation == "first_truthy_event_time"
    timing = (
        "the first time the exposure source recorded the exposure as present"
        if present
        else "the first recorded time of the exposure source"
    )
    recorded = "first recorded as present" if present else "first recorded"
    text = (
        "Executed survival design: the risk set comprised records alive and "
        f"observed at a landmark {design.landmark_hours:g} hours after "
        f"{_quoted_source(design.time_origin)}, with follow-up ending at day "
        f"{design.endpoint_horizon_days:g}; exposure timing was {timing}, which "
        "does not observe exposure begun before that record: exposed records "
        f"{recorded} at or before hour "
        f"{design.prevalent_exposure_cutoff_hours:g} were excluded, and those "
        f"{recorded} before hour {design.exposure_window_end_hours:g} formed the exposed group; "
        "a Cox proportional hazards model with Efron ties, adjusted for "
        f"{design.n_adjustment_covariates} prespecified covariates, estimated the "
        "exposure contrast with Wald intervals, and proportional hazards were "
        "tested with Schoenfeld residuals, judged violated when the test of the "
        "exposure term or a Bonferroni-adjusted global test over all model terms "
        f"rejected at a prespecified alpha of {design.proportional_hazards_alpha:g}"
    )
    # No result vocabulary ("hazard ratio", "confidence interval"): the numeric
    # binder would then accept only result fields for this sentence's numbers.
    if design.time_varying_cutpoints_days:
        split = f"split at days {_days(design.time_varying_cutpoints_days)} after the landmark"
        reason = design.interval_model_not_estimable_reason
        if reason == "runner_budget_exceeded":
            text += (
                f"; a piecewise Cox model {split} was prespecified for "
                "interval-specific contrasts and was unavailable within the execution budget"
            )
        else:
            text += (
                f"; interval-specific contrasts came from a piecewise Cox model {split}"
                f"{_INTERVAL_VARIANCE_WORDS[design.time_varying_variance_estimator]}"
                if reason is None
                else (
                    f"; a piecewise Cox model {split} was prespecified for "
                    "interval-specific contrasts and was not estimable, because "
                    f"{_INTERVAL_NOT_ESTIMABLE_WORDS[reason]}"
                )
            )
    if design.rmst_horizon_days is not None:
        text += (
            "; the restricted mean survival time difference was unadjusted over the "
            f"{design.rmst_horizon_days:g} days after the landmark"
        )
    if design.prevalence_sensitivity_cutoffs_hours:
        hours = [f"hour {hour:g}" for hour in design.prevalence_sensitivity_cutoffs_hours]
        analyses = (
            "a prespecified sensitivity analysis"
            if len(hours) == 1
            else "prespecified sensitivity analyses"
        )
        listed = hours[0] if len(hours) == 1 else (
            ", ".join(hours[:-1]) + f" or, separately, {hours[-1]}"
        )
        text += (
            f"; {analyses} of the prevalence definition also excluded the exposed "
            f"records {recorded} at or before {listed} and repeated the reported "
            "adjusted Cox contrast, with no record moved to the comparator group"
        )
    if design.n_adjustment_covariates:
        # The adjusted models drop records with a missing covariate; the
        # unadjusted estimates keep them.  Name both sets, without counts.
        models = "Cox models" if design.time_varying_cutpoints_days else "Cox model"
        whole = "the Kaplan-Meier curves" + (
            " and the restricted mean survival time difference"
            if design.rmst_horizon_days is not None else ""
        )
        text += (
            f"; the {models} used the records with complete covariate data, and "
            f"{whole} used the whole risk set"
        )
    return text


_WINDOW_SUMMARY_WORDS = {
    "max": "highest",
    "min": "lowest",
    "mean": "mean",
    "first": "first",
}


#: Why a prespecified interval model had no estimate, in the Methods' words.
_INTERVAL_NOT_ESTIMABLE_WORDS = {
    "follow_up_ends_by_final_cutpoint": "follow-up ended by its last cut point",
    "interval_without_event": "a follow-up interval had no event",
    "did_not_converge": "its fit did not converge",
    "invalid_contrast_variance": "an interval contrast had no valid variance",
    "non_finite_estimate": "its fit was not finite",
}


_INTERVAL_VARIANCE_WORDS = {
    None: "",
    "cluster_robust_sandwich": ", using robust (sandwich) standard errors clustered by patient",
    "delete_patient_jackknife": ", using delete-patient jackknife standard errors",
}


def _continuous_survival_design_text(design: LandmarkContinuousSurvivalDesign) -> str:
    """The landmark risk set of a continuous exposure, its model and its checks."""

    start = design.exposure_window_start_hours
    window = (
        f"in the first {design.exposure_window_end_hours:g} hours"
        if start == 0
        else f"from hour {start:g} to hour {design.exposure_window_end_hours:g}"
    )
    unit = (
        f" ({_quoted_source(design.exposure_unit)})"
        if design.exposure_unit is not None
        else ""
    )
    adjustment = (
        f", adjusted for {design.n_adjustment_covariates} prespecified covariates,"
        if design.n_adjustment_covariates
        else ""
    )
    step = design.exposure_increment
    spread = EXPOSURE_INCREMENT_SPREAD_WORDS[design.exposure_increment_spread]
    per_step = (
        f"per {exposure_step_text(step)} unit{'' if step == 1 else 's'} of the "
        "exposure's recorded "
        f"scale{unit}, the largest step of one, two or five times a power of ten "
        f"within the exposure's {spread} in the modelled records"
    )
    lower, upper = (
        f"{value:g}th"
        for value in (
            design.spline_knot_percentiles[0],
            design.spline_knot_percentiles[-1],
        )
    )
    cutpoints = _days(design.time_varying_cutpoints_days)
    split = f"split at days {cutpoints} after the landmark"
    reason = design.interval_model_not_estimable_reason
    intervals = (
        f"interval-specific associations came from a piecewise Cox model {split}"
        f"{_INTERVAL_VARIANCE_WORDS[design.time_varying_variance_estimator]}"
        if reason is None
        else (
            f"a piecewise Cox model {split} was prespecified for interval-specific "
            f"associations and was not estimable, because {_INTERVAL_NOT_ESTIMABLE_WORDS[reason]}"
        )
    )
    grouping = (
        "grouped the risk set by exposure tertile"
        if design.descriptive_grouping_reason is None
        else (
            "described the whole risk set, without exposure tertiles, because "
            + WHOLE_RISK_SET_REASON_WORDS[design.descriptive_grouping_reason]
        )
    )
    # No result vocabulary ("hazard ratio", "confidence interval"): the numeric
    # binder would then accept only result fields for this sentence's numbers.
    text = (
        "Executed survival design: the risk set comprised records alive and "
        f"observed at a landmark {design.landmark_hours:g} hours after "
        f"{_quoted_source(design.time_origin)}, with follow-up ending at day "
        f"{design.endpoint_horizon_days:g}, and a recorded exposure value: the "
        f"{_WINDOW_SUMMARY_WORDS[design.exposure_window_summary]} value of the "
        f"exposure source {window} after that origin; a Cox proportional hazards "
        f"model with Efron ties{adjustment} estimated the association {per_step}, "
        "with Wald intervals, and proportional hazards were tested "
        "with Schoenfeld residuals, judged violated when the test of the exposure "
        "term or a Bonferroni-adjusted global test over all model terms rejected "
        f"at a prespecified alpha of {design.proportional_hazards_alpha:g}; "
        f"{intervals}; "
        "the linear exposure term was compared with a restricted cubic spline "
        "with knots at the "
        + ", ".join(f"{value:g}th" for value in design.spline_knot_percentiles[:-1])
        + f" and {design.spline_knot_percentiles[-1]:g}th percentiles of the "
        "exposure by a likelihood-ratio test at a prespecified alpha of "
        f"{design.functional_form_alpha:g}, and when it rejected linearity while "
        f"proportional hazards held, the spline's contrasts at the {lower} and "
        f"{upper} percentiles against the median replaced the per-step "
        "association; the spline terms were also tested together against no "
        "exposure term; the proportional-hazards test used the linear term, so a "
        "misspecified linear form can appear as non-proportional hazards; the "
        f"descriptive tables and the Kaplan-Meier curves {grouping}"
    )
    if design.n_adjustment_covariates:
        # The adjusted models drop records with a missing covariate; the
        # Kaplan-Meier curves keep them.  Name both sets, without counts.
        text += (
            "; the Cox models used the records with complete covariate data, "
            "and the Kaplan-Meier curves used the whole risk set"
        )
    return text


_HOUR_TERM_WORDS = {
    "restricted_cubic_spline": "a restricted cubic spline of the hour",
    "linear": "a linear term in the hour",
    "none": "no hour term",
}


def _deaths(count: int, kind: str = "") -> str:
    return f"{count} {kind}death{'' if count == 1 else 's'}"


def _target_trial_design_text(design: TargetTrialDesign) -> str:
    """The emulated target trial: its timing, its weights and its uncertainty."""

    unmeasured = (
        f", {design.n_unmeasured_state_covariates} of them with an unmeasured "
        "state kept as its own category"
        if design.n_unmeasured_state_covariates
        else ""
    )
    low, high = design.weight_truncation_percentiles
    window_low, window_high = design.positivity_window_percent
    unit = "patient" if design.resampling_unit == "patient" else "ICU stay"
    after_discharge = design.deaths_timed_by_calendar_day
    untimed = design.other_deaths_timed_by_calendar_day
    timed_by_day = []
    if after_discharge:
        timed_by_day.append(f"{_deaths(after_discharge)} after hospital discharge")
    if untimed:
        other = "other " if after_discharge else ""
        timed_by_day.append(f"{_deaths(untimed, other)} without a recorded time")
    calendar = ""
    if timed_by_day:
        verb = "was" if after_discharge + untimed == 1 else "were"
        calendar = f"; {' and '.join(timed_by_day)} {verb} timed by calendar day"
    if design.deaths_placed_at_icu_exit:
        calendar += (
            f", {design.deaths_placed_at_icu_exit} of them placed at the ICU exit "
            "because their day fell before it"
        )
    # No result vocabulary ("risk difference", "confidence interval"): the
    # numeric binder would then accept only result fields for its numbers.
    # The interval level is each result's own (its claim states "95% CI"); a
    # second copy here would give the binder two owners for one number.
    return (
        "Executed target trial design: records alive and in the ICU "
        f"{design.time_zero_hours:g} hours after ICU admission, with no recorded "
        "treatment start before then, were each cloned into a strategy that "
        f"starts the treatment within a {design.grace_period_hours:g}-hour grace "
        "period and one that does not start it then; a clone was censored when "
        "its record deviated from its strategy, and when it left the ICU within "
        "the grace period before starting for the starting strategy; pooled "
        f"logistic models with {_HOUR_TERM_WORDS[design.hour_terms]} and "
        f"{design.n_adjustment_covariates} prespecified covariates{unmeasured} "
        f"weighted the censoring by starting, and "
        f"{TARGET_TRIAL_EXIT_MODEL_WORDS[design.icu_exit_model_form]}; the weights "
        "were stabilized by models with the hour terms only, held constant after "
        "the grace period and used untruncated for the primary analysis, with "
        "sensitivity analyses truncating every weight of each strategy, in and "
        f"after the grace period, at the {ordinal(low)} and {ordinal(high)} "
        "percentiles of "
        "the weights that strategy carries past the grace period, and using no "
        "weights; weighted Kaplan-Meier estimates gave the "
        f"proportion dead by day {design.endpoint_horizon_days:g} under each "
        f"strategy; {design.bootstrap_resamples:g} bootstrap resamples by {unit}, "
        "each refitting every model, gave percentile intervals; the modelled "
        "probability of "
        f"starting within the grace period was checked against {window_low:g}% "
        f"and {window_high:g}%{calendar}"
    )


def _target_trial_assumptions_text(design: TargetTrialDesign) -> str:
    """The assumptions every estimate of an emulation rests on, as a limitation.

    Eligibility also needs the vital status at the horizon, which is known only
    after time zero; the eligibility flow counts the stays it leaves out.
    """

    return (
        "Target trial emulation assumptions: every estimate of the emulation "
        f"holds only under {TARGET_TRIAL_ASSUMPTION_PHRASE}, none of which the "
        "data can test; within the grace period the weights use the baseline covariates only, "
        "so a change in a record's condition after time zero that prompts the "
        "start of the treatment is not in the weight models; eligibility also "
        f"required a known vital status at day {design.endpoint_horizon_days}, "
        "which is learned only after time zero, so a stay whose follow-up ended "
        "earlier without a death was not in the trial"
    )


def _executed_design_facts(
    root: Path, records: Sequence[EvidenceRecord], grouped_exposures: set[str],
    spline_landmarks: set[float],
) -> list[ManuscriptMethodFact]:
    facts: list[ManuscriptMethodFact] = []
    for record in records:
        if not (
            record.kind == "statistic"
            and record.generation_mode == "deterministic_standard"
            and record.produced_by_step
            and Path(record.relative_path).name.endswith("step_summary.json")
        ):
            continue
        path = verified_run_evidence_path(root, record)
        if path is None:
            raise MethodFactAuthorityError("an executed design source has drifted")
        try:
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != record.sha256:
                raise MethodFactAuthorityError("executed design changed while being read")
            summary = json.loads(payload)
            if isinstance(summary, dict):
                if receipt := read_landmark_spline_receipt(summary):
                    if receipt.eligibility_predicate is None:
                        spline_landmarks.add(receipt.landmark_hours)
                    else:
                        facts.extend(
                            ManuscriptMethodFact(
                                source_field=rule.field, text=rule.text, source_sha256=record.sha256,
                                evidence_id=record.evidence_id, typed_values=rule.typed_values, section="cohort",
                            )
                            for rule in executed_landmark_methods(
                                receipt.landmark_hours, receipt.eligibility_predicate.observation_clock,
                                "scientific_runtime_receipt", clock_field="eligibility_predicate.observation_clock",
                            )
                        )
                if (
                    summary.get("status") == "ok"
                    and summary.get("analysis_family") == "grouped_table_one"
                    and isinstance(summary.get("group_by"), str)
                ):
                    grouped_exposures.add(summary["group_by"])
                flow = read_registered_landmark_cohort_flow(root, records, record, summary)
                if flow is not None:
                    facts.append(ManuscriptMethodFact(
                        source_field="cohort_flow.landmark_hours",
                        text=(
                            f"Executed landmark eligibility: at {flow.hours:g} hours from the registered time "
                            "origin, eligibility excluded negative event times, events at or before the "
                            "landmark, observation ending before the landmark, and records with missing "
                            "observation duration, while missing event times prevent eligibility assessment "
                            "and stop the analysis if the event was recorded"
                        ),
                        source_sha256=flow.table.sha256,
                        evidence_id=flow.table.evidence_id,
                        executed_hour_spans=((0.0, flow.hours),),
                        typed_values=(flow.hours,),
                    ))
                if (
                    exposure_outcome_distribution_result_receipt_valid(summary)
                    and summary.get("denominator_policy") == "all_declared_rows"
                    and summary.get("missing_outcome_policy") == "fail_closed"
                ):
                    facts.append(ManuscriptMethodFact(
                        source_field=f"{record.produced_by_step}.missing_outcome_policy",
                        text=(
                            "Executed binary outcome counting: the distribution used the recorded "
                            "outcome status for every record in its bound cohort, including early events, "
                            "short stays and records without event times when present, with outcome "
                            "ascertainment ending at the registered binary endpoint and requiring a "
                            "recorded outcome for each record"
                        ),
                        source_sha256=record.sha256,
                        evidence_id=record.evidence_id,
                    ))
            raw = summary.get(EXECUTED_METHOD_DESIGN_KEY) if isinstance(summary, dict) else None
            if raw is None:
                continue
            design = validate_executed_method_design(raw)
            if isinstance(design, LandmarkContinuousSurvivalDesign):
                # This suite records its interval covariance in the receipt.
                receipt = summary.get("scientific_runtime_receipt")
                if (
                    isinstance(receipt, dict)
                    and receipt.get("time_varying_variance_estimator") == DEFAULT_TIME_VARYING_VARIANCE
                ):
                    design = design.model_copy(update={
                        "time_varying_variance_estimator": DEFAULT_TIME_VARYING_VARIANCE,
                    })
        except (OSError, UnicodeError, ValueError) as exc:
            raise MethodFactAuthorityError("an executed design cannot be reproduced") from exc
        source_field = f"{record.produced_by_step}.{EXECUTED_METHOD_DESIGN_KEY}"
        facts.append(
            ManuscriptMethodFact(
                source_field=source_field,
                text=_design_text(design),
                source_sha256=record.sha256,
                evidence_id=record.evidence_id,
                executed_hour_spans=_executed_hour_spans(design),
                typed_values=design.numeric_values() if isinstance(design, DataPreparationDesign) else (),
                executed_design=design,
            )
        )
        if isinstance(design, TargetTrialDesign):
            facts.append(
                ManuscriptMethodFact(
                    source_field=f"{source_field}.assumptions",
                    text=_target_trial_assumptions_text(design),
                    source_sha256=record.sha256,
                    evidence_id=record.evidence_id,
                    section="limitations",
                )
            )
    return facts


def load_manuscript_method_facts(
    *,
    root: Path,
    records: Sequence[EvidenceRecord],
) -> tuple[ManuscriptMethodFact, ...]:
    grouped: set[str] = set()
    spline_landmarks: set[float] = set()
    executed = _executed_design_facts(root, records, grouped, spline_landmarks)
    return (
        *_context_facts(root, records, grouped, spline_landmarks),
        *executed,
        *_archived_baseline_availability(root, records),
    )


def _context_facts(
    root: Path, records: Sequence[EvidenceRecord], grouped_exposures: set[str],
    spline_landmarks: set[float],
) -> tuple[ManuscriptMethodFact, ...]:
    sources = [record for record in records if record.evidence_id == "research_context"]
    if not sources:
        return ()
    if len(sources) != 1:
        raise MethodFactAuthorityError("method facts require one context source")
    source = sources[0]
    if (
        source.kind,
        source.producer,
        source.generation_mode,
        source.produced_by_step,
    ) != (
        "log",
        "pipeline",
        "system",
        None,
    ):
        raise MethodFactAuthorityError(
            "method facts require the pipeline context owner"
        )
    path = verified_run_evidence_path(root, source)
    if path is None:
        raise MethodFactAuthorityError(
            "method context source is missing or has drifted"
        )
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source.sha256:
            raise MethodFactAuthorityError("method context changed while being read")
        raw = json.loads(payload)
        # Legacy untyped context artifacts gain no new authority.
        if (
            not isinstance(raw, dict)
            or raw.get("schema_version") not in _TYPED_CONTEXT_VERSIONS
        ):
            return ()
        context = parse_research_context(raw)
    except (OSError, UnicodeError, ValueError) as exc:
        raise MethodFactAuthorityError("method context cannot be reproduced") from exc

    facts: list[ManuscriptMethodFact] = []
    if len(spline_landmarks) == 1 and context.user_preferences is not None:
        (hours,) = spline_landmarks
        facts.extend(
            ManuscriptMethodFact(
                source_field=rule.field, text=rule.text, source_sha256=source.sha256,
                typed_values=rule.typed_values, section="cohort",
            )
            for rule in landmark_methods(context.user_preferences.sensitivity_specs, hours)
        )
    facts.extend(_optional_context_timing_facts(context, source))
    selected = [
        (context.primary_exposure, "selected exposure"),
        (context.target_outcome, "primary outcome"),
    ]
    grouped = grouped_exposures - {name for name, _ in selected}
    selected.extend(
        (variable.name, "grouped exposure") for variable in context.variables
        if variable.name in grouped
        and getattr(variable.observation_semantics, "kind", None) == "positive_only_event"
    )
    for name, role in selected:
        if name is None:
            continue
        matches = [
            (index, variable)
            for index, variable in enumerate(context.variables)
            if variable.name == name
        ]
        if len(matches) != 1:
            raise MethodFactAuthorityError(
                "selected method variable is missing or ambiguous"
            )
        index, variable = matches[0]

        def add(field: str, label: str, value: str | None) -> None:
            if value:
                facts.append(
                    ManuscriptMethodFact(
                        source_field=f"variables[{index}].{field}",
                        text=f"Recorded {label} for the {role}: {_quoted_source(value)}",
                        source_sha256=source.sha256,
                    )
                )

        add("description", "source definition", variable.description)
        if role == "primary outcome" and context.endpoint is not None:
            if context.endpoint.name == name:
                add("endpoint.censoring_rule", "follow-up end rule", context.endpoint.censoring_rule)
        if variable.analysis_window:
            window_role = (
                variable.analysis_window_role or "observation_window"
            ).replace("_", " ")
            add("analysis_window", window_role, _window_text(variable.analysis_window))
        definition = variable.clinical_definition
        if definition is not None:
            add(
                "clinical_definition.definition_time_anchor",
                "clinical definition time anchor",
                definition.definition_time_anchor.replace("_", " ")
                if definition.definition_time_anchor
                else None,
            )
            add(
                "clinical_definition.validation_status",
                "clinical-validation status",
                definition.validation_status.replace("_", " ")
                if definition.validation_status
                else None,
            )
            conformance = definition.database_conformance.get(context.cohort.database)
            add(
                "clinical_definition.database_conformance." + context.cohort.database,
                "source-database conformance",
                conformance.replace("_", " ") if conformance else None,
            )
        semantics = variable.observation_semantics
        if (
            semantics is not None and semantics.kind == "positive_only_event"
            and semantics.representative_column == variable.name
        ):
            label = definition.definition if definition else variable.name.replace("_", " ")
            add("observation_semantics", "event coding",
                f"For {label}, the reconciled binary representation counts concordant "
                "event-negative records with zero or null flag values as no recorded event, "
                "while the registered event representation leaves the treatment of missing "
                "raw inputs during flag derivation unspecified")
    facts.extend(_grouping_facts(context.cohort.provenance, source_sha256=source.sha256))
    return tuple(facts)


def _optional_context_timing_facts(context, source):
    for index, window in enumerate(context.time_windows):
        start, end = window.start_hours, window.end_hours
        if math.isfinite(start) and math.isfinite(end) and start < end:
            yield ManuscriptMethodFact(
                source_field=f"time_windows[{index}]",
                text=f"The registered analysis window spanned {start:g} to {end:g} hours relative to "
                     f"{_reader_anchor(window.anchor)}",
                source_sha256=source.sha256,
                typed_values=(start, end),
                section="cohort",
                required=False,
            )
    specs = getattr(context.user_preferences, "sensitivity_specs", ())
    candidates = [(index, spec) for index, spec in enumerate(specs) if spec.landmark_hours is not None]
    if len(candidates) == 1:
        (index, spec), = candidates
        yield ManuscriptMethodFact(
            source_field=f"user_preferences.sensitivity_specs[{index}].landmark_hours",
            text=f"The registered sensitivity landmark was {spec.landmark_hours:g} hours after ICU admission",
            source_sha256=source.sha256,
            typed_values=(spec.landmark_hours,),
            section="cohort",
            required=False,
        )


def _grouping_facts(
    provenance: Mapping[str, Any],
    *,
    source_sha256: str,
) -> list[ManuscriptMethodFact]:
    """Reproduce each grouping level's rule and numbers from verified parameters.

    Legacy groupings without parameters give no facts. Markup-bearing rules
    give no reader sentence; inconsistent parameters and levels fail closed.
    """

    raw = provenance.get(EXPOSURE_GROUP_LABELS_KEY)
    if raw is None:
        raw = []
    if not isinstance(raw, list) or any(not isinstance(item, Mapping) for item in raw):
        raise MethodFactAuthorityError(
            "recorded exposure groupings are not a list of records"
        )
    stated = [
        (index, item)
        for index, item in enumerate(raw)
        if item.get("parameters") is not None
    ]
    if any(
        not isinstance(item.get("variable"), str) or not item["variable"].strip()
        for _index, item in stated
    ):
        raise MethodFactAuthorityError("a recorded exposure grouping names no column")
    names = grouping_reader_labels([item for _index, item in stated])
    facts: list[ManuscriptMethodFact] = []
    for index, item in stated:
        try:
            rules = read_grouping_rules(item["parameters"])
            # Historical Methods are rebound by exact regenerated text.
            # Unversioned contexts must keep the wording they were issued with.
            texts = grouping_rule_texts(
                item["parameters"], wording_version=item.get("rule_wording_version", 1),
            )
            values = grouping_rule_values(item["parameters"])
            levels = read_level_labels(item.get("levels"), levels=len(rules.levels))
        except ExposureGroupRuleError as exc:
            raise MethodFactAuthorityError(
                "a recorded exposure grouping cannot be reproduced"
            ) from exc
        if (
            item.get("concept") != rules.concept
            or item.get("scale") != rules.scale
            or [(level["code"], level["group"]) for level in levels]
            != [(rules.codes[level], level) for level in rules.levels]
        ):
            raise MethodFactAuthorityError(
                "a recorded exposure grouping's levels are not the ones its parameters form"
            )
        written = [
            "Recorded exposure grouping for the grouped exposure: "
            f"{names[item['variable']]} level {rules.codes[level]}: {texts[level]}"
            for level in rules.levels
        ]
        if any(reads_as_markup(text) for text in written):
            continue
        facts.extend(
            ManuscriptMethodFact(
                source_field=f"cohort.provenance.{EXPOSURE_GROUP_LABELS_KEY}[{index}].levels[{position}]",
                text=text,
                source_sha256=source_sha256,
                typed_values=values[level],
            )
            for position, (level, text) in enumerate(zip(rules.levels, written))
        )
    return facts
