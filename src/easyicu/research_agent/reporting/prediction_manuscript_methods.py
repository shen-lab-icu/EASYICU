"""Project the registered prediction design into Methods and check its timing."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import re

from ...utils.death_time_semantics import DEATH_STATUS
from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..contracts.manuscript_sentence_context import prose_sentences
from ..contracts.prediction_validation import FROZEN_MODEL_INPUT, FrozenLogisticModel
from ..planning.adjustment_authority import host_outer_feature_window_end_hours
from ..planning.analysis_types import canonical_analysis_family
from ..planning.cohort_eligibility import (
    ICU_LENGTH_OF_STAY_CONCEPT,
    POPULATION_TIME_ZERO_ANCHORS,
    event_status_read_by_its_time,
    icu_stay_kept_after_hours,
    predicate_context_column,
)
from ..planning.cohort_contract import event_status_reading
from ..research_context.concept_population import context_data_constraints
from ..research_context.materialization_window import host_materialization_window_hours
from .cohort_and_diagnostic_facts import _format_reader_number
from .manuscript_labels import paper_language_display_labels
from .manuscript_source_name import registered_source_database_name
from .manuscript_text_primitives import _replace_section_body_safe, _sections
from .prediction_report_facts import _case_failed, _case_results, _primary_output, _value

_COHORT_HEADING = "Study design and cohort"
_PREDICTION_ESTIMATOR_LABELS = {"logistic_regression_l2": "L2-penalised logistic regression"}
_ADMISSION = re.compile(
    r"\b(?:at|on)\s+(?:(?:the|ICU|hospital)\s+){0,2}(?:admission|arrival|entry)\b"
    r"|\b(?:admission|arrival)[- ]time\s+(?:predictions?|risk scores?)", re.I,
)
_PREDICTION = re.compile(r"\b(?:predict\w*|risk scor\w*|scor\w*|forecast\w*)\b", re.I)
_PATIENT_SPLIT = (
    "Patient groups were shuffled into development and validation partitions, "
    "keeping all stays from the same patient in one partition"
)
_WRITER_ROSTER = re.compile(
    r"^(?:the\s+)?(?:(?:primary|candidate|model)\s+)?(?:predictors?|predictor\s+(?:set|roster))\s+"
    r"(?:included|were|consisted of|comprised|was|contained)\b", re.I,
)
_ABBREVIATED_PREDICATE = re.compile(
    r"(?:\b(?:eligib\w*|predicate|filter\w*|retained|included|excluded)\b.*)"
    r"(?:>=?|<=?|==?)\s*[-+]?\d", re.I,
)


@dataclass(frozen=True)
class CohortMethod:
    text: str
    field: str
    evidence_id: str
    sha256: str

    @property
    def scaffold(self):
        return f"{self.text} {{evidence:{self.evidence_id}}}."


def _anchor(anchor):
    return "ICU admission" if anchor in POPULATION_TIME_ZERO_ANCHORS else anchor.replace("_", " ")


def _window_text(window):
    anchor = _anchor(window["anchor"])
    start, end = (float(window[key]) for key in ("start_offset_hours", "end_offset_hours"))
    start_text = f"{start:g} hours after {anchor}" if start >= 0 else f"{-start:g} hours before {anchor}"
    if not math.isfinite(start):
        start_text = "the start of observation"
    if not math.isfinite(end):
        return f"from {start_text} through the end of observation"
    end_text = f"{end:g} hours after {anchor}" if end >= 0 else f"{-end:g} hours before {anchor}"
    return f"from {start_text} up to but excluding {end_text}"


def _predicate_text(side, predicate, context, labels):
    concept = predicate["concept_id"]
    aggregation = predicate["aggregation"]
    variables = {variable.name: variable for variable in context.variables}
    column = predicate_context_column(variables, concept, aggregation)
    name = labels.get(column) or labels.get(concept) or concept.replace("_", " ")
    if concept == ICU_LENGTH_OF_STAY_CONCEPT and name.casefold() in {"los icu", "los_icu"}:
        name = "ICU length of stay"
    unit = getattr(variables.get(column), "unit", None)
    if not unit and concept == ICU_LENGTH_OF_STAY_CONCEPT:
        unit = "days"
    op, value = predicate["op"], predicate.get("value")
    window = predicate["time_window"]
    timing = _window_text(window)
    prefix = "Eligibility required" if side == "inclusion" else "Eligibility excluded stays with"
    reading = event_status_reading(op, value)
    timed = (
        reading and math.isfinite(float(window["end_offset_hours"]))
        and window["anchor"] in POPULATION_TIME_ZERO_ANCHORS
        and event_status_read_by_its_time(variables, concept)
    )
    if timed:
        event = "death" if concept == DEATH_STATUS else f"the {name} event"
        condition = f"no recorded {event}" if reading == "absence" else f"a recorded {event}"
        text = f"{prefix} {condition} {timing}, based on the recorded event time"
    else:
        if op in {"missing", "not_missing"}:
            condition = "missing" if op == "missing" else "recorded"
            test = f"{name} to be {condition}" if side == "inclusion" else f"{condition} {name}"
        else:
            values = value if isinstance(value, list) else [value]
            rendered = ", ".join(
                f"{item}{' ' + unit if unit and type(item) in (int, float) else ''}" for item in values
            )
            test = f"{name} {'=' if op == '==' else op} {rendered}"
        text = f"{prefix} {test} (registered {aggregation} summary {timing})"
    missing = predicate.get("missing_policy")
    if missing == "exclude":
        text += ", with stays excluded when the criterion could not be evaluated"
    elif missing == "retain":
        text += ", with stays retained when the criterion could not be evaluated"
    elif missing == "stop":
        text += ", with analysis stopping if the criterion could not be evaluated"
    return text, reading if timed else None


def prediction_cohort_methods(registered_plan, registered_context):
    """Return exact reader sentences and landmark from the two verified definitions."""
    if not registered_plan or not registered_context[1]:
        return (), None
    record, plan, prefix = registered_plan
    context_record, context = registered_context
    if canonical_analysis_family(plan.get("analysis_type")) != "prediction_model":
        return (), None
    cohort = plan.get("cohort") or {}
    inclusion = cohort.get("inclusion") or []
    exclusion = cohort.get("exclusion") or []
    labels = paper_language_display_labels(context, plan.get("display_labels"), include_unlabeled=True)
    registered_window = host_outer_feature_window_end_hours(context)
    landmark = registered_window
    kept_after = icu_stay_kept_after_hours(context, inclusion=inclusion)
    if landmark is None and kept_after:
        # Older registered contexts can omit the outer window, while the risk
        # set's own predicate still records when its stay requirement is decided.
        if any(
            item["concept_id"] == ICU_LENGTH_OF_STAY_CONCEPT and item["op"] == ">"
            and item["time_window"]["anchor"] in POPULATION_TIME_ZERO_ANCHORS
            and float(item["time_window"]["end_offset_hours"]) == kept_after
            for item in inclusion
        ):
            landmark = kept_after

    methods = []
    if landmark is not None and landmark > 0:
        source = context_record if registered_window is not None else record
        field = f"{prefix}cohort.inclusion"
        if source is context_record:
            field = "time_windows"
            if host_materialization_window_hours(context) is not None:
                window = context_data_constraints(context)["materialization_window"]
                hours = "hours" if window.get("hours") is not None else "observation_hours"
                field = f"user_preferences.data_constraints.materialization_window.{hours}"
        methods.append(CohortMethod(
            f"The prediction landmark was {landmark:g} hours after ICU admission", field,
            source.evidence_id, source.sha256,
        ))
    elif landmark in (None, 0):
        methods.append(CohortMethod(
            "The model made predictions at ICU admission", "time_windows",
            context_record.evidence_id, context_record.sha256,
        ))

    time_filtered_death = False
    for side, predicates in (("inclusion", inclusion), ("exclusion", exclusion)):
        for index, predicate in enumerate(predicates):
            text, timed = _predicate_text(side, predicate, context, labels)
            field = f"{prefix}cohort.{side}[{index}]"
            methods.append(CohortMethod(text, field, record.evidence_id, record.sha256))
            if (
                predicate["concept_id"] == DEATH_STATUS
                and (side, timed) in {("inclusion", "absence"), ("exclusion", "occurrence")}
                and float(predicate["time_window"]["end_offset_hours"]) == landmark
            ):
                time_filtered_death = True
                timing = "Deaths at or after the landmark did not trigger this exclusion"
                if predicate.get("missing_policy") in (None, "retain"):
                    timing += ", and deaths without a recorded time were retained by this rule"
                if context.target_outcome == DEATH_STATUS:
                    timing += ". Retained stays with a recorded death counted as outcome events"
                methods.append(CohortMethod(
                    f"Stays with a recorded death in this window were excluded from the prediction risk set. {timing}",
                    field, record.evidence_id, record.sha256,
                ))
    if landmark and kept_after and kept_after >= landmark:
        methods.append(CohortMethod(
            "Stays ending at or before the landmark were excluded by the ICU length-of-stay requirement, "
            "including early discharges and stays ending in death",
            f"{prefix}cohort.inclusion", record.evidence_id, record.sha256,
        ))
    if landmark and not time_filtered_death and not any(
        item["concept_id"] == DEATH_STATUS for item in (*inclusion, *exclusion)
    ):
        methods.append(CohortMethod(
            "There was no separate exclusion based on time of death. "
            "Early deaths could remain if the stay met the ICU length-of-stay requirement",
            f"{prefix}cohort", record.evidence_id, record.sha256,
        ))
    return tuple(methods), landmark


def _frozen_model(evidence, output):
    outputs = output.summary.get("output_files") or {}
    name = outputs.get(FROZEN_MODEL_INPUT)
    if not isinstance(name, str):
        return None
    candidates = [
        record for key in output.active_ids if (record := evidence.get(key)) is not None
        and record.produced_by_step == output.step_id
        and evidence_artifact_basename_stem(Path(record.relative_path), key) == Path(name).stem
    ]
    if len(candidates) != 1:
        return None
    record = candidates[0]
    path = verified_run_evidence_path(evidence.root, record)
    if path is None or path.suffix != ".json":
        return None
    try:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != record.sha256:
            return None
        model = FrozenLogisticModel.model_validate_json(raw)
    except (OSError, ValueError):
        return None
    if [predictor.concept for predictor in model.predictors] != output.summary.get("predictor_roster"):
        return None
    return record


def _remove_sentences(text, predicate):
    removals = [item for item in prose_sentences(text) if predicate(text[item.start:item.end])]
    for item in reversed(removals):
        text = text[:item.start] + text[item.end:]
    return text.strip()


def _insert_methods(text, heading, sentences, *, replace_sentences=None):
    match = re.search(
        rf"(?ms)^### {re.escape(heading)}[ \t]*(?:\n|\Z)(?P<body>.*?)(?=^##(?:#)?[ \t]+|\Z)", text,
    )
    if match is None:
        return text
    body = match["body"].strip()
    if replace_sentences:
        body = _remove_sentences(body, replace_sentences)
    lines = [line for line in dict.fromkeys(sentences) if line not in body.splitlines()]
    if not lines and body == match["body"].strip():
        return text
    replacement = "\n\n".join((*lines, body)).strip()
    return text[:match.start("body")] + f"\n{replacement}\n\n" + text[match.end("body"):]


def admission_prediction_sentence(sentence):
    if not _PREDICTION.search(sentence):
        return False
    wording = re.sub(r"\b(?:measurements?|predictors?|features?|data|values?)\s+"
                     r"(?:(?:recorded|measured|available|collected)\s+)?"
                     r"(?:at|on)\s+(?:ICU\s+)?(?:admission|arrival)\b", "", sentence, flags=re.I)
    return bool(_ADMISSION.search(wording))


def _place_prediction_abstract_aim(scaffold, context_source, plan):
    record, context = context_source
    abstract = _sections(scaffold).get("Abstract")
    if context is None or abstract is None:
        return scaffold
    outcome = context.target_outcome
    labels = paper_language_display_labels(context, getattr(plan, "display_labels", None), include_unlabeled=True)
    label = labels.get(outcome, str(outcome or "").replace("_", " ")).strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z '\-]*", label):
        return scaffold
    cohort = context.cohort
    provenance = cohort.provenance or {}
    unit = {"icu_stay": "ICU stays", "patient": "patients"}.get(provenance.get("analysis_unit"))
    database = registered_source_database_name(cohort.database, include_demo_release=False)
    population = f"eligible {unit}" if unit else "the eligible study cohort"
    if database:
        population += f" in {database}"
    background = re.search(r"(?mis)^\*\*Background:\*\*(?P<body>.*?)(?=^\*\*[^*\n]+:\*\*|\Z)", abstract)
    if background and label.casefold() in background["body"].casefold() and _PREDICTION.search(background["body"]):
        return scaffold
    aim = f"The aim was to predict {label} among {population} {{evidence:{record.evidence_id}}}."
    if background:
        index = background.start("body")
        abstract = f"{abstract[:index]} {aim}\n\n{abstract[index:].lstrip()}"
    else:
        abstract = f"**Background:** {aim}\n\n{abstract}"
    return _replace_section_body_safe(scaffold, "Abstract", abstract)


def place_prediction_methods(scaffold, *, evidence, records, plan, roster_projected=False):
    output = _primary_output(evidence, records, plan)
    if output is None:
        return scaffold
    from .registered_plan_sources import _registered_context, _registered_plan

    evidence_records = evidence.records()
    context_source = _registered_context(evidence, evidence_records)
    plan_source = _registered_plan(evidence, evidence_records)
    scaffold = _place_prediction_abstract_aim(scaffold, context_source, plan)
    cohort_rules, landmark = prediction_cohort_methods(plan_source, context_source)
    methods = _sections(scaffold).get("Methods")
    if methods is not None:
        owned = {rule.text for rule in cohort_rules}
        methods = _insert_methods(
            methods, _COHORT_HEADING, (rule.scaffold for rule in cohort_rules),
            replace_sentences=(
                lambda sentence: bool(_ABBREVIATED_PREDICATE.search(sentence))
                and not any(sentence.startswith(rule) for rule in owned)
            ) if owned else None,
        )
        summary, row = output.summary, output.row
        roster = summary.get("predictor_roster") or ()
        if (not (roster_projected and plan_source and plan_source[2])
                and roster and all(isinstance(name, str) and name.strip() for name in roster)):
            labels = paper_language_display_labels(
                context_source[1], getattr(plan, "display_labels", None), include_unlabeled=True,
            )
            names = ", ".join(labels.get(name, name.replace("_", " ")) for name in roster)
            methods = _insert_methods(
                methods, "Variables",
                (f"The executed primary model used these predictors: {names} "
                 f"{{evidence:{output.summary_record.evidence_id}}}.",),
                replace_sentences=_WRITER_ROSTER.match,
            )
        statements = []
        table_token = f"{{evidence:{output.table.evidence_id}}}"
        summary_token = f"{{evidence:{output.summary_record.evidence_id}}}"
        estimator = _PREDICTION_ESTIMATOR_LABELS.get(row.get("model"))
        if estimator and estimator.casefold() not in methods.casefold():
            statements.append(f"The primary prediction model used {estimator} {table_token}.")
        if str(row.get("patient_overlap_n")) == "0" and row.get("split_seed"):
            statements.append(f"{_PATIENT_SPLIT} {table_token}.")
            fraction = _value(row, "validation_fraction")
            if fraction is not None and 0 < fraction < 1:
                percent = _format_reader_number(100 * fraction)
                statements.append(f"The validation split targeted {percent}% of patient groups {table_token}.")
        preparation = (summary.get("data_preparation") or {}).get("plan") or {}
        strategy = (preparation.get("missing_data") or {}).get("strategy")
        if strategy == "complete_case":
            statements.append(f"The primary model used stays with complete predictor data within each partition {summary_token}.")
        elif strategy == "multiple_imputation":
            statements.append(f"The primary prediction pipeline used multiple imputation {summary_token}.")
        elif row.get("preprocessing_fit_scope") == "development_partition_only":
            statements.append(
                "The primary pipeline imputed missing numeric predictors with development-set medians and "
                f"categorical predictors with development-set modes {table_token}."
            )
        if any(not _case_failed(case) and _value(case, "auroc") is not None
               for _, case in _case_results(output)):
            statements.append(
                "The complete-case sensitivity refit used stays with observed values for every predictor "
                f"within the original patient split {summary_token}."
            )
        model = _frozen_model(evidence, output)
        statements.append(
            f"The fitted coefficients and intercept are available in the registered frozen model "
            f"{{evidence:{model.evidence_id}}}." if model else
            f"The fitted coefficients and intercept are not reported in the registered outputs {summary_token}."
        )
        methods = _insert_methods(methods, "Statistical analysis", statements)
        scaffold = _replace_section_body_safe(scaffold, "Methods", methods)
    if landmark and (discussion := _sections(scaffold).get("Discussion")):
        corrected = _remove_sentences(discussion, admission_prediction_sentence)
        if corrected != discussion:
            scaffold = _replace_section_body_safe(scaffold, "Discussion", corrected)
    return scaffold
