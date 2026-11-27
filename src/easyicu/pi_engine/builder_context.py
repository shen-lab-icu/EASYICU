from typing import Literal

from easyicu.research_agent.icu_rules import (
    aggregation_rule_for,
    classify_variable,
    declared_ordinal_levels,
)

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import Annotated, NotRequired, TypedDict

REFERENCE = "Hernán and Robins (2016), doi:10.1093/aje/kwv254, and Causal Inference What If, ch. 22"
RULES = dict.fromkeys(("tte_eligibility_order@1", "tte_anchor@1"), REFERENCE)
RULES |= dict.fromkeys(("tte_time_zero@1", "tte_followup_origin@1"), REFERENCE)
RULES["tte_strategy_assignment@1"] = REFERENCE


RoundedCount = Annotated[int, Field(ge=0, multiple_of=10)]
Suppressed = Annotated[str, Field(pattern=r"^<(?:[1-9][0-9]+)$")]


class CriterionWindow(TypedDict):
    start_hours: float
    end_hours: float


class EligibilityCriterion(TypedDict):
    criterion_id: str
    key: str
    action: Literal["include", "exclude"]
    window: CriterionWindow
    missing_policy: Literal["complete_case", "treat_as_not_met", "exclude"]
    n_before: RoundedCount | Suppressed
    n_excluded: RoundedCount | Suppressed
    n_remaining: RoundedCount | Suppressed


class PopulationSpec(TypedDict):
    index_stay: Literal["all", "first", "first_per_hospitalization"]
    bounds: dict[str, float | None]
    criteria: list[EligibilityCriterion]


class TimeZero(TypedDict):
    anchor: Literal["icu_admission", "icu_landmark", "first_eligible_event"]
    time_zero_hours: float
    binding_policy: Literal["candidate", "first_time_all_criteria_hold"]
    event_concept: NotRequired[str]


class CohortSize(TypedDict):
    rounded_n: RoundedCount | None
    suppressed: bool


class VariableDescriptor(TypedDict):
    dtype: str
    role: str
    description: NotRequired[str]
    is_ordinal: NotRequired[bool]
    ordinal_levels: NotRequired[list[int]]
    source_concept: NotRequired[str]
    source_support: NotRequired[str]
    timing: NotRequired[Literal["first_positive"]]
    unit: NotRequired[str]
    unit_normalization: NotRequired[str]
    allowed_aggregations: NotRequired[list[str]]


class PopulationContextRecord(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)

    generation: NotRequired[str]
    schema_version: Annotated[int, Field(ge=1, le=1)]
    database: str
    population: PopulationSpec
    time_zero: TimeZero
    dialysis: dict[str, str | list[str]]
    cohort_size: CohortSize
    variables: dict[str, VariableDescriptor]
    definitions: dict[str, str]


_RECORD = TypeAdapter(PopulationContextRecord)


def population_context_from_build(build) -> PopulationContextRecord | None:
    try:
        raw = build.get("population_context")
        record = _RECORD.validate_python(raw)
    except ValidationError:
        return None
    zero, size, dialysis = (record[k] for k in ("time_zero", "cohort_size", "dialysis"))
    hour = zero["time_zero_hours"]
    if record != raw or size["suppressed"] != (size["rounded_n"] is None):
        return None
    earliest = int(zero["anchor"] == "icu_landmark")
    latest = 0 if zero["anchor"] == "icu_admission" else 72
    if not earliest <= hour <= latest:
        return None
    bound = zero["anchor"] == "first_eligible_event"
    if bound != bool(zero.get("event_concept")) or bound == (
        zero["binding_policy"] == "candidate"
    ):
        return None
    status = dialysis.get("status")
    if status not in {
        "disabled",
        "empty_cohort",
        "applied",
        "unavailable",
    } or not isinstance(dialysis.get("used"), list):
        return None
    if dialysis.get("kind") != ("not_typed" if status == "unavailable" else None):
        return None
    for row in record["population"]["criteria"]:
        window = row["window"]
        if not float("-inf") < window["start_hours"] < window["end_hours"] <= hour:
            return None
    for key, variable in record["variables"].items():
        if "ordinal_levels" in variable:
            levels = variable["ordinal_levels"]
            if (
                not 0 < len(levels) <= 25
                or levels != sorted(set(levels))
                or tuple(levels) != declared_ordinal_levels(key)
            ):
                return None
    return record


def builder_context_fields(database, params, data, generation, event):
    """Project the guarded builder metadata in the applied flow order."""
    rules = data["definitions"][0].get("population_rules")
    flow = data["cohort_flow"]
    predicates, criteria = rules.get("criteria", {}), []
    before = flow.get("source_icu_stays", {}).get("n", data["n_rows"])
    for step, counts in flow.items():
        remaining = counts["n"]
        if step in predicates:
            rule = predicates[step]
            window = {k: rule["window"][k] for k in CriterionWindow.__annotations__}
            cells = dict(
                n_before=before, n_excluded=counts["excluded"], n_remaining=remaining
            )
            criteria.append(
                {
                    field: value
                    for field, value in (
                        dict(rule, criterion_id=step, window=window) | cells
                    ).items()
                    if field != "pre_icu_info"
                }
            )
        before = remaining
    screen = rules["chronic_dialysis"]
    dialysis = dict(status=screen["status"], used=screen.get("used", []))
    if dialysis["status"] == "unavailable":
        dialysis["kind"] = "not_typed"
    bounds = {key: rules[key] for key in rules if key.startswith(("age_", "los_"))}
    landmark = rules.get("landmark")
    anchor = "icu_landmark" if landmark else "icu_admission"
    time_zero = TimeZero(
        anchor="first_eligible_event" if event else anchor,
        time_zero_hours=landmark["hours"] if landmark else 0.0,
        binding_policy="first_time_all_criteria_hold" if event else "candidate",
    )
    if event:
        time_zero["event_concept"] = event
    outcomes = {column.key for column in params.outcome_columns()}
    outcomes.update((landmark or {}).get("time_columns", ()))
    variables = {}
    for key, column in data["columns"].items():
        role = "outcome" if key in outcomes else "concept"
        variables[key] = VariableDescriptor(dtype=column["dtype"], role=role)
    for row in data["definitions"][1:]:
        fields = ("source_concept", "source_support", "timing")
        variable = variables[row["key"]]
        hint = classify_variable(row["key"], variable["dtype"])
        variable.update({key: row[key] for key in fields if row.get(key)})
        disclosures = row.get("rule_elements", {}).values()
        descriptions = (r["disclosure"] for r in disclosures if r["applied"])
        if description := " ".join(filter(None, descriptions))[:2000]:
            variable["description"] = description
        recorded_unit = row.get("units")
        if unit := recorded_unit if isinstance(recorded_unit, str) else hint.unit:
            variable.update(unit=unit, unit_normalization="as_recorded")
        variable["allowed_aggregations"] = [
            rule.value for rule in aggregation_rule_for(hint.role, hint.kind)
        ]
        if hint.ordinal_levels:
            variable["ordinal_levels"] = list(hint.ordinal_levels)
        if hint.is_ordinal:
            variable.update(
                is_ordinal=True,
                role="ordinal_score",
            )
    size = data.get("n_rows")
    n = size if isinstance(size, int) else None
    record = PopulationContextRecord(
        schema_version=1,
        generation=generation,
        database=database,
        dialysis=dialysis,
        definitions=RULES,
        population=PopulationSpec(
            index_stay=rules["index_stay"], bounds=bounds, criteria=criteria
        ),
        time_zero=time_zero,
        cohort_size=CohortSize(rounded_n=n, suppressed=n is None),
        variables=variables,
    )
    return {"population_context": _RECORD.validate_python(record)}


def to_research_context(record, path, protocol, question):
    size = record["cohort_size"]
    cohort = dict(database=record["database"], cohort_name=path.stem, provenance=size)
    cohort["n_stays"] = size["rounded_n"] or 0
    outcome = protocol.outcome.key
    variables = []
    for name, item in record["variables"].items():
        hint = classify_variable(name, item["dtype"])
        fields = {
            key: value
            for key, value in item.items()
            if key not in {"source_support", "timing"}
        }
        fields.update(
            name=name,
            valid_range=list(hint.valid_range) if hint.valid_range else None,
            aggregation_default=hint.aggregation_default.value,
            role="outcome"
            if name == outcome
            else item["role"].replace("concept", "other"),
        )
        variables.append(fields)
    exposure = protocol.exposure.key if protocol.exposure else None
    roles = dict(target_outcome=outcome, primary_exposure=exposure)
    return dict(cohort=cohort, variables=variables, research_question=question, **roles)
