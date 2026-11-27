from typing import Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import Annotated, NotRequired, TypedDict

REFERENCE = "Hernán and Robins (2016), doi:10.1093/aje/kwv254, and Causal Inference What If, ch. 22"
RULES = dict.fromkeys(("tte_eligibility_order@1", "tte_anchor@1"), REFERENCE)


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
    anchor: Literal["icu_admission", "icu_landmark"]
    time_zero_hours: float
    binding_policy: Literal["candidate"]


class CohortSize(TypedDict):
    rounded_n: RoundedCount | None
    suppressed: bool


class VariableDescriptor(TypedDict):
    dtype: str
    role: Literal["concept", "outcome"]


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
    if not (hour == 0 if zero["anchor"] == "icu_admission" else 1 <= hour <= 72):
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
    return record


def builder_context_fields(database, params, data, generation):
    """Project the guarded builder metadata in the applied flow order."""
    rules = data["definitions"][0].get("population_rules")
    if not (params.landmark_hours or params.population.model_fields_set):
        return {}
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
    dialysis = dict(status=screen["status"], used=screen["used"])
    if dialysis["status"] == "unavailable":
        dialysis["kind"] = "not_typed"
    bounds = {key: rules[key] for key in rules if key.startswith(("age_", "los_"))}
    landmark = rules.get("landmark")
    time_zero = TimeZero(
        anchor="icu_landmark" if landmark else "icu_admission",
        time_zero_hours=landmark["hours"] if landmark else 0.0,
        binding_policy="candidate",
    )
    outcomes = {column.key for column in params.outcome_columns()}
    outcomes.update((landmark or {}).get("time_columns", ()))
    variables = {}
    for key, column in data["columns"].items():
        role = "outcome" if key in outcomes else "concept"
        variables[key] = VariableDescriptor(dtype=column["dtype"], role=role)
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
