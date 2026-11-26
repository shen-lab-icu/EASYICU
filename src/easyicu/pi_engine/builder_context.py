from typing import Literal

from pydantic import ConfigDict, TypeAdapter, ValidationError
from typing_extensions import TypedDict

REFERENCE = "Hernán and Robins (2016), doi:10.1093/aje/kwv254, and Causal Inference What If, ch. 22"
RULES = dict.fromkeys(("tte_eligibility_order@1", "tte_time_zero@1"), REFERENCE)


class CriterionWindow(TypedDict):
    start_hours: float
    end_hours: float


class EligibilityCriterion(TypedDict):
    criterion_id: str
    key: str
    action: Literal["include", "exclude"]
    window: CriterionWindow
    missing_policy: Literal["complete_case", "treat_as_not_met", "exclude"]
    n_before: int | str
    n_excluded: int | str
    n_remaining: int | str


class PopulationSpec(TypedDict):
    index_stay: Literal["all", "first", "first_per_hospitalization"]
    bounds: dict[str, float | None]
    criteria: list[EligibilityCriterion]


class TimeZero(TypedDict):
    anchor: Literal["icu_admission", "icu_landmark"]
    time_zero_hours: float
    binding_policy: Literal["first_time_all_criteria_hold"]


class CohortSize(TypedDict):
    rounded_n: int | None
    suppressed: bool


class VariableDescriptor(TypedDict):
    dtype: str
    role: Literal["concept", "outcome"]


class PopulationContextRecord(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1]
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
        return _RECORD.validate_python(build.get("population_context"))
    except ValidationError:
        return None


def builder_context_fields(database, arguments, data):
    """Project the guarded builder metadata in the applied flow order."""
    rules = data["definitions"][0].get("population_rules")
    if not rules or not (rules.get("criteria") or rules.get("landmark")):
        return {}
    flow = data["cohort_flow"]
    predicates, criteria = rules.get("criteria", {}), []
    before = flow["source_icu_stays"]["n"]
    for step, counts in flow.items():
        remaining = counts["n"]
        if step in predicates:
            rule = predicates[step]
            window = {k: rule["window"][k] for k in CriterionWindow.__annotations__}
            cells = dict(
                n_before=before, n_excluded=counts["excluded"], n_remaining=remaining
            )
            criteria.append(dict(rule, criterion_id=step, window=window) | cells)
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
        binding_policy="first_time_all_criteria_hold",
    )
    outcomes = {
        col["key"] if isinstance(col, dict) else col
        for col in arguments.get("outcomes", ())
    }
    variables = {}
    for key, column in data["columns"].items():
        role = "outcome" if key in outcomes else "concept"
        variables[key] = VariableDescriptor(dtype=column["dtype"], role=role)
    size = data.get("n_rows")
    n = size if isinstance(size, int) else None
    record = PopulationContextRecord(
        schema_version=1,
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
