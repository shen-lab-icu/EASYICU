"""Aggregate data preparation audits for run-local PI tables."""

import stat
from functools import partial
from pathlib import Path

from pydantic import Field

from easyicu.concept.provenance import ExportDataProvenance
from easyicu.concept.provenance_capture import ExtractionProvenanceCapture
from easyicu.databases.profiles import normalize_database_key
from easyicu.datasource import registered_source_config
from easyicu.research_agent.concept_dict_audit import compute_concept_dict_fingerprint
from easyicu.research_agent.contracts.model_terms import (
    ModelTermSpec,
    OutlierRule,
    ScalingCoding,
)
from easyicu.research_agent.execution.model_matrix import compile_model_terms
from easyicu.research_agent.methods.missing import (
    apply_outliers,
    database_preparation_status,
    standardize_columns,
)
from easyicu.research_agent.methods.rcs_dose_response import rcs_basis
from easyicu.resources import load_dictionary
from sklearn.model_selection import GroupShuffleSplit

from ..contracts import ToolResult
from ..guard import _identifier
from ..receipts import read_builder_definitions, read_population_context
from ..tools_methods import _execute, _read
from ..tools_w6_common import Column, Spec, require, rounded
from ._preparation_imputation import Cox, Missing, imputation


class Table(Spec):
    table_path: str


class Unit(Table):
    column: Column


class Outliers(Table):
    rules: list[OutlierRule] = Field(min_length=1, max_length=40)


class Coding(Table):
    terms: list[ModelTermSpec] = Field(min_length=1, max_length=40)
    choices: list[ScalingCoding] = Field(default_factory=list, max_length=40)
    training_seed: int | None = Field(default=None, ge=0, lt=2**32, strict=True)


def _execute_preparation(ctx, params, *, model, run):
    def calculate(params, ctx):
        data = run(ctx, model.model_validate(params))
        return ToolResult(status="ok", summary="Preparation analyzed.", data=data)

    return _execute(params, ctx, run=calculate)


def _table(ctx, params):
    rel = Path(params.table_path)
    if rel.parts != ("tables", rel.name) or rel.suffix != ".parquet":
        raise ValueError
    path = ctx.workspace / rel
    entry = path.lstat()
    if path.resolve() != path or not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError
    return entry


def _rows(ctx, params, columns, *, grouped=False, risk_set=None):
    if any(_identifier(col) or col == "patient_key" for col in columns):
        raise ValueError
    before = _table(ctx, params)
    private = ("patient_key",) if grouped else ()
    frame = _read(params, ctx, columns, private=private, risk_set=risk_set)
    after = _table(ctx, params)
    if (before.st_ino, before.st_mtime_ns) != (after.st_ino, after.st_mtime_ns):
        raise ValueError
    if any(dtype.kind in "mM" for dtype in frame[columns].dtypes):
        raise ValueError
    return frame


def _partition(frame, seed, ctx):
    groups = frame["patient_key"]
    if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
        raise ValueError
    splitter = GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=seed)
    train, score = next(splitter.split(frame, groups=groups))
    require(ctx, groups.iloc[train].nunique(), groups.iloc[score].nunique())
    return train, score


def _source(ctx, params):
    _table(ctx, params)
    context = read_population_context(ctx, params.table_path)
    if context is None:
        raise ValueError
    build = next(
        row
        for row in read_builder_definitions(ctx)
        if row.get("path") == params.table_path
        and row.get("population_context") == context
    )

    def source_key(label):
        label = label.strip().lower().replace("_", "-").removesuffix("-demo")
        return normalize_database_key(label)

    database, bound = map(source_key, (context["database"], ctx.source["database"]))
    if database != bound:
        raise ValueError
    current = compute_concept_dict_fingerprint().to_dict()
    captured = build.get("concept_dict_fingerprint", {})
    matches = all(
        captured.get(key) == current[key] for key in current if key.endswith("_sha")
    )
    return {row["key"]: row for row in build["definitions"]}, database, matches


def _status(definition, database, matches):
    concept = definition["source_concept"]
    captured = None
    if concept and matches and not definition.get("definition_references"):
        config = registered_source_config(database)
        dictionary = load_dictionary(include_sofa2=True, source_name=database)
        capture = ExtractionProvenanceCapture()
        capture.record(
            dictionary=dictionary,
            source_config=config,
            concepts=[concept],
            cohort_contract={},
        )
        captured = ExportDataProvenance.model_validate(capture.finish())
    return database_preparation_status(captured, concept)


def units(ctx, params):
    definitions, database, matches = _source(ctx, params)
    status = _status(definitions[params.column], database, matches)
    for record in status.values():
        record["measurement_coordinate_available"] = record.pop("time_values_available")
        record["unit_conversions"] = {
            f"rule_{i}": rule for i, rule in enumerate(record["unit_conversions"], 1)
        }
    return {"variable": params.column, "database_status": status}


def outliers(ctx, params):
    columns = [rule.variable for rule in params.rules]
    definitions, database, matches = _source(ctx, params)
    for column in columns:
        definition = definitions[column]
        raw = _status(definition, database, matches)[database]["raw_values_available"]
        if definition["aggregation"] != "none" or not raw:
            raise ValueError
    frame = _rows(ctx, params, columns)
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes):
        raise ValueError
    _, receipts = apply_outliers(frame, params.rules, raw_variables=columns)
    audit = {}
    for rule, receipt in zip(params.rules, receipts, strict=True):
        key = "removed" if rule.rule == "range_filter" else "capped"
        # Omit the action count when its complement has insufficient support.
        left = receipt["observed_before"] - receipt[key]
        counts = rounded(ctx, affected_n=receipt[key], left_n=left)
        count = counts["affected_n"] if counts["left_n"] else None
        audit[rule.variable] = rule.model_dump() | {key + "_n": count}
    return {"database": database, "audit": audit}


def coding(ctx, params):
    terms = {term.name: term for term in params.terms}
    choices = {choice.variable: choice for choice in params.choices}
    if len(choices) != len(params.choices) or choices.keys() - terms.keys():
        raise ValueError
    grouped = params.training_seed is not None
    frame = _rows(ctx, params, list(terms), grouped=grouped)
    if grouped:
        frame = frame.iloc[_partition(frame, params.training_seed, ctx)[0]][list(terms)]
    exposure = next(
        (term.name for term in params.terms if term.role == "exposure"), None
    )
    design = compile_model_terms(frame, terms=params.terms, exposure=exposure)
    for name, term in terms.items():
        require(ctx, int(frame[name].count()))
        if term.levels:
            require(ctx, *frame[name].value_counts().tolist())
        choice = choices.get(name)
        if choice and choice.reference_level not in (None, term.reference_level):
            raise ValueError
        transforms = choice and (choice.standardize or choice.spline_knots)
        if transforms and term.coding != "continuous":
            raise ValueError

    train, _, scales = standardize_columns(frame, frame.iloc[:0], params.choices)
    stats = {r["variable"]: dict(mean=r["mean"], scale=r["scale"]) for r in scales}
    records = {}
    for i, (name, term) in enumerate(terms.items(), 1):
        record = dict(variable=name, coding=term.coding, **stats.get(name, {}))
        if term.reference_level is not None:
            record["reference_level"] = f"Level {term.reference_level}"
        knots = choices[name].spline_knots if name in choices else ()
        if knots:
            if name == exposure:
                raise ValueError
            basis = rcs_basis(train[name].dropna().to_numpy(), knots=knots)
            record["knots"] = {f"knot_{j}": x for j, x in enumerate(knots, 1)}
            columns = [f"{name}__rcs_{j}" for j in range(basis.as_array().shape[1])]
        else:
            columns = [
                key
                for key, source in design.source_by_design_column.items()
                if source == name
            ]
        records[f"term_{i}"] = record | {"design_columns": columns}
    scope = "training_partition_only" if grouped else "analysis_cohort"
    return {"fit_scope": scope, "design": records}


def missing(ctx, params):
    spec = params.model
    cox = isinstance(spec, Cox)
    rows = _rows(
        ctx, params, spec.columns(), grouped=not cox, risk_set=spec if cox else None
    )
    return imputation(ctx, spec, rows, _partition)


METHODS = [
    dict(
        key=key,
        hub_keys=[key],
        params_model=model,
        run=partial(_execute_preparation, model=model, run=run),
        summary=summary,
    )
    for key, model, run, summary in (
        ("outlier_rules", Outliers, outliers, "Audit fixed-bound removal or capping."),
        ("unit_harmonisation", Unit, units, "Read build-bound unit conversion status."),
        ("scaling_coding", Coding, coding, "Audit scaling and coding."),
        ("missing_data", Missing, missing, "Compare imputation policies."),
    )
]
