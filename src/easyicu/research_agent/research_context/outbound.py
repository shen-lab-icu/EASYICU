"""Single deny-by-default projection for content leaving the host."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import asdict
from typing import Any, Iterable, Mapping, Optional, Sequence

from ..authority.table_one_binding import (
    table_one_code_token_value_map,
    table_one_private_code_label_map,
)
from ..schema import AnalysisStep, ResearchContext
from easyicu.databases.profiles import database_display_name
from ..gates.publication_disclosure import is_subject_count_name, small_cell_value
from ..concept_availability import variable_source_unavailability
from ..planning.adjustment_authority import AdjustmentSetAuthority
from .prompt_variables import (
    compact_fixed_window_trajectory_prompt,
    project_observed_domain,
)

SUPPRESSED_COUNT = "suppressed"
# Proportions of a count; a measured rate (heart_rate, infusion_rate) is not one.
_PROPORTION_NAME = re.compile(
    r"(?:^|_)(?:fraction|frac|pct|percent|percentage|proportion|share|prevalence|incidence"
    r"|(?:event|outcome|missing|mortality|death|response|positivity|complete)_rate)(?:_|$)"
)
_METADATA_COUNTS = frozenset({
    "n_unique", "n_columns", "source_count", "module_count", "file_count",
    "returned_count", "artifact_count", "table_count",
    "withheld_claim_count", "withheld_review_claim_count",
    "group_variable_count", "plan_step_count", "query_count", "variable_count", "figure_count",
})
_METADATA_COUNT_PATHS = frozenset({
    ("study_literature_authority", "result_count"),
    ("screening", "retrieval_candidate_count"),
})


def project_outbound_counts(value: Any, *, key: str = "", parent: str = "") -> Any:
    """Project aggregate counts for model egress, never mutate the local evidence.

    All model-facing counts from 1 through SMALL_CELL_BELOW - 1 use the
    ``suppressed`` token. Zero and counts at or above the publication owner's
    threshold remain exact. Measurements, units, windows and method settings
    retain their semantics. Apply this after each owner's allow-list projection.
    """
    if isinstance(value, Mapping):
        projected = {
            name: project_outbound_counts(
                item, key="count" if key in {"counts", "icd_counts"} else str(name), parent=key,
            )
            for name, item in value.items()
        }
        # An exact proportion beside its denominator restores a suppressed
        # count (0.025 x 120 = 3, 11-03 review), so it is suppressed with it.
        if any(projected[name] == SUPPRESSED_COUNT and item != SUPPRESSED_COUNT
               for name, item in value.items()):
            projected = {
                name: SUPPRESSED_COUNT if _PROPORTION_NAME.search(str(name))
                and isinstance(item, (int, float)) and not isinstance(item, bool) else item
                for name, item in projected.items()
            }
        return projected
    if isinstance(value, (list, tuple)):
        return [project_outbound_counts(item, key=key, parent=parent) for item in value]
    if (parent, key) in _METADATA_COUNT_PATHS:
        return value
    # Numeric evidence stores address leaves with dotted/indexed field paths.
    key = re.sub(r"\[\d+\]", "", key).rsplit(".", 1)[-1].removeprefix("statistic:")
    count_field = (
        is_subject_count_name(key)
        or "_n_" in key
        or key in {"cohort_size", "matched_rows", "total_rows", "rows", "stays", "patients",
                   "source_total", "selected_before_icd"}
    )
    if count_field and key not in _METADATA_COUNTS and small_cell_value(value) is not None:
        return SUPPRESSED_COUNT
    return value


def complementary_suppressed_fields(claims: Any) -> set[tuple[str, str, str]]:
    """Return ``(step_id, evidence_id, source_field)`` of claim leaves to withhold.

    Claims are split from mappings leaf by leaf, so a suppressed small count no
    longer sits beside its siblings. Within one parent object that holds a
    suppressed subject count, withhold every proportion or percentage that
    equals count/total or (total - count)/total (also by name), and every
    published count other than the largest (the total), because
    ``total - other count`` recovers the suppressed count.
    """
    groups: dict[tuple[str, str, str], list[Any]] = {}
    for claim in claims:
        field = str(claim.source_field)
        parent = field.rsplit(".", 1)[0] if "." in field else ""
        groups.setdefault((claim.step_id, claim.evidence_id, parent), []).append(claim)

    def leaf(claim: Any) -> str:
        return re.sub(r"\[\d+\]", "", str(claim.source_field)).rsplit(".", 1)[-1].removeprefix("statistic:")

    withheld: set[tuple[str, str, str]] = set()
    for members in groups.values():
        # Probe the owner's count-name rule with a small cell value.
        counts = [c for c in members if project_outbound_counts(1, key=c.source_field) == SUPPRESSED_COUNT
                  and leaf(c) not in _METADATA_COUNTS]
        hidden = [c for c in counts if small_cell_value(c.canonical) is not None]
        if not hidden:
            continue
        visible = [c for c in counts if c not in hidden]
        top = max((c.canonical for c in visible), default=None)
        numerators = [c.canonical for c in hidden]
        denominators = [c.canonical for c in visible if c.canonical > 0]
        numerators += [d - h for d in denominators for h in numerators[: len(hidden)]]
        for claim in visible:
            if claim.canonical != top:
                withheld.add((claim.step_id, claim.evidence_id, claim.source_field))
        for claim in members:
            if claim in counts:
                continue
            value = claim.canonical
            by_name = bool(_PROPORTION_NAME.search(leaf(claim)))
            by_value = any(
                abs(value - num / d) <= 0.0051 + 0.01 * abs(num / d)
                or abs(value - 100 * num / d) <= 0.051 + 0.01 * abs(100 * num / d)
                for d in denominators for num in numerators
            )
            if by_name or by_value:
                withheld.add((claim.step_id, claim.evidence_id, claim.source_field))
    return withheld


def project_outbound_count_text(text: str) -> str:
    """Protect count assignments in already-curated Writer digest text."""
    pattern = re.compile(
        r'(?<![A-Za-z0-9_.:])(?P<prefix>"?(?P<key>[A-Za-z_][A-Za-z0-9_.:]*)"?\s*[:=]\s*)'
        r'(?P<quote>"?)(?P<number>\d+(?:\.\d+)?)(?P=quote)(?![\d.eE])'
    )

    def replace(match: re.Match[str]) -> str:
        if project_outbound_counts(match["number"], key=match["key"]) == SUPPRESSED_COUNT:
            return match["prefix"] + json.dumps(SUPPRESSED_COUNT)
        return match[0]

    return pattern.sub(replace, text)


_CTAS_DEFAULT_BY_ICU_AGGREGATION_RULE = {
    "any": "any",
    "mean_or_median": "mean",
    "median_only": "median",
    "max_or_last": "max",
    "sum": "sum",
    "first_value": "first",
}


def _aggregation_hint(variable: Any) -> Optional[str]:
    """Translate an ICU aggregation policy into planner-safe CTAS vocabulary."""

    rule = variable.aggregation_default
    if rule is None:
        return None
    ctas_default = _CTAS_DEFAULT_BY_ICU_AGGREGATION_RULE.get(rule.value)
    if ctas_default is None:
        return None
    return (
        f"agg_default={ctas_default} "
        f"(icu_rule={rule.value}; translate alternatives per CTAS constraints)"
    )


def _compact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): compacted
            for key, item in value.items()
            if (compacted := _compact(item)) not in (None, "", [], {}, ())
        }
    if isinstance(value, (list, tuple)):
        return [
            item
            for value in value
            if (item := _compact(value)) not in (None, "", [], {}, ())
        ]
    return value


_OUTCOME_SOURCE_LABELS = {
    "icu_mortality": "ICU mortality",
    "hospital_mortality": "hospital mortality",
    "mortality_28d": "28-day mortality",
    "mortality_30d": "30-day mortality",
    "time_to_event_endpoint": "a time-to-event endpoint",
    "length_of_stay": "a length-of-stay outcome",
    "readmission": "a readmission outcome",
}
_SAFE_CONCEPT_REFERENCE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_SAFE_MATERIALIZED_REPRESENTATIONS = frozenset(
    {
        "window_numeric_first",
        "window_numeric_max",
        "window_numeric_mean",
        "window_numeric_min",
        "window_nonnull_count",
        "window_measurement_status",
        "window_first_time",
        "window_last_time",
        "first_truthy_event_time",
    }
)


def _safe_derived_concept_references(
    variable: Any,
    *,
    known_concepts: set[str],
) -> list[str]:
    """Project bounded concept identifiers without forwarding free-form text."""

    return [
        value
        for raw in list(variable.derived_from_concepts or ())[:16]
        if (value := str(raw or "").strip())
        and _SAFE_CONCEPT_REFERENCE_RE.fullmatch(value)
        and value.casefold() in known_concepts
    ]


def _outcome_semantics(variable: Any) -> dict[str, Any]:
    """Render host-bound outcome semantics without forwarding caveat prose."""

    source_concept = str(variable.source_concept or "").strip()
    label = _OUTCOME_SOURCE_LABELS.get(source_concept)
    return _compact(
        {
            "definition": variable.description,
            "source_concept": source_concept or None,
            "host_binding": (
                f"For this analysis, '{variable.name}' is explicitly treated as "
                f"{label} because that is what the typed outcome binding declares."
                if label
                else None
            ),
        }
    )


def outbound_safe_context_payload(
    context: ResearchContext,
    *,
    variable_names: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Return the only patient-derived context shape allowed out of process."""

    selected = (
        None
        if variable_names is None
        else {str(name).lower() for name in variable_names}
    )
    known_concepts = {
        value.casefold()
        for variable in context.variables
        for raw in (variable.name, variable.source_concept)
        if (value := str(raw or "").strip())
        and _SAFE_CONCEPT_REFERENCE_RE.fullmatch(value)
    }
    variables: list[dict[str, Any]] = []
    for variable in context.variables:
        if selected is not None and variable.name.lower() not in selected:
            continue
        projected_domain = project_observed_domain(variable.observed_domain)
        if variable.observed_domain is not None:
            for flag in ("is_binary", "is_constant"):
                if isinstance(variable.observed_domain.get(flag), bool):
                    projected_domain[flag] = variable.observed_domain[flag]
        role = variable.role.value
        variables.append(
            _compact(
                {
                    "name": variable.name,
                    # A count or availability flag is not the underlying
                    # clinical value. This closed enum is safe transport, not
                    # patient content, and must not disappear for companions.
                    "role": role,
                    "dtype": variable.dtype,
                    "unit": variable.unit,
                    "plausibility_range": variable.valid_range,
                    "range_policy": (
                        "flag_only" if variable.valid_range is not None else None
                    ),
                    "out_of_range_action": (
                        "retain_and_flag" if variable.valid_range is not None else None
                    ),
                    "source_concept": (
                        variable.source_concept if role != "meta" else None
                    ),
                    "derived_from_concepts": (
                        _safe_derived_concept_references(
                            variable,
                            known_concepts=known_concepts,
                        )
                        if role != "meta"
                        else None
                    ),
                    "source_unavailability": [
                        asdict(receipt)
                        for receipt in variable_source_unavailability(
                            variable, context.cohort.database,
                        )
                    ],
                    "outcome_semantics": (
                        _outcome_semantics(variable) if role == "outcome" else None
                    ),
                    "is_ordinal": True if variable.is_ordinal else None,
                    "ordinal_cardinality": (
                        len(variable.ordinal_levels)
                        if variable.ordinal_levels
                        else None
                    ),
                    "allowed_aggregations": (
                        [item.value for item in variable.allowed_aggregations]
                        if [item.value for item in variable.allowed_aggregations]
                        != ["any"]
                        else None
                    ),
                    "aggregation_default": (
                        variable.aggregation_default.value
                        if variable.aggregation_default is not None
                        else None
                    ),
                    "materialized_representation": (
                        variable.unit_normalization
                        if variable.unit_normalization
                        in _SAFE_MATERIALIZED_REPRESENTATIONS
                        else None
                    ),
                    "aggregation_hint": _aggregation_hint(variable),
                    "observed_shape": projected_domain,
                    "analysis_window": variable.analysis_window,
                    "analysis_window_role": variable.analysis_window_role,
                    "clinical_definition": (
                        variable.clinical_definition.model_dump(mode="json")
                        if variable.clinical_definition is not None
                        else None
                    ),
                    "temporal_resolution": variable.temporal_resolution,
                    "fixed_window_trajectory": (
                        variable.fixed_window_trajectory.model_dump(mode="json")
                        if variable.fixed_window_trajectory is not None
                        else None
                    ),
                    "missingness_semantics": variable.missingness_semantics,
                    "observation_semantics": (
                        variable.observation_semantics.model_dump(mode="json")
                        if variable.observation_semantics is not None
                        else None
                    ),
                    "forbidden_transformations": variable.forbidden_transformations,
                    "missingness": (
                        {
                            "fraction_missing": variable.missingness.fraction_missing,
                            "n_missing": variable.missingness.n_missing,
                            "n_total": variable.missingness.n_total,
                            "raw_n_missing": variable.missingness.raw_n_missing,
                            "eligible_n": variable.missingness.eligible_n,
                            "not_applicable_n": (
                                variable.missingness.not_applicable_n
                            ),
                            "severity": variable.missingness.missingness_severity,
                        }
                        if variable.missingness is not None
                        else None
                    ),
                }
            )
        )
    preferences = context.user_preferences
    study_preferences = (
        preferences.model_dump(
            mode="json",
            exclude_none=True,
            exclude={"extra_notes"},
        )
        if preferences is not None
        else None
    )
    if (
        isinstance(study_preferences, dict)
        and preferences is not None
        and preferences.covariate_selection == "planner_selectable"
    ):
        # Preserve the historic prompt shape when the new authority is not in
        # use. The default is host semantics, not extra Provider prose.
        study_preferences.pop("covariate_selection", None)

    payload = _compact(
        {
            "schema": "easyicu.outbound_safe_context/2",
            "research_question": context.research_question,
            "cohort": {
                "cohort_name": context.cohort.cohort_name,
                "database": context.cohort.database,
                "database_display_name": database_display_name(
                    context.cohort.database, include_demo_release=False
                ),
                "n_stays": context.cohort.n_stays,
                "n_patients": context.cohort.n_patients,
                "inclusion_contract": context.cohort.inclusion_criteria,
                "exclusion_contract": context.cohort.exclusion_criteria,
                "id_columns": context.cohort.id_columns,
                "time_columns": context.cohort.time_columns,
                "outcome_columns": context.cohort.outcome_columns,
                "requested_outcome_columns": context.cohort.requested_outcome_columns,
            },
            "primary_exposure": context.primary_exposure,
            "target_outcome": context.target_outcome,
            "time_windows": [
                {
                    "name": window.name,
                    "start_hours": window.start_hours,
                    "end_hours": window.end_hours,
                    "anchor": window.anchor,
                }
                for window in context.time_windows
            ],
            "temporal_constraints": [
                {
                    "relation": constraint.relation,
                    "anchor_event": constraint.anchor_event,
                    "target_concept": constraint.target_concept,
                    "start_hours": constraint.start_hours,
                    "end_hours": constraint.end_hours,
                    "aggregation_hint": constraint.aggregation_hint,
                    "executable_repr": constraint.executable_repr,
                }
                for constraint in context.temporal_constraints
            ],
            "cross_database_validation": context.cross_database_validation,
            # Persisted preferences can contain Agent proposals. Calling the
            # entire object explicit user choices fabricates their authorship.
            "study_preferences": study_preferences,
            "variables": variables,
        }
    )
    # ``_compact`` normally removes empty arrays.  Under exact adjustment
    # authority, however, [] is the bound positive decision to run an
    # unadjusted model, not missing information.  Preserve it in the outbound
    # Planner projection so the model sees the same typed distinction enforced
    # by the host validator.
    if (
        preferences is not None
        and preferences.covariate_selection == "exact"
        and isinstance(payload.get("study_preferences"), dict)
    ):
        payload["study_preferences"]["covariates"] = list(
            preferences.covariates
        )
    adjustment = AdjustmentSetAuthority.from_context(context)
    if adjustment.selection == "exact":
        # Family defaults bind even when saved preferences remain selectable.
        # Project after compaction so the explicit empty roster survives too.
        payload["adjustment_authority"] = adjustment.prompt_projection()
    return project_outbound_counts(payload)


def format_outbound_safe_context(
    context: ResearchContext,
    *,
    variable_names: Optional[Iterable[str]] = None,
    include_exploratory_profiles: bool = True,
    compact_variables: bool = False,
    writer_byte_limit: int | None = None,
) -> str:
    payload = outbound_safe_context_payload(context, variable_names=variable_names)
    if not include_exploratory_profiles:
        # Manuscript numbers come from the verified execution digest. Source
        # profiling counts and planner CTAS hints are neither model-population
        # results nor proof of an executed method. Keep definitions, windows,
        # units, observation/missingness semantics and every selected variable.
        for row in payload.get("variables", []):
            for key in ("observed_shape", "missingness", "aggregation_hint"):
                row.pop(key, None)
    selected = (
        None
        if variable_names is None
        else {str(name).lower() for name in variable_names}
    )
    trajectory_variables = [
        variable
        for variable in context.variables
        if variable.fixed_window_trajectory is not None
        and (selected is None or variable.name.lower() in selected)
    ]
    compact_projection = compact_fixed_window_trajectory_prompt(trajectory_variables)
    if compact_projection.shared_lines:
        trajectory_names = {name for name, _line in compact_projection.variable_lines}
        payload["variables"] = [
            row
            for row in payload.get("variables", [])
            if row.get("name") not in trajectory_names
        ]
        payload[
            "Shared fixed-window trajectory policies (binding for the member columns below)"
        ] = list(compact_projection.shared_lines)
        payload["fixed_window_trajectory_columns"] = list(
            compact_projection.variable_lines
        )
    def render(body: dict) -> str:
        return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    rendered = render(compact_variable_field_names(payload) if compact_variables else payload)
    if writer_byte_limit is None or len(rendered.encode()) <= writer_byte_limit:
        return rendered
    # The Writer receives executed methods, population and the adjustment roster
    # separately. These planner transport fields are not manuscript facts.
    omitted = 0
    for constraint in payload.get("temporal_constraints", ()):
        if (
            constraint.get("relation") not in {None, "unspecified"}
            and constraint.get("anchor_event") and constraint.get("target_concept")
        ):
            omitted += "executable_repr" in constraint
            constraint.pop("executable_repr", None)
    cohort = payload.get("cohort", {})
    for key in ("n_stays", "n_patients", "id_columns"):
        omitted += key in cohort
        cohort.pop(key, None)
    preferences = payload.get("study_preferences", {})
    adjustment = payload.get("adjustment_authority", {})
    for field, authority_field in (
        ("covariates", "scientific_covariates"), ("covariate_selection", "selection"),
        ("covariate_authority", "authority"), ("covariate_operationalizations", "operationalizations"),
    ):
        if field in preferences and preferences[field] == adjustment.get(authority_field):
            omitted += 1
            del preferences[field]
    if "scientific_covariates" in adjustment and (
        adjustment.get("operational_covariates") == adjustment["scientific_covariates"]
    ):
        del adjustment["operational_covariates"]
        adjustment["operational_covariates_same_as_scientific"] = True
    if omitted:
        payload["omitted_planning_field_count"] = omitted
    body = compact_variable_field_names(payload) if compact_variables else payload
    if (table := body.get("variables_table")) is not None:
        _factor_writer_variable_contracts(table, adjustment)
    # Return the complete required core for typed preflight if it still cannot fit.
    return render(body)


def _factor_writer_variable_contracts(table: dict, adjustment: dict) -> None:
    """Store shared schema values once and reference exact roster rows by index."""
    common = []
    for index, fields in enumerate(table["column_sets"]):
        members = [row[2] for row in table["rows"] if row[0] == index]
        shared = {
            pos: members[0][pos] for pos in range(len(fields))
            if all(values[pos] == members[0][pos] for values in members)
        } if len(members) > 1 else {}
        common.append({fields[pos]: value for pos, value in shared.items()})
        table["column_sets"][index] = [field for pos, field in enumerate(fields) if pos not in shared]
        for values in members:
            values[:] = [value for pos, value in enumerate(values) if pos not in shared]
    if any(common):
        table["shared_values_by_column_set"] = common
        table["encoding"] += " Also apply all shared values for the row's column_set_index."

    roster = adjustment.get("scientific_covariates", [])
    roster_set = set(roster)
    matching = [
        (index, names) for index, (_, names, _) in enumerate(table["rows"])
        if set(names) <= roster_set
    ]
    if roster and [name for _, names in matching for name in names] == roster:
        del adjustment["scientific_covariates"]
        adjustment["scientific_covariates_variable_rows"] = [index for index, _ in matching]
        adjustment["covariate_roster_encoding"] = (
            "Scientific covariates are the names, in order, from these zero-based variables_table rows."
        )


def compact_variable_field_names(payload: dict) -> dict:
    """Factor repeated keys and repeated variable contracts without loss.

    This transport representation is for Writer only. It does not alter the
    ResearchContext or give absent fields the meaning of explicit JSON nulls.
    Variables that agree on every field except their name share one row that
    lists the names: the summaries of one source concept, or the measurement
    companion of each concept, otherwise repeat the same window, unit, range
    and policy once per column. Rows keep the order in which each contract
    first appears. Small contexts keep their original representation when it
    is shorter.
    """

    variables = payload.get("variables")
    if "variables_table" in payload or not isinstance(variables, list) or not variables or not all(
        isinstance(row, dict) and isinstance(row.get("name"), str) for row in variables
    ):
        return payload
    field_sets: list[list[str]] = []
    rows: list[list[Any]] = []
    row_by_contract: dict[str, list[Any]] = {}
    for variable in variables:
        fields = sorted(field for field in variable if field != "name")
        if fields not in field_sets:
            field_sets.append(fields)
        index = field_sets.index(fields)
        values = [variable[field] for field in fields]
        contract = json.dumps([index, values], ensure_ascii=False, sort_keys=True)
        if contract not in row_by_contract:
            row_by_contract[contract] = [index, [], values]
            rows.append(row_by_contract[contract])
        row_by_contract[contract][1].append(variable["name"])
    candidate = {key: value for key, value in payload.items() if key != "variables"}
    candidate["variables_table"] = {
        "encoding": "Each row is [column_set_index, names, values]. Every variable in names has exactly these values, paired in order with that column set. All fields are binding; absent fields remain absent.",
        "column_sets": field_sets,
        "rows": rows,
    }
    def size(value: dict) -> int:
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())
    return candidate if size(candidate) < size(payload) else payload


_SAFE_RECORD_KEYS = frozenset(
    {
        "step_id",
        "status",
        "semantics_family",
        "returncode",
        "timed_out",
        "deterministic_code_fallback",
        "concept_audit_error_count",
        "concept_repair_attempts",
        "code_repair_attempts",
        "isolation_degraded",
        "dependency_step_id",
    }
)


def project_outbound_records(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Project completed records without summaries, labels, logs, or prose."""

    return [
        {
            **{key: record[key] for key in _SAFE_RECORD_KEYS if key in record},
            **(
                {"step_summary": project_outbound_step_summary(record["step_summary"])}
                if isinstance(record.get("step_summary"), Mapping)
                else {}
            ),
        }
        for record in records
    ]


_SAFE_PROBE_SCALAR_KEYS = frozenset(
    {
        "error_code",
        "n_columns",
        "n_rows",
        "outcome_rate",
        "status",
        "target_outcome",
    }
)


def project_outbound_probe(value: Mapping[str, Any]) -> dict[str, Any]:
    """Project the exact registered probe scalars; suffixes grant no authority."""

    return project_outbound_counts({
        str(key): item
        for key, item in value.items()
        if str(key) in _SAFE_PROBE_SCALAR_KEYS
        and (isinstance(item, (str, int, float, bool)) or item is None)
    })


def outbound_safe_script(step: Optional[AnalysisStep], script_text: str) -> str:
    """Replace host-only Table 1 literals in the audit-only script copy."""

    if step is None:
        return script_text
    mapping = table_one_private_code_label_map(step)
    if not mapping:
        return script_text
    try:
        tree = ast.parse(script_text)
    except SyntaxError as exc:
        raise ValueError(
            "cannot safely project Table 1 script for outbound audit"
        ) from exc

    class _Redactor(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:  # noqa: N802
            token = mapping.get((type(node.value).__name__, repr(node.value)))
            if token is None:
                return node
            return ast.copy_location(ast.Constant(value=token), node)

    return ast.unparse(_Redactor().visit(tree)) + "\n"


def restore_outbound_safe_script(step: Optional[AnalysisStep], script_text: str) -> str:
    """Restore host-only Table 1 values after an external repair response."""

    if step is None:
        return script_text
    mapping = table_one_code_token_value_map(step)
    if not mapping:
        return script_text
    try:
        tree = ast.parse(script_text)
    except SyntaxError as exc:
        raise ValueError("cannot restore Table 1 labels from repaired code") from exc

    class _Restorer(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:  # noqa: N802
            if isinstance(node.value, str) and node.value in mapping:
                return ast.copy_location(ast.Constant(value=mapping[node.value]), node)
            return node

    return ast.unparse(_Restorer().visit(tree)) + "\n"


_SAFE_TEXT_KEYS = frozenset(
    {
        "status",
        "state",
        "severity",
        "validator",
        "error_code",
        "error_type",
        "issue_code",
        "schema",
        "schema_version",
        "sha256",
        "digest",
        "evidence_id",
        "artifact_id",
        "step_id",
        "role",
        "method",
        "semantics_family",
    }
)
_SAFE_OPAQUE_CATEGORY_KEYS = frozenset(
    {
        "category",
        "comparison",
        "group",
        "stratum",
    }
)
_SAFE_AGGREGATE_NUMERIC_KEYS = frozenset(
    {
        "call_count",
        "code_repair_attempts",
        "completion_tokens",
        "concept_audit_error_count",
        "concept_repair_attempts",
        "count",
        "effect_estimate",
        "error_count",
        "estimate",
        "event_count",
        "finding_count",
        "incidence",
        "lower_ci",
        "missing_count",
        "missing_fraction",
        "mortality_fraction",
        "n",
        "n_patients",
        "n_stays",
        "n_total",
        "p_value",
        "prevalence",
        "prompt_tokens",
        "returncode",
        "step_count",
        "total_tokens",
        "upper_ci",
        "warning_count",
    }
)
_SAFE_AGGREGATE_BOOL_KEYS = frozenset(
    {
        "artifact_valid",
        "deterministic_code_fallback",
        "isolation_degraded",
        "paper_authorized",
        "scientific_requirement_complete",
        "timed_out",
    }
)
_SAFE_SUMMARY_MAPPING_KEYS = frozenset({"counts", "metrics"})


def _opaque_scalar(_value: str) -> str:
    # Summaries do not need a reversible label.  A constant token avoids
    # exposing a dictionary-checkable digest of a private category literal.
    return "__easyicu_category__"


def _safe_summary_value(value: Any, *, key: str = "") -> Any:
    lowered = str(key).lower()
    if isinstance(value, Mapping):
        if lowered not in _SAFE_SUMMARY_MAPPING_KEYS:
            return None
        return _compact(
            {
                str(child_key): _safe_summary_value(child, key=str(child_key))
                for child_key, child in value.items()
            }
        )
    if isinstance(value, (list, tuple)):
        return None
    if isinstance(value, str):
        if lowered in _SAFE_TEXT_KEYS:
            return value
        if lowered in _SAFE_OPAQUE_CATEGORY_KEYS:
            return _opaque_scalar(value)
        return None
    if isinstance(value, bool):
        return value if lowered in _SAFE_AGGREGATE_BOOL_KEYS else None
    if isinstance(value, (int, float)):
        return value if lowered in _SAFE_AGGREGATE_NUMERIC_KEYS else None
    if value is None and (
        lowered in _SAFE_TEXT_KEYS
        or lowered in _SAFE_AGGREGATE_NUMERIC_KEYS
        or lowered in _SAFE_AGGREGATE_BOOL_KEYS
    ):
        return value
    return None


def project_outbound_step_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Project only the registered host-owned aggregate-summary schema."""

    return project_outbound_counts(_compact(
        {
            str(key): _safe_summary_value(value, key=str(key))
            for key, value in summary.items()
        }
    ))


def _project_process_manifest(parsed: Mapping[str, Any]) -> dict[str, Any]:
    """Project the registered Tier-2 process-manifest schema only."""

    projected = project_outbound_step_summary(parsed)
    errors = parsed.get("errors")
    if isinstance(errors, list):
        safe_errors: list[dict[str, Any]] = []
        for item in errors:
            if not isinstance(item, Mapping):
                continue
            row = {
                key: item[key]
                for key in ("error_code", "severity", "validator")
                if isinstance(item.get(key), str)
            }
            if row:
                safe_errors.append(row)
        if safe_errors:
            projected["errors"] = safe_errors
    evidence = parsed.get("evidence")
    if isinstance(evidence, Mapping):
        safe_evidence = {
            key: evidence[key]
            for key in ("count", "sha256", "digest")
            if (
                key in evidence
                and (
                    (key == "count" and isinstance(evidence[key], (int, float)))
                    or (key != "count" and isinstance(evidence[key], str))
                )
            )
        }
        if safe_evidence:
            projected["evidence"] = safe_evidence
    return projected


def project_outbound_artifact_bundle(bundle: Mapping[str, str]) -> dict[str, Any]:
    """Expose identity plus safe host-generated structured process evidence."""

    projected: dict[str, Any] = {}
    for name, content in sorted(bundle.items()):
        if str(name).startswith("__"):
            continue
        row: dict[str, Any] = {
            "sha256": hashlib.sha256(str(content).encode("utf-8")).hexdigest(),
            "chars": len(str(content)),
        }
        if str(name) in {"manifest.json", "run_manifest.json", "run_status.json"}:
            try:
                parsed = json.loads(str(content))
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, Mapping):
                structured = _project_process_manifest(parsed)
                if structured:
                    row["structured"] = structured
        projected[str(name)] = row
    return projected


__all__ = [
    "format_outbound_safe_context",
    "outbound_safe_context_payload",
    "outbound_safe_script",
    "project_outbound_artifact_bundle",
    "project_outbound_probe",
    "project_outbound_records",
    "project_outbound_step_summary",
    "restore_outbound_safe_script",
]
