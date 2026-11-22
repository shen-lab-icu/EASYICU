"""Text projections of progressive-planning structured-output contracts."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from ..research_context.concept_population import ConceptCohortWindowError
from ..research_context.export_selection import export_applied_selection
from ..research_context.outbound import outbound_safe_context_payload
from ..research_context.typed import declared_domain_for_variable
from ..schema import ResearchContext
from ..planning.publication_readiness import render_required_plan_shape as render_required_plan_shape
from ..planning.progressive_contract import (
    COORDINATE_OWNED_STEP_FIELDS,
    ProgressiveCohortIntent,
    ProgressiveOutlineStep,
    ProgressivePlanOutline,
    coordinate_owned_step_fields,
)
from ..contracts.trajectory_design import TRAJECTORY_OWNER_PLANNER_RULE
from ..planning.outline_action_rules import replay_producer_rule_text
from ..planning.capability_gap import fixed_window_association_facts, metadata_continuous_association_options
from ..planning.literature_design_authority import LITERATURE_DESIGN_DIMENSIONS
from ..planning.prompt_projection import compact_outline_shape
from .population_spec_transport import population_spec_contract, population_spec_shape


def outline_study_anchors(context: ResearchContext) -> str:
    """Keep the study's complete constraints visible before design selection.

    Use the outbound owner's preference projection, as foundation and step
    requests do. No per-field bound or clipping may narrow the web transport;
    the assembled request's existing budget refuses an oversized prompt.
    Keep an absent preference projection absent, including when no choices
    were supplied; an exact empty adjustment roster remains explicit.
    """

    study_preferences = outbound_safe_context_payload(context).get("study_preferences")
    fixed_window = fixed_window_association_facts(context)
    proposal_options = metadata_continuous_association_options(context)
    return json.dumps(
        {
            "research_question": context.research_question,
            "primary_exposure": context.primary_exposure,
            "target_outcome": context.target_outcome,
            **({"fixed_window_association": fixed_window} if fixed_window is not None else {}),
            **({"metadata_continuous_association_options": proposal_options} if proposal_options is not None else {}),
            "cohort": context.cohort.model_dump(
                mode="json",
                include={
                    "cohort_name", "database", "n_stays", "id_columns",
                    "outcome_columns", "requested_outcome_columns",
                },
            ),
            **(
                {"study_preferences": study_preferences}
                if study_preferences is not None else {}
            ),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


DESIGN_SELECTION_CONTRACT = (
    "Pre-result design selection contract:\nCompare 2-4 scientifically "
    "distinct candidate designs for this exact question, mark exactly "
    "one selected, and reject every alternative with a scientific "
    "reason. Bind only retrieved variables and sealed citation keys. "
    "Record the estimand, time zero, observation window, method, "
    "assumptions, novelty positioning, figure role, what each design "
    "supports, and what it cannot prove. Never select using observed "
    "results, significance, AIC/BIC, or predictive performance. "
    "When reviewed comparator design cards are present in the sealed "
    "context, add literature_design_decisions for every candidate. "
    "The selected design must explicitly resolve all seven card "
    "dimensions as adopt, adapt, diverge, or not_applicable, with "
    "source keys and a question-specific rationale. Also give the "
    "selected design a reviewable_plan of exactly six strings, each "
    "at least 8 characters, in the research question's language: "
    "recommend the population/unit, exposure "
    "definition with timing and aggregation, outcome/follow-up, "
    "adjustment/model, missing-data handling, and sensitivity plus "
    "pre-analysis feasibility checks. Propose the preferred choices "
    "before asking the researcher; label them recommended, never "
    "user-confirmed, and state what data checks could trigger revision. "
    "For a descriptive study, item 2 describes the measurement, timing and "
    "requested grouping; items 3 and 4 describe the requested endpoint or "
    "explain why an outcome/follow-up and adjusted model are inapplicable. Keep all six items; a bare N/A "
    "does not explain the design."
)

DESCRIPTIVE_SUMMARY_CONTRACT = (
    "Ungrouped descriptive result: a measured variable is not a "
    "primary exposure. A single-variable design may list just that "
    "measurement in required_variables. Use one primary custom_analysis "
    "step bound to descriptive.descriptive_summary for its empirical "
    "distribution and summary table, with population_scope=null. "
    "That primary summarizes the values of exactly one numeric measurement, "
    "optionally within one declared categorical grouping; never list "
    "several measurements in it. "
    "This exact host-executed action owns baseline_context and "
    "descriptive_result, without an exposure, outcome or grouping. "
    "During materialization declare table:cohort_summary for the "
    "summary statistics and table:distribution_summary for the "
    "empirical distribution; keep denominator and measurement_audit steps. "
    "A question about whether, how often or when measurements were "
    "recorded, not about their values, is answered by measurement_audit: "
    "make that step the primary (planned_analysis_role=\"primary\", "
    "scientific_action_id=null) over every asked measurement and plan no "
    "descriptive.descriptive_summary. Declare measurement_missingness for "
    "recorded and missing stays, measurement_process for how often, and "
    "event_timing only for event-timed concepts; state any asked timing no "
    "audit product reports in cannot_prove instead of summarizing values. "
    "descriptive.descriptive_summary does not apply to continuous_outcome_summary: "
    "that separate grouped-outcome module requires planned_analysis_role=\"secondary\" "
    "and scientific_action_id=null. For a grouped continuous-outcome question, "
    "plan both the primary summary of that one measurement (overall or within "
    "the grouping) and continuous_outcome_summary as the required answering "
    "secondary, listing the grouping and the measurement. Only that secondary "
    "covers the grouped question; the primary alone, grouped or not, does not. "
    "If the concept owner declares a categorical grouping but its levels are "
    "unknown before extraction, keep the grouping in these steps; the "
    "post-extraction replan binds its observed levels before execution."
)


CONTINUOUS_OUTCOME_SUMMARY_CONTRACT = (
    "Continuous secondary outcomes: use continuous_outcome_summary for the "
    "explicitly requested numeric continuous outcomes grouped by the declared "
    "categorical exposure (levels may await extraction in a metadata-only plan). "
    "Declare one step with planned_analysis_role=\"secondary\" "
    "and scientific_action_id=null; variable_names must list that grouping "
    "and every selected continuous outcome. It reports per-outcome median, "
    "quartiles, mean, SD, and missingness, without tests or effect estimates. "
    "It does not replace a requested association model or uncertainty interval."
)


# This is a review-copy consistency check, not execution authority. Only mask
# an explicit, locally scoped refusal of a known output. A negative elsewhere
# in the sentence must not license that output (or a later affirmative clause).
_INFERENCE_TERM = (
    r"(?:confidence intervals?|uncertainty|standard errors?|p[- ]?values?"
    r"|置信区间|不确定性|标准误|p\s*值)"
)
_INFERENCE_OUTPUT = re.compile(_INFERENCE_TERM)
_OUTPUT_MODIFIER = r"(?:(?:any|inferential|sampling)\s+|\d{1,2}%\s*|推断性|抽样)?"
_INFERENCE_LIST = (
    _OUTPUT_MODIFIER + _INFERENCE_TERM
    + r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or)\s+|、|，|和|及|或)\s*"
    + _OUTPUT_MODIFIER + _INFERENCE_TERM + r")*"
)
_EXPLICIT_OUTPUT_DISCLAIMER = re.compile(
    r"(?:\b(?:no|without)\s+"
    r"|\b(?:do|does|will|shall|must)\s+not\s+"
    r"(?:report|provide|calculate|estimate|show|include)\s+"
    r"|(?:不(?:应|会)?|未|无需|不需要|不能|无)"
    r"(?:报告|提供|计算|估计|展示|包含)?\s*)"
    + _INFERENCE_LIST,
)
_NEGATED_DISCLAIMER_PREFIX = re.compile(
    r"(?:\bnot|\bnever|\bcannot|\bcan't|并非|不是|不能|未能|无法)\s*$",
)
_INVERTED_DISCLAIMER_SUFFIX = re.compile(
    r"\s+(?:is|are|was|were|will be|can be|should be|must be)\s+"
    r"(?:not\b|omitted\b|excluded\b|withheld\b|suppressed\b|unavailable\b|missing\b)",
)


def _without_explicit_output_disclaimers(text: str) -> str:
    def retain_or_mask(match: re.Match[str]) -> str:
        if _NEGATED_DISCLAIMER_PREFIX.search(text[:match.start()]):
            return match.group()
        if _INVERTED_DISCLAIMER_SUFFIX.match(text[match.end():]):
            return match.group()
        return " " * len(match.group())

    return _EXPLICIT_OUTPUT_DISCLAIMER.sub(retain_or_mask, text)


def outline_shape_contract(
    *,
    analysis_types: Sequence[str],
    module_ids_by_analysis_type: Mapping[str, Sequence[str]],
    literature_design_card_keys_by_dimension: Mapping[str, Sequence[str]] | None = None,
    compact: bool = False,
) -> str:
    """Render the exact small outline shape for schema-imperfect transports."""

    design_card_keys_by_dimension = {
        dimension: list(
            dict.fromkeys(
                str(value).strip()
                for value in (
                    literature_design_card_keys_by_dimension or {}
                ).get(dimension, ())
                if str(value).strip()
            )
        )
        for dimension in LITERATURE_DESIGN_DIMENSIONS
    }
    complete_design_authority = all(
        design_card_keys_by_dimension[dimension]
        for dimension in LITERATURE_DESIGN_DIMENSIONS
    )
    literature_design_decisions = (
        [
            {
                "dimension": dimension,
                "citation_keys": [design_card_keys_by_dimension[dimension][0]],
                "disposition": "<adopt|adapt|diverge|not_applicable>",
                "rationale": "<12-800 question-specific characters>",
            }
            for dimension in LITERATURE_DESIGN_DIMENSIONS
        ]
        if complete_design_authority
        else []
    )

    template = {
        "schema_version": "easyicu.progressive_plan_outline/1",
        "analysis_type": "<copy one exact candidate analysis family>",
        "cohort_objective": "<8-600 characters>",
        "design_selection": {
            "schema_version": "easyicu.research_design_selection/1",
            "claim_ceiling": "analysis_only",
            "candidates": [
                {
                    "design_id": "<unique lowercase selected design id>",
                    "analysis_type": "<copy one exact candidate analysis family>",
                    "estimand": "<8-600 characters>",
                    "time_zero": "<8-400 characters>",
                    "observation_window": "<8-400 characters>",
                    "primary_method": "<3-300 characters>",
                    "required_variables": ["<copy a sealed variable name>"],
                    "assumptions": ["<one prespecified assumption>"],
                    "literature_citation_keys": ["<copy a sealed citation key>"],
                    "literature_design_decisions": literature_design_decisions,
                    "novelty_positioning": "<8-600 characters>",
                    "figure_role": "<8-400 characters>",
                    "supports": "<8-500 characters>",
                    "cannot_prove": "<8-500 characters>",
                    "reviewable_plan": [
                        "<population and analysis unit>",
                        "<exposure or described measurement, timing, and aggregation>",
                        "<outcome/follow-up or why these are inapplicable>",
                        "<adjustment/model or why these are inapplicable>",
                        "<missing-data handling>",
                        "<sensitivity and pre-analysis feasibility checks>",
                    ],
                    "disposition": "selected",
                    "decision_reason": "<12-600 pre-result characters>",
                },
                {
                    "design_id": "<unique lowercase rejected design id>",
                    "analysis_type": "<copy one exact candidate analysis family>",
                    "estimand": "<8-600 characters distinct from selected>",
                    "time_zero": "<8-400 characters>",
                    "observation_window": "<8-400 characters>",
                    "primary_method": "<3-300 characters distinct from selected>",
                    "required_variables": ["<copy a sealed variable name>"],
                    "assumptions": ["<one prespecified assumption>"],
                    "literature_citation_keys": ["<copy a sealed citation key>"],
                    "literature_design_decisions": literature_design_decisions,
                    "novelty_positioning": "<8-600 characters>",
                    "figure_role": "<8-400 characters>",
                    "supports": "<8-500 characters>",
                    "cannot_prove": "<8-500 characters>",
                    "reviewable_plan": None,
                    "disposition": "rejected",
                    "decision_reason": "<12-600 pre-result characters>",
                },
            ],
        },
        "steps": [
            {
                "step_id": "<unique lowercase id>",
                "planned_analysis_role": "<primary|secondary|sensitivity|auxiliary>",
                "module_id": "<copy one exact allowed module id>",
                "objective": "<8-600 characters>",
                "depends_on": [],
                "variable_names": ["<copy a sealed variable name>"],
                "literature_citation_keys": [
                    "<sealed method key for every primary/secondary/sensitivity step>"
                ],
                "scientific_action_id": None,
                "population_scope": None,
                "population_scope_change_reason": None,
            }
        ],
        "rationale": "<8-1200 characters>",
        "capability_gap": None,
        "capability_gap_concept": None,
        "capability_gap_quote": None,
    }
    return (
        "Exact ProgressivePlanOutline JSON shape (replace every angle-bracket "
        "placeholder; preserve every key; add no other keys):\n"
        + (
            compact_outline_shape(template, analysis_types, module_ids_by_analysis_type)
            if compact else (
                json.dumps(template, ensure_ascii=False, separators=(",", ":"))
                + "\nCandidate analysis_type values: "
                + json.dumps(list(analysis_types), ensure_ascii=False, separators=(",", ":"))
                + "\nAllowed module_id values by analysis_type: "
                + json.dumps(
                    {
                        analysis_type: list(module_ids_by_analysis_type[analysis_type])
                        for analysis_type in analysis_types
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        )
        + "\nplanned_analysis_role must be exactly one of: primary, secondary, "
        "sensitivity, auxiliary. depends_on, variable_names, and "
        "literature_citation_keys must always be JSON arrays. Every primary, "
        "secondary, or sensitivity step must bind at least one sealed method "
        "key; only auxiliary steps may use an empty array. "
        "scientific_action_id must be a retrieved action id or null. "
        "A custom_analysis sensitivity step with scientific_action_id=null is an "
        "adjusted-association sensitivity and must depend directly on the primary "
        "adjusted_association step; every other custom sensitivity binds the "
        "retrieved action that owns it now, because step materialization cannot "
        "change the action. "
        "For absolute_risk_context, choose population_scope now: analysis_cohort "
        "means the broader eligible cohort; primary_model means the preceding "
        "primary model's exact eligibility and complete-case population. Align "
        "the objective with this choice. Treat the current amendment request as "
        "a proposed correction, not just prose to repeat: if it calls for changing "
        "the source population, select the corrected scope and disclose why in "
        "population_scope_change_reason for fresh complete-plan review. Otherwise "
        "preserve the source-bound choice and leave the reason null. Both fields "
        "are null for other modules. These choices will be immutable during "
        "step materialization; they do not grant execution approval. "
        "If a phenotyping.cluster_solution question requests clinical outcome comparisons, plan one separate secondary "
        "phenotyping.outcome_by_cluster step, directly dependent on the cluster solution. Its variable_names must include "
        "all requested outcomes and the selected clinical descriptions; inputs to fitting, profiles or figures do not substitute for that analysis. "
        "Do not add that step after phenotyping.trajectory_feature_clustering: it describes only cross-sectional assignments "
        "or the signed fixed-window suite's frozen trajectory labels, which the host wires. "
        + TRAJECTORY_OWNER_PLANNER_RULE
        + replay_producer_rule_text(analysis_types)
        + (
            " Every candidate literature_design_decisions array must preserve "
            "the seven exact dimension strings shown in the template, use only "
            "these reviewed design-card citation keys: "
            + json.dumps(
                design_card_keys_by_dimension,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + ". Each decision may cite only keys listed for its own dimension, "
            "and must include dimension, citation_keys, disposition, and rationale."
            if complete_design_authority
            else " literature_design_decisions must be the exact empty array "
            "shown because complete dimension-specific reviewed design authority "
            "is not available."
        )
        + "\ncapability_gap and capability_gap_concept stay null unless the "
        "question needs a design element that no candidate family can express. "
        "Then set capability_gap to levels_from_thresholds_unavailable, "
        "longitudinal_representation_unavailable, multiple_sources_required, "
        "estimand_unsupported or design_element_unsupported; set "
        "capability_gap_concept to the sealed variable to group by thresholds, or "
        "for design_element_unsupported to the stated adjustment the source lacks "
        "or measures after time zero (otherwise null); say why in rationale; draft no steps; and do not "
        "change the analysis type, population or exposure to work around it. "
        "Set capability_gap_quote to the verbatim question clause that requires the "
        "missing capability (null when there is no gap). The host drops claims without "
        "a matching requirement or a host-verified need."
    )


#: What the foundation contract states when the source export records its
#: selection, by what that selection applied.
_SOURCE_SELECTION_STATEMENTS = {
    "none": (
        "\nThe source export records its selection, and it applied no inclusion "
        "or exclusion contract and no concept-derived population: no condition, "
        "treatment or age restriction has selected these input rows."
    ),
    "contracts": (
        "\nThe source export records its selection: only the inclusion and "
        "exclusion contracts shown in the data authority, and the concept-derived "
        "population in study_preferences.data_constraints.concept_cohort_window "
        "when one is given, selected these input rows; no other condition, "
        "treatment or age restriction did."
    ),
    "unrecorded": (
        "\nNothing records which rows the source export selected, so no "
        "restriction is the source's eligibility: apply each restriction the "
        "research question or the study's cohort wording names with predicates "
        "over the allowed concepts."
    ),
    "declared": (
        "\nThe source package declares itself this study's prepared cohort, and "
        "the host accepted that declaration: its rows are the population the "
        "study's cohort wording states, selected by criteria not shown here. Do "
        "not restate a restriction that wording names, through any definition; "
        "that would narrow the rows to an intersection nobody chose. A "
        "restriction only the research question adds is applied by your "
        "predicates."
    ),
}
#: Except under a package's declaration, the study's wording selected no row.
_WORDING_IS_AN_INTENT = (
    " The study's cohort wording states whom it intends to include, not a "
    "restriction already applied, and a criterion without concepts is applied "
    "by nothing."
)


def source_selection_statement(context: ResearchContext) -> str | None:
    """What the foundation contract says selected the input rows.

    ``"none"`` or ``"contracts"`` when the source export's contract records
    its selection: nothing, or only the contracts and concept-derived
    population the data authority shows.  ``"unrecorded"`` when nothing
    records it, so the Planner applies what the study and the question name.
    ``"declared"`` when a prepared package declares itself the study's
    cohort, so the Planner does not restate the study's restrictions.
    ``None`` when the context carries no record (a caller that does not know
    its source, such as the CLI) or its concept-population record cannot be
    read: nothing is claimed either way.
    """

    try:
        selection = export_applied_selection(context)
    except ConceptCohortWindowError:
        return None
    if selection.basis is None:
        return None
    if selection.basis == "package_declaration":
        return "declared"
    if not selection.recorded:
        return "unrecorded"
    return "contracts" if selection.selects_rows else "none"


def declared_cohort_concept_domains(
    context: ResearchContext, cohort_concept_ids: Sequence[str]
) -> dict[str, list[Any]]:
    """The declared value set of each allowed cohort concept that has one.

    A predicate whose concept is itself a context column compares that
    column's value, so under max, min, first or last it can only meet a value
    the column's owner declares.  The set is the one
    ``declared_domain_for_variable`` gives the Planner's data cards, the
    compiler and the plan review: a declared ordinal scale, or the concept
    dictionary's levels (a logical event status declares 0 and 1).  A level
    observed in the cohort is never listed, since the outbound boundary
    describes observed values by shape only.  A concept that is not itself a
    column, or whose column has no declared set, has no entry.
    """

    domains: dict[str, list[Any]] = {}
    for concept_id in cohort_concept_ids:
        variable = context.variable(concept_id)
        if variable is None:
            continue
        declared, _basis = declared_domain_for_variable(variable)
        if declared:
            domains[concept_id] = list(declared)
    return domains


#: A declared set longer than this that is a run of consecutive integers is
#: shown by its ends, so a wide ordinal scale does not crowd the prompt.
_LISTED_DECLARED_LEVELS = 16


def _declared_domain_projection(levels: Sequence[Any]) -> Any:
    values = list(levels)
    if (
        len(values) > _LISTED_DECLARED_LEVELS
        and all(isinstance(value, int) and not isinstance(value, bool) for value in values)
        and values == list(range(values[0], values[0] + len(values)))
    ):
        return {"integers_from": values[0], "to": values[-1]}
    return values


def foundation_shape_contract(
    *,
    outline_sha256: str,
    host_cohort: ProgressiveCohortIntent | None,
    required_cohort_selection_mode: str | None = None,
    required_cohort_name: str | None = None,
    required_binary_display_label_scopes: Sequence[str] = (),
    required_reader_display_label_keys: Sequence[str] = (),
    cohort_concept_ids: Sequence[str] = (),
    source_selection: str | None = None,
    cohort_concept_domains: Mapping[str, Sequence[Any]] | None = None,
) -> str:
    """Project the exact foundation envelope without adding case science.

    The concepts a cohort predicate or population criterion may read are named
    here as well as in the structured-output schema. A Provider without strict
    JSON schema never receives that schema, and a Planner told only to "copy an
    allowed cohort concept id" from a list it cannot see kept every input row
    rather than risk a refused predicate.  The contract also says how the
    input rows were selected (``source_selection``, from
    ``source_selection_statement``): by a recorded selection, and what it
    applied; by nothing on record, so the Planner applies what the study
    names; or by a package that declares itself the study's cohort, whose
    restrictions are not restated.  A Planner shown empty contract lists
    once attributed the population the study names to "the supplied
    source-cohort eligibility" and left it unapplied.  A context without a
    record is not described either way.

    The declared value set of an allowed concept
    (``declared_cohort_concept_domains``) is listed beside the ids.  Without
    it, a Planner read "SOFA >=2" in a 0/1 diagnosis flag's description and
    required the flag to be at least 2, a predicate no row meets.
    """

    predicate_shape = {
        "concept_id": "<copy an allowed cohort concept id>",
        "anchor": "<copy an allowed anchor>",
        "start_offset_hours": "<number>",
        "end_offset_hours": "<greater number>",
        "aggregation": "<max|min|mean|median|last|first|any|all|count|sum>",
        "op": "<==|!=|<|<=|>|>=|in|not_in|missing|not_missing>",
        "value": {
            "mode": "<none|string|number|boolean|string_list|number_list>",
            "string_value": None,
            "number_value": None,
            "boolean_value": None,
            "string_list": [],
            "number_list": [],
        },
    }
    criterion_shape = {
        "criterion": "<2-160 characters>",
        "concept_ids": ["<copy an allowed cohort concept id>"],
    }
    # Only a Planner that chooses which rows to keep states a population.
    states_population = (
        host_cohort is None and required_cohort_selection_mode != "all_input_rows"
    )
    if host_cohort is not None:
        cohort = {**host_cohort.model_dump(mode="json"), "population_criteria": []}
    elif required_cohort_selection_mode == "predicate_filtered":
        cohort = {
            "name": required_cohort_name or "<1-128 characters>",
            "selection_mode": "predicate_filtered",
            "inclusion": [predicate_shape],
            "exclusion": [],
            "population_criteria": [criterion_shape],
            "population_spec": population_spec_shape(),
        }
    elif required_cohort_selection_mode == "all_input_rows":
        # A caller-bound mode keeps every input row; nothing is stated here.
        cohort = {
            "name": required_cohort_name or "<1-128 characters>",
            "selection_mode": "all_input_rows",
            "inclusion": [],
            "exclusion": [],
            "population_criteria": [],
        }
    else:
        cohort = {
            "name": required_cohort_name or "<1-128 characters>",
            "selection_mode": "<all_input_rows|predicate_filtered>",
            "inclusion": [],
            "exclusion": [],
            "population_criteria": [criterion_shape],
            "population_spec": population_spec_shape(),
        }
    required_labels = [
        {"key": key, "value": "<reader-facing clinical variable label>"}
        for key in required_reader_display_label_keys
    ] + [
        {"key": f"{scope}=0", "value": "<reader-facing label for level 0>"}
        for scope in required_binary_display_label_scopes
    ] + [
        {"key": f"{scope}=1", "value": "<reader-facing label for level 1>"}
        for scope in required_binary_display_label_scopes
    ]
    template = {
        "schema_version": "easyicu.progressive_plan_foundation/1",
        "foundation": {
            "cohort": cohort,
            "display_labels": (
                {item["key"]: item["value"] for item in required_labels}
                if required_labels else []
            ),
            "robustness_intents": [],
            "know_how_decisions": [],
        },
    }
    listed_domains = {
        concept_id: _declared_domain_projection(levels)
        for concept_id, levels in (cohort_concept_domains or {}).items()
        if concept_id in cohort_concept_ids and levels
    }
    cohort_instruction = (
        "The cohort object shown above is caller-bound; copy it exactly."
        if host_cohort is not None
        else "Replace the cohort placeholders and use predicate_filtered only with at least one valid inclusion or exclusion predicate."
    )
    return (
        "Exact ProgressiveFoundationMaterialization JSON shape (preserve the "
        "root foundation wrapper and every displayed key; add no other keys):\n"
        + json.dumps(template, ensure_ascii=False, separators=(",", ":"))
        + "\nCopy schema_version exactly. The host binds the outline digest. "
        + cohort_instruction
        + (
            "\nThe input rows are every row of the source cohort in the data "
            "authority; only the inclusion and exclusion contracts shown there "
            "are already applied. A population that the question, the outline "
            "or the study's own cohort wording (the cohort in "
            "study_preferences.data_constraints: its label, review and "
            "exclusion_statement) names, and those contracts do not already "
            "select, is applied only by the predicates written here, over the "
            "allowed cohort concepts and inside the host's time windows. List "
            "each restriction it places on whom the study includes (for example "
            "an age group, a diagnosis or syndrome, or a treatment received) in "
            "population_criteria, in the words that state it, with the allowed "
            "cohort concepts that express it; the host refuses a foundation in "
            "which no predicate reads the concepts of a listed criterion. Give "
            "a criterion no concepts only when no allowed concept expresses it "
            "over the window the criterion states, "
            "and keep population_criteria empty when the study includes every "
            "input row. Keep all_input_rows when no listed criterion has "
            "concepts, and then name the cohort for the rows it keeps."
            "\nIf the candidate chooses predicate_filtered, every item in "
            "inclusion or exclusion must have this exact JSON shape:\n"
            + json.dumps(predicate_shape, ensure_ascii=False, separators=(",", ":"))
            + "\nThis shape does not require adding a cohort restriction; "
            "all_input_rows keeps both lists empty, and fits only when no "
            "restriction the study states is left for these predicates to apply."
            if host_cohort is None and required_cohort_selection_mode is None
            else ""
        )
        + (
            "\npopulation_criteria must be a JSON array; each item has exactly "
            + json.dumps(criterion_shape, ensure_ascii=False, separators=(",", ":"))
            + ", and a criterion with concepts is applied by at least one "
            "inclusion or exclusion predicate over one of them."
            + population_spec_contract(cohort_concept_ids)
            if states_population
            else ""
        )
        + (
            "\nAllowed cohort concept ids (a predicate's concept_id and a "
            "criterion's concept_ids copy one of these exactly): "
            + json.dumps(list(cohort_concept_ids), ensure_ascii=False)
            + "."
            if states_population and cohort_concept_ids
            else ""
        )
        + (
            "\nDeclared value sets of allowed cohort concepts (each concept "
            "owner's declaration, not values observed in any row): "
            + json.dumps(listed_domains, ensure_ascii=False, separators=(",", ":"))
            + ". Under max, min, first or last, a predicate on one of these "
            "concepts reads one of its declared values: compare it with those "
            "values, never with a number from the concept's description, which "
            "states how the concept is defined. A comparison that no declared "
            "value meets selects no row, and one that every declared value "
            "meets restricts nothing."
            if states_population and listed_domains
            else ""
        )
        + (
            _SOURCE_SELECTION_STATEMENTS[source_selection]
            + ("" if source_selection == "declared" else _WORDING_IS_AN_INTENT)
            if states_population and source_selection in _SOURCE_SELECTION_STATEMENTS
            else ""
        )
        + (
            " display_labels must be the displayed keyed object; write only the reader-facing meanings (1-256 characters), keeping every required key. "
            if required_labels else
            ' display_labels must be a JSON array; each nonempty item has exactly {"key":"<1-256 characters>","value":"<1-256 characters>"}. '
        )
        + "The host assigns group-level labels for registered positive-only events from the source definition. "
        "robustness_intents and know_how_decisions must always be JSON arrays, including when empty.\n"
        "If robustness_intents is nonempty, each item has exactly "
        '{"spec_id":"<lowercase id>","axis":"<cohort|missing|outcome>",'
        '"description":"<8-600 characters>","missing_strategy":"<none|complete_case>",'
        '"complete_case_variables":[]}. '
        "If know_how_decisions is nonempty, each item has exactly "
        '{"card_id":"<authorized id>","claim_id":"<authorized id>",'
        '"disposition":"<adopted|rejected|unresolved|requires_confirmation>",'
        '"reason_code":"<lowercase id>","rationale":"<1-500 characters>",'
        '"citation_ids":["<authorized id>"]}. '
        "For every cohort predicate preserve exactly concept_id, anchor, "
        "start_offset_hours, end_offset_hours, aggregation, op, and value. "
        "Its value object must preserve all six displayed keys; populate only "
        "the field selected by mode and leave the others null or empty."
    )


def selected_counts_only_inference_coordinate(
    outline: ProgressivePlanOutline,
) -> str | None:
    """Return the selected design field that exceeds a counts-only ceiling."""

    if outline.design_selection is None:
        return None
    selected = outline.design_selection.selected
    fields = (
        ("estimand", selected.estimand),
        ("primary_method", selected.primary_method),
        ("figure_role", selected.figure_role),
        ("supports", selected.supports),
        *tuple(
            (f"reviewable_plan[{index}]", value)
            for index, value in enumerate(selected.reviewable_plan or ())
        ),
    )
    for field, value in fields:
        normalized = " ".join(str(value or "").casefold().split())
        promised_outputs = _without_explicit_output_disclaimers(normalized)
        if _INFERENCE_OUTPUT.search(promised_outputs):
            return field
    return None


_COORDINATE_OWNED_FIELD_GUIDANCE = {
    "covariate_balance_spec": (
        "Set covariate_balance_spec to JSON with unit_id_column, analysis_unit, treatment_column (0/1), "
        "covariates [{column,kind,levels for categorical}], optional weight_column and abs_smd_threshold. "
        "Declare value columns in raw_inputs; the host binds the reviewed cohort unit ID. Consume one typed cohort; fixed unweighted pooled sample variance is used for before/after SMD. No treatment effect is estimated. "
    ),
    "cluster_size_spec": (
        "Set cluster_size_spec to JSON with unit_id_column, analysis_unit, assignment_source, assignment_unit_id_column, "
        "label_column, expected_clusters and missing_label_policy=error|exclude; optional near_empty_n/fraction. "
        "Consume the cohort and frozen existing assignments (plus stability_freeze for trajectory labels); raw_inputs=[]. The host binds the reviewed roster ID. Do not refit clusters. "
    ),
    "prediction_subgroup_spec": (
        "Set prediction_subgroup_spec to JSON with analysis_unit, subgroup_input_key, subgroup_unit_id_column, "
        "axes [{column,levels}], evaluation_split and missing_value_policy=error|complete_case. "
        "Consume exactly table:prediction_scores then the membership product; raw_inputs=[]. "
        "Declare prediction_typed_scalar key encoding only for keys produced with that encoding. "
        "The host reports point estimates and sparse/undefined reasons, without refit or a normative fairness judgment. "
    ),
    "repeated_measure_spec": (
        "Set repeated_measure_spec to JSON text naming ICU admission as time origin, hours/days, window, bin width, "
        "aggregation, model/family and fixed-time basis; GEE also declares working_correlation. Explicitly set "
        "dropout_limitation='death_may_cause_informative_dropout' and dropout_sensitivity='survivors' with death_column "
        "or 'joint_model_note'. Bind every coordinate column as raw input and use the action's exact aggregate products."
    ),
    "external_validation_spec": (
        "Set external_validation_spec to a JSON-text object naming development_database, validation_databases, "
        "frozen_model_sha256, predictor_concepts, outcome_concept, recalibration and confirmed_changes. "
        "Use the supplied frozen model digest and exact reviewed meanings; never invent a model digest. "
    ),
    "data_preparation": (
        "Set data_preparation=null to retain the owner's current defaults. For an explicitly selected preparation module, "
        "declare missing_data, outliers, windows, scaling_coding and unit_harmonisation in this typed field. "
        "missing_data chooses strategy=complete_case or multiple_imputation, variables=[{name,method,levels}] "
        "with pmm/logistic/polytomous methods and optional auxiliaries; levels=[] uses the observed training vocabulary. Numeric MI controls default from runtime configuration. "
        "The complementary missing-data analysis is always reported as sensitivity. Raw outlier/window operations require verified raw source values; "
        "unit_harmonisation is a read-only status. No imputation failure authorizes complete-case fallback. "
        "External frozen-model validation cannot accept MI without the frozen development imputation models; this owner refuses that choice. "
    ),
    "bootstrap_spec": (
        'Set bootstrap_spec to {"replicates": 200, "seed": 1729} for full-pipeline '
        "patient bootstrap optimism correction in the development partition, or null for split validation only. "
    ),
    "repeated_unit_interval_method": (
        "For this distribution, null retains patient_cluster_robust_wald. "
        "patient_weighted_hoeffding is an explicit option only when its "
        "fixed-weight conditional target and patient independence are justified "
        "for complete-plan review; it may produce 0–100% bounds."
    ),
    "patient_weighted_interval_assumptions": (
        "For patient_weighted_hoeffding declare exact target="
        "conditional_expected_stay_proportion, independence="
        "independent_patient_clusters_conditional_on_denominator, weights="
        "fixed_observed_patient_stay_weights. Otherwise null. These are "
        "scientific assumptions, not facts established by counting patients."
    ),
    "functional_form_spec": (
        "An RCS-versus-linear sensitivity must set functional_form_spec to "
        '{"target_column":"<exact continuous primary model term>","knot_quantiles":[0.1,0.5,0.9]}; '
        "choose and declare the three ordered quantiles before execution. This contract is null for other analyses, including timing checks. "
    ),
    "phenotyping_feature_columns": (
        "For phenotyping.cluster_solution set phenotyping_feature_columns to the exact fit roster from raw_inputs; "
        "profile-only variables, identifiers and outcomes must not enter that roster. Other actions use null. "
        "When outcomes are requested after phenotyping.cluster_solution, include a separate secondary phenotyping.outcome_by_cluster step. "
    ),
    "effect_measure": (
        "For a binary outcome set effect_measure to risk_ratio only when the "
        "question asks for a risk ratio or relative risk (modified Poisson, "
        "robust SE); otherwise null keeps the logistic odds ratio. "
    ),
    "phenotyping_comparison_variables": (
        "Set phenotyping_comparison_variables using the same name/summary item shape as table_one_variables, including the requested outcomes and selected clinical descriptions. "
        "Each name appears once and is also listed in raw_inputs. "
        "This action joins the exact source cohort to frozen assignments, never refits, reports observed-variable denominators and missing counts, and performs no inferential tests. Other actions use null. "
    ),
}


_CUSTOM_ANALYSIS_STEP_KEYS = (
    "step_id",
    "planned_analysis_role",
    "module_id",
    "objective",
    "depends_on",
    "raw_inputs",
    "product_inputs",
    "outputs",
    "scientific_action_id",
    "custom_method",
    "sensitivity_spec_ids",
)


def custom_analysis_step_shape(outline_step: ProgressiveOutlineStep) -> str:
    """The closed key roster a custom-analysis step may return.

    It names the coordinate-owned fields this step's outline lets it carry,
    and no others, like the step's shape template.
    """

    owned = coordinate_owned_step_fields(
        module_id=outline_step.module_id,
        scientific_action_id=outline_step.scientific_action_id,
        planned_analysis_role=outline_step.planned_analysis_role,
    )
    keys = (
        *_CUSTOM_ANALYSIS_STEP_KEYS,
        *(field for field in COORDINATE_OWNED_STEP_FIELDS if field in owned),
    )
    return (
        "Custom-analysis step shape: custom_method must be one concise "
        "non-empty string no longer than 128 characters (prefer a "
        "snake_case method identifier such as "
        "prespecified_scientific_sensitivity). Never return an object, "
        "array, or prose paragraph in custom_method. The step object "
        f"must contain only {', '.join(keys)}, "
        "and literature_bindings. Do not emit Table 1, association, "
        "contrast, denominator, missingness-policy, or confidence "
        "fields, even as null or empty values."
    )


def step_materialization_shape_contract(
    *,
    outline_step: ProgressiveOutlineStep,
    outline_step_sha256: str,
) -> str:
    """Project the exact current-step envelope and closed step key roster.

    A field that only one module, action and role may carry is shown, with
    its instructions, only to a step whose outline coordinates own it: a
    JSON-mode Planner copies the keys it is shown, and the step contract
    refuses the field on every other step.
    """

    step = {
        "planned_analysis_role": outline_step.planned_analysis_role,
        "module_id": outline_step.module_id,
        "objective": outline_step.objective,
        "depends_on": list(outline_step.depends_on),
        "raw_inputs": [], "product_inputs": [], "outputs": [],
        "scientific_action_id": outline_step.scientific_action_id,
        "custom_method": None, "table_one_group_by": None, "table_one_mode": None,
        "table_one_variables": [], "primary_exposure": None, "outcome": None,
        "outcome_type": None, "model_terms": [], "event_level_index": None,
        "reference_exposure_level_index": None,
        "comparison_exposure_level_index": None,
        "primary_contrast_level_index": None, "denominator_policy": None,
        "missing_exposure_policy": None, "missing_outcome_policy": None,
        "confidence_level": None, "sensitivity_spec_ids": [], "functional_form_spec": None,
        "bootstrap_spec": None,
        "covariate_balance_spec": None,
        "cluster_size_spec": None,
        "prediction_subgroup_spec": None,
        "external_validation_spec": None,
        "repeated_measure_spec": None,
        "data_preparation": None,
        "repeated_unit_interval_method": None,
        "patient_weighted_interval_assumptions": None,
        "phenotyping_feature_columns": None,
        "phenotyping_comparison_variables": None,
        "effect_measure": None,
        "literature_bindings": [],
    }
    owned = coordinate_owned_step_fields(
        module_id=outline_step.module_id,
        scientific_action_id=outline_step.scientific_action_id,
        planned_analysis_role=outline_step.planned_analysis_role,
    )
    for field in COORDINATE_OWNED_STEP_FIELDS:
        if field not in owned:
            del step[field]
    # JSON-mode providers use this same template on initial and repair calls.
    # Do not advertise a population choice to modules that cannot own it.
    if outline_step.module_id == "absolute_risk_context":
        step["population_scope"] = outline_step.population_scope
        step["population_scope_change_reason"] = outline_step.population_scope_change_reason
    population_guidance = (
        "Use the existing step.population_scope and "
        "step.population_scope_change_reason fields: copy explicit outline "
        "values exactly; otherwise choose analysis_cohort or primary_model "
        "for population_scope. Do not create a separate key for outline values.\n"
        if outline_step.module_id == "absolute_risk_context" else ""
    )
    template = {
        "schema_version": "easyicu.progressive_step_materialization/1",
        "foundation": None,
        "step": step,
    }
    return (
        "ProgressiveStepMaterialization shape template (preserve this root wrapper; emit only the step keys permitted by the current structured schema):\n"
        + json.dumps(template, ensure_ascii=False, separators=(",", ":"))
        + "\nCopy schema_version, foundation=null, and the outline-owned scientific coordinates exactly. The host binds the current step ID and digest. Do not re-decide or erase these scientific choices. Replace only the module-specific executable null/empty defaults required by the current method card. Inapplicable keys omitted from the current structured schema retain their host defaults; do not add them back from this template. Never return variable_names, literature_citation_keys, literature_design_bindings, cohort, or expected_outputs inside step. raw_inputs may contain only sealed variable names, never kind:product tokens; governed products belong only in product_inputs.\n"
        "Allowed step keys are only those shown in this template and permitted "
        "by the current structured schema. To repair a validator rejection, "
        "edit the existing field or nested item it names; for extra_forbidden, "
        "remove the extra key. Do not add explanatory keys. When outputs are "
        "required, replace step.outputs=[] with a non-empty array using the "
        "outputs item shape below and the current module's allowed roles. "
        "Return the complete corrected wrapper.\n"
        + population_guidance
        + "Nested item shapes, when used: product_inputs items are exactly "
        '{"producer_step_id":"<preceding step id>","product_id":"<kind:product>"}; outputs items are exactly '
        '{"product_id":"<kind:product>","semantic_role":"<allowed role>"}; table_one_variables items are exactly '
        '{"name":"<sealed variable>","summary":"<mean_sd|median_iqr|both|count_percent>"}; model_terms items are exactly '
        '{"name":"<sealed variable>","role":"<exposure|covariate>","coding":"<continuous|binary|categorical|ordinal_linear>","reference_level_index":null,"clinical_rationale":null}; '
        "clinical_rationale must be 16-500 characters explaining the clinical "
        "confounding rationale for a covariate, and null for the exposure. "
        "reference_level_index must be a sealed level index for binary/categorical "
        "terms and null for continuous/ordinal_linear terms. "
        + "".join(
            _COORDINATE_OWNED_FIELD_GUIDANCE[field]
            for field in COORDINATE_OWNED_STEP_FIELDS
            if field in owned
        )
        + "literature_bindings items are exactly "
        '{"citation_key":"<sealed key>","design_elements":["<allowed element>"],"application":"<8-1200 characters>","divergence":null}.'
    )


__all__ = [
    "custom_analysis_step_shape",
    "declared_cohort_concept_domains",
    "foundation_shape_contract",
    "outline_shape_contract",
    "selected_counts_only_inference_coordinate",
    "source_selection_statement",
    "step_materialization_shape_contract",
]
