"""Reporting-guideline checklist auto-fill (O16).

Populates reporter-facing checklists automatically from the
research-agent run's artefacts:

* **STROBE** — 22-item guideline for reporting observational studies
  (cohort / case–control / cross-sectional). We cover the items that
  an ICU cohort agent can answer from evidence metadata plus the
  bound manuscript; items that require human judgement (funding
  disclosure, conflicts of interest, limitations) are left open with
  a clear reason.
* **TRIPOD+AI** — 27-item 2024 update of TRIPOD for studies that
  develop or validate a prediction model with machine learning /
  regression. The prediction-task skill family (AUROC, calibration,
  external validation) naturally matches this. We answer the
  subset that the run's artefacts cover and flag the rest.
* **RECORD** — the 2015 extension for routinely collected data.
* **TARGET** — the 2025 target-trial emulation reporting guideline.

The checklists are written as **deterministic Markdown tables**
with one row per item and columns for its section, statement, status and
evidence. Unaddressed items become ``info`` or ``warning``
findings so a reviewer can eyeball compliance at a glance without
trusting an LLM to grade itself.

The module does not call any LLM. A future ``reporter`` agent role
may expand the prose around each item; this file limits itself to
the deterministic gate.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from easyicu.synthetic_source_provenance import active_provenance, mark_report

from ..schema import ValidationFinding

if TYPE_CHECKING:
    from ..authority.evidence_store import EvidenceStore
    from ..schema import AnalysisPlan, ResearchContext


# ---------------------------------------------------------------------------
# Checklist item model
# ---------------------------------------------------------------------------


@dataclass
class ChecklistItem:
    """A single reporting-guideline item with auto-fill state."""

    item_id: str
    section: str
    statement: str
    # Autofill fields
    # "addressed" | "partial" | "open" | "not_applicable" | "researcher_to_complete"
    status: str = "open"
    evidence_ids: List[str] = field(default_factory=list)
    rationale: Optional[str] = None
    manuscript_sections: List[str] = field(default_factory=list)
    completion_owner: Optional[str] = None
    action_required: Optional[str] = None
    # What the checklist item is hoping to see; used by the auto-fill
    # heuristic to decide ``addressed`` vs ``partial``.
    required_evidence_aliases: Tuple[str, ...] = ()
    required_keywords: Tuple[str, ...] = ()
    required_manuscript_sections: Tuple[str, ...] = ()
    bound_manuscript_closes_prose: bool = False
    human_disclosure: bool = False

    def to_json(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "item_id": self.item_id,
            "section": self.section,
            "statement": self.statement,
            "status": self.status,
            "evidence_ids": list(self.evidence_ids),
            "rationale": self.rationale,
        }
        if self.manuscript_sections:
            payload["manuscript_sections"] = list(self.manuscript_sections)
        if self.completion_owner is not None:
            payload["completion_owner"] = self.completion_owner
        if self.action_required is not None:
            payload["action_required"] = self.action_required
        return payload


@dataclass
class ChecklistReport:
    """One reporting guideline instantiated for one run."""

    name: str
    version: str
    items: List[ChecklistItem] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        counts = {
            "addressed": 0,
            "partial": 0,
            "open": 0,
            "not_applicable": 0,
            "researcher_to_complete": 0,
        }
        for i in self.items:
            counts[i.status] = counts.get(i.status, 0) + 1
        n_total = len(self.items)
        # Human-disclosure items stay in the closable denominator so they are
        # never silently dropped or counted as passed before a researcher acts.
        n_closable = n_total - counts.get("not_applicable", 0)
        n_addressed = counts.get("addressed", 0) + counts.get("partial", 0) * 0.5
        coverage = (n_addressed / n_closable) if n_closable else 0.0
        return {
            "name": self.name,
            "version": self.version,
            "n_total": n_total,
            "n_addressed": counts.get("addressed", 0),
            "n_partial": counts.get("partial", 0),
            "n_open": counts.get("open", 0),
            "n_researcher_to_complete": counts.get("researcher_to_complete", 0),
            "n_not_applicable": counts.get("not_applicable", 0),
            "addressed_item_ids": [
                i.item_id for i in self.items if i.status == "addressed"
            ],
            "researcher_to_complete_item_ids": [
                i.item_id for i in self.items if i.status == "researcher_to_complete"
            ],
            "open_item_ids": [
                i.item_id for i in self.items if i.status in {"open", "partial"}
            ],
            "not_applicable_item_ids": [
                i.item_id for i in self.items if i.status == "not_applicable"
            ],
            "coverage": round(coverage, 3),
        }

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            **active_provenance(),
            "version": self.version,
            "summary": self.summary(),
            "items": [i.to_json() for i in self.items],
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            f"# {self.name} ({self.version}) reporting checklist",
            "",
            (
                f"Coverage: **{s['coverage']:.0%}** "
                f"({s['n_addressed']} addressed / {s['n_partial']} partial / "
                f"{s['n_researcher_to_complete']} researcher-to-complete / "
                f"{s['n_open']} open / {s['n_not_applicable']} n/a; "
                f"total {s['n_total']})"
            ),
            "",
            "| Item | Section | Statement | Status | Evidence |",
            "|---|---|---|---|---|",
        ]
        for i in self.items:
            refs = [f"`{e}`" for e in i.evidence_ids]
            if i.manuscript_sections:
                refs.extend(f"§{sec}" for sec in i.manuscript_sections)
            if not refs and i.status == "researcher_to_complete" and i.completion_owner:
                refs.append(f"Owner: {i.completion_owner}")
            ev = ", ".join(refs) or "—"
            lines.append(
                "| {iid} | {sec} | {stmt} | {st} | {ev} |".format(
                    iid=i.item_id,
                    sec=i.section,
                    stmt=i.statement.replace("|", "/")[:110],
                    st=i.status,
                    ev=ev,
                )
            )
        lines.append("")
        return mark_report("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# STROBE template (22 items, cohort / cross-sectional mix)
# ---------------------------------------------------------------------------


_STROBE_TEMPLATE: Tuple[Dict[str, Any], ...] = (
    {
        "id": "1a",
        "section": "Title & Abstract",
        "statement": "Indicate the study's design with a commonly used term in the title or the abstract.",
        "required_keywords": (
            "cohort",
            "observational",
            "retrospective",
            "case-control",
            "cross-sectional",
        ),
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
    },
    {
        "id": "1b",
        "section": "Title & Abstract",
        "statement": "Provide a balanced summary of what was done and what was found in an informative abstract.",
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
    },
    {
        "id": "2",
        "section": "Introduction",
        "statement": "Explain the scientific background and rationale.",
        "required_evidence_aliases": ("manuscript_scaffold_bound", "literature_bundle"),
    },
    {
        "id": "3",
        "section": "Introduction",
        "statement": "State specific objectives, including any prespecified hypotheses.",
        "required_evidence_aliases": ("hypothesis_blueprint", "analysis_plan"),
    },
    {
        "id": "4",
        "section": "Methods",
        "statement": "Present key elements of study design early in the paper.",
        "required_evidence_aliases": ("analysis_plan",),
    },
    {
        "id": "5",
        "section": "Methods",
        "statement": "Describe the setting, locations and relevant dates.",
        "required_evidence_aliases": ("research_context",),
    },
    {
        "id": "6",
        "section": "Methods",
        "statement": "Give the eligibility criteria, sources and methods of participant selection.",
        "required_evidence_aliases": (
            "research_context",
            "table_one",
            "cohort_flow",
            "cohort_attrition",
            "cohort_locked",
        ),
    },
    {
        "id": "7",
        "section": "Methods",
        "statement": "Clearly define all outcomes, exposures, predictors, potential confounders and effect modifiers. Give diagnostic criteria.",
        "required_evidence_aliases": ("research_context",),
    },
    {
        "id": "8",
        "section": "Methods",
        "statement": "For each variable of interest give sources of data and details of methods of assessment (measurement).",
        "required_evidence_aliases": ("research_context",),
    },
    {
        "id": "9",
        "section": "Methods",
        "statement": "Describe any efforts to address potential sources of bias.",
        "required_evidence_aliases": (
            "missingness",
            "measurement_missingness",
            "data_preparation_provenance",
            "cohort_audit",
            "measurement_process_audit",
            "exposure_component_completeness_audit",
            "balance_positivity_context",
            "g_method_weight_diagnostics",
            "causal_audit_report",
            "methodological_rigor_report",
        ),
    },
    {
        "id": "10",
        "section": "Methods",
        "statement": "Explain how the study size was arrived at.",
        "required_evidence_aliases": (
            "research_context",
            "table_one",
            "cohort_flow",
            "cohort_attrition",
            "cohort_summary",
        ),
    },
    {
        "id": "11",
        "section": "Methods",
        "statement": "Explain how quantitative variables were handled in the analyses.",
        "required_evidence_aliases": ("analysis_plan",),
    },
    {
        "id": "12a",
        "section": "Methods",
        "statement": "Describe all statistical methods, including those used to control for confounding.",
        "required_evidence_aliases": (
            "analysis_plan",
            "primary_association",
            "adjusted_association",
            "association_estimates",
            "g_method_receipt",
        ),
    },
    {
        "id": "12b",
        "section": "Methods",
        "statement": "Describe any methods used to examine subgroups and interactions.",
        "required_evidence_aliases": (
            "prespecified_effect_modification",
            "fairness_subgroups",
            "subgroup_analysis",
            "subgroup_estimates",
            "interaction_analysis",
            "effect_modification",
        ),
        "required_keywords": (
            "subgroup",
            "interaction",
            "stratified",
            "stratification",
            "effect modification",
            "effect modifier",
        ),
        "required_manuscript_sections": ("methods",),
        "bound_manuscript_closes_prose": True,
    },
    {
        "id": "12c",
        "section": "Methods",
        "statement": "Explain how missing data were addressed.",
        "required_evidence_aliases": (
            "missingness",
            "measurement_missingness",
            "missing_data",
            "data_preparation_provenance",
        ),
        "required_keywords": (
            "missing data",
            "missingness",
            "complete-case",
            "complete case",
            "multiple imputation",
            "imputation",
        ),
        "required_manuscript_sections": ("methods",),
        "bound_manuscript_closes_prose": True,
    },
    {
        "id": "12d",
        "section": "Methods",
        "statement": "If applicable, explain how loss to follow-up was addressed.",
        "required_keywords": (
            "loss to follow-up",
            "lost to follow-up",
            "censoring",
            "censored",
            "follow-up completeness",
            "complete follow-up",
        ),
        "required_manuscript_sections": ("methods",),
        "bound_manuscript_closes_prose": True,
    },
    {
        "id": "12e",
        "section": "Methods",
        "statement": "Describe any sensitivity analyses.",
        "required_evidence_aliases": (
            "multiple_testing_report",
            "causal_audit_report",
            "robustness_panel",
            "robustness_summary",
            "robustness_matrix",
            "robustness_specs_locked",
            "sensitivity_analysis",
            "sensitivity_analyses",
            "e_values",
        ),
        "required_keywords": (
            "sensitivity analysis",
            "sensitivity analyses",
            "robustness analysis",
            "robustness analyses",
        ),
        "required_manuscript_sections": ("methods",),
        "bound_manuscript_closes_prose": True,
    },
    {
        # "Numbers at each stage" is the participant-flow / attrition item, NOT
        # the baseline-characteristics table — the prior ``table_one`` alias was
        # mis-specified. EasyICU agents emit the flow as a cohort_attrition /
        # cohort-flow artefact; credit it when that real artefact exists.
        "id": "13a",
        "section": "Results",
        "statement": "Report numbers of individuals at each stage of study.",
        "required_evidence_aliases": (
            "cohort_attrition",
            "attrition",
            "cohort_flow",
            "participant_flow",
            "study_flow",
            "eligibility_flow",
            "selection_flow",
            "cohort_counts",
            "target_trial_eligibility_flow",
        ),
    },
    {
        # Baseline characteristics table. Kept strict on purpose: it stays open
        # unless the agent actually surfaced a baseline-characteristics artefact
        # (a computed-but-unbound Table 1 is an honest reporting gap, not a
        # detector miss).
        "id": "14a",
        "section": "Results",
        "statement": "Give characteristics of study participants and information on exposures and potential confounders.",
        "required_evidence_aliases": (
            "table_one",
            "baseline_characteristics",
            "cohort_characteristics",
            "cohort_summary",
            "participant_characteristics",
        ),
    },
    {
        "id": "15",
        "section": "Results",
        "statement": "Report numbers of outcome events or summary measures over time.",
        "required_evidence_aliases": (
            "outcome_rate",
            "outcome_incidence",
            "outcome_events",
            "mortality_by_exposure",
            "event_counts",
            # The host's own typed product for exactly this question: the
            # exposure-outcome distribution owner emits n, events, rate and
            # interval per exposure level and registers it as
            # ``table:exposure_outcome_distribution``. The five names above are
            # what an agent might call it; this one is what the host DOES call
            # it, and leaving it out reported the item open on runs whose
            # deterministic owner had produced it. The module stays
            # import-free by design, so the tie to that constant is a boundary
            # contract test rather than an import.
            "exposure_outcome_distribution",
            "absolute_risk_context",
            "outcome_summary",
        ),
    },
    {
        # Effect estimate(s) with precision. The prior single ``primary_association``
        # alias missed the equivalent results artefacts EasyICU agents actually
        # emit (final_results_summary / evidence_bound_answer / robustness panel);
        # credit any of those real deliverables, consistent with the
        # artefact-bound == reported contract used across this checklist.
        "id": "16",
        "section": "Results",
        "statement": "Give unadjusted estimates and, if applicable, confounder-adjusted estimates and their precision.",
        "required_evidence_aliases": (
            "primary_association",
            "final_results_summary",
            "g_method_estimates",
            "adjusted_association",
            "unadjusted_association",
            "association_estimates",
            "effect_estimates",
            "evidence_bound_answer_to_research",
            "robustness_panel",
            "robustness_summary",
            "robustness_matrix",
        ),
    },
    {
        "id": "17",
        "section": "Results",
        "statement": "Report other analyses done, such as analyses of subgroups and interactions, and sensitivity analyses.",
        "required_evidence_aliases": (
            "robustness_panel",
            "robustness_summary",
            "robustness_matrix",
            "multiple_testing_report",
            "causal_audit_report",
            "prespecified_effect_modification",
            "fairness_subgroups",
            "e_values",
            "sensitivity_analysis",
            "subgroup_analysis",
        ),
    },
    {
        "id": "18",
        "section": "Discussion",
        "statement": "Summarise key results with reference to study objectives.",
        "required_evidence_aliases": (
            "primary_association",
            "final_results_summary",
            "evidence_bound_answer_to_research",
            "adjusted_association",
            "association_estimates",
            "g_method_estimates",
            "exposure_outcome_distribution",
            "outcome_incidence",
            "outcome_rate",
            "cohort_summary",
            "robustness_panel",
            "robustness_summary",
            "robustness_matrix",
        ),
    },
    {
        "id": "19",
        "section": "Discussion",
        "statement": "Discuss limitations of the study, taking into account sources of potential bias or imprecision.",
        "required_keywords": (
            "limitation",
            "residual confounding",
            "unmeasured confounding",
            "imprecision",
            "selection bias",
            "information bias",
            "measurement bias",
            "misclassification",
        ),
        "required_manuscript_sections": ("discussion", "limitations"),
        "bound_manuscript_closes_prose": True,
    },
    {
        "id": "20",
        "section": "Discussion",
        "statement": "Give a cautious overall interpretation of results considering objectives, limitations, multiplicity and other evidence.",
        "required_keywords": (
            "interpretation",
            "interpreted cautiously",
            "cautious interpretation",
            "interpret cautiously",
            "cautiously interpreted",
            "over-interpreted",
            "overinterpreted",
            "in context",
            "in the context of",
            "considering limitations",
            "interpreted in light of",
            "cautious conclusion",
        ),
        "required_manuscript_sections": ("discussion", "conclusion"),
        "bound_manuscript_closes_prose": True,
    },
    {
        "id": "21",
        "section": "Discussion",
        "statement": "Discuss the generalisability of the study results.",
        "required_keywords": (
            "generalisability",
            "generalizability",
            "generalisab",
            "generalizab",
            "generalise",
            "generalize",
            "external validity",
            "transportability",
            "external applicability",
            "applicability to other",
        ),
        "required_manuscript_sections": ("discussion", "limitations"),
        "bound_manuscript_closes_prose": True,
    },
    {
        "id": "22",
        "section": "Other",
        "statement": "Give the source of funding and the role of the funders for the present study.",
        "required_keywords": ("funding", "supported by"),
        "human_disclosure": True,
        "completion_owner": "Corresponding author / study investigators",
        "action_required": (
            "Disclose all funding sources and the role of funders (and verify "
            "author conflicts of interest and ethics/data-access statements "
            "required by the target journal) in the manuscript administrative "
            "sections before submission."
        ),
    },
)


def _strobe_items() -> List[ChecklistItem]:
    return [
        ChecklistItem(
            item_id=row["id"],
            section=row["section"],
            statement=row["statement"],
            required_evidence_aliases=tuple(row.get("required_evidence_aliases", ())),
            required_keywords=tuple(row.get("required_keywords", ())),
            required_manuscript_sections=tuple(
                row.get("required_manuscript_sections", ())
            ),
            bound_manuscript_closes_prose=bool(
                row.get("bound_manuscript_closes_prose", False)
            ),
            human_disclosure=bool(row.get("human_disclosure", False)),
            completion_owner=row.get("completion_owner"),
            action_required=row.get("action_required"),
        )
        for row in _STROBE_TEMPLATE
    ]


# ---------------------------------------------------------------------------
# TRIPOD+AI template (2024, 27 items)
# ---------------------------------------------------------------------------

_TRIPOD_AI_TEMPLATE: Tuple[Dict[str, Any], ...] = (
    {
        "id": "1",
        "section": "Title",
        "statement": "Identify the study as developing, validating, or updating a multivariable prediction model using AI/ML.",
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
        "required_keywords": ("prediction", "model", "AUROC", "calibration"),
    },
    {
        "id": "2",
        "section": "Abstract",
        "statement": "Provide a structured summary following TRIPOD+AI for abstracts.",
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
    },
    {
        "id": "3a",
        "section": "Introduction",
        "statement": "Background, rationale, and clinical context.",
        "required_evidence_aliases": ("literature_bundle",),
    },
    {
        "id": "3b",
        "section": "Introduction",
        "statement": "Objectives, including whether the study is developmental, validation, or updating.",
        "required_evidence_aliases": ("hypothesis_blueprint", "analysis_plan"),
    },
    {
        "id": "4",
        "section": "Methods",
        "statement": "Source of data and dates.",
        "required_evidence_aliases": ("research_context",),
    },
    {
        "id": "5a",
        "section": "Methods",
        "statement": "Eligibility / inclusion and exclusion.",
        "required_evidence_aliases": ("research_context", "table_one"),
    },
    {
        "id": "5b",
        "section": "Methods",
        "statement": "Setting (secondary / tertiary ICU; geography).",
        "required_evidence_aliases": ("research_context",),
    },
    {
        "id": "6a",
        "section": "Methods",
        "statement": "Outcome(s) and how they were measured / adjudicated.",
        "required_evidence_aliases": ("research_context", "outcome_rate"),
    },
    {
        "id": "6b",
        "section": "Methods",
        "statement": "Blinding of outcome ascertainment.",
        "required_keywords": ("blinded", "unblinded", "automatic"),
    },
    {
        "id": "7",
        "section": "Methods",
        "statement": "Predictors (features) including missing-data handling.",
        "required_evidence_aliases": ("research_context", "missingness"),
    },
    {
        "id": "8",
        "section": "Methods",
        "statement": "Sample size and effective-events-per-predictor calculation.",
        "required_evidence_aliases": ("research_context", "table_one"),
    },
    {
        "id": "9",
        "section": "Methods",
        "statement": "Handling of class imbalance and cohort composition.",
        "required_keywords": (
            "class imbalance",
            # bare stem (matches "imbalance"/"imbalanced"/"class-imbalance") so a
            # run that handled imbalance is credited even when it does not use the
            # exact two-word phrase.
            "imbalance",
            "weighting",
            "oversampling",
            "undersampling",
            "minority class",
        ),
    },
    {
        "id": "10a",
        "section": "Methods",
        "statement": "Model specification: algorithm family, hyperparameters, training procedure.",
        "required_evidence_aliases": ("analysis_plan",),
    },
    {
        "id": "10b",
        "section": "Methods",
        "statement": "Model performance metrics and their interpretation.",
        "required_evidence_aliases": (
            "model_performance",
            "prediction_performance",
            "primary_association",
        ),
    },
    {
        "id": "10c",
        "section": "Methods",
        "statement": "Calibration assessment plan.",
        "required_keywords": ("calibration",),
    },
    {
        "id": "11",
        "section": "Methods",
        "statement": "Validation strategy: internal (resampling) and external (other cohort / database).",
        # The item asks for the validation STRATEGY, described in Methods prose.
        # An internal scheme (held-out / patient-level split / cross-validation /
        # bootstrap) is the realistic bar for a single-database development study;
        # the previous cross-database-only evidence alias never matched it.
        # External RESULTS are a separate item (16), which stays open when no
        # external cohort exists. Keyword-only so a described internal strategy
        # is credited on its own.
        "required_keywords": (
            "held-out",
            "hold-out",
            "cross-validation",
            "resampling",
            "bootstrap",
            "internal validation",
            "patient-level split",
            "train-test split",
        ),
    },
    {
        "id": "12",
        "section": "Methods",
        "statement": "Fairness / subgroup performance plan.",
        "required_keywords": ("fairness", "subgroup", "age", "sex", "race"),
    },
    {
        "id": "13",
        "section": "Methods",
        "statement": "Risk of bias / sensitivity analysis.",
        "required_evidence_aliases": ("multiple_testing_report", "causal_audit_report"),
    },
    {
        "id": "14",
        "section": "Results",
        "statement": "Participants flow and characteristics.",
        "required_evidence_aliases": ("table_one",),
    },
    {
        "id": "15",
        "section": "Results",
        "statement": "Model performance on the development set (AUROC, calibration, Brier).",
        "required_evidence_aliases": ("model_performance", "primary_association"),
    },
    {
        "id": "16",
        "section": "Results",
        "statement": "External validation results.",
        "required_evidence_aliases": ("cross_database_summary",),
    },
    {
        "id": "17",
        "section": "Results",
        "statement": "Calibration plot / reliability diagram.",
        # This Results item is a FIGURE (a calibration plot / reliability
        # diagram). A produced calibration/reliability figure satisfies it even
        # when the prose does not use the exact words "calibration plot" /
        # "reliability diagram" (the prior keyword-only criteria never matched a
        # figure the run actually emitted). These are generic, case-neutral
        # figure-artefact names; `_alias_satisfied` prefix-matching credits e.g.
        # `discrimination_calibration` / `discrimination_calibration_panel`.
        "required_evidence_aliases": (
            "calibration_plot",
            "calibration_curve",
            "reliability_diagram",
            "discrimination_calibration",
        ),
    },
    {
        "id": "18",
        "section": "Results",
        "statement": "Subgroup / fairness results.",
        "required_keywords": ("fairness", "subgroup"),
    },
    {
        "id": "19",
        "section": "Results",
        "statement": "Decision-curve or net-benefit analysis, if applicable.",
        "required_keywords": ("decision curve", "net benefit"),
    },
    {
        "id": "20",
        "section": "Discussion",
        "statement": "Limitations and usability.",
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
    },
    {
        "id": "21",
        "section": "Other",
        "statement": "Data and code availability.",
        "required_evidence_aliases": ("analysis_plan", "reproducibility_envelope"),
    },
    {
        "id": "22",
        "section": "Other",
        "statement": "Registration, funding, conflicts of interest.",
        "required_keywords": ("funding", "registered"),
    },
)


def _tripod_ai_items() -> List[ChecklistItem]:
    return [
        ChecklistItem(
            item_id=row["id"],
            section=row["section"],
            statement=row["statement"],
            required_evidence_aliases=tuple(row.get("required_evidence_aliases", ())),
            required_keywords=tuple(row.get("required_keywords", ())),
        )
        for row in _TRIPOD_AI_TEMPLATE
    ]


# ---------------------------------------------------------------------------
# Internal phenotype-discovery reporting core (clustering + trajectory)
# ---------------------------------------------------------------------------
#
# Subphenotype clustering and longitudinal trajectory analysis have no EQUATOR
# reporting guideline, so they would otherwise leave the reporting-completeness
# dimension permanently unscored. This curated internal core lists the
# methodological reporting elements a reviewer of an ICU phenotype-discovery
# study expects. It is deliberately *process* completeness (did you report the
# selection criterion / stability / sizes), NOT a verdict on the cluster values
# — impartial: it prompts disclosure, it does not impose a "good enough"
# threshold. Items tagged ``longitudinal_only`` apply only when the run is a
# trajectory analysis; for a cross-sectional clustering run they are marked
# ``not_applicable`` (excluded from the denominator) rather than penalised.
_INTERNAL_PHENOTYPE_TEMPLATE: Tuple[Dict[str, Any], ...] = (
    {
        "id": "P1",
        "section": "Design",
        "statement": "State the phenotype-discovery objective and that the clusters/trajectories are hypothesis-generating, not validated biology.",
        "required_evidence_aliases": ("analysis_plan", "manuscript_scaffold_bound"),
    },
    {
        "id": "P2",
        "section": "Features",
        "statement": "List the clustering/trajectory input features, justify their selection, and confirm the outcome is NOT among the inputs (leakage).",
        "required_evidence_aliases": ("research_context", "analysis_plan"),
    },
    {
        "id": "P3",
        "section": "Features",
        "statement": "Describe feature scaling/standardisation and how mixed units/measurement scales were handled before distance/likelihood computation.",
        "required_keywords": (
            "scaling",
            "standardi",
            "z-score",
            "normalis",
            "normaliz",
        ),
    },
    {
        "id": "P4",
        "section": "Methods",
        "statement": "State the algorithm and the criterion used to choose the number of clusters/classes (silhouette, gap, BIC/AIC, elbow).",
        "required_keywords": (
            "silhouette",
            "bic",
            "aic",
            "gap statistic",
            "elbow",
            "number of clusters",
            "number of classes",
        ),
    },
    {
        "id": "P5",
        "section": "Methods",
        "statement": "Report a stability / reproducibility assessment (bootstrap, split-half, adjusted Rand index across seeds).",
        "required_keywords": (
            "stability",
            "bootstrap",
            "reproducib",
            "split-half",
            "adjusted rand",
            "consensus",
        ),
    },
    {
        "id": "P6",
        "section": "Results",
        "statement": "Report the size of each cluster/class and flag degenerate or near-empty groups.",
        "required_evidence_aliases": ("cluster_sizes", "cluster_summary", "table_one"),
    },
    {
        "id": "P7",
        "section": "Results",
        "statement": "Report an internal validity index for the solution (silhouette width, Calinski-Harabasz, posterior class-membership/entropy).",
        "required_keywords": (
            "silhouette",
            "posterior",
            "entropy",
            "calinski",
            "davies",
        ),
    },
    {
        "id": "P8",
        "section": "Results",
        "statement": "Characterise clusters/classes on clinically interpretable variables and compare outcomes across groups.",
        "required_evidence_aliases": (
            "primary_association",
            "table_one",
            "outcome_rate",
            "outcome_incidence",
            # Phenotype-native artefact names the clustering/trajectory agents
            # actually emit for this item: a per-cluster/-class variable profile
            # and a per-group outcome comparison. These are generic, case-neutral
            # names (not tied to any one benchmark cohort) and ``_alias_satisfied``
            # still credits only when the agent produced one of them.
            "cluster_characteristics",
            "cluster_profiles",
            "class_characteristics",
            "class_profiles",
            "cluster_mortality",
            "cluster_outcomes",
            "outcome_by_cluster",
            "outcome_by_class",
        ),
    },
    {
        "id": "P9",
        "section": "Trajectory",
        "statement": "Justify the longitudinal model class (GBTM/LCGA/k-means on trajectories), the time alignment/anchoring, and compare at least two candidate specifications.",
        "required_keywords": (
            "gbtm",
            "lcga",
            "group-based",
            "latent class",
            "trajectory model",
            "model comparison",
        ),
        "longitudinal_only": True,
    },
    {
        "id": "P10",
        "section": "Interpretation",
        "statement": "Discuss robustness limits and that cluster/trajectory labels require external validation before any clinical use.",
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
    },
)

# Manuscript cues that a phenotype run is longitudinal (so the trajectory-only
# items apply rather than being marked not-applicable). Used only as a FALLBACK
# when the task kind is unknown — the bare word "trajectory" is deliberately
# excluded because it appears in generic clinical prose ("a stable clinical
# trajectory") and in step/evidence names ("01_phenotype_trajectory_clustering")
# that do not imply longitudinal trajectory MODELLING. These cues name an actual
# longitudinal-modelling method or repeated-measures design.
_LONGITUDINAL_CUES: Tuple[str, ...] = (
    "longitudinal",
    "time-updated",
    "repeated measures",
    "gbtm",
    "lcga",
    "latent class growth",
    "group-based trajector",
    "trajectory model",
    "growth mixture",
)

# Task kinds whose longitudinal status is known authoritatively (so an agent that
# mislabels a cross-sectional k-means run as "trajectory clustering" — M3 — does
# not flip the trajectory-only items on via incidental wording).
_CROSS_SECTIONAL_PHENOTYPE_KINDS = frozenset({"subphenotype_clustering"})
_LONGITUDINAL_PHENOTYPE_KINDS = frozenset({"longitudinal_trajectory_analysis"})


def _phenotype_run_is_longitudinal(
    task_kind: Optional[str], bound_manuscript: str
) -> bool:
    """Decide whether trajectory-only checklist items apply.

    The task kind is authoritative when known: ``subphenotype_clustering`` is
    cross-sectional, ``longitudinal_trajectory_analysis`` is longitudinal. Only
    when the kind is unknown do we fall back to scanning the manuscript prose
    (with markdown citations/links stripped, so step names like
    ``01_phenotype_trajectory_clustering`` do not count) for an explicit
    longitudinal-modelling cue.
    """
    k = (task_kind or "").strip().lower()
    if k in _LONGITUDINAL_PHENOTYPE_KINDS:
        return True
    if k in _CROSS_SECTIONAL_PHENOTYPE_KINDS:
        return False
    text = re.sub(r"\[[^\]]+\]\([^)]*\)", "", bound_manuscript or "")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).lower()
    return any(cue in text for cue in _LONGITUDINAL_CUES)


_LONGITUDINAL_ONLY_ITEMS = frozenset(
    row["id"] for row in _INTERNAL_PHENOTYPE_TEMPLATE if row.get("longitudinal_only")
)


def _internal_phenotype_items() -> List[ChecklistItem]:
    return [
        ChecklistItem(
            item_id=row["id"],
            section=row["section"],
            statement=row["statement"],
            required_evidence_aliases=tuple(row.get("required_evidence_aliases", ())),
            required_keywords=tuple(row.get("required_keywords", ())),
        )
        for row in _INTERNAL_PHENOTYPE_TEMPLATE
    ]


# RECORD extension items supplement the primary study-design checklist. Item
# identifiers follow the extension; wording is deliberately concise and local.
_RECORD_TEMPLATE: Tuple[Dict[str, Any], ...] = (
    {
        "id": "1.1",
        "section": "Title & Abstract",
        "statement": "Name the source database in the title or abstract.",
        "required_evidence_aliases": ("manuscript_scaffold_bound",),
        "required_keywords": ("database", "registry", "electronic health record"),
    },
    {
        "id": "1.2",
        "section": "Title & Abstract",
        "statement": "Summarise the source population, geography, data type and study period.",
        "required_evidence_aliases": ("research_context",),
        "required_keywords": (
            "electronic health record",
            "routinely collected",
            "database",
        ),
    },
    {
        "id": "1.3",
        "section": "Title & Abstract",
        "statement": "Identify linked sources when the study combines records.",
        "required_keywords": ("record linkage", "linked data", "linked records"),
    },
    {
        "id": "6.1",
        "section": "Methods",
        "statement": "Share codes and algorithms used to select the study population.",
        "required_evidence_aliases": ("cohort_code_list", "cohort_selection_codes"),
    },
    {
        "id": "6.2",
        "section": "Methods",
        "statement": "Describe validation of population selection algorithms.",
        "required_keywords": (
            "validated algorithm",
            "validation of the algorithm",
            "algorithm validation",
        ),
    },
    {
        "id": "6.3",
        "section": "Methods",
        "statement": "Explain how the source population was filtered to the study cohort.",
        "required_evidence_aliases": (
            "cohort_attrition",
            "cohort_flow",
            "participant_flow",
        ),
    },
    {
        "id": "7.1",
        "section": "Methods",
        "statement": "Provide codes and algorithms defining exposures, outcomes and covariates.",
        "required_evidence_aliases": (
            "variable_code_list",
            "variable_definition_codes",
        ),
    },
    {
        "id": "12.1",
        "section": "Methods",
        "statement": "Describe the investigators' access to the full database population.",
    },
    {
        "id": "12.2",
        "section": "Methods",
        "statement": "Describe data cleaning and quality checks before analysis.",
        "required_evidence_aliases": ("data_cleaning", "cleaning_log"),
    },
    {
        "id": "12.3",
        "section": "Methods",
        "statement": "Explain linkage methods, level and quality where records were linked.",
        "required_keywords": ("linkage method", "linkage quality", "linkage algorithm"),
    },
    {
        "id": "13.1",
        "section": "Results",
        "statement": "Show counts through database selection and eligibility stages.",
        "required_evidence_aliases": (
            "cohort_attrition",
            "cohort_flow",
            "participant_flow",
        ),
    },
    {
        "id": "14.1",
        "section": "Results",
        "statement": "Report how many participants could be linked across sources.",
        "required_evidence_aliases": ("linkage_counts", "linkage_flow"),
    },
    {
        "id": "19.1",
        "section": "Discussion",
        "statement": "Discuss coding, missingness and other limitations of routinely collected data.",
        "required_keywords": (
            "coding accuracy",
            "data quality",
            "missing data",
            "measurement error",
        ),
    },
)

# These are local row identifiers, not a replacement for the published TARGET
# checklist. Each protocol element and its emulation mapping remains visible.
_TARGET_TEMPLATE: Tuple[Dict[str, Any], ...] = (
    {
        "id": "T1",
        "section": "Introduction",
        "statement": "Explain the causal question and rationale for emulation.",
        "required_keywords": ("target trial", "trial emulation"),
    },
    {
        "id": "T2",
        "section": "Target trial",
        "statement": "Define eligibility for the hypothetical trial.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("eligibility", "eligible"),
    },
    {
        "id": "T3",
        "section": "Target trial",
        "statement": "Specify the treatment strategies being compared.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("treatment strategies", "treatment strategy"),
    },
    {
        "id": "T4",
        "section": "Target trial",
        "statement": "Describe how treatment would be assigned in the target trial.",
    },
    {
        "id": "T5",
        "section": "Target trial",
        "statement": "Define time zero and align it with eligibility and assignment.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("time zero",),
    },
    {
        "id": "T6",
        "section": "Target trial",
        "statement": "Specify the start, end and duration of follow-up.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("follow-up", "follow up"),
    },
    {
        "id": "T7",
        "section": "Target trial",
        "statement": "Define the target trial outcome and its ascertainment.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("outcome",),
    },
    {
        "id": "T8",
        "section": "Target trial",
        "statement": "State the causal contrast and population to which it applies.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("estimand", "causal contrast", "causal effect"),
    },
    {
        "id": "T9",
        "section": "Target trial",
        "statement": "Describe the analysis planned for the hypothetical trial.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("trial analysis", "analysis plan"),
    },
    {
        "id": "T10",
        "section": "Emulation",
        "statement": "Describe the source data and study population for the emulation.",
        "required_evidence_aliases": ("research_context",),
        "required_keywords": (
            "database",
            "electronic health record",
            "routinely collected",
        ),
    },
    {
        "id": "T11",
        "section": "Emulation",
        "statement": "Map trial eligibility to observable cohort selection rules.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("eligibility", "eligible"),
    },
    {
        "id": "T12",
        "section": "Emulation",
        "statement": "Map each trial strategy to observed treatment and timing.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("treatment strategy", "treatment strategies"),
    },
    {
        "id": "T13",
        "section": "Emulation",
        "statement": "Explain how assignment, eligibility and time zero were aligned.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("time zero",),
    },
    {
        "id": "T14",
        "section": "Emulation",
        "statement": "Explain follow-up, deviations, censoring and competing events.",
        "required_keywords": ("censoring", "competing events", "treatment deviation"),
    },
    {
        "id": "T15",
        "section": "Emulation",
        "statement": "Map the trial outcome to its measurement in the data.",
        "required_evidence_aliases": ("target_trial_protocol",),
        "required_keywords": ("outcome",),
    },
    {
        "id": "T16",
        "section": "Methods",
        "statement": "State causal assumptions and how confounding and positivity were assessed.",
        "required_keywords": (
            "exchangeability",
            "positivity",
            "unmeasured confounding",
        ),
    },
    {
        "id": "T17",
        "section": "Methods",
        "statement": "Describe estimation, uncertainty and the emulation analysis.",
        "required_evidence_aliases": (
            "target_trial_weight_models",
            "target_trial_effect_estimates",
        ),
    },
    {
        "id": "T18",
        "section": "Methods",
        "statement": "Explain missing-data handling and sensitivity analyses.",
        "required_keywords": ("sensitivity analysis", "missing data"),
    },
    {
        "id": "T19",
        "section": "Results",
        "statement": "Report participant flow from the source to the eligible cohort.",
        "required_evidence_aliases": (
            "target_trial_eligibility_flow",
            "cohort_attrition",
            "cohort_flow",
        ),
    },
    {
        "id": "T20",
        "section": "Results",
        "statement": "Report the causal estimates and their uncertainty.",
        "required_evidence_aliases": ("target_trial_effect_estimates",),
    },
    {
        "id": "T21",
        "section": "Discussion",
        "statement": "Interpret results alongside biases and deviations from the target trial.",
        "required_keywords": (
            "unmeasured confounding",
            "immortal time bias",
            "limitations",
        ),
    },
    {
        "id": "T22",
        "section": "Discussion",
        "statement": "Discuss applicability to other populations and settings.",
        "required_keywords": (
            "generalisability",
            "generalizability",
            "transportability",
        ),
    },
)


# ---------------------------------------------------------------------------
# Auto-fill engine
# ---------------------------------------------------------------------------


_ARTIFACT_ID_PREFIXES = ("table_", "figure_", "statistic_", "log_", "code_")
_HASH_SUFFIX = re.compile(r"_[0-9a-f]{6,}$")


def _semantic_aliases_from_record(rec: Any) -> set:
    """Recover the agent's *semantic* artefact name(s) from one evidence record.

    Evidence ids are emitted as ``<type>_<name>_<hash>`` and the relative path as
    ``evidence/<type>_<name>_<hash>__<name>.<ext>`` — so the clean, run-stable
    name the agent chose (e.g. ``cohort_attrition``, ``final_results_summary``)
    is recoverable. ``_available_aliases`` previously kept only the hashed id, so
    every checklist item keyed to a step-output artefact was systematically
    false-open. This reads the real names; it does not loosen matching — an item
    is still credited only when the agent actually produced the named artefact.
    """
    out: set = set()
    rec_id = getattr(rec, "evidence_id", None)
    if rec_id:
        out.add(rec_id)
        # Strip the leading type prefix and the trailing content hash.
        stem = rec_id
        for pfx in _ARTIFACT_ID_PREFIXES:
            if stem.startswith(pfx):
                stem = stem[len(pfx) :]
                break
        stem = _HASH_SUFFIX.sub("", stem)
        if stem:
            out.add(stem)
    rel = getattr(rec, "relative_path", None) or ""
    if rel:
        base = rel.rsplit("/", 1)[-1]
        # The substantive name follows the ``__`` separator: ``..__<name>.<ext>``.
        if "__" in base:
            tail = base.split("__", 1)[1]
            tail = tail.rsplit(".", 1)[0]  # drop extension
            if tail:
                out.add(tail)
    return {a.lower() for a in out if a}


def _available_aliases(evidence_records: Iterable[Any]) -> set:
    ids: set = set()
    for rec in evidence_records:
        ids |= _semantic_aliases_from_record(rec)
    return ids


# Single-token, lowercase, length>=6 keywords are treated as inflectable stems:
# several checklist keywords are deliberately truncated before the inflection
# point (``standardi``, ``normaliz``, ``normalis``, ``reproducib``) so they can
# match ``standardized`` / ``normalization`` etc. A trailing ``\b`` made that
# impossible — ``\bstandardi\b`` never matches ``standardized`` (no boundary
# between ``i`` and ``z``), so a writer who DID describe standardisation was
# scored as not having reported it. We match those as a word *prefix* instead.
# Short tokens (``age``, ``bic``, ``sex``, ``aic``) and any keyword with a hyphen
# or space (``z-score``, ``loss to follow-up``) keep exact whole-word matching so
# the stem rule cannot, e.g., credit ``bic`` against ``bicarbonate``.
_STEM_KEYWORD_RE = re.compile(r"[a-z]{6,}$")


def _keyword_pattern(keyword: str) -> str:
    kw = keyword.strip()
    if _STEM_KEYWORD_RE.fullmatch(kw):
        return r"\b" + re.escape(kw) + r"[a-z]*"
    return r"\b" + re.escape(kw) + r"\b"


def _keyword_hit(text: str, keyword: str) -> bool:
    if not text or not keyword:
        return False
    return re.search(_keyword_pattern(keyword), text, flags=re.IGNORECASE) is not None


_PLACEHOLDER_CONTEXT_RE = re.compile(
    r"requires?\s+(?:author|manual|repository-owner)\s+verification"
    r"|(?:should|must)\s+be\s+(?:completed|verified|added|supplied|confirmed)"
    r"|\b(?:placeholder|pending|tbd|to be determined|to be completed)\b",
    flags=re.IGNORECASE,
)

_OMISSION_VERB_FRAGMENT = (
    r"(?:available|performed|conducted|assessed|evaluated|reported|done|"
    r"examined|included|discussed|addressed|described|specified|provided|"
    r"applicable|undertaken|explored|tested|estimated)"
)
_OMISSION_INFINITIVE_FRAGMENT = (
    r"(?:perform|conduct|assess|evaluate|report|examine|include|discuss|"
    r"address|describe|specify|provide|undertake|explore|test|estimate)"
)


def _keyword_context_is_non_substantive(context: str, keyword: str) -> bool:
    """Return True when ``context`` is a placeholder or negates doing the item.

    Scientific caveats naturally use words like ``not`` or ``without`` (e.g.,
    "residual confounding cannot be ruled out and causal inference is not
    supported", "should not be over-interpreted", "generalizability is not
    established without external validation", "no loss to follow-up"). Those
    are substantive reporting statements, unlike placeholder notices or
    statements that an analysis/discussion was not performed or unavailable.
    """
    if not context:
        return True
    if _PLACEHOLDER_CONTEXT_RE.search(context):
        return True
    kw_re = _keyword_pattern(keyword)
    patterns = (
        rf"\bno\b[^,.;:!?]{{0,60}}(?:{kw_re})[^,.;:!?]{{0,60}}\b(?:{_OMISSION_VERB_FRAGMENT}|analysis|analyses|variants?|testing|evaluation|assessment|checks?)\b",
        rf"(?:{kw_re})[^,.;:!?]{{0,60}}\b(?:(?:was|were|is|are|been)\s+)?(?:not|never)\s+{_OMISSION_VERB_FRAGMENT}\b",
        rf"\b(?:not|never)\s+{_OMISSION_VERB_FRAGMENT}\b[^,.;:!?]{{0,60}}(?:{kw_re})",
        rf"\b(?:did|do|does|could)\s+not\s+{_OMISSION_INFINITIVE_FRAGMENT}\b[^,.;:!?]{{0,60}}(?:{kw_re})",
        rf"\bwithout\s+(?:any\s+)?(?:{kw_re})\s+(?:analysis|analyses|testing|evaluation|assessment|variants?)\b",
        rf"(?:{kw_re})[^,.;:!?]{{0,40}}\b(?:unavailable|unassessed|unreported|omitted|unknown)\b",
        rf"\b(?:unavailable|unassessed|unreported|omitted|unknown)\b[^,.;:!?]{{0,40}}(?:{kw_re})",
        rf"\bnone\b[^,.;:!?]{{0,40}}(?:{kw_re})",
        rf"(?:{kw_re})[^,.;:!?]{{0,40}}\bnone\b",
    )
    return any(re.search(pat, context, flags=re.IGNORECASE) for pat in patterns)


_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")

_CANONICAL_SECTION_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("abstract", ("abstract", "summary")),
    ("introduction", ("introduction", "background")),
    ("methods", ("methods", "materials and methods", "methodology", "study methods")),
    ("results", ("results", "findings")),
    ("limitations", ("limitations", "strengths and limitations")),
    ("discussion", ("discussion", "interpretation")),
    ("conclusion", ("conclusion", "conclusions")),
    ("funding", ("funding", "funding statement")),
    ("ethics", ("ethics", "ethics approval", "ethical approval")),
    ("conflicts", ("conflicts of interest", "competing interests", "disclosures")),
)


def _canonical_section_name(heading: str) -> str:
    clean = re.sub(r"[^a-z0-9\s]", " ", heading.lower()).strip()
    clean = re.sub(r"\s+", " ", clean)
    for canonical, aliases in _CANONICAL_SECTION_ALIASES:
        if clean in aliases or any(clean.startswith(a + " ") for a in aliases):
            return canonical
    return clean


def _parse_manuscript_sections(text: str) -> Tuple[bool, List[Tuple[str, str, str]]]:
    """Parse markdown headings into ``(canonical_top, display_path, prose)`` blocks."""
    has_section_headings = False
    top_label = ""
    top_canonical = ""
    sub_label = ""
    current_lines: List[str] = []
    sections: List[Tuple[str, str, str]] = []

    def _flush() -> None:
        prose = "\n".join(current_lines).strip()
        if prose:
            display = f"{top_label} > {sub_label}" if (top_label and sub_label) else top_label
            sections.append((top_canonical, display, prose))

    for raw_line in str(text or "").splitlines():
        match = _HEADING_RE.match(raw_line.strip())
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            if level == 2:
                _flush()
                current_lines = []
                has_section_headings = True
                top_label = title
                top_canonical = _canonical_section_name(title)
                sub_label = ""
            elif level >= 3:
                _flush()
                current_lines = []
                has_section_headings = True
                sub_label = title
                if not top_label:
                    top_label = title
                    top_canonical = _canonical_section_name(title)
            else:
                # Level-1 title heading: never treated as body prose.
                continue
        else:
            current_lines.append(raw_line)
    _flush()
    return has_section_headings, sections


def _substantive_section_keyword_hits(
    text: str,
    keywords: Iterable[str],
    *,
    allowed_sections: Sequence[str] = (),
) -> Tuple[List[str], List[str]]:
    """Return ``(matched_keywords, matched_section_labels)`` from affirmative prose.

    Markdown headings and non-substantive/placeholder/omission sentences never
    count as evidence. When ``allowed_sections`` is specified and the manuscript
    contains markdown ``##``/``###`` headings, only prose inside matching
    sections is searched so a keyword mentioned in Methods cannot falsely close
    a Discussion or Limitations item.
    """
    kw_list = list(keywords)
    if not text or not kw_list:
        return [], []
    has_headings, parsed_sections = _parse_manuscript_sections(text)
    allowed = {s.strip().lower() for s in allowed_sections if s and s.strip()}
    if allowed and has_headings:
        candidate_blocks = [
            (display, prose)
            for top_canonical, display, prose in parsed_sections
            if top_canonical in allowed
        ]
    else:
        candidate_blocks = [(display, prose) for _, display, prose in parsed_sections]

    matched_keywords: List[str] = []
    matched_sections: List[str] = []
    for keyword in kw_list:
        hit_for_kw = False
        for display, prose in candidate_blocks:
            contexts = [
                part.strip()
                for part in re.split(r"(?<=[.!?。！？])|\n", prose)
                if part.strip()
            ]
            if any(
                _keyword_hit(context, keyword)
                and not _keyword_context_is_non_substantive(context, keyword)
                for context in contexts
            ):
                hit_for_kw = True
                if display and display not in matched_sections:
                    matched_sections.append(display)
        if hit_for_kw:
            matched_keywords.append(keyword)
    return matched_keywords, matched_sections


def _substantive_keyword_hits(text: str, keywords: Iterable[str]) -> List[str]:
    """Return keyword hits that occur in affirmative manuscript content.

    Markdown headings and negative/placeholder sentences describe missing
    content; they are not evidence that a reporting item was addressed.
    """
    hits, _ = _substantive_section_keyword_hits(text, keywords)
    return hits


def _alias_satisfied(required: str, available_aliases: set) -> bool:
    """A required alias is satisfied by an exact match OR by an available alias
    that is the same artefact under a more specific name.

    The agent names artefacts with descriptive suffixes (``missingness`` →
    ``missingness_summary`` / ``missingness_profile``; ``table_one`` →
    ``table_one_locked_cohort``; ``outcome_rate`` → ``outcome_rate_by_stage``).
    Exact set membership false-opens those, so match on a ``_``-delimited token
    prefix in either direction. The ``_`` boundary keeps it precise — it credits
    ``missingness_summary`` for ``missingness`` but not ``completeness`` (no
    prefix relation).
    """
    if required in available_aliases:
        return True
    pref = required + "_"
    for avail in available_aliases:
        if avail.startswith(pref) or required.startswith(avail + "_"):
            return True
    return False


def _autofill_item(
    *,
    item: ChecklistItem,
    available_aliases: set,
    manuscript_text: str,
    keyword_only_is_addressed: bool = False,
) -> None:
    if item.human_disclosure:
        owner = item.completion_owner or "Corresponding author / study investigators"
        action = (
            item.action_required
            or "Complete and verify this human-disclosure item before submission."
        )
        item.status = "researcher_to_complete"
        item.evidence_ids = []
        item.manuscript_sections = []
        item.completion_owner = owner
        item.action_required = action
        item.rationale = f"Researcher to complete ({owner}): {action}"
        return

    matched_evidence = [
        a
        for a in item.required_evidence_aliases
        if _alias_satisfied(a, available_aliases)
    ]
    matched_keywords, matched_sections = _substantive_section_keyword_hits(
        manuscript_text,
        item.required_keywords,
        allowed_sections=item.required_manuscript_sections,
    )
    has_any_evidence = bool(matched_evidence)
    has_any_keyword = bool(matched_keywords)
    has_bound_manuscript = _alias_satisfied(
        "manuscript_scaffold_bound", available_aliases
    )

    if item.bound_manuscript_closes_prose:
        # Either a real domain evidence artefact OR a substantive affirmative
        # passage in a bound manuscript closes the item. A bound manuscript
        # lacking the required passage leaves the item strictly OPEN.
        evidence_out = list(matched_evidence)
        if has_any_evidence:
            item.status = "addressed"
            if (
                has_any_keyword
                and has_bound_manuscript
                and "manuscript_scaffold_bound" not in evidence_out
            ):
                evidence_out.append("manuscript_scaffold_bound")
        elif has_any_keyword and has_bound_manuscript:
            item.status = "addressed"
            evidence_out.append("manuscript_scaffold_bound")
        elif has_any_keyword:
            item.status = "addressed" if keyword_only_is_addressed else "partial"
        else:
            item.status = "open"
        item.evidence_ids = evidence_out
        item.manuscript_sections = list(matched_sections)
    else:
        # Multi-alias rows are interpreted as alternatives (at least one of
        # these artefacts satisfies the item); that matches how reporting
        # guidelines actually read. Keyword lists are also alternatives.
        if item.required_evidence_aliases and item.required_keywords:
            # Both kinds specified: addressed only when both types match.
            if has_any_evidence and has_any_keyword:
                item.status = "addressed"
            elif has_any_evidence or has_any_keyword:
                item.status = "partial"
            else:
                item.status = "open"
        elif item.required_evidence_aliases:
            item.status = "addressed" if has_any_evidence else "open"
        elif item.required_keywords:
            if has_any_keyword:
                item.status = "addressed" if keyword_only_is_addressed else "partial"
            else:
                item.status = "open"
        else:
            item.status = "open"
        item.evidence_ids = list(matched_evidence)
        item.manuscript_sections = list(matched_sections)

    rationale_parts: List[str] = []
    if item.manuscript_sections:
        rationale_parts.append(
            "Manuscript section(s): " + ", ".join(item.manuscript_sections)
        )
    if matched_keywords:
        rationale_parts.append(
            "Keyword match(es): " + ", ".join(f"`{k}`" for k in matched_keywords)
        )
    if rationale_parts:
        item.rationale = "; ".join(rationale_parts)
    elif item.status == "open":
        needed = list(item.required_evidence_aliases) + list(item.required_keywords)
        if needed:
            item.rationale = "Awaiting: " + ", ".join(needed)


# STROBE item 12d ("If applicable, explain how loss to follow-up was addressed")
# lives under item 12 (statistical methods) and is, by STROBE's own design, a
# COHORT-with-follow-up item. For a cross-sectional / point-treatment analysis of
# an ICU admission there is no follow-up and hence no loss to follow-up, so the
# honest score is *not applicable*, not *open* — penalising it would mark a
# design feature as a reporting omission. We treat it as applicable only for kinds
# that inherently carry a time-to-event / follow-up dimension; everything else
# routes 12d to N/A. This is deliberately narrow: a survival kind that genuinely
# should discuss censoring/loss to follow-up stays applicable (and open if the
# writer did not address it) — we never auto-N/A a follow-up design.
_STROBE_FOLLOWUP_KINDS = frozenset({"survival_analysis"})

# Purely descriptive cohort kinds have no confounder-adjusted regression model
# by design; STROBE 16 asks for unadjusted estimates and, "if applicable",
# confounder-adjusted estimates with precision.
_STROBE_DESCRIPTIVE_ONLY_KINDS = frozenset(
    {"descriptive_epidemiology", "descriptive_cohort", "descriptive"}
)
_STROBE_DESCRIPTIVE_ESTIMATE_ALIASES: Tuple[str, ...] = (
    "exposure_outcome_distribution",
    "outcome_incidence",
    "outcome_rate",
    "absolute_risk_context",
    "cohort_summary",
)


def build_strobe_checklist(
    *,
    evidence_records: Iterable[Any],
    bound_manuscript: str,
    version: str = "2007",
    task_kind: Optional[str] = None,
) -> ChecklistReport:
    aliases = _available_aliases(evidence_records)
    items = _strobe_items()
    kind = str(task_kind).strip().lower() if task_kind else None
    followup_applicable = kind is None or kind in _STROBE_FOLLOWUP_KINDS
    is_descriptive_only = kind in _STROBE_DESCRIPTIVE_ONLY_KINDS
    for item in items:
        if item.item_id == "12d" and not followup_applicable:
            # No follow-up dimension in this design: loss to follow-up cannot
            # apply. Honest N/A (removed from the applicable denominator), not a
            # penalised open. When the kind is unknown we leave it applicable.
            item.status = "not_applicable"
            item.rationale = (
                "Not applicable: cross-sectional / point-treatment design with no "
                "longitudinal follow-up, so there is no loss to follow-up to address."
            )
            continue
        if item.item_id == "16" and is_descriptive_only:
            item.required_evidence_aliases = (
                item.required_evidence_aliases + _STROBE_DESCRIPTIVE_ESTIMATE_ALIASES
            )
        _autofill_item(
            item=item,
            available_aliases=aliases,
            manuscript_text=bound_manuscript,
            keyword_only_is_addressed=False,
        )
    return ChecklistReport(name="STROBE", version=version, items=items)


def build_tripod_ai_checklist(
    *,
    evidence_records: Iterable[Any],
    bound_manuscript: str,
    version: str = "2024",
) -> ChecklistReport:
    aliases = _available_aliases(evidence_records)
    items = _tripod_ai_items()
    for item in items:
        _autofill_item(
            item=item,
            available_aliases=aliases,
            manuscript_text=bound_manuscript,
        )
    return ChecklistReport(name="TRIPOD+AI", version=version, items=items)


def _build_extension_checklist(
    *,
    name: str,
    version: str,
    template: Sequence[Dict[str, Any]],
    evidence_records: Iterable[Any],
    bound_manuscript: str,
) -> ChecklistReport:
    aliases = _available_aliases(evidence_records)
    items = []
    for row in template:
        item = ChecklistItem(
            item_id=row["id"],
            section=row["section"],
            statement=row["statement"],
            required_evidence_aliases=tuple(row.get("required_evidence_aliases", ())),
            required_keywords=tuple(row.get("required_keywords", ())),
        )
        # The legacy matcher also accepts a shorter prefix of a required name.
        # For these extension items a generic "target_trial" or "cohort"
        # artifact cannot establish that a protocol, result, or flow exists.
        specific_aliases = {
            alias
            for alias in aliases
            if not any(
                required.startswith(alias + "_")
                for required in item.required_evidence_aliases
            )
        }
        _autofill_item(
            item=item, available_aliases=specific_aliases, manuscript_text=bound_manuscript
        )
        if item.status in {"open", "partial"}:
            item.rationale = "Needs author review." + (
                f" {item.rationale}" if item.rationale else ""
            )
        items.append(item)
    return ChecklistReport(name=name, version=version, items=items)


def build_record_checklist(
    *,
    evidence_records: Iterable[Any],
    bound_manuscript: str,
    version: str = "2015",
) -> ChecklistReport:
    """Assess RECORD extension items using the same evidence as STROBE."""
    return _build_extension_checklist(
        name="RECORD",
        version=version,
        template=_RECORD_TEMPLATE,
        evidence_records=evidence_records,
        bound_manuscript=bound_manuscript,
    )


def build_target_checklist(
    *,
    evidence_records: Iterable[Any],
    bound_manuscript: str,
    version: str = "2025",
) -> ChecklistReport:
    """Assess the target trial and its observational emulation."""
    return _build_extension_checklist(
        name="TARGET",
        version=version,
        template=_TARGET_TEMPLATE,
        evidence_records=evidence_records,
        bound_manuscript=bound_manuscript,
    )


def build_internal_phenotype_checklist(
    *,
    evidence_records: Iterable[Any],
    bound_manuscript: str,
    version: str = "internal-1",
    task_kind: Optional[str] = None,
) -> ChecklistReport:
    """Internal reporting core for subphenotype clustering / trajectory runs.

    Whether the trajectory-only items apply is decided by ``task_kind`` when
    known (``subphenotype_clustering`` → cross-sectional, trajectory items
    ``not_applicable``; ``longitudinal_trajectory_analysis`` → longitudinal), and
    otherwise inferred from the manuscript prose. This avoids inflating the
    coverage denominator with a longitudinal-modelling item on a cross-sectional
    run that an agent merely labelled "trajectory clustering".
    """
    aliases = _available_aliases(evidence_records)
    is_longitudinal = _phenotype_run_is_longitudinal(task_kind, bound_manuscript)
    items = _internal_phenotype_items()
    for item in items:
        if item.item_id in _LONGITUDINAL_ONLY_ITEMS and not is_longitudinal:
            item.status = "not_applicable"
            item.rationale = "not applicable: cross-sectional clustering run"
            continue
        _autofill_item(
            item=item,
            available_aliases=aliases,
            manuscript_text=bound_manuscript,
        )
    return ChecklistReport(
        name="Internal phenotype-discovery core", version=version, items=items
    )


# Authoritative task-kind -> reporting-checklist-name(s) map. The scorecard
# routes by ``task.kind`` and the pipeline emits by inferred analysis family;
# this keeps the two in agreement on which checklist file a kind expects.
_KIND_TO_CHECKLISTS: Dict[str, Tuple[str, ...]] = {
    "mortality_prediction": ("strobe", "tripod_ai"),
    "subphenotype_clustering": ("internal_phenotype",),
    "longitudinal_trajectory_analysis": ("internal_phenotype",),
    "causal_inference": ("strobe", "target"),
    "target_trial": ("strobe", "target"),
    "target_trial_emulation": ("strobe", "target"),
}


def checklist_names_for_kind(kind: Optional[str]) -> Tuple[str, ...]:
    """Reporting checklist name(s) a benchmark task ``kind`` expects.

    Defaults to STROBE for the observational/association kinds. Used by both the
    scorecard (to locate the emitted file) and run launchers (to force emission
    of the kind-matched checklist via ``reporting_checklist_names``).
    """
    return _KIND_TO_CHECKLISTS.get(str(kind or "").lower(), ("strobe",))


def plan_has_target_trial(plan: Any) -> bool:
    """Recognise the signed primary method and registered trial capabilities."""
    return any(
        getattr(step, "planned_analysis_role", None) == "primary"
        and (
            getattr(step, "method", None) == "signed_target_trial_suite"
            or getattr(step, "scientific_capability", None)
            in {"causal_target_trial_v1", "causal_target_trial_ccw_v1"}
        )
        for step in (getattr(plan, "steps", None) or ())
    )


_PHENOTYPE_FAMILIES = frozenset(
    {
        "trajectory_clustering",
        "subphenotype_clustering",
        "longitudinal_trajectory_analysis",
        "clustering",
        "trajectory",
        "subphenotype",
        "subphenotyping",
        "phenotyping",
        "phenotype",
        # Historical exact labels accepted by the public checklist selector.
        "subphenotype clustering",
        "phenotype discovery",
    }
)
_PREDICTION_FAMILIES = frozenset(
    {
        "prediction",
        "prediction_model",
        "dynamic_prediction",
        "validation",
        "external_validation",
        "mortality_prediction",
        "prediction_study",
        "validation_study",
    }
)


def choose_checklist(
    analysis_type: Optional[str],
    *,
    database: Optional[str] = None,
    requested_names: Optional[Sequence[str]] = None,
    target_trial: bool = False,
) -> Tuple[str, ...]:
    """Select the primary checklists and required study-specific extensions.

    ``database`` is the structured cohort source tag, not manuscript text.
    The causal family is the registry's target-trial capability. Explicit
    checklist selections retain their existing primary choices but do not
    suppress extensions required by the study's family or data source.
    """
    at = str(analysis_type or "").strip().lower()
    if requested_names is not None:
        chosen = tuple(str(name).lower() for name in requested_names)
    elif at in _PHENOTYPE_FAMILIES:
        chosen = ("internal_phenotype",)
    elif at in _PREDICTION_FAMILIES:
        chosen = ("strobe", "tripod_ai")
    else:
        chosen = ("strobe",)
    if (
        target_trial
        or at
        in {"causal_inference", "causal", "target_trial", "target_trial_emulation"}
    ) and "target" not in chosen:
        chosen += ("target",)
    if database and str(database).strip() and "record" not in chosen:
        chosen += ("record",)
    return chosen


def persist_reporting_checklists(
    *,
    enabled: bool,
    causal_audit_enabled: bool,
    requested_names: Sequence[str] | None,
    task_kind: str | None,
    bound_manuscript: str,
    plan: AnalysisPlan,
    context: ResearchContext | None,
    evidence: EvidenceStore,
    findings: list[ValidationFinding],
    per_step_records: Sequence[Mapping[str, Any]],
    run_dir: Path,
) -> None:
    """Report coverage from current analysis evidence and available bound prose."""
    selected: tuple[str, ...] = ()
    records = []
    if enabled:
        analysis_family = (
            getattr(plan, "analysis_type", None)
            or getattr(getattr(context, "user_preferences", None), "inferred_analysis_family", None)
            or task_kind
        )
        selected = choose_checklist(
            analysis_family,
            database=getattr(getattr(context, "cohort", None), "database", None),
            requested_names=requested_names,
            target_trial=plan_has_target_trial(plan),
        )
        selected = tuple("tripod_ai" if name == "tripod+ai" else name for name in selected)
        # Take a fresh verified view after the causal audit has been registered.
        # Run-level records survive resumes, including older bound manuscripts.
        inactive_prefixes = ()
        if not bound_manuscript:
            inactive_prefixes += ("manuscript_",)
        if not causal_audit_enabled:
            inactive_prefixes += ("causal_audit_",)
        records = [
            record for record in evidence.current_verified_records(per_step_records)
            if not record.evidence_id.startswith(inactive_prefixes)
        ]

    for key, build in (
        ("strobe", build_strobe_checklist),
        ("tripod_ai", build_tripod_ai_checklist),
        ("target", build_target_checklist),
        ("record", build_record_checklist),
        ("internal_phenotype", build_internal_phenotype_checklist),
    ):
        base_id = f"reporting_checklist_{key}"
        md_path = run_dir / f"{base_id}.md"
        json_path = run_dir / f"{base_id}.json"
        if key not in selected:
            md_path.unlink(missing_ok=True)
            json_path.unlink(missing_ok=True)
            continue

        options = {"task_kind": task_kind} if key in {"strobe", "internal_phenotype"} else {}
        report = build(evidence_records=records, bound_manuscript=bound_manuscript, **options)
        md_path.write_text(report.to_markdown(), encoding="utf-8")
        json_path.write_text(json.dumps(report.to_json(), indent=2, default=str), encoding="utf-8")
        md_record = evidence.register_file(
            kind="log", description=f"Auto-filled {report.name} reporting checklist (O16).",
            source_path=md_path, evidence_id=base_id,
            producer="pipeline", generation_mode="system", on_sha_change="new_id",
        )
        evidence.register_file(
            kind="log", description=f"Structured {report.name} reporting checklist (O16).",
            source_path=json_path, evidence_id=f"{base_id}_json",
            producer="pipeline", generation_mode="system", on_sha_change="new_id",
        )
        md_id = getattr(md_record, "evidence_id", base_id)
        summary = report.summary()
        findings.append(
            ValidationFinding(
                validator="reporting_checklist",
                severity="info",
                message=(
                    f"{report.name} coverage {summary['coverage']:.0%} "
                    f"({summary['n_addressed']} addressed, "
                    f"{summary['n_partial']} partial, "
                    f"{summary['n_open']} open, "
                    f"{summary['n_not_applicable']} n/a)."
                ),
                evidence_ids=[md_id],
                detail=summary,
            )
        )
        if summary["coverage"] < 0.5:
            findings.append(
                ValidationFinding(
                    validator="reporting_checklist",
                    severity="warning",
                    message=(
                        f"{report.name} reporting coverage below 50 %; "
                        "expect reviewer pushback on Methods completeness."
                    ),
                    evidence_ids=[md_id],
                    detail=summary,
                )
            )


__all__ = [
    "ChecklistItem",
    "ChecklistReport",
    "build_strobe_checklist",
    "build_tripod_ai_checklist",
    "build_record_checklist",
    "build_target_checklist",
    "build_internal_phenotype_checklist",
    "choose_checklist",
    "persist_reporting_checklists",
    "checklist_names_for_kind",
]
