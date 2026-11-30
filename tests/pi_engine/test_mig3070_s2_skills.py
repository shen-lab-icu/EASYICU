"""S3070-B shard 2 verification tests for the 37 Pi skill rules (S3052-035..071)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from easyicu.pi_engine import config as pi_config
from easyicu.pi_engine import registry as pi_registry
from easyicu.pi_engine.workspace import ToolContext
from easyicu.webserver.pi_copilot.service import PiCopilotService

CARRY_COMMENT_RE = re.compile(r"<!--.*?-->")

# Format: b_id|skill_name|section_key|tool_name|bold_label|term1,term2,term3
_RAW_SPECS = """
S3052-035|easyicu-definitions|definition_pitfalls|pe_validators_definitions|Diagnosis codes:|stay-level,membership,onset
S3052-036|easyicu-study-design|causal|pe_methods_cox|First stay vs all stays:|eligible,patient,clustering
S3052-037|easyicu-data|time_alignment_semantics|pe_data_build_table|Feature timing:|anchor,windowed,time zero
S3052-038|easyicu-data|time_alignment_semantics|pe_data_build_table|Within-window aggregation by variable kind:|median,ordinal,binary
S3052-039|easyicu-study-design|causal|pe_methods_cox|Window ordering:|exposure,precede,outcome
S3052-040|easyicu-data|time_alignment_semantics|pe_data_build_table|Across ICU DBs:|harmonise,units,outliers
S3052-041|easyicu-study-design|causal|pe_methods_cox|Data splitting:|subject,leakage,patient
S3052-042|easyicu-study-design|prediction|pe_methods_logistic|Regression:|collinearity,separation,fallback
S3052-043|easyicu-study-design|causal|pe_methods_cox|Prevalent-exposure exclusion:|incident,exclude,prevalent
S3052-044|easyicu-study-design|prediction|pe_methods_logistic|Missing data semantics:|missingness,informative,impute
S3052-045|easyicu-data|time_alignment_semantics|pe_data_build_table|Measurement frequency:|acuity,companion,indicators
S3052-046|easyicu-study-design|causal|pe_methods_cox|Confounding:|confounders,post-baseline,mediators
S3052-047|easyicu-study-design|prediction|pe_methods_logistic|Common binary ICU outcomes:|overstating,prevalence,absolute
S3052-048|easyicu-study-design|descriptive|pe_methods_describe|Estimand:|strobe,record,tripod
S3052-049|easyicu-deliverables|figures_manuscript_refs|pe_results_write_manuscript|Main figures:|distinct,chart,cohort
S3052-050|easyicu-study-design|causal|pe_methods_cox|Confounder selection:|baseline,missingness,severity
S3052-051|easyicu-study-design|descriptive|pe_methods_describe|Target-trial protocol:|treatment,initiate,grace
S3052-052|easyicu-disclosure|uncertainty_limitations_replication|pe_results_write_manuscript|Causal ceiling:|consistency,exchangeability,positivity
S3052-053|easyicu-data|time_alignment_semantics|pe_data_build_table|Treatment capture:|coverage,pre-admission,absent
S3052-054|easyicu-study-design|prediction|pe_methods_logistic|Sensitivity:|prespecify,landmark,missingness
S3052-055|easyicu-study-design|prediction|pe_methods_logistic|Complete-case sensitivity:|non-missing,variables,dropna
S3052-056|easyicu-study-design|causal|pe_methods_cox|Delayed treatment:|baseline,delayed,initiation
S3052-057|easyicu-disclosure|uncertainty_limitations_replication|pe_results_write_manuscript|Dependence:|patient,grouping,first-stay
S3052-058|easyicu-definitions|definition_pitfalls|pe_validators_definitions|Exposure groups:|mutually,exclusive,reference
S3052-059|easyicu-definitions|definition_pitfalls|pe_validators_definitions|Eligibility missingness:|complete_case,treat_as_not_met,partially
S3052-060|easyicu-study-design|causal|pe_methods_cox|Time zero & immortal-time bias:|admission,event,anchors
S3052-061|easyicu-data|time_alignment_semantics|pe_data_build_table|Event indicators vs true missingness:|positive-only,event,absence
S3052-062|easyicu-study-design|prediction|pe_methods_logistic|Imputation & MNAR:|rubin-pooled,exclude,outcome
S3052-063|easyicu-study-design|prediction|pe_methods_logistic|Restricted cubic splines:|harrell,quantile,knots
S3052-064|easyicu-study-design|prediction|pe_methods_logistic|Proportional hazards:|schoenfeld,residuals,cluster
S3052-065|easyicu-study-design|prediction|pe_methods_logistic|Unmeasured confounding:|e-value,observed,prevalence
S3052-066|easyicu-deliverables|figures_manuscript_refs|pe_results_write_manuscript|Manuscript:|imrad,abstract,methods
S3052-067|easyicu-deliverables|results_document_contract|pe_results_record|P-values:|floor,underflow,precision
S3052-068|easyicu-deliverables|figures_manuscript_refs|pe_results_write_manuscript|Typography & privacy:|typography,log-spaced,ratio
S3052-069|easyicu-study-design|descriptive|pe_methods_describe|Design citations:|dimensions,population,windows
S3052-070|easyicu-data|core_tool_flow|pe_ideas_feasibility|Feasibility tiers:|executable,reextract,new_concept
S3052-071|easyicu-study-design|descriptive|pe_methods_describe|Novelty & feasibility:|already_done,crowded_but_differentiable,sparse
""".strip()

SKILL_ROW_SPECS = [
    (parts[0], parts[1], parts[2], parts[3], parts[4], tuple(parts[5].split(",")))
    for line in _RAW_SPECS.splitlines()
    for parts in [line.split("|")]
]


def _tool_params(tool_name: str) -> SimpleNamespace:
    if tool_name == "pe_data_build_table":
        return SimpleNamespace(
            concepts=[SimpleNamespace(key="crea", window=None)],
            outcome_columns=lambda: [],
        )
    return SimpleNamespace()


def _staged_skills(config: pi_config.EngineConfig) -> dict[str, tuple[dict, str]]:
    staged = PiCopilotService._engine_session_params(config)["pi_engine"]["skills"]
    by_name = {}
    for skill in staged:
        _, front, body = skill.split("---", 2)
        metadata = yaml.safe_load(front)
        assert metadata["name"] not in by_name
        by_name[metadata["name"]] = (metadata["sections"], body)
    return by_name


@pytest.mark.parametrize(
    ("b_id", "skill_name", "section_key", "tool_name", "bold_label", "required_terms"),
    SKILL_ROW_SPECS,
    ids=[spec[0] for spec in SKILL_ROW_SPECS],
)
def test_skill_rule_delivered_with_substantive_directive(
    tmp_path: Path,
    b_id: str,
    skill_name: str,
    section_key: str,
    tool_name: str,
    bold_label: str,
    required_terms: tuple[str, ...],
) -> None:
    config = pi_config.EngineConfig(engine="pi")
    sections, body = _staged_skills(config)[skill_name]
    section_body = pi_registry._section_text(body)[sections[section_key]]
    matching_lines = [
        CARRY_COMMENT_RE.sub("", line).strip()
        for line in section_body.splitlines()
        if f"**{bold_label}**" in line
    ]
    assert len(matching_lines) == 1, f"{b_id}: expected 1 line for {bold_label}"
    directive_lower = matching_lines[0].lower()
    for term in required_terms:
        assert term in directive_lower, f"{b_id}: missing {term!r} in {bold_label}"

    ctx = ToolContext(
        workspace=tmp_path,
        session_id="s-mig3070-s2",
        run_id=f"r-{b_id}",
        source="demo",
        config=config,
        guard_log=tmp_path / "guard.log",
    )
    routed = {
        e["skill"]
        for e in pi_registry._skill_pointers(
            tool_name, _tool_params(tool_name), ctx
        ).get("skills", [])
    }
    assert skill_name in routed, f"{b_id}: {tool_name} did not route {skill_name}"

    disabled = pi_config.EngineConfig(engine="pi", disabled_skills=(skill_name,))
    assert skill_name not in _staged_skills(disabled)
    off_ctx = ToolContext(
        workspace=tmp_path,
        session_id="s-mig3070-s2",
        run_id=f"r-{b_id}-off",
        source="demo",
        config=disabled,
        guard_log=tmp_path / "guard_off.log",
    )
    off_routed = {
        e["skill"]
        for e in pi_registry._skill_pointers(
            tool_name, _tool_params(tool_name), off_ctx
        ).get("skills", [])
    }
    assert skill_name not in off_routed
