"""Writer-side scalar / digest helpers extracted from pipeline.py.

These functions pull machine-readable scalars out of step_summary payloads
and CSV artefacts so the writer prompt receives a compact, deterministic
evidence digest instead of the raw run directory. Moved out of pipeline.py
on 2026-05-27 as part of the pipeline.py size-reduction effort; the
behaviour is unchanged.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from easyicu.databases.profiles import database_display_name
from ..schema import ResearchContext, ValidationFinding
from ..gates.publication_disclosure import SMALL_CELL_BELOW
from ..research_context.outbound import (
    SUPPRESSED_COUNT, complementary_suppressed_fields, project_outbound_counts, project_outbound_step_summary,
)
from ..authority.evidence_store import EvidenceStore
from ..authority.target_trial_scientific_claims import (
    TARGET_TRIAL_REPORTING_KEY,
    TARGET_TRIAL_REPORTING_SCHEMA_VERSION,
)
from .readiness import _blocked_outcome_step_ids
from .manuscript_provenance import verified_evidence_json as _verified_evidence_json
from .robustness_consistency import (
    SENSITIVITY_COUNT_FIELD, SENSITIVITY_COUNT_PHRASE,
    independent_panel_rows, independent_registered_rows, robustness_consistency,
    writer_lines as consistency_writer_lines,
)
from ..robustness.panel import (
    ROBUSTNESS_NOT_ESTIMABLE_REASONS,
    RobustnessPanel,
    load_robustness_panel,
    not_estimable_locked_specs,
    row_was_estimated,
    unexecuted_locked_spec_ids,
)
from ..authority.runtime_artifacts import (
    current_step_records,
    verified_run_evidence_path,
)
from ..scalar_utils import _first_present_scalar, _flatten_scalar_dict
from .p_values import prepare_p_values_for_writer, render_claim_value_for_writer
from .manuscript_labels import normalize_paper_language
from .population_selection import AnalyzedPopulation

__all__ = [
    "_resolve_writer_aux_path",
    "_summarise_table_one_rows",
    "_summarise_primary_association_table",
    "_preferred_writer_evidence_names",
    "_render_writer_evidence_digest",
    "_render_writer_evidence_digest_v2",
    "WRITER_DIGEST_PREFERRED_KEYS",
]


def render_local_first_observed_source_flow(
    *, evidence: EvidenceStore, approved_plan_sha256: str,
    decision_set_sha256: str, language: str,
) -> tuple[str, dict[str, Any]]:
    """Render host-verified counts locally, after every model call has ended.

    These claims deliberately do not join the model-facing numeric registry.
    Each displayed value names its exact JSON field, avoiding value-based
    matching when several exclusion counts happen to be equal.
    """
    owner = "first_observed_source_flow"
    payload = _verified_evidence_json(evidence, owner, exact_evidence_id=True,
        expected_kind="table", expected_producer="host")
    record = evidence.get(owner)
    binding = payload.get("binding", {})
    if (record is None or record.generation_mode != "system" or record.produced_by_step
            or payload.get("schema_version") != "easyicu.first-observed-source-flow-evidence/1"
            or payload.get("not_lifetime_first_icu") is not True
            or payload.get("disclosure") != "local_report_with_publication_review"
            or binding.get("approved_plan_sha256") != approved_plan_sha256
            or binding.get("decision_set_sha256") != decision_set_sha256):
        raise ValueError("first_observed_local_report_authority_invalid")
    from ..authority.run_input import DEFERRED_ACTUAL_CAPSULE_EVIDENCE_ID, DEFERRED_RECEIPT_EVIDENCE_ID

    dependency_ids = {DEFERRED_ACTUAL_CAPSULE_EVIDENCE_ID, DEFERRED_RECEIPT_EVIDENCE_ID}
    if set(record.inputs) != dependency_ids or any(
        not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None
        for value in (binding.get(key) for key in (
            "recipe_sha256", "coordinate_sha256", "source_attestation_sha256",
            "actual_capsule_sha256", "actual_cohort_sha256", "deferred_receipt_sha256"))
    ):
        raise ValueError("first_observed_local_report_dependencies_invalid")
    capsule = _verified_evidence_json(evidence, DEFERRED_ACTUAL_CAPSULE_EVIDENCE_ID,
                                     exact_evidence_id=True, expected_kind="log")
    receipt = _verified_evidence_json(evidence, DEFERRED_RECEIPT_EVIDENCE_ID,
                                     exact_evidence_id=True, expected_kind="log")
    body = receipt.get("body", {})
    if (evidence.get(DEFERRED_ACTUAL_CAPSULE_EVIDENCE_ID).sha256 != binding["actual_capsule_sha256"]
            or evidence.get(DEFERRED_RECEIPT_EVIDENCE_ID).sha256 != binding["deferred_receipt_sha256"]
            or capsule.get("cohort_sha256") != binding["actual_cohort_sha256"]
            or not isinstance(receipt.get("signature"), str)
            or any(body.get(left) != binding[right] for left, right in (
                ("approved_plan_sha256", "approved_plan_sha256"), ("decision_set_sha256", "decision_set_sha256"),
                ("recipe_sha256", "recipe_sha256"), ("capsule_sha256", "actual_capsule_sha256"),
                ("cohort_sha256", "actual_cohort_sha256")))):
        raise ValueError("first_observed_local_report_dependencies_invalid")
    chinese = str(language).lower().startswith("zh")
    labels = {
        "source_patients_n": ("Source-visible patients", "来源中可见的患者人数"),
        "source_stays_n": ("Source ICU unit-stay records", "来源 ICU 单元记录数"),
        "eligible_patients_n": ("Eligible patients in the analytic cohort", "纳入分析队列的患者人数"),
        "first_icu_order_or_type_unverifiable_n": ("First ICU order or unit type could not be verified", "首次 ICU 次序或单元类型无法确认的人数"),
    }
    reasons = {
        "hospitalization_identifier_missing_or_invalid_n": ("Missing or invalid hospitalization identity", "住院标识缺失或无效"),
        "hospitalization_identifier_shared_across_patients_n": ("Hospitalization identity shared by different patients", "不同患者共享住院标识"),
        "multiple_observed_hospitalizations_n": ("Multiple source-visible hospitalizations", "存在多次可见住院"),
        "first_icu_order_or_type_unverifiable_n": ("Unverifiable first ICU order or unit type", "首次 ICU 次序或单元类型无法确认"),
        "age_unknown_or_invalid_n": ("Unknown or invalid age", "年龄未知或无效"),
        "under_18_n": ("Below the reviewed adult age threshold", "低于审阅计划的成人年龄下限"),
    }
    counts = payload.get("counts", {})
    rows = [(f"counts.{key}", counts.get(key), label) for key, label in labels.items()]
    for group, prefix, allowed in (
        ("excluded_patients_by_reason", ("Excluded patients — ", "排除患者人数："), reasons),
        ("excluded_stays_by_reason", ("Excluded ICU unit-stay records — ", "排除 ICU 单元记录数："),
         {**reasons, "non_selected_unit_n": ("Other units of eligible patients", "符合条件患者的其他单元")}),
    ):
        exclusions = counts.get(group)
        if not isinstance(exclusions, dict) or set(exclusions) - set(allowed):
            raise ValueError("first_observed_local_report_counts_invalid")
        rows.extend((f"counts.{group}.{key}", value,
                     tuple(prefix[i] + allowed[key][i] for i in range(2)))
                    for key, value in sorted(exclusions.items()))
    claims = [claim for claim in evidence.numeric_claims()
              if claim.step_id == owner and claim.evidence_id == owner]
    title = "来源人群筛选记录" if chinese else "Source population selection"
    lines, definitions, binding_map = [f"\n\n### {title}\n"], [], {}
    for index, (source_field, number, label) in enumerate(rows, 1):
        matches = [claim for claim in claims if claim.source_field == source_field]
        if (type(number) is not int or number < 0 or len(matches) != 1
                or matches[0].canonical != number or matches[0].value != str(number)):
            raise ValueError("first_observed_local_report_claim_mismatch")
        claim = matches[0]
        footnote = f"source_flow_{index}"
        binding_map[footnote] = claim
        lines.append(f"- {label[int(chinese)]}: {number}[^{footnote}]\n")
        definitions.append(f"[^{footnote}]: value={claim.value}; step={claim.step_id}; "
                           f"field={claim.source_field}; evidence={claim.evidence_id}; sha256={record.sha256}\n")
    lines.append("\n" + (
        "以上为完整来源在其他研究筛选前的人群记录；ICU 单元记录数不代表住院次数。"
        "本研究只能确认来源内可观察的首次 ICU，不能保证是患者终生首次 ICU。"
        "此段由本机根据已核验记录生成，未发送给模型。\n"
        if chinese else
        "These are complete-source counts before other study filters. ICU unit-stay records are not hospitalizations. "
        "The selected stay is the first observable ICU stay in this source, not necessarily the patient's lifetime first ICU stay. "
        "This section was generated locally from verified records and was not sent to a model.\n"
    ))
    return "".join(lines) + "\n" + "".join(definitions), binding_map


def _resolve_writer_aux_path(
    *,
    run_dir: Path,
    step_id: str,
    candidate: Optional[Any],
    artifact_binding: Mapping[str, Any] | None = None,
    evidence: EvidenceStore | None = None,
) -> Optional[Path]:
    if not candidate:
        return None
    if artifact_binding is not None:
        if evidence is None:
            raise RuntimeError("writer artifact binding requires an EvidenceStore")
        product_id = str(artifact_binding.get("product_id") or "")
        relative_path = str(artifact_binding.get("envelope_relative_path") or "")
        if str(candidate) != relative_path:
            raise RuntimeError(
                f"writer auxiliary path disagrees with sealed product {product_id}"
            )
        evidence_id = str(artifact_binding.get("evidence_id") or "")
        record = evidence.get(evidence_id)
        if (
            record is None
            or record.evidence_id != evidence_id
            or record.sha256 != artifact_binding.get("sha256")
            or record.relative_path != artifact_binding.get("evidence_relative_path")
            or record.produced_by_step != step_id
        ):
            raise RuntimeError(
                f"writer auxiliary product {product_id} lost immutable evidence identity"
            )
        path = verified_run_evidence_path(evidence.root, record)
        if path is None:
            raise RuntimeError(
                f"writer auxiliary product {product_id} failed evidence verification"
            )
        return path
    raw = Path(str(candidate))
    if raw.is_absolute() and raw.exists():
        return raw
    candidates = [
        run_dir / "steps" / step_id / "outputs" / raw.name,
        run_dir / "steps" / step_id / "outputs" / str(raw),
        run_dir / str(raw),
    ]
    return next((path for path in candidates if path.exists()), None)


def _summarise_table_one_rows(rows: Any) -> Dict[str, Any]:
    if not isinstance(rows, list):
        return {}
    wanted = {
        "age": "age",
        "sofa2": "sofa2",
        "lact": "lact",
        "creat": "creat",
        "map": "map",
        "los_icu": "los_icu",
    }
    summary: Dict[str, Any] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        variable = str(item.get("variable") or "").strip().lower()
        if variable not in wanted:
            continue
        prefix = wanted[variable]
        for source_key, target_key in (
            ("n", f"{prefix}_n"),
            ("median", f"{prefix}_median"),
            ("q25", f"{prefix}_q25"),
            ("q75", f"{prefix}_q75"),
        ):
            scalar = _first_present_scalar(item, (source_key,))
            if scalar is not None:
                summary[target_key] = scalar
        common_n = item.get("most_common_n")
        total = item.get("n")
        if (
            isinstance(common_n, (int, float)) and not isinstance(common_n, bool)
            and isinstance(total, (int, float)) and not isinstance(total, bool)
            and SMALL_CELL_BELOW <= common_n <= total
        ):
            summary[f"{prefix}_most_common_share"] = common_n / total
    return project_outbound_counts(summary)


def _summarise_primary_association_table(
    path: Optional[Path],
    *,
    expected_sha256: str | None = None,
) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        raw = path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise RuntimeError("writer auxiliary artifact changed while being read")
        frame = pd.read_csv(io.BytesIO(raw))
    except RuntimeError:
        raise
    except Exception:
        return {}
    if frame.empty:
        return {}
    cols = {str(c).lower(): c for c in frame.columns}
    variable_col = cols.get("variable") or cols.get("term")
    odds_col = cols.get("odds_ratio") or cols.get("or")
    lower_col = cols.get("or_lower") or cols.get("ci_lower") or cols.get("lower")
    upper_col = cols.get("or_upper") or cols.get("ci_upper") or cols.get("upper")
    p_col = cols.get("p_value") or cols.get("p")
    if variable_col is None:
        return {}
    digest: Dict[str, Any] = {}
    for _, row in frame.iterrows():
        variable = str(row.get(variable_col) or "").strip()
        if not variable or variable.lower() == "intercept":
            continue
        key = variable.replace(" ", "_")
        if odds_col is not None:
            val = _first_present_scalar(row, (odds_col,))
            if val is not None:
                digest[f"{key}_or"] = val
        if lower_col is not None:
            val = _first_present_scalar(row, (lower_col,))
            if val is not None:
                digest[f"{key}_ci_low"] = val
        if upper_col is not None:
            val = _first_present_scalar(row, (upper_col,))
            if val is not None:
                digest[f"{key}_ci_high"] = val
        if p_col is not None:
            val = _first_present_scalar(row, (p_col,))
            if val is not None:
                digest[f"{key}_p_value"] = val
    return digest


def _preferred_writer_evidence_names(
    evidence: EvidenceStore,
    per_step_records: Sequence[Dict[str, Any]] | None = None,
) -> List[str]:
    aliases = evidence.aliases()
    allowed_ids = (
        {
            str(record.evidence_id)
            for record in evidence.current_verified_records(per_step_records)
        }
        if per_step_records is not None
        else None
    )
    allowed_names = (
        set(evidence.current_resolvable_names(per_step_records))
        if per_step_records is not None else None
    )

    def is_citable(name: str) -> bool:
        record = evidence.get(name)
        if record is None:
            return False
        if allowed_names is not None and name not in allowed_names:
            return False
        if allowed_ids is not None and record.evidence_id not in allowed_ids:
            return False
        return record.finding_severity not in {"warning", "error"}

    preferred = [
        "table_one",
        "cohort_summary",
        "research_context",
        "outcome_incidence",
        "outcome_rate",
        "mortality_rate",
        "primary_association",
        "multiple_testing_report",
        "fairness_subgroups",
        "literature_prisma",
        "causal_audit_report",
        "causal_audit_summary",
        "reporting_checklist",
        "publication_figure_contract",
    ]
    out: List[str] = [name for name in preferred if is_citable(name)]
    step_aliases = [name for name in sorted(aliases) if re.match(r"^\d{2}[_-]", name)]
    for name in step_aliases:
        if name not in out and is_citable(name):
            out.append(name)
    if per_step_records is not None:
        for claim in evidence.authoritative_numeric_claims(per_step_records):
            name = str(claim.evidence_id)
            if name not in out and is_citable(name):
                out.append(name)
        # A conflicted alias is not a valid writer citation. Offer both
        # successful result owners by exact id so the writer can still cite
        # the right result without relying on parallel completion order.
        from ..authority.evidence_record_resolution import current_conflicted_evidence_aliases

        conflicts = current_conflicted_evidence_aliases(
            per_step_records, current_evidence_ids=allowed_ids or set(), aliases=aliases,
        )
        candidates = {aliases[name] for name in conflicts if name in aliases}
        for row in current_step_records(per_step_records):
            retained = row.get("retained_cross_step_aliases")
            if (
                str(row.get("status") or "").strip().lower() == "ok"
                and isinstance(retained, Mapping)
                and conflicts.intersection(retained)
            ):
                candidates.update(str(value) for value in row.get("evidence_ids") or ())
        for name in sorted(candidates):
            record = evidence.get(name)
            if (
                record is not None and record.evidence_id == name
                and record.kind in {"table", "statistic", "figure"}
                and name not in out and is_citable(name)
            ):
                out.append(name)
    if out:
        return out
    clean_names: List[str] = []
    seen: set[str] = set()
    for name in evidence.resolvable_names():
        if name in seen or not is_citable(name):
            continue
        seen.add(name)
        clean_names.append(name)
    if clean_names or per_step_records is not None:
        return clean_names
    return evidence.resolvable_names()


# Module-level constant: the keys the "primary" writer digest pulls out
# of step_summary. v1 (``_render_writer_evidence_digest``) feeds *only*
# these to the writer. v2 (``_render_writer_evidence_digest_v2``,
# Phase-1 widening behind ``PipelineConfig.writer_digest_widened``) uses
# this same tuple as the primary block plus a secondary block sourced
# from the full ``EvidenceStore.numeric_claims()`` registry.
#
# Exposed at module level so:
#   1. v2 can reuse it without re-defining the literal list, and
#   2. tests can assert primary vs secondary partitioning without
#      hand-maintaining a parallel tuple.
WRITER_DIGEST_PREFERRED_KEYS: tuple[str, ...] = (
    "sample_size",
    "n_total",
    "n_total_stays",
    "n_death",
    "n_complete",
    "n_complete_case",
    "complete_case_n",
    "outcome_rate",
    "overall_mortality_rate",
    "overall_ci_low",
    "overall_ci_high",
    "mortality_rate",
    "median_age",
    "estimate",
    "effect_estimate",
    "primary_or",
    "odds_ratio",
    "adjusted_or",
    "primary_hr",
    "hazard_ratio",
    "adjusted_hr",
    "primary_ate",
    "ate",
    "average_treatment_effect",
    "treatment_effect",
    "risk_difference",
    "mean_difference",
    "coef",
    "coefficient",
    "beta",
    "primary_beta",
    "ci_lower",
    "ci_upper",
    "ci_low",
    "ci_high",
    "primary_ci_low",
    "primary_ci_high",
    "primary_or_ci",
    "primary_hr_ci",
    "primary_effect_ci",
    "estimate_ci_low",
    "estimate_ci_high",
    "p_value",
    "median_los_icu",
    "mean_los_icu",
    "median_los_hosp",
    "mean_los_hosp",
    "median_los_hospital",
    "mean_los_hospital",
    "los_icu_median",
    "los_hosp_median",
    "icu_los_median",
    "hospital_los_median",
    "auroc",
    "statistic:auroc",
    "auc",
    "statistic:auc",
    "cv_auroc",
    "statistic:cv_auroc",
    "held_out_auroc",
    "statistic:held_out_auroc",
    "mean_auroc",
    "statistic:mean_auroc",
    "auroc_median",
    "statistic:auroc_ci_lower",
    "statistic:auroc_ci_upper",
    "brier_score",
    "statistic:brier_score",
    "held_out_brier",
    "statistic:held_out_brier",
    "brier_median",
    "calibration_slope",
    "statistic:calibration_slope",
    "calibration_slope_median",
    "calibration_intercept",
    "statistic:calibration_intercept",
    "calibration_intercept_median",
    "baseline_prevalence",
    "statistic:baseline_prevalence",
    "split_strategy",
    "statistic:split_strategy",
    "silhouette_score",
    "silhouette",
    "n_clusters",
    "cluster_count",
    "spearman_rho",
    "rho",
    "skipped",
    "error",
)

_PRIMARY_EFFECT_DIGEST_KEYS_WHEN_PANEL_PRESENT = {
    "estimate",
    "effect_estimate",
    "primary_or",
    "odds_ratio",
    "adjusted_or",
    "primary_hr",
    "hazard_ratio",
    "adjusted_hr",
    "primary_ate",
    "ate",
    "average_treatment_effect",
    "treatment_effect",
    "risk_difference",
    "mean_difference",
    "coef",
    "coefficient",
    "beta",
    "primary_beta",
    "ci_lower",
    "ci_upper",
    "ci_low",
    "ci_high",
    "primary_ci_low",
    "primary_ci_high",
    "primary_or_ci",
    "primary_hr_ci",
    "primary_effect_ci",
    "estimate_ci_low",
    "estimate_ci_high",
    "p_value",
}

_REPORTABLE_NUMERIC_PREFIXES = (
    "reportable_descriptive_results.",
    "reportable_secondary_results.",
    "reportable_survival_results.",
    "reportable_target_trial_results.",
)
_REPORTABLE_NUMERIC_CAP_PER_STEP = 50
_SECONDARY_NUMERIC_KEYS = frozenset({
    "cohort_male_fraction", "exposure_p_value", "primary_or_se", "prevalence_pct",
    "standard_error", "se",
})


def _writer_numeric_field_allowed(field: str) -> bool:
    """Evidence verification binds bytes; it does not confer egress permission."""
    from ..gates.publication_disclosure import is_subject_count_name

    if "most_common" in field or field == "__easyicu_numeric_claim_overflow__":
        return False
    if field.startswith(_REPORTABLE_NUMERIC_PREFIXES):
        return True
    key = re.sub(r"^metrics(?:\[\d+\])?\.", "", field.removeprefix("statistic:"))
    if "." in key or "[" in key:
        return False
    return (
        key in WRITER_DIGEST_PREFERRED_KEYS
        or key in _SECONDARY_NUMERIC_KEYS
        or any(
            key.removesuffix(suffix) in WRITER_DIGEST_PREFERRED_KEYS
            for suffix in ("_se", "_ci_low", "_ci_high", "_ci_lower", "_ci_upper")
            if key.endswith(suffix)
        )
        or is_subject_count_name(key)
        or key in project_outbound_step_summary({key: 0})
    )


def _preferred_writer_scalar(summary: Mapping[str, Any], key: str) -> Any:
    """Return one unambiguous scalar for the compact writer digest.

    A top-level p-value is already the step's declared primary value.  Generated
    summaries also commonly nest the only p-value beside its estimate and
    confidence interval; expose that value only when exactly one nested
    candidate exists.  Multiple nested hypothesis tests remain absent instead
    of assigning an arbitrary p-value to the primary result.
    """

    receipt = summary.get("scientific_runtime_receipt")
    if isinstance(receipt, Mapping) and str(receipt.get("schema_version", "")).startswith(
        "easyicu.landmark_spline_runtime_receipt/"
    ):
        # This native owner represents the primary association as a curve.
        # Nested scalars belong to named diagnostics/secondary populations;
        # even a unique nested CI must not become the primary curve's CI.
        value = summary.get(key)
        return value if value is not None and not isinstance(value, (dict, list, tuple)) else None
    if key == "p_value":
        value = summary.get(key)
        if value is not None and not isinstance(value, (dict, list)):
            return value
        nested = []
        for path, nested_value in _flatten_scalar_dict(dict(summary)).items():
            if not path.endswith(".p_value"):
                continue
            # A functional-form comparison tests non-linearity/model shape;
            # it is not the primary exposure-outcome association test. Keep
            # it under an explicit named field below instead of promoting the
            # only nested p-value to a generic primary p-value.
            if "functional_form_comparison" in path.split("."):
                continue
            nested.append(nested_value)
        return nested[0] if len(nested) == 1 else None
    return _first_present_scalar(summary, (key,))


def _functional_form_nonlinearity_p_value(summary: Mapping[str, Any]) -> Any:
    for path in (
        ("functional_form_comparison",),
        ("scientific_runtime_receipt", "functional_form_comparison"),
    ):
        current: Any = summary
        for key in path:
            current = current.get(key) if isinstance(current, Mapping) else None
        if not isinstance(current, Mapping):
            continue
        value = current.get("nonlinearity_p_value", current.get("p_value"))
        if value is not None and not isinstance(value, (dict, list)):
            return value
    return None


def _registered_population_flow(summary: Mapping[str, Any]) -> Dict[str, int] | None:
    receipt = summary.get("scientific_runtime_receipt")
    flow = receipt.get("population_flow") if isinstance(receipt, Mapping) else None
    if not isinstance(flow, Mapping):
        return None
    projected: Dict[str, int] = {}
    for key, value in flow.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = int(value)
        if number < 0 or float(value) != number:
            continue
        projected[str(key)] = number
    if "source_cohort" not in projected or not any(
        key in projected
        for key in (
            "valid_exposure_primary_population",
            "complete_case_model_population",
            "alive_and_under_observation_at_landmark",
        )
    ):
        return None
    return projected


def _has_envelope_writer_authority(
    record: Mapping[str, Any], *, evidence: EvidenceStore | None
) -> bool:
    """Return whether Writer received the host's verified scalar projection.

    ``authoritative_writer_records`` adds the envelope evidence id only after
    the sidecar and the legacy summary agree exactly. Canonical scalar
    reconstruction intentionally drops unregistered prose metadata, so
    downstream reporting must not require those dropped strings again.
    """

    return bool(
        evidence is not None
        and str(record.get("writer_result_envelope_evidence_id") or "").strip()
    )


def _descriptive_reporting_is_authorized(
    *,
    record: Mapping[str, Any],
    summary: Mapping[str, Any],
    payload: Any,
    evidence: EvidenceStore | None,
) -> bool:
    if not isinstance(payload, Mapping):
        return False
    overall = payload.get("overall_outcome")
    exposures = payload.get("exposures")
    if not isinstance(overall, Mapping) or not isinstance(exposures, list):
        return False
    raw_owner_authority = (
        payload.get("schema_version") == "easyicu.absolute_risk_reporting/1"
        and payload.get("execution_owner") == "absolute_risk_context_executor_v1"
    )
    envelope_owner_authority = (
        _has_envelope_writer_authority(record, evidence=evidence)
        and record.get("deterministic_standard_analysis") == "absolute_risk_context"
        and summary.get("analysis_family") == "absolute_risk_context"
    )
    return bool(raw_owner_authority or envelope_owner_authority)


#: The ordered-trend owner's current reporting envelope (owner constant:
#: ``contracts.ordered_stratified.SECONDARY_REPORTING_SCHEMA_VERSION``).
_ORDERED_TREND_REPORTING_V2 = "easyicu.ordered_stratified_reporting/2"


def _secondary_reporting_is_authorized(
    *,
    record: Mapping[str, Any],
    summary: Mapping[str, Any],
    payload: Any,
    ordered_contract: Any,
    evidence: EvidenceStore | None,
) -> bool:
    if not isinstance(payload, Mapping) or not isinstance(ordered_contract, Mapping):
        return False
    version = payload.get("schema_version")
    # /2 always carries the binary trend (crude and adjusted); its continuous
    # outcome is optional.  /1 was the continuous outcome alone.
    continuous_required = (
        version != _ORDERED_TREND_REPORTING_V2
        or payload.get("continuous_outcome") is not None
    )
    if version == _ORDERED_TREND_REPORTING_V2 and not (
        isinstance(payload.get("binary_level_summaries"), list)
        and isinstance(payload.get("binary_trend"), Mapping)
        and isinstance(payload.get("adjusted_trend"), Mapping)
    ):
        return False
    if continuous_required and not (
        isinstance(payload.get("continuous_level_summaries"), list)
        and isinstance(payload.get("continuous_trend"), Mapping)
    ):
        return False
    raw_owner_authority = (
        version
        in {"easyicu.ordered_stratified_reporting/1", _ORDERED_TREND_REPORTING_V2}
        and ordered_contract.get("execution_owner")
        == "ordered_stratified_executor_v1"
    )
    envelope_owner_authority = (
        _has_envelope_writer_authority(record, evidence=evidence)
        and record.get("deterministic_standard_analysis")
        == "ordered_stratified_analysis"
        and summary.get("analysis_family") == "association"
        and summary.get("analysis_role") == "secondary"
    )
    return bool(raw_owner_authority or envelope_owner_authority)


def _survival_reporting_is_authorized(
    *,
    record: Mapping[str, Any],
    summary: Mapping[str, Any],
    payload: Any,
    evidence: EvidenceStore | None,
) -> bool:
    """Authorize the deterministic non-PH survival projection for Writer.

    A continuous-exposure suite reports no top-level estimate, so its whole
    envelope is the result whatever its rules decided: the per-step hazard
    ratio when it is the result, the spline's percentile contrasts when the
    spline check rejected a linear term, and the interval estimates when the
    interval model had them.  An envelope with none of them carries no result.
    """

    if not isinstance(payload, Mapping):
        return False
    if payload.get("schema_version") == "easyicu.continuous_survival_reporting/2":
        time_varying = payload.get("time_varying_adjusted_association")
        intervals = (
            time_varying.get("intervals") if isinstance(time_varying, Mapping) else None
        )
        functional_form = payload.get("functional_form")
        contrasts = (
            functional_form.get("contrasts")
            if isinstance(functional_form, Mapping)
            else None
        )
        constant = payload.get(
            "constant_hazard_ratio_authorized"
        ) is True and isinstance(payload.get("adjusted_hazard_ratio_per_unit"), Mapping)
        if not (
            constant
            or (isinstance(contrasts, list) and contrasts)
            or (isinstance(intervals, list) and intervals)
        ):
            return False
        return bool(
            payload.get("execution_owner") == "landmark_continuous_survival_executor_v1"
            or (
                _has_envelope_writer_authority(record, evidence=evidence)
                and record.get("deterministic_standard_analysis")
                == "signed_landmark_continuous_survival_suite"
                and summary.get("analysis_family") == "survival"
                and summary.get("analysis_role") == "primary"
            )
        )
    rmst = payload.get("rmst")
    time_varying = payload.get("time_varying_adjusted_association")
    if not isinstance(rmst, Mapping) or not isinstance(time_varying, Mapping):
        return False
    intervals = time_varying.get("intervals")
    if not isinstance(intervals, list) or not intervals:
        return False
    if payload.get("constant_hazard_ratio_authorized") is not False:
        return False
    if not str(payload.get("proportional_hazards_status") or "").startswith(
        "violation_"
    ):
        return False
    raw_owner_authority = (
        payload.get("schema_version")
        in {"easyicu.survival_reporting/1", "easyicu.survival_reporting/2"}
        and payload.get("execution_owner") == "landmark_survival_executor_v1"
    )
    envelope_owner_authority = (
        _has_envelope_writer_authority(record, evidence=evidence)
        and record.get("deterministic_standard_analysis")
        == "signed_landmark_survival_suite"
        and summary.get("analysis_family") == "survival"
        and summary.get("analysis_role") == "primary"
    )
    return bool(raw_owner_authority or envelope_owner_authority)


def _target_trial_reporting_is_authorized(
    *,
    record: Mapping[str, Any],
    summary: Mapping[str, Any],
    payload: Any,
    evidence: EvidenceStore | None,
) -> bool:
    """Authorize the signed target trial's results for Writer.

    The emulation reports no top-level estimate: its strategy risks, their
    difference and ratio and the truncated-weight sensitivity are the result,
    and only its executor issues them.
    """

    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("risk_difference_percentage_points"), Mapping
    ):
        return False
    raw_owner_authority = (
        payload.get("schema_version") == TARGET_TRIAL_REPORTING_SCHEMA_VERSION
        and payload.get("execution_owner") == "target_trial_executor_v1"
    )
    envelope_owner_authority = (
        _has_envelope_writer_authority(record, evidence=evidence)
        and record.get("deterministic_standard_analysis")
        == "signed_target_trial_suite"
        and summary.get("analysis_family") == "causal_inference"
        and summary.get("analysis_role") == "primary"
    )
    return bool(raw_owner_authority or envelope_owner_authority)


def _executed_method_boundary_rows(
    records: Sequence[Mapping[str, Any]], *, evidence: EvidenceStore | None
) -> List[Dict[str, Any]]:
    """Render only methods backed by a verified current result envelope."""

    rows: List[Dict[str, Any]] = []
    for record in records:
        if (
            str(record.get("status") or "").strip().lower() != "ok"
            or not _has_envelope_writer_authority(record, evidence=evidence)
        ):
            continue
        summary = record.get("step_summary")
        if not isinstance(summary, Mapping):
            continue
        row: Dict[str, Any] = {"step_id": str(record.get("step_id") or "unknown_step")}
        for key in ("generation_mode", "deterministic_standard_analysis"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                row[key] = value
        for key in (
            "analysis_family",
            "analysis_role",
            "analysis_set",
            "method",
            "estimator_kind",
            "effect_scale",
        ):
            value = summary.get(key)
            if isinstance(value, (str, int, float, bool)) and str(value).strip():
                row[key] = value
        design = summary.get("executed_method_design")
        if isinstance(design, Mapping) and design:
            # The owner's own design receipt: its time grid, eligibility rule
            # or model, which a planning window does not describe.
            row["executed_method_design"] = {
                key: value for key, value in design.items() if key != "schema_version"
            }
        if (
            record.get("deterministic_standard_analysis") == "grouped_table_one"
            and summary.get("analysis_family") == "grouped_table_one"
        ):
            variables = summary.get("variables")
            if isinstance(variables, list) and all(isinstance(name, str) for name in variables):
                row["baseline_variables"] = list(variables)
            group_by = summary.get("group_by")
            if isinstance(group_by, str) and group_by:
                row["group_by"] = group_by
        contracts = summary.get("model_contracts")
        receipt = summary.get("scientific_runtime_receipt")
        if (
            record.get("deterministic_standard_analysis") == "signed_landmark_spline_association"
            and isinstance(receipt, Mapping)
        ):
            # Received only after the envelope consumer validates the complete
            # typed receipt. Keep the executed risk set and model semantics,
            # including the boundary on the non-equivalent sensitivity cohort.
            for key in (
                "landmark_hours", "population_rule", "adjustment_columns",
                "spline_knot_quantiles", "population_flow", "variance_estimator",
                "cluster_unit", "interpretation",
            ):
                if key in receipt:
                    row[key] = receipt[key]
            covariates = receipt["adjustment_columns"]
            row["adjustment_statement"] = (
                "Model adjusted for " + ", ".join(covariates) + "." if covariates
                else "Model fitted without adjustment covariates."
            )
            for block, keys in (
                ("functional_form_comparison", ("comparison", "method", "target_column", "information_criteria_basis")),
                ("adjusted_absolute_risk", ("method", "interval")),
                ("variable_opportunity_sensitivity", ("population_rule", "interpretation")),
            ):
                source = receipt.get(block)
                if isinstance(source, Mapping):
                    row[block] = {key: source[key] for key in keys if key in source}
        if isinstance(contracts, list):
            fit_methods = sorted(
                {
                    str(contract.get("fit_method") or "").strip()
                    for contract in contracts
                    if isinstance(contract, Mapping)
                    and str(contract.get("fit_method") or "").strip()
                }
            )
            if fit_methods:
                row["fit_methods"] = fit_methods
        rows.append(row)
    return rows


def _render_writer_evidence_digest(
    per_step_records: Sequence[Dict[str, Any]] | None = None,
    *,
    context: ResearchContext | None = None,
    run_dir: Path | None = None,
    include_robustness_panel: bool = True,
    evidence: EvidenceStore | None = None,
    population: AnalyzedPopulation | None = None,
) -> str:
    lines: List[str] = []
    if context is not None:
        lines.append("RUN_CONTEXT")
        lines.append(
            "  "
            + json.dumps(
                {
                    "research_question": context.research_question,
                    "cohort_name": context.cohort.cohort_name,
                    "database": context.cohort.database,
                    **(
                        {
                            "database_display_name": database_display_name(
                                context.cohort.database, include_demo_release=False
                            )
                        }
                        if database_display_name(
                            context.cohort.database, include_demo_release=False
                        )
                        else {}
                    ),
                    "source_export_n_stays": project_outbound_counts(context.cohort.n_stays, key="n"),
                    "source_export_n_patients": project_outbound_counts(context.cohort.n_patients, key="n"),
                    "source_population_role": "pre_analysis_source_export",
                    "target_outcome": context.target_outcome,
                    # The population the analysis selected; the question
                    # above names one and selects no one.
                    **(
                        {"population_selection": project_outbound_counts(population.record())}
                        if population is not None
                        else {}
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        )
    run_dir = Path(run_dir or ".")
    has_panel_primary = _robustness_panel_has_primary_effect(
        run_dir, evidence=evidence
    )
    records = [dict(record) for record in current_step_records(per_step_records or [])]
    for record in records:
        step_id = str(record.get("step_id") or "unknown_step")
        status = str(record.get("status") or "unknown")
        lines.append(f"- {step_id} [{status}]")
        summary = record.get("step_summary")
        if (
            status.strip().lower() != "ok"
            or not isinstance(summary, dict)
            or not summary
        ):
            lines.append("  {}")
            continue
        digest_row: Dict[str, Any] = {}
        observation_audits = summary.get("observation_semantics_audit")
        if (
            summary.get("interpretation_class") == "missingness_measurement_audit"
            and isinstance(observation_audits, Mapping)
            and any(
                isinstance(item, Mapping) and item.get("observation_semantics") == "conditional_event_time"
                for item in observation_audits.values()
            )
        ):
            digest_row["event_time_field_labels"] = {
                "event_status_known_n": "Event status known across audited stays",
                "timestamp_observed_n": "Timestamp observed among events",
                "n_complete": "Analytically complete where applicable, including non-events",
            }
        formal_rejection = summary.get("scientific_status") == "failed_closed"
        if formal_rejection:
            # The owner ran and its prespecified rule rejected the result.  Its
            # scalars (a criterion's minimum, a candidate count) are not
            # findings; the formal outcome is, and a host claim states it.
            for key in ("scientific_status", "reason_code", "reportable_result"):
                value = summary.get(key)
                if isinstance(value, str) and value.strip():
                    digest_row[key] = value
        reportable_survival = summary.get("reportable_survival_results")
        survival_projection_authorized = _survival_reporting_is_authorized(
            record=record,
            summary=summary,
            payload=reportable_survival,
            evidence=evidence,
        )
        for key in () if formal_rejection else WRITER_DIGEST_PREFERRED_KEYS:
            # With non-proportional hazards the owner's interval and RMST block
            # is the result; a generic effect key would pick up one of its
            # nested intervals (or a withheld constant estimate) as a headline.
            if (
                has_panel_primary or survival_projection_authorized
            ) and key in _PRIMARY_EFFECT_DIGEST_KEYS_WHEN_PANEL_PRESENT:
                continue
            scalar = _preferred_writer_scalar(summary, key)
            if scalar is not None:
                digest_row[key] = scalar
        functional_form_p = _functional_form_nonlinearity_p_value(summary)
        if functional_form_p is not None:
            digest_row["functional_form_nonlinearity_p_value"] = functional_form_p
        population_flow = _registered_population_flow(summary)
        if population_flow is not None:
            digest_row["registered_population_flow"] = population_flow
        if "primary_predictor" in summary:
            digest_row["primary_predictor"] = str(summary["primary_predictor"])
        elif "predictor" in summary:
            digest_row["primary_predictor"] = str(summary["predictor"])
        if "target_outcome" in summary:
            digest_row["target_outcome"] = str(summary["target_outcome"])
        elif "outcome" in summary:
            digest_row["target_outcome"] = str(summary["outcome"])
        if "primary_or_ci" in summary and isinstance(
            summary["primary_or_ci"], (list, tuple)
        ):
            ci_values = list(summary["primary_or_ci"])
            if len(ci_values) == 2:
                digest_row.setdefault("primary_ci_low", ci_values[0])
                digest_row.setdefault("primary_ci_high", ci_values[1])
        digest_row.update(_summarise_table_one_rows(summary.get("table_one_rows")))
        reportable_descriptive = summary.get("reportable_descriptive_results")
        if _descriptive_reporting_is_authorized(
            record=record,
            summary=summary,
            payload=reportable_descriptive,
            evidence=evidence,
        ):
            # This compact result is emitted by the deterministic owner from
            # the same validated table used by the figure. Keep counts, risks,
            # uncertainty and measurement-source groups together for Writer.
            digest_row["reportable_descriptive_results"] = dict(
                reportable_descriptive
            )
        reportable_secondary = summary.get("reportable_secondary_results")
        ordered_contract = summary.get("ordered_stratified_contract")
        if _secondary_reporting_is_authorized(
            record=record,
            summary=summary,
            payload=reportable_secondary,
            ordered_contract=ordered_contract,
            evidence=evidence,
        ):
            # This is a compact, host-issued view of a validated secondary
            # result table. Keep it intact in the primary digest so a nested
            # diagnostic cap cannot hide the planned continuous outcome.
            digest_row["reportable_secondary_results"] = dict(
                reportable_secondary
            )
        if survival_projection_authorized:
            # Non-proportional hazards make the constant Cox coefficient an
            # invalid headline. Keep the owner-issued absolute-time and
            # interval-specific alternatives together and ahead of the
            # diagnostic-leaf cap.
            digest_row["reportable_survival_results"] = dict(reportable_survival)
        reportable_target_trial = summary.get(TARGET_TRIAL_REPORTING_KEY)
        if _target_trial_reporting_is_authorized(
            record=record,
            summary=summary,
            payload=reportable_target_trial,
            evidence=evidence,
        ):
            digest_row[TARGET_TRIAL_REPORTING_KEY] = dict(reportable_target_trial)
        artifact_bindings = record.get("writer_artifact_bindings")
        primary_candidate = summary.get("primary_association_path")
        declared_primary_candidate = bool(primary_candidate)
        primary_binding: Mapping[str, Any] | None = None
        if artifact_bindings is not None:
            if not isinstance(artifact_bindings, Mapping):
                raise RuntimeError(f"writer artifact bindings for {step_id} are invalid")
            if primary_candidate:
                matching_products = [
                    str(product_id)
                    for product_id, binding in artifact_bindings.items()
                    if isinstance(binding, Mapping)
                    and str(binding.get("envelope_relative_path") or "")
                    == str(primary_candidate)
                ]
            else:
                matching_products = [
                    product_id
                    for product_id in (
                        "table:primary_association",
                        "table:adjusted_association_estimates",
                    )
                    if product_id in artifact_bindings
                ]
            if not matching_products:
                if declared_primary_candidate:
                    raise RuntimeError(
                        f"writer auxiliary path for {step_id} has no sealed product identity"
                    )
                primary_candidate = None
            elif len(matching_products) != 1:
                raise RuntimeError(
                    f"writer auxiliary path for {step_id} has no unique sealed product identity"
                )
            else:
                raw_binding = artifact_bindings.get(matching_products[0])
                if not isinstance(raw_binding, Mapping):
                    raise RuntimeError(
                        f"writer auxiliary product {matching_products[0]} is not immutable"
                    )
                primary_binding = raw_binding
                primary_candidate = str(
                    primary_binding.get("envelope_relative_path") or ""
                )
        primary_path = _resolve_writer_aux_path(
            run_dir=run_dir,
            step_id=step_id,
            candidate=primary_candidate,
            artifact_binding=primary_binding,
            evidence=evidence,
        )
        if not has_panel_primary:
            digest_row.update(
                _summarise_primary_association_table(
                    primary_path,
                    expected_sha256=(
                        str(primary_binding.get("sha256"))
                        if primary_binding is not None
                        else None
                    ),
                )
            )
        digest_row = project_outbound_counts(prepare_p_values_for_writer(digest_row))
        lines.append(
            "  "
            + json.dumps(digest_row, ensure_ascii=False, sort_keys=True, default=str)
        )
    method_rows = _executed_method_boundary_rows(records, evidence=evidence)
    lines.extend(
        [
            "## EXECUTED METHOD BOUNDARY",
            "Only the verified current-run methods listed below were executed. "
            "A planned or cited method absent from this block was not executed. "
            "Where a row carries executed_method_design, describe that step's "
            "time grid, eligibility rule and model from it; a run-context time "
            "window does not describe it. "
            "State each adjustment_statement in the report's methods as an adjusted or unadjusted fit. "
            "The host inserts the primary model's exact roster. Do not enumerate adjustment covariates or predictors.",
        ]
    )
    if method_rows:
        lines.extend(
            "- " + json.dumps(project_outbound_counts(row), ensure_ascii=False, sort_keys=True, default=str)
            for row in method_rows
        )
    else:
        lines.append("- none")
    primary = "\n".join(lines)
    primary = _append_blocked_outcome_gate_block(
        primary,
        run_dir=run_dir,
        records=records if evidence is not None else None,
    )
    if not include_robustness_panel:
        return primary
    return _append_robustness_panel_block(
        primary,
        run_dir=run_dir,
        evidence=evidence,
        records=records if evidence is not None else None,
    )


# ---------------------------------------------------------------------------
# v2 digest — primary + secondary blocks (Phase 1 widening)
# ---------------------------------------------------------------------------
#
# The v1 digest above feeds the writer ONLY the curated
# ``WRITER_DIGEST_PREFERRED_KEYS`` subset of every step_summary. The
# manuscript binder (``manuscript_post.bind_numeric_values``) is
# already wider than that — it accepts any value present in the full
# ``EvidenceStore.numeric_claims()`` registry via tolerance-based
# fuzzy matching. So in practice the writer is BIASED toward primary
# keys (because that's what it sees), not RESTRICTED to them.
#
# v2 closes the gap by appending a "secondary numbers" block. The
# secondary block enumerates every NumericClaim whose ``source_field``
# is not already covered by the primary block, grouped by step_id and
# capped to keep the writer prompt from bloating on heavy runs.
#
# v2 is opt-in via ``PipelineConfig.writer_digest_widened`` (default
# False). v1's behaviour is byte-for-byte preserved for callers that
# don't flip the flag. See the writer-digest widening design note in the
# project's internal design docs §2.


def _claim_step_field_covered_by_primary(
    *,
    step_id: str,
    source_field: str,
    primary_step_field_keys: set[tuple[str, str]],
) -> bool:
    """Return True if (step_id, source_field) is already cited in the v1 primary block.

    Matching rules:

    1. Exact match on (step_id, source_field).
    2. ``source_field`` is one of ``WRITER_DIGEST_PREFERRED_KEYS`` and the
       step emitted ANY primary-block row (handled by the caller via
       ``primary_step_field_keys`` set construction).
    3. ``statistic:<name>`` and ``<name>`` are treated as the same key
       (matches the v1 ``_first_present_scalar`` flatten behaviour
       tested in ``test_render_writer_evidence_digest_flattens_nested_statistics``).
    """
    if (step_id, source_field) in primary_step_field_keys:
        return True
    if source_field.startswith("statistic:"):
        if (step_id, source_field[len("statistic:") :]) in primary_step_field_keys:
            return True
    else:
        if (step_id, f"statistic:{source_field}") in primary_step_field_keys:
            return True
    return False


def _render_writer_evidence_digest_v2(
    per_step_records: Sequence[Dict[str, Any]] | None = None,
    *,
    context: ResearchContext | None = None,
    run_dir: Path | None = None,
    evidence: EvidenceStore | None = None,
    secondary_cap_per_step: int = 20,
    population: AnalyzedPopulation | None = None,
) -> str:
    """Phase-1 wider writer-evidence digest.

    Layout:

    ::

        RUN_CONTEXT
          {json}
        ## primary numbers (most likely to be cited)
        - <step_id> [<status>]
          {json of primary subset}
        ## secondary numbers (cite if relevant; binder will accept)
        - <step_id>
          source_field=<value> (canonical=<canonical>)
          ...

    The primary block is the byte-identical output of
    :func:`_render_writer_evidence_digest`. The secondary block reads
    ``evidence.numeric_claims()`` and shows fields not already in the
    primary block. ``secondary_cap_per_step`` caps how many secondary
    fields per step are emitted; the cap exists because
    ``register_step_summary_numerics`` can legitimately register up to
    ``PipelineConfig.max_numeric_claims_per_step`` (default 100) leaves
    per step.

    ``evidence`` is optional. When None, the secondary block falls
    back to enumerating fields directly from each record's
    ``step_summary`` — useful for callers that do not have a live
    ``EvidenceStore`` (tests, replay tooling). When ``evidence`` is
    supplied, the secondary block prefers it because the registry has
    the canonical literal+float pair plus an authoritative dedup.
    """
    primary = _render_writer_evidence_digest(
        per_step_records,
        context=context,
        run_dir=run_dir,
        include_robustness_panel=False,
        evidence=evidence,
        population=population,
    )
    all_records = list(per_step_records or [])
    records = [dict(record) for record in current_step_records(all_records)]
    if not records:
        return _append_robustness_panel_block(
            primary,
            run_dir=run_dir,
            evidence=evidence,
            records=records if evidence is not None else None,
        )
    primary_keys_lower = {k.lower() for k in WRITER_DIGEST_PREFERRED_KEYS}

    # Build the (step_id, source_field) coverage set that the primary
    # block emitted. We can't introspect the rendered string cheaply,
    # so we walk per_step_records the same way v1 walks them and
    # record every key v1 *would* include.
    primary_step_field_keys: set[tuple[str, str]] = set()
    for record in records:
        if str(record.get("status") or "").strip().lower() != "ok":
            continue
        step_id = str(record.get("step_id") or "unknown_step")
        summary = record.get("step_summary")
        if not isinstance(summary, dict):
            continue
        for key in WRITER_DIGEST_PREFERRED_KEYS:
            if _preferred_writer_scalar(summary, key) is not None:
                primary_step_field_keys.add((step_id, key))

    secondary_lines: List[str] = []
    derived_lines: List[str] = []
    scientific_claim_lines: List[str] = []
    numeric_citation_lines: List[str] = []
    if evidence is not None:
        scientific_claims = evidence.authoritative_scientific_claims(all_records)
        if scientific_claims:
            scientific_claim_lines.extend(
                [
                    "Writer instruction: qualitative result assertions must use "
                    "the exact placeholder as a complete sentence. Do not "
                    "paraphrase it or attach it to other prose. The host will "
                    "render and cite the claim.",
                    *(
                        f"- {claim.placeholder} -> {claim.render_text()}"
                        for claim in scientific_claims
                    ),
                ]
            )
        # Group claims by step_id, sorted for determinism.
        claims_by_step: Dict[str, List[Any]] = {}
        for claim in evidence.authoritative_numeric_claims(all_records):
            if not _writer_numeric_field_allowed(claim.source_field):
                continue
            claims_by_step.setdefault(claim.step_id, []).append(claim)
        withheld_fields = complementary_suppressed_fields(
            claim for step_claims in claims_by_step.values() for claim in step_claims
        )

        def _project_claim(claim: Any) -> Any:
            if (claim.step_id, claim.evidence_id, claim.source_field) in withheld_fields:
                return SUPPRESSED_COUNT
            return project_outbound_counts(claim.value, key=claim.source_field)

        if claims_by_step:
            numeric_citation_lines.extend(
                [
                    "Writer instruction: every numeric value must cite the exact "
                    "evidence ID assigned to its step below. Do not substitute a "
                    "different step alias or a semantically similar artifact."
                ]
            )
            for step_id in sorted(claims_by_step):
                evidence_ids = list(
                    dict.fromkeys(claim.evidence_id for claim in claims_by_step[step_id])
                )
                numeric_citation_lines.append(
                    f"- {step_id}: "
                    + ", ".join(f"{{evidence:{item}}}" for item in evidence_ids)
                )
        for step_id in sorted(claims_by_step.keys()):
            step_claims = claims_by_step[step_id]
            # Preserve registration order (which matches step_summary
            # leaf walk order) while partitioning the uncovered claims
            # into formula-derived and ordinary secondary values.
            uncovered = [
                c
                for c in step_claims
                if not _claim_step_field_covered_by_primary(
                    step_id=step_id,
                    source_field=c.source_field,
                    primary_step_field_keys=primary_step_field_keys,
                )
                and c.source_field.lower() not in primary_keys_lower
                and not _is_hidden_robustness_row_claim(step_id, c.source_field)
            ]
            derived_claims = [c for c in uncovered if getattr(c, "is_derived", False)]
            secondary_claims = [
                c for c in uncovered if not getattr(c, "is_derived", False)
            ]
            if derived_claims:
                derived_total = len(derived_claims)
                derived_truncated = False
                cap = max(0, int(secondary_cap_per_step))
                if cap and derived_total > cap:
                    derived_claims = derived_claims[:cap]
                    derived_truncated = True
                derived_lines.append(f"- {step_id}")
                for c in derived_claims:
                    sources = ", ".join(
                        f"{src_step}.{src_field}"
                        for src_step, src_field in getattr(c, "derived_from", [])
                    )
                    projected = _project_claim(c)
                    derived_lines.append(f"  {c.source_field}={projected}")
                    if projected == SUPPRESSED_COUNT:
                        continue
                    derived_lines.append(f"    cite={{evidence:{c.evidence_id}}}")
                    derived_lines.append(f"    formula={c.formula}")
                    if sources:
                        derived_lines.append(f"    sources={sources}")
                    if getattr(c, "explanation", None):
                        derived_lines.append(f"    explanation={c.explanation}")
                if derived_truncated:
                    derived_lines.append(
                        f"  ... ({derived_total - cap} more derived leaves omitted)"
                    )
            if not secondary_claims:
                continue
            truncated = False
            cap = max(0, int(secondary_cap_per_step))
            secondary_total = len(secondary_claims)
            # Typed reportable payloads are deliberately compact Writer
            # contracts, unlike arbitrary diagnostic leaves. Give those
            # values priority and a bounded 50-leaf reservation so a default
            # cap cannot expose only the first group while silently hiding an
            # overall result or a later source state.
            reportable_claims = [
                claim
                for claim in secondary_claims
                if claim.source_field.startswith(_REPORTABLE_NUMERIC_PREFIXES)
            ][:_REPORTABLE_NUMERIC_CAP_PER_STEP]
            ordinary_claims = [
                claim
                for claim in secondary_claims
                if not claim.source_field.startswith(_REPORTABLE_NUMERIC_PREFIXES)
            ]
            effective_cap = (
                max(cap, len(reportable_claims)) if cap else secondary_total
            )
            selected_claims = reportable_claims + ordinary_claims[
                : max(0, effective_cap - len(reportable_claims))
            ]
            if len(selected_claims) < secondary_total:
                truncated = True
            secondary_claims = selected_claims
            secondary_lines.append(f"- {step_id}")
            for c in secondary_claims:
                secondary_lines.append(
                    f"  {c.source_field}="
                    + render_claim_value_for_writer(
                        source_field=c.source_field,
                        value=_project_claim(c),
                        canonical=(None if _project_claim(c) == SUPPRESSED_COUNT else c.canonical),
                    )
                    + f"; cite={{evidence:{c.evidence_id}}}"
                )
            if truncated:
                secondary_lines.append(
                    f"  ... ({secondary_total - len(secondary_claims)} more leaves omitted; raise writer_digest_secondary_cap_per_step to see)"
                )
    else:
        # Fallback path: walk step_summary directly. Cheaper than the
        # registry path but lacks canonical floats.
        for record in records:
            if str(record.get("status") or "").strip().lower() != "ok":
                continue
            step_id = str(record.get("step_id") or "unknown_step")
            summary = record.get("step_summary")
            if not isinstance(summary, dict) or not summary:
                continue
            uncovered_pairs: List[tuple[str, Any]] = []
            allowed_summary = {
                **project_outbound_step_summary(summary),
                **{key: value for key, value in summary.items() if key in (*WRITER_DIGEST_PREFERRED_KEYS, *_SECONDARY_NUMERIC_KEYS)},
            }
            for key, value in allowed_summary.items():
                if not isinstance(value, (int, float, str)) and not (
                    isinstance(value, list)
                    and value
                    and isinstance(value[0], (int, float))
                ):
                    continue
                if (step_id, key) in primary_step_field_keys:
                    continue
                if key.lower() in primary_keys_lower:
                    continue
                uncovered_pairs.append((key, value))
            if not uncovered_pairs:
                continue
            truncated = False
            cap = max(0, int(secondary_cap_per_step))
            uncovered_pairs_total = len(uncovered_pairs)
            if cap and uncovered_pairs_total > cap:
                uncovered_pairs = uncovered_pairs[:cap]
                truncated = True
            secondary_lines.append(f"- {step_id}")
            for key, value in uncovered_pairs:
                secondary_lines.append(
                    f"  {key}="
                    + render_claim_value_for_writer(
                        source_field=key,
                        value=project_outbound_counts(value, key=key),
                    )
                )
            if truncated:
                secondary_lines.append(
                    f"  ... ({uncovered_pairs_total - cap} more leaves omitted; pass evidence= or raise the per-step cap to see)"
                )

    extra_blocks: List[str] = []
    if numeric_citation_lines:
        extra_blocks.extend(
            [
                "",
                "## numeric citation authority",
                *numeric_citation_lines,
            ]
        )
    robustness_lines = _render_robustness_panel_block(
        run_dir=run_dir,
        evidence=evidence,
        records=records if evidence is not None else None,
    )
    if robustness_lines:
        extra_blocks.extend(["", "## robustness panel", *robustness_lines])
    if derived_lines:
        extra_blocks.extend(
            [
                "",
                "## derived numbers (computed from registered claims; cite with explanation)",
                *derived_lines,
            ]
        )
    if scientific_claim_lines:
        extra_blocks.extend(
            [
                "",
                "## host-authorized scientific claims",
                *scientific_claim_lines,
            ]
        )
    if secondary_lines:
        extra_blocks.extend(
            [
                "",
                "## secondary numbers (cite if relevant; binder will accept any registered claim)",
                *secondary_lines,
            ]
        )

    if not extra_blocks:
        # No additional bindable numbers found beyond the primary
        # block; emit only the primary block (no empty header) so the
        # writer doesn't see an "empty secondary block" prompt artifact.
        return primary

    return "\n".join([primary, *extra_blocks])


def _append_robustness_panel_block(
    text: str,
    *,
    run_dir: Path | None,
    evidence: EvidenceStore | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    robustness_lines = _render_robustness_panel_block(
        run_dir=run_dir, evidence=evidence, records=records
    )
    if not robustness_lines:
        return text
    return "\n".join([text, "", "## robustness panel", *robustness_lines])


def _append_blocked_outcome_gate_block(
    text: str,
    *,
    run_dir: Path | None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    guard_lines = _render_blocked_outcome_gate_block(
        run_dir=run_dir, records=records
    )
    if not guard_lines:
        return text
    return "\n".join([text, "", "## blocked outcome gate", *guard_lines])


def _render_blocked_outcome_gate_block(
    *,
    run_dir: Path | None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> List[str]:
    if run_dir is None:
        return []
    root = Path(run_dir)
    blocked_steps = _blocked_outcome_step_ids(root, records)
    if not blocked_steps:
        return []
    lines = [
        "BLOCKED OUTCOME GATE: one or more executed steps explicitly blocked "
        "outcome linkage/tabulation.",
        "Writer instruction: do not report outcome associations, effects, "
        "contrasts, near-null interpretations, or point-estimate ranges from "
        "these blocked steps. It is acceptable to state that the outcome "
        "analysis was blocked and why.",
        "Any robustness or publication-figure effect estimates derived from "
        "the blocked outcome linkage are not manuscript-facing.",
        "blocked_steps=" + ",".join(blocked_steps),
    ]
    for step_id in blocked_steps:
        note = _blocked_outcome_step_note(root, step_id, records=records)
        if note:
            lines.append(f"{step_id}: {note}")
    return lines


def _blocked_outcome_step_note(
    root: Path,
    step_id: str,
    *,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    if records is not None:
        for record in reversed(records):
            if str(record.get("step_id") or "") != step_id:
                continue
            summary = record.get("step_summary")
            if not isinstance(summary, Mapping):
                return ""
            decision = str(summary.get("blocking_decision") or "").strip()
            rerun = str(summary.get("future_rerun_condition") or "").strip()
            notes = [decision] if decision else []
            if rerun:
                notes.append("Rerun condition: " + rerun)
            if notes:
                return " ".join(notes)[:500]
            policies = summary.get("named_blocking_policy")
            if isinstance(policies, list) and policies:
                return "Blocking policies: " + ", ".join(
                    str(policy) for policy in policies[:6]
                )
            return ""
        return ""
    step_out = root / "steps" / step_id / "outputs"
    notes: List[str] = []
    for path in sorted(step_out.glob("*gate*.csv")):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        for _, row in frame.iterrows():
            status = str(row.get("status", "")).lower()
            if status != "blocked":
                continue
            decision = str(row.get("blocking_decision", "")).strip()
            rerun = str(row.get("future_rerun_condition", "")).strip()
            if decision:
                notes.append(decision)
            if rerun:
                notes.append("Rerun condition: " + rerun)
            if notes:
                return " ".join(notes)[:500]
    summary_path = step_out / "step_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
        policies = summary.get("named_blocking_policy")
        if isinstance(policies, list) and policies:
            return "Blocking policies: " + ", ".join(str(p) for p in policies[:6])
    return ""


def _is_hidden_robustness_row_claim(step_id: str, source_field: str) -> bool:
    """Hide row-level robustness claims from the writer digest.

    The numeric binder can still trace these registered values, but the writer
    should only see the fixed robustness summary block to avoid variant
    cherry-picking.
    """

    return step_id == "robustness_panel" and source_field.startswith("row_")


def _load_writer_robustness_panel(
    *,
    run_dir: Path | None,
    evidence: EvidenceStore | None,
) -> RobustnessPanel | None:
    if run_dir is None:
        return None
    if evidence is None:
        return load_robustness_panel(Path(run_dir) / "robustness_panel.json")
    if evidence.get("robustness_panel") is None:
        return None
    payload = _verified_evidence_json(
        evidence,
        "robustness_panel",
        expected_kind="statistic",
        expected_producer="pipeline",
    )
    try:
        return RobustnessPanel.from_dict(payload)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("registered robustness panel is invalid") from exc


def _primary_effect_interpretation_lines(
    *,
    run_dir: Path,
    evidence_id: Any,
    evidence: EvidenceStore | None = None,
) -> List[str]:
    """Say what the panel's primary number IS, not just how large it is.

    THE DIGEST IS A NUMBERS-ONLY CHANNEL, AND A NUMBER'S MEANING IS NOT A
    NUMBER.  ``WRITER_DIGEST_PREFERRED_KEYS`` is 89 entries and every one names
    a quantity; the secondary block reads ``numeric_claims()``, which by
    construction holds only numbers.  So an effect SCALE, the CONTRAST it
    refers to, and the ADJUSTMENT SET have no path to the Writer at all -- and
    the Writer is forbidden from stating facts absent from its digest.

    MEASURED over every writer digest on disk, 2026-08-03: 17 of 17 carry no
    effect scale, while 15 of those 17 runs have it in their own step summary.
    The visible cost is one sentence per manuscript::

        the primary stage-based estimate was 6.47782, with a 95% confidence
        interval from 6.02368 to 6.96620

    6.48 of what?  Per stage?  Stage 3 versus stage 0?  The evidence answers
    all of it -- ``effect_scale=odds_ratio``,
    ``exposure_expression=aki_stage_max__is_3``, ``covariates=[age, sex]`` --
    and none of it reached the sentence.  A clinician cannot read that result
    and a journal cannot publish it.

    The chain already exists and is never walked: the panel's primary row
    carries the ``evidence_id`` of the step that produced the estimate, and
    that step's summary carries the interpretation.  MEASURED over 89 recorded
    panels: 73 resolve end to end, 0 fail on a missing file, 0 fail on a
    missing scale; the other 16 have no ``evidence_id`` on the primary row and
    are told so rather than guessed at.

    Deliberately NOT changed here: the printed precision.  ``_fmt_panel_number``
    emits ``%.6g`` and the numeric binder matches the Writer's literal back to
    the claim ledger, so rounding for prose is a separate change that has to be
    made at the binder too.
    """

    if not evidence_id:
        return [
            "primary interpretation: UNAVAILABLE -- the panel's primary row "
            "names no source evidence, so the host cannot state the effect "
            "scale. Do not describe the estimate's units or contrast."
        ]
    if evidence is not None:
        summary = _verified_evidence_json(
            evidence,
            str(evidence_id),
            exact_evidence_id=True,
            expected_kind="statistic",
        )
    else:
        summary_path = run_dir / "evidence" / f"{evidence_id}__step_summary.json"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = None
    if not isinstance(summary, dict):
        return [
            "primary interpretation: UNAVAILABLE -- the source evidence for "
            f"the primary row ({evidence_id}) could not be read. Do not "
            "describe the estimate's units or contrast."
        ]

    ph_status = str(summary.get("proportional_hazards_status") or "").strip()
    if ph_status.startswith("violation_"):
        return [
            "primary interpretation: HEADLINE EFFECT UNAUTHORIZED -- the signed "
            "proportional-hazards policy rejected a constant Cox effect. Do not "
            "report the Cox point estimate or confidence interval in the Abstract, "
            "Primary association, Discussion, Conclusion, title, or figure headline. "
            "State that the PH assumption was rejected and that the Cox coefficient "
            "is retained only as a diagnostic artifact; use an authorized non-PH or "
            "absolute-time estimand if one exists."
        ]

    scale = summary.get("effect_scale") or summary.get("primary_estimate_label")
    if not scale:
        return [
            "primary interpretation: UNAVAILABLE -- the producing step "
            "declared no effect scale. Report the estimate without naming its "
            "units or contrast."
        ]

    contracts = summary.get("model_contracts")
    contract = (
        contracts[0]
        if isinstance(contracts, list) and contracts and isinstance(contracts[0], dict)
        else {}
    )
    facts: List[str] = [f"effect_scale={scale}"]
    contrast = contract.get("exposure_expression") or summary.get("exposure")
    if contrast:
        facts.append(f"exposure_contrast={contrast}")
    outcome = contract.get("outcome") or summary.get("outcome")
    if outcome:
        facts.append(f"outcome={outcome}")
    covariates = summary.get("covariates") or summary.get("adjustment_covariates")
    if isinstance(covariates, list) and covariates:
        facts.append("adjusted_for=" + ",".join(str(value) for value in covariates))
    elif covariates is not None:
        facts.append("adjusted_for=none_declared")
    method = contract.get("method_family") or summary.get("estimator_kind")
    if method:
        facts.append(f"estimator={method}")
    producing_step = contract.get("model_id") or summary.get("requirement_id")
    if producing_step:
        facts.append(f"model_id={producing_step}")

    return [
        "primary interpretation: " + ", ".join(facts),
        "State the scale and the contrast in the sentence that reports this "
        "estimate. Do not restate it as a bare number.",
    ]


def _render_robustness_panel_block(
    *,
    run_dir: Path | None,
    evidence: EvidenceStore | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> List[str]:
    if run_dir is None:
        return []
    if _blocked_outcome_step_ids(
        Path(run_dir), records if evidence is not None else None
    ):
        return []
    executed = _render_executed_robustness_authority(records)
    if executed:
        return executed
    panel = _load_writer_robustness_panel(run_dir=run_dir, evidence=evidence)
    if panel is None:
        return []
    primary = next(
        (row for row in panel.rows if row.spec_id == panel.primary_spec_id),
        None,
    )
    lines: List[str] = []
    if primary is not None and _robustness_panel_has_primary_effect(
        run_dir, evidence=evidence,
    ):
        lines.append(
            "CANONICAL PRIMARY EFFECT SOURCE: use this robustness-panel "
            "primary row for the manuscript-facing primary effect. Do not "
            "mix it with generated per-step model estimates."
        )
        lines.append(
            "primary: "
            f"spec_id={primary.spec_id}, "
            f"point={_fmt_panel_number(primary.point_estimate)}, "
            f"CI=[{_fmt_panel_number(primary.ci_low)}, "
            f"{_fmt_panel_number(primary.ci_high)}], "
            f"n={project_outbound_counts(primary.n, key='n')}, "
            f"cite={{evidence:{primary.evidence_id}}}"
        )
        lines.extend(
            _primary_effect_interpretation_lines(
                run_dir=Path(run_dir),
                evidence_id=getattr(primary, "evidence_id", None),
                evidence=evidence,
            )
        )
    elif primary is not None and (
        primary.n > 0 or primary.evidence_id
        or any(value is not None for value in (
            primary.point_estimate, primary.ci_low, primary.ci_high, primary.se,
        ))
    ):
        lines.append(
            "primary record has no reportable effect: "
            f"n={project_outbound_counts(primary.n, key='n')}, converged={primary.converged}, notes={primary.notes}. "
            "Retain this recorded failure or limitation; do not invent an estimate."
        )
    else:
        lines.append(
            "No primary effect result is available in this panel. An empty "
            "placeholder is not evidence that a primary model was executed "
            "or failed to converge."
        )
    not_estimable = not_estimable_locked_specs(panel)
    # A variant its data could not answer has no fit that could converge, so
    # the convergence wording below never covers it.
    not_estimable_ids = {spec_id for spec_id, _reason in not_estimable}
    independent = independent_panel_rows(panel)
    variant_rows = [row for row in independent if row.spec_id not in not_estimable_ids]
    n_estimated = sum(row_was_estimated(row) for row in variant_rows)
    lines.append(
        f"registered grid: n_independent={len(independent)} independent sensitivity variant rows, "
        "including any without an estimate. Use this total when describing the grid."
    )
    if n_estimated:
        lines.append(
            "variants: "
            f"n_variants={n_estimated}, "
            + (
                "confidence-interval envelope across comparable results "
                f"[{_fmt_panel_number(panel.range_low)}, {_fmt_panel_number(panel.range_high)}]"
                if panel.range_low is not None and panel.range_high is not None
                else "no common effect range is authorized; retain each result and its contrast separately"
            )
        )
    elif variant_rows:
        lines.append(
            "variants: "
            "n_variants=0, "
            "no robustness variants converged "
            "(see robustness_panel.json for MVP boundary reasons)"
        )
    elif not_estimable:
        lines.append(
            "variants: n_variants=0, no variant was estimated; do not claim an "
            "executed robustness range."
        )
    else:
        lines.append(
            "variants: n_variants=0, no independent sensitivity variant result rows were "
            "recorded. This is not evidence of nonconvergence; do not claim "
            "an executed robustness analysis or a robustness range."
        )
    unexecuted = unexecuted_locked_spec_ids(panel)
    if unexecuted:
        lines.append(
            "pre-specified but not estimated: "
            + ", ".join(unexecuted)
            + ". Report each as a pre-specified sensitivity analysis the run did "
            "not carry out, for the reason its row's notes record; none of them "
            "is among the n_variants analyses with estimates."
        )
    if not_estimable:
        lines.append(
            "pre-specified, run, and not estimable on this data: "
            + "; ".join(
                f"{spec_id} ({ROBUSTNESS_NOT_ESTIMABLE_REASONS[reason]})"
                for spec_id, reason in not_estimable
            )
            + ". Report each as a pre-specified sensitivity analysis the data "
            "could not answer, for that reason; it has no estimate and is not "
            "among the n_variants analyses."
        )
    for row in panel.rows:
        if row.spec_id == panel.primary_spec_id or row.axis == "primary":
            continue
        lines.append(
            f"{'variant' if row.independent_variant else 'documentation only (not an independent refit)'}: "
            f"spec_id={row.spec_id}, axis={row.axis}, n={project_outbound_counts(row.n, key='n')}, converged={row.converged}, "
            f"point={_fmt_panel_number(row.point_estimate)}, "
            f"CI=[{_fmt_panel_number(row.ci_low)}, {_fmt_panel_number(row.ci_high)}], "
            f"contrast={row.contrast_id or 'not declared'}, unit={row.effect_unit or 'not declared'}, "
            f"notes={row.notes}, cite={{evidence:{row.evidence_id}}}"
        )
    lines.extend(consistency_writer_lines(robustness_consistency(panel)))
    return lines


def _registered_robustness_rows(summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = summary.get("robustness_rows")
    if not isinstance(rows, list) or not all(
        isinstance(row, Mapping)
        and isinstance(row.get("axis"), str)
        and row.get("axis").strip()
        and (row.get("independent_variant") is None or isinstance(row["independent_variant"], bool))
        for row in rows
    ):
        return []
    return rows


def _executed_robustness_record(
    records: Sequence[Mapping[str, Any]] | None,
) -> Mapping[str, Any] | None:
    candidates = []
    for record in current_step_records(records or ()):
        if str(record.get("status") or "").strip().lower() != "ok":
            continue
        summary = record.get("step_summary")
        if not isinstance(summary, Mapping):
            continue
        if (
            summary.get("analysis_family") == "robustness_sensitivity"
            and _registered_robustness_rows(summary)
            and record.get("step_summary_evidence_id")
        ):
            candidates.append(record)
    return candidates[0] if len(candidates) == 1 else None


def _render_executed_robustness_authority(
    records: Sequence[Mapping[str, Any]] | None,
) -> List[str]:
    """Prefer one executed typed robustness result over a stale panel."""

    record = _executed_robustness_record(records)
    if record is None:
        return []
    summary = record["step_summary"]
    summary_evidence = record["step_summary_evidence_id"]
    independent = independent_registered_rows(summary["robustness_rows"])
    n_converged = sum(row.get("converged") is True for row in independent)
    lines = [
        "EXECUTED ROBUSTNESS AUTHORITY: this typed executed result supersedes "
        "any empty or stale pipeline robustness panel for manuscript claims.",
        "primary display anchor: "
        f"label={summary.get('primary_effect_label')}, "
        f"scale={summary.get('primary_effect_scale')}, "
        f"point={_fmt_panel_number(summary.get('primary_estimate'))}, "
        f"CI=[{_fmt_panel_number(summary.get('primary_ci_low'))}, "
        f"{_fmt_panel_number(summary.get('primary_ci_high'))}], "
        f"cite={{evidence:{summary_evidence}}}",
        "executed variants: "
        f"n_converged={n_converged}, "
        f"n_independent={len(independent)}, "
        f"cite={{evidence:{summary_evidence}}}",
        "Use n_independent for the total registered sensitivity variants, "
        "including variants without an estimate. Use n_converged only for fit status.",
    ]
    if summary.get("primary_effect_is_nonlinear_curve_summary") is False:
        lines.append(
            "interpretation boundary: the scalar is a display anchor, not a "
            "summary of the entire nonlinear curve."
        )
    for limitation in summary.get("limitations") or ():
        if str(limitation or "").strip():
            lines.append(f"limitation: {str(limitation).strip()}")
    return lines


@dataclass(frozen=True)
class _RegisteredSensitivityCount:
    count: int
    step_id: str
    evidence_id: str


def _registered_sensitivity_count(
    evidence: EvidenceStore,
    records: Sequence[Mapping[str, Any]],
) -> _RegisteredSensitivityCount | None:
    if _blocked_outcome_step_ids(evidence.root, records):
        return None
    if executed := _executed_robustness_record(records):
        step_id, source = executed["step_id"], executed["step_summary_evidence_id"]
        if source not in (executed.get("evidence_ids") or ()):
            return None
        record = evidence.get(source)
        if record is None or record.produced_by_step != step_id:
            return None
        try:
            summary = _verified_evidence_json(evidence, source, exact_evidence_id=True)
        except RuntimeError:
            return None
        if not (rows := _registered_robustness_rows(summary)):
            return None
        return _RegisteredSensitivityCount(len(independent_registered_rows(rows)), step_id, source)
    record = evidence.get("robustness_panel")
    if record is None:
        return None
    try:
        panel = _load_writer_robustness_panel(run_dir=evidence.root, evidence=evidence)
    except RuntimeError:
        return None
    if panel is None or not any(row.evidence_id or row.point_estimate is not None for row in panel.rows):
        return None
    return _RegisteredSensitivityCount(
        len(independent_panel_rows(panel)), "robustness_panel", record.evidence_id,
    )


_SENSITIVITY_COUNT_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20), strict=True,
))
_SENSITIVITY_COUNT_WORDS.update(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True,
))
_SMALL_COUNT_WORDS = "|".join(word for word, value in _SENSITIVITY_COUNT_WORDS.items() if value < 20)
_TENS_COUNT_WORDS = "|".join(word for word, value in _SENSITIVITY_COUNT_WORDS.items() if value >= 20)
_UNIT_COUNT_WORDS = "|".join(word for word, value in _SENSITIVITY_COUNT_WORDS.items() if 0 < value < 10)
_COUNT_PATTERN = (
    rf"\d+(?:,\d{{3}})*|{_SMALL_COUNT_WORDS}|"
    rf"(?:{_TENS_COUNT_WORDS})(?:[- ](?:{_UNIT_COUNT_WORDS}))?"
)
_SENSITIVITY_COUNT = re.compile(
    r"(?<![\w.,+-])(?<!figure )(?<!table )"
    rf"(?P<count>{_COUNT_PATTERN})"
    r"\s+(?:(?:independent|pre[- ]?specified|registered|planned|specified)\s+)*"
    r"(?:sensitivity|robustness)\s+(?:analys(?:is|es)|variants?|specifications?)\b",
    re.IGNORECASE,
)
_DESIGN_VERB = r"pre[- ]?specified|performed|conducted|planned|registered"
_TOTAL_BEFORE = re.compile(
    r"\b(?:a total of|in total|all|"
    rf"(?:we|(?:the )?investigators)\s+(?:{_DESIGN_VERB})|"
    r"(?:grid|panel|analysis plan)\s+(?:included|comprised|contained|consisted of))\s*$",
    re.IGNORECASE,
)
_TOTAL_AFTER = re.compile(
    rf"\s*(?:,\s*)?in total\b|\s+(?:was|were)\s+(?:{_DESIGN_VERB})\b"
    r"(?!\s+(?:for|on|within|among|only)\b)",
    re.IGNORECASE,
)
_SUBSET_QUALIFIER = re.compile(r"\s+(?:excluding|restricted to|that|which)\b", re.IGNORECASE)
_OF_PREFIX = re.compile(r"\bof\s*$", re.IGNORECASE)
_PARTITIVE_SUBSET = re.compile(rf"\s*,\s*(?:only\s+)?(?P<count>{_COUNT_PATTERN})(?=\s+[a-z])", re.IGNORECASE)


@dataclass(frozen=True)
class _SensitivityCount:
    value: int
    start: int
    end: int
    is_grid_total: bool


def _sensitivity_count_value(raw: str) -> int:
    raw = raw.casefold().replace(",", "")
    if raw.isdecimal():
        return int(raw)
    return sum(_SENSITIVITY_COUNT_WORDS[word] for word in raw.replace("-", " ").split())


def sensitivity_sentence_counts(
    sentence: str, *, registered_totals: Sequence[float] = (),
) -> tuple[_SensitivityCount, ...]:
    """Classify counts within a sentence, keeping the scope of a partitive clause."""
    matches = list(_SENSITIVITY_COUNT.finditer(sentence))
    if not matches:
        return ()
    counts = []
    partitive = False
    for index, match in enumerate(matches):
        start, end = match.span()
        value = _sensitivity_count_value(match["count"])
        before, after = sentence[:start], sentence[end:]
        if not partitive and _OF_PREFIX.search(before) and (subset := _PARTITIVE_SUBSET.match(after)):
            subset_value = _sensitivity_count_value(subset["count"])
            # Rebinding the canonical phrase must still detect an oversized subset.
            canonical = SENSITIVITY_COUNT_PHRASE.match(match[0])
            if subset_value < value or (canonical and value in registered_totals):
                partitive = True
                counts.append(_SensitivityCount(value, start, end, True))
                subset_start = end + subset.start("count")
                if index + 1 == len(matches) or matches[index + 1].start() != subset_start:
                    counts.append(_SensitivityCount(subset_value, subset_start, end + subset.end("count"), False))
                continue
        is_grid_total = not partitive and not _SUBSET_QUALIFIER.match(after) and (
            _TOTAL_BEFORE.search(before) is not None or _TOTAL_AFTER.match(after) is not None
        )
        counts.append(_SensitivityCount(value, start, end, is_grid_total))
    return tuple(counts)


def repair_writer_sensitivity_counts(
    scaffold: str, *, evidence: EvidenceStore, records: Sequence[Mapping[str, Any]],
    findings: list[ValidationFinding], language: str = "en",
) -> str:
    """Reconcile grid totals and flag impossible subset counts before binding."""
    from .manuscript_audit_repair import sentence_spans

    if normalize_paper_language(language) != "en" or not _SENSITIVITY_COUNT.search(scaffold):
        return scaffold
    owners = [
        span for span in sentence_spans(scaffold)
        if span.section in {"abstract", "methods", "results"}
        and _SENSITIVITY_COUNT.search(scaffold, span.start, span.end)
    ]
    authority = _registered_sensitivity_count(evidence, records) if owners else None
    if authority is None:
        return scaffold

    expected = authority.count
    token = f"{{evidence:{authority.evidence_id}}}"
    noun = "variant" if expected == 1 else "variants"
    phrase = f"{expected or 'no'} independent sensitivity {noun}"

    has_grid_total = False
    for span in reversed(owners):
        original = sentence = scaffold[span.start:span.end]
        counts = sensitivity_sentence_counts(sentence, registered_totals=(expected,))
        for count in counts:
            detail = {"metric": SENSITIVITY_COUNT_FIELD, "claimed": count.value, "registered": expected}
            if count.is_grid_total and count.value != expected:
                findings.append(ValidationFinding(
                    validator="manuscript_numeric_auditor", severity="warning",
                    message="Replaced the Writer's sensitivity count with the total from the registered grid.",
                    evidence_ids=[authority.evidence_id], detail=detail,
                ))
            elif not count.is_grid_total and count.value > expected:
                findings.append(ValidationFinding(
                    validator="manuscript_numeric_auditor", severity="error",
                    message="The Writer's sensitivity subset exceeds the total from the registered grid.",
                    evidence_ids=[authority.evidence_id],
                    detail={**detail, "section": span.section, "sentence": original},
                ))
        totals = [count for count in counts if count.is_grid_total]
        if not totals:
            continue
        has_grid_total = True
        for count in reversed(totals):
            replacement = phrase.capitalize() if count.start == 0 and expected == 0 else phrase
            sentence = sentence[:count.start] + replacement + sentence[count.end:]
        if authority.evidence_id not in span.evidence_ids:
            # Keep the evidence token with the sentence for the existing binder.
            prose = sentence.rstrip(".!?")
            sentence = f"{prose} {token}{sentence[len(prose):]}"
        scaffold = scaffold[:span.start] + sentence + scaffold[span.end:]
    if expected and has_grid_total:
        evidence.register_numeric_claim(
            value=str(expected), canonical=expected, evidence_id=authority.evidence_id,
            step_id=authority.step_id, source_field=SENSITIVITY_COUNT_FIELD,
        )
    return scaffold


def _robustness_panel_has_primary_effect(
    run_dir: Path | None,
    *,
    evidence: EvidenceStore | None = None,
) -> bool:
    if run_dir is None:
        return False
    panel = _load_writer_robustness_panel(run_dir=run_dir, evidence=evidence)
    if panel is None:
        return False
    primary = next(
        (row for row in panel.rows if row.spec_id == panel.primary_spec_id),
        None,
    )
    return (
        primary is not None
        and primary.converged
        and primary.point_estimate is not None
        and primary.ci_low is not None
        and primary.ci_high is not None
    )


def _fmt_panel_number(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)
