"""Build a :class:`ResearchContext` from an EasyICU cohort dataframe.

The builder is the bridge between the *data* world (a parquet file
or DataFrame produced by ``easyicu.load_concepts`` / ``filter_patients``)
and the *agent* world (a structured ``ResearchContext`` that drives
prompts and validators).

The builder is intentionally tolerant: it works on a plain DataFrame
even if EasyICU is not installed, falling back to dtype-only
classification. When EasyICU *is* installed, it enriches each
column with description, source databases and category from the
concept dictionary.
"""

from __future__ import annotations

from pathlib import Path
import logging
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from easyicu.concept.catalog import RRT_DETAIL_CONCEPTS
from easyicu.resources import registered_definition

logger = logging.getLogger(__name__)

from ..icu_rules import (
    ICU_RULES,
    VariableKind,
    aggregation_rule_for,
    concept_methodology_profile,
    default_time_windows,
)
from .concept_hints import classify_variable
from ..authority.provenance import provenance_from_verified_cohort
from ..schema import (
    AggregationRule,
    ClinicalDefinitionReference,
    CohortDescriptor,
    ConceptDescriptor,
    EndpointSpec,
    MissingnessProfile,
    ResearchContext,
    TimeWindow,
    UserPreferences,
    VariableRole,
)
from ..contracts.exposure_group_rules import (
    EXPOSURE_GROUP_CONTRASTS_KEY,
    EXPOSURE_GROUP_LABELS_KEY,
    GROUPING_RULE_WORDING_VERSION,
    EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID,
    EXPOSURE_GROUP_TRANSFORMS,
    ExposureGroupRuleError,
    grouping_level_labels,
    read_group_contrast,
    read_grouping_rules,
    read_planned_group_columns,
)
from ..intake.materialized_metadata import (
    EXPOSURE_GROUP_STAGE_PRODUCER,
    FIRST_ICU_STAY_RESTRICTION_SCHEMA,
    FIRST_ICU_STAY_PER_HOSPITALIZATION_RESTRICTION_SCHEMA,
    first_icu_stay_per_hospitalization_policy_projection,
    MaterializedMetadataError,
    VerifiedMaterializedCohortAuthority,
    load_verified_materialized_cohort_authority,
    read_verified_materialized_cohort_table,
    sealed_first_icu_stay_restriction,
    sealed_first_icu_stay_per_hospitalization_restriction,
    verified_cohort_replacement_row_identity,
)
from ..intake.materialized_trajectory import (
    MaterializedTrajectoryError,
    StagedTrajectoryBinding,
    VerifiedMaterializedTrajectoryAuthority,
    load_verified_materialized_trajectory_authority,
)
from ..cohort.artifact_facts import (
    logical_dtype_for_series,
    observed_domain_for_series,
)
from ..intake.legacy_materialization import (
    legacy_first_icu_stay_restriction,
    load_verified_legacy_materialization_provenance,
)
from .typed import (
    RESEARCH_CONTEXT_V3_SCHEMA_VERSION,
    canonical_column_binding,
    ResearchContextAuthority,
    ResearchContextV3,
    descriptor_physical_updates,
    materialized_research_inputs_from_authority,
    project_research_context_variables,
)
from .export_selection import source_identity_provenance
from easyicu.concept.metadata_projection import CATEGORICAL_UNIT
from easyicu.outcome_availability import (
    HOSPITAL_DEATH,
    ICU_DEATH,
    StatedHorizon,
    fixed_horizon_mortality_endpoint,
    stated_mortality_horizons,
    stated_mortality_settings,
)

from ..concept_availability import normalize_database_name
from ..contracts.concept_values import CONCEPTS_WITHOUT_VALUES_KEY
from ..contracts.patient_grouping_need import (
    PATIENT_GROUPING_AUTHORITY_ERROR_KEY,
    PATIENT_GROUPING_STATUS_KEY,
    PATIENT_GROUPING_STATUSES,
)
from .cohort_granularity import resolve_cohort_granularity
from .observation_semantics import compile_observation_semantics
from .representation_semantics import compile_wide_representation_semantics
from .temporal_semantics import (
    ConceptValidationLayer,
    ICUEpisodeResolver,
    TemporalAlignmentEngine,
)
from ..trajectory.contract import infer_fixed_window_trajectory_metadata

# Archived callers and the public test surface import this historical private
# name.  Keep it as an object-identity alias while the canonical implementation
# lives in the interpretation-free cohort-artifact leaf.
_observed_domain = observed_domain_for_series


def _planned_exposure_groups(
    authority: Mapping[str, Any], frame: pd.DataFrame
) -> Dict[str, Any]:
    """The exposure groupings a metadata-only input declares, read strictly.

    The study's groupings are declared on the input before its data are
    prepared (``orchestration.exposure_grouping_phase``); nothing when none
    is.
    """

    planned_groups = authority.get("exposure_groups")
    if planned_groups is None:
        return {}
    try:
        columns = read_planned_group_columns(planned_groups)
    except ExposureGroupRuleError as exc:
        raise MaterializedMetadataError(
            f"metadata-only exposure groups are invalid: {exc}"
        ) from exc
    if len(frame) or any(item.variable not in frame.columns for item in columns):
        raise MaterializedMetadataError(
            "metadata-only exposure groups name a column the planning input "
            "does not hold empty"
        )
    return {"exposure_groups": [item.record() for item in columns]}


def _exposure_group_projections(
    verified: Optional[VerifiedMaterializedCohortAuthority],
    planning_catalog_provenance: Mapping[str, Any],
) -> Dict[str, Any]:
    """Each grouped exposure's comparison, levels and derivation parameters.

    Read from a verified staged receipt or a strictly read planned column.
    A legacy planned column states only its comparison. When both declare
    one variable they must agree; neither declaration overwrites the other.
    """

    contrasts: Dict[str, Dict[str, Any]] = {}
    labels: Dict[str, Dict[str, Any]] = {}
    if (
        verified is not None
        and verified.authority.producer == EXPOSURE_GROUP_STAGE_PRODUCER
    ):
        receipts = (
            verified.authority.to_dict()["producer_parameters"].get("groupings") or ()
        )
        for receipt in receipts:
            try:
                rules = read_grouping_rules(receipt["parameters"])
                contrast = read_group_contrast(
                    receipt["compared"],
                    variable=str(receipt["variable"]),
                    groups=len(rules.groups),
                )
                levels = grouping_level_labels(rules, receipt["labels"])
            except (ExposureGroupRuleError, KeyError, TypeError) as exc:
                raise MaterializedMetadataError(
                    f"a staged exposure grouping states no comparison or levels: {exc}"
                ) from exc
            contrasts[contrast.variable] = contrast.record()
            labels[contrast.variable] = {
                "variable": contrast.variable,
                "concept": rules.concept,
                "scale": rules.scale,
                "levels": list(levels),
                "parameters": dict(receipt["parameters"]),
            }
    for item in planning_catalog_provenance.get("exposure_groups") or ():
        variable = item["variable"]
        compared = {"variable": variable, **item["compared"]}
        planned = (
            None
            if item.get("labels") is None
            else {
                "variable": variable,
                "concept": item["concept"],
                "scale": (
                    "ordinal"
                    if item["transform"] == EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID
                    else "nominal"
                ),
                "levels": [dict(level) for level in item["labels"]],
                "parameters": dict(item["parameters"]),
            }
        )
        if variable in contrasts:
            if contrasts[variable] != compared or (
                planned is not None and planned != labels[variable]
            ):
                raise MaterializedMetadataError(
                    f"exposure grouping {variable!r} is declared otherwise by its "
                    "staged receipt than by its planned column"
                )
            continue
        contrasts[variable] = compared
        if planned is not None:
            labels[variable] = planned
    if not contrasts:
        return {}
    return {
        EXPOSURE_GROUP_CONTRASTS_KEY: list(contrasts.values()),
        **({EXPOSURE_GROUP_LABELS_KEY: [
            {**label, "rule_wording_version": GROUPING_RULE_WORDING_VERSION}
            for label in labels.values()
        ]} if labels else {}),
    }


def _planning_grouping_status(authority: Dict[str, Any], *, bound: bool) -> Dict[str, Any]:
    """What a metadata-only catalog states of its source's grouping, checked.

    The host states it beside a context that binds no grouping
    (``contracts.patient_grouping_need``): one closed status, ``bound``
    exactly when the catalog binds a replacement row identity, and an invalid
    authority's typed code beside ``authority_invalid`` and only there.  A
    catalog that states neither projects neither.
    """

    status = authority.get(PATIENT_GROUPING_STATUS_KEY)
    error = authority.get(PATIENT_GROUPING_AUTHORITY_ERROR_KEY)
    if status is None and error is None:
        return {}
    if status not in PATIENT_GROUPING_STATUSES:
        raise MaterializedMetadataError(
            "metadata-only patient grouping status is not a known status"
        )
    if (status == "bound") != bound:
        raise MaterializedMetadataError(
            "metadata-only patient grouping status disagrees with its row identity"
        )
    named = isinstance(error, str) and bool(error.strip())
    if (status == "authority_invalid") != named or (error is not None and not named):
        raise MaterializedMetadataError(
            "metadata-only patient grouping status disagrees with its authority error"
        )
    return {
        PATIENT_GROUPING_STATUS_KEY: status,
        **({PATIENT_GROUPING_AUTHORITY_ERROR_KEY: error} if named else {}),
    }


def _planning_concepts_without_values(authority: Dict[str, Any]) -> Dict[str, Any]:
    """The concepts a metadata-only catalog states its source holds no value of, checked.

    The host states them from the export's manifest (``contracts.concept_values``)
    as a sorted list of concept ids; a catalog that states none projects none.
    """

    stated = authority.get(CONCEPTS_WITHOUT_VALUES_KEY)
    if stated is None:
        return {}
    if (
        not isinstance(stated, list)
        or not stated
        or not all(isinstance(name, str) and name and name == name.strip() for name in stated)
        or stated != sorted(set(stated))
    ):
        raise MaterializedMetadataError(
            "metadata-only concepts without values must be a sorted list of concept ids"
        )
    return {CONCEPTS_WITHOUT_VALUES_KEY: list(stated)}


def _planning_catalog_provenance(frame: pd.DataFrame) -> Dict[str, Any]:
    from easyicu.synthetic_source_provenance import active_provenance

    authority = frame.attrs.get("easyicu_planning_authority")
    if not isinstance(authority, dict):
        return active_provenance()
    if (
        authority.get("kind") != "metadata_only_planning_catalog"
        or authority.get("patient_rows_read") is not False
    ):
        return active_provenance()
    projected = {
        **active_provenance(),
        "evidence_stage": "metadata_only_planning",
        "patient_rows_read": False,
        **_planned_exposure_groups(authority, frame),
    }
    first_stay = authority.get("first_icu_stay_restriction")
    if first_stay is not None:
        # The host will restrict the universe to each patient's first ICU stay
        # with this verified coordinate before any analysis step runs.
        if (
            not isinstance(first_stay, dict)
            or first_stay.get("schema_version") != FIRST_ICU_STAY_RESTRICTION_SCHEMA
            or re.fullmatch(r"[0-9a-f]{64}", str(first_stay.get("coordinate_sha256") or ""))
            is None
            or first_stay.get("provider_visible_values") is not False
        ):
            raise MaterializedMetadataError(
                "metadata-only first ICU stay restriction is invalid"
            )
        projected["first_icu_stay_restriction"] = {
            "schema_version": FIRST_ICU_STAY_RESTRICTION_SCHEMA,
            "coordinate_sha256": first_stay["coordinate_sha256"],
        }
    per_hospitalization = authority.get("first_icu_stay_per_hospitalization_restriction")
    if per_hospitalization is not None:
        if (
            not isinstance(per_hospitalization, dict)
            or per_hospitalization.get("schema_version") != FIRST_ICU_STAY_PER_HOSPITALIZATION_RESTRICTION_SCHEMA
            or re.fullmatch(r"[0-9a-f]{64}", str(per_hospitalization.get("coordinate_sha256") or "")) is None
            or per_hospitalization.get("provider_visible_values") is not False
        ):
            raise MaterializedMetadataError("metadata-only first ICU stay per hospitalization restriction is invalid")
        projected["first_icu_stay_per_hospitalization_restriction"] = {
            "schema_version": FIRST_ICU_STAY_PER_HOSPITALIZATION_RESTRICTION_SCHEMA,
            "coordinate_sha256": per_hospitalization["coordinate_sha256"],
            **first_icu_stay_per_hospitalization_policy_projection(per_hospitalization),
        }
    replacement = authority.get("replacement_row_identity")
    projected.update(_planning_grouping_status(authority, bound=replacement is not None))
    projected.update(_planning_concepts_without_values(authority))
    if replacement is None:
        return projected
    if not isinstance(replacement, dict):
        raise MaterializedMetadataError(
            "metadata-only replacement-row identity must be an object"
        )
    output_column = replacement.get("output_identity_column")
    mapping_sha256 = replacement.get("mapping_file_sha256")
    mapped_rows = replacement.get("mapped_cohort_rows")
    derivation = replacement.get("patient_group_derivation")
    coordinates = replacement.get("authority_coordinates")
    if (
        not isinstance(output_column, str)
        or output_column not in frame.columns
        or not isinstance(mapping_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", mapping_sha256) is None
        or isinstance(mapped_rows, bool)
        or not isinstance(mapped_rows, int)
        or mapped_rows != int(len(frame))
        or not isinstance(derivation, dict)
        or derivation != {"algorithm": "prefix_before_:s", "delimiter": ":s"}
        or not isinstance(coordinates, dict)
        or coordinates.get("schema_version")
        != "easyicu.patient_grouping_runtime_authority/1"
        or not isinstance(coordinates.get("authority_ref"), str)
        or not coordinates.get("authority_ref")
        or coordinates.get("mapping_sha256") != mapping_sha256
        or coordinates.get("grouping_derivation") != "prefix_before_:s"
        or coordinates.get("provider_visible_values") is not False
    ):
        raise MaterializedMetadataError(
            "metadata-only replacement-row identity authority is invalid"
        )
    safe_coordinates = {
        key: coordinates[key]
        for key in (
            "schema_version",
            "authority_ref",
            "database",
            "export_manifest_file",
            "export_manifest_sha256",
            "mapping_sha256",
            "grouping_derivation",
            "provider_visible_values",
        )
        if key in coordinates
    }
    projected["replacement_row_identity"] = {
        "output_identity_column": output_column,
        "mapping_file_sha256": mapping_sha256,
        "mapped_cohort_rows": mapped_rows,
        "patient_group_derivation": dict(derivation),
        "authority_coordinates": safe_coordinates,
    }
    return projected


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Archived callers may still import this historical private helper. Keep it as
# an identity alias while the interpretation-free artifact-facts leaf owns the
# physical-to-logical dtype contract used by both context creation and sealing.
_logical_dtype = logical_dtype_for_series


def _safe_get_concept_info(name: str) -> Optional[Dict[str, Any]]:
    """Best-effort fetch of EasyICU concept metadata. Returns None if unavailable."""
    try:
        from easyicu import get_concept_info  # type: ignore
    except Exception:
        return None
    try:
        return get_concept_info(name)
    except Exception:
        return None


_WIDE_COMPANION_SUFFIXES: tuple[str, ...] = (
    "_first_time",
    "_last_time",
    "_onset_time",
    "_measured",
    "_median",
    "_first",
    "_last",
    "_mean",
    "_max",
    "_min",
    "_sum",
    "_n",
)


def _concept_info_for_wide_column(
    name: str,
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Resolve exact or mechanically derived wide columns to a base concept.

    Resolution is metadata-only and conservative: the exact column is tried
    first; one known EasyICU wide-export companion suffix is stripped only when
    exact lookup fails.  No fuzzy token or clinical-name matching occurs.
    """

    exact = _safe_get_concept_info(name)
    if exact is not None:
        return exact, name
    lowered = str(name or "").strip().lower()
    for suffix in _WIDE_COMPANION_SUFFIXES:
        if not lowered.endswith(suffix) or len(lowered) <= len(suffix):
            continue
        base = lowered[: -len(suffix)]
        info = _safe_get_concept_info(base)
        if info is not None:
            return info, base
        # Composite loaders expose canonical output names that intentionally
        # differ from their source concept id.  Keep that ownership in the
        # upstream concept catalog and project it into ResearchContext instead
        # of duplicating output aliases in the research-agent engine.
        try:
            from easyicu.concept_output_sources import (
                COMPOSITE_CONCEPT_OUTPUT_SOURCES,
            )
        except Exception:
            composite_source = None
        else:
            composite_source = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(base)
        if composite_source:
            info = _safe_get_concept_info(str(composite_source))
            if info is not None:
                return info, str(composite_source)
        break
    return None, None


def _missingness_severity(fraction: float) -> str:
    """Operational severity label for missingness.

    Unlike MCAR/MAR/MNAR, this label intentionally avoids claiming a
    mechanism from the fraction missing alone. It only communicates
    how disruptive the observed missingness burden is likely to be.
    """
    if fraction == 0.0:
        return "low"
    if fraction < 0.05:
        return "low"
    if fraction < 0.30:
        return "medium"
    return "high"


def _profile_missingness(series: pd.Series) -> MissingnessProfile:
    n_total = int(len(series))
    n_missing = int(series.isna().sum())
    fraction = (n_missing / n_total) if n_total > 0 else 0.0
    return MissingnessProfile(
        fraction_missing=fraction,
        n_missing=n_missing,
        n_total=n_total,
        missingness_severity=_missingness_severity(fraction),  # type: ignore[arg-type]
        missingness_test="not_run",
    )


def _compute_missingness_test_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Best-effort global Little's MCAR test over a small numeric panel."""
    numeric = df.select_dtypes(include=["number", "bool"]).replace(
        [np.inf, -np.inf], np.nan
    )
    if numeric.empty:
        return {"name": "not_run", "p_value": None, "note": "no_numeric_variables"}
    numeric = numeric.loc[:, numeric.isna().any()]
    if numeric.shape[1] < 2:
        return {
            "name": "not_run",
            "p_value": None,
            "note": "fewer_than_two_incomplete_numeric_variables",
        }
    cols = [
        col
        for col in numeric.columns
        if numeric[col].notna().sum() >= max(10, int(len(numeric) * 0.2))
    ]
    if len(cols) < 2:
        return {
            "name": "not_run",
            "p_value": None,
            "note": "insufficient_complete_support",
        }
    panel = numeric[cols[: min(len(cols), 8)]]
    # Little's test is invariant to an affine rescaling of each variable.
    # Standardising here prevents a nearly singular or mixed-scale ICU panel
    # from making the EM covariance iteration overflow.  Columns with no
    # observed variance carry no information for this screen and are omitted.
    means = panel.mean(skipna=True)
    scales = panel.std(skipna=True, ddof=0)
    stable_columns = [
        column
        for column in panel.columns
        if np.isfinite(means[column])
        and np.isfinite(scales[column])
        and float(scales[column]) > np.finfo(float).eps
    ]
    panel = (panel[stable_columns] - means[stable_columns]) / scales[stable_columns]
    if panel.shape[1] < 2:
        return {
            "name": "not_run",
            "p_value": None,
            "note": "fewer_than_two_nonconstant_incomplete_numeric_variables",
        }
    complete = panel.dropna()
    if len(complete) < max(10, panel.shape[1] + 2):
        return {
            "name": "not_run",
            "p_value": None,
            "note": "too_few_complete_cases_for_mcar_screen",
        }
    try:
        from scipy.stats import chi2  # type: ignore
    except Exception:
        return {"name": "not_run", "p_value": None, "note": "scipy_unavailable"}

    try:
        mu, cov = _estimate_mvn_with_em(panel.to_numpy(dtype=float))
    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
        return {
            "name": "not_run",
            "p_value": None,
            "note": "numerically_unstable_mcar_screen",
        }
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        return {
            "name": "not_run",
            "p_value": None,
            "note": "nonfinite_mcar_estimate",
        }

    pattern_df = panel.isna().astype(int)
    patterns = pattern_df.astype(str).agg("".join, axis=1)
    stat = 0.0
    dof = 0
    for pattern, idx in patterns.groupby(patterns).groups.items():
        observed = [i for i, marker in enumerate(pattern) if marker == "0"]
        if not observed:
            continue
        sub = panel.iloc[list(idx), observed].dropna()
        if sub.empty:
            continue
        mu_obs = mu[observed]
        cov_obs = np.asarray(cov)[np.ix_(observed, observed)]
        try:
            inv = np.linalg.pinv(cov_obs)
        except Exception:
            continue
        diff = sub.mean().to_numpy(dtype=float) - mu_obs
        stat += float(len(sub) * (diff.T @ inv @ diff))
        dof += len(observed)
    dof = max(dof - panel.shape[1], 1)
    p_value = float(chi2.sf(stat, dof))
    return {
        "name": "little_mcar_em",
        "p_value": p_value,
        "note": f"panel={panel.shape[1]}vars/{len(panel)}rows complete_cases={len(complete)}",
        "columns": list(panel.columns),
    }


def _estimate_mvn_with_em(
    data: np.ndarray,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate MVN mean/covariance under missingness via a simple EM loop."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 2:
        raise ValueError("data must be a 2D array")
    n, p = x.shape
    mu = np.nanmean(x, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    filled = np.where(np.isnan(x), mu, x)
    cov = np.cov(filled, rowvar=False)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]], dtype=float)
    cov = np.asarray(cov, dtype=float)
    cov += np.eye(p) * 1e-6

    # Missingness does not change across EM iterations. Grouping rows once lets
    # each iteration evaluate the same conditional-moment formulas in matrix
    # form, rather than allocating one expectation and p×p outer product per
    # ICU stay. With at most eight MCAR-screen variables there are at most 256
    # groups, and real source-status exports typically have only a handful.
    missing_patterns, pattern_index = np.unique(
        np.isnan(x), axis=0, return_inverse=True
    )
    pattern_groups = [
        (
            np.flatnonzero(~missing),
            np.flatnonzero(missing),
            x[pattern_index == index],
        )
        for index, missing in enumerate(missing_patterns)
    ]

    for _ in range(max_iter):
        expected_sum = np.zeros(p, dtype=float)
        second_sum = np.zeros((p, p), dtype=float)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for obs, mis, rows in pattern_groups:
                group_n = len(rows)
                if len(mis) == 0:
                    expected = rows.astype(float, copy=False)
                    expected_sum += expected.sum(axis=0)
                    second_sum += expected.T @ expected
                elif len(obs) == 0:
                    expected_sum += group_n * mu
                    second_sum += group_n * (cov + np.outer(mu, mu))
                else:
                    sigma_oo = cov[np.ix_(obs, obs)] + np.eye(len(obs)) * 1e-8
                    sigma_mo = cov[np.ix_(mis, obs)]
                    sigma_om = cov[np.ix_(obs, mis)]
                    sigma_mm = cov[np.ix_(mis, mis)]
                    inv_oo = np.linalg.pinv(sigma_oo)
                    conditional_weights = sigma_mo @ inv_oo
                    cond_cov = sigma_mm - conditional_weights @ sigma_om

                    expected = rows.copy().astype(float)
                    expected[:, mis] = (
                        mu[mis] + (rows[:, obs] - mu[obs]) @ conditional_weights.T
                    )
                    expected_sum += expected.sum(axis=0)
                    second_sum += expected.T @ expected
                    second_sum[np.ix_(mis, mis)] += group_n * cond_cov

            mu_new = expected_sum / n
            cov_new = second_sum / n - np.outer(mu_new, mu_new)
        cov_new = (cov_new + cov_new.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(cov_new)
        covariance_floor = 1e-8
        cov_new = (eigenvectors * np.maximum(eigenvalues, covariance_floor)) @ (
            eigenvectors.T
        )
        cov_new += np.eye(p) * 1e-6

        if np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(cov_new - cov)) < tol:
            mu, cov = mu_new, cov_new
            break
        mu, cov = mu_new, cov_new
    return mu, cov


def _allowed_aggregations(
    role: VariableRole, kind: VariableKind
) -> List[AggregationRule]:
    return aggregation_rule_for(role, kind)


def _apply_materialized_column_metadata(
    *,
    descriptors: Sequence[ConceptDescriptor],
    verified: VerifiedMaterializedCohortAuthority,
) -> List[ConceptDescriptor]:
    """Overlay only verified physical facts onto inferred descriptors.

    Physical column roles are deliberately not converted into analysis roles:
    a source ``value`` can still be a covariate, exposure, outcome, or audit
    input depending on the study.  The host owns lineage/unit/range facts;
    Planner/Coder retain those scientific assignments.
    """

    file_binding = verified.sidecar.files[0]
    derivations = {
        item.output_column: item for item in verified.authority.output_derivations
    }
    projected: List[ConceptDescriptor] = []
    for descriptor in descriptors:
        binding = file_binding.columns.get(descriptor.name)
        if binding is None:
            projected.append(descriptor)
            continue
        derivation = derivations.get(descriptor.name)
        source_files = sorted(
            {source.file for source in derivation.sources}
            if derivation is not None
            else set()
        )
        canonical = canonical_column_binding(descriptor.name, binding)
        # ConceptDescriptor only supports a closed two-sided interval.  When
        # the typed sidecar publishes a one-sided range, leave this legacy view
        # empty instead of displaying a conflicting ICU fallback; V2 exposes
        # the exact one-sided authority in materialized_inputs.
        projected.append(
            descriptor.model_copy(
                update={
                    **descriptor_physical_updates(canonical),
                    # A physical allowed-value set does not establish an
                    # ordered scientific scale. Preserve the descriptor's
                    # independently inferred semantics; the V2 typed facts
                    # expose allowed values without promoting nominal data.
                    "is_ordinal": descriptor.is_ordinal,
                    "ordinal_levels": descriptor.ordinal_levels,
                    # A study's exposure grouping states its scale, which its
                    # column's transform carries; a nominal one has none.
                    **_exposure_group_semantics(binding),
                    "source_files": source_files,
                }
            )
        )
    return projected


def _exposure_group_semantics(binding: Any) -> Dict[str, Any]:
    """What a study's exposure grouping column is; nothing for another column."""

    transform = binding.representation_transform
    if transform not in EXPOSURE_GROUP_TRANSFORMS:
        return {}
    bounds = binding.metadata.analysis_plausibility_range
    return _exposure_group_scale(
        transform, int(bounds.maximum) if bounds is not None else None
    )


def _exposure_group_scale(transform: str, levels: Optional[int]) -> Dict[str, Any]:
    """A grouping column's scale: codes ``1`` to ``levels``, along it or not.

    Its levels are codes of the groups the study stated, so it is neither a
    measurement nor a score: its scale is the one its transform carries, and
    it is summarized as a category.
    """

    ordinal = transform == EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID and levels is not None
    aggregations = aggregation_rule_for(
        VariableRole.OTHER,
        VariableKind.ORDINAL if ordinal else VariableKind.CATEGORICAL,
    )
    return {
        "role": VariableRole.OTHER,
        "allowed_aggregations": aggregations,
        "aggregation_default": aggregations[0],
        "is_ordinal": ordinal,
        "ordinal_levels": (
            list(range(1, levels + 1)) if ordinal and levels is not None else None
        ),
    }


def _apply_planned_exposure_groups(
    *,
    descriptors: Sequence[ConceptDescriptor],
    planned: Sequence[Dict[str, Any]],
) -> List[ConceptDescriptor]:
    """Type each declared group column as the prepared data's authority will.

    The same physical facts the typed stage's binding gives the column
    (``intake.materialized_metadata``): level codes ``1`` to ``k`` in the
    category unit, read over the grouped concept's window.
    """

    declared = {str(item["variable"]): item for item in planned}
    projected: List[ConceptDescriptor] = []
    for descriptor in descriptors:
        item = declared.get(descriptor.name)
        if item is None:
            projected.append(descriptor)
            continue
        window = item["window"]
        projected.append(
            descriptor.model_copy(
                update={
                    "unit": CATEGORICAL_UNIT,
                    "valid_range": [1.0, float(item["levels"])],
                    "source_concept": descriptor.name,
                    "derived_from_concepts": [item["concept"]],
                    "source_tables": [],
                    "item_ids": [],
                    "unit_normalization": item["transform"],
                    "description": item["description"],
                    **(
                        {
                            "analysis_window": (
                                f"icu_admission[{window['start_hours']:g},"
                                f"{window['end_hours']:g}]h"
                            ),
                            "analysis_window_role": "outer_observation_window",
                        }
                        if window is not None
                        else {}
                    ),
                    **_exposure_group_scale(item["transform"], int(item["levels"])),
                }
            )
        )
    return projected


def _apply_legacy_materialization_window(
    *,
    descriptors: Sequence[ConceptDescriptor],
    provenance: Dict[str, Any],
) -> List[ConceptDescriptor]:
    """Project one verified legacy materialization window onto wide outputs.

    The host-owned receipt says which concepts were summarized and over which
    ICU-admission-relative window.  Only mechanically named wide summary and
    companion columns inherit it; bare/static/outcome columns do not.  Existing
    concept-catalog or typed-authority windows always take precedence.
    """

    from easyicu.concept.metadata_projection import (
        ConceptColumnRole,
        describe_column_representation,
    )

    companion_representations = {
        "_n": (ConceptColumnRole.COUNT, "window_nonnull_count"),
        "_measured": (ConceptColumnRole.MEASUREMENT_STATUS, "window_measurement_status"),
        "_first_time": (ConceptColumnRole.FIRST_OBSERVATION_TIME, "window_first_time"),
        "_last_time": (ConceptColumnRole.LAST_OBSERVATION_TIME, "window_last_time"),
        "_onset_time": (ConceptColumnRole.EVENT_TIME, "first_truthy_event_time"),
    }
    window = provenance["cohort_window_hours"]
    start, end = float(window[0]), float(window[1])
    window_label = f"icu_admission[{start:g},{end:g}]h"
    feature_concepts = {
        str(value).strip().lower() for value in provenance["feature_concepts"]
    }
    projected: List[ConceptDescriptor] = []
    for descriptor in descriptors:
        if descriptor.analysis_window:
            projected.append(descriptor)
            continue
        lowered = descriptor.name.strip().lower()
        base: Optional[str] = None
        for suffix in _WIDE_COMPANION_SUFFIXES:
            if lowered.endswith(suffix) and len(lowered) > len(suffix):
                base = lowered[: -len(suffix)]
                break
        if base is None or base not in feature_concepts:
            projected.append(descriptor)
            continue
        representation_updates: Dict[str, Any] = {}
        if suffix in companion_representations and not descriptor.unit_normalization:
            physical_role, transform = companion_representations[suffix]
            representation_updates = {
                "source_concept": base,
                "unit_normalization": transform,
                "description": describe_column_representation(
                    descriptor.description, source_concept=base, role=physical_role,
                ),
            }
        projected.append(
            descriptor.model_copy(
                update={
                    "analysis_window": window_label,
                    "analysis_window_role": "outer_observation_window",
                    # Only the verified feature roster plus materializer's
                    # exact representation name grants this transform. A
                    # count, flag or timestamp is not the source score/value.
                    **representation_updates,
                }
            )
        )
    return projected


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


def _apply_planned_continuous_summary(context: ResearchContext) -> ResearchContext:
    """Project a selected host summary onto a row-free planning descriptor.

    A zero-row catalog has no materialized sidecar yet. Its selected endpoint
    still needs the same concept/representation/window projection the
    materializer will seal; physical data always use their verified sidecar.
    """

    from easyicu.concept.loader import load_dictionary
    from easyicu.concept.metadata_projection import (
        ColumnProjectionSpec, ConceptColumnRole, project_concept_column_metadata,
    )
    from easyicu.concept.metadata_sidecar import ColumnMetadataBinding, DerivationWindow
    from ..cohort.materializer import summary_column_name
    from .materialization_window import host_materialization_window_hours
    from .temporal_semantics import TimeWindowSemanticParser

    endpoint = context.endpoint
    if endpoint is None or endpoint.kind != "continuous" or endpoint.name != context.target_outcome:
        return context
    column = context.target_outcome
    if not column or "_" not in column:
        return context
    concept, statistic = column.rsplit("_", 1)
    definition = load_dictionary().get(concept)
    if definition is None or definition.target == "id_tbl":
        return context
    summary_column_name(concept, statistic)  # Validate the producer's vocabulary.
    hours = host_materialization_window_hours(context)
    if hours is None:
        stated = {
            constraint.end_hours for constraint in TimeWindowSemanticParser().parse(context.research_question)
            if constraint.relation in {"first_window", "within_after"}
            and constraint.anchor_event == "icu_admission" and constraint.start_hours == 0.0
        }
        if len(stated) == 1:
            hours = next(iter(stated))
    if hours is None:
        raise ValueError(
            "A windowed summary outcome needs a time window anchored at ICU admission, "
            "and neither the host materialization window nor the question gives one. "
            "[windowed_summary_window_required]"
        )
    binding = ColumnMetadataBinding(
        metadata=project_concept_column_metadata(
            definition, spec=ColumnProjectionSpec(
                column_name=column, source_concept=concept,
                role=ConceptColumnRole.NUMERIC_AGGREGATE, aggregation=statistic,
            ), source_database=context.cohort.database,
        ),
        derivation_window=DerivationWindow(origin="icu_admission", start_hours=0.0, end_hours=hours),
        representation_transform=f"window_numeric_{statistic}",
    )
    projected = descriptor_physical_updates(canonical_column_binding(column, binding))
    variables = [
        variable.model_copy(update=projected) if variable.name == column else variable
        for variable in context.variables
    ]
    return context.model_copy(update={"variables": compile_wide_representation_semantics(variables)})


def build_research_context(
    *,
    research_question: str,
    cohort: Union[pd.DataFrame, str, Path],
    cohort_name: str,
    database: str,
    inclusion_criteria: Optional[Sequence[str]] = None,
    exclusion_criteria: Optional[Sequence[str]] = None,
    target_outcome: Optional[str] = None,
    endpoint: Optional[EndpointSpec] = None,
    primary_exposure: Optional[str] = None,
    cross_database_validation: Optional[Sequence[str]] = None,
    id_columns: Optional[Sequence[str]] = None,
    time_columns: Optional[Sequence[str]] = None,
    outcome_columns: Optional[Sequence[str]] = None,
    concept_descriptions: Optional[Dict[str, str]] = None,
    time_windows: Optional[Sequence[TimeWindow]] = None,
    user_preferences: Optional[Union[UserPreferences, Dict[str, Any]]] = None,
    notes: Optional[str] = None,
    trajectory_binding: Optional[StagedTrajectoryBinding] = None,
) -> ResearchContextAuthority:
    """Build a :class:`ResearchContext` from a cohort dataframe.

    Parameters
    ----------
    research_question
        Plain-language research question; becomes the spine of the
        agent prompts and the manuscript scaffold.
    cohort
        DataFrame or path to a parquet file containing one row per
        analysis unit (typically per ICU stay) with all variables
        already aggregated to that unit. The cohort is *not*
        re-aggregated by the pipeline.
    cohort_name, database
        Human-friendly tags. ``database`` should match an EasyICU
        source key (``miiv``, ``eicu``, ``aumc``, ``hirid``, ``sic``)
        when applicable so the cross-database validator can compare.
    inclusion_criteria, exclusion_criteria
        Free-text criteria that already shaped the cohort. The
        ``CohortAuditor`` checks these against generated code's
        further filters.
    target_outcome
        Name of the primary outcome column. Used by validators to
        confirm the analysis actually predicts this column and not a
        proxy.
    outcome_columns
        Explicit analysis endpoint roster. When omitted, column inference only
        identifies available outcomes and does not request additional analyses.
    cross_database_validation
        Other databases to replicate this analysis on. The pipeline
        records these targets in every single-database run. The
        higher-level ``ResearchAgentPipeline.replicate(...)`` helper
        can execute the same question across multiple cohorts and
        summarise which databases were promised vs. actually run.
    """
    # --- normalise cohort input
    verified_cohort: Optional[VerifiedMaterializedCohortAuthority] = None
    verified_trajectory: Optional[VerifiedMaterializedTrajectoryAuthority] = None
    legacy_materialization_provenance: Optional[Dict[str, Any]] = None
    typed_row_identity: Optional[Dict[str, Any]] = None
    if isinstance(cohort, (str, Path)):
        cohort_path_obj = Path(cohort).resolve()
        cohort_path = str(cohort_path_obj)
        verified_cohort = load_verified_materialized_cohort_authority(cohort_path_obj)
        if verified_cohort is not None:
            normalized_database = normalize_database_name(database)
            if verified_cohort.sidecar.source_database != normalized_database:
                raise MaterializedMetadataError(
                    "ResearchContext database does not match materialized authority"
                )
            database = normalized_database
            if trajectory_binding is not None and trajectory_binding.authority_ref:
                verified_trajectory = load_verified_materialized_trajectory_authority(
                    trajectory_binding.path,
                    expected_authority=trajectory_binding.authority_ref,
                    expected_universe_authority=verified_cohort.reference,
                )
                if verified_trajectory is None:  # pragma: no cover - expected ref
                    raise MaterializedTrajectoryError(
                        "typed trajectory authority is missing"
                    )
        elif trajectory_binding is not None and trajectory_binding.authority_ref:
            raise MaterializedTrajectoryError(
                "typed trajectory cannot bind an untyped ResearchContext cohort"
            )
        if verified_cohort is not None:
            df = read_verified_materialized_cohort_table(
                cohort_path_obj,
                verified=verified_cohort,
            ).to_pandas()
            # A typed cohort keyed by a verified patient grouping carries that
            # authority in its sealed receipts, not in a sidecar file; without
            # it the Planner would plan as if the source had no patient identity.
            typed_row_identity = verified_cohort_replacement_row_identity(
                verified_cohort, cohort_path=cohort_path_obj
            )
        else:
            df = pd.read_parquet(cohort_path)
            legacy_materialization_provenance = (
                load_verified_legacy_materialization_provenance(
                    cohort_path_obj,
                    cohort=df,
                )
            )
    else:
        cohort_path = None
        df = cohort

    if not isinstance(df, pd.DataFrame):
        raise TypeError("cohort must be a pandas DataFrame or a parquet path")

    # --- cohort descriptor
    id_columns = list(id_columns) if id_columns else _guess_id_columns(df)
    time_columns = list(time_columns) if time_columns else _guess_time_columns(df)
    requested_outcome_columns = (
        list(outcome_columns) if outcome_columns is not None else None
    )
    outcome_columns = (
        list(outcome_columns) if outcome_columns else _guess_outcome_columns(df)
    )
    cohort_path_str = (
        str(Path(cohort).resolve()) if isinstance(cohort, (str, Path)) else None
    )
    episode = ICUEpisodeResolver().resolve(
        df=df,
        database=database,
        id_columns=id_columns,
        time_columns=time_columns,
        outcome_columns=outcome_columns,
        target_outcome=target_outcome,
        cohort_path=cohort_path_str,
    )

    planning_catalog_provenance = _planning_catalog_provenance(df)
    sealed_first_stay = (
        sealed_first_icu_stay_restriction(verified_cohort, cohort_path=cohort_path_obj)
        if verified_cohort is not None
        else legacy_first_icu_stay_restriction(legacy_materialization_provenance)
        if legacy_materialization_provenance is not None
        else None
    )
    sealed_first_per_hospitalization = (
        sealed_first_icu_stay_per_hospitalization_restriction(verified_cohort, cohort_path=cohort_path_obj)
        if verified_cohort is not None else None
    )
    replacement_row_identity = (
        legacy_materialization_provenance.get("replacement_row_identity")
        if legacy_materialization_provenance is not None
        else typed_row_identity
        if typed_row_identity is not None
        else planning_catalog_provenance.get("replacement_row_identity")
    )
    granularity = resolve_cohort_granularity(
        frame=df,
        id_columns=episode.id_columns,
        replacement_row_identity=(
            replacement_row_identity
            if isinstance(replacement_row_identity, dict)
            else None
        ),
    )
    n_stays = int(len(df))

    cohort_desc = CohortDescriptor(
        cohort_name=cohort_name,
        database=database,
        n_patients=granularity.n_patients,
        n_stays=n_stays,
        inclusion_criteria=list(inclusion_criteria or []),
        exclusion_criteria=list(exclusion_criteria or []),
        id_columns=episode.id_columns,
        time_columns=episode.time_columns,
        outcome_columns=episode.outcome_columns,
        requested_outcome_columns=requested_outcome_columns,
        provenance={
            **episode.provenance,
            **source_identity_provenance(user_preferences),
            **granularity.provenance(),
            **planning_catalog_provenance,
            **_exposure_group_projections(verified_cohort, planning_catalog_provenance),
            **provenance_from_verified_cohort(verified_cohort, legacy_materialization_provenance),
            **(
                {
                    "replacement_row_identity": dict(typed_row_identity),
                    PATIENT_GROUPING_STATUS_KEY: "bound",
                }
                if typed_row_identity is not None
                else {}
            ),
            **(
                {"first_icu_stay_restriction": sealed_first_stay}
                if sealed_first_stay is not None
                else {}
            ),
            **(
                {"first_icu_stay_per_hospitalization_restriction": sealed_first_per_hospitalization}
                if sealed_first_per_hospitalization is not None else {}
            ),
            "inclusion_criteria": list(inclusion_criteria or []),
            "exclusion_criteria": list(exclusion_criteria or []),
            **(
                {
                    "materialized_cohort_window_hours": list(
                        legacy_materialization_provenance["cohort_window_hours"]
                    ),
                    "materialized_cohort_provenance_sha256": (
                        legacy_materialization_provenance["provenance_sha256"]
                    ),
                    **(
                        {
                            "replacement_row_identity": dict(
                                legacy_materialization_provenance[
                                    "replacement_row_identity"
                                ]
                            )
                        }
                        if isinstance(
                            legacy_materialization_provenance.get(
                                "replacement_row_identity"
                            ),
                            dict,
                        )
                        else {}
                    ),
                }
                if legacy_materialization_provenance is not None
                else {}
            ),
        },
    )

    # --- per-column descriptors
    descriptors: List[ConceptDescriptor] = []
    user_descriptions = dict(concept_descriptions or {})
    for col in df.columns:
        descriptors.append(
            _describe_column(
                df=df,
                col=col,
                user_descriptions=user_descriptions,
                id_columns=episode.id_columns,
                time_columns=episode.time_columns,
                outcome_columns=episode.outcome_columns,
            )
        )
    degraded_columns = sorted(
        descriptor.name for descriptor in descriptors if descriptor.concept_enrichment_degraded
    )
    if degraded_columns:
        # Formal path: enrichment loss is visible downstream via the per-column
        # flag, and is also surfaced here as a warning (not silent).
        logger.warning(
            "concept_enrichment_degraded for %d column(s): %s",
            len(degraded_columns),
            ", ".join(degraded_columns[:12]),
        )
    _enrich_target_outcome_descriptor(
        descriptors=descriptors,
        research_question=research_question,
        target_outcome=target_outcome,
    )
    if verified_cohort is not None:
        descriptors = _apply_materialized_column_metadata(
            descriptors=descriptors,
            verified=verified_cohort,
        )
    elif legacy_materialization_provenance is not None:
        descriptors = _apply_legacy_materialization_window(
            descriptors=descriptors,
            provenance=legacy_materialization_provenance,
        )
    elif planning_catalog_provenance.get("exposure_groups"):
        descriptors = _apply_planned_exposure_groups(
            descriptors=descriptors,
            planned=planning_catalog_provenance["exposure_groups"],
        )
    descriptors = compile_wide_representation_semantics(descriptors)
    exact_zero_counts = {
        descriptor.name: count
        for descriptor in descriptors
        if (count := _registered_exact_zero_count(df[descriptor.name], descriptor)) is not None
    }
    if exact_zero_counts:
        cohort_desc = cohort_desc.model_copy(update={"provenance": {
            **cohort_desc.provenance,
            "registered_exact_zero_counts": exact_zero_counts,
        }})
    prefs_obj = (
        user_preferences
        if isinstance(user_preferences, UserPreferences)
        else UserPreferences.model_validate(user_preferences) if user_preferences else None
    )
    # A declared landmark event time belongs to the target event, irrespective
    # of its physical column name. Validate that representation before ordinary
    # missingness screens or downstream audit/figure generation.
    event_time_bindings = {
        spec.event_time_variable: target_outcome
        for spec in (prefs_obj.sensitivity_specs if prefs_obj else ())
        if spec.strategy == "landmark" and spec.event_time_variable and target_outcome
    }
    descriptors = compile_observation_semantics(
        frame=df,
        descriptors=descriptors,
        event_time_bindings=event_time_bindings,
    )
    # Resolve structural absence before choosing a common-population MCAR
    # panel. A conditional event/observation time has another applicable
    # denominator and must not change the screen for ordinary measurements.
    screen_columns = [
        descriptor.name for descriptor in descriptors
        if descriptor.observation_semantics is None
        and descriptor.role not in {VariableRole.ID, VariableRole.META, VariableRole.TIME}
    ]
    missingness_test_meta = _compute_missingness_test_metadata(df[screen_columns])
    tested_columns = set(missingness_test_meta.get("columns", ()))
    descriptors = [
        descriptor.model_copy(update={
            "missingness": descriptor.missingness.model_copy(update={
                "missingness_test": missingness_test_meta["name"],
                "missingness_test_p_value": missingness_test_meta.get("p_value"),
                "notes": missingness_test_meta.get("note"),
            })
        })
        if descriptor.name in tested_columns and descriptor.missingness is not None
        else descriptor
        for descriptor in descriptors
    ]

    # --- time windows + deterministic temporal semantics
    inferred_windows, temporal_constraints = TemporalAlignmentEngine().infer(
        research_question=research_question,
        timing_and_design=(prefs_obj.timing_and_design if prefs_obj else None),
        explicit_windows=time_windows,
    )
    windows = (
        list(time_windows)
        if time_windows
        else inferred_windows or default_time_windows()
    )

    base_context = ResearchContext(
        research_question=research_question,
        cohort=cohort_desc,
        variables=descriptors,
        time_windows=windows,
        temporal_constraints=temporal_constraints,
        target_outcome=target_outcome,
        # Passed through exactly as declared. This builder knows the column
        # names, the dtypes and the order they arrived in -- which is precisely
        # why it must not consult any of them to fill this in. Every one of the
        # four defects this type exists for came from a layer that had those
        # signals and used them.
        endpoint=endpoint,
        primary_exposure=primary_exposure,
        cross_database_validation=list(cross_database_validation or []),
        cohort_parquet=cohort_path,
        user_preferences=prefs_obj,
        notes=notes,
    )
    if verified_cohort is None:
        if planning_catalog_provenance:
            return _apply_planned_continuous_summary(base_context)
        return base_context
    return ResearchContextV3.model_validate(
        {
            **base_context.model_dump(mode="python"),
            "schema_version": RESEARCH_CONTEXT_V3_SCHEMA_VERSION,
            "materialized_inputs": materialized_research_inputs_from_authority(
                cohort=verified_cohort,
                trajectory=verified_trajectory,
            ).model_dump(mode="python"),
        }
    )


# ---------------------------------------------------------------------------
# Column-level reasoning
# ---------------------------------------------------------------------------


def _registered_exact_zero_count(
    values: pd.Series, descriptor: ConceptDescriptor,
) -> int | str | None:
    source = descriptor.source_concept
    if (
        not source
        or descriptor.is_ordinal
        or descriptor.role in {VariableRole.ID, VariableRole.TIME, VariableRole.META, VariableRole.INTERVENTION}
        or not pd.api.types.is_numeric_dtype(values.dtype)
        or pd.api.types.is_bool_dtype(values.dtype)
    ):
        return None
    if not _registered_zero_bound_measurement(source):
        return None
    count = int(values.eq(0).sum())
    if not count:
        return None
    return "suppressed" if count < 10 else (count + 5) // 10 * 10


def _registered_zero_bound_measurement(source: str) -> bool:
    definition = registered_definition(source)
    if definition is None or definition.minimum != 0 or definition.levels:
        return False
    # These dictionary categories can contain treatment delivery alongside
    # measurements. The catalog's modality, definition and units distinguish them.
    if (
        source in RRT_DETAIL_CONCEPTS
        or (definition.category == "output" and "input" in source.split("_"))
        or (definition.category == "respiratory" and "delivered" in (definition.description or "").casefold().split())
        or any(re.fullmatch(r"[a-zμ]*g/kg/(?:min|h|hr)", unit.casefold()) for unit in definition.units or ())
    ):
        return False
    profile = concept_methodology_profile(
        source, category=definition.category, dictionary={source: definition},
    )
    return "measurement" in profile.roles and "ordinal_score" not in profile.roles


def _describe_column(
    *,
    df: pd.DataFrame,
    col: str,
    user_descriptions: Dict[str, str],
    id_columns: Sequence[str],
    time_columns: Sequence[str],
    outcome_columns: Sequence[str],
) -> ConceptDescriptor:
    series = df[col]
    sample = series.dropna().head(50).tolist() if len(series) else []
    logical_dtype = _logical_dtype(series)
    hint = classify_variable(col, logical_dtype, sample)

    # role fix-ups: respect user-declared id/time/outcome
    role = hint.role
    if col in id_columns:
        role = VariableRole.ID
    elif col in time_columns:
        role = VariableRole.TIME
    elif col in outcome_columns:
        role = VariableRole.OUTCOME

    # description: prefer user, fall back to EasyICU concept dict
    description = user_descriptions.get(col)
    source_concept = None
    source_databases: List[str] = []
    concept_validation = ConceptValidationLayer()
    source_tables: List[str] = []
    item_ids: List[str] = []
    unit_normalization: Optional[str] = None
    analysis_window: Optional[str] = None
    analysis_window_role: Optional[str] = None
    clinical_definition: Optional[ClinicalDefinitionReference] = None
    temporal_resolution: Optional[str] = None
    clinical_caveats: List[str] = []
    missingness_semantics: Optional[str] = None
    info, resolved_concept = _concept_info_for_wide_column(col)
    if info is not None:
        if description is None:
            description = info.get("description") or None
        meta = concept_validation.validate_descriptor_payload(
            source_info=info,
            column_name=col,
        )
        source_concept = str(info.get("name") or resolved_concept or col)
        srcs = info.get("sources") or info.get("source_databases") or []
        if isinstance(srcs, dict):
            source_databases = sorted(map(str, srcs.keys()))
        else:
            source_databases = [str(s) for s in srcs]
        source_tables = meta.get("source_tables") or []
        item_ids = meta.get("item_ids") or []
        unit_normalization = meta.get("unit_normalization")
        raw_analysis_window = meta.get("analysis_window") or info.get("analysis_window")
        analysis_window = (
            str(raw_analysis_window).strip()
            if isinstance(raw_analysis_window, str) and raw_analysis_window.strip()
            else None
        )
        raw_analysis_window_role = info.get("analysis_window_role")
        if raw_analysis_window_role in {
            "exposure_definition",
            "outer_observation_window",
        }:
            analysis_window_role = str(raw_analysis_window_role)
        clinical_contract_id = str(info.get("clinical_contract_id") or "").strip()
        if clinical_contract_id:
            try:
                from easyicu.clinical_contracts import load_clinical_contracts

                clinical_contract = load_clinical_contracts().get(
                    clinical_contract_id
                )
            except Exception:
                clinical_contract = None
            if clinical_contract is not None:
                clinical_definition = ClinicalDefinitionReference(
                    contract_id=clinical_contract.contract_id,
                    definition=clinical_contract.definition,
                    version=clinical_contract.version,
                    source_id=clinical_contract.source_id,
                    definition_time_anchor=(
                        clinical_contract.definition_time_anchor
                    ),
                    status=clinical_contract.status,
                    validation_status=clinical_contract.validation_status,
                    canonical_definition=clinical_contract.canonical_definition,
                    ascertainment_limitations=list(
                        clinical_contract.ascertainment_limitations
                    ),
                    database_conformance=dict(
                        clinical_contract.database_conformance
                    ),
                )
        temporal_resolution = meta.get("temporal_resolution")
        clinical_caveats = meta.get("clinical_caveats") or []
        missingness_semantics = meta.get("missingness_semantics")

    allowed = _allowed_aggregations(role, hint.kind)
    miss = _profile_missingness(series)
    fixed_window_trajectory = infer_fixed_window_trajectory_metadata(
        column_name=col,
        values=series,
        source_scale=hint.kind.value,
    )
    if fixed_window_trajectory is not None and temporal_resolution is None:
        temporal_resolution = (
            f"fixed {fixed_window_trajectory.window_width_hours:g}-hour windows "
            "on a relative time axis"
        )
    # Explicit degradation marker: the EasyICU concept-dictionary enrichment
    # was unavailable for this column (info is None). A user-supplied
    # description does not clear it — the owner metadata is still missing.
    enrichment_degraded = info is None

    return ConceptDescriptor(
        name=col,
        description=description,
        role=role,
        dtype=logical_dtype,
        unit=hint.unit,
        valid_range=list(hint.valid_range) if hint.valid_range else None,
        observed_domain=observed_domain_for_series(series),
        allowed_aggregations=allowed,
        aggregation_default=hint.aggregation_default,
        is_ordinal=hint.is_ordinal,
        ordinal_levels=list(hint.ordinal_levels) if hint.ordinal_levels else None,
        source_concept=source_concept,
        source_databases=source_databases,
        source_tables=source_tables,
        item_ids=item_ids,
        unit_normalization=unit_normalization,
        analysis_window=analysis_window,
        analysis_window_role=analysis_window_role,
        clinical_definition=clinical_definition,
        temporal_resolution=temporal_resolution,
        fixed_window_trajectory=fixed_window_trajectory,
        pitfalls=list(hint.pitfalls),
        clinical_caveats=clinical_caveats or list(hint.pitfalls),
        missingness_semantics=missingness_semantics,
        missingness=miss,
        concept_enrichment_degraded=enrichment_degraded,
    )


def _guess_id_columns(df: pd.DataFrame) -> List[str]:
    from easyicu.database_config import ID_COLUMNS

    # Raw planning catalogs use their database's own identifier spelling.
    # Read the source registry, including case, rather than a partial local
    # list that silently drops a source's analysis-unit coordinate.
    registered = {name.casefold() for columns in ID_COLUMNS.values() for name in columns}
    candidates = [
        c
        for c in df.columns
        if c.casefold() in registered | {
            "patient_id",
            "patient_stay_id",
        }
    ]
    return candidates[:3]


def _guess_time_columns(df: pd.DataFrame) -> List[str]:
    out: List[str] = []
    for c in df.columns:
        s = df[c]
        if "datetime" in str(s.dtype).lower() or "timestamp" in str(s.dtype).lower():
            out.append(c)
        elif c.lower() in {
            "intime",
            "outtime",
            "admittime",
            "dischtime",
            "deathtime",
            "charttime",
        }:
            out.append(c)
    return out


def _guess_outcome_columns(df: pd.DataFrame) -> List[str]:
    out: List[str] = []
    for c in df.columns:
        cl = c.lower()
        if cl in {
            "death",
            "death_icu",
            "death_hosp",
            "mortality",
            "los_icu",
            "los_hosp",
            "readmission",
            "readmit_30d",
        }:
            out.append(c)
        elif cl.startswith("outcome_"):
            out.append(c)
    return out


#: Outcome names that state their own mortality horizon.
_NAMED_HORIZON_OUTCOMES = {
    "death_28d": StatedHorizon(count=28, unit="day"),
    "mortality_28d": StatedHorizon(count=28, unit="day"),
    "death_30d": StatedHorizon(count=30, unit="day"),
    "mortality_30d": StatedHorizon(count=30, unit="day"),
}


def _stated_horizon_request(
    horizons: Sequence[StatedHorizon],
    outcome_name: Optional[str],
    setting: Optional[str] = None,
) -> Dict[str, Any]:
    """Mortality at a stated horizon, in the setting the question names if any.

    "48-hour in-hospital mortality" is neither whole-stay in-hospital
    mortality nor all-cause mortality at 48 hours, so a request naming a
    setting carries no horizon an all-cause endpoint could agree with.
    """

    noun = f"{setting} mortality" if setting else "mortality"
    label = " or ".join(f"{horizon.adjective} {noun}" for horizon in horizons)
    request: Dict[str, Any] = {
        "label": label,
        "description": f"Binary outcome flag operationalizing {label} for this analysis.",
        "source_concept": horizons[0].semantic_key,
        "horizons": tuple(horizons),
        "substitution_note": (
            "Do not silently substitute ICU, hospital, 28-day, or 30-day mortality "
            f"for one another when using '{outcome_name}'."
        ),
    }
    if setting:
        key = "icu" if setting == "ICU" else "hospital"
        request["source_concept"] = f"{key}_{horizons[0].semantic_key}"
        del request["horizons"]
    return request


def _within_prediction_window(
    semantics: Dict[str, Any], window: Sequence[StatedHorizon]
) -> Dict[str, Any]:
    """The endpoint a landmark prediction states, over its own window.

    「第 24、48、72 小时…预测之后 7 天内 ICU 死亡」 predicts ICU death within 7 days
    of each prediction time: the endpoint is ICU mortality, and the window is
    part of the request (``prediction_window``), so a plan predicting death at
    any later time does not answer it.
    """

    if not window:
        return semantics
    span = " or ".join(horizon.noun for horizon in window)
    # The window is the horizon, so an unspecified mortality lacks only its setting.
    label = (
        "mortality without a specified setting"
        if semantics["source_concept"] == "mortality_unspecified"
        else semantics["label"]
    )
    return {
        **semantics,
        "label": f"{label} within {span} after each prediction time",
        "prediction_window": tuple(window),
        "prediction_window_note": (
            f"Prediction window: the question predicts the event within {span} after "
            "each prediction time; each landmark's label is the event in [landmark, "
            f"landmark + {span}) with follow-up to the end of that window, never death "
            "at any later time."
        ),
    }


def _infer_outcome_semantics(
    *,
    research_question: str,
    outcome_name: Optional[str],
) -> Dict[str, Any]:
    question = (research_question or "").lower()
    # The setting the question asks death in ("ICU mortality", 「ICU 内死亡」,
    # "death in hospital"), read by the shared vocabulary owner; a setting
    # the question directly declines ("do not use ICU mortality") is not
    # requested, while later affirmative mentions keep their meaning.
    settings = stated_mortality_settings(research_question or "")
    outcome = (outcome_name or "").lower()
    # The horizons the question states for death or survival ("survival to
    # day 28", "one-year mortality"): a request names its horizon as well as
    # its endpoint.
    stated = stated_mortality_horizons(research_question)
    window: tuple[StatedHorizon, ...] = ()
    if stated:
        from ..planning.analysis_types import landmark_prediction_framing

        if landmark_prediction_framing(research_question or ""):
            # A dynamic prediction states the horizon that follows each of its
            # prediction times (「第 24、48、72 小时…预测之后 7 天内 ICU 死亡」):
            # the prediction's own target window, not a horizon counted from
            # ICU admission.  The endpoint it names is the setting's mortality,
            # and the window stays part of the request.
            window, stated = stated, ()
    # A mean survival time (「28 天内平均存活多少天」, "RMST") asks a
    # time-to-event endpoint, never a share of deaths by its horizon.
    from easyicu.outcome_availability import stated_mean_survival_mentions

    if any(
        term in question
        for term in ("survival", "time-to-event", "time to event", "cox", "hazard")
    ) or stated_mean_survival_mentions(research_question or "") or outcome in {
        "survival_time",
        "time_to_event",
        "event_time",
        "followup_time",
        "follow_up_time",
    }:
        return {
            "label": "time-to-event endpoint" + (
                " over " + " or ".join(horizon.noun for horizon in stated) if stated else ""
            ),
            "description": (
                "Outcome component for a time-to-event analysis; keep the event "
                "indicator, follow-up time, censoring rule and time zero explicit. "
                "Use a follow-up/event product only when its typed authority and "
                "declared semantics bind both fields to the analysis time origin. "
                "The shared data-foundation layer does not invent a censoring rule "
                "or derive an estimand-specific follow-up column from convenient "
                "source fields."
            ),
            "source_concept": "time_to_event_endpoint",
            "horizons": stated,
            "substitution_note": (
                "Do not substitute a binary event-rate, logistic model target, "
                "or unrelated follow-up horizon for this time-to-event endpoint."
            ),
        }
    if len(settings) > 1:
        # The question names both ICU and hospital death ("an ICU mortality
        # model predicting in-hospital death"): no one endpoint answers it, so
        # neither setting wins and any binding is a recorded conflict.
        return {
            "label": "both ICU and hospital mortality",
            "description": "The question names both ICU and hospital mortality.",
            "source_concept": "mortality_setting_conflict",
            "substitution_note": (
                "Do not silently substitute ICU, hospital, 28-day, or 30-day mortality "
                f"for one another when using '{outcome_name}'."
            ),
        }
    if stated:
        # A stated horizon is part of the request ("48-hour in-hospital
        # mortality", "in-hospital mortality within 48 hours"): whole-stay ICU
        # or hospital mortality is another endpoint, whichever setting the
        # question names.
        setting = (
            "ICU" if ICU_DEATH in settings
            else "in-hospital" if HOSPITAL_DEATH in settings
            else None
        )
        return _stated_horizon_request(stated, outcome_name, setting)
    # The setting the question states decides; the bound column's name only
    # when the question states none (a question asking hospital death bound to
    # ``icu_death`` requests hospital mortality, and so conflicts).
    if settings:
        icu, hospital = settings == (ICU_DEATH,), settings == (HOSPITAL_DEATH,)
    else:
        icu = outcome in {"death_icu", "icu_death", "icu_mortality"}
        hospital = outcome in {"death_hosp", "hospital_death", "hospital_mortality"}
    if icu:
        return _within_prediction_window({
            "label": "ICU mortality",
            "description": "Binary outcome flag operationalizing ICU mortality for this analysis.",
            "source_concept": "icu_mortality",
            "substitution_note": (
                "Do not silently substitute ICU, hospital, 28-day, or 30-day mortality "
                f"for one another when using '{outcome_name}'."
            ),
        }, window)
    if hospital:
        return _within_prediction_window({
            "label": "hospital mortality",
            "description": "Binary outcome flag operationalizing hospital mortality for this analysis.",
            "source_concept": "hospital_mortality",
            "substitution_note": (
                "Do not silently substitute ICU, hospital, 28-day, or 30-day mortality "
                f"for one another when using '{outcome_name}'."
            ),
        }, window)
    named = _NAMED_HORIZON_OUTCOMES.get(outcome)
    if named is not None:
        return _stated_horizon_request((named,), outcome_name)
    if outcome in {"death", "mortality"}:
        return _within_prediction_window({
            "label": "mortality without a specified setting or horizon",
            "description": "Binary mortality outcome flag; confirm whether this refers to ICU, hospital, or fixed-horizon mortality before interpretation.",
            "source_concept": "mortality_unspecified",
            "substitution_note": (
                "Do not silently substitute ICU, hospital, fixed-horizon, or "
                "analysis-specific mortality definitions without an explicit protocol."
            ),
        }, window)
    if any(
        term in question for term in ("length of stay", "los", "duration of stay")
    ) or outcome in {
        "los",
        "los_icu",
        "icu_los",
        "los_hosp",
        "hospital_los",
        "length_of_stay",
    }:
        return {
            "label": "length-of-stay outcome",
            "description": (
                "Continuous or count-like length-of-stay outcome; summarize and model "
                "it with methods appropriate for skewed non-binary endpoints."
            ),
            "source_concept": "length_of_stay",
            "substitution_note": (
                "Do not convert length of stay into a mortality/event-rate endpoint "
                "or silently binarize it without an explicit protocol."
            ),
        }
    if "readmission" in question or outcome in {
        "readmission",
        "readmit_30d",
        "readmission_30d",
    }:
        return {
            "label": "readmission outcome",
            "description": (
                "Readmission endpoint declared for this analysis; keep the horizon "
                "and event definition explicit before interpreting rates or models."
            ),
            "source_concept": "readmission",
            "substitution_note": (
                "Do not substitute mortality, length of stay, or another event "
                "definition for this declared readmission outcome."
            ),
        }
    if outcome:
        return {
            "label": "declared primary outcome",
            "description": (
                "Primary outcome column declared by the caller for this analysis; "
                "use the endpoint definition from the run context or case protocol."
            ),
            "source_concept": "declared_primary_outcome",
            "substitution_note": (
                "Do not replace this declared outcome with another endpoint, time "
                "horizon, or transformed target unless the plan explicitly says so."
            ),
        }
    return {}


def _descriptor_endpoint_semantic_key(descriptor: ConceptDescriptor) -> Optional[str]:
    """Project owner-issued concept metadata into one endpoint semantic key.

    The concept dictionary owns the clinical meaning of a materialized column.
    Natural-language question parsing may detect a requested endpoint, but it
    must never silently redefine an existing physical concept.  This compact
    projection lets the builder compare the two authorities without teaching
    the shared prompt any benchmark-specific variable names.
    """

    fixed = fixed_horizon_mortality_endpoint(str(descriptor.source_concept or ""))
    if fixed is not None:
        return f"mortality_{fixed.horizon_days}d"
    text = " ".join(
        [
            str(descriptor.source_concept or ""),
            str(descriptor.description or ""),
        ]
    ).lower()
    if any(token in text for token in ("icu mortality", "icu death", "icu死亡")):
        return "icu_mortality"
    if any(
        token in text
        for token in (
            "in hospital mortality",
            "in-hospital mortality",
            "hospital mortality",
            "hospital death",
            "院内死亡",
            "住院死亡",
        )
    ):
        return "hospital_mortality"
    horizons = stated_mortality_horizons(text)
    if horizons:
        return horizons[0].semantic_key
    if any(token in text for token in ("length of stay", "length-of-stay")):
        return "length_of_stay"
    if "readmission" in text:
        return "readmission"
    return None


def _paired_fixed_horizon_endpoint(
    target_outcome: str,
    descriptors: Sequence[ConceptDescriptor],
    stated: Sequence[StatedHorizon] = (),
) -> Any:
    """The fixed-horizon mortality endpoint whose paired follow-up is in context.

    Event status by day *h* with its follow-up time censored at *h* is a
    time-to-event endpoint, so a survival question requests no other
    definition of it, unless it states another horizon (``stated``): survival
    to day 28 is not the 90-day endpoint.  Without the paired follow-up it is
    only a binary flag.
    """

    # Named apart from the context's ``endpoint``: this reads the concept
    # vocabulary only and never fills the declared endpoint.
    horizon = fixed_horizon_mortality_endpoint(target_outcome)
    if horizon is None or not any(
        descriptor.name == horizon.followup_concept for descriptor in descriptors
    ):
        return None
    if stated and not any(item.admits(horizon.horizon_days) for item in stated):
        return None
    return horizon


def _stated_horizon_is_the_owners(semantics: Dict[str, Any], descriptor: ConceptDescriptor) -> bool:
    """Whether a mortality request states the owner's fixed horizon in other words.

    "1-year mortality" asks for the 365-day endpoint and "3-month mortality"
    for the 90-day one; the closed vocabulary owns the endpoint's horizon.
    """

    if semantics["source_concept"] == "time_to_event_endpoint":
        return False
    owner = fixed_horizon_mortality_endpoint(str(descriptor.source_concept or ""))
    return owner is not None and any(
        item.admits(owner.horizon_days) for item in semantics.get("horizons", ())
    )


def _enrich_target_outcome_descriptor(
    *,
    descriptors: Sequence[ConceptDescriptor],
    research_question: str,
    target_outcome: Optional[str],
) -> None:
    if not target_outcome:
        return
    semantics = _infer_outcome_semantics(
        research_question=research_question,
        outcome_name=target_outcome,
    )
    if not semantics:
        return
    for descriptor in descriptors:
        if descriptor.name != target_outcome:
            continue
        if descriptor.role != VariableRole.OUTCOME:
            descriptor.role = VariableRole.OUTCOME
        owner_semantic = _descriptor_endpoint_semantic_key(descriptor)
        requested_semantic = semantics["source_concept"]
        owner_metadata_present = bool(
            descriptor.source_concept
            and descriptor.description
            and owner_semantic is not None
        )
        if not owner_metadata_present and (
            descriptor.description is None
            or requested_semantic != "declared_primary_outcome"
        ):
            descriptor.description = semantics["description"]
        if not owner_metadata_present and (
            descriptor.source_concept is None
            or requested_semantic != "declared_primary_outcome"
        ):
            descriptor.source_concept = requested_semantic
        paired = (
            _paired_fixed_horizon_endpoint(target_outcome, descriptors, semantics["horizons"])
            if requested_semantic == "time_to_event_endpoint"
            else None
        )
        agrees = owner_semantic == requested_semantic or _stated_horizon_is_the_owners(
            semantics, descriptor
        )
        # A question that leaves mortality unspecified, or names no endpoint
        # at all (a bare declared column), requests no definition; neither can
        # conflict with the owner-issued one.
        if (
            owner_metadata_present
            and requested_semantic not in {"mortality_unspecified", "declared_primary_outcome"}
            and not agrees
            and paired is None
        ):
            explicit_note = (
                f"Endpoint-definition conflict: the research question requests "
                f"{semantics['label']}, but the owner-issued concept metadata for "
                f"'{target_outcome}' defines {descriptor.description!r}. Do not "
                "reinterpret or execute this endpoint until the physical concept "
                "and requested definition agree."
            )
        elif owner_metadata_present and paired is not None:
            explicit_note = (
                f"The research question requests a time-to-event endpoint; "
                f"'{target_outcome}' ({descriptor.description!r}) with its paired "
                f"follow-up '{paired.followup_concept}' is that endpoint, censored "
                f"at day {paired.horizon_days:g}."
            )
        elif owner_metadata_present and requested_semantic == "mortality_unspecified":
            explicit_note = (
                f"The research question leaves mortality setting and horizon "
                f"unspecified; '{target_outcome}' therefore retains its "
                f"owner-issued clinical definition ({descriptor.description!r})."
            )
        elif owner_metadata_present and requested_semantic == "declared_primary_outcome":
            explicit_note = (
                f"The research question names no endpoint definition; the declared "
                f"'{target_outcome}' retains its owner-issued clinical definition "
                f"({descriptor.description!r})."
            )
        elif owner_metadata_present:
            explicit_note = (
                f"For this analysis, '{target_outcome}' retains its owner-issued "
                f"clinical definition ({descriptor.description!r}), which agrees "
                f"with the requested {semantics['label']}."
            )
        else:
            explicit_note = (
                f"For this analysis, '{target_outcome}' is explicitly treated as "
                f"{semantics['label']} because that is what the research question asks for."
            )
        if explicit_note not in descriptor.clinical_caveats:
            descriptor.clinical_caveats.append(explicit_note)
        window_note = semantics.get("prediction_window_note")
        if window_note and window_note not in descriptor.clinical_caveats:
            descriptor.clinical_caveats.append(window_note)
        harmonization_note = semantics.get(
            "substitution_note",
            (
                "Do not replace this declared outcome with another endpoint, time "
                "horizon, or transformed target unless the plan explicitly says so."
            ),
        )
        if harmonization_note not in descriptor.cross_database_notes:
            descriptor.cross_database_notes.append(harmonization_note)
        break


# ---------------------------------------------------------------------------
# Naive context builder (T1.4 — ablation arm)
# ---------------------------------------------------------------------------


def build_naive_research_context(
    *,
    research_question: str,
    cohort: Union[pd.DataFrame, str, Path],
    cohort_name: str,
    database: str,
    inclusion_criteria: Optional[Sequence[str]] = None,
    exclusion_criteria: Optional[Sequence[str]] = None,
    target_outcome: Optional[str] = None,
    primary_exposure: Optional[str] = None,
    cross_database_validation: Optional[Sequence[str]] = None,
    id_columns: Optional[Sequence[str]] = None,
    time_columns: Optional[Sequence[str]] = None,
    outcome_columns: Optional[Sequence[str]] = None,
    concept_descriptions: Optional[Dict[str, str]] = None,
    time_windows: Optional[Sequence[TimeWindow]] = None,
    user_preferences: Optional[Union[UserPreferences, Dict[str, Any]]] = None,
    notes: Optional[str] = None,
) -> ResearchContext:
    """Hero-ablation "naive" builder.

    Emits the *minimum* viable context: every column gets only its
    name, dtype, and a single allowed aggregation ``ANY``. No
    ICU-specific role inference, no pitfalls, no missingness profile
    hints, no ordinal flags. This approximates what a generic
    analysis agent would synthesise from a CSV.

    The returned :class:`ResearchContext` is structurally identical to
    the ICU-aware one — same schema, same fields — so downstream code
    is unchanged. Only the *informational content* of the context is
    stripped, which is the variable T1.4 measures.
    """
    if isinstance(cohort, (str, Path)):
        cohort_path = str(Path(cohort).resolve())
        df = pd.read_parquet(cohort_path)
    else:
        cohort_path = None
        df = cohort
    if not isinstance(df, pd.DataFrame):
        raise TypeError("cohort must be a pandas DataFrame or a parquet path")

    id_cols = list(id_columns) if id_columns else _guess_id_columns(df)
    time_cols = list(time_columns) if time_columns else _guess_time_columns(df)
    out_cols = list(outcome_columns) if outcome_columns else _guess_outcome_columns(df)
    if (
        target_outcome
        and target_outcome in df.columns
        and target_outcome not in out_cols
    ):
        out_cols.append(target_outcome)

    granularity = resolve_cohort_granularity(frame=df, id_columns=id_cols)
    n_stays = int(len(df))
    cohort_desc = CohortDescriptor(
        cohort_name=cohort_name,
        database=database,
        n_patients=granularity.n_patients,
        n_stays=n_stays,
        inclusion_criteria=list(inclusion_criteria or []),
        exclusion_criteria=list(exclusion_criteria or []),
        id_columns=id_cols,
        time_columns=time_cols,
        outcome_columns=out_cols,
        requested_outcome_columns=(
            list(outcome_columns) if outcome_columns is not None else None
        ),
        provenance={
            **granularity.provenance(),
            **source_identity_provenance(user_preferences),
            **_planning_catalog_provenance(df),
        },
    )

    descriptors: List[ConceptDescriptor] = []
    for col in df.columns:
        # role = OTHER for everything except declared id / time / outcome.
        if col in id_cols:
            role = VariableRole.ID
        elif col in time_cols:
            role = VariableRole.TIME
        elif col in out_cols:
            role = VariableRole.OUTCOME
        else:
            role = VariableRole.OTHER
        descriptors.append(
            ConceptDescriptor(
                name=col,
                description=None,
                role=role,
                dtype=str(df[col].dtype),
                unit=None,
                valid_range=None,
                allowed_aggregations=[],
                aggregation_default=None,
                is_ordinal=False,
                ordinal_levels=None,
                source_concept=None,
                source_databases=[],
                pitfalls=[],
                missingness=None,
            )
        )
    _enrich_target_outcome_descriptor(
        descriptors=descriptors,
        research_question=research_question,
        target_outcome=target_outcome,
    )

    # Default windows are also stripped — a naive agent does not know
    # about "first_24h"; keep an empty list unless the caller passed one.
    windows = list(time_windows) if time_windows else []
    return ResearchContext(
        research_question=research_question,
        cohort=cohort_desc,
        variables=descriptors,
        time_windows=windows,
        target_outcome=target_outcome,
        primary_exposure=primary_exposure,
        cross_database_validation=list(cross_database_validation or []),
        cohort_parquet=cohort_path,
        user_preferences=None,
        notes=notes,
    )


def retrieve_context_variables(
    context: ResearchContext,
    *,
    query: str,
    top_k: int = 40,
) -> List[ConceptDescriptor]:
    """Return the most relevant concept descriptors for a question.

    O6 — long-context guard. This is deliberately dependency-free: it
    uses lexical overlap across variable name, description, role and
    pitfall text, with small boosts for target outcomes and explicitly
    question-mentioned variables. If a future install has an embedding
    index, it can replace this scorer without changing the pipeline
    contract.
    """
    if top_k <= 0 or top_k >= len(context.variables):
        return list(context.variables)
    q_tokens = _tokens(query or context.research_question)
    scored: List[Tuple[float, int, ConceptDescriptor]] = []
    for i, v in enumerate(context.variables):
        haystack = " ".join(
            [
                v.name,
                v.description or "",
                v.role.value,
                v.dtype,
                " ".join(v.pitfalls),
                v.missingness_semantics or "",
                " ".join(v.forbidden_transformations),
                " ".join(v.cross_database_notes),
            ]
        )
        v_tokens = _tokens(haystack)
        overlap = len(q_tokens & v_tokens)
        score = float(overlap)
        name_norm = re.sub(r"[^a-z0-9]+", "", v.name.lower())
        q_norm = re.sub(r"[^a-z0-9]+", "", (query or context.research_question).lower())
        if name_norm and name_norm in q_norm:
            score += 4.0
        if context.target_outcome and v.name == context.target_outcome:
            score += 3.0
        if context.primary_exposure and v.name == context.primary_exposure:
            score += 3.0
        if v.role in {
            VariableRole.OUTCOME,
            VariableRole.COMPOSITE_SCORE,
            VariableRole.ORDINAL_SCORE,
        }:
            score += 1.0
        if v.pitfalls:
            score += 0.5
        scored.append((score, -i, v))
    ranked = sorted(scored, key=lambda t: (t[0], t[1]), reverse=True)
    selected = [v for score, _, v in ranked[:top_k] if score > 0]
    if not selected:
        selected = [v for _, _, v in ranked[:top_k]]

    # Always preserve declared id/time/outcome columns even if the
    # natural-language query did not mention them.
    required = set(
        context.cohort.id_columns
        + context.cohort.time_columns
        + context.cohort.outcome_columns
    )
    if context.target_outcome:
        required.add(context.target_outcome)
    if context.primary_exposure:
        required.add(context.primary_exposure)
    from ..planning.baseline_requirements import baseline_requirement_projection

    for table in baseline_requirement_projection(context)["tables"]:
        for coordinate in (table["group_by"], *table["variables"]):
            required.update(coordinate["available_columns"])
    by_name = {v.name: v for v in context.variables}
    selected_names = {v.name for v in selected}
    for name in required:
        if name in by_name and name not in selected_names:
            selected.append(by_name[name])
            selected_names.add(name)
    return selected


def build_retrieved_research_context(
    context: ResearchContext,
    *,
    query: Optional[str] = None,
    top_k: Optional[int] = None,
) -> ResearchContext:
    """Return a prompt-sized context with only top-K variables.

    The full :class:`ResearchContext` should still be used by validators
    and manifest writing. This helper is for agent prompts only.
    """
    if top_k is None or top_k <= 0 or top_k >= len(context.variables):
        return context
    selected = retrieve_context_variables(
        context,
        query=query or context.research_question,
        top_k=top_k,
    )
    selected_names = ", ".join(v.name for v in selected)
    retrieval_note = (
        f"Context retrieval active: showing {len(selected)}/"
        f"{len(context.variables)} variables selected for this question. "
        f"Selected variables: {selected_names}."
    )
    notes = f"{context.notes}\n\n{retrieval_note}" if context.notes else retrieval_note
    projected = project_research_context_variables(context, selected)
    return projected.model_copy(update={"notes": notes})


def _tokens(text: str) -> set:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9_]+", text or "") if len(t) >= 2}


__all__ = [
    "build_research_context",
    "build_naive_research_context",
    "retrieve_context_variables",
    "build_retrieved_research_context",
]
