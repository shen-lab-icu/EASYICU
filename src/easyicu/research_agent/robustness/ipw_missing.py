"""Host-owned inverse-probability-of-selection weighting (IPW) missing-data sensitivity.

For association designs where the primary analysis is a complete-case fit of a
declared model (for example when the exposure is missing for a substantial share
of stays), a complete-case robustness refit merely restates the primary.  This
module implements a genuinely distinct, deterministic missing-data sensitivity
for the *same* declared primary model:

1. Define the complete-case selection indicator ``R = 1`` for rows complete on
   the primary model's declared exposure, outcome, covariates, and (when
   clustered) cluster group.
2. Fit a pre-specified logistic selection model ``P(R = 1 | C_pre)`` using ONLY
   the declared pre-exposure covariates (never the exposure or outcome), with
   the exact declared codings/levels from the verified primary model contract.
3. Construct stabilized inverse-probability-of-selection weights
   ``w_i = P(R = 1) / P(R = 1 | C_pre,i)`` on the complete rows, truncate at
   the locked percentiles (default 1st-99th), and report Kish effective sample
   size (ESS) and full weight diagnostics.
4. Refit the exact same declared primary model (logistic OR, modified-Poisson
   RR, or linear beta) with ``sample_weights=w`` and Huber-White / cluster
   sandwich covariance via :func:`robustness.estimators.fit_estimator`.

When the data do not support IPW (too few incomplete rows, no usable
pre-exposure covariates, perfect separation or non-convergence of the selection
model, ESS too small, outcome model non-convergence, or unsupported effect
scale such as Cox HR), raises :class:`IPWNotEstimableError` carrying a closed
``ROBUSTNESS_NOT_ESTIMABLE_REASONS`` code so the robustness replay owner
discloses it without blocking delivery of a valid primary.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts.dependence import (
    PatientGroupResolutionError,
    PlannedDependenceRequirement,
    resolve_patient_groups,
)
from ..contracts.model_terms import (
    ModelTermSpec,
    level_identity_class,
    level_spelling,
)
from ..contracts.model_tokens import (
    ASSOCIATION_GLM_BINOMIAL_ESTIMATOR,
    ASSOCIATION_LOGIT_ESTIMATOR,
    ASSOCIATION_OLS_ESTIMATOR,
    ASSOCIATION_RR_ESTIMATOR,
    canonical_association_method,
)
from ..planning.robustness_contract import RobustnessSpec
from .estimators import _logistic_separation, fit_estimator
from .panel import ROBUSTNESS_IDENTITY_COLUMNS, RobustnessPanelRow

IPW_MISSING_STRATEGY = "inverse_probability_weighting"
IPW_COMPLETE_CASE_SPEC_ID = "host_ipw_complete_case"
DEFAULT_IPW_TRUNCATE_QUANTILES: tuple[float, float] = (0.01, 0.99)
DEFAULT_IPW_MIN_INCOMPLETE_ROWS = 10
DEFAULT_IPW_MIN_COMPLETE_ROWS = 20
DEFAULT_IPW_SEED = 20260101
DEFAULT_IPW_MIN_ESS = 20.0
_MAX_ABS_SELECTION_COEF = 20.0
_MIN_SELECTION_PROB = 1e-4

_SUPPORTED_METHOD_TO_KIND = {
    ASSOCIATION_LOGIT_ESTIMATOR: ("logistic", "odds_ratio"),
    ASSOCIATION_GLM_BINOMIAL_ESTIMATOR: ("logistic", "odds_ratio"),
    ASSOCIATION_RR_ESTIMATOR: ("glm_poisson", "risk_ratio"),
    ASSOCIATION_OLS_ESTIMATOR: ("linear", "coefficient"),
    "logistic": ("logistic", "odds_ratio"),
    "glm_poisson": ("glm_poisson", "risk_ratio"),
    "linear": ("linear", "coefficient"),
}


class IPWNotEstimableError(ValueError):
    """Typed refusal when complete-case selection IPW cannot be estimated."""

    def __init__(
        self,
        reason_code: str,
        message: str,
        *,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.reason_code = str(reason_code)
        self.message = str(message)
        self.diagnostics = dict(diagnostics or {})
        super().__init__(f"{self.reason_code}: {self.message}")


@dataclass(frozen=True)
class _CompiledTermsFallback:
    design: Any
    exposure_columns: Tuple[str, ...]
    source_by_design_column: Mapping[str, str]


def _compile_terms_fallback(
    frame: Any,
    *,
    terms: Sequence[ModelTermSpec],
    exposure: Optional[str],
) -> _CompiledTermsFallback:
    """Compile declared ModelTermSpecs without importing execution.model_matrix."""

    import pandas as pd

    design = pd.DataFrame(index=frame.index)
    source_by_col: Dict[str, str] = {}
    exposure_cols: List[str] = []
    for raw in terms:
        term = raw if isinstance(raw, ModelTermSpec) else ModelTermSpec.model_validate(raw)
        if term.name not in frame.columns:
            raise ValueError(f"declared model term column {term.name!r} is absent")
        series = frame[term.name]
        generated: List[str] = []
        if term.coding == "continuous":
            numeric = pd.to_numeric(series, errors="coerce")
            if bool((series.notna() & numeric.isna()).any()):
                raise ValueError(f"continuous term {term.name!r} has non-numeric values")
            finite = numeric.dropna().map(lambda v: math.isfinite(float(v)))
            if not bool(finite.all()):
                raise ValueError(f"continuous term {term.name!r} has non-finite values")
            design[term.name] = numeric.astype(float)
            generated = [term.name]
        else:
            values = series.astype("object").where(series.notna(), None)
            keys = values.map(level_spelling)
            classes_by_spelling: Dict[str, set] = {}
            for raw_val in values.unique().tolist():
                spelling = level_spelling(raw_val)
                if spelling:
                    classes_by_spelling.setdefault(spelling, set()).add(
                        level_identity_class(raw_val)
                    )
            if any(len(c) > 1 for c in classes_by_spelling.values()):
                raise ValueError(f"ambiguous level identity in {term.name!r}")
            observed = {v for v in keys.unique().tolist() if v}
            declared = set(term.levels or ())
            if observed - declared or declared - observed:
                raise ValueError(
                    f"observed levels of {term.name!r} do not match declared levels"
                )
            if term.coding == "ordinal_linear":
                mapping = {lvl: float(i) for i, lvl in enumerate(term.levels or ())}
                encoded = keys.map(mapping).mask(keys.eq(""))
                design[term.name] = encoded.astype(float)
                generated = [term.name]
            else:
                unobserved = keys.eq("")
                for level in term.contrast_levels:
                    col_name = f"{term.name}__is_{level}"
                    design[col_name] = (keys == level).astype(float).mask(unobserved)
                    generated.append(col_name)
        for col in generated:
            source_by_col[col] = term.name
        if exposure is not None and term.role == "exposure":
            exposure_cols.extend(generated)
    return _CompiledTermsFallback(
        design=design,
        exposure_columns=tuple(exposure_cols),
        source_by_design_column=source_by_col,
    )


def _resolve_estimator_kind(
    primary_contract: Mapping[str, Any],
    primary_summary: Mapping[str, Any],
) -> Tuple[str, str]:
    """Resolve (estimator_kind, effect_scale) strictly from the primary contract."""

    candidates = [
        str(primary_summary.get("estimator_kind") or "").strip(),
        str(primary_contract.get("method_family") or "").strip(),
        str(primary_contract.get("fit_method") or "").strip(),
    ]
    for raw in candidates:
        if not raw:
            continue
        if raw in _SUPPORTED_METHOD_TO_KIND:
            return _SUPPORTED_METHOD_TO_KIND[raw]
        canonical = canonical_association_method(raw)
        if canonical in _SUPPORTED_METHOD_TO_KIND:
            return _SUPPORTED_METHOD_TO_KIND[canonical]
    raise IPWNotEstimableError(
        "ipw_effect_scale_not_supported",
        "Primary model family/effect scale is not supported for deterministic IPW "
        f"refit (method_family={primary_contract.get('method_family')!r}, "
        f"fit_method={primary_contract.get('fit_method')!r}).",
    )


def _parse_truncate_quantiles(override: Mapping[str, Any]) -> Tuple[float, float]:
    raw = override.get("truncate_quantiles")
    if raw is None:
        return DEFAULT_IPW_TRUNCATE_QUANTILES
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            "truncate_quantiles must be a two-element [low, high] quantile pair.",
        )
    q_low, q_high = float(raw[0]), float(raw[1])
    if not (
        math.isfinite(q_low)
        and math.isfinite(q_high)
        and 0.0 <= q_low < q_high <= 1.0
    ):
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            f"truncate_quantiles must satisfy 0 <= low < high <= 1; got {(q_low, q_high)!r}.",
        )
    return q_low, q_high


def _select_usable_selection_terms(
    frame: Any,
    *,
    complete_mask: Any,
    candidate_terms: Sequence[ModelTermSpec],
    min_incomplete_rows: int,
    min_complete_rows: int,
) -> Tuple[List[ModelTermSpec], Any]:
    """Select declared pre-exposure covariates observed on enough incomplete rows."""

    if not candidate_terms:
        raise IPWNotEstimableError(
            "ipw_selection_covariates_unavailable",
            "No declared pre-exposure covariates are available for the IPW selection model.",
        )

    def _valid_mask(terms: Sequence[ModelTermSpec]):
        cols = [term.name for term in terms]
        obs = frame[cols].notna().all(axis=1)
        n_comp = int((obs & complete_mask).sum())
        n_inc = int((obs & ~complete_mask).sum())
        return obs, n_comp, n_inc

    obs_all, n_comp_all, n_inc_all = _valid_mask(candidate_terms)
    if n_inc_all >= min_incomplete_rows and n_comp_all >= min_complete_rows:
        return list(candidate_terms), obs_all

    # If some declared covariates are themselves missing on incomplete rows,
    # retain only those pre-exposure covariates observed on all incomplete rows.
    fully_obs_on_incomplete = [
        term
        for term in candidate_terms
        if not bool(frame.loc[~complete_mask, term.name].isna().any())
    ]
    if fully_obs_on_incomplete:
        obs_sub, n_comp_sub, n_inc_sub = _valid_mask(fully_obs_on_incomplete)
        if n_inc_sub >= min_incomplete_rows and n_comp_sub >= min_complete_rows:
            return fully_obs_on_incomplete, obs_sub

    # Otherwise greedily retain covariates that preserve >= min_incomplete_rows.
    kept: List[ModelTermSpec] = []
    for term in candidate_terms:
        trial = [*kept, term]
        _, n_comp_t, n_inc_t = _valid_mask(trial)
        if n_inc_t >= min_incomplete_rows and n_comp_t >= min_complete_rows:
            kept = trial
    if kept:
        obs_kept, _, _ = _valid_mask(kept)
        return kept, obs_kept

    raise IPWNotEstimableError(
        "ipw_selection_covariates_unavailable",
        "No declared pre-exposure covariates have enough observed incomplete rows "
        f"(need >= {min_incomplete_rows}) to estimate selection probabilities.",
        diagnostics={
            "n_cohort": int(len(frame)),
            "n_complete": int(complete_mask.sum()),
            "n_incomplete": int((~complete_mask).sum()),
            "candidate_covariates": [term.name for term in candidate_terms],
        },
    )


def compute_selection_ipw(
    frame: Any,
    *,
    complete_mask: Any,
    selection_terms: Sequence[ModelTermSpec],
    stabilized: bool = True,
    truncate_quantiles: Tuple[float, float] = DEFAULT_IPW_TRUNCATE_QUANTILES,
    min_incomplete_rows: int = DEFAULT_IPW_MIN_INCOMPLETE_ROWS,
    min_complete_rows: int = DEFAULT_IPW_MIN_COMPLETE_ROWS,
    compile_terms_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Estimate stabilized, truncated complete-case selection weights and diagnostics."""

    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import (
        ConvergenceWarning,
        PerfectSeparationError,
        PerfectSeparationWarning,
    )

    n_cohort = int(len(frame))
    n_complete_total = int(complete_mask.sum())
    n_incomplete_total = int((~complete_mask).sum())
    base_diag = {
        "strategy": IPW_MISSING_STRATEGY,
        "n_cohort": n_cohort,
        "n_complete": n_complete_total,
        "n_incomplete": n_incomplete_total,
        "missing_fraction": float(n_incomplete_total / max(n_cohort, 1)),
    }
    if n_incomplete_total < min_incomplete_rows or n_complete_total < min_complete_rows:
        raise IPWNotEstimableError(
            "ipw_insufficient_incomplete_rows",
            f"IPW requires at least {min_incomplete_rows} incomplete rows and "
            f"{min_complete_rows} complete rows; observed {n_incomplete_total} "
            f"incomplete and {n_complete_total} complete of {n_cohort} stays.",
            diagnostics=base_diag,
        )

    used_terms, sel_obs_mask = _select_usable_selection_terms(
        frame,
        complete_mask=complete_mask,
        candidate_terms=selection_terms,
        min_incomplete_rows=min_incomplete_rows,
        min_complete_rows=min_complete_rows,
    )
    sel_frame = frame.loc[sel_obs_mask]
    r_sel = complete_mask.loc[sel_frame.index].astype(float)

    compiler = compile_terms_fn or _compile_terms_fallback
    try:
        compiled_sel = compiler(sel_frame, terms=used_terms, exposure=None)
    except Exception as exc:
        raise IPWNotEstimableError(
            "ipw_selection_covariates_unavailable",
            f"Selection covariates could not be compiled with declared codings: {exc}",
            diagnostics={
                **base_diag,
                "selection_covariates": [term.name for term in used_terms],
            },
        ) from exc

    x_sel = sm.add_constant(compiled_sel.design.astype(float), has_constant="add")
    n_sel = int(len(x_sel))
    n_sel_inc = int((r_sel == 0.0).sum())
    n_sel_comp = int((r_sel == 1.0).sum())
    if n_sel <= x_sel.shape[1] + 2 or n_sel_inc < min_incomplete_rows or n_sel_comp < min_complete_rows:
        raise IPWNotEstimableError(
            "ipw_insufficient_incomplete_rows",
            "Selection sample has too few rows relative to selection covariates.",
            diagnostics={
                **base_diag,
                "n_selection_sample": n_sel,
                "n_incomplete_in_selection_sample": n_sel_inc,
                "selection_covariates": [term.name for term in used_terms],
            },
        )

    x_np = x_sel.to_numpy(dtype=float)
    if not np.isfinite(x_np).all() or int(np.linalg.matrix_rank(x_np)) < x_np.shape[1]:
        raise IPWNotEstimableError(
            "ipw_selection_model_separation",
            "Selection model design is rank-deficient or non-finite.",
            diagnostics={
                **base_diag,
                "selection_covariates": [term.name for term in used_terms],
            },
        )

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sel_fit = sm.Logit(r_sel, x_sel).fit(disp=False, maxiter=100)
    except (PerfectSeparationError, np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
        raise IPWNotEstimableError(
            "ipw_selection_model_separation",
            f"Selection logistic model failed due to separation or singularity: {exc}",
            diagnostics={
                **base_diag,
                "selection_covariates": [term.name for term in used_terms],
            },
        ) from exc

    sep_warning = any(
        issubclass(item.category, (PerfectSeparationWarning, ConvergenceWarning))
        for item in caught
    )
    converged = bool(getattr(sel_fit, "mle_retvals", {}).get("converged", True))
    separated, sep_note = _logistic_separation(sel_fit)
    params = np.asarray(sel_fit.params, dtype=float)
    try:
        cov = np.asarray(sel_fit.cov_params(), dtype=float)
    except Exception:
        cov = np.asarray([float("nan")])
    if (
        not converged
        or separated
        or sep_warning
        or not np.isfinite(params).all()
        or not np.isfinite(cov).all()
        or float(np.max(np.abs(params))) > _MAX_ABS_SELECTION_COEF
    ):
        raise IPWNotEstimableError(
            "ipw_selection_model_separation",
            "Selection logistic model exhibited (quasi-)separation or failed to converge"
            + (f" ({sep_note})" if sep_note else "")
            + ".",
            diagnostics={
                **base_diag,
                "selection_covariates": [term.name for term in used_terms],
                "selection_model_converged": converged,
                "separation_detected": bool(separated or sep_warning),
            },
        )

    p_all = pd.Series(
        np.asarray(sel_fit.predict(x_sel), dtype=float),
        index=sel_frame.index,
        dtype=float,
    )
    complete_index = frame.index[complete_mask]
    if not complete_index.isin(p_all.index).all():
        raise IPWNotEstimableError(
            "ipw_selection_covariates_unavailable",
            "Selection model did not cover every complete-case row.",
            diagnostics=base_diag,
        )
    p_complete = p_all.loc[complete_index].to_numpy(dtype=float)
    if (
        not np.isfinite(p_complete).all()
        or float(np.min(p_complete)) <= _MIN_SELECTION_PROB
    ):
        raise IPWNotEstimableError(
            "ipw_selection_model_separation",
            "Selection probabilities approached zero on complete rows (positivity violation).",
            diagnostics={
                **base_diag,
                "selection_covariates": [term.name for term in used_terms],
                "selection_prob_min": float(np.min(p_complete)) if len(p_complete) else None,
            },
        )

    marginal_p = float(r_sel.mean())
    raw_weights = (marginal_p / p_complete) if stabilized else (1.0 / p_complete)
    if not np.isfinite(raw_weights).all() or (raw_weights <= 0.0).any():
        raise IPWNotEstimableError(
            "ipw_selection_model_separation",
            "Selection weights were non-finite or non-positive.",
            diagnostics=base_diag,
        )

    q_low, q_high = truncate_quantiles
    low_bound = float(np.quantile(raw_weights, q_low))
    high_bound = float(np.quantile(raw_weights, q_high))
    n_truncated_low = int(np.sum(raw_weights < low_bound))
    n_truncated_high = int(np.sum(raw_weights > high_bound))
    weights = np.clip(raw_weights, low_bound, high_bound)
    w_sum = float(np.sum(weights))
    w_sq_sum = float(np.sum(weights * weights))
    ess = float((w_sum * w_sum) / w_sq_sum) if w_sq_sum > 0.0 else 0.0
    ess_fraction = float(ess / len(weights)) if len(weights) else 0.0
    pseudo_r2_raw = getattr(sel_fit, "prsquared", None)
    pseudo_r2 = (
        float(pseudo_r2_raw)
        if pseudo_r2_raw is not None and math.isfinite(float(pseudo_r2_raw))
        else None
    )

    diagnostics = {
        **base_diag,
        "n_selection_sample": n_sel,
        "n_incomplete_in_selection_sample": n_sel_inc,
        "selection_covariates": [term.name for term in used_terms],
        "selection_model": "logistic",
        "selection_model_converged": True,
        "selection_model_pseudo_r2": pseudo_r2,
        "selection_prob_min": float(np.min(p_complete)),
        "selection_prob_p50": float(np.quantile(p_complete, 0.5)),
        "selection_prob_max": float(np.max(p_complete)),
        "marginal_complete_prob": marginal_p,
        "stabilized": bool(stabilized),
        "truncate_quantiles": [float(q_low), float(q_high)],
        "truncation_bounds": [low_bound, high_bound],
        "n_truncated_low": n_truncated_low,
        "n_truncated_high": n_truncated_high,
        "weight_min": float(np.min(weights)),
        "weight_p01": float(np.quantile(weights, 0.01)),
        "weight_p50": float(np.quantile(weights, 0.50)),
        "weight_p99": float(np.quantile(weights, 0.99)),
        "weight_max": float(np.max(weights)),
        "weight_mean": float(np.mean(weights)),
        "weight_sd": float(np.std(weights, ddof=0)),
        "effective_sample_size": ess,
        "ess_fraction": ess_fraction,
    }
    return pd.Series(weights, index=complete_index, dtype=float), diagnostics


def _resolve_cluster_groups(
    frame: Any,
    dependence_raw: Any,
) -> Tuple[Any, str]:
    if dependence_raw is None:
        return None, "sandwich_robust"
    try:
        dependence = (
            dependence_raw
            if isinstance(dependence_raw, PlannedDependenceRequirement)
            else PlannedDependenceRequirement.model_validate(dependence_raw)
        )
    except ValueError as exc:
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            f"Primary dependence declaration is invalid: {exc}",
        ) from exc
    source = dependence.group_source
    if source not in frame.columns:
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            f"Declared cluster group source {source!r} is absent from the cohort.",
        )
    series = frame[source]
    if bool(series.isna().any()):
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            f"Declared cluster group source {source!r} contains missing values.",
        )
    try:
        resolved = resolve_patient_groups(
            series.astype("object").tolist(),
            requirement=dependence,
        )
    except PatientGroupResolutionError as exc:
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged", str(exc)
        ) from exc
    groups = series.astype("object").copy()
    groups.iloc[:] = list(resolved.groups)
    return groups, "cluster_robust"


def fit_ipw_complete_case_sensitivity(
    *,
    spec: RobustnessSpec,
    source: Mapping[str, Any],
    primary_data: Any,
    compile_terms_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Execute host-owned stabilized IPW refit of the verified primary model."""

    primary_contract = source.get("primary_contract")
    primary_summary = source.get("summary") or {}
    if not isinstance(primary_contract, Mapping):
        raise IPWNotEstimableError(
            "ipw_effect_scale_not_supported",
            "Verified primary model contract is unavailable for IPW refit.",
        )

    estimator_kind, effect_scale = _resolve_estimator_kind(
        primary_contract, primary_summary
    )
    raw_terms = primary_contract.get("model_terms") or primary_summary.get("model_terms")
    if not isinstance(raw_terms, Sequence) or isinstance(raw_terms, (str, bytes)) or not raw_terms:
        raise IPWNotEstimableError(
            "ipw_effect_scale_not_supported",
            "Primary model contract does not declare typed model_terms for exact IPW refit.",
        )
    try:
        parsed_terms = [
            item if isinstance(item, ModelTermSpec) else ModelTermSpec.model_validate(item)
            for item in raw_terms
        ]
    except Exception as exc:
        raise IPWNotEstimableError(
            "ipw_effect_scale_not_supported",
            f"Primary model_terms could not be validated: {exc}",
        ) from exc

    exposure = str(primary_contract.get("exposure_source") or "").strip()
    exposure_expression = str(primary_contract.get("exposure_expression") or "").strip()
    outcome = str(
        primary_contract.get("outcome") or primary_summary.get("outcome") or ""
    ).strip()
    if not exposure or not outcome:
        raise IPWNotEstimableError(
            "ipw_effect_scale_not_supported",
            "Primary model contract lacks declared exposure_source or outcome.",
        )

    model_cols = list(dict.fromkeys([outcome, *(term.name for term in parsed_terms)]))
    missing_cols = [col for col in model_cols if col not in primary_data.columns]
    if missing_cols:
        raise IPWNotEstimableError(
            "ipw_selection_covariates_unavailable",
            "Declared primary model column(s) absent from cohort: "
            + ", ".join(missing_cols),
        )

    dependence_raw = primary_contract.get("dependence")
    dependence_col = (
        str(dependence_raw.get("group_source") or "").strip()
        if isinstance(dependence_raw, Mapping)
        else ""
    )
    complete_cols = list(
        dict.fromkeys([*model_cols, *([dependence_col] if dependence_col else [])])
    )
    complete_mask = primary_data[complete_cols].notna().all(axis=1)

    override = dict(spec.missing_override or {})
    stabilized = bool(override.get("stabilized", True))
    truncate_quantiles = _parse_truncate_quantiles(override)
    min_incomplete_rows = int(
        override.get("min_incomplete_rows") or DEFAULT_IPW_MIN_INCOMPLETE_ROWS
    )

    covariate_terms = [term for term in parsed_terms if term.role == "covariate"]
    declared_sel_covs = override.get("selection_covariates")
    if isinstance(declared_sel_covs, (list, tuple)) and declared_sel_covs:
        cov_by_name = {term.name: term for term in covariate_terms}
        invalid_sel = [
            str(name) for name in declared_sel_covs if str(name) not in cov_by_name
        ]
        if invalid_sel:
            raise IPWNotEstimableError(
                "ipw_selection_covariates_unavailable",
                "Locked IPW selection_covariates must be declared pre-exposure "
                "covariates of the primary model; invalid: "
                + ", ".join(invalid_sel),
            )
        selection_terms = [cov_by_name[str(name)] for name in declared_sel_covs]
    else:
        selection_terms = covariate_terms

    weights_series, diagnostics = compute_selection_ipw(
        primary_data,
        complete_mask=complete_mask,
        selection_terms=selection_terms,
        stabilized=stabilized,
        truncate_quantiles=truncate_quantiles,
        min_incomplete_rows=min_incomplete_rows,
        compile_terms_fn=compile_terms_fn,
    )

    complete_frame = primary_data.loc[weights_series.index].copy()
    compiler = compile_terms_fn or _compile_terms_fallback
    try:
        compiled = compiler(complete_frame, terms=parsed_terms, exposure=exposure)
    except Exception as exc:
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            f"Primary model terms could not be compiled on complete rows: {exc}",
            diagnostics=diagnostics,
        ) from exc

    min_ess = max(DEFAULT_IPW_MIN_ESS, float(compiled.design.shape[1] + 3))
    if diagnostics["effective_sample_size"] < min_ess:
        raise IPWNotEstimableError(
            "ipw_effective_sample_size_too_small",
            f"IPW effective sample size ({diagnostics['effective_sample_size']:.1f}) "
            f"is below the minimum required ({min_ess:.1f}).",
            diagnostics=diagnostics,
        )

    if exposure_expression and exposure_expression in compiled.design.columns:
        focal_term = exposure_expression
    elif len(compiled.exposure_columns) == 1:
        focal_term = compiled.exposure_columns[0]
    else:
        raise IPWNotEstimableError(
            "ipw_effect_scale_not_supported",
            f"Declared primary exposure term {exposure_expression!r} is absent from design.",
            diagnostics=diagnostics,
        )

    cluster_groups, variance_estimator = _resolve_cluster_groups(
        complete_frame, dependence_raw
    )
    fit = fit_estimator(
        cohort=None,
        X=compiled.design,
        y=complete_frame.loc[compiled.design.index, outcome],
        kind=estimator_kind,
        term=focal_term,
        source_by_design_column=compiled.source_by_design_column,
        variance_estimator=variance_estimator,
        cluster_groups=(
            cluster_groups.loc[compiled.design.index]
            if cluster_groups is not None
            else None
        ),
        sample_weights=weights_series.loc[compiled.design.index],
    )
    if (
        not fit.converged
        or fit.separation_detected
        or fit.point_estimate is None
        or fit.ci_low is None
        or fit.ci_high is None
        or not all(
            math.isfinite(float(v))
            for v in (fit.point_estimate, fit.ci_low, fit.ci_high)
        )
    ):
        raise IPWNotEstimableError(
            "ipw_outcome_model_not_converged",
            f"Weighted outcome model failed: {fit.notes or 'did not converge'}",
            diagnostics=diagnostics,
        )

    primary_model_id = str(primary_contract.get("model_id") or "primary").strip()
    variant_model_id = f"{primary_model_id}__{spec.spec_id}"
    adjustment_set = {term.name for term in covariate_terms}
    contrast_cols = set(compiled.exposure_columns)
    coefficient_rows: List[Dict[str, Any]] = []
    for term in fit.terms:
        source_var = str(term.source_variable)
        if term.term == "const":
            role = "intercept"
        elif source_var == exposure or str(term.term) in contrast_cols:
            role = "exposure"
            source_var = exposure
        elif source_var in adjustment_set:
            role = "adjustment"
        else:
            role = "adjustment"
        coefficient_rows.append(
            {
                "spec_id": spec.spec_id,
                "model_id": variant_model_id,
                "source_model_id": primary_model_id,
                "term": str(term.term),
                "term_role": role,
                "source_variable": source_var,
                "estimate": term.estimate,
                "ci_low": term.ci_low,
                "ci_high": term.ci_high,
                "standard_error": term.se,
                "effect_scale": effect_scale,
                "analysis_set": "ipw_complete_case",
                "analysis_role": "sensitivity",
                "replay_mode": "deterministic_ipw_missingness",
            }
        )

    contract: Dict[str, Any] = {
        "spec_id": spec.spec_id,
        "model_id": variant_model_id,
        "source_model_id": primary_model_id,
        "requirement_id": primary_contract.get("requirement_id"),
        "outcome": outcome,
        "outcome_type": primary_contract.get("outcome_type")
        or ("continuous" if estimator_kind == "linear" else "binary"),
        "method_family": primary_contract.get("method_family") or estimator_kind,
        "exposure_source": exposure,
        "exposure_expression": focal_term,
        "exposure_role": "primary",
        "analysis_role": "sensitivity",
        "analysis_set": "ipw_complete_case",
        "baseline_missing_policy": IPW_MISSING_STRATEGY,
        "n": int(fit.n),
        "event_n": fit.n_events,
        "fit_status": "fitted",
        "converged": True,
        "separation_detected": bool(fit.separation_detected),
        "penalized": False,
        "fit_method": f"{primary_contract.get('fit_method') or estimator_kind}_ipw",
        "replay_mode": "deterministic_ipw_missingness",
        "variance_estimator": fit.variance_estimator,
        "cluster_count": fit.cluster_count,
        "model_terms": primary_contract.get("model_terms"),
        "dependence": dependence_raw,
        "missing_override": dict(override),
        "ipw_diagnostics": diagnostics,
    }
    for key in ROBUSTNESS_IDENTITY_COLUMNS:
        if key not in contract and primary_contract.get(key) is not None:
            contract[key] = primary_contract[key]

    q_lo, q_hi = diagnostics["truncate_quantiles"]
    notes = (
        "Stabilized inverse-probability-of-selection weighted refit of the "
        f"declared primary model (selection_covariates={','.join(diagnostics['selection_covariates'])}; "
        f"n_complete={diagnostics['n_complete']}/{diagnostics['n_cohort']}; "
        f"ESS={diagnostics['effective_sample_size']:.1f}; "
        f"weights=[{diagnostics['weight_min']:.2f}, {diagnostics['weight_max']:.2f}], "
        f"truncated at {q_lo:.0%}-{q_hi:.0%}; variance={fit.variance_estimator})."
    )
    row = RobustnessPanelRow(
        spec_id=spec.spec_id,
        axis=spec.axis,
        n=int(fit.n),
        point_estimate=float(fit.point_estimate),
        ci_low=float(fit.ci_low),
        ci_high=float(fit.ci_high),
        se=fit.se,
        evidence_id="model_replay_index",
        converged=True,
        notes=notes,
        independent_variant=True,
    )
    index = {
        "spec_id": spec.spec_id,
        "axis": spec.axis,
        "mode": "deterministic_ipw_missingness",
        "source_step_id": source.get("step_id"),
        "source_script_sha256": source.get("script_sha256"),
        "input_n": diagnostics["n_cohort"],
        "modeled_n": int(fit.n),
        "effective_sample_size": diagnostics["effective_sample_size"],
        "status": "ok",
        "error": None,
        "ipw_diagnostics": diagnostics,
    }
    return {
        "row": row,
        "contract": contract,
        "coefficient_rows": coefficient_rows,
        "index": index,
        "diagnostics": diagnostics,
    }


__all__ = [
    "DEFAULT_IPW_MIN_COMPLETE_ROWS",
    "DEFAULT_IPW_MIN_ESS",
    "DEFAULT_IPW_MIN_INCOMPLETE_ROWS",
    "DEFAULT_IPW_SEED",
    "DEFAULT_IPW_TRUNCATE_QUANTILES",
    "IPW_COMPLETE_CASE_SPEC_ID",
    "IPW_MISSING_STRATEGY",
    "IPWNotEstimableError",
    "compute_selection_ipw",
    "fit_ipw_complete_case_sensitivity",
]
