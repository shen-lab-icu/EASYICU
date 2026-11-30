"""RCS, marginal risk (OR->RR/RD), and patient-clustered GLM."""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, StringConstraints, model_validator
from pydantic.json_schema import WithJsonSchema
from scipy.special import expit
from scipy.stats import chi2, norm

_SC = StringConstraints(min_length=1, max_length=128, strip_whitespace=True)
_JS = WithJsonSchema({"type": ["string", "null"]})
OptCol = Annotated[Annotated[str, _SC] | None, _JS]
_GRID, _Z = (0.10, 0.25, 0.75, 0.90), float(norm.ppf(0.975))


class RcsMixin(BaseModel):
    rcs: OptCol = Field(default_factory=lambda: None)
    rcs_knots: Literal[3, 4, 5] = Field(default_factory=lambda: 4)

    @model_validator(mode="after")
    def _val_dx8b(self):
        if self.rcs is None and "rcs_knots" in self.model_fields_set:
            raise ValueError("rcs_knots requires rcs.")
        if self.rcs is not None and self.rcs not in self.covariates:
            raise ValueError("rcs must be one of covariates.")
        m = getattr(self, "marginal_exposure", None)
        if m and (m not in self.covariates or m == self.rcs):
            raise ValueError("marginal_exposure must be a non-RCS covariate.")
        return self


def _basis(x, t):
    tk, tk1, sc = t[-1], t[-2], (t[-1] - t[0]) ** 2
    cols = [np.asarray(x, float)]
    for tj in t[:-2]:
        u = np.maximum(x - tj, 0.0) ** 3
        u -= np.maximum(x - tk1, 0.0) ** 3 * ((tk - tj) / (tk - tk1))
        u += np.maximum(x - tk, 0.0) ** 3 * ((tk1 - tj) / (tk - tk1))
        cols.append(u / sc)
    return np.column_stack(cols)


def expand_rcs(rows, col, k, covs):
    from . import tools_methods as tm

    x = rows[col].to_numpy(float)
    q = (0.1, 0.5, 0.9) if k == 3 else tuple(np.linspace(0.05, 0.95, k))
    t = np.quantile(x, q)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise tm._MethodError("RCS exposure needs distinct quantile knots.")
    nl = [f"{col}_rcs_{j}" for j in range(1, k - 1)]
    if any(c in rows.columns or c in covs for c in nl):
        raise tm._MethodError("RCS basis column collides with an existing column.")
    out = rows.assign(**dict(zip(nl, _basis(x, t)[:, 1:].T, strict=True)))
    exp = [c for s in covs for c in ([s, *nl] if s == col else [s])]
    return out, exp, (col, t, q, [col, *nl], x)


def rcs_outputs(tm, params, cov, info, meas, meth, n, ev):
    col, t, qs, cols, x = info
    b, v = params.loc[cols].to_numpy(float), cov.loc[cols, cols].to_numpy(float)

    def wald(bv, vv):
        try:
            s = float(bv @ np.linalg.solve(vv, bv))
        except np.linalg.LinAlgError:
            raise tm._MethodError("Singular spline covariance.") from None
        ok = np.isfinite(bv).all() and np.isfinite(vv).all() and math.isfinite(s)
        if not ok or s < -1e-10:
            raise tm._MethodError("Invalid spline Wald inference.")
        s = max(0.0, s)
        return s, len(bv), float(chi2.sf(s, len(bv)))

    ns, ndf, npv = wald(b[1:], v[1:, 1:])
    as_, _, apv = wald(b, v)
    ref, ratio = float(np.median(x)), meas in {"OR", "HR"}
    gx = np.quantile(x, _GRID)
    d = _basis(gx, t) - _basis(np.array([ref]), t)[0]
    eta, var = d @ b, np.einsum("ij,jk,ik->i", d, v, d)
    if not (np.isfinite(eta).all() and np.isfinite(var).all()) or np.any(var < -1e-12):
        raise tm._MethodError("Nonfinite spline contrast.")
    se = np.sqrt(np.maximum(var, 0.0))
    lo, hi = eta - _Z * se, eta + _Z * se
    est, lo, hi = (np.exp(eta), np.exp(lo), np.exp(hi)) if ratio else (eta, lo, hi)
    ests, base = [], dict(measure=meas, method=meth, n=n, events=ev)
    for q, xv, e, l_, h_, s, et in zip(_GRID, gx, est, lo, hi, se, eta, strict=True):
        if abs(float(xv) - ref) > 1e-12 and s > 1e-12:
            p, pv = int(round(q * 100)), float(2 * norm.sf(abs(float(et)) / float(s)))
            r = dict(id=f"rcs_p{p}", label=f"{col} (p{p} vs p50)", p_value=pv)
            ests.append(tm.Estimate(**base, **r, **tm._interval(e, l_, h_)))
    knots = {f"q{int(round(q * 100)):02d}": float(w) for q, w in zip(qs, t)}
    meta = dict(exposure=col, knots=knots, reference=ref, statistic=ns, df=ndf)
    meta |= dict(p_value=npv, overall_statistic=as_, overall_p_value=apv)
    return ests, meta | {"method": "rcs_wald_nonlinearity"}


def _marginal_risk(tm, beta, cov, X, col, grp, n, ev):
    b, v = beta.to_numpy(float), cov.to_numpy(float)
    x0 = X.assign(**{col: 0.0}).to_numpy(float)
    x1 = X.assign(**{col: 1.0}).to_numpy(float)
    p0, p1 = expit(x0 @ b), expit(x1 @ b)
    r0, r1 = float(p0.mean()), float(p1.mean())
    if not (0.0 < r0 < 1.0 and 0.0 < r1 < 1.0):
        raise tm._MethodError("Marginal risk not identifiable at boundary.")
    g0 = (x0.T @ (p0 * (1 - p0))) / len(x0)
    g1 = (x1.T @ (p1 * (1 - p1))) / len(x1)
    gd, gr = g1 - g0, g1 / r1 - g0 / r0
    vd, vr = float(gd @ v @ gd), float(gr @ v @ gr)
    if not (math.isfinite(vd) and vd > 0 and math.isfinite(vr) and vr > 0):
        raise tm._MethodError("Invalid delta-method variance.")
    rd, srd, lrr, srr = r1 - r0, math.sqrt(vd), math.log(r1 / r0), math.sqrt(vr)
    rr, rlo, rhi = math.exp(lrr), math.exp(lrr - _Z * srr), math.exp(lrr + _Z * srr)
    dlo, dhi = max(-1.0, rd - _Z * srd), min(1.0, rd + _Z * srd)
    meth = f"marginal_standardization_{'cluster_' if grp is not None else ''}delta"
    kw = dict(method=meth, n=n, events=ev)
    prr, prd = float(2 * norm.sf(abs(lrr) / srr)), float(2 * norm.sf(abs(rd) / srd))
    rows = (("rr", "RR", rr, rlo, rhi, prr), ("rd", "RD", rd, dlo, dhi, prd))
    ests = []
    for tag, m_, pt, lo, hi, pv in rows:
        r = dict(id=f"marginal_{tag}", label=f"{col} ({m_})", measure=m_, p_value=pv)
        ests.append(tm.Estimate(**r, **kw, **tm._interval(pt, lo, hi)))
    return ests, {"exposure": col, "risk_unexposed": r0, "risk_exposed": r1}


def _clusters(tm, rows, spec, kind, marg, ctx):
    raw, pt = rows[spec.patient_cluster], pd.api.types
    if raw.isna().any():
        raise tm._MethodError("Patient cluster column has missing values.")
    if pt.is_object_dtype(raw) or pt.is_string_dtype(raw):
        raw = raw.astype(str).str.strip()
        if raw.eq("").any():
            raise tm._MethodError("Patient cluster column has blank values.")
    elif pt.is_numeric_dtype(raw) and not pt.is_bool_dtype(raw):
        if not np.isfinite(raw.to_numpy(float)).all():
            raise tm._MethodError("Patient cluster column has nonfinite values.")
    codes, uniq = pd.factorize(raw, sort=True)
    grp, y = pd.Series(codes, index=rows.index), rows[spec.outcome]
    gs = [y] if kind == "logistic" else []
    gs += [rows[c] for c in spec.covariates if rows[c].nunique() == 2]
    if marg:
        gs.append(rows[marg].astype(str) + "_" + y.astype(str))
    mins = [len(uniq), *(grp.groupby(g).nunique().min() for g in gs)]
    if min(mins) < tm._minimum(ctx) or (marg and gs[-1].nunique() < 4):
        raise tm._small_cell()
    return codes, len(uniq)


def cox_rcs(fitter, info, ests, method, n, ev, ctx):
    from . import tools_methods as tm

    nc, ec = tm._count(n, ctx), tm._count(ev, ctx)
    p, v = fitter.params_, fitter.variance_matrix_
    re, out = rcs_outputs(tm, p, v, info, "HR", f"{method}_rcs", nc, ec)
    ests.extend(re)
    return {"rcs_nonlinearity": out}


def run_glm(params, ctx, kind: Literal["logistic", "linear"]):
    from . import tools_methods as tm

    spec, marg = params.model, getattr(params.model, "marginal_exposure", None)
    cols = [spec.outcome, *spec.covariates]
    priv = [spec.patient_cluster] if spec.patient_cluster else []
    rs = spec if kind == "logistic" else None
    rows = tm._complete(tm._read(params, ctx, cols, private=priv, risk_set=rs), cols)
    events = tm._binary(rows[spec.outcome]) if kind == "logistic" else None
    if not tm._supported(len(rows), ctx, events):
        raise tm._small_cell()
    tm._check_binary_terms(rows, spec.covariates, ctx)
    if marg:
        tm._binary(rows[marg])
        for a in (0, 1):
            sub = rows.loc[rows[marg].eq(a), spec.outcome]
            if not tm._supported(len(sub), ctx, int(sub.sum())):
                raise tm._small_cell()
    grp, n_cl = (None, None)
    if priv:
        grp, n_cl = _clusters(tm, rows, spec, kind, marg, ctx)
    dcols, info = list(spec.covariates), None
    if spec.rcs:
        rows, dcols, info = expand_rcs(rows, spec.rcs, spec.rcs_knots, dcols)
    ve = "cluster_robust" if grp is not None else "model_based"
    kw = dict(cohort=None, X=rows[dcols], y=rows[spec.outcome], kind=kind)
    fit = tm.fit_estimator(
        **kw, term=dcols[0], variance_estimator=ve, cluster_groups=grp
    )
    tm._check_fit(fit, len(rows))
    names = [t.term for t in fit.terms]
    bad = [
        t.estimate is None or (kind == "logistic" and t.estimate <= 0)
        for t in fit.terms
    ]
    if any(bad):
        raise tm._MethodError("Nonfinite inference.")
    fn = math.log if kind == "logistic" else float
    beta = pd.Series([fn(t.estimate) for t in fit.terms], index=names)
    cov = pd.DataFrame(fit.coefficient_covariance, index=names, columns=names)
    n_o = tm._count(len(rows), ctx)
    ev_o = tm._count(events, ctx) if events is not None else None
    meas = "OR" if kind == "logistic" else "coefficient"
    tag = ("_rcs" if info else "") + ("_patient_cluster" if grp is not None else "")
    meth, by_t = f"{kind}{tag}", {t.term: t for t in fit.terms}
    ests, extra = [], {"variance_estimator": ve}
    if n_cl is not None:
        extra["n_clusters"] = tm._count(n_cl, ctx)
    for i, c in enumerate(spec.covariates, 1):
        if c != spec.rcs:
            t = by_t[c]
            pv = float(2 * norm.sf(abs(beta[c]) / t.se)) if t.se else None
            iv = tm._interval(t.estimate, t.ci_low, t.ci_high)
            r = dict(id=f"{kind}_{i}", label=c, measure=meas, method=meth, p_value=pv)
            ests.append(tm.Estimate(**r, n=n_o, events=ev_o, **iv))
    if info:
        re, meta = rcs_outputs(tm, beta, cov, info, meas, meth, n_o, ev_o)
        ests.extend(re)
        extra["rcs_nonlinearity"] = meta
    if marg:
        X = rows[dcols].astype(float).assign(const=1.0)[names]
        me, mr = _marginal_risk(tm, beta, cov, X, marg, grp, n_o, ev_o)
        ests.extend(me)
        extra["marginal_risk"] = mr
    grow = ["Overall", n_o] + ([ev_o] if ev_o is not None else [])
    tbls = [tm._group_table([grow], events=ev_o is not None)]
    fig = tm._effect_plot(ctx, kind, [e for e in ests if e.measure == meas] or ests)
    msg = "Regression computed on complete cases."
    return tm._result(msg, ests, tbls, files=[fig], **extra)
