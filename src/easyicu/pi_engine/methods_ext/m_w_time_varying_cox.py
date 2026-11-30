"""Clustered Efron Cox and Schoenfeld score tests for a start–stop panel."""

import subprocess
from io import BytesIO

import numpy as np
import pandas as pd
from pydantic import Field

from ..tools_methods_w6_extended import TimeVaryingCox
from ..tools_w6_common import TableParams, interval, rounded
from ._w_inputs import declare, read_table, require_support
from .m_h_survival_inputs import numeric


class Cox(TimeVaryingCox):
    time_cut: float | None = Field(default=None, strict=True, gt=0, allow_inf_nan=False)


_R = """
options(warn=2)
suppressPackageStartupMessages(library(survival))
d <- read.csv(file("stdin"))
x <- grep("^x", names(d), value=TRUE)
cut <- as.numeric(commandArgs(TRUE)[1])
if (cut > 0) {
    d <- survSplit(Surv(a, b, e) ~ ., d, cut=cut)
    for (term in x) d[[paste0(term, "late")]] <- d[[term]] * (d$a >= cut)
    x <- c(x, paste0(x, "late"))
}
fit <- coxph(reformulate(x, "Surv(a,b,e)"), d, cluster=g, ties="efron",
             robust=TRUE, singular.ok=FALSE, x=TRUE)
c <- summary(fit)$coefficients
beta <- c[, "coef"]
se <- c[, "robust se"]
if (any(!is.finite(se) | se <= 0)) stop("invalid covariance")
hr <- cbind(exp(beta), exp(beta - 1.96 * se), exp(beta + 1.96 * se), c[, "Pr(>|z|)"])
ph <- cox.zph(fit, transform="km")$table[, c("chisq","p"), drop=FALSE]
write.table(cbind(rbind(hr, 0), ph), row.names=FALSE, col.names=FALSE)
"""


def _panel(ctx, params):
    s = params.model
    cols = [s.start, s.stop, s.event, *s.covariates]
    rows = read_table(ctx, params, cols, private=(s.stay, s.cluster))
    panel = pd.DataFrame(
        {c: numeric(rows[c], allow_boolean=c not in cols[:2]) for c in cols}
    )
    panel.columns = ["a", "b", "e", *(f"x{i}" for i in range(len(s.covariates)))]
    for key, name in (("s", s.stay), ("g", s.cluster)):
        panel[key] = pd.factorize(rows[name].replace(r"^\s*$", np.nan, regex=True))[0]
    panel = panel.sort_values(["s", "a", "b"])
    prior_stop = panel.groupby("s").b.shift(fill_value=0)
    final = ~panel.s.duplicated(keep="last")
    if (
        not np.isfinite(panel.to_numpy()).all()
        or panel[["s", "g"]].lt(0).any().any()
        or not panel[["s", "g"]].drop_duplicates().s.is_unique
        or (panel.b <= panel.a).any()
        or not np.allclose(panel.a, prior_stop, rtol=0, atol=1e-10)
        or not panel.e.isin([0, 1]).all()
        or panel.loc[~final, "e"].ne(0).any()
    ):
        raise ValueError("Require contiguous intervals with binary terminal events.")
    for mask in (final & panel.e.eq(0), panel.e.eq(1)):
        require_support(ctx, panel.loc[mask, "g"].nunique())
    for term in panel.filter(regex="^x"):
        counts = panel[[term, "g"]].drop_duplicates()[term].value_counts()
        if len(counts) == 2:
            require_support(ctx, *counts)
    if s.time_cut is not None:
        for late in (False, True):
            mask = panel.e.eq(1) & panel.b.gt(s.time_cut).eq(late)
            require_support(ctx, panel.loc[mask, "g"].nunique())
    return panel


def _fit(ctx, params):
    s = params.model
    panel = _panel(ctx, params)
    command = ["Rscript", "--vanilla", "-e", _R, str(s.time_cut or 0)]
    payload = panel.drop(columns="s").to_csv(index=False).encode()
    completed = subprocess.run(
        command, input=payload, capture_output=True, timeout=120, check=False
    )
    if completed.returncode:
        raise ValueError("The local Cox fit or its diagnostics failed.")
    fit = np.loadtxt(BytesIO(completed.stdout), ndmin=2)
    phases = (
        ("constant",) if s.time_cut is None else ("before_cut", "after_cut_interaction")
    )
    terms = [(term, phase) for phase in phases for term in s.covariates]
    if fit.shape != (len(terms) + 1, 6) or not np.isfinite(fit).all():
        raise ValueError("Invalid Cox estimates or diagnostics.")
    effects, ph = {}, {"method": "scaled_schoenfeld_km"}
    for i, ((term, phase), row) in enumerate(zip(terms, fit[:-1]), 1):
        key = f"term_{i}"
        effects[key] = interval(*row[:3], term=term, component=phase, p_value=row[3])
        ph[key] = dict(statistic=row[4], p_value=row[5])
    ph["global"] = dict(statistic=fit[-1, 4], p_value=fit[-1, 5])
    counts = rounded(ctx, n=panel.s.nunique(), events=int(panel.e.sum()))
    return dict(**counts, coefficients=effects, ph=ph, time_cut=s.time_cut)


METHODS = [
    declare(
        "time_varying_cox",
        TableParams[Cox],
        _fit,
        "Clustered start–stop Cox with Schoenfeld diagnostics and step interactions.",
        hub_key="time-varying-cox",
    )
]
