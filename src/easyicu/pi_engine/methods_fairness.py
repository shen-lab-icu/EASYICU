"""Prediction subgroup fairness and internal recalibration for pi_engine."""

from itertools import product
import math
from typing import Literal

import numpy as np
from pandas import NA
from pydantic import Field, GetPydanticSchema, WithJsonSchema
from scipy.optimize import brentq
from scipy.special import expit, logit

from .tools_w6_common import Column, Level, Spec, require, rounded

OBJ = WithJsonSchema({"type": ["object", "null"]})
ARR = WithJsonSchema({"type": ["array", "null"]})
NO_DESC = GetPydanticSchema(
    get_pydantic_json_schema=lambda s, h: {
        k: v for k, v in h.resolve_ref_schema(h(s)).items() if k != "description"
    }
)


def subgroup_level_key(v):
    v = v.item() if isinstance(v, np.generic) else v
    if v is None or v is NA or (isinstance(v, float) and math.isnan(v)):
        return ("missing", "")
    if isinstance(v, str):
        return ("missing", "") if not v.strip() else ("str", repr(v))
    if isinstance(v, float) and math.isfinite(v):
        return ("int", repr(int(v))) if v.is_integer() else ("float", repr(v))
    if type(v) in (bool, int):
        return (type(v).__name__, repr(v))
    raise ValueError("unsupported subgroup level")


class SubgroupAxis(Spec):
    column: Column
    levels: tuple[Level | None, ...] = Field(min_length=1, max_length=20)


class RecalibrationSpec(Spec):
    method: Literal["intercept_only", "logistic"] = "logistic"
    development_split: Column | None = None


def check_prediction(opts):
    s, sg, rec = opts.validation, opts.subgroups, opts.recalibration
    roles = {v for k, v in s.model_dump().items() if k.endswith("_column")}
    if sg is not None:
        cols = [a.column for a in sg]
        bad = not 1 <= len(sg) <= 4 or len(set(cols)) != len(cols) or roles & set(cols)
        if bad or math.prod(len(a.levels) for a in sg) > 200:
            raise ValueError("invalid subgroup axes")
        for a in sg:
            blank = any(isinstance(v, str) and not v.strip() for v in a.levels)
            if blank or len({subgroup_level_key(v) for v in a.levels}) != len(a.levels):
                raise ValueError("invalid subgroup levels")
    if rec and rec.development_split == s.evaluation_split:
        raise ValueError("recalibration split must differ from evaluation split")


def extend_prediction(data, rows, opts, eval_s, floor, ctx, evaluate):
    if opts.subgroups is None and opts.recalibration is None:
        return
    s, pkeys = opts.validation, tuple(data["performance"])
    sp = rows[s.split_column].map(lambda v: str(v).strip())
    ev = rows.loc[sp.eq(s.evaluation_split)]
    if sg := opts.subgroups:
        lk = subgroup_level_key
        keys, slices = {}, [("overall", (), np.ones(len(ev), bool))]
        for a in sg:
            if a.column not in ev or ev[a.column].dtype.kind in "Mm":
                raise ValueError("subgroup_axis_invalid")
            ck = ev[a.column].map(lk)
            if not ck.isin({lk(v) for v in a.levels}).all():
                raise ValueError("undeclared_subgroup_level")
            keys[a.column] = ck
            slices += [("marginal", ((a.column, v),), ck.eq(lk(v))) for v in a.levels]
        if len(keys) > 1:
            cols = list(keys)
            for c in product(*(a.levels for a in sg)):
                m = np.all([keys[k].eq(lk(v)) for k, v in zip(cols, c)], axis=0)
                slices.append(("intersection", tuple(zip(cols, c)), m))
        sup, out = dict.fromkeys(pkeys) | {"calibration_status": "suppressed"}, {}
        for i, (sc, grp, mask) in enumerate(slices):
            sub = ev.loc[mask]
            n, ev_n = len(sub), int(sub[s.outcome_column].sum())
            ok = n >= floor and min(ev_n, n - ev_n) >= floor
            sm = evaluate(sub, s).summary if ok else None
            m = {k: getattr(sm, k) for k in pkeys} if ok else sup
            it = enumerate(grp, 1)
            g = {f"axis_{j}": {"column": k, "level": v} for j, (k, v) in it}
            row = {"scope": sc, "group": g, "supported": ok, "suppressed": not ok}
            row.update(rounded(ctx, n=n, events=ev_n if ok else 0), **m)
            out["overall" if not i else f"cell_{i}"] = row
        data["subgroups"] = out
    if spec := opts.recalibration:
        pcol, dev = s.probability_column, spec.development_split
        eps, u = s.calibration_logit_epsilon, {"evaluation_split": dev}
        f = evaluate(rows, s.model_copy(update=u)).summary if dev else eval_s
        fdf = rows.loc[sp.eq(dev)] if dev else ev
        if dev:
            require(ctx, f.event_n, f.non_event_n, f.evaluation_subject_n)
        st, ic, sl = f.calibration_status, f.calibration_intercept, f.calibration_slope
        if spec.method == "intercept_only":
            x_f = logit(np.clip(fdf[pcol].to_numpy(float), eps, 1 - eps))
            m_y = float(fdf[s.outcome_column].mean())
            try:
                ic = float(brentq(lambda a: expit(a + x_f).mean() - m_y, -50, 50))
                st, sl = "estimated", 1.0
            except ValueError:
                ic, st, sl = None, "not_estimable_nonconvergence", None
        sc = "held_out_development" if dev else "apparent_evaluation"
        out = dict(method=spec.method, status=st, scope=sc, intercept=ic, slope=sl)
        out.update(rounded(ctx, fit_n=f.evaluation_n), metrics=None)
        if st == "estimated" and ic is not None and sl is not None:
            x_e = logit(np.clip(ev[pcol].to_numpy(float), eps, 1 - eps))
            ms = evaluate(ev.assign(**{pcol: expit(ic + sl * x_e)}), s).summary
            out["metrics"] = {k: getattr(ms, k) for k in pkeys}
        data["recalibration"] = out
