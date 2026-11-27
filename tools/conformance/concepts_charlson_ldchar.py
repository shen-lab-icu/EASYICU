import pandas as pd

from easyicu.scores.comorbidity import load_comorbidity

from .core import ConceptSpec, equal

AGE_BANDS = (50, 60, 70, 80)
ICD9_DIFF = {"renal": ("5833", "5835"), "malignancy": ("1959",)}
WEIGHTS = {"renal": 2, "malignancy": 2}
ROWS = {
    "charlson_index": "charlson_comorbidity_index|charlson_index|DEFINITION_DIFFERENCE: charlson.sql:134,145,185-206,228 (+age,LEFT,5833/35,1740..1958) vs comorbidity.py:301-369,1167,1330 (no-age,INNER,174/1959)",
    "charlson_mi": "myocardial_infarct|mi|DEFINITION_DIFFERENCE: ICD-9/10 match (charlson.sql:12-20 vs comorbidity.py:60-63); INNER vs LEFT no-dx (:1330 vs :185-189)",
    "charlson_renal": "renal_disease|renal|DEFINITION_DIFFERENCE: charlson.sql:134 5833/5835 vs comorbidity.py:301-350; INNER vs LEFT no-dx (:1330 vs :185-189)",
    "charlson_diab": "diabetes_without_cc|diab|DEFINITION_DIFFERENCE: comorbidity.py:1164-1173 zeroes diab if diabwc vs charlson.sql:104-111,220; INNER vs LEFT no-dx",
}
_REF = "SELECT i.stay_id, c.{c} AS value FROM mimiciv_icu.icustays i JOIN ldchar_ids USING (stay_id) LEFT JOIN mimiciv_derived.charlson c USING (hadm_id)"
_DIAG = "SELECT i.stay_id, MAX(a.age) AS age, BOOL_OR(a.hadm_id IS NOT NULL) AS ha, COUNT(d.icd_code) AS n_dx, COALESCE(MAX(c.renal_disease)=1 AND BOOL_OR(d.icd_version=9 AND SUBSTR(d.icd_code,1,4) IN ({r})),FALSE) AS rd, COALESCE(MAX(c.malignant_cancer)=0 AND MAX(c.metastatic_solid_tumor)=0 AND BOOL_OR(d.icd_version=9 AND (SUBSTR(d.icd_code,1,4) IN ({m}) OR TRIM(d.icd_code)='174')),FALSE) AS md, COALESCE(MAX(c.diabetes_without_cc)=1 AND MAX(c.diabetes_with_cc)=1,FALSE) AS dh FROM mimiciv_icu.icustays i JOIN ldchar_ids USING (stay_id) LEFT JOIN mimiciv_derived.age a USING (hadm_id) LEFT JOIN mimiciv_derived.charlson c USING (hadm_id) LEFT JOIN mimiciv_hosp.diagnoses_icd d USING (hadm_id) GROUP BY i.stay_id"


def age_points(age, present=None):
    pts = sum((age.gt(c) | age.isna()).astype(int) for c in AGE_BANDS)
    return pts if present is None else pts.where(present)


def _ref(ctx, spec):
    if hasattr(ctx.db, "register"):
        ctx.db.register("ldchar_ids", pd.DataFrame({"stay_id": ctx.stays}))
    col = ROWS[spec.name].split("|")[0]
    return ctx.sql(_REF.format(c=col)).set_index("stay_id")["value"]


def _comp_kernel(ctx, spec, batch):
    c, b = ctx.scratch.setdefault("ldchar_c", {}), tuple(batch)
    if c.get("k") != b:
        kw = {"system": "charlson", "patient_ids": list(batch), "verbose": False}
        df = load_comorbidity("miiv", str(ctx.source), **kw)
        c["k"], c["df"] = b, df.set_index("stay_id") if not df.empty else df
    col = ROWS[spec.name].split("|")[1]
    return pd.Series(dtype=float) if c["df"].empty else c["df"][col].astype(int)


def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in ("L1", "L2"):
        return {}
    if "ldchar_d" not in ctx.scratch:
        if hasattr(ctx.db, "register"):
            ctx.db.register("ldchar_ids", pd.DataFrame({"stay_id": ctx.stays}))
        r, m = (",".join(f"'{p}'" for p in v) for v in ICD9_DIFF.values())
        ctx.scratch["ldchar_d"] = ctx.sql(_DIAG.format(r=r, m=m)).set_index("stay_id")
    d, ref, easy = (x.reindex(ctx.stays) for x in (ctx.scratch["ldchar_d"], ref, easy))
    bad = ~equal(ref, easy, spec)
    raw = {"no_diagnosis_inner_join": bad & easy.isna() & d["n_dx"].eq(0)}
    if spec.name == "charlson_index":
        points = age_points(d["age"], d["ha"].fillna(False))
        na = ref - points
        adj = na - WEIGHTS["renal"] * d["rd"] + WEIGHTS["malignancy"] * d["md"]
        raw["age_points_omitted"] = (
            bad & ref.notna() & easy.notna() & points.gt(0) & equal(na, easy, spec)
        )
        raw["icd9_codeset_diff"] = bad & ~equal(na, easy, spec) & equal(adj, easy, spec)
    elif spec.name == "charlson_renal":
        raw["icd9_codeset_diff"] = bad & d["rd"] & easy.eq(0)
    elif spec.name == "charlson_diab":
        raw["hierarchy_flag_override"] = bad & d["dh"] & easy.eq(0)
    age_owner = "definition:lane-d-comorbidity"
    own = "design:definition_difference"
    return {
        k: (
            age_owner if k == "age_points_omitted" else own,
            v.fillna(False).astype(bool),
        )
        for k, v in raw.items()
    }


_B = {"absolute": 0.0, "relative": 0.0, "diagnose": _diagnose}
_C = {"categories": (0, 1), "kernel": _comp_kernel, "l1": False, "confusion": True}
CONCEPTS = []
for _n, _v in ROWS.items():
    _a = (_n, "charlson", None, "first", _ref, _v.split("|")[2], "scores/comorbidity")
    CONCEPTS.append(ConceptSpec(*_a, **(_B if _n == "charlson_index" else _B | _C)))
