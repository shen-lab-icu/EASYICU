from .core import ID, ConceptSpec, equal, r10
SQL = "mimiciv_derived.icustay_detail"
def reference(ctx, spec):
    column = {"age": "FLOOR(admission_age)", "los_icu": "los_icu",
              "death": "hospital_expire_flag"}[spec.key]
    return ctx.sql(f"SELECT stay_id, {column} AS value FROM {SQL}").set_index(ID)["value"]
def diagnose(ctx, spec, ref, easy):
    if ctx.layer == "L1–L2":
        return {}
    if spec.key == "age":
        data = ctx.sql("""
            SELECT s.stay_id, CASE WHEN p.anchor_age = 91 THEN 91
                ELSE p.anchor_age + YEAR(s.intime) - p.anchor_year END AS value
            FROM mimiciv_icu.icustays s JOIN mimiciv_hosp.patients p USING (subject_id)""")
        category = "icu_calendar_year_and_topcode"
    else:
        data = ctx.sql(f"""
            SELECT stay_id, DATE_DIFF('microseconds', icu_intime, icu_outtime) / 86400000000.0 AS value
            FROM {SQL}""")
        category = "stock_los_precision"
    x, y = data.set_index(ID)["value"].reindex(ctx.stays), easy.reindex(ctx.stays)
    matched = x.notna() & equal(x, y, spec)
    if spec.grid_hour:
        n = (matched & ~equal(ref.reindex(ctx.stays), y, spec)).sum()
        ctx.scratch.setdefault("report_notes", []).append(f"{ctx.layer} LOS stock rounding reconciled count {r10(n)}")
    return {category: ("reference-choice", matched)}
CONCEPTS = [
    ConceptSpec("age", "age", None, "max", reference,
                "Stock `demographics/icustay_detail.sql` computes fractional age at hospital admission. "
                "Compare completed years to EasyICU's ICU-admission calendar-year rule and retained 91 topcode.",
                "easyicu/concept/callbacks.py", absolute=0, relative=0, diagnose=diagnose,
                fixes={"*": "src/easyicu/concept/callbacks.py:2168 Recompute age at hospital admission."}),
    ConceptSpec("los_icu", "los_icu", None, "max", reference,
                "Stock `demographics/icustay_detail.sql` rounds duration to hundredths of a day. "
                "EasyICU uses unrounded elapsed days. The gate uses ±1 hour, with ±1 minute reported separately.",
                "easyicu/data/concept-dict.json", absolute=1 / 1440, relative=0, grid_hour=1 / 24, diagnose=diagnose,
                fixes={"*": "src/easyicu/concept/__init__.py:9427 Verify elapsed ICU duration against stock timestamps.",
                       "grid": "src/easyicu/concept/__init__.py:9427 Retain the declared hourly comparison tolerance.",
                       "stock_los_precision": "src/easyicu/concept/__init__.py:9427 Match stock rounding only for replication."}),
    ConceptSpec("hospital_mortality", "death", None, "max", reference,
                "Compare stock `demographics/icustay_detail.sql` hospital_expire_flag with the registered flag.",
                "easyicu/data/concept-dict.json", categories=(0, 1), fixes={"*": "src/easyicu/data/concept-dict.json:5171 Check admission flag linkage."}),
]
