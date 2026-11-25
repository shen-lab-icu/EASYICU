"""Cohort descriptors and hospital mortality flag."""
from .core import ID, ConceptSpec, equal

SQL = "mimiciv_derived.icustay_detail"
DICT = "easyicu/data/concept-dict.json"

def reference(ctx, spec):
    column = {"age": "FLOOR(admission_age)", "los_icu": "los_icu",
              "death": "hospital_expire_flag"}[spec.key]
    return ctx.sql(f"SELECT stay_id, {column} AS value FROM {SQL}").set_index(ID)["value"]

def diagnose(ctx, spec, ref, easy):
    if spec.key == "age":
        data = ctx.sql("""
            SELECT s.stay_id, CASE WHEN p.anchor_age = 91 THEN 91
                ELSE p.anchor_age + YEAR(s.intime) - p.anchor_year END AS value
            FROM mimiciv_icu.icustays s JOIN mimiciv_hosp.patients p USING (subject_id)
        """)
        category = "icu_calendar_year_and_topcode"
    else:
        data = ctx.sql(f"""
            SELECT stay_id, DATE_DIFF('microseconds', icu_intime, icu_outtime) / 86400000000.0 AS value
            FROM {SQL}
        """)
        category = "stock_los_precision"
    x = data.set_index(ID)["value"].reindex(ctx.stays)
    return {category: ("reference-choice", equal(x, easy.reindex(ctx.stays), spec) & x.notna())}

CONCEPTS = [
    ConceptSpec("age", "age", None, "max", reference,
                "Stock `demographics/icustay_detail.sql` computes fractional age at hospital admission. "
                "Floor to completed years and compare exactly. EasyICU uses the ICU admission calendar "
                "year relative to the anchor year and retains the 91 topcode.",
                "easyicu/concept/callbacks.py", absolute=0, relative=0, diagnose=diagnose),
    ConceptSpec("los_icu", "los_icu", None, "max", reference,
                "Stock `demographics/icustay_detail.sql` rounds duration to hundredths of a day. "
                "EasyICU uses ICU duration in days. One minute is the absolute tolerance.",
                DICT, absolute=1 / 1440, relative=0, diagnose=diagnose),
    ConceptSpec("hospital_mortality", "death", None, "max", reference,
                "Stock `demographics/icustay_detail.sql` uses hospital_expire_flag. "
                "Compare EasyICU's registered hospital mortality flag in memory and report aggregate counts.",
                DICT, categories=(0, 1)),
]
