"""Additional first-day measurement comparisons for MIMIC-IV."""

from dataclasses import replace

from tools.conformance import concepts_labs_vitals as base
from tools.conformance.core import ConceptSpec

LAB_COLUMNS = {
    "bun": ("chemistry", "bun", "lab"),
    "hgb": ("complete_blood_count", "hemoglobin", "lab"),
    "hct": ("complete_blood_count", "hematocrit", "lab"),
    "inr_pt": ("coagulation", "inr", "lab"),
    "pt": ("coagulation", "pt", "lab"),
    "ptt": ("coagulation", "ptt", "lab"),
    "cl": ("chemistry", "chloride", "lab"),
    "bicar": ("chemistry", "bicarbonate", "lab"),
    "ca": ("chemistry", "calcium", "lab"),
    "alb": ("chemistry", "albumin", "lab"),
    "anion_gap": ("chemistry", "aniongap", "lab"),
    "ck": ("enzyme", "ck_cpk", "lab"),
    "ckmb": ("enzyme", "ck_mb", "lab"),
    "alt": ("enzyme", "alt", "lab"),
    "ast": ("enzyme", "ast", "lab"),
    "alp": ("enzyme", "alp", "lab"),
    "ph": ("bg", "ph", "bg_art"),
    "po2": ("bg", "po2", "bg_art"),
    "pco2": ("bg", "pco2", "bg_art"),
    "pafi": ("bg", "pao2fio2ratio", "bg_art"),
    "fio2_lab": ("bg", "fio2", None),
    "fio2_chart": ("bg", "fio2_chartevents", None),
    "lymph": ("blood_differential", "lymphocytes", None),
    "neut": ("blood_differential", "neutrophils", None),
    "crp": ("inflammation", "crp", None),
}

CHART_COLUMNS = {
    "dbp": ("vitalsign", "dbp", "vitalsign"),
    "peep": ("ventilator_setting", "peep", None),
    "tidal_vol": ("ventilator_setting", "tidal_volume_observed", None),
    "fio2_set": ("ventilator_setting", "fio2", None),
}
COLUMNS = LAB_COLUMNS | CHART_COLUMNS


def measurement_reference(ctx, spec, table, column, *, stock, arterial):
    start = -6 if stock else 0
    operator = "<=" if stock else "<"
    link = "subject_id" if spec.key in LAB_COLUMNS else "stay_id"
    specimen = "AND e.specimen = 'ART.'" if arterial else ""
    sql = f"""
        SELECT s.stay_id, {spec.aggregation}(e.{column}) AS value
        FROM stays s
        JOIN mimiciv_derived.{table} e ON e.{link} = s.{link}
        WHERE e.charttime >= s.intime + INTERVAL '{start}' hours
          AND e.charttime {operator} s.intime + INTERVAL '24' hours
          AND e.{column} IS NOT NULL
          {specimen}
        GROUP BY s.stay_id
    """
    return base._query(ctx, sql)["value"]


def reference(ctx, spec):
    table, column, stock_table = COLUMNS[spec.key]
    stock = spec.name.endswith("_stock")
    if stock and stock_table:
        sql = f"""
            SELECT r.stay_id, r.{column}_{spec.aggregation} AS value
            FROM mimiciv_derived.first_day_{stock_table} r
            JOIN ld3_ids USING (stay_id)
        """
        return base._query(ctx, sql)["value"]
    return measurement_reference(
        ctx, spec, table, column, stock=stock, arterial=stock_table == "bg_art"
    )


def make_specs():
    specs = []
    for key, (table, column, stock_table) in COLUMNS.items():
        measurement = f"measurement/{table}.sql {column}"
        if stock_table == "bg_art":
            measurement += " (arterial specimens)"
        stock = (
            f"firstday/first_day_{stock_table}.sql {column}"
            if stock_table
            else measurement
        )
        for aggregation in ("min", "max"):
            name = f"{key}_{aggregation}"
            spec = ConceptSpec(
                name,
                key,
                (0, 24),
                aggregation,
                reference,
                f"{measurement}: matched bounds.",
                "concept/builder",
                l1=False,
            )
            if name not in {"lymph_min", "neut_max"}:
                specs.append(spec)
            specs.append(
                replace(
                    spec,
                    name=f"{name}_stock",
                    window=(-6, 24),
                    closed_end=True,
                    definition=f"{stock}: stock first-day bounds.",
                )
            )
    return specs


CONCEPTS = make_specs()
