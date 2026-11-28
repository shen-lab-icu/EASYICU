"""Additional first-day measurement comparisons for MIMIC-IV."""

from dataclasses import replace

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
    from tools.conformance.concepts_labs_vitals import _query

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
    return _query(ctx, sql)["value"]


def reference(ctx, spec):
    table, column, stock_table = COLUMNS[spec.key]
    stock = spec.name.endswith("_stock")
    if stock and stock_table:
        from tools.conformance.concepts_labs_vitals import _query

        sql = f"""
            SELECT r.stay_id, r.{column}_{spec.aggregation} AS value
            FROM mimiciv_derived.first_day_{stock_table} r
            JOIN ld3_ids USING (stay_id)
        """
        return _query(ctx, sql)["value"]
    return measurement_reference(
        ctx, spec, table, column, stock=stock, arterial=stock_table == "bg_art"
    )


# D4 L2 compares the pinned projections with an independent replay of the
# source definitions. The replay never consumes the EasyICU comparator output.
OWNERS = {
    "hgb": "laned-labs",
    "ph": "laned-blood-gases",
    "pafi": "laned-respiratory-scores",
    "fio2_lab": "laned-respiratory-sources",
    "fio2_chart": "laned-respiratory-sources",
    "dbp": "laned-vitals",
    "peep": "laned-ventilator-settings",
    "fio2_set": "laned-ventilator-settings",
}

_LABS = """
    SELECT e.subject_id, e.hadm_id, e.specimen_id, e.charttime, e.itemid,
           e.valuenum AS value
    FROM mimiciv_hosp.labevents e SEMI JOIN stays s
      ON e.subject_id = s.subject_id
      AND e.charttime >= s.intime - INTERVAL 12 HOUR
      AND e.charttime < s.intime + INTERVAL 31 HOUR
    WHERE e.itemid IN (51222, 50811, 51640, 50820, 50821, 50816)
      AND isfinite(e.valuenum)
"""

_REPLAY = """
WITH labs AS MATERIALIZED ({labs}),
arterial AS (
    SELECT e.specimen_id
    FROM mimiciv_hosp.labevents e SEMI JOIN labs l USING (specimen_id)
    WHERE e.itemid = 52033 AND nullif(trim(e.value), '') IS NOT NULL
    GROUP BY e.specimen_id
    HAVING bool_and(upper(trim(e.value)) = 'ART.')
),
lab_events AS (
    SELECT s.stay_id, p.itemid, p.value, p.specimen_id,
           epoch(p.charttime - s.intime) / 3600 AS h
    FROM ({linked}) p JOIN stays s ON s.stay_id = coalesce(p.hadm_stay, p.null_stay)
    WHERE p.charttime <= s.outtime + INTERVAL 24 HOUR
),
chart_events AS MATERIALIZED (
    SELECT s.stay_id, e.itemid, e.valuenum AS value,
           epoch(e.charttime - s.intime) / 3600 AS h
    FROM stays s JOIN mimiciv_icu.chartevents e USING (stay_id)
    WHERE e.itemid IN (220228, 223830, 223835, 220051, 225310, 220180, 220339)
      AND e.charttime >= s.intime - INTERVAL 12 HOUR
      AND e.charttime < s.intime + INTERVAL 31 HOUR
      AND isfinite(e.valuenum)
),
priority_lab AS (
    SELECT stay_id, 'hgb' AS concept, h, value FROM lab_events
    WHERE itemid IN (51222, 50811, 51640) AND value BETWEEN 4 AND 18
    UNION ALL
    SELECT stay_id, 'ph', h, value FROM lab_events JOIN arterial USING (specimen_id)
    WHERE itemid = 50820 AND value BETWEEN 6.8 AND 8
),
priority_chart AS (
    SELECT stay_id, CASE WHEN itemid = 220228 THEN 'hgb' ELSE 'ph' END AS concept,
           h, value
    FROM chart_events
    WHERE (itemid = 220228 AND value BETWEEN 4 AND 18)
       OR (itemid = 223830 AND value BETWEEN 6.8 AND 8)
),
priority AS (
    SELECT * FROM priority_lab
    UNION ALL
    SELECT c.* FROM priority_chart c
    WHERE NOT EXISTS (
        SELECT 1 FROM priority_lab l
        WHERE l.stay_id = c.stay_id AND l.concept = c.concept AND abs(l.h - c.h) <= 6
    )
),
oxygen AS (
    SELECT stay_id, 'fio2_lab' AS concept, h, value FROM lab_events WHERE itemid = 50816
    UNION ALL
    SELECT stay_id, 'fio2_chart', h, value FROM chart_events WHERE itemid = 223835
),
percent_oxygen AS (
    SELECT stay_id, concept, h, if(value > 0 AND value <= 1, value * 100, value) AS value
    FROM oxygen
),
valid_oxygen AS (
    SELECT * FROM percent_oxygen WHERE value BETWEEN 21 AND 100
),
fio2 AS (
    SELECT stay_id, floor(h) AS hour, median(value) AS fio2
    FROM valid_oxygen GROUP BY stay_id, floor(h)
),
po2 AS (
    SELECT stay_id, floor(h) AS hour, min(value) AS po2
    FROM lab_events JOIN arterial USING (specimen_id)
    WHERE itemid = 50821 AND value BETWEEN 20 AND 600
    GROUP BY stay_id, floor(h)
),
ratios AS (
    SELECT p.stay_id, p.hour AS h, 100 * p.po2 / f.fio2 AS value
    FROM po2 p ASOF JOIN fio2 f ON p.stay_id = f.stay_id AND p.hour >= f.hour
    WHERE p.hour - f.hour <= 2
    UNION ALL
    SELECT f.stay_id, f.hour, 100 * p.po2 / f.fio2
    FROM fio2 f ASOF JOIN po2 p ON f.stay_id = p.stay_id AND f.hour >= p.hour
    WHERE f.hour - p.hour <= 2
),
dbp AS (
    SELECT stay_id, h, value FROM chart_events
    WHERE itemid IN (220051, 225310, 220180) AND value BETWEEN 1 AND 200
    QUALIFY dense_rank() OVER (PARTITION BY stay_id, floor(h) ORDER BY itemid = 220180) = 1
),
settings AS (
    SELECT stay_id, floor(h) AS h, if(value <= 1, value * 100, value) AS setting
    FROM chart_events WHERE itemid = 223835
),
replay AS (
    SELECT * FROM priority
    UNION ALL SELECT * FROM valid_oxygen
    UNION ALL SELECT stay_id, 'pafi', h, value FROM ratios WHERE value BETWEEN 0 AND 800
    UNION ALL SELECT stay_id, 'dbp', h, value FROM dbp
    UNION ALL SELECT stay_id, 'peep', h, value FROM chart_events
        WHERE itemid = 220339 AND value BETWEEN 0 AND 40
    UNION ALL SELECT stay_id, 'fio2_set', h, median(setting) FROM settings
        WHERE setting BETWEEN 21 AND 100 GROUP BY stay_id, h
),
hourly AS (
    SELECT stay_id, concept, floor(h) AS hour,
           min(value) FILTER (WHERE h >= 0 AND h < 24) AS low,
           max(value) FILTER (WHERE h >= 0 AND h < 24) AS high,
           min(value) FILTER (WHERE h BETWEEN -6 AND 24) AS stock_low,
           max(value) FILTER (WHERE h BETWEEN -6 AND 24) AS stock_high
    FROM replay GROUP BY stay_id, concept, floor(h)
)
SELECT stay_id, concept, min(low) AS minimum, max(high) AS maximum,
       min(stock_low) AS stock_minimum, max(stock_high) AS stock_maximum
FROM hourly GROUP BY stay_id, concept
"""


def _witnessed(name, key):
    return (
        key in OWNERS
        and name.removesuffix("_stock") in {f"{key}_min", f"{key}_max"}
        and name not in {"ph_min", "ph_min_stock", "fio2_set_min"}
    )


def diagnose(ctx, spec, ref, easy):
    if ctx.layer != "L2" or not _witnessed(spec.name, spec.key):
        return {}
    from tools.conformance.concepts_labs_vitals import _explained, _linked, _query

    if "d4cov_replays" not in ctx.scratch:
        # _query supplies the cohort keys as a relation and defines icu/stays.
        replay = _REPLAY.removeprefix("\nWITH ").format(
            labs=_LABS, linked=_linked("SELECT * FROM labs")
        )
        ctx.scratch["d4cov_replays"] = (
            _query(ctx, ", " + replay).reset_index().set_index(["concept", "stay_id"])
        )
    column = {"min": "minimum", "max": "maximum"}[spec.aggregation]
    if spec.closed_end:
        column = "stock_" + column
    replay = ctx.scratch["d4cov_replays"][column]
    alternate = replay.loc[
        replay.index.get_level_values("concept") == spec.key
    ].droplevel("concept")
    mask = _explained(
        ref.reindex(ctx.stays),
        easy.reindex(ctx.stays),
        alternate.reindex(ctx.stays),
        spec,
    )
    return {f"{spec.key}_source_replay": (f"definition:{OWNERS[spec.key]}", mask)}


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
                diagnose=diagnose if _witnessed(name, key) else None,
            )
            if name not in {"lymph_min", "neut_max"}:
                specs.append(spec)
            specs.append(
                replace(
                    spec,
                    name=f"{name}_stock",
                    window=(-6, 24),
                    closed_end=True,
                    diagnose=diagnose if _witnessed(f"{name}_stock", key) else None,
                    definition=f"{stock}: stock first-day bounds.",
                )
            )
    return specs


CONCEPTS = make_specs()
