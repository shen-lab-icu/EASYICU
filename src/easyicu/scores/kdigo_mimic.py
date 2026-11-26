"""MIMIC-IV KDIGO source options."""

from ..datasource import _get_duckdb_connection
from ..storage_layout import parquet_relation


def stock_inputs_for_path(scope, history, urine):
    from ..api.concepts import _get_global_loader

    database, path, ids, limit = scope
    loader = _get_global_loader(database=database, data_path=path)
    source = loader.datasource
    if source.config.name != "miiv":
        raise ValueError("mimic_code_v3_0_1 requires MIMIC-IV")
    cols = ["stay_id", "subject_id", "intime", "outtime"]
    stays = source.load_table("icustays", columns=cols).data
    if ids is None and limit is not None:
        ids = stays.stay_id.iloc[:limit].tolist()
    if ids is not None:
        stays = stays.loc[stays.stay_id.isin(ids)]
    data = {}
    with _get_duckdb_connection().cursor() as db:
        if history:
            files = source.resolve_target_files("labevents", "itemid", (50912,))
            labs = parquet_relation(tuple(files), ordered=False)
            raw = db.sql(f"""
                SELECT subject_id, charttime, itemid, valuenum FROM {labs}
                SEMI JOIN stays USING (subject_id) WHERE itemid = 50912
            """).df()
            data["history_inputs"] = {"icu_stays": stays, "patient_labs": raw}
        if urine:
            files = source.resolve_target_files(
                "chartevents", "itemid", (224639, 226512, 226531)
            )
            events = parquet_relation(tuple(files), ordered=False)
            weights = db.sql(f"""
        WITH w AS (SELECT stay_id, itemid, valuenum AS weight, epoch(charttime-intime)/3600 AS h,
                epoch(outtime-intime)/3600+2 AS finish
            FROM {events} JOIN stays USING (stay_id)
            WHERE itemid IN (224639,226512,226531) AND valuenum>0
        ), starts AS (SELECT *, if(itemid=226512 AND row_number() OVER (
                PARTITION BY stay_id,itemid ORDER BY h NULLS FIRST,weight)=1,-2,h) AS a
            FROM w WHERE itemid<>226531)
        SELECT stay_id, if(row_number() OVER seq=1 AND a>0,-2,a) AS starttime,
            coalesce(lead(a) OVER seq,finish) AS endtime, weight, false AS pounds
        FROM starts WINDOW seq AS (PARTITION BY stay_id ORDER BY a NULLS FIRST,itemid,weight)
        UNION ALL SELECT DISTINCT stay_id,NULL,NULL,NULL,true FROM w WHERE itemid=226531
            """).df()
            data["weight_durations"] = weights.loc[~weights.pounds]
            data["pounds"] = weights.loc[weights.pounds, "stay_id"]
    return ids, data


def stock_urine(urine, fallback, durations, keys, urine_col, weight_col):
    id_col, time_col = keys
    urine_events = (
        urine[[*keys, urine_col]].set_axis(["entity", "h", "ml"], axis=1).dropna()
    )
    cols = [id_col, "starttime", "endtime", weight_col]
    d = durations[cols].dropna().sort_values("starttime")
    d = d.loc[d.endtime.gt(d.starttime)].set_axis(
        ["entity", "start", "stop", "kg"], axis=1
    )
    if d.groupby("entity").stop.shift().gt(d.start).any():
        raise ValueError("Stock weight intervals must not overlap")
    if fallback is None or fallback.empty:
        fallback = urine[[id_col]].iloc[:0].assign(**{weight_col: 0.0})
    fallback_weights = fallback[[id_col, weight_col]].set_axis(["entity", "kg"], axis=1)
    span = "PARTITION BY entity ORDER BY round(h*3600) RANGE"
    windows = ", ".join(f"w{w} AS ({span} {w * 3600} PRECEDING)" for w in (6, 12, 24))
    rates = ", ".join(
        f"sum(gap) OVER w{w} AS uo_rt_{w}hr_covered_h, "
        f"if(kg>0 AND uo_rt_{w}hr_covered_h>={w} "
        f"{'AND uo_rt_6hr_covered_h<12' if w == 6 else ''}, "
        f"round(sum(ml) OVER w{w}/(uo_rt_{w}hr_covered_h*kg),4),NULL) AS uo_rt_{w}hr"
        for w in (6, 12, 24)
    )
    with _get_duckdb_connection().cursor() as db:
        db.register("u", urine_events)
        db.register("f", fallback_weights)
        result = db.sql(f"""
            WITH events AS (SELECT entity,h::DOUBLE AS h,sum(ml) AS ml FROM u GROUP BY ALL),
            weighted AS (SELECT e.*, if(h<d.stop,d.kg,f.kg) AS kg,
                    coalesce(h-lag(h) OVER (PARTITION BY e.entity ORDER BY h),1) AS gap
                FROM events e ASOF LEFT JOIN d ON e.entity=d.entity AND e.h>=d.start
                LEFT JOIN (FROM f ANTI JOIN d USING (entity) SELECT f.*) f ON e.entity=f.entity)
            SELECT entity,h,ml,{rates},coalesce(kg>0,false) AS weight_available,
                uo_rt_6hr IS NOT NULL AS uo_assessable,
                CASE WHEN uo_assessable THEN CASE WHEN h<=6 THEN 0 WHEN uo_rt_24hr<.3 THEN 3
                WHEN uo_rt_12hr<.5 THEN 2 WHEN uo_rt_6hr<.5 THEN 1 ELSE 0 END END AS aki_stage_uo,
                CASE WHEN aki_stage_uo>0 THEN 'criterion_positive'
                     WHEN uo_assessable THEN 'criterion_negative'
                     ELSE if(weight_available,'insufficient_window','missing_weight')
                END AS uo_assessment_reason,
                if(uo_assessable,h,NULL) AS aki_stage_uo_available_at
            FROM weighted WINDOW {windows} ORDER BY h,entity
        """).df()
    result = result.rename(columns={"entity": id_col, "h": time_col, "ml": urine_col})
    return result.astype({"uo_assessment_reason": "string", "aki_stage_uo": "Int64"})
