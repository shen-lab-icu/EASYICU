"""MIMIC-IV KDIGO source options."""

import pandas as pd

from ..datasource import _get_duckdb_connection
from ..storage_layout import parquet_relation


def stock_inputs_for_path(scope, history, urine, reference_variant=False):
    from ..api.concepts import _get_global_loader

    database, path, ids, limit = scope
    loader = _get_global_loader(database=database, data_path=path)
    source = loader.datasource
    if source.config.name not in {"miiv", "miiv_demo"}:
        raise ValueError("mimic_code_v3_0_1 requires MIMIC-IV")
    cols = ["stay_id", "subject_id", "intime", "outtime"]
    stays = source.load_table("icustays", columns=cols).data
    if ids is None and limit is not None:
        ids = stays.stay_id.iloc[:limit].tolist()
    data = {}
    if ids is not None:
        selected = stays.stay_id.isin(ids)
        if reference_variant:
            data["selected_stays"] = ids
            stays = stays.loc[stays.subject_id.isin(stays.loc[selected, "subject_id"])]
            ids = stays.stay_id.tolist()
        else:
            stays = stays.loc[selected]
    with _get_duckdb_connection().cursor() as db:
        if history:
            files = source.resolve_target_files("labevents", "itemid", (50912,))
            labs = parquet_relation(tuple(files), ordered=False)
            raw = (
                db.sql(f"""
                SELECT subject_id, charttime::TIMESTAMP AS charttime, itemid, valuenum FROM {labs}
                SEMI JOIN stays USING (subject_id) WHERE itemid = 50912
            """).df()
                if files
                else pd.DataFrame(columns=["itemid", "valuenum"])
            )
            data["history_inputs"] = {"icu_stays": stays, "patient_labs": raw}
        if urine:
            files = source.resolve_target_files(
                "chartevents", "itemid", (224639, 226512, 226531)
            )
            events = parquet_relation(tuple(files), ordered=False)
            weights = (
                db.sql(f"""
        WITH w AS (SELECT stay_id, itemid, valuenum AS weight, epoch(charttime::TIMESTAMP-intime)/3600 AS h,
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
                if files
                else pd.DataFrame(
                    columns=["stay_id", "starttime", "endtime", "weight", "pounds"],
                    dtype=float,
                )
            )
            weights["pounds"] = weights.pounds.astype(bool)
            data["weight_durations"] = weights.loc[~weights.pounds]
            data["pounds"] = weights.loc[weights.pounds, "stay_id"]
        if reference_variant:
            files = source.resolve_target_files("outputevents")
            data["native_urine"] = (
                db.sql(f"""
                SELECT stay_id, epoch(charttime::TIMESTAMP-intime)/3600 AS charttime,
                    sum(if(itemid=227488, -abs(value), value)) AS urine
                FROM {parquet_relation(files, ordered=False)} JOIN stays USING (stay_id)
                WHERE itemid IN (226557,226558,226559,226560,226561,226563,226564,
                    226565,226567,226584,227488,227489)
                GROUP BY stay_id, charttime, intime
            """).df()
                if files
                else pd.DataFrame()
            )
    return ids, data


def smoothed_stage(result, stays):
    rows = result[["stay_id", "charttime", "aki_stage_mimic"]].merge(
        stays[["stay_id", "subject_id"]],
        on="stay_id",
        how="left",
        validate="many_to_one",
    )
    rows["ordinal"] = range(len(rows))
    with _get_duckdb_connection().cursor() as db:
        return (
            db.sql("""
            SELECT max(aki_stage_mimic) OVER (
                PARTITION BY subject_id ORDER BY round(charttime*3600)
                RANGE BETWEEN 21600 PRECEDING AND CURRENT ROW
            ) AS stage FROM rows ORDER BY ordinal
        """)
            .df()
            .stage.to_numpy()
        )


def stock_urine(
    urine, fallback, durations, keys, urine_col, weight_col, *, reference_variant=False
):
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
                {"WHEN uo_rt_12hr=0 THEN 3" if reference_variant else ""}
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


def _mimic_creatinine(crea_df, *, icu_stays, patient_labs, **kwargs):
    from .kdigo_aki import _calc_aki_stage_creat, kdigo_creatinine

    staged = kdigo_creatinine(
        crea_df,
        icu_stays=icu_stays,
        include_history_rows=True,
        patient_labs=patient_labs,
        _allow_nonpositive=True,
        **kwargs,
    )
    if staged.empty:
        return staged
    baseline = staged["creat_low_past_48hr"]
    staged["aki_stage_creat_mimic"] = _calc_aki_stage_creat(
        staged["crea"],
        baseline,
        staged["creat_low_past_7day"],
        absolute_rise=baseline.le(3.7),
    ).fillna(0)
    return staged


def _mimic_stages(*, rrt_df, history_inputs, selected_stays=None, **kwargs):
    from functools import partial

    from .kdigo_aki import kdigo_stages, kdigo_uo

    if not rrt_df.empty:
        rrt_df = rrt_df.loc[rrt_df["rrt"].eq(True)]
    staged = kdigo_stages(
        rrt_df=rrt_df,
        history_inputs=history_inputs,
        _creatinine_stager=_mimic_creatinine,
        _urine_stager=partial(
            kdigo_uo, _stock_urine=partial(stock_urine, reference_variant=True)
        ),
        **kwargs,
    )
    if not staged.empty:
        creat = staged.get("aki_stage_creat_mimic", staged["aki_stage_creat"])
        stages = staged[["aki_stage_uo", "aki_stage_rrt"]].assign(creatinine=creat)
        staged["aki_stage_mimic"] = stages.fillna(0).max(axis=1)
        staged["aki_stage_smoothed"] = smoothed_stage(
            staged, history_inputs["icu_stays"]
        )
        if selected_stays is not None:
            staged = staged.loc[staged.stay_id.isin(selected_stays)].reset_index(
                drop=True
            )
    return staged


def load_mimic_kdigo_aki(**kwargs):
    from functools import partial

    from .kdigo_aki import load_kdigo_aki

    return load_kdigo_aki(
        _stock_inputs=partial(stock_inputs_for_path, reference_variant=True),
        _stages=_mimic_stages,
        **kwargs,
    )
