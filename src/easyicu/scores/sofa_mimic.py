"""Hourly SOFA from the v3.0.1 mimic-code input projections."""

import pandas as pd

from ..concept.stay_tables import mimic_scope_key, selected_stay_ids
from ..runtime import duckdb_spill
from ..table import as_ts_tbl

PIN = "mimic_code_v3_0_1"
ORGANS = ("resp", "coag", "liver", "cardio", "cns", "renal")
SOFA_ROOTS = ("sofa", *(f"sofa_{organ}" for organ in ORGANS))

# The bundle holds the inputs of sofa.sql, materialized from the same pin.
EVENTS = (
    ("vitalsign", "stay_id", "min(mbp) AS map"),
    ("gcs", "stay_id", "min(gcs) AS gcs"),
    ("complete_blood_count", "hadm_id", "min(platelet) AS plt"),
    ("enzyme", "hadm_id", "max(bilirubin_total) AS bili"),
    ("chemistry", "hadm_id", "max(creatinine) AS crea"),
    (
        "urine_output_rate",
        "stay_id",
        "max(urineoutput_24hr / uo_tm_24hr * 24) AS urine",
    ),
)
PRESSORS = ("dopamine", "dobutamine", "epinephrine", "norepinephrine")


def _query(selected, organs):
    grid = """
        SELECT i.stay_id, i.subject_id, i.hadm_id, hours.hr,
               date_trunc('hour', t.intime_hr + INTERVAL '59 minutes 59.999999 seconds')
                   + hours.hr * INTERVAL '1 hour' AS endtime
        FROM icustays i JOIN icustay_times t USING (stay_id)
        CROSS JOIN LATERAL generate_series(
            -24, ceil(epoch(t.outtime_hr - t.intime_hr) / 3600)::BIGINT
        ) hours(hr)
    """
    if selected:
        grid += " WHERE i.stay_id IN (SELECT stay_id FROM selected_stays)"
    groups = []
    for table, key, statistic in EVENTS:
        eligible = (
            "AND e.uo_tm_24hr BETWEEN 22 AND 30" if table == "urine_output_rate" else ""
        )
        groups.append(
            f"""
            {table}_hour AS (
                SELECT g.stay_id, g.hr, {statistic}
                FROM grid g JOIN {table} e ON g.{key} = e.{key}
                  AND e.charttime > g.endtime - INTERVAL '1 hour' AND e.charttime <= g.endtime
                  {eligible}
                GROUP BY g.stay_id, g.hr
            )
            """
        )
    for drug in PRESSORS:
        groups.append(
            f"""
            {drug}_hour AS (
                SELECT g.stay_id, g.hr, max(e.vaso_rate) AS {drug}_rate
                FROM grid g JOIN {drug} e ON g.stay_id = e.stay_id
                  AND e.starttime < g.endtime AND e.endtime >= g.endtime
                GROUP BY g.stay_id, g.hr
            )
            """
        )
    groups.append("""
        bg_hour AS (
            SELECT g.stay_id, g.hr,
                   min(b.pao2fio2ratio) FILTER (WHERE v.stay_id IS NULL) AS pf_free,
                   min(b.pao2fio2ratio) FILTER (WHERE v.stay_id IS NOT NULL) AS pf_vent
            FROM grid g JOIN bg b ON g.subject_id = b.subject_id AND b.specimen = 'ART.'
              AND b.charttime > g.endtime - INTERVAL '1 hour' AND b.charttime <= g.endtime
            LEFT JOIN ventilation v ON g.stay_id = v.stay_id
              AND b.charttime BETWEEN v.starttime AND v.endtime
              AND v.ventilation_status = 'InvasiveVent'
            GROUP BY g.stay_id, g.hr
        )
    """)
    tables = (*(entry[0] for entry in EVENTS), *PRESSORS, "bg")
    joins = "\n".join(f"LEFT JOIN {table}_hour USING (stay_id, hr)" for table in tables)
    rolling = ", ".join(f"max({organ}) OVER w AS sofa_{organ}" for organ in organs)
    return f"""
        WITH grid AS ({grid}), {",".join(groups)}, points AS (
            SELECT stay_id, hr, endtime,
              CASE WHEN pf_vent < 100 THEN 4
                   WHEN pf_vent < 200 THEN 3
                   WHEN least(pf_vent, pf_free) < 300 THEN 2
                   WHEN least(pf_vent, pf_free) < 400 THEN 1 ELSE 0 END AS resp,
              CASE WHEN plt < 20 THEN 4 WHEN plt < 50 THEN 3
                   WHEN plt < 100 THEN 2 WHEN plt < 150 THEN 1 ELSE 0 END AS coag,
              CASE WHEN bili >= 12 THEN 4 WHEN bili >= 6 THEN 3
                   WHEN bili >= 2 THEN 2 WHEN bili >= 1.2 THEN 1 ELSE 0 END AS liver,
              CASE WHEN dopamine_rate > 15 OR epinephrine_rate > 0.1
                        OR norepinephrine_rate > 0.1 THEN 4
                   WHEN dopamine_rate > 5 OR epinephrine_rate <= 0.1
                        OR norepinephrine_rate <= 0.1 THEN 3
                   WHEN dopamine_rate > 0 OR dobutamine_rate > 0 THEN 2
                   WHEN map < 70 THEN 1 ELSE 0 END AS cardio,
              CASE WHEN gcs BETWEEN 13 AND 14 THEN 1 WHEN gcs BETWEEN 10 AND 12 THEN 2
                   WHEN gcs BETWEEN 6 AND 9 THEN 3 WHEN gcs < 6 THEN 4 ELSE 0 END AS cns,
              CASE WHEN crea >= 5 OR urine < 200 THEN 4
                   WHEN crea >= 3.5 OR urine < 500 THEN 3
                   WHEN crea >= 2 THEN 2 WHEN crea >= 1.2 THEN 1 ELSE 0 END AS renal
            FROM grid {joins}
        ), rolled AS (
            SELECT stay_id, hr, endtime, {rolling}
            FROM points
            WINDOW w AS (PARTITION BY stay_id ORDER BY hr ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)
        )
        SELECT * FROM rolled WHERE hr >= 0 ORDER BY stay_id, hr
    """


def load_sofa_reference(source, names, patient_ids, relative, keep_components):
    """Read pinned parquet prerequisites below the MIMIC-IV data directory."""
    key = mimic_scope_key(patient_ids, names[0])
    ids = selected_stay_ids(patient_ids, key)
    root = source.base_path / PIN
    organs = ORGANS if "sofa" in names else tuple(key[5:] for key in names)
    tables = (
        "icustays",
        "icustay_times",
        "bg",
        "ventilation",
        *PRESSORS,
        *(x[0] for x in EVENTS),
    )
    with duckdb_spill.connection() as db:
        for table in tables:
            path = root / f"{table}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"SOFA {PIN} needs {PIN}/{table}.parquet")
            db.read_parquet(str(path)).create_view(table)
        if ids is not None:
            selection = pd.DataFrame({key: ids}, dtype="int64")
            if key != "stay_id":
                db.register("cohort_keys", selection)
                selection = db.sql(
                    f"SELECT stay_id FROM icustays SEMI JOIN cohort_keys USING ({key})"
                ).df()
            db.register("selected_stays", selection)
        frame = db.sql(_query(ids is not None, organs)).df()
    frame["charttime"] = (
        pd.to_timedelta(frame.pop("hr"), unit="h") if relative else frame.pop("endtime")
    )
    keys = ["stay_id", "charttime"]
    components = [f"sofa_{organ}" for organ in organs]
    if "sofa" in names:
        frame["sofa"] = frame[components].sum(axis=1)
    output = {}
    for name in names:
        columns = [*keys, name]
        if name == "sofa" and keep_components:
            columns.extend(f"{key}_24h" for key in components)
            output[name] = as_ts_tbl(
                frame.rename(columns={key: f"{key}_24h" for key in components})[
                    columns
                ],
                id_vars="stay_id",
                index_var="charttime",
                interval=pd.Timedelta(hours=1),
            )
        else:
            output[name] = as_ts_tbl(
                frame[columns],
                id_vars="stay_id",
                index_var="charttime",
                interval=pd.Timedelta(hours=1),
            )
    return output
