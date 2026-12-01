from unittest.mock import patch

import duckdb
import pandas as pd
import pytest

from easyicu import load_concepts
from easyicu.api.concepts import registered_definition_versions
from easyicu.scores import sofa_mimic

PIN = "mimic_code_v3_0_1"
ORGANS = ("resp", "coag", "liver", "cardio", "cns", "renal")
NAMES = ("sofa", *(f"sofa_{organ}" for organ in ORGANS))

# Independent DuckDB translation of c7e07560 icustay_hourly.sql and sofa.sql.
REPLAY = """
WITH grid AS (
    SELECT stay_id, hadm_id, subject_id, hr, anchor + hr * INTERVAL '1 h' AS t
    FROM icustays JOIN icustay_times USING (stay_id),
    LATERAL (SELECT IF(date_trunc('hour', intime_hr) = intime_hr, intime_hr,
                       date_trunc('hour', intime_hr) + INTERVAL '1 h') AS anchor),
    LATERAL generate_series(-24, ceil(epoch(outtime_hr-intime_hr)/3600)::BIGINT) h(hr)
), pafi AS (
    SELECT i.stay_id, b.charttime, pao2fio2ratio, v.stay_id IS NOT NULL AS invasive
    FROM icustays i JOIN bg b ON i.subject_id=b.subject_id
    LEFT JOIN ventilation v ON i.stay_id=v.stay_id
        AND b.charttime BETWEEN v.starttime AND v.endtime AND v.ventilation_status='InvasiveVent'
    WHERE b.specimen='ART.'
), inputs AS (
    SELECT g.*,
        (SELECT min(mbp) FROM vitalsign e WHERE e.stay_id=g.stay_id AND charttime>t-INTERVAL '1 h' AND charttime<=t) AS map,
        (SELECT min(gcs) FROM gcs e WHERE e.stay_id=g.stay_id AND charttime>t-INTERVAL '1 h' AND charttime<=t) AS gcs,
        (SELECT min(platelet) FROM complete_blood_count e WHERE e.hadm_id=g.hadm_id AND charttime>t-INTERVAL '1 h' AND charttime<=t) AS plt,
        (SELECT max(bilirubin_total) FROM enzyme e WHERE e.hadm_id=g.hadm_id AND charttime>t-INTERVAL '1 h' AND charttime<=t) AS bili,
        (SELECT max(creatinine) FROM chemistry e WHERE e.hadm_id=g.hadm_id AND charttime>t-INTERVAL '1 h' AND charttime<=t) AS cr,
        (SELECT max(CASE WHEN uo_tm_24hr BETWEEN 22 AND 30 THEN urineoutput_24hr/uo_tm_24hr*24 END)
            FROM urine_output_rate e WHERE e.stay_id=g.stay_id AND charttime>t-INTERVAL '1 h' AND charttime<=t) AS uo,
        (SELECT max(vaso_rate) FROM dopamine e WHERE e.stay_id=g.stay_id AND starttime<t AND endtime>=t) AS dop,
        (SELECT max(vaso_rate) FROM dobutamine e WHERE e.stay_id=g.stay_id AND starttime<t AND endtime>=t) AS dob,
        (SELECT max(vaso_rate) FROM epinephrine e WHERE e.stay_id=g.stay_id AND starttime<t AND endtime>=t) AS epi,
        (SELECT max(vaso_rate) FROM norepinephrine e WHERE e.stay_id=g.stay_id AND starttime<t AND endtime>=t) AS nor,
        pf.*
    FROM grid g, LATERAL (
        SELECT min(IF(invasive, NULL, pao2fio2ratio)) AS free,
               min(IF(invasive, pao2fio2ratio, NULL)) AS vent
        FROM pafi b WHERE b.stay_id=g.stay_id AND b.charttime>t-INTERVAL '1 h' AND b.charttime<=t
    ) pf
), points AS (
    SELECT stay_id, hr, t,
        CASE WHEN vent<100 THEN 4 WHEN vent<200 THEN 3 WHEN free<300 OR vent<300 THEN 2
             WHEN free<400 OR vent<400 THEN 1 END AS resp,
        CASE WHEN plt<20 THEN 4 WHEN plt<50 THEN 3 WHEN plt<100 THEN 2 WHEN plt<150 THEN 1 END AS coag,
        CASE WHEN bili>=12 THEN 4 WHEN bili>=6 THEN 3 WHEN bili>=2 THEN 2 WHEN bili>=1.2 THEN 1 END AS liver,
        CASE WHEN dop>15 OR epi>0.1 OR nor>0.1 THEN 4 WHEN dop>5 OR epi<=0.1 OR nor<=0.1 THEN 3
             WHEN dop>0 OR dob>0 THEN 2 WHEN map<70 THEN 1 END AS cardio,
        CASE WHEN gcs BETWEEN 13 AND 14 THEN 1 WHEN gcs BETWEEN 10 AND 12 THEN 2
             WHEN gcs BETWEEN 6 AND 9 THEN 3 WHEN gcs<6 THEN 4 END AS cns,
        CASE WHEN cr>=5 OR uo<200 THEN 4 WHEN cr>=3.5 OR uo<500 THEN 3
             WHEN cr>=2 THEN 2 WHEN cr>=1.2 THEN 1 END AS renal
    FROM inputs
), rolled AS (
    SELECT stay_id, hr, t, {organs} FROM points
    WINDOW w AS (PARTITION BY stay_id ORDER BY hr ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)
)
SELECT *, {total} AS sofa FROM rolled WHERE hr>=0 ORDER BY stay_id, hr
"""


def bundle(db, path, layout):
    root = path / PIN
    root.mkdir()
    origin = "TIMESTAMP '2000-01-02 00:00:00'"
    db.execute(f"CREATE VIEW clock AS SELECT {origin} AS t, row_number() OVER () AS k")
    tables = {
        "icustays": "k stay_id, k subject_id, k hadm_id",
        "icustay_times": f"k stay_id, t + INTERVAL '{layout} min' intime_hr, "
        "t + INTERVAL '31 h 30 min' outtime_hr",
        "vitalsign": "k stay_id, t charttime, 60 mbp",
        "gcs": "k stay_id, t - INTERVAL '22 h' charttime, 5 gcs",
        "complete_blood_count": "k hadm_id, t charttime, 19 platelet",
        "enzyme": "k hadm_id, t + INTERVAL '10 h' charttime, 6 bilirubin_total",
        "chemistry": "k hadm_id, t - INTERVAL '1 h' charttime, 3.5 creatinine",
        "urine_output_rate": "k stay_id, t charttime, 22 uo_tm_24hr, 182 urineoutput_24hr",
        "bg": "k subject_id, t charttime, 'ART.' specimen, 80 pao2fio2ratio",
        "ventilation": "k stay_id, t starttime, t + INTERVAL '1 h' endtime, "
        f"IF({layout}=0, 'InvasiveVent', 'NonInvasiveVent') ventilation_status",
        "dopamine": "k stay_id, t starttime, t + INTERVAL '1 h' endtime, 15 vaso_rate",
        "dobutamine": "k stay_id, t - INTERVAL '1 h' starttime, t endtime, 1 vaso_rate",
        "epinephrine": "k stay_id, t + INTERVAL '2 h' starttime, t + INTERVAL '3 h' endtime, 0.1 vaso_rate",
        "norepinephrine": "k stay_id, t starttime, t endtime, 1 vaso_rate",
    }
    for name, columns in tables.items():
        db.execute(f"CREATE TABLE {name} AS SELECT {columns} FROM clock")
    db.execute("INSERT INTO bg SELECT k, t, 'VEN.', 20 FROM clock")
    db.execute("INSERT INTO urine_output_rate SELECT k, t, 21, 0 FROM clock")
    db.execute("INSERT INTO gcs SELECT k + 1, t, 3 FROM clock")
    db.execute("INSERT INTO chemistry SELECT k + 1, t, 7 FROM clock")
    for name in tables:
        if name != "icustays":
            db.table(name).write_parquet(str(root / f"{name}.parquet"))
    db.sql("""
        SELECT stay_id, hadm_id, subject_id, t AS intime, t + INTERVAL '32 h' AS outtime
        FROM icustays, clock
        """).write_parquet(str(root / "icustays.parquet"))
    (path / "icustays.parquet").symlink_to(root / "icustays.parquet")


def against_sql(path, layout, relative):
    with duckdb.connect() as db:
        bundle(db, path, layout)
        expected = db.sql(
            REPLAY.format(
                organs=", ".join(
                    f"coalesce(max({x}) OVER w, 0) AS sofa_{x}" for x in ORGANS
                ),
                total=" + ".join(NAMES[1:]),
            )
        ).df()
    actual = load_concepts(
        list(NAMES),
        database="miiv",
        data_path=path,
        merge=False,
        verbose=False,
        keep_components=True,
        align_to_admission=relative,
        definition_versions=dict.fromkeys(NAMES, PIN),
    )
    times = pd.to_timedelta(expected.hr, unit="h") if relative else expected.t
    for name in NAMES:
        columns = [name] if name != "sofa" else list(NAMES)
        target = expected[["stay_id", *columns]].assign(charttime=times)
        if name == "sofa":
            target = target.rename(columns={x: f"{x}_24h" for x in NAMES[1:]})
        observed = actual[name].data.reset_index(drop=True)
        pd.testing.assert_frame_equal(
            observed[target.columns], target, check_dtype=False
        )


@pytest.mark.parametrize(("layout", "relative"), [(0, False), (1, True), (30, False)])
def test_pinned_sofa_matches_duckdb(tmp_path, layout, relative):
    against_sql(tmp_path, layout, relative)


def test_pinned_sofa_is_opt_in():
    for key in NAMES:
        assert PIN in registered_definition_versions(key, "miiv")
        assert PIN not in registered_definition_versions(key, "eicu")


def test_sql_replay_rejects_23_hour_mutant(tmp_path):
    query = sofa_mimic._query
    with patch.object(
        sofa_mimic,
        "_query",
        lambda *args: query(*args).replace("23 PRECEDING", "22 PRECEDING"),
    ):
        with pytest.raises(AssertionError):
            against_sql(tmp_path, 0, False)
