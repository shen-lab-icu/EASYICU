-- Recompute the stock lowest-prior rule with one selector change at a time.
WITH lab_values AS (
    SELECT s.stay_id, s.intime, e.charttime, e.itemid, e.valuenum
    FROM mimiciv_icu.icustays s
    JOIN mimiciv_hosp.labevents e ON e.subject_id = s.subject_id
        AND e.charttime BETWEEN s.intime - INTERVAL '7 days' AND s.outtime
    WHERE e.itemid IN (50912, 52546, 52024) AND e.valuenum BETWEEN 0 AND 150
), chart_values AS (
    SELECT s.stay_id, s.intime, e.charttime, e.itemid, e.valuenum
    FROM mimiciv_icu.icustays s
    JOIN mimiciv_icu.chartevents e ON e.stay_id = s.stay_id
        AND e.charttime BETWEEN s.intime - INTERVAL '7 days' AND s.outtime
    WHERE e.itemid IN (220615, 229761) AND e.valuenum BETWEEN 0 AND 150
), means AS (
    SELECT stay_id, intime, charttime, probe, AVG(valuenum) AS creat
    FROM (SELECT * FROM lab_values UNION ALL SELECT * FROM chart_values) e
    CROSS JOIN (VALUES ('itemids'), ('cap'), ('itemids_and_cap')) opts(probe)
    WHERE (probe <> 'cap' OR itemid = 50912) AND (probe = 'itemids' OR valuenum <= 25)
    GROUP BY stay_id, intime, charttime, probe
), prior AS (
    SELECT stay_id, probe, charttime, intime,
        MIN(creat) OVER (
            PARTITION BY stay_id, probe ORDER BY charttime
            RANGE BETWEEN INTERVAL '48 hours' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS creat_low_past_48hr,
        MIN(creat) OVER (
            PARTITION BY stay_id, probe ORDER BY charttime
            RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS creat_low_past_7day
    FROM means
)
SELECT stay_id, probe, FLOOR(DATE_DIFF('second', intime, charttime) / 3600) AS hour,
    AVG(creat_low_past_48hr) AS creat_low_past_48hr,
    AVG(creat_low_past_7day) AS creat_low_past_7day
FROM prior
WHERE charttime >= intime AND charttime < intime + INTERVAL '168 hours'
GROUP BY stay_id, probe, hour
