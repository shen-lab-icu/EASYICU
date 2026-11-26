-- kdigo_stages.sql uses crrt.sql with a mode recorded.
-- rrt.sql contributes a separate active-dialysis sensitivity definition.
WITH evidence AS (
    SELECT stay_id, charttime, TRUE AS native
    FROM mimiciv_derived.crrt
    WHERE crrt_mode IS NOT NULL
    UNION ALL
    SELECT stay_id, charttime, FALSE AS native
    FROM mimiciv_derived.rrt
    WHERE dialysis_active = 1
)
SELECT e.stay_id, MAX(3) FILTER (WHERE native) AS value, BOOL_OR(native) AS seen,
    MAX(3) FILTER (WHERE native AND e.charttime < s.outtime) AS icu_discharge_clip,
    MAX(3) AS all_active_rrt
FROM evidence e JOIN mimiciv_icu.icustays s USING (stay_id)
WHERE e.charttime >= s.intime + (? * INTERVAL '1 hour')
  AND e.charttime < s.intime + (? * INTERVAL '1 hour')
GROUP BY e.stay_id
