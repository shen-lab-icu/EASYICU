WITH criterion AS (
    SELECT d.stay_id, d.charttime, s.outtime, d.aki_stage_creat, d.aki_stage_uo, d.aki_stage_crrt,
        CASE ?
            WHEN 'kdigo_creat' THEN d.aki_stage_creat
            WHEN 'kdigo_uo' THEN d.aki_stage_uo
            ELSE d.aki_stage
        END AS stage,
        CASE ?
            WHEN 'kdigo_creat' THEN d.aki_stage_creat > 0
                OR COALESCE(d.creat_low_past_48hr, d.creat_low_past_7day) IS NOT NULL
            WHEN 'kdigo_uo' THEN d.aki_stage_uo > 0
                OR (d.uo_rt_6hr IS NOT NULL AND d.charttime > s.intime + INTERVAL '6 hours')
            ELSE d.aki_stage > 0 OR (d.aki_stage_creat = 0
                AND COALESCE(d.creat_low_past_48hr, d.creat_low_past_7day) IS NOT NULL)
        END AS assessed
    FROM mimiciv_derived.kdigo_stages d
    JOIN mimiciv_icu.icustays s USING (stay_id)
    WHERE d.charttime >= s.intime + (? * INTERVAL '1 hour')
        AND d.charttime < s.intime + (? * INTERVAL '1 hour')
)
SELECT stay_id, MAX(stage) AS value, BOOL_OR(assessed) AS seen,
    MAX(stage) FILTER (WHERE charttime < outtime) AS icu_discharge_clip,
    MAX(stage) FILTER (WHERE assessed) AS criterion_assessment_rule,
    MAX(GREATEST(COALESCE(aki_stage_creat, 0), COALESCE(aki_stage_crrt, 0))) AS urine_only_stage,
    MAX(GREATEST(COALESCE(aki_stage_creat, 0), COALESCE(aki_stage_uo, 0))) AS crrt_only_stage
FROM criterion
GROUP BY stay_id
