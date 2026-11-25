WITH duration_weights AS (
    SELECT stay_id, weight_type, weight,
        ROW_NUMBER() OVER (PARTITION BY stay_id ORDER BY weight_type <> 'admit', starttime, weight) AS first_rank,
        ROW_NUMBER() OVER (PARTITION BY stay_id, weight_type ORDER BY starttime, weight) AS type_rank
    FROM mimiciv_derived.weight_durations
), measures AS (
    SELECT stay_id, MAX(weight) FILTER (WHERE first_rank = 1) AS value,
        MAX(weight) FILTER (WHERE weight_type = 'daily' AND type_rank = 1) AS daily_weight
    FROM duration_weights
    GROUP BY stay_id
), pounds AS (
    SELECT stay_id, valuenum * 0.45359237 AS converted_pounds
    FROM mimiciv_icu.chartevents
    WHERE itemid = 226531 AND valuenum * 0.45359237 BETWEEN 1 AND 500
    QUALIFY ROW_NUMBER() OVER (PARTITION BY stay_id ORDER BY charttime, valuenum) = 1
)
SELECT COALESCE(m.stay_id, p.stay_id) AS stay_id, value, daily_weight, converted_pounds
FROM measures m FULL OUTER JOIN pounds p USING (stay_id)
