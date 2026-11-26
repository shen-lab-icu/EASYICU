-- Recompute the rate on the stock anchors with proportional window trimming.
WITH periods AS (
    SELECT stay_id, charttime, urineoutput,
        COALESCE(LAG(charttime) OVER (PARTITION BY stay_id ORDER BY charttime),
                 charttime - INTERVAL '1 hour') AS starts
    FROM mimiciv_derived.urine_output
), durations AS (
    SELECT *, DATE_DIFF('second', starts, charttime) / 3600.0 AS span
    FROM periods
), segments AS (
    SELECT *, SUM(CAST(span > 12 AS INTEGER)) OVER (
        PARTITION BY stay_id ORDER BY charttime ROWS UNBOUNDED PRECEDING
    ) AS segment
    FROM durations
), rates AS (
    SELECT u.stay_id, u.charttime, u.weight, w.hours,
        CASE w.hours
            WHEN 6 THEN u.uo_rt_6hr
            WHEN 12 THEN u.uo_rt_12hr
            ELSE u.uo_rt_24hr
        END AS stock_rate
    FROM mimiciv_derived.kdigo_uo u
    JOIN mimiciv_icu.icustays s USING (stay_id)
    CROSS JOIN (VALUES (6), (12), (24)) w(hours)
    WHERE u.charttime >= s.intime AND u.charttime < s.intime + INTERVAL '168 hours'
), anchors AS (
    SELECT *
    FROM rates
    WHERE stock_rate IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY stay_id, hours ORDER BY charttime DESC, stock_rate) = 1
), overlap AS (
    SELECT a.stay_id, a.hours, a.weight, p.urineoutput, p.span,
        DATE_DIFF('second', GREATEST(p.starts, a.charttime - (a.hours * INTERVAL '1 hour')),
                            p.charttime) / 3600.0 AS covered
    FROM anchors a
    JOIN segments latest ON latest.stay_id = a.stay_id AND latest.charttime = a.charttime
    JOIN segments p ON p.stay_id = a.stay_id AND p.segment = latest.segment
        AND p.charttime > a.charttime - (a.hours * INTERVAL '1 hour') AND p.charttime <= a.charttime
    WHERE p.span > 0 AND p.span <= 12 AND p.urineoutput >= 0
)
SELECT stay_id, hours, SUM(urineoutput * covered / span) / SUM(covered) / weight AS rate
FROM overlap
GROUP BY stay_id, hours, weight
HAVING SUM(covered) >= hours AND (hours <> 6 OR SUM(covered) < 12) AND weight > 0
