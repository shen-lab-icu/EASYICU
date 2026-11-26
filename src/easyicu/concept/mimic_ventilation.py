from ..datasource import _get_duckdb_connection

CHART_VENT_DEFINITION = "chart_mimic_v301_endcarry_gap14h_trachsep"
_SETTING_ITEMS = (*range(224684, 224692), 224696, 224700, 220339, 223835)
_MODE_ITEMS = (223849, 229314, 223848)
_OXYGEN_ITEMS = (223834, 227582, 227287, 226732)
_CHART_EPISODES = """
WITH chart AS (SELECT * REPLACE (charttime::TIMESTAMP AS charttime) FROM _chart_rows), settings AS (
    SELECT subject_id, max(stay_id) AS stay_id, charttime,
        max(valuenum) FILTER (itemid = 224688) AS respiratory_rate_set,
        max(valuenum) FILTER (itemid = 224690) AS respiratory_rate_total,
        max(valuenum) FILTER (itemid = 224689) AS respiratory_rate_spontaneous,
        max(valuenum) FILTER (itemid = 224687) AS minute_volume,
        max(valuenum) FILTER (itemid = 224684) AS tidal_volume_set,
        max(valuenum) FILTER (itemid = 224685) AS tidal_volume_observed,
        max(valuenum) FILTER (itemid = 224686) AS tidal_volume_spontaneous,
        max(valuenum) FILTER (itemid = 224696) AS plateau_pressure,
        max(valuenum) FILTER (itemid IN (220339, 224700) AND valuenum BETWEEN 0 AND 100) AS peep,
        max(CASE WHEN valuenum BETWEEN 0.20 AND 1 THEN valuenum * 100
                 WHEN valuenum BETWEEN 20 AND 100 THEN valuenum END)
            FILTER (itemid = 223835) AS fio2,
        max(valuenum) FILTER (itemid = 224691) AS flow_rate,
        max(value) FILTER (itemid = 223849) AS ventilator_mode,
        max(value) FILTER (itemid = 229314) AS ventilator_mode_hamilton,
        max(value) FILTER (itemid = 223848) AS ventilator_type
    FROM chart WHERE stay_id IS NOT NULL AND value IS NOT NULL
        AND itemid NOT IN (223834, 227582, 227287, 226732) GROUP BY ALL
), flow AS (
    SELECT *, CASE WHEN itemid = 227582 THEN 223834 ELSE itemid END AS flow_item
    FROM chart WHERE itemid IN (223834, 227582, 227287) AND value IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY subject_id, charttime, flow_item
                               ORDER BY CAST(storetime AS TIMESTAMP) DESC NULLS LAST) = 1
), devices AS (
    SELECT subject_id, charttime, max(stay_id) AS stay_id,
        list(value ORDER BY value NULLS FIRST) AS labels
    FROM chart WHERE itemid = 226732 GROUP BY ALL
), oxygen AS (
    SELECT f.subject_id, max(coalesce(f.stay_id, d.stay_id)) AS stay_id, f.charttime,
        max(f.valuenum) FILTER (flow_item = 223834) AS o2_flow,
        max(f.valuenum) FILTER (flow_item = 227287) AS o2_flow_additional,
        first(d.labels[:4]) AS device_labels
    FROM flow f LEFT JOIN devices d USING (subject_id, charttime) GROUP BY ALL
), classified AS (
    SELECT stay_id, charttime, CASE
        WHEN device_labels[1] IN ('Tracheostomy tube', 'Trach mask ') THEN 'Tracheostomy'
        WHEN device_labels[1] = 'Endotracheal tube' OR ventilator_mode IN (
            '(S) CMV', 'APRV', 'APRV/Biphasic+ApnPress', 'APRV/Biphasic+ApnVol', 'APV (cmv)',
            'Ambient', 'Apnea Ventilation', 'CMV', 'CMV/ASSIST', 'CMV/ASSIST/AutoFlow',
            'CMV/AutoFlow', 'CPAP/PPS', 'CPAP/PSV', 'CPAP/PSV+Apn TCPL', 'CPAP/PSV+ApnPres',
            'CPAP/PSV+ApnVol', 'MMV', 'MMV/AutoFlow', 'MMV/PSV', 'MMV/PSV/AutoFlow', 'P-CMV',
            'PCV+', 'PCV+/PSV', 'PCV+Assist', 'PRES/AC', 'PRVC/AC', 'PRVC/SIMV', 'PSV/SBT',
            'SIMV', 'SIMV/AutoFlow', 'SIMV/PRES', 'SIMV/PSV', 'SIMV/PSV/AutoFlow', 'SIMV/VOL',
            'SYNCHRON MASTER', 'SYNCHRON SLAVE', 'VOL/AC') OR ventilator_mode_hamilton IN (
            'APRV', 'APV (cmv)', 'Ambient', '(S) CMV', 'P-CMV', 'SIMV', 'APV (simv)', 'P-SIMV',
            'VS', 'ASV') THEN 'InvasiveVent'
        WHEN device_labels[1] IN ('Bipap mask ', 'CPAP mask ')
            OR ventilator_mode_hamilton IN ('DuoPaP', 'NIV', 'NIV-ST') THEN 'NonInvasiveVent'
        WHEN device_labels[1] = 'High flow nasal cannula' THEN 'HFNC'
        WHEN device_labels[1] IN ('Non-rebreather', 'Face tent', 'Aerosol-cool', 'Venti mask ',
            'Medium conc mask ', 'Ultrasonic neb', 'Vapomist', 'Oxymizer', 'High flow neb',
            'Nasal cannula') THEN 'SupplementalOxygen'
        WHEN device_labels[1] = 'None' THEN 'None' END AS ventilation_status
    FROM settings FULL JOIN oxygen USING (stay_id, charttime)
    WHERE stay_id IS NOT NULL AND charttime IS NOT NULL
), neighbors AS (
    SELECT *, lag(ventilation_status) OVER w AS previous_status,
        lag(charttime) OVER w AS previous_time, lead(charttime) OVER w AS next_time
    FROM classified WHERE ventilation_status IS NOT NULL
    WINDOW w AS (PARTITION BY stay_id ORDER BY charttime)
), numbered AS (
    SELECT *, sum(CASE WHEN ventilation_status IS DISTINCT FROM previous_status
        OR charttime - previous_time >= INTERVAL '14 hours' THEN 1 ELSE 0 END)
        OVER (PARTITION BY stay_id ORDER BY charttime) AS episode
    FROM neighbors
), episodes AS (
    SELECT stay_id, min(charttime) AS starttime, max(ventilation_status) AS ventilation_status,
        max(CASE WHEN next_time - charttime < INTERVAL '14 hours'
                 THEN next_time ELSE charttime END) AS endtime
    FROM numbered GROUP BY stay_id, episode HAVING min(charttime) <> max(charttime)
)
SELECT stay_id, starttime, least(endtime, outtime::TIMESTAMP) AS endtime, ventilation_status
FROM episodes JOIN _icustays USING (stay_id)
WHERE outtime IS NOT NULL AND starttime < outtime::TIMESTAMP
"""


def validate_chart_vent_definition(data_source, vent_definition):
    if vent_definition != CHART_VENT_DEFINITION:
        raise ValueError("Unknown ventilation definition")
    if data_source.config.name != "miiv":
        raise ValueError("Chart ventilation requires a MIMIC-IV source")


def ventilation_episodes(data_source, *, vent_definition="procedure_v1"):
    """Return absolute chart intervals, or None to select the existing procedure producer."""
    if vent_definition == "procedure_v1":
        return None
    validate_chart_vent_definition(data_source, vent_definition)
    columns = "subject_id stay_id charttime storetime itemid value valuenum".split()
    item_filter = ("itemid", _SETTING_ITEMS + _MODE_ITEMS + _OXYGEN_ITEMS)
    read_raw = data_source._load_raw_frame
    _chart_rows = read_raw("chartevents", columns, concept_itemid_filter=item_filter)
    _icustays = read_raw("icustays", ["stay_id", "outtime"])
    return _get_duckdb_connection().sql(_CHART_EPISODES).df()
