import duckdb

from ..datasource import FilterOp, FilterSpec
from ..table import ICUTable
from .stay_tables import selected_stay_ids

KEY = "norepi_equiv_interval_v1"
ITEMS = (221289, 221662, 221749, 221906, 222315, 229630, 229632)


def interval_nee_peak(events, clocks, *, dopamine=150):
    query = """
        WITH rates AS (
          SELECT stay_id, greatest(starttime, intime) lo,
                 least(endtime, intime + INTERVAL '24 hours') hi,
                 CASE WHEN itemid IN (229630,229632) THEN 221749 ELSE itemid END drug,
                 CASE
                   WHEN itemid = 221906 AND rateuom = 'mg/kg/min'
                        AND patientweight IS DISTINCT FROM 1 THEN rate * 1000
                   WHEN itemid IN (221749,229630,229632) AND rateuom = 'mcg/min'
                        THEN rate / nullif(patientweight, 0) / 10
                   WHEN itemid IN (221749,229630,229632) THEN rate / 10
                   WHEN itemid = 221662 THEN rate / ?
                   WHEN itemid = 222315 AND rateuom = 'units/min' THEN rate * 2.5
                   WHEN itemid = 222315 THEN rate * 2.5 / 60
                   ELSE rate END dose
          FROM events JOIN clocks USING (stay_id)
          WHERE itemid IN (SELECT unnest(?)) AND starttime < intime + INTERVAL '24 hours'
            AND endtime > intime AND endtime > starttime
        ), knots AS (
          SELECT DISTINCT stay_id, unnest([lo, hi]) t FROM rates WHERE dose IS NOT NULL
        ), agents AS (
          SELECT k.stay_id, t, drug, max(dose) dose FROM knots k JOIN rates r
            ON k.stay_id = r.stay_id AND t >= lo AND t < hi GROUP BY k.stay_id, t, drug
        )
        SELECT stay_id, max(total) AS norepi_equiv_interval_v1
        FROM (SELECT stay_id, t, sum(dose) total FROM agents GROUP BY stay_id, t)
        WHERE total IS NOT NULL GROUP BY stay_id ORDER BY stay_id
        """
    with duckdb.connect(config={"threads": 1}) as conn:
        return conn.execute(query, [dopamine, list(ITEMS)]).df()


def load_interval_nee(source, patient_ids, option):
    if option != KEY or source.config.name not in {"miiv", "miiv_demo"}:
        raise ValueError(f"Select {KEY} on a MIMIC-IV source")
    stays = selected_stay_ids(patient_ids, "stay_id")
    scope = [] if stays is None else [FilterSpec("stay_id", FilterOp.IN, stays)]
    clocks = source.load_table("icustays", columns=["stay_id", "intime"], filters=scope)
    cols = "stay_id itemid starttime endtime rate rateuom patientweight".split()
    drugs = FilterSpec("itemid", FilterOp.IN, list(ITEMS))
    events = source.load_table("inputevents", columns=cols, filters=[*scope, drugs])
    peak = interval_nee_peak(events.data, clocks.data).rename(
        columns={KEY: "norepi_equiv"}
    )
    peak.attrs["definition"] = KEY
    peak.attrs["method"] = "First-day peak concurrent sum with dopamine/150"
    peak.attrs["extra_phenylephrine_items"] = (229630, 229632)
    return ICUTable(peak, id_columns=["stay_id"], value_column="norepi_equiv")
