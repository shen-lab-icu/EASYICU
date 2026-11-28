"""Conformance specs for vasoactive and other medication concepts."""

from __future__ import annotations

import pandas as pd

from easyicu.concept.dose_rate import collapse_spans, interval_rates, source_rate_scope
from easyicu.concept.eicu_medication_evidence import _positive_dose
from easyicu.concept.loader import load_concept_dict_cached
from easyicu.utils.callback_utils import normalize_mv_rate

from .core import ConceptSpec, ID, equal, hours, reduce_window, unwrap

NO_REFERENCE = {"rocuronium": "Absent from mimic-code neuroblock.sql and pinned SQL."}
_DRUGS = (
    ("dobu", "dobutamine", 1.0, True),
    ("dopa", "dopamine", 1.0, True),
    ("epi", "epinephrine", 1.0, True),
    ("phn", "phenylephrine", 1.0, False),
    ("adh", "vasopressin", 60.0, False),
    ("milrinone", "milrinone", 1.0, False),
)
RATES = {f"{p}_{s}": (t, d, sf) for p, t, d, sf in _DRUGS for s in ("rate", "rate_max")}
DURS = {f"{p}_dur": t for p, t, _, _ in _DRUGS[:3]} | {"norepi_dur": "norepinephrine"}
NEUROBLOCK = {"cisatracurium": 221555, "vecuronium": 222062}
_RX = {
    "abx_24h": ("abx", "antibiotic", "stay_id", (0, 24), False),
    "abx_stay": ("abx", "antibiotic", "stay_id", None, True),
    "nsaid_24h": ("nsaid", "nsaid", "hadm_id", (0, 24), False),
}
_FROM = "FROM mimiciv_icu.icustays i LEFT JOIN mimiciv_derived."
_OV24 = "t.endtime > i.intime AND t.starttime < i.intime + INTERVAL '24 hours' AND t.endtime > t.starttime"
_ST_STOCK = "t.starttime >= i.intime - INTERVAL '6 hours' AND t.starttime <= i.intime + INTERVAL '24 hours'"
_ST24 = "t.starttime >= i.intime AND t.starttime < i.intime + INTERVAL '24 hours'"
_LOS_SQL = "SELECT stay_id, EXTRACT(EPOCH FROM (outtime - intime))/3600.0 AS value FROM mimiciv_icu.icustays"


def _series(ctx, query: str) -> pd.Series:
    return ctx.sql(query).set_index(ID)["value"].reindex(ctx.stays)


def rate_ref(ctx, spec: ConceptSpec) -> pd.Series:
    table, div, _ = RATES[spec.key]
    cond = _ST_STOCK if spec.name.endswith("_stock") else _OV24
    q = f"SELECT i.stay_id, MAX(t.vaso_rate)/{div} AS value {_FROM}{table} t ON t.stay_id=i.stay_id AND {cond} GROUP BY i.stay_id"
    return _series(ctx, q)


def closed_rate_kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    table = ctx.load([spec.key], stays, tables=True)[spec.key]
    frame = unwrap(table)
    if frame.empty:
        return pd.Series(float("nan"), index=stays, dtype="float64")
    t = hours(frame[getattr(table, "index_column", None) or "charttime"])
    lo, hi = spec.window
    return frame.loc[t.ge(lo) & t.le(hi)].groupby(ID)[spec.key].max().reindex(stays)


def dur_ref(ctx, spec: ConceptSpec) -> pd.Series:
    table = DURS[spec.key]
    q = (
        f"WITH ep AS (SELECT t.stay_id, t.linkorderid, SUM(EXTRACT(EPOCH FROM (t.endtime - t.starttime)))/3600.0 AS dur_h "
        f"FROM mimiciv_derived.{table} t JOIN mimiciv_icu.icustays i USING (stay_id) WHERE t.endtime > t.starttime "
        "GROUP BY t.stay_id, t.linkorderid, i.intime "
        "HAVING MIN(t.starttime) >= i.intime AND MIN(t.starttime) < i.intime + INTERVAL '24 hours') "
        "SELECT i.stay_id, MAX(ep.dur_h) AS value FROM mimiciv_icu.icustays i LEFT JOIN ep USING (stay_id) GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def neuroblock_ref(ctx, spec: ConceptSpec) -> pd.Series:
    iid = NEUROBLOCK[spec.key]
    q = (
        f"SELECT i.stay_id, CASE WHEN COUNT(t.orderid)>0 THEN 1 ELSE 0 END AS value {_FROM}neuroblock t "
        f"ON t.stay_id=i.stay_id AND {_ST24} AND t.drug_rate IS NOT NULL AND EXISTS (SELECT 1 FROM mimiciv_icu.inputevents e "
        f"WHERE e.stay_id=t.stay_id AND e.orderid=t.orderid AND e.itemid={iid}) GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def rx_ref(ctx, spec: ConceptSpec) -> pd.Series:
    _, table, col, _, use_out = _RX[spec.name]
    end = "i.outtime" if use_out else "LEAST(i.outtime, i.intime + INTERVAL '24 hours')"
    q = (
        f"SELECT i.stay_id, CASE WHEN COUNT(t.{col})>0 THEN 1 ELSE 0 END AS value {_FROM}{table} t "
        f"ON t.{col}=i.{col} AND t.starttime >= i.intime AND t.starttime < {end} GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def binary_kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    table = ctx.load([spec.key], stays, tables=True)[spec.key]
    frame = unwrap(table)
    if frame.empty:
        return pd.Series(dtype=float, index=pd.Index([], name=ID))
    frame = frame.assign(
        **{spec.key: frame[spec.key].where(frame[spec.key].isin((0, 1)))}
    )
    clock = getattr(table, "index_column", None) or "charttime"
    if spec.name in _RX:
        if "ldcvm_los" not in ctx.scratch:
            ctx.scratch["ldcvm_los"] = _series(ctx, _LOS_SQL)
        t = hours(frame[clock])
        hi = (
            frame[ID]
            .map(ctx.scratch["ldcvm_los"])
            .clip(upper=spec.window[1] if spec.window else None)
        )
        pos = frame.loc[t.ge(0) & t.lt(hi)].groupby(ID)[spec.key].max()
    else:
        pos = reduce_window(frame, spec.key, spec.window, "max", clock)
    return pos.astype(float)


def _source(key, table):
    return next(
        s
        for s in load_concept_dict_cached()[key]["sources"]["miiv"]
        if s["table"] == table
    )


def _item_codes(source):
    ids = source["ids"]
    return ids if isinstance(ids, list) else [ids]


def _rate_hourly(frame, spec):
    definition = load_concept_dict_cached()[spec.key]
    frame = normalize_mv_rate(frame, spec.key, "rate", "rateuom")
    with source_rate_scope(spec.key, None, capture=True):
        spans = interval_rates(
            frame,
            ids=[ID],
            index="hour",
            value="rate",
            starts=frame["hour"],
            ends=frame["stop"],
            channel="orderid",
        )
    return collapse_spans(
        spans,
        ids=[ID],
        index="hour",
        value="rate",
        minimum=definition["min"],
        maximum=definition["max"],
        maximum_rate=spec.key.endswith("_max"),
    )


def _rate_alt(ctx, spec):
    stock = spec.name.endswith("_stock")
    lo, hi = spec.window
    frame = ctx.sql(
        """
        SELECT e.stay_id, e.orderid, e.rate, e.rateuom, e.patientweight,
               epoch(e.starttime-i.intime)/3600 AS hour, epoch(e.endtime-i.intime)/3600 AS stop
        FROM mimiciv_icu.inputevents e JOIN mimiciv_icu.icustays i USING (stay_id)
        WHERE e.itemid = ANY(?) AND lower(trim(coalesce(e.statusdescription, ''))) <> 'rewritten'
          AND (e.endtime > i.intime + ? * INTERVAL '1 hour'
               OR e.starttime >= i.intime + ? * INTERVAL '1 hour')
          AND e.starttime < i.intime + ? * INTERVAL '1 hour'
        """,
        [_item_codes(_source(spec.key, "inputevents")), lo, lo, hi + int(stock)],
    )
    frame["stop"] = frame["stop"].clip(upper=hi + int(stock))
    hourly = _rate_hourly(frame, spec)
    t = hourly["hour"]
    inside = t.between(lo, hi, inclusive="both" if stock else "left")
    return hourly.loc[inside].groupby(ID)["rate"].max()


def _duration_alt(ctx, spec):
    return ctx.sql(
        """
        WITH clipped AS (
          SELECT e.stay_id, e.linkorderid, i.intime, e.starttime,
                 least(e.endtime, coalesce(i.outtime, i.intime + i.los * INTERVAL '1 day')) AS stop
          FROM mimiciv_icu.inputevents e JOIN mimiciv_icu.icustays i USING (stay_id)
          WHERE e.itemid = ANY(?) AND e.endtime IS NOT NULL
            AND coalesce(i.outtime, i.intime + i.los * INTERVAL '1 day') IS NOT NULL
            AND lower(trim(coalesce(e.statusdescription, ''))) NOT IN
                ('rewritten', 'cancelled', 'canceled', 'flushed', 'bolus')
        ), segments AS (
          SELECT *, max(stop) OVER (
            PARTITION BY stay_id, linkorderid ORDER BY starttime, stop
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
          ) AS previous_end
          FROM clipped WHERE stop > starttime
        ), numbered AS (
          SELECT *, count(*) FILTER (
            WHERE previous_end IS NULL OR starttime > previous_end + INTERVAL '5 minutes'
          ) OVER (PARTITION BY stay_id, linkorderid ORDER BY starttime, stop) AS episode
          FROM segments
        ), episodes AS (
          SELECT stay_id, min(starttime) AS episode_start, max(stop) AS episode_end, intime
          FROM numbered GROUP BY stay_id, linkorderid, episode, intime
        )
        SELECT stay_id, max(epoch(episode_end-episode_start)/3600) AS value
        FROM episodes WHERE episode_start >= intime AND episode_start < intime + INTERVAL '24 hours'
        GROUP BY stay_id
        """,
        [_item_codes(_source(spec.key, "inputevents"))],
    ).set_index(ID)["value"]


def _abx_prescriptions(ctx):
    source = _source("abx", "prescriptions")
    rx = ctx.sql(
        """
        SELECT i.stay_id, p.drug, p.route, p.dose_val_rx,
               floor(epoch(p.starttime-i.intime)/3600) AS hour,
               p.starttime < i.outtime AS before_discharge,
               p.starttime < i.intime AND EXISTS (
                   SELECT 1 FROM mimiciv_icu.icustays prior
                   WHERE prior.hadm_id = i.hadm_id AND prior.intime < i.intime
                     AND p.starttime >= prior.intime AND p.starttime < prior.outtime
               ) AS prior_icu_onset,
               EXISTS (
                   SELECT 1 FROM mimiciv_icu.icustays earlier
                   WHERE earlier.hadm_id = i.hadm_id AND earlier.outtime < i.outtime
                     AND p.starttime <= earlier.outtime
               ) AS earlier_discharge
        FROM mimiciv_icu.icustays i JOIN mimiciv_hosp.prescriptions p USING (hadm_id)
        WHERE p.stoptime > greatest(p.starttime, i.intime) AND i.outtime IS NOT NULL
          AND p.starttime < greatest(i.outtime + INTERVAL '1 hour', i.intime + INTERVAL '24 hours')
        """
    )
    valid = (
        rx["drug"]
        .astype("string")
        .str.contains(source["regex"], case=False, regex=True, na=False)
    )
    for column, pattern in source["exclude_regex"].items():
        valid &= ~rx[column].astype("string").str.contains(
            pattern, regex=True, na=False
        )
    valid &= _positive_dose(rx["dose_val_rx"]).fillna(False)
    return rx.loc[
        valid, [ID, "hour", "before_discharge", "prior_icu_onset", "earlier_discharge"]
    ].assign(hour=lambda x: x["hour"].clip(lower=0))


def _abx_inputs(ctx):
    source = _source("abx", "inputevents")
    frame = ctx.sql(
        """
        SELECT e.stay_id, d.label, epoch(e.starttime-i.intime)/3600 AS hour
        FROM mimiciv_icu.inputevents e JOIN mimiciv_icu.icustays i USING (stay_id)
        JOIN mimiciv_icu.d_items d USING (itemid)
        WHERE e.itemid = ANY(?) AND lower(trim(coalesce(e.statusdescription, ''))) <> 'rewritten'
          AND (e.amount > 0 OR e.rate > 0)
        """,
        [_item_codes(source)],
    )
    selected = (
        frame["label"]
        .astype("string")
        .str.contains(source["antibacterial_regex"], case=False, regex=True, na=False)
    )
    return frame.loc[selected, [ID, "hour"]]


def _abx_alternates(ctx, spec):
    if "ldcvm_abx_first" not in ctx.scratch:
        rx, inputs = _abx_prescriptions(ctx), _abx_inputs(ctx)
        during = rx.loc[rx["before_discharge"]]
        ctx.scratch["ldcvm_abx_first"] = pd.DataFrame(
            {
                "rx_overlap": during.groupby(ID)["hour"].min(),
                "rx_onset": during.loc[~during["prior_icu_onset"]]
                .groupby(ID)["hour"]
                .min(),
                "rx_hourly": rx.groupby(ID)["hour"].min(),
                "rx_discharge_roll": rx.loc[~rx["earlier_discharge"]]
                .groupby(ID)["hour"]
                .min(),
                "icu_input": inputs.loc[inputs["hour"].ge(0)].groupby(ID)["hour"].min(),
            }
        ).reindex(ctx.stays)
    if "ldcvm_los" not in ctx.scratch:
        ctx.scratch["ldcvm_los"] = _series(ctx, _LOS_SQL)
    hi = ctx.scratch["ldcvm_los"].clip(upper=24 if spec.window else None)
    first = ctx.scratch["ldcvm_abx_first"]
    overlap, inputs = first["rx_overlap"].lt(hi), first["icu_input"].lt(hi)
    yield overlap | inputs
    # Attribute prescriptions that started in an earlier ICU stay to that stay.
    yield first["rx_onset"].lt(hi) | inputs
    if ctx.layer == "L1" and spec.window:
        # L1 applies the requested first-day endpoint to both sources.
        end = spec.window[1]
        yield first["rx_hourly"].lt(end) | first["icu_input"].lt(end)
        # Roll prescription onset to the first same-admission ICU discharge at or after it.
        yield first["rx_discharge_roll"].lt(end) | first["icu_input"].lt(end)
    if ctx.layer == "L2":
        # L2 applies discharge to the projected prescription hour.
        yield first["rx_hourly"].lt(hi) | inputs


def _nsaid_evidence(ctx):
    """Project confirmed doses as one and leave all other roster entries unknown."""
    if "ldcvm_nsaid" not in ctx.scratch:
        route = (
            r"(?:PO|NG|OG|PO/NG|PO/OG|NG/OG|ORAL|SL|G TUBE|J TUBE|PEG|"
            r"IV(?:PB|P)?|INTRAVENOUS|IM|INTRAMUSCULAR)(?: +(?:DRIP|PUSH|PIGGYBACK|INFUSION|BOLUS))?"
        )
        frame = ctx.sql(
            r"""
            WITH detail AS (
              SELECT i.stay_id, e.subject_id, e.emar_id, e.emar_seq, e.pharmacy_id,
                     bool_or(regexp_full_match(upper(trim(d.route)), ?)) IS TRUE AS systemic
              FROM mimiciv_hosp.emar e JOIN mimiciv_icu.icustays i USING (subject_id, hadm_id)
              JOIN mimiciv_hosp.emar_detail d USING (subject_id, emar_id, emar_seq)
              WHERE e.charttime >= i.intime AND e.charttime < i.outtime
                AND e.charttime < i.intime + INTERVAL '24 hours'
                AND regexp_matches(e.medication, ?)
                AND lower(trim(e.event_txt)) IN ('administered', 'delayed administered',
                    'partial administered', 'administered in other location', 'started', 'delayed started', 'restarted')
              GROUP BY ALL
              HAVING bool_or(d.parent_field_ordinal IS NOT NULL AND length(trim(d.dose_given)) <= 20
                  AND regexp_full_match(trim(d.dose_given), '\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)')
                  AND try_cast(trim(d.dose_given) AS DOUBLE) > 0)
                AND bool_or(upper(trim(d.complete_dose_not_given)) IN ('Y', 'YES')) IS NOT TRUE
                AND bool_or(trim(d.route) <> '' AND NOT regexp_full_match(upper(trim(d.route)), ?)) IS NOT TRUE
            ), emar AS (
              SELECT DISTINCT a.stay_id FROM detail a
              WHERE a.systemic OR a.pharmacy_id IN (
                SELECT p.pharmacy_id FROM mimiciv_hosp.prescriptions p
                WHERE p.subject_id = a.subject_id AND p.pharmacy_id = a.pharmacy_id AND trim(p.route) <> ''
                GROUP BY p.pharmacy_id HAVING bool_and(regexp_full_match(upper(trim(p.route)), ?))
              )
            ), inputs AS (
              SELECT i.stay_id, bool_or(e.starttime < i.outtime) AS before_discharge
              FROM mimiciv_icu.inputevents e JOIN mimiciv_icu.icustays i USING (stay_id)
              WHERE e.itemid = ANY(?) AND lower(trim(coalesce(e.statusdescription, ''))) <> 'rewritten'
                AND (e.amount > 0 OR e.rate > 0) AND e.starttime >= i.intime
                AND e.starttime < i.intime + INTERVAL '24 hours'
              GROUP BY i.stay_id
            )
            SELECT i.stay_id,
                   CASE WHEN emar.stay_id IS NOT NULL OR inputs.stay_id IS NOT NULL THEN 1.0 END AS l1,
                   CASE WHEN emar.stay_id IS NOT NULL OR inputs.before_discharge THEN 1.0 END AS l2
            FROM mimiciv_icu.icustays i LEFT JOIN emar USING (stay_id) LEFT JOIN inputs USING (stay_id)
            """,
            [
                route,
                _source("nsaid", "emar")["regex"],
                route,
                route,
                _item_codes(_source("nsaid", "inputevents")),
            ],
        )
        if frame[ID].hasnans:
            raise ValueError("Null NSAID reference roster key")
        ctx.scratch["ldcvm_nsaid"] = frame.set_index(ID, verify_integrity=True)
    return ctx.scratch["ldcvm_nsaid"][ctx.layer.lower()].astype(float)


def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in ("L1", "L2") or (ctx.layer == "L1" and not spec.l1):
        return {}
    ref, easy = (s.reindex(ctx.stays).astype(float) for s in (ref, easy))
    mismatch = ~equal(ref, easy, spec)
    if not mismatch.any():
        return {}
    if spec.key == "nsaid":
        evidence = _nsaid_evidence(ctx)
        positive = evidence.reindex(ctx.stays).eq(1)
        on_roster = ctx.stays.isin(evidence.index)
        owner = "definition:lane-d-analgesic-exposure"
        return {
            "nsaid_source_evidence": (
                owner,
                mismatch & ref.eq(0) & easy.eq(1) & positive,
            ),
            "nsaid_unavailable_negative": (
                owner,
                mismatch & ref.eq(0) & easy.isna() & on_roster & ~positive,
            ),
        }
    if spec.key == "abx":
        l1 = ctx.layer == "L1"
        source = pd.Series(False, index=ctx.stays)
        unavailable = source.copy()
        for signal in _abx_alternates(ctx, spec):
            alt = signal.astype(float)
            known = ref.isin((0, 1)) & easy.isin((0, 1))
            source |= known & mismatch & ~equal(ref, alt, spec) & equal(alt, easy, spec)
            unavailable |= mismatch & l1 & ref.eq(0) & ~signal & easy.isna()
        owner = "definition:lane-d-antimicrobial-exposure"
        return {
            "abx_source_evidence": (owner, source),
            "abx_unavailable_negative": (owner, unavailable),
        }
    duration = spec.key in DURS
    project = _duration_alt if duration else _rate_alt
    rule, owner = (
        ("infusion_episode", "infusion-durations")
        if duration
        else ("hourly_rate", "medication-rates")
    )
    alternates = ctx.scratch.setdefault("ldcvm_alt", {})
    if spec.name not in alternates:
        alternates[spec.name] = project(ctx, spec).reindex(ctx.stays)
    alt = alternates[spec.name]
    return {
        rule: (
            f"definition:lane-d-{owner}",
            mismatch & ~equal(ref, alt, spec) & equal(alt, easy, spec),
        )
    }


def _mk(name, key, ref, defn, owner="utils/callback_utils.py", win=(0, 24), **kw):
    return ConceptSpec(name, key, win, "max", ref, defn, owner, **kw)


def _build_specs() -> list[ConceptSpec]:
    rk = dict(absolute=0.001, relative=0.005)
    sk = dict(win=(-6, 24), kernel=closed_rate_kernel, l1=False, **rk)
    dk = dict(absolute=1 / 60, relative=0.0, grid_hour=1.0)
    bk = dict(categories=(0, 1), kernel=binary_kernel, confusion=True)
    ro, dd = "concept/mimic_support.py", "DEFINITION_DIFFERENCE"
    specs = []
    for k, (t, _, sf) in RATES.items():
        d = f"{dd}: [0,24)h overlap max vs active-time mean/filters; medication/{t}.sql."
        specs.append(
            _mk(
                f"{k}_24h",
                k,
                rate_ref,
                d,
                diagnose=_diagnose
                if not k.endswith("_max") or k in ("epi_rate_max", "phn_rate_max")
                else None,
                **rk,
            )
        )
        if sf:
            sd = f"{dd}: closed [-6,24]h starts (first_day_sofa) vs filters; {t}.sql."
            specs.append(
                _mk(
                    f"{k}_stock",
                    k,
                    rate_ref,
                    sd,
                    diagnose=_diagnose if k != "dobu_rate_max" else None,
                    **sk,
                )
            )
    for k, t in DURS.items():
        d = f"{dd}: constructed linkorderid sum vs merged episodes; medication/{t}.sql."
        specs.append(_mk(f"{k}_24h", k, dur_ref, d, diagnose=_diagnose, **dk))
    for k, i in NEUROBLOCK.items():
        d = f"{dd}: stock rate IS NOT NULL vs EasyICU amount>0|rate>0; l1=False (empty-frame TypeError) ({i}); neuroblock.sql."
        specs.append(_mk(f"{k}_24h", k, neuroblock_ref, d, l1=False, **bk))
    for n, (k, t, _, w, o) in _RX.items():
        d = f"{dd}: stock {t} vs EasyICU source; medication/{t}.sql."
        specs.append(
            _mk(
                n,
                k,
                rx_ref,
                d,
                ro,
                w,
                diagnose=_diagnose,
                l1=not o,
                **bk,
            )
        )
    return specs


CONCEPTS: list[ConceptSpec] = _build_specs()
