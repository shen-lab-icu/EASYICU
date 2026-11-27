"""Dose-confirmed systemic NSAID administration from MIMIC-IV eMAR."""

from __future__ import annotations

import warnings

import pandas as pd

from .emar_administration import ADMINISTERED_EVENTS, EVENT_COLUMN
from .emar_diuretics import EmarTableUnavailable, _lookup

_EVENT = ["subject_id", "emar_id", "emar_seq"]
_ORDER = ["subject_id", "pharmacy_id"]
_STATUS = frozenset(status.casefold() for status in ADMINISTERED_EVENTS)
_SYSTEMIC = (
    r"(?:PO|NG|OG|PO/NG|PO/OG|NG/OG|ORAL|SL|G TUBE|J TUBE|PEG|"
    r"IV(?:PB|P)?|INTRAVENOUS|IM|INTRAMUSCULAR)"
    r"(?: +(?:DRIP|PUSH|PIGGYBACK|INFUSION|BOLUS))?"
)


def _routes(values):
    route = values.astype("string").str.strip().str.upper().fillna("")
    systemic = route.str.fullmatch(_SYSTEMIC)
    return {"_systemic": systemic, "_other": route.ne("") & ~systemic}


def _linked_routes(events, data_source):
    orders = _lookup(
        data_source,
        "prescriptions",
        [*_ORDER, "route"],
        "pharmacy_id",
        events["pharmacy_id"],
    )
    orders = orders.dropna(subset=_ORDER)
    evidence = (
        orders.assign(**_routes(orders["route"]))
        .groupby(_ORDER)[["_systemic", "_other"]]
        .any()
    )
    return events[_ORDER].join(evidence, on=_ORDER).eq(True).eval("_systemic & ~_other")


def apply_emar_nsaid(frame, concept_name, data_source):
    status_values = frame.get(EVENT_COLUMN, frame.get(concept_name))
    if status_values is None:
        warnings.warn("nsaid: eMAR unavailable", RuntimeWarning, stacklevel=2)
        return pd.DataFrame()
    frame = frame.reset_index(drop=True)
    status = (
        status_values.reset_index(drop=True).astype("string").str.strip().str.casefold()
    )
    events = frame.loc[status.isin(_STATUS)].dropna(subset=_EVENT)
    if events.empty:
        return events.assign(**{concept_name: True})

    try:
        if "stay_id" in events:
            bounds = _lookup(
                data_source,
                "icustays",
                ["stay_id", "intime", "outtime"],
                "stay_id",
                events["stay_id"],
            ).set_index("stay_id")
            time = pd.to_datetime(events["charttime"], utc=True)
            start = pd.to_datetime(events["stay_id"].map(bounds["intime"]), utc=True)
            stop = pd.to_datetime(events["stay_id"].map(bounds["outtime"]), utc=True)
            events = events.loc[time.ge(start) & time.lt(stop)]
        details = _lookup(
            data_source,
            "emar_detail",
            [
                *_EVENT,
                "parent_field_ordinal",
                "dose_given",
                "complete_dose_not_given",
                "route",
            ],
            "emar_id",
            events["emar_id"],
        )
    except EmarTableUnavailable as exc:
        label = "ICU stay bounds" if exc.table == "icustays" else "eMAR detail"
        warnings.warn(f"nsaid: {label} unavailable", RuntimeWarning, stacklevel=2)
        return events.iloc[:0].assign(**{concept_name: True})

    dose = details["dose_given"].astype("string").str.strip()
    numeric = dose.str.fullmatch(
        r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", na=False
    ) & dose.str.len().le(20)
    positive = pd.to_numeric(dose.where(numeric), errors="coerce").gt(0).fillna(False)
    veto = (
        details["complete_dose_not_given"]
        .astype("string")
        .str.strip()
        .str.upper()
        .isin(["Y", "YES"])
    )
    evidence = (
        details.assign(
            _dosed=details["parent_field_ordinal"].notna() & positive,
            _veto=veto,
            **_routes(details["route"]),
        )
        .groupby(_EVENT)[["_dosed", "_veto", "_systemic", "_other"]]
        .any()
    )

    events = events.join(evidence, on=_EVENT)
    events = events.loc[
        events["_dosed"].eq(True)
        & ~events["_veto"].eq(True)
        & ~events["_other"].eq(True)
    ]
    direct = events["_systemic"].eq(True)
    unresolved = events.loc[~direct].dropna(subset=_ORDER)
    if not unresolved.empty:
        try:
            recovered = _linked_routes(unresolved, data_source)
        except EmarTableUnavailable:
            warnings.warn(
                "nsaid: prescription route unavailable", RuntimeWarning, stacklevel=2
            )
        else:
            direct |= recovered.reindex(events.index, fill_value=False)

    return frame.loc[events.index[direct]].assign(**{concept_name: True})
