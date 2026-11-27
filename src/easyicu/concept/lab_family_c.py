"""Native-draw preparation for anion gap and eICU total calcium."""

import numpy as np
import pandas as pd
from pyarrow import ArrowInvalid

MEASURED_GAP = "family_c_measured_gap"
PANEL_GAP = "family_c_panel_gap"
EXACT_GAP = "family_c_exact_gap"
GAP_CALLBACKS = {MEASURED_GAP, PANEL_GAP, EXACT_GAP}
_SIC = {686: "na", 683: "cl", 666: "bicar"}

_EICU = {"sodium": "na", "chloride": "cl", "bicarbonate": "bicar", "HCO3": "bicar"}
_MIMIC = {50983: "na", 50902: "cl", 50882: "bicar"}
_BOUNDS = {"na": (110, 165), "cl": (80, 130), "bicar": (5, 50)}
_MOLAR_UNITS = {"mmol/l", "mmole/l", "mmoll", "mm/l"}
_GAP_UNITS = _MOLAR_UNITS | {"meq/l"}
_OPTIONAL_COLUMNS = {
    "labmeasurenamesystem",
    "specimen_id",
    "labevent_id",
    "laboratorytype",
}


def source_table_loader(load_table, callback):
    """Retry missing optional projections in older extracts for family C recipes."""
    if callback not in GAP_CALLBACKS and callback != "family_c_eicu_calcium":
        return load_table

    def read(table, *, columns, filters, verbose):
        while True:
            try:
                return load_table(
                    table, columns=columns, filters=filters, verbose=verbose
                )
            except (ArrowInvalid, ValueError) as error:
                message = str(error).casefold()
                if isinstance(error, ArrowInvalid):
                    field = "fieldref.name({})"
                elif message.startswith(
                    "usecols do not match columns, columns expected but not found:"
                ):
                    field = "'{}'"
                else:
                    raise
                missing = next(
                    (
                        col
                        for col in columns or ()
                        if col.casefold() in _OPTIONAL_COLUMNS
                        and field.format(col.casefold()) in message
                    ),
                    None,
                )
                if missing is None:
                    raise
                columns = [col for col in columns if col != missing]

    return read


def _unit(frame, column):
    if column not in frame:
        return pd.Series("", index=frame.index, dtype="string")
    return (
        frame[column]
        .astype("string")
        .fillna("")
        .str.lower()
        .str.replace(r"\s+", "", regex=True)
    )


def _eicu_unit(frame):
    interface = _unit(frame, "labmeasurenameinterface")
    return interface.where(interface.ne(""), _unit(frame, "labmeasurenamesystem"))


def normalize_eicu_calcium(frame, value_column, unit_column):
    """Use interface units first and fall back to the system units for blanks."""
    units = _eicu_unit(frame)
    values = pd.to_numeric(frame[value_column], errors="coerce")
    values = values.where(units.ne("mmol/l"), values * 4.008)
    valid = values.between(4, 20) & units.isin({"", "mg/dl", "mmol/l"})
    result = frame.loc[valid].copy()
    result[value_column] = values.loc[valid]
    result[unit_column or "labmeasurenameinterface"] = "mg/dL"
    return result


def prepare_gap(frame, callback, hirid_analytes=None):
    if frame.empty:
        return frame
    native = {column.casefold(): column for column in frame.columns}
    rows = frame.rename(columns=str.casefold).reset_index(drop=True)
    if callback == MEASURED_GAP:
        result = _measured_gap(rows)
    else:
        result = _panel_gap(rows, callback, hirid_analytes)
    value_column = next(
        col
        for col in ("valuenum", "labresult", "laboratoryvalue", "value")
        if col in result
    )
    return result.loc[result[value_column].between(-10, 50)].rename(columns=native)


def _measured_gap(rows):
    specimen = ["subject_id", "hadm_id", "specimen_id"]
    value = pd.to_numeric(rows["valuenum"], errors="coerce")
    units = _unit(rows, "valueuom")
    valid = np.isfinite(value) & value.le(10000) & units.isin(_GAP_UNITS | {""})
    rows = rows.loc[valid & rows["charttime"].notna()].assign(
        valuenum=value, valueuom="mEq/L"
    )
    if "specimen_id" not in rows:
        return _distinct_lab_events(rows)
    has_specimen = rows["specimen_id"].notna()
    keyed = rows.loc[has_specimen].sort_values("charttime", kind="stable")
    keyed["valuenum"] = keyed.groupby(specimen, dropna=False)["valuenum"].transform(
        "max"
    )
    return pd.concat(
        [
            keyed.drop_duplicates(specimen, keep="last"),
            _distinct_lab_events(rows.loc[~has_specimen]),
        ]
    )


def _distinct_lab_events(rows):
    if "labevent_id" not in rows:
        return rows
    event = rows["labevent_id"]
    return rows.loc[event.isna() | ~event.duplicated()]


def _panel_gap(rows, callback, hirid_analytes):
    if callback == EXACT_GAP:
        if hirid_analytes is None:
            keys, selector, value = (
                ["caseid", "offset"],
                "laboratoryid",
                "laboratoryvalue",
            )
            names = _SIC
        else:
            keys, selector, value = ["patientid", "datetime"], "variableid", "value"
            names = hirid_analytes
        unit = None
        units = _unit(rows, "unit")
    elif "labname" in rows:
        keys = ["patientunitstayid", "labresultoffset", "labtypeid"]
        selector, value, unit, names = (
            "labname",
            "labresult",
            "labmeasurenameinterface",
            _EICU,
        )
        rows = rows.loc[rows["labtypeid"].isin({1, 7})].copy()
        raw_revisions = rows["labresultrevisedoffset"]
        revisions = pd.to_numeric(raw_revisions, errors="coerce").where(
            raw_revisions.notna()
        )
        latest = revisions.groupby([rows[col] for col in [*keys, selector]]).transform(
            "max"
        )
        rows = rows.loc[revisions.eq(latest) | (raw_revisions.isna() & latest.isna())]
        interface = _unit(rows, unit)
        system = _unit(rows, "labmeasurenamesystem")
        fallback = system.where(interface.ne("meq/ml") | system.isin(_MOLAR_UNITS))
        units = interface.where(interface.isin(_GAP_UNITS), fallback)
        units = units.where(interface.eq("") | units.ne(""))
    else:
        keys = ["subject_id", "hadm_id", "charttime"]
        selector, value, unit, names = "itemid", "valuenum", "valueuom", _MIMIC
        units = _unit(rows, unit)

    panels = rows.dropna(subset=keys[:2] if selector == "laboratoryid" else keys)[
        keys
    ].copy()
    panels["analyte"] = rows[selector].map(names)
    values = pd.to_numeric(rows[value], errors="coerce")
    panels["result"] = values.where(units.isin(_GAP_UNITS | {""}))
    if callback == EXACT_GAP:
        bounds = panels["analyte"].map(_BOUNDS)
        panels = panels.loc[panels["result"].between(bounds.str[0], bounds.str[1])]
    panels = panels.dropna(subset=["analyte"]).drop_duplicates()
    panels = panels.loc[~panels.duplicated([*keys, "analyte"], keep=False)]
    wide = panels.pivot(index=keys, columns="analyte", values="result").reindex(
        columns=[*_BOUNDS]
    )
    for analyte, (lower, upper) in _BOUNDS.items():
        wide[analyte] = wide[analyte].where(wide[analyte].between(lower, upper))
    gaps = (
        (wide["na"] - wide["cl"] - wide["bicar"]).dropna().rename("_gap").reset_index()
    )
    result = rows.drop_duplicates(keys).merge(gaps, on=keys, how="inner")
    result[value] = result.pop("_gap")
    if unit:
        result[unit] = "mEq/L"
    return result
