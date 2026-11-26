import pandas as pd


def recorded_norepi_peak(events, clocks):
    rows = events.loc[events["itemid"].eq(221906)].merge(
        clocks[["stay_id", "intime"]], on="stay_id", validate="many_to_one"
    )
    start, end, intime = rows["starttime"], rows["endtime"], rows["intime"]
    active = start.lt(intime + pd.Timedelta(hours=24)) & end.gt(intime) & end.gt(start)
    rows = rows.loc[active]
    convert = rows["rateuom"].eq("mg/kg/min") & rows["patientweight"].ne(1)
    rate = rows["rate"].where(~convert, rows["rate"] * 1000)
    return (
        rate.groupby(rows["stay_id"]).max().dropna().rename("norepi_rate_recorded_v301")
    )
