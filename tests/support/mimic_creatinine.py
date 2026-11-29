import pandas as pd

ORIGIN = pd.Timestamp("2180-01-01 00:17:00")
HOUR = pd.Timedelta(hours=1)


def write_mimic_creatinine_stay(root):
    visit = dict(subject_id=20, hadm_id=30)
    stay = dict(visit, icustay_id=10)

    def write(table, rows):
        pd.DataFrame(rows).to_parquet(root / f"{table}.parquet", index=False)

    def event(itemid, hour, value, **keys):
        return dict(
            keys,
            itemid=itemid,
            charttime=ORIGIN + hour * HOUR,
            valuenum=value,
            value=str(value),
            valueuom="mg/dL",
        )

    end = ORIGIN + 12 * HOUR
    icu = dict(stay, intime=ORIGIN, outtime=end, dbsource="metavision", los=0.5)
    patient = dict(subject_id=20, dob=ORIGIN - pd.DateOffset(years=60), gender="F")
    write("icustays", [icu])
    write("admissions", [dict(visit, admittime=ORIGIN, dischtime=end)])
    write("patients", [patient])
    write("labevents", [event(50912, 2, 1.1, **visit)])
    write(
        "chartevents",
        [event(791, 4, 2.0, error=0, **stay), event(791, 10, 1.7, error=0, **stay)],
    )
