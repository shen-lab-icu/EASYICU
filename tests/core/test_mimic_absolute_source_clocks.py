import pandas as pd
import pytest

from easyicu.api import load_concepts
from easyicu.table.duration import resolve_dur_var_hours

ORIGIN = pd.Timestamp("2180-01-01 00:17:00")
HOUR = pd.Timedelta(hours=1)


@pytest.fixture
def source(tmp_path):
    def build(database):
        stay = "stay_id" if database == "miiv" else "icustay_id"
        ids = {stay: 10, "subject_id": 20, "hadm_id": 30}
        pd.DataFrame(
            [
                dict(
                    ids,
                    intime=ORIGIN,
                    outtime=ORIGIN + 12 * HOUR,
                    dbsource="metavision",
                )
            ]
        ).to_parquet(tmp_path / "icustays.parquet")

        def write(table, rows):
            keys = {"subject_id": ids["subject_id"]} if table == "patients" else ids
            pd.DataFrame([dict(keys, **row) for row in rows]).to_parquet(
                tmp_path / f"{table}.parquet"
            )

        def load(name, interval=None, align=False):
            result = load_concepts(
                name,
                database=database,
                data_path=tmp_path,
                interval=interval,
                align_to_admission=align,
                aggregate=False,
                merge=False,
                r_compatible=False,
            )
            return result[name].data

        return write, load

    return build


def event(item, hour, value, unit=None):
    return dict(
        itemid=item,
        charttime=ORIGIN + hour * HOUR,
        storetime=ORIGIN + hour * HOUR,
        valuenum=pd.to_numeric(value, errors="coerce"),
        value=str(value),
        valueuom=unit,
        error=0,
    )


def window(start, end):
    return dict(
        itemid=225792,
        starttime=ORIGIN + start * HOUR,
        endtime=ORIGIN + end * HOUR,
        storetime=ORIGIN + end * HOUR,
        value=1,
        valueuom=None,
        cancelreason=0,
        statusdescription="FinishedRunning",
    )


@pytest.mark.parametrize("interval", [None, "1h"])
def test_egfr_ranks_overlapping_channels_on_the_absolute_clock(source, interval):
    write, load = source("miiv")
    write("patients", [dict(anchor_age=60, anchor_year=ORIGIN.year, gender="F")])
    write("labevents", [event(50912, 2, 1.1, "mg/dL")])
    write(
        "chartevents", [event(220615, 4, 2.0, "mg/dL"), event(220615, 10, 1.7, "mg/dL")]
    )

    absolute = load("egfr", interval).sort_values("charttime")
    aligned = load("egfr", interval, align=True).sort_values("charttime")
    expected = [ORIGIN + 2 * HOUR, ORIGIN + 10 * HOUR]
    assert absolute.charttime.tolist() == [t.floor("h") for t in expected]
    assert absolute.egfr.tolist() == pytest.approx(aligned.egfr.tolist())


def test_pafi_ranks_pao2_on_the_same_absolute_clock_as_fio2(source):
    write, load = source("mimic")
    write("labevents", [event(50821, 2, 100, "mm Hg"), event(50800, 2, "ART")])
    write("chartevents", [event(220277, 2, 110, "mm Hg"), event(223835, 2, 40, "%")])

    result = load("pafi")
    assert result.charttime.tolist() == [(ORIGIN + 2 * HOUR).floor("h")]
    assert result.pafi.tolist() == pytest.approx([250])


def test_mech_vent_keeps_both_absolute_source_clocks_and_duration_units(source):
    write, load = source("mimic")
    write(
        "chartevents",
        [event(720, 2.25, "Assist Control"), event(720, 4.75, "Assist Control")],
    )
    write("procedureevents_mv", [window(7.25, 8.75)])

    result = load("mech_vent").sort_values("charttime")
    assert result.charttime.tolist() == [ORIGIN + 2.25 * HOUR, ORIGIN + 7.25 * HOUR]
    assert resolve_dur_var_hours(result).tolist() == pytest.approx([2.5, 1.5])


@pytest.mark.parametrize("align", [True, False])
def test_vent_ind_clips_procedure_windows_by_overlap(source, align):
    write, load = source("miiv")
    write("procedureevents", [window(35, 39), window(-26, -22), window(3603 / 3600, 2)])
    result = load("vent_ind", align=align).sort_values("starttime")
    assert result.starttime.tolist() == pytest.approx([-24, 3603 / 3600, 35])
    assert resolve_dur_var_hours(result).tolist() == pytest.approx([2, 3597 / 3600, 1])
    hourly = load("vent_ind", "1h", align=align)
    assert sorted(hourly.starttime) == [-24, -23, 1, 35]


@pytest.mark.parametrize("database", ["mimic", "miiv"])
@pytest.mark.parametrize("align", [False, True])
def test_bun_creatinine_ratio_on_off_hour_stays(source, database, align):
    write, load = source(database)
    write(
        "labevents", [event(51006, 2.25, 30, "mg/dL"), event(50912, 2.25, 2, "mg/dL")]
    )
    chart_item = 791 if database == "mimic" else 220615
    write("chartevents", [event(chart_item, 2.25, 4, "mg/dL")])

    frame = load("bun_creatinine_ratio", "1h", align=align)

    assert frame["bun_creatinine_ratio"].tolist() == pytest.approx([15])


@pytest.mark.parametrize("align", [False, True])
def test_fena_uses_one_clock_for_serum_and_urine(source, align):
    write, load = source("mimic")
    write(
        "labevents",
        [
            event(50912, 2.25, 2, "mg/dL"),
            event(50983, 2.25, 140, "mEq/L"),
            event(51082, 2.25, 50, "mg/dL"),
            event(51100, 2.25, 70, "mEq/L"),
        ],
    )
    write("chartevents", [event(791, 2.25, 4, "mg/dL")])

    frame = load("fena", "1h", align=align)

    assert frame["fena"].dropna().tolist() == pytest.approx([2])
    if not align:
        matched = frame.loc[frame["fena"].notna(), "charttime"]
        assert matched.tolist() == [ORIGIN.floor("h") + 2 * HOUR]


@pytest.mark.parametrize("interval", [None, "1h"])
def test_supp_o2_joins_fio2_to_unaligned_ventilation(source, interval):
    write, load = source("mimic")
    write("chartevents", [event(223835, 2, 40, "%")])
    write("procedureevents_mv", [window(2, 4)])

    frame = load("supp_o2", interval)

    assert frame["supp_o2"].any()
    assert frame["charttime"].between(2, 4).all()
