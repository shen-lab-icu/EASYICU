"""Synthetic release-to-v2 regression cases through the public loader."""

import pandas as pd
import pytest

from easyicu import load_concepts

_START = pd.Timestamp("2150-01-01")
_GAP = "anion_gap"
_ELECTROLYTES = ["sodium", "chloride", "bicarbonate"]


def _load(path, db, *keys, native=False):
    result = load_concepts(
        list(keys),
        database="miiv" if db == "miiv_demo" else db,
        data_path=str(path),
        merge=False,
        interval=None if native else "1h",
        aggregate=False if native else None,
    )
    if isinstance(result, pd.DataFrame):
        result = {keys[0]: result}
    time = "Offset" if db == "sic" else "charttime"
    return {
        key: getattr(table, "data", table).sort_values(time, kind="stable")
        for key, table in result.items()
    }


def _write_mimic(root, db, events, *, duplicate_event_at=None):
    stay = "stay_id" if db.startswith("miiv") else "icustay_id"
    stays = pd.DataFrame({stay: [1], "subject_id": [1], "hadm_id": [1]})
    stays = stays.assign(intime=_START, outtime=_START + pd.Timedelta("12h"))
    columns = ["minute", "itemid", "valuenum", "specimen_id"]
    labs = pd.DataFrame(events, columns=columns).assign(
        subject_id=1, hadm_id=1, valueuom="mEq/L"
    )
    labs["labevent_id"] = range(1, len(labs) + 1)
    if duplicate_event_at is not None:
        labs = pd.concat([labs, labs.iloc[[duplicate_event_at]]], ignore_index=True)
    labs["charttime"] = _START + pd.to_timedelta(labs.pop("minute"), unit="min")
    labs["storetime"] = labs["charttime"]
    if db == "mimic_demo":
        stays.to_csv(root / "ICUSTAYS.csv", index=False)
        labs.to_csv(root / "LABEVENTS.csv", index=False)
    else:
        stays.to_parquet(root / "icustays.parquet", index=False)
        path = root / ("labevents/1.parquet" if db == "miiv" else "labevents.parquet")
        path.parent.mkdir(exist_ok=True)
        labs.to_parquet(path, index=False)


def _write_eicu(root, events):
    patients = pd.DataFrame(
        {"patientunitstayid": [1, 2], "patienthealthsystemstayid": [1, 2]}
    )
    patients = patients.assign(hospitaladmitoffset=0, unitdischargeoffset=720)
    patients.to_parquet(root / "patient.parquet", index=False)
    columns = [
        "patientunitstayid",
        "labresultoffset",
        "labname",
        "labresult",
        "labtypeid",
    ]
    columns += [
        "labresultrevisedoffset",
        "labmeasurenameinterface",
        "labmeasurenamesystem",
    ]
    pd.DataFrame(events, columns=columns).to_parquet(root / "lab.parquet", index=False)


def _values(data, key):
    return data[key][key].dropna().tolist()


@pytest.mark.parametrize("db", ["miiv", "miiv_demo"])
def test_measured_gap_uses_specimens_and_no_calculated_fallback(tmp_path, db):
    measured = [(10, 9, 1), (10, 12, 1), (20, 14, 2), (70, -4, 3)]
    measured += [(130, 0, None), (140, 4, None), (190, 12, 4), (190, 60, 4)]
    measured += [(200, 10001, 5), (200, 9, 5)]
    measured += [(230, 7, 7), (245, 6, 7)]
    labs = [(t, 50868, value, specimen) for t, value, specimen in measured]
    labs += [
        (250, code, value, 6)
        for code, value in zip([50983, 50902, 50882], [140, 100, 23])
    ]
    _write_mimic(tmp_path, db, labs, duplicate_event_at=measured.index((130, 0, None)))
    # The archived 0.1.5 loader emits only the calculated-only hour (17).
    assert _values(_load(tmp_path, db, _GAP, "na"), _GAP) == [14, -4, 4, 9, 7]
    assert _values(_load(tmp_path, db, _GAP, native=True), _GAP) == [
        12,
        14,
        -4,
        0,
        4,
        9,
        7,
    ]


def _panels(codes):
    draws = [(10, 140, 100, 24), (45, 143, 112, 20), (65, 145, None, None)]
    draws += [(70, None, 101, 22), (130, 166, 120, 22), (190, 130, 130, 40)]
    return [
        (t, code, v)
        for t, *values in draws
        for code, v in zip(codes, values)
        if v is not None
    ]


@pytest.mark.parametrize("db", ["mimic", "mimic_demo"])
def test_gap_pairs_native_chemistry_before_hourly_max(tmp_path, db):
    _write_mimic(
        tmp_path,
        db,
        [(t, code, v, None) for t, code, v in _panels([50983, 50902, 50882])],
    )
    # 0.1.5 combined draws to 23 and produced 22 in an incomplete hour.
    assert _values(_load(tmp_path, db, _GAP), _GAP) == [16]
    assert _values(_load(tmp_path, db, _GAP, native=True), _GAP) == [16, 11]


def test_sic_gap_uses_unpaired_hourly_components(tmp_path):
    observations = [
        (60, 469, 140, 1),
        (120, 450, 100, 2),
        (180, 456, 25, 2),
        (600, 469, 144, 1),
        (720, 456, 23, 2),
        (3660, 469, 141, 1),
        (3720, 683, 102, 2),
        (3780, 666, 24, 2),
    ]
    columns = ["Offset", "LaboratoryID", "LaboratoryValue", "LaboratoryType"]
    lab = pd.DataFrame(observations, columns=columns).assign(CaseID=1)
    lab.to_parquet(tmp_path / "laboratory.parquet", index=False)
    pd.DataFrame({"CaseID": [1], "ICUOffset": [0], "TimeOfStay": [43200]}).to_parquet(
        tmp_path / "cases.parquet", index=False
    )

    hourly = load_concepts(
        ["anion_gap"], database="sic", data_path=tmp_path, interval="1h"
    )
    assert hourly.sort_values("charttime")["anion_gap"].tolist() == [21, 15]


@pytest.mark.parametrize("db", ["eicu", "eicu_demo"])
def test_eicu_gap_checks_clock_type_revision_and_aliases(tmp_path, db):
    rows = [
        (1, t, name, v, 1, t, "mEq/L", None) for t, name, v in _panels(_ELECTROLYTES)
    ]
    mixed = [
        (1, "sodium", 140, 1),
        (1, "chloride", 103, 7),
        (1, "HCO3", 23, 7),
        (2, "sodium", 140, 7),
    ]
    rows += [
        (stay, 250, name, v, family, 250, "mmol/L", None)
        for stay, name, v, family in mixed
    ]
    for t in (310, 370, 430, 490):
        rows += [
            (1, t, name, v, 7, t, None, None)
            for name, v in zip(_ELECTROLYTES, [150, 100, 25])
        ]
        rows.append((1, t, "sodium", 138, 7, t + 1, None, None))
    edits = [(310, "HCO3", 25, 310), (370, "sodium", 139, 371), (430, "HCO3", 24, 430)]
    rows += [
        (1, t, name, v, 7, revision, "mmol/L", None) for t, name, v, revision in edits
    ]
    rows.append((1, 490, "sodium", 138, 7, 492, "mg/dL", None))
    _write_eicu(tmp_path, rows)
    assert _values(_load(tmp_path, db, _GAP, "na", "cl"), _GAP) == [16, 13]
    assert _values(_load(tmp_path, db, _GAP, native=True), _GAP) == [16, 11, 13]


@pytest.mark.parametrize(
    "interface,system,revision,eligible",
    [
        (" mMole / L ", None, None, True),
        (" MMOLL ", None, 10, True),
        (" m m/L ", None, 10, True),
        ("unknown", " mMol/L ", 10, True),
        (" MEQ/ML ", " mmol / L ", 10, True),
        ("MEQ/ML", None, 10, False),
        ("MEQ/ML", "mEq/L", 10, False),
        ("mmol/L", "mg/dL", 10, True),
        ("", "mmole/L", 10, True),
        ("unknown", None, 10, False),
    ],
)
def test_eicu_gap_panel_units_and_missing_revision(
    tmp_path, interface, system, revision, eligible
):
    rows = [
        (1, 10, name, value, 1, revision, interface, system)
        for name, value in zip(_ELECTROLYTES, [140, 100, 23])
    ]
    if revision is not None and eligible:
        rows.append((1, 10, "sodium", 155, 1, None, "mmol/L", None))
    _write_eicu(tmp_path, rows)
    assert _values(_load(tmp_path, "eicu", _GAP, native=True), _GAP) == (
        [17] if eligible else []
    )


@pytest.mark.parametrize("db", ["eicu", "eicu_demo"])
def test_calcium_normalizes_before_bounds_and_correction(tmp_path, db):
    calcium = [(10, 2, "mmol/L", "mg/dL"), (20, 9, "mg/dL", "mmol/L")]
    calcium += [(70, 2, " MMOL / L ", None), (130, 2.5, " ", "mmol/L")]
    calcium += [(190, 10, None, "mg/dL"), (250, 8, None, None)]
    calcium += [(310, 9, "unknown", "mg/dL"), (370, 9, None, "unknown")]
    calcium += [(430, 5.1, "mmol/L", None), (490, 0.5, "mmol/L", None)]
    rows = [
        (1, t, "calcium", v, 1, t, interface, system)
        for t, v, interface, system in calcium
    ]
    rows += [(1, t, "albumin", 3, 1, t, "g/dL", None) for t in (10, 70)]
    _write_eicu(tmp_path, rows)
    native = _load(tmp_path, db, "ca", native=True)["ca"]
    # 0.1.5 lost the mmol/L result at offset 10 and the hour at offset 70.
    assert native["ca"].tolist() == pytest.approx([8.016, 9, 8.016, 10.02, 10, 8])
    out = _load(tmp_path, db, "corrected_calcium", "ca", "alb")
    assert _values(out, "ca") == pytest.approx([8.508, 8.016, 10.02, 10, 8])
    assert _values(out, "corrected_calcium") == pytest.approx([8.816, 8.816])


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
def test_eicu_calcium_without_system_unit_column(tmp_path, file_format):
    _write_eicu(tmp_path, [(1, 10, "calcium", 9, 1, 10, "", None)])
    path = tmp_path / "lab.parquet"
    lab = pd.read_parquet(path).drop(columns="labmeasurenamesystem")
    if file_format == "csv":
        lab.to_csv(path.with_suffix(".csv"), index=False)
        path.unlink()
    else:
        lab.to_parquet(path, index=False)
    assert _values(_load(tmp_path, "eicu", "ca", native=True), "ca") == [9]
