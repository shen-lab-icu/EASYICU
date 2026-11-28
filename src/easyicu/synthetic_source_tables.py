"""Physical converted-table construction for the three non-demo ICU schemas."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from easyicu.synthetic_source_values import (
    CORE, SEED, binned, category_values, population, raw_values,
)

DATA = Path(__file__).parent / "data"
DATABASES = ("hirid", "aumc", "sic")


def definitions(database):
    configs = json.loads((DATA / "data-sources.json").read_text(encoding="utf-8"))
    concepts = json.loads((DATA / "concept-dict.json").read_text(encoding="utf-8"))
    return next(row for row in configs if row["name"] == database), concepts


def _demographics(database, p):
    death_hours = np.where(p["dead"], p["length"], np.where(p["late"], p["length"] + 240, np.nan))
    if database == "hirid":
        return {"patientid": p["stay"],
                "admissiontime": (pd.Timestamp("2020-01-01") + pd.to_timedelta(p["origin"], unit="ms")).strftime("%Y-%m-%d %H:%M:%S"),
                "age": np.minimum(90, np.round(p["age"] / 5) * 5),
                "sex": np.where(p["male"], "M", "F"),
                "discharge_status": np.where(p["dead"], "dead", "alive")}
    if database == "aumc":
        return {"admissionid": p["stay"], "patientid": p["patient"],
                "admittedat": p["origin"], "dischargedat": p["origin"] + p["length"] * 3_600_000,
                "dateofdeath": p["origin"] + death_hours * 3_600_000,
                "admissioncount": np.where(np.r_[False, p["patient"][1:] == p["patient"][:-1]], 2, 1),
                "lengthofstay": p["length"] * 60, "gender": np.where(p["male"], "Man", "Vrouw"),
                "agegroup": binned(p["age"], [18, 40, 50, 60, 70, 80, 200], ["18-39", "40-49", "50-59", "60-69", "70-79", "80+"]),
                "weightgroup": binned(p["weight"], [0, 60, 70, 80, 90, 100, 110, 500], ["59-", "60-69", "70-79", "80-89", "90-99", "100-109", "110+"]),
                "heightgroup": "170-179", "specialty": "Cardiologie", "location": "IC",
                "urgency": 1, "destination": np.where(p["dead"], "Overleden", "Verpleegafdeling"),
                "admissionyeargroup": "2010-2016"}
    origin = (6 + p["stay"] % 4 * 3) * 3600
    return {"CaseID": p["stay"], "PatientID": p["patient"], "ICUOffset": origin,
            "TimeOfStay": origin + p["length"] * 3600,
            "OffsetOfDeath": origin + death_hours * 3600,
            "HospitalDischargeType": np.where(p["dead"], 2028, 2026),
            "EstimatedSurvivalObservationTime": 3077, "Sex": np.where(p["male"], 735, 736),
            "WeightOnAdmission": np.round(p["weight"] / 5) * 5000, "HeightOnAdmission": 174.,
            "AgeOnAdmission": np.minimum(90, np.round(p["age"] / 5) * 5), "saps3": 30 + p["severity"] * 10,
            # SICdb HospitalUnit codes 3/4 are its two intensive care wards.
            "HospitalUnit": 3 + p["stay"] % 2,
            "AdmissionYear": 2020, "OffsetAfterFirstAdmission": np.where(
                np.r_[False, p["patient"][1:] == p["patient"][:-1]], 240 * 3600, 0)}


def _events(database, config, concepts, p):
    rng = np.random.default_rng(SEED + 1)
    rows = {name: [] for name in config["tables"]}
    seen = set()
    # Aliases share one physical channel. Project declared gates even when a
    # later alias needs columns that the first source declaration omitted.
    channel_gates = {}
    channel_categories = {}
    for definition in concepts.values():
        for source in definition.get("sources", {}).get(database, []):
            ids = source.get("ids", [None])
            item = ids[0] if isinstance(ids, list) else ids
            key = (source.get("table"), source.get("sub_var"), item, source.get("regex"))
            gates = channel_gates.setdefault(key, {})
            for column, pattern in (source.get("require_regex") or {}).items():
                gates.setdefault(column, []).append(pattern)
            if (source.get("callback") or "").strip().startswith("apply_map("):
                channel_categories.setdefault(key, source)
    for name, definition in sorted(concepts.items(), key=lambda pair: pair[0] not in CORE):
        for source in definition.get("sources", {}).get(database, []):
            table = source.get("table")
            if table in {None, "general", "admissions", "cases"}:
                continue
            if source.get("callback") == "family_c_exact_gap":
                # HiRID uses the existing sodium, chloride and bicarbonate rows.
                if database == "sic":
                    # SICdb uses panel-specific codes. Give their draw its own offset.
                    offset = (9 + p["stay"] % 4 * 3) * 3600
                    for lab, value in ((686, 140.0), (683, 105.0), (666, 24.0)):
                        rows[table].append(
                            pd.DataFrame(
                                {
                                    "CaseID": p["stay"],
                                    "PatientID": p["patient"],
                                    "Offset": offset,
                                    "LaboratoryID": lab,
                                    "LaboratoryValue": value,
                                    "LaboratoryType": 2296,
                                }
                            )
                        )
                continue
            ids = source.get("ids", [None])
            item = ids[0] if isinstance(ids, list) else ids
            # One real channel per mapping, including aliases sharing a channel.
            key = (table, source.get("sub_var"), item, source.get("regex"))
            if database == "aumc" and name == "scvo2":
                key += ("central",)  # R5C-AUMC-012: separate sampled compartment
            if key in seen:
                continue
            seen.add(key)
            if database == "sic" and table == "data_ref":
                # Invented identifiers: the callback must decode reference labels.
                rows[table].append(pd.DataFrame({"CaseID": p["stay"], "FieldID": item,
                                                "RefID": np.where(p["stay"] % 2, 90001, 90002)}))
                continue
            hours = np.arange(49) if name in {"map", "urine"} else np.array([0, 6, 12, 24, 48])
            if name not in CORE:
                hours = np.array([0, 6])
            index = np.repeat(np.arange(len(p["stay"])), len(hours))
            hour = np.tile(hours, len(p["stay"]))
            if database == "hirid" and name in {"map", "hr"}:
                index = np.r_[index, np.arange(len(p["stay"]))]
                hour = np.r_[hour, p["length"]]
            count = len(index)
            defaults = config["tables"][table].get("defaults", {})
            time_col = source.get("index_var", defaults.get("index_var"))
            value_col = source.get("val_var", source.get("value_var", defaults.get("val_var", "value")))
            value = raw_values(name, definition, source, p, index, hour, rng)
            if database == "hirid" and name == "weight":
                value = np.round(value / 5) * 5
            if table in {"listitems", "processitems", "procedureorderitems"}:
                value = category_values(name, channel_categories.get(key, source), count, database)
            if database == "hirid" and name in {"mech_vent", "vent_mode", "vent_breath_seq"}:
                value = np.ones(count)
            if database == "hirid" and name == "adm":
                # APACHE II 98 / APACHE IV 190 are medical admission groups.
                value = np.full(count, 98. if item == 9990002 else 190.)
            record = {value_col: value}
            if source.get("sub_var"):
                record[source["sub_var"]] = item if item is not None else {
                    "ecmo": "ECMO", "mech_circ_support": "IABP", "sedated_gcs": "GCS pre sedation",
                }[name]
                if item is None:
                    record["itemid"] = 900000
            if database == "hirid":
                time = pd.Timestamp("2020-01-01") + pd.to_timedelta(p["origin"][index], unit="ms") + pd.to_timedelta(hour, unit="h")
                record.update(patientid=p["stay"][index], **{time_col: time})
                if table == "observations":
                    record.update(entertime=time, status=8, type="N", stringvalue=None)
                else:
                    unit = "IU" if name == "adh_rate" else "mg"
                    # R5C-HIRID-008: fixtures obey declared route eligibility,
                    # including SC LMWH, instead of fabricating IV LMWH rows.
                    route_patterns = channel_gates[key].get("route", [".*"])
                    route = next(r for r in ("i.v.", "iv-inf", "cv-inf", "sc-inj", "po")
                                 if all(re.search(pattern, r) for pattern in route_patterns))
                    record.update(enteredentryat=time, doseunit=unit, infusionid=p["stay"][index] * 100000 + int(item),
                                  givendose=np.full(count, .1), route=route, typeid=1, recordstatus=0)
            elif database == "aumc":
                time = p["origin"][index] + hour * 3_600_000
                if "arterial_specimen_only" in (source.get("callback") or ""):
                    # R6: invented arterial gases need positive specimen evidence.
                    rows["freetextitems"].append(pd.DataFrame({
                        "admissionid": p["stay"][index], "itemid": 11646,
                        "measuredat": time, "value": "ART.",
                    }))
                if name == "scvo2":
                    # R5C-AUMC-012: central-line gases have a distinct sample
                    # time and positive site evidence; never relabel arterial gases.
                    time = time + 30 * 60_000
                    rows["listitems"].append(pd.DataFrame({
                        "admissionid": p["stay"][index], "itemid": 7432,
                        "measuredat": time, "value": "Centrale lijn",
                    }))
                    value = value / 100.0  # first mapped channel 12311 is fractional
                    record[value_col] = value
                record.update(admissionid=p["stay"][index], **{time_col: time})
                record.update(registeredat=time, updatedat=time, stop=time + 3_600_000,
                              duration=60, tag="+", unit=_aumc_unit(name, source, definition), registeredby="synthetic",
                              # A source that declares its volume unit (dextrose
                              # rates) is exported in that unit, not as a dose.
                              dose=.1, doseunit=source.get("required_volume_unit") or "mg",
                              doserateunit="uur", doserateperkg=False,
                              doseunitid="10", doserateunitid="4", iscontinuous=True,
                              orderid=np.arange(count) + 1, islabresult=True,
                              fluidin=50., solutionadministered=50.,
                              administered=.1, administeredunit="mg")
                gates = channel_gates[key[:4]]
                if "isadditive" in gates:
                    # Converted drugitems uses a logical flag, not numeric 0/1.
                    record["isadditive"] = next(flag for flag in (False, True)
                        if all(re.search(pattern, str(flag)) for pattern in gates["isadditive"]))
                if "ordercategoryid" in gates:
                    category = re.search(r"\(\?:([0-9]+)", gates["ordercategoryid"][0])
                    if category is None:
                        raise ValueError("Synthetic IV category needs an explicit numeric selector")
                    record["ordercategoryid"] = int(category.group(1))
            else:
                time = (6 + p["stay"][index] % 4 * 3) * 3600 + hour * 3600
                record.update(CaseID=p["stay"][index], PatientID=p["patient"][index],
                              id=np.arange(count) + 1, Offset=time, OffsetEnd=time + 3600,
                              OffsetDrugEnd=time + 3600, IsSingleDose=False, GivenState=1,
                              Amount=.00036, AmountPerMinute=.000006, Cnt=1,
                              # 2296 = arterial: blood-gas sources keep arterial samples only.
                              LaboratoryType=2296)
                if source.get("callback") == "sicdb_volume_allocate":
                    record["Amount"] = 100.
                if name in {"ph_venous", "po2_venous"}:
                    record["LaboratoryType"] = None  # Explicitly venous item; do not invent an arterial specimen.
                if table == "data_range":
                    record["Data"] = "synthetic ventilation"
                if table == "medication" and item == 2148:
                    # R5-SIC-002: the D50 fixture is a single-dose 50% push.
                    record["IsSingleDose"] = True
                if name == "cvp_raw":
                    # R5-SIC-001: publication must retain a rejected raw value.
                    record[value_col] = np.where((index == 0) & (hour == 0), 60., value)
            rows[table].append(pd.DataFrame(record, index=np.arange(count)))
    if database == "sic":
        rows["d_references"].append(pd.DataFrame({
            "ReferenceGlobalID": [90001, 90002], "ReferenceValue": ["Yes", "No"],
        }))
        # Discharge and follow-up types are read by label (SICdb 1.0.6 labels).
        rows["d_references"].append(pd.DataFrame({
            "ReferenceGlobalID": [2026, 2028, 2202, 2215, 3076, 3077],
            "ReferenceValue": ["Survived", "Deceased", "lebend", "verstorben", "6 Months", "1 Year"],
            "ReferenceName": ["DischargeType", "DischargeType", "DischargeState", "DischargeState",
                              "EstimatedSurvivalObservationTime", "EstimatedSurvivalObservationTime"],
        }))
        # R5-SIC-012: invented reference units make glucose rates auditable.
        rows["d_references"].append(pd.DataFrame({
            "ReferenceGlobalID": [2043, 2044, 2045, 2148],
            "ReferenceUnit": ["g", "ml", "g", "g"],
            # As in SICdb: the preparation is in ReferenceValue, the class in ReferenceName.
            "ReferenceName": ["Fluid"] * 4,
            "ReferenceValue": ["Glukose 5%", "Glukose 10%", "Glukose 33%", "Glukose 50%"],
        }))
        # R5-SIC-015: a controlled hour with opioid alone, outside the airway
        # tolerance, exercises the separately exported sensitivity channel.
        offset = (6 + p["stay"][0] % 4 * 3 + 2) * 3600
        rows["data_float_h"].append(pd.DataFrame({
            "CaseID": [int(p["stay"][0])]*2, "DataID": [2282, 3059],
            "Offset": [offset]*2, "Val": [12., .1],
        }))
    return rows


def _physical_table(database, name, spec, frame):
    """Use physical column names, including SICdb's case-sensitive CSV headers."""
    arrays, names = [], []
    for column in spec["cols"].values():
        col, kind = column["name"], column["spec"]
        series = frame[col] if col in frame else pd.Series([None] * len(frame))
        arrow_type = {"col_integer": pa.int64(), "col_double": pa.float64(),
                      "col_character": pa.string(), "col_logical": pa.bool_(),
                      "col_datetime": pa.timestamp("ns")}[kind]
        if database == "hirid" and name == "general" and col == "admissiontime":
            arrow_type = pa.string()  # CSV converter preserves this string column.
        if database == "aumc" and col in {"doseunitid", "doserateunitid"}:
            arrow_type = pa.string()  # DataConverter.MIXED_TYPE_COLUMNS
        if pa.types.is_string(arrow_type):
            series = series.map(lambda value: str(value) if pd.notna(value) else None)
        elif pa.types.is_integer(arrow_type) and series.isna().any() and len(series):
            arrow_type = pa.float64()  # pandas CSV converter's nullable integers
        arrays.append(pa.array(series, type=arrow_type))
        names.append(col)
    return pa.Table.from_arrays(arrays, names=names)


def source_tables(database: str, stays: int):
    """Yield converted layout paths and small Arrow tables, with no filesystem reads of data."""
    from easyicu.io.data_converter import DataConverter, PARTITIONING_CONFIG

    config, concepts = definitions(database)
    p = population(stays)
    rows = _events(database, config, concepts, p)
    main = {"hirid": "general", "aumc": "admissions", "sic": "cases"}[database]
    rows[main] = [pd.DataFrame(_demographics(database, p))]
    for name, spec in config["tables"].items():
        if database == "aumc" and name == "vital":
            continue  # Optional derived table, not an AmsterdamUMCdb CSV release table.
        frame = pd.concat(rows[name], ignore_index=True) if rows[name] else pd.DataFrame()
        if database == "sic" and "id" in frame:
            frame["id"] = np.arange(1, len(frame) + 1)
        table = _physical_table(database, name, spec, frame)
        if database == "hirid" and name in {"observations", "pharma"}:
            yield f"{name}/1.parquet", table
        elif database == "aumc" and name in PARTITIONING_CONFIG["aumc"]:
            partition = PARTITIONING_CONFIG["aumc"][name]
            bins = np.searchsorted(partition["breaks"], frame[partition["col"]], side="left")
            for number in range(len(partition["breaks"]) + 1):
                selected = np.flatnonzero(bins == number)
                yield f"{name}/{number + 1}.parquet", table.take(selected).sort_by([
                    (partition["col"], "ascending"), ("admissionid", "ascending"),
                ])
        else:
            stem = Path(spec["files"]).stem
            converted = DataConverter.TABLE_NAME_MAP.get(stem, stem)
            yield f"{converted}.parquet", table


_AUMC_SOURCE_UNITS = ("mmol/l", "mol/l", "umol/l", "mg/l", "IE/l", "µg/l", "Geen", "mOsmol/kg", "ml/uur", "/min", "dynes.sec.cm-5", "mbar", "g/l", "sec")


def _aumc_unit(name, source, definition):
    """The unit label of an AUMC synthetic row.

    A source converting labelled kPa rows (``convert_unit(..., '^kpa$')``)
    gets kPa: its values are already divided into kPa, and unlabelled they
    would be read as mmHg. A required unit filter selects a matching declared
    concept unit; incompatible declarations stop generation.
    """
    # Absolute cell channels also feed the existing differential ratio callback.
    if name in {"lymph", "neut"} and source.get("ids") in (14258, 14254):
        return "10^9/L"
    required_unit = (source.get("require_regex") or {}).get("unit")
    if required_unit:
        units = definition.get("unit") or []
        units = [units] if isinstance(units, str) else units
        if "convert_unit(" in (source.get("callback") or ""):
            # A converting source selects rows in its own unit (values are
            # already inverse-converted): label them with an AUMC spelling.
            units = [*units, *_AUMC_SOURCE_UNITS]
        for unit in units:
            if re.search(required_unit, unit):
                return unit
        raise ValueError(f"AUMC synthetic source {name!r} has no declared unit matching its required unit filter")
    if "'^kpa$'" in (source.get("callback") or ""):
        return "kPa"
    return {"map": "mmHg", "lact": "mmol/l", "hgb": "mmol/l", "crea": "umol/l",
            "k": "mmol/l", "urine": "ml", "etco2": "Geen"}.get(name, "")
