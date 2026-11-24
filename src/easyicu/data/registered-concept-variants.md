# EasyICU skill card for registered concept variants

Use EasyICU to prepare ICU datasets, build cohorts, and extract standardized
variables. Begin by finding the registered definition that answers the
question. Search by name, show the exact registered ID, then pass that ID to
`load_concepts` for the prepared database.

```sh
easyicu concepts search "lactate"
easyicu concepts show lact
```

In Python, use `from easyicu import concepts`, then `concepts.search(text)`
or `concepts.show(variant_id)`. Each record gives the definition, registered
variant ID, units, citation where available, and mapping status by database.
Keep the exact variant ID when you plan an analysis. An unknown ID raises
`UnregisteredDefinitionError` with a reason code and nearby registered IDs.
Review those suggestions before choosing a definition. A database mapping is
schema-level support. Verify coverage and ascertainment in the selected
release before interpreting a result.

After a research run, find the selected IDs in `concept_variant_selection.json`.
The run manifest lists the registered receipt under `artifact_paths` when the
executed plan used registered variants.

## Read the registered definition

Run `easyicu concepts show sep3` and read `time_window` for the clinical
anchor and the registered score implementation's default windows. The
`components.susp_inf.definition` entry gives both culture–antibiotic pairing
windows and the eICU diagnosis-text rule. Study observation windows are
chosen separately from these clinical definition windows. The distinct
`sep3_sofa2` ID is the experimental SOFA-2 sensitivity variant.

Run `easyicu concepts show kdigo_aki` and read `components` for the input
definitions and creatinine lookback. In `output_definitions`, read
`aki_stage_reference` for the combined rule and `aki_stage_creat_reference`,
`aki_stage_uo_reference`, and `aki_stage_rrt_reference` for the component
definitions. The source-native AKI outputs are a distinct comparison.

## Prepare a local dataset before extraction

Import the public loaders and `DataConverter` from `easyicu`. For local raw
CSV, copy the tables to a writable prepared-data directory, preserving the
table layout (such as `hosp/` and `icu/` for MIMIC-IV). Run
`DataConverter(prepared, database=db).convert_all()` once. Reuse an already
prepared directory directly as `data_path`. Use the database key for the
schema you prepared, such as `miiv` for MIMIC-IV.

## Loader return types and columns

| Public loader | Return and columns under default options |
| --- | --- |
| `load_concepts(variant_id, database=db, data_path=prepared, interval="1h", aggregate="max")` | Merged pandas `DataFrame`. It carries the source stay key, an index for time-varying concepts, and columns named for the requested concepts. Composite loaders can add component or ascertainment columns. |
| `load_demographics(...)` | pandas `DataFrame` keyed by the source stay key, with `age`, `bmi`, `height`, `sex`, and `weight` where supplied. |
| `load_outcomes(...)` | Merged pandas `DataFrame` keyed by stay. It includes `death`, `los_icu`, and the `qsofa` and `sirs` scores it can load. A time coordinate can accompany the scores. |
| `load_sofa(...)` and `load_sofa2(...)` | Merged pandas `DataFrame` with stay, time, and score columns. `keep_components=True` also keeps the organ scores. |
| `load_sepsis3(...)` | The public convenience function calls merged `load_concepts("sep3")` and returns the stay, time, and `sep3` event field. A wrapper may instead return a table object. |
| `load_table(data_source, table_name, columns=...)` | `ICUTable` with the explicitly requested source columns. |

`load_concepts(..., merge=False)` commonly returns a mapping from concept ID
to a table object. With one concept and the default R-compatible format it
can return a pandas `DataFrame` directly. For an `ICUTable`, call
`table.dataframe()` for the underlying pandas frame. For an `IdTbl`,
`TsTbl`, or `WinTbl`, call `table.to_dataframe()` for a copy. Convert a
table object before using pandas methods or attributes.
[ICUTable.dataframe](../table/__init__.py#L73) · [IdTbl.to_dataframe](../table/__init__.py#L262)

| Database keys | Primary stay key |
| --- | --- |
| `miiv`, `nwicu` | `stay_id` |
| `mimic`, `mimic_demo` | `icustay_id` |
| `eicu`, `eicu_demo` | `patientunitstayid` |
| `aumc` | `admissionid` |
| `hirid` | `patientid` |
| `sic` | `CaseID` |
| `zhejiang_eicu` | `patient_SN` |
| `jinhua` | `hadm_id` |
| `zigong` | `INP_NO` |

Under default alignment, `charttime` is the usual merged time column and is
numeric hours from ICU admission. Source-specific routes can preserve a
producer name such as `measuredat_minutes`. A table object's
`index_column` or `index_var` identifies the time field, and its time metadata
describes the clock. Use the producer's time unit when a source-specific route
preserves its index. Stay-level values omit the time axis. Identifiers follow
the source schema, commonly integer, with text identifiers retained where
declared. Value dtypes follow the producer. Measurements are numeric,
scores may be integer or floating-point, flags can use nullable Boolean, and
categorical values can use text or categorical dtype. Preserve missing values
and the declared units when converting types.

## Link stays, hospital admissions, and outcomes

Join concept observations to demographics or a stay-level outcome on the
database's primary stay key. Request `load_concepts("death", ...)` to obtain
the in-hospital death field directly and keep unknown outcomes missing.
A concept frame carries the selected stay key. For hospital linkage, build an
`ICUDataSource` from `registry = load_data_sources()` and
`ICUDataSource(registry.get(db), base_path=prepared, registry=registry)`.
In MIMIC, use `load_table` on `icustays` with the stay key, `hadm_id`,
`subject_id`, `intime`, and `outtime` to link to `admissions.hadm_id`.
In eICU, `load_table` on `patient` exposes `patientunitstayid` and
`patienthealthsystemstayid` for the corresponding stay-to-admission join.
Check the key cardinality before joining.

For KDIGO AKI, keep the source's ascertainment fields. A stage of zero
supports a negative classification only when ascertainment confirms
`negative_complete`.

## Offline example on the public demo schema

Choose the inputs for a study relating the first-day maximum lactate to
hospital death. This example checks the packaged public eICU demo schema and
opens only registry metadata. Run it with an installed EasyICU package.

```python
from easyicu import concepts

database = "eicu_demo"
exposure = next(row for row in concepts.search("lactate") if row["variant_id"] == "lact")
outcome = concepts.show("death")
for entry in (exposure, outcome):
    availability = entry["availability"][database]
    assert availability["source_registered"] and availability["mapped"]
    print(entry["variant_id"], "mapped on", database)
print("Exposure units:", ", ".join(exposure["units"]))
print("Exposure window: [0, 24) hours from ICU admission, maximum")
```

For the analysis, select measurements within the stated window, compute the
maximum per stay, and join the stay-level hospital outcome and demographics.
Specify eligibility and the time at which follow-up begins before fitting a
model. Review the extraction clocks, units, missingness, and cohort linkage.
Keep patient records in the local analysis environment and report aggregates
with small-cell suppression. A Writer QA open item about exact zeros flags a
measurement for review. The recorded values are retained.
