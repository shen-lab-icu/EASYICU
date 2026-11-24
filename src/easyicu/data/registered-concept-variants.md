# EasyICU skill card for registered concept variants

Use EasyICU to prepare ICU datasets, build cohorts, and extract standardized
variables. Begin by finding the registered definition that answers the
question.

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

## Prepare a local dataset before extraction

Use the public API `from easyicu import DataConverter, load_concepts,
load_demographics, load_outcomes, load_sofa, load_sofa2`. Copy a locally
available raw demo to a writable prepared-data directory, preserving its
table layout (such as `hosp/` and `icu/` for MIMIC-IV). Then call
`DataConverter(prepared, database=db).convert_all()` once. Pass that directory
as `data_path` to the loaders. Use the database key for the schema you
prepared, such as `miiv` for MIMIC-IV.

- `load_concepts(variant_id, database=db, data_path=prepared, interval="1h",
  aggregate="max")` loads a registered concept on the ICU-relative clock
  where the concept is time-aligned. For multiple concepts, `merge=False`
  returns a dictionary of per-concept tables.
- `load_demographics(database=db, data_path=prepared)` and
  `load_outcomes(database=db, data_path=prepared)` provide stay attributes
  and clinical endpoints. Verify the stay key and outcome setting before joining.
- Use `load_sofa` and `load_sofa2` for the respective scores.
  `load_sofa2(..., keep_components=True)` keeps organ components.
  Select `sep3` for the original SOFA-based Sepsis-3 definition and review the
  separate `sep3_sofa2` sensitivity variant before choosing it.
- For KDIGO AKI, inspect `kdigo_aki` and the source's ascertainment fields.
  A stage of zero supports a negative classification only when ascertainment
  confirms `negative_complete`.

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
