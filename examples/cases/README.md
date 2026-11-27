# Worked cases on the public ICU demos

Run from the EasyICU checkout after following the
[quickstart](../../docs/quickstart.md). Each script takes the parent directory
of the prepared database directories as `--data-root`. The examples use one
row per ICU stay internally and publish only aggregate reports. Counts use
r10 rounding, with `<10` for small cells and related cells withheld where
necessary. The scripts request and report the definition versions listed here.
[EasyICU concept dictionary](../../src/easyicu/data/concept-dict.json)

## 1. Cohort flow and Table 1

```bash
python -m examples.cases.cohort_table1 --data-root "$EASYICU_DEMO_ROOT"
```

Start from the ICU-stay index, include stays with known age of at least 45
years, then exclude stays with missing or shorter-than-one-day ICU LOS or
unknown sex. Table 1 summarizes age and LOS with median and IQR and reports
counts for the recorded sex categories when both can be shown.
Definitions are `age@v1`, `sex@v1` and `los_icu@v1`.
[Script](cohort_table1.py)

> In the MIMIC-IV demo, report cohort flow in order from all ICU stays to
> stays aged 45 or older to stays with valid ICU LOS of at least one day and
> known sex. Show overall Table 1 with median and IQR for age and ICU LOS and
> counts by sex. Use r10 counts, suppress small and complementary cells, and
> report aggregates only.

## 2. Time to recorded ICU exit

```bash
python -m examples.cases.icu_exit_survival --data-root "$EASYICU_DEMO_ROOT"
```

Use adult stays with positive, finite `los_icu@v1` in days. Admission is
time zero. Count a recorded ICU exit of any cause on or before day 7 as an
event. Administratively right-censor stays longer than seven days at day 7,
and exclude stays without valid duration. The Kaplan–Meier estimate is the
probability of remaining in the ICU. The single-predictor Cox model reports
an exit hazard ratio and 95% CI per decade of `age@v1`. The interval is
unadjusted for patient clustering. The fit assumes independent stays and
does not test proportional hazards. A one-stay-per-patient sensitivity
analysis could retain the earliest qualifying stay for each patient in a
local rerun. If the Cox fit fails to converge or returns an invalid estimate,
the script keeps supported Kaplan–Meier output and exits with an error.
[Script](icu_exit_survival.py)

> In the MIMIC-IV demo, use adult ICU stays with positive, finite
> `los_icu@v1`. Start at ICU admission, treat recorded ICU exit of any cause
> by day 7 as the event, and administratively censor longer stays at day 7.
> Show Kaplan–Meier probabilities of remaining in the ICU at days 1, 3 and 7
> and a Cox exit hazard ratio per decade of `age@v1` with a 95% confidence
> interval unadjusted for patient clustering. Use aggregate output with r10
> counts and minimum cells of ten.

## 3. External validation on eICU

Use the open-access eICU-CRD Demo **2.0.1**. Unzip it, point `EICU_DEMO`
at the directory containing `patient.csv.gz`, and project the fields
needed by the same definitions into a new `eicu_demo` directory.
[Official release and citation](https://physionet.org/content/eicu-crd-demo/2.0.1/)

```bash
export EICU_DEMO="$HOME/data/eicu-collaborative-research-database-demo-2.0.1"

python -m examples.cases.prepare_demo eicu_demo "$EICU_DEMO" "$EASYICU_DEMO_ROOT/eicu_demo"
python -m examples.cases.external_validation --data-root "$EASYICU_DEMO_ROOT"
```

Use adult stays with known sex and valid ICU duration. Fit logistic
regression on MIMIC-IV using `age@v1` (decades) and `sex@v1` (one indicator
for recorded male). Define prolonged stay as `los_icu@v1` above three
days in both databases. Freeze the model and evaluate it on eICU with AUROC
(discrimination), the Brier score (probability error), and observed minus mean
predicted risk in percentage points (average calibration). At the oldest
ages, MIMIC-IV uses its top-coded anchor age with the admission-year offset,
and eICU maps `>89` to 90. The numeric decades in this example retain these
source-specific encodings. The small demo
samples give unstable estimates and cannot establish clinical performance
or transportability.
[Script](external_validation.py)

> Develop a logistic model for ICU stay longer than three days using age in
> decades and recorded sex. Use adult ICU stays with known sex and valid ICU
> duration, and use the same `age@v1`, `sex@v1` and `los_icu@v1` definitions
> in MIMIC-IV demo 2.2 and eICU demo 2.0.1. Fit only on MIMIC-IV and apply
> unchanged on eICU. Report eICU AUROC, Brier score and observed minus average
> predicted risk. Show aggregates with r10 counts and small-cell suppression,
> and state the demo sample-size limitation.

The [smoke test](../../tests/examples/test_cases_smoke.py) always exercises
the argument parsers. Full script execution is skipped unless
`EASYICU_DEMO_ROOT` is set to the prepared parent directory with both demos.
