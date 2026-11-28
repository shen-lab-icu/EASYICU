# EasyICU in five minutes with the public MIMIC-IV demo

EasyICU is a standalone ICU-analysis agent with a public Python API. Start
with a cohort flow and a descriptive Table 1. The five-minute target assumes
the demo archive and Python dependencies are available locally. Model
connection, plan review and inference add time to the browser route.

## 1. Install

From the EasyICU source checkout in a Python 3.11 or 3.12 environment, run:

```bash
python -m pip install ".[webapp,agentic]" lifelines
```

`lifelines` is used by the survival case. See the
[installation guide](installation.md) for a wheel or desktop installation.

## 2. Get the demo and convert the columns used here

Download and unzip the MIMIC-IV Clinical Database Demo **2.2** from PhysioNet.
This release is open access under the Open Data Commons Open Database License.
Keep its `hosp/` and `icu/` directories intact.
[Official release and citation](https://physionet.org/content/mimic-iv-demo/2.2/)

Set `MIMIC_DEMO` to the extracted release and choose a new local destination
for the prepared database. The preparation command converts the columns for
age, sex and ICU duration and the admission join keys used by the browser's
cohort filter. It keeps the extracted archive read-only and requires that
`$EASYICU_DEMO_ROOT/miiv` does not exist.

```bash
export MIMIC_DEMO="$HOME/data/mimic-iv-clinical-database-demo-2.2"
export EASYICU_DEMO_ROOT="$HOME/data/easyicu-demo"

python -m examples.cases.prepare_demo miiv "$MIMIC_DEMO" "$EASYICU_DEMO_ROOT/miiv"
```

Use **`miiv`** for MIMIC-IV demo 2.2, the same schema key as MIMIC-IV.
`mimic_demo` refers to the MIMIC-III demo. Pass the converted directory
to EasyICU and reuse it on subsequent runs.

## 3. Get the first result

### Python script

```bash
python -m examples.cases.cohort_table1 --data-root "$EASYICU_DEMO_ROOT"
```

Expect the definition references, an ordered flow of ICU-stay counts, and an
overall Table 1 with age and ICU length of stay (median and interquartile
range) and counts by recorded sex. Counts are rounded to the nearest ten
(r10). The report masks cells below ten (`<10`) and related cells when needed
to protect the small count. A prepared local copy runs directly without a
model connection.

### Browser agent

```bash
python -m easyicu.webserver
```

Open the local address printed by EasyICU and enter **Guided Copilot**. From
a source checkout you can also launch with `./start_easyicu.sh` on Linux,
`./start_easyicu.command` on macOS, or `.\start_easyicu.bat` on Windows
PowerShell.

1. Open or create a study. In **Connect a model**, select the account or API
   provider you use, sign in or supply that provider's credentials, and select
   its model. For an API connection, use the endpoint required by your provider.
2. Submit the prompt below. On the source card, choose **Local folder**,
   enter the path to `$EASYICU_DEMO_ROOT/miiv` (expand the variable in your
   shell), and confirm the prepared MIMIC-IV source.
3. In the cohort and data preparation review, select age, recorded sex and
   ICU length of stay. Apply the inclusion criteria in the question. Review
   the aggregate output request before approving the plan. Open the finished
   result card for the flow and Table 1.

> Use the local MIMIC-IV Clinical Database Demo 2.2. Count all ICU stays;
> include stays with age at ICU admission at least 45 years, then keep stays
> with valid ICU length of stay at least one day and known sex. Show remaining
> stay counts in that order and an overall Table 1 with median and IQR for age
> and ICU LOS and counts by sex. Use aggregate output only, round counts to the
> nearest ten, and suppress cells below ten including complementary cells.

[Continue with three worked cases](../examples/cases/README.md).
